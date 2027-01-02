"""
The study: everything a topology optimization needs, as one JSON document.

Units are fixed so nobody has to guess: millimetres, newtons, megapascals
(N/mm^2), grams per cubic centimetre. A study an agent writes looks like:

    {
      "name": "arm-link",
      "designSpace": [{"type": "box", "min": [0, -20, -12], "max": [160, 20, 12]}],
      "preserve": [
        {"id": "shoulder", "shape": {"type": "cylinder", "center": [0, 0, 0],
                                     "axis": "z", "length": 24, "r": 16}}
      ],
      "keepOut": [
        {"id": "shoulder-bore", "shape": {"type": "cylinder", "center": [0, 0, 0],
                                          "axis": "z", "length": 30, "r": 11}}
      ],
      "supports": [{"region": "shoulder-bore"}],
      "loadCases": [
        {"name": "payload", "loads": [{"region": "wrist-bore", "force": [0, 0, -40]}]}
      ],
      "material": "pa12",
      "goal": {"volumeFraction": 0.25},
      "minMember": 3.0,
      "symmetry": ["z"],
      "resolution": {"maxElements": 80000}
    }

A load or support names a region: a preserve or keep-out id, or an inline
shape. Loading a keep-out (a bore) means "through whatever material lines it",
which is how a bolt or a shaft actually pushes on a part.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .am import parse_build_direction
from .materials import Material, material_from_spec
from .shapes import Boolean, MeshShape, Shape, shape_from_spec, unfolded

__all__ = ["Region", "Load", "LoadCase", "Support", "Goal", "Study", "study_from_dict"]

DEFAULT_MAX_ELEMENTS = 60_000
# mm: the member size the filter holds a study to when it names neither a
# minMember nor a process: about three FDM perimeters, and under FDM's own
# floor (2 x its 0.8 mm minimum feature) on purpose. At 1.6 the filter grew
# on grids coarser than a millimetre too (the mbb-beam eval, 1.29 mm cells,
# went from passing at SF 1.52 to a search that stalled at 1.49); at 1.4 it
# only acts below ~1.2 mm cells, where the sub-millimetre skins come from.
DEFAULT_MIN_MEMBER = 1.4
# Hard ceiling regardless of what a study asks for. From 100k cells the
# optimizer is matrix-free multigrid (mg.py), ~1.5 KB per cell: an 845k-cell
# study ran end to end in 20 min and 1.6 GB on a 4-core box. Past a few
# million the meshing and verification steps, not the solver, set the limit.
MAX_ELEMENTS_CEILING = 4_000_000


@dataclass
class Clearance:
    """goal.clearances[i]: no node of the region (or inline shape) moves
    more than `max_travel` mm, along `direction` (a unit vector: travel
    toward what is there) or in any direction (None), in `cases` (names;
    empty: every case)."""
    region: str | None
    shape: object
    max_travel: float
    direction: np.ndarray | None = None
    cases: list = field(default_factory=list)
    name: str = ""
    # relativeTo: travel counted against the best-fit rigid motion of these
    # nodes (a region id or inline shape), not the supports: what a socket
    # must hold is its place in the opening around it, and a whole shell
    # flexing or swinging on far supports carries both along together.
    # Both given: the region's nodes inside the shape (the skin around a port)
    relative_region: str | None = None
    relative_shape: object = None


@dataclass
class Region:
    id: str
    shape: Shape
    # keepOut only: false for a clearance volume (a drive, a spring's
    # swept space) that may end against material, unlike a bore a screw or
    # pin has to pass through (verify's closed-bore check skips it)
    bore: bool = True
    # keepOut only: mm of material kept round it, pinned solid (a duct's or
    # a plenum's wall; see pressure.py). Set for every pressurized keep-out.
    wall: float | None = None
    # keepOut only: whether it cuts preserved geometry. A bore does (a hole
    # through a boss), and so does a part's way in (insertFrom: a capsule's
    # path through its cup's floor); a clearance zone does not: it keeps the
    # optimizer's material out, never what the designer drew (the touch
    # microphone's board clear zone deleted 88% of its rails). Only a bore
    # cuts the skin: the exterior is the designer's, and a way in through
    # it is one of the skin's openings (the same part's plug path cut a
    # square hole where its USB-C port is a stadium). `cutsPreserve` sets
    # it either way; see cuts_of.
    cuts: bool = True
    # keepOut only: cutsPreserve was set true in the study, so cutting what
    # is drawn is meant (a bearing's pocket in its drawn hub): no warning
    cuts_declared: bool = False
    # keepOut only ("body": true): the solid a real part fills where it sits
    # (a board, a cell, a motor), before any way in is swept from it. Two
    # solids cannot share space, so nothing printed may be inside it: not
    # the optimizer's material and not what is drawn either. Every preserve
    # but the skin is cut by it (a cradle seats on the part's own surface,
    # a shell's lip is notched round a motor), and verify measures every
    # millimetre of the delivered part inside it (bodyIntrusion).
    body: "Shape | None" = None
    # preserve only: the shape as given, before the bodies cut it (verify
    # says what each drawn shape lost, and to which part)
    uncut: "Shape | None" = None
    # keepOut only: room that belongs to one of the skin's openings and is
    # not listed by the study: no bore, and nothing drawn is cut by it. "cut":
    # the opening as deep as it is drawn (_skin_and_rooms); "part": on from
    # there to the part behind it; "plug": as far as a plug comes in by it;
    # "air": what the air needs to get round whatever stands behind it
    # (_behind_openings). "" is any other region
    opening: str = ""
    # preserve only: mm of fillet radius at its foot in a ribbed shell (skinribs.solid); None is the wall's own
    blend: float | None = None


@dataclass
class Load:
    region: str | None
    shape: Shape | None
    force: np.ndarray  # N, total over the region
    # N·mm about the region's centroid (a motor's torque on a hub).
    moment: np.ndarray = field(default_factory=lambda: np.zeros(3))
    # "uniform", or "bearing": a shaft pushing on one side of a bore, with
    # the force spread as a cosine over the half facing it; or "flat": a hard
    # flat floor, pushing where the part behind the face is stiff (skinribs.py).
    distribution: str = "uniform"
    # MPa gauge in the keep-out `region` names, on the material lining it
    # (pressure.py); 0 = no pressure. Negative is a vacuum.
    pressure: float = 0.0
    # The force's direction is not known: None (as written), "any" (its size
    # in every direction) or "cone" (within `cone` degrees of it). The
    # optimizer and verification design for the worst one (directions.py).
    direction: str | None = None
    cone: float | None = None
    # Unit vector from the part into the stiff body this load comes through
    # (a light hung under a mount, a motor on its flange), or None: the
    # force is spread evenly over the region whatever is behind it. The
    # body carries the force to wherever the part meets it, so the region
    # is room for contact, not a face the part has to fill (mate.py).
    mate: np.ndarray | None = None
    # A "flat" push that is a stiff part's edge leaning on a wall `gap` mm off it: the part's name. All of one part's in a case are one
    # contact problem, its force and its turn theirs to carry between them (skinribs.py).
    body: str | None = None
    gap: float = 0.0
    mate_strength: float | None = None      # MPa: what holds the body on (glue, tape); None: as strong as the part


@dataclass
class LoadCase:
    name: str
    loads: list[Load]
    weight: float = 1.0
    # durability (durability.py): times applied over the part's life
    # (fatigue), hours held (creep), and the temperature then (C)
    cycles: float | None = None
    hours: float | None = None
    temperature: float | None = None
    # this case's own safety factor (a crash that may use most of the
    # strength, beside service loads held to the goal's): None takes the goal's
    safety_factor: float | None = None
    # an impact (ImpactCase): the loads give where and which way it hits,
    # their size comes from the energy, the crusher and the part's own give
    impact: object = None
    # an enclosure's drop: what lands, as its loads count it (kg): the parts inside, the shell at its bare skin, and the other
    # half where it came out already (None: not known).
    # Whoever reads a finished solid puts that one's own weight in first (shells.as_landed)
    falls: tuple | None = None


@dataclass
class ImpactCase:
    """A load case that is a hit, not a force: `energy` (N mm) to stop, or
    `velocity` (m/s) with `mass` (kg; None on a free part: the mass the
    body presents at the patch along the hit, from its own inertia), through
    a crusher whose force-crush curve is `distance` (mm), `force` (N) (None:
    nothing in between). impact.series_impact puts the curve in series with
    the part's compliance at the patch."""
    energy: float | None = None
    velocity: float | None = None
    mass: float | None = None
    distance: np.ndarray | None = None
    force: np.ndarray | None = None
    # N: the most the hit can put on the part (a fuse that breaks, a clutch that slips, fuse.py)
    max_force: float | None = None


@dataclass
class Support:
    region: str | None
    shape: Shape | None
    fix: tuple[bool, bool, bool] = (True, True, True)
    # A pin through a bore: held radially and axially, free to rotate about
    # the bore's axis (a bolt or a shaft in a plain hole).
    pin: bool = False
    # the most this support may carry (N, the resultant of its reaction in
    # any case): a bolt's or a bearing's rating. Reported for every support
    # (verify.support_reactions); with a cap it is held like the safety factor.
    max_force: float | None = None
    max_moment: float | None = None
    # A seat (pushseat.py): the unit direction this support pushes the part in,
    # and nothing else. It holds no pull, and no sliding unless it has friction.
    push: tuple[float, float, float] | str | None = None   # or "radial" (a bore), "normal" (a socket)
    # A seat's Coulomb friction coefficient (None: it holds nothing across)
    # and the force it is pressed on with before the loads (N: a clamp's
    # screw; None: none).
    friction: float | None = None
    preload: float | None = None


@dataclass
class Vibration:
    """The study's `vibration` block: the delivered part's first natural
    frequency (clamped at the supports, carrying `masses`) must reach
    `min_frequency` Hz (None: no floor), and no mode may sit where an
    excitation drives it. `masses`: [(region id or None, shape or None, kg)].
    `excitations`: [(name, lo Hz, hi Hz, max amplification or None)], each a
    forcing that sweeps a band (a rotor's once-per-rev and blade-pass lines
    over the throttle range); see modal.band_response.
    `in_optimizer`: the floor and the bands are held in the optimizer on the
    design's own modes (modalopt.ModalModel), and for a held part the masses
    shaken along x, y and z become extra, stiffness-only load cases
    (domain.inertial_cases)."""
    min_frequency: float | None
    masses: list = field(default_factory=list)
    modes: int = 3
    in_optimizer: bool = True
    excitations: list = field(default_factory=list)


@dataclass
class Rotor:
    """A rotor or fan whose stream the part sits in (aero.RotorStream): the
    disk's `center` (mm), unit `axis` pointing the way the air goes,
    `radius` and `hub` (mm), `thrust` (N) at the operating point the cost is
    weighed at, drag coefficient `cd` of what the stream meets, air density
    `rho` (kg/m^3), `ducted`, and how far along the axis the stream is
    followed (`reach` mm, None: three radii). `duct`: the duct's geometry
    (tipGap, lipRadius, lengthAbove, lengthBelow, diffuserAngle, outerRadius;
    mm, degrees) for aero.duct_performance; `thrust` is then the whole
    unit's, rotor and duct."""
    name: str
    center: np.ndarray
    axis: np.ndarray
    radius: float
    thrust: float
    hub: float = 0.0
    cd: float = 1.2
    rho: float = 1.2
    ducted: bool = False
    reach: float | None = None
    duct: dict | None = None


@dataclass
class Aero:
    """The study's `aero` block: rotors whose streams the part sits in.
    `in_optimizer`: the drag is a cost in the optimizer's material budget
    (aero.BlockageCost); `grams_per_newton`: what a newton of drag is worth
    in carried mass (1000 / 9.81: a craft that hovers on these rotors).
    `cruise_speed` (m/s): the edgewise speed the ducts' drag is read at."""
    rotors: list = field(default_factory=list)
    in_optimizer: bool = True
    grams_per_newton: float = 1000.0 / 9.81
    cruise_speed: float | None = None


def _impact_case(b, ci, loads, free):
    lab = f"loadCases[{ci}].impact"
    if not isinstance(b, dict):
        raise ValueError(f"{lab} is {{energy | velocity (+ mass), crusher: {{distance: [...], force: [...]}}}}")
    if any(ld.direction is not None for ld in loads):
        raise ValueError(f"{lab}: the hit has a known direction (its loads' forces); give each direction as a case")
    energy, vel, mass = b.get("energy"), b.get("velocity"), b.get("mass")
    for key, v in (("energy", energy), ("velocity", vel), ("mass", mass)):
        if v is not None and (not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0):
            raise ValueError(f"{lab}.{key} must be a positive number (J, m/s, kg)")
    if (energy is None) == (vel is None):
        raise ValueError(f"{lab} needs energy (J), or velocity (m/s) with mass (kg), not both")
    if vel is not None and mass is None and not free:
        raise ValueError(f"{lab}.mass (kg) is needed with velocity: only a free part (inertiaRelief) has a mass "
                         "of its own to present at the patch")
    dist = force = None
    cr = b.get("crusher")
    if cr is not None:
        if not isinstance(cr, dict) or cr.get("distance") is None or cr.get("force") is None:
            raise ValueError(f"{lab}.crusher is a force-crush curve {{distance: [mm...], force: [N...]}} (an impact "
                             "report's curve)")
        dist, force = np.asarray(cr["distance"], float).ravel(), np.asarray(cr["force"], float).ravel()
        if len(dist) != len(force) or len(dist) < 2 or np.any(np.diff(dist) <= 0) or np.any(force < 0) \
                or not np.all(np.isfinite(dist)) or not np.all(np.isfinite(force)):
            raise ValueError(f"{lab}.crusher: distance must rise, force be >= 0, the two the same length (>= 2)")
    mx = b.get("maxForce")
    if mx is not None and (isinstance(mx, bool) or not isinstance(mx, (int, float)) or not np.isfinite(mx) or mx <= 0):
        raise ValueError(f"{lab}.maxForce must be a positive number (N)")
    return ImpactCase(None if energy is None else 1000.0 * float(energy), None if vel is None else float(vel),
                      None if mass is None else float(mass), dist, force,
                      None if mx is None else float(mx))


def _aero(v):
    if v is None:
        return None
    if not isinstance(v, dict) or not isinstance(v.get("rotors"), list) or not v["rotors"]:
        raise ValueError("aero is {rotors: [{center, axis, radius, thrust, ...}]}: the rotors or fans whose "
                         "streams the part sits in")
    from .shapes import _vec

    def num(x, label, positive=True, default=None):
        if x is None and default is not None:
            return default
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not np.isfinite(x) or (positive and x <= 0) \
                or x < 0:
            raise ValueError(f"{label} must be a {'positive ' if positive else ''}number")
        return float(x)

    rotors = []
    for i, r in enumerate(v["rotors"]):
        label = f"aero.rotors[{i}]"
        if not isinstance(r, dict):
            raise ValueError(f"{label} is an object: {{center, axis, radius, thrust, hub, ducted, cd}}")
        axis = np.asarray(_axis_vector(r.get("axis"), f"{label}.axis"), float)
        rotors.append(Rotor(
            str(r.get("name") or f"rotor {i + 1}"),
            np.asarray(_vec(r.get("center"), name=f"{label}.center"), float), axis,
            num(r.get("radius"), f"{label}.radius (mm)"), num(r.get("thrust"), f"{label}.thrust (N)"),
            num(r.get("hub", 0.0), f"{label}.hub (mm)", positive=False),
            num(r.get("cd"), f"{label}.cd", default=1.2), num(r.get("airDensity"), f"{label}.airDensity", default=1.2),
            bool(r.get("ducted", False)) or r.get("duct") is not None,
            None if r.get("reach") is None else num(r["reach"], f"{label}.reach (mm)")))
        if rotors[-1].hub >= rotors[-1].radius:
            raise ValueError(f"{label}.hub must be smaller than the radius")
        d = r.get("duct")
        if d is not None:
            keys = ("tipGap", "lipRadius", "lengthAbove", "lengthBelow", "diffuserAngle", "outerRadius")
            if not isinstance(d, dict) or set(d) - set(keys):
                raise ValueError(f"{label}.duct is {{{', '.join(keys)}}} (mm, degrees)")
            duct = {k: num(d[k], f"{label}.duct.{k}", positive=False) for k in keys if d.get(k) is not None}
            if "outerRadius" in duct and duct["outerRadius"] < rotors[-1].radius + duct.get("tipGap", 0.0):
                raise ValueError(f"{label}.duct.outerRadius is the duct's outside: at least radius + tipGap")
            rotors[-1].duct = duct
    gpn = v.get("gramsPerNewton")
    cs = v.get("cruiseSpeed")
    return Aero(rotors, bool(v.get("inOptimizer", True)),
                1000.0 / 9.81 if gpn is None else num(gpn, "aero.gramsPerNewton"),
                None if cs is None else num(cs, "aero.cruiseSpeed (m/s)"))


def _axis_vector(a, label):
    """A direction as 'x', '-z' or [x, y, z], as a unit vector."""
    if isinstance(a, str) and a.lstrip("+-") in ("x", "y", "z") and len(a) <= 2:
        out = np.zeros(3)
        out["xyz".index(a.lstrip("+-"))] = -1.0 if a.startswith("-") else 1.0
        return out
    try:
        out = np.asarray(a, float)
    except (TypeError, ValueError):
        out = None
    if out is None or out.shape != (3,) or not np.all(np.isfinite(out)) or np.linalg.norm(out) < 1e-9:
        raise ValueError(f"{label} is the way the air goes: 'x', '-z' or a vector [x, y, z]")
    return out / np.linalg.norm(out)


@dataclass
class MassProperties:
    """The study's `massProperties` block. `through` and `direction`: an
    axis the part turns about (a robot link's joint); `max_inertia`
    (kg mm^2) a cap on the delivered part's moment of inertia about it,
    held by the search; `weight` (0-1) how much of each cell's cost in the
    optimizer is its inertia about the axis rather than its volume
    (domain.volume_weights)."""
    through: np.ndarray | None = None
    direction: np.ndarray | None = None
    max_inertia: float | None = None
    weight: float = 0.0
    # centerOfMass: target (3,) with nan on a free axis, and the tolerance (mm)
    com_target: np.ndarray | None = None
    com_tolerance: float = 1.0


@dataclass
class Goal:
    # Exactly one of these drives the optimizer.
    volume_fraction: float | None = None
    # "As light as possible while every load case keeps this safety factor"
    # and/or "deflects no more than this (mm) at its loads": the study
    # searches over volume fractions, verifying each outcome. A robot arm is
    # usually stiffness-limited long before it is strength-limited.
    safety_factor: float | None = None
    max_deflection: float | None = None
    # "search": compliance designs at a sequence of volume fractions until
    # one passes; "constrained": minimize mass with the limits as MMA
    # constraints, corrected against the verified mesh (constrained.py);
    # "auto": the search, then the constrained method too when the search's
    # part idles (stress utilization under 0.15, not deflection-bound),
    # keeping the lighter (the default; study._run_auto).
    method: str = "auto"
    # How the search's pick is confirmed before delivery: "voxel" re-verifies
    # it on a finer voxel grid; "tet" on a body-fitted tetrahedral mesh
    # (crosscheck.py), whose reading also calibrates the search's voxel
    # stress so it can step down to the real target; "auto" is "tet" when
    # the cross-check is installed and covers the study, else "voxel".
    confirm: str = "auto"
    # Report the delivered part's safety factor with its walls thinned by the process accuracy
    # (printtolerance.py): a number and a warning, never a pass/fail. None (the default) is "when the
    # delivered part has a tetrahedral reading and the process has a sourced accuracy"; True asks for it
    # and says why where it cannot be read; False leaves it out.
    print_tolerance: bool | None = None
    # Extra fixed fractions to return alongside, for a trade-off gallery.
    outcomes: list[float] = field(default_factory=list)
    # Which passing outcome is delivered: the lightest ("mass"), or for FDM
    # the one a slicer prints fastest ("printTime") or with the least
    # filament, support included ("filament"); see slicer.py.
    minimize: str = "mass"
    # Search this many times from different starting fractions (the goal's
    # volumeFraction times RESTART_STARTS) and deliver the lightest confirmed
    # part. One search settles in the local optimum its start leads to: the
    # same study started at 0.8x and 1.25x delivered 68.7-80.6 g (wall
    # bracket), 140.7-150.1 g (the robot-arm turret). For a final production part;
    # N times the time. See docs/study-format.md.
    restarts: int = 1
    # A safety factor holds against buckling too: the part's linear
    # buckling load factor (verify._buckling) must reach it, as the stress
    # safety factor must. False reports the factor without failing on it.
    buckling: bool = True
    # Travel limits away from the loads: [Clearance]. maxDeflection reads
    # the mean displacement of the loaded nodes, which a load spread over a
    # stiff rim hides: a fan plate read 0.8 mm there while its deck's middle
    # dropped 3.9. A clearance caps the most any node in a region moves (or
    # moves along a direction), "keep this face within d of where it is".
    clearances: list = field(default_factory=list)
    # The most any point of the part may move, in any case (mm): a
    # clearance over the whole part (in `clearances` as "maxDisplacement").
    # The loads' mean (maxDeflection) hides a span that sags between stiff
    # loaded rims; this does not.
    max_displacement: float | None = None


# How the part will be made. Each process sets what the design must respect:
# whether layers make it weaker across them (FDM bonds layer to layer at a
# fraction of the in-plane strength), whether overhangs need control, and
# the smallest feature it holds, and the smallest hole that stays open (unfused
# powder sinters shut in a narrow SLS/MJF hole, resin cures shut in a narrow
# SLA one, a nozzle bridges over a narrow FDM one). Values are typical
# published ranges, chosen conservative; override any of them in the study.
# minFeature is never under Materialize's published minimum wall for the
# process (dfm_reference.PROCESSES: FDM 1.0, SLS/MJF 0.8, SLA/DLP 0.6,
# PolyJet 1.0, LPBF metal 1.0 mm), the DFM reference when a part is printed;
# minHole is loadpath's own (Materialize publishes none). Volumetric is not
# offered on Materialize.
PROCESSES = {
    "fdm": {"interlayer": 0.6, "minFeature": 1.0, "minHole": 2.0, "overhangs": True,
            "note": "filament: layer bonds ~50-70% of in-plane strength; self-supporting at 45 degrees"},
    "sls": {"interlayer": 0.9, "minFeature": 0.8, "minHole": 2.0, "overhangs": False,
            "note": "powder bed (PA12, PA11): nearly isotropic, no supports; leave powder escape holes in closed cavities"},
    "mjf": {"interlayer": 0.95, "minFeature": 0.8, "minHole": 2.0, "overhangs": False,
            "note": "HP Multi Jet Fusion: as SLS, slightly more isotropic"},
    "sla": {"interlayer": 1.0, "minFeature": 0.6, "minHole": 1.0, "overhangs": False,
            "note": "resin vat: isotropic once cured; supports are added by the slicer"},
    "dlp": {"interlayer": 1.0, "minFeature": 0.6, "minHole": 1.0, "overhangs": False,
            "note": "resin vat, whole-layer exposure (DLP/LCD): as SLA; large cross-sections peel hard"},
    "volumetric": {"interlayer": 1.0, "minFeature": 0.3, "minHole": 0.6, "overhangs": False,
                   "note": "volumetric / tomographic resin printing: no layers, no supports"},
    "jetting": {"interlayer": 0.95, "minFeature": 1.0, "minHole": 1.0, "overhangs": False,
                "note": "material jetting (PolyJet): photopolymer droplets cured layer by layer, several materials "
                        "mixed voxel by voxel; gel support everywhere, so no overhang limit; nearly isotropic"},
    "lpbf": {"interlayer": 0.85, "minFeature": 1.0, "minHole": 1.0, "overhangs": True,
             "note": "laser powder-bed fusion metal (AlSi10Mg, Ti64, 316L): strength across layers ~85-90% "
                     "as built; overhangs past 45 degrees need supports, which cannot come out of closed "
                     "channels; bridges only ~2 mm; enclosed powder must drain"},
}


@dataclass
class Process:
    kind: str
    # (axis, sign) or a unit vector the layers stack along, if layered;
    # "auto" until orient.choose_build_direction picks one
    build: Any
    interlayer: float                  # strength across layers / in-plane strength
    min_feature: float                 # mm
    overhangs: bool                    # design self-supporting along `build`
    # stiffness across layers / in-plane (modulus, shear); None = the
    # process default in am._LAYER_STIFFNESS
    ez: float | None = None
    gz: float | None = None
    # what the optimizer designs with: False = isotropic (verification
    # always uses the layered stiffness), True = the physical layered
    # stiffness, "bond" = across-layer terms cut to the bond's strength
    # ratio (am.layered_elasticity). Neither layered option beat isotropic
    # reliably on the motor mount and hook (2026-10-29), so off by default.
    anisotropic: Any = False
    # mm: the smallest powder escape or resin drain hole the part's cavities
    # may rely on (processcheck.RULES default)
    escape_hole: float | None = None
    min_hole: float | None = None      # mm
    # mm: longest unsupported bridge the printer manages (printcheck.BRIDGE_SPAN default)
    bridge_span: float | None = None
    # lattice stiffness as printed over designed: None = the published-test
    # fit (lattice_print.print_factor), a number, or "designed" (1)
    lattice_stiffness: Any = None
    # the layer bond's shear strength / in-plane tensile strength; None =
    # interlayer / sqrt(3) (failure.py)
    interlayer_shear: float | None = None
    # the in-plane direction the printed lines run (unit vector, or None when
    # the raster is mixed or unknown) and the strength across them (the road
    # bond, tension normal to the lines) as a fraction of the along-line
    # strength: None = the layer bond's `interlayer`. Read in verify.py.
    raster: Any = None
    raster_across: float | None = None
    # taken from the material because the study named none (_infer_process)
    inferred: bool = False
    # the study wrote `overhangs` itself (or the old top-level printDirection):
    # true is "it must print without supports", false "print it on supports".
    # Left unsaid, a named build direction says which way the layers lie and
    # nothing about supports, and whether the part is grown self-supporting or
    # printed on supports is decided by what each costs to make
    # (study.run_study, orient.settle_supports), as it is for "auto".
    overhangs_declared: bool = False


def _process(spec) -> Process | None:
    if _no_process(spec):
        return None
    if isinstance(spec, str):
        spec = {"type": spec}
    kind = str(spec.get("type", "")).lower()
    if kind not in PROCESSES:
        raise ValueError(f"process.type must be one of {sorted(PROCESSES)}, got {kind!r}")
    base = PROCESSES[kind]
    from .am import parse_build_direction
    raw_build = spec.get("buildDirection", "+z" if kind in ("fdm", "lpbf") else None)
    build = "auto" if isinstance(raw_build, str) and raw_build.strip().lower() == "auto" \
        else parse_build_direction(raw_build)
    inter = float(spec.get("interlayer", base["interlayer"]))
    if not 0.0 < inter <= 1.0:
        raise ValueError("process.interlayer is a fraction of the in-plane strength, in (0, 1]")
    ish = spec.get("interlayerShear")
    if ish is not None and not 0.0 < float(ish) <= 1.0:
        raise ValueError("process.interlayerShear is the layer bond's shear strength as a fraction of the "
                         "in-plane tensile strength, in (0, 1]")
    raster, raster_across = None, None
    if (spec.get("rasterDirection") is not None or spec.get("rasterAcross") is not None) and kind != "fdm":
        raise ValueError("process.rasterDirection / rasterAcross describe a filament raster: fdm only")
    if spec.get("rasterDirection") is not None:
        rd = parse_build_direction(spec["rasterDirection"])
        from .am import build_vector as _bv
        raster = tuple(float(c) for c in _bv(rd))
        if build not in (None, "auto") and abs(float(np.dot(raster, _bv(build)))) > 0.5:
            raise ValueError("process.rasterDirection is the way the lines run in the layer plane: it cannot "
                             "lie along buildDirection")
    ra = spec.get("rasterAcross")
    if ra is not None:
        if raster is None:
            raise ValueError("process.rasterAcross needs process.rasterDirection (the way the lines run)")
        if not 0.0 < float(ra) <= 1.0:
            raise ValueError("process.rasterAcross is the strength across the printed lines as a fraction of "
                             "the strength along them, in (0, 1]")
        raster_across = float(ra)
    stiff = {}
    for key, name in (("ez", "stiffnessAcrossLayers"), ("gz", "shearAcrossLayers")):
        if spec.get(name) is not None:
            v = float(spec[name])
            if not 0.0 < v <= 1.0:
                raise ValueError(f"process.{name} is a fraction of the in-plane value, in (0, 1]")
            stiff[key] = v
    esc = spec.get("escapeHole")
    if esc is not None and float(esc) <= 0:
        raise ValueError("process.escapeHole is a hole diameter in mm, > 0")
    span = spec.get("bridgeSpan")
    if span is not None and float(span) <= 0:
        raise ValueError("process.bridgeSpan is the longest bridge the printer prints cleanly, in mm, > 0")
    lat_k = spec.get("latticeStiffness")
    if lat_k is not None:
        if isinstance(lat_k, str):
            if lat_k.strip().lower() not in ("designed", "as-printed"):
                raise ValueError('process.latticeStiffness is a factor in (0, 1.5], "as-printed" or "designed"')
            lat_k = None if lat_k.strip().lower() == "as-printed" else "designed"
        elif not 0.0 < float(lat_k) <= 1.5:
            raise ValueError("process.latticeStiffness is the printed lattice's stiffness over the designed "
                             "geometry's, in (0, 1.5]")
        else:
            lat_k = float(lat_k)
    return Process(kind, build, inter, float(spec.get("minFeature", base["minFeature"])),
                   bool(spec.get("overhangs", base["overhangs"])),
                   anisotropic=_anisotropic(spec.get("anisotropic", False)),
                   escape_hole=float(esc) if esc is not None else None,
                   min_hole=float(spec.get("minHole", base["minHole"])),
                   bridge_span=float(span) if span is not None else None, lattice_stiffness=lat_k,
                   interlayer_shear=float(ish) if ish is not None else None,
                   raster=raster, raster_across=raster_across,
                   overhangs_declared="overhangs" in spec, **stiff)


def _drains(spec, process):
    """`drains`: "auto" (default; powder and resin processes and LPBF), true,
    false, or an object of escape.EscapeOptions keys. Resolved to an
    EscapeOptions, or None when off."""
    from .drains import drains_wanted
    from .escape import EscapeOptions

    if spec in ("auto", None):
        return EscapeOptions.for_process(process) if drains_wanted("auto", process) else None
    if not drains_wanted(spec, process):
        return None
    return EscapeOptions.from_spec(spec if isinstance(spec, dict) else {}, process)


def _card_process(process, mat, spec):
    """A library card that measured across-layer strength and stiffness on
    the study's process (material_library.py) sets the process's factors,
    unless the study sets its own; a calibrated card then overrides both.
    A card's minimum wall (a thin flexible TPU skin) raises the process's,
    unless the study sets process.minFeature."""
    if process is None:
        return process
    spec = spec if isinstance(spec, dict) else {}
    mw = getattr(mat, "min_wall", None)
    if mw is not None and "minFeature" not in spec and mw > process.min_feature:
        process.min_feature = float(mw)
    if not mat.measured or mat.measured != process.kind:
        return process
    inter, ez = mat.across_layers()
    if inter is not None and "interlayer" not in spec:
        process.interlayer = inter
    if ez is not None and "stiffnessAcrossLayers" not in spec:
        process.ez = ez
    return process


def _calibrated_process(process, mat_in, spec):
    """A calibrated card (calibration.py) measured its printer's across-layer
    strength and stiffness: use them unless the study sets its own."""
    if process is None or not isinstance(mat_in, str):
        return process
    from .calibration import load_card
    card = load_card(mat_in)
    cp = (card or {}).get("process") or {}
    if cp.get("type") != process.kind:
        return process
    spec = spec or {}
    if "interlayer" not in spec and cp.get("interlayer"):
        process.interlayer = float(cp["interlayer"])
    if "stiffnessAcrossLayers" not in spec and cp.get("stiffnessAcrossLayers"):
        process.ez = float(cp["stiffnessAcrossLayers"])
    # the gyroid coupon measured this printer's lattice against the model
    lat = (card or {}).get("lattice") or {}
    if "latticeStiffness" not in spec and lat.get("stiffnessFactor"):
        process.lattice_stiffness = float(lat["stiffnessFactor"])
    return process


_BUILD_SIM_KEYS = {"layer": "layer", "plate": "plate", "scale": "scale", "release": "release",
                   "bedTemperature": "bed", "chamberTemperature": "chamber", "bedStiffness": "bed_stiffness",
                   "relax": "relax", "recoaterGap": "recoater_gap", "plateCells": "plate_cells",
                   "bedAdhesion": "bed_adhesion", "printLayer": "print_layer", "brim": "brim"}


def _build_sim(spec, process, material):
    """`buildSim`: true or options -> {"setup": buildsim.BuildSetup,
    "compensate": bool, "cells": int}; None when absent or false."""
    if spec is None or spec is False:
        return None
    if spec is True:
        spec = {}
    kind = process.kind if process is not None else None
    if kind not in ("lpbf", "fdm", "sls", "mjf"):
        raise ValueError("buildSim simulates lpbf, fdm, sls or mjf builds: give process.type")
    from .buildsim import BuildSetup
    kw = {v: spec[k] for k, v in _BUILD_SIM_KEYS.items() if k in spec}
    if "strain" in spec:
        kw["strain"] = tuple(float(x) for x in spec["strain"])
    if kw.get("release", "full") not in ("full", "none"):
        raise ValueError("buildSim.release is 'full' (off the plate) or 'none' (as built, on it)")
    mat = material if isinstance(material, str) else "pla"
    setup = BuildSetup(process="sls" if kind == "mjf" else kind, material=mat, **kw)
    warp = float(spec.get("warpWeight", 0.0))
    if warp < 0:
        raise ValueError("buildSim.warpWeight is a weight >= 0 (0: verify only)")
    lim_d = float(spec["maxDistortion"]) if spec.get("maxDistortion") is not None else None
    lim_l = float(spec["maxRecoaterLift"]) if spec.get("maxRecoaterLift") is not None else None
    for name, v in (("maxDistortion", lim_d), ("maxRecoaterLift", lim_l)):
        if v is not None and v <= 0:
            raise ValueError(f"buildSim.{name} is a limit in mm > 0")
    if warp > 0 or lim_d is not None or lim_l is not None:
        what = "warpWeight" if warp > 0 else "maxDistortion / maxRecoaterLift"
        if kind not in ("lpbf", "fdm"):
            raise ValueError(f"buildSim.{what} designs against a layer-by-layer build: process lpbf or fdm")
        if process.build == "auto" or process.build is None or len(process.build) != 2:
            raise ValueError(f"buildSim.{what} needs process.buildDirection along a grid axis "
                             "('+z', '-y', ...), not 'auto' or a tilted vector")
    coarsen = spec.get("warpCoarsen")
    ps = spec.get("printSetup")
    if ps is True:
        ps = {}
    if ps:
        if kind != "fdm":
            raise ValueError("buildSim.printSetup searches FDM print setups: process fdm")
        ps = {"materials": ps.get("materials"), "builds": ps.get("orientations"), "beds": ps.get("bedTemperatures"),
              "brims": tuple(float(b) for b in ps.get("brims", (0.0, 5.0))), "max_bed": float(ps.get("maxBed", 110.0)),
              "reoptimize": bool(ps.get("reoptimize", True))}
    return {"printSetup": ps or None, "setup": setup, "compensate": bool(spec.get("compensate", False)),
            "cells": int(spec.get("cells", 60_000)), "iterations": int(spec.get("iterations", 2)),
            "warpWeight": warp, "warpLayer": float(spec["warpLayer"]) if spec.get("warpLayer") else None,
            "maxDistortion": lim_d, "maxRecoaterLift": lim_l,
            "warpCoarsen": int(coarsen) if coarsen is not None else None,
            "warpInOptimizer": bool(spec.get("warpInOptimizer", kind != "fdm"))}


def _slicer(spec, process, base_dir, goal):
    """slicer.SlicerOptions for FDM studies (None otherwise)."""
    from .slicer import SlicerOptions

    if spec is not None and (process is None or process.kind != "fdm"):
        raise ValueError("slicer is for FDM studies: give process {\"type\": \"fdm\"}")
    if goal.minimize != "mass" and (process is None or process.kind != "fdm"):
        raise ValueError(f"goal.minimize {goal.minimize!r} slices the part: it needs process fdm")
    if process is None or process.kind != "fdm":
        return None
    opts = SlicerOptions.from_spec(spec, base_dir)
    if goal.minimize != "mass" and opts.enabled is False:
        raise ValueError(f"goal.minimize {goal.minimize!r} needs the slicer: drop slicer.enabled false")
    if opts.grade is not None:
        from .infill import GradeOptions

        GradeOptions.from_spec(opts.grade, goal.safety_factor)     # validate now, not after the solve
    return opts


def _anisotropic(v):
    if v in (True, False, "bond"):
        return v
    if v in ("physical", "true"):
        return True
    raise ValueError("process.anisotropic is false, true (physical layered stiffness) or \"bond\"")


@dataclass
class Thermal:
    """A study's `thermal` block (see thermal.study_heat): temperatures in C,
    heat in W, convection in W/(m^2 K); each target is (region id, shape)."""
    ambient: float = 25.0
    stress_free: float | None = None          # None: ambient
    temperatures: list = field(default_factory=list)   # (region, shape, C)
    heat: list = field(default_factory=list)           # (region, shape, W, "surface" | "volume")
    convection: list = field(default_factory=list)     # (region, shape, h, fluid C | None)
    conductivity: float | None = None         # W/(m K); None: the material card's
    expansion: Any = True                     # True (card), 1/K, or False
    soften: bool = True
    specific_heat: float | None = None        # J/(kg K); None: the material card's
    cycle: Any = None                         # thermal.Cycle: heat switched on and off, or None (steady)
    # convection.NaturalConvection: still air, the coefficient solved per
    # face from its own temperature (thermal.StudyHeat); None: as listed
    natural: Any = None

    @property
    def t_ref(self):
        return self.ambient if self.stress_free is None else self.stress_free


# W/(m^2 K): where a still-air solve starts before it has temperatures to
# read its own coefficient from (convection.py)
STILL_AIR = 8.0


def _thermal(t, base_dir) -> Thermal | None:
    if t is None:
        return None
    if not isinstance(t, dict):
        raise ValueError("thermal must be an object: {ambient, temperatures, heat, convection, ...}")

    def num(v, label, positive=False):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or (positive and v <= 0):
            raise ValueError(f"{label} must be a {'positive ' if positive else ''}number")
        return float(v)

    out = Thermal(ambient=num(t.get("ambient", 25.0), "thermal.ambient"))
    if t.get("stressFree") is not None:
        out.stress_free = num(t["stressFree"], "thermal.stressFree")
    for i, it in enumerate(t.get("temperatures") or []):
        label = f"thermal.temperatures[{i}]"
        region, shape = _target(it, label, base_dir)
        out.temperatures.append((region, shape, num(it.get("t"), f"{label}.t (C)")))
    for i, it in enumerate(t.get("heat") or []):
        label = f"thermal.heat[{i}]"
        region, shape = _target(it, label, base_dir)
        spread = it.get("spread", "surface")
        if spread not in ("surface", "volume"):
            raise ValueError(f"{label}.spread must be 'surface' or 'volume'")
        out.heat.append((region, shape, num(it.get("watts"), f"{label}.watts", True), spread))
    conv = t.get("convection", "natural")
    if isinstance(conv, str) or (isinstance(conv, dict) and conv.get("type") == "natural"):
        # still air: the coefficient is not an input but a result of the
        # surface's temperature, direction and surroundings
        from .am import build_vector, parse_build_direction
        from .convection import NaturalConvection

        if isinstance(conv, str) and conv.strip().lower() != "natural":
            raise ValueError('thermal.convection is "natural", a coefficient in W/(m² K) or a list of '
                             "{h, region|shape, fluid}")
        opts = conv if isinstance(conv, dict) else {}
        bad = set(opts) - {"type", "emissivity", "up", "pressure"}
        if bad:
            raise ValueError(f"thermal.convection (natural): unknown key(s) {sorted(bad)}; it takes emissivity, "
                             "up and pressure")
        em = opts.get("emissivity")
        if em is not None and not 0.0 < num(em, "thermal.convection.emissivity") <= 1.0:
            raise ValueError("thermal.convection.emissivity is in (0, 1]")
        try:
            up = build_vector(parse_build_direction(opts.get("up", "+z")))
        except (ValueError, TypeError):
            raise ValueError("thermal.convection.up is the direction opposing gravity: '+z', '-y', ... or "
                             "[x, y, z]") from None
        out.natural = NaturalConvection(None if em is None else float(em),
                                        tuple(float(v) for v in up / np.linalg.norm(up)),
                                        num(opts.get("pressure", 1.01325), "thermal.convection.pressure (bar)", True))
        conv = STILL_AIR
    if isinstance(conv, (int, float)) and not isinstance(conv, bool):
        conv = [{"h": conv}]
    if not isinstance(conv, list):
        raise ValueError('thermal.convection is "natural", a coefficient in W/(m² K) or a list of '
                         "{h, region|shape, fluid}")
    for i, it in enumerate(conv):
        label = f"thermal.convection[{i}]"
        h = num(it.get("h"), f"{label}.h (W/(m² K))")
        if h < 0:
            raise ValueError(f"{label}.h must be >= 0")
        region, shape = _target(it, label, base_dir) if ("region" in it or "shape" in it) else (None, None)
        fluid = num(it["fluid"], f"{label}.fluid (C)") if it.get("fluid") is not None else None
        out.convection.append((region, shape, h, fluid))
    if t.get("conductivity") is not None:
        out.conductivity = num(t["conductivity"], "thermal.conductivity", True)
    e = t.get("expansion", True)
    if not isinstance(e, bool):
        e = num(e, "thermal.expansion (1/K, or true/false)")
        if e < 0:
            raise ValueError("thermal.expansion must be >= 0")
    out.expansion = e
    out.soften = bool(t.get("soften", True))
    if t.get("specificHeat") is not None:
        out.specific_heat = num(t["specificHeat"], "thermal.specificHeat (J/(kg K))", True)
    cy = t.get("cycle")
    if cy is not None:
        from .thermal import Cycle

        if not isinstance(cy, dict):
            raise ValueError("thermal.cycle is {period, on, cycles}: seconds per cycle, seconds the heat is on")
        period = num(cy.get("period"), "thermal.cycle.period (s)", True)
        on = num(cy.get("on"), "thermal.cycle.on (s the heat is on each period)", True)
        if on >= period:
            raise ValueError("thermal.cycle.on must be shorter than the period (for heat on all the time, "
                             "leave cycle out)")
        if not out.heat:
            raise ValueError("thermal.cycle switches the heat inputs on and off: give thermal.heat")
        n = cy.get("cycles")
        if n is not None:
            n = num(n, "thermal.cycle.cycles (over the part's life)", True)
        steps = cy.get("steps", 48)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 8:
            raise ValueError("thermal.cycle.steps is a whole number of time steps per period, at least 8")
        fw = cy.get("fatigueWeight", 0.0)
        fw = num(fw, "thermal.cycle.fatigueWeight")
        if fw < 0:
            raise ValueError("thermal.cycle.fatigueWeight must be >= 0")
        if fw > 0 and out.expansion is False:
            raise ValueError("thermal.cycle.fatigueWeight needs expansion: without it the swing carries no stress")
        fsf = cy.get("fatigueSafetyFactor")
        if fsf is not None:
            fsf = num(fsf, "thermal.cycle.fatigueSafetyFactor", True)
            if n is None:
                raise ValueError("thermal.cycle.fatigueSafetyFactor needs cycles: the fatigue strength it holds "
                                 "the swing under is the one at that many cycles")
            if out.expansion is False:
                raise ValueError("thermal.cycle.fatigueSafetyFactor needs expansion: without it the swing "
                                 "carries no stress")
            if fw > 0:
                raise ValueError("thermal.cycle: give fatigueWeight (objective) or fatigueSafetyFactor "
                                 "(constraint), not both")
        out.cycle = Cycle(period, on, n, steps, fw, fsf)
    if not out.temperatures and not any(h > 0 for *_, h, _ in out.convection):
        raise ValueError("thermal needs a way for heat out: a fixed temperature (temperatures) or convection")
    # a part that just runs warm (inside a 55 C enclosure): ambient alone,
    # every cell at it, softened for it; with no heat and no fixed
    # temperature it is that or nothing
    if not out.temperatures and not out.heat and out.t_ref == out.ambient \
            and (not out.soften or abs(out.ambient - 25.0) < 1.0):
        raise ValueError("thermal has nothing to do: no heat input, no fixed temperature, the stress-free "
                         "temperature is the ambient, and the ambient is room temperature (for a part that "
                         "runs warm, set ambient to its service temperature)")
    return out


@dataclass
class Study:
    name: str
    design_space: list[Shape]
    preserve: list[Region]
    keep_out: list[Region]
    supports: list[Support]
    load_cases: list[LoadCase]
    material: Material
    goal: Goal
    min_member: float | None
    symmetry: list[str]
    pitch: float | None
    max_elements: int
    max_iterations: int = 120
    # m/s², applied to the part's own mass in every load case.
    gravity: np.ndarray | None = None
    # Build direction for overhang control, as (axis, sign); see am.py.
    print_direction: Any = None
    # Heat in the part (spec.Thermal), applied in every load case, or None.
    thermal: Any = None
    # 2.5D manufacturing: the part is a profile extruded along this axis
    # (0, 1, 2), i.e. cut from plate by waterjet, laser or a 2.5-axis mill.
    extrusion: int | None = None
    # Milling or casting access (manufacture.Access), a circular pattern
    # (manufacture.Pattern), and the thickest member allowed (mm).
    access: Any = None
    # casting with a process: the pour to solve on the delivered part
    # (manufacture.parse_foundry), or None
    foundry: Any = None
    # casting.feed: "auto" or the shapes the riser or gate joins; the optimizer then keeps every
    # region freezing toward it (castfeed.py). None: the pour is only reported
    cast_feed: Any = None
    pattern: Any = None
    max_member: float | None = None
    # Every material to try (a list in the study); `material` is the first.
    materials: list = field(default_factory=list)
    # How it is made (spec.PROCESSES): layer weakness, overhangs, min feature.
    process: Process | None = None
    # (region id, thickness mm) of every wall and skin pinned solid
    shells: list = field(default_factory=list)
    # fatigue / creep settings (durability.Durability), and each fastener's
    # preload and head bearing area for the relaxation check
    durability: Any = None
    joints: list = field(default_factory=list)
    # each fastener's size, axis, grade and thread (jointcap.py)
    fastener_info: list = field(default_factory=list)
    # bought members the part is built round (stock.Member): tubes, rods, plates
    stock: list = field(default_factory=list)
    # FDM: slicer.SlicerOptions (print time, filament, support per outcome;
    # graded infill); None for other processes
    slicer: Any = None
    # Smallest hole (mm) the optimizer may leave, or None: see simp.SimpOptions.dilate.
    min_hole: float | None = None
    # Escape holes into sealed voids: "auto" (powder and resin processes),
    # True, False, or an escape.EscapeOptions; see escape.py.
    drains: Any = "auto"
    # multimat.MultiMaterial: the optimizer places several materials
    multi_material: Any = None
    # Build-process simulation of the delivered part (buildsim.py): a
    # buildsim.BuildSetup plus {"compensate": bool, "cells": int}, or None
    build_sim: Any = None
    # fits.py rows: each fitted bore (bearing seat, pin, bolt hole) with the
    # hole drawn for the process and the window it must print to
    fits: list = field(default_factory=list)
    # natural frequency floor and carried masses (Vibration), or None
    vibration: Any = None
    # an axis to keep the inertia down about (MassProperties), or None
    mass_properties: Any = None
    # rotors whose streams the part sits in (Aero), or None
    aero: Any = None
    # inertiaRelief.masses: what the free part carries, [(region id or None,
    # shape or None, kg)]. A drone frame's motors and battery outweigh it,
    # so they, not the frame, take most of the thrust's inertia.
    inertia_masses: list = field(default_factory=list)
    # ... and those given with their centre (`at`): rigid bodies, [(region,
    # shape, kg, at (3,), inertia about the centre (3,) or (3, 3) kg mm^2)]
    inertia_bodies: list = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)
    # the skin's openings a plug comes in by with no part of the study in them
    # (portshape.plug_reach): what is known of how far
    ports: list = field(default_factory=list)
    # where the study's relative mesh paths start (blocks read later:
    # switch.output.bearsOn, switch.clearance, skin.openings)
    base_dir: str | None = None

    @property
    def length_scale(self) -> float:
        """The member size the density filter enforces (mm): minMember, else
        DEFAULT_MIN_MEMBER. A grid fine enough to resolve a sub-millimetre
        sheet would otherwise build one (the 845k-cell arm link with no
        minMember came out a 1 mm skin sealed round its cable channel)."""
        return float(self.min_member) if self.min_member else DEFAULT_MIN_MEMBER

    # the part is held in one piece (onepiece.py): switched on by the search
    # when a run comes out in pieces on separate supports
    one_piece_held: bool = False

    @property
    def one_piece(self) -> bool:
        """The part is held in one piece in the optimizer (study `onePiece`,
        or switched on by the search once a run came out in pieces)."""
        return bool((self.raw or {}).get("onePiece")) or self.one_piece_held

    @property
    def inertia_relief(self) -> bool:
        """No supports: the part floats free and its own inertia balances
        the loads (study `inertiaRelief`)."""
        return bool((self.raw or {}).get("inertiaRelief"))

    @property
    def balanced(self) -> bool:
        """The cases are written in balance (`inertiaRelief.balanced`): what one leaves over is an error past what a grid or
        a mesh makes of its loads (balance.at_rest)."""
        relief = (self.raw or {}).get("inertiaRelief")
        return bool(isinstance(relief, dict) and relief.get("balanced"))

    # impact cases' loads scaled to the coupled peak force while a part is
    # verified ({case name: factor on the loads as written}; verify_part)
    impact_scale: dict = field(default_factory=dict)

    def case_factor(self, name: str) -> float:
        """How much a case's safety factor counts for against the goal's:
        goal / the case's own (loadCases[].safetyFactor), 1 without one. A
        case's reading times this is what the search compares to the goal
        (a crash at SF 1.3 with its own 1.25 counts as 2.08 against a goal
        of 2). Cases a load of unknown plane split (`case@angle`) take the
        written case's."""
        g = self.goal.safety_factor
        base = str(name).split("@")[0]
        for c in self.load_cases:
            if (c.name == name or c.name == base) and c.safety_factor and g:
                return float(g) / float(c.safety_factor)
        return 1.0

    @property
    def carried_mass(self) -> float:
        """kg the free part carries (inertiaRelief.masses)."""
        return float(sum(kg for _, _, kg in self.inertia_masses) + sum(b[2] for b in self.inertia_bodies))

    @property
    def self_equilibrated(self) -> bool:
        """No supports: every load is a pressure, or the cases balance, held by pressure.stabilize. (A cooling block alone needs
        no hold; the load cases of a warm part that nothing holds do)"""
        raw = self.raw or {}
        return not self.supports and not raw.get("feel") and (not raw.get("cooling") or self.inertia_relief)

    def elastic(self, material: Material | None = None, design: bool = False):
        """What the solver takes for `nu`: the material's Poisson's ratio, or
        a fem.Layered when the process builds in layers (am.layered_elasticity).
        design=True is the optimizer's surrogate stiffness."""
        from .am import layered_elasticity

        mat = material or self.material
        if self.process is None or (design and not self.process.anisotropic):
            return mat.nu
        return layered_elasticity(mat.nu, self.process, design=design and self.process.anisotropic == "bond")

    def region_shape(self, region_id: str) -> tuple[Shape, str]:
        for r in self.preserve:
            if r.id == region_id:
                return r.shape, "preserve"
        for r in self.keep_out:
            if r.id == region_id:
                return r.shape, "keepOut"
        known = [r.id for r in self.preserve] + [r.id for r in self.keep_out]
        raise ValueError(f"unknown region {region_id!r}; known regions: {known}")

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        los, his = [], []
        # (a bought member is part of what is analysed: the grid reaches as far as it does)
        for s in self.design_space + [r.shape for r in self.preserve] + [m.fe_shape() for m in self.stock]:
            lo, hi = s.bounds()
            los.append(lo)
            his.append(hi)
        return np.min(los, axis=0), np.max(his, axis=0)


def _stock(d):
    """The study's bought members (stock.Member), from the record
    stock.expand_stock left in the raw."""
    if not d.get("_stock"):
        return []
    from .stock import parse_stock
    return parse_stock(d["_stock"], d.get("_stockPrinted", "pla"), None, float(d.get("_stockMember", 1.4)))


def _open_hole(rid, preserve, keep_out, label) -> None:
    """Refuse a pin, or what fills a socket, in a hole the drawn material fills: a keep-out that does not cut
    (bore: false) inside a preserved shape leaves it solid, and the part was held by the walls of a hole it does not
    have. The robot turret's four dowels were drawn that way (bore: false taken to mean a blind hole)."""
    hole = next((k for k in keep_out if k.id == rid), None)
    if hole is None or hole.cuts:
        return
    lo, hi = hole.shape.bounds()
    p = np.stack(np.meshgrid(*(a + (b - a) * (np.arange(16) + 0.5) / 16 for a, b in zip(lo, hi)), indexing="ij"),
                 -1).reshape(-1, 3)
    p = p[hole.shape.sdf(p) < 0]
    solid = np.zeros(len(p), bool)
    for r in preserve:
        solid |= r.shape.sdf(p) < 0
    for k in keep_out:
        if k.cuts:
            solid &= ~(k.shape.sdf(p) < 0)
    if len(p) and solid.mean() > 0.5:    # most of the hole is not there
        raise ValueError(f"{label}: keepOut {rid!r} has bore: false, so it does not cut the preserved material it is in "
                         f"and {100 * solid.mean():.0f}% of the hole comes out solid. Set cutsPreserve: true on it (a "
                         "blind hole: open, and not checked for its closed end), or leave bore out for a through hole")


def cuts_of(study, region) -> list:
    """The keep-outs that cut preserved `region` out of the part: every
    cutting keep-out (Region.cuts), but for the skin only the bores."""
    return [k for k in study.keep_out if getattr(k, "cuts", True)
            and (region.id != "skin" or getattr(k, "bore", True))]


def _cast_feed(casting, base_dir):
    if not isinstance(casting, dict) or casting.get("feed") is None:
        return None
    if casting.get("process") is None:
        raise ValueError("casting.feed needs casting.process (and alloy): they set how the part freezes")
    feed = casting["feed"]
    if feed == "auto":
        return "auto"
    items = feed if isinstance(feed, list) else [feed]
    return [shape_from_spec(s, base_dir) for s in items]


def _regions(items, label, base_dir, bounds=None):
    out, seen = [], set()
    for i, item in enumerate(items or []):
        if not isinstance(item, dict) or "shape" not in item:
            raise ValueError(f"{label}[{i}] must be {{'id', 'shape'}}")
        rid = str(item.get("id") or f"{label}-{i}")
        if rid in seen:
            raise ValueError(f"duplicate {label} id {rid!r}")
        seen.add(rid)
        wall = item.get("wall")
        if wall is not None and not (isinstance(wall, (int, float)) and wall > 0):
            raise ValueError(f"{label}[{i}].wall is a thickness in mm (> 0)")
        shape = shape_from_spec(item["shape"], base_dir)
        body = None
        if item.get("body"):
            if label != "keepOut":
                raise ValueError(f"{label}[{i}].body: only a keep-out is a part's body")
            if isinstance(shape, MeshShape) and (whole := unfolded(shape.mesh)) is not shape.mesh:
                shape = MeshShape(whole, path=shape.path)     # what it cuts is cut by a solid, not by a fold (#189)
            body = shape
            if item.get("crushes") is not None:
                # what it presses flat as it goes in and then stands against: ribs drawn a little into it on purpose (capture.crush_ribs)
                body = Boolean("subtract", [shape, shape_from_spec(item["crushes"], base_dir)])
        if item.get("insertFrom") is not None:
            if label != "keepOut":
                raise ValueError(f"{label}[{i}].insertFrom: only a keep-out has an assembly path")
            if bounds is None:
                raise ValueError(f"{label}[{i}].insertFrom needs the design space")
            shape = _assembly_path(shape, item["insertFrom"], bounds, f"{label}[{i}].insertFrom")
            if item.get("springs") is not None:
                # a clip's tooth bends aside as the part goes in and comes back over it: it stands in the way in on
                # purpose, and cut by it the finished part was held by nothing (a speaker's amplifier, #196)
                shape = Boolean("subtract", [shape, shape_from_spec(item["springs"], base_dir)])
            if item.get("crushes") is not None:
                shape = Boolean("subtract", [shape, shape_from_spec(item["crushes"], base_dir)])
        bore = bool(item.get("bore", True)) and item.get("insertFrom") is None
        cuts = bool(item.get("bore", True)) or item.get("insertFrom") is not None
        out.append(Region(rid, shape, bore, float(wall) if wall is not None else None,
                          bool(item.get("cutsPreserve", cuts)), cuts_declared=item.get("cutsPreserve") is True,
                          body=body, blend=float(item["blend"]) if item.get("blend") else None))
    return out


def _retention(rt, i, min_member, design_space, clip, taken, keep_out):
    """A cage round an object that must stay put: `retain[i]` is {object,
    open, wall?, clearance?, id?}. The object (the wire a hook holds, the
    rope in a cleat) is what the part must keep from escaping, through every
    way but the `open` ones it is put in by. The wall that keeps it is the
    material of a shell round it (`wall` thick, set off by `clearance`), minus
    the space the object sweeps through along each opening: pinned solid, so
    the optimizer designs what carries the load and cannot open the lip.
    Not a load: the lip is function. The object is a keep-out too."""
    from .shapes import Shell, Union, grow, sweep

    if not isinstance(rt, dict) or rt.get("object") is None:
        raise ValueError(f"retain[{i}] is {{'object': shape, 'open': [directions]}}")
    rid = str(rt.get("id") or f"retain-{i}")
    if rid in taken:
        raise ValueError(f"region id {rid!r} is taken; retain[{i}] names its cage")
    obj = shape_from_spec(rt["object"], None)
    opens = rt.get("open")
    if isinstance(opens, (str, dict)) or (isinstance(opens, (list, tuple)) and len(opens) == 3
                                          and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                  for v in opens)):
        opens = [opens]
    wall = rt.get("wall", min_member)
    if wall is None or not (isinstance(wall, (int, float)) and wall > 0):
        raise ValueError(f"retain[{i}].wall: the thickness of the cage in mm (> 0), or set minMember")
    clr = float(rt.get("clearance", 0.0))
    if clr < 0:
        raise ValueError(f"retain[{i}].clearance is mm (>= 0)")
    lo = np.min([x.bounds()[0] for x in design_space], axis=0)
    hi = np.max([x.bounds()[1] for x in design_space], axis=0)
    far = float(np.linalg.norm(hi - lo)) + 1.0
    gate = grow(obj, clr)
    cut = []
    for j, side in enumerate(opens or []):
        d = _leg_direction(side, f"retain[{i}].open[{j}]")
        cut.append(sweep(gate, d, far))
    ring = Shell(grow(obj, clr + float(wall)), gate, clip)
    shape = Boolean("subtract", [ring] + cut) if cut else ring
    if not any(r.id == rid for r in keep_out) and rt.get("keepOut", True):
        keep_out.append(Region(f"{rid}-object", obj, True, None, False))
    return Region(rid, shape)


def _cut_by_bodies(preserve, keep_out):
    """Each preserve less the real parts' bodies it overlaps (Region.body):
    what is drawn seats on a part, never inside it. Bounds first, then the
    exact overlap, so a preserve that only comes near a part is left as it
    is (its shape object unchanged)."""
    bodies = [(k.body, *k.body.bounds()) for k in keep_out if k.body is not None]
    if not bodies:
        return
    for r in preserve:
        lo, hi = r.shape.bounds()
        near = [b for b, blo, bhi in bodies if np.all(blo < hi) and np.all(bhi > lo)]
        if not near:
            continue
        from .sharp import exact_manifold
        pm = exact_manifold(r.shape)
        hit = [b for b in near if (pm ^ exact_manifold(b)).volume() > 1e-6]
        if hit:
            r.uncut = r.shape
            r.shape = Boolean("subtract", [r.shape, *hit])


def _assembly_path(shape, side, bounds, label):
    """A keep-out swept out of the design space toward `side` (an axis like
    '-z', or a vector): the way the component (or a tool) comes in.

    Or a path of legs, as the component leaves its place: [{toward, length},
    ..., {toward}], each leg an axis or vector, every one but the last with
    a length (mm); the last goes on out of the design space unless it has a
    length too (an opening's mouth, swept a skin's depth inward). A board whose
    end sits in a slot in the wall slides back out of it, then drops out
    through the opening: [{"toward": "-y", "length": 3.5}, "-z"]."""
    from .shapes import TurnSweep, Union, posed, sweep

    # a vector ([x, y, z], as shells.apply_split writes for a tilted
    # parting line) is one straight way out, not a path of three legs
    is_vec = (isinstance(side, (list, tuple)) and len(side) == 3
              and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in side))
    if isinstance(side, list) and not is_vec:
        if not side:
            raise ValueError(f"{label}: an empty path")
        parts, cur, at, R = [], shape, np.zeros(3), np.eye(3)
        for j, leg in enumerate(side):
            leg = {"toward": leg} if not isinstance(leg, dict) else leg
            last = j == len(side) - 1
            if "turn" in leg:
                # a turn about a line: {turn: degrees, about: axis, at: [x, y, z], along?: mm}
                if not isinstance(leg["turn"], (int, float)) or not leg["turn"] or abs(leg["turn"]) > 180:
                    raise ValueError(f"{label}[{j}].turn: degrees about the axis (not 0, at most 180 either way)")
                if leg.get("about") is None or leg.get("at") is None:
                    raise ValueError(f"{label}[{j}]: a turn needs about (an axis) and at (a point on its line)")
                a = _leg_direction(leg["about"], f"{label}[{j}].about")
                p0 = np.asarray(leg["at"], float)
                if p0.shape != (3,):
                    raise ValueError(f"{label}[{j}].at: a point [x, y, z] on the turn's axis")
                ts = TurnSweep(cur, a, p0, float(leg["turn"]), float(leg.get("along") or 0.0))
                parts.append(ts)
                Q, t = ts.pose(1.0)
                R, at = Q @ R, Q @ at + t
                cur = posed(shape, R, at)
                continue
            if "toward" not in leg:
                raise ValueError(f"{label}[{j}] is {{toward, length}}, an axis, or a turn {{turn, about, at}}")
            if last and leg.get("length") is None:
                parts.append(_assembly_path(cur, leg["toward"], bounds, f"{label}[{j}]"))
                break
            if not isinstance(leg.get("length"), (int, float)) or leg["length"] <= 0:
                raise ValueError(f"{label}[{j}].length: mm along this leg (> 0); only the last leg may have none")
            d = _leg_direction(leg["toward"], f"{label}[{j}]")
            parts.append(sweep(cur, d, float(leg["length"])))
            at = at + float(leg["length"]) * d
            cur = posed(shape, R, at)
        return Union(parts)
    d = _leg_direction(side, label)
    lo, hi = bounds
    slo, shi = shape.bounds()

    def corners(a, b):
        return np.array([[x, y, z] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])])

    length = float((corners(lo, hi) @ d).max() - (corners(slo, shi) @ d).min()) + 1.0
    return sweep(shape, d, max(length, 0.0))


def _leg_direction(side, label):
    if isinstance(side, str):
        key = side.strip().lower()
        key = key if key[:1] in "+-" else "+" + key
        if key not in _FACES:
            raise ValueError(f"{label} is a side like '-z' or a vector, got {side!r}")
        a, sg = _FACES[key]
        d = np.zeros(3)
        d[a] = sg
    else:
        d = np.asarray(side, float)
        if d.shape != (3,) or not np.linalg.norm(d) > 0:
            raise ValueError(f"{label} is a side like '-z' or a nonzero vector [x, y, z]")
        d = d / np.linalg.norm(d)
    return d


_FACES = {f"{s}{a}": (i, 1 if s == "+" else -1) for i, a in enumerate("xyz") for s in "+-"}


def _skin(v, design, base_dir=None):
    """Top-level `skin`: a thickness (mm) or {thickness, open: ['-z', ..],
    openings: [{shape, inward?, depth?}], of?}. Returns (thickness, the
    skin shape). `of` (a shape, or a list as designSpace) is the exterior
    the skin lines when the design space is only part of it: a split
    half's skin follows the whole exterior and stops at the cut.

    `openings` are where the exterior opens into the interior (an
    underside a flap closes, a port). The exterior's solid ends at an
    opening's inner end, so the skin would line that end too: a membrane a
    skin thick across the cavity behind it (the touch microphone's first
    study had one, 0.4 mm thick, across its board bay). The skin is not
    kept inside an opening, swept `depth` mm `inward` when given."""
    return _skin_and_rooms(v, design, base_dir)[:2]


def _skin_and_rooms(v, design, base_dir=None):
    """(_skin's thickness, its shape, per opening the room nothing may be grown in, and the exterior it lines).

    The room of an opening is the cut it makes, as deep as it is drawn: what comes through it (a plug, a cap, air, light)
    meets material there wherever it came from. Only the skin was taken off, so a searched interior grew back across a USB-C
    port and two of five vents just behind the wall (#283). One with no `depth` is no way through, only what comes off the skin
    (the bead round a port), so its room ends where the skin does: behind it a wall may stand, as in skinribs. What the study
    draws in an opening (a flap's rail, a lip, a mount) stays: a designer put it there."""
    from .shapes import Shell, Union, shrink

    if isinstance(v, (int, float)):
        v = {"thickness": v}
    if not isinstance(v, dict):
        raise ValueError("skin is a thickness in mm, or {thickness, open: ['-z', ...]}")
    t = v.get("thickness")
    if not isinstance(t, (int, float)) or t <= 0:
        raise ValueError("skin.thickness is the wall in mm (> 0)")
    faces = []
    for f in v.get("open") or []:
        key = str(f).strip().lower()
        key = key if key[:1] in "+-" else "+" + key
        if key not in _FACES:
            raise ValueError(f"skin.open entries are design-space faces like '-z' or '+x', got {f!r}")
        faces.append(_FACES[key])
    ds = design[0] if len(design) == 1 else Union(design)
    part = ds
    if v.get("of") is not None:
        # the design space is part of a larger exterior (a split half): the
        # skin lines that exterior and stops where the design space does,
        # so it is not drawn across the cut
        of = v["of"]
        of_shapes = [shape_from_spec(x, base_dir) for x in (of if isinstance(of, list) else [of])]
        ds = of_shapes[0] if len(of_shapes) == 1 else Union(of_shapes)
    inner = shrink(ds, float(t), faces)
    zones = []
    for j, z in enumerate(v.get("zones") or []):
        if not isinstance(z, dict) or "shape" not in z or not isinstance(z.get("thickness"), (int, float)) \
                or z["thickness"] <= 0:
            raise ValueError(f"skin.zones[{j}] is {{shape, thickness (mm > 0), blend?}}")
        zones.append((shape_from_spec(z["shape"], base_dir), float(z["thickness"]), float(z.get("blend", 2.0))))
    if zones:
        inner = _zoned(ds, float(t), faces, zones)
        # the thinnest skin is the one the grid has to resolve
        t = min([float(t)] + [z[1] for z in zones])
    holes = skin_openings(v.get("openings") or [], ds, base_dir)
    rooms = [h if o.get("depth") is not None else Boolean("intersect", [Shell(ds, inner), h])
             for o, h in zip(v.get("openings") or [], holes)]
    if holes:
        inner = Union([inner] + holes)
    if part is not ds:
        lo, hi = part.bounds()
        rooms = [r if np.all(np.asarray(h.bounds()[0]) < hi) and np.all(np.asarray(h.bounds()[1]) > lo) else None
                 for r, h in zip(rooms, holes)]                    # (None: it opens into the other half)
        return float(t), Boolean("intersect", [Shell(ds, inner), part]), rooms, ds
    return float(t), Shell(ds, inner), rooms, ds


def _behind_openings(openings, rooms, keep_out, exterior) -> list:
    """Per opening of a skin, (the room behind it as deep as it is drawn, why, the plug that comes), or (None, "", None).

    An opening drawn a skin deep ends 0.2 mm behind the wall, and a searched interior stood a wall 3 mm thick right there:
    every reading of the opening passed, over the whole of a USB-C port (#283). What has to be free follows from what comes
    through it:
    - something stands in half of it or more, or goes in by it (a socket, a button's cap, a board on its way in, a clear
      zone): that is a keep-out of its own, and nothing is added;
    - a part lies behind it, seen through half of it or more (an LED, a button or a camera on a board): "part", straight on
      to the part;
    - a plug, where nothing stands in it and the opening names its `connector`, or is a known socket's own outline
      (portshape.socket_of): "plug", as far as the tip of that plug comes (portshape.plug_reach);
    - else air, and light: "air". Whatever stands behind a hole lets all its air by when the gap round its edge is as large as
      the hole, perimeter x h = area, so h = area / perimeter (a poppet valve's curtain: a quarter of a round hole's diameter, half
      the width of a long slot). That is enough for a wall across the whole of it, which a search may grow; a rib b wide needs b / 2.
    An opening that takes half of its side or more is that side left open, a tray's top, not a hole in a wall.
    Where a plug comes and nothing known says how far, the opening gets what air needs, and Study.ports says so."""
    import manifold3d as m3d

    from .portshape import plug_reach
    from .shapes import MeshShape, Sweep, TurnSweep, Union, trimesh_from_manifold
    from .sharp import exact_manifold
    none, out = (None, "", None), []
    if all(r is None or o.get("depth") is None for o, r in zip(openings, rooms)):
        return [none] * len(rooms)
    bodies = [exact_manifold(k.body) for k in keep_out if k.body is not None]
    # (the solid of a way in takes seconds to make, 16 s for a watch's parts: a straight leg is read off what it moves)
    stands, comes, todo = list(bodies), [], [k.shape for k in keep_out]
    while todo:
        q = todo.pop()
        if isinstance(q, Union):
            todo += q.shapes
        elif isinstance(q, Sweep):
            comes.append((exact_manifold(q.base), np.asarray(q.direction, float)))
        elif not isinstance(q, TurnSweep):
            stands.append(exact_manifold(q))
    for o, room in zip(openings, rooms):
        if room is None or o.get("depth") is None:
            out.append(none)
            continue
        inward = _leg_direction(o.get("inward", "+z"), "skin.openings[].inward")
        R = _frame(inward)
        T, back = np.hstack([R, np.zeros((3, 1))]), np.hstack([R.T, np.zeros((3, 1))])
        cut = exact_manifold(room)
        box = np.asarray(cut.bounding_box(), float)
        seen = cut.transform(T).project()
        taken = m3d.CrossSection()
        for q in stands:
            b = np.asarray(q.bounding_box(), float)
            if (b[:3] < box[3:]).all() and (b[3:] > box[:3]).all():
                taken += (q ^ cut).transform(T).project()
        for q, way in comes:
            if way @ R[2] < -0.999:                     # out the way the opening lets in: all of it comes through here
                taken += q.transform(T).project() ^ seen
        # (by its outline, filled: a receptacle is a hollow shell round its mouth, and the plug goes in there)
        rings = [np.asarray(q) for q in taken.to_polygons()]
        rings = [q for q in rings if np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1)) > 0]
        if rings and (m3d.CrossSection(rings, m3d.FillRule.NonZero) ^ seen).area() >= 0.5 * seen.area():
            out.append(none)
            continue
        cut, whole = cut.transform(T), exact_manifold(exterior).transform(T)
        high = whole.bounding_box()

        def wall(poly):
            """The outermost of the exterior within `poly`, mm along the way in."""
            rings = [np.asarray(q.coords)[:-1] for g in getattr(poly, "geoms", [poly]) for q in (g.exterior, *g.interiors)]
            hit = whole ^ m3d.Manifold.extrude(m3d.CrossSection(rings, m3d.FillRule.EvenOdd), high[5] - high[2] + 2).translate((0, 0, high[2] - 1))
            return None if hit.volume() < 1e-6 else float(hit.bounding_box()[2])
        holes = _polygons(cut.slice(cut.bounding_box()[5] - 1e-3))
        port = None if holes.is_empty else plug_reach(o.get("connector"), max(getattr(holes, "geoms", [holes]), key=lambda g: g.area)
                                                      if o.get("connector") else holes, wall)
        # (its outline is no smaller than its volume over its height: most openings need no more than that)
        if (port is None or port["to"] is None) and seen.area() >= 0.5 * whole.volume() / (high[5] - high[2]) and seen.area() >= 0.5 * whole.project().area():
            out.append(none)
            continue
        end = cut.bounding_box()[5]
        ahead = m3d.Manifold.extrude(seen, max(float(high[5]) - end, 0.0) + 1.0).translate((0.0, 0.0, end))
        gaps, add = [], m3d.Manifold()
        for b in bodies:
            hit = b.transform(T) ^ ahead
            if not hit.is_empty() and hit.project().area() >= 0.5 * seen.area():
                gaps.append(float(hit.bounding_box()[2]) - end)
        to = min(gaps, default=0.0)
        plug = port["to"] if port and port["to"] is not None and to <= 0 else -np.inf
        for b in cut.decompose():
            z = float(b.bounding_box()[5])
            s = b.slice(z - 1e-3)
            edge = sum(float(np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1).sum()) for q in s.to_polygons())
            if s.area() > 1e-6:
                add += m3d.Manifold.extrude(s, to + end - z if to > 0 else max(s.area() / edge, plug - z)).translate((0.0, 0.0, z))
        port = None if port is None or to > 0 else {**port, "room": max(plug - end, 0.0)}           # (a part behind it may be its socket)
        out.append((None, "", port) if add.is_empty() else (MeshShape(trimesh_from_manifold(add.transform(back)), "behind an opening"),
                                                            "part" if to > 0 else "plug" if plug > end else "air", port))
    return out


def skin_openings(openings, exterior, base_dir=None) -> list:
    """The cuts `skin.openings` make through the skin, one per opening.

    An opening says where the exterior opens into the interior; the
    exterior's own surfacing says what shape that opening is. Where the
    exterior has the port drawn (a USB-C mouth, a window recessed into its
    face), the cut through the skin is the port's own section, swept
    `depth` mm on `inward`: the membrane across its inner end goes and the
    walls round it stay. An opening drawn as a box round a 9.4 x 3.8 mm
    stadium used to take the skin out to the box, so the port came out a
    12 x 6 mm square hole with the stadium's rounded wall gone. Where the
    exterior has nothing drawn inside the opening, the opening's own shape
    is the cut, as before (see drawn_aperture).

    Kept on the exterior: a search for the parting face reads the same
    openings through each half of every cut it tries, and their distance
    grids were most of its time."""
    import json

    kept = exterior.__dict__.setdefault("_skin_openings", {}) if hasattr(exterior, "__dict__") else {}
    try:
        key = (json.dumps(openings, sort_keys=True), str(base_dir), tuple(_file_times(openings, base_dir)))
    except TypeError:                       # an opening given as a shape, not as a spec
        key = None
    if key is not None and key in kept:
        return list(kept[key])
    holes = []
    for j, o in enumerate(openings):
        if not isinstance(o, dict) or "shape" not in o:
            raise ValueError(f"skin.openings[{j}] is {{shape, inward?, depth?}}")
        sh = shape_from_spec(o["shape"], base_dir)
        if o.get("depth") is not None:
            d = _leg_direction(o.get("inward", "+z"), f"skin.openings[{j}].inward")
            sh = opening_cut(exterior, sh, d, float(o["depth"]))[0]
        holes.append(sh)
    if key is not None:
        kept[key] = list(holes)
    return holes


def opening_cut(exterior, opening, inward, depth: float):
    """(the cut one opening makes through the skin, whether the exterior drew the port itself): see skin_openings."""
    from .shapes import sweep
    ap = drawn_aperture(exterior, opening, inward, depth)
    return (ap, True) if ap is not None else (_beside_kept(exterior, opening, sweep(opening, inward, depth), inward, depth), False)


def _beside_kept(exterior, opening, cut, inward, depth: float):
    """`cut` (the opening swept `depth` on past its inner end) without what it takes out of the wall beside the opening.

    Sweeping on is right where the opening meets the skin square. An opening that wraps over an edge, a vent that starts
    in the roof and runs down the side wall, meets the side along its face, and the sweep made that end `depth` longer:
    the Pi 3 case's vents came out 1.7 mm too far down and its roof stopped 1.7 mm short of the USB sockets (2026-12-31).
    So where the sweep comes out through the drawn surface at more than 45 degrees to its own way in, the wall under that
    surface stays, `depth` deep. Every other opening comes back as given. Assumed: each place it comes out faces one way."""
    from .shapes import MeshShape, manifold_from_trimesh, sweep, trimesh_from_manifold
    from .sharp import exact_manifold
    if not isinstance(exterior, MeshShape):
        return cut
    import manifold3d as m3d
    try:
        O, S = exact_manifold(opening), exact_manifold(cut)
    except Exception:  # noqa: BLE001 - a shape with no exact solid keeps its own cut
        return cut
    closed, a = manifold_from_trimesh(exterior.mesh) + O, np.asarray(inward, float) / np.linalg.norm(inward)
    on, kept = S - O, m3d.Manifold()
    if (on - closed).volume() < 1e-3:                       # the sweep stays under the surface: a plain port
        return cut
    face = MeshShape(trimesh_from_manifold(closed))
    for piece in (on - closed).decompose():                 # each place it comes out, in the air over the drawn surface
        if piece.volume() < 1e-3:
            continue
        air = trimesh_from_manifold(piece)
        n = -air.face_normals                               # of the drawn surface, where the two meet
        met = (np.abs(face.exact_sdf(air.triangles_center)) < 1e-3) & (n @ a > -np.sqrt(0.5))
        out = (air.area_faces[met, None] * (n[met] - (n[met] @ a)[:, None] * a)).sum(axis=0)
        if np.linalg.norm(out) <= 1e-3:
            continue
        # a plain block, not the surface offset: that traced every facet of the exterior, and films as thin as the files'
        # rounding tore the part (the Pi 3 case's cover, 200,000 triangles)
        out /= np.linalg.norm(out)
        R = np.vstack([out, np.cross(a, out), a])
        V = air.vertices @ R.T
        lo, hi = V.min(axis=0) - 1.0, V.max(axis=0) + 1.0
        lo[0] = (air.triangles[met & (n @ out > 0.5)].reshape(-1, 3) @ out).min() - depth
        lo[2] += 1.0 - 0.02                                 # into the opening: two roundings of one face leave a film too
        block = m3d.Manifold.cube(tuple(hi - lo)).translate(tuple(lo)).transform(np.hstack([R.T, np.zeros((3, 1))]))
        kept += block if (O ^ block).volume() <= 0.021 * np.prod((hi - lo)[:2]) else block - O       # its end is not square
    if kept.volume() <= 0:
        return cut
    return MeshShape(trimesh_from_manifold(S - kept), "opening")


def _file_times(spec, base_dir):
    """When each file a shape spec names was last written, so a file written again is read again."""
    import os
    if isinstance(spec, dict):
        if isinstance(spec.get("path"), str):
            p = os.path.join(base_dir or "", spec["path"])
            yield os.stat(p).st_mtime_ns if os.path.exists(p) else None
        spec = spec.values()
    elif not isinstance(spec, (list, tuple)):
        return
    for v in spec:
        yield from _file_times(v, base_dir)


def _frame(d):
    """A rotation (rows u, v, d) taking `d` to +z."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    a = np.eye(3)[int(np.argmin(np.abs(d)))]
    u = np.cross(a, d)
    u /= np.linalg.norm(u)
    return np.vstack([u, np.cross(d, u), d])


def _polygons(cs):
    """A manifold CrossSection as a shapely geometry (even-odd contours)."""
    from shapely.geometry import Polygon
    g = None
    for c in cs.to_polygons():
        c = np.asarray(c, float)
        if len(c) < 3:
            continue
        p = Polygon(c).buffer(0)
        g = p if g is None else g.symmetric_difference(p)
    from shapely.geometry import GeometryCollection
    return g if g is not None else GeometryCollection()


def drawn_aperture(exterior, opening, inward, depth: float, step: float = 0.2):
    """The port the exterior has drawn inside `opening`, as the cut through
    the skin: its narrowest section, swept from the opening's outer end to
    `depth` mm past its inner end along `inward`. None when the exterior has
    no exact solid or no port drawn there (the opening's shape stands).

    Read on the exact meshes, in sections across `inward` every `step` mm
    through the opening: a port is a hole in the exterior's section that
    the opening's section surrounds (outside air reaches the opening's own
    edge, a port's void does not). The narrowest one over the port's depth
    is the throat a plug passes; cutting that never removes drawn wall,
    where the widest (a rounded mouth's flare) would cut the walls below
    it back to the flare.

    An opening of several bodies (a row of air slots) is read body by body:
    one with a port drawn in it is that port, any other stays as given.
    Read as one, a rounding error of a micron in one slot's walls made it
    the only port, and the other 27 came back closed."""
    from .shapes import MeshShape, manifold_from_trimesh, sweep, trimesh_from_manifold
    from .sharp import exact_manifold
    import manifold3d as m3d
    R = _frame(inward)
    T = np.hstack([R, np.zeros((3, 1))])
    try:
        # (an exterior drawn as a subtract of shapes draws its ports as well as a mesh does)
        E = manifold_from_trimesh(exterior.mesh) if isinstance(exterior, MeshShape) else exact_manifold(exterior)
        O = exact_manifold(opening).transform(T)
    except Exception:  # noqa: BLE001 - a shape with no exact solid keeps its own cut
        return None
    if O.volume() <= 0:
        return None
    bodies = [b for b in O.decompose() if b.volume() > 0]
    back = np.hstack([R.T, np.zeros((3, 1))])
    E = E.transform(T)
    ports = [_drawn_port(E, b, depth, step) for b in bodies]
    if all(p is None for p in ports):
        return None
    out = m3d.Manifold()
    for b, p in zip(bodies, ports):
        out += p.transform(back) if p is not None else \
            sweep(MeshShape(trimesh_from_manifold(b.transform(back))), inward, float(depth)).to_manifold()
    return MeshShape(trimesh_from_manifold(out), "drawn port")


def _drawn_port(E, O, depth: float, step: float):
    """drawn_aperture for one body O of an opening in the exterior E, both turned so inward is +z: a Manifold or None."""
    import manifold3d as m3d
    from shapely.ops import unary_union
    olo, ohi = (np.asarray(b, float) for b in (O.bounding_box()[:3], O.bounding_box()[3:]))
    pad = 1.0
    crop = m3d.Manifold.cube(tuple(ohi - olo + 2 * pad)).translate(tuple(olo - pad))
    M = E ^ crop
    if M.volume() <= 0:
        return None
    n = max(int(np.ceil((ohi[2] - olo[2]) / step)), 1)
    tol = 1e-3
    throat = None
    for z in olo[2] + (np.arange(n) + 0.5) * (ohi[2] - olo[2]) / n:
        so = _polygons(O.slice(float(z)))
        if so.is_empty:
            continue
        void = so.difference(_polygons(M.slice(float(z))))
        edge = so.boundary
        ports = [g for g in getattr(void, "geoms", [void])
                 if g.geom_type == "Polygon" and g.area > tol and g.distance(edge) > tol]
        if not ports:
            continue
        here = unary_union(ports)
        throat = here if throat is None else throat.intersection(here)
    if throat is None or throat.is_empty or throat.area <= tol:
        return None
    from shapely.geometry.polygon import orient
    contours = []
    for g in getattr(throat, "geoms", [throat]):
        if g.geom_type != "Polygon" or g.area <= tol:
            continue
        g = orient(g, 1.0)
        contours.append(np.asarray(g.exterior.coords)[:-1])
        contours += [np.asarray(r.coords)[:-1] for r in g.interiors]
    if not contours:
        return None
    z0, z1 = olo[2] - tol, ohi[2] + float(depth)
    return m3d.Manifold.extrude(m3d.CrossSection(contours), z1 - z0).translate((0.0, 0.0, z0))


def _zoned(ds, t, faces, zones):
    """The inner surface of a skin `t` mm thick except in `zones`
    [(shape, thickness, blend)], where it is that zone's thickness, ramped
    smoothly over `blend` mm across the zone's edge. The exterior is not
    touched: a Thickened offset of the thinnest skin, so the lining and the
    cut-cell skin see one smooth inner surface."""
    from .shapes import MeshShape, Offset, Thickened

    t_min = min([t] + [z[1] for z in zones])
    t_max = max([t] + [z[1] for z in zones])
    base = Offset(ds, -t_min, faces)
    if isinstance(ds, MeshShape):
        ds.exact_band(t_max + 0.5)

    def extra(p):
        te = np.full(len(p), t)
        for shape, tz, blend in zones:
            d = shape.sdf(p)
            w = np.clip(0.5 - d / blend, 0.0, 1.0) if blend > 0 else (d <= 0).astype(float)
            w = w * w * (3 - 2 * w)
            te += (tz - t) * w
        return np.clip(te, t_min, t_max) - t_min

    return Thickened(base, extra)


def _target(item, label, base_dir):
    if "region" in item and "shape" in item:
        # both: the region's material inside the shape (study_from_dict
        # joins them once every region is drawn)
        return str(item["region"]), shape_from_spec(item["shape"], base_dir)
    if "region" in item:
        return str(item["region"]), None
    if "shape" in item:
        return None, shape_from_spec(item["shape"], base_dir)
    raise ValueError(f"{label} needs a 'region' id or an inline 'shape'")


def _mass_properties(v, goal):
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ValueError("massProperties is an object: {axis: {through, direction}, maxInertia, inertiaWeight}")
    from .am import build_vector
    from .shapes import _vec

    through = direction = None
    if v.get("axis") is not None:
        ax = v["axis"]
        if not isinstance(ax, dict) or "through" not in ax or "direction" not in ax:
            raise ValueError("massProperties.axis is {through: [x, y, z], direction: 'z' or [x, y, z]}: the axis "
                             "the part turns about")
        through = np.asarray(_vec(ax["through"], name="massProperties.axis.through"), float)
        dv = ax["direction"]
        dv = build_vector(parse_build_direction(dv)) if isinstance(dv, str) else dv
        direction = np.asarray(dv, float).reshape(-1)
        if direction.shape != (3,) or not np.linalg.norm(direction) > 0:
            raise ValueError("massProperties.axis.direction is an axis like 'z' or a vector")
        direction = direction / np.linalg.norm(direction)
    mi = v.get("maxInertia")
    if mi is not None:
        if through is None:
            raise ValueError("massProperties.maxInertia is about the axis: give massProperties.axis")
        if not isinstance(mi, (int, float)) or mi <= 0:
            raise ValueError("massProperties.maxInertia is kg mm^2 (> 0)")
        if goal.safety_factor is None and goal.max_deflection is None:
            raise ValueError("massProperties.maxInertia is held by the search: give the goal a safetyFactor or "
                             "maxDeflection too")
    w = v.get("inertiaWeight", 0.5 if through is not None else 0.0)
    if not isinstance(w, (int, float)) or not 0 <= w <= 1:
        raise ValueError("massProperties.inertiaWeight is 0-1: the share of a cell's cost that is its inertia")
    if w > 0 and through is None:
        raise ValueError("massProperties.inertiaWeight needs massProperties.axis")
    com_t, com_tol = None, 1.0
    if v.get("centerOfMass") is not None:
        cm = v["centerOfMass"]
        t = cm.get("target") if isinstance(cm, dict) else None
        if not isinstance(t, (list, tuple)) or len(t) != 3 \
                or not all(x is None or isinstance(x, (int, float)) for x in t) or all(x is None for x in t):
            raise ValueError("massProperties.centerOfMass is {target: [x, y, z] (mm, null for a free axis), "
                             "tolerance}")
        com_t = np.array([np.nan if x is None else float(x) for x in t])
        com_tol = cm.get("tolerance", 1.0)
        if not isinstance(com_tol, (int, float)) or com_tol <= 0:
            raise ValueError("massProperties.centerOfMass.tolerance is mm (> 0)")
        com_tol = float(com_tol)
    return MassProperties(through, direction, float(mi) if mi is not None else None, float(w), com_t, com_tol)


def _clearances(items, base_dir):
    if items is None:
        return []
    if not isinstance(items, list):
        raise ValueError("goal.clearances is a list of {region or shape, maxTravel, direction?, cases?}")
    out = []
    for i, it in enumerate(items):
        label = f"goal.clearances[{i}]"
        if not isinstance(it, dict):
            raise ValueError(f"{label} is an object: {{region or shape, maxTravel}}")
        mt = it.get("maxTravel")
        if not isinstance(mt, (int, float)) or isinstance(mt, bool) or mt <= 0:
            raise ValueError(f"{label}.maxTravel is how far (mm, > 0) the region may move")
        region, shape = _target(it, label, base_dir)
        dv = it.get("direction")
        direction = None
        if dv is not None:
            if isinstance(dv, str):
                from .am import build_vector

                dv = build_vector(parse_build_direction(dv))
            direction = np.asarray(dv, float).reshape(-1)
            if direction.shape != (3,) or not np.isfinite(direction).all() or not np.linalg.norm(direction) > 0:
                raise ValueError(f"{label}.direction is an axis like '-z' or a vector [x, y, z]")
            direction = direction / np.linalg.norm(direction)
        cases = it.get("cases") or []
        if isinstance(cases, str):
            cases = [cases]
        rr = rs = None
        if it.get("relativeTo") is not None:
            if not isinstance(it["relativeTo"], dict):
                raise ValueError(f"{label}.relativeTo is {{region}} or {{shape}}: what the travel is counted against")
            rel = it["relativeTo"]
            if "region" not in rel and "shape" not in rel:
                raise ValueError(f"{label}.relativeTo needs a 'region' id, an inline 'shape', or both (the "
                                 "region's nodes inside the shape)")
            rr = str(rel["region"]) if "region" in rel else None
            rs = shape_from_spec(rel["shape"], base_dir) if "shape" in rel else None
        out.append(Clearance(region, shape, float(mt), direction, [str(c) for c in cases],
                             str(it.get("name") or region or f"clearance {i + 1}"), rr, rs))
    return out


def _vibration(v, goal, supports, base_dir, free=False):
    if v is None:
        return None
    if not isinstance(v, dict):
        raise ValueError("vibration must be an object: {minFrequency, excitations, masses, modes}")
    fmin = v.get("minFrequency")
    if fmin is not None and (isinstance(fmin, bool) or not isinstance(fmin, (int, float)) or fmin <= 0):
        raise ValueError("vibration.minFrequency is the Hz the part's first natural frequency must reach")
    excitations = []
    for i, ex in enumerate(v.get("excitations") or []):
        label = f"vibration.excitations[{i}]"
        band = ex.get("band") if isinstance(ex, dict) else None
        if (not isinstance(band, (list, tuple)) or len(band) != 2
                or any(isinstance(b, bool) or not isinstance(b, (int, float)) for b in band)
                or not 0 < band[0] < band[1]):
            raise ValueError(f"{label}.band is [lo, hi] in Hz, the range the forcing sweeps (0 < lo < hi)")
        amp = ex.get("maxAmplification")
        if amp is not None and (isinstance(amp, bool) or not isinstance(amp, (int, float)) or amp <= 1):
            raise ValueError(f"{label}.maxAmplification is the most a mode may magnify this forcing over its "
                             "static response (> 1)")
        excitations.append((str(ex.get("name") or f"excitation {i + 1}"), float(band[0]), float(band[1]),
                            None if amp is None else float(amp)))
    if fmin is None and not excitations:
        raise ValueError("vibration needs minFrequency (the Hz the first natural frequency must reach) or "
                         "excitations (bands of forcing no mode may sit in)")
    if not supports and not free:
        raise ValueError("vibration needs supports (natural frequencies of the part clamped where it is held), "
                         "or inertiaRelief for a part that flies free (its free-free modes)")
    if goal.safety_factor is None and goal.max_deflection is None:
        raise ValueError("vibration is held by the search for the lightest passing part: give the "
                         "goal a safetyFactor or maxDeflection too")
    masses = []
    for i, m in enumerate(v.get("masses") or []):
        label = f"vibration.masses[{i}]"
        if not isinstance(m, dict) or not isinstance(m.get("mass"), (int, float)) or m["mass"] <= 0:
            raise ValueError(f"{label}.mass is the carried mass in kg (> 0)")
        region, shape = _target(m, label, base_dir)
        masses.append((region, shape, float(m["mass"])))
    modes = int(v.get("modes", 3))
    if not 1 <= modes <= 20:
        raise ValueError("vibration.modes is how many modes to report (1-20)")
    return Vibration(None if fmin is None else float(fmin), masses, modes, bool(v.get("inOptimizer", True)),
                     excitations)


def _extrusion_axis(v):
    if v is None:
        return None
    a = str(v).strip().lower().lstrip("+-")
    if a not in ("x", "y", "z"):
        raise ValueError("extrusion must be 'x', 'y' or 'z' (the axis the profile is extruded along)")
    return "xyz".index(a)


def _mass_load(ld, f, m, region, shape, label, preserve, keep_out):
    """A carried mass as the force and moment it puts on its region: weight
    x dynamic factor along gravity, and the moment of that force about the
    region's centre when the mass sits elsewhere ('at')."""
    from .am import build_vector

    mass, dyn = ld["mass"], ld.get("dynamic", 1.0)
    if not isinstance(mass, (int, float)) or mass <= 0:
        raise ValueError(f"{label}.mass is the carried mass in kg (> 0)")
    if not isinstance(dyn, (int, float)) or dyn < 1:
        raise ValueError(f"{label}.dynamic multiplies the weight: 1 static, 2 a moving joint, 3 a crash")
    try:
        g = build_vector(parse_build_direction(ld.get("gravity", "-z")))
    except (ValueError, TypeError, KeyError):
        raise ValueError(f"{label}.gravity is the way the mass pulls: '-z', '+y', ... or [x, y, z]") from None
    w = 9.81 * float(mass) * float(dyn) * np.asarray(g, float) / np.linalg.norm(g)
    return f + w, m


def _at_moment(ld, f, m, region, shape, label, preserve, keep_out):
    """A force (or carried mass) applied away from its region ('at'): the
    moment of the whole force about the region's centre. A belt pulling on
    a pulley in front of a motor face, a gripper's mass 80 mm out."""
    from .shapes import _vec

    if ld.get("direction") is not None or ld.get("cone") is not None:
        raise ValueError(f"{label}: a force 'at' an offset makes a moment that would have to turn with an "
                         "unknown direction; give each direction you need as a load case of its own (or use an "
                         "in-plane direction such as \"xz\", which turns the force round 'at'; it takes a plain force, so write a mass as kg x 9.81 x the dynamic factor in N)")
    if shape is None:
        regs = {r.id: r.shape for r in list(preserve) + list(keep_out)}
        shape = regs.get(region)
    if shape is None:
        raise ValueError(f"{label}: 'at' needs the region's shape to measure the lever from")
    lo, hi = shape.bounds()
    lever = _vec(ld["at"], name=f"{label}.at") - 0.5 * (np.asarray(lo) + np.asarray(hi))
    return m + np.cross(lever, f)


_PLANES = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
_PLANAR_STEPS = 8          # 22.5 degrees apart: the worst direction is within cos(11.25) = 98%


def _expand_planar(d: dict) -> dict:
    """A load whose direction is any in a plane ("direction": "xz") becomes
    eight plain cases round that plane. Von Mises stress does not care about
    the force's sign, so half a turn covers it. Brief-eval agents wrote these
    cases by hand (a pillow block's radial load, a hook's swinging strap): a
    3D 'any' or a cone also pushes out of plane, which a thin part cannot
    carry and need not."""
    cases = d.get("loadCases")
    if not isinstance(cases, list) or not any(
            isinstance(ld, dict) and ld.get("direction") in _PLANES
            for c in cases if isinstance(c, dict) for ld in (c.get("loads") or [])):
        return d
    out = []
    for ci, c in enumerate(cases):
        loads = c.get("loads") or [] if isinstance(c, dict) else []
        planar = [i for i, ld in enumerate(loads) if isinstance(ld, dict) and ld.get("direction") in _PLANES]
        if not planar:
            out.append(c)
            continue
        if len(planar) > 1:
            raise ValueError(f"loadCases[{ci}]: at most one load per case may have an in-plane direction; "
                             "put another in a load case of its own")
        li = planar[0]
        ld = loads[li]
        if ld.get("cone") is not None or ld.get("mass") is not None or ld.get("pressure") is not None:
            raise ValueError(f"loadCases[{ci}].loads[{li}]: an in-plane direction goes with a force, not a cone, "
                             "mass or pressure. For a swinging payload, write the force out: mass (kg) x 9.81 x the dynamic "
                             "factor, in N, e.g. 0.6 kg at 2 g is \"force\": [11.8, 0, 0]")
        a, b = _PLANES[ld["direction"]]
        f = np.asarray(ld.get("force") or [0, 0, 0], float)
        size = float(np.linalg.norm(f))
        if size <= 0:
            raise ValueError(f"loadCases[{ci}].loads[{li}]: direction {ld['direction']!r} needs a force "
                             "(its size, and the first direction to try)")
        start = float(np.arctan2(f[b], f[a])) if abs(f[a]) + abs(f[b]) > 1e-9 * size else 0.0
        normal = np.zeros(3)
        normal[3 - a - b] = 1.0 if (a, b) != (0, 2) else -1.0   # right-handed: a x b
        m0 = np.asarray(ld.get("moment") or [0, 0, 0], float)
        name = c.get("name") or f"case{ci}"
        # Half a circle covers it only when the stress under -F is the stress
        # under F: the case's one load, spread evenly, with no moment and an
        # isotropic, tension-blind check. A bearing load presses on one side
        # of the bore, other loads add, a moment does not turn round, and a
        # layered process fails on interlayer tension: the full circle then.
        full = (len(loads) > 1 or ld.get("distribution") == "bearing" or ld.get("moment") is not None
                or not _no_process(d.get("process")) or d.get("printDirection") is not None)
        steps, span = (2 * _PLANAR_STEPS, 2 * np.pi) if full else (_PLANAR_STEPS, np.pi)
        for k in range(steps):
            t = span * k / steps
            fk = np.zeros(3)
            fk[a], fk[b] = size * np.cos(start + t), size * np.sin(start + t)
            # the moment turns with the force about the plane's normal
            cth, sth = np.cos(t), np.sin(t)
            mk = m0 * cth + np.cross(normal, m0) * sth + normal * (normal @ m0) * (1 - cth)
            new = {k2: v for k2, v in ld.items() if k2 != "direction"}
            new["force"] = fk.round(9).tolist()
            if ld.get("moment") is not None:
                new["moment"] = mk.round(9).tolist()
            out.append({**c, "name": f"{name}@{180.0 * k / _PLANAR_STEPS:g}",
                        "loads": [new if i == li else x for i, x in enumerate(loads)]})
    return {**d, "loadCases": out}


_TRAVEL_STEPS = 12      # 30 degrees apart


def _expand_travel(d: dict) -> dict:
    """A load that travels round a rim ("travel": {about, at, steps}) becomes
    `steps` cases, the load's patch and force (and moment) turned a step
    further about the axis each: the part turns on its supports, so the
    rim's every point meets the load. The load's `shape` is inline."""
    from .shapes import rotation_about

    cases = d.get("loadCases")
    if not isinstance(cases, list) or not any(
            isinstance(ld, dict) and ld.get("travel") is not None
            for c in cases if isinstance(c, dict) for ld in (c.get("loads") or [])):
        return d
    out = []
    for ci, c in enumerate(cases):
        loads = c.get("loads") or [] if isinstance(c, dict) else []
        trav = [i for i, ld in enumerate(loads) if isinstance(ld, dict) and ld.get("travel") is not None]
        if not trav:
            out.append(c)
            continue
        if len(trav) > 1:
            raise ValueError(f"loadCases[{ci}]: at most one load per case may travel; put another in a case of its own")
        li = trav[0]
        ld = loads[li]
        tv = ld["travel"]
        if not isinstance(tv, dict) or tv.get("about") is None:
            raise ValueError(f"loadCases[{ci}].loads[{li}].travel is {{about: axis, at: [x, y, z], steps?}}")
        if ld.get("shape") is None:
            raise ValueError(f"loadCases[{ci}].loads[{li}]: a travelling load needs an inline 'shape' (its patch on "
                             "the rim), which is turned round the axis")
        if ld.get("direction") is not None:
            raise ValueError(f"loadCases[{ci}].loads[{li}]: travel and direction do not go together; give the "
                             "force one way and let it travel")
        steps = int(tv.get("steps", _TRAVEL_STEPS))
        if not 3 <= steps <= 72:
            raise ValueError(f"loadCases[{ci}].loads[{li}].travel.steps is 3 to 72")
        at = list(tv.get("at") or [0, 0, 0])
        name = c.get("name") or f"case{ci}"
        for k in range(steps):
            deg = 360.0 * k / steps
            R = rotation_about(tv["about"], deg)
            new = {k2: v for k2, v in ld.items() if k2 != "travel"}
            if k:
                new["shape"] = {"type": "turned", "shape": ld["shape"], "about": tv["about"], "at": at,
                                "degrees": deg}
                for key in ("force", "moment"):
                    if ld.get(key) is not None:
                        new[key] = (R @ np.asarray(ld[key], float)).round(9).tolist()
            out.append({**c, "name": f"{name}@{deg:g}",
                        "loads": [new if i == li else x for i, x in enumerate(loads)]})
    return {**d, "loadCases": out}


def _no_process(spec) -> bool:
    return spec is None or (isinstance(spec, str) and spec.strip().lower() == "none")


def _infer_process(d: dict) -> dict:
    """A study that names a material and no process is still made somehow,
    and the material says how: PETG is a filament, PA12 a powder, AlSi10Mg
    a laser-melted alloy. Designing it as an ideal isotropic solid ignores
    the layers it will be built in, so the process is taken from the
    material (its first listed one) and, where the layers matter (fdm,
    lpbf), the build direction is left to orient.choose_build_direction,
    which picks the one the loads are best carried in. `"process": "none"`
    declares an ideal solid on purpose (a benchmark, a part made some other
    way). Recorded in the study's raw as `_inferredProcess`."""
    if d.get("process") is not None or d.get("_inferredProcess") \
            or d.get("milling") is not None or d.get("casting") is not None:
        return d    # declared, or the study says it is milled or cast
    from .materials import material_from_spec
    m = d.get("material", "pla")
    try:
        mat = material_from_spec(m[0] if isinstance(m, list) and m else m)
    except (ValueError, KeyError, TypeError):
        return d    # the material's own error is raised where it is parsed
    kind = next((k for k in mat.processes if k in PROCESSES), None)
    if kind is None:
        return d
    proc = {"type": kind}
    if kind in ("fdm", "lpbf") and d.get("printDirection") is None:
        proc["buildDirection"] = "auto"
    elif d.get("printDirection") is not None:
        proc["buildDirection"] = d["printDirection"]
    return {**d, "process": proc, "_inferredProcess": kind}


def study_from_dict(d: dict, base_dir: str | None = None) -> Study:
    """Validate and parse a study. Every error names the field to fix."""
    if not isinstance(d, dict):
        raise ValueError("study must be a JSON object")
    from . import quick
    from .fasteners import expand_fasteners
    d = quick.study(d)
    d = _infer_process(d)
    if d.get("stock"):
        # bought members (stock.py): the bore each goes in, its sleeves, loads and supports onto it
        from .stock import expand_stock
        d = expand_stock(d, base_dir)
    if d.get("fuses"):
        # designed weak links (fuse.py): sized from their service cases, crash cases through them capped
        from .fuse import expand_fuses
        d = expand_fuses(d)
    d = expand_fasteners(d)
    d = _expand_travel(d)
    d = _expand_planar(d)
    from .fits import expand_fits
    d = expand_fits(d)
    from .mate import expand_mates
    d = expand_mates(d, base_dir)
    if d.get("shroud") not in (None, False):
        # a generated exterior (shroud.py): the envelope becomes the design
        # space and its skin is preserved, so the rest parses as skin-and-rib
        from .shroud import expand_shroud
        d = expand_shroud(d, base_dir)
    # kept in raw: a study re-parsed from its raw (orientation, explore)
    # is not compensated twice
    fits = d.get("_fits") or []
    joints = d.pop("_joints", []) if isinstance(d.get("_joints"), list) else []
    fastener_info = d.pop("_fastenerInfo", []) if isinstance(d.get("_fastenerInfo"), list) else []
    if d.get("split") is not None:
        raise ValueError("this study has a split block: it is two parts. `loadpath split study.json --out dir` "
                         "writes a study per half (MCP loadpath_split); run those")
    ds = d.get("designSpace")
    if isinstance(ds, dict):
        ds = [ds]
    if not ds:
        raise ValueError("designSpace is required: one shape or a list of shapes")
    design_space = [shape_from_spec(s, base_dir) for s in ds]
    preserve = _regions(d.get("preserve"), "preserve", base_dir)
    ds_lo = np.min([s.bounds()[0] for s in design_space], axis=0)
    ds_hi = np.max([s.bounds()[1] for s in design_space], axis=0)
    keep_out = _regions(d.get("keepOut"), "keepOut", base_dir, bounds=(ds_lo, ds_hi))
    clash = {r.id for r in preserve} & {r.id for r in keep_out}
    if clash:
        raise ValueError(f"region ids must be unique across preserve and keepOut: {sorted(clash)}")
    # the skin is added below, after this: the exterior is the designer's
    # and is never cut by a part (verify reports a part through it)
    _cut_by_bodies(preserve, keep_out)

    supports = []
    for i, s in enumerate(d.get("supports") or []):
        region, shape = _target(s, f"supports[{i}]", base_dir)
        fix = s.get("fix", "all")
        pin = fix == "pin"
        if pin:
            if region is None and not hasattr(shape, "axis"):
                raise ValueError(f"supports[{i}]: a pin needs a cylinder (a bore keep-out or a cylinder shape)")
            fix_t = (False, False, False)
        elif fix == "all":
            fix_t = (True, True, True)
        else:
            fix_t = tuple(a in fix for a in "xyz") if isinstance(fix, str) else tuple(bool(v) for v in fix)
            if len(fix_t) != 3 or not any(fix_t):
                raise ValueError(f"supports[{i}].fix must be 'all', 'pin', axes like 'xz', or 3 booleans")
        caps = []
        for key in ("maxForce", "maxMoment"):
            v = s.get(key)
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0):
                raise ValueError(f"supports[{i}].{key} must be a positive number ({'N' if key == 'maxForce' else 'N·mm'})")
            caps.append(None if v is None else float(v))
        if any(c is not None for c in caps) and not (d.get("goal") or {}).get("safetyFactor") \
                and (d.get("goal") or {}).get("maxDeflection") is None:
            raise ValueError(f"supports[{i}]: maxForce / maxMoment are held by the search for the lightest part, "
                             "which needs goal.safetyFactor or maxDeflection")
        push = None
        if s.get("push") is not None:
            if "fix" in s or any(c is not None for c in caps):
                raise ValueError(f"supports[{i}]: a push support holds only along its push; leave out fix, "
                                 "maxForce and maxMoment")
            if s["push"] == "radial":
                # a tube, shaft or pin in a bore: it pushes out on the bore wall wherever it
                # bears, and nowhere pulls (domain.radial_seats)
                if region is None and not hasattr(shape, "axis"):
                    raise ValueError(f"supports[{i}]: push 'radial' needs a cylinder (a bore keep-out or a "
                                     "cylinder shape)")
                push = "radial"
            elif s["push"] == "normal":
                # whatever fills a keep-out (a nut in a hex, a D-shaft, a leg in a socket) pushes
                # out on its walls where it bears, along each wall's normal (domain.wall_seats)
                if region is None and shape is None:
                    raise ValueError(f"supports[{i}]: push 'normal' needs a region (the keep-out it fills) "
                                     "or a shape")
                push = "normal"
            else:
                try:
                    push = tuple(float(v) for v in _axis_vector(s["push"], ""))
                except ValueError:
                    raise ValueError(f"supports[{i}].push is the way the seat pushes the part: 'x', '-z', a "
                                     "vector [x, y, z], 'radial' in a bore, or 'normal' in a socket") from None
            fix_t = (False, False, False)
        extra = {}
        for key, unit in (("friction", "a Coulomb coefficient, like 0.3"), ("preload", "N")):
            v = s.get(key)
            if v is None:
                continue
            if push is None:
                raise ValueError(f"supports[{i}].{key} is a seat's (a push support's): give push too")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 or not np.isfinite(v):
                raise ValueError(f"supports[{i}].{key} must be a number >= 0 ({unit})")
            extra[key] = float(v) if v > 0 else None
        if extra.get("preload") and not s.get("_relaxed"):
            # a plastic part held at a fixed squeeze relaxes: the seat keeps what is left
            # after durability.preloadHours (fasteners.py relaxes its screws' itself)
            from .durability import clamp_retention
            from .materials import material_from_spec as _mat

            m_ = d.get("material", "pla")
            extra["preload"] *= clamp_retention(_mat(m_[0] if isinstance(m_, list) and m_ else m_), d.get("durability"))
        supports.append(Support(region, shape, fix_t, pin, *caps, push, **extra))
        if pin or push in ("radial", "normal"):
            _open_hole(region, preserve, keep_out, f"supports[{i}]")

    cases_in = d.get("loadCases")
    if cases_in is None and "loads" in d:
        cases_in = [{"name": "default", "loads": d["loads"]}]
    cases = []
    for ci, c in enumerate(cases_in or []):
        loads = []
        for li, ld in enumerate(c.get("loads") or []):
            region, shape = _target(ld, f"loadCases[{ci}].loads[{li}]", base_dir)
            label = f"loadCases[{ci}].loads[{li}]"
            p = ld.get("pressure", 0.0)
            if not isinstance(p, (int, float)) or not np.isfinite(p):
                raise ValueError(f"{label}.pressure is a gauge pressure in MPa (1 bar = 0.1 MPa)")
            if p:
                if region is None:
                    raise ValueError(f"{label}: a pressure acts in a keepOut (the fluid's volume); "
                                     "name it with 'region'")
                if any(k in ld for k in ("force", "moment", "torque", "distribution")):
                    raise ValueError(f"{label}: a pressure load takes no force, moment or distribution; "
                                     "put those in a load of their own")
                loads.append(Load(region, None, np.zeros(3), pressure=float(p)))
                continue
            f = np.asarray(ld.get("force", [0, 0, 0]), float).reshape(-1)
            m = np.asarray(ld.get("moment", ld.get("torque", [0, 0, 0])), float).reshape(-1)
            if f.shape != (3,) or m.shape != (3,) or not np.all(np.isfinite(f)) or not np.all(np.isfinite(m)):
                raise ValueError(f"{label}: force [fx, fy, fz] (N) and moment [mx, my, mz] (N·mm) must be 3 numbers")
            if ld.get("mass") is not None:
                f, m = _mass_load(ld, f, m, region, shape, label, preserve, keep_out)
            if ld.get("at") is not None:
                m = _at_moment(ld, f, m, region, shape, label, preserve, keep_out)
            if not np.any(f) and not np.any(m):
                raise ValueError(f"{label} needs a nonzero force (N), moment (N·mm), mass (kg) or pressure (MPa)")
            dist = str(ld.get("distribution", "uniform"))
            if dist not in ("uniform", "bearing", "flat"):
                raise ValueError(f"{label}.distribution must be 'uniform', 'bearing' or 'flat'")
            if dist == "bearing" and not np.any(f):
                raise ValueError(f"{label}: a bearing load needs a force")
            spread, cone = None, None
            if ld.get("direction") is not None:
                if ld["direction"] != "any":
                    raise ValueError(f"{label}.direction must be 'any' (the force's size, in every direction) "
                                     "or a plane, 'xy', 'xz' or 'yz' (any direction in it)")
                spread = "any"
            if ld.get("cone") is not None:
                cone = ld["cone"]
                if spread or not isinstance(cone, (int, float)) or not 0 < cone <= 180:
                    raise ValueError(f"{label}.cone is a half-angle in degrees (0-180] round the force's "
                                     "direction, and cannot go with direction 'any'")
                spread, cone = ("any", None) if cone >= 180 else ("cone", float(cone))
            if spread and not np.any(f):
                raise ValueError(f"{label}: direction 'any' or a cone needs a force (its size and, for a cone, "
                                 "its axis)")
            mate = None
            if ld.get("mate") is not None:
                from .mate import parse_mate

                mate = parse_mate(ld, label, region in {r.id for r in keep_out}, dist, spread or cone)
            loads.append(Load(region, shape, f, m, dist, direction=spread, cone=cone, mate=mate,
                              mate_strength=ld.get("mateStrength") if mate is not None else None,
                              body=ld.get("body") if dist == "flat" else None, gap=float(ld.get("gap") or 0.0)))
        if not loads and not c.get("_clamp"):
            # (fasteners.py's preload case is the screws' clamp alone when their seats carry it)
            raise ValueError(f"loadCases[{ci}] has no loads")
        if sum(ld.direction is not None for ld in loads) > 1:
            raise ValueError(f"loadCases[{ci}]: at most one load per case may have an unknown direction "
                             "(direction 'any' or a cone); put another in a load case of its own")
        life = {}
        for key in ("cycles", "hours"):
            if c.get(key) is not None:
                v = c[key]
                if not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0:
                    raise ValueError(f"loadCases[{ci}].{key} must be a positive number "
                                     + ("(load cycles over the part's life)" if key == "cycles" else
                                        "(hours the load is held over the part's life)"))
                life[key] = float(v)
        if c.get("temperature") is not None:
            life["temperature"] = float(c["temperature"])
        if c.get("safetyFactor") is not None:
            v = c["safetyFactor"]
            if not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0:
                raise ValueError(f"loadCases[{ci}].safetyFactor is this case's own factor (> 0), in place of the "
                                 "goal's: a rare crash held to 1.25 beside service loads at 2")
            life["safety_factor"] = float(v)
        if c.get("falls") is not None:
            life["falls"] = tuple(None if (v := c["falls"].get(k)) is None else float(v) for k in ("parts", "shell", "other"))
        if c.get("impact") is not None:
            life["impact"] = _impact_case(c["impact"], ci, loads, bool(d.get("inertiaRelief")))
        cases.append(LoadCase(str(c.get("name") or f"case-{ci}"), loads, float(c.get("weight", 1.0)), **life))
    # A `feel` block brings its own loads and holds (feel.py), and a
    # `cooling` block its own heat (cooling.py): a study that only asks for
    # those needs neither load cases nor supports.
    feel_only = bool(d.get("feel") or d.get("cooling"))
    if not cases and not feel_only:
        raise ValueError("at least one load case is required (loadCases: [{name, loads}])")
    pressurized = {ld.region for c in cases for ld in c.loads if ld.pressure}
    ko_ids = {r.id for r in keep_out}
    for rid in sorted(pressurized - ko_ids):
        raise ValueError(f"pressure on {rid!r}: a pressure acts in a keepOut (the fluid's volume); "
                         f"keepOut ids: {sorted(ko_ids)}")
    relief = d.get("inertiaRelief")
    inertia_masses, inertia_bodies = [], []
    if isinstance(relief, dict):
        unknown = set(relief) - {"masses", "balanced"}
        if unknown:
            raise ValueError(f"inertiaRelief takes masses (what the free part carries) and balanced; unknown: {sorted(unknown)}")
        if relief.get("balanced") and relief.get("masses"):
            raise ValueError("inertiaRelief.balanced says the loads need no inertia to balance them: what the part carries "
                             "pushes on it as a load (loads[].mass), not as inertiaRelief.masses")
        for i, m in enumerate(relief.get("masses") or []):
            label = f"inertiaRelief.masses[{i}]"
            if not isinstance(m, dict) or not isinstance(m.get("mass"), (int, float)) or m["mass"] <= 0:
                raise ValueError(f"{label}.mass is the carried mass in kg (> 0): a motor, a battery, a camera")
            region, shape = _target(m, label, base_dir)
            if m.get("at") is None:
                if m.get("inertia") is not None:
                    raise ValueError(f"{label}.inertia needs `at`, the carried body's centre of mass")
                inertia_masses.append((region, shape, float(m["mass"])))
                continue
            at = np.asarray(m["at"], float).reshape(-1)
            if at.shape != (3,) or not np.all(np.isfinite(at)):
                raise ValueError(f"{label}.at is the carried body's centre of mass [x, y, z] (mm)")
            inertia = np.zeros(3)
            if m.get("inertia") is not None:
                inertia = np.asarray(m["inertia"], float)
                if inertia.shape not in ((3,), (3, 3)) or np.any(np.diag(inertia) < 0 if inertia.ndim == 2 else
                                                                   inertia < 0):
                    raise ValueError(f"{label}.inertia is the body's moments of inertia about its centre, "
                                     "[Ixx, Iyy, Izz] or a 3x3 (kg mm^2)")
            elif m.get("size") is not None:
                a, b, c = (float(v) for v in m["size"])
                kg = float(m["mass"])
                inertia = kg / 12.0 * np.array([b * b + c * c, a * a + c * c, a * a + b * b])
            inertia_bodies.append((region, shape, float(m["mass"]), at, inertia))
        relief = True
    elif relief is not None and not isinstance(relief, bool):
        raise ValueError("inertiaRelief is true, false or {masses: [{region, mass}]}")
    if relief:
        if supports:
            raise ValueError("inertiaRelief is for a part nothing holds (a drone frame, a thrown or dropped part, a "
                             "satellite bracket): its own inertia balances the loads. Drop the supports, or drop "
                             "inertiaRelief")
        if d.get("gravity") is not None:
            raise ValueError("inertiaRelief with gravity: a free part only falls under its own weight, which "
                             "stresses nothing; give the accelerations as loads (a carried mass, a thrust)")
        # (heat asks nothing of what holds a part, and the stress limit beside it solves each case as the domain holds it:
        # in balance nothing goes through the three points. A feel target is a travel against the support)
        balanced = isinstance(d["inertiaRelief"], dict) and d["inertiaRelief"].get("balanced")
        if d.get("feel") or (d.get("cooling") and not balanced):
            raise ValueError("inertiaRelief does not go with a feel block yet, and with a cooling block only where the load "
                             "cases balance (inertiaRelief: {balanced: true})")
        if any(ld.direction is not None for c in cases for ld in c.loads):
            raise ValueError("inertiaRelief takes forces of a known direction: give each direction as a load case")
        if (d.get("goal") or {}).get("method") == "constrained":
            raise ValueError("inertiaRelief runs with the search (goal.method search or auto)")
    if any(c.impact is not None for c in cases) and (d.get("goal") or {}).get("method") == "constrained":
        raise ValueError("impact load cases run with the search (goal.method search or auto): the force changes "
                         "with the design")
    if not supports and not feel_only and not relief and not all(ld.pressure for c in cases for ld in c.loads):
        raise ValueError("at least one support is required (where the part is held); only a study whose "
                         "every load is a pressure may leave supports out, or one with inertiaRelief: true (a "
                         "free part whose own inertia balances its loads)")
    gravity = d.get("gravity")
    if gravity is not None and not supports:
        raise ValueError("gravity needs supports: a part's own weight has to be held somewhere")
    if gravity is not None:
        gravity = np.asarray(gravity, float).reshape(-1)
        if gravity.shape != (3,) or not np.all(np.isfinite(gravity)):
            raise ValueError("gravity must be an acceleration vector in m/s², e.g. [0, 0, -9.81]")
    thermal = _thermal(d.get("thermal"), base_dir)

    g = d.get("goal") or {"volumeFraction": 0.3}
    goal = Goal(
        volume_fraction=g.get("volumeFraction"),
        safety_factor=g.get("safetyFactor"),
        max_deflection=g.get("maxDeflection"),
        method=str(g.get("method", "auto")),
        confirm=str(g.get("confirm", "auto")),
        print_tolerance=None if g.get("printTolerance") is None else bool(g.get("printTolerance")),
        outcomes=[float(v) for v in g.get("outcomes") or []],
        minimize=str(g.get("minimize", "mass")),
        restarts=int(g.get("restarts", 1)),
        buckling=bool(g.get("buckling", True)),
        clearances=_clearances(g.get("clearances"), base_dir),
        max_displacement=g.get("maxDisplacement"),
    )
    if goal.max_displacement is not None:
        md = goal.max_displacement
        if isinstance(md, bool) or not isinstance(md, (int, float)) or not md > 0:
            raise ValueError("goal.maxDisplacement is how far (mm, > 0) any point of the part may move")
        goal.max_displacement = float(md)
        # a clearance with no region: every node of the part (verify._clearance_nodes)
        goal.clearances.append(Clearance(None, None, float(md), None, [], "maxDisplacement"))
    if goal.restarts < 1:
        raise ValueError("goal.restarts must be 1 or more")
    if goal.minimize not in ("mass", "printTime", "filament"):
        raise ValueError("goal.minimize must be 'mass', 'printTime' or 'filament'")
    if goal.volume_fraction is None and goal.safety_factor is None and goal.max_deflection is None:
        raise ValueError("goal needs volumeFraction (0..1), safetyFactor (>1) and/or maxDeflection (mm)")
    if goal.method not in ("search", "constrained", "auto"):
        raise ValueError("goal.method must be 'search', 'constrained' or 'auto'")
    if goal.confirm not in ("auto", "voxel", "tet"):
        raise ValueError("goal.confirm must be 'auto', 'voxel' or 'tet'")
    if goal.max_deflection is not None and goal.max_deflection <= 0:
        raise ValueError("goal.maxDeflection must be a positive distance in mm")
    if goal.volume_fraction is not None and not (0.02 <= goal.volume_fraction <= 0.95):
        raise ValueError("goal.volumeFraction must be between 0.02 and 0.95")
    if goal.safety_factor is not None and goal.safety_factor <= 0:
        raise ValueError("goal.safetyFactor must be positive")
    for v in goal.outcomes:
        if not (0.02 <= v <= 0.95):
            raise ValueError("goal.outcomes values must be between 0.02 and 0.95")
    if goal.clearances and goal.safety_factor is None and goal.max_deflection is None:
        raise ValueError("goal.clearances and goal.maxDisplacement are held by the search for the lightest passing "
                         "part: give the goal a safetyFactor or maxDeflection too")
    names = {c.get("name") for c in d.get("loadCases") or [] if isinstance(c, dict)}
    for i, c in enumerate(goal.clearances):
        for n in c.cases:
            if n not in names:
                raise ValueError(f"goal.clearances[{i}].cases names {n!r}, which is not a load case")

    mat_in = d.get("material", "pla")
    materials = [material_from_spec(m) for m in mat_in] if isinstance(mat_in, list) else [material_from_spec(mat_in)]
    if not materials:
        raise ValueError("material list is empty")

    sym = [str(a).lower() for a in d.get("symmetry") or []]
    if any(a not in ("x", "y", "z") for a in sym):
        raise ValueError("symmetry entries must be 'x', 'y' or 'z' (planes through the design space center)")

    res = d.get("resolution") or {}
    pitch = res.get("pitch")
    max_el = int(res.get("maxElements") or DEFAULT_MAX_ELEMENTS)
    if max_el > MAX_ELEMENTS_CEILING:
        raise ValueError(f"resolution.maxElements is capped at {MAX_ELEMENTS_CEILING}")
    if pitch is not None and float(pitch) <= 0:
        raise ValueError("resolution.pitch must be positive (mm)")
    ps = res.get("pitchStarts", "auto")
    if ps != "auto" and (isinstance(ps, bool) or not isinstance(ps, int) or not 1 <= ps <= 5):
        raise ValueError("resolution.pitchStarts must be 'auto' or an integer 1-5")

    min_member = d.get("minMember")
    process = _process(d.get("process"))
    if process is not None:
        process.inferred = bool(d.get("_inferredProcess"))
    process = _card_process(process, materials[0], d.get("process"))
    process = _calibrated_process(process, mat_in, d.get("process"))
    print_direction = parse_build_direction(d.get("printDirection"))
    if process is not None:
        # the process sets what a study left open: overhang control along the
        # build direction, and a minimum member it can actually make
        if print_direction is not None:
            process.overhangs_declared = True      # printDirection has always meant overhang control
        elif process.overhangs and process.build not in (None, "auto"):
            print_direction = process.build
        floor = 2.0 * process.min_feature
        min_member = max(float(min_member), floor) if min_member is not None else floor
    min_hole = d.get("minHole")
    if min_hole is not None and not (isinstance(min_hole, (int, float)) and min_hole > 0):
        raise ValueError("minHole is the narrowest hole or gap allowed, in mm (> 0)")
    if min_hole is None and process is not None:
        min_hole = process.min_hole
    # Walls round keep-outs and the design space's skin are preserved
    # material: fixed, pinned solid, with only what is behind them designed
    # (skin-and-rib). Every pressurized keep-out has one: the pressure needs
    # a surface to push on that the optimizer cannot open.
    from .shapes import Shell, Union, grow

    shells, ports = [], []
    clip = design_space[0] if len(design_space) == 1 else Union(design_space)
    taken = {r.id for r in preserve} | {r.id for r in keep_out}
    for i, rt in enumerate(d.get("retain") or []):
        region = _retention(rt, i, min_member, design_space, clip, taken, keep_out)
        preserve.append(region)
        taken.add(region.id)
    for r in keep_out:
        t = r.wall
        if t is None and r.id in pressurized:
            if min_member is None:
                raise ValueError(f"keepOut {r.id!r} is pressurized: give it a 'wall' (mm), the thickness of "
                                 "the skin the pressure acts on, or set minMember")
            t = r.wall = float(min_member)
        if t is None:
            continue
        rid = f"{r.id}-wall"
        if rid in taken:
            raise ValueError(f"region id {rid!r} is taken; it names keepOut {r.id!r}'s wall")
        preserve.append(Region(rid, Shell(grow(r.shape, t), r.shape, clip)))
        shells.append((rid, t))
        if "bore" not in next((k for k in d.get("keepOut") or [] if k.get("id") == r.id), {}):
            # a pressure vessel's cavity is closed on purpose
            r.bore = r.bore and r.id not in pressurized
    if d.get("skin") is not None and d.get("skin") != "solid":    # "solid": a part drawn whole (build)
        t, shape, rooms, lined = _skin_and_rooms(d["skin"], design_space, base_dir)
        names = [f"skin-opening-{i}" for i in range(len(rooms))]
        for rid in ["skin", *names]:
            if rid in taken:
                raise ValueError(f"region id {rid!r} is taken; it names the design space's skin" + " or an opening in it" * (rid != "skin"))
        behind = _behind_openings((d["skin"].get("openings") or []) if rooms else [], rooms, keep_out, lined)
        keep_out += [Region(n, r, bore=False, cuts=False, opening="cut") for n, r in zip(names, rooms) if r is not None]
        keep_out += [Region(f"{n}-behind", r, bore=False, cuts=False, opening=why) for n, (r, why, _port) in zip(names, behind) if r is not None]
        ports = [{"opening": i, "id": o.get("id") or f"skin.openings[{i}]", **port}
                 for i, (o, (_r, _why, port)) in enumerate(zip(d["skin"].get("openings") or [], behind)) if port] if behind else []
        preserve.append(Region("skin", shape))
        shells.append(("skin", t))
    from .durability import durability_from_spec
    durability = durability_from_spec(d.get("durability"))
    from .manufacture import parse_casting, parse_foundry, parse_milling, parse_pattern

    if d.get("milling") is not None and d.get("casting") is not None:
        raise ValueError("a study is milled or cast, not both: give milling or casting")
    access = parse_milling(d.get("milling")) or parse_casting(d.get("casting"))
    if access is not None and print_direction is not None:
        raise ValueError(f"{access.kind} and overhang control (printDirection, or a process that prints with "
                         "overhang limits) do not go together: drop one")
    max_member = d.get("maxMember")
    if max_member is not None:
        if not (isinstance(max_member, (int, float)) and max_member > 0):
            raise ValueError("maxMember is the thickest member allowed, in mm (> 0)")
        if min_member is not None and max_member < 2.0 * float(min_member):
            raise ValueError(f"maxMember ({max_member:g}mm) must be at least twice minMember "
                             f"({float(min_member):g}mm) to leave the optimizer room")
    vibration = _vibration(d.get("vibration"), goal, supports, base_dir, free=bool(relief))
    mass_properties = _mass_properties(d.get("massProperties"), goal)
    st = Study(
        name=str(d.get("name") or "study"),
        design_space=design_space,
        preserve=preserve,
        keep_out=keep_out,
        supports=supports,
        load_cases=cases,
        material=materials[0],
        materials=materials,
        goal=goal,
        min_member=float(min_member) if min_member is not None else None,
        symmetry=sym,
        pitch=float(pitch) if pitch is not None else None,
        max_elements=max_el,
        max_iterations=int(d.get("maxIterations", 120)),
        gravity=gravity,
        thermal=thermal,
        print_direction=print_direction,
        extrusion=_extrusion_axis(d.get("extrusion")),
        access=access,
        foundry=parse_foundry(d.get("casting")),
        cast_feed=_cast_feed(d.get("casting"), base_dir),
        pattern=parse_pattern(d.get("pattern")),
        max_member=float(max_member) if max_member is not None else None,
        process=process,
        shells=shells,
        ports=ports,
        durability=durability,
        joints=joints,
        fastener_info=fastener_info,
        stock=_stock(d),
        slicer=_slicer(d.get("slicer"), process, base_dir, goal),
        min_hole=float(min_hole) if min_hole is not None else None,
        drains=_drains(d.get("drains", "auto"), process),
        build_sim=_build_sim(d.get("buildSim"), process, d.get("material")),
        fits=fits,
        vibration=vibration,
        mass_properties=mass_properties,
        aero=_aero(d.get("aero")),
        inertia_masses=inertia_masses,
        inertia_bodies=inertia_bodies,
        raw=d,
    )
    if d.get("multiMaterial") is not None:
        from .multimat import parse_multimaterial

        st.multi_material = parse_multimaterial(d["multiMaterial"], st, base_dir)
        if "material" not in d:
            st.material = st.materials[0] = st.multi_material.materials[0]
    for block in ("multiMaterial", "switch"):
        # their optimizers hold each load where it was put: a contact that moves with the design is not in them
        if d.get(block) is not None and any(ld.mate is not None for c in st.load_cases for ld in c.loads):
            raise ValueError(f"loads[].mate does not work with {block}: its optimizer keeps every load where it is "
                             "drawn. Leave mate out, and preserve the face the load acts on")
    # mesh paths in blocks read later (switch.output.bearsOn, switch.clearance)
    st.base_dir = base_dir
    # a load or support given a region and a shape acts on the region's
    # material inside the shape (a drop's shell slice: the skin in the
    # slice, not every node of its box)

    for i, it in enumerate(list(st.supports) + [ld for c in st.load_cases for ld in c.loads]):
        if getattr(it, "region", None) is not None and getattr(it, "shape", None) is not None:
            try:
                it.shape = Boolean("intersect", [st.region_shape(it.region)[0], it.shape])
            except ValueError as exc:
                raise ValueError(f"a load or support on {it.region!r} within a shape: {exc}") from None
    for i, c in enumerate(goal.clearances):
        if c.region is not None:
            try:
                st.region_shape(c.region)
            except ValueError as exc:
                raise ValueError(f"goal.clearances[{i}]: {exc}") from None
    return st
