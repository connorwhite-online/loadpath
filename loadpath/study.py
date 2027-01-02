"""
Run a study end to end: voxelize, optimize, mesh, verify.

Two kinds of goal:

- `volumeFraction`: keep that share of the design space (plus any extra
  `outcomes` fractions, for a trade-off gallery).
- `safetyFactor` and/or `maxDeflection`: as light as possible while every
  load case keeps at least that safety factor against the material's
  strength and deflects at most that much at its loads. Neither is something
  compliance optimization controls directly, so this searches over volume
  fractions, verifying the delivered mesh at each step, and returns the
  lightest outcome that passes. Each step warm-starts from the nearest
  fraction above it already run.
  When a load case declares its life (`hours`, `cycles`) the search also
  holds the fatigue and creep safety factor to `durability.safetyFactor`
  (and a held load's crept deflection to `maxDeflection`), unless
  `durability.constrain` is false; see durability.py.

The search works on one number, the margin: the worst of (safety factor /
target) and (deflection limit / deflection). Both scale roughly linearly with
the amount of material in an optimized part, so the next volume fraction is
the current one divided by the margin.
"""
from __future__ import annotations

import contextlib
import os
import time
from dataclasses import dataclass, field

import numpy as np

from .integrity import COUNTED   # outcomes in pieces are counted (report["bodies"]) and failed here
from .domain import Domain, build_domain, cell_cap
from .manufacture import report as manufacturing_report
from .mate import joint_holds, mated_loads
from .reconstruct import ReconstructOptions, reconstruct
from .simp import SimpOptions, filter_radius, optimize
from .spec import Study
from .verify import SEARCH_SHELL_CELLS, verify_part

__all__ = ["Outcome", "StudyResult", "run_study", "design_at"]

# Bounds for the safety-factor search. (A floor of 0.04 stopped the robot arm's upper
# arm there with SF 5.4 against a goal of 2: large design spaces around
# small parts end at a few percent.)
_VF_MIN, _VF_MAX = 0.02, 0.7
_MAX_SEARCH_RUNS = 7
# Coarse-to-fine: below this many cells the fine solve is cheap enough alone.
_COARSE_MIN_CELLS = 12_000
# Projection sharpness a warm-started run resumes at.
_WARM_BETA = 4.0
# runs of the constrained method's limit search (study.run, method constrained)
_MAX_CONSTRAINED_RUNS = 6
# goal.buckling in the constrained method: hold the design's buckling load
# factor in the optimizer itself (bucklingopt.py), starting at the safety
# factor times _BUCKLING_START (recalibrated against the verified part after
# each run). LOADPATH_BUCKLING_OPT=0 leaves buckling to the check alone.
_BUCKLING_IN_OPTIMIZER = os.environ.get("LOADPATH_BUCKLING_OPT", "1") != "0"
_BUCKLING_START = 1.2
# The search (volume fractions, simp.optimize) can hold buckling too: an
# adaptive penalty on its step, turned on once a part's buckling factor is
# under _BUCKLING_SEARCH_ON times the safety factor. OPT-IN
# (LOADPATH_BUCKLING_SEARCH=1): on the full-tier printed hook, the one eval
# part whose search buckling binds (2.61 for 2.5 at 29.3 g), it gave 29.8 g
# (buckling 2.50, SF 3.22) in 1.8x the time; the lighter fractions failed on
# stress (voxel SF 0.1-0.6 at 24-29 g), not buckling. MMA with buckling as a
# hard constraint built weaker layouts still (SF 0.3-2.0 at 28-31 g).
_BUCKLING_SEARCH = os.environ.get("LOADPATH_BUCKLING_SEARCH", "0") == "1"
_BUCKLING_SEARCH_ON = 1.5
# method auto: run the constrained method after the search when the search's
# part idles (verify's stressUtilization, mean von Mises over the near peak,
# under this) and is not deflection-bound. Search picks' utilization, and
# tet-confirmed search / auto masses (2026-11-01): fastener bracket 0.10
# (41.0 / 26.4 g), wall bracket 0.11 (64.4 / 26.6 g), where constrained wins;
# MBB 0.19, bell crank 0.20 and the robot-arm yoke 0.21, where it found nothing
# lighter in 2-5x the search's time; hook 0.30 and arm link 0.33, where it
# was 10-40% heavier.
_AUTO_UTILIZATION = 0.15
# Cut cells (verify's default since 2026-11-05) read the surface stress
# without the staircase's spurious corner peaks, so the same part reads
# utilization 7-16% higher (wrist yoke 0.168 -> 0.184, motor mount 0.160 ->
# 0.186, hook 0.328 -> 0.350): at 0.15 the yoke skipped the constrained
# method and came out 18.6 g against 14.1; at 0.19, 13.9.
_AUTO_UTILIZATION_CUT = 0.19
# Between that cut and this one the constrained method still runs, as a
# probe: utilization alone does not say whether it wins there. The minMember
# fixes (fa17ad8, d1b2b2c) took the coarse wrist yoke's search part from
# 0.166 to 0.226 and it was delivered at 18.3 g, while the constrained method
# finds 13.5 g on it; MBB (0.20), corpus-link-0 (0.19) and the motor mount
# (0.20) sit as close to the cut. A probe stops as soon as one of its parts
# fails on the target while weighing at least _PROBE_HEAVY times the search's
# part: the bisection only adds material to a failing part, so it cannot come
# out lighter. Above this, the hook (0.30-0.35) and arm link (0.33) came out
# 10-40% heavier constrained, so it is not tried.
_AUTO_PROBE_UTILIZATION = 0.28
# ... and up to this one it runs a single part and goes on only if that
# part is promising: the full-tier wrist yoke's search part read 0.30 on
# one run and 0.24 on others (fresh tet meshes), so a hard edge at 0.28
# skipped a 2-3 g gain at random. The hook (0.30-0.35) and bell crank
# (0.32) pay a constrained part or two (full tier: +1500 s, +640 s).
_AUTO_PROBE_OUTER = 0.34
# ... unless the search's part has strength to spare: its margin on the
# goal at or over _PROBE_ROOM. The search steps the volume fraction, and a
# step can fall off a cliff: the full-tier bell crank's 7.8% part failed
# (margin 0.68) and its 8.6% part passed at 2.57, so 27.6 g went out at a
# safety factor of 7.7 for a goal of 3. Its utilization read 0.339 on one
# run and 0.342 on another (the same part to four digits of mass): the
# constrained method ran on the first, 22.9 g, and not on the second.
# Utilization says how evenly a part is worked, not how hard: a part that
# far inside every limit is one a method sized on the limits can lighten,
# and it gets the outer band's single part to show it.
# "promising" there: a part that passes lighter than the search's, or with
# this margin to spare under this times its mass (the yoke's first
# constrained part: 17.6 g against 17.2-18.1, tet margin 1.6-2.7; its later
# parts reached 14.2-15.1 g)
_PROBE_ROOM = 1.3
# method auto: a part at its deflection limit with this times the goal's
# safety factor is deflection-bound, and keeps the search's part
# (_deflection_bound)
_DEFLECTION_ROOM = 2.0
_PROBE_NEAR = 1.1
# A winning probe runs at least this many parts (up to the box's hard stop,
# twice the box): the box follows the search's time (3.5x), the parts do
# not (1150-2400 s each on the full-tier yoke, with a search of 540-1400
# s), and each part warm-starts from the last passing one, which is where
# the gain comes from: 17.6 then 14.8-15.6 g. (Two parts at once on
# threads, from the same start, both came out near 15 g in 1.6x a part's
# time: not kept.)
_PROBE_ROUNDS = 2
_PROBE_HEAVY = 0.97
# A passing constrained part with `ratio` to spare on what sizes it (stress,
# deflection, buckling: the least of them) can shed at most that ratio of its
# mass by having its limits relaxed: a tie's section goes as load over
# stress, stiffness as the section, and bending or buckling members shed
# less (a section modulus goes as area^1.5). So mass / ratio is the least
# the next parts can weigh on this layout, and once that is over the
# search's part by _PROBE_REACH the constrained run stops. The printed hook
# (search 37.6 g): 61.0 g at 1.21 to spare (50.6 g at best), then 70.2 g and
# 47.1 g, 1640 s of a 3113 s study for a part never kept. The slack is for
# the layout the next part may find instead: those three parts read 50.6,
# 40.8 and 44.9 g by this measure. Where the constrained method wins it is
# far inside it (the wall bracket: 31.2 g at 1.07 against a 53.4 g search).
_PROBE_REACH = 1.1
# and gives it at most this many times the search's own time
_AUTO_BUDGET = 3.5
# ... but no less than this many finished parts (up to twice the box): the
# box is wall time, so a faster search shortened it while the constrained
# run did not speed up as much; the coarse wrist yoke's run stopped after 2
# parts and delivered the search's 19.2 g against 13.3-14.0 g from 5
_AUTO_MIN_RUNS = 4


# A probe (the band above) gets the plain _AUTO_BUDGET, not the buckling
# one's doubling, and once it holds a passing part lighter than the search's
# it starts no part it cannot finish inside its box (_probe_settled): the
# full-tier wrist yoke's probe ran 7464 s for 13.9 g under the doubled box;
# its parts land about 1300 s apart (17.6, 15.6, 14.4, 14.2 g), so most of
# the gain over the search's 17.2 g is in by the second or third. Capped:
# 15.1 g in 3357 s.


def _deadline(should_stop) -> float | None:
    """The epoch time at which `should_stop` turns true for good, when it is
    a clock (`loadpath run --time-limit`, _clock), else None. Stages read it
    to plan: not to start a part they cannot finish, not to open a second
    pass the clock leaves no room for."""
    return getattr(should_stop, "deadline", None)


def _time_left(should_stop) -> float | None:
    d = _deadline(should_stop)
    return None if d is None else d - time.time()


def _clock(deadline: float | None, inner=None):
    """should_stop for a run that ends at `deadline` (epoch seconds) or when
    `inner` says so, carrying the deadline (_deadline). None when neither."""
    if deadline is None and inner is None:
        return None
    if deadline is None:
        return inner

    def stop():
        return time.time() >= deadline or (inner is not None and bool(inner()))
    d = _deadline(inner)
    stop.deadline = deadline if d is None else min(deadline, d)
    return stop


def _box_over(deadline: float, box: float, done: int) -> bool:
    """Whether the constrained run's time box is over, `done` parts in."""
    now = time.time()
    return now > deadline and (done >= _AUTO_MIN_RUNS or now > deadline + box)
# The pick of a safety-factor search is checked again on a grid this many
# cells finer before it is delivered. The in-loop check resolves a fillet
# only as well as its grid: the robot arm's turret read SF 2.26 there and 1.65 at
# 120k cells, its peak at a corner the coarser grid had averaged away.
_CONFIRM_CELLS = 150_000
_CONFIRM_RUNS = 3
# With goal.confirm "tet", at most this many picks are confirmed on the
# tetrahedral mesh, and the search runs at most this many more fractions
# after its first pick (the step down the calibration allows, and back).
_TET_CONFIRMS = 6
_TET_EXTRA_RUNS = 4
# A tet-confirmed pick within this of its target is close enough.
_TET_CLOSE = 1.08
# A tet reading below the target on the first confirm, and again on a heavier
# part, is a missed local peak (delivered on voxels with a warning) only when it is a stress concentration
# the grid could not resolve: a fillet or corner reads 1.5-2x, not more. The
# voxel reading more than this many times the tet one is two different
# load paths (the rope pulley on its bearing: voxel 2.29, tets 0.59), so the
# voxel pass is not delivered; the search steps up on the tet reading.
_TET_DISAGREE = 0.5
# Optimizations the layout search below a confirmed pick may spend.
_LAYOUT_RUNS = 3
# The strength polish (_search.strength_polish). It runs in strides of
# _POLISH_STRIDE iterations, each one checked, at most _POLISH_ITERATIONS in
# all; a stride that lands under the target is taken again at half the
# length, down to _POLISH_MIN_STRIDE. A pick is polished when it has
# _POLISH_SPARE of margin or more, the polish ends on a design within
# _POLISH_DONE of the target, and at most _POLISH_CONFIRMS of its designs
# are read on tetrahedra. LOADPATH_POLISH=0 turns it off.
_POLISH_STRIDE = 20
_POLISH_MIN_STRIDE = 5
_POLISH_ITERATIONS = 200
_POLISH_SPARE = 1.03
_POLISH_DONE = 1.01
_POLISH_CONFIRMS = 4
# The polish's correction for the check's drift from the optimizer (strength_polish), held within this
_POLISH_DRIFT = (0.7, 1.1)
# A polished design the tetrahedra read at this much of the target or more is repaired, at most this often
_POLISH_RESCUE = 0.95
_POLISH_RESCUES = 2
# ... and buckling is held in it once the pick's buckling factor is under this many times the target
_POLISH_BUCKLING = 2.0
# Its steps are a fiftieth of the density range, the constrained method's
# own floor once the projection is sharp: at 0.05 one of four hooks cut a
# member through in its first 20 iterations (stress reading 134 MPa for a
# limit of 21), at 0.1 two of four. The "nothing moved" stop is set well
# under a step: at the usual 0.01 a stride that began inside its limit
# ended on its first iteration.
_POLISH_MOVE = 0.02
_POLISH_TOL = 1e-3


def _making(study: Study) -> dict:
    """The optimizer options that say how the part is made."""
    return dict(build_direction=study.print_direction, extrusion=study.extrusion, access=study.access,
                pattern=study.pattern, max_member=study.max_member,
                dilate=_DILATE if study.min_hole else 0.0, escape=study.drains,
                # (only when on: a recalled design's key is the same as before for every other study)
                **({"one_piece": study.length_scale} if study.one_piece else {}))


def _stiffness_limited(study: Study) -> bool:
    """The goal holds a stiffness: a deflection at the loads, a clearance or
    a travel anywhere (simp.SimpOptions.stiffness_bound)."""
    g = study.goal
    return bool(g.max_deflection or g.clearances or getattr(g, "max_displacement", None))


# simp.SimpOptions.dilate when the study has a minimum hole: the erosion's twin
_DILATE = 0.15


def _coarse_start(study: Study, domain: Domain, vf: float, radius: float, should_stop) -> np.ndarray | None:
    """Find the layout on a grid twice as coarse (an eighth of the cells, so
    each iteration is roughly ten times cheaper), stopping while it is still
    soft (beta 4), then interpolate it onto the fine grid as the starting
    design. The fine run only has to sharpen and refine it."""
    from scipy import ndimage

    try:
        coarse = build_domain(study, pitch=2.0 * domain.pitch, cut_walls=True)
    except ValueError:
        # The coarse grid can lose what the fine one resolves (a fastener's
        # seat and face rings landing on the same nodes, a thin load pad):
        # then start cold on the fine grid, which `check` validated.
        return None
    res = optimize(coarse, study.elastic(design=True),
                   SimpOptions(volume_fraction=vf, filter_radius=max(radius, 1.5 * coarse.pitch),
                               max_iterations=60, beta_max=_WARM_BETA, beta_every=12,
                               **{**_making(study), "escape": None}),
                   should_stop=should_stop)
    grid = coarse.full_grid(res.x)
    coords = (domain.mesh.elem_centers() - coarse.origin) / coarse.pitch - 0.5
    x0 = np.clip(ndimage.map_coordinates(grid, coords.T, order=1, mode="nearest"), 0.0, 1.0)
    if study.one_piece:
        # the coarse grid can lose a fastener's ring (twelve screws on four
        # nodes): a start that stands in pieces is one the fine run never
        # recovers from, so start from an even density instead
        from .onepiece import all_groups, split_supports
        groups = all_groups(domain)
        if len(groups) > 1 and split_supports(domain, np.where(domain.preserve, 1.0, x0), groups) != 1:
            return None
    return x0


@dataclass
class Outcome:
    volume_fraction: float
    mesh: object
    report: dict
    optimizer: dict
    reconstruction: dict
    passes: bool | None = None
    x: object = None
    # the optimized density field this mesh was drawn from (per domain cell),
    # so a part can be re-meshed without optimizing again
    xphys: object = None
    # xphys with its surface inside the cells it crosses (simp.boundary_field), what the mesh was cut from
    xlevel: object = None
    # infill.grade_infill's result (modifier meshes for the graded 3MF)
    grading: object = None
    # buildsim.compensate_mesh's pre-distorted part (buildSim.compensate)
    compensated: object = None
    # the cells the design is on (warmmap.grid_of), one dict shared by a grid's outcomes
    grid: object = None

    def summary(self) -> dict:
        r = self.report
        return {
            "material": r.get("material", {}).get("name"),
            "volumeFraction": self.volume_fraction,
            "mass": r.get("mass"),
            "massReduction": r.get("massReduction"),
            "safetyFactor": r.get("safetyFactor"),
            **({"voxelSafetyFactor": r["voxelSafetyFactor"]} if "voxelSafetyFactor" in r else {}),
            **({"bucklingFactor": r["bucklingFactor"]} if r.get("bucklingFactor") is not None else {}),
            **({"confirm": r["confirm"]} if "confirm" in r else {}),
            **({"calibration": r["calibration"]} if "calibration" in r else {}),
            **({"notConfirmed": True} if r.get("notConfirmed") else {}),
            **({"tetCheck": r["tetCheck"]} if "tetCheck" in r else {}),
            **({"strengthCheck": strength_check(r)} if r.get("safetyFactor") is not None else {}),
            "cases": r.get("cases"),
            "minMember": r.get("minMember"),
            # the grid the outcome was verified on: `loadpath orient` reads
            # its across-layer stress on the same one
            **({"analysis": {"pitch": r["analysisPitch"], "contactBand": r["contactBand"]}}
               if "analysisPitch" in r and "contactBand" in r else {}),
            "overhangArea": r.get("overhangArea"),
            "keepOutIntrusion": r.get("keepOutIntrusion"),
            "preserveMissing": r.get("preserveMissing"),
            **({"drawn": r["drawn"]} if r.get("drawn") else {}),
            **({"exterior": r["exterior"]} if r.get("exterior") else {}),
            "bodies": r.get("bodies"),
            "boundaryCutArea": r.get("boundaryCutArea"),
            **({"closedBores": r["closedBores"]} if r.get("closedBores") else {}),
            **({"sound": r["sound"]} if r.get("sound") else {}),
            **({"fits": r["fits"]} if r.get("fits") else {}),
            # designed weak links (fuse.py): each link's size, its break window and the crash cases it caps
            **({"fuses": r["fuses"]} if r.get("fuses") else {}),
            # stress-sized junction rounds kept on this part (_round_hotspots)
            **({"rounds": r["rounds"]} if r.get("rounds") else {}),
            **({"contacts": r["contacts"]} if r.get("contacts") else {}),   # loads through a body: the joint (mate.py)
            # bought members (stock.py): the members and joints as checked, and what the assembly weighs
            **({"stock": r["stock"], "printedBodies": r.get("printedBodies"), "stockMass": r.get("stockMass"),
                "assemblyMass": r.get("assemblyMass")} if "stock" in r else {}),
            **({"thermal": r["thermal"]} if "thermal" in r else {}),
            **({"durability": r["durability"]} if "durability" in r else {}),
            **({"serviceEnvelope": r["serviceEnvelope"]} if "serviceEnvelope" in r else {}),
            **({"failure": r["failure"]} if "failure" in r else {}),
            **({"print": {k: v for k, v in r["print"].items() if k != "bridgeList"}} if "print" in r else {}),
            **({"process": r["process"]} if "process" in r else {}),
            **({"manufacturing": r["manufacturing"]} if "manufacturing" in r else {}),
            **({"slicer": r["slicer"]} if "slicer" in r else {}),
            **({"buildSim": r["buildSim"]} if "buildSim" in r else {}),
            **({"printTolerance": r["printTolerance"]} if "printTolerance" in r else {}),
            **({"castability": r["castability"]} if "castability" in r else {}),
            **({"graded": r["graded"]} if "graded" in r else {}),
            "warnings": r.get("warnings", []),
            # cases that pass only without what a rigid fixing may add to the layer bond (verify's supportBond)
            **({"uncertain": r["uncertain"]} if r.get("uncertain") else {}),
            "margin": r.get("margin"),
            "passes": self.passes,
            "start": r.get("start"),
            "alternative": r.get("alternative"),
            "optimizer": self.optimizer,
            "reconstruction": self.reconstruction,
        }


@dataclass
class StudyResult:
    study: Study
    domain: dict
    outcomes: list[Outcome]
    best: int | None
    seconds: float
    warnings: list = field(default_factory=list)
    # method auto: which method made `best` and why
    choice: dict | None = None
    # resolution.pitchStarts: each grid's pitch, pick and whether it passed
    starts: list | None = None

    def to_dict(self) -> dict:
        return {
            **({"pitchStarts": self.starts} if self.starts else {}),
            "name": self.study.name,
            "domain": self.domain,
            "outcomes": [o.summary() for o in self.outcomes],
            "best": self.best,
            "seconds": self.seconds,
            "warnings": self.warnings,
            **({"methodChoice": self.choice} if self.choice else {}),
            **({"orientation": self.study.raw["orientation"]} if "orientation" in self.study.raw else {}),
            **({"supportDecision": self.study.raw["supportDecision"]}
               if "supportDecision" in self.study.raw else {}),
        }


def _weigh(report: dict) -> float:
    """What the search holds outcomes against each other by: the part's
    mass, plus (aero.rotors) the mass its drag in the rotors' streams is
    worth (report.effectiveMass, verify_part)."""
    return report.get("effectiveMass", report.get("mass", float("inf")))


def _durability_drives(study: Study) -> bool:
    """A life the study declares (hours, cycles, a durability block) is
    intent: the search sizes the part for it unless durability.constrain is
    false (report only)."""
    from .durability import active

    return active(study) and (study.durability is None or study.durability.constrain)


ROUND_TRIES = 3
# The most material a stress round of radius r adds (mm^3 / r^3): a concave
# fillet's section is (1 - pi/4) r^2, along the junction edges within its
# reach (eased out by 3 r either side: 6 r each), up to three members' edges
# meeting at the hotspot: 3 * 6 * (1 - pi/4) = 3.9.
_ROUND_MOST = 3 * 6 * (1 - np.pi / 4)
# A part with this much margin over its goal is not rounded: a fillet lowers the stress at a junction by at
# most its concentration factor, about 3 for a shoulder or crotch at the radius of a member (Peterson's
# charts, r/d from 0.05 up), so a part three times over its goal passes with or without it, and a kept
# round only adds mass to a part that is already stronger than asked. On the Dream Recorder shell
# (SF 17 for 2) the second reconstruct and cut-cell verify were 158 s of each 380 s outcome.
# LOADPATH_ROUND_SPARE=0 rounds at any margin.
_ROUND_SPARE = float(os.environ.get("LOADPATH_ROUND_SPARE", "3.0"))


def _round_hotspots(study: Study, domain, field, mesh, rinfo, report, verify):
    """Round the junctions where stress governs, sized from the members.

    Where verification puts the governing peak in a concave junction
    between members (a crotch the member closing left at its own small
    radius), the part is meshed again with a local round there as large as
    the member is thick (reconstruct.member_thickness: Peterson's fillet
    curves flatten to Kt near 1 by then) and verified again. A round is kept
    only when it buys more strength than the same mass spread as thicker
    members would: in bending SF goes with t^2 and mass with t, so the
    round must give dSF/SF > 2 dm/m (plus a 1% noise floor). Then the next
    governing peak, up to ROUND_TRIES tries. Only while the stress safety
    factor is what binds the part (a stiffness- or mass-bound part's search
    pick does not move with it). mesh.roundHotspots: false turns it off."""
    g = study.goal
    block = (getattr(study, "raw", None) or {}).get("mesh") or {}
    if block.get("roundHotspots") is False or os.environ.get("LOADPATH_ROUND_HOTSPOTS") == "0" \
            or g.safety_factor is None or not report.get("safetyFactor") or rinfo.get("bodies", 1) > 1:
        return mesh, rinfo, report
    m0 = _margin(study, report)
    if m0 is None or report["safetyFactor"] / g.safety_factor > 1.02 * m0:
        return mesh, rinfo, report
    if _ROUND_SPARE > 0 and m0 >= _ROUND_SPARE:
        return mesh, rinfo, report
    rounds = []
    for _ in range(ROUND_TRIES):
        gov = min(report["cases"], key=lambda c: c.get("safetyFactor", float("inf")))
        at = gov.get("peakAt")
        if at is None or any(np.linalg.norm(np.asarray(at) - a) < 2.0 for a, _r in rounds):
            break
        o = ReconstructOptions()
        o.round_at = rounds + [(np.asarray(at, float), None)]
        try:
            m2, ri2 = reconstruct(study, domain, field, o)
            if m2.volume <= mesh.volume * (1 + 1e-4):
                break   # a convex or flat spot: no junction to round there
            r_ = o.round_at[-1][1]
            if r_ and m2.volume - mesh.volume > _ROUND_MOST * r_ ** 3:
                # More than a round can add: the closing bridged gaps across
                # the box, not one junction (the pegboard holder's peg root,
                # r 9.3 mm: +54% mass, every outcome, each verified and then
                # refused at a third of the search's time). Not a round.
                break
            r2 = verify(m2)
        except (RuntimeError, ValueError):
            break
        dm = (m2.volume - mesh.volume) / mesh.volume
        gain = (r2["safetyFactor"] - report["safetyFactor"]) / report["safetyFactor"] - 2.0 * dm
        if gain <= 0.01:
            break
        rounds = list(o.round_at)
        mesh, rinfo, report = m2, ri2, r2
    if rounds:
        report["rounds"] = [{"at": [round(float(v), 2) for v in a], "radius": round(float(r), 2)}
                            for a, r in rounds]
    return mesh, rinfo, report


def strength_check(r: dict) -> dict:
    """Which check the safety factor in an outcome's report `r` comes from: {method: "tet" or "voxel", safetyFactor,
    size (mm: the finest tetrahedra or the voxels it was read on)}, `settled` and `read` (its reading before anything
    was taken off) where the tets were read on several meshes, and `tets`, the tetrahedral reading the voxel one was
    taken over, if it was, or `tetsNotRun`, why there is none (tets_not_run). Kept with every result and saved baseline: the turret baselines passed on voxels over a tet
    1.58 for 2, and their rows could not show it. (A record without a safety factor of its own says None: raising here
    lost the part's line in out/partial without a word, and `loadpath status` kept offering the unchecked one.)"""
    def tets(c):
        conv = c.get("convergence") or {}
        size = min([q["elementSize"] for q in conv.get("readings") or []], default=c.get("elementSize"))
        return {"safetyFactor": c.get("safetyFactor"), "size": size,
                **({"settled": conv["settled"], "read": conv.get("read", c.get("safetyFactor"))} if "settled" in conv else {})}

    c = r.get("confirm") or {}
    if c.get("method") == "tet":
        return {"method": "tet", **tets(c)}
    # the lower of the design grid's reading and the finer confirm's is the one reported (_search._confirm)
    fine = c.get("safetyFactor") is not None and c["safetyFactor"] <= r["safetyFactor"]
    return {"method": "voxel", "safetyFactor": r["safetyFactor"],
            "size": c.get("analysisPitch") if fine else r.get("analysisPitch"),
            **({"tets": tets(r["tetCheck"])} if r.get("tetCheck") else
               {"tetsNotRun": r["tetsNotRun"]} if r.get("tetsNotRun") else {})}


def tets_not_run(study: Study) -> str | None:
    """Why no part of this study's safety factor is read on the tetrahedral mesh, or None where it is or there is no
    safety factor to hold."""
    if study.goal.safety_factor is None:
        return None
    if study.goal.confirm == "voxel":
        return 'goal.confirm is "voxel"'
    from .crosscheck import unsupported

    why = unsupported(study)
    return f"it does not cover {why}" if why else None


def _settled(study: Study, o, cc: dict, band: float) -> dict:
    """`cc` (the tet cross-check of outcome `o`) read again on finer elements until it settles (crosscheck.settle);
    a reading that did not is said so on the outcome."""
    from .crosscheck import settle

    cc = settle(study, o.mesh, cc, contact_band=band)
    conv = cc.get("convergence")
    if conv and not conv["settled"]:
        reads = ", ".join(f"{r['safetyFactor']:.2f} at {r['elementSize']:.2f} mm" for r in conv["readings"])
        o.report.setdefault("warnings", []).append(
            f"the safety factor has not settled with element size ({reads}; stopped by {conv['stopped']}): it is "
            f"counted as {cc['safetyFactor']:.2f}, lower by what it may still move")
    return cc


def _measured_weak(study: Study, o) -> bool:
    """Whether the tets measured `o` short of the goal, on their finest mesh and before anything is taken off its safety
    factor for not having settled: in strength, or in anything else the goal limits (_margin).

    Such a part is not handed to the voxel grid. The robot turret's coarse case went out at 145.6 g on a voxel 2.11
    (2.07 mm cells) for a goal of 2 with the tets at 1.59: on finer grids the voxels read that part 1.58 (1.88 mm) and
    1.57 (1.26 mm), the tets 1.54 and 1.58. The printed hook is the other kind: tets 2.55 for 2.5 on the finest mesh, counted
    as 2.39 because unsettled, where the voxels settle at 2.72 (0.58 mm). The robot upper arm bends too far instead: tets
    0.60 mm and 0.541 mm for 0.54 at a safety factor of 6.5, read as not weak, and 175.3 g, between the two, went out on
    the voxels' 0.516 mm."""
    c = o.report["confirm"]
    read = (c.get("convergence") or {}).get("read", c["safetyFactor"])
    return _margin(study, {**o.report, "safetyFactor": read}) < 1.0


def tet_margin(study: Study, mesh, report: dict, band: float) -> dict:
    """A part outside the search (rebuild.py's keep check), read on voxels as `report`, read on the tets too: {"margin":
    the lower of the two, "refused": the tets measured it short, "notRun": why they did not read it, or None}."""
    from .crosscheck import crosscheck, settle

    vox = _margin(study, report)
    why = tets_not_run(study)
    if why or study.goal.safety_factor is None:
        return {"margin": vox, "refused": False, "notRun": why}
    try:
        cc = settle(study, mesh, crosscheck(study, mesh, contact_band=band), contact_band=band)
    except Exception as exc:  # noqa: BLE001 - as the search's own confirm
        return {"margin": vox, "refused": False, "notRun": f"it failed: {exc}"}
    read = (cc.get("convergence") or {}).get("read", cc["safetyFactor"])
    tet = _margin(study, {**report, "safetyFactor": read, "cases": _travel_on_both(report["cases"], cc["cases"])})
    # (the tets lift a voxel safety factor as often as not: theirs is the one that stands, as in the search)
    return {"margin": tet, "refused": bool(tet < 1.0), "notRun": None}


def _refused_share(study: Study, o) -> float | None:
    """The share of its voxel margin the tets left part `o`, when they measured it short of the goal; else None."""
    if not _measured_weak(study, o):
        return None
    r = o.report
    c = r["confirm"]
    read = (c.get("convergence") or {}).get("read", c["safetyFactor"])
    vox = _margin(study, {**r, "safetyFactor": o.voxel_sf, "cases": r.get("voxelCases") or r["cases"]}) if o.voxel_sf else None
    return min(_margin(study, {**r, "safetyFactor": read}) / vox, 1.0) if vox else 0.0


def _refusal(outcomes: list) -> float:
    """The least any part the tets refused kept of its voxel margin (_refused_share); 1 where they refused none."""
    return min((q.report["refusedShare"] for q in outcomes if q.report.get("refusedShare") is not None), default=1.0)


def _hold_refusals(outcomes: list, among: list | None = None) -> bool:
    """A part the tets never read does not pass on voxels in the place of one they refused: its voxel margin has to hold
    at the share they left the refused one (`among`: where the refused parts are, the same outcomes by default). Marks
    those that do not as failed; True when any was. A part the tets read keeps its own verdict, and so does one they
    left open (`tetCheck`: at the goal, not settled).

    The robot upper arm: tets 0.998 and 0.899 of its bending limit at 179.8 and 170.3 g, and 175.3 g passed on voxels at
    1.047. At the share the tets left those two (0.88, 0.89) it reads 0.93; its own tets read 0.95."""
    share, hit = _refusal(outcomes if among is None else among), False
    if share >= 1.0:
        return False
    for q in outcomes:
        r = q.report
        if not q.passes or getattr(q, "tet_k", None) or "tetCheck" in r or r.get("margin") is None \
                or r["margin"] * share >= 1.0:
            continue
        q.passes, hit = False, True
        r.setdefault("warnings", []).append(
            f"not confirmed: it meets the goal on the voxel grid (margin {r['margin']:.2f}), and the tetrahedral check, which "
            f"did not read it, refused a part like it at {share:.2f} of its voxel margin")
    return hit


def _repick(outcomes: list, best):
    """`best`, or where it no longer passes the lightest confirmed part that does (None without one)."""
    if best is None or outcomes[best].passes is not False:
        return best
    ok = [i for i, q in enumerate(outcomes) if q.passes and ("confirm" in q.report or "tetCheck" in q.report)]
    return min(ok, key=lambda i: _weigh(outcomes[i].report)) if ok else None


def _tet_step_up(outcomes: list, tet_fail: float | None) -> float | None:
    """The volume fraction the heaviest part the tets read too weak asks for (`tet_fail`, its fraction), when it lies
    under a heavier part already tried and none was tried near it; otherwise None.

    The heavier parts may have failed for something else. The robot turret was weak at 6% and closed over a hole at 12%,
    and the search went on up from 12%, to 328 g, with 8.6% never tried."""
    low = next((q for q in outcomes if q.volume_fraction == tet_fail and getattr(q, "tet_k", None)), None)
    if low is None:
        return None
    vf = low.volume_fraction
    # (never more than double: the linear model stops holding)
    to = max(vf * min(1.05 / max(low.report["margin"], 1e-9), 2.0), vf + 0.01)
    above = [q.volume_fraction for q in outcomes if q.volume_fraction > vf]
    # the gap the search's own bracket closes to, 10%
    if not above or to >= max(above) or any(abs(v - to) < max(0.005, 0.1 * to) for v in above):
        return None
    return to


def _margin(study: Study, report: dict) -> float | None:
    g = study.goal
    ms = []
    if g.safety_factor is not None:
        ms.append(report["safetyFactor"] / g.safety_factor)
        if g.buckling and report.get("bucklingFactor") is not None:
            # a part that buckles under safetyFactor x its loads fails as one
            # that yields there does (verify._buckling)
            ms.append(report["bucklingFactor"] / g.safety_factor)
        st = report.get("stock")
        if st and st.get("margin") is not None:
            # bought members and their joints hold the safety factor too (stock.assess): a tube that
            # buckles, a bond that shears or a clamp that slips fails the assembly
            ms.append(st["margin"])
        # the joints to the bodies loads come through, on the contact the part gives them (mate.contacts)
        ms.extend(r["safetyFactor"] / g.safety_factor for r in report.get("contacts") or [])
    dur = report.get("durability") if _durability_drives(study) else None
    if g.max_deflection is not None:
        worst = max((c["deflection"] for c in report["cases"]), default=float("inf"))
        if dur:
            # a held load's deflection after creep, at its temperature
            worst = max([worst] + [c["creepDeflection"] for c in dur["cases"] if "creepDeflection" in c])
        ms.append(g.max_deflection / worst if worst > 0 else float("inf"))
    for c in report.get("cases") or []:
        # goal.clearances: travel away from the loads (a deck's middle)
        for r in c.get("clearances") or []:
            if r.get("travel") is not None:
                ms.append(r["maxTravel"] / r["travel"] if r["travel"] > 0 else float("inf"))
    if dur and dur.get("safetyFactor") is not None:
        ms.append(dur["safetyFactor"] / dur["target"])
    mp = report.get("massProperties") or {}
    if mp.get("maxInertia") and mp.get("axisInertia"):
        # inertia follows the material: linear in the fraction
        ms.append(mp["maxInertia"] / mp["axisInertia"])
    from .verify import reaction_margin

    rm = reaction_margin(report.get("reactions"))
    if rm is not None:
        ms.append(rm)
    vib = report.get("vibration")
    if vib and vib.get("firstFrequency") is not None:
        # f = sqrt(k / m) / 2 pi: with carried masses the mass barely moves
        # with the fraction and k roughly follows it, so the fraction needed
        # goes as the frequency squared
        if vib.get("minFrequency") is not None:
            ms.append((vib["firstFrequency"] / vib["minFrequency"]) ** 2)
        # excitation bands: the lowest mode a forcing finds has to climb past
        # the band's top (modal.band_response)
        ms.extend(r["margin"] for r in vib.get("excitations") or [])
    warp = report.get("warp")
    if warp:
        # buildSim warp limits: the build of the delivered part when it was
        # re-simulated (_warp_delivered), else the optimizer's on its field
        got = warp.get("delivered") or warp
        lims = warp.get("userLimits") or warp["limits"]
        for key, lim in (("maxDistortion", "maxDistortion"), ("recoaterLift", "maxRecoaterLift")):
            if lims.get(lim) and got.get(key) is not None:
                ms.append(lims[lim] / max(got[key], 1e-12))
    return min(ms) if ms else None


def _pieces_again(pieces: list, vf: float, passed: bool) -> bool:
    """A part that is strong enough but in pieces is given more material once
    (a loose pad or a fastener's ring is reconnected by it). If the fuller
    part is in pieces too and nothing has passed, the pieces do not need each
    other under the declared loads and no fraction will join them."""
    return bool(pieces) and vf > pieces[-1] and not passed


def _nearest_region(study: Study, at) -> str | None:
    """The drawn region (preserve, keep-out, fastener ring) nearest a point,
    as "'id' (d mm away)": what a peak stress sits against."""
    p = np.asarray(at, float)[None, :]
    best = None
    for r in list(study.preserve) + list(study.keep_out):
        try:
            d = abs(float(r.shape.sdf(p)[0]))
        except Exception:  # noqa: BLE001 - a shape with no distance is skipped
            continue
        if best is None or d < best[0]:
            best = (d, r.id)
    if best is None or not best[1]:
        return None
    return f"{best[1]!r}" + (f" ({best[0]:.1f} mm away)" if best[0] >= 0.5 else "")


def _remedies(study: Study, report: dict, case: dict, short: float) -> list[str]:
    from .remedy import remedies

    return remedies(study, report, case, short)


def bound_note(study: Study, report: dict, pitch: float | None = None) -> tuple[str, bool]:
    """What the whole design space reads as one solid block, in words, and
    whether the goal is out of reach inside it.

    The solid block is the stiffest thing the envelope holds: taking
    material away only adds deflection, so a deflection limit the block
    misses is missed by every shape in it. Its stress is not a strict bound
    (a design can leave a relief round a notch), but a compliance design
    tends to the block's stress field as it fills, and where the block's
    peak sits at something drawn (a keep-out's corner, a support, a ring)
    no design moves it. Under 0.9 of the goal it is called out of reach;
    between 0.9 and 1 it is inside what two readings of one part differ by.

    `pitch` (the grid's) lets a strength peak be held against the keep-outs'
    square edges (domain._sharp_inside_edges): a peak on one is a notch the
    study drew, and the note says which edge to round."""
    g = study.goal
    n = report.get("bodies", 1) or 1
    if n > 1:
        # The block is everything the space allows: in pieces, so is every
        # part in it, whatever each piece reads against its own load.
        return (f"the whole design space as one solid block ({report['mass']:.1f} g of {study.material.name}) is "
                f"itself in {n} separate pieces: no part in this space is one part, however strong each piece "
                "reads. The design space is missing the way between them", True)
    mat = study.material
    cases = report.get("cases") or []
    parts, out = [], False
    head = f"the whole design space as one solid block ({report['mass']:.1f} g of {mat.name})"
    if g.max_deflection is not None and cases:
        w = max(cases, key=lambda c: c.get("deflection") or 0.0)
        if (w.get("deflection") or 0.0) > g.max_deflection:
            k = w["deflection"] / g.max_deflection
            out = True
            parts.append(
                f"deflects {w['deflection']:.3g} mm in case {w['name']!r} against the {g.max_deflection:g} mm "
                f"asked. Nothing in this envelope is stiffer than the block, so no shape in it meets the "
                f"limit: it needs {k:.2g}x the stiffness (a material {k:.2g}x stiffer than {mat.E:.0f} MPa, or "
                f"more depth along the load where it bends: bending stiffness goes with the cube of the "
                f"depth, so {k ** (1 / 3):.2f}x the depth), or a limit of {w['deflection'] * 1.1:.2g} mm")
    if g.safety_factor is not None and cases:
        # each case against its own required factor (loadCases[].safetyFactor;
        # case_factor scales a reading to the goal's), the worst ratio first
        def _ratio(c):
            v = c.get("safetyFactor")
            return v * study.case_factor(c.get("name", "")) if v is not None else np.inf
        w = min(cases, key=_ratio)
        sf = w.get("safetyFactor")
        need = g.safety_factor / study.case_factor(w.get("name", ""))
        if sf is not None and sf < need:
            at = w.get("peakAt")
            near = _nearest_region(study, at) if at is not None else None
            where = (f", its peak at {[round(float(v), 1) for v in at]}" + (f" by {near}" if near else "")) if at \
                else ""
            hard = sf < 0.9 * need
            out = out or hard
            parts.append(
                f"reads safety factor {sf:.2f} in case {w['name']!r} against the {need:g} asked"
                f"{where}: as drawn, this envelope and material carry {sf / need:.0%} of that "
                "load at the factor asked"
                + ((". More material cannot help, there is none left to add: "
                    + (_square_edge_note(study, at, pitch) or "")
                    + "lower the load or the factor, use a stronger material, or give the part more room where "
                      "the peak is (a thicker section, a larger radius at a keep-out's corner, a wider ring). "
                      # how much: a section's stress goes with 1 / depth^2 where it bends and with
                      # 1 / area where it is pulled or sheared, so the two bracket what it needs
                      f"For the section there to carry it as it stands it needs {(need / sf) ** 0.5:.2g}x "
                      f"the depth along the load if it bends, {need / sf:.2g}x the area if it is "
                      "pulled or sheared. What would carry it instead: "
                    + "; or ".join(_remedies(study, report, w, need / sf)))
                   if hard else ", inside what two readings of one part differ by"))
    if not parts:
        m = report.get("margin")
        if m is not None and m < 1.0:
            out = m < 0.9
            parts.append(f"meets {m:.0%} of the goal (a limit other than strength or deflection: buckling, "
                         "durability, a support's rating or a travel limit)")
        else:
            return (head + " meets the goal: the envelope has room for this part, and the lightest shape "
                    "in it is what is left to find"), False
    return head + " " + "; and it ".join(parts), out


def _square_edge_note(study: Study, at, pitch: float | None) -> str | None:
    """What to say when the solid block's peak `at` sits on a keep-out
    box's square edge that the part is formed round: the notch is the
    study's, and the first thing to change. A C-clamp's block read 1.37 at
    its throat's square corner, 1.73 with a 4 mm radius drawn there and
    2.36 with 8 mm (a third of its 25 mm spine)."""
    if at is None or not pitch:
        return None
    from .domain import _sharp_inside_edges

    p = np.asarray(at, float)
    best = None
    for rid, ax, p0, p1 in _sharp_inside_edges(study, float(pitch)):
        seg = p1 - p0
        t = float(np.clip(np.dot(p - p0, seg) / max(float(np.dot(seg, seg)), 1e-12), 0.0, 1.0))
        dist = float(np.linalg.norm(p - (p0 + t * seg)))
        if dist <= 1.5 * float(pitch) and (best is None or dist < best[0]):
            best = (dist, rid, ax, p0 + t * seg)
    if best is None:
        return None
    _, rid, ax, q = best
    i = "xyz".index(ax)
    where = ", ".join(f"{'xyz'[k]} {q[k]:.4g}" for k in range(3) if k != i)
    return (f"the peak sits on a square edge of keep-out {rid!r} (the edge along {ax} at {where}), a sharp inside "
            "corner the part is formed round, and the stress there goes with how sharp it is drawn, not with "
            "the shape of the rest. If what goes in the keep-out allows, round that edge with the largest "
            "radius it does (the box stopped a radius short of the corner, a cylinder of that radius along the "
            "edge and the boxes that fill in beside it, as one union); otherwise ")


class DrawnFault(ValueError):
    """The run stopped at its first part: what the study draws is no sound solid (reconstruct.drawn_fault)."""


def _whole(report: dict) -> bool:
    """A part that can be delivered at all, whatever its margin: one body,
    and every bore open at both ends. A capped bore takes no screw (the
    wall bracket with fasteners at 5.6%, tets 3.52 for 2.5, came out with
    one closed over; the search delivered it), so the search counts it
    failing and steps on to a fraction that keeps the bore."""
    return report.get("bodies", 1) <= 1 and not report.get("closedBores") \
        and (report.get("sound") or {}).get("ok", True)


def _sound(report: dict, mesh) -> None:
    """report["sound"]: the part as its STL stores it (float32, welded by
    position) has every edge on exactly two faces, no face crossing
    another, and sections that are simple closed loops
    (buildcheck.sound_check). Watertight and one body is not sound: a
    fan bracket that was both had 0.06-0.2 mm slits, and four of five
    runs of another wrote 250-2,700 edges on four faces where the iso
    surface met a preserve, which the voxel analysis reads as solid
    material. Not sound is not whole (_whole): it is not delivered."""
    from .buildcheck import sound_check

    try:
        r = sound_check(mesh)
    except Exception as exc:  # noqa: BLE001 - a check that cannot run is said, not a failed part
        report.setdefault("warnings", []).append(f"the soundness check could not run: {exc}")
        return
    report["sound"] = {k: r[k] for k in ("ok", "nonManifoldEdges", "crossingFaces", "selfCrossings", "openLoops",
                                         "at") if k in r}
    if not r["ok"]:
        report.setdefault("warnings", []).append(
            f"the STL is not sound: {r['detail']}. Watertight and one body is not enough: the analysis reads "
            "the part as solid there, the printed part is not, so this outcome is not delivered (report it with "
            "the study and the saved field)")


# A warm-started outcome is rerun cold when it meshes into members under
# this share of minMember (verify's p5 member, a voxel ridge reading that
# under-reads by up to ~30% on coarse grids: clean parts read 0.65-2.0 x
# minMember) or leaves more crease than this, mm (clean parts 0-125).
_MALFORMED_MEMBER = 0.55
_MALFORMED_CREASE = 200.0


def _malformed(study: Study, report: dict) -> str | None:
    """Why an outcome's mesh is not the kind of part the study asks for
    (members far under minMember, a long crease), or None."""
    p5 = report.get("p5Member")
    if study.min_member and p5 is not None and p5 < _MALFORMED_MEMBER * float(study.min_member):
        return f"with members of {p5:.2f} mm for minMember {float(study.min_member):g}"
    crease = report.get("creaseLength")
    if crease is not None and crease > _MALFORMED_CREASE:
        return f"with {crease:.0f} mm of crease"
    return None


def _cold_instead(study: Study, warm, cold) -> bool:
    """A warm-started outcome came out malformed and the same fraction was
    run cold: is the cold part the one to keep? The one that holds the
    limits, when only one does; else the cold one when it is well formed or
    has the better margin. (The clean part used to win whatever it held: the
    MJF wrist link, whose every warm part carries over 200 mm of crease, had
    its passing 54.1 g part, margin 1.10, replaced by a cold one at 0.82,
    and at the next fraction 48.0 g at 1.15 by one at 0.68, so the search
    ended at 61 g.)"""
    if warm.passes != cold.passes:
        return bool(cold.passes)
    return not _malformed(study, cold.report) or \
        (cold.report.get("margin") or 0.0) > (warm.report.get("margin") or 0.0)


def _warp_delivered(study: Study, mesh) -> dict | None:
    """The as-built measures of the delivered part (buildsim.simulate_part
    at buildSim.cells, on the plate or bed at the end of the build, as the
    optimizer's limits are): the largest movement (along the build for
    FDM, |u| otherwise) and the recoater lift, mm. The optimizer's build
    model runs on its coarse density grid, which under-resolves thin
    members (FDM warp on the PA12 beam read 2-3.5x low there), so FDM warp
    limits are checked on this one."""
    import dataclasses as _dc
    from .buildsim import simulate_part
    bs = study.build_sim
    build = study.process.build if study.process is not None and study.process.build not in (None, "auto") else "+z"
    if study.print_direction is not None:
        build = study.print_direction
    setup = _dc.replace(bs["setup"], release="none")
    t0 = time.time()
    try:
        r = simulate_part(mesh, setup, build=build, cells=min(int(bs.get("cells") or 8000), 30_000))
    except Exception as exc:  # noqa: BLE001 - leave the optimizer's numbers standing
        return {"error": f"{type(exc).__name__}: {exc}"}
    m = r.mesh
    on = np.zeros(m.n_nodes, bool)
    on[m.enode[r.part].ravel()] = True
    u = r.u_built[on]
    d = np.abs(u[:, 2]) if setup.process.lower() == "fdm" else np.linalg.norm(u, axis=1)
    return {"maxDistortion": float(d.max()),
            "recoaterLift": (r.report.get("recoater") or {}).get("maxLift"),
            "pitch": r.report.get("pitch"), "seconds": round(time.time() - t0, 1)}


def design_at(study: Study, domain: Domain, radius: float, vf: float, x0=None, beta0: float = 1.0,
              max_iterations: int | None = None, on_iter=None, should_stop=None, emit=None,
              verify: bool = True, verify_cells: int = 60_000, refine: int = 3) -> Outcome:
    """One optimize -> mesh -> verify pass at volume fraction `vf`, from
    design `x0` (None: uniform) with projection starting at `beta0`. The
    outcome carries its margin and pass/fail against the study's goal
    (verify=False skips the check: an empty report, for a design that is
    only a starting point; verify_cells and refine set how closely it is
    checked, see verify_part)."""
    def note(event):
        if emit is not None:
            emit(event)

    res = optimize(domain, study.elastic(design=True),
                   SimpOptions(volume_fraction=vf, filter_radius=radius,
                               max_iterations=max_iterations or study.max_iterations, x0=x0, beta_start=beta0,
                               stiffness_bound=_stiffness_limited(study), **_making(study)),
                   on_iter=on_iter, should_stop=should_stop)
    note({"stage": "mesh", "volumeFraction": vf})
    mesh, rinfo = reconstruct(study, domain, _meshed_field(res), ReconstructOptions())
    opt = {"iterations": res.iterations, "converged": res.converged, "seconds": res.seconds,
           "compliance": res.compliance, "caseCompliance": res.case_compliance,
           **({"caseDirection": res.case_direction} if any(d is not None for d in res.case_direction) else {}),
           "achievedVolumeFraction": res.volume_fraction,
           "beta": res.history[-1]["beta"] if res.history else beta0,
           **({"escape": res.escape} if res.escape else {})}
    o = Outcome(vf, mesh, {}, opt, rinfo)
    o.xphys = res.xphys
    o.xlevel = res.xlevel
    o.x = res.x
    if not verify:
        return o
    note({"stage": "verify", "volumeFraction": vf})
    try:
        report = verify_part(study, mesh, max_cells=verify_cells, min_pitch=0.5 * domain.pitch,
                             contact_band=contact_band(study, domain), refine=refine, max_pitch=domain.pitch,
                             allow_bodies=COUNTED)
    except (RuntimeError, ValueError) as exc:
        # one outcome verification cannot solve (a piece the supports do
        # not hold) is a failed outcome, not a failed study: the search
        # goes on past it (the robot arm's wrist link died here)
        mat = study.material
        report = {"mass": float(mesh.volume) * mat.density / 1000.0, "safetyFactor": 0.0,
                  "cases": [], "warnings": [f"verification failed: {exc}"]}
    making = manufacturing_report(study, domain, mesh)
    if making:
        report["manufacturing"] = making
        report.setdefault("warnings", []).extend(making.get("warnings", []))
    report.setdefault("warnings", []).extend(fragment_warnings(rinfo, mesh))
    _sound(report, mesh)
    if res.warp:
        report["warp"] = res.warp
    _coarse_probe(study, domain, mesh, note)
    o.report = report
    o.voxel_sf = report.get("safetyFactor")
    m = _margin(study, report)
    if m is not None:
        report["margin"] = m
        o.passes = bool(m >= 1.0)
    if report.get("bodies", 1) > 1:
        # A preserved piece no load path reaches (a mount with no load
        # through it) comes out as a loose part. It is not a design that
        # meets the brief, and the fix is in the study: say so.
        o.passes = False
        report.setdefault("warnings", []).append(
            f"the part came out in {report['bodies']} pieces: either each piece has its own supports and "
            "load path and nothing ties them together (two mirror halves, each on its own bolts: the "
            "search then holds the part in one piece and makes it again, or `\"onePiece\": true` does "
            "from the first run), or some preserved geometry is on no load path (load it or drop it), or "
            "the design space itself is in pieces (`check` says so).")
    if report.get("closedBores"):
        o.passes = False
        report.setdefault("warnings", []).append(closed_bore_warning(report["closedBores"]))
    if (report.get("sound") or {}).get("ok") is False:
        o.passes = False
    from .drawncheck import drawn_failures
    lost = drawn_failures(report)
    if lost:
        o.passes = False
        report.setdefault("warnings", []).extend(lost)
    return o



def closed_bore_warning(closed: list) -> str:
    """The warning for bore ends the part closes over (verify._closed_bores),
    naming the study's cause when it is one: drawn geometry filling a
    clearance keep-out past the end (verify._filled_clearances)."""
    msg = (f"the part closes over {len(closed)} bore end(s) "
           f"({', '.join(b['id'] + ' ' + b['end'] for b in closed)}): no fastener goes through, so it does not pass.")
    filled = {(f["keepOut"], tuple(f["drawn"])) for b in closed for f in b.get("filledClearances", [])}
    if filled:
        return msg + " Past it, drawn geometry fills " + "; ".join(
            f"keep-out {k} ({', '.join(d)})" for k, d in sorted(filled)) + (
            ": a keep-out marked \"bore\": false is a clearance zone and does not cut what is drawn. Where a "
            "part sits in that space (a bearing in its pocket, an insert, a screw, a cable), set "
            "\"cutsPreserve\": true on it.")
    return msg + " Extend the keep-out over the head and the driver's reach if this repeats."


def _layer_bond_limit(study: Study):
    """constrained.Limits.bond for a study: what verification reads the
    layer bond against (verify_part), or None for a part with no layers, no
    build direction yet, or a bond as strong as the material."""
    proc = study.process
    if proc is None or proc.build in (None, "auto") or proc.interlayer >= 1.0 \
            or os.environ.get("LOADPATH_BOND_LIMIT", "1") == "0":
        return None
    from .am import build_vector
    from .failure import bond_shear_ratio

    return (float(proc.interlayer), build_vector(proc.build), bond_shear_ratio(proc))


def optimizer_radius(study: Study, domain: Domain) -> float | None:
    """constrained.Limits.radius: the stress the constrained method holds is
    read as the checks read it, averaged over the material's length
    (crosscheck.stress_radius on the design grid). None (the corner peak of
    each cell) with LOADPATH_STRESS_READ=point, the checks' own switch."""
    from .verify import _averaged

    if not _averaged():
        return None
    from .crosscheck import stress_radius

    return float(stress_radius(study, domain.pitch)[0])


def _coarse_probe(study: Study, domain: Domain, mesh, emit) -> None:
    """Measurement only (LOADPATH_COARSE_PROBE=1, off otherwise): read a search part again at
    coarser verify settings and log the safety factors and seconds, to see what a cheaper
    search-only reading would save and how far it strays. Changes no result."""
    if os.environ.get("LOADPATH_COARSE_PROBE") != "1":
        return
    for name, kw in (("search", {}), ("norefine", {"refine": 0}),
                     ("coarse15", {"refine": 0, "max_pitch": 1.5 * domain.pitch, "max_cells": 18000}),
                     ("coarse2", {"refine": 0, "max_pitch": 2.0 * domain.pitch, "max_cells": 7500})):
        t = time.time()
        try:
            r = verify_part(study, mesh, min_pitch=0.5 * domain.pitch, contact_band=contact_band(study, domain),
                            **{"max_pitch": domain.pitch, **kw}, shell_cells=SEARCH_SHELL_CELLS, allow_bodies=COUNTED)
            sf = r.get("safetyFactor")
        except (RuntimeError, ValueError):
            sf = None
        emit({"stage": "coarse-probe", "variant": name, "sf": sf, "seconds": round(time.time() - t, 1)})


def contact_band(study: Study, domain: "Domain | float") -> float:
    """How far from an applied load or a support stress is left out of the
    peak, mm: nearer, the peak is the edge of an idealized rigid support or
    patch, not the part. One distance for every check of a study's parts
    (the search's voxel reading, the finer-grid confirm, the tetrahedral
    cross-check), so that each judges the same material. (The voxel checks
    left out one design cell and the tetrahedral one two elements: on a
    printed hook the voxel peak sat 1.9 mm from the wall, inside the 3 mm the
    tetrahedra left out, and read 0.82 of them; at one band 0.92, and
    0.92 to 1.02 over seven designs.)"""
    from .crosscheck import element_size

    return max(2.0 * element_size(study), 1.5 * float(domain.pitch if hasattr(domain, "pitch") else domain))


def _travel_on_both(voxel_cases: list, tet_cases: list) -> list:
    """The cases whose travel gates a pass, read on voxels and on tets: per
    case the larger deflection, and per clearance the larger travel. Hex
    cells a few across a thin deck read it stiff (a fan plate 1.7-2x), so a
    tet-confirmed part held its safety factor on tets and its travel on the
    voxel grid alone; now both methods must hold the travel limits.
    (deflectionMethod / clearance method say which reading set the row.)"""
    tet = {c["name"]: c for c in tet_cases}
    out = []
    for c in voxel_cases:
        t = tet.get(c.get("name"))
        if t is None:
            out.append(c)
            continue
        row = dict(c)
        if t.get("deflection") is not None and t["deflection"] > (c.get("deflection") or 0.0):
            row["deflection"], row["deflectionMethod"] = t["deflection"], "tet"
        if t.get("maxDisplacement") is not None and t["maxDisplacement"] > (c.get("maxDisplacement") or 0.0):
            row["maxDisplacement"] = t["maxDisplacement"]
        if c.get("clearances"):
            tc = {q["name"]: q for q in t.get("clearances") or []}
            rows = []
            for q in c["clearances"]:
                w = tc.get(q["name"])
                if w is not None and w.get("travel") is not None and (q.get("travel") is None
                                                                       or w["travel"] > q["travel"]):
                    q = {**w, "method": "tet"}
                rows.append(q)
            row["clearances"] = rows
        out.append(row)
    return out


def _confirm_on_tets(study: Study, outcomes: list) -> bool:
    """goal.confirm says tet (or auto, and the cross-check covers it)."""
    mode = study.goal.confirm
    if mode == "voxel":
        return False
    from .crosscheck import unsupported

    why = unsupported(study)
    if why is None:
        return True
    if outcomes and (mode == "tet" or why.startswith("no tetrahedral mesher")):
        # A missing mesher is the install, not the study: say so on every
        # part it changes. The voxel grid reads peak stress high (the MBB
        # beam 0.86 on voxels, 1.94 on tets at 30%), so without the tet
        # confirm a search stops heavier: the MBB beam's eval went from
        # 14.5 g to 40.4 g and failed its mass reduction, silently.
        outcomes[0].report.setdefault("warnings", []).append(
            f"the tetrahedral cross-check does not cover this study ({why}): confirmed on voxels instead, "
            "which read peak stress high, so the part comes out heavier than it needs to be")
    return False


def _design_code() -> str | None:
    try:
        from .recall import _code_key
        return _code_key()
    except OSError:
        return None


def _domain_info(d: Domain, radius: float) -> dict:
    return {
        "pitch": d.pitch,
        "cells": d.n_elem,
        "dims": list(d.dims),
        "origin": [float(v) for v in d.origin],
        # the design code this grid and its design came out of (loadpath rebuild's warm tier reads it)
        "designCode": _design_code(),
        "preservedCells": int(d.preserve.sum()),
        "filterRadius": radius,
        "loadCases": d.case_names,
        # the mirror planes the design is held to: declared, and found (domain._found_symmetry)
        **({"symmetry": sorted(d.mirror)} if len(d.mirror) else {}),
    }


def _meshed_field(res):
    """The field a design is meshed from: its densities with the surface
    placed inside the cells it crosses (simp.boundary_field) when the
    optimizer gave them, else the densities themselves."""
    return res.xphys if getattr(res, "xlevel", None) is None else res.xlevel


def save_field(path: str, xphys, pitch: float, cells: int | None = None, level=None, design=None,
               grid=None) -> str | None:
    """Save an outcome's optimized density field (.npz: xphys as float32 and
    the design grid's pitch; `level`, the field it was meshed from, when the
    optimizer gave one; `design`, the optimizer's own variables, stored as
    `x`, and `grid`, the cells they are on (warmmap.grid_of): what `loadpath
    rebuild` starts the next design from), so a bad mesh
    can be re-meshed without optimizing again (`loadpath remesh`). None when
    there is no field, or it is not on the grid named (`cells`)."""
    if xphys is None:
        return None
    x = np.asarray(xphys, np.float32).ravel()
    if cells is not None and len(x) != int(cells):
        return None
    extra = {}
    if level is not None and np.size(level) == len(x):
        extra["level"] = np.asarray(level, np.float32).ravel()
    if design is not None and np.size(design) == len(x):
        extra["x"] = np.asarray(design, np.float32).ravel()
    if grid is not None and len(grid["ijk"]) == len(x):
        extra.update({f"grid_{k}": grid[k] for k in ("origin", "dims", "ijk", "pres", "touch")})
    np.savez_compressed(path, xphys=x, pitch=np.float64(pitch), **extra)
    return path if path.endswith(".npz") else path + ".npz"


def load_field(path: str, meshed: bool = True):
    """(field, pitch) from save_field's file (or a bare .npy of xphys:
    pitch None, the study's own grid): the field the part was meshed from
    when the file has one (`meshed`), else its densities."""
    if path.endswith(".npy"):
        return np.load(path).astype(float), None
    with np.load(path) as z:
        key = "level" if meshed and "level" in z else "xphys"
        return z[key].astype(float), float(z["pitch"]) if "pitch" in z else None


# Peak memory of one worker, roughly, by the most cells it solves at once
# (study._study_cells): the robot arm's turret, a safety-factor search confirmed at
# 150k cells, peaked at 8.4 GB.
_RUN_BASE_BYTES = 0.6e9
_RUN_CELL_BYTES = 55e3
def _run_bytes(cells: int) -> float:
    return _RUN_BASE_BYTES + _RUN_CELL_BYTES * int(cells)


def _cgroup_limit() -> float | None:
    """The memory limit of the container this runs in, if any (cgroup v2,
    then v1): MemAvailable reports the host's, and the cloud box's 14.3 GB
    limit is what the kernel enforces."""
    paths = []
    try:
        with open("/proc/self/cgroup") as f:
            for line in f:
                _, ctrl, rel = line.strip().split(":", 2)
                if ctrl == "":
                    paths.append(f"/sys/fs/cgroup{rel}/memory.max")
                elif "memory" in ctrl.split(","):
                    paths.append(f"/sys/fs/cgroup/memory{rel}/memory.limit_in_bytes")
    except (OSError, ValueError):
        pass
    for path in paths + ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"]:
        try:
            with open(path) as f:
                v = f.read().strip()
            if v.isdigit() and int(v) < 1 << 60:
                return float(v)
        except OSError:
            pass
    return None


def _cgroup_free() -> float | None:
    """The container's limit less what it holds now (reclaimable page cache
    not counted): the limit alone let eight brief-eval agents' runs each
    count the whole 14 GB as theirs, and the kernel killed them."""
    lim = _cgroup_limit()
    if not lim:
        return None
    paths = []
    try:
        with open("/proc/self/cgroup") as f:
            for line in f:
                _, ctrl, rel = line.strip().split(":", 2)
                if ctrl == "":
                    paths.append((f"/sys/fs/cgroup{rel}/memory.current", f"/sys/fs/cgroup{rel}/memory.stat",
                                  "inactive_file"))
                elif "memory" in ctrl.split(","):
                    paths.append((f"/sys/fs/cgroup/memory{rel}/memory.usage_in_bytes",
                                  f"/sys/fs/cgroup/memory{rel}/memory.stat", "total_inactive_file"))
    except (OSError, ValueError):
        return lim
    for used_p, stat_p, key in paths:
        try:
            with open(used_p) as f:
                used = float(f.read().strip())
        except (OSError, ValueError):
            continue
        cache = 0.0
        try:
            with open(stat_p) as f:
                for line in f:
                    k, _, v = line.partition(" ")
                    if k == key:
                        cache = float(v)
        except (OSError, ValueError):
            pass
        return max(0.0, lim - (used - cache))
    return lim


def _available_bytes() -> float | None:
    avail = _meminfo_available()
    cap = _cgroup_free()
    if avail is None:
        return cap
    return min(avail, cap) if cap is not None else avail


def _machine_bytes() -> float | None:
    """The memory this machine (or container) has in all: what a grid is
    sized to. Not what is free at the moment, which is different every run
    (page cache, the search's own heap, a neighbour), and a grid sized from
    it is a different grid every run: the robot-arm wrist link's
    constrained run got 130k cells one time and another count the next,
    and every number after it moved with the pitch."""
    total = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total = float(line.split()[1]) * 1024.0
                    break
    except OSError:
        pass
    if total is None:
        try:
            total = float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        except (ValueError, OSError, AttributeError):
            total = None
    lim = _cgroup_limit()
    if lim and (total is None or lim < total):
        total = lim
    return total


# the share of the machine's memory a run plans its grids on (the rest is
# the system's, the page cache's and the run's own other stages')
_PLAN_SHARE = 0.7


def _own_bytes() -> float:
    """This process's resident memory: the heap it can reuse."""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) * 1024.0
    except OSError:
        pass
    return 0.0


def _plan_bytes(need=None) -> float | None:
    """Bytes a run may plan a grid on: _PLAN_SHARE of the machine's memory,
    the same every run. `need` (budget in bytes -> bytes the caller would
    then really use) is checked against the memory there now (free, plus
    this process's own heap, which it reuses): only when what the plan's
    grid needs would not fit in 85% of that is the smaller figure returned.
    A neighbour holding memory is a fact, but it must not move the grid
    when the grid fits anyway."""
    total = _machine_bytes()
    if not total:
        return _available_bytes()
    plan = _PLAN_SHARE * total
    avail = _available_bytes()
    if avail is None:
        return plan
    now = avail + _own_bytes()
    if (need(plan) if need is not None else plan) <= 0.85 * now:
        return plan
    return min(plan, _PLAN_SHARE * now)


def _meminfo_available() -> float | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) * 1024.0
    except OSError:
        pass
    try:
        import psutil  # optional
        return float(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001
        pass
    try:
        # macOS has no /proc: count most of physical memory as available
        return 0.6 * os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


# what a tet confirm holds beside a search's own grids: fTetWild in its child
# process and the P2 solve, on parts small enough for pitch starts (the hook:
# 80k tets, under 0.6 GB each). A larger one (the finer elements of
# crosscheck.settle) takes turns with the others: crosscheck.SMALL_BYTES.
_SEARCH_TET_BYTES = 1.0e9


def _search_bytes(st: Study) -> float | None:
    """Peak memory of one search of `st` that confirms on tets, or None
    where the plan is _study_cells' (a voxel confirm, the constrained
    method). _study_cells counts the confirming re-analysis at 150k cells
    (8.9 GB), which a search confirmed on tets never runs: its largest
    solves are the optimizer's grid and the check of each part. So three
    pitch starts never fitted a 15 GB box and ran one after another, each
    on all the cores: the hook's search 1474 s, and 1008 s side by side
    with the same parts (three workers peaked at 5.9 GB together, 1.7 GB
    the largest; 2.0 GB each by this figure before the tets)."""
    g = st.goal
    if g.method != "search" or g.safety_factor is None or not _confirm_on_tets(st, []):
        return None
    return _run_bytes(cell_cap(st)) + _SEARCH_TET_BYTES


def _workers(n: int, cells: int | None = None, need: float | None = None) -> int:
    """Processes for independent outcomes: LOADPATH_WORKERS, else one per
    core, and no more than fit in the memory available when each solves
    `cells` cells (the 4-core, 15 GB cloud box ran out at two robot-arm cases at
    once). (This was half the cores, leaving room for the thread per load
    case each solve runs; but Gauss-Seidel holds the GIL, so those threads
    mostly take turns, and with one BLAS thread four arm-link directions
    took 121 s on four workers against 194 s on two.)"""
    env = os.environ.get("LOADPATH_WORKERS")
    if env:
        return max(1, min(n, int(env)))
    # (LOADPATH_THREADS: the cores this run was given, where a caller split the box: evals --jobs)
    w = max(1, min(n, int(os.environ.get("LOADPATH_THREADS") or 0) or os.cpu_count() or 1))
    avail = _available_bytes() if cells or need else None
    if avail:
        w = min(w, max(1, int(0.8 * avail // (need if need else _run_bytes(cells)))))
    return w


def _save_partial(o, pitch: float | None = None) -> None:
    """With LOADPATH_PARTIAL_DIR set (`loadpath run` sets it to out/partial),
    write each outcome's STL and summary as the search finds it: four
    brief-eval runs were killed in their last stage and kept nothing of
    half an hour of verified outcomes. Called again when an outcome is
    read again (the tet cross-check, the finer-grid confirm), it adds a
    line under the same "stl": the last line for a part is the one that
    stands, which is how `loadpath status` can say that its bestSoFar is
    a confirmed part, to hand over while the run looks for a lighter one."""
    d = os.environ.get("LOADPATH_PARTIAL_DIR")
    if not d or o.mesh is None:
        return
    try:
        import json

        os.makedirs(d, exist_ok=True)
        stem = getattr(o, "partial_stem", None)
        if stem is None:
            # A name of its own: every pitch start begins at the study's
            # fraction, and a layout search runs a fraction a second time,
            # so "vf0p2000.stl" was overwritten by the next part there and
            # the earlier line's numbers described another mesh. Claimed
            # before it is written (the grids run in processes).
            base = stem = f"vf{o.volume_fraction:.4f}".replace(".", "p")
            n = 1
            while True:
                try:
                    os.close(os.open(os.path.join(d, stem + ".stl"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                    break
                except FileExistsError:
                    n += 1
                    stem = f"{base}-{n}"
            o.mesh.export(os.path.join(d, stem + ".stl"))
            o.partial_field = save_field(os.path.join(d, stem + ".field.npz"), o.xphys, pitch,
                                         level=getattr(o, "xlevel", None)) if pitch else None
            o.partial_stem = stem
        field = getattr(o, "partial_field", None)
        with open(os.path.join(d, "outcomes.jsonl"), "a") as fh:
            fh.write(json.dumps({"stl": stem + ".stl", **({"field": stem + ".field.npz"} if field else {}),
                                 "at": round(time.time(), 1), **o.summary()}, default=str) + "\n")
    except Exception:  # noqa: BLE001  (a convenience: never fail the run for it)
        pass


# the optimizer's record of a part no optimizer ran for (rebuild.Seed.carried)
_CARRIED_OPT = {"iterations": 0, "converged": True, "seconds": 0.0, "carried": True}


def _confirm_rounds(seeded: bool) -> int:
    """How often the search may confirm a pick and step from it. Quick mode has none, and lives off the heavier parts
    its cold ladder left behind; a search seeded by `loadpath rebuild` starts at the answer and has none behind it, so
    a first part a few percent short on the finer grid (0.94 on a moved hole) left nothing to deliver and paid for a
    cold run too. It gets the confirm of the pick, the step up, and one more of each."""
    return max(2 * _CONFIRM_RUNS, 4 if seeded else 0)


def _confirm_next(outcomes: list, failed, confirmed: set, confirm, should_stop=None):
    """Index of the part to deliver after the pick `failed` its finer-grid confirm with no confirm run left.
    Every heavier part that passed its analysis is still a candidate, lightest first, each confirmed once
    (`confirm(outcome)` -> margin); the lightest that holds is delivered, a confirmed one lighter than the
    candidate ends the walk, and None when nothing holds. Without this a warm rebuild whose lighter pick failed
    discarded a heavier part that passed (wall bracket top screw moved 6 mm: 44.6 g, margin 1.81) and paid for
    a second, cold run. A part the validator did not confirm is never returned."""
    ok = [i for i in confirmed if outcomes[i].passes]
    rest = sorted((i for i, q in enumerate(outcomes) if q.passes and i not in confirmed and q is not failed
                   and q.volume_fraction > failed.volume_fraction), key=lambda i: _weigh(outcomes[i].report))
    for i in rest:
        if should_stop is not None and should_stop():
            break
        if ok and min(_weigh(outcomes[j].report) for j in ok) <= _weigh(outcomes[i].report):
            break
        if confirm(outcomes[i]) >= 1.0:
            confirmed.add(i)
            ok.append(i)
            break
        outcomes[i].passes = False
    return min(ok, key=lambda i: _weigh(outcomes[i].report)) if ok else None


def _confirm_cells(st: Study | None = None) -> int:
    """Cells for the confirming re-analysis: LOADPATH_CONFIRM_CELLS, else
    150k, but no more than fit in the machine's memory (_plan_bytes). A brief-eval
    agent's search on a shared 15 GB box was OOM-killed at this stage after
    35 minutes, losing every verified outcome; a coarser confirm (never
    under the design grid) is better than none."""
    env = os.environ.get("LOADPATH_CONFIRM_CELLS")
    if env:
        return max(1000, int(env))
    floor = max(st.max_elements if st is not None else 0, 20_000)
    def cells_in(budget):
        return min(_CONFIRM_CELLS, int((budget - _RUN_BASE_BYTES) // _RUN_CELL_BYTES))

    # (the machine's memory, not what is free this minute: on a 15 GB box
    # 150k cells never fitted 60% of the free memory, so the confirm's grid,
    # and the margin read on it, were different every run)
    budget = _plan_bytes(lambda b: _run_bytes(cells_in(b)))
    if not budget:
        return _CONFIRM_CELLS
    return int(max(floor, cells_in(budget)))


def _solve_alone(study: Study, deadline: float | None = None) -> StudyResult:
    # (a worker process: the run's clock goes in as its deadline. Without
    # it the pitch-start searches of a small part never saw --time-limit)
    return _run_single(study, None, _clock(deadline))


def _study_cells(st: Study) -> int:
    """The most cells one run of `st` solves at once."""
    g = st.goal
    search = g.safety_factor is not None or g.max_deflection is not None
    return max(cell_cap(st), _CONFIRM_CELLS if search else 60_000)


@contextlib.contextmanager
def _share_cores(workers: int):
    """Worker processes started inside this split this process's cores
    between them: LOADPATH_THREADS (numba kernels, field evaluation) is set
    to its current value (else the core count) // workers. Each worker
    otherwise ran a thread per core: three pitch starts on 4 cores ran 12
    threads, and a compiled kernel's barriers then waited on threads the OS
    had parked (an arm-link stiffness assembly 0.6 s against 0.05 s on one
    thread). Workers also start no background tet checks (_TetPrefetch):
    with every core taken, a mesher per worker only competes for them."""
    if workers <= 1:
        yield
        return
    saved = {k: os.environ.get(k) for k in ("LOADPATH_THREADS", "LOADPATH_TURN_THREADS", "LOADPATH_TET_PREFETCH")}
    from .crosscheck import share_turns

    share_turns()
    have = int(saved["LOADPATH_THREADS"] or (os.cpu_count() or 1))
    each = max(1, have // workers)
    os.environ["LOADPATH_THREADS"] = str(each)
    # a large tet check has its turn with the cores the others' shares leave over (crosscheck._turn)
    os.environ["LOADPATH_TURN_THREADS"] = str(max(each, have - (workers - 1) * each))
    os.environ["LOADPATH_TET_PREFETCH"] = "0"
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _parallel(studies: list, on_progress, should_stop) -> list:
    """Run independent single-goal studies, in processes when it helps.
    Progress inside a worker is not streamed; each finished outcome is."""
    needs = [_search_bytes(s) for s in studies]
    workers = _workers(len(studies), cells=max(_study_cells(s) for s in studies),
                       need=max(needs) if needs and all(needs) else None) if studies else 1
    if workers <= 1:
        return [_run_single(s, on_progress, should_stop) for s in studies]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from .reconstruct import _release_memory

    _release_memory()       # (the block's check left 1.1 GB in this process's allocator, idle while the searches ran)
    results = [None] * len(studies)
    with _share_cores(workers), ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_solve_alone, s, _deadline(should_stop)): i for i, s in enumerate(studies)}
        from concurrent.futures import as_completed
        for f in as_completed(futs):
            i = futs[f]
            results[i] = f.result()
            if on_progress is not None:
                for o in results[i].outcomes:
                    on_progress({"stage": "outcome", **o.summary()}, None)
    return results


# resolution.pitchStarts: the extra grids are this much coarser each (coarser
# so maxElements still holds), and "auto" runs 3 up to this many cells
PITCH_STEP = 0.01
PITCH_STARTS_MAX_CELLS = 30_000


def pitch_starts(study: Study) -> int:
    """How many grids the study's search runs on (resolution.pitchStarts).

    One grid's answer is a sample, not the answer: the search's mass swings
    with sub-percent changes of the pitch, because the optimizer settles in
    a different layout and the verified stress, read near supports and
    sharp junctions, differs between layouts. Over six pitches 0-5% apart,
    the 16 coarse-tier safety-factor cases ranged 24% from lightest to
    heaviest (median; 138% at worst, corpus-bracket-4 82-196 g) and 3 of 96
    runs failed. Paired runs of the coarse tier 3% apart in pitch, one grid
    against three (the lightest passing of grids 1% apart): massAtTarget
    spread mean 17% -> 10%, worst 80% -> 46%, delivered mass 8% lower, no
    lost passes, 2.7x the time; the median spread did not move
    (bench/results/pitch_starts.json, docs/BENCHMARKS.md)."""
    v = (study.raw.get("resolution") or {}).get("pitchStarts", "auto")
    if v == "auto" and os.environ.get("LOADPATH_PITCH_STARTS"):
        v = int(os.environ["LOADPATH_PITCH_STARTS"])     # the default, for a whole run (evals)
    if v != "auto":
        return int(v)
    g = study.goal
    if g.safety_factor is None and g.max_deflection is None and not _durability_drives(study):
        return 1
    if study.pitch:
        return 1
    return 3 if cell_cap(study) <= PITCH_STARTS_MAX_CELLS else 1


def _run_pitches(study: Study, starts: int, on_progress, should_stop, first: StudyResult | None = None) -> StudyResult:
    """The search on `starts` grids, PITCH_STEP coarser each; the result of
    the grid whose lightest part passes (or of the first grid when none
    does), with every grid's pick in result.starts. `first`: the first
    grid's result, where it has been searched already."""
    import dataclasses

    p0 = float(study.pitch) if study.pitch else build_domain(study, cut_walls=True).pitch
    studies = [dataclasses.replace(study, pitch=p0 * (1.0 + PITCH_STEP * k)) for k in range(starts)]
    t0 = time.time()
    results = _parallel(studies if first is None else studies[1:], on_progress, should_stop)
    if first is not None:
        results = [first, *results]
        t0 -= first.seconds
    rows = []
    refused = [q for r in results for q in r.outcomes]
    for st, r in zip(studies, results):
        # (a part refused on one grid is not passed on another's voxels)
        if _hold_refusals(r.outcomes, refused):
            r.best = _repick(r.outcomes, r.best)
        o = r.outcomes[r.best] if r.best is not None else None
        rows.append({"pitch": st.pitch, "mass": _weigh(o.report) if o is not None else None,
                     "passes": bool(o is not None and o.passes), "outcomes": len(r.outcomes)})
    passing = [i for i, x in enumerate(rows) if x["passes"]]
    k = min(passing, key=lambda i: rows[i]["mass"]) if passing else 0
    r = results[k]
    rows[k]["picked"] = True
    r.starts = rows
    r.study = study
    r.seconds = time.time() - t0
    return r


def run_study(study: Study, on_progress=None, should_stop=None) -> StudyResult:
    """on_progress(event: dict, xphys | None) is called with
    {"stage": "domain"|"optimize"|"mesh"|"verify"|"outcome", ...}.

    With several materials, the goal is solved for each (a stiffer material
    meets a deflection limit with less of it, a denser one weighs more for
    the same shape) and the outcomes are pooled; `best` is the lightest that
    passes, or the lightest overall when the goal has no pass/fail."""
    import dataclasses

    from .domain import wall_pitch
    wp = wall_pitch(study)
    if wp is not None:
        # a pinned wall sets the cell (domain.wall_pitch)
        study = dataclasses.replace(study, pitch=wp)
    from .rebuild import carried_study, seed_carry
    carry = seed_carry()
    if carry is not None:
        # `loadpath rebuild`'s step tier: on the grid the previous design is on and no other, built the way the
        # previous run settled (its direction and its word on supports) and by the search that made it
        study = carried_study(study, carry)

    if study.process is not None and study.process.build == "auto":
        # compare build directions for the free design on supports, search
        # it, then decide at the fraction it was delivered at whether
        # growing it self-supporting is cheaper (orient.settle_supports)
        from .orient import choose_build_direction, settle_supports

        free = choose_build_direction(study, on_progress=on_progress, self_supporting=False)["study"]
        return settle_supports(study, run_study(free, on_progress, should_stop),
                               lambda st: run_study(st, on_progress, should_stop), on_progress,
                               should_stop=should_stop)
    proc = study.process
    if proc is not None and proc.overhangs and not proc.overhangs_declared and proc.build is not None:
        # A named build direction says which way the layers lie. It does not
        # say "no supports": supports cost material, time and a scarred face,
        # and an FDM or LPBF part is printed on them every day. Held as a law
        # instead, the overhang rule gave nothing at all wherever the drawn
        # interfaces cannot stand on the bed by themselves: a hinge leaf
        # printed flat, its knuckle hanging 3 mm under the leaf, came out as
        # a knuckle and two screw rings with no leaf between them, safety
        # factor 0 at every fraction. So the same decision "auto" makes, in
        # the one direction named: the free design on supports first, then
        # self-supporting where that is cheaper to make at the delivered
        # fraction. `"overhangs": true` in the process asks for the rule
        # outright, false for supports outright.
        from .orient import settle_supports

        base = dataclasses.replace(study, print_direction=None)
        free = dataclasses.replace(base, process=dataclasses.replace(proc, overhangs=False,
                                                                     overhangs_declared=True))
        return settle_supports(base, run_study(free, on_progress, should_stop),
                               lambda st: run_study(st, on_progress, should_stop), on_progress,
                               candidates=[proc.build], should_stop=should_stop)
    mats = study.materials or [study.material]
    if len(mats) == 1:
        if study.goal.method == "auto":
            # the search (with its restarts and pitch starts), then perhaps
            # the constrained method once
            r = (_run_auto_staged if _one_grid_first(study) else _run_auto)(
                study, on_progress, should_stop, search=lambda st: _run_restarts(st, on_progress, should_stop))
        else:
            r = _run_restarts(study, on_progress, should_stop)
        return _castability(_build_sim(_print_tolerance(_slice(_process_checks(r, on_progress), on_progress), on_progress), on_progress), on_progress)
    t0 = time.time()
    outcomes, warnings, domain = [], [], None
    for r in _parallel([dataclasses.replace(study, material=m, materials=[m]) for m in mats],
                       on_progress, should_stop):
        outcomes.extend(r.outcomes)
        warnings.extend(w for w in r.warnings if w not in warnings)
        domain = domain or r.domain
    passing = [i for i, o in enumerate(outcomes) if o.passes]
    pool = passing if passing else ([] if any(o.passes is False for o in outcomes) else range(len(outcomes)))
    best = min(pool, key=lambda i: _weigh(outcomes[i].report)) if pool else None
    return _castability(_build_sim(_print_tolerance(_slice(_process_checks(
        StudyResult(study=study, domain=domain, outcomes=outcomes, best=best, seconds=time.time() - t0,
                    warnings=warnings), on_progress), on_progress), on_progress), on_progress), on_progress)


# goal.restarts: the k-th search starts at the goal's volumeFraction times
# RESTART_STARTS[k] (the first is the study as written; then below, above,
# further below, further above)
RESTART_STARTS = (1.0, 0.8, 1.25, 0.65, 1.5, 0.55, 1.75, 0.45)


def _toward_block(nxt: float, m: float, lo_fail, block_margin) -> float:
    """The search's next fraction `nxt` (a step in proportion to the margin
    missing), carried at least to where the line from the highest failing
    fraction `lo_fail` = (vf, margin) to the solid block (fill 1, margin
    `block_margin`) crosses the target. The block is a design that passes;
    a step in proportion to the margin assumes the margin grows with the
    material, and where a seat or a bore the search cannot change sets the
    peak it barely grows, which the block shows: a corner bracket whose
    block read 1.11 read 0.89-0.98 from 30% to 55% fill, five parts short of
    passing. Unchanged when the block is unread, fails, or the last part
    passed."""
    if lo_fail is None or block_margin is None or m >= 1.0 or block_margin <= lo_fail[1]:
        return nxt
    v1, m1 = lo_fail
    return max(nxt, v1 + (1.05 - m1) / (block_margin - m1) * (1.0 - v1))


# study.raw key under which _envelope_first hands the block's reading to the
# pitch starts' searches (taken off the study they deliver: _run_pitches)
_BOUND_KEY = "_envelopeRead"


def _nothing_to_design(study: Study, domain) -> bool:
    """Whether what the study draws leaves the optimizer no room: fewer free cells than one member's cube (minMember
    a side). A lid that is all skin is one; its two stray cells were searched over ten fractions, the same part each."""
    side = max(float(study.min_member or 0.0) / domain.pitch, 1.0)
    return int((~domain.preserve).sum()) < side ** 3


def _drawn_note(study: Study, report: dict, passes: bool) -> str:
    """Why a study with no room was not searched, and what to change when its part does not hold."""
    head = ("nothing to design: the skin, mounts and other regions the study keeps fill the design space, so the part "
            "is checked as drawn")
    if passes:
        return head + " and delivered"
    m, g = report.get("margin"), study.goal
    short = f" ({m:.2f} of the goal" + (f", safety factor {report['safetyFactor']:.2f} of {g.safety_factor:g})"
                                         if g.safety_factor and report.get("safetyFactor") else ")") if m is not None else ""
    c = max((c for c in report.get("cases") or [] if c.get("peakAt") is not None), key=lambda c: c.get("peakStress") or 0.0,
            default=None)
    at = "the region at the peak"
    if c is not None:
        P = np.asarray([c["peakAt"]], float)
        near = min(study.preserve, key=lambda q: float(q.shape.sdf(P)[0]), default=None)
        at = (f"{near.id} " if near is not None else "the part ") + f"at {np.round(P[0], 1).tolist()}, where case " \
            f"{c['name']!r} peaks"
    return head + f", and it falls short{short}. No search can mend that: strengthen {at}, or give the space more depth there"


def _envelope_first(st: Study, on_progress, should_stop):
    """Before a small study's searches are started side by side: the whole
    design space as one solid block, read once. Returns that result when
    the goal is out of reach inside the envelope (bound_note); else the
    study carrying the block's reading for the searches (_BOUND_KEY), or
    None when there is none.

    Each search asks this of itself after two failed parts. Side by side on
    three grids that is six optimizations and three blocks to say one thing:
    a packaged shelf bracket given a deflection limit its block cannot meet
    took 545 s to say so (201 s on one grid), where the block alone is 61 s.
    A study that can be met pays that minute once; on the held-out parts
    four in eleven first tries could not be, which is why it is paid where
    the waste is threefold and not on every run."""
    g = st.goal
    if os.environ.get("LOADPATH_BOUND") == "0" or (g.safety_factor is None and g.max_deflection is None) \
            or g.method == "constrained":
        return None
    prefetch = _TetPrefetch()
    try:
        r = _search(st, on_progress, should_stop, False, prefetch, bound_only=True)
    except Exception:  # noqa: BLE001 - a block that cannot be read is no answer: the searches run as before
        return None
    finally:
        prefetch.close()
    o = r.outcomes[-1] if r.outcomes else None
    if o is not None and ((o.report.get("bound") or {}).get("outOfReach") or o.optimizer.get("asDrawn")):
        return r
    if o is not None and o.report.get("margin") is not None:
        # in reach: the searches carry what the block read (_BOUND_KEY)
        import dataclasses

        return dataclasses.replace(st, raw=dict(st.raw or {}, **{_BOUND_KEY: {
            "margin": float(o.report["margin"]), "passes": bool(o.passes)}}))
    return None


def _run_restarts(study: Study, on_progress=None, should_stop=None) -> StudyResult:
    """goal.restarts searches from different starting fractions, pooled: the
    outcomes of all, `best` the lightest of the searches' own (confirmed)
    picks. Each search's other outcomes keep their in-loop readings only, so
    they are not candidates."""
    import dataclasses

    def search(st):
        starts = pitch_starts(st)
        if starts <= 1:
            return _run_single(st, on_progress, should_stop)
        first = _envelope_first(st, on_progress, should_stop)
        if isinstance(first, StudyResult):
            return first
        r = _run_pitches(first or st, starts, on_progress, should_stop)
        r.study = st
        return r

    g = study.goal
    n = min(g.restarts, len(RESTART_STARTS))
    if n <= 1 or (g.safety_factor is None and g.max_deflection is None):
        return search(study)
    t0 = time.time()
    vf0 = float(g.volume_fraction or 0.3)
    outcomes, picks, warnings, domain = [], [], [], None
    for k in range(n):
        if k and should_stop is not None and should_stop():
            break
        vf = float(np.clip(vf0 * RESTART_STARTS[k], _VF_MIN, _VF_MAX))
        if on_progress is not None:
            on_progress({"stage": "restart", "run": k + 1, "of": n, "volumeFraction": vf}, None)
        st = dataclasses.replace(study, goal=dataclasses.replace(g, volume_fraction=vf))
        r = search(st)
        for o in r.outcomes:
            o.report["restart"] = k + 1
        if r.best is not None:
            picks.append(len(outcomes) + r.best)
        outcomes.extend(r.outcomes)
        warnings.extend(w for w in r.warnings if w not in warnings)
        domain = domain or r.domain
    _hold_refusals(outcomes)
    ok = [i for i in picks if outcomes[i].passes]
    pool = ok or picks
    best = min(pool, key=lambda i: _weigh(outcomes[i].report)) if pool else None
    if domain is not None:
        domain = dict(domain, restarts=[{"run": outcomes[i].report.get("restart"),
                                         "volumeFraction": outcomes[i].volume_fraction,
                                         "mass": outcomes[i].report.get("mass"), "passes": outcomes[i].passes}
                                        for i in picks])
    return StudyResult(study=study, domain=domain, outcomes=outcomes, best=best,
                       seconds=time.time() - t0, warnings=warnings)


def _castability(result: StudyResult, on_progress=None) -> StudyResult:
    """casting.process: pour the delivered outcome (casting.py) into its
    report as "castability" (solidification, shrinkage and what feeds it,
    risers, porosity, filling), with its warnings."""
    fd = result.study.foundry
    if fd is None or result.best is None:
        return result
    o = result.outcomes[result.best]
    if getattr(o, "mesh", None) is None:
        return result
    from .casting import cast_part

    if on_progress is not None:
        on_progress({"stage": "castability", "process": fd["process"]}, None)
    try:
        rep, _ = cast_part(o.mesh, **fd)
    except Exception as exc:  # noqa: BLE001 - a failed pour leaves the part's report standing
        rep = {"process": fd["process"], "error": f"{type(exc).__name__}: {exc}", "warnings": []}
    o.report["castability"] = rep
    o.report.setdefault("warnings", []).extend(f"casting: {w}" for w in rep.get("warnings", []))
    return result


def _build_sim(result: StudyResult, on_progress=None) -> StudyResult:
    """buildSim: simulate printing the delivered outcome (buildsim.py) into
    its report as "buildSim" (distortion, residual stress, recoater lift,
    bed peel), with its warnings; with compensate, also a pre-distorted
    mesh on the outcome (`compensated`, written as <name>-compensated.stl)."""
    bs = result.study.build_sim
    if bs is None:
        return result
    if result.best is None:
        if bs.get("printSetup"):
            return _print_setup_rescue(result, on_progress)
        return result
    o = result.outcomes[result.best]
    if getattr(o, "mesh", None) is None:
        return result
    import dataclasses as _dc
    from .buildsim import compensate_mesh, simulate_part

    st = result.study
    mat = (o.report.get("material") or {}).get("name") or bs["setup"].material
    setup = _dc.replace(bs["setup"], material=mat)
    build = st.process.build if st.process is not None and st.process.build not in (None, "auto") else "+z"
    if st.print_direction is not None:
        build = st.print_direction
    if on_progress is not None:
        on_progress({"stage": "buildSim", "process": setup.process}, None)
    try:
        if bs["compensate"]:
            comp, crep = compensate_mesh(o.mesh, setup, build=build, iterations=bs["iterations"], cells=bs["cells"])
            rep = simulate_part(o.mesh, setup, pitch=crep["pitch"], build=build).report
            rep["compensation"] = crep
            o.compensated = comp
        else:
            rep = simulate_part(o.mesh, setup, build=build, cells=bs["cells"]).report
    except Exception as exc:  # noqa: BLE001 - a failed simulation leaves the part's report standing
        rep = {"process": setup.process, "error": f"{type(exc).__name__}: {exc}", "warnings": []}
    o.report["buildSim"] = rep
    o.report.setdefault("warnings", []).extend(rep.get("warnings", []))
    if bs.get("printSetup"):
        # FDM: rank orientation, material, bed temperature and brim for this part
        from .printsetup import search_print_setup
        if on_progress is not None:
            on_progress({"stage": "printSetup"}, None)
        try:
            ps = search_print_setup(st, o.mesh, cells=min(bs["cells"], 4000), **bs["printSetup"])
            o.report["printSetup"] = ps
        except Exception as exc:  # noqa: BLE001 - the search is advice; the part's report stands
            o.report["printSetup"] = {"error": f"{type(exc).__name__}: {exc}"}
    return result


def _print_tolerance(result: StudyResult, on_progress=None) -> StudyResult:
    """goal.printTolerance: the delivered outcome's safety factor with its walls thinned by the process accuracy
    (printtolerance.py), into its report as "printTolerance", with a warning when it falls below the goal. A reading
    only: `passes` is not touched."""
    want = result.study.goal.print_tolerance
    if want is False or result.best is None:
        return result
    o = result.outcomes[result.best]
    if getattr(o, "mesh", None) is None:
        return result
    from . import printtolerance

    if want is None:
        # asked for by nobody: only where it can be read, and quietly where it cannot
        if (o.report.get("confirm") or {}).get("method") != "tet" or result.study.goal.safety_factor is None \
                or printtolerance.accuracy(result.study, (o.report.get("material") or {}).get("name"))[0] is None:
            return result

    if on_progress is not None:
        on_progress({"stage": "printTolerance"}, None)
    conf = o.report.get("confirm") or {}
    try:
        block = printtolerance.check(result.study, o, conf.get("contactBand"))
    except Exception as exc:  # noqa: BLE001 - a failed reading leaves the part's report standing
        block = {"checked": False, "reason": f"{type(exc).__name__}: {exc}"}
    o.report["printTolerance"] = block
    line = printtolerance.warning(block)
    if line:
        o.report.setdefault("warnings", []).append(line)
    elif not block.get("checked"):
        o.report.setdefault("warnings", []).append(f"printTolerance was not checked: {block['reason']}")
    return result


def _build_label(study):
    from .printsetup import _build_name
    return _build_name(study)


def _print_setup_rescue(result: StudyResult, on_progress=None) -> StudyResult:
    """No outcome passed (an FDM warp limit the shape cannot meet): run the
    print setup search on the lightest outcome that meets the rest of the
    goal, so the report says which orientation, material, bed temperature
    and brim would make it pass."""
    from .printsetup import search_print_setup
    st, bs = result.study, result.study.build_sim
    sf = st.goal.safety_factor

    def ok(o):
        return sf is None or (o.report.get("safetyFactor") or 0.0) >= sf

    pool = [o for o in result.outcomes if getattr(o, "mesh", None) is not None and ok(o)]
    if not pool:
        return result
    o = min(pool, key=lambda q: _weigh(q.report))
    if on_progress is not None:
        on_progress({"stage": "printSetup"}, None)
    try:
        ps = search_print_setup(st, o.mesh, cells=min(bs["cells"], 4000), **bs["printSetup"])
    except Exception as exc:  # noqa: BLE001
        ps = {"error": f"{type(exc).__name__}: {exc}"}
    o.report["printSetup"] = ps
    b = ps.get("best")
    re = ps.get("rerun")
    if not (b and b.get("passes")) and re and bs["printSetup"].get("reoptimize", True):
        # no setup makes this shape pass: re-optimize for the setup with
        # room under the warp limit and the most strength per gram
        from .printsetup import study_for
        if on_progress is not None:
            on_progress({"stage": "printSetup", "rerun": {k: re[k] for k in ("material", "build", "bed", "brim")}},
                        None)
        again = run_study(study_for(st, re), on_progress)
        again.warnings.insert(0, f"no outcome met the warp limit as {st.material.name}, build "
                                 f"{_build_label(st)}; re-optimized for {re['material']}, build {re['build']}, "
                                 f"bed {re['bed']:g} C" + (f", {re['brim']:g} mm brim" if re["brim"] else "")
                                 + " (report printSetup has the search)")
        if again.best is not None:
            again.outcomes[again.best].report["printSetup"] = {**ps, "reoptimizedFor": re}
        return again
    if b and b.get("passes"):
        result.warnings.append(
            f"no outcome met the warp limit as set up; the {o.volume_fraction:.0%} outcome does printed as "
            f"{b['material']}, build {b['build']}, bed {b['bed']:g} C"
            + (f", {b['brim']:g} mm brim" if b["brim"] else "") + f" ({b['mass']:.1f} g, lifts {b['lift']:.2f} mm, "
            f"SF {b['safetyFactor']:.2f}): set that in the study and run it again (report printSetup)")
    return result


def _process_checks(result: StudyResult, on_progress=None) -> StudyResult:
    """Powder-bed polymer and resin parts: the process checks
    (processcheck.check_process) on the delivered outcome, into its report
    as "process", with its warnings added to the outcome's. Every printed
    process also gets Materialize's published limits, the material id to
    quote it as and the build-volume fit, as "materialize"
    (dfm_reference.review)."""
    proc = result.study.process
    if proc is None or result.best is None:
        return result
    from .processcheck import RULES, check_process

    o = result.outcomes[result.best]
    if getattr(o, "mesh", None) is None:
        return result
    if proc.kind not in RULES:
        # FDM, metal, jetting: Materialize's limits and build volume only
        # (dfm_reference); their print checks are printcheck's
        from .dfm_reference import review

        mat = (o.report.get("material") or {}).get("name")
        ref = review(proc.kind, mat, extents=o.mesh.extents, wall_floor=proc.min_feature)
        if ref is not None:
            o.report["materialize"] = ref
            o.report.setdefault("warnings", []).extend(ref["warnings"])
        return result
    if on_progress is not None:
        on_progress({"stage": "process", "process": proc.kind}, None)
    try:
        mat = _material_named((o.report.get("material") or {}).get("name"), result.study)
        rep = check_process(o.mesh, proc, material=mat, drawn=[(r.id, r.shape) for r in result.study.preserve])
    except Exception as exc:  # noqa: BLE001 - a failed check leaves the part's report standing
        rep = {"process": proc.kind, "error": f"{type(exc).__name__}: {exc}", "ok": None, "warnings": []}
    o.report["process"] = rep
    if rep.get("materialize") is not None:
        o.report["materialize"] = rep["materialize"]
    o.report.setdefault("warnings", []).extend(rep.get("warnings", []))
    return result


# goal.minimize -> the slicer report's number it minimizes
_SLICED_COST = {"printTime": "printTime", "filament": "filamentVolume"}
# graded infill is sized for at most this many passing outcomes when the
# goal picks by print time (each is a few FEA solves)
_GRADE_CANDIDATES = 3


def _slice(result: StudyResult, on_progress=None) -> StudyResult:
    """FDM: slice every outcome (slicer.slice_mesh) for print time, filament
    and support, into its report as "slicer"; size graded infill
    (infill.py) when `slicer.grade` asks; and with goal.minimize printTime or
    filament, deliver the passing outcome that is cheapest by it rather than
    the lightest."""
    study = result.study
    opts = study.slicer
    if opts is None or opts.enabled is False or not result.outcomes:
        return result
    from .slicer import find_slicer, slice_mesh

    goal = study.goal
    if find_slicer(opts.executable) is None:
        if opts.enabled is True or goal.minimize != "mass" or opts.grade is not None:
            result.warnings.append("no slicer found, so print time and filament were not measured (and the "
                                   "outcome is the lightest): install PrusaSlicer, or set LOADPATH_SLICER")
        return result
    build = study.process.build if study.process.build != "auto" else None
    for i, o in enumerate(result.outcomes):
        if getattr(o, "mesh", None) is None:
            continue
        if on_progress is not None:
            on_progress({"stage": "slice", "volumeFraction": o.volume_fraction}, None)
        mat = _material_named((o.report.get("material") or {}).get("name"), study)
        try:
            o.report["slicer"] = slice_mesh(o.mesh, build, mat, opts, name=f"{study.name}-{i}")
        except Exception as exc:  # noqa: BLE001 - a failed slice leaves the part's report standing
            o.report["slicer"] = {"error": f"{type(exc).__name__}: {exc}"}
    cost = _SLICED_COST.get(goal.minimize)
    pool = [i for i, o in enumerate(result.outcomes) if o.passes] if any(o.passes is not None
                                                                       for o in result.outcomes) else []
    if opts.grade is not None:
        if cost is not None and pool:
            light = sorted(pool, key=lambda i: _weigh(result.outcomes[i].report))[:_GRADE_CANDIDATES]
            todo = sorted(set(light) | ({result.best} if result.best is not None else set()))
        else:
            todo = [result.best] if result.best is not None else []
        for i in todo:
            _grade(result, i, opts, on_progress)
    if cost is not None and pool:
        def sliced(i):
            # the cheaper of its solid and graded prints: both are checked,
            # and a thin part can print slower graded (region boundaries)
            r = result.outcomes[i].report
            vals = [(r.get(k) or {}).get(cost) for k in ("slicer",)] + \
                [((r.get("graded") or {}).get("slicer") or {}).get(cost)]
            vals = [v for v in vals if v is not None]
            return min(vals) if vals else float("inf")
        pick = min(pool, key=lambda i: (sliced(i), _weigh(result.outcomes[i].report)))
        if sliced(pick) < float("inf") and pick != result.best:
            prev = result.best
            result.best = pick
            if opts.grade is not None and result.outcomes[pick].grading is None:
                _grade(result, pick, opts, on_progress)
            result.warnings.append(
                f"goal.minimize {goal.minimize}: delivered outcome {pick} (vf {result.outcomes[pick].volume_fraction:.3f}, "
                f"{result.outcomes[pick].report['mass']:.1f} g) over the lightest passing, outcome {prev}")
    return result


def _grade(result: StudyResult, i: int, opts, on_progress=None) -> None:
    """Graded infill for outcome i: report["graded"] (sizing, and its slice
    next to the solid one) and o.grading (the modifier meshes)."""
    from .infill import GradeOptions, grade_infill
    from .slicer import slice_mesh

    study = result.study
    o = result.outcomes[i]
    mat = _material_named((o.report.get("material") or {}).get("name"), study)
    import dataclasses
    st = dataclasses.replace(study, material=mat, materials=[mat])
    if on_progress is not None:
        on_progress({"stage": "grade", "volumeFraction": o.volume_fraction}, None)
    try:
        g = grade_infill(st, o.mesh, o.report, GradeOptions.from_spec(opts.grade, study.goal.safety_factor))
    except Exception as exc:  # noqa: BLE001
        o.report["graded"] = {"error": f"{type(exc).__name__}: {exc}"}
        return
    o.grading = g
    rep = {k: v for k, v in g.items() if k not in ("modifiers", "history")}
    rep["modifiers"] = [{"name": m["name"], "settings": m["settings"], "faces": int(len(m["mesh"].faces))}
                        for m in g["modifiers"]]
    build = study.process.build if study.process.build != "auto" else None
    try:
        rep["slicer"] = slice_mesh(o.mesh, build, mat, opts, name=f"{study.name}-{i}-graded",
                                   object_settings=g["objectSettings"], modifiers=g["modifiers"])
        solid = o.report.get("slicer") or {}
        if solid.get("printTime") and rep["slicer"].get("printTime"):
            rep["printTimeSaved"] = 1.0 - rep["slicer"]["printTime"] / solid["printTime"]
            rep["filamentSaved"] = 1.0 - rep["slicer"]["filamentVolume"] / solid["filamentVolume"]
    except Exception as exc:  # noqa: BLE001
        rep["slicer"] = {"error": f"{type(exc).__name__}: {exc}"}
    goal = study.goal.safety_factor
    if goal and g["safetyFactor"] < goal:
        o.report.setdefault("warnings", []).append(
            f"graded infill reads SF {g['safetyFactor']:.2f} under the goal's {goal:g}: print the solid 3MF")
    o.report["graded"] = rep



def mesh_fidelity(domain, xphys, mesh) -> dict | None:
    """How much of the optimized field the delivered mesh kept: the share of
    solid cells (xphys > 0.5) whose centre lies outside the mesh, overall, on
    the surface of the solid, and in thin members (gone under a one-cell
    opening). The camera boom (2026-11-01) lost 21% of its solid cells: 44%
    of its thin members and 34% of its surface cells, against 8% inside.
    Meshed, it read 16x softer than the optimizer's own model on the same
    grid and supports, so the run reported SF 0.99 for a field that carries
    the load with room to spare."""
    from scipy import ndimage

    from .voxels import mesh_solid

    solid = np.asarray(xphys) > 0.5
    if getattr(domain, "stock", None) is not None:
        solid = solid & ~domain.stock      # a bought member's cells are the member, not print (stock.py)
    if getattr(domain, "walls", None) is not None:
        # a thin drawn wall crosses its cells off-centre (thinwall.py): the
        # wall is there in the mesh though the cell's centre is in the air
        solid = solid & ~domain.walls
    if not solid.any() or mesh is None or len(getattr(mesh, "faces", ())) == 0:
        return None
    # sampled on the optimizer's own grid: each voxel centre is a cell centre
    # (at half the pitch a cell centre is a voxel corner, and the voxel read
    # for it sat a quarter cell toward -x, -y, -z: the arm link read 14% lost
    # with 3% of its centres outside the mesh, nearly all on the -z face)
    step = float(domain.pitch)
    lo = np.asarray(domain.origin, float)
    hi = lo + np.asarray(domain.dims) * domain.pitch
    try:
        g, org, *_ = mesh_solid(mesh, step, pad=2, bounds=(lo, hi))
    except (MemoryError, ValueError):
        return None
    c = domain.mesh.elem_centers()
    ijk = np.clip(np.rint((c - np.asarray(org)) / step).astype(int), 0, np.array(g.shape) - 1)
    inside = g[tuple(ijk.T)]
    at = tuple(domain.mesh.elem_ijk.T)
    grid = np.zeros(domain.dims, bool)
    grid[at] = solid
    cross = ndimage.generate_binary_structure(3, 1)
    thin = (grid & ~ndimage.binary_opening(grid, structure=cross))[at]
    surface = (grid & ~ndimage.binary_erosion(grid, structure=cross))[at] & ~thin
    lost = solid & ~inside

    def share(m):
        return float((lost & m).sum() / max(int(m.sum()), 1))

    return {"lostSolidCells": share(solid), "lostThinCells": share(thin), "lostSurfaceCells": share(surface),
            "thinCells": float(thin.sum() / solid.sum())}


MESH_LOSS_WARN = 0.10

# A fragment meshing cut loose and dropped is reported when the field had
# it joined to the part (a reconstruction artifact: any of it past this
# share of the part's volume), or when the drop is large anyway.
FRAGMENT_SEVERED_WARN = 0.005
FRAGMENT_DROPPED_WARN = 0.02


def fragment_warnings(rinfo: dict | None, mesh) -> list[str]:
    """Warnings for material reconstruction dropped as loose fragments.

    The fan plate's ribs were severed at its duct rim's face by meshing and
    dropped as fragments: 113-137 cm^3 of a 468 cm^3 design, and the only
    word of it was the mesh-fidelity warning's share of lost cells. Say how
    much went, where, and whether the optimized field had it joined to the
    part (then it is meshing's fault, not the design's)."""
    if not rinfo:
        return []
    dropped = float(rinfo.get("droppedFragmentVolume") or 0.0)
    if dropped <= 0.0:
        return []
    vol = max(float(getattr(mesh, "volume", 0.0) or 0.0), 1e-9)
    severed = float(rinfo.get("severedFragmentVolume") or 0.0)
    frags = rinfo.get("droppedFragments") or []

    def where(fs):
        return "; ".join(f"{f['volume']:.0f} mm^3 at x {f['bboxMin'][0]:.1f}..{f['bboxMax'][0]:.1f}, "
                         f"y {f['bboxMin'][1]:.1f}..{f['bboxMax'][1]:.1f}, z {f['bboxMin'][2]:.1f}..{f['bboxMax'][2]:.1f}"
                         for f in fs[:3])

    out = []
    if severed > FRAGMENT_SEVERED_WARN * vol:
        cut = [f for f in frags if f.get("connectedInField")]
        out.append(
            f"meshing cut {severed:.0f} mm^3 ({severed / vol:.0%} of the delivered part) loose from material the "
            f"optimized field had joined to the part, and dropped it ({where(cut)}): a reconstruction artifact, "
            "not the design. The delivered part is lighter and weaker than the one optimized, so a search goes "
            "heavier than it needs. Re-mesh the saved field (`loadpath remesh`) after a fix, or report it with "
            "the study and the field.")
    elif dropped > FRAGMENT_DROPPED_WARN * vol:
        out.append(f"meshing dropped {dropped:.0f} mm^3 ({dropped / vol:.0%} of the delivered part) as loose "
                   f"fragments the optimized field also had apart from the part ({where(frags)}).")
    return out

def _material_named(name, study):
    """The study's Material called `name` (a study can try several)."""
    for m in study.materials or [study.material]:
        if m.name == name:
            return m
    return study.material


# off by default: on the wrist case it cost 8,600 s (689 -> 9,293 s) and found no passing part (best 12.3 g at SF 0.71)
_CONSTRAINED_ON_FAIL = os.environ.get("LOADPATH_CONSTRAINED_ON_FAIL", "0") == "1"


def _constrained_applies(study: Study) -> bool:
    # A load through a body (mate.py) needs a safety factor: it is what limits the joint's stress (Limits.joint), and
    # without that limit contact is free to this method, and it held a bike light on two fingertips.
    goal = study.goal
    return (goal.safety_factor is not None or goal.max_deflection is not None) \
        and study.gravity is None and not _durability_drives(study) and not goal.clearances \
        and study.access is None and study.max_member is None and not study.inertia_relief \
        and not any(getattr(c, "impact", None) is not None for c in study.load_cases) \
        and not any(ld.direction for c in study.load_cases for ld in c.loads) \
        and not any(getattr(c, "safety_factor", None) for c in study.load_cases) \
        and (goal.safety_factor is not None or not mated_loads(study))


def _run_auto(study: Study, on_progress=None, should_stop=None, search=None) -> StudyResult:
    """goal.method auto: the search, then the constrained method only when the
    search's part idles (stressUtilization under _AUTO_UTILIZATION), or as
    a probe that stops once it cannot win (under _AUTO_PROBE_UTILIZATION),
    keeping the lighter passing part. The constrained method costs about as much as
    the search again, so it runs only where it tends to win."""
    import dataclasses

    goal = study.goal
    st = dataclasses.replace(study, goal=dataclasses.replace(goal, method="search"))
    cst = dataclasses.replace(study, goal=dataclasses.replace(goal, method="constrained"))
    from .domain import wall_pitch
    wp = wall_pitch(cst)
    if wp is not None:
        # a pinned wall the constrained method's own grid is too coarse for
        # (domain.wall_pitch: under a cell as cut cells, thinwall.py)
        cst = dataclasses.replace(cst, pitch=wp)
    spec = _Speculative(cst) if _Speculative.wanted(study, st) else None
    try:
        return _run_auto_rest(study, st, cst, spec, on_progress, should_stop, search)
    finally:
        if spec is not None:
            spec.cancel()


# What another grid's search can take off the first one's part: on 15 of 16 cases 20% or less, on 12 of them nothing
# (the lightest of pitches 1, 1.01 and 1.02 against the first, bench/results/pitch_starts.json)
GRID_GAIN = 0.2


def _one_grid_first(study: Study) -> bool:
    """Whether the search's other grids wait for the constrained method (_run_auto_staged): only where the study left
    the grids to loadpath and that method can apply. A joint that holds the body (mate.joint_holds) keeps the
    search's part always, so its grids start together."""
    return (study.raw.get("resolution") or {}).get("pitchStarts", "auto") == "auto" and study.goal.restarts <= 1 \
        and pitch_starts(study) > 1 and _constrained_applies(study) and not joint_holds(study)


def _run_auto_staged(study: Study, on_progress=None, should_stop=None, search=None) -> StudyResult:
    """goal.method auto on several grids: the search on the first, the constrained method against its part, and the
    search on the other grids only when they could still matter.

    The constrained method takes nothing from the searches; their part is only what it is weighed against. So where
    its part is lighter than the first grid's by more than another grid has been seen to gain (GRID_GAIN), the other
    grids are not run. Otherwise they are, and the lightest part of all is kept: what the three grids first would have
    given. The shelf bracket (39.6 g from one grid, 19.7 constrained): 86 minutes on three grids, 37 this way, the
    same part. An explicit resolution.pitchStarts runs every grid at once."""
    import dataclasses

    raw = dict(study.raw, resolution=dict(study.raw.get("resolution") or {}, pitchStarts=1))
    r = _run_auto(dataclasses.replace(study, raw=raw), on_progress, should_stop, search)
    r.study = study
    choice = r.choice or {}
    n = pitch_starts(study)
    bounds = [o.report for o in r.outcomes if o.report.get("bound")]
    won = choice.get("method") == "constrained"
    if won and choice["constrainedMass"] <= (1.0 - GRID_GAIN) * (choice.get("searchMass") or 0.0):
        r.choice = dict(choice, gridsSkipped=n - 1)
        return r
    if any(b["bound"].get("outOfReach") for b in bounds) or any(o.optimizer.get("asDrawn") for o in r.outcomes) \
            or (should_stop is not None and should_stop()):
        return r
    st = dataclasses.replace(study, goal=dataclasses.replace(study.goal, method="search"))
    block = next((b for b in bounds if b.get("margin") is not None), None)
    if block is not None:
        st = dataclasses.replace(st, raw=dict(st.raw, **{_BOUND_KEY: {
            "margin": float(block["margin"]), "passes": float(block["margin"]) >= 1.0}}))
    both = _run_pitches(st, n, on_progress, should_stop, first=r)
    both.study = study
    if both is r:
        return r
    if "constrainedMass" in choice:     # tried against a heavier part than this one, and no lighter than it
        mass = _weigh(both.outcomes[both.best].report) if both.best is not None else choice.get("searchMass")
        both.choice = dict(choice, method="search", searchMass=mass)
        if won:
            both.choice["reason"] = f"another grid's search part, {mass:.1f} g, against constrained {choice['constrainedMass']:.1f} g"
        return both
    # another grid's part: whether the constrained method is for it is asked again
    return _run_auto(study, on_progress, should_stop, search=lambda _st: both)


def _run_auto_rest(study, st, cst, spec, on_progress, should_stop, search) -> StudyResult:
    import dataclasses

    goal = study.goal
    # `search` runs the search side (run_study: restarts and pitch starts)
    r = search(st) if search is not None else _run_single(st, on_progress, should_stop)
    choice = {"method": "search"}
    pick = r.outcomes[r.best] if r.best is not None else None
    if pick is None and r.outcomes and _CONSTRAINED_ON_FAIL:
        # no outcome passed (best is None): the one nearest to passing is the reference
        pick = max(r.outcomes, key=lambda q: _margin(study, q.report) or 0.0)
    u = pick.report.get("stressUtilization") if pick is not None else None
    if u is None and pick is not None and not pick.passes and _CONSTRAINED_ON_FAIL:
        u = 1.0           # it fails on what the load reads: stress is at its limit
    if u is not None:
        choice["stressUtilization"] = u
    # A search that finds no passing part is the case the constrained method is for: the search
    # designs on compliance and reads stress afterwards, so a spot that sets the stress (a wall
    # thinned beside a seat) fails every outcome at any mass, and the solid block went out as the
    # answer without the stress-constrained design being tried. Any passing constrained part
    # lighter than the failed part wins.
    failed = pick is not None and not pick.passes
    if pick is None or u is None or not _constrained_applies(study) or (failed and not _CONSTRAINED_ON_FAIL):
        choice["reason"] = "the constrained method does not apply" if pick is not None and pick.passes \
            else "no passing search part to compare"
        r.choice = choice
        return r
    if joint_holds(study):
        choice["reason"] = "a joint holds the body a load comes through: the search's part is kept (mate.py)"
        r.choice = choice
        return r
    rep = pick.report
    bound, idle = _deflection_bound(study, rep)
    if idle is not None:
        choice["idleCompliance"] = round(idle, 3)
    if bound:
        choice["reason"] = "deflection-bound: the search's compliance design is the right one"
        r.choice = choice
        return r
    from .verify import use_cut_cells
    limit = _AUTO_UTILIZATION_CUT if use_cut_cells(study) else _AUTO_UTILIZATION
    probe = u >= limit
    outer = u >= _AUTO_PROBE_UTILIZATION
    spare = _margin(study, rep)
    # A joint to a body a load comes through (mate.py) is no limit of the search's: it pays for contact by stiffness, so
    # what holds its part back can be the joint while its members look worked evenly. A shelf bracket whose shelf only
    # rests on it: 32 g from the search, 19.6 g from the method that holds the joint.
    if not failed and u >= _AUTO_PROBE_OUTER and not _strength_to_spare(spare) and not mated_loads(study):
        choice["reason"] = (f"stress utilization {u:.2f} >= {_AUTO_PROBE_OUTER}: "
                            "the search part is worked evenly")
        r.choice = choice
        return r
    if u >= _AUTO_PROBE_OUTER:
        choice["searchMargin"] = spare
    if should_stop is not None and should_stop():
        r.choice = choice
        return r
    left = _time_left(should_stop)
    if left is not None and left < 2.0 * r.seconds / max(1, len(r.outcomes)):
        # a constrained part runs on a finer grid and takes longer than a
        # search part: with less than two search parts' time left on the
        # clock it would be cut off half made
        choice["reason"] = "the time limit leaves no room for the constrained method"
        r.choice = choice
        return r
    if on_progress is not None:
        on_progress({"stage": "method", "method": "constrained", "stressUtilization": u,
                     **({"probe": True} if probe else {})}, None)
    # time box: the constrained method runs on a finer grid and took about
    # 2.9x the search on the yoke (2.5x cut it before its 16 g run); on the
    # wrist link it found no passing part in 90 minutes (the search: 24).
    # Past the budget the runs it has stand.
    # The buckling constraint's eigensolve roughly doubles a constrained
    # iteration on a full-size grid (10-25 s of 25-50 at 35k cells on the
    # wall bracket), so it gets twice the time.
    budget = _AUTO_BUDGET * (2.0 if goal.buckling and goal.safety_factor and _BUCKLING_IN_OPTIMIZER
                             and not probe else 1.0)
    from . import quick
    if quick.on():
        # a first look: as long as the search took, with no ten-minute floor
        # (the urdf tutorial's quick run spent 20 of its 30 CI minutes here)
        box = r.seconds
    else:
        box = max(600.0, budget * r.seconds)
    # the box runs from the constrained run's own start (a speculative one
    # started beside the search)
    start = spec.t0 if spec is not None else time.time()
    deadline = start + box
    done = [0]
    beaten = [None]   # a probe's failing part at or over the search's mass
    won = [False]     # a probe's passing part lighter than the search's
    promising = [False]   # ... or one near its mass with room to lighten
    settled = [False]
    far = [None]      # a passing part too heavy for its margin to make up (_out_of_reach)
    ms = _weigh(pick.report)

    pending = [None, False]   # a probe's last part, awaiting its tet confirm
    ratio_last = [None]       # the last constrained part's ratio over its target

    def loose() -> bool:
        """The box is a cost bound on a bonus the run may not need. When the
        run has a clock (--time-limit) with room for another part, a stage
        that already holds a lighter passing part and has not landed (its
        last ratio outside the accepted band [1, 1.12)), goes on to the
        clock instead: a 4 g snap clip's stage stopped at 1.20 over target
        with 22 of its 40 minutes unused, one step from the band; given that
        step it read 0.99 and stopped again, its bracket still open."""
        left = _time_left(should_stop)
        if left is None or not won[0] or ratio_last[0] is None or 1.0 <= ratio_last[0] < _CONSTRAINED_DONE \
                or not done[0]:
            return False
        return left > (time.time() - start) / done[0]

    def judge(event, margin=None):
        if beaten[0] is None and _probe_beaten(goal, event, ms, margin):
            beaten[0] = event.get("mass")
        won[0] = won[0] or _probe_won(event, ms, margin)
        mg = margin if margin is not None else event.get("margin")
        promising[0] = promising[0] or won[0] or (
            mg is not None and mg >= _PROBE_ROOM and (event.get("mass") or np.inf) < _PROBE_NEAR * ms)
        # judged between parts (after the tet confirm): stop here rather
        # than cut the next part short at the deadline
        if not quick.on() and _probe_settled(won[0], start, min(deadline, _deadline(should_stop) or np.inf),
                                             done[0]):
            settled[0] = True

    def progress(event, x):
        stage = event.get("stage")
        if probe:
            if stage == "confirm" and pending[0] is not None:
                pending[1] = True
            elif stage == "confirmed" and pending[0] is not None:
                # the tet reading stands over the voxel one (it lifts a
                # voxel safety factor by up to 2.5x)
                judge(pending[0], event.get("margin"))
                pending[0] = None
            elif pending[0] is not None and not pending[1]:
                judge(pending[0])
                pending[0] = None
        if stage == "outcome":
            done[0] += 1
            pending[0], pending[1] = event, False
        if event.get("reading") == "constrained" and event.get("ratio") is not None:
            ratio_last[0] = float(event["ratio"])
        if event.get("reading") == "constrained" and far[0] is None and _out_of_reach(event.get("mass"), event.get("ratio"), ms):
            far[0] = (event["mass"], event["ratio"])
        if on_progress is not None:
            on_progress(event, x)

    def user_stop():
        if probe and pending[0] is not None and not pending[1]:
            # the last part, with no tet confirm under way: judge it now,
            # not at the next event (the next part would start first)
            judge(pending[0])
            pending[0] = None
        # past the outer band: one part, kept going only if it is promising
        short = outer and done[0] >= 1 and pending[0] is None and not promising[0]
        return beaten[0] is not None or far[0] is not None or (settled[0] and not loose()) or short \
            or (should_stop is not None and should_stop())

    def stop():
        over = time.time() > deadline if quick.on() else _box_over(deadline, box, done[0])
        return (over and not loose()) or user_stop()
    # the run's own clock goes down with them (_deadline); a part cut off
    # at its stop that is no lighter than the search's is not checked
    user_stop.deadline = stop.deadline = _deadline(should_stop)
    user_stop.beat = stop.beat = ms
    # the largest tet over voxel reading of the search's confirmed parts (_reach_settled)
    # (none confirmed: no bound, every part gets its check)
    lifts = [float(q.tet_k) for q in r.outcomes if getattr(q, "tet_k", None) and np.isfinite(q.tet_k)]
    user_stop.lift = stop.lift = max(lifts) if lifts else None

    cstudy = dataclasses.replace(study, goal=dataclasses.replace(goal, method="constrained"))
    fit = _constrained_fit(cstudy)
    if fit is not None and fit.get("skip"):
        # the bonus must not take the run down: a shelf bracket's 78k-cell
        # constrained grid (4x maxElements) was OOM-killed at 6.3 GB on a
        # shared 15 GB box, and the search's passing part went with it
        choice["reason"] = fit["skip"]
        if on_progress is not None:
            on_progress({"stage": "warning", "message": fit["skip"]}, None)
        r.choice = choice
        return r
    if fit is not None and fit.get("pitch"):
        cstudy = dataclasses.replace(cstudy, pitch=fit["pitch"])
    if quick.on() and not study.pitch:
        # and on the search's own coarse grid, not the 4x finer one a full
        # run gives it
        from .domain import choose_pitch
        cstudy = dataclasses.replace(cstudy, pitch=max(choose_pitch(st), cstudy.pitch or 0.0))
    try:
        if spec is not None:
            # running since the search started (on cstudy: wanted() takes no
            # quick run and no grid made coarser for memory): the same time
            # box, from its start
            rc = spec.finish(box, progress, user_stop)
        else:
            rc = _run_single(cstudy, progress, stop, fallback=False)
    except Exception as exc:  # noqa: BLE001 - the constrained run is a bonus: any failure keeps the search's part
        choice["reason"] = f"the constrained method failed ({exc})"
        r.choice = choice
        return r
    mc = None
    if _hold_refusals(rc.outcomes, r.outcomes + rc.outcomes):
        rc.best = _repick(rc.outcomes, rc.best)
    if rc.best is not None and rc.outcomes[rc.best].passes:
        mc = _weigh(rc.outcomes[rc.best].report)
    unmade = None
    if mc is not None and mc < ms:
        # the lighter part must be one the process can make, where the
        # search's is (_makeable)
        best, unmade = _makeable(study, pick, rc, ms)
        if best != rc.best:
            rc.best = best
            mc = _weigh(rc.outcomes[best].report) if best is not None else None
        if unmade:
            choice["constrainedUnmakeable"] = unmade
    choice.update({"searchMass": ms, "constrainedMass": mc})
    if mc is not None and mc < ms:
        if probe:
            choice["probe"] = True
        if settled[0]:
            choice["probeSettled"] = True
        if outer:
            choice["probeOuter"] = True
        choice["method"] = "constrained"
        choice["reason"] = (f"stress utilization {u:.2f}: constrained {mc:.1f} g against "
                            f"search {ms:.1f} g")
        rc.choice = choice
        rc.seconds += r.seconds
        return rc
    if probe:
        choice["probe"] = True
    choice["reason"] = (f"stress utilization {u:.2f}: constrained "
                        + (f"{mc:.1f} g" if mc is not None
                           else "found no part the process check passes" if unmade else "found no passing part")
                        + f" against search {ms:.1f} g"
                        + (f" (probe stopped: a {beaten[0]:.1f} g part failed)" if beaten[0] is not None else "")
                        + (f" (stopped: a {far[0][0]:.1f} g part with {far[0][1]:.2f} to spare cannot be relaxed "
                           "to the search's mass)" if far[0] is not None else ""))
    if far[0] is not None:
        choice["outOfReach"] = {"mass": far[0][0], "ratio": far[0][1]}
    if settled[0]:
        choice["probeSettled"] = True
    if outer:
        choice["probeOuter"] = True
    r.choice = choice
    r.seconds += rc.seconds
    return r


def _deflection_bound(study: Study, rep: dict):
    """Is the search's part held by its stiffness, with strength to spare?
    Then the constrained method is not tried (_run_auto_rest). Returns
    (bound, idle compliance share or None).

    Deflection-bound: the worst load case sits at the limit (0.85 of it or
    more) and the part's safety factor has at least _DEFLECTION_ROOM times
    the goal. On parts like that the constrained method's solve is held by
    its deflection limit alone, which it reads on its eroded design and the
    delivered mesh does not keep (verified over optimizer deflection 0.73 to
    1.03 by layout): the arm link (SF 18 for 3) came out 55.7 g constrained
    against the search's 54.1 g in four times the time, and the upper arm's
    (SF 11 for 2) first constrained part weighed 334 g against 204.7 g after
    51 minutes. The motor mount, whose search part reads SF near 2.6 for 2,
    gets the constrained run and comes out 27.8 g against 30.0. The cut used
    to be 1.3 times the goal, and the motor mount's tet reading (2.607
    against 2.6) fell on either side of it run to run; 2 sits 1.5 times
    or more from each of those parts.

    The idle compliance share is what the search spent on stiffness a load
    case does not need: the sum over cases of their share of the compliance
    times (1 - deflection / the worst case's). The search minimizes the sum
    of compliances with the cases' weights, while the limit holds only the
    worst case, so a case that carries much of the compliance far under it
    is over-stiffened: the motor mount's belt-side push, 46% of the
    compliance at 0.6 of the belt-up deflection (share 0.19), where the
    constrained method, which holds only the limit, wins; the arm link's two
    cases both sit at the limit (0.008). The upper arm reads 0.37 (its axial
    push binds with 16% of the compliance), so the gap there is in the
    search's weighting of its cases, not in which method runs: the search
    now weights them by what binds (_binding). Reported in
    methodChoice.idleCompliance (of the search's last part, after that
    weighting); not used to decide."""
    goal = study.goal
    cases = [c for c in rep.get("cases") or [] if c.get("deflection") is not None]
    if not goal.max_deflection or not cases:
        return False, None
    worst = max(c["deflection"] for c in cases)
    idle = None
    weight = {c.name: float(getattr(c, "weight", None) or 1.0) for c in study.load_cases}
    comp = [max(float(c.get("compliance") or 0.0), 0.0) * weight.get(c.get("name"), 1.0) for c in cases]
    if worst > 0 and sum(comp) > 0:
        idle = sum(w * (1.0 - c["deflection"] / worst) for w, c in zip(comp, cases)) / sum(comp)
    sf = rep.get("safetyFactor")
    bound = worst >= 0.85 * goal.max_deflection and (
        goal.safety_factor is None or (sf is not None and sf >= _DEFLECTION_ROOM * goal.safety_factor))
    return bound, idle


def _binding(study: Study, domain: Domain, src) -> tuple | None:
    """SimpOptions.binding for a search part: how close each load case of
    the verified outcome `src` came to its limit, per unit of its compliance.

    The search minimized the weighted sum of the cases' compliances, while
    its limits hold each case on its own: the worst case's deflection
    against goal.maxDeflection, each case's safety factor against the
    goal's. A case far under both still drew material: the motor mount's
    belt-side push carried 46% of the compliance at 0.6 of the belt-up
    deflection, the robot arm's upper arm spent 84% on cases its axial push
    out-binds (methodChoice.idleCompliance 0.19 and 0.37). Case i's binding
    ratio is b_i = max(deflection_i / maxDeflection, safetyFactor /
    (its safety factor x its case factor), travel / maxTravel of each
    goal.clearances entry the case is held to), the per-case safety factors
    scaled to the reported one (a tetrahedral confirm reads the part, the
    cases are the voxel ones); the optimizer carries b_i in proportion to
    the case's compliance C_i (a deflection under a point load is C_i over
    the force exactly; a peak stress follows it as the members it loads
    thin or thicken) and minimizes a smooth maximum of them.

    The clearances were left out until 2026-11-24: the MJF wrist link, held
    by its J6 mount's travel at SF 15, read none of its cases as binding
    and spent its material on the plain sum of three compliances that
    differ by orders of magnitude between a 2.9 N m torque and a 20 N push.

    None, so the plain weighted sum: one case; no deflection, strength or
    clearance goal; no verified readings for every case; a margin set by something
    other than the cases' deflections and strengths (buckling, durability,
    vibration, warp); or LOADPATH_BINDING=0."""
    g = study.goal
    if os.environ.get("LOADPATH_BINDING", "1") == "0" or src is None:
        return None
    names = list(domain.case_names)
    cc = (src.optimizer or {}).get("caseCompliance")
    rep = src.report or {}
    cases = {c.get("name"): c for c in rep.get("cases") or []}
    if len(names) < 2 or cc is None or len(cc) != len(names) \
            or (g.safety_factor is None and not g.max_deflection and not g.clearances) \
            or not all(n in cases for n in names) or rep.get("margin") is None:
        return None
    k_sf = 1.0
    if g.safety_factor is not None:
        each = [float(cases[n].get("safetyFactor") or 0.0) * study.case_factor(n) for n in names]
        if min(each) <= 0 or not rep.get("safetyFactor"):
            return None
        k_sf = float(rep["safetyFactor"]) / min(each)
    b = []
    for n in names:
        c = cases[n]
        r = 0.0
        if g.max_deflection and c.get("deflection") is not None:
            r = float(c["deflection"]) / g.max_deflection
        if g.safety_factor is not None:
            r = max(r, g.safety_factor / (float(c["safetyFactor"]) * study.case_factor(n) * k_sf))
        for q in c.get("clearances") or []:
            # goal.clearances: the most a node of the region travels in this
            # case, against its limit. A point's travel under the case's own
            # loads goes with the case's compliance as a deflection does.
            if q.get("travel") is not None and q.get("maxTravel"):
                r = max(r, float(q["travel"]) / float(q["maxTravel"]))
        b.append(r)
    b = np.asarray(b)
    c_v = np.asarray(cc, float)
    if not (b.max() > 0 and (c_v > 0).all()):
        return None
    if float(rep["margin"]) < (1.0 - 1e-6) / b.max():
        return None
    w0 = np.asarray(domain.case_weights, float)
    a = w0 * b
    p = SimpOptions.binding_power
    j = a.max() * float(np.sum((a / a.max()) ** p)) ** (1.0 / p)
    beta = a / c_v * float(w0 @ c_v) / j
    return tuple(float(v) for v in beta)


def _makeable(study: Study, pick: Outcome, rc: StudyResult, search_mass: float):
    """The constrained run's part to hold against the search's `pick`: its
    lightest passing part that the process's own checks pass
    (processcheck.check_process: walls under the process's minimum, trapped
    powder or resin, warp), where they pass the search's part. Returns
    (index into rc.outcomes or None, the lighter parts set aside as
    [{"mass", "why"}]).

    The constrained method goes on to lighter parts than the search does,
    and a process's limits are not among the optimizer's: the robot-arm
    wrist link (MJF, 0.8 mm walls) came out at 20.7 g against the search's
    34.5 g, strong enough on tetrahedra, and failed its wall check, which
    only the delivered part was ever given. A part the process check
    rejects does not take the place of one it passes. Where the search's
    own part fails the check, or the process has none (FDM, metal: their
    print checks are printcheck's), the choice is by mass as before."""
    proc = study.process
    if proc is None or pick is None or getattr(pick, "mesh", None) is None:
        return rc.best, []
    from .processcheck import RULES, check_process

    if proc.kind not in RULES:
        return rc.best, []

    def verdict(o):
        try:
            mat = _material_named((o.report.get("material") or {}).get("name"), study)
            return check_process(o.mesh, proc, material=mat, drawn=[(r.id, r.shape) for r in study.preserve])
        except Exception:  # noqa: BLE001 - no reading is no objection
            return {"ok": None, "warnings": []}

    if verdict(pick).get("ok") is not True:
        return rc.best, []
    order = sorted((i for i, o in enumerate(rc.outcomes)
                    if o.passes and getattr(o, "mesh", None) is not None and _weigh(o.report) < search_mass),
                   key=lambda i: _weigh(rc.outcomes[i].report))
    unmade = []
    for i in order:
        rep = verdict(rc.outcomes[i])
        if rep.get("ok") is not False:
            return i, unmade
        unmade.append({"mass": _weigh(rc.outcomes[i].report),
                       "why": "; ".join(rep.get("warnings") or []) or "the process check fails"})
    return None, unmade


def _strength_to_spare(margin: float | None) -> bool:
    """Whether the search's part sits far enough inside its limits (its
    margin on the goal, tet-confirmed where it was) for the constrained
    method to be worth a part whatever its utilization (_AUTO_PROBE_OUTER)."""
    return margin is not None and np.isfinite(margin) and margin >= _PROBE_ROOM


def _probe_won(event: dict, search_mass: float, margin: float | None = None) -> bool:
    """Whether a constrained part (its outcome event) passes while weighing
    less than the search's part. `margin`, when given, is its tet-confirmed
    margin and decides over the voxel one."""
    m = event.get("mass")
    mg = margin if margin is not None else event.get("margin")
    return m is not None and mg is not None and m < search_mass and mg >= 1.0 \
        and (event.get("bodies") or 1) <= 1


def _out_of_reach(mass, ratio, search_mass: float) -> bool:
    """Whether a passing constrained part of `mass`, `ratio` inside the
    limits that size it, cannot be relaxed to the search's mass
    (_PROBE_REACH)."""
    return mass is not None and ratio is not None and bool(np.isfinite(ratio)) and ratio >= 1.0 \
        and mass / ratio > _PROBE_REACH * search_mass


def _reach_settled(report: dict, should_stop) -> bool:
    """Whether a constrained part, read on voxels only, is out of reach of
    the search's part (_out_of_reach) whatever its tet check reads: its
    voxel margin lifted by the largest tet over voxel factor the run's own
    confirmed parts read, and never by less than one (should_stop.lift, set
    by method auto beside should_stop.beat, the search's mass). The two
    readings differ by the discretization, which holds roughly steady from
    one design of a study to the next; a check that cannot change the
    verdict is not run. The held-out pegboard holder's constrained part:
    19.2 g at voxel margin 1.23 against the search's 10.1 g, its tet check
    360 s, read 1.13."""
    beat = getattr(should_stop, "beat", None)
    lift = getattr(should_stop, "lift", None)
    m, mg = report.get("mass"), report.get("margin")
    if beat is None or lift is None or m is None or mg is None or not np.isfinite(mg) or mg <= 0:
        return False
    best = mg * max(float(lift), 1.0)
    return best >= 1.0 and _out_of_reach(m, best, beat)


# A constrained part this close over its target (verified margin) ends the
# constrained loop
_CONSTRAINED_DONE = 1.12
# The constrained method's relaxation while every run passes (_relax_step):
# aimed at this ratio, inside the band a run is accepted in (under 1.12)
_RELAX_AIM = 1.06
# ... with the ratio's measured response to the limit taken as no weaker than
# this power of it (a reading that did not move is noise, not a law)
_RELAX_SLOPE = -0.25


# A constrained part that fails its target by at most the band it is
# accepted in over it (1 / _CONSTRAINED_DONE: within 11%) is a near miss: one
# body, sound, its members where the loads need them and only their sections
# short. The next run starts from it rather than from a cold layout. The
# held-out caster fork's first part read 0.988 on tets at 15.9 g; the next,
# cold from a coarse layout under a 10% tighter limit, took 65 iterations
# (690 s at 120k cells) to land at 16.1 g, 1.6% heavier.
_NEAR_MISS = 1.0 / _CONSTRAINED_DONE


def _pieces_note(outcomes: list, best: int) -> list:
    """Why a lighter part was not delivered when it was strong enough and failed only on its bodies: the
    part comes back in pieces (a block that touches the rest along an edge or a corner is its own body in
    the delivered mesh). A run that falls back to a near-solid block says so, naming that check."""
    b = outcomes[best]
    lighter = [o for o in outcomes if o is not b and (o.report.get("margin") or 0.0) >= 1.0
               and (o.report.get("bodies") or 1) > 1 and o.report.get("mass") is not None
               and o.report.get("mass") < b.report.get("mass", float("inf"))]
    if not lighter:
        return []
    o = min(lighter, key=lambda q: q.report["mass"])
    solid = b.volume_fraction >= 0.95
    return [f"{'The delivered part is the full block: ' if solid else 'A lighter part was not delivered: '}"
            f"{o.report['mass']:.1f} g at {o.volume_fraction:.2f} fill was strong enough (margin "
            f"{o.report['margin']:.2f}) but came out in {o.report['bodies']} bodies (a piece touching the rest "
            f"only along an edge or corner), and a part must be one body; the delivered {b.report['mass']:.1f} g "
            f"is the lightest in one piece."]


def _near_miss(ratio: float, report: dict) -> bool:
    """Whether a failing constrained part (`ratio` its verified margin over
    the target) is one the next run warm-starts from (_NEAR_MISS)."""
    return bool(np.isfinite(ratio)) and _NEAR_MISS <= ratio < 1.0 and _whole(report)


# A relaxed limit that leaves the part's mass alone (within this fraction) has found a floor the
# stress limit does not set (a minimum member, the keep-outs, the process): another round only
# repeats the part. The tool-grip's cover ran six rounds of 40-50 min on one 34.212 g design.
_MASS_FLOOR_TOL = 0.005


def _mass_floor(masses: list, ts: list) -> bool:
    """Whether the last two passing runs, at a looser limit scale t the second time, gave the same
    mass (_MASS_FLOOR_TOL): relaxing further cannot lighten the part."""
    return len(masses) >= 2 and ts[-1] > ts[-2] * 1.0001 \
        and abs(masses[-1] - masses[-2]) <= _MASS_FLOOR_TOL * max(masses[-2], 1e-12)


# The search's next volume fraction from the margins it has read. A part's margin goes as the
# fraction to a power (stress as 1/area gives 1, bending 2 and more): the arm link read 0.958,
# 1.10, 1.34, 1.62 at 0.194, 0.221, 0.247, 0.30, an exponent of 1.2. The step uses the measured
# exponent where the readings agree on one (positive, 0.5-3), the old linear aim (exponent 1)
# where they do not, and inside a bracket stays in its middle (the margin jumps with layout, so
# the ends are never trusted). LOADPATH_SEARCH_MODEL=0 restores bisection and the linear aim.
_MODEL_AIM = 1.05
_MODEL_MIDDLE = (0.15, 0.85)


def _model_on() -> bool:
    return os.environ.get("LOADPATH_SEARCH_MODEL", "1") != "0"


def _margin_exponent(reads: list) -> float | None:
    """d ln margin / d ln fraction from the two readings nearest the target margin of 1, or None."""
    if not _model_on():
        return None
    pts = sorted({(float(v), float(m)) for v, m in reads if v > 0 and m > 0 and np.isfinite(m)},
                 key=lambda t: abs(np.log(t[1])))[:2]
    if len(pts) < 2 or abs(pts[0][0] - pts[1][0]) < 1e-6:
        return None
    (v1, m1), (v2, m2) = pts
    p = np.log(m2 / m1) / np.log(v2 / v1)
    return float(p) if np.isfinite(p) and 0.5 <= p <= 3.0 else None


def _model_step(v1: float, m1: float, v2: float, m2: float) -> float:
    """The next fraction inside the bracket (v1 failing at margin m1, v2 passing at m2): where the
    measured exponent puts margin _MODEL_AIM, held to the bracket's middle; the midpoint without
    the model."""
    mid = 0.5 * (v1 + v2)
    if not _model_on() or not (v2 > v1 > 0 and m2 > m1 > 0):
        return mid
    p = np.log(m2 / m1) / np.log(v2 / v1)
    if not (np.isfinite(p) and 0.5 <= p <= 3.0):
        return mid
    at = v1 * (_MODEL_AIM / m1) ** (1.0 / p)
    lo, hi = _MODEL_MIDDLE
    return float(np.clip(at, v1 + lo * (v2 - v1), v1 + hi * (v2 - v1)))


def _relax_step(reads: list) -> float:
    """The factor the constrained method's limit scale t is relaxed by next,
    from the runs so far that all passed: reads = [(t, ratio)], ratio the
    verified part's margin over the target.

    The first step is the square root of the ratio (a guard against wild
    first readings: the wall bracket's first run read 17 MPa in the
    optimizer and 377 MPa verified). From the second on, the step is sized
    by the measured response: the slope of log ratio on log t over the runs
    so far, and the step that slope says lands on _RELAX_AIM. Stepping by
    the square root of each reading alone moved a 4 g snap clip from 1.30 to
    1.32 and then 1.26 in three runs of 3-5 minutes, and its ten-minute box
    closed with the part 26% over target: where the reading responds weakly
    to the limit (part of the peak sits at a seat the optimizer does not
    shape) the step it needs is larger, not the same. Never more than 4x."""
    _, r = reads[-1]
    if len(reads) < 2:
        return float(min(max(r, 1.0) ** 0.5, 4.0))
    x = np.log([q[0] for q in reads])
    y = np.log([q[1] for q in reads])
    var = float(((x - x.mean()) ** 2).sum())
    slope = float(((x - x.mean()) * (y - y.mean())).sum() / var) if var > 1e-12 else 0.0
    slope = min(slope, _RELAX_SLOPE) if np.isfinite(slope) else _RELAX_SLOPE
    return float(np.clip((_RELAX_AIM / r) ** (1.0 / slope), 1.0, 4.0))


def _probe_settled(won: bool, start: float, deadline: float, done: int, now: float | None = None) -> bool:
    """Whether a probe that has run `done` parts since `start` should stop
    before its next one: it already holds a winning part (`won`), has run
    _PROBE_ROUNDS parts, and another, at the mean time of those so far,
    would end past the deadline."""
    if not won or done < _PROBE_ROUNDS:
        return False
    now = time.time() if now is None else now
    return now + (now - start) / done > deadline


def _probe_beaten(goal, event: dict, search_mass: float, margin: float | None = None) -> bool:
    """Whether a constrained part (its outcome event) fails the target while
    weighing at least _PROBE_HEAVY times the search's passing part: then the
    constrained method cannot beat the search here (the next parts only
    add material to pass). `margin`, when given, is the part's tet-confirmed
    margin and decides alone."""
    m = event.get("mass")
    if m is None or m < _PROBE_HEAVY * search_mass:
        return False
    if margin is not None:
        return margin < 1.0
    sf = event.get("safetyFactor")
    if goal.safety_factor and sf is not None and sf < goal.safety_factor:
        return True
    bk = event.get("bucklingFactor")
    if goal.buckling and goal.safety_factor and bk is not None and bk < goal.safety_factor:
        return True
    if goal.max_deflection and event.get("cases"):
        d = max((c.get("deflection") or 0.0) for c in event["cases"])
        return d > goal.max_deflection
    return False


# the constrained method's peak over _run_bytes (MMA's history and the stress
# aggregate's adjoints): 6.3 GB measured at 78k cells against 4.9 estimated
_CONSTRAINED_MEMORY = 1.3


def _constrained_fit(study: Study) -> dict | None:
    """Whether goal.method auto's constrained run fits the machine's memory:
    None (it fits, or nothing to go by), {"pitch": p} for a coarser grid
    that fits, or {"skip": why} when even that would be under 1.5x the
    search's cells (no finer than the search, so no point)."""
    import dataclasses

    if study.pitch:
        return None
    from .domain import build_domain, cell_cap, choose_pitch

    p = choose_pitch(study)
    n = build_domain(study, p, cut_walls=True).n_elem

    def cells_in(budget):
        return min(n, (budget / _CONSTRAINED_MEMORY - _RUN_BASE_BYTES) / _RUN_CELL_BYTES)

    # the machine's memory, not what is free this minute: the grid is the
    # same every run (_plan_bytes), and coarser than that only when the
    # memory there now would not hold it
    budget = _plan_bytes(lambda b: _CONSTRAINED_MEMORY * _run_bytes(cells_in(b)))
    if not budget:
        return None
    avail = budget / _PLAN_SHARE
    if _CONSTRAINED_MEMORY * _run_bytes(n) <= budget:
        return None
    cells = cells_in(budget)
    search_cells = cell_cap(dataclasses.replace(study, goal=dataclasses.replace(study.goal, method="search")))
    if cells < 1.5 * search_cells:
        return {"skip": f"the constrained method's {n}-cell grid needs about "
                        f"{_CONSTRAINED_MEMORY * _run_bytes(n) / 1e9:.1f} GB and this machine has {avail / 1e9:.1f} GB: "
                        "skipped, the search's part stands"}
    return {"pitch": p * (n / cells) ** (1.0 / 3.0) * 1.01}


def _constrained_main(work: str) -> None:
    """Child process entry (_Speculative): the constrained method on the
    study in `work`/in.pkl, its progress events to `work`/events.jsonl,
    stopping at the epoch time in `work`/deadline (once written) or when
    `work`/stop appears; writes `work`/out.pkl ("ok", StudyResult) or
    ("error", exc)."""
    import json
    import pickle

    with open(os.path.join(work, "in.pkl"), "rb") as fh:
        study = pickle.load(fh)
    events = open(os.path.join(work, "events.jsonl"), "a")

    done = [0]

    def note(event, _x=None):
        if event.get("stage") == "outcome":
            done[0] += 1
        try:
            events.write(json.dumps(event, default=float) + "\n")
            events.flush()
        except (TypeError, ValueError, OSError):
            pass

    def stop():
        if os.path.exists(os.path.join(work, "stop")):
            return True
        try:
            with open(os.path.join(work, "deadline")) as fh:
                deadline, box = (float(x) for x in fh.read().split())
            return _box_over(deadline, box, done[0])
        except (OSError, ValueError):
            return False

    try:
        out = ("ok", _run_single(study, note, stop, fallback=False))
        for o in out[1].outcomes:
            # (as float32: the pickle stays small, and the field comes back
            # to be saved beside the outcome for re-meshing)
            o.xphys = None if o.xphys is None else np.asarray(o.xphys, np.float32)
    except Exception as exc:  # noqa: BLE001 - raised again in the search's process
        out = ("error", exc)
    with open(os.path.join(work, "out.tmp.pkl"), "wb") as fh:
        pickle.dump(out, fh)
    os.replace(os.path.join(work, "out.tmp.pkl"), os.path.join(work, "out.pkl"))


class _Speculative:
    """goal.method auto's constrained run, started beside the search rather
    than after it. Whether it runs at all depends on the search's pick (its
    stress utilization), but it does not start from anything the search
    finds, and the search of a single grid keeps about one core of four
    busy: on the robot-arm turret the constrained method ran 50+ minutes
    after a 17-minute search. Started together, it has the search's time
    in hand; dropped (killed) when the pick says it does not apply. Its
    time box is the same, counted from its own start. Only where a core is
    free for it: one grid (pitch starts run a process each), at least 3
    cores and LOADPATH_THREADS (when set) at least 3, and memory to spare.
    LOADPATH_SPECULATE=0 turns it off."""

    def __init__(self, study: Study):
        import pickle
        import subprocess
        import sys
        import tempfile

        self.work = tempfile.mkdtemp(prefix="loadpath-constrained-")
        self.t0 = time.time()
        self.read = 0
        with open(os.path.join(self.work, "in.pkl"), "wb") as fh:
            pickle.dump(study, fh)
        cores = os.cpu_count() or 1
        pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ, LOADPATH_THREADS=str(max(1, cores // 2)), LOADPATH_SPECULATE="0",
                   PYTHONPATH=os.pathsep.join([pkg_parent] + [x for x in [os.environ.get("PYTHONPATH")] if x]))
        code = "import sys; from loadpath.study import _constrained_main; _constrained_main(sys.argv[1])"
        with open(os.path.join(self.work, "log.txt"), "wb") as log:
            self.proc = subprocess.Popen([sys.executable, "-c", code, self.work], env=env, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)

    @staticmethod
    def wanted(study: Study, st: Study) -> bool:
        from . import quick
        if os.environ.get("LOADPATH_SPECULATE", "1") == "0" or not _constrained_applies(study) or joint_holds(study) \
                or quick.on():
            return False
        cores = os.cpu_count() or 1
        env = os.environ.get("LOADPATH_THREADS")
        if cores < 3 or (env and int(env) < 3):
            return False
        if pitch_starts(st) > 1 or len(study.materials or [study.material]) > 1:
            return False
        import dataclasses
        cst = dataclasses.replace(study, goal=dataclasses.replace(study.goal, method="constrained"))
        if _constrained_fit(cst) is not None:
            return False   # its grid is made coarser to fit, or it is skipped
        avail = _available_bytes()
        return avail is None or avail > 2 * _run_bytes(_study_cells(study))

    def _replay(self, on_progress) -> None:
        import json

        try:
            with open(os.path.join(self.work, "events.jsonl")) as fh:
                lines = fh.read().splitlines()
        except OSError:
            return
        for line in lines[self.read:]:
            self.read += 1
            if on_progress is not None:
                try:
                    on_progress(json.loads(line), None)
                except ValueError:
                    pass

    def finish(self, seconds: float, on_progress=None, should_stop=None) -> StudyResult:
        """Its result, time-boxed to `seconds` from its start (raising what
        it raised)."""
        import pickle

        with open(os.path.join(self.work, "deadline.tmp"), "w") as fh:
            fh.write(f"{self.t0 + seconds!r} {seconds!r}")
        os.replace(os.path.join(self.work, "deadline.tmp"), os.path.join(self.work, "deadline"))
        try:
            while self.proc.poll() is None:
                self._replay(on_progress)
                if should_stop is not None and should_stop():
                    open(os.path.join(self.work, "stop"), "w").close()
                try:
                    self.proc.wait(1.0)
                except Exception:  # noqa: BLE001 - subprocess.TimeoutExpired
                    pass
            self._replay(on_progress)
            try:
                with open(os.path.join(self.work, "out.pkl"), "rb") as fh:
                    kind, val = pickle.load(fh)
            except (OSError, EOFError, pickle.UnpicklingError):
                raise RuntimeError(f"the constrained run's process exited with code {self.proc.returncode}")
        finally:
            self.cancel()
        if kind == "error":
            raise val
        return val

    def cancel(self) -> None:
        import shutil
        import signal

        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (AttributeError, OSError):
                self.proc.kill()
            self.proc.wait()
        shutil.rmtree(self.work, ignore_errors=True)


def _prefetch_main(work: str) -> None:
    """Child process entry (_TetPrefetch): cross-check the outcome in
    `work`/in.pkl, write `work`/out.pkl ("ok", result) or ("error", exc)."""
    import pickle

    import trimesh

    from .crosscheck import crosscheck

    with open(os.path.join(work, "in.pkl"), "rb") as fh:
        study, v, f, band = pickle.load(fh)
    try:
        # gone with the search's process, however it ends (it runs in a
        # session of its own, so a kill of the search's group misses it: an
        # out-of-memory kill of a run left this 8 GB check running alone)
        import ctypes
        import signal

        ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL)   # PR_SET_PDEATHSIG
        if os.getppid() == 1:
            return
    except (AttributeError, OSError):
        pass
    try:
        # behind the search: a check that a lighter part may make moot takes
        # only the cores the search leaves idle (at the same priority it took
        # the robot-arm upper arm's search 60 s; the pegboard holder's checks
        # ran 3-6x slower beside it)
        os.nice(19)
    except (AttributeError, OSError):
        pass
    try:
        out = ("ok", crosscheck(study, trimesh.Trimesh(v, f, process=False), contact_band=band))
    except Exception as exc:  # noqa: BLE001 - raised again in the search's process
        out = ("error", exc)
    with open(os.path.join(work, "out.tmp.pkl"), "wb") as fh:
        pickle.dump(out, fh)
    os.replace(os.path.join(work, "out.tmp.pkl"), os.path.join(work, "out.pkl"))


class _TetPrefetch:
    """Tet cross-checks of outcomes the search may confirm later, started in
    a background process as each outcome comes out, while the search
    optimizes the next fraction. The search confirms its picks only once
    its fraction loop ends (the MBB beam's first part, at 30%, was
    confirmed five optimizations later), and the optimizer keeps about one
    core of four busy, so the mesher and the quadratic solve, a fifth to
    a quarter of a search, ran on cores that sat idle. Same function, same
    inputs (fTetWild's mesh is cached by surface in either process), so
    the same readings; an outcome never prefetched is checked inline as
    before. One at a time, the lightest passing part's: a lighter one
    that passes stops the heavier one's check. Only where a core is free
    (LOADPATH_THREADS, when set, at least 2). A plain subprocess,
    not multiprocessing: spawning re-runs a caller's script that has no
    __main__ guard. LOADPATH_TET_PREFETCH=0 turns it off."""

    def __init__(self):
        self.jobs = []      # [outcome, work dir, Popen or None (queued)]
        # only with a core to spare: not in a pitch start's worker
        # (study._share_cores) or an eval case on one core (evals --jobs)
        cores = int(os.environ.get("LOADPATH_THREADS") or (os.cpu_count() or 1))
        self.on = os.environ.get("LOADPATH_TET_PREFETCH", "1") != "0" and cores >= 2
        if self.on:
            from . import direct
            from .crosscheck import share_turns

            share_turns()
            direct._SPECULATIVE.append(self.give_way)

    def give_way(self) -> bool:
        """Stop the running check (direct.make_room): a solve this process
        needs now wants its memory. Its outcome is checked inline if the
        search confirms it."""
        stopped = False
        for j in list(self.jobs):
            if j[2] is not None and j[2].poll() is None:
                self._remove(j)
                stopped = True
        return stopped

    def submit(self, study: Study, o, band: float) -> None:
        if not self.on or getattr(o, "mesh", None) is None or any(j[0] is o for j in self.jobs):
            return
        avail = _available_bytes()
        if avail is not None and avail < 3e9:
            return   # not with the memory for a second solve
        import pickle
        import tempfile

        work = tempfile.mkdtemp(prefix="loadpath-tets-")
        with open(os.path.join(work, "in.pkl"), "wb") as fh:
            pickle.dump((study, np.asarray(o.mesh.vertices, np.float64), np.asarray(o.mesh.faces, np.int64),
                         float(band)), fh)
        self.jobs.append([o, work, None])
        self._start()

    def drop(self, o) -> None:
        """Forget `o`'s job (stopping it if it runs): a lighter part passed."""
        for j in list(self.jobs):
            if j[0] is o:
                self._remove(j)

    def _start(self) -> None:
        """Start the newest queued job when none is running."""
        if any(j[2] is not None and j[2].poll() is None for j in self.jobs):
            return
        queued = [j for j in self.jobs if j[2] is None]
        if not queued:
            return
        avail = _available_bytes()
        if avail is not None and avail < 3e9:
            return   # not with the memory for a second solve (checked inline if confirmed)
        import subprocess
        import sys

        j = queued[-1]
        # the cores the search leaves: it keeps about one busy
        threads = max(1, int(os.environ.get("LOADPATH_THREADS") or (os.cpu_count() or 1)) - 1)
        pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ, LOADPATH_THREADS=str(threads),
                   PYTHONPATH=os.pathsep.join([pkg_parent] + [x for x in [os.environ.get("PYTHONPATH")] if x]))
        code = "import sys; from loadpath.study import _prefetch_main; _prefetch_main(sys.argv[1])"
        log = open(os.path.join(j[1], "log.txt"), "wb")
        try:
            j[2] = subprocess.Popen([sys.executable, "-c", code, j[1]], env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        except OSError:
            self.on = False
            self._remove(j)
        finally:
            log.close()

    def take(self, o) -> dict | None:
        """The prefetched cross-check of `o` (raising what it raised), or
        None when there is none: queued or not prefetched, it is checked
        inline (and a queued job is dropped)."""
        import pickle

        j = next((j for j in self.jobs if j[0] is o), None)
        if j is None:
            return None
        if j[2] is None:
            self._remove(j)
            return None
        import sys

        j[2].wait()
        out = os.path.join(j[1], "out.pkl")
        try:
            with open(out, "rb") as fh:
                kind, val = pickle.load(fh)
        except (OSError, EOFError, pickle.UnpicklingError):
            kind, val = None, None   # the child died (memory): check inline
        try:
            # what the child said about how it solved (crosscheck._seated_factor), where the run's log has it
            with open(os.path.join(j[1], "log.txt"), errors="replace") as fh:
                for line in fh:
                    if line.startswith("seated tet check"):
                        print(line.rstrip(), file=sys.stderr, flush=True)
        except OSError:
            pass
        self._remove(j)
        self._start()
        if kind == "error":
            raise val
        return val if kind == "ok" else None

    def _remove(self, j) -> None:
        import shutil

        p = j[2]
        if p is not None and p.poll() is None:
            self._kill(p)
        shutil.rmtree(j[1], ignore_errors=True)
        self.jobs.remove(j)

    @staticmethod
    def _kill(p) -> None:
        import signal

        try:
            os.killpg(p.pid, signal.SIGKILL)   # with fTetWild's own child
        except (AttributeError, OSError):
            p.kill()
        p.wait()

    def close(self) -> None:
        for j in list(self.jobs):
            self._remove(j)
        from . import direct

        if self.give_way in direct._SPECULATIVE:
            direct._SPECULATIVE.remove(self.give_way)


def _run_single(study: Study, on_progress=None, should_stop=None, fallback: bool = True) -> StudyResult:
    if study.goal.method == "auto":
        return _run_auto(study, on_progress, should_stop)
    prefetch = _TetPrefetch()
    try:
        result = _search(study, on_progress, should_stop, fallback, prefetch)
    finally:
        prefetch.close()
    why = tets_not_run(study)
    for o in result.outcomes:
        # the mesher or the solver failed on one part: the run went on without it
        why = why or next((w for w in [o.report.get("tetsNotRun")] if w and w.startswith("it failed")), None)
    if why:
        for o in result.outcomes:
            if not getattr(o, "tet_k", None) and "tetCheck" not in o.report:
                o.report.setdefault("tetsNotRun", why)
    _hold_refusals(result.outcomes)
    result.best = _repick(result.outcomes, result.best)
    return result


def _search(study: Study, on_progress, should_stop, fallback: bool, prefetch: _TetPrefetch,
            bound_only: bool = False) -> StudyResult:
    t0 = time.time()

    def emit(event, field_=None):
        if on_progress is not None:
            on_progress(event, field_)

    domain = build_domain(study, cut_walls=True)
    radius = filter_radius(domain, study.length_scale, study.min_hole)
    info = _domain_info(domain, radius)
    emit({"stage": "domain", **info, "warnings": domain.warnings})
    from .warmmap import grid_of
    grid = grid_of(domain)
    outcomes: list[Outcome] = []
    run_notes: list[str] = []
    started = False
    # what earlier runs on this domain found (recall.py), when turned on
    from .recall import Recall
    memory = Recall.open(study, domain, radius, _making(study))
    # `loadpath rebuild`'s step tier (rebuild.py): the previous run's design
    # and what its part read under this study, when the grid is the same one
    from .rebuild import Seed
    seed = Seed.open(domain)
    # FDM warp limits are checked on each outcome's delivered part,
    # re-simulated (the optimizer's coarse grid reads FDM warp 2-3.5x low,
    # and the ratio moves from design to design). The optimizer carries
    # them only with buildSim.warpInOptimizer; then its limits for the next
    # attempt are scaled by how far it read off on the last one. Metal
    # limits stay in the optimizer and are checked on its full grid.
    ws = domain.warp
    bsim = study.build_sim or {}
    limits0 = (bsim.get("maxDistortion"), bsim.get("maxRecoaterLift")) \
        if bsim and (bsim.get("maxDistortion") or bsim.get("maxRecoaterLift")) \
        and bsim["setup"].process.lower() == "fdm" else None

    def _check_warp(warp, mesh):
        warp["userLimits"] = {"maxDistortion": limits0[0], "maxRecoaterLift": limits0[1]}
        d = _warp_delivered(study, mesh)
        warp["delivered"] = d
        if not d or "error" in d or ws is None:
            return
        for key, attr, lim in (("maxDistortion", "max_distortion", limits0[0]),
                               ("recoaterLift", "max_lift", limits0[1])):
            if lim and d.get(key) and warp.get(key):
                ratio = d[key] / warp[key]
                setattr(ws, attr, lim / ratio)
                warp.setdefault("deliveredOverOptimizer", {})[key] = round(ratio, 3)

    goal_ = study.goal
    buck_state = {"on": False, "kb": 1.0,
                  "sf": goal_.safety_factor if (goal_.buckling and goal_.safety_factor and _BUCKLING_SEARCH
                                                and study.gravity is None and study.thermal is None) else None}

    # Seconds each optimization and its check took (attempt, run_constrained).
    # With a clock (_deadline) no part is started that the time left cannot
    # hold: a part cut off at the limit was still meshed and verified past
    # it, half made, and its minutes were the pick's confirm's.
    spent: list[float] = []
    out_of_time = [False]

    def no_room() -> bool:
        left = _time_left(should_stop)
        if left is None or not spent or left >= spent[-1]:
            return False
        if not out_of_time[0]:
            out_of_time[0] = True
            emit({"stage": "warning", "message": f"{left / 60:.1f} min left on the time limit, and the last part "
                                                 f"took {spent[-1] / 60:.1f}: no further part is started"})
        return True

    def attempt(vf: float, x0, beta0, replay=None, made=None) -> Outcome:
        t_a = time.time()
        o = _attempt(vf, x0, beta0, replay, made)
        if replay is None:
            spent.append(time.time() - t_a)
        return o

    def _attempt(vf: float, x0, beta0, replay=None, made=None) -> Outcome:
        def on_iter(rec, xp):
            emit({"stage": "optimize", "volumeFraction": vf, **rec}, xp)

        xlevel = None
        if made is not None:
            # a design made here by another optimizer (the strength polish): mesh and verify it
            x, xphys, opt = made[:3]
            xlevel = made[3] if len(made) > 3 else None
            warp = None
        elif replay is None:
            breq = buck_state["sf"] * buck_state["kb"] if buck_state["on"] else None
            # what binds, read on the verified design this one starts from
            # (else on the nearest fraction's): none on the search's first part
            src = next((q for q in outcomes if x0 is not None and q.x is x0), None) or \
                min(outcomes, key=lambda q: abs(q.volume_fraction - vf), default=None)
            res = optimize(domain, study.elastic(design=True),
                           SimpOptions(volume_fraction=vf, filter_radius=radius,
                                       max_iterations=study.max_iterations, x0=x0, beta_start=beta0,
                                       buckling=breq, buckling_modulus=study.material.E,
                                       binding=_binding(study, domain, src),
                                       stiffness_bound=_stiffness_limited(study), **_making(study)),
                           on_iter=on_iter, should_stop=should_stop)
            x, xphys, xlevel = res.x, res.xphys, res.xlevel
            warp = res.warp
            opt = {"iterations": res.iterations, "converged": res.converged, "seconds": res.seconds,
                   "compliance": res.compliance, "caseCompliance": res.case_compliance,
                   **({"caseDirection": res.case_direction} if any(d is not None for d in res.case_direction) else {}),
                   "achievedVolumeFraction": res.volume_fraction,
                   **({"escape": res.escape} if res.escape else {})}
        else:
            # a stored design for this very problem: mesh and verify it, no optimizing
            x, xphys = replay[0], replay[1]
            xlevel = replay[3] if len(replay) > 3 else None
            warp = None
            opt = {"iterations": 0, "converged": True, "seconds": 0.0, "recalled": True,
                   "achievedVolumeFraction": float(xphys.mean())}
        emit({"stage": "mesh", "volumeFraction": vf})
        mesh, rinfo = reconstruct(study, domain, xphys if xlevel is None else xlevel, ReconstructOptions())
        emit({"stage": "verify", "volumeFraction": vf})
        try:
            # the search's own reading: its pick is read again (_confirm, tet_confirm)
            report = verify_part(study, mesh, min_pitch=0.5 * domain.pitch, contact_band=contact_band(study, domain),
                                 max_pitch=domain.pitch, shell_cells=SEARCH_SHELL_CELLS, allow_bodies=COUNTED)
        except (RuntimeError, ValueError) as exc:
            # one outcome verification cannot solve (or a load pad the
            # design let go of: the robot arm's wrist link at 5% after 43 g at 6%) (a piece the supports do
            # not hold) is a failed outcome, not a failed study: the search
            # goes on past it (the robot arm's wrist link died here)
            mat = study.material
            report = {"mass": float(mesh.volume) * mat.density / 1000.0, "safetyFactor": 0.0,
                      "cases": [], "warnings": [f"verification failed: {exc}"]}
        _coarse_probe(study, domain, mesh, emit)
        if report.get("cases"):
            mesh, rinfo, report = _round_hotspots(
                study, domain, xphys if xlevel is None else xlevel, mesh, rinfo, report,
                lambda m: verify_part(study, m, min_pitch=0.5 * domain.pitch, contact_band=contact_band(study, domain),
                                      max_pitch=domain.pitch, shell_cells=SEARCH_SHELL_CELLS, allow_bodies=COUNTED))
        if buck_state["sf"] is not None and report.get("bucklingFactor") is not None:
            # Buckling in the search (simp.optimize's buckling constraint):
            # on from the first part whose buckling factor comes within
            # _BUCKLING_SEARCH_ON of the safety factor, at sf * kb, kb the
            # optimizer's own reading over the verified one (last run)
            lv = report["bucklingFactor"]
            lo = res.history[-1].get("buckling") if replay is None and made is None and res.history else None
            if lo is not None and np.isfinite(lo) and lo > 0 and lv > 0:
                kb = buck_state["kb"]
                buck_state["kb"] = float(np.clip(lo / lv, 0.5 * kb, 2.0 * kb))
                opt["bucklingFactor"] = float(lo)
            if lv < _BUCKLING_SEARCH_ON * buck_state["sf"]:
                buck_state["on"] = True
        making = manufacturing_report(study, domain, mesh)
        if making:
            report["manufacturing"] = making
            report.setdefault("warnings", []).extend(making.get("warnings", []))
        report.setdefault("warnings", []).extend(fragment_warnings(rinfo, mesh))
        _sound(report, mesh)
        fid = mesh_fidelity(domain, xphys, mesh)
        if fid is not None:
            report["meshFidelity"] = fid
            if fid["lostSolidCells"] > MESH_LOSS_WARN:
                report.setdefault("warnings", []).append(
                    f"the mesh lost {fid['lostSolidCells']:.0%} of the optimized solid cells "
                    f"({fid['lostSurfaceCells']:.0%} of the surface cells, {fid['lostThinCells']:.0%} of the thin "
                    "members): the meshed part is softer and weaker than the design the optimizer found, so "
                    "the outcome search goes heavier than the design needs. The verified numbers are the "
                    "ones that hold.")
        if limits0 is not None and not warp:
            warp = {"limits": {"maxDistortion": limits0[0], "maxRecoaterLift": limits0[1]}}
        if warp:
            report["warp"] = warp
            if limits0 is not None:
                _check_warp(warp, mesh)
        o = Outcome(vf, mesh, report, opt, rinfo)
        o.grid = grid
        o.xphys = xphys
        o.xlevel = xlevel
        o.x = x
        o.voxel_sf = report.get("safetyFactor")
        if memory is not None and made is None:
            # (a polished design is not the compliance design of its fraction: not one to recall as that)
            memory.add(vf, x, xphys, report, level=xlevel)
        m = _margin(study, report)
        if m is not None:
            report["margin"] = m
            o.passes = bool(m >= 1.0)
        if report.get("bodies", 1) > 1:
            # A preserved piece no load path reaches (a mount with no load
            # through it) comes out as a loose part. It is not a design that
            # meets the brief, and the fix is in the study: say so.
            o.passes = False
            report.setdefault("warnings", []).append(
                f"the part came out in {report['bodies']} pieces: either each piece has its own supports and "
                "load path and nothing ties them together (two mirror halves, each on its own bolts: the "
                "search then holds the part in one piece and makes it again, or `\"onePiece\": true` does "
                "from the first run), or some preserved geometry is on no load path (load it or drop it), or "
                "the design space itself is in pieces (`check` says so).")
        if report.get("closedBores"):
            o.passes = False
            report.setdefault("warnings", []).append(closed_bore_warning(report["closedBores"]))
        if (report.get("sound") or {}).get("ok") is False:
            o.passes = False
        return o

    # the previous part with the edit drawn in, the first part a warm rebuild reads (rebuild.Seed.carried)
    carry_over = [c for c in [seed.carried() if seed is not None and seed.ok and memory is None else None] if c is not None]

    def carried_part(**opt) -> Outcome | None:
        """That part, meshed and checked; None when there is none or it does not mesh."""
        if not carry_over:
            return None
        vf, x, xphys, level = carry_over.pop()
        try:
            o = attempt(vf, None, None, made=(x, xphys, {**_CARRIED_OPT, **opt}, level))
        except (RuntimeError, ValueError):
            return None
        o.report["start"] = "the previous part with the edit drawn in"
        seed.started(o.report["start"])
        return o

    def heavier(o: Outcome) -> bool:
        """Whether `o`, the previous part with the edit drawn in, holds over 10% more material (the bracket the search
        closes to) than that part did: a moved hole leaves its old boss behind, which carries nothing (0.86 g against
        0.67 g on voron-uhp-mount). It is delivered only if the search from it finds nothing lighter."""
        return o.volume_fraction > 1.1 * seed.vf

    # the fractions at which the search switched the one-piece hold on
    piece_switch: list[float] = []

    def run_one(vf: float) -> Outcome:
        nonlocal started
        emit({"stage": "optimize", "volumeFraction": vf})
        big = domain.n_elem >= _COARSE_MIN_CELLS

        def cold():
            if big:
                x0 = _coarse_start(study, domain, vf, radius, should_stop)
                return attempt(vf, x0, _WARM_BETA if x0 is not None else 1.0)
            return attempt(vf, None, 1.0)

        # (once the search has held the part in one piece, the designs recalled
        # under its old key are the ones that came out in pieces)
        recall = memory is not None and not piece_switch
        rp = memory.replay(vf) if recall else None
        w = memory.warm_start(vf) if recall and rp is None and not started else None
        seeded = w is None and rp is None and seed is not None and seed.ok and not started and not piece_switch
        if seeded:
            w = seed.warm_start(vf)
        if rp is not None:
            o = attempt(vf, None, None, replay=rp)
            o.report["start"] = f"recalled {vf:.3f}"
        elif w is not None:
            try:
                o = attempt(vf, w[0], _WARM_BETA)
                o.report["start"] = w[1]
            except RuntimeError:
                o = cold()
                o.report["start"] = "cold (the previous design did not solve)" if seeded else \
                    "cold (the recalled start did not solve)"
            else:
                why = _malformed(study, o.report) if seeded else None
                if why and not (should_stop is not None and should_stop()):
                    # as a carried layout below: the same fraction cold, and the better kept
                    c = cold()
                    c.report["start"] = f"cold (the previous design came out {why})"
                    if _cold_instead(study, o, c):
                        o, c = c, o
                    o.report["alternative"] = {k: c.report.get(k) for k in
                                               ("start", "mass", "safetyFactor", "margin")} | {"passes": c.passes}
            if seeded:
                seed.started(o.report.get("start"))
        elif not any(q.x is not None for q in outcomes):
            o = cold()
            o.report["start"] = "cold"
        else:
            # Each fraction warm-starts from a design already found, which is
            # what lets a stiffness-bound part follow its layout down (the robot arm's
            # upper arm: 7.0% passed warm at margin 1.06 and failed cold at
            # 0.68). From the nearest fraction above, never the last one run:
            # the wall bracket chained 0.150 -> 0.104 -> 0.127 -> 0.115 (up,
            # then down again) read SF 1.69 at 0.115 and 2.34 at 0.110 carried
            # straight down from 0.150, so its mass swung with the order the
            # fractions came in (57-68 g). Carried down, the verified SF rises
            # smoothly with the fraction (0.88, 2.00, 2.34, 2.83, 3.11, 3.36
            # at 9-14%). Not always from the first design either: the turret
            # carried 0.120 -> 0.029 in one jump read SF 1.56, and 2.54 at
            # 0.025 stepped down through 0.068 and 0.042.
            # (a design in pieces is no start once the part is held in one)
            seeds = [q for q in outcomes if q.x is not None
                     and not (piece_switch and q.report.get("bodies", 1) > 1)] or \
                [q for q in outcomes if q.x is not None]
            above = [q for q in seeds if q.volume_fraction > vf]
            src = (min(above, key=lambda q: q.volume_fraction) if above else
                   max(seeds, key=lambda q: q.volume_fraction))
            ran_cold = False
            try:
                o = attempt(vf, src.x, _WARM_BETA)
                o.report["start"] = f"warm from {src.volume_fraction:.3f}"
            except RuntimeError:
                ran_cold = True
                # A carried layout can leave a support hanging on void
                # (the robot arm's wrist link: a pin-held idler with its material
                # gone, so the stiffness solve never converged). Start this
                # fraction afresh instead.
                o = cold()
                o.report["start"] = "cold (the warm start did not solve)"
            else:
                why = _malformed(study, o.report)
                if why and not (should_stop is not None and should_stop()):
                    # A carried layout can also come out as a thin sheet
                    # with spikes: the full-tier wrist yoke's pick at 5.7%
                    # warm from 6% read p5 member 1.46 mm for minMember 3
                    # and 303 mm of crease, while the same fraction started
                    # cold meshed clean (17.2 g, no crease). Run it cold too
                    # and keep the clean one.
                    c = cold()
                    ran_cold = True
                    c.report["start"] = f"cold (the warm start came out {why})"
                    if _cold_instead(study, o, c):
                        o, c = c, o
                    o.report["alternative"] = {k: c.report.get(k) for k in
                                               ("start", "mass", "safetyFactor", "margin")} | {"passes": c.passes}
            if not ran_cold and big and len(outcomes) == 1 and vf < outcomes[0].volume_fraction \
                    and "recalled" not in str(outcomes[0].report.get("start")) \
                    and not (should_stop is not None and should_stop()):
                # ...but carried from a fraction well above, the layout can
                # be one the new fraction no longer suits: the wall bracket
                # read SF 1.0-1.5 at 8-14% chained down from 15%, and 3.2 at
                # 10% started fresh. So the first step down is also run from
                # its own coarse layout, and the better margin kept; one
                # extra run per search.
                c = cold()
                c.report["start"] = "cold"
                if (c.report.get("margin") or 0.0) > (o.report.get("margin") or 0.0):
                    o, c = c, o
                o.report["alternative"] = {k: c.report.get(k) for k in
                                           ("start", "mass", "safetyFactor", "margin")} | {"passes": c.passes}
        if o.report.get("bodies", 1) > 1 and not study.one_piece and o.xphys is not None \
                and not (should_stop is not None and should_stop()):
            from .onepiece import split_supports

            n_split = split_supports(domain, o.xphys)
            if n_split > 1:
                # Each piece stands on its own supports and carries its own
                # load to them: no load case asks one to hold the other, and
                # more material never joins them. The state that does (the
                # part handled and installed, held at one support while it
                # locates the others) is held from here on (onepiece.py),
                # and this fraction is made again from scratch.
                study.one_piece_held = True
                piece_switch.append(vf)
                emit({"stage": "warning", "message":
                      f"the part at {vf:.3f} came out in {n_split} pieces, each on its own supports: holding it "
                      "in one piece from here on (held at one support, it must locate the others at least as "
                      "stiffly as a bar of the minimum member) and making this fraction again"})
                split = o
                o = cold()
                o.report["start"] = "cold (held in one piece)"
                o.report["alternative"] = {k: split.report.get(k) for k in
                                           ("start", "mass", "safetyFactor", "margin", "bodies")} | \
                    {"passes": split.passes}
        started = True
        emit({"stage": "outcome", **o.summary()})
        _save_partial(o, domain.pitch)
        if not outcomes and (o.report.get("sound") or {}).get("ok") is False:
            # the first part is no sound solid: where what the study draws is not one either, the strength is not at fault
            # and more material is not the answer (a watch's back half was searched on up to a full block, #189)
            from .reconstruct import drawn_fault

            if fault := drawn_fault(study):
                raise DrawnFault(f"stopped at the first part, which is no sound solid: what the study draws is not one "
                                 f"before anything is grown. Meeting there: {fault}")
        prefetch_tets(o)
        return o

    tets_planned = []

    def prefetch_tets(o: Outcome) -> None:
        """Start `o`'s tet cross-check in the background (_TetPrefetch) when
        the search may confirm it: it passes as read now, in one piece."""
        if not tets_planned:
            tets_planned.append(bool(prefetch.on and study.goal.safety_factor is not None
                                     and study.goal.method != "constrained" and _confirm_on_tets(study, [])))
        if not tets_planned[0] or not o.passes or not o.voxel_sf or o.report.get("bodies", 1) > 1 \
                or getattr(o, "tet_k", None) is not None:
            return
        from .crosscheck import element_size

        # a lighter passing part is the likelier pick: heavier ones' checks
        # stop (they are checked inline if they are picked after all)
        for q in outcomes:
            if q.volume_fraction > o.volume_fraction:
                prefetch.drop(q)
        prefetch.submit(study, o, contact_band(study, domain))

    def _confirm(o: Outcome) -> float:
        # a replayed design's mesh is the one confirmed before: rescale that reading
        rep = memory.confirm_for(o.volume_fraction) if memory is not None and o.optimizer.get("recalled") else None
        recalled = rep is not None
        if rep is None:
            try:
                cc = _confirm_cells(study)
                # finer than the grid it passed on, whatever the budget says
                # (LOADPATH_CONFIRM_CELLS 50k confirmed the fan plate at 2.03 mm
                # cells after a 1.91 mm analysis): at least 1.5x its cells
                ac = o.report.get("analysisCells") or 0
                raised = cc < 1.5 * ac
                cc = max(cc, int(1.5 * ac))
                ap = o.report.get("analysisPitch")
                rep = verify_part(study, o.mesh, max_cells=cc, min_pitch=0.3 * domain.pitch,
                                  contact_band=contact_band(study, domain),
                                  max_pitch=min(domain.pitch, 0.9 * ap) if ap else domain.pitch, allow_bodies=COUNTED)
            except RuntimeError as exc:
                o.report.setdefault("warnings", []).append(f"confirmation failed: {exc}")
                o.report["margin"] = 0.0
                o.passes = False
                _save_partial(o, domain.pitch)
                return 0.0
            if memory is not None:
                memory.confirmed(o.volume_fraction, rep)
        mc = _margin(study, rep)
        o.report["confirm"] = {"method": "voxel-fine", "safetyFactor": rep["safetyFactor"], "margin": mc,
                               # the design grid's own reading: how far the finer grid moved it
                               # (delivery.confirmation calls a gap over CONVERGED unconverged)
                               "designGridMargin": o.report.get("margin"),
                               "analysisPitch": rep["analysisPitch"], "analysisCells": rep["analysisCells"],
                               **({"cellsCapped": "by free memory (LOADPATH_CONFIRM_CELLS sets it)"}
                                  if not recalled and cc < _CONFIRM_CELLS and not os.environ.get("LOADPATH_CONFIRM_CELLS")
                                  else {}),
                               **({"cellsRaised": "to 1.5x the analysis grid's: the confirm is never coarser"}
                                  if not recalled and raised else {}),
                               "cases": [{k: c[k] for k in ("name", "peakStress", "peakAt", "deflection",
                                                            "maxDisplacement", "clearances") if k in c}
                                         for c in rep["cases"]]}
        # recorded, not adopted: the finer grid also resolves small features
        # the analysis grid smooths over, so its percentile is not comparable
        o.report["confirm"].update(p5Member=rep["p5Member"], minMember=rep["minMember"])
        if recalled:
            o.report["confirm"]["recalled"] = True
        if mc < o.report["margin"]:
            # report the finer (lower) reading: it is the one to trust
            o.report["margin"], o.report["safetyFactor"], o.report["cases"] = mc, rep["safetyFactor"], rep["cases"]
            for k in ("thermal", "durability"):
                if k in rep:
                    o.report[k] = rep[k]
        if "tetCheck" not in o.report and getattr(o, "tet_k", None) is None:
            # what the tets refused, this grid does not pass in another part (_hold_refusals); the search steps on from
            # the margin that leaves
            share = _refusal(outcomes)
            if mc * share < 1.0 <= mc:
                o.report["confirm"]["refusedShare"] = share
                _hold_refusals([o], outcomes)
            mc *= share
        if mc < 1.0:
            o.passes = False     # (as every caller does)
        _save_partial(o, domain.pitch)
        return mc

    def tet_confirm(o: Outcome) -> float | None:
        """Confirm `o` on the tetrahedral cross-check (crosscheck.py). Its
        safety factor replaces the voxel one, and o.tet_k (tet / voxel) is
        the calibration for the rest of the search. Returns the confirmed
        margin, or None when the cross-check could not run."""
        from .crosscheck import crosscheck, element_size

        emit({"stage": "confirm", "volumeFraction": o.volume_fraction, "method": "tet"})
        # Stress is left out within two elements of a load or support, and
        # no less than the voxel analysis leaves out: nearer, the peak is the
        # edge of an idealized rigid support, not the part. (The MBB beam's
        # read 23-26 MPa there on three meshes of one part, and 13.7-13.9
        # MPa at its real peak mid-span beyond the band.)
        band = contact_band(study, domain)
        job = getattr(o, "tet_job", None)     # a constrained part's, started beside its voxel check
        o.tet_job = None
        try:
            cc = prefetch.take(job or o)
            if cc is None:
                cc = crosscheck(study, o.mesh, contact_band=band)
        except Exception as exc:  # noqa: BLE001 - a mesher or solver failure means: confirm on voxels instead
            o.report.setdefault("warnings", []).append(f"tetrahedral confirmation failed: {exc}")
            o.report["tetsNotRun"] = f"it failed: {exc}"
            return None
        cc = _settled(study, o, cc, band)
        r = o.report
        o.tet_k = cc["safetyFactor"] / o.voxel_sf if o.voxel_sf else 1.0
        r["voxelSafetyFactor"] = o.voxel_sf
        r["safetyFactor"] = cc["safetyFactor"]
        r.pop("calibration", None)
        r["voxelCases"] = r["cases"]
        r["cases"] = _travel_on_both(r["cases"], cc["cases"])
        mt = _margin(study, r)
        r["margin"] = mt
        r["confirm"] = {"method": "tet", "safetyFactor": cc["safetyFactor"], "margin": mt,
                        "voxelSafetyFactor": o.voxel_sf, "tetOverVoxel": o.tet_k,
                        "elementSize": cc["elementSize"], "contactBand": band, "nodes": cc["nodes"], "elements": cc["elements"],
                        **{k: cc[k] for k in ("stressReading", "convergence") if k in cc},
                        "seconds": cc["seconds"],
                        "cases": [{k: c[k] for k in ("name", "safetyFactor", "peakStress", "peakAt", "deflection", "maxDisplacement",
                                                     "clearances") if k in c}
                                  for c in cc["cases"]]}
        o.passes = bool(mt >= 1.0) and _whole(r)
        share = _refused_share(study, o)
        if share is not None:
            r["refusedShare"] = share
        emit({"stage": "confirmed", "volumeFraction": o.volume_fraction, "margin": mt, "method": "tet"})
        _save_partial(o, domain.pitch)
        return mt

    def block_on_tets() -> bool:
        """Whether the whole design space as one solid block is out of reach of the goal on the tet mesh too
        (bound_note); then it joins the outcomes, for what it reads, and the run ends without a part.

        Asked when the tets measured two parts too weak that the voxels passed. The voxel reading of the block cannot
        settle it: a generated mount on two bolts that take 26 N m between them (corpus-tri-mount-5) bends beside the
        bolt at 16 to 17 MPa however full it is, in cells of 3.6 mm round a 9 mm hole the voxels passed it, and the
        search went to 70% full in 44 minutes and delivered 147 g at 2.4 for 3. The solid 239 g settles at 2.5."""
        q = solid["o"]
        try:
            if q is None:
                ones = np.ones(domain.n_elem)
                q = attempt(1.0, None, 1.0, replay=(ones, ones))
                q.report["start"] = "bound: the whole design space, solid"
            if q.report.get("bodies", 1) > 1 or q.report["margin"] * min(p.tet_k for p in outcomes
                                                                         if getattr(p, "tet_k", None)) >= 1.0:
                # with room to spare even if the tets read it as far under the voxels as the worst part so far (the
                # robot turret's block, 14.9 for 2): a tet solve of 2.9 million unknowns to say what is known
                return False
            emit({"stage": "bound", "what": "the whole design space, solid, on the tet mesh"})
            if tet_confirm(q) is None:
                return False
        except Exception as exc:  # noqa: BLE001 - a bound that cannot be read is no bound; the search goes on
            emit({"stage": "bound", "error": str(exc)})
            return False
        # its strength as the tets read it, its travel as the larger of the two (_travel_on_both)
        tet = {c["name"]: c for c in q.report["confirm"]["cases"]}
        cases = [{**c, **{k: tet[c["name"]][k] for k in ("safetyFactor", "peakStress", "peakAt")
                          if k in tet.get(c["name"], {})}} for c in q.report["cases"]]
        note, out = bound_note(study, {**q.report, "cases": cases}, domain.pitch)
        emit({"stage": "bound", "outOfReach": out, **q.summary()})
        if out:
            q.report["bound"] = {"note": note, "outOfReach": True}
            q.passes = False
            run_notes.append(note)
            outcomes.append(q)
        return out

    def untet(o: Outcome):
        """Put `o` back on its voxel reading, keeping the tet one as a
        warning (where, how far below target)."""
        r = o.report
        c = r.pop("confirm")
        o.tet_k = None
        r.pop("voxelSafetyFactor", None)
        if "voxelCases" in r:
            r["cases"] = r.pop("voxelCases")
        r["safetyFactor"] = o.voxel_sf
        r["margin"] = _margin(study, r)
        o.passes = bool(r["margin"] >= 1.0) and _whole(r)
        r["tetCheck"] = c
        worst = min(c["cases"], key=lambda q: -q["peakStress"])
        r.setdefault("warnings", []).append(
            f"the tetrahedral cross-check reads SF {c['safetyFactor']:.2f} (voxel {o.voxel_sf:.2f}), its peak "
            f"{worst['peakStress']:.1f} MPa in {worst['name']!r} at "
            f"({', '.join(f'{v:.1f}' for v in worst['peakAt'])}): a stress the voxel grid does not resolve. "
            "Check it there (a fillet, a thicker wall, or how the part is really held).")
        _save_partial(o, domain.pitch)

    def layout_search(k: float):
        """Other layouts below a tet-confirmed pick with margin to spare.

        The fraction chain follows one layout down, warm-starting each step
        from the last, and a part whose strength is not monotone in the
        fraction stops on it: the wall bracket passed at 12.6% (tets 4.95
        for 2.5) with 10.2% and 11.4% failing (2.29, 2.12), all three
        descendants of the 15% design. So a few differently started designs
        are tried between the lightest confirmed design and the fraction
        its margin points at: warm from it, then a fresh coarse layout.
        Each that passes on its scaled voxel reading, or misses by under
        15%, is confirmed on tets; one that confirms becomes the design the
        next try starts below. (The bell crank went 24.3 -> 22.4 g this
        way, warm from its pick. A 1.5x wider filter, fresh or warm, came
        apart at these fractions, SF 0 on four parts, so it is not tried;
        fresh layouts confirmed nowhere either, but are the one start not
        descended from the chain.)"""
        confirmed = [i for i, q in enumerate(outcomes) if getattr(q, "tet_k", None) and q.passes]
        if not confirmed:
            return
        o = outcomes[min(confirmed, key=lambda i: _weigh(outcomes[i].report))]
        mt = o.report["margin"]
        if mt < _TET_CLOSE:
            return
        floor = max(o.volume_fraction * 1.03 / mt, 0.5 * o.volume_fraction, _VF_MIN)
        big = domain.n_elem >= _COARSE_MIN_CELLS
        starts = [("warm from the pick", lambda vf, o: attempt(vf, o.x, _WARM_BETA)),
                  ("cold", lambda vf, o: attempt(vf, _coarse_start(study, domain, vf, radius, should_stop)
                                                 if big else None, _WARM_BETA if big else 1.0))]
        runs = 0
        for name, start in starts:
            while runs < _LAYOUT_RUNS and not (should_stop is not None and should_stop()):
                top = o.volume_fraction
                if o.report["margin"] < _TET_CLOSE:
                    return
                vf = 0.5 * (floor + top)
                retry = False
                if name == "cold":
                    # a fraction the chain failed warm, between the floor
                    # and the pick, first: its own fresh layout is the one
                    # the chain lost (the robot arm's MJF wrist link: 5.25% warm from
                    # 6% read tets 0.99, fresh 4.00 for 2, 37.2 g against
                    # 41.0; the midpoint, 4.2%, read 0.41)
                    fresh = [q.volume_fraction for q in outcomes
                             if str(q.report.get("start", "")).startswith(("cold", "layout search: cold"))]
                    lost = [q.volume_fraction for q in outcomes
                            if not q.passes and floor < q.volume_fraction < top and q.voxel_sf
                            and q.report.get("bodies", 1) <= 1 and str(q.report.get("start", "")).startswith("warm")
                            and not any(abs(q.volume_fraction - v) < 0.003 for v in fresh)]
                    if lost:
                        vf, retry = max(lost), True
                if top - vf < max(0.005, 0.05 * top) and not retry:
                    break
                if name.startswith("warm") and any(abs(q.volume_fraction - vf) < 0.003 for q in outcomes):
                    break   # the chain already ran warm there
                emit({"stage": "optimize", "volumeFraction": vf, "start": name})
                try:
                    q = start(vf, o)
                except RuntimeError:
                    break
                runs += 1
                q.report["start"] = f"layout search: {name}"
                outcomes.append(q)
                calibrate(q, k)
                emit({"stage": "outcome", **q.summary()})
                if q.report.get("bodies", 1) > 1 or (q.report.get("margin") or 0.0) < 0.85:
                    break
                mq = tet_confirm(q)
                if mq is None or mq < 1.0:
                    if mq is None:
                        q.tet_k, q.passes = 0.0, False
                    break
                o = q   # it held: try once more, below it
            if runs >= _LAYOUT_RUNS:
                break

    def strength_polish(k: float):
        """Take off the material the part's own failure does not need.

        The search scales a stiffness design until its check passes. Where
        the part breaks at its layer bond, stiffness did not shape it for
        that. The bond is loaded by what crosses the layers (the shear a
        web carries between two chords, a member pulled along the build
        axis), stiffness is bought mostly with material along them, and the
        printed hook's picks came out with an in-plane margin of 4 to 6
        beside a bond margin of 2.5: chords twice as heavy as their stress
        asks for, and a mass set by where a few cross-layer members happened
        to fall (one grid's hook passed at 33 g, the same search on grids 1%
        apart in pitch at 38 and 40 g).

        So the confirmed pick is handed to the optimizer that holds stress
        as a limit (constrained.py: von Mises and the layer bond, as
        verification reads them) and minimizes mass, from the pick's own
        design at its sharpest projection, in small steps: the surface
        moves, the layout stays. It only has to take material off, which
        is what that method does well; made to add strength instead it
        spent 27% more mass for 11%.

        Its stress reading is not the check's (the eroded design on the
        design grid against the meshed part), and the two drift apart as
        the design moves: over 120 iterations at one limit the hook's check
        fell from 2.59 to 2.04 while the optimizer's own reading held. So
        the limit is only trusted over a stride of iterations, and each
        stride's limit is set through the drift the last one measured. Each stride
        starts from a design the check passed, with the limit set on that
        design itself (the optimizer's reading of it, times the margin the
        check found), and ends in a check. A stride that lands under the
        target is dropped and taken again at half the length from the
        design before it. The lightest design left is confirmed on the
        tetrahedra like any other pick; with margin still to spare there,
        it goes on from that reading, and if the tetrahedra read it under
        the target, the design a stride before it is confirmed instead.
        The search's pick stays in the outcomes: nothing here can leave a
        study with a heavier part than it had."""
        goal = study.goal
        bond = _layer_bond_limit(study)
        mode = os.environ.get("LOADPATH_POLISH", "1")
        if mode == "0" or goal.safety_factor is None or not _constrained_applies(study) \
                or (bond is None and mode != "all"):
            return
        from .constrained import Limits, optimize_constrained

        band = contact_band(study, domain)     # the checks' own, so the limit is held on the material they judge
        # The polish reads the cell corners by default: on the shared reading it held the check
        # better over a long stride (docs/development-notes/CONVERGENCE.md, cause 7) but its hooks came out at 35.1,
        # 35.5 and 35.7 g in three runs against 33.4 g on the corners (main 5ebc087).
        # LOADPATH_POLISH_READ=average puts it on the shared reading.
        polish_radius = optimizer_radius(study, domain) if os.environ.get("LOADPATH_POLISH_READ") == "average" \
            else None
        conf = [q for q in outcomes if getattr(q, "tet_k", None) and q.passes and q.x is not None]
        if not conf:
            return
        src = min(conf, key=lambda q: _weigh(q.report))

        def sf_margin(q):
            r = q.report
            sf = r["safetyFactor"] if getattr(q, "tet_k", None) else (r.get("calibration") or r)["safetyFactor"]
            return sf / goal.safety_factor

        cs = [c for c in src.report.get("cases") or [] if c.get("safetyFactor") is not None]
        by_bond = bond is None or (bool(cs) and min(cs, key=lambda c: c["safetyFactor"]).get("limitedBy") == "layer bond")
        # stress is what holds the pick back (not buckling, deflection, a frequency): only
        # then does a step on the stress limit move its margin
        if not by_bond or src.report["margin"] < _POLISH_SPARE or sf_margin(src) > 1.05 * src.report["margin"] \
                or _malformed(study, src.report):
            return

        def opts(q, n):
            return SimpOptions(volume_fraction=q.volume_fraction, filter_radius=radius, max_iterations=n, x0=q.x,
                               beta_start=SimpOptions.beta_max, move=_POLISH_MOVE, tol=_POLISH_TOL,
                               stall_window=_POLISH_ITERATIONS, extrusion=study.extrusion, pattern=study.pattern,
                               build_direction=study.print_direction,
                               one_piece=study.length_scale if study.one_piece else None)

        def readings(res):
            rec = res.delivered or (res.history[-1] if res.history else {})
            st_ = [v for kk, v in rec.items() if kk.startswith("stress.")]
            df_ = [v for kk, v in rec.items() if kk.startswith("deflection.")]
            bk_ = [v for kk, v in rec.items() if kk.startswith("buckling.") and np.isfinite(v) and v > 0]
            jt_ = [v for kk, v in rec.items() if kk.startswith("joint.")]
            return (max(st_) if st_ else None), (max(df_) if df_ else None), (min(bk_) if bk_ else None), \
                (max(jt_) if jt_ else None)

        def worst_deflection(q):
            return max((c["deflection"] for c in q.report.get("cases") or []), default=None)

        want_defl = goal.max_deflection is not None and bool(worst_deflection(src))
        # Buckling held too, where it is near enough to bind (_POLISH_BUCKLING of the target or
        # under): the trim thins the members, and a strut's Euler load goes with its section
        # squared, so it can land on buckling well before the bond's limit (the printed hook:
        # 27 g). Held on the optimizer's own reading scaled by the check's, as stress is.
        bf_src = src.report.get("bucklingFactor")
        want_buck = bool(goal.buckling and _BUCKLING_IN_OPTIMIZER and bf_src
                         and bf_src < _POLISH_BUCKLING * goal.safety_factor
                         and os.environ.get("LOADPATH_POLISH_BUCKLING", "1") != "0")
        # the optimizer's own reading of the design it starts from
        try:
            read = readings(optimize_constrained(domain, study.elastic(), opts(src, 1), Limits(
                1.0, 1.0 if want_defl else None, study.material.E, buckling=1.0 if want_buck else None,
                bond=bond, contact_band=band, radius=polish_radius, joint=1.0 if domain.mate_joints else None)))
        except (RuntimeError, ValueError):
            return
        if not read[0]:
            return
        chain, reads = [src], {id(src): read}    # designs the check passed, lightest last; the optimizer's reading of each
        kq = src.tet_k
        stride, spent, confirms = _POLISH_STRIDE, 0, 0
        # How far the check moved against the optimizer's own reading over the last stride
        # (1: in step). Even on one reading the two drift apart as the members thin: the
        # optimizer judges the design on its own grid, members two or three cells across,
        # the check the meshed part. Held at one limit for 40 iterations the hook's check
        # fell 12% under it. The next stride's limit is set through what the last one showed;
        # a stride that misses is taken once more at its length through its own drift before
        # it is halved.
        drift, retried = 1.0, False
        # A design the tetrahedra read just under the target (_POLISH_RESCUE or over) is not
        # dropped at once: a short stride from it at the limit its own tet reading asks for
        # puts back the little the check found missing, where the check found it missing.
        # On the hook the polished designs passed the voxel check and read 0.98-0.99 on tets.
        repair, rescues = False, 0
        while not (should_stop is not None and should_stop()):
            cur = chain[-1]
            more = repair or (spent < _POLISH_ITERATIONS and stride >= _POLISH_MIN_STRIDE
                              and cur.report["margin"] >= _POLISH_DONE)
            if more:
                s_read, d_read, b_read, j_read = reads[id(cur)]
                # (a repair adds material: a drift that let the trim go further is not its own)
                # A trim aims at half its margin (geometrically) and is checked there: one stride
                # straight onto the target took the hook's pick from 40.3 to 35.5 g and stopped,
                # where strides that left margin walked on to 33.4 g. A repair aims at the target.
                aim = sf_margin(cur) if repair else sf_margin(cur) ** 0.5
                s_lim = s_read * aim * (min(drift, 1.0) if repair else drift)
                d_lim = d_read * goal.max_deflection / worst_deflection(cur) if want_defl and d_read else None
                bf_cur = cur.report.get("bucklingFactor")
                # (the optimizer's reading over the check's, times what the check asks)
                b_lim = b_read * goal.safety_factor / bf_cur if want_buck and b_read and bf_cur else None
                # (likewise the joints': the optimizer's reading, times the margin the check found)
                joint_sf = [c["safetyFactor"] for c in cur.report.get("contacts") or []]
                j_lim = j_read * min(joint_sf) / goal.safety_factor if j_read and joint_sf else None
                emit({"stage": "optimize", "volumeFraction": cur.volume_fraction, "start": "strength polish",
                      "limits": {"stress": s_lim, "deflection": d_lim, "buckling": b_lim, "joint": j_lim}})

                def on_iter(rec, xp, vf=cur.volume_fraction):
                    emit({"stage": "optimize", "volumeFraction": vf, **rec}, xp)

                try:
                    res = optimize_constrained(domain, study.elastic(), opts(cur, stride), Limits(
                        s_lim, d_lim, study.material.E, buckling=b_lim, bond=bond, contact_band=band,
                        radius=polish_radius, joint=j_lim),
                        on_iter=on_iter, should_stop=should_stop)
                    q = attempt(res.volume_fraction, None, None, made=(res.x, res.xphys, {
                        "iterations": res.iterations, "converged": res.converged, "seconds": res.seconds,
                        "achievedVolumeFraction": res.volume_fraction, "method": "strength polish",
                        "limits": {"stress": s_lim, **({"deflection": d_lim} if d_lim is not None else {}),
                                   **({"buckling": b_lim} if b_lim is not None else {})}}, res.xlevel))
                except (RuntimeError, ValueError):
                    if repair:
                        repair, stride = False, 0
                        chain.pop()
                        continue
                    stride //= 2
                    continue
                spent += max(res.iterations, 1)
                q.report["start"] = f"strength polish of {src.volume_fraction:.3f}"
                outcomes.append(q)
                calibrate(q, kq)
                emit({"stage": "outcome", **q.summary()})
                _save_partial(q, domain.pitch)
                got = readings(res)
                d_used = drift
                if q.voxel_sf and got[0] and not _malformed(study, q.report):
                    # sf goes as 1 / stress: in step, the two ratios multiply to 1
                    d = (sf_margin(q) / sf_margin(cur)) * (got[0] / s_read)
                    drift = float(np.clip(d, _POLISH_DRIFT[0], _POLISH_DRIFT[1]))
                if repair:
                    stride = 0
                    if not q.passes or not q.voxel_sf or not got[0] or _malformed(study, q.report) \
                            or (len(chain) > 1 and _weigh(q.report) >= _weigh(chain[-2].report)):
                        q.passes = False
                        if rescues < _POLISH_RESCUES and q.voxel_sf and drift < 0.99 * d_used:
                            rescues += 1    # missed by a drift now measured: once more, through it
                            stride = _POLISH_STRIDE // 2
                            continue
                        repair = False
                        chain.pop()     # not rescued (or no lighter than the design before it)
                        while len(chain) > 1 and not chain[-1].passes:
                            chain.pop()
                        continue
                    repair = False
                    chain[-1] = q       # in place of the design it rescued: the tetrahedra read it next
                    reads[id(q)] = got
                    continue
                if not q.passes or not q.voxel_sf or not got[0] or _malformed(study, q.report):
                    q.passes = False
                    if not retried and drift < 0.99 * d_used:
                        retried = True  # missed by a drift now measured: again, through it
                    else:
                        stride //= 2    # under the target (or not a part): again from `cur`, half as far
                    continue
                retried = False
                if _weigh(q.report) > (1.0 - 2e-3) * _weigh(cur.report):
                    q.passes = False    # nothing came off: `cur` is at its limit
                    stride = 0
                    continue
                chain.append(q)
                reads[id(q)] = got
                continue
            # the lightest design the check passes: the tetrahedra decide
            if cur is src or getattr(cur, "tet_k", None):
                return
            if confirms >= _POLISH_CONFIRMS:
                cur.passes = False
                chain.pop()
                return
            confirms += 1
            mt = tet_confirm(cur)
            if mt is None:
                cur.tet_k, cur.passes = 0.0, False
                chain.pop()
                return
            kq = cur.tet_k
            if _POLISH_RESCUE <= mt < 1.0 and rescues < _POLISH_RESCUES and cur.x is not None:
                rescues += 1
                repair, stride = True, _POLISH_STRIDE // 2
                continue
            if mt < 1.0:
                # read under the target there: the designs before it are re-read
                # through this one's calibration, and the lightest that still passes is next
                chain.pop()
                for q in chain:
                    if getattr(q, "tet_k", None) is None:
                        calibrate(q, kq)
                while len(chain) > 1 and not chain[-1].passes:
                    chain.pop()
                stride = 0
            else:
                stride = max(stride, _POLISH_MIN_STRIDE) if spent < _POLISH_ITERATIONS else 0

    def calibrate(o: Outcome, k: float):
        """Read `o`'s voxel safety factor through the tet calibration k (1
        restores the voxel reading). A tet-confirmed outcome keeps its own."""
        if getattr(o, "tet_k", None) is not None or not o.voxel_sf:
            return
        r = o.report
        if k == 1.0:
            r.pop("calibration", None)
            m = _margin(study, r)
        else:
            r["calibration"] = {"tetOverVoxel": k, "safetyFactor": o.voxel_sf * k}
            m = _margin(study, {**r, "safetyFactor": o.voxel_sf * k})
        r["margin"] = m
        o.passes = bool(m >= 1.0) and _whole(r)
        prefetch_tets(o)

    def run_constrained(limits, x0) -> Outcome:
        t_a = time.time()
        o = _run_constrained(limits, x0)
        spent.append(time.time() - t_a)
        return o

    def _run_constrained(limits, x0) -> Outcome:
        from .constrained import optimize_constrained

        emit({"stage": "optimize", "limits": {"stress": limits.stress, "deflection": limits.deflection}})

        def on_iter(rec, xp):
            emit({"stage": "optimize", **rec}, xp)

        beta0 = _WARM_BETA if x0 is not None else 1.0
        if x0 is None and domain.n_elem >= _COARSE_MIN_CELLS:
            x0 = _coarse_start(study, domain, float(goal.volume_fraction or 0.3), radius, should_stop)
            beta0 = _WARM_BETA if x0 is not None else 1.0
        res = optimize_constrained(
            domain, study.elastic(),
            SimpOptions(volume_fraction=float(goal.volume_fraction or 0.3), filter_radius=radius,
                        max_iterations=study.max_iterations, x0=x0, beta_start=beta0,
                        extrusion=study.extrusion, pattern=study.pattern,
                        build_direction=study.print_direction),
            limits, on_iter=on_iter, should_stop=should_stop)
        mesh, rinfo = reconstruct(study, domain, _meshed_field(res), ReconstructOptions())
        beat = getattr(should_stop, "beat", None)
        mass = float(mesh.volume) * study.material.density / 1000.0
        if beat is not None and mass >= beat and should_stop is not None and should_stop():
            # Cut off by the clock or its box, and no lighter than the
            # search's passing part it is a bonus to: whatever it reads, it
            # is not the pick. Its check (verify, then tets) was the
            # pegboard holder's last 14 minutes, all past its time limit.
            report = {"mass": mass, "safetyFactor": 0.0, "cases": [], "margin": 0.0,
                      "warnings": [f"stopped at {mass:.1f} g, no lighter than the search's {beat:.1f} g part: "
                                   "not checked"]}
            o = Outcome(res.volume_fraction, mesh, report,
                        {"iterations": res.iterations, "converged": res.converged, "seconds": res.seconds,
                         "achievedVolumeFraction": res.volume_fraction, "method": "constrained"}, rinfo)
            o.grid = grid
            o.xphys, o.xlevel, o.x, o.voxel_sf, o.passes = res.xphys, res.xlevel, res.x, None, False
            emit({"stage": "outcome", **o.summary()})
            return o
        # The tet cross-check starts beside the voxel check, not after it:
        # every constrained part with a voxel reading is read on tets
        # (below), the mesher is most of that minute and a half, and it
        # ran while three cores sat idle (the wrist yoke: 85 s a part
        # after a 117 s check).
        job = None
        if tets_on[0] and prefetch.on:
            from types import SimpleNamespace

            from .crosscheck import element_size

            job = SimpleNamespace(mesh=mesh)
            prefetch.submit(study, job, contact_band(study, domain))
        try:
            report = verify_part(study, mesh, min_pitch=0.5 * domain.pitch, contact_band=contact_band(study, domain),
                                 max_pitch=domain.pitch, allow_bodies=COUNTED)
        except BaseException:
            if job is not None:
                prefetch.drop(job)
            raise
        if report.get("cases"):
            m0 = mesh
            mesh, rinfo, report = _round_hotspots(
                study, domain, _meshed_field(res), mesh, rinfo, report,
                lambda m: verify_part(study, m, min_pitch=0.5 * domain.pitch,
                                      contact_band=contact_band(study, domain), max_pitch=domain.pitch))
            if mesh is not m0 and job is not None:
                # the tets read the part as delivered: the rounded one
                prefetch.drop(job)
                job.mesh = mesh
                prefetch.submit(study, job, contact_band(study, domain))
        report.setdefault("warnings", []).extend(fragment_warnings(rinfo, mesh))
        _sound(report, mesh)
        opt = {"iterations": res.iterations, "converged": res.converged, "seconds": res.seconds,
               "achievedVolumeFraction": res.volume_fraction, "method": "constrained",
               "limits": {"stress": limits.stress, "deflection": limits.deflection,
                          **({"buckling": limits.buckling} if limits.buckling is not None else {})}}
        last = res.delivered or (res.history[-1] if res.history else {})
        bks = [v for kk, v in last.items() if kk.startswith("buckling.")]
        if bks:
            opt["bucklingFactor"] = float(min(bks))   # the optimizer's own reading, eroded grey design
        js = [v for kk, v in last.items() if kk.startswith("joint.")]
        if js:
            opt["jointUse"] = float(max(js))
        o = Outcome(res.volume_fraction, mesh, report, opt, rinfo)
        o.grid = grid
        o.xphys = res.xphys
        o.xlevel = res.xlevel
        o.voxel_sf = report.get("safetyFactor")
        m = _margin(study, report)
        report["margin"] = m
        # in pieces (a mounting pad left loose) is not a part, whatever its margin
        o.passes = bool(m >= 1.0) and _whole(report)
        o.x = res.x
        if job is not None:
            if o.voxel_sf and report.get("bodies", 1) <= 1:
                o.tet_job = job
            else:
                prefetch.drop(job)     # not one the loop below confirms
        emit({"stage": "outcome", **o.summary()})
        _save_partial(o, domain.pitch)     # (these parts were never written: a run killed here kept none)
        return o

    tets_on = [False]     # the constrained loop's tet confirms (run_constrained starts them early)
    goal = study.goal
    if _nothing_to_design(study, domain):
        ones = np.ones(domain.n_elem)
        o = attempt(1.0, None, 1.0, replay=(ones, ones))
        o.optimizer.pop("recalled", None)
        o.optimizer["asDrawn"] = True
        o.report["start"] = "as drawn: nothing to design"
        outcomes.append(o)
        if goal.safety_factor is not None or goal.max_deflection is not None:
            m = tet_confirm(o) if goal.safety_factor is not None and _confirm_on_tets(study, outcomes) else None
            if m is None and o.passes:
                _confirm(o)
            run_notes.append(_drawn_note(study, o.report, o.passes))
            best = 0 if o.passes else None
        else:
            run_notes.append(_drawn_note(study, o.report, True))
            best = 0
        emit({"stage": "outcome", **o.summary()})
    elif goal.method == "constrained" and _constrained_applies(study):
        from .constrained import Limits
        from .verify import STRESS_ALLOWANCE

        mat = study.material
        stress = mat.strength / (goal.safety_factor * STRESS_ALLOWANCE) if goal.safety_factor else None
        # The verified mesh reads differently from the optimizer's model
        # (finer grid, refined hotspots, members a cell thick that mesh
        # thinner), so the limits are scaled by one factor t until the
        # verified part lands on the target. Rescaling by each run's ratio
        # alone swung: the wall bracket's first run reads 17 MPa in the
        # optimizer and 377 MPa verified, the next limit (0.8 MPa) built
        # 100 g at SF 13, and four runs ended anywhere from 43 g to 174 g
        # with the target nudged by 2%. Once one run passes and one fails,
        # bisect t between them (geometrically), and warm-start only from a
        # passing design, never from a collapsed one.
        # With the tet cross-check (goal.confirm), each run is read on tets
        # and t is steered by that reading: the voxel one left the wall
        # brackets at SF 2.7-2.8 on voxels and 3.6 on tets for 2.5.
        tets = goal.safety_factor is not None and _confirm_on_tets(study, outcomes)
        tets_on[0] = tets
        # Buckling (goal.buckling): the optimizer holds the design's smallest
        # buckling load factor at sf * kb / t (bucklingopt.py), so t relaxes
        # or tightens stress and stability together and the bisection below
        # stays one-dimensional. kb is the optimizer's reading over the
        # verified part's (the grey eroded design on the fine grid against
        # the meshed part on the check's coarser grid), taken from the last
        # run: the two differ by a factor that holds roughly steady from one
        # design to the next.
        sf_b = goal.safety_factor if (goal.buckling and goal.safety_factor and _BUCKLING_IN_OPTIMIZER) else None
        kb = _BUCKLING_START
        # the same for the joints to the bodies loads come through (Limits.joint), read on the design's own cells
        sf_j, kj = (goal.safety_factor if domain.mate_joints else None), 1.0
        fails = []
        t, t_pass, t_fail, x_pass = 1.0, None, None, None
        x_near = None   # a near miss's design (_NEAR_MISS), the next run's start while none has passed
        at = seed.limits() if seed is not None and seed.ok else None
        if at is not None:
            # `loadpath rebuild`: the previous design was made here, at this limit scale. The scale carries what
            # the check reads over the optimizer's model for this part, which a moved feature or a new load
            # changes little, so the first part starts where the last run landed
            t, kb = at[0], at[1] or kb
            x_near, how = seed.warm_start(seed.vf)
            emit({"stage": "rebuild", "limitScale": t, "reason": seed.why})
        relaxed = []    # (t, ratio) of the passing runs while none has failed (_relax_step)
        pass_mass, pass_t = [], []   # the passing runs' masses and limit scales (_mass_floor)
        for _ in range(_MAX_CONSTRAINED_RUNS + (len(carry_over) if at is not None else 0)):
            if should_stop is not None and should_stop() or no_room():
                break
            limits = Limits(stress * t if stress is not None else None,
                            goal.max_deflection * t if goal.max_deflection is not None else None, mat.E,
                            buckling=sf_b * kb / t if sf_b is not None else None,
                            # the layer bond from the start, read as the check reads it. On the
                            # corner reading it over-constrained (wall bracket 34.7 g against 30.6 g,
                            # motor mount 29.3 against 27.8 g on parts the check passes without it);
                            # on the shared reading 31.3 and 27.9 g, within noise of the parts made
                            # without it (docs/development-notes/CONVERGENCE.md, cause 7). LOADPATH_BOND_CONSTRAINED=0
                            # leaves it to the check (and the polish).
                            bond=_layer_bond_limit(study)
                            if optimizer_radius(study, domain) and os.environ.get("LOADPATH_BOND_CONSTRAINED") != "0"
                            else None,
                            contact_band=contact_band(study, domain) if optimizer_radius(study, domain) else None,
                            radius=optimizer_radius(study, domain),
                            joint=t * kj / sf_j if sf_j else None)
            try:
                # (the carried part was made at this limit scale: passing, it steers t like any run)
                o = carried_part(method="constrained") if at is not None else None
                if o is None:
                    o = run_constrained(limits, x_pass if x_pass is not None else x_near)
            except (RuntimeError, ValueError) as exc:
                # (ValueError: the design let go of a load's region, which
                # then touches no material in the verify)
                # a run whose solve broke down (the design let go of a
                # support: the robot arm's yoke, wrist link and upper arm) is a
                # failed run; one that fails first ends the constrained
                # attempt, and the search below takes over
                fails.append(f"t {t:.3g}: {exc}")
                if at is not None and all(q.optimizer.get("carried") for q in outcomes):
                    # the previous design did not solve under the edit: as the method starts by itself
                    at, x_near, t, kb = None, None, 1.0, _BUCKLING_START
                    continue
                if not any(q.optimizer.get("method") == "constrained" for q in outcomes):
                    break
                t_fail = t if t_fail is None else min(t_fail, t)
                t = (t_pass * t_fail) ** 0.5 if t_pass is not None else 0.5 * t
                continue
            o.optimizer.update(limitScale=float(t), bucklingScale=float(kb))
            if at is not None and not any(not q.optimizer.get("carried") for q in outcomes) and not o.optimizer.get("carried"):
                o.report["start"] = how
                seed.started(how)
            outcomes.append(o)
            if tets and o.voxel_sf and o.report.get("bodies", 1) <= 1 and _reach_settled(o.report, should_stop):
                # the tet reading cannot bring it within reach of the search's part (_reach_settled)
                if getattr(o, "tet_job", None) is not None:
                    prefetch.drop(o.tet_job)
                    o.tet_job = None
                o.passes = False
                o.report.setdefault("warnings", []).append(
                    "not confirmed on tets: at the largest tet over voxel reading of this run's parts it is still "
                    "too heavy for its margin to reach the search's part")
            elif tets and o.voxel_sf and o.report.get("bodies", 1) <= 1 and tet_confirm(o) is None:
                tets = tets_on[0] = False   # the mesher failed: voxels from here on
            r = o.report
            rs = r["safetyFactor"] / goal.safety_factor if goal.safety_factor else None
            rd = goal.max_deflection / max(c["deflection"] for c in r["cases"]) if goal.max_deflection else None
            rb = None
            if sf_b is not None and r.get("bucklingFactor") is not None:
                rb = r["bucklingFactor"] / sf_b
                lo = o.optimizer.get("bucklingFactor")
                if lo is not None and np.isfinite(lo) and lo > 0:
                    kb = float(np.clip(lo / r["bucklingFactor"], 0.5 * kb, 2.0 * kb))
            rj = None
            if sf_j and r.get("contacts"):
                rj = min(c["safetyFactor"] for c in r["contacts"]) / sf_j
                used = o.optimizer.get("jointUse")
                if used and rj > 0:
                    kj = float(np.clip(used * rj * sf_j, 0.5 * kj, 2.0 * kj))
            ratio = min(v for v in (rs, rd, rb, rj) if v is not None)
            if o.optimizer.get("carried") and (not o.passes or heavier(o)):
                continue    # weak where the edit cut it, or with idle material: no word on the limit scale
            # (what goal.method auto weighs against the search's part: _out_of_reach)
            emit({"reading": "constrained", "mass": _weigh(r), "ratio": float(ratio)})   # (no stage: not a step of the run)
            if ratio >= 1.0:
                if ratio < _CONSTRAINED_DONE:
                    break
                if t_pass is None or t > t_pass:
                    t_pass, x_pass = t, o.x
                pass_mass.append(_weigh(r))
                pass_t.append(t)
                if t_fail is None and _mass_floor(pass_mass, pass_t):
                    break
            elif t_fail is None or t < t_fail:
                t_fail = t
            near = ratio < 1.0 and _near_miss(ratio, r)
            if near:
                x_near = o.x
            if t_pass is not None and t_fail is not None:
                if t_fail / t_pass < 1.15:
                    break
                t = (t_pass * t_fail) ** 0.5
            elif near:
                # a stress goes as the section's inverse at most as steeply as
                # 1/A (a tie): tightening the limit by the shortfall over the
                # band's middle lands the warm-started part in the band
                t *= ratio / _RELAX_AIM
            elif t_fail is not None:
                # a stress limit acts roughly in proportion; never more than
                # 4x a step, so one wild reading cannot overshoot far
                t *= min(max(ratio, 0.25), 0.9)
            else:
                relaxed.append((t, ratio))
                t *= _relax_step(relaxed)
        passing = [i for i, o in enumerate(outcomes) if o.passes]
        best = min(passing, key=lambda i: _weigh(outcomes[i].report)) if passing else None
        if best is None and fallback:
            # Search instead, on the search's own grid: the constrained
            # method runs finer (minimum member 2.5 cells across), and the
            # search on that grid broke down on the robot-arm yoke too.
            import dataclasses

            why = ("the constrained method found no passing design"
                   + (f" ({'; '.join(fails)})" if fails else "") + ": searched over volume fractions instead")
            r = _run_single(dataclasses.replace(study, goal=dataclasses.replace(goal, method="search")),
                            on_progress, should_stop)
            r.warnings.insert(0, why)
            return r
    elif goal.safety_factor is not None or goal.max_deflection is not None or _durability_drives(study):
        vf = float(goal.volume_fraction or 0.3)
        if memory is not None:
            vf, why = memory.first_fraction(vf)
            if why:
                emit({"stage": "recall", "volumeFraction": vf, "reason": why})
        lo_fail, hi_pass = None, None   # (vf, margin) brackets
        if seed is not None and seed.ok and memory is None:
            # the previous part, read under this study, is one end of the
            # bracket already, and the fraction its margin points at is
            # where to start (the previous run's own margin-fraction slope)
            vf = carry_over[0][0] if carry_over else seed.first_fraction(_VF_MIN, _VF_MAX)
            lo_fail, hi_pass = seed.bracket()
            emit({"stage": "rebuild", "volumeFraction": vf, "reason": seed.why})
        # The envelope's own limit (bound_note): asked once a search is
        # failing its way up, by meshing and verifying the whole design
        # space as a solid block, a minute where another optimization is
        # several. A crank lever asked to flex under 1 mm where its solid
        # envelope flexes 2.2 ran to the 70% ceiling and was told to "raise
        # the volume fraction or the material"; a corner bracket whose solid
        # block passes (SF 2.78 for 2.5) stopped at the same ceiling with
        # "more material is not allowed" and no part.
        solid = {"o": None, "tried": os.environ.get("LOADPATH_BOUND") == "0", "out": False, "margin": None}
        if hi_pass is not None:
            solid["tried"] = True    # the previous part passes: the envelope is not the question
        known = (study.raw or {}).get(_BOUND_KEY)
        if known is not None and not solid["tried"]:
            # read once before the pitch starts (_envelope_first): not again
            # on each grid, and its margin brackets the search from the start
            solid.update(tried=True, margin=known.get("margin"), known=True)

        def envelope_bound():
            solid["tried"] = True
            emit({"stage": "bound", "what": "the whole design space, solid"})
            try:
                ones = np.ones(domain.n_elem)
                q = attempt(1.0, None, 1.0, replay=(ones, ones))
            except Exception as exc:  # noqa: BLE001 - a bound that cannot be read is no bound; the search goes on
                emit({"stage": "bound", "error": str(exc)})
                return
            q.report["start"] = "bound: the whole design space, solid"
            note, out = bound_note(study, q.report, domain.pitch)
            q.report["bound"] = {"note": note, "outOfReach": out}
            solid.update(o=q, out=out, margin=q.report.get("margin"))
            emit({"stage": "bound", "outOfReach": out, **q.summary()})

        if bound_only:
            # _envelope_first: the block alone, before any search is started
            envelope_bound()
            q = solid["o"]
            return StudyResult(study=study, domain=info, outcomes=[q] if q is not None else [], best=None,
                               seconds=time.time() - t0,
                               warnings=list(domain.warnings) + ([q.report["bound"]["note"]] if q is not None else []))
        pieces: list[float] = []
        spare = None      # (vf, margin) of the previous part with the edit drawn in, when it passes with idle material
        for _ in range(_MAX_SEARCH_RUNS + len(carry_over)):     # (the carried part is a read, not a run)
            if should_stop is not None and should_stop() or no_room():
                break
            o = carried_part() or run_one(vf)
            outcomes.append(o)
            m = o.report["margin"]
            if o.optimizer.get("carried") and (not o.passes or heavier(o)):
                # weak where the edit cut it, or with idle material, which says nothing of the fraction: on from the
                # mapped start
                spare = (vf, m) if o.passes else None
                vf = seed.first_fraction(_VF_MIN, _VF_MAX)
                continue
            if m < 1.0 and hi_pass is None and spare is not None and spare[0] > vf:
                hi_pass = spare
            if m < 1.0 and hi_pass is None and not solid["tried"] and (lo_fail is not None or vf >= _VF_MAX - 1e-9):
                # the second part in a row to fail with none passing yet
                envelope_bound()
                if solid["out"]:
                    break
            if m >= 1.0 and o.report.get("bodies", 1) > 1:
                # strong enough but in pieces (a fastener's rings or an
                # unloaded pad left floating) is a failed outcome: step up
                # about a third, more material reconnects it. It used to
                # count as passing and end the search with no passing part.
                if _pieces_again(pieces, vf, hi_pass is not None):
                    # More material came back in pieces again: each piece
                    # carries its own load to its own support and nothing in
                    # the load cases asks them to hold each other, so no
                    # fraction joins them (a VESA plate came out as two
                    # straps at 30%, 39%, 52% and 70%). Stop adding.
                    pieces.append(vf)
                    break
                pieces.append(vf)
                m = 0.8
            if m >= 1.0:
                hi_pass = (vf, m) if hi_pass is None or vf < hi_pass[0] else hi_pass
            else:
                lo_fail = (vf, m) if lo_fail is None or vf > lo_fail[0] else lo_fail
            # bracket closed to within 10% of the passing fraction (an
            # absolute 0.02 was 30% at the low fractions large design spaces
            # end at: the robot-arm upper arm stopped at 0.075 with 0.058 failing,
            # 222 g where ~0.066 would have passed lighter)
            if hi_pass and lo_fail and hi_pass[0] - lo_fail[0] < max(0.005, 0.1 * hi_pass[0]):
                break
            if hi_pass and hi_pass is not spare and 1.0 <= hi_pass[1] < 1.12:
                break   # passing with under 12% to spare: close enough
            if hi_pass and lo_fail:
                # Bracketed: bisect. The margin is not smooth in the volume
                # fraction (a slightly different fraction can settle in a
                # different layout: the arm link read 0.49 at 30% and 1.30 at
                # 38%), so interpolating between brackets kept landing on the
                # wrong side of a jump; halving the bracket always closes it.
                # The measured exponent places the step inside the middle of
                # the bracket (_model_step), never outside it.
                (v1, m1), (v2, m2) = lo_fail, hi_pass
                nxt = _model_step(v1, m1, v2, m2)
                if memory is not None:
                    # any fraction inside the bracket closes it; a stored one is free
                    nxt = memory.snap(nxt, v1, v2, skip=[q.volume_fraction for q in outcomes])
            else:
                # Aim a little past the target; never more than halve or
                # double in one step, where the linear model stops holding.
                nxt = vf * 1.05 / max(m, 1e-9)
                p = _margin_exponent([(q.volume_fraction, q.report["margin"]) for q in outcomes
                                      if q.passes or not q.optimizer.get("carried")])
                if p is not None:
                    nxt = vf * (1.05 / max(m, 1e-9)) ** (1.0 / p)
                nxt = _toward_block(nxt, m, lo_fail, solid["margin"])
                nxt = float(np.clip(nxt, vf * 0.5, vf * 2.0))
                if memory is not None:
                    nxt = memory.snap(nxt, skip=[q.volume_fraction for q in outcomes])
            nxt = float(np.clip(nxt, _VF_MIN, _VF_MAX))
            # A step under 0.005 stops an unbracketed search. A bracket is
            # left to the 10% rule above: its midpoint sits half the gap from
            # either end, and at low fractions that is under 0.005 while the
            # gap is still worth closing (the robot arm's MJF wrist link passed at 6%,
            # SF 4.36 for 2, failed at 5.2%, and stopped there at 43.5 g
            # without trying 5.6%).
            if abs(nxt - vf) < 0.005 and not (hi_pass and lo_fail):
                break
            vf = nxt
        if not any(q.passes for q in outcomes) and outcomes and (not solid["tried"] or solid.get("known")) \
                and solid["o"] is None and not (should_stop is not None and should_stop()):
            envelope_bound()
        if solid["o"] is not None and not any(q.passes for q in outcomes):
            # Nothing lighter passes. Out of reach: the block goes in as the
            # strongest part there is, with what it reads. Within reach: the
            # block is a part that meets the goal, and the lightest one found;
            # a search that stops at 70% full and hands back nothing has
            # thrown away the answer (unless the study asks for a
            # self-supporting print, which a solid envelope need not be).
            q = solid["o"]
            run_notes.append(q.report["bound"]["note"])
            if len(pieces) > 1:
                run_notes.append(
                    f"every lighter design was strong enough but in pieces, at {100 * pieces[0]:.0f}% and again at "
                    f"{100 * pieces[-1]:.0f}% of the design space: each piece carries its own load to its own "
                    "support, and no load case asks the pieces to hold each other, so material alone never joins "
                    "them. A lighter one-piece part needs the load that makes it one part in service: a case that "
                    "runs between the pieces (a twist, a side load, how it is carried before it is fastened), or "
                    "a preserved link between them")
            strict = study.print_direction is not None or bool(_making(study).get("access"))
            if q.passes and strict:
                q.passes = False
                run_notes.append("that block is not delivered as the part: it is not shaped by the overhang, "
                                 "casting or milling rule the study sets")
            elif q.passes:
                run_notes.append("no lighter design passed, so the solid block is delivered: the envelope, "
                                 "not the search, sets this part's mass. Give it more room for a lighter one")
            outcomes.append(q)
            emit({"stage": "outcome", **q.summary()})
        passing = [i for i, o in enumerate(outcomes) if o.passes]
        best = min(passing, key=lambda i: _weigh(outcomes[i].report)) if passing else None
        voxel_confirm = True
        if goal.safety_factor is not None and _confirm_on_tets(study, outcomes):
            # The voxel analysis reads peak stress high against a body-fitted
            # mesh (24-49% on the motor mount and bell crank), so a pick
            # that meets the target on voxels carries that much extra
            # material. Confirm the pick on tetrahedra instead, scale every
            # voxel safety factor by what that showed (tet / voxel), and let
            # the search step down to the fraction that meets the target on
            # the tet mesh; each new pick is confirmed there in turn.
            voxel_confirm = False
            k, tet_fail, confirms, extra = 1.0, None, 0, 0
            while not (should_stop is not None and should_stop()):
                passing = [i for i, q in enumerate(outcomes) if q.passes
                           and (tet_fail is None or q.volume_fraction > tet_fail)]
                best = min(passing, key=lambda i: _weigh(outcomes[i].report)) if passing else None
                if best is None:
                    # Nothing passes. A heavier part that only the scaled reading fails is read on the tets itself:
                    # one part's ratio is not the next one's. The robot turret's coarse case read 0.22 at 181 g, where
                    # the voxels (3.4 mm) missed the peak at the hub, and that failed every heavier part: 327.7 g was
                    # taken for 2.06 where its own tets read 4.66 (3 mm).
                    unread = [q for q in outcomes if tet_fail is not None and q.volume_fraction > tet_fail
                              and getattr(q, "tet_k", None) is None and q.voxel_sf and _whole(q.report)
                              and _margin(study, {**q.report, "safetyFactor": q.voxel_sf}) >= 1.0]
                    if unread and confirms < _TET_CONFIRMS:
                        q = min(unread, key=lambda q: q.volume_fraction)
                        confirms += 1
                        mq = tet_confirm(q)
                        if mq is None:
                            voxel_confirm = True
                            break
                        if mq < 1.0:
                            tet_fail = q.volume_fraction
                        continue
                    # step up from the heaviest part the tets read, if what it asks for has not been tried, else from the
                    # largest fraction tried
                    top = max(outcomes, key=lambda q: q.volume_fraction)
                    if extra >= _TET_EXTRA_RUNS or no_room():
                        break
                    vf = _tet_step_up(outcomes, tet_fail)
                    if vf is None and top.volume_fraction >= _VF_MAX:
                        break
                    if vf is None:
                        vf = float(np.clip(top.volume_fraction * 1.05 / max(top.report["margin"], 1e-9),
                                           top.volume_fraction + 0.01, _VF_MAX))
                    outcomes.append(run_one(vf))
                    calibrate(outcomes[-1], k)
                    extra += 1
                    continue
                o = outcomes[best]
                if getattr(o, "tet_k", None) is None:
                    if confirms >= _TET_CONFIRMS:
                        break
                    confirms += 1
                    mt = tet_confirm(o)
                    if mt is None:
                        voxel_confirm = True
                        break
                    if mt < 1.0 and confirms == 1 and o.tet_k >= _TET_DISAGREE:
                        # The tet mesh reads the voxel search's own pick below target. Either the part is a little
                        # light (a lug: tets 0.97 of the target, voxels 1.10), which more material mends, or the
                        # voxel grid missed a peak in geometry the search cannot change (the robot arm's turret:
                        # SF 1.20 on the wall of a bolt's driver access, 1.3 mm from the bore that holds it, and
                        # three steps up to 0.24 left it at 230 g). One heavier part, read on tets too, tells them
                        # apart: when that falls short as well, a part whose tet reading is at the target but had not
                        # settled (counted lower for it) goes to the voxel reading, the tet one going out as a
                        # warning. A part the tets measured under the target fails (_measured_weak). The heavier part is one the search already has, or a step.
                        up = [q for q in outcomes if q.passes and q is not o and q.volume_fraction > o.volume_fraction]
                        if up:
                            up = min(up, key=lambda q: q.volume_fraction)
                        elif o.volume_fraction < _VF_MAX and not no_room():
                            up = run_one(float(np.clip(o.volume_fraction * 1.05 / max(mt, 1e-9),
                                                       o.volume_fraction + 0.01, _VF_MAX)))
                            outcomes.append(up)
                            extra += 1
                        mu = None
                        if up:
                            confirms += 1
                            mu = tet_confirm(up)
                        if mu is None or mu < 1.0:
                            # the voxel grid may settle only what the tets left open
                            read = [q for q in (o, up) if q and getattr(q, "tet_k", None) is not None]
                            still = [q for q in read if not _measured_weak(study, q)]
                            for q in still:
                                untet(q)
                            if still or mu is None:
                                voxel_confirm = True
                                break
                            if block_on_tets():
                                break
                            # both measured too weak: the search goes on from the heavier, on tets
                            o, mt = up, mu
                    elif mt < 1.0 and confirms == 1 and block_on_tets():
                        # So far under the voxels that no step up mends it, unless the block itself holds. A bracket
                        # on two bolts (corpus-bracket-4: tets 1.2, voxels 5.0) was searched to 70% full on three
                        # grids for 24 minutes, each part turned down by the first one's ratio, and refused with no
                        # reason; its 269 g part reads 1.7 for 3 beside a bolt.
                        break
                    k = o.tet_k
                    for q in outcomes:
                        calibrate(q, k)
                    if mt < 1.0:
                        tet_fail = max(tet_fail or 0.0, o.volume_fraction)
                    continue   # re-pick: the calibration may pass a lighter one
                # o is confirmed and the lightest that passes: step down
                # toward the fraction the confirmed margin points at, unless
                # it is already close, or a failing fraction sits within 10%
                mt = o.report["margin"]
                # The fraction just below that failed only on its scaled voxel
                # reading is confirmed on tets directly before the search
                # stops on it: the voxel reading can fall off a cliff the tet
                # mesh does not see (the wall bracket: voxel SF 2.65 at 7.8%
                # and 0.81 at 7.1%, tets 4.06 at 7.8%), and the ratio of one
                # design says little about the next.
                near = [i for i, q in enumerate(outcomes)
                        if getattr(q, "tet_k", None) is None and not q.passes and q.voxel_sf
                        and q.volume_fraction < o.volume_fraction and q.report.get("bodies", 1) <= 1
                        and (tet_fail is None or q.volume_fraction > tet_fail)]
                if mt >= _TET_CLOSE and near and confirms < _TET_CONFIRMS:
                    q = outcomes[max(near, key=lambda i: outcomes[i].volume_fraction)]
                    confirms += 1
                    mq = tet_confirm(q)
                    if mq is None or mq < 1.0:
                        if mq is None:
                            q.tet_k = 0.0   # do not try it again
                            q.passes = False
                        tet_fail = max(tet_fail or 0.0, q.volume_fraction)
                    continue
                lo = max((q.volume_fraction for q in outcomes
                          if not q.passes and q.volume_fraction < o.volume_fraction), default=None)
                if mt < _TET_CLOSE or extra >= _TET_EXTRA_RUNS or \
                        (lo is not None and o.volume_fraction - lo < max(0.005, 0.1 * o.volume_fraction)):
                    break
                nxt = max(o.volume_fraction * 1.03 / mt, 0.5 * o.volume_fraction)
                if lo is not None:
                    nxt = max(nxt, 0.5 * (lo + o.volume_fraction))
                nxt = float(np.clip(nxt, _VF_MIN, _VF_MAX))
                # already tried there; inside a bracket the bracket sets the
                # scale (the bell crank confirmed 7.03%, SF 4.85 for 3, with
                # 6.25% failing at 2.93, and its midpoint 6.64% sat under
                # 0.005 from 6.25%, so nothing in between was tried)
                tol = 0.005 if lo is None else min(0.005, 0.25 * (o.volume_fraction - lo))
                if any(abs(nxt - q.volume_fraction) < tol for q in outcomes) or no_room():
                    break
                outcomes.append(run_one(nxt))
                calibrate(outcomes[-1], k)
                extra += 1
            if not voxel_confirm and not (should_stop is not None and should_stop()):
                layout_search(k)
                strength_polish(k)
            confirmed_ok = [i for i, q in enumerate(outcomes) if getattr(q, "tet_k", None) is not None and q.passes]
            if not voxel_confirm and not confirmed_ok and should_stop is not None and should_stop() \
                    and any(q.passes for q in outcomes):
                # out of time (--time-limit) before any tet confirm: hand
                # over the voxel-verified pass, marked as such, not nothing
                for q in outcomes:
                    q.report.setdefault("warnings", []).append(
                        "the run stopped at its time limit before the tet re-check: this outcome is "
                        "verified on voxels only (they read 10-40% high near sharp corners); "
                        "`loadpath verify` it, or give the run more time")
                    if getattr(q, "tet_k", None) is None:
                        q.report["tetsNotRun"] = "the run stopped at its time limit before it"
                voxel_confirm = True
            if should_stop is not None and should_stop() and goal.safety_factor:
                # a search cut off by --time-limit has not found the lightest
                # part: the best pass may hold far more than the goal asks
                ok = [q for q in outcomes if q.passes and q.report.get("safetyFactor")]
                if ok:
                    top = min(ok, key=lambda q: q.volume_fraction)
                    sf = float(top.report["safetyFactor"])
                    if sf > 1.25 * float(goal.safety_factor):
                        top.report.setdefault("warnings", []).append(
                            f"the search stopped at its time limit after {len(outcomes)} volume fraction(s): the "
                            f"lightest pass ({top.volume_fraction:.3f}) holds safety factor {sf:.2f} against the "
                            f"goal {float(goal.safety_factor):g}, so it is heavier than the goal needs. Give the "
                            "run more time (one fraction took "
                            f"{(time.time() - t0) / 60:.0f} min here) or start it at a lighter "
                            "`goal.volumeFraction`")
            if not voxel_confirm:
                # deliver only what the tet mesh confirmed; the rest keep
                # their calibrated reading, for the record
                for i, q in enumerate(outcomes):
                    if i not in confirmed_ok:
                        if q.passes:
                            # read as passing but never tet-confirmed (a lighter part was delivered first):
                            # say so, rather than leave a bare "failed"
                            q.report["notConfirmed"] = True
                            q.report.setdefault("warnings", []).append(
                                "not confirmed on the tetrahedral mesh (a lighter outcome was delivered "
                                "first); its safety factor is the calibrated estimate, not a failure")
                        q.passes = False
                best = min(confirmed_ok, key=lambda i: _weigh(outcomes[i].report)) if confirmed_ok else None
            else:
                for q in outcomes:
                    if getattr(q, "tet_k", None) is None:
                        calibrate(q, 1.0)
                _hold_refusals(outcomes)
                passing = [i for i, q in enumerate(outcomes) if q.passes]
                best = min(passing, key=lambda i: _weigh(outcomes[i].report)) if passing else None
        # Confirm the pick on a finer grid; if it fails there, it no longer
        # passes, and the search steps up from it by the confirmed margin.
        # Once a pick confirms, bisect back down into the gap to the fraction
        # that failed confirmation while that gap is over 10%: the step up
        # overshoots (the robot arm's wrist yoke failed at 0.080 and confirmed at
        # 0.102, 27.5 g, with SF 2 near 0.09).
        confirmed, conf_fail, conf_failed = set(), None, []
        for _ in range(_confirm_rounds(seed is not None and seed.used) if voxel_confirm else 0):
            if best is None or (should_stop is not None and should_stop()):
                break
            o = outcomes[best]
            if best not in confirmed:
                emit({"stage": "confirm", "volumeFraction": o.volume_fraction})
                mc = _confirm(o)
                emit({"stage": "confirmed", "volumeFraction": o.volume_fraction, "margin": mc, "method": "voxel-fine"})
                if mc < 1.0:
                    o.passes = False
                    conf_fail = max(conf_fail or 0.0, o.volume_fraction)
                    conf_failed.append(o.volume_fraction)
                    up = [i for i in confirmed if outcomes[i].volume_fraction > o.volume_fraction]
                    if up:
                        best = min(up, key=lambda i: _weigh(outcomes[i].report))
                        continue
                    # a heavier part that passed its analysis is confirmed
                    # before anything new runs: stepping up from each lighter
                    # pick in turn re-ran the same 0.7 design four times
                    heavier = [i for i, q in enumerate(outcomes) if q.passes and i not in confirmed
                               and q.volume_fraction > o.volume_fraction]
                    if heavier:
                        best = min(heavier, key=lambda i: _weigh(outcomes[i].report))
                        continue
                    vf = float(np.clip(o.volume_fraction * 1.05 / max(mc, 1e-9), o.volume_fraction + 0.01, _VF_MAX))
                    if any(abs(vf - q.volume_fraction) < 0.005 for q in outcomes):
                        vf = min(vf + 0.02, _VF_MAX)
                    if memory is not None:
                        vf = memory.snap(vf, skip=[q.volume_fraction for q in outcomes])
                    if no_room():
                        break
                    if any(abs(vf - f) < 0.005 for f in conf_failed):
                        # nowhere heavier to go (the pick sat at _VF_MAX): the
                        # step up re-ran the same recalled design, failed its
                        # confirm each time and delivered the last, never
                        # confirmed copy as passing. Nothing passes.
                        best = None
                        break
                    outcomes.append(run_one(vf))
                    passing = [i for i, q in enumerate(outcomes) if q.passes]
                    best = min(passing, key=lambda i: _weigh(outcomes[i].report)) if passing else None
                    continue
                confirmed.add(best)
            if conf_fail is None or o.volume_fraction - conf_fail < max(0.005, 0.1 * o.volume_fraction) \
                    or no_room():
                break
            q = run_one(0.5 * (conf_fail + o.volume_fraction))
            outcomes.append(q)
            if q.passes:
                best = len(outcomes) - 1
            else:
                conf_fail = q.volume_fraction
        if voxel_confirm and best is not None and best not in confirmed:
            # the confirm runs ran out on a pick that only passed its
            # analysis grid: confirm it now, or fall back to the lightest
            # confirmed part; never deliver it as passing unconfirmed
            o = outcomes[best]
            def _confirm_one(q):
                emit({"stage": "confirm", "volumeFraction": q.volume_fraction})
                m = _confirm(q)
                emit({"stage": "confirmed", "volumeFraction": q.volume_fraction, "margin": m, "method": "voxel-fine"})
                return m
            if not (should_stop is not None and should_stop()):
                mc = _confirm_one(o)
                if mc >= 1.0:
                    confirmed.add(best)
                else:
                    o.passes = False
            if best not in confirmed:
                if o.passes:
                    o.report.setdefault("warnings", []).append(
                        "the run stopped before this outcome's finer-grid confirm: it is verified on the "
                        "analysis grid only; `loadpath verify` it, or give the run more time")
                else:
                    # The pick failed its confirm and no confirm run was left (quick mode has none, so
                    # the loop above never ran): see _confirm_next.
                    best = _confirm_next(outcomes, o, confirmed, _confirm_one, should_stop)
        if voxel_confirm and best is None and conf_failed:
            top = max(outcomes, key=lambda q: q.volume_fraction)
            mcs = [q.report["confirm"]["margin"] for q in outcomes if (q.report.get("confirm") or {}).get("margin")
                   is not None]
            ceiling = " (the search's ceiling)" if top.volume_fraction >= _VF_MAX - 1e-9 else ""
            best_m = f" (best confirmed margin {max(mcs):.2f})" if mcs else ""
            run_notes.append(
                f"no volume fraction passes: up to {top.volume_fraction:.3f}{ceiling}, every part that passed "
                f"its analysis failed the finer-grid confirm{best_m}. Lower the target, use a stiffer or "
                "stronger material, or widen the design space")
        # The voxel-confirmed counterpart of layout_search: a fraction below
        # the pick that failed warm, carried down from the pick's layout, is
        # run once more from its own coarse layout. The warm chain can lose
        # the layout on the way down: the robot arm's MJF wrist link (no tet confirm,
        # a layered process) read SF 1.42 at 5.25% warm from 6% (tets 1.16)
        # and 2.06 started fresh (tets 4.49), 37.2 g against the 41.0 g pick.
        # Each fresh design that passes is confirmed on the finer grid like
        # any pick; one that holds becomes the pick, and the next failed
        # fraction below it is tried the same way.
        cold_runs = 0
        while voxel_confirm and best is not None and best in confirmed and cold_runs < _LAYOUT_RUNS \
                and not (should_stop is not None and should_stop()):
            o = outcomes[best]
            if o.report["margin"] < _TET_CLOSE:
                break
            fresh = [q.volume_fraction for q in outcomes if str(q.report.get("start", "")).startswith(
                ("cold", "layout search: cold"))]
            lost = [q.volume_fraction for q in outcomes
                    if not q.passes and q.volume_fraction < o.volume_fraction and q.voxel_sf
                    and q.report.get("bodies", 1) <= 1 and str(q.report.get("start", "")).startswith("warm")
                    and q.volume_fraction > o.volume_fraction * 1.03 / max(o.report["margin"], 1e-9)
                    and not any(abs(q.volume_fraction - v) < 0.003 for v in fresh)]
            if not lost or no_room():
                break
            vf = max(lost)
            emit({"stage": "optimize", "volumeFraction": vf, "start": "layout search: cold"})
            try:
                if domain.n_elem >= _COARSE_MIN_CELLS:
                    x0 = _coarse_start(study, domain, vf, radius, should_stop)
                    q = attempt(vf, x0, _WARM_BETA if x0 is not None else 1.0)
                else:
                    q = attempt(vf, None, 1.0)
            except RuntimeError:
                break
            cold_runs += 1
            q.report["start"] = "layout search: cold"
            outcomes.append(q)
            emit({"stage": "outcome", **q.summary()})
            if not q.passes:
                break   # fresh fails too: the fractions below it would not do better
            emit({"stage": "confirm", "volumeFraction": q.volume_fraction})
            mc = _confirm(q)
            emit({"stage": "confirmed", "volumeFraction": q.volume_fraction, "margin": mc, "method": "voxel-fine"})
            if mc < 1.0:
                q.passes = False
                break
            best = len(outcomes) - 1
            confirmed.add(best)
    else:
        fractions = [float(goal.volume_fraction)] + [v for v in goal.outcomes if v != goal.volume_fraction]
        if len(fractions) > 1 and _workers(len(fractions), cells=_study_cells(study)) > 1:
            import dataclasses
            singles = [dataclasses.replace(study, goal=dataclasses.replace(goal, volume_fraction=vf, outcomes=[]))
                       for vf in fractions]
            for r in _parallel(singles, None, should_stop):
                outcomes.extend(r.outcomes)
                for o in r.outcomes:
                    emit({"stage": "outcome", **o.summary()})
        else:
            for vf in fractions:
                if should_stop is not None and should_stop():
                    break
                outcomes.append(run_one(vf))
        best = 0 if outcomes else None

    if best is not None and 0 <= best < len(outcomes):
        run_notes.extend(_pieces_note(outcomes, best))
    if memory is not None:
        memory.save()
        info["recall"] = dict(memory.used)
    if seed is not None:
        info["rebuildSeed"] = seed.summary()
    return StudyResult(study=study, domain=info, outcomes=outcomes, best=best,
                       seconds=time.time() - t0, warnings=list(domain.warnings) + run_notes)


def _quick_limits():
    """Quick mode's search limits (quick.study sets them in the process that
    reads the study): a spawned worker (pitch starts, materials) imports this
    module afresh, so it takes them from LOADPATH_QUICK here, or each worker
    ran the full search and tet confirms."""
    global _MAX_SEARCH_RUNS, _CONFIRM_RUNS
    from . import quick
    if quick.on():
        # LOADPATH_QUICK_SEARCH_RUNS: a screen that wants the coarse search to
        # close in on the answer (explore.py) rather than stop at a loose bracket
        runs = int(os.environ.get("LOADPATH_QUICK_SEARCH_RUNS") or quick.STUDY["searchRuns"])
        _MAX_SEARCH_RUNS = min(_MAX_SEARCH_RUNS, runs)
        _CONFIRM_RUNS = min(_CONFIRM_RUNS, quick.STUDY["confirmRuns"])


_quick_limits()
