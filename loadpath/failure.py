"""
What breaks a printed part: the stress measures the checks read against
strength.

Von Mises against the tensile strength is the yield criterion of a ductile
metal: it has no idea whether a point is being pulled apart or squeezed,
and no idea the part was laid down in layers. A printed polymer differs on
both counts, and both change which point of a part fails first.

Pressure. A glassy or semi-crystalline polymer yields at a higher stress
in compression than in tension, because hydrostatic pressure closes the
free volume its chains shear through and hydrostatic tension opens it (and
opens the crazes and voids a print is full of). The standard description is
the pressure-modified von Mises criterion (Raghava, Caddell & Yeh, "The
macroscopic yield behaviour of polymers", J. Mater. Sci. 8, 1973): with
T and C the tensile and compressive strengths and m = C / T,

    sigma_eq = [(m - 1) I1 + sqrt((m - 1)^2 I1^2 + 4 m sigma_vm^2)] / (2 m)

against T, where I1 is the trace of the stress. It is sigma in uniaxial
tension, sigma / m in uniaxial compression, sigma_vm when m = 1, and it is
not zero under pure hydrostatic tension, which von Mises reads as no stress
at all: the root of a notch or a boss pulled three ways at once fails
earlier than its von Mises stress says, and the seat under a bolt head or a
strut in compression later. m is 1.2-1.35 across the amorphous polymers of
that paper; printed parts are taken at the low end (`COMPRESSION`), metals
and elastomers at 1.

Layers. A layered part has a second, weaker way to fail: along the bond
between two layers. A bond is pulled apart by the tension normal to it and
slid apart by the shear in its plane, and it does not matter to the bond
which of the two loads it; reading only the normal tension passes a boss
twisted about the build axis, or a short tab sheared across its layers, at
the full in-plane strength. The interaction is the usual quadratic one for
a weak plane (Hashin's matrix mode, the delamination criterion of
laminates):

    (sigma_n+ / Z)^2 + (tau / S)^2 = 1

with Z the bond's tensile strength (process.interlayer x strength), tau the
shear traction on the layer plane and S the bond's shear strength
(process.interlayerShear x strength; by default the bond is as much weaker
in shear as in tension, S = Z / sqrt(3), the shear strength of a von Mises
solid of strength Z). Compression across the layers closes the bond and
does not count against it; the friction it adds is ignored (conservative).
`bond_stress` returns the equivalent sqrt(sigma_n+^2 + (Z / S)^2 tau^2),
read against Z.

Both ratios are material data the datasheets rarely give; the defaults are
flagged "assumed" in the report (`failure`), a study or a calibrated card
overrides them, and docs/PHYSICS.md says what coupon measures each.
"""
from __future__ import annotations

import numpy as np

__all__ = ["RASTER_ACROSS", "COMPRESSION", "compression_ratio", "equivalent_stress", "bond_stress", "bond_shear_ratio",
           "criterion", "shoulder_radius", "MATERIAL_LENGTH", "material_length", "FRACTURE_LENGTH", "fracture_length"]

_RAGHAVA = "Raghava, Caddell & Yeh, J. Mater. Sci. 8 (1973): compressive / tensile yield 1.2-1.35 for glassy polymers"

# compressive / tensile strength by material family: (ratio, source, quality)
COMPRESSION = {
    "glassy": (1.2, _RAGHAVA + "; printed parts taken at the low end", "assumed"),
    "semicrystalline": (1.15, "nylons and polypropylene yield 1.1-1.3x higher in compression (pressure-dependent "
                              "yield); low end for printed parts", "assumed"),
    "elastomer": (1.0, "elastomers are strain-governed: no asymmetry taken", "assumed"),
    "metal": (1.0, "metals yield alike in tension and compression", "measured"),
}

_AVANZINI = ("Avanzini, Tomasoni, Xu, Berto & Razavi, Eng. Fract. Mech. 303 (2024) 110118: notched and cracked "
             "MJF PA 12 breaks when the strain energy averaged over a control volume of radius 0.86 mm round the "
             "notch reaches the plain material's (1.33 mm from K_Ic = 101 MPa mm^0.5 and the tensile strength; "
             "0.86 mm fitted to the sharp notches)")

# The length a material reads stress over, mm, by family: (radius, source,
# quality).
#
# A part does not fail when one point of it reaches the strength. It fails
# when a volume of material large enough to open a crack or a shear band
# does: the stress at the very root of a notch, at a re-entrant corner or
# at the edge of a clamp can be many times the strength (in linear
# elasticity it is unbounded at a sharp corner) over a few microns without
# anything happening. Neuber's micro-support, Peterson's notch sensitivity
# and Taylor's theory of critical distances (The Theory of Critical
# Distances, Elsevier 2007) all say the same thing: the stress that
# predicts failure is the stress averaged over a material length, which is
# set by the toughness and the strength, L = (K_Ic / sigma_0)^2 / pi. It is
# also the only peak a finite-element mesh can agree with itself about: the
# value at a node next to a corner is the mesh's, the average over a fixed
# volume converges.
#
# The radius is the one measured on printed PA 12. Printed PLA's length is
# longer (Ahmed & Susmel, Fatigue Fract. Eng. Mater. Struct. 41 (2018)
# 2071: L = 4.6 mm at an inherent strength equal to the tensile strength),
# so taking PA 12's for the glassy thermoplastics averages over less than
# they would allow (conservative). It agrees with what a datasheet's
# bending test says: EOS PA 2200 (data sheet of 01.09) breaks at 58 MPa
# outer-fibre stress in a 4 mm bar (ISO 178) against 48 MPa in tension, which is the tensile strength reached
# by the average over a 0.9 mm hemisphere at the surface. Brittle resins
# (PMMA's length is about 0.1 mm), metals (tens of microns) and elastomers
# (strain-governed) get none: for them the stress is read as finely as the
# analysis resolves it.
MATERIAL_LENGTH = {
    "semicrystalline": (0.86, _AVANZINI, "measured (PA 12)"),
    "glassy": (0.86, _AVANZINI + "; printed PLA's is longer (Ahmed & Susmel 2018: 4.6 mm), so this is "
                                 "the conservative one", "assumed"),
    "elastomer": (0.0, "elastomers are strain-governed: stress read at the analysis's resolution", "assumed"),
    "metal": (0.0, "a metal's critical distance is tens of microns: stress read at the analysis's resolution",
              "assumed"),
}
# brittle thermosets: no measured length, and PMMA's is about 0.1 mm
_BRITTLE = ("resin", "vero")

_FAMILY = {
    "pla": "glassy", "petg": "glassy", "abs": "glassy", "asa": "glassy", "resin": "glassy", "vero": "glassy",
    "pa12": "semicrystalline", "pa11": "semicrystalline", "pa": "semicrystalline", "pp": "semicrystalline",
    "tpu": "elastomer", "tpu88a": "elastomer", "agilus30": "elastomer",
}


def _family(material) -> str:
    try:
        from .thermal import _material_key

        key = _material_key(material)
    except Exception:
        key = str(getattr(material, "name", material)).lower()
    if key in _FAMILY:
        return _FAMILY[key]
    root = key.split("-")[0]
    if root in _FAMILY:
        return _FAMILY[root]
    # a custom material: polymers are under ~20 GPa and ~2.5 g/cm^3
    e, rho = getattr(material, "E", None), getattr(material, "density", None)
    if e is not None and rho is not None and (e > 20_000 or rho > 2.5):
        return "metal"
    if e is not None and e < 200:
        return "elastomer"
    return "glassy" if e is not None else "metal"


_SUSMEL = ("Ahmed & Susmel, Fatigue Fract. Eng. Mater. Struct. 41 (2018) 2071: FDM PLA, notched plates, "
           "L = 4.6 mm at an inherent strength equal to the tensile strength")
_NG = ("Ng & Susmel, Additive Manufacturing (2020, ADDMA_2019_2196): FDM ABS, L = (K_Ic / UTS)^2 / pi = 4.1 mm "
       "(UTS 23 MPa, K_Ic 2.6 MPa m^0.5), notch strength within 20%")

# The critical distance of an FDM part, mm, where it was measured on printed
# notched specimens: (L, source, quality). It is the length reading.Wide
# averages stress over (see there for how); MATERIAL_LENGTH's 0.86 mm is
# PA 12's, and over it a plate pulled through a pin in a hole read 0.3-0.5 of
# the load the published tests broke it at, over 4.6 mm 0.92-1.04
# (bench/published_joints.py). PETG has no measured length: the shorter of
# the two measured, which a tougher polymer would exceed (assumed).
FRACTURE_LENGTH = {
    "pla": (4.6, _SUSMEL, "measured"),
    "abs": (4.1, _NG, "measured"),
    "asa": (4.1, _NG + "; ASA taken as ABS", "assumed"),
    "petg": (4.1, "no measured length for FDM PETG; the shorter of PLA's and ABS's (" + _NG + ")", "assumed"),
}


def fracture_length(material, process=None):
    """(L mm, source, quality) for a printed glassy polymer on a filament
    printer (FRACTURE_LENGTH), or None where only MATERIAL_LENGTH is known.
    `process` is a spec.Process: only fdm reads a printed length."""
    if process is not None and str(getattr(process, "kind", "fdm")).lower() != "fdm":
        return None
    try:
        from .thermal import _material_key

        key = _material_key(material)
    except Exception:
        key = str(getattr(material, "name", material)).lower()
    return FRACTURE_LENGTH.get(key)


def compression_ratio(material) -> tuple:
    """(m = compressive / tensile strength, source, quality) for a
    materials.Material: its own `compression` when the study or a card gives
    one, else its family's."""
    own = getattr(material, "compression", None)
    if own is not None:
        return float(own), "given with the material", "study"
    return COMPRESSION[_family(material)]


def material_length(material) -> tuple:
    """(radius in mm of the volume stress is averaged over before it is read
    against strength, source, quality) for a materials.Material: its family's
    (MATERIAL_LENGTH). 0 means the analysis's own resolution."""
    fam = _family(material)
    try:
        from .thermal import _material_key

        key = _material_key(material)
    except Exception:
        key = str(getattr(material, "name", material)).lower()
    if fam == "glassy" and any(key == b or key.startswith(b + "-") for b in _BRITTLE):
        return (0.0, "a brittle thermoset: no measured length (PMMA's is about 0.1 mm), stress read at the "
                     "analysis's resolution", "assumed")
    return MATERIAL_LENGTH[fam]


def equivalent_stress(sig: np.ndarray, m: float = 1.0) -> np.ndarray:
    """The stress to read against the tensile strength, from stress tensors
    (n, 6) as (sx, sy, sz, txy, tyz, tzx): the pressure-modified von Mises
    stress for a compressive / tensile strength ratio m (von Mises at 1)."""
    sig = np.asarray(sig, float)
    sx, sy, sz, txy, tyz, tzx = sig.T
    vm2 = 0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) + 3.0 * (txy ** 2 + tyz ** 2 + tzx ** 2)
    if m == 1.0:
        return np.sqrt(vm2)
    a = (m - 1.0) * (sx + sy + sz)
    return (a + np.sqrt(a * a + 4.0 * m * vm2)) / (2.0 * m)


# The strength across a printed plate's lines (tension normal to them in the layer plane) over the strength
# along them, for a one-direction raster. Fitted to Hertel et al.'s pin-loaded PLA plates
# (data/published_joints.json): the 90 degree rows (lines across the load) broke at 628 and 644 N where
# the same reading at equal strength puts them at 885 and 835 N, i.e. 0.71 and 0.77; the lower, rounded
# down. Measured on PLA; ABS and PETG use it unmeasured. Only a process that names its rasterDirection
# reads it (a +-45 raster has no weak direction).
RASTER_ACROSS = 0.7


def bond_shear_ratio(process) -> float:
    """Z / S: the layer bond's tensile over its shear strength."""
    inter = float(getattr(process, "interlayer", 1.0))
    shear = getattr(process, "interlayer_shear", None)
    if shear is None:
        return float(np.sqrt(3.0))
    return inter / float(shear)


def bond_stress(sig: np.ndarray, n, shear_ratio: float = float(np.sqrt(3.0))):
    """The layer bond's equivalent stress for layers stacked along unit `n`:
    (equivalent, tension normal to the layers (>= 0), shear on the layer
    plane), each per row of `sig`. The equivalent reads against the bond's
    tensile strength; `shear_ratio` is that strength over the bond's shear
    strength."""
    sig = np.asarray(sig, float)
    n = np.asarray(n, float)
    n = n / np.linalg.norm(n)
    sx, sy, sz, txy, tyz, tzx = sig.T
    # traction on the layer plane, t = sigma . n
    tx = sx * n[0] + txy * n[1] + tzx * n[2]
    ty = txy * n[0] + sy * n[1] + tyz * n[2]
    tz = tzx * n[0] + tyz * n[1] + sz * n[2]
    sn = tx * n[0] + ty * n[1] + tz * n[2]
    tau = np.sqrt(np.maximum(tx * tx + ty * ty + tz * tz - sn * sn, 0.0))
    tens = np.maximum(sn, 0.0)
    return np.sqrt(tens * tens + (shear_ratio * tau) ** 2), tens, tau


def criterion(material, process=None) -> dict:
    """What a report says about the criteria it used (report["failure"])."""
    m, src, quality = compression_ratio(material)
    out = {"criterion": "pressure-modified von Mises" if m != 1.0 else "von Mises",
           "compressionRatio": m, "compressionSource": src, "compressionQuality": quality}
    if process is not None and getattr(process, "build", None) not in (None, "auto") \
            and getattr(process, "interlayer", 1.0) < 1.0:
        given = getattr(process, "interlayer_shear", None) is not None
        out["bond"] = {"criterion": "tension and shear on the layer plane, quadratic",
                       "tensile": process.interlayer,
                       "shear": process.interlayer / bond_shear_ratio(process),
                       "shearQuality": "study" if given else "assumed",
                       "shearSource": "process.interlayerShear" if given else
                       "the bond taken as much weaker in shear as in tension: interlayer / sqrt(3) of the "
                       "in-plane tensile strength"}
    return out


def shoulder_radius(D, d, bending, shear, strength, safety_factor, available):
    """Size a solid round shaft's isolated shoulder for elastic peak stress.

    D, d and available axial room in mm, nominal bending and torsion stresses
    and yield strength in MPa. Checked against Peterson charts 3.10 / 3.12
    via machine_elements.shoulder_kt and the Shigley table 7-1 estimates.
    Stay inside the charts. A passing lower endpoint bounds the required
    radius from above, it does not establish failure at smaller radii.
    """
    from math import hypot, isfinite, sqrt
    from .machine_elements import shoulder_kt

    if not (all(map(isfinite, (D, d, bending, shear, strength, safety_factor, available)))
            and D > d > 0 and min(strength, safety_factor, available) > 0):
        raise ValueError("need finite stresses, D > d > 0 and positive strength, safety factor and room")
    h = (D - d) / 2
    lo, hi = h / (4 if shear else 20), min(h, available)
    result = {"radius": None, "minChartRadius": lo, "maxRadius": hi, "required": safety_factor}
    if not bending and not shear:
        return dict(result, status="unloaded")
    if hi < lo:
        return dict(result, status="insufficient room within chart")

    def margin(r):
        kt, kts = shoulder_kt(D, d, r)
        return strength / hypot(kt * bending, sqrt(3) * kts * shear)

    # The bending chart changes polynomial at h/r = 2. Keep a passing
    # upper endpoint throughout, without interpolating across that join.
    if margin(hi) < safety_factor:
        return dict(result, status="increase section or strength", marginAtMax=margin(hi))
    if margin(lo) >= safety_factor:
        return dict(result, status="chart floor", radius=lo, margin=margin(lo))
    while True:
        mid = lo + (hi - lo) / 2
        if mid == lo or mid == hi:
            break
        if margin(mid) >= safety_factor:
            hi = mid
        else:
            lo = mid
    return dict(result, status="sized", radius=hi, margin=margin(hi))
