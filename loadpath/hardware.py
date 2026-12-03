"""Bought hardware read against what the solve puts on it.

jointcap.py reads each screw against its own strength. The rest of what a
printed part bears on is read here, from the same report["reactions"]:

- bearings (`hardware` entries of type "bearing"): the load on the bearing's
  seat against its catalogue ratings. Static: C0 / P0 (ISO 76). Life: ISO 281
  basic rating life L10 = (C / P)^p million revolutions, p = 3 (ball) or 10/3
  (roller), scaled by the reliability factor a1 (ISO 281 table: 90% 1, 95%
  0.64, ... 99% 0.25) and set against the hours the study asks for at the
  given rpm. P is the equivalent dynamic load X Fr + Y Fa; the defaults are
  X = 1, Y = 0 (pure radial), and a seat that carries more than a third as
  much axial as radial load is flagged, because X and Y then come from the
  bearing maker's table for that bearing, not from here.
- pins and shafts (type "pin"): the transverse force on the pin, over the lever
  arm the study gives, as bending and transverse shear. Static: von Mises
  sqrt(sigma^2 + 3 tau^2) against yield, sigma = 32 M / (pi d^3) and
  tau = 4 V / (3 A) (the circle's peak shear). With `ultimate` and a
  `rotating` shaft, fatigue by the distortion-energy Goodman line
  (Shigley eq. 7-8) with Marin factors from the surface, the size and the
  reliability, and `torque` as the steady part.

Every row says what it assumed (a factor that was defaulted, a load the
reaction does not give) and the check names the failure criterion: a safety
factor with no criterion is not a safety factor. The inputs are
`study.raw["hardware"]`; the result is report["hardware"].

Not covered, and named when it matters: bearing preload and misalignment,
lubrication and contamination life factors (a_ISO), keyway and groove
stress concentrations beyond the `Kf` given, and a shaft's deflection (the
critical speed and the bearing's tilt need the whole shaft, not one pin).
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["hardware_rows", "bearing_life", "bearing_static", "pin_static", "shaft_fatigue",
           "marin_endurance", "joint_constant", "frustum_stiffness", "separation_margin"]

# ISO 281 reliability factor a1
_A1 = ((0.90, 1.00), (0.95, 0.64), (0.96, 0.55), (0.97, 0.47), (0.98, 0.37), (0.99, 0.25))
# Marin reliability factor ke (Shigley table 6-5)
_KE = ((0.50, 1.0), (0.90, 0.897), (0.95, 0.868), (0.99, 0.814), (0.999, 0.753), (0.9999, 0.702))
# surface factor ka = a * Sut^b (Sut in MPa)
_KA = {"ground": (1.58, -0.085), "machined": (4.51, -0.265), "cold-drawn": (4.51, -0.265),
       "hot-rolled": (57.7, -0.718), "forged": (272.0, -0.995)}


def _table(tab, x, name):
    for k, v in tab:
        if abs(k - x) < 1e-9:
            return v
    raise ValueError(f"{name} {x:g} is not one of {[k for k, _ in tab]}")


def bearing_static(C0, P0):
    """Static safety factor s0 = C0 / P0 (ISO 76)."""
    return float(C0) / P0 if P0 > 0 else math.inf


def bearing_life(C, P, kind="ball", reliability=0.90):
    """Basic rating life in million revolutions, L10 = a1 (C / P)^p (ISO 281)."""
    p = 3.0 if kind == "ball" else 10.0 / 3.0
    a1 = _table(_A1, reliability, "reliability")
    return a1 * (float(C) / P) ** p if P > 0 else math.inf


def pin_static(F, d, lever, mode="cantilever", planes=1):
    """(bending stress, peak transverse shear, von Mises) in MPa for a round
    pin of diameter d (mm) carrying the transverse force F (N), `lever` mm
    from the support (cantilever, M = F a) or its span (simple, load at
    mid-span, M = F L / 4; fixed-fixed M = F L / 8). `planes`: shear planes
    that share F (2 for a pin in double shear)."""
    M = {"cantilever": F * lever, "simple": F * lever / 4.0, "fixed": F * lever / 8.0}[mode]
    sigma = 32.0 * M / (math.pi * d ** 3)
    tau = 4.0 * (F / planes) / (3.0 * math.pi * d ** 2 / 4.0)
    return sigma, tau, math.sqrt(sigma ** 2 + 3.0 * tau ** 2)


def marin_endurance(Sut, d, surface="machined", reliability=0.90):
    """Corrected endurance limit Se = ka kb ke Se' (MPa), Se' = 0.5 Sut up to
    1400 MPa and 700 above (Shigley ch. 6, rotating round bar)."""
    se_p = 0.5 * Sut if Sut <= 1400 else 700.0
    a, b = _KA[surface]
    ka = a * Sut ** b
    kb = 1.0 if d <= 2.79 else (1.24 * d ** -0.107 if d <= 51 else 1.51 * d ** -0.157)
    return se_p * ka * kb * _table(_KE, reliability, "reliability")


def shaft_fatigue(d, Sut, Ma=0.0, Mm=0.0, Ta=0.0, Tm=0.0, Kf=1.0, Kfs=1.0, surface="machined", reliability=0.90):
    """Distortion-energy Goodman safety factor of a round shaft (Shigley
    eq. 7-8): 1/n = 16/(pi d^3) [ A / Se + B / Sut ], A = sqrt(4 (Kf Ma)^2 +
    3 (Kfs Ta)^2), B the same for the mean parts. Moments in N·mm."""
    Se = marin_endurance(Sut, d, surface, reliability)
    A = math.sqrt(4 * (Kf * Ma) ** 2 + 3 * (Kfs * Ta) ** 2)
    B = math.sqrt(4 * (Kf * Mm) ** 2 + 3 * (Kfs * Tm) ** 2)
    inv = 16.0 / (math.pi * d ** 3) * (A / Se + B / Sut)
    return (1.0 / inv if inv > 0 else math.inf), Se


def frustum_stiffness(E, d, L, dw, half_angle_deg=30.0):
    """Stiffness (N/mm) of the clamped members, the pressure-cone frustum
    through a member of thickness L (mm), bolt hole d and bearing face dw
    (Shigley eq. 8-20, 30 degree half angle): E pi d tan(a) /
    ln[ (L tan a + dw - d)(dw + d) / ((L tan a + dw + d)(dw - d)) ]."""
    t = math.tan(math.radians(half_angle_deg))
    num = (L * t + dw - d) * (dw + d)
    den = (L * t + dw + d) * (dw - d)
    return E * math.pi * d * t / math.log(num / den)


def joint_constant(d, grip, dw, E_member, E_bolt=205000.0):
    """C = kb / (kb + km): the share of an external tensile load a bolt takes.
    kb = A E / grip over the clamped length; km from frustum_stiffness on the
    whole grip (one member, so the cone is the half-angle cone)."""
    kb = math.pi * d ** 2 / 4.0 * E_bolt / grip
    km = frustum_stiffness(E_member, d, grip, dw)
    return kb / (kb + km), kb, km


def separation_margin(Fi, P, C):
    """n0 = Fi / (P (1 - C)): the factor on P at which the clamp opens."""
    return Fi / (P * (1.0 - C)) if P > 0 else math.inf


def _reaction(reactions, support):
    for r in reactions or []:
        if r.get("support") == support:
            return r
    return None


def _split(force, axis):
    f = np.asarray(force, float)
    if axis is None:
        return float(np.linalg.norm(f)), 0.0
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    ax = float(f @ a)
    return float(np.linalg.norm(f - ax * a)), abs(ax)


def _bearing(h, reactions, goal):
    r = _reaction(reactions, h["support"])
    if r is None:
        return None, [f"hardware {h['id']}: no support named {h['support']!r} in the reactions (the bearing's seat "
                      "must be a support region the solve reports)"]
    kind = h.get("kind", "ball")
    X, Y = float(h.get("X", 1.0)), float(h.get("Y", 0.0))
    rel = float(h.get("reliability", 0.90))
    axis = h.get("axis")
    worst, warns = None, []
    for c in r["cases"]:
        if c["name"] == "preload":
            continue
        fr, fa = _split(c["force"], axis)
        P = X * fr + Y * fa
        if worst is None or P > worst["P"]:
            worst = {"case": c["name"], "radial": fr, "axial": fa, "P": P}
    if worst is None:
        return None, []
    # ISO 76 static equivalent load: the larger of Fr and X0 Fr + Y0 Fa (deep-groove ball defaults 0.6, 0.5)
    P0 = max(worst["radial"], float(h.get("X0", 0.6)) * worst["radial"] + float(h.get("Y0", 0.5)) * worst["axial"])
    row = {"id": h["id"], "type": "bearing", "support": h["support"], "kind": kind, **worst, "staticLoad": P0,
           "criterion": "ISO 76 static C0/P0 and ISO 281 basic rating life"}
    need_s = float(h.get("minStaticFactor", 1.5))
    s0 = bearing_static(h["staticRating"], P0) if h.get("staticRating") else None
    margins = []
    if s0 is not None:
        row["staticFactor"], row["staticFactorRequired"] = s0, need_s
        margins.append(s0 / need_s)
    if h.get("dynamicRating"):
        L10 = bearing_life(h["dynamicRating"], worst["P"], kind, rel)
        row["L10Mrev"] = L10
        if h.get("rpm"):
            Lh = L10 * 1e6 / (60.0 * float(h["rpm"]))
            row["L10Hours"] = Lh
            if h.get("hours"):
                row["lifeMargin"] = Lh / float(h["hours"])
                margins.append(row["lifeMargin"])
        elif h.get("revolutions"):
            row["lifeMargin"] = L10 / (float(h["revolutions"]) / 1e6)
            margins.append(row["lifeMargin"])
    row["margin"] = min(margins) if margins else None
    if worst["radial"] > 0 and worst["axial"] > worst["radial"] / 3.0 and "Y" not in h:
        warns.append(f"hardware {h['id']}: the seat carries {worst['axial']:.0f} N axial beside {worst['radial']:.0f} N "
                     "radial; P = Fr alone understates it. Give X and Y from the bearing's catalogue (and axis)")
    need = float(goal) if goal else 1.0
    if row["margin"] is not None and row["margin"] < need:
        why = "static load" if s0 is not None and s0 / need_s <= row.get("lifeMargin", math.inf) else "rating life"
        warns.append(f"hardware {h['id']} (bearing): its {why} reads {row['margin']:.2f}x what is asked "
                     f"(case {worst['case']!r}: {worst['radial']:.0f} N radial, {worst['axial']:.0f} N axial); "
                     "a bearing with a higher rating, or share the load over more seats")
    return row, warns


def _pin(h, reactions, goal):
    r = _reaction(reactions, h["support"])
    if r is None:
        return None, [f"hardware {h['id']}: no support named {h['support']!r} in the reactions"]
    d, lever = float(h["diameter"]), float(h.get("lever", 0.0))
    mode, planes = h.get("mode", "cantilever"), 2 if h.get("shear") == "double" else 1
    Sy = float(h["yield"])
    worst = None
    for c in r["cases"]:
        if c["name"] == "preload":
            continue
        F, _ = _split(c["force"], h.get("axis"))
        sig, tau, vm = pin_static(F, d, lever, mode, planes)
        if worst is None or vm > worst["vonMises"]:
            worst = {"case": c["name"], "force": F, "bending": sig, "shear": tau, "vonMises": vm}
    if worst is None:
        return None, []
    row = {"id": h["id"], "type": "pin", "support": h["support"], "diameter": d, "mode": mode, "lever": lever,
           **worst, "yieldMargin": Sy / worst["vonMises"] if worst["vonMises"] > 0 else math.inf,
           "criterion": "von Mises sqrt(sigma^2 + 3 tau^2) against yield"}
    margins, warns = [row["yieldMargin"]], []
    if h.get("ultimate") and h.get("rotating", False):
        M = {"cantilever": 1.0, "simple": 0.25, "fixed": 0.125}[mode] * worst["force"] * lever
        n, Se = shaft_fatigue(d, float(h["ultimate"]), Ma=M, Tm=float(h.get("torque", 0.0)),
                              Kf=float(h.get("Kf", 1.0)), Kfs=float(h.get("Kfs", 1.0)),
                              surface=h.get("surface", "machined"), reliability=float(h.get("reliability", 0.90)))
        row.update({"fatigueMargin": n, "enduranceLimit": Se, "criterion": row["criterion"] + "; fatigue: DE-Goodman"})
        margins.append(n)
        if "Kf" not in h:
            row["assumed"] = ["Kf = 1 (no shoulder, groove or keyway stress concentration)"]
    row["margin"] = min(margins)
    if lever <= 0 and mode != "cantilever":
        warns.append(f"hardware {h['id']}: no lever given, so no bending was read (shear alone)")
    need = float(goal) if goal else 1.0
    if row["margin"] < need:
        warns.append(f"hardware {h['id']} (pin): reads {row['margin']:.2f} against "
                     f"{'fatigue' if row.get('fatigueMargin') == row['margin'] else 'yield'} in case "
                     f"{worst['case']!r} ({worst['force']:.0f} N over a {lever:g} mm lever); a larger "
                     "diameter or a stronger steel")
    return row, warns


def hardware_rows(study, reactions, goal=None):
    """(rows, warnings) for the study's `hardware` entries."""
    raw = getattr(study, "raw", None) or {}
    rows, warns = [], []
    for h in raw.get("hardware") or []:
        fn = {"bearing": _bearing, "pin": _pin, "shaft": _pin}[h["type"]]
        row, w = fn(h, reactions, goal)
        if row:
            rows.append(row)
        warns += w
    return rows, warns
