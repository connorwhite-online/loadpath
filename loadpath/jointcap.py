"""What each bolted joint carries against what its screw can (gap 9).

A study's `fasteners` give the part its bores, seats and threads; the
solve gives the force each support reacts. This reads that force on every
screw (the supports named `<id>-...`, summed over the screw's own seats
and bores), splits it along and across the screw, and sets it against what
the screw holds:

- tension: the proof load of its property class on the stress area, less
  the preload already in it (the clamp is part of what the screw carries);
- shear across the shank: 0.6 x tensile strength on the stress area;
- both together on the usual interaction, (T / Tc)^2 + (V / Vc)^2 <= 1;
- an `end: "thread"` screw tapped into this part (no insert): the thread
  strips in the part's own material, shear over about half the cylinder
  the thread occupies, 0.6 x its strength.
- a rated insert: conservatively charge the full fresh preload plus the
  absolute axial reaction, with no credit for unloading the joint. Checked
  against hand sums across cases in tests/test_jointcap.py. The caller
  must match the cited rating to the actual insert and host.

What it cannot see is named, not guessed: a screw into wood, a wall or an
insert whose own rating is not in the study; a clamp that holds by friction
(its slip needs the joint's friction, set in the supports). The result is
report["joints"] (rows) and a warning where a screw carries less than the
goal's safety factor times its reaction.
"""
from __future__ import annotations

import numpy as np

from .fasteners import GRADES

__all__ = ["joint_capacity"]

_STRESS_AREA = 0.83          # d_stress / d: ISO metric coarse, M3 to M10 within 5%
_SHEAR_OF_TENSILE = 0.6      # shear strength over tensile (steel, ISO 898 / VDI 2230)
_STRIP_AREA = 0.5            # engaged thread shear area over pi d L (ISO thread: ~0.5-0.6)


def joint_capacity(study, reactions, goal_sf=None, material=None):
    """(rows, warnings) from the study's fasteners and report["reactions"]."""
    rows, warns = [], []
    info = getattr(study, "fastener_info", None) or []
    if not info or not reactions:
        return rows, warns
    preload = {j["id"]: float(j.get("preload", 0.0)) for j in (study.joints or [])}
    mat = material or study.material
    # friction slip: the clamp (what it keeps over the joint's life) times the friction of the seat; the
    # study's own seat friction where it sets one, else plastic on plastic or metal, about 0.3
    from .durability import clamp_retention

    mus = [float(sp.friction) for sp in study.supports if getattr(sp, "friction", None)]
    mu, mu_set = (max(mus), True) if mus else (0.3, False)
    keep = clamp_retention(mat, getattr(study, "durability", None))
    for f in info:
        fid, a = f["id"], np.asarray(f["axis"], float)
        mine = [r for r in reactions if str(r.get("support", "")).startswith(fid + "-")]
        if not mine:
            continue
        rm, rp = GRADES[f["grade"]]
        area = 0.25 * np.pi * (_STRESS_AREA * f["diameter"]) ** 2
        t_cap = max(rp * area - preload.get(fid, 0.0), 0.0)
        v_cap = _SHEAR_OF_TENSILE * rm * area
        strip = None
        if f["end"] == "thread" and not f.get("insert"):
            strip = _SHEAR_OF_TENSILE * mat.strength * _STRIP_AREA * np.pi * f["diameter"] * f["threadLength"]
        # per case: the screw's own reactions added up
        names = [c["name"] for c in mine[0]["cases"]]
        rating = f.get("insertPullout")
        pullout = pull_case = slip_case = None
        worst = None
        for i, name in enumerate(names):
            if name == "preload":
                continue
            fv = sum(np.asarray(r["cases"][i]["force"], float) for r in mine)
            ax = float(fv @ a)
            tens, shear = abs(ax), float(np.linalg.norm(fv - ax * a))
            util = (tens / t_cap) ** 2 + (shear / v_cap) ** 2 if t_cap > 0 else float("inf")
            m_bolt = 1.0 / np.sqrt(util) if util > 0 else float("inf")
            m_strip = strip / tens if strip and tens > 0 else float("inf")
            m = min(m_bolt, m_strip)
            if rating:
                if slip_case is None or shear > slip_case["shear"]:
                    slip_case = {"case": name, "shear": shear}
                demand = preload.get(fid, 0.0) + tens
                margin = rating["force"] / demand if demand else float("inf")
                if pullout is None or demand > pullout["demand"]:
                    pullout = {**rating, "case": name, "demand": demand,
                               "preload": preload.get(fid, 0.0), "margin": margin if demand else None}
                    pull_case = {"case": name, "tension": tens, "shear": shear, "margin": margin,
                                 "limitedBy": "insert pull-out"}
            if worst is None or m < worst["margin"]:
                worst = {"case": name, "tension": tens, "shear": shear, "margin": float(m),
                         "limitedBy": "thread strip" if m_strip < m_bolt else "screw"}
        if worst is None:
            continue
        # A governing pull-out case must not hide a screw overload in another case.
        screw = worst
        if pull_case and pull_case["margin"] < worst["margin"]:
            worst = pull_case
        slip_case = slip_case or worst
        slip = mu * keep * preload.get(fid, 0.0)
        sep = None
        if preload.get(fid, 0.0) > 0 and f.get("grip", 0) > 0 and f.get("head"):
            # does the clamp open: the share C of an axial load the screw takes (stiffness of screw and
            # clamped part, hardware.joint_constant), the rest unloads the clamp; it opens at Fi / (P (1 - C))
            from .hardware import joint_constant, separation_margin
            C, _, _ = joint_constant(f["diameter"], f["grip"], f["head"], mat.E)
            sep = {"jointConstant": float(C),
                   "separationMargin": float(separation_margin(keep * preload[fid], worst["tension"], C))}
        row = {"fastener": fid, "size": f["size"], "grade": f["grade"], "tensionLimit": float(t_cap),
               "shearLimit": float(v_cap), **({"stripLimit": float(strip)} if strip else {}), **worst,
               "slipLimit": float(slip), "friction": mu, "frictionAssumed": not mu_set,
               "slips": bool(slip > 0 and slip_case["shear"] > slip), **(sep or {})}
        if pullout:
            row["insertPullout"] = pullout
        elif f["end"] == "thread" and f.get("insert"):
            warns.append(f"fastener {fid}: insert pull-out unchecked. Supply fasteners[].insertPullout "
                         "with force (N) and source for this insert and host")
        rows.append(row)
        if row["slips"]:
            warns.append(f"fastener {fid}: its {slip_case['shear']:.0f} N across (case {slip_case['case']!r}) is over what the "
                         f"clamp holds by friction ({slip:.0f} N: {mu:g} x {keep * preload.get(fid, 0.0):.0f} N kept"
                         f"{'' if mu_set else ', friction assumed'}), so the part slips until the bore bears on the "
                         "screw: the joint has the clearance hole's play. Add a dowel or a locating pin, or more clamp")
        need = float(goal_sf) if goal_sf else 1.0
        if sep and sep["separationMargin"] < need:
            warns.append(f"fastener {fid}: the joint opens at {sep['separationMargin']:.2f}x the {worst['tension']:.0f} N "
                         f"pulling along it (case {worst['case']!r}; the screw takes {sep['jointConstant']:.2f} of it, "
                         f"the clamp keeps {keep * preload[fid]:.0f} N; wants {need:g}): more preload, a stiffer "
                         "clamped part, or more screws")
        if pullout and pullout["margin"] is not None and pullout["margin"] < need:
            warns.append(f"fastener {fid}: insert pull-out margin {pullout['margin']:.2f} in case "
                         f"{pullout['case']!r} (wants {need:g}). Rated {pullout['force']:g} N against "
                         f"{pullout['demand']:g} N including preload. Check a higher-rated insert or share the load")
        if screw["margin"] < need:
            warns.append(f"fastener {fid} ({f['size'] or 'd' + format(f['diameter'], 'g')}, class {f['grade']}) "
                         f"reads {screw['margin']:.2f} against its {screw['limitedBy']} in case "
                         f"{screw['case']!r} (carries {screw['tension']:.0f} N along, {screw['shear']:.0f} N across; "
                         f"wants {need:g}): a larger screw or a higher class (fasteners[].grade), or more screws")
    return rows, warns
