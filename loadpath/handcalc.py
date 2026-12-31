"""A hand calculation beside every solve, and a flag when they disagree.

An agent that sets up a study and reads back "SF 2.1" has nothing to tell it
the number is the right one for a load it placed wrongly, a support that
leaked, or a unit it slipped. An engineer's answer is a closed form first:
"the moment at the root over the section modulus is about 40 MPa". Two
anchors here, both from statics and the beam formulas, no fitting:

1. Statics closure (`statics`). The supports' reactions must add up to the
   loads applied, case by case. A gap over 2% means a load that did not act
   (a region off the part), a support that is not holding, or a mass or
   pressure the summary left out. Only loads that are plain forces are
   summed; a case with pressure, an uncertain direction, an impact or a
   free (inertia relief) part is skipped, and the row says why.

2. Beam anchor (`beam`). Where the part is a cantilever, one support
   holding a single force with a long lever (at least 3 sections' depth),
   the nominal stress at any cut is the textbook one: the cut's section
   area A and second moments I from the geometry itself, the axial force N
   and bending moment M from statics about the cut's centroid,

       sigma(u, v) = N / A + b u + c v,   [Iuv Ivv; Iuu Iuv] [b c]^T = [Mu, -Mv]^T

   (u, v in the cut's plane about its centroid; Mu, Mv the components of
   the load's moment about that centroid). The largest |sigma| over the
   cuts between the support and the load, set back a tenth of the lever
   from each end, is the nominal peak. It leaves out what concentrates
   stress (holes, fillets, the support's own corner), so the solve's peak
   should read at least that: a peak more than 15% BELOW the beam's means
   the load, the support or the section is not what was meant. A peak
   above it is stress concentration; the row gives the factor and flags
   one over 5, which a fillet or hole rarely reaches (a re-entrant corner
   or a thin neck the cuts missed is the usual cause).

3. Before the solve (`envelope`). The same beam formulas on the whole
   design space as if it were solid. It is the most material the part could
   have at every cut, so no part inside it has a lower nominal stress
   unless it relieves the bending (it is a reference, not a proof, and the
   warning leaves a 15% margin): when even it reads over the material's
   allowable stress, no shape in that box holds the load, and the study
   needs a bigger design space, a stronger material or a smaller load.

For a pin and roller, `simply_supported` gives reactions, shear and
moment independently of the solve. Checked against PL/4 at midspan
and Pab/L under an eccentric point load. Support regions alone do not
establish free rotation, so this calculation requires explicit selection.

Everything is MPa, mm, N.
"""
from __future__ import annotations

import numpy as np

from . import cutops

__all__ = ["statics", "beam", "simply_supported", "envelope", "section_stress", "handcalc_rows"]

CLOSURE_TOL = 0.02       # reactions vs loads: relative to the applied force
ANCHOR_TOL = 0.15        # the solve's peak below the beam's by more than this: flagged
KT_FLAG = 5.0            # the solve's peak over the beam's by more than this: flagged
SLENDER = 3.0            # lever over the section's depth for the beam to be one
_CUT_FRACTIONS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _basis(a):
    a = np.asarray(a, float)
    a = a / np.linalg.norm(a)
    t = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(a, t)
    u /= np.linalg.norm(u)
    v = np.cross(a, u)           # u x v = a: right-handed
    return a, u, v


class MeshSection:
    """The cut of a closed triangle mesh by a plane, as a point test. Not
    trimesh's `contains` (a ray cast per point against every face: 80k faces
    took more memory than a CI runner has): the plane's intersection with
    the faces is a set of segments, and a point is inside when a ray in the
    plane crosses them an odd number of times."""

    def __init__(self, mesh):
        self.v = np.asarray(mesh.vertices, float)
        self.f = np.asarray(mesh.faces, int)

    def plane(self, centre, a, u, v):
        c = np.asarray(centre, float)
        d = (self.v - c) @ a
        df = d[self.f]
        pos = df > 0
        mixed = pos.any(1) & ~pos.all(1)
        f, dfm, pm = self.f[mixed], df[mixed], pos[mixed]
        if not len(f):
            return lambda pts: np.zeros(len(pts), bool)
        one = pm.sum(1) == 1
        lone = np.where(one, pm.argmax(1), (~pm).argmax(1))      # the vertex alone on its side
        r = np.arange(len(f))
        i = f[r, lone]
        j = f[r, (lone + 1) % 3]
        k = f[r, (lone + 2) % 3]
        di = d[i]
        ta = (di / (di - d[j]))[:, None]
        tb = (di / (di - d[k]))[:, None]
        pa = self.v[i] + ta * (self.v[j] - self.v[i]) - c
        pb = self.v[i] + tb * (self.v[k] - self.v[i]) - c
        u0, v0, u1, v1 = pa @ u, pa @ v, pb @ u, pb @ v

        def inside(pts):
            q = np.asarray(pts, float) - c
            pu, pv = q @ u, q @ v
            if cutops.available():
                return cutops.inside_section(pu, pv, u0, v0, u1, v1)
            out = np.zeros(len(pts), bool)
            for s in range(0, len(pts), 256):
                a_, b_ = pu[s:s + 256, None], pv[s:s + 256, None]
                strad = (v0 > b_) != (v1 > b_)
                with np.errstate(divide="ignore", invalid="ignore"):
                    x = u0 + (b_ - v0) * (u1 - u0) / (v1 - v0)
                out[s:s + 256] = ((strad & (x > a_)).sum(1) % 2) == 1
            return out
        return inside


def section_stress(contains, centre, a, force, load_pt, moment=None, half=None, n=96):
    """(peak |sigma| MPa, area mm^2, depth mm) at the cut through `centre`
    perpendicular to `a` of the solid `contains` (points (m, 3) -> bool),
    for the force `force` (N) acting at `load_pt`, on the load side of the
    cut (a points from the cut to the load), plus the pure `moment` (N·mm)
    there. `half`: half-width (mm) of the square grid laid on the cut."""
    a, u, v = _basis(a)

    test = contains.plane(centre, a, u, v) if hasattr(contains, "plane") else contains

    def laid(g0, g1, g2, g3):
        gu, gv = np.linspace(g0, g1, n), np.linspace(g2, g3, n)
        U, V = np.meshgrid(gu, gv, indexing="ij")
        pts = np.asarray(centre, float) + U.reshape(-1, 1) * u + V.reshape(-1, 1) * v
        return U, V, np.asarray(test(pts), bool), (gu[1] - gu[0], gv[1] - gv[0])

    U, V, inside, (hu, hv) = laid(-half, half, -half, half)
    if not inside.any():
        return None
    # second pass: the same number of samples over the cut's own extent, so a thin section is resolved
    u0, u1 = U.reshape(-1)[inside].min() - hu, U.reshape(-1)[inside].max() + hu
    v0, v1 = V.reshape(-1)[inside].min() - hv, V.reshape(-1)[inside].max() + hv
    U, V, inside, (hu, hv) = laid(u0, u1, v0, v1)
    h = float(np.sqrt(hu * hv))
    dA = hu * hv
    A = inside.sum() * dA
    if A <= 0:
        return None
    uu, vv = U.reshape(-1)[inside], V.reshape(-1)[inside]
    cu, cv = uu.mean(), vv.mean()
    uu, vv = uu - cu, vv - cv
    Iuu, Ivv, Iuv = (uu * uu).sum() * dA, (vv * vv).sum() * dA, (uu * vv).sum() * dA
    c = np.asarray(centre, float) + cu * u + cv * v
    F = np.asarray(force, float)
    M = np.cross(np.asarray(load_pt, float) - c, F) + (np.zeros(3) if moment is None else np.asarray(moment, float))
    N = float(F @ a)
    # ∫σ v dA = M·u, ∫σ u dA = -M·v with σ = b u + c v (centroidal axes)
    mat = np.array([[Iuv, Ivv], [Iuu, Iuv]])
    rhs = np.array([M @ u, -(M @ v)])
    try:
        b_, c_ = np.linalg.solve(mat, rhs)
    except np.linalg.LinAlgError:
        b_, c_ = np.linalg.lstsq(mat, rhs, rcond=None)[0]
    sig = N / A + b_ * uu + c_ * vv
    depth = max(np.ptp(uu), np.ptp(vv)) + h
    return float(np.abs(sig).max()), float(A), float(depth)


def _cuts(contains, S, L, F, moment, half, n):
    """Largest nominal stress over the cuts between S (support) and L (load)."""
    S, L = np.asarray(S, float), np.asarray(L, float)
    a = L - S
    span = float(np.linalg.norm(a))
    if span <= 0:
        return None
    best = None
    for t in _CUT_FRACTIONS:
        r = section_stress(contains, S + t * a, a, F, L, moment, half, n)
        if r and (best is None or r[0] > best[0]):
            best = (*r, t)
    return None if best is None else {"peak": best[0], "area": best[1], "depth": best[2], "at": best[3],
                                      "lever": span}


def _load_point(study, ld):
    shp = ld.shape if ld.shape is not None else study.region_shape(ld.region)[0]
    lo, hi = shp.bounds()
    return 0.5 * (np.asarray(lo, float) + np.asarray(hi, float))


def _support_point(study, sp):
    shp = sp.shape if sp.shape is not None else study.region_shape(sp.region)[0]
    lo, hi = shp.bounds()
    return 0.5 * (np.asarray(lo, float) + np.asarray(hi, float))


def _plain_forces(case):
    """(force loads, reason it cannot be summed or None)."""
    if getattr(case, "impact", None) is not None:
        return None, "an impact case (its force comes from the energy)"
    loads = []
    for ld in case.loads:
        if ld.pressure:
            return None, "a pressure load"
        if ld.direction is not None:
            return None, "a load whose direction is uncertain"
        loads.append(ld)
    return loads, None


def statics(study, reactions):
    """Rows {case, applied, reacted, gap, ok} or {case, skipped}."""
    rows = []
    if getattr(study, "self_equilibrated", False) or not reactions:
        return rows
    for i, case in enumerate(study.load_cases):
        name = str(case.name)
        if name == "preload":
            continue
        loads, why = _plain_forces(case)
        if loads is None:
            rows.append({"case": name, "skipped": why})
            continue
        applied = sum((np.asarray(ld.force, float) for ld in loads), np.zeros(3))
        got = np.zeros(3)
        found = False
        for r in reactions:
            for c in r["cases"]:
                if c["name"] == name:
                    got += np.asarray(c["force"], float)
                    found = True
        if not found:
            continue
        # relative to the force actually carried: a load set that balances itself (a drop's floor patch against the
        # parts' inertia) nets to ~0 N, and a residual of a percent of the load is not 100000% of that net
        scale = sum(float(np.linalg.norm(ld.force)) for ld in loads)
        if scale <= 0:
            continue
        gap = float(np.linalg.norm(got - applied) / scale)
        rows.append({"case": name, "applied": [float(x) for x in applied], "reacted": [float(x) for x in got],
                     "gap": gap, "ok": gap <= CLOSURE_TOL})
    return rows


def _single_cantilever(study, case, reactions):
    """(load, load point, support point) when the case is a cantilever, else
    None: one plain force and one support that carries nearly all of it."""
    loads, why = _plain_forces(case)
    if not loads:
        return None
    forced = [ld for ld in loads if np.any(ld.force)]
    if len(forced) != 1:
        return None
    ld = forced[0]
    f = np.asarray(ld.force, float)
    held = []
    for r in reactions or []:
        for c in r["cases"]:
            if c["name"] == str(case.name):
                share = float(np.linalg.norm(c["force"])) / float(np.linalg.norm(f))
                if share >= 0.9:
                    held.append((r, share))
    if len(held) != 1:
        return None
    r = held[0][0]
    return ld, _load_point(study, ld), np.asarray(r["at"], float)


def simply_supported(span, loads):
    """Pin at 0 and roller at span (mm), with transverse point loads.

    Each (position in mm, force in N) is positive downward. Reactions
    are positive upward. At each support and load station return the
    shear immediately to its right (N) and sagging moment (N mm).
    Moment varies linearly between stations, so the largest magnitude
    occurs at a station. A negative reaction requires a hold-down.
    """
    from math import fsum, isfinite

    if not isfinite(span) or span <= 0:
        raise ValueError("span must be finite and positive")
    forces = {0.: [], span: []}
    for x, force in loads:
        if not 0 <= x <= span or not isfinite(force):
            raise ValueError("each point load must be finite and on the span")
        forces.setdefault(x, []).append(force)
    points = sorted((x, fsum(group)) for x, group in forces.items())
    # Take moments about each opposite support to avoid subtracting two
    # nearly equal forces when a load is close to one end.
    left = fsum(f * ((span - x) / span) for x, f in points)
    right = fsum(f * (x / span) for x, f in points)
    stations = []
    shear, moment, previous = left, 0., 0.
    for x, force in points:
        moment += shear * (x - previous)
        shear -= force
        if x == span:
            # Outside the beam there is no shear, and the roller takes no couple.
            shear = moment = 0.
        stations.append({"x": x, "shear": shear, "moment": moment})
        previous = x
    peak = max(stations, key=lambda row: abs(row["moment"]))
    return {"left": left, "right": right, "stations": stations,
            "peakMoment": peak["moment"], "peakAt": peak["x"]}


def beam(study, mesh, reactions, cases):
    """Rows for each cantilever case: nominal beam peak against the solve's."""
    rows = []
    if getattr(study, "self_equilibrated", False) or not reactions or mesh is None:
        return rows
    lo, hi = np.asarray(mesh.bounds[0], float), np.asarray(mesh.bounds[1], float)
    half = 0.5 * float(np.linalg.norm(hi - lo)) * 0.75 + 1.0
    for case in study.load_cases:
        if str(case.name) == "preload":
            continue
        got = _single_cantilever(study, case, reactions)
        res = next((c for c in cases if c["name"] == str(case.name)), None)
        if got is None or res is None:
            continue
        ld, L, S = got
        r = _cuts(MeshSection(mesh), S, L, ld.force, ld.moment if np.any(ld.moment) else None, half, 80)
        if r is None or r["lever"] < SLENDER * r["depth"]:
            continue
        fe = float(res["peakStress"])
        ratio = fe / r["peak"] if r["peak"] > 0 else float("inf")
        rows.append({"case": str(case.name), "nominalPeak": r["peak"], "solvePeak": fe, "ratio": float(ratio),
                     "concentration": float(ratio), "cutAt": r["at"], "lever": r["lever"],
                     "below": bool(ratio < 1.0 - ANCHOR_TOL), "high": bool(ratio > KT_FLAG)})
    return rows


def envelope(study):
    """Rows for each cantilever case before the solve: the whole design
    space as a solid bar against the material's allowable stress."""
    rows = []
    if getattr(study, "self_equilibrated", False) or not study.design_space or len(study.supports) != 1:
        return rows
    if not study.goal.safety_factor:
        return rows
    allow = float(study.material.strength) / float(study.goal.safety_factor)
    lo, hi = study.bounds()
    half = 0.5 * float(np.linalg.norm(np.asarray(hi) - np.asarray(lo))) + 1.0
    S = _support_point(study, study.supports[0])
    shapes = study.design_space

    def contains(p):
        m = np.zeros(len(p), bool)
        for s in shapes:
            m |= np.asarray(s.contains(p), bool)
        return m

    for case in study.load_cases:
        if str(case.name) == "preload" or str(case.name).startswith("preload"):
            continue
        loads, why = _plain_forces(case)
        forced = [ld for ld in (loads or []) if np.any(ld.force)]
        if len(forced) != 1:
            continue
        ld = forced[0]
        L = _load_point(study, ld)
        r = _cuts(contains, S, L, ld.force, ld.moment if np.any(ld.moment) else None, half, 96)
        if r is None or r["lever"] < SLENDER * r["depth"]:
            continue
        rows.append({"case": str(case.name), "solidPeak": r["peak"], "allowable": allow,
                     "over": bool(r["peak"] > allow * (1.0 + ANCHOR_TOL)), "lever": r["lever"]})
    return rows


def handcalc_rows(study, mesh, reactions, cases):
    """(report["handCalc"], warnings) after the solve."""
    out, warns = {}, []
    st = statics(study, reactions)
    if st:
        out["statics"] = st
        for r in st:
            if r.get("ok") is False:
                warns.append(f"load case {r['case']!r}: the supports react {np.linalg.norm(r['reacted']):.4g} N against "
                             f"{np.linalg.norm(r['applied']):.4g} N applied ({r['gap']:.0%} apart, over "
                             f"{CLOSURE_TOL:.0%}): a load off the part, a support that is not holding, or a load the "
                             "summary missed; check where each region sits before trusting the safety factor")
    try:
        bm = beam(study, mesh, reactions, cases)
    except (ValueError, TypeError, IndexError, RuntimeError, MemoryError):
        bm = []
    if bm:
        out["beam"] = bm
        for r in bm:
            if r["below"]:
                warns.append(f"load case {r['case']!r}: the solve's peak {r['solvePeak']:.3g} MPa is under the beam "
                             f"estimate's {r['nominalPeak']:.3g} MPa (M c / I at the cut {r['cutAt']:.0%} of the way "
                             f"along a {r['lever']:.0f} mm lever) by {1 - r['ratio']:.0%}; stress concentration only "
                             "raises a peak, so the load, the support or the section is not what was meant")
            elif r["high"]:
                warns.append(f"load case {r['case']!r}: the solve's peak is {r['ratio']:.1f}x the beam estimate "
                             f"({r['nominalPeak']:.3g} MPa); a hole or fillet rarely concentrates over {KT_FLAG:g}x: "
                             "look for a re-entrant corner or a thin neck")
    return out, warns
