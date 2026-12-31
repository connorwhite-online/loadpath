"""
Snap fits and living hinges sized by strain: parts whose load is a deflection.

A bracket is given a force and answers with a stress. A snap is given a
deflection (its undercut, whatever that costs) and answers with a strain and
a force, so making it thicker makes it weaker. Four kinds, one entry point
(`design`), each with the undercut or fold as its input:

- **cantilever**: a beam with a barb, its thickness tapered towards the tip.
- **annular**: a bead snapping into a groove round a tube, on either part.
- **torsion**: a rocker arm on one or two bars that twist.
- **living-hinge**: a thin web folded through an angle.

Closed forms, and what each was checked against (tests/test_snapfit.py):

*Cantilever.* `cantilever` is the resin makers' form (Bayer, "Snap-Fit Joints
for Plastics", table 1): y = C e L^2 / h, C = 0.67 for a constant section and
1.09 for one that halves, here for any taper by its integral. `ride` is the
same beam solved as an elastica with shear, with the push along the beam
acting at the barb. That push is the part the handbook leaves out: it acts
off the beam's axis (above it by half the beam and the barb), so it straightens
a hook going in and bends one coming out further, and the barb's faces turn
with the tip, steepening the lead and flattening the return. On a hook six
thicknesses long the handbook's pull is more than twice the solver's. Its
W = P (mu + tan a) / (1 - mu tan a) is returned beside it as `handbook`.

*Annular.* A shell on its own hoop stiffness, loaded by a line of force at a
distance from its open end (Hetenyi; Roark's long cylinder with an end load),
with the shell's shear and the thick ring's stiffness (Lame) kept. The
handbook's factor for the same joint (0.62 ...) reads about 30% low at the
open end against both the shell formula and the solver; `handbook` carries it.
Away from the end the shell's bending along the axis passes the hoop strain
y / d that the handbook judges by, so `strain` is the larger of the two.

*Torsion.* Saint-Venant's bar, round or rectangular, and the arm's own bending.

*Living hinge.* Pure bending of the web to an arc: e = angle t / (2 L). Its
moment stiffens from E to E / (1 - nu^2) as the web gets wide (Ashwell 1950).

The `solve_*` functions put the same joint through nonlinear.solve_nonlinear
with the deflection prescribed, and `solve_hook` does it for a hook cut out
of a real part's mesh, root and all: that is the route for a snap whose
shape no formula covers.

Allowable strain (`allowable_strain`) comes from the material card through
shells.snap_allowable (a measured snap ladder when the card has one) and, for
a joint worked many times, the card's fatigue curve over its modulus.

Not covered: yielding (a moulded polypropylene hinge is drawn past yield on
its first fold and lives; this sizes webs that stay elastic, so it asks for a
longer one), stress raisers at a sharp root, creep of a snap left bent.

Units: mm, N, MPa; angles in degrees.
"""
from __future__ import annotations

import math

import numpy as np

from .joints import FRICTION, FRICTION_MIN, HAND_PUSH, SAFETY, _along, _material, _min_feature, _row, _strengths, \
    _unit, _utilization

__all__ = ["KINDS", "allowable_strain", "annular", "cantilever", "design", "hinge_web", "ride", "solve_annular",
           "solve_cantilever", "solve_hinge", "solve_hook", "solve_push", "solve_torsion", "torsion"]

KINDS = ("cantilever", "annular", "torsion", "living-hinge")
_SHEAR = 5.0 / 6.0                       # shear area of a rectangle (and of a shell wall) over its area


def _mating(P: float, deg: float, mu: float):
    """The axial force that slides a face at `deg` to the axis past a
    transverse force P; None when friction locks it."""
    if deg >= 89.0:
        return None
    ta = math.tan(math.radians(deg))
    den = 1.0 - mu * ta
    return None if den <= 1e-6 else P * (mu + ta) / den


def allowable_strain(material, process: str | None = None, across_layers: bool = False, cycles: float = 1) -> dict:
    """The strain a flexing joint may reach: shells.snap_allowable's (once,
    or opened and closed again), and no more than the card's fatigue
    strength over its modulus at `cycles` when it is worked repeatedly."""
    from .durability import durability_data, fatigue_strength
    from .shells import snap_allowable

    a = dict(snap_allowable(material, process, across_layers=across_layers, repeated=cycles > 1))
    if cycles > 1:
        mat = _material(material)
        st = _strengths(mat, process)
        s = st["across"] if across_layers else st["inPlane"]
        d = durability_data(mat.name)
        ef = fatigue_strength(d, s, cycles) / float(mat.E)
        if ef < a["strain"]:
            a["strain"] = ef
            a["basis"] = f"fatigue strength at {cycles:g} cycles over E ({d.source})"
    return a


# ---------------------------------------------------------------------------
# cantilever


def _taper(K: float, n: int = 2000) -> tuple[float, float]:
    """For a beam whose thickness runs linearly to K times the root's: y h /
    (strain at the root L^2), and the largest strain over the root's."""
    u = (np.arange(n) + 0.5) / n                       # 1 at the root, 0 at the tip
    h = K + (1.0 - K) * u
    return float(2.0 * np.mean(u ** 2 / h ** 3)), float(max(1.0, (u / h ** 2).max()))


def cantilever(L: float, t: float, b: float, y: float, E: float, taper: float = 1.0, lead: float = 30.0,
               ret: float = 90.0, mu: float = FRICTION) -> dict:
    """The handbook's cantilever snap: small deflection, rigid root, forces
    from the faces' angles alone. t: thickness at the root; taper: the
    tip's thickness over it."""
    C, peak = _taper(taper)
    root = y * t / (C * L ** 2)
    P = b * t ** 2 / 6.0 * E * root / L
    return {"strain": root * peak, "deflectionForce": P, "push": _mating(P, lead, mu), "pull": _mating(P, ret, mu)}


def _root_turn(t: float, E: float) -> float:
    """Rotation of a beam's root per unit moment per unit width where it
    grows out of a deep solid (O'Donnell 1960, plane stress)."""
    return 16.67 / (math.pi * E * t ** 2)


def _bend(L, t, b, y, E, nu, taper, e, axial, root, n=200):
    """The elastica of a tapered beam whose barb (contact point `e` above
    its axis at the tip) is pushed down by y with a force P across and
    axial(turn) P along (positive: towards the root). Returns P, the axial
    share, the tip's turn and the bending strain along the beam, or None
    where friction locks."""
    ds = L / n
    s = (np.arange(n) + 0.5) * ds
    h = t * (1.0 - (1.0 - taper) * s / L)
    EI = E * b * h ** 3 / 12.0
    GA = _SHEAR * E / (2.0 * (1.0 + nu)) * b * h
    c = _root_turn(t, E) / b if root == "solid" else 0.0
    x, z, turn = s.copy(), np.zeros(n), 0.0            # z down
    xt, zt, P = L, 0.0, 0.0
    for _ in range(200):
        g = axial(turn)
        if g is None:
            return None
        xc, zc = xt + e * math.sin(turn), zt - e * math.cos(turn)
        m = (xc - x) + g * (zc - z)                    # moment per unit P, bending down
        m0 = xc + g * zc
        # the unit-load shape scaled to the travel, then redrawn at full size
        k = m / EI
        th1 = c * m0 + np.cumsum(k) * ds - 0.5 * k * ds
        sh1 = 1.0 / GA
        for _i in range(60):
            th = P * th1
            tip = P * (c * m0 + k.sum() * ds)
            drop = float((np.sin(th) + P * sh1).sum() * ds + e * (1.0 - math.cos(tip)))
            unit = float((th1 * np.cos(th) + sh1).sum() * ds + e * math.sin(tip) * (c * m0 + k.sum() * ds))
            if unit <= 0:
                return None
            dP = (y - drop) / unit
            P += dP
            if abs(dP) <= 1e-10 * max(abs(P), 1e-30):
                break
        th = P * th1
        new = P * (c * m0 + k.sum() * ds)
        slope = np.sin(th) + P * sh1
        z = np.cumsum(slope) * ds - 0.5 * slope * ds
        x = np.cumsum(np.cos(th)) * ds - 0.5 * np.cos(th) * ds
        zt, xt = float(slope.sum() * ds), float(np.cos(th).sum() * ds)
        if abs(new - turn) < 1e-10:
            break
        turn = 0.5 * (turn + new) if _ > 20 else new
    else:
        return None
    if P <= 0:
        return None
    strain = P * np.abs(m) * h / (2.0 * EI)
    r = P * abs(m0) * t / (2.0 * E * b * t ** 3 / 12.0)
    return {"P": P, "axial": g * P, "turn": turn, "s": s, "bending": strain,
            "strain": max(r, float(strain.max())) + abs(g) * P / (E * b * t * min(1.0, taper))}


def ride(L: float, t: float, b: float, y: float, E: float, nu: float = 0.35, taper: float = 1.0, lead: float = 30.0,
         ret: float = 90.0, mu: float = FRICTION, barb: float | None = None, root: str = "solid",
         slope: str = "barb") -> dict:
    """A cantilever hook ridden over its catch by the undercut y: the largest
    strain, the push that closes it and the pull that opens it (None: the
    return locks and holds until something breaks).

    L: root to the barb's peak. barb: the peak's height over the beam
    (default y; more where the closed joint has a gap). root: "solid", the
    beam grows from a deep piece of its own material that gives a little
    (O'Donnell), or "rigid". slope: "barb" when the sloped faces are the
    hook's and turn with its tip, "catch" when they are the mating part's."""
    e = 0.5 * t * taper + (y if barb is None else float(barb))
    turns = 1.0 if slope == "barb" else 0.0

    def going(deg, sign):
        def g(turn):
            a = deg + sign * turns * math.degrees(turn)
            w = _mating(1.0, a, mu)
            return None if w is None else sign * w
        return g

    dwell = _bend(L, t, b, y, E, nu, taper, e, lambda _t: mu, root)
    if dwell is None:
        raise ValueError(f"the hook cannot be bent {y:g} mm over its catch: L {L:g}, t {t:g}")
    into = _bend(L, t, b, y, E, nu, taper, e, going(lead, 1.0), root)
    out = None if ret >= 89.0 else _bend(L, t, b, y, E, nu, taper, e, going(ret, -1.0), root)
    seen = [r for r in (dwell, into, out) if r]
    return {"strain": max(r["strain"] for r in seen), "deflectionForce": dwell["P"],
            "push": into["axial"] if into else None, "pull": -out["axial"] if out else None,
            "turn": math.degrees(dwell["turn"]), "jams": into is None,
            "handbook": cantilever(L, t, b, y, E, taper, lead, ret, mu)}


# ---------------------------------------------------------------------------
# annular


def _tube(r: float, t: float, E: float, nu: float, end: float, elastic: str) -> dict:
    """A long tube with a line of radial force round the joint radius r,
    `end` from its open end: radial give per unit force per unit length of
    circumference, and the axial bending strain and hoop strain there per
    unit radial movement. elastic: "outer" (the tube is outside the joint)
    or "inner" (a hollow shaft)."""
    if t <= 0 or (elastic == "inner" and t >= r):
        raise ValueError(f"annular: a wall of {t:g} mm on a joint radius of {r:g} mm")
    q = (r + t) / r if elastic == "outer" else r / (r - t)
    lame = (q * q + 1.0) / (q * q - 1.0) + (nu if elastic == "outer" else -nu)
    k = E / (r * lame)                                 # pressure at the joint per radial movement
    D = E * t ** 3 / (12.0 * (1.0 - nu ** 2))
    S = _SHEAR * E / (2.0 * (1.0 + nu)) * t
    m = np.sqrt(np.roots([1.0, -k / S, k / D]).astype(complex))
    m = np.where(m.real < 0, -m, m)
    # w = sum A exp(m x) over +-m up to the load, decaying beyond it;
    # Q' = k w, M' = Q, turn = w' - Q / S
    lm = np.concatenate([m, -m])                       # left of the load, x from it (x <= 0)
    rm = -m
    A = np.zeros((6, 6), complex)
    rhs = np.zeros(6, complex)

    def rows(p):
        return np.ones_like(p), p - k / (S * p), k / p ** 2, k / p       # w, turn, M, Q

    # modes that grow towards the end (-m) are written from the end: their
    # amplitude there is 1 and at the load exp(-m end)
    A[0, :2], A[1, :2] = rows(lm)[2][:2] * np.exp(-lm[:2] * end), rows(lm)[3][:2] * np.exp(-lm[:2] * end)
    A[0, 2:4], A[1, 2:4] = rows(lm)[2][2:], rows(lm)[3][2:]
    left = [np.concatenate([f[:2], f[2:] * np.exp(lm[2:] * end)]) for f in rows(lm)]
    right = rows(rm)
    for i in range(3):
        A[2 + i, :4], A[2 + i, 4:] = left[i], -right[i]
    A[5, :4], A[5, 4:] = left[3], -right[3]
    rhs[5] = 1.0
    c = np.linalg.solve(A, rhs)
    w = float((left[0] @ c[:4]).real)
    M = float((left[2] @ c[:4]).real)
    return {"give": w, "bend": abs(6.0 * M / (t ** 2) * (1.0 - nu ** 2) / E / w)}


def annular(d: float, t: float, y: float, E: float, nu: float = 0.35, end: float = 0.0, lead: float = 30.0,
            ret: float = 45.0, mu: float = FRICTION, elastic: str = "outer", t2: float | None = None,
            E2: float | None = None) -> dict:
    """A bead riding out of a groove all round a tube: joint diameter d,
    wall t, undercut y on the diameter. elastic: which part gives, "outer"
    (the tube round a stiff shaft), "inner" (a hollow shaft in a stiff bore)
    or "both" (t the outer wall, t2 the inner's, E2 its modulus).

    end: from the tube's open end to the far edge of the bead's land: the
    tube flares towards its mouth and lifts off the rest of the land, so the
    far edge carries the load."""
    r = 0.5 * d
    sides = {"outer": [("outer", t, E)], "inner": [("inner", t, E)],
             "both": [("outer", t, E), ("inner", t2 or t, E2 or E)]}[elastic]
    tubes = [(_tube(r, w, e, nu, end, k), k) for k, w, e in sides]
    line = 0.5 * y / sum(q["give"] for q, _k in tubes)            # N per mm of circumference
    P = 2.0 * math.pi * r * line
    parts = {k: {"undercut": 2.0 * line * q["give"],
                 "strain": line * q["give"] * max(1.0 / r, q["bend"])} for q, k in tubes}
    k, w, e = sides[0]
    q = (d + 2 * w) / d if k == "outer" else d / (d - 2 * w)
    X = 0.62 * math.sqrt((q - 1) / (q + 1)) / ((q * q + 1) / (q * q - 1) + (nu if k == "outer" else -nu))
    Ph = parts[k]["undercut"] * d * e * X
    return {"strain": max(p["strain"] for p in parts.values()), "deflectionForce": P, "push": _mating(P, lead, mu),
            "pull": _mating(P, ret, mu), "parts": parts,
            "handbook": {"strain": y / d if elastic != "both" else parts[k]["undercut"] / d, "deflectionForce": Ph,
                         "push": _mating(Ph, lead, mu), "pull": _mating(Ph, ret, mu)}}


# ---------------------------------------------------------------------------
# torsion


def _bar(section) -> tuple[float, float]:
    """(J, W): Saint-Venant's torsion constant and the torque per unit of
    largest shear stress, of a round bar (radius) or a rectangle (a, b)."""
    if np.isscalar(section):
        r = float(section)
        return math.pi * r ** 4 / 2.0, math.pi * r ** 3 / 2.0
    a, b = sorted(map(float, section), reverse=True)
    n = np.arange(1, 60, 2)
    x = np.minimum(n * math.pi * a / (2.0 * b), 300.0)
    J = a * b ** 3 * (1.0 / 3.0 - 64.0 * b / (math.pi ** 5 * a) * float((np.tanh(x) / n ** 5).sum()))
    peak = b * (1.0 - 8.0 / math.pi ** 2 * float((1.0 / (n ** 2 * np.cosh(x))).sum()))     # tau / (G twist rate)
    return J, J / peak


def torsion(arm: float, bar: float, section, y: float, E: float, nu: float = 0.35, bars: int = 2, lead: float = 30.0,
            ret: float = 90.0, mu: float = FRICTION, arm_section: tuple | None = None) -> dict:
    """A rocker: an arm of length `arm` turning on `bars` bars of length
    `bar`, its hook moved by y. section: a round bar's radius or a
    rectangle's sides. arm_section: the arm's (thickness, width), when its
    own bending is to be counted (default rigid).

    `strain` is the shear strain's equal in tension, gamma / (1 + nu) (the
    handbook's conversion), so one allowance serves every kind."""
    if y >= arm:
        raise ValueError(f"torsion: a hook {arm:g} mm from its pivot cannot move {y:g} mm")
    J, W = _bar(section)
    G = E / (2.0 * (1.0 + nu))
    flex = 0.0 if arm_section is None else 4.0 * arm ** 3 / (E * arm_section[1] * arm_section[0] ** 3)
    phi = y / arm
    for _ in range(100):
        P = bars * G * J * phi / bar / (arm * math.cos(phi))
        new = math.asin(max(0.0, min(1.0, (y - P * flex) / arm)))
        if abs(new - phi) < 1e-13:
            break
        phi = 0.5 * (phi + new)
    T = G * J * phi / bar
    gamma = T / W / G
    bend = 0.0 if arm_section is None else 6.0 * P * arm / (E * arm_section[1] * arm_section[0] ** 2)
    return {"strain": max(gamma / (1.0 + nu), bend), "shearStrain": gamma, "armStrain": bend,
            "angle": math.degrees(phi), "deflectionForce": P, "torquePerBar": T, "push": _mating(P, lead, mu),
            "pull": _mating(P, ret, mu)}


# ---------------------------------------------------------------------------
# living hinge


def _plate(w: float, t: float, curvature: float, nu: float) -> float:
    """How much a bent strip stiffens because its width cannot curl
    (Ashwell 1950): 1 for a narrow one, 1 / (1 - nu^2) for a wide one."""
    x = w * (3.0 * (1.0 - nu ** 2) * curvature ** 2 / t ** 2) ** 0.25
    if x < 1e-3:
        return 1.0
    f = 2.0 / x * (1.0 if x > 50 else (math.cosh(x) - math.cos(x)) / (math.sinh(x) + math.sin(x)))
    return (1.0 - nu ** 2 * f) / (1.0 - nu ** 2)


def hinge_web(L: float, t: float, w: float, angle: float, E: float, nu: float = 0.35) -> dict:
    """A web L long, t thick and w wide folded through `angle` degrees: its
    outer strain, the moment that holds it folded and the arc's radius."""
    th = math.radians(angle)
    k = th / L
    M = E * w * t ** 3 / 12.0 * k * _plate(w, t, k, nu)
    return {"strain": 0.5 * t * k, "moment": M, "radius": 1.0 / k if k else math.inf}


# ---------------------------------------------------------------------------
# the same joints through the large-deflection solver


def _grid(nx, ny, nz):
    return np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1).reshape(-1, 3)


def _solve(mesh, nu, mod, fixed, moved: dict, force=None, steps: int = 4):
    """solve_nonlinear with nodes moved: {axis: (nodes, mm)}."""
    from .nonlinear import solve_nonlinear

    dofs = np.concatenate([3 * np.asarray(n) + a for a, (n, _v) in moved.items()])
    vals = np.concatenate([np.broadcast_to(np.asarray(v, float), len(n)) for _a, (n, v) in moved.items()])
    fixed = fixed.copy().reshape(-1)
    fixed[dofs] = False
    r = solve_nonlinear(mesh, nu, mod, fixed, force, prescribed=(dofs, vals), steps=steps, max_step=0.5,
                        stability=False)
    if not r.converged:
        raise RuntimeError(f"the large-deflection solve stopped at {100 * r.load_factor:.0f}% of the travel: {r.message}")
    return r


def _nodal_force(mesh, nu, mod, r):
    from .fem import Stiffness
    from .nonlinear import _assemble

    mod = np.broadcast_to(np.asarray(mod, float), (mesh.n_elem,)).copy()
    st = Stiffness(mesh, nu, np.zeros(mesh.n_dof, bool))
    return _assemble(st, r.u, mod, nu, "neo-hookean", False, r.alpha)[0].reshape(-1, 3)


def solve_cantilever(L: float, t: float, b: float, y: float, E: float, nu: float = 0.35, width_taper: float = 1.0,
                     cells: int = 4) -> dict:
    """The hook's beam on hex cells, root held, tip face moved across by y.
    `strain`: the outer fibre's, read by a straight line through the cells'
    centres one thickness from the root and carried to the root by the
    moment arm (the clamped face itself is singular). width_taper: a beam
    whose width shrinks to that share at the tip, as cells whose modulus
    does (the same EI)."""
    from .fem import HexMesh

    h = t / cells
    n = (round(L / h), max(1, round(b / h)), cells)
    ijk = _grid(*n)
    m = HexMesh(ijk, h, np.zeros(3))
    share = 1.0 - (1.0 - width_taper) * (ijk[:, 0] + 0.5) * h / L
    X = m.node_xyz
    # the root keeps its plane but may widen, as a beam's section does
    fixed = np.zeros((m.n_nodes, 3), bool)
    fixed[X[:, 0] < 0.5 * h, 0] = fixed[(X[:, 0] < 0.5 * h) & (np.abs(X[:, 2] - cells // 2 * h) < 0.1 * h), 2] = True
    fixed[np.abs(X[:, 1] - n[1] // 2 * h) < 0.1 * h, 1] = True
    # the middle of the tip face only: moving the whole face would stop it turning
    tip = np.flatnonzero((X[:, 0] > n[0] * h - 0.5 * h) & (np.abs(X[:, 2] - cells // 2 * h) < 0.1 * h))
    r = _solve(m, nu, E * share, fixed.ravel(), {2: (tip, -y)})
    x = (ijk[:, 0] + 0.5) * h
    row = (ijk[:, 2] == cells - 1) & (np.abs(x - t) < h)
    s = float(np.mean(r.strain[row])) * cells / (cells - 1)
    at = float(np.mean(x[row]))
    sh = 1.0 - (1.0 - width_taper) * at / L
    return {"strain": s * L / (L - at) * sh, "deflectionForce": abs(r.history[-1]["reaction"][2]),
            "cells": int(m.n_elem)}


def solve_push(L: float, t: float, b: float, y: float, E: float, nu: float = 0.35, deg: float = 30.0,
               mu: float = FRICTION, cells: int = 4, pull: bool = False) -> dict:
    """A plain beam (no barb) whose tip corner rides up a rigid slope at
    `deg` to its axis with Coulomb friction, until it is y down: the force
    along the beam, to set against ride(barb=0, slope="catch")."""
    from .contact import RigidObstacle
    from .fem import HexMesh
    from .nonlinear import solve_nonlinear

    h = t / cells
    n = (round(L / h), max(1, round(b / h)), cells)
    m = HexMesh(_grid(*n), h, np.zeros(3))
    X = m.node_xyz
    fixed = np.zeros((m.n_nodes, 3), bool)
    fixed[X[:, 0] < 0.5 * h, 0] = fixed[(X[:, 0] < 0.5 * h) & (np.abs(X[:, 2] - cells // 2 * h) < 0.1 * h), 2] = True
    fixed[np.abs(X[:, 1] - n[1] // 2 * h) < 0.1 * h, 1] = True
    corner = np.flatnonzero((X[:, 0] > n[0] * h - 0.5 * h) & (X[:, 2] > t - 0.5 * h))
    a = math.radians(deg)
    sg = 1.0 if pull else -1.0
    travel = 1.15 * y / math.tan(a)
    wall = RigidObstacle("plane", point=(n[0] * h, 0, t), normal=(sg * math.sin(a), 0, -math.cos(a)),
                         move=(sg * travel, 0, 0), friction=mu, nodes=corner)
    drop = np.zeros(m.n_dof)
    drop[3 * corner + 2] = -1.0 / len(corner)
    seen = []
    solve_nonlinear(m, nu, E, fixed.ravel(), contact=[wall], steps=10, max_step=0.1, stability=False, probes={"drop": drop},
                    on_step=lambda rec, _u: seen.append((rec["drop"], abs(rec["contact0"]["force"][0]))))
    d, f = np.array(seen).T
    if d[-1] < y:
        raise RuntimeError(f"the tip only reached {d[-1]:.3f} of {y:g} mm")
    return {"force": float(np.interp(y, d, f)), "cells": int(m.n_elem)}


def solve_annular(d: float, t: float, y: float, E: float, nu: float = 0.35, end: float = 1.0, cells: int = 3,
                  length: float | None = None) -> dict:
    """A quarter of the outer tube on hex cells (cut cells carry their
    share of the modulus), its bore pushed out by y / 2 along a line `end`
    from the mouth: the total radial force."""
    from .fem import HexMesh

    r, h = 0.5 * d, t / cells
    L = length or 3.0 * math.sqrt((r + 0.5 * t) * t) + end
    n, nz = math.ceil((r + t) / h), round(L / h)
    s = ((np.arange(n)[:, None] + (np.arange(5) + 0.5) / 5).ravel()) * h
    R = np.hypot(*np.meshgrid(s, s, indexing="ij"))
    f = ((R > r) & (R < r + t)).reshape(n, 5, n, 5).mean((1, 3))
    ij = np.argwhere(f > 0.05)
    ijk = np.concatenate([np.c_[ij, np.full(len(ij), k)] for k in range(nz)])
    m = HexMesh(ijk, h, np.zeros(3))
    X = m.node_xyz
    fixed = np.zeros((m.n_nodes, 3), bool)
    fixed[X[:, 0] < 1e-9, 0] = fixed[X[:, 1] < 1e-9, 1] = True
    fixed[X[:, 2] > nz * h - 1e-9, 2] = True
    rad = np.hypot(X[:, 0], X[:, 1])
    p = np.flatnonzero((np.abs(rad - r) < 0.5 * h) & (np.abs(X[:, 2] - round(end / h) * h) < 0.1 * h))
    r_ = _solve(m, nu, E * np.tile(f[f > 0.05], nz), fixed.ravel(),
                {a: (p[X[p, a] > 1e-9], 0.5 * y * X[p[X[p, a] > 1e-9], a] / rad[p[X[p, a] > 1e-9]]) for a in (0, 1)})
    F = r_.history[-1]["reaction"]
    return {"deflectionForce": math.pi * (F[0] + F[1]), "cells": int(m.n_elem)}


def solve_torsion(arm: float, bar: float, section: tuple, y: float, E: float, nu: float = 0.35, cells: int = 4) -> dict:
    """One rectangular bar held at one end, a stiff arm across the other,
    the arm's end moved by y: the force there."""
    from .fem import HexMesh

    a, b = map(float, section)                         # along the arm, across it
    h = min(a, b) / cells
    na, nb, nl, narm = round(a / h), round(b / h), round(bar / h), round(arm / h)
    body = _grid(nl, na, nb)
    lever = _grid(cells, na // 2 + narm, nb) + (nl, 0, 0)
    ijk = np.concatenate([body, lever])
    mod = np.r_[np.full(len(body), E), np.full(len(lever), 300.0 * E)]
    m = HexMesh(ijk, h, np.zeros(3))
    X = m.node_xyz
    fixed = np.repeat(X[:, 0] < 0.5 * h, 3)
    # the bar's axis stays put at the arm: the second bar, or the housing, carries the arm's side load
    axis = np.flatnonzero((X[:, 0] > nl * h - 1e-6) & (np.abs(X[:, 1] - 0.5 * a) < 0.51 * h)
                          & (np.abs(X[:, 2] - 0.5 * b) < 0.51 * h))
    fixed[3 * axis + 1] = fixed[3 * axis + 2] = True
    tip = np.flatnonzero((X[:, 1] > X[:, 1].max() - 0.5 * h) & (np.abs(X[:, 2] - 0.5 * b) < 0.51 * h))
    r = _solve(m, nu, mod, fixed, {2: (tip, -y)})
    return {"deflectionForce": abs(r.history[-1]["reaction"][2]), "arm": float(X[tip[0], 1] - 0.5 * a),
            "cells": int(m.n_elem)}


def solve_hinge(L: float, t: float, w: float, angle: float, E: float, nu: float = 0.35, cells: int = 4) -> dict:
    """The web on hex cells, one end held and the other carried to where the
    arc puts it, turned by `angle`: the strain at mid-length and the moment."""
    from .fem import HexMesh

    h = t / cells
    n = (round(L / h), max(1, round(w / h)), cells)
    ijk = _grid(*n)
    m = HexMesh(ijk, h, np.zeros(3))
    X = m.node_xyz
    end = np.flatnonzero(X[:, 0] > n[0] * h - 0.5 * h)
    th = math.radians(angle)
    zc = X[end, 2] - 0.5 * t
    to_x = L * math.sin(th) / th - zc * math.sin(th)
    to_z = L * (1.0 - math.cos(th)) / th + zc * math.cos(th)
    # both ends keep their plane but may widen or narrow; one line stops the slide across
    root = np.flatnonzero(X[:, 0] < 0.5 * h)
    fixed = np.zeros((m.n_nodes, 3), bool)
    fixed[root, 0] = fixed[root, 2] = True
    fixed[np.abs(X[:, 1] - round(n[1] / 2) * h) < 0.1 * h, 1] = True
    r = _solve(m, nu, E, fixed.ravel(), {0: (end, to_x - X[end, 0]), 2: (end, to_z - zc)})
    F = _nodal_force(m, nu, E, r)[end]
    mid = (np.abs((ijk[:, 0] + 0.5) * h - 0.5 * L) < h) & (ijk[:, 2] == 0)
    M = float((F[:, 2] * (to_x - to_x.mean()) - F[:, 0] * (to_z - to_z.mean())).sum())
    return {"strain": float(np.mean(r.strain[mid])) * cells / (cells - 1), "moment": abs(M), "cells": int(m.n_elem)}


def solve_hook(mesh, root, along, across, L: float, width: float, y: float, E: float, nu: float = 0.35,
               lead: float = 30.0, ret: float = 90.0, mu: float = FRICTION, cells: int = 4, back: float = 2.0,
               side: float = 2.0, depth: float = 4.0, slope: str = "barb") -> dict:
    """A hook as it stands on a real part, with the piece of the part it
    grows from. mesh: the closed part (trimesh); root: a point inside the
    beam at its root; along: root to tip; across: the way the barb points;
    L, width: the hook's reach past the root and its width (a window that
    keeps neighbours out). cells: hex cells through the beam's thickness
    half way along. `back`, `side`, `depth`: mm of the part kept behind the
    root, beside the hook and to each side of it across; the part is held
    where that window cuts it.

    The barb's crest is moved y against `across`. The push and the pull are
    the forces along the beam that go with that on the faces' angles, turned
    as the crest turns, each solved with its own force on the crest (None:
    friction locks the face, or the push straightens the hook as fast as the
    slope bends it)."""
    import trimesh
    from scipy.ndimage import label

    from .cutcell import scan_voxelize
    from .fem import HexMesh
    from .nonlinear import _post

    ex, ez = _unit(along), _unit(across)
    ez = _unit(ez - (ez @ ex) * ex)
    R = np.stack([ex, np.cross(ez, ex), ez])
    loc = trimesh.Trimesh((np.asarray(mesh.vertices) - np.asarray(root, float)) @ R.T, mesh.faces, process=False)
    # the beam's faces half way along, so that cells end on them: a cell half
    # full out there would carry its stiffness too far from the middle
    at = np.array([0.5 * L, 1e-4 * width, 0.0])
    zs = np.sort(np.concatenate([loc.ray.intersects_location([at], [[0, 0, d]])[0][:, 2] * [1.0] for d in (1.0, -1.0)]))
    if not ((zs > 0).any() and (zs < 0).any()) or not loc.contains([at])[0]:
        raise ValueError("solve_hook: no material half way along the hook; check root, along and across")
    z0, z1 = zs[zs < 0].max(), zs[zs > 0].min()
    pitch = float(z1 - z0) / cells
    up = [math.ceil(v / pitch) for v in (back, 0.5 * width + side, depth)]
    lo = np.array([-up[0] * pitch, -up[1] * pitch, z0 - up[2] * pitch])
    dims = np.array([up[0] + math.ceil(L / pitch), 2 * up[1], cells + 2 * up[2]])
    sub = 4
    f = scan_voxelize(loc, pitch / sub, lo, dims * sub)
    f = f.reshape(dims[0], sub, dims[1], sub, dims[2], sub).mean((1, 3, 5))
    c = [lo[i] + (np.arange(dims[i]) + 0.5) * pitch for i in range(3)]
    # past the root, only the hook itself
    f[np.ix_(c[0] > 0, np.abs(c[1]) > 0.5 * (width + pitch), np.ones(dims[2], bool))] = 0.0
    lab, _n = label(f > 0.2)
    here = lab[tuple(((at + [0, 0, 0.5 * (z0 + z1)] - lo) / pitch).astype(int))]
    ijk = np.argwhere(lab == here)
    m = HexMesh(ijk, pitch, lo)
    fill = f[tuple(ijk.T)]
    X, eps = m.node_xyz, 0.1 * pitch
    hi = lo + dims * pitch
    cut = (X[:, 0] < lo[0] + eps) | ((X[:, 0] < -eps) & ((np.abs(X[:, 1]) > hi[1] - eps) | (X[:, 2] < lo[2] + eps)
                                                         | (X[:, 2] > hi[2] - eps)))
    if not cut.any():
        raise ValueError("solve_hook: the window does not cut the part behind the root; less back or side")
    fixed = np.repeat(cut, 3)
    past = X[:, 0] > 0.5 * L
    crest = past & (X[:, 2] > X[past, 2].max() - eps)
    xc = float(X[crest, 0].mean())
    # one line of nodes across the crest: two would stop it turning
    xc = float(X[crest, 0][np.argmin(np.abs(X[crest, 0] - xc))])
    crest = np.flatnonzero(crest & (np.abs(X[:, 0] - xc) < eps))
    under = np.flatnonzero((np.abs(X[:, 0] - xc) < eps) & (np.abs(X[:, 2] - z0) < eps))
    rise = float(X[crest, 2].mean() - z0)
    mod = E * fill
    x = lo[0] + (ijk[:, 0] + 0.5) * pitch
    beam = (x > 0) & (x < xc - 2 * pitch) & (fill > 0.5)
    strains = []

    def state(A):
        """The crest y down with a force A along the beam on it: the force
        across it and its turn (degrees)."""
        F = np.zeros(m.n_dof)
        F[3 * crest] = A / len(crest)
        r = _solve(m, nu, mod, fixed, {2: (crest, -y)}, F, steps=12)
        U = r.u.reshape(-1, 3)
        # cell centres to the outer fibre, bending being linear across the beam
        s = _post(m, r.u, mod, nu, "neo-hookean")[1][beam]
        strains.append(float(np.percentile(s, 99.5)) * cells / (cells - 1))
        lean = U[crest, 0].mean() - U[under, 0].mean()
        return -float(r.history[-1]["reaction"][2]), math.degrees(math.asin(max(-1.0, min(1.0, lean / rise))))

    P0, turn0 = state(0.0)

    def ridden(deg, sg):
        """The force F along the beam that equals the faces' share of the
        force across that it leaves, by the secant."""
        def share(P, turn):
            return None if P <= 0 else _mating(P, deg + (sg * turn if slope == "barb" else 0.0), mu)

        w = share(P0, turn0)
        if w is None:
            return None
        # first guess: an end load P and an end moment F e on a cantilever
        k = 1.5 * (rise - 0.5 * (z1 - z0)) / xc * w / P0
        F0, h0, F = 0.0, -w, w / max(1.0 - sg * k, 0.3)
        for _ in range(8):
            if F > 20.0 * P0:
                return None
            w = share(*state(-sg * F))
            if w is None:
                return None
            h = F - w
            if abs(h) < 0.01 * F:
                return float(F - 0.5 * h)
            k = (h - h0) / (F - F0)
            if k <= 0.02:                       # the push straightens the hook as fast as the slope bends it
                return None
            F0, h0, F = F, h, F - h / k
        return None

    push, pull = ridden(lead, 1.0), ridden(ret, -1.0)
    return {"strain": max(strains), "deflectionForce": P0, "push": push, "pull": pull, "turn": turn0,
            "cells": int(m.n_elem), "pitch": pitch}


# ---------------------------------------------------------------------------
# sizing


def _short(r: dict) -> dict:
    return {k: r.get(k) for k in ("strain", "deflectionForce", "push", "pull")}


def _sizes(least: float, given, most: float | None) -> list:
    if given:
        return [float(given)]
    out = [round(least * f, 2) for f in (1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 4.0)]
    return [x for x in out if most is None or x <= most + 1e-9] or [float(most)]


def _shortest(f, allow, lo, hi):
    """The shortest length in [lo, hi] whose strain f(L) is within allow
    (strain falls as it grows), or None."""
    def ok(L):
        try:
            return f(L) <= allow
        except ValueError:
            return False

    if not ok(hi):
        return None
    if ok(lo):
        return lo
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
        if hi - lo < 0.005:
            break
    return hi


def _limits(rows, strain, allow, push, push_max, pull, hold):
    rows.append({"id": "strain", "what": "the largest strain as it is worked", "stress": round(strain, 5),
                 "allowable": round(allow["strain"], 5), "unit": "strain", "sf": round(allow["strain"] / strain, 2),
                 "target": 1.0, "pass": strain <= allow["strain"] * 1.001, "basis": allow["basis"]})
    if push is None:
        rows.append({"id": "push", "what": "the push to close it: friction locks the lead face", "stress": None,
                     "allowable": push_max, "unit": "N", "sf": 0.0, "target": 1.0, "pass": False, "basis": ""})
    else:
        rows.append({"id": "push", "what": "the push to close it", "stress": round(push, 2), "allowable": push_max,
                     "unit": "N", "sf": round(push_max / push, 2), "target": 1.0, "pass": push <= push_max,
                     "basis": f"friction {FRICTION}"})
    if pull is not None and hold:
        rows.append({"id": "hold", "what": "the pull that opens it", "stress": round(pull, 2), "allowable": hold,
                     "unit": "N", "sf": round(pull / hold, 2), "target": 1.0, "pass": pull >= hold * 0.999,
                     "basis": f"friction {FRICTION_MIN} (the least)"})
    return rows


def _pick(best, key, make):
    return (key, make) if best is None or key < best[0] else best


def design(kind: str, material="petg", process: str | None = "fdm", build=None, **k) -> dict:
    """Size a snap fit or a living hinge from what it must do.

    kind: "cantilever" (undercut, hold; optional gap between the closed
    beam and the wall it passes, t, b, L, taper, maxL, maxT,
    maxB, lead, ret, root, lengthDir, deflectDir), "annular" (d, undercut,
    hold; t, end, elastic, axis), "torsion" (arm, undercut, hold; section,
    bar, bars, axis) or "living-hinge" (angle, width; t, L, maxL, pull,
    lengthDir). All: cycles (1: closed once), push (the most to close it,
    default a thumb's), safety.

    Dimensions given are kept and checked; the rest are searched for the
    least material that passes, or, when none does, the one that comes
    closest, with the failed rows saying why. Returns the sizes, `checks`
    (joints.py's rows), `pass` and `forces`."""
    if kind not in KINDS:
        raise ValueError(f"snapfit kind is one of {', '.join(KINDS)}, got {kind!r}")
    known = {"cantilever": "undercut gap hold t b L taper maxL maxT maxB lead ret root lengthDir deflectDir",
             "annular": "d undercut hold t end elastic axis lead ret maxT",
             "torsion": "arm undercut hold section bar bars axis lead ret maxL",
             "living-hinge": "angle width t L maxL pull lengthDir"}[kind].split() + ["cycles", "push", "safety"]
    odd = sorted(set(k) - set(known))
    if odd:
        raise ValueError(f"{kind}: unknown {', '.join(odd)}; it takes {', '.join(known)}")
    need = {"cantilever": ["undercut"], "annular": ["d", "undercut"], "torsion": ["arm", "undercut"],
            "living-hinge": ["angle", "width"]}[kind]
    for n in need:
        if not float(k.get(n) or 0) > 0:
            raise ValueError(f"{kind}: needs {n} (more than 0)")
    mat = _material(material)
    st = _strengths(mat, process)
    ctx = {"mat": mat, "st": st, "process": process, "build": build, "material": material,
           "least": _min_feature(process), "cycles": float(k.get("cycles", 1)), "push": float(k.get("push", HAND_PUSH)),
           "target": float(k.get("safety", SAFETY)), "hold": float(k.get("hold", 0.0))}
    out = {"cantilever": _cantilever, "annular": _annular, "torsion": _torsion, "living-hinge": _hinge}[kind](k, ctx)
    out["checks"] = out.pop("rows")
    out["pass"] = all(r["pass"] for r in out["checks"])
    return {"type": kind, **out, "material": mat.name, "process": process,
            "assumptions": ["the material stays elastic at the card's modulus up to the allowed strain",
                            f"friction {FRICTION_MIN} to {FRICTION}, plastic on itself and dry"]}


def _miss(rows) -> float:
    """How far the worst failed row is from passing (0: all pass)."""
    return max([0.0] + [1.0 - (r.get("sf") or 0.0) / (r.get("target") or 1.0) for r in rows if not r["pass"]])


def _cantilever(k, c):
    E, nu = float(c["mat"].E), float(c["mat"].nu)
    ld, dd = _unit(k.get("lengthDir", (0, 0, 1))), _unit(k.get("deflectDir", (1, 0, 0)))
    across = c["build"] is not None and _along(ld, c["build"]) > 0.7
    allow = allowable_strain(c["material"], c["process"], across, c["cycles"])
    y, lead, ret = float(k["undercut"]), float(k.get("lead", 30.0)), float(k.get("ret", 90.0))
    root = k.get("root", "solid")
    barb = y + float(k.get("gap", 0.0))
    best = None
    for t in _sizes(c["least"], k.get("t"), k.get("maxT")):
        # half the thickness at the tip works the beam evenly, where the process can make it
        taper = float(k["taper"]) if k.get("taper") else min(1.0, max(0.5, c["least"] / t))
        def at(L, b, mu=FRICTION):
            return ride(L, t, b, y, E, nu, taper, lead, ret, mu, barb, root)
        hi = float(k.get("maxL") or 60.0 * t)
        L = float(k["L"]) if k.get("L") else _shortest(lambda v: at(v, 1.0)["strain"], allow["strain"],
                                                      min(2.0 * t, hi), hi)
        L = min(hi, math.ceil(20.0 * L - 1e-6) / 20.0) if L and not k.get("L") else (L or hi)
        try:
            one, low = at(L, 1.0), at(L, 1.0, FRICTION_MIN)
        except ValueError:
            continue
        # forces run with the width: what the pull, the beam and the barb need
        hold = c["hold"]
        pull = low["pull"]
        tb = t * taper
        ua = _utilization(hold / tb * np.outer(ld, ld), c["st"], c["build"]) if hold else 0.0
        us = _utilization(hold / max(tb, barb) * (np.outer(ld, dd) + np.outer(dd, ld)), c["st"], c["build"]) if hold else 0.0
        wide = max(hold / pull if pull else 0.0, max(ua, us) * c["target"], t)
        b = float(k["b"]) if k.get("b") else math.ceil(20.0 * wide) / 20.0
        if k.get("maxB"):
            b = min(b, float(k["maxB"]))
        rows = _limits([], one["strain"], allow, None if one["push"] is None else one["push"] * b, c["push"],
                       None if pull is None else pull * b, hold)
        if hold:
            for id_, u, area, what in (("beam-tension", ua / b, b * tb, "the beam pulled by what it holds"),
                                       ("barb-shear", us / b, b * max(tb, barb), "the barb sheared by what it holds")):
                s = hold / area
                rows.append(_row(id_, s, s / u, util=u, target=c["target"], what=what, basis=c["st"]["basis"]))
        vol = L * b * t * (1 + taper) / 2
        best = _pick(best, (round(_miss(rows), 4), vol),
                     {"t": t, "tTip": round(tb, 3), "taper": round(taper, 3), "L": round(L, 3), "b": b, "undercut": y, "barb": barb,
                      "lead": lead, "return": ret, "strain": one["strain"], "allowable": allow["strain"],
                      "acrossLayers": across,
                      "forces": {**{n: None if one[n] is None else one[n] * b for n in ("deflectionForce", "push")},
                                 "pull": None if pull is None else pull * b,
                                 "handbook": _short(cantilever(L, t, b, y, E, taper, lead, ret))}, "rows": rows})
    if best is None:
        raise ValueError(f"cantilever: no beam in the room given can be bent {y:g} mm")
    return best[1]


def _annular(k, c):
    E, nu = float(c["mat"].E), float(c["mat"].nu)
    ax = _unit(k.get("axis", (0, 0, 1)))
    # the wall is stretched round the joint: in the layers when the axis is the build's; the bending
    # along the axis is not, so away from the mouth it is held to the bond's allowance
    lying = c["build"] is not None and _along(ax, c["build"]) < 0.7
    once = allowable_strain(c["material"], c["process"], lying, c["cycles"])
    bond = allowable_strain(c["material"], c["process"], c["build"] is not None, c["cycles"])
    d, y = float(k["d"]), float(k["undercut"])
    el, lead, ret = k.get("elastic", "outer"), float(k.get("lead", 30.0)), float(k.get("ret", 45.0))
    best = None
    for t in _sizes(c["least"], k.get("t"), k.get("maxT")):
        if el != "outer" and t >= 0.5 * d:
            continue
        end = float(k.get("end", t))
        r, low = (annular(d, t, y, E, nu, end, lead, ret, mu, el) for mu in (FRICTION, FRICTION_MIN))
        allow = bond if r["strain"] > max(p["undercut"] for p in r["parts"].values()) / d * 1.0001 else once
        rows = _limits([], r["strain"], allow, r["push"], c["push"], low["pull"], c["hold"])
        best = _pick(best, (round(_miss(rows), 4), t),
                     {"d": d, "t": t, "end": end, "undercut": y, "lead": lead, "return": ret, "elastic": el,
                      "strain": r["strain"], "allowable": allow["strain"],
                      "forces": {**_short(r), "pull": low["pull"], "handbook": r["handbook"]}, "rows": rows})
    if best is None:
        raise ValueError("annular: no wall fits that diameter")
    return best[1]


def _torsion(k, c):
    E, nu = float(c["mat"].E), float(c["mat"].nu)
    # a twisted bar shears every plane along or across it, so in a layered part always the bond
    allow = allowable_strain(c["material"], c["process"], True, c["cycles"])
    arm, y, n = float(k["arm"]), float(k["undercut"]), int(k.get("bars", 2))
    lead, ret = float(k.get("lead", 30.0)), float(k.get("ret", 90.0))
    best = None
    given = k.get("section")
    for s in ([given] if given else [(a, a) for a in _sizes(c["least"], None, None)]):
        s = tuple(map(float, s)) if not np.isscalar(s) else float(s)
        def at(bar, mu=FRICTION):
            return torsion(arm, bar, s, y, E, nu, n, lead, ret, mu)
        size = 2 * s if np.isscalar(s) else max(s)
        # strain and force both fall as 1 / length: the shortest bar the strain takes holds the most
        bar = float(k["bar"]) if k.get("bar") else at(1.0)["strain"] / allow["strain"]
        if not k.get("bar"):
            bar = max(math.ceil(20.0 * bar) / 20.0, size)
            bar = min(bar, float(k.get("maxL") or bar))
        r, low = at(bar), at(bar, FRICTION_MIN)
        rows = _limits([], r["strain"], allow, r["push"], c["push"], low["pull"], c["hold"])
        area = math.pi * s * s if np.isscalar(s) else s[0] * s[1]
        if c["hold"]:
            # the pull is carried by the bars' roots in shear (3/2 the mean at the middle of a rectangle)
            tau = 1.5 * c["hold"] / (n * area)
            rows.append(_row("bar-shear", tau, c["st"]["bondShear"], target=c["target"],
                             what="the bars sheared by what the hook holds", basis=c["st"]["basis"]))
        best = _pick(best, (round(_miss(rows), 4), n * area * bar),
                     {"arm": arm, "bar": bar, "bars": n, "section": s, "undercut": y, "lead": lead, "return": ret,
                      "angle": r["angle"], "strain": r["strain"], "allowable": allow["strain"],
                      "forces": {**_short(r), "pull": low["pull"]}, "rows": rows})
    return best[1]


def _hinge(k, c):
    E, nu = float(c["mat"].E), float(c["mat"].nu)
    ld = _unit(k.get("lengthDir", (1, 0, 0)))
    across = c["build"] is not None and _along(ld, c["build"]) > 0.7
    allow = allowable_strain(c["material"], c["process"], across, c["cycles"])
    th, w, pull = math.radians(float(k["angle"])), float(k["width"]), float(k.get("pull", 0.0))
    best = None
    for t in _sizes(c["least"], k.get("t"), None):
        L = float(k["L"]) if k.get("L") else math.ceil(20.0 * t * th / (2.0 * allow["strain"])) / 20.0
        L = min(L, float(k.get("maxL") or L))
        r = hinge_web(L, t, w, float(k["angle"]), E, nu)
        rows = [{"id": "strain", "what": "the web's outer strain when folded", "stress": round(r["strain"], 5),
                 "allowable": round(allow["strain"], 5), "unit": "strain", "sf": round(allow["strain"] / r["strain"], 2),
                 "target": 1.0, "pass": r["strain"] <= allow["strain"] * 1.001, "basis": allow["basis"]}]
        if pull:
            s = pull / (w * t)
            u = _utilization(s * np.outer(ld, ld), c["st"], c["build"])
            rows.append(_row("web-tension", s, s / u, util=u, target=c["target"], what="the web pulled flat",
                             basis=c["st"]["basis"]))
        best = _pick(best, (round(_miss(rows), 4), L * t),
                     {"t": t, "L": L, "width": w, "angle": float(k["angle"]), "strain": r["strain"],
                      "allowable": allow["strain"], "acrossLayers": across,
                      "forces": {"moment": r["moment"]}, "radius": r["radius"], "rows": rows})
    return best[1]
