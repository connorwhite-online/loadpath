"""
Say what you want of a surface; get it, and the measured proof.

Intent-level edits for B-spline surfaces (`surfacing.Surface`), for an agent
that works in a loop: each tool changes control points by a well-posed
optimisation, re-measures the real result, and returns it in one shape,

    {"surface": the new Surface, "moved": {"max", "rms" (mm), "max_pole"},
     "before": {...measured...}, "after": {...measured...}, "ok": bool,
     "seconds": ..., ...}

so an edit is never taken on trust. No hidden state, deterministic.

- `match(a, side, b, side_b, continuity)`: make surface `a` meet `b` along
  an edge to G0 / G1 / G2, changing as little of `a` as possible.
- `match_all(grid, continuity)`: the same for a regular grid of patches,
  every interior edge at once (corners are shared, so twist compatibility
  is solved for, not hoped for). Aligned polynomial grids also support
  C3, checked on a four-way corner, unequal splits, a submicron movement
  budget and Porsche panels.
- `fair(s, max_move=...)`: remove wobble: the least variation of curvature
  the allowed movement buys, edges' continuity held.
- `move(s, targets)`: pull points to places, exactly, the edges untouched.
- `blend(a, b)`: `surfacing.blend` with the joins measured.
- `refine(s)`: exact knot halving, for the freedom an edit needs.

The maths, all of it linear algebra on poles:

Take the edge at u = 0 (any side is turned to that: `_edge_partial`).
Knots and rational weights are held fixed throughout a solve. The jets at
sample points s_m along the edge are linear in the poles: position A,
cross-slope A_u (rows 0, 1), A_uu (rows 0..2). Gaps are measured with them:
G0 = |A - B|, G1 = the angle between normals, G2 = the jump in normal
curvature across the edge, d'(W_A - W_B)d with W the Weingarten form
(T I^-1 II I^-1 T') and d the in-plane direction square to the edge. The
conditions, as residuals r(poles) at the edge's Greville abscissae
(plus their midpoints for rational G1/G2 joins):

    G0:  A - B = 0
    G1:  n_B . A_u / |A_u| = 0   (and n_A . B_u = 0 if B moves too)
    G2:  d'(W_A - W_B)d = 0

G1 is the shared tangent plane, and the scalar alpha along the edge that
relates A_u to B's cross-slope is not set by hand: it is whatever the
minimiser finds (reported, and checked > 0 so the surface does not fold
back). G2 is second-order contact; its alpha^2 and beta terms are inside
W_A(A_u, A_uu), so they too are found, not set. The residuals are
linearised (finite differences on the 6 jets at each sample, exact chain
rule through the linear jet operators) and each Gauss-Newton step is the
equality-constrained least squares

    min |dX|^2_M   subject to   J dX = J (X_k - X_0) - r(X_k),   dX supported
                                 on the first k+1 pole rows (k = 0, 1, 2),

M the L2 mass matrix of the displacement field (so the norm is a real
surface displacement in mm, independent of pole count), solved by one
sparse KKT factorisation (`surfacing._solve_sparse`). It converges in 3-5
steps; between the collocation points the residual is the interpolation
error, so the poles are refined (`refine`, exact) until the measured gaps
are inside the tolerances.

Assumptions: a's edge is matched along its whole length (correspondence to
b's edge by closest point); surfaces are non-periodic across the edge; G3
is not offered (see docs/SURFACE-EDIT.md); `fair`'s bound is on the sup norm
of the displacement, enforced on the poles (each moves along its control-net
normal by at most the bound) and so certified by the convex hull property.

Checked against: OpenCascade's own `surfacequality.edge_continuity` on the
sewn real faces (tests/test_surfaceedit.py), and against OpenCascade doing
the same job (docs/SURFACE-EDIT.md).
"""
from __future__ import annotations

import inspect
import time

import numpy as np

from . import surfacing as S

SIDES = ("u0", "u1", "v0", "v1")
_LEVEL = {"G0": 0, "G1": 1, "G2": 2}
_JETS = (("P", 0, 0), ("u", 1, 0), ("v", 0, 1), ("uu", 2, 0), ("uv", 1, 1), ("vv", 0, 2))


def default_tolerances():
    """The thresholds the rest of the repo grades joins with: G0 mm from
    `surfacing.sew`'s tolerance, G1 degrees and G2 1/mm from
    `surfacequality.joins`."""
    from . import surfacequality as Q
    jp = inspect.signature(Q.joins).parameters
    return {"g0": float(inspect.signature(S.sew).parameters["tol"].default),
            "g1": float(jp["g1"].default), "g2": float(jp["g2"].default)}


def _tol(tol):
    out = default_tolerances()
    if tol:
        bad = set(tol) - set(out)
        if bad:
            raise ValueError(f"tol keys are g0 (mm), g1 (degrees), g2 (1/mm); got {sorted(bad)}")
        out.update({k: float(v) for k, v in tol.items()})
    return out


def _level(c):
    if c == "G3":
        raise NotImplementedError("G3 is not offered: its condition (the cross derivative of the cross curvature) "
                                  "is not linear in the poles after G2 is fixed; see docs/SURFACE-EDIT.md")
    if c not in _LEVEL:
        raise ValueError(f"continuity is G0, G1 or G2, got {c!r}")
    return _LEVEL[c]


# ---- sides ------------------------------------------------------------------

def _fwd(x, side):
    """x (nu, nv, ...) turned so the named side is row 0 (u = 0) and the
    edge runs along axis 1."""
    if side == "u0":
        return x
    if side == "u1":
        return x[::-1]
    y = np.swapaxes(x, 0, 1)
    return y if side == "v0" else y[::-1]


def _check_side(s, side):
    if side not in SIDES:
        raise ValueError(f"side is one of {SIDES}, got {side!r}")
    if s.uperiodic or s.vperiodic:
        raise NotImplementedError("periodic surfaces are not supported by surfaceedit")


def _along(side):
    return "v" if side[0] == "u" else "u"


def _edge_partial(patch, side, t, cross, along, operator=False):
    """Partial in the inward/across and increasing/along parameters.
    Evaluate on the native knots and weights. At a far side, taking the
    inward derivative reverses the sign once per cross derivative."""
    end = int(side[1])
    args = (end, t, cross, along) if side[0] == "u" else (t, end, along, cross)
    if operator:
        val = patch.rows(*args)
    else:
        val = patch.derivative(*args, grid=True).reshape(-1, 3)
    return -val if end and cross % 2 else val


def _edge_jets(patch, side, t):
    return {name: _edge_partial(patch, side, t, du, dv) for name, du, dv in _JETS}


def _span_rows(left, right, per_span):
    """One row per parameter interval, including only the left endpoint."""
    return np.linspace(left, right, per_span, endpoint=False, axis=1)


def _span_grid(breaks, per_span):
    """Sample every span, including narrow ones between repeated knots."""
    t = _span_rows(breaks[:-1], breaks[1:], per_span)
    return np.r_[t.ravel(), breaks[-1]]


def _edge_samples(patch, side, n):
    t = np.linspace(0.0, 1.0, n)
    breaks = patch.breaks(_along(side))
    degree = patch.vdeg if side[0] == "u" else patch.udeg
    # Retain the full verification grid. Where that grid is too coarse
    # to see a degree-p span, add at least two points per degree there.
    if np.diff(breaks).min() * (n - 1) < 2 * degree:
        t = np.union1d(t, _span_grid(breaks, 2 * degree))
    return t


def _collocation(patch, side, level):
    g = patch.greville(_along(side))
    # Across a circular arc the varying normal multiplies a varying
    # cross-slope. After clearing the denominators this can have twice
    # the degree of the arc. Constrain it between Greville points too.
    if level and patch.weights is not None:
        return np.union1d(g, 0.5 * (g[1:] + g[:-1]))
    return g


def _refined_count(patch, axis):
    """Halving each non-empty span adds one pole per span."""
    return patch.poles.shape[0 if axis == "u" else 1] + len(patch.breaks(axis)) - 1


def refine(s, axis="both"):
    """Halve every nonempty span by exact knot insertion in homogeneous coordinates."""
    _check_side(s, "u0")
    if axis not in ("both", "u", "v"):
        raise ValueError("axis must be 'u', 'v' or 'both'")

    def mid(d):
        t = s.breaks(d)
        return (t[:-1] + t[1:]) / 2 if axis in ("both", d) else ()

    return s.insert_knots(u=mid("u"), v=mid("v"))


# ---- geometry from jets -----------------------------------------------------

def _nrm(x):
    """Euclidean length along the last axis (keepdims), analytic in x so the
    residuals can be differentiated by the complex step."""
    return np.sqrt((x * x).sum(-1, keepdims=True))


def _frame(j):
    """Point, unit normal and Weingarten form W (3x3, II(x, y) = x'Wy on the
    tangent plane) from the jets of a surface at m points."""
    au, av = j["u"], j["v"]
    n = np.cross(au, av)
    det = (n * n).sum(1)
    if not np.all(det.real > 0):
        raise ValueError("join has no surface normal at a singular parameter point")
    n = n / np.sqrt(det)[:, None]
    E, F, G = (au * au).sum(1), (au * av).sum(1), (av * av).sum(1)
    if "uu" not in j:                      # first order only: normal, no curvature
        return {"P": j["P"], "n": n, "W": None}
    Ii = np.stack([np.stack([G, -F], -1), np.stack([-F, E], -1)], -2) / det[:, None, None]
    L, M, N = (n * j["uu"]).sum(1), (n * j["uv"]).sum(1), (n * j["vv"]).sum(1)
    II = np.stack([np.stack([L, M], -1), np.stack([M, N], -1)], -2)
    T = np.stack([au, av], -1)
    C = Ii @ II @ Ii
    W = T @ C @ np.swapaxes(T, 1, 2)
    return {"P": j["P"], "n": n, "W": W}


def _cross_dir(j):
    """Unit in-plane direction square to the edge (from the edge's own
    jets) and the unit edge tangent."""
    e = j["v"] / _nrm(j["v"])
    u = j["u"]
    d = u - (u * e).sum(1, keepdims=True) * e
    return d / _nrm(d), e


def _gaps(ja, fb, sigma):
    """G0 (mm), G1 (degrees), G2 (1/mm) of surface jets `ja` against frame
    `fb`, at each sample, with the normals matched to one orientation."""
    fa = _frame(ja)
    g0 = np.linalg.norm(fa["P"] - fb["P"], axis=1)
    g1 = np.degrees(np.arccos(np.clip(np.abs((fa["n"] * fb["n"]).sum(1)), -1, 1)))
    d, _ = _cross_dir(ja)
    g2 = np.abs(np.einsum("md,mde,me->m", d, fa["W"] - sigma[:, None, None] * fb["W"], d))
    return g0, g1, g2


# ---- references: what a surface is matched to -------------------------------

class _Ref:
    """The far side of a join: a curve with a tangent-plane field. `d(t)`
    gives point and first two derivatives of the edge, `jets(t)` the
    surface jets there, `inward(t)` the unit direction (in the tangent
    plane, square to the edge) into the surface. t in 0..1."""

    def samples(self, n):
        return np.linspace(0.0, 1.0, n)

    def project(self, P):
        from scipy.spatial import cKDTree
        P = np.atleast_2d(P)
        tt = self.samples(513)
        nearest = cKDTree(self.d(tt)[0]).query(P)[1]
        t = tt[nearest]
        lo = tt[np.maximum(nearest - 1, 0)]
        hi = tt[np.minimum(nearest + 1, len(tt) - 1)]
        for _ in range(12):
            c, c1, c2 = self.d(t)
            f = c - P
            g = (f * c1).sum(1)
            h = (c1 * c1).sum(1) + (f * c2).sum(1)
            # A repeated knot can join two arcs with very different
            # parameter speeds. Keep Newton on the nearby arc even if
            # the first derivative is read on the slower side.
            lo, hi = np.where(g < 0, t, lo), np.where(g > 0, t, hi)
            prev = t
            step = t - g / np.where(h > 0, h, 1)
            t = np.where((h > 0) & (lo <= step) & (step <= hi), step, (lo + hi) / 2)
            if np.array_equal(t, prev):
                break
        return t


class _SurfRef(_Ref):
    def __init__(self, b, side):
        _check_side(b, side)
        self.patch, self.side = b, side

    def samples(self, n):
        return _edge_samples(self.patch, self.side, n)

    def d(self, t):
        return tuple(_edge_partial(self.patch, self.side, t, 0, k) for k in range(3))

    def jets(self, t):
        return _edge_jets(self.patch, self.side, t)

    def inward(self, t):
        j = self.jets(t)
        d, _ = _cross_dir(j)
        return d


class _FaceRef(_Ref):
    """An OpenCascade face and one of its boundary edges."""

    def __init__(self, face, edge):
        from OCP.BRep import BRep_Tool
        from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
        self.face, self.edge = face, edge
        self.cu = BRepAdaptor_Curve(edge)
        self.su = BRepAdaptor_Surface(face)
        self.t0, self.t1 = self.cu.FirstParameter(), self.cu.LastParameter()
        self.pc = BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 0.0)

    def d(self, t):
        from OCP.gp import gp_Pnt, gp_Vec
        t = np.atleast_1d(np.asarray(t, float))
        L = self.t1 - self.t0
        out = np.zeros((3, len(t), 3))
        for i, ti in enumerate(t):
            p, v1, v2 = gp_Pnt(), gp_Vec(), gp_Vec()
            self.cu.D2(float(self.t0 + ti * L), p, v1, v2)
            out[0, i] = (p.X(), p.Y(), p.Z())
            out[1, i] = np.array((v1.X(), v1.Y(), v1.Z())) * L
            out[2, i] = np.array((v2.X(), v2.Y(), v2.Z())) * L * L
        return tuple(out)

    def _d2(self, t):
        from OCP.gp import gp_Pnt, gp_Vec
        uv = self.pc.Value(float(self.t0 + t * (self.t1 - self.t0)))
        p, a, b, aa, bb, ab = gp_Pnt(), gp_Vec(), gp_Vec(), gp_Vec(), gp_Vec(), gp_Vec()
        self.su.D2(uv.X(), uv.Y(), p, a, b, aa, bb, ab)
        f = lambda q: np.array((q.X(), q.Y(), q.Z()))          # noqa: E731
        return (uv.X(), uv.Y()), {"P": f(p), "u": f(a), "v": f(b), "uu": f(aa), "uv": f(ab), "vv": f(bb)}

    def jets(self, t):
        rows = [self._d2(float(x))[1] for x in np.atleast_1d(t)]
        return {k: np.array([r[k] for r in rows]) for k in rows[0]}

    def inward(self, t):
        out = []
        c = np.array([0.5 * (self.su.FirstUParameter() + self.su.LastUParameter()),
                      0.5 * (self.su.FirstVParameter() + self.su.LastVParameter())])
        for x in np.atleast_1d(t):
            uv, j = self._d2(float(x))
            duv = c - np.array(uv)
            v = duv[0] * j["u"] + duv[1] * j["v"]
            tau = self.d(np.array([x]))[1][0]
            tau = tau / max(np.linalg.norm(tau), 1e-300)
            v = v - (v @ tau) * tau
            out.append(v / max(np.linalg.norm(v), 1e-300))
        return np.array(out)


def _ref(b, edge_b, a, side_a):
    """A reference for the far side. b: a Surface (edge_b a side name, or
    None for the side nearest a's edge) or an OpenCascade face (edge_b an
    edge of it, or None for its nearest boundary edge)."""
    if isinstance(b, _Ref):
        return b
    pts = _edge_partial(a, side_a, _edge_samples(a, side_a, 9), 0, 0)
    if isinstance(b, S.Surface):
        if edge_b is None:
            best = []
            for sd in SIDES:
                r = _SurfRef(b, sd)
                best.append((np.linalg.norm(r.d(r.project(pts))[0] - pts, axis=1).mean(), sd))
            edge_b = min(best)[1]
        return _SurfRef(b, edge_b)
    if edge_b is None:
        best = []
        for e in S.boundary_edges(b):
            r = _FaceRef(b, e)
            best.append((np.linalg.norm(r.d(r.project(pts))[0] - pts, axis=1).mean(), len(best), r))
        return min(best)[2]
    return _FaceRef(b, edge_b)


# ---- the Gauss-Newton engine ------------------------------------------------

class _Side:
    """One side of one patch of a problem: the jet operators K[name]
    (sparse, samples x all-poles) at along-edge samples s, from the
    patch's poles stored at `off` in the global pole list."""

    def __init__(self, patch, off, ntot, side, s, level):
        from scipy import sparse
        self.patch, self.side, self.s = patch, side, np.asarray(s, float)
        self.nc, self.nl = _fwd(patch.poles, side).shape[:2]
        self.names = _names(level)
        self.K = {}
        for name, du, dv in _JETS:
            if name in self.names:
                B = _edge_partial(patch, side, self.s, du, dv, operator=True)
                self.K[name] = sparse.csr_matrix((B.data, B.indices + off, B.indptr), shape=(len(self.s), ntot))
        self.coo = {k: (lambda c: (c.row, c.col, c.data))(v.tocoo()) for k, v in self.K.items()}

    def free_rows(self, rows):
        """Native-pole mask of the `rows` rows nearest this side."""
        m = np.zeros((self.nc, self.nl), bool)
        m[:rows] = True
        nu, nv, _ = self.patch.poles.shape
        idx = _fwd(np.arange(nu * nv).reshape(nu, nv), self.side)
        out = np.zeros(nu * nv, bool)
        out[idx[m]] = True
        return out.reshape(nu, nv)


def _residual(e, ja, jb, fb, sigma):
    """(m, R) residuals of one join, scaled to mm: G0 (3), G1 (1 or 2),
    G2 (1)."""
    lvl, L = e["level"], e["L"]
    fa = _frame(ja) if lvl >= 1 else {"P": ja["P"]}
    if jb is not None:
        fb = _frame(jb) if lvl >= 1 else {"P": jb["P"]}
    cols = list((fa["P"] - fb["P"]).T)
    if lvl >= 1:
        u = ja["u"]
        cols.append(L * (fb["n"] * u).sum(1) / _nrm(u)[:, 0])
        if jb is not None:
            ub = jb["u"]
            cols.append(L * (fa["n"] * ub).sum(1) / _nrm(ub)[:, 0])
    if lvl >= 2:
        d, _ = _cross_dir(ja)
        cols.append(L * L * np.einsum("md,mde,me->m", d, fa["W"] - sigma[:, None, None] * fb["W"], d))
    return np.stack(cols, 1)


def _jacobian_blocks(e, ja, jb, fb, sigma, ntot):
    """Sparse J (R*m, 3*ntot) of one join's residuals: the complex-step
    derivative of each residual on each jet component (vectorised over the
    samples), chained through the linear jet operators."""
    from scipy import sparse
    base = _residual(e, ja, jb, fb, sigma)
    m, R = base.shape
    sides = [("a", e["a"], ja)] + ([("b", e["b"], jb)] if jb is not None else [])
    rows, cols, vals = [], [], []
    for tag, sd, jets in sides:
        for name in _names(e["level"]):
            kr, kc, kd = sd.coo[name]
            for c in range(3):
                jp = {k: v.astype(complex) for k, v in jets.items()}
                jp[name][:, c] += 1j * 1e-30
                D = (_residual(e, jp, jb, fb, sigma) if tag == "a" else _residual(e, ja, jp, fb, sigma)).imag / 1e-30
                for r in range(R):
                    rows.append(kr + r * m)
                    cols.append(kc + c * ntot)
                    vals.append(kd * D[kr, r])
    J = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(R * m, 3 * ntot))
    return J, base


def _mass(s, su, sv):
    return (su * sv) * s.gram(0, 0)


def _lengths(s):
    """Mean chord lengths of the surface's u and v iso-curves, mm."""
    cross = np.linspace(0, 1, 9)
    u = np.union1d(np.linspace(0, 1, 33), s.breaks("u"))
    v = np.union1d(np.linspace(0, 1, 33), s.breaks("v"))
    su = np.linalg.norm(np.diff(s(u, cross), axis=0), axis=2).sum(0).mean()
    sv = np.linalg.norm(np.diff(s(cross, v), axis=1), axis=2).sum(1).mean()
    return float(max(su, 1e-9)), float(max(sv, 1e-9))


def _names(level):
    return ("P",) if level == 0 else ("P", "u", "v") if level == 1 else tuple(n for n, _, _ in _JETS)


def _edge_eval(e, Xk, lv, ntot, jac):
    """Residuals (m, R) of join `e` at poles Xk to level lv, and the sparse
    Jacobian when `jac`."""
    ee = {**e, "level": lv}
    nm = _names(lv)
    ja = {k: e["a"].K[k] @ Xk for k in nm}
    jb = {k: e["b"].K[k] @ Xk for k in nm} if e["b"] is not None else None
    fb = None
    if e["b"] is None:
        fb = _frame(e["fbj"]) if lv >= 1 else {"P": e["fbj"]["P"]}
    sigma = np.ones(len(e["s"]))
    if lv >= 1:
        nb = fb["n"] if fb is not None else _frame(jb)["n"]
        sigma = np.sign((_frame(ja)["n"] * nb).sum(1))
        sigma[sigma == 0] = 1.0
    if jac:
        return _jacobian_blocks(ee, ja, jb, fb, sigma, ntot)
    return None, _residual(ee, ja, jb, fb, sigma)


def _newton(patches, edges, free, level, max_it=30, tol_step=1e-11):
    """Move the poles of `patches` (Surfaces) as little as possible (L2 of
    the displacement field) so every join in `edges` holds to its level.
    edges: dicts with "a": (patch index, side), "b": (patch index, side) or
    ("ref", ref, t), "s" (samples on a's edge), "tb" (b's samples), "level",
    "L". free: per-patch bool masks of poles that may move. Returns new
    pole arrays and {"iterations", "residual", "history"}.

    Gauss-Newton on the constraint manifold, staged (all joins to G0, then
    G1, then G2, each from the last: the curvature condition is far from
    linear at a rough start) and damped (a step is halved until the
    residual falls)."""
    from scipy import sparse
    offs = np.r_[0, np.cumsum([p.poles.shape[0] * p.poles.shape[1] for p in patches])]
    ntot = int(offs[-1])
    X0 = np.vstack([p.poles.reshape(-1, 3) for p in patches])
    for e in edges:
        e["a"] = _Side(patches[e["a"][0]], offs[e["a"][0]], ntot, e["a"][1], e["s"], e["level"])
        if e["b"][0] == "ref":
            e["fbj"] = e["b"][1].jets(e["tb"])
            e["b"] = None
        else:
            e["b"] = _Side(patches[e["b"][0]], offs[e["b"][0]], ntot, e["b"][1], e["tb"], e["level"])
    fi = np.nonzero(np.concatenate([f.ravel() for f in free]))[0]
    colsel = np.concatenate([fi + c * ntot for c in range(3)])
    M = sparse.block_diag([_mass(p, *_lengths(p)) for p in patches]).tocsr()
    Wf = sparse.block_diag([M[fi][:, fi]] * 3).tocsr()
    Xk = X0.copy()
    info = {"iterations": 0, "residual": np.inf, "history": []}

    def resid(X, lv):
        return np.concatenate([_edge_eval(e, X, min(lv, e["level"]), ntot, False)[1].T.ravel() for e in edges])

    for lv in range(level + 1):
        prev = None
        for it in range(max_it):
            parts = [_edge_eval(e, Xk, min(lv, e["level"]), ntot, True) for e in edges]
            J = sparse.vstack([p[0] for p in parts]).tocsr()[:, colsel]
            r = np.concatenate([p[1].T.ravel() for p in parts])
            d0 = (Xk - X0).T.ravel()[colsel]
            # each row's own give (a hair, relative to its size) so redundant rows at shared corners do not
            # make the system singular, and no row is softened by another's scale
            # (a sample whose jets depend only on held poles is an all-zero row: it gets the give of the
            # smallest rows that count, or the factorisation is exactly singular)
            rs = np.asarray(J.multiply(J).sum(1)).ravel()
            give = 1e-13 * np.maximum(rs, 1e-6 * rs.max()) / Wf.diagonal().mean()
            dnew = S._solve_sparse(None, np.zeros((0, 1)), Wf, (J, (J @ d0 - r)[:, None]), eps=give)[:, 0]
            gamma, r0, took = 1.0, np.abs(r).max(), False
            for _ in range(8):
                D = np.zeros(3 * ntot)
                D[colsel] = d0 + gamma * (dnew - d0)
                Xt = X0 + D.reshape(3, ntot).T
                if np.abs(resid(Xt, lv)).max() < r0:
                    took = True
                    break
                gamma *= 0.5
            info = {"iterations": info["iterations"] + 1, "residual": float(r0), "history": info["history"] + [float(r0)]}
            if not took:                       # no step lowers the residual: at its floor
                break
            Xk = Xt
            if prev is not None and np.abs(dnew - prev).max() < tol_step:
                break
            prev = dnew
    return [Xk[offs[i]:offs[i + 1]].reshape(p.poles.shape) for i, p in enumerate(patches)], info


# ---- measuring --------------------------------------------------------------

def _measure_ref(sf, side, ref, n=64):
    """G0 / G1 / G2 of surface `sf`'s `side` against the reference, worst
    over n samples along the edge, plus the cross-slope "alpha" (the speed
    of A_u along the continuing direction, mm per unit u: must stay > 0)."""
    s = _edge_samples(sf, side, n)
    ja = _edge_jets(sf, side, s)
    t = ref.project(ja["P"])
    fb = _frame(ref.jets(t))
    sig = np.sign((_frame(ja)["n"] * fb["n"]).sum(1))
    sig[sig == 0] = 1.0
    g0, g1, g2 = _gaps(ja, fb, sig)
    al = -(ja["u"] * ref.inward(t)).sum(1)
    return {"G0": float(g0.max()), "G1": float(g1.max()), "G2": float(g2.max()),
            "alpha_min": float(al.min()), "alpha_max": float(al.max())}


def _measure_pair(sa, side_a, sb, side_b, n=64):
    """The same between two patches that share a parametrised edge (the
    edge direction runs the same way or reversed; read from the corners)."""
    rev = _reversed(sa, side_a, sb, side_b)
    s, t = _edge_samples(sa, side_a, n), _edge_samples(sb, side_b, n)
    s = np.union1d(s, 1.0 - t if rev else t)
    ja = _edge_jets(sa, side_a, s)
    jb = _edge_jets(sb, side_b, 1.0 - s if rev else s)
    fb = _frame(jb)
    sig = np.sign((_frame(ja)["n"] * fb["n"]).sum(1))
    sig[sig == 0] = 1.0
    g0, g1, g2 = _gaps(ja, fb, sig)
    return {"G0": float(g0.max()), "G1": float(g1.max()), "G2": float(g2.max())}


def _reversed(sa, side_a, sb, side_b):
    Pa, Pb = _fwd(sa.poles, side_a)[0], _fwd(sb.poles, side_b)[0]
    return bool(np.linalg.norm(Pa[0] - Pb[0]) + np.linalg.norm(Pa[-1] - Pb[-1])
                > np.linalg.norm(Pa[0] - Pb[-1]) + np.linalg.norm(Pa[-1] - Pb[0]))


def _occt(*surfaces, tol=None):
    """OpenCascade's own reading, `surfacequality.edge_continuity` on the
    faces sewn: the worst G0 mm / G1 degrees / G2 1/mm over the shared edges
    (None when they do not sew)."""
    from . import surfacequality as Q
    try:
        shape = S.sew([x.face() if isinstance(x, S.Surface) else x for x in surfaces],
                      tol=tol or default_tolerances()["g0"])
        rows, summ = Q.edge_continuity(shape)
    except Exception:  # noqa: BLE001  (a shape that does not sew is simply not measurable this way)
        return None
    if not summ["edges"]:
        return None
    return {"G0": summ["worstG0"], "G1": summ["worstG1"], "G2": summ["worstG2"], "edges": summ["edges"]}


def _moved(old, new, per_span=6):
    """Displacement of the surface, mm: worst and rms over a grid with
    `per_span` points per knot span (parameter-uniform), and the largest
    pole move when the pole grids agree."""
    u, v = (_span_grid(new.breaks(axis), per_span) for axis in ("u", "v"))
    d = np.linalg.norm(new(u, v) - old(u, v), axis=2)
    out = {"max": float(d.max()), "rms": float(np.sqrt((d ** 2).mean())), "max_pole": None}
    if old.poles.shape == new.poles.shape:
        out["max_pole"] = float(np.linalg.norm(new.poles - old.poles, axis=2).max())
    return out


def _within(m, level, tol):
    ok = m["G0"] <= tol["g0"]
    if level >= 1:
        ok = ok and m["G1"] <= tol["g1"]
    if level >= 2:
        ok = ok and m["G2"] <= tol["g2"]
    return bool(ok)


def _finish(res, check):
    if check is not None:
        c = check(res)
        res["check"] = c
        if isinstance(c, dict) and "ok" in c:
            res["ok"] = bool(res["ok"] and c["ok"])
        elif isinstance(c, (bool, np.bool_)):
            res["ok"] = bool(res["ok"] and c)
    return res


def _hold_masks(s, hold, skip=None):
    """{side: rows} to freeze from `hold` ("G0" 1 row, "G1" 2, "G2" 3; a
    str for every open side or a dict by side), and the native bool mask."""
    if not hold:
        return {}, np.ones(s.poles.shape[:2], bool)
    h = {sd: hold for sd in SIDES} if isinstance(hold, str) else dict(hold)
    rows = {}
    for sd, lv in h.items():
        if sd == skip:
            continue
        if sd not in SIDES:
            raise ValueError(f"hold sides are {SIDES}, got {sd!r}")
        rows[sd] = _LEVEL[lv] + 1 if isinstance(lv, str) else int(lv)
    free = np.ones(s.poles.shape[:2], bool)
    for sd, r in rows.items():
        free &= ~_Side.free_rows(_Shim(s, sd), r)
    return rows, free


class _Shim:
    """Just enough of a _Side for its free_rows mask."""

    def __init__(self, patch, side):
        self.patch, self.side = patch, side
        nu, nv, _ = patch.poles.shape
        self.nc, self.nl = _fwd(np.zeros((nu, nv)), side).shape


# ---- match ------------------------------------------------------------------

def _match_once(a, side, ref, level, free_hold, start=None):
    """One solve from `a`. `start`: a surface whose edge points say where
    on the reference each sample of a's edge is to land (default a itself)."""
    s = _collocation(a, side, level)
    pts = _edge_partial(a, side, s, 0, 0)
    src = pts if start is None else _edge_partial(start, side, s, 0, 0)
    tb = ref.project(src)
    L = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    e = {"a": (0, side), "b": ("ref", ref, tb), "s": s, "tb": tb, "level": level, "L": L}
    rows = _Side.free_rows(_Shim(a, side), level + 1)
    free = rows & free_hold
    P, info = _newton([a], [e], [free], level)
    out = a.with_poles(P[0])
    return out, info


def match(a, side_a, b, side_b=None, continuity="G1", tol=None, hold=None, max_poles=48, verify=True, check=None):
    """Make surface `a` meet `b` along an edge to `continuity` ("G0", "G1",
    "G2"), changing as little of `a` as the join allows.

    `a`: a Surface; `side_a`: "u0", "u1", "v0" or "v1", the edge of a to
    match (u0: u = 0, ...). `b`: a Surface (`side_b` a side name, None picks
    the side nearest a's edge) or an OpenCascade face (`side_b` one of its
    edges, None the nearest boundary edge). `hold`: sides of `a` whose rows
    must not move, "G2" (for every other side) or {side: "G0"|"G1"|"G2"},
    so matching one edge keeps a neighbour match made earlier. `tol`: {"g0"
    mm, "g1" degrees, "g2" 1/mm}, default `default_tolerances()`; `ok` is
    measured against them. a's edge is refined (`refine`, exact) until the
    measured gaps are inside `tol`, up to `max_poles` poles along the edge.

    Only the first level + 1 pole rows from the edge move, and those by the
    least L2 displacement of the surface that does it. Returns the common
    result dict (see the module docstring) with "alpha" (min, max of the
    cross-slope, mm per unit u; > 0 means the join continues rather than
    folds back), "iterations", "refined" (how many times), "occt" (before and
    after, OpenCascade's `edge_continuity` on the sewn faces, when they sew),
    "seconds". An edit that opens a closed seam fails and reports its
    axis under "openedSeams"."""
    t0 = time.perf_counter()
    tol = _tol(tol)
    level = _level(continuity)
    _check_side(a, side_a)
    ref = _ref(b, side_b, a, side_a)
    before = _measure_ref(a, side_a, ref)
    cur, refined = a, 0
    while True:
        if _fwd(cur.poles, side_a).shape[0] < level + 2:
            cur = refine(cur, "u" if side_a[0] == "u" else "v")
            continue
        free_hold = _hold_masks(cur, hold, skip=side_a)[1]
        new, info = _match_once(cur, side_a, ref, level, free_hold)
        after = _measure_ref(new, side_a, ref)
        for _ in range(3):          # where each sample lands on b was read off the start; read it off the result
            if _within(after, level, tol) and after["alpha_min"] > 0:
                break
            again, info2 = _match_once(cur, side_a, ref, level, free_hold, start=new)
            m2 = _measure_ref(again, side_a, ref)
            if m2["G0"] + m2["G1"] >= after["G0"] + after["G1"]:
                break
            new, after, info = again, m2, {**info2, "iterations": info["iterations"] + info2["iterations"]}
        if (_within(after, level, tol) and after["alpha_min"] > 0) or _refined_count(new, _along(side_a)) > max_poles:
            break
        cur = refine(cur, _along(side_a))
        refined += 1
    opened = S._opened_seams(a, new)
    ok = not opened and _within(after, level, tol) and after["alpha_min"] > 0
    res = {"kind": "match", "continuity": continuity, "side": side_a, "surface": new, "moved": _moved(a, new),
           "before": before, "after": after, "ok": bool(ok), "tol": tol,
           "alpha": {"min": after["alpha_min"], "max": after["alpha_max"]}, "openedSeams": opened,
           "iterations": info["iterations"], "refined": refined, "poles": list(new.poles.shape[:2])}
    if verify and isinstance(b, S.Surface):
        res["occt"] = {"before": _occt(a, b, tol=max(tol["g0"], 1.5 * before["G0"])), "after": _occt(new, b, tol=tol["g0"])}
    res["seconds"] = time.perf_counter() - t0
    return _finish(res, check)


# ---- match_all --------------------------------------------------------------

def _infer_c3_widths(grid):
    """Recover relative parameter widths from transverse edge speeds."""
    # An affine rescaling multiplies the entire transverse velocity
    # field along a seam by the same factor. Its L2 norm recovers that
    # factor even on a curved panel, where chord lengths need not.
    def speed2(strip, side):
        total = 0.
        for s in strip:
            t, w = s.quadrature(_along(side))
            d = _edge_partial(s, side, t, 1, 0)
            total += w @ (d * d).sum(axis=1)
        if not np.isfinite(total) or total <= 0:
            raise ValueError("cannot infer C3 spans on a singular edge")
        return total

    spans = []
    for axis, strips in (("u", grid), ("v", list(zip(*grid)))):
        widths = [1.]
        for a, b in zip(strips, strips[1:]):
            widths.append(widths[-1] * np.sqrt(speed2(b, axis + "0") / speed2(a, axis + "1")))
        spans.append(widths)
    return spans


def _c3_strip(patches, axis, widths):
    """Project one strip onto C3 in common grid parameters. Each column
    along a seam has the same constraints, so factor once for all XYZs
    and all columns. Only the four pole rows at each join can move."""
    from scipy.linalg import block_diag, solve_triangular

    blocks, rows, ends = [], [], []
    start = 0
    for i, s in enumerate(patches):
        _, degree, _ = s._axis(axis)
        if degree < 3:
            raise ValueError("C3 requires degree at least three across each join")
        n = s.poles.shape[0 if axis == "u" else 1]
        free = np.arange(n)
        free = free[((i > 0) & (free < 4)) | ((i + 1 < len(patches)) & (free >= n - 4))]
        rows.append(free + start)
        start += n
        t, w = s.quadrature(axis)
        B = s._basis(axis, t, 0)[:, free]
        # Local t covers one strip of global width h. Integrate in h dt
        # and differentiate with respect to the global parameter.
        h = widths[i]
        blocks.append(np.linalg.cholesky(B.T @ ((h * w)[:, None] * B)))
        ends.append(np.stack([s._basis(axis, [0., 1.], k)[:, free] / h**k for k in range(4)], axis=1))

    # J P is the discontinuity in position and the first three derivatives.
    # In coordinates L.T P the integrated displacement norm is Euclidean.
    # Remove the row space of J L^-T, avoiding squared condition numbers.
    L = block_diag(*blocks)
    J = np.zeros((4 * (len(patches) - 1), len(L)))
    offsets = np.cumsum([0] + [len(r) for r in rows])
    for i, (left, right) in enumerate(ends):
        cols = slice(offsets[i], offsets[i + 1])
        if i:
            J[4 * (i - 1):4 * i, cols] = -left
        if i + 1 < len(patches):
            J[4 * i:4 * (i + 1), cols] = right
    W = solve_triangular(L, J.T, lower=True)
    Q, _ = np.linalg.qr(W / np.linalg.norm(W, axis=0))
    correction = solve_triangular(L.T, Q)
    return np.concatenate(rows), correction, Q.T @ L.T


def _match_c3(grid, pairs, widths):
    """Tensor-product projections commute. Applying one in each direction
    preserves all mixed partials at a four-way corner without iteration."""
    if any(s.weights is not None for row in grid for s in row):
        raise ValueError("C3 requires polynomial patches without rational weights")
    for (i, j), sa, (k, l), sb in pairs:
        a, b = grid[i][j], grid[k][l]
        along = _along(sa)
        ka, da, _ = a._axis(along)
        kb, db, _ = b._axis(along)
        if da != db or not np.array_equal(ka, kb):
            raise ValueError("C3 requires identical degrees and knot vectors along each shared edge")
        if _reversed(a, sa, b, sb):
            raise ValueError("C3 requires matching parameter directions along each shared edge")

    P = np.concatenate([np.concatenate([s.poles for s in row], axis=1) for row in grid], axis=0)
    axes = ([row[0] for row in grid], grid[0])
    for dim, strip in enumerate(axes):
        if len(strip) < 2:
            continue
        take, left, right = _c3_strip(strip, "uv"[dim], widths[dim])
        V = np.swapaxes(P, 0, dim)
        X = V[take].reshape(len(take), -1)
        V[take] -= (left @ (right @ (X - X[0]))).reshape(len(take), *V.shape[1:])
    u, v = [np.cumsum([p.poles.shape[i] for p in strip])[:-1] for i, strip in enumerate(axes)]
    return [part for row in np.split(P, u) for part in np.split(row, v, axis=1)]


def _check_c3_orientation(old, new, index):
    """Reject sampled folds and collapses inside a patch. A C3 join can
    be perfect and the sewn shell valid even with a folded interior."""
    u = _span_grid(old.breaks("u"), 2 * old.udeg)
    v = _span_grid(old.breaks("v"), 2 * old.vdeg)

    def area(s):
        return np.cross(s.derivative(u, v, 1, 0), s.derivative(u, v, 0, 1))

    before = area(old)
    if np.any(np.any(before != 0, axis=-1) & (np.sum(before * area(new), axis=-1) <= 0)):
        raise ValueError(f"C3 reverses or collapses a tangent frame on patch {index}. "
                         "Check parameter widths or use G2.")


def _enrich_c3(grid, max_poles, *, insert=False):
    """Elevate by one up to quintic, or bisect spans. Both operations
    preserve the unedited surface and add one pole per distinct span.
    The same basis along each seam gives the same decision on both sides."""
    active = len(grid) > 1, len(grid[0]) > 1
    changed = False
    result = []
    for row in grid:
        out = []
        for s in row:
            # A simple knot has continuity C^(degree - 1). Do not add
            # another C2 break to a cubic patch.
            axes = [axis for i, (axis, degree) in enumerate(zip("uv", (s.udeg, s.vdeg)))
                    if active[i] and (degree >= 4 if insert else degree < 5)
                    and _refined_count(s, axis) <= max_poles]
            if not axes:
                out.append(s)
                continue
            changed = True
            if insert:
                out.append(refine(s, "both" if len(axes) == 2 else axes[0]))
            else:
                g = s.geom.Copy()
                g.IncreaseDegree(s.udeg + ("u" in axes), s.vdeg + ("v" in axes))
                out.append(s._copy_ranges(S.Surface.from_geom(g)))
        result.append(out)
    return result if changed else None


def match_all(grid, continuity="G2", tol=None, max_poles=48, check=None, max_it=30, *,
              c3_widths=None, max_move=None, c3_refine=0):
    """Make a regular grid of patches continuous across every interior edge
    at once. `grid[i][j]` is a Surface; patch (i, j)'s u = 1 edge is patch
    (i + 1, j)'s u = 0 edge, its v = 1 edge patch (i, j + 1)'s v = 0 edge
    (parameter directions agree across the grid). Positions of the poles of
    both sides of an edge move together (the least total L2 displacement),
    corner poles are shared by the two or four edges that meet there, so the
    twist at a vertex of valence 4 is solved for with everything else.

    Supported: rectangular grids of any size, valence-4 interior vertices
    (and valence 3 / 2 on the outer boundary). Not supported: extraordinary
    vertices (valence 3, 5, ...: a G2 patchwork there needs a different
    patch layout, not a solution of these equations), periodic patches,
    T-junctions. Patches are refined together (every patch halves its spans)
    until the measured gaps are inside `tol`.

    For C3, local unit intervals represent equal steps by default. For
    unequal splits give c3_widths=(u_widths, v_widths), one positive global
    parameter width per row and column, respectively. For example, for a
    65-row fit_panel_grid split at row 5, pass ([5, 59], [1]).
    c3_widths="auto" estimates the ratios from the transverse speeds.
    The result reports c3Widths normalized to the widest strip per axis.
    Use only on aligned polynomial grids with common knots along each
    edge. The four pole rows each side of a join are projected together
    onto equal derivatives through third order. With max_move (C3 only),
    bound the displacement everywhere by the largest pole displacement.
    Retry on exactly elevated input patches up to degree five. Then
    c3_refine permits that many rounds of exact span halving in joining
    directions of degree four or higher. Both steps respect max_poles.
    Raise ValueError if the bound cannot be met. Outer boundaries can
    move within that budget. The sewn edges
    are checked against the Class A+ continuity limits. A sampled reversal
    or collapse of a patch's tangent frame raises ValueError.

    Returns {"surfaces": grid of new Surfaces, "moved", "before"/"after":
    {"edges": [{"between", "G0", "G1", "G2"}], "worst": {...}}, "ok",
    "occt": {"before", "after"}, "seconds", ...}. Each newly opened seam
    fails the edit and is listed with patch indices and axis in "openedSeams"."""
    t0 = time.perf_counter()
    tol = _tol(tol)
    level = 3 if continuity == "C3" else _level(continuity)
    if isinstance(c3_refine, bool) or not isinstance(c3_refine, (int, np.integer)) or c3_refine < 0:
        raise ValueError("c3_refine must be a nonnegative integer")
    if c3_refine and (level != 3 or max_move is None):
        raise ValueError("c3_refine requires C3 and max_move")
    if max_move is not None:
        if level != 3 or not np.isfinite(max_move) or max_move <= 0:
            raise ValueError("match_all max_move needs C3 and a finite positive movement budget")
    if len(grid) == 0 or len(grid[0]) == 0 or len(grid) * len(grid[0]) == 1:
        raise ValueError("match_all needs at least two patches")
    ni, nj = len(grid), len(grid[0])
    if any(len(r) != nj for r in grid):
        raise ValueError("match_all: grid must be rectangular")
    widths = (np.ones(ni), np.ones(nj))
    if level == 3 and isinstance(c3_widths, str) and c3_widths == "auto":
        c3_widths = _infer_c3_widths(grid)
    if c3_widths is not None:
        if level != 3 or not isinstance(c3_widths, (list, tuple)) or len(c3_widths) != 2:
            raise ValueError("c3_widths requires C3 and a pair of width sequences")
        for h, values in zip(widths, c3_widths):
            values = np.asarray(values, float)
            if values.shape != h.shape or not np.all(np.isfinite(values) & (values > 0)):
                raise ValueError("c3_widths needs one finite positive width per row and column")
            h[:] = values / values.max()
            if np.any(h**3 == 0):
                raise ValueError("c3_widths spans too wide a range for third derivatives")
    flat0 = [grid[i][j] for i in range(ni) for j in range(nj)]
    for p in flat0:
        _check_side(p, "u0")
    pairs = [((i, j), "u1", (i + 1, j), "u0") for i in range(ni - 1) for j in range(nj)] + \
            [((i, j), "v1", (i, j + 1), "v0") for i in range(ni) for j in range(nj - 1)]

    def measure(G):
        rows = []
        for (p, sp, q, sq) in pairs:
            m = _measure_pair(G[p[0]][p[1]], sp, G[q[0]][q[1]], sq)
            rows.append({"between": [list(p), list(q)], **m})
        worst = {k: max(r[k] for r in rows) for k in ("G0", "G1", "G2")}
        return {"edges": rows, "worst": worst}

    index = {(i, j): i * nj + j for i in range(ni) for j in range(nj)}

    def solve(cur, patches):
        if level == 3:
            return _match_c3(cur, pairs, widths), {"iterations": 1}
        edges = []
        free = [np.zeros(p.poles.shape[:2], bool) for p in patches]
        for (p, sp, q, sq) in pairs:
            A, B = cur[p[0]][p[1]], cur[q[0]][q[1]]
            rev = _reversed(A, sp, B, sq)
            s, t = _collocation(A, sp, level), _collocation(B, sq, level)
            s = np.union1d(s, 1.0 - t if rev else t)
            pts = _edge_partial(A, sp, s, 0, 0)
            edges.append({"a": (index[p], sp), "b": (index[q], sq), "s": s, "tb": 1.0 - s if rev else s,
                          "level": level, "L": float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())})
            for idx, sd in ((index[p], sp), (index[q], sq)):
                free[idx] |= _Side.free_rows(_Shim(patches[idx], sd), level + 1)
        return _newton(patches, edges, free, level, max_it=max_it)

    before = measure(grid)
    cur = [list(r) for r in grid]
    refined = 0
    elevations = 0
    while True:
        patches = [cur[i][j] for i in range(ni) for j in range(nj)]
        newP, info = solve(cur, patches)
        if max_move is not None:
            # The B-spline basis is nonnegative and sums to one. Compare
            # to the original in the same basis, never to a previous edit.
            bound = max(float(np.linalg.norm(P - s.poles, axis=2).max()) for s, P in zip(patches, newP))
            if bound > max_move:
                elevated = _enrich_c3(cur, max_poles) if not refined else None
                if elevated is not None:
                    cur = elevated
                    elevations += 1
                    continue
                if refined < c3_refine:
                    finer = _enrich_c3(cur, max_poles, insert=True)
                    if finer is not None:
                        cur = finer
                        refined += 1
                        continue
                raise ValueError(f"C3 cannot certify max_move={max_move:g} mm. The last pole bound "
                                 f"was {bound:.6g} mm. Check widths and the pole limit.")
        new = [p.with_poles(P) for p, P in zip(patches, newP)]
        if level == 3:
            for ij, k in index.items():
                _check_c3_orientation(patches[k], new[k], ij)
        G = [[new[index[(i, j)]] for j in range(nj)] for i in range(ni)]
        after = measure(G)
        good = _within(after["worst"], level, tol)
        if good or level == 3 or any(_refined_count(p, axis) > max_poles for p in patches for axis in ("u", "v")):
            break
        cur = [[refine(cur[i][j]) for j in range(nj)] for i in range(ni)]
        refined += 1
    moved = [_moved(patches[k], new[k]) for k in range(len(new))]
    opened = [{"patch": [i, j], "axis": axis} for (i, j), k in index.items()
              for axis in S._opened_seams(flat0[k], new[k])]
    res = {"kind": "match_all", "continuity": continuity, "surfaces": G, "surface": G,
           "moved": {"max": max(m["max"] for m in moved), "rms": float(np.sqrt(np.mean([m["rms"] ** 2 for m in moved]))),
                     "max_pole": None, "per_patch": moved},
           "before": before, "after": after, "ok": bool(good and not opened), "openedSeams": opened,
           "tol": tol, "iterations": info["iterations"],
           "refined": refined}
    res["occt"] = {"before": _occt(*flat0, tol=max(tol["g0"], 1.5 * before["worst"]["G0"])),
                   "after": _occt(*[G[i][j] for i in range(ni) for j in range(nj)], tol=tol["g0"])}
    if level == 3:
        from . import classa
        gate = classa.check(S.sew(new, tol=tol["g0"]), target="A+", faces=False, samples=64)
        res["moved"]["max_pole"] = max(m["max_pole"] for m in moved)
        res["elevations"] = elevations
        if max_move is not None:
            res["maxMove"] = float(max_move)
        res["c3Widths"] = [h.tolist() for h in widths]
        res["joinCheck"] = gate
        res["ok"] = bool(res["ok"] and gate["pass"] and gate["counts"]["graded"] == len(pairs))
    res["seconds"] = time.perf_counter() - t0
    return _finish(res, check)


# ---- fair -------------------------------------------------------------------

def _grid_jets(s, u, v):
    """Dense jets {name: (nu, nv, 3)} of a Surface on the grid u x v, up to
    second order. The quotient rule matters even for quadratic NURBS."""
    return {name: s.derivative(u, v, du, dv) for name, du, dv in _JETS}


def curvature_variation(s, n=(61, 61)):
    """How much the curvature of a surface varies: the rms and the max of
    |grad H|, the surface gradient of the mean curvature H (1/mm^2), over
    an n grid; and the isophote bend, the rms second derivative along arc
    length of n.L for three light directions (the mean normal and two
    tilted 45 degrees across it), 1/mm^2: a wobble that shows in a
    reflection raises both. Rows of the grid at the sides are included
    unless an entire edge collapses to a point (e.g. a sphere's pole)."""
    def axis_grid(net, count):
        # A collapsed edge has no inverse metric. Keep the sample count
        # and use the first interior row on this side.
        low, high = (int(np.all(edge == edge[0])) for edge in (net[0], net[-1]))
        return np.linspace(0, 1, count + low + high)[low:low + count]

    u, v = axis_grid(s.poles, n[0]), axis_grid(s.poles.swapaxes(0, 1), n[1])
    j = _grid_jets(s, u, v)
    sh = (n[0] * n[1], 3)
    au, av = j["u"].reshape(sh), j["v"].reshape(sh)
    E, F, G = (au * au).sum(1), (au * av).sum(1), (av * av).sum(1)
    cross = np.cross(au, av)
    det = (cross * cross).sum(1)
    if not np.all(det > 0):
        raise ValueError("curvature_variation: a singular parameter point has no surface normal")
    nn = cross / np.sqrt(det)[:, None]
    L, M, N = (nn * j["uu"].reshape(sh)).sum(1), (nn * j["uv"].reshape(sh)).sum(1), (nn * j["vv"].reshape(sh)).sum(1)
    H = ((E * N - 2 * F * M + G * L) / (2 * det)).reshape(n)
    Hu, Hv = np.gradient(H, u, axis=0).ravel(), np.gradient(H, v, axis=1).ravel()
    grad2 = (G * Hu * Hu - 2 * F * Hu * Hv + E * Hv * Hv) / det
    g = np.sqrt(np.maximum(grad2, 0.0))
    nm = nn.mean(0)
    nm /= np.linalg.norm(nm)
    a1 = np.cross(nm, [1.0, 0, 0] if abs(nm[0]) < 0.9 else [0, 1.0, 0])
    a1 /= np.linalg.norm(a1)
    a2 = np.cross(nm, a1)
    lights = [nm, (nm + a1) / np.sqrt(2), (nm + a2) / np.sqrt(2)]
    bend = []
    for Ld in lights:
        f = (nn @ Ld).reshape(n)
        for ax, speed, par in ((0, E, u), (1, G, v)):
            # Apply d/ds = (1 / |dX/dt|) d/dt twice. On a rational arc
            # the speed varies even when the curvature is constant.
            ds = np.sqrt(speed).reshape(n)
            fs = np.gradient(f, par, axis=ax) / ds
            bend.append((np.gradient(fs, par, axis=ax) / ds).ravel())
    bend = np.concatenate(bend)
    return {"rms": float(np.sqrt((g ** 2).mean())), "max": float(g.max()),
            "isophote_bend": float(np.sqrt((bend ** 2).mean()))}


def _net_normals(P):
    """Unit normals of a control net at its poles (central differences)."""
    n = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    return n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-300)


def _band_qp(A, g0, delta, maxit=200, tol=1e-9):
    """min 1/2 d'Ad + g0'd subject to |d_i| <= delta: projected Newton
    (Bertsekas 1982): at each step the poles held at a bound whose gradient
    pushes outward stay, the rest take a Newton step, and the step is
    projected back into the box and backtracked until the energy falls.
    Finite and monotone for a convex A. Returns d and the iteration count."""
    from scipy import sparse
    from scipy.sparse.linalg import splu
    n = len(g0)
    d = np.zeros(n)
    # A short knot span can make its diagonal many orders of magnitude
    # larger than the rest. Measure projected steps in mm per pole, so
    # that a large stiffness cannot satisfy the stopping test on its own.
    scale = A.diagonal()
    if not scale.any():               # no available direction changes the energy
        return d, 0
    scale[scale == 0] = scale.mean()
    it = 0
    for it in range(1, maxit + 1):
        g = A @ d + g0
        p = -g / scale
        err = np.abs(d - np.clip(d + p, -delta, delta)).max()
        eps = min(1e-3 * delta, err)
        act = ((d >= delta - eps) & (g < 0)) | ((d <= -delta + eps) & (g > 0))
        fr = ~act
        if fr.any():
            Aff = (A[fr][:, fr] + sparse.diags(1e-9 * scale[fr])).tocsc()
            p[fr] = -splu(Aff).solve(g[fr])
        if np.abs(d - np.clip(d + p, -delta, delta)).max() < tol * delta:
            break
        a = 1.0
        for _ in range(40):
            dn = np.clip(d + a * p, -delta, delta)
            # Evaluate the difference directly to retain small gains.
            step = dn - d
            if step @ (0.5 * (A @ step) + g) <= 1e-4 * (g @ step):
                break
            a *= 0.5
        d = dn
    return d, it


def _jerk_energy(s, su, sv):
    """Measure squared derivatives before summing. Forming P' E P directly
    loses the small residual of a nearly flat patch on graded spans."""
    u, wu = s.quadrature("u")
    v, wv = s.quadrature("v")
    energy = 0.0
    for du, dv, c in ((3, 0, 1), (2, 1, 3), (1, 2, 3), (0, 3, 1)):
        jet = s.derivative(u, v, du, dv) / (su ** du * sv ** dv)
        energy += c * (wu @ (jet * jet).sum(2) @ wv)
    return float(su * sv * energy)


def fair(s, max_move, hold_edges="G2", region=None, neighbours=None, tol=None, check=None):
    """Remove wobble: the surface of least variation of curvature that no
    point of `s` is further than `max_move` mm from.

    The variation of curvature is the jerk energy of the surface
    (`s.energy("jerk")`: the integral of the squared third
    derivatives, in real lengths). The poles move along their control-net
    normals, each by at most `max_move` (a tangential slide only re-
    parametrises). Since the fixed rational basis is nonnegative and sums
    to one, the surface cannot move further than `max_move` anywhere: the bound is
    certified, not sampled. Within that box the energy is minimised exactly
    (a convex quadratic program, `_band_qp`), so the band is spent where it
    buys the most: a ripple the size of the band is taken out whole, and a
    band larger than the ripple flattens the shape's own curvature
    variation too, so give the ripple's amplitude, not more.

    `hold_edges`: "G0", "G1", "G2" (1, 2, 3 pole rows from every side stay
    exactly, so the edges keep the continuity they had with their
    neighbours), a dict by side, or None. `region`: (u0, u1, v0, v1), only
    poles whose Greville parameter lies inside move. `neighbours`:
    {side: (b, side_b)} reports each edge's continuity with b before and
    after (unchanged by construction; measured).

    Returns the common result dict; "before" / "after" hold
    `curvature_variation` (rms and max of |grad H|, isophote_bend) and the
    jerk "energy"; "reduction" their ratios; "bound": {"max_move",
    "grid_max" (the measured displacement), "pole_max" (the certified
    one), "at_bound" (poles held at the bound), "iterations"}. Opening
    a closed seam returns the edited surface with `ok=False`."""
    t0 = time.perf_counter()
    if max_move is None or not max_move > 0:
        raise ValueError("fair: max_move (mm) is the tolerance on how far a point may move; give it")
    _check_side(s, "u0")
    nu, nv, _ = s.poles.shape
    rows, free = _hold_masks(s, hold_edges)
    if region is not None:
        gu, gv = s.greville("u"), s.greville("v")
        free &= ((gu >= region[0]) & (gu <= region[1]))[:, None] & ((gv >= region[2]) & (gv <= region[3]))[None, :]
    fi = np.nonzero(free.ravel())[0]
    if not len(fi):
        raise ValueError("fair: nothing is free to move (hold_edges / region leave no poles)")
    from scipy import sparse
    su, sv = _lengths(s)
    Em = s.energy("jerk", su, sv)
    X0 = s.poles.reshape(-1, 3)
    n = _net_normals(s.poles).reshape(-1, 3)
    A = sum(sparse.diags(n[:, c]) @ Em @ sparse.diags(n[:, c]) for c in range(3)).tocsr()
    g = sum(n[:, c] * (Em @ X0[:, c]) for c in range(3))
    d, iters = _band_qp(A[fi][:, fi].tocsr(), g[fi], float(max_move))
    D = np.zeros(len(X0))
    D[fi] = d
    new = s.with_poles(s.poles + (n * D[:, None]).reshape(nu, nv, 3))
    before = dict(curvature_variation(s), energy=_jerk_energy(s, su, sv))
    after = dict(curvature_variation(new), energy=_jerk_energy(new, su, sv))
    mv = _moved(s, new)
    bound = {"max_move": float(max_move), "grid_max": mv["max"], "pole_max": float(np.abs(d).max()),
             "at_bound": int((np.abs(d) >= (1 - 1e-6) * max_move).sum()), "iterations": iters}
    edges = None
    if neighbours:
        edges = {}
        for sd, (b, sb) in neighbours.items():
            r = _ref(b, sb, s, sd)
            edges[sd] = {"before": _measure_ref(s, sd, r), "after": _measure_ref(new, sd, r)}
        before["edges"] = {k: v["before"] for k, v in edges.items()}
        after["edges"] = {k: v["after"] for k, v in edges.items()}
    opened = S._opened_seams(s, new)
    ok = not opened and bound["pole_max"] <= max_move * (1 + 1e-9) and after["energy"] <= before["energy"] * (1 + 1e-9)
    if edges:
        t = _tol(tol)
        for v in edges.values():
            ok = ok and all(v["after"][k] <= max(v["before"][k], t[kk]) * (1 + 1e-6) + 1e-12
                            for k, kk in (("G0", "g0"), ("G1", "g1"), ("G2", "g2")))
    ratio = lambda k: before[k] / max(after[k], 1e-300)       # noqa: E731
    res = {"kind": "fair", "surface": new, "moved": mv, "before": before, "after": after, "ok": bool(ok),
           "bound": bound, "held": rows, "openedSeams": opened,
           "reduction": {"rms": ratio("rms"), "max": ratio("max"), "isophote_bend": ratio("isophote_bend"),
                         "energy": ratio("energy")},
           "seconds": time.perf_counter() - t0}
    return _finish(res, check)


# ---- move -------------------------------------------------------------------

def locate(s, xyz, n=33, iterations=25):
    """The parameters (u, v) of the point of surface `s` nearest xyz."""
    xyz = np.asarray(xyz, float)
    u, v = np.linspace(0, 1, n), np.linspace(0, 1, n)
    if not s.uniform:
        # A narrow span can hold a whole feature between grid points.
        u = np.union1d(u, s.greville("u"))
        v = np.union1d(v, s.greville("v"))
    X = s(u, v)
    k = np.unravel_index(np.argmin(((X - xyz) ** 2).sum(-1)), X.shape[:2])
    p = np.array([u[k[0]], v[k[1]]])
    for _ in range(iterations):
        j = _grid_jets(s, p[:1], p[1:])
        f = j["P"][0, 0] - xyz
        a, b = j["u"][0, 0], j["v"][0, 0]
        Jm = np.stack([a, b], 1)
        H = Jm.T @ Jm + np.array([[f @ j["uu"][0, 0], f @ j["uv"][0, 0]], [f @ j["uv"][0, 0], f @ j["vv"][0, 0]]])
        # Even a flat, heavily weighted patch can have an indefinite
        # distance Hessian. Fall back to the tangent plane in that case.
        if H[0, 0] > 0 and np.linalg.det(H) > 0:
            step = np.linalg.solve(H, Jm.T @ f)
        else:
            step = np.linalg.lstsq(Jm, f, rcond=None)[0]
        pn = np.clip(p - step, 0.0, 1.0)
        # A step across a short span may overshoot the minimum.
        while np.abs(pn - p).max() >= 1e-14:
            fn = s(*pn)[0, 0] - xyz
            if fn @ fn < f @ f:
                break
            pn = (p + pn) / 2
        if np.abs(pn - p).max() < 1e-14:
            break
        p = pn
    return float(p[0]), float(p[1])


def move(s, targets, hold="G2", keep=(), energy="bending", neighbours=None, tol=None, check=None):
    """Pull points of a surface to new places, exactly, and leave the rest
    as fair as it was. `targets`: [(where, xyz)], where a (u, v) pair or an
    xyz point on the surface (found by `locate`); the surface passes through
    each xyz afterwards. `hold`: "G0", "G1", "G2", a dict by side or None:
    the pole rows (1, 2, 3) that stay exactly, so the edges keep the
    continuity they had. `keep`: [(u, v)] more points that must not move.
    `energy`: as `surfacing.edit` ("bending" the thin plate, "jerk" the
    least variation of curvature). `neighbours` as in `fair`. Built on
    `surfacing.edit` (the minimal-energy displacement field through the
    handles). Returns the common result dict plus "miss" (largest distance
    of a target from the surface, mm) and "targets" (the (u, v) used).
    Opening a closed seam returns the edited surface with `ok=False`."""
    t0 = time.perf_counter()
    _check_side(s, "u0")
    tol = _tol(tol)
    rows, _ = _hold_masks(s, hold)
    moves, uvs = [], []
    for where, xyz in targets:
        w = np.asarray(where, float)
        u, v = (float(w[0]), float(w[1])) if w.shape == (2,) else locate(s, w)
        uvs.append((u, v))
        moves.append((u, v, np.asarray(xyz, float) - s(np.array([u]), np.array([v]))[0, 0]))
    new = S.edit(s, moves, hold=list(keep), freeze=rows, energy=energy)
    miss = max(float(np.linalg.norm(new(np.array([u]), np.array([v]))[0, 0] - np.asarray(x, float)))
               for (u, v), (_, x) in zip(uvs, targets))
    before, after = {}, {}
    if neighbours:
        for sd, (b, sb) in neighbours.items():
            r = _ref(b, sb, s, sd)
            before[sd], after[sd] = _measure_ref(s, sd, r), _measure_ref(new, sd, r)
    unchanged = all(np.array_equal(_fwd(new.poles, sd)[:r], _fwd(s.poles, sd)[:r]) for sd, r in rows.items())
    ok = not new.fit["openedSeams"] and max(miss, new.fit["handleError"]) <= tol["g0"] * 1e-3 and unchanged
    for sd in before:
        ok = ok and all(after[sd][k] <= before[sd][k] * (1 + 1e-9) + 1e-12 for k in ("G0", "G1", "G2"))
    res = {"kind": "move", "surface": new, "moved": _moved(s, new), "before": before, "after": after, "ok": bool(ok),
           "miss": miss, "targets": uvs, "held": rows, "rows_unchanged": bool(unchanged), **new.fit,
           "seconds": time.perf_counter() - t0}
    return _finish(res, check)


# ---- blend ------------------------------------------------------------------

def blend(a, b, continuity="G2", tol=None, check=None, **kw):
    """`surfacing.blend` across a gap, with both joins measured on the real
    sewn faces. `a`, `b`: (face, edge) as in `surfacing.blend`. Returns the
    common result dict; "surface" is the blend, "after" the worst G0 / G1 /
    G2 of its two joins (OpenCascade's `edge_continuity`), "moved" None."""
    t0 = time.perf_counter()
    tol = _tol(tol)
    sf = S.blend(a, b, continuity=continuity, **kw)
    cs = (continuity, continuity) if isinstance(continuity, str) else tuple(continuity)
    after = _occt(a[0], sf, b[0], tol=tol["g0"])
    lv = max(_LEVEL[c] for c in cs)
    ok = bool(after and _within(after, lv, tol))
    res = {"kind": "blend", "continuity": continuity, "surface": sf, "moved": None, "before": None,
           "after": after, "ok": ok, "tol": tol, "fit": dict(sf.fit), "seconds": time.perf_counter() - t0}
    return _finish(res, check)
