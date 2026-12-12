"""Primary surface families of a lumpy generated mesh: which parts are planes,
cylinders, cones, spheres, tori, surfaces of revolution, extrusions, and which
are freeform, decided by model selection and not by a residual threshold.

Why not a threshold. A generated mesh is off its intended surface by lumps,
smooth displacements of 0.15-0.9 mm RMS whose wavelength (10-14 mm) is long
enough that a plane fitted to a 100 mm face is "slightly curved" at every
level. "Residual below x" has no right x: it is 0.1 mm on a mild mesh and
0.6 on a rough one. Here the residual is read against the measured lumps.

Method (as landed):

1. Sampling. An area-weighted random sample of the faces (about 20 000;
   density independent of the triangulation) with normals smoothed over the
   lump scale. All the search runs on the sample; the labels are carried back
   to every face at the end.
2. Proposals and extraction: a localized RANSAC in the spirit of Schnabel,
   Wahl and Klein 2007 (patches seeded at random samples; plane from PCA,
   cylinder / cone / sphere / torus from the covariance of the patch normals,
   scored by truncated inlier support, refined by geometric least squares on
   the largest connected inlier set, extracted greedily). The tolerance is
   2.5 sigma, sigma being the lump RMS (below).
3. Labelling: PEARL-style (Isack and Boykov 2012): the extracted models plus a
   freeform label are assigned to samples by minimising truncated squared
   distance / sigma^2 plus a boundary cost (iterated conditional modes over the
   k-nearest-neighbour graph), models refitted, repeated. The boundary cost is
   the cost of coding one boundary step among k neighbours spread over the
   edges that step cuts, 2 ln(k) / k per cut edge, and is cheaper along
   `lines` (feature polylines), which snaps boundaries onto them.
4. Model selection per region (the criterion): chi^2 + k ln(n_eff), the BIC,
   with chi^2 = n_eff * mean(d^2) / sigma^2 and n_eff = area / (pi l^2) the
   number of independent samples of a lump field with Gaussian correlation
   exp(-h^2 / l^2) (l is measured from the residual variogram, not the vertex
   count). Candidates: plane (3 parameters), sphere (4), cylinder (5), cone
   (6), torus (7), revolution about an axis (4 + B-spline profile
   coefficients) and extrusion (2 + profile), freeform height field of degree
   2-4 (k = 2 + terms). The axes of revolution/extrusion come from the
   eigenvectors of the line-geometry linear-complex matrix of the normals
   (Pottmann and Wallner 2001, kinematic surfaces) and from `symmetry`.
   A region is freeform when even the best model has more than the lumps left:
   (chi^2 - n_eff) / sqrt(n_eff) above the universal threshold
   sqrt(2 ln n_eff) (Donoho and Johnstone 1994).
5. Merging: adjacent regions are merged into one revolution (every region with
   the axis of a symmetry or of the global complex-eigenvector) or into one
   freeform patch when the merged model has a lower total criterion.
6. sigma and l: if `noise` is None they start from a guess in the object size
   and are re-measured from the residuals of the selected non-freeform
   regions (sill and range of a Gaussian variogram fitted to the signed
   residuals) and the whole is iterated until they stop moving. `sigma` of the
   result is always the measurement; `noise`, if given, is only the sigma used
   to select models.

Assumed, not measured: the lump field is stationary with Gaussian
correlation; the initial guess of sigma/l only starts the iteration (the
test starts it 3x too high and 3x too low). Checked against
`loadpath.benchmarks.generated` (forms mouse, bottle, remote; levels mild,
typical, rough): tests/test_families.py.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, sparse
from scipy.interpolate import BSpline
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

KINDS = ("plane", "cylinder", "cone", "sphere", "torus", "revolution", "extrusion", "freeform")
CAP = 2.5          # truncation of the labelling cost, in sigma: a sample farther than this is not on the model
# fraction of the variance kept by a Gaussian truncated at +-CAP sigma (to undo the truncation in sigma)
_TRUNC = 1.0 - 2 * CAP * np.exp(-CAP * CAP / 2) / np.sqrt(2 * np.pi) / (2 * 0.5 * (1 + __import__("math").erf(CAP / np.sqrt(2))) - 1)


# ---------------------------------------------------------------- results

@dataclass
class Region:
    kind: str
    params: dict
    faces: np.ndarray
    rms: float
    area: float


@dataclass
class Families:
    labels: np.ndarray
    regions: list
    sigma: float
    ell: float = float("nan")
    sigma_used: float = float("nan")
    info: dict = field(default_factory=dict)

    def project(self, points, region_index):
        """Closest points on the ideal surface of the region (the points
        themselves for a freeform region)."""
        P = np.asarray(points, float)
        prim = self.info.get("prims", {}).get(region_index)
        if prim is None or self.regions[region_index].kind == "freeform":
            return P.copy()
        return prim.closest(P)


# ---------------------------------------------------------------- geometry

def _unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-300)


def _frame(a):
    a = _unit(a)
    h = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    u = _unit(np.cross(a, h))
    return u, np.cross(a, u)


def _tilt(a0, ab):
    u, v = _frame(a0)
    return _unit(a0 + ab[0] * u + ab[1] * v)


def _poly_closest(prof, Q):
    """Closest points of 2-D points Q on a polyline prof (m, 2)."""
    tree = cKDTree(prof)
    _, i = tree.query(Q)
    m = len(prof)
    best = prof[i].copy()
    bd = np.linalg.norm(Q - best, axis=1)
    for j0, j1 in ((i - 1, i), (i, i + 1)):
        ok = (j0 >= 0) & (j1 < m)
        a = prof[np.clip(j0, 0, m - 1)]
        b = prof[np.clip(j1, 0, m - 1)]
        ab = b - a
        t = np.clip(((Q - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-300), 0, 1)
        c = a + t[:, None] * ab
        d = np.linalg.norm(Q - c, axis=1)
        sel = ok & (d < bd)
        best[sel] = c[sel]
        bd[sel] = d[sel]
    return best


NPAR = dict(plane=3, sphere=4, cylinder=5, cone=6, torus=7)


class Prim:
    """An ideal surface: kind and parameters, with closest()."""

    def __init__(self, kind, k=None, **p):
        self.kind, self.p = kind, p
        self.k = k if k is not None else NPAR.get(kind, 0)

    def _axial(self, P):
        c, a = self.p["c"], self.p["a"]
        v = P - c
        t = v @ a
        q = v - t[:, None] * a
        rho = np.linalg.norm(q, axis=1)
        e = q / np.maximum(rho, 1e-12)[:, None]
        if (rho < 1e-9).any():  # on the axis: any radial direction
            u, _ = _frame(a)
            e[rho < 1e-9] = u
        return c, a, t, rho, e

    def closest(self, P):
        P = np.asarray(P, float)
        k, p = self.kind, self.p
        if k == "plane":
            return P - ((P - p["c"]) @ p["n"])[:, None] * p["n"]
        if k == "sphere":
            v = P - p["c"]
            return p["c"] + p["r"] * v / np.maximum(np.linalg.norm(v, axis=1), 1e-12)[:, None]
        if k == "extrusion":
            d, e1, e2 = p["d"], p["e1"], p["e2"]
            v = P - p["c"]
            Q = _poly_closest(p["prof"], np.stack([v @ e1, v @ e2], 1))
            return p["c"] + (v @ d)[:, None] * d + Q[:, 0:1] * e1 + Q[:, 1:2] * e2
        if k == "freeform":
            return P
        c, a, t, rho, e = self._axial(P)
        if k == "cylinder":
            return c + t[:, None] * a + p["r"] * e
        if k == "cone":
            ca, sa = np.cos(p["alpha"]), np.sin(p["alpha"])
            s = np.maximum(t * ca + rho * sa, 0)
            return c + (s * ca)[:, None] * a + (s * sa)[:, None] * e
        if k == "torus":
            tube = c + p["R"] * e
            w = P - tube
            return tube + p["r"] * w / np.maximum(np.linalg.norm(w, axis=1), 1e-12)[:, None]
        if k == "revolution":
            Q = _poly_closest(p["prof"], np.stack([t, rho], 1))
            return c + Q[:, 0:1] * a + Q[:, 1:2] * e
        if k == "extrusion":
            d, e1, e2 = p["d"], p["e1"], p["e2"]
            v = P - p["c"]
            Q = _poly_closest(p["prof"], np.stack([v @ e1, v @ e2], 1))
            return p["c"] + (v @ d)[:, None] * d + Q[:, 0:1] * e1 + Q[:, 1:2] * e2
        if k == "freeform":
            return P
        raise ValueError(k)

    def dist(self, P):
        return np.linalg.norm(P - self.closest(P), axis=1)

    def public(self):
        out = {}
        for key, v in self.p.items():
            out[key] = np.asarray(v).copy() if isinstance(v, np.ndarray) else v
        return out


# ---------------------------------------------------------------- fitting

def _lsq(fun, x0, sigma):
    r = optimize.least_squares(fun, x0, loss="soft_l1", f_scale=max(sigma, 1e-6), max_nfev=40)
    return r.x


def fit_plane(P):
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    return Prim("plane", c=c, n=vt[2])


def fit_sphere(P, sigma, x0=None):
    if x0 is None:
        A = np.c_[2 * P, np.ones(len(P))]
        sol = np.linalg.lstsq(A, (P * P).sum(1), rcond=None)[0]
        c = sol[:3]
        r = np.sqrt(max(sol[3] + c @ c, 1e-12))
        x0 = np.r_[c, r]
    x = _lsq(lambda x: np.linalg.norm(P - x[:3], axis=1) - x[3], x0, sigma)
    return Prim("sphere", c=x[:3], r=abs(x[3]))


def _circle(q):
    A = np.c_[2 * q, np.ones(len(q))]
    sol = np.linalg.lstsq(A, (q * q).sum(1), rcond=None)[0]
    return sol[:2], np.sqrt(max(sol[2] + sol[:2] @ sol[:2], 1e-12))


def init_cylinder(P, N):
    C = N.T @ N / len(N)
    w, V = np.linalg.eigh(C)
    a = V[:, 0]
    u, v = _frame(a)
    q = np.c_[(P - P.mean(0)) @ u, (P - P.mean(0)) @ v]
    cc, r = _circle(q)
    c = P.mean(0) + cc[0] * u + cc[1] * v
    return Prim("cylinder", c=c, a=a, r=r)


def fit_cylinder(P, sigma, prim0):
    a0, c0 = prim0.p["a"], prim0.p["c"]
    u, v = _frame(a0)

    def res(x):
        a = _tilt(a0, x[2:4])
        c = c0 + x[0] * u + x[1] * v
        d = P - c
        return np.linalg.norm(d - (d @ a)[:, None] * a, axis=1) - x[4]
    x = _lsq(res, np.r_[0, 0, 0, 0, prim0.p["r"]], sigma)
    return Prim("cylinder", c=c0 + x[0] * u + x[1] * v, a=_tilt(a0, x[2:4]), r=abs(x[4]))


def init_cone(P, N):
    Nc = N - N.mean(0)
    w, V = np.linalg.eigh(Nc.T @ Nc)
    a = V[:, 0]
    s = np.clip(abs((N @ a).mean()), 0, 0.999)
    alpha = np.arcsin(s)
    # apex: least squares intersection of the tangent planes
    A = N.T @ N + 1e-9 * np.eye(3)
    apex = np.linalg.solve(A, (N * (N * P).sum(1)[:, None]).sum(0))
    if ((P - apex) @ a).mean() < 0:
        a = -a
    return Prim("cone", c=apex, a=a, alpha=alpha)


def fit_cone(P, sigma, prim0):
    a0, c0 = prim0.p["a"], prim0.p["c"]

    def res(x):
        a = _tilt(a0, x[3:5])
        d = P - (c0 + x[:3])
        t = d @ a
        rho = np.linalg.norm(d - t[:, None] * a, axis=1)
        al = x[5]
        s = t * np.cos(al) + rho * np.sin(al)
        return np.where(s > 0, rho * np.cos(al) - t * np.sin(al), np.sqrt(rho * rho + t * t))
    x = _lsq(res, np.r_[0, 0, 0, 0, 0, prim0.p["alpha"]], sigma)
    return Prim("cone", c=c0 + x[:3], a=_tilt(a0, x[3:5]), alpha=float(np.clip(x[5], 1e-4, np.pi / 2 - 1e-3)))


def fit_torus(P, sigma, a0, c0=None):
    """Torus about axis a0: centre and profile circle from the section."""
    c0 = P.mean(0) if c0 is None else c0
    a0 = _unit(a0)
    d = P - c0
    t = d @ a0
    rho = np.linalg.norm(d - t[:, None] * a0, axis=1)
    cc, r = _circle(np.c_[rho, t])
    R = cc[0]
    c1 = c0 + cc[1] * a0
    u, v = _frame(a0)

    def res(x):
        a = _tilt(a0, x[3:5])
        dd = P - (c1 + x[:3])
        tt = dd @ a
        rr = np.linalg.norm(dd - tt[:, None] * a, axis=1)
        return np.sqrt((rr - x[5]) ** 2 + tt * tt) - x[6]
    x = _lsq(res, np.r_[0, 0, 0, 0, 0, R, r], sigma)
    return Prim("torus", c=c1 + x[:3], a=_tilt(a0, x[3:5]), R=abs(x[5]), r=abs(x[6]))


def _basis(x, lo, hi, K):
    K = max(int(K), 4)
    inner = np.linspace(lo, hi, K - 2)[1:-1]
    t = np.r_[[lo] * 4, inner, [hi] * 4]
    xx = np.clip(x, lo, hi - 1e-9 * (hi - lo))
    return BSpline.design_matrix(xx, t, 3).toarray(), t


def _profile(u, y, K, lo=None, hi=None):
    """Least-squares cubic spline y(u) with K coefficients; returns the
    vertical residual over sqrt(1 + y'^2) and a function to sample the curve."""
    lo = u.min() if lo is None else lo
    hi = u.max() if hi is None else hi
    if hi - lo < 1e-9:
        hi = lo + 1e-9
    B, t = _basis(u, lo, hi, K)
    G = B.T @ B
    c = np.linalg.solve(G + 1e-9 * np.trace(G) / K * np.eye(K), B.T @ y)
    sp = BSpline(t, c, 3)
    dy = sp.derivative()(np.clip(u, lo, hi - 1e-9 * (hi - lo)))
    r = (y - B @ c) / np.sqrt(1 + dy * dy)
    return r, (sp, lo, hi)


def _curve(sp, lo, hi, m=400):
    uu = np.linspace(lo, hi, m)
    return np.c_[uu, sp(np.clip(uu, lo, hi - 1e-9 * (hi - lo)))]


def fit_revolution(P, sigma, a0, c0, K, refine=True):
    a0 = _unit(a0)
    u, v = _frame(a0)
    c0 = c0 - ((c0 - P.mean(0)) @ a0) * a0 if False else c0

    def coords(x):
        a = _tilt(a0, x[2:4])
        c = c0 + x[0] * u + x[1] * v
        d = P - c
        t = d @ a
        return c, a, t, np.linalg.norm(d - t[:, None] * a, axis=1)

    def res(x):
        c, a, t, rho = coords(x)
        return _profile(t, rho, K)[0]
    x = np.zeros(4)
    if refine:
        x = optimize.least_squares(res, x, loss="soft_l1", f_scale=max(sigma, 1e-6), max_nfev=25).x
    c, a, t, rho = coords(x)
    _, (sp, lo, hi) = _profile(t, rho, K)
    return Prim("revolution", k=4 + K, c=c, a=a, prof=_curve(sp, lo, hi))


def fit_extrusion(P, sigma, d0, K, refine=True):
    d0 = _unit(d0)
    c = P.mean(0)

    def frame(x):
        d = _tilt(d0, x)
        e1, e2 = _frame(d)
        q = np.c_[(P - c) @ e1, (P - c) @ e2]
        w, V = np.linalg.eigh(np.cov(q.T) + 1e-12 * np.eye(2))
        ang = np.arctan2(V[1, 1], V[0, 1])
        f1 = np.cos(ang) * e1 + np.sin(ang) * e2
        f2 = d_cross(d, f1)
        return d, f1, f2

    def d_cross(d, f1):
        return np.cross(d, f1)

    def uv(x):
        d, f1, f2 = frame(x)
        return d, f1, f2, (P - c) @ f1, (P - c) @ f2

    def res(x):
        _, _, _, u, v = uv(x)
        return _profile(u, v, K)[0]
    x = np.zeros(2)
    if refine:
        x = optimize.least_squares(res, x, loss="soft_l1", f_scale=max(sigma, 1e-6), max_nfev=20).x
    d, f1, f2, u, v = uv(x)
    _, (sp, lo, hi) = _profile(u, v, K)
    return Prim("extrusion", k=2 + K, c=c, d=d, e1=f1, e2=f2, prof=_curve(sp, lo, hi))


def fit_freeform(P, deg):
    """Height field over the best plane, total-degree polynomial; the
    residual is the vertical one over sqrt(1 + |grad|^2)."""
    pl = fit_plane(P)
    n = pl.p["n"]
    e1, e2 = _frame(n)
    q = P - pl.p["c"]
    u, v, h = q @ e1, q @ e2, q @ n
    su, sv = max(np.ptp(u), 1e-9) / 2, max(np.ptp(v), 1e-9) / 2
    mu, mv = (u.max() + u.min()) / 2, (v.max() + v.min()) / 2
    x, y = (u - mu) / su, (v - mv) / sv
    terms = [(i, j) for i in range(deg + 1) for j in range(deg + 1 - i)]
    L = np.polynomial.legendre
    B = np.stack([L.legval(x, np.eye(i + 1)[i]) * L.legval(y, np.eye(j + 1)[j]) for i, j in terms], 1)
    G = B.T @ B
    c = np.linalg.solve(G + 1e-9 * np.trace(G) / len(terms) * np.eye(len(terms)), B.T @ h)
    r = h - B @ c
    # gradient for the slant correction
    eps = 1e-4
    def ev(xx, yy):
        return np.stack([L.legval(xx, np.eye(i + 1)[i]) * L.legval(yy, np.eye(j + 1)[j]) for i, j in terms], 1) @ c
    gu = (ev(x + eps, y) - ev(x - eps, y)) / (2 * eps * su)
    gv = (ev(x, y + eps) - ev(x, y - eps)) / (2 * eps * sv)
    r = r / np.sqrt(1 + gu * gu + gv * gv)
    return Prim("freeform", k=2 + len(terms), deg=deg), r


def _monos(X, deg):
    t = [(i, j, k) for i in range(deg + 1) for j in range(deg + 1 - i) for k in range(deg + 1 - i - j)]
    return np.stack([X[:, 0] ** i * X[:, 1] ** j * X[:, 2] ** k for i, j, k in t], 1), t


def fit_implicit(P, N, deg, eps):
    """Implicit polynomial f(x) = 0 of total degree deg through P with
    gradient along N (the 3L algebraic fit: f = 0 on the points, +-eps at the
    points moved by +-eps along the normals). Residual: Sampson distance
    f / |grad f| in mm. Not limited to height fields (domes, walls)."""
    c = P.mean(0)
    sc = max(np.ptp(P, axis=0).max() / 2, 1e-9)
    X = (P - c) / sc
    e = eps / sc
    pts = np.vstack([X, X + e * N, X - e * N])
    val = np.r_[np.zeros(len(X)), np.full(len(X), e), np.full(len(X), -e)]
    M, t = _monos(pts, deg)
    G = M.T @ M
    co = np.linalg.solve(G + 1e-10 * np.trace(G) / len(t) * np.eye(len(t)), M.T @ val)
    f = _monos(X, deg)[0] @ co
    h = 1e-4
    g = np.stack([(_monos(X + h * np.eye(3)[a], deg)[0] @ co - _monos(X - h * np.eye(3)[a], deg)[0] @ co) / (2 * h) for a in range(3)], 1)
    r = f / np.maximum(np.linalg.norm(g, axis=1), 1e-6) * sc
    return Prim("freeform", k=len(t) - 1, deg=deg, implicit=True), r


def complex_axes(P, N):
    """Eigenvectors of the line-geometry linear-complex matrix of the normal
    lines (Pottmann and Wallner): candidate rotation axes and translation
    directions, smallest eigenvalue first. Returns a list of (axis point,
    axis direction, translation direction, eigenvalue/trace)."""
    S = max(np.ptp(P, axis=0).max(), 1e-9)
    X = (P - P.mean(0)) / S
    L = np.c_[np.cross(X, N), N]
    w, V = np.linalg.eigh(L.T @ L / len(L))
    out = []
    for i in range(3):
        a, cb = V[:3, i], V[3:, i]
        na = np.linalg.norm(a)
        pt = (np.cross(a, cb) / max(na * na, 1e-12)) * S + P.mean(0)
        out.append((pt, _unit(a) if na > 1e-9 else None, _unit(cb) if np.linalg.norm(cb) > 1e-9 else None, w[i] / max(w.sum(), 1e-300)))
    return out


# ---------------------------------------------------------------- sample

class _Sample:
    def __init__(self, mesh, n, rng, ell):
        V = np.asarray(mesh.vertices, float)
        F = np.asarray(mesh.faces)
        tri = V[F]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        a2 = np.linalg.norm(nrm, axis=1)
        self.face_area = a2 / 2
        self.face_normal = nrm / np.maximum(a2, 1e-300)[:, None]
        self.centroid = tri.mean(1)
        self.A = float(self.face_area.sum())
        n = min(n, len(F))
        cdf = np.cumsum(self.face_area)
        self.fi = np.minimum(np.searchsorted(cdf, rng.random(n) * cdf[-1]), len(F) - 1)
        r1, r2 = rng.random(n), rng.random(n)
        s = np.sqrt(r1)
        w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
        self.P = (tri[self.fi] * w[:, :, None]).sum(1)
        self.Nraw = self.face_normal[self.fi]
        self.n = n
        self.h = np.sqrt(self.A / n)        # sample spacing
        self.apt = self.A / n               # area per sample
        self.tree = cKDTree(self.P)
        self.set_scale(ell)

    def set_scale(self, ell):
        """Normals averaged over radius ~ the correlation length, and the
        neighbour graph."""
        r = max(1.2 * ell, 2.5 * self.h)
        k = min(96, self.n)
        d, ix = self.tree.query(self.P, k=k)
        m = d <= r
        m[:, 0] = True
        Ns = (self.Nraw[ix] * m[:, :, None]).sum(1)
        self.N = Ns / np.maximum(np.linalg.norm(Ns, axis=1), 1e-12)[:, None]
        kg = 10
        i = np.repeat(np.arange(self.n), kg)
        j = ix[:, 1:kg + 1].ravel() if k > kg else ix[:, 1:].ravel()
        i = np.repeat(np.arange(self.n), j.size // self.n)
        W = sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(self.n, self.n)).tocsr()
        self.adj = ((W + W.T) > 0).astype(float).tocsr()
        self.kg = j.size // self.n

    def components(self, mask):
        """Connected components of the sample subset `mask` (list of index arrays)."""
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return []
        sub = self.adj[idx][:, idx]
        nc, lab = csgraph.connected_components(sub, directed=False)
        return [idx[lab == c] for c in range(nc)]


def _public(prim):
    p, k = prim.p, prim.kind
    if k == "plane":
        return dict(point=p["c"], normal=p["n"])
    if k == "sphere":
        return dict(center=p["c"], radius=float(p["r"]))
    if k == "cylinder":
        return dict(point=p["c"], axis=p["a"], radius=float(p["r"]))
    if k == "cone":
        return dict(apex=p["c"], axis=p["a"], half_angle=float(p["alpha"]))
    if k == "torus":
        return dict(center=p["c"], axis=p["a"], major_radius=float(p["R"]), minor_radius=float(p["r"]))
    if k == "revolution":
        return dict(point=p["c"], axis=p["a"], profile=p["prof"])
    if k == "extrusion":
        return dict(point=p["c"], direction=p["d"], u_axis=p["e1"], v_axis=p["e2"], profile=p["prof"])
    return dict(degree=p.get("deg"), best_simple=p.get("best_simple"))


# ---------------------------------------------------------------- RANSAC

def _refit(prim, P, N, sigma):
    k = prim.kind
    if len(P) > 3000:
        P = P[:: int(np.ceil(len(P) / 3000))]
    try:
        if k == "plane":
            return fit_plane(P)
        if k == "sphere":
            return fit_sphere(P, sigma, np.r_[prim.p["c"], prim.p["r"]])
        if k == "cylinder":
            return fit_cylinder(P, sigma, prim)
        if k == "cone":
            return fit_cone(P, sigma, prim)
        if k == "torus":
            return fit_torus(P, sigma, prim.p["a"], prim.p["c"])
        if k == "revolution":
            return fit_revolution(P, sigma, prim.p["a"], prim.p["c"], prim.k - 4)
    except Exception:
        return prim
    return prim


def _propose(S, remaining, rng, nseed, rpatch, diag):
    pool = np.flatnonzero(remaining)
    seeds = rng.choice(pool, min(nseed, len(pool)), replace=False)
    cands = []
    lists = S.tree.query_ball_point(S.P[seeds], rpatch)
    for lst in lists:
        sel = np.asarray(lst)
        sel = sel[remaining[sel]]
        if len(sel) < 15:
            continue
        if len(sel) > 120:
            sel = rng.choice(sel, 120, replace=False)
        Pp, Np = S.P[sel], S.N[sel]
        cands.append(fit_plane(Pp))
        try:
            cy = init_cylinder(Pp, Np)
            if np.isfinite(cy.p["r"]) and 0.2 * S.h < cy.p["r"] < 3 * diag:
                cands.append(cy)
            co = init_cone(Pp, Np)
            if 0.02 < co.p["alpha"] < 1.5:
                cands.append(co)
            A = np.c_[2 * Pp, np.ones(len(Pp))]
            sol = np.linalg.lstsq(A, (Pp * Pp).sum(1), rcond=None)[0]
            r = np.sqrt(max(sol[3] + sol[:3] @ sol[:3], 0))
            if 0.2 * S.h < r < 3 * diag:
                cands.append(Prim("sphere", c=sol[:3], r=r))
            # torus about the cylinder axis found from the normals
            pass
        except Exception:
            pass
    return cands


def _revolution_seed(S, a, c, sigma, ell, rng, K=20):
    """A revolution about the axis (c, a): the profile is the mode of the
    radius in axial slices, then refitted on the samples within CAP sigma
    of it (the caps perpendicular to the axis are outliers of rho(t))."""
    a = _unit(a)
    d = S.P - c
    t = d @ a
    rho = np.linalg.norm(d - t[:, None] * a, axis=1)
    nbin = int(max(np.ptp(t) / (0.5 * ell), 8))
    tb = np.clip(((t - t.min()) / max(np.ptp(t), 1e-9) * nbin).astype(int), 0, nbin - 1)
    rb = np.clip(((rho - rho.min()) / sigma).astype(int), 0, int(np.ptp(rho) / sigma) + 1)
    H = np.zeros((nbin, rb.max() + 1))
    np.add.at(H, (tb, rb), 1)
    Hs = H + np.roll(H, 1, 1) + np.roll(H, -1, 1)
    mt = np.flatnonzero(Hs.max(1) > 0)
    tm = t.min() + (mt + 0.5) * np.ptp(t) / nbin
    rm = rho.min() + (Hs[mt].argmax(1) + 0.5) * sigma
    r0, (sp, lo, hi) = _profile(tm, rm, min(K, max(4, len(mt) // 2)), t.min(), t.max())
    prim = Prim("revolution", k=4 + K, c=c, a=a, prof=_curve(sp, lo, hi))
    for _ in range(3):
        inl = prim.dist(S.P) < CAP * sigma
        if inl.sum() < 50:
            return None
        _, (sp, lo, hi) = _profile(t[inl], rho[inl], K, t.min(), t.max())
        prim = Prim("revolution", k=4 + K, c=c, a=a, prof=_curve(sp, lo, hi))
    return prim


def _ransac(S, sigma, ell, rng, diag, symaxes, min_support, nseed=150, remaining=None, seed_rev=True):
    tau = CAP * sigma
    warm = remaining is not None
    remaining = np.ones(S.n, bool) if remaining is None else remaining.copy()
    out = []
    axes = list(symaxes)
    ax = complex_axes(S.P, S.N)
    if ax[0][1] is not None and not warm and seed_rev:
        axes.append((ax[0][0], ax[0][1]))
    if warm or not seed_rev:
        axes = []
    for pt, a in axes:    # the whole form as one revolution, if that is what it is
        try:
            pr = _revolution_seed(S, a, pt, sigma, ell, rng)
        except Exception:
            pr = None
        if pr is None:
            continue
        comps = S.components(pr.dist(S.P) < tau)
        if not comps:
            continue
        comp = max(comps, key=len)
        if len(comp) * S.apt < min_support(pr.k) * 3:
            continue
        sel = _select(S, comp, sigma, ell, [], rng, rich=False)
        b, chi2, ne = _bic(pr.dist(S.P[comp]), len(comp) * S.apt, sigma, ell, pr.k)
        if b < sel["bic"] and not _lack_of_fit(chi2, ne):
            out.append(pr)
            remaining[comp] = False
            break
    fails = 0
    rpatch = max(2.5 * ell, 4 * S.h)
    while fails < 3 and remaining.sum() * S.apt > min_support(3):
        cands = _propose(S, remaining, rng, nseed, rpatch, diag)
        if not cands:
            fails += 1
            continue
        pool = np.flatnonzero(remaining)
        sub = pool if len(pool) <= 5000 else rng.choice(pool, 5000, replace=False)
        Ps = S.P[sub]
        sc = np.array([np.clip(1 - (c.dist(Ps) / tau) ** 2, 0, None).sum() for c in cands])
        best = cands[int(np.argmax(sc))]
        comp = None
        for _ in range(3):
            d = best.dist(S.P)
            inl = remaining & (d < tau)
            comps = S.components(inl)
            if not comps:
                comp = None
                break
            comp = max(comps, key=len)
            if len(comp) < 12:
                comp = None
                break
            best = _refit(best, S.P[comp], S.N[comp], sigma)
        if comp is None:
            fails += 1
            continue
        d = best.dist(S.P)
        comp = max(S.components(remaining & (d < tau)) or [np.array([], int)], key=len)
        if len(comp) * S.apt < min_support(best.k):
            fails += 1
            continue
        fails = 0
        out.append(best)
        remaining[comp] = False
    return out


# ---------------------------------------------------------------- labelling

def _edge_weights(S_adj, mid, beta, lines_tree, line_rho, line_conf):
    """Boundary cost per cut edge; cheaper on a feature line."""
    A = S_adj.tocoo()
    w = np.full(A.nnz, beta)
    if lines_tree is not None:
        d, ix = lines_tree.query(mid(A.row, A.col))
        rho = line_rho[ix]
        conf = line_conf[ix]
        w = beta * (1 - conf * np.exp(-0.5 * (d / rho) ** 2))
    return sparse.coo_matrix((w, (A.row, A.col)), shape=A.shape).tocsr()


def _icm(U, W, sweeps, rng):
    """Minimise sum U[i, l_i] + sum_{ij} W_ij [l_i != l_j] (each edge twice in W, so half)."""
    n, L = U.shape
    lab = U.argmin(1)
    ws = np.asarray(W.sum(1)).ravel()
    for s in range(sweeps):
        oh = sparse.csr_matrix((np.ones(n), (np.arange(n), lab)), shape=(n, L))
        agree = (W @ oh).toarray()
        cost = U + 0.5 * (ws[:, None] - agree)
        new = cost.argmin(1)
        upd = rng.random(n) < 0.5
        if (new[upd] == lab[upd]).all() and s > 1:
            break
        lab = np.where(upd, new, lab)
    return lab


def _unary(P, prims, sigma):
    U = np.empty((len(P), len(prims) + 1))
    for i, pr in enumerate(prims):
        U[:, i] = 0.5 * np.minimum(pr.dist(P) / sigma, CAP) ** 2
    U[:, -1] = 0.5 * CAP * CAP - 1e-9    # ties go to 'none of them'
    return U


# ---------------------------------------------------------------- statistics

def _neff(area, ell):
    return max(area / (np.pi * ell * ell), 1.0)


def _bic(r, area, sigma, ell, k):
    """chi^2 + k ln n_eff from residuals r (mm) over a region of `area`."""
    ne = _neff(area, ell)
    chi2 = ne * float(np.mean(r * r)) / (sigma * sigma)
    return chi2 + k * np.log(ne), chi2, ne


def _lack_of_fit(chi2, ne):
    """True when more than the lumps is left: (chi2 - n)/sqrt(n) above the
    universal threshold sqrt(2 ln n)."""
    return (chi2 - ne) / np.sqrt(ne) > np.sqrt(2 * np.log(max(ne, 2.0)))


def _signed(prim, P, N):
    Q = prim.closest(P)
    d = P - Q
    return np.linalg.norm(d, axis=1) * np.where((d * N).sum(1) >= 0, 1.0, -1.0)


def _gauss_vario(h, nug, s2, ell):
    return nug + s2 * (1 - np.exp(-(h / ell) ** 2))


def _vario_bins(S, idx, prim, hmax, nb, rng):
    edges = np.linspace(0, hmax, nb + 1)
    sel = idx if len(idx) <= 1800 else rng.choice(idx, 1800, replace=False)
    r = _signed(prim, S.P[sel], S.N[sel])
    r = r - r.mean()
    pr = cKDTree(S.P[sel]).query_pairs(hmax, output_type="ndarray")
    if len(pr) == 0:
        return np.zeros(nb), np.zeros(nb)
    h = np.linalg.norm(S.P[sel][pr[:, 0]] - S.P[sel][pr[:, 1]], axis=1)
    d2 = (r[pr[:, 0]] - r[pr[:, 1]]) ** 2
    b = np.clip(np.digitize(h, edges) - 1, 0, nb - 1)
    return np.bincount(b, d2, nb), np.bincount(b, minlength=nb).astype(float)


def _fit_vario(S, ssum, scnt, hmax, ell_prev):
    nb = len(ssum)
    hc = 0.5 * (np.linspace(0, hmax, nb + 1)[1:] + np.linspace(0, hmax, nb + 1)[:-1])
    g = 0.5 * ssum / np.maximum(scnt, 1)
    ok = scnt > 20
    if ok.sum() < 5:
        return None
    try:
        (nug, s2, ell), _ = optimize.curve_fit(
            _gauss_vario, hc[ok], g[ok], p0=[0.0, g[ok].max(), ell_prev],
            bounds=([0, 1e-8, 0.5 * S.h], [np.inf, np.inf, 4 * hmax]), sigma=1 / np.sqrt(scnt[ok]), max_nfev=200)
    except Exception:
        return None
    return float(np.sqrt((nug + s2) / _TRUNC)), float(ell)


def _measure(S, regions, sigma_prev, ell_prev, rng, detail=False, rl=None):
    hmax = float(np.clip(3.5 * ell_prev, 6 * S.h, 40.0))
    nb = 14
    per = []
    # a region of a few correlation cells absorbs part of the lumps in its own
    # fit and reads too quiet: only regions of >= 20 independent samples measure
    big = [(i, p) for i, p in regions if len(i) * S.apt >= 20 * np.pi * ell_prev ** 2]
    for idx, prim in (big or regions):
        idx = _trim(S, idx, prim, rl, ell_prev)
        if len(idx) * S.apt < 4 * np.pi * ell_prev ** 2:
            continue
        ss, sc = _vario_bins(S, idx, prim, hmax, nb, rng)
        per.append((idx, prim, ss, sc, _fit_vario(S, ss, sc, hmax, ell_prev)))
    fits = [(len(i) * S.apt, fit) for i, p, ss, sc, fit in per if fit is not None]
    if detail:
        return per
    if not fits:
        return None
    w = np.array([f[0] for f in fits])

    def wq(v, q):
        o = np.argsort(v)
        c = np.cumsum(w[o])
        return float(np.asarray(v)[o][min(np.searchsorted(c, q * c[-1]), len(v) - 1)])
    # area-weighted median over regions of >= 20 independent samples
    return wq([f[1][0] for f in fits], 0.5), wq([f[1][1] for f in fits], 0.5)


# ---------------------------------------------------------------- model selection

def _boundary_dist(S, idx, rl):
    """Distance (mm) of each sample of the region idx to the nearest sample
    of another region or of none (the rim where melt and neighbours bite)."""
    A = S.adj.tocoo()
    cut = rl[A.row] != rl[A.col]
    edge = np.zeros(S.n, bool)
    edge[A.row[cut]] = True
    edge[A.col[cut]] = True
    if not edge.any():
        return np.full(len(idx), np.inf)
    d, _ = cKDTree(S.P[edge]).query(S.P[idx])
    return d


def _trim(S, idx, prim, rl, ell):
    if rl is None or len(idx) * S.apt < 12 * np.pi * ell * ell:
        return idx
    keep = _rim_keep(S, idx, prim.dist(S.P[idx]) ** 2, rl, ell, 1.0)
    return idx[keep]


def _rim_keep(S, idx, r2, rl, ell, scale):
    """Mask of the samples idx away from the rim of the region: the lumps are
    stationary, the rim is not (melted edges, the neighbour's skirt). The rim
    width is the largest distance from the boundary at which the mean square
    residual still exceeds the interior plateau by more than twice its
    standard error. `scale` = samples of the region per sample in idx."""
    keep = np.ones(len(idx), bool)
    if rl is None or len(idx) * scale * S.apt < 12 * np.pi * ell * ell:
        return keep
    db = _boundary_dist(S, idx, rl)
    if not np.isfinite(db).any():
        return keep
    w = max(0.5 * ell, S.h)
    nb = int(min(np.ceil(np.percentile(db[np.isfinite(db)], 90) / w), 40))
    if nb < 3:
        return keep
    plateau = r2[db >= np.median(db)].mean()
    edge_r = 0.0
    for b in range(nb):
        m = (db >= b * w) & (db < (b + 1) * w)
        if m.sum() < 5:
            continue
        ne_b = max(m.sum() * scale * S.apt / (np.pi * ell * ell), 1.0)
        if r2[m].mean() > plateau * (1 + 2 * np.sqrt(2 / ne_b)):
            edge_r = (b + 1) * w
    k = db >= edge_r
    # a rim is thin: if it is most of the region, the premise (a stationary interior) fails
    return k if (k.mean() >= 0.5 and k.sum() * scale * S.apt > 6 * np.pi * ell * ell) else keep


def _select(S, idx, sigma, ell, symaxes, rng, rich=True, maxn=2500, rl=None, prim0=None):
    """Best model for the samples idx by the criterion. Returns a dict with
    prim, bic, chi2, ne, rms, lof (True: freeform), cands (kind -> bic)."""
    full = idx
    if rl is not None:
        if prim0 is None:
            prim0 = _select(S, idx, sigma, ell, symaxes, rng, rich=False, maxn=maxn)["simple"]
        idx = _trim(S, idx, prim0, rl, ell)
    sel = idx if len(idx) <= maxn else rng.choice(idx, maxn, replace=False)
    P, N = S.P[sel], S.N[sel]
    area = len(idx) * S.apt
    cands = []

    def add(prim, r=None):
        if prim is None:
            return
        r = prim.dist(P) if r is None else r
        b, chi2, ne = _bic(r, area, sigma, ell, prim.k)
        if prim.k < ne:
            cands.append((b, chi2, ne, prim, float(np.sqrt(np.mean(r * r)))))

    def safe(f, *a, **k):
        try:
            return f(*a, **k)
        except Exception:
            return None
    add(fit_plane(P))
    cy = safe(init_cylinder, P, N)
    if cy is not None and np.isfinite(cy.p["r"]):
        cy = safe(fit_cylinder, P, sigma, cy)
        add(cy)
        if cy is not None:
            add(safe(fit_torus, P, sigma, cy.p["a"], cy.p["c"]))
    co = safe(init_cone, P, N)
    if co is not None:
        add(safe(fit_cone, P, sigma, co))
    add(safe(fit_sphere, P, sigma))
    b0 = min(cands, key=lambda c: c[0])
    if rich and _lack_of_fit(b0[1], b0[2]) and b0[2] > 12:
        ax = complex_axes(P, N)
        axes = [(pt, a) for pt, a, cb, ev in ax[:2] if a is not None] + list(symaxes)
        dirs = [cb for pt, a, cb, ev in ax[:2] if cb is not None]
        for K in (8, 14, 20):
            for pt, a in axes:
                add(safe(fit_revolution, P, sigma, a, pt, K))
            for d in dirs:
                add(safe(fit_extrusion, P, sigma, d, K))
        for deg in (2, 3, 4):
            pr, r = fit_freeform(P, deg)
            add(pr, r)
            pr, r = fit_implicit(P, N, deg, 0.5 * ell)
            add(pr, r)
    best = min(cands, key=lambda c: c[0])
    simple = min((c for c in cands if c[3].kind != "freeform"), key=lambda c: c[0])
    lof = _lack_of_fit(simple[1], simple[2])
    isfree = best[3].kind == "freeform" or lof
    prim = best[3]
    if prim.kind != "freeform" and len(full) > len(idx):
        # chosen on the interior; refit over everything of the region within the tolerance
        inl = full[prim.dist(S.P[full]) < CAP * sigma]
        if len(inl) >= 50:
            prim = _refit(prim, S.P[inl if len(inl) <= 6000 else rng.choice(inl, 6000, replace=False)], None, sigma)
        best = (best[0], best[1], best[2], prim, best[4])
    # a freeform polynomial that wins only because the simple models fail LOF
    return dict(prim=best[3], bic=best[0], chi2=best[1], ne=best[2], rms=best[4], free=bool(isfree),
                simple=simple[3], simple_rms=simple[4], simple_bic=simple[0], lof=bool(lof),
                cands={c[3].kind + str(c[3].k): c[0] for c in cands})


def _min_support(ell):
    return lambda k: (k + 3) * np.pi * ell * ell


# ---------------------------------------------------------------- driver

def _lines_index(lines, h):
    if not lines:
        return None, None, None
    pts, rho, conf = [], [], []
    for ln in lines:
        p = np.asarray(ln.points, float)
        if len(p) < 2:
            continue
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        for a, b, s in zip(p[:-1], p[1:], seg):
            m = max(int(np.ceil(s / (0.5 * h))), 1)
            q = a + (b - a) * (np.arange(m) / m)[:, None]
            pts.append(q)
            rho.append(np.full(m, max(float(getattr(ln, "radius", 0) or 0), h)))
            conf.append(np.full(m, min(float(getattr(ln, "confidence", 0.9) or 0.9), 0.9)))
        pts.append(p[-1:]); rho.append(np.array([rho[-1][-1]])); conf.append(np.array([conf[-1][-1]]))
    if not pts:
        return None, None, None
    pts = np.concatenate(pts)
    return cKDTree(pts), np.concatenate(rho), np.concatenate(conf)


def _symaxes(symmetry):
    out = []
    for s in symmetry or []:
        if getattr(s, "kind", None) == "axis":
            out.append((np.asarray(s.point, float), _unit(s.normal)))
    return out


def _regions_from_models(S, prims, sigma, ell, rng, lab_edge_w):
    """Label the sample with prims + outlier, refit, repeat; returns the
    (idx, prim) list of connected regions and the outlier mask."""
    for it in range(3):
        U = _unary(S.P, prims, sigma)
        lab = _icm(U, lab_edge_w, 8, rng)
        new = []
        for l, pr in enumerate(prims):
            for comp in S.components(lab == l):
                if len(comp) * S.apt < _min_support(ell)(pr.k):
                    continue
                new.append(_refit(pr, S.P[comp], S.N[comp], sigma))
        if not new:
            break
        prims = new
    U = _unary(S.P, prims, sigma)
    lab = _icm(U, lab_edge_w, 8, rng)
    return prims, lab


def surface_families(mesh, noise=None, lines=None, symmetry=None, n_samples=20000, seed=0, max_iter=4, verbose=False, start=None):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    diag = float(np.linalg.norm(np.ptp(np.asarray(mesh.vertices), axis=0)))
    ell = 0.025 * diag     # start of the iteration only; measured below
    sigma = noise if noise else 0.004 * diag
    if start is not None:   # (sigma0, ell0): tests start the iteration elsewhere
        sigma, ell = (noise if noise else start[0]), start[1]
    S = _Sample(mesh, n_samples, rng, ell)
    symaxes = _symaxes(symmetry)
    lt, lrho, lconf = _lines_index(lines, S.h)
    measured = None
    sel = []
    prims = []
    for it in range(max_iter):
        S.set_scale(ell)
        beta = 2 * np.log(S.kg) / S.kg
        W = _edge_weights(S.adj, lambda i, j: 0.5 * (S.P[i] + S.P[j]), beta, lt, lrho, lconf)
        if it >= 2:  # warm start: the previous models relabel; the search only covers what they leave
            prims, lab = _regions_from_models(S, prims, sigma, ell, rng, W)
            prims = prims + _ransac(S, sigma, ell, rng, diag, symaxes, _min_support(ell), nseed=80, remaining=(lab == len(prims)))
        else:
            prims = _ransac(S, sigma, ell, rng, diag, symaxes, _min_support(ell), seed_rev=(it >= 1 or noise is not None))
        prims, lab = _regions_from_models(S, prims, sigma, ell, rng, W)
        regs = []
        for l, pr in enumerate(prims):
            for comp in S.components(lab == l):
                if len(comp) * S.apt >= _min_support(ell)(pr.k):
                    regs.append((comp, pr))
        rl = _rl(S, [c for c, _ in regs])
        m = _measure(S, regs, sigma, ell, rng, rl=rl)
        if verbose:
            print(f"iter {it}: sigma_used {sigma:.3f} ell {ell:.2f} models {[p.kind for p in prims]} -> measured {m} t={time.time()-t0:.1f}")
        if m is None:
            break
        s_new, l_new = m
        done = abs(s_new - sigma) < 0.05 * sigma and abs(l_new - ell) < 0.1 * ell
        if noise is None:
            sigma = s_new
        ell = l_new
        measured = m
        if done:
            break
    sigma_meas = measured[0] if measured else sigma
    sigma_used = noise if noise else sigma
    return _finish(mesh, S, prims, lab, sigma_used, sigma_meas, ell, symaxes, lt, lrho, lconf, rng, t0, verbose)


def _rl(S, idxs):
    rl = -np.ones(S.n, int)
    for i, ix in enumerate(idxs):
        rl[ix] = i
    return rl


def _adjacent(S, rl):
    A = S.adj.tocoo()
    m = (rl[A.row] != rl[A.col]) & (rl[A.row] >= 0) & (rl[A.col] >= 0) & (A.row < A.col)
    return {tuple(sorted(p)) for p in zip(rl[A.row[m]], rl[A.col[m]])}


def _best_free(S, idx, sigma, ell, rng, rl=None):
    sel = idx if len(idx) <= 2500 else rng.choice(idx, 2500, replace=False)
    scale = len(idx) / len(sel)
    best = None
    for pas in (0, 1):
        P, N = S.P[sel], S.N[sel]
        area = len(sel) * scale * S.apt
        best = None
        for deg in (2, 3, 4):
            for pr, r in (fit_freeform(P, deg), fit_implicit(P, N, deg, 0.5 * ell)):
                b, chi2, ne = _bic(r, area, sigma, ell, pr.k)
                if pr.k < ne and (best is None or b < best[0]):
                    best = (b, chi2, ne, pr, float(np.sqrt(np.mean(r * r))), r, sel)
        if pas == 0 and best is not None and rl is not None:
            kp = _rim_keep(S, sel, best[5] ** 2, rl, ell, scale)
            if kp.all():
                break
            sel = sel[kp]
        else:
            break
    return best


def _parts(S, regs, grp, f, sigma):
    """Criterion of the regions as separate models on the very samples the
    merged model was judged on (f[6]; the merged fit drops its rim), every
    parameter paying ln of the joint n_eff (the BIC of the joint model), not
    of its own region's: otherwise many small tiles are cheaper than one patch."""
    if f is None:
        return sum(regs[i]["sel"]["bic"] for i in grp)
    kept = f[6]
    ne_u = max(f[2], 2.0)
    tot = 0.0
    for i in grp:
        mem = np.intersect1d(kept, regs[i]["idx"])
        chi2 = 0.0
        if len(mem):
            sel = regs[i]["sel"]
            if sel["prim"].kind == "freeform":
                # a freeform region has no closed-form surface to measure to: its own fit's residual stands
                ms = float(sel["rms"]) ** 2 if np.isfinite(sel.get("rms", np.nan)) else 0.0
            else:
                r = sel["prim"].dist(S.P[mem])
                ms = float(np.mean(r * r))
            chi2 = ne_u * (len(mem) / len(kept)) * ms / (sigma * sigma)
        tot += chi2 + regs[i]["sel"]["prim"].k * np.log(ne_u)
    return tot


def _merge(S, regs, sigma, ell, symaxes, rng, verbose=False):
    """regs: list of dicts(idx, sel). Merge into one revolution (axes of the
    symmetry and of the global complex) and adjacent regions into one
    freeform patch when that lowers the summed criterion."""
    # --- revolution
    axes = list(symaxes)
    ax = complex_axes(S.P, S.N)
    for pt, a, cb, ev in ax[:1]:
        if a is not None:
            axes.append((pt, a))
    for pt, a in axes:
        cand = [i for i, r in enumerate(regs) if r["sel"]["prim"].kind != "plane"]
        if len(cand) < 2:
            break
        idx = np.concatenate([regs[i]["idx"] for i in cand])
        area = len(idx) * S.apt
        sel = idx if len(idx) <= 3000 else rng.choice(idx, 3000, replace=False)
        best = None
        for K in (8, 14, 20):
            try:
                pr = fit_revolution(S.P[sel], sigma, a, pt, K)
            except Exception:
                continue
            b, chi2, ne = _bic(pr.dist(S.P[sel]), area, sigma, ell, pr.k)
            if best is None or b < best[0]:
                best = (b, chi2, ne, pr)
        if best is None:
            continue
        tot = sum(regs[i]["sel"]["bic"] for i in cand)
        if verbose:
            print("revolution merge test", len(cand), "union bic", best[0], "parts", tot, "lof", _lack_of_fit(best[1], best[2]))
        if best[0] < tot and not _lack_of_fit(best[1], best[2]):
            rms = float(np.sqrt(np.mean(best[3].dist(S.P[sel]) ** 2)))
            new = dict(idx=idx, sel=dict(prim=best[3], bic=best[0], chi2=best[1], ne=best[2], rms=rms, free=False,
                                         simple=best[3], simple_rms=rms, simple_bic=best[0], lof=False, cands={}))
            regs = [r for i, r in enumerate(regs) if i not in cand] + [new]
            break
    # --- freeform patches: whole connected groups of curved tiles first, then pairs
    rl = _rl(S, [r["idx"] for r in regs])
    curved = [i for i, r in enumerate(regs) if r["sel"]["prim"].kind not in ("plane", "revolution")]
    if len(curved) >= 2:
        adj = _adjacent(S, rl)
        G = sparse.lil_matrix((len(regs), len(regs)))
        for a, b in adj:
            if a in curved and b in curved:
                G[a, b] = G[b, a] = 1
        nc, cl = csgraph.connected_components(G.tocsr(), directed=False)
        for c in range(nc):
            grp = [i for i in curved if cl[i] == c]
            if len(grp) < 2:
                continue
            idx = np.concatenate([regs[i]["idx"] for i in grp])
            rl2 = rl.copy()
            rl2[idx] = len(regs)
            f = _best_free(S, idx, sigma, ell, rng, rl2)
            tot = _parts(S, regs, grp, f, sigma)
            if verbose:
                print("group", [regs[i]["sel"]["prim"].kind for i in grp], "union", None if f is None else (round(f[0]), f[3].k, _lack_of_fit(f[1], f[2])), "parts", round(tot))
            if f is None or _lack_of_fit(f[1], f[2]) or f[0] >= tot:
                continue
            sel = dict(prim=f[3], bic=f[0], chi2=f[1], ne=f[2], rms=f[4], free=True, simple=regs[grp[0]]["sel"]["simple"],
                       simple_rms=min(regs[i]["sel"]["simple_rms"] for i in grp), simple_bic=f[0], lof=False, cands={})
            regs = [r for i, r in enumerate(regs) if i not in grp] + [dict(idx=idx, sel=sel)]
            rl = _rl(S, [r["idx"] for r in regs])
            break      # indices changed; remaining groups handled by the pair loop
    cache = {}
    while True:
        rl = _rl(S, [r["idx"] for r in regs])
        best = None
        for a, b in _adjacent(S, rl):
            idx = np.concatenate([regs[a]["idx"], regs[b]["idx"]])
            key = (id(regs[a]["idx"]), id(regs[b]["idx"]))
            if key not in cache:
                rl2 = rl.copy()
                rl2[idx] = len(regs)
                cache[key] = _best_free(S, idx, sigma, ell, rng, rl2)
            f = cache[key]
            if f is None or _lack_of_fit(f[1], f[2]):
                continue
            gain = _parts(S, regs, [a, b], f, sigma) - f[0]
            if verbose:
                print("  pair", regs[a]["sel"]["prim"].kind, regs[b]["sel"]["prim"].kind, "union", f[3].k, "deg", f[3].p.get("deg"), "impl", f[3].p.get("implicit"),
                      "chi2/ne", round(f[1] / f[2], 2), "ne", round(f[2]), "union chi2", round(f[1]), "gain", round(gain))
            if gain > 0 and (best is None or gain > best[0]):
                best = (gain, a, b, idx, f)
        if best is None:
            break
        gain, a, b, idx, f = best
        if verbose:
            print("freeform merge", regs[a]["sel"]["prim"].kind, regs[b]["sel"]["prim"].kind, "gain", gain)
        sel = dict(prim=f[3], bic=f[0], chi2=f[1], ne=f[2], rms=f[4], free=True, simple=regs[a]["sel"]["simple"],
                   simple_rms=min(regs[a]["sel"]["simple_rms"], regs[b]["sel"]["simple_rms"]), simple_bic=f[0],
                   lof=False, cands={})
        regs = [r for i, r in enumerate(regs) if i not in (a, b)] + [dict(idx=idx, sel=sel)]
    return regs


def _finish(mesh, S, prims, lab, sigma_used, sigma_meas, ell, symaxes, lt, lrho, lconf, rng, t0, verbose):
    sigma, ellm = sigma_used, ell
    regs = []
    for l, pr in enumerate(prims):
        for comp in S.components(lab == l):
            if len(comp) * S.apt >= _min_support(ell)(pr.k):
                regs.append(dict(idx=comp, prim0=pr))
    for comp in S.components(lab == len(prims)):
        if len(comp) * S.apt >= _min_support(ell)(3):
            regs.append(dict(idx=comp, prim0=None))
    rl0 = _rl(S, [r["idx"] for r in regs])
    for r in regs:
        r["sel"] = _select(S, r["idx"], sigma, ell, symaxes, rng, rl=rl0, prim0=r["prim0"])
    if verbose:
        print("selected", [(r["sel"]["prim"].kind, r["sel"]["free"], round(r["sel"]["rms"], 2), int(len(r["idx"]) * S.apt)) for r in regs], f"t={time.time()-t0:.1f}")
    regs = _merge(S, regs, sigma, ell, symaxes, rng, verbose)
    for r in regs:   # freeform decision by lack of fit of whatever won
        r["free"] = r["sel"]["free"]
    # re-measure sigma and ell on the final non-freeform regions
    good = [(r["idx"], r["sel"]["prim"]) for r in regs if not r["free"]]
    m = _measure(S, good, sigma, ell, rng, rl=_rl(S, [r["idx"] for r in regs])) if good else None
    if m is not None:
        sigma_meas, ellm = m
    # ---- every face
    F = len(mesh.faces)
    fprims = [r["sel"]["prim"] for r in regs if not r["free"]]
    fid = [i for i, r in enumerate(regs) if not r["free"]]
    C = S.centroid
    U = _unary(C, fprims, sigma)
    adj = np.asarray(mesh.face_adjacency)
    k = 3
    beta = 2 * np.log(k) / k
    if lt is not None:
        d, ix = lt.query(0.5 * (C[adj[:, 0]] + C[adj[:, 1]]))
        w = beta * (1 - lconf[ix] * np.exp(-0.5 * (d / lrho[ix]) ** 2))
    else:
        w = np.full(len(adj), beta)
    Wf = sparse.coo_matrix((np.r_[w, w], (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])), shape=(F, F)).tocsr()
    flab = _icm(U, Wf, 6, rng)
    # outlier faces -> nearest freeform sample's region
    out = flab == len(fprims)
    labels = np.full(F, -1)
    for j, ri in enumerate(fid):
        labels[flab == j] = ri
    free_ids = [i for i, r in enumerate(regs) if r["free"]]
    if out.any():
        if free_ids:
            pts = np.concatenate([S.P[regs[i]["idx"]] for i in free_ids])
            own = np.concatenate([np.full(len(regs[i]["idx"]), i) for i in free_ids])
            _, nn = cKDTree(pts).query(C[out])
            labels[out] = own[nn]
        else:
            regs.append(dict(idx=np.array([], int), free=True, sel=dict(prim=Prim("freeform", deg=None), rms=float("nan"), simple=None, simple_rms=float("nan"))))
            labels[out] = len(regs) - 1
    # compact region list
    keep = [i for i in range(len(regs)) if (labels == i).any()]
    remap = -np.ones(len(regs), int)
    remap[keep] = np.arange(len(keep))
    labels = remap[labels]
    regions, pmap = [], {}
    for new_i, i in enumerate(keep):
        r = regs[i]
        fi = np.flatnonzero(labels == new_i)
        ar = float(S.face_area[fi].sum())
        prim = r["sel"]["prim"]
        if not r["free"]:
            d = prim.dist(C[fi])
            rms = float(np.sqrt((S.face_area[fi] * d * d).sum() / ar))
            regions.append(Region(prim.kind, _public(prim), fi, rms, ar))
            pmap[new_i] = prim
        else:
            sp = r["sel"].get("simple")
            par = dict(degree=getattr(r["sel"]["prim"], "p", {}).get("deg"),
                       best_simple=None if sp is None else sp.kind, best_simple_rms=r["sel"].get("simple_rms"))
            regions.append(Region("freeform", par, fi, float(r["sel"].get("rms", float("nan"))), ar))
    fam = Families(labels, regions, float(sigma_meas), float(ellm), float(sigma_used),
                   info=dict(prims=pmap, time=time.time() - t0, sel=[r["sel"] for r in regs]))
    return fam
