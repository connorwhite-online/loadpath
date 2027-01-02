"""
Tangent-plane continuous patches over any layout of curves on a surface.

brep.py lays a net of curves over the organic body and fills it with one
polynomial patch a quad. A patch that only passes through its four sides
meets its neighbour at whatever angle it happens to: up to 10 degrees on a
bell crank, which a zebra render and any CAD fillet show. Here every curve
of the net also carries the surface's normal along it, shared by the two
patches either side, and each patch is fitted with its cross derivative
held square to that normal. Two patches that both keep to the same normal
meet smoothly without either knowing the other, so each is its own small
least-squares problem and all of them are solved in one batch.

* `surface_normals`: the normals at the mesh's vertices, one per smooth
  region, so a crease keeps both its sides;
* `net_curves`: degree 5 curves through points on the surface, leaving
  each end inside the tangent plane there (or along the crease it is on);
* `corner_shape`, `settle`: one curvature at every node of the net, kept by
  all the curves that end there: without it the two sides at a corner ask
  the patch for two different twists;
* `along`: the normals along a curve, smoothed between the ends and made
  square to the curve;
* `fill`: the inside poles of every patch.
* `Sheet`: the smooth surface three small patches in one triangle are laid
  on: on its facets, each took after them and rippled.

What is left is the angle a degree 5 patch cannot bend to; `fill` returns
it in degrees per patch side so the caller can split where it is too much.
"""
from __future__ import annotations

from math import comb

import numpy as np

__all__ = ["along", "corner_normals", "corner_shape", "fill", "net_curves", "settle"]

D = 5                 # degree both ways: the least with four free poles by the ends' position and tangent
K = 9                 # normals held along a side (one more than the free cross poles it steers, both ends)
HOLD = (30.0, 3.0, 0.3, 0.03)   # weights of a radian off the shared normal against a miss of one patch width, tried in turn

EVEN = 0.01           # weight of the poles' second differences: only what the points leave open

STRAIGHT = 0.1        # weight of a net curve's own second differences against its points

LEAN = 1.0            # degrees a mesh's normals are off the surface it was cut from
SAG = 0.002           # mm its edges are off it: LEAN over an edge of half a millimetre

TURN = np.pi / 2      # furthest a curve turns over its length at the rate it has at an end


def bern(t, d=D):
    t = np.asarray(t, float)[:, None]
    j = np.arange(d + 1)
    return np.array([comb(d, k) for k in j]) * t ** j * (1 - t) ** (d - j)


def slope(t, d=D):
    """Rows giving a curve's derivative at t from its poles."""
    b = bern(t, d - 1)
    out = np.zeros((len(b), d + 1))
    out[:, 1:] += d * b
    out[:, :-1] -= d * b
    return out


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


def corner_normals(V, F, lab):
    """(F, 3, 3): at each corner the angle-weighted mean normal of the faces
    round that vertex that share the face's label."""
    T = V[F]
    n = unit(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]))
    a = unit(np.roll(T, -1, axis=1) - T)
    b = unit(np.roll(T, 1, axis=1) - T)
    ang = np.arccos(np.clip(np.einsum("ijk,ijk->ij", a, b), -1, 1))
    key = F.astype(np.int64) * (int(lab.max()) + 1) + lab[:, None]
    _, inv = np.unique(key.ravel(), return_inverse=True)
    w = (ang[..., None] * n[:, None]).reshape(-1, 3)
    s = np.stack([np.bincount(inv, w[:, k]) for k in range(3)], axis=1)
    return unit(s)[inv].reshape(-1, 3, 3)


def surface_normals(V, F, lab, rings=2, most=32):
    """corner_normals, read off the vertices instead of the facets: the
    vertices are on the surface a mesh was cut from, and the facets lean off
    it by as much as it turns under them, a degree or two that differs from
    one vertex to the next with the shape of its triangles. Each normal is that
    of the quadric through the vertex closest to the neighbours within
    `rings` edges on its own label (nearer ones count more); where they are
    off any quadric by more than the facets are (a crease inside the
    label) it stays the facets' own."""
    import scipy.sparse as sp

    k = int(lab.max()) + 1
    key, inv = np.unique((F.astype(np.int64) * k + lab[:, None]).ravel(), return_inverse=True)
    inv = inv.reshape(-1, 3)
    N = np.empty((len(key), 3))
    N[inv.ravel()] = corner_normals(V, F, lab).reshape(-1, 3)
    P = V[key // k]
    i, j = (np.concatenate([inv[:, a] for a in x]) for x in ((0, 1, 2, 1, 2, 0), (1, 2, 0, 0, 1, 2)))
    A = sp.csr_matrix((np.ones(len(i), np.int8), (i, j)), (len(key), len(key)))
    R = A
    for _ in range(rings - 1):
        R = ((R @ A + R) > 0).astype(np.int8)
    R.setdiag(0)
    R.eliminate_zeros()
    R = R.tocoo()
    d = np.linalg.norm(P[R.row] - P[R.col], axis=1)
    o = np.lexsort((d, R.row))
    row, col, d = R.row[o], R.col[o], d[o]
    first = np.r_[0, np.cumsum(np.bincount(row, minlength=len(key)))]
    slot = np.arange(len(row)) - first[row]
    use = slot < most                                   # the nearest
    row, col, d, slot = row[use], col[use], d[use], slot[use]
    fr = _frame(N, np.full(N.shape, np.nan))
    e = P[col] - P[row]
    h = np.maximum(np.bincount(row, d, len(key)) / np.maximum(np.bincount(row, minlength=len(key)), 1), 1e-12)
    x, y = (np.einsum("nk,nk->n", e, fr[row, :, a]) / h[row] for a in (0, 1))
    z = np.einsum("nk,nk->n", e, N[row]) / h[row]
    w = 1.0 / (0.1 + x ** 2 + y ** 2)
    M = np.zeros((len(key), most, 5))
    b = np.zeros((len(key), most))
    M[row, slot] = w[:, None] * np.stack([x, y, x * x / 2, x * y, y * y / 2], axis=1)
    b[row, slot] = w * z
    H = np.einsum("nra,nrb->nab", M, M)
    H += 1e-9 * np.maximum(np.trace(H, axis1=1, axis2=2), 1e-12)[:, None, None] * np.eye(5)
    c = np.linalg.solve(H, np.einsum("nra,nr->na", M, b)[..., None])[..., 0]
    flat = np.sqrt((b ** 2).sum(axis=1))
    off = np.sqrt(((np.einsum("nra,na->nr", M, c) - b) ** 2).sum(axis=1))
    good = (np.bincount(row, minlength=len(key)) >= 7) & (off < 0.2 * flat) & (np.hypot(c[:, 0], c[:, 1]) < 0.2)
    out = unit(N - np.einsum("nka,na->nk", fr, c[:, :2]))
    N[good] = out[good]
    return N[inv]


def _frame(n, t):
    """(m, 3, 2) directions an end may leave in: the plane across n, or only
    along t where one is given (rows of nan: not given)."""
    ref = np.eye(3)[np.argmin(np.abs(n), axis=1)]
    a = unit(np.cross(n, ref))
    B = np.stack([a, np.cross(n, a)], axis=2)
    on = np.isfinite(t[:, 0])
    B[on, :, 0], B[on, :, 1] = t[on], 0.0
    return B


def net_curves(P, n0, n1, t0=None, t1=None):
    """Poles (m, 6, 3) of the curves through the evenly spaced points P
    (m, n, 3), ends exact, leaving them square to n0 and n1 (nan: free), or
    along t0, t1 where given."""
    m, n = P.shape[:2]
    nan = np.full((m, 3), np.nan)
    t0, t1 = (nan if t is None else t for t in (t0, t1))
    B = bern(np.linspace(0, 1, n))
    X = P - np.einsum("n,mk->mnk", B[:, 0] + B[:, 1], P[:, 0]) - np.einsum("n,mk->mnk", B[:, 4] + B[:, 5], P[:, -1])
    M = np.zeros((m, 3, 12))
    A = np.zeros((m, n, 3, 12))
    for col, nn, tt, b in ((0, n0, t0, 1), (9, n1, t1, 4)):
        free = ~np.isfinite(nn[:, 0]) & ~np.isfinite(tt[:, 0])
        fr = np.zeros((m, 3, 3))
        fr[:, :, :2] = _frame(np.where(np.isfinite(nn), nn, [0, 0, 1.0]), tt)
        fr[free] = np.eye(3)
        A[:, :, :, col:col + 3] = B[:, b][None, :, None, None] * fr[:, None]
        M[:, :, col:col + 3] = fr
    for c, b in ((3, 2), (6, 3)):
        A[:, :, :, c:c + 3] = B[:, b][None, :, None, None] * np.eye(3)
    # the poles' second differences: the points of a short curve say where it
    # goes no better than the mesh is fine, and bent to them it snaked
    def second(Q):
        return STRAIGHT * (Q[:, :-2] - 2 * Q[:, 1:-1] + Q[:, 2:])
    base = np.stack([P[:, 0], P[:, 0], np.zeros((m, 3)), np.zeros((m, 3)), P[:, -1], P[:, -1]], axis=1)
    poles = np.zeros((m, 6, 3, 12))
    poles[:, 1, :, :3], poles[:, 4, :, 9:] = M[:, :, :3], M[:, :, 9:]
    poles[:, 2, :, 3:6] = poles[:, 3, :, 6:9] = np.eye(3)
    A = np.concatenate([A, second(poles)], axis=1).reshape(m, 3 * (n + 4), 12)
    x = _solve(A, np.concatenate([X, -second(base)], axis=1).reshape(m, 3 * (n + 4)))
    C = np.empty((m, 6, 3))
    C[:, 0], C[:, 5] = P[:, 0], P[:, -1]
    C[:, 1] = P[:, 0] + np.einsum("mkc,mc->mk", M[:, :, :3], x[:, :3])
    C[:, 4] = P[:, -1] + np.einsum("mkc,mc->mk", M[:, :, 9:], x[:, 9:])
    C[:, 2], C[:, 3] = x[:, 3:6], x[:, 6:9]
    return C


def _solve(A, b):
    """Batched least squares; columns of zeros give zero."""
    N = np.einsum("mri,mrj->mij", A, A)
    d = np.einsum("mii->mi", N)
    N = N + np.eye(N.shape[1]) * (1e-10 * d.max(axis=1))[:, None, None]
    return np.linalg.solve(N, np.einsum("mri,mr->mi", A, b)[..., None])[..., 0]


def _smooth(N, end=None):
    """Normals (m, n, 3) sampled evenly along curves, as poles of a quintic
    through both ends; `end` (m, 2, 3): the rates it turns at there, else
    fitted."""
    n = N.shape[1]
    B = bern(np.linspace(0, 1, n))
    c = np.zeros((len(N), 6, 3))
    c[:, 0], c[:, 5] = N[:, 0], N[:, -1]
    free = [1, 2, 3, 4]
    if end is not None:
        c[:, 1], c[:, 4] = N[:, 0] + end[:, 0] / D, N[:, -1] - end[:, 1] / D
        free = [2, 3]
    c[:, free] = np.einsum("in,mnk->mik", np.linalg.pinv(B[:, free]), N - np.einsum("ni,mik->mnk", B, c))
    return c


class Sheet:
    """One smooth height over a plane (a polynomial of degree D in both ways
    together) through curves P (k, q, 3) with their normals N (k, r, 3) at
    even parameters (nan: none), and nearly through loose points X.
    `ok`: it came within `tol` of all of them."""

    def __init__(self, P, N, X, n, tol):
        self.o, self.n = P.reshape(-1, 3).mean(axis=0), unit(n)
        self.e = _frame(self.n[None], np.full((1, 3), np.nan))[0]
        self.s = max(float(np.linalg.norm(P.reshape(-1, 3) - self.o, axis=1).max()), 1e-9)
        t = np.linspace(0, 1, P.shape[1])
        at = np.stack([[np.interp(np.linspace(0, 1, N.shape[1]), t, c[:, k]) for k in range(3)] for c in P]).transpose(0, 2, 1)
        on = np.isfinite(N[..., 0])
        q, m = at[on], N[on] @ np.column_stack([self.e, self.n])
        A, h = self._terms(P.reshape(-1, 3))
        B, g = self._terms(X)
        _, Au, Av = self._terms(q, True)
        w, lean = self.s / SAG, 1 / np.radians(LEAN)
        up = np.maximum(m[:, 2], 0.1)
        M = np.concatenate([w * A, w / 3 * B, lean * Au * up[:, None], lean * Av * up[:, None]])
        b = np.concatenate([w * h, w / 3 * g, -lean * m[:, 0], -lean * m[:, 1]])
        self.c = np.linalg.lstsq(M, b, rcond=1e-9)[0]
        self.ok = (self.s * max(np.abs(A @ self.c - h).max(), np.abs(B @ self.c - g).max()) < tol
                   and (not len(m) or m[:, 2].min() > 0.3))

    def _terms(self, q, slope=False):
        d = (q - self.o) / self.s
        x, y = d @ self.e[:, 0], d @ self.e[:, 1]
        ij = [(i, j) for i in range(D + 1) for j in range(D + 1 - i)]
        A = np.stack([x ** i * y ** j for i, j in ij], axis=1)
        if not slope:
            return A, d @ self.n
        return (A, np.stack([i * x ** max(i - 1, 0) * y ** j for i, j in ij], axis=1),
                np.stack([j * x ** i * y ** max(j - 1, 0) for i, j in ij], axis=1))

    def onto(self, q):
        A, h = self._terms(q)
        return q + (self.s * (A @ self.c - h))[:, None] * self.n

    def normal(self, q):
        _, Au, Av = self._terms(q, True)
        return unit(self.n - (Au @ self.c)[:, None] * self.e[:, 0] - (Av @ self.c)[:, None] * self.e[:, 1])


def along(C, N, end=None):
    """Normals (m, n, 3) sampled evenly along the curves C, smoothed as a
    quintic between their two ends (kept, with their rates `end` where
    given), then made square to the curve."""
    t = np.linspace(0, 1, N.shape[1])
    S = np.einsum("ni,mik->mnk", bern(t), _smooth(N, end))
    T = unit(np.einsum("ni,mik->mnk", slope(t), C))
    return unit(S - np.einsum("mnk,mnk->mn", S, T)[..., None] * T)


def corner_shape(node, n, C, N, weight=None, points=None):
    """How the surface curves at each node of the net: (count, 3, 3), the
    symmetric map W from a direction to how fast the normal turns against
    it. `node` (m, 2): each curve's end nodes (-1: none), n (count, 3) the
    nodes' normals, C the curves, N (m, n, 3) the normals sampled along them
    (nan: none, a crease, which only tells its own curvature), `weight` how
    much each curve counts.

    Two sides leaving a corner each fix the patch's twist there, and the
    two agree only if one symmetric W is behind both.

    `points` (k, q, 3): what the first k curves were drawn through, at even
    parameters. Bending a curve's ends to W moves its middle (by a third of
    the poles' move), so W is then chosen for all nodes at once to keep
    those curves on their points too: read off each curve's ends alone,
    it threw a 2 mm side up to 0.03 mm off a surface it can follow to 0.001."""
    A, b, at, ws = [], [], [], []
    weight = np.ones(len(C)) if weight is None else np.asarray(weight, float)
    e1 = _frame(n, np.full(n.shape, np.nan))
    has = np.isfinite(N[:, 0, 0])
    c = _smooth(np.where(np.isfinite(N), N, 0.0))
    for side, (p0, p1, p2) in enumerate(((0, 1, 2), (5, 4, 3))):
        ok = node[:, side] >= 0
        q = node[ok, side]
        v = D * (C[ok, p1] - C[ok, p0])
        speed = np.maximum(np.linalg.norm(v, axis=1), 1e-9)
        x = np.einsum("mk,mkj->mj", v / speed[:, None], e1[q])          # unit direction in the node's plane
        acc = D * (D - 1) * np.einsum("mk,mk->m", C[ok, p2] - 2 * C[ok, p1] + C[ok, p0], n[q]) / speed ** 2
        A.append(np.stack([x[:, 0] ** 2, 2 * x[:, 0] * x[:, 1], x[:, 1] ** 2], axis=1))
        b.append(acc)
        at.append(q)
        ws.append(weight[ok])
        dn = np.einsum("mk,mkj->mj", D * (c[ok, p1] - c[ok, p0]), e1[q]) / speed[:, None]
        h = has[ok]
        for r, z in enumerate((np.stack([x[:, 0], x[:, 1], 0 * speed], axis=1), np.stack([0 * speed, x[:, 0], x[:, 1]], axis=1))):
            A.append(z[h])
            b.append(-dn[h, r])
            at.append(q[h])
            ws.append(weight[ok][h])
    A, b, at, ws = (np.concatenate(x) for x in (A, b, at, ws))
    M, g = np.zeros((len(n), 3, 3)), np.zeros((len(n), 3))
    np.add.at(M, at, ws[:, None, None] * A[:, :, None] * A[:, None])
    np.add.at(g, at, (ws * b)[:, None] * A)
    if points is None or not len(points):
        w = np.einsum("mij,mj->mi", np.linalg.pinv(M, rcond=1e-4, hermitian=True), g)
    else:
        w = _on_points(node[:len(points)], n, C[:len(points)], points, e1, M, g)
    W = np.stack([w[:, [0, 1]], w[:, [1, 2]]], axis=1)
    # no curve turns further than TURN over its length at the rate it leaves
    # at: a node read tighter than that (on a crease the mesh has and the net
    # does not) keeps its form, less curved
    most = np.zeros(len(n))
    for side, (p0, p1) in enumerate(((0, 1), (5, 4))):
        ok = node[:, side] >= 0
        x = np.einsum("mk,mkj->mj", D * (C[ok, p1] - C[ok, p0]), e1[node[ok, side]])
        np.maximum.at(most, node[ok, side], np.linalg.norm(np.einsum("mij,mj->mi", W[node[ok, side]], x), axis=1))
    W *= np.minimum(1.0, TURN / np.maximum(most, 1e-12))[:, None, None]
    return np.einsum("mia,mab,mjb->mij", e1, W, e1)


def _on_points(node, n, C, P, e1, M, g):
    """corner_shape's least squares with the curves' distance to their points:
    its rows (M, g: curvatures, 1/mm) count by how well normals LEAN off
    tell one over a curve of that length, the points by the sag under an
    edge that leans so."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve

    q = P.shape[1]
    B = bern(np.linspace(0, 1, q))[1:-1]
    rows = np.zeros((len(C), q - 2, 3, 2, 3))             # point, axis; end, the three of W
    r = P[:, 1:-1] - np.einsum("ni,mik->mnk", B, C)
    size = np.linalg.norm(np.diff(C, axis=1), axis=2).sum(axis=1)
    for side, (p0, p1, p2) in enumerate(((0, 1, 2), (5, 4, 3))):
        k = node[:, side]
        v = D * (C[:, p1] - C[:, p0])
        x = np.einsum("mk,mkj->mj", v, e1[k])
        z = np.stack([x[:, 0] ** 2, 2 * x[:, 0] * x[:, 1], x[:, 1] ** 2], axis=1) / (D * (D - 1))
        have = np.einsum("mk,mk->m", C[:, p2] - 2 * C[:, p1] + C[:, p0], n[k])
        rows[:, :, :, side] = np.einsum("p,mk,mj->mpkj", B[:, p2], n[k], z)
        r += np.einsum("p,mk,m->mpk", B[:, p2], n[k], have)
    lean = np.radians(LEAN)
    rows /= (SAG * np.sqrt(q - 2))
    r = r / (SAG * np.sqrt(q - 2))
    H = np.einsum("mpkai,mpkbj->maibj", rows, rows).reshape(len(C), 6, 6)
    h = np.einsum("mpkai,mpk->mai", rows, r).reshape(len(C), 6)
    near = np.full(len(n), np.inf)                         # the shortest curve at each node
    for side in (0, 1):
        np.minimum.at(near, node[:, side], size)
    near[~np.isfinite(near)] = 1.0
    c = (near / (D * D * lean)) ** 2                       # (a fit of degree D turns at its ends by up to that times what it is off)
    M, g = M * c[:, None, None], g * c[:, None]
    M = M + 1e-4 * np.trace(M, axis1=1, axis2=2)[:, None, None] * np.eye(3)
    at = (3 * node[:, :, None] + np.arange(3)).reshape(len(C), 6)
    own = 3 * np.arange(len(n))[:, None] + np.arange(3)
    ij = [np.concatenate([np.repeat(at, 6, axis=1).ravel(), np.repeat(own, 3, axis=1).ravel()]),
          np.concatenate([np.tile(at, 6).ravel(), np.tile(own, 3).ravel()])]
    A = sp.csc_matrix((np.concatenate([H.ravel(), M.ravel()]), ij), (3 * len(n),) * 2)
    b = g.ravel() + np.bincount(at.ravel(), h.ravel(), 3 * len(n))
    return spsolve(A, b).reshape(-1, 3)


def settle(C, node, n, W):
    """The curves with their ends curving as their nodes do, and the rates
    (m, 2, 3) their normals turn at there."""
    C = C.copy()
    end = np.zeros((len(C), 2, 3))
    for side, (p0, p1, p2) in enumerate(((0, 1, 2), (5, 4, 3))):
        ok = np.flatnonzero(node[:, side] >= 0)
        q = node[ok, side]
        v = D * (C[ok, p1] - C[ok, p0])
        turn = np.einsum("mij,mj->mi", W[q], v)
        want = np.einsum("mk,mk->m", v, turn) / (D * (D - 1))
        have = np.einsum("mk,mk->m", C[ok, p2] - 2 * C[ok, p1] + C[ok, p0], n[q])
        C[ok, p2] += (want - have)[:, None] * n[q]
        end[ok, side] = turn if side else -turn
    return C, end


def fill(sides, normals, X, tol):
    """Poles (m, 6, 6, 3) of the patches with those sides, and the angle
    (m, 4) in degrees each keeps off the normals its sides carry.

    sides (m, 4, 6, 3): bottom and top along u, left and right along v.
    normals (m, 4, K, 3): along them, nan where a side carries none (a
    crease). X (m, q, q, 3): where the surface is at q even parameters
    each way, ends included.

    Where the sides bend further than one patch can follow, holding to the
    normals throws its inside off the surface: such a patch, more than
    `tol` further off than without them, holds to them less, and its angle
    says so."""
    m, q = len(X), X.shape[1]
    C = np.zeros((m, 6, 6, 3))
    C[:, :, 0], C[:, :, 5], C[:, 0, :], C[:, 5, :] = sides[:, 0], sides[:, 1], sides[:, 2], sides[:, 3]
    t = np.linspace(0, 1, K)
    Bt = bern(t)
    Bq = bern(np.linspace(0, 1, q))[1:-1]
    size = 0.5 * (np.linalg.norm(C[:, 0, 0] - C[:, 5, 5], axis=1) + np.linalg.norm(C[:, 0, 5] - C[:, 5, 0], axis=1))
    size = np.maximum(size, 1e-9)
    idx = lambda i, j: 4 * (i - 1) + (j - 1)
    rows = np.zeros((m, 4 * K, 16, 3))
    rhs = np.zeros((m, 4 * K))
    on = np.isfinite(normals[..., 0])
    Nn = np.where(on[..., None], normals, 0.0)
    # how long the cross derivative is along each side, from the ends'
    ends = [((0, 1), (5, 1), (0, 0), (5, 0)), ((0, 4), (5, 4), (0, 5), (5, 5)),
            ((1, 0), (1, 5), (0, 0), (0, 5)), ((4, 0), (4, 5), (5, 0), (5, 5))]
    span = np.empty((m, 4, K))
    for s in range(4):
        a, b, a0, b0 = ends[s]
        da, db = (np.linalg.norm(C[:, p[0], p[1]] - C[:, r[0], r[1]], axis=1) for p, r in ((a, a0), (b, b0)))
        span[:, s] = np.maximum(da[:, None] * (1 - t) + db[:, None] * t, 1e-3 * size[:, None])
        for k in range(K):
            r = s * K + k
            w = Nn[:, s, k] / span[:, s, k, None]
            for i in range(6):
                p = (i, 1) if s == 0 else (i, 4) if s == 1 else (1, i) if s == 2 else (4, i)
                e = (i, 0) if s == 0 else (i, 5) if s == 1 else (0, i) if s == 2 else (5, i)
                rhs[:, r] += Bt[k, i] * np.einsum("mk,mk->m", w, C[:, e[0], e[1]])
                if 0 < i < 5:
                    rows[:, r, idx(*p)] += Bt[k, i] * w
                else:
                    rhs[:, r] -= Bt[k, i] * np.einsum("mk,mk->m", w, C[:, p[0], p[1]])
    R = (X[:, 1:-1, 1:-1] - np.einsum("ia,mabk,jb->mijk", Bq, C, Bq)) / size[:, None, None, None]
    P = np.einsum("ia,jb->ijab", Bq[:, 1:5], Bq[:, 1:5]).reshape(-1, 16)
    # normal equations: the position rows are the same for every patch
    H = np.einsum("mrak,mrbl->makbl", rows, rows).reshape(m, 48, 48)
    h = np.einsum("mrak,mr->mak", rows, rhs).reshape(m, 48)
    N = np.zeros((m, 16, 3, 16, 3))
    # the poles evenly spread where the points leave them free
    E2 = np.zeros((4, 6))
    for i in range(4):
        E2[i, i:i + 3] = 1, -2, 1
    Eu, Ev = np.einsum("ia,jb->ijab", E2, np.eye(6)).reshape(-1, 36), np.einsum("ia,jb->ijab", np.eye(6), E2).reshape(-1, 36)
    Es = EVEN * np.concatenate([Eu, Ev])
    ins = np.array([6 * i + j for i in range(1, 5) for j in range(1, 5)])
    Eb = np.delete(Es, ins, axis=1)
    Es = Es[:, ins]
    rim = np.delete(C.reshape(m, 36, 3), ins, axis=1)
    for k in range(3):
        N[:, :, k, :, k] = (P.T @ P + Es.T @ Es) / size[:, None, None] ** 2
    N = N.reshape(m, 48, 48)
    g = (np.einsum("ra,mrk->mak", P, R.reshape(m, -1, 3)) / size[:, None, None]
         - np.einsum("ra,rb,mbk->mak", Es, Eb, rim) / size[:, None, None] ** 2).reshape(m, 48)

    def off(x, i):
        """Furthest the patches are from their points (mm)."""
        d = np.einsum("ra,mak->mrk", P, x.reshape(-1, 16, 3)) - R[i].reshape(len(i), -1, 3) * size[i, None, None]
        return np.linalg.norm(d, axis=2).max(axis=1)

    every = np.arange(m)
    x = np.linalg.solve(N, g[..., None])[..., 0]
    least = off(x, every)
    todo = every
    for hold in HOLD:
        y = np.linalg.solve(N[todo] + hold ** 2 * H[todo], (g[todo] + hold ** 2 * h[todo])[..., None])[..., 0]
        ok = off(y, todo) <= least[todo] + tol
        x[todo[ok]] = y[ok]
        todo = todo[~ok]
        if not len(todo):
            break
    x = x.reshape(m, 4, 4, 3)
    C[:, 1:5, 1:5] = x
    miss = (np.einsum("mrak,mak->mr", rows, x.reshape(m, 16, 3)) - rhs).reshape(m, 4, K)
    return C, np.degrees(np.abs(miss).max(axis=2)) * on.all(axis=2)
