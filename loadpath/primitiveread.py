"""Read the flats and cylinders a noisy mesh was made from, and cut the mesh along the edges where they meet.

A smooth cage rounds every crisp edge, and whether a line is found on the mesh at all depends on the layout. Nothing
here lays a cage. Regions are grown face by face from the flattest places, each about one plane or cylinder fitted to
it; the surfaces are then solved together under the relations the data supports (a shared direction, square to one,
the same axis, tangent), because a rounded edge truly touches its flats while two separate fits miss each other by
their error; and the mesh's own triangles are cut where one surface hands over to the next, so an edge's points come
in order along it and nothing is dragged sideways.

What decides, and where it comes from:
- the noise: the level at which the regions scatter by as much as they were allowed to (`noise_level`). A shape that
  is not flats and cylinders does not settle before the noise hides its edges, and is declined there unless nearly
  all of it is surfaces so large that nothing else could pass for them (`PROVEN`);
- how small a region may be: one independent bump of that noise (its wavelength, read off the largest region) for
  each number the surface needs. A direction the part already has is not read again, so a small flat square to a big
  one needs a third of the evidence;
- a sharp edge: the mesh stops short of the line where the two surfaces meet by no more than half a facet's diagonal
  on average. A real rounding smaller than about 1.7 facets reads as sharp; the mesh cannot tell the two apart.

Checked against the SO-ARM101 under arm degraded to the lumps, melt and wavelength read off a real generated truck
(evals/truth, level "measured": 0.018 mm, wavelength 5.5 mm): noise read 0.026 mm, wavelength 4.5-5.5 mm, radii 4.9-5.0
for 5 and 7.99 for 8. The rolling-ball fit at a cylinder end is checked on both SO-ARM101 arms and
on circular sections with known inside and outside radii.
"""
from collections import Counter, defaultdict

import numpy as np

try:
    import numba as nb
    njit = nb.njit
except ImportError:                                      # loadpath runs without numba; this is then far too slow to use
    nb = None

    def njit(*a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)

SEE = 4.0                 # a point this many standard errors off is not the surface's
LEAN = np.cos(np.radians(20.0))   # a face's smoothed normal leans no further from its surface's: twice a 10 degree smooth join
PROVE = 12                # independent bumps under a surface: more than the ten numbers of a cubic one that would bend instead
PROVEN = 0.85             # of the area so proven, where lumps hide the small edges: chosen between a boxy pod's 0.94 and a
                          # smooth mouse's 0.63-0.73 (five lots of lumps); arms with lumps that size read 0.3-0.4
SMOOTH = 4                # rings the normals are averaged over, the marching steps' own scatter out


class Surface:
    """A plane (normal d through c) or a cylinder (axis d through c, radius r)."""

    def __init__(self, kind, c, d, r=0.0, area=0.0, rms=0.0):
        self.kind, self.c, self.d, self.r, self.area, self.rms = kind, np.array(c, float), np.array(d, float), float(r), area, rms

    def copy(self):
        return Surface(self.kind, self.c, self.d, self.r, self.area, self.rms)

    def dist(self, X):
        if self.kind == "plane":
            return (X - self.c) @ self.d
        R = X - self.c
        return np.linalg.norm(R - (R @ self.d)[:, None] * self.d, axis=1) - self.r

    def normal(self, X):
        if self.kind == "plane":
            return np.broadcast_to(self.d, X.shape)
        R = X - self.c
        R = R - (R @ self.d)[:, None] * self.d
        return R / np.maximum(np.linalg.norm(R, axis=1), 1e-9)[:, None]

    def onto(self, X):
        return X - self.dist(X)[:, None] * self.normal(X)

    @property
    def numbers(self):
        return 3 if self.kind == "plane" else 5


def _unit(v):
    return v / np.linalg.norm(v)


def _frame(d):
    u = _unit(np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.7 else [0, 1.0, 0]))
    return u, np.cross(d, u)


# ---- regions -----------------------------------------------------------------------------------------------------

@njit(cache=True)
def _off(kind, c, a, r, x, n):
    d0, d1, d2 = x[0] - c[0], x[1] - c[1], x[2] - c[2]
    t = d0 * a[0] + d1 * a[1] + d2 * a[2]
    if kind == 0:
        return t, abs(a[0] * n[0] + a[1] * n[1] + a[2] * n[2])
    d0 -= t * a[0]
    d1 -= t * a[1]
    d2 -= t * a[2]
    h = np.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
    return h - r, abs(d0 * n[0] + d1 * n[1] + d2 * n[2]) / max(h, 1e-9)


@njit(cache=True)
def _flood(seed, kind, c, a, r, tol, lean, C, N, nbr, free, mark, stamp, out):
    d, q = _off(kind, c, a, r, C[seed], N[seed])
    if abs(d) > tol or q < lean:
        return 0
    n, h = 1, 0
    out[0] = seed
    mark[seed] = stamp
    while h < n:
        f = out[h]
        h += 1
        for k in range(3):
            g = nbr[f, k]
            if g < 0 or mark[g] == stamp or not free[g]:
                continue
            mark[g] = stamp
            d, q = _off(kind, c, a, r, C[g], N[g])
            if abs(d) < tol and q > lean:
                out[n] = g
                n += 1
    return n


@njit(cache=True)
def _fit_plane(J, C, A):
    c, w, H = np.zeros(3), 0.0, np.zeros((3, 3))
    for f in J:
        w += A[f]
        c += A[f] * C[f]
    c /= w
    for f in J:
        d = C[f] - c
        for i in range(3):
            for j in range(3):
                H[i, j] += A[f] * d[i] * d[j]
    return c, np.linalg.eigh(H)[1][:, 0].copy()


@njit(cache=True)
def _fit_cylinder(J, C, N, A, a, first, soft):
    """Least squares on the distance, large misses counted softly (past `soft`). The axis starts square to the
    normals, or at `a`."""
    m = len(J)
    step = max(m // 1500, 1)
    H = np.zeros((3, 3))
    if first:
        for f in J:
            for i in range(3):
                for j in range(3):
                    H[i, j] += A[f] * N[f, i] * N[f, j]
        a = np.linalg.eigh(H)[1][:, 0].copy()
    c, w = np.zeros(3), 0.0
    for f in J:
        w += A[f]
        c += A[f] * C[f]
    c /= w
    e = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.7 else np.array([0.0, 1.0, 0.0])
    u = np.cross(a, e)
    u /= np.sqrt((u * u).sum())
    v = np.cross(a, u)
    H, b = np.zeros((3, 3)), np.zeros(3)
    for f in J:
        d = C[f] - c
        x, y = (d * u).sum(), (d * v).sum()
        g = (x, y, 1.0)
        for i in range(3):
            b[i] += A[f] * g[i] * (x * x + y * y)
            for j in range(3):
                H[i, j] += A[f] * g[i] * g[j]
    for i in range(3):
        H[i, i] += 1e-9 * (H[0, 0] + H[1, 1])
    q = np.linalg.solve(H, b)
    r = np.sqrt(max(q[2] + (q[0] ** 2 + q[1] ** 2) / 4, 1e-9))
    o = c + q[0] / 2 * u + q[1] / 2 * v
    for _ in range(12):
        H, b, g = np.zeros((5, 5)), np.zeros(5), np.zeros(5)
        e = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.7 else np.array([0.0, 1.0, 0.0])
        u = np.cross(a, e)
        u /= np.sqrt((u * u).sum())
        v = np.cross(a, u)
        for k in range(0, m, step):
            f = J[k]
            d = C[f] - o
            t = (d * a).sum()
            p = d - t * a
            h = np.sqrt((p * p).sum())
            if h < 1e-9:
                continue
            p /= h
            res, nu, nv = h - r, (p * u).sum(), (p * v).sum()
            g[0], g[1], g[2], g[3], g[4] = -t * nu, -t * nv, -nu, -nv, -1.0
            w = A[f] / np.sqrt(1 + res * res / (soft * soft))
            for i in range(5):
                b[i] -= w * g[i] * res
                for j in range(5):
                    H[i, j] += w * g[i] * g[j]
        tr, tc = H[0, 0] + H[1, 1], H[2, 2] + H[3, 3] + H[4, 4]
        for i in range(5):
            H[i, i] += 1e-8 * (tr if i < 2 else tc) + 1e-12
        x = np.linalg.solve(H, b)
        a = a + x[0] * u + x[1] * v
        a /= np.sqrt((a * a).sum())
        o = o + x[2] * u + x[3] * v
        r += x[4]
        if not np.isfinite(r) or r <= 0 or r > 1e6:
            return o, a, -1.0
        if np.abs(x).max() < 1e-6:
            break
    return o + ((c - o) * a).sum() * a, a, r


@njit(cache=True)
def _regions(C, N, A, nbr, order, tol, lean, reach, amin, rlo, rhi):
    n = len(C)
    free, dead = np.ones(n, np.bool_), np.zeros(n, np.bool_)
    mark, stamp = np.zeros(n, np.int64), 0
    out, near, best = np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n, np.int64)
    lab, prims = -np.ones(n, np.int64), []
    for f in order:
        if not free[f] or dead[f]:
            continue
        stamp += 1
        m, h = 1, 0
        near[0] = f
        mark[f] = stamp
        while h < m:                                     # the seed: what is within reach over the surface and faces alike
            q = near[h]
            h += 1
            for k in range(3):
                g = nbr[q, k]
                if g < 0 or mark[g] == stamp or not free[g]:
                    continue
                mark[g] = stamp
                if ((C[g] - C[f]) ** 2).sum() < reach * reach and (N[g] * N[f]).sum() > 0.8:
                    near[m] = g
                    m += 1
        if m < 12:
            dead[f] = True
            continue
        top, bn, bk, bc, ba, br = 0.0, 0, 0, np.zeros(3), np.zeros(3), 0.0
        for kind in range(2):
            c, a, r, last, ar, k = np.zeros(3), np.zeros(3), 0.0, 0.0, 0.0, 0
            if kind == 0:
                c, a = _fit_plane(near[:m], C, A)
            else:
                c, a, r = _fit_cylinder(near[:m], C, N, A, a, True, tol)
                if r < 0:
                    continue
            for _ in range(12):
                stamp += 1
                k = _flood(f, kind, c, a, r, tol, lean, C, N, nbr, free, mark, stamp, out)
                if k < 12:
                    break
                ar = 0.0
                for i in range(k):
                    ar += A[out[i]]
                if kind == 0:
                    c, a = _fit_plane(out[:k], C, A)
                else:
                    c, a, r = _fit_cylinder(out[:k], C, N, A, a, False, tol)
                    if r < 0:
                        k = 0
                        break
                if ar <= last * 1.01:
                    break
                last = ar
            if k < 12 or (kind == 1 and (r > rhi or r < rlo)):
                continue
            score = ar * (1.0 if kind == 0 else 0.8)     # a cylinder has two more numbers to please: it must explain more
            if score > top:
                top, bn, bk, bc, ba, br = score, k, kind, c, a, r
                best[:k] = out[:k]
        ar, e = 0.0, 0.0
        for i in range(bn):
            ar += A[best[i]]
        if ar < amin:
            for i in range(m):
                dead[near[i]] = True
            continue
        for i in range(bn):
            g = best[i]
            lab[g] = len(prims)
            free[g] = False
            e += A[g] * _off(bk, bc, ba, br, C[g], N[g])[0] ** 2
        prims.append((bk, bc.copy(), ba.copy(), br, ar, np.sqrt(e / ar)))
    return lab, prims


class Mesh:
    """The mesh's arrays, once."""

    def __init__(self, mesh):
        import scipy.sparse as sp

        self.V, self.F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
        self.C, self.N = np.array(mesh.triangles_center, float), np.array(mesh.face_normals, float)
        self.A, self.adj = np.array(mesh.area_faces, float), np.asarray(mesh.face_adjacency)
        n = len(self.F)
        x = np.r_[self.adj, self.adj[:, ::-1]]
        x = x[np.argsort(x[:, 0], kind="stable")]
        k = np.arange(len(x)) - np.searchsorted(x[:, 0], x[:, 0])
        self.nbr = np.full((n, 3), -1)
        self.nbr[x[k < 3, 0], k[k < 3]] = x[k < 3, 1]
        self.h = float(np.median(mesh.edges_unique_length))
        G = sp.coo_matrix((np.ones(len(x)), (x[:, 0], x[:, 1])), shape=(n, n)).tocsr() + sp.identity(n)
        X, w = self.N * self.A[:, None], self.A.copy()
        for _ in range(SMOOTH):
            X, w = G @ X, G @ w
        s = np.linalg.norm(X, axis=1)
        self.Ns = X / np.maximum(s, 1e-12)[:, None]
        self.order = np.argsort(-s / np.maximum(w, 1e-12), kind="stable")   # flattest first

    def regions(self, sigma):
        """(region of each face or -1, [Surface]) when points may scatter by `sigma`."""
        size = float(np.linalg.norm(np.ptp(self.V, axis=0)))
        # a seed is a disc of the smoothed normals' own reach; no radius under a facet, none a chord of the part cannot tell from flat
        lab, pr = _regions(self.C, self.Ns, self.A, self.nbr, self.order, SEE * sigma, LEAN, 3.25 * self.h,
                           4 * self.h ** 2, self.h, size ** 2 / (8 * sigma))
        return lab, [Surface("plane" if k == 0 else "cylinder", c, a, r, ar, e) for k, c, a, r, ar, e in pr]


def noise_level(M):
    """(sigma, labels, surfaces, coarse) at the level where the regions scatter by what they were allowed, or None
    when there is none below a facet's size. Coarse: past what still shows a small edge, `SEE` sigma over half a
    facet's diagonal, where the noise alone moves a face as far as a sharp edge's rounding does."""
    def read(s):
        lab, P = M.regions(s)
        if not P:
            return np.inf, lab, P
        # the typical region of a few hundred facets: a small one fits its own bump, the largest carry the part's warp
        e = [p.rms for p in P if p.area >= 400 * M.A.mean()]
        return (np.median(e) / s if len(e) > 2 else np.inf), lab, P

    hi = M.h / np.sqrt(2) / SEE
    q, lab, P = read(hi)
    s = hi
    while q > 1 and s < M.h:
        s *= np.sqrt(2)
        q, lab, P = read(s)
    if q > 1:
        return None
    for _ in range(12):                                  # the scatter itself is the next guess: it settles from above
        t = max(q * s, M.h * 1e-4)
        if t > 0.9 * s:
            break
        q2, lab2, P2 = read(t)
        if q2 > 1:
            break
        s, q, lab, P = t, q2, lab2, P2
    return s, lab, P, s > hi


def _wavelength(M, lab, P, sigma):
    from .resurface import lump_wavelength

    w = []
    for k in np.argsort([-p.area for p in P])[:3]:
        J = np.flatnonzero(lab == k)
        try:
            w.append(lump_wavelength(M.C[J], P[k].dist(M.C[J])))
        except (ValueError, IndexError, np.linalg.LinAlgError):
            pass
    return max(float(np.median(w)) if w else 0.0, 2 * M.h)


def trusted(M, lab, P, sigma):
    """The regions with evidence for their numbers, pieces of one surface joined: (labels, surfaces, wavelength)."""
    wave = _wavelength(M, lab, P, sigma)
    bump = (wave / 2) ** 2
    big = [p for p in P if p.area >= 5 * bump]
    s0 = float(np.median([p.rms for p in big])) if big else sigma
    fit = [i for i, p in enumerate(P) if p.rms < 1.4 * s0 and p.area >= bump]     # 1.4: twice the variance is another surface
    sure = {i for i in fit if P[i].area >= P[i].numbers * bump}
    dirs = np.array([P[i].d for i in sure]).reshape(-1, 3)
    for i in fit:
        if i in sure or not len(dirs):
            continue
        X = M.C[lab == i]
        e = np.sort(np.linalg.eigvalsh(np.cov(X.T)))[1]
        c = np.abs(dirs @ P[i].d).max()
        if np.sqrt(max(1 - c * c, 0)) < SEE * s0 / np.sqrt(e) and P[i].area >= (P[i].numbers - 2) * bump:
            sure.add(i)
    L, Q = np.full(len(M.F), -1), []
    for i in sorted(sure, key=lambda i: -P[i].area):
        J = lab == i
        X = M.V[np.unique(M.F[J])]
        k = next((k for k, q in enumerate(Q) if q.kind == P[i].kind and np.sqrt((q.dist(X) ** 2).mean()) < 1.4 * s0), None)
        if k is None:
            k = len(Q)
            Q.append(P[i].copy())
        L[J] = k
    for k, q in enumerate(Q):
        J = np.flatnonzero(L == k)
        if q.kind == "plane":
            q.c, q.d = _fit_plane(J, M.C, M.A)
        else:
            c, d, r = _fit_cylinder(J, M.C, M.Ns, M.A, q.d, False, SEE * s0)
            if r > 0:
                q.c, q.d, q.r = c, d, r
        q.area = float(M.A[J].sum())
        q.rms = float(np.sqrt((M.A[J] * q.dist(M.C[J]) ** 2).sum() / q.area))
    return L, Q, s0, wave


# ---- the surfaces together ---------------------------------------------------------------------------------------

class Together:
    """The surfaces solved as one part: shared directions, then positions and radii under the tangencies and shared
    axes found where two regions touch."""

    def __init__(self, M, L, P, sigma, wave):
        self.M, self.P, self.s = M, P, sigma
        self.J = [np.flatnonzero(L == k) for k in range(len(P))]
        self.X, self.w = [M.C[j] for j in self.J], [M.A[j] for j in self.J]
        own = [p.copy() for p in P]
        free = np.array([self.rms(k) for k in range(len(P))])
        self._directions(wave)
        self.solve([])
        for k, p in enumerate(own):                      # a direction the region itself speaks against is its own again
            if self.rms(k) > 1.4 * sigma and self.rms(k) > 1.15 * free[k]:
                P[k].c, P[k].d, P[k].r = p.c, p.d, p.r
        self.rel = []

    def rms(self, k):
        return float(np.sqrt((self.w[k] * self.P[k].dist(self.X[k]) ** 2).sum() / self.w[k].sum()))

    def _directions(self, wave):
        P, se = self.P, []
        for k, p in enumerate(P):
            X, w = self.X[k], self.w[k]
            X = X - (X * w[:, None]).sum(0) / w.sum()
            e = np.sort(np.linalg.eigvalsh((X * w[:, None]).T @ X / w.sum()))[1] if p.kind == "plane" else ((X @ p.d) ** 2 * w).sum() / w.sum()
            se.append(self.s / np.sqrt(max(e, 1e-12)) / np.sqrt(max(w.sum() / (wave / 2) ** 2, 1)))
        order = np.argsort(se)
        lim = [max(SEE * s, np.radians(0.1)) for s in se]          # 0.1 degree: what a part is drawn or machined square to
        f = [P[order[0]].d]
        second = next((k for k in order if abs(P[k].d @ f[0]) < lim[k]), None)
        if second is not None:
            f.append(_unit(P[second].d - (P[second].d @ f[0]) * f[0]))
            f.append(np.cross(*f))
        group = list(f)
        for k in order:
            d = P[k].d
            g = max(group, key=lambda g: abs(g @ d))
            if np.sqrt(max(1 - (g @ d) ** 2, 0)) < lim[k]:
                P[k].d = g * np.sign(g @ d)
                continue
            for a in f:
                if abs(d @ a) < lim[k]:
                    d = _unit(d - (d @ a) * a)
            P[k].d = d
            group.append(d)

    def relate(self, L):
        """Tangencies between regions that touch, and shared axes, within the error of the two fits."""
        P, gap, R = self.P, SEE * self.s, []
        x = np.sort(L[self.M.adj], axis=1)
        x, n = np.unique(x[(x[:, 0] >= 0) & (x[:, 0] != x[:, 1])], axis=0, return_counts=True)
        for i, j in x[n >= 3].tolist():
            if P[i].kind == "cylinder" and P[j].kind == "plane":
                i, j = j, i
            p, q = P[i], P[j]
            if q.kind == "plane":
                continue
            if p.kind == "plane":
                if abs(p.d @ q.d) < 1e-6:
                    t = (q.c - p.c) @ p.d
                    if abs(abs(t) - q.r) < gap:
                        R.append(("flat", i, j, np.sign(t)))
            elif np.linalg.norm(np.cross(p.d, q.d)) < 1e-6:
                e = q.c - p.c
                t = np.linalg.norm(e - (e @ p.d) * p.d)
                if t > gap and abs(t - p.r - q.r) < gap:
                    R.append(("round", i, j, 1))
                elif t > gap and abs(t - abs(p.r - q.r)) < gap:
                    R.append(("round", i, j, -1))
        cy = [k for k, p in enumerate(P) if p.kind == "cylinder"]
        for a, i in enumerate(cy):
            for j in cy[a + 1:]:
                e = P[j].c - P[i].c
                if np.linalg.norm(np.cross(P[i].d, P[j].d)) < 1e-6 and np.linalg.norm(e - (e @ P[i].d) * P[i].d) < gap:
                    R.append(("axis", i, j, 0))
        self.rel = R
        self.solve(R)

    def solve(self, R):
        P = self.P
        o = np.cumsum([0] + [1 if p.kind == "plane" else 3 for p in P])
        uv = [_frame(p.d) for p in P]
        n = int(o[-1])
        for _ in range(8):
            H, b = np.zeros((n, n)), np.zeros(n)
            for k, p in enumerate(P):
                r, N, w = p.dist(self.X[k]), p.normal(self.X[k]), self.w[k]
                J = -np.ones((len(r), 1)) if p.kind == "plane" else -np.c_[N @ uv[k][0], N @ uv[k][1], np.ones(len(r))]
                h = (J * w[:, None]).T @ J
                s = slice(o[k], o[k + 1])
                H[s, s] = h + 1e-6 * np.trace(h) * np.eye(len(h))
                b[s] = -(J * w[:, None]).T @ r
            A, g = [], []

            def row(value, *parts):
                z = np.zeros(n)
                for at, v in parts:
                    z[at] += v
                A.append(z)
                g.append(value)

            def shift(k, d, s=1.0):
                return [(o[k], s * (uv[k][0] @ d)), (o[k] + 1, s * (uv[k][1] @ d))]

            for t, i, j, s in R:
                p, q = P[i], P[j]
                if t == "flat":
                    row(s * q.r - (q.c - p.c) @ p.d, (o[i], -1.0), *shift(j, p.d), (o[j] + 2, -s))
                    continue
                e = q.c - p.c
                e = e - (e @ p.d) * p.d
                if t == "axis":
                    for d in uv[i]:
                        row(-e @ d, *shift(j, d), *shift(i, d, -1.0))
                    continue
                t_ = np.linalg.norm(e)
                e = e / t_
                s1, s2 = (1.0, 1.0) if s > 0 else (np.sign(p.r - q.r) or 1.0, -(np.sign(p.r - q.r) or 1.0))
                row(s1 * p.r + s2 * q.r - t_, *shift(j, e), *shift(i, e, -1.0), (o[i] + 2, -s1), (o[j] + 2, -s2))
            if A:
                A, g = np.array(A), np.array(g)
                w = 1e8 * np.trace(H) / n                # the relations hold to 1e-8 of what the data could pull
                x = np.linalg.solve(H + w * A.T @ A, b + w * A.T @ g)
            else:
                x = np.linalg.solve(H, b)
            for k, p in enumerate(P):
                d = x[o[k]:o[k + 1]]
                if p.kind == "plane":
                    p.c = p.c + d[0] * p.d
                else:
                    p.c, p.r = p.c + d[0] * uv[k][0] + d[1] * uv[k][1], p.r + d[2]
            if np.abs(x).max() < 1e-9:
                break

    def lines(self):
        """{(i, j): (point, direction, across)} for each tangency: the line the two share."""
        T = {}
        for t, i, j, s in self.rel:
            p, q = self.P[i], self.P[j]
            if t == "flat":
                T[i, j] = (q.c - s * q.r * p.d, q.d, np.cross(p.d, q.d))
            elif t == "round":
                e = q.c - p.c
                e = _unit(e - (e @ p.d) * p.d)
                if s < 0 and p.r < q.r:
                    e = -e
                T[i, j] = (p.c + p.r * e, p.d, np.cross(e, p.d))
        return T


# ---- which surface each face belongs to --------------------------------------------------------------------------

@njit(cache=True)
def _spread(L, nbr, V, F, kind, c, a, r, tol):
    """Faces beside a region join it while all three corners lie within `tol` of its surface, nearest first; then a
    border's zigzag closes: a face with two neighbours of another surface it lies on is that surface's."""
    L = L.copy()
    z = np.zeros(3)

    def worst(f, k):
        m = 0.0
        for v in F[f]:
            m = max(m, abs(_off(kind[k], c[k], a[k], r[k], V[v], z)[0]))
        return m

    front = np.flatnonzero(L < 0)
    while len(front):
        new = -np.ones(len(front), np.int64)
        got = False
        for i, f in enumerate(front):
            best = tol
            for g in nbr[f]:
                if g >= 0 and L[g] >= 0:
                    d = worst(f, L[g])
                    if d < best:
                        best, new[i], got = d, L[g], True
        if not got:
            break
        for i, f in enumerate(front):
            if new[i] >= 0:
                L[f] = new[i]
        front = front[new < 0]
    for _ in range(6):
        ch = 0
        for f in range(len(L)):
            x, y, w = nbr[f]
            if x < 0 or y < 0 or w < 0:
                continue
            p, q, s = L[x], L[y], L[w]
            t = p if p == q or p == s else (q if q == s else -2)
            if t != -2 and t != L[f] and (t < 0 or worst(f, t) < tol):
                L[f] = t
                ch += 1
        if not ch:
            break
    return L


def spread(M, L, P, tol):
    if not P:
        return L.copy()
    return _spread(np.asarray(L, np.int64), M.nbr, M.V, M.F, np.array([0 if p.kind == "plane" else 1 for p in P]),
                   np.array([p.c for p in P]), np.array([p.d for p in P]), np.array([p.r for p in P]), float(tol))


def _sets(F, L, n):
    v, k = F.ravel(), np.repeat(L, 3)
    u = np.unique(np.c_[v[k >= 0], k[k >= 0]], axis=0)
    S = [()] * n
    cut = np.flatnonzero(np.diff(u[:, 0])) + 1
    for g in np.split(u, cut):
        if len(g):
            S[g[0, 0]] = tuple(g[:, 1].tolist())
    return S


def place(P, T, S, V, reach):
    """Each point onto every surface in its set (their meeting line, or corner): (points, which could not: the
    surfaces do not meet within `reach` of it)."""
    W, bad, G = V.copy(), np.zeros(len(V), bool), defaultdict(list)
    for v, s in enumerate(S):
        if s:
            G[s].append(v)
    for s, vs in G.items():
        X = V[vs]
        pair = next(((a, b) for x, a in enumerate(s) for b in s if a != b and (a, b) in T), None)
        if pair:                                         # tangent: the line itself, two near-parallel normals cannot find it
            o, d, _ = T[pair]
            X = o + ((X - o) @ d)[:, None] * d
            rest = [k for k in s if k not in pair]
            for _ in range(30 if rest else 0):
                r = np.stack([P[k].dist(X) for k in rest], 1)
                g = np.stack([P[k].normal(X) @ d for k in rest], 1)
                X = X - ((r * g).sum(1) / np.maximum((g * g).sum(1), 1e-3))[:, None] * d
        elif len(s) == 1:
            X = P[s[0]].onto(X)
        else:
            for _ in range(40):
                r = np.stack([P[k].dist(X) for k in s], 1)
                if np.abs(r).max() < 1e-9:
                    break
                N = np.stack([P[k].normal(X) for k in s], 1)
                X = X - np.einsum("nij,nj->ni", np.linalg.pinv(N, rcond=0.02), r)
        off = np.abs(np.stack([P[k].dist(X) for k in s], 1)).max(1)
        W[vs] = X
        bad[np.array(vs)[(off > 1e-3) | (np.linalg.norm(X - V[vs], axis=1) > reach)]] = True
    return W, bad


def edges(M, L, P, T, sigma):
    """The labels with every strip between two surfaces that is one sharp edge taken up by its two sides."""
    from scipy.spatial import cKDTree

    short = M.h / np.sqrt(2)                             # half a facet's diagonal, over the 45 degrees of a square edge
    G0 = spread(M, L, P, SEE * sigma)
    G = spread(M, G0, P, SEE * sigma + short)
    trust = np.flatnonzero((G0 < 0) & (G >= 0))
    if not len(trust):
        return G0
    S = _sets(M.F, G, len(M.V))
    new = np.zeros(len(M.V), bool)
    new[M.F[trust].ravel()] = True
    v = np.array([i for i in np.flatnonzero(new) if len(S[i]) >= 2], int)
    if not len(v):
        return G0
    W, bad = place(P, T, [S[i] for i in v], M.V[v], 4 * short)
    ok, pair = np.zeros(len(v), bool), defaultdict(list)
    for i, u in enumerate(v):
        if not bad[i]:
            pair[S[u][:2]].append(i)
    near = cKDTree(M.V).query(W)[0]
    for J in pair.values():                              # averaged along the edge: a single point is a facet's luck
        t = cKDTree(W[J])
        ok[J] = [near[J][n].mean() <= short for n in t.query_ball_point(W[J], 6 * M.h)]
    if not ok.any():
        return G0
    stay = cKDTree(M.V[v[ok]]).query(M.C[trust])[0]
    other = np.full(len(trust), np.inf)
    for X in (M.C[G < 0], M.V[v[~ok]]):                  # nearer to something left over: part of a real blend
        if len(X):
            other = np.minimum(other, cKDTree(X).query(M.C[trust])[0])
    H = G0.copy()
    H[trust[stay <= other]] = G[trust[stay <= other]]
    return spread(M, H, P, SEE * sigma)


def _side(P, T, L, M):
    """Which way across each tangency's line its second surface lies."""
    out = {}
    for (i, j), (o, d, x) in T.items():
        J = np.flatnonzero(L == j)
        out[i, j] = float(np.sign((M.A[J] * ((M.C[J] - o) @ x)).sum()) or 1.0)
    return out


def sides(M, L, P, T, sigma):
    """Faces beside a tangency's line by the side of it they are on: the two surfaces part so slowly there that the
    nearer one is noise."""
    L = L.copy()
    turn = _side(P, T, L, M)
    for _ in range(2):
        for (i, j), (o, d, x) in T.items():
            q = P[j]
            r = q.r if P[i].kind == "plane" else 1 / max(abs(1 / P[i].r - 1 / q.r), 1 / (P[i].r + q.r))
            n = np.cross(d, x)
            J = np.flatnonzero((L == i) | (L == j))
            X = M.C[J] - o
            across, band = X @ x, np.sqrt(2 * r * 6 * sigma)       # where they have parted by the fits' error
            e = M.adj[((L[M.adj[:, 0]] == i) & (L[M.adj[:, 1]] == j)) | ((L[M.adj[:, 0]] == j) & (L[M.adj[:, 1]] == i))]
            if not len(e):
                continue
            z, along = np.sort((M.C[e[:, 0]] - o) @ d), X @ d
            k = np.clip(np.searchsorted(z, along), 1, max(len(z) - 1, 1))
            gap = np.minimum(np.abs(along - z[np.minimum(k, len(z) - 1)]), np.abs(along - z[k - 1]))
            near = (np.abs(across) < 2 * band) & (np.abs(X @ n) < 12 * sigma) & (gap < 2 * M.h)
            L[J[near]] = np.where(across[near] * turn[i, j] > 0, j, i)
    return L


# ---- cutting the mesh along the edges ----------------------------------------------------------------------------

def _edges_of(F):
    return np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1), axis=0)


def _parts(e, same, n):
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    return connected_components(sp.coo_matrix((np.ones(int(same.sum())), (e[same, 0], e[same, 1])), shape=(n, n)), False)


def _score(P, T, turn, i, j, X):
    """Below 0 on surface i's side of where it meets j, above on j's."""
    for a, b, s in ((i, j, 1.0), (j, i, -1.0)):
        if (a, b) in T:
            o, _, x = T[a, b]
            return s * turn[a, b] * ((X - o) @ x)
    return np.abs(P[i].dist(X)) - np.abs(P[j].dist(X))


def _point_labels(M, L, P, T, turn, e):
    n = len(M.V)
    S, left = _sets(M.F, L, n), np.zeros(n, bool)
    out, B = np.full(n, -1), defaultdict(list)
    for v, s in enumerate(S):
        if len(s) == 1:
            out[v] = s[0]
        elif s:
            B[s].append(v)
    for s, vs in B.items():
        X, w = M.V[vs], np.zeros((len(vs), len(s)))
        for a in range(len(s)):
            for b in range(len(s)):
                if a != b:
                    w[:, a] += _score(P, T, turn, s[a], s[b], X) < 0
        d = np.stack([np.abs(P[k].dist(X)) for k in s], 1)
        out[vs] = np.array(s)[np.argmax(w - 1e-3 * d, 1)]
    # a patch under two facets each way shows no surface of its own: it joins the neighbour it lies nearest
    small = 4 * M.h ** 2
    for _ in range(6):
        _, c = _parts(e, out[e[:, 0]] == out[e[:, 1]], n)
        f = out[M.F]
        own = (f[:, 0] == f[:, 1]) & (f[:, 1] == f[:, 2])
        tiny = np.bincount(c[M.F[own, 0]], M.A[own], minlength=c.max() + 1) < small
        if not tiny[c].any():
            break
        x = np.r_[e, e[:, ::-1]]
        x = x[tiny[c[x[:, 0]]] & (c[x[:, 0]] != c[x[:, 1]])]
        near, member = defaultdict(Counter), defaultdict(list)
        for v in np.flatnonzero(tiny[c]):
            member[c[v]].append(v)
        for a, b in x:
            near[c[a]][int(out[b])] += 1
        before = out.copy()
        for q, ct in near.items():
            X = M.V[member[q]]
            out[member[q]] = min(ct, key=lambda t: (np.abs(P[t].dist(X)).mean() if t >= 0 else M.h / 4) - 1e-6 * ct[t])
        if (out == before).all():
            break
    return out


def _split(M, Lv, P, T, turn, e):
    """The mesh with every triangle whose corners belong to different surfaces cut where one hands over to the
    next: (points, faces, label of each face, surfaces of each point, points beside a blend)."""
    import scipy.sparse as sp

    n = len(M.V)
    e = e[Lv[e[:, 0]] != Lv[e[:, 1]]]
    at = sp.csr_matrix((np.arange(1, len(e) + 1), (e[:, 0], e[:, 1])), shape=(n, n))
    la, lb, t = Lv[e[:, 0]], Lv[e[:, 1]], np.full(len(e), 0.5)
    for i, j in np.unique(np.c_[la, lb], axis=0).tolist():
        if min(i, j) < 0:
            continue
        m = np.flatnonzero((la == i) & (lb == j))
        a, b = _score(P, T, turn, i, j, M.V[e[m, 0]]), _score(P, T, turn, i, j, M.V[e[m, 1]])
        ok = (a < 0) & (b > 0)
        t[m[ok]] = (a / np.where(ok, a - b, 1))[ok]
    t = np.clip(t, 0.1, 0.9)[:, None]                    # no sliver: the point goes onto the line afterwards anyway
    f = Lv[M.F]
    kinds = 1 + (f[:, 1] != f[:, 0]) + ((f[:, 2] != f[:, 0]) & (f[:, 2] != f[:, 1]))

    def mid(a, b):
        if not len(a):                                   # scipy gives no array back for no entries
            return np.zeros(0, np.int64)
        return n - 1 + np.asarray(at[np.minimum(a, b), np.maximum(a, b)]).ravel()

    F, L = [M.F[kinds == 1]], [f[kinds == 1, 0]]
    X = M.F[kinds == 2]
    g, r = Lv[X], np.arange(len(X))
    odd = np.where(g[:, 0] == g[:, 1], 2, np.where(g[:, 1] == g[:, 2], 0, 1))
    b, a1, a2 = X[r, odd], X[r, (odd + 1) % 3], X[r, (odd + 2) % 3]
    p, q = mid(b, a1), mid(b, a2)
    F += [np.c_[b, p, q], np.c_[p, a1, a2], np.c_[p, a2, q]]
    L += [Lv[b], Lv[a1], Lv[a1]]
    Y = M.F[kinds == 3]
    c = n + len(e) + np.arange(len(Y))
    for k in range(3):
        v, w, u = Y[:, k], Y[:, (k + 1) % 3], Y[:, (k + 2) % 3]
        F += [np.c_[v, mid(v, w), c], np.c_[v, c, mid(u, v)]]
        L += [Lv[v], Lv[v]]
    W = np.r_[M.V, M.V[e[:, 0]] * (1 - t) + M.V[e[:, 1]] * t, M.V[Y].mean(1)]
    S = [(k,) if k >= 0 else () for k in Lv.tolist()]
    S += [tuple(sorted(k for k in x if k >= 0)) for x in zip(la.tolist(), lb.tolist())]
    S += [tuple(sorted(k for k in x if k >= 0)) for x in Lv[Y].tolist()]
    seam = np.r_[np.zeros(n, bool), np.ones(len(W) - n, bool)]
    return W, np.concatenate(F), np.concatenate(L), S, seam


def _even(W, F, S, seam, P, rounds=15):
    """Points inside one surface slide in it to even out; edges and corners stay."""
    import scipy.sparse as sp

    e = _edges_of(F)
    e = np.r_[e, e[:, ::-1]]
    B = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(W),) * 2)
    B = sp.diags(1 / np.maximum(np.asarray(B.sum(1)).ravel(), 1)) @ B
    one = np.array([s[0] if len(s) == 1 and not q else -1 for s, q in zip(S, seam)])
    by = [np.flatnonzero(one == k) for k in range(len(P))]
    for _ in range(rounds):
        X = B @ W
        for k, v in enumerate(by):
            if len(v):
                W[v] = P[k].onto(0.5 * W[v] + 0.5 * X[v])
    return W


def cut(M, L, P, T, rounds=4):
    """The mesh cut along the edges, its points on their surfaces: (points, faces, label of each face; -1 where no
    read surface holds: a blend)."""
    from scipy.spatial import cKDTree

    turn, e, L, tree = _side(P, T, L, M), _edges_of(M.F), L.copy(), cKDTree(M.C)
    for i in range(rounds):
        W, F, Lf, S, seam = _split(M, _point_labels(M, L, P, T, turn, e), P, T, turn, e)
        X, bad = place(P, T, S, W, 2 * M.h)
        if not bad.any() or i == rounds - 1:
            break
        for v in np.flatnonzero(bad):                    # two surfaces that never meet where the mesh has them meet: the smaller lets go
            if S[v]:
                near = np.array(tree.query_ball_point(W[v], 1.5 * M.h), int)
                L[near[L[near] == min(S[v], key=lambda k: P[k].area)]] = -1
    if bad.any():                                        # still: a small blend, two rings wide, back on the mesh
        X[bad] = W[bad]
        f = bad[F].any(1)
        for _ in range(2):
            f = np.isin(F, np.unique(F[f])).any(1)
        Lf = np.where(f, -1, Lf)
        off = np.ones(len(W), bool)
        off[F[Lf >= 0].ravel()] = False
        X[off] = W[off]
        S = [() if o else s for s, o in zip(S, off)]
    return _even(X, F, S, seam, P), F, Lf


def thin(M, G, n):
    """Which of the n surfaces are too narrow for the mesh to show: most of their area is in facets that touch no
    point inside the surface, so what they say is their neighbours' edge, blunted by the mesh."""
    lo, hi = np.full(len(M.V), n), np.full(len(M.V), -2)
    np.minimum.at(lo, M.F.ravel(), np.repeat(G, 3))
    np.maximum.at(hi, M.F.ravel(), np.repeat(G, 3))
    on, own = G >= 0, (lo == hi)[M.F].any(1)
    return np.bincount(G[on & own], M.A[on & own], n) < np.bincount(G[on], M.A[on], n) / 2


def facets(M, G, P, T, wave):
    """Which surfaces are only facets of a rounder one: along most of their border they meet a neighbour at
    an angle its own faces may lean by (`LEAN`), and not on a line where the two are tangent, and they rest on too few bumps (`PROVE`) to say the edge between
    them is real. A dome read as a dozen strips of cylinder is a blend."""
    f, g = np.repeat(np.arange(len(G)), 3), M.nbr.ravel()
    on = (g >= 0) & (G[f] >= 0) & (G[g] > G[f])
    f, g = f[on], g[on]
    X, false = (M.C[f] + M.C[g]) / 2, np.zeros(len(P))
    f3, g3 = np.repeat(np.arange(len(G)), 3), M.nbr.ravel()
    rim = np.bincount(G[f3][(G[f3] >= 0) & (G[g3] != G[f3])], minlength=len(P))
    for i, j in np.unique(np.c_[G[f], G[g]], axis=0):
        if (i, j) in T or (j, i) in T:
            continue
        q = (G[f] == i) & (G[g] == j)
        if np.median(np.abs((P[i].normal(X[q]) * P[j].normal(X[q])).sum(1))) > LEAN:
            false[[i, j]] += q.sum()
    return (2 * false > rim) & (np.array([p.area for p in P]) < PROVE * (wave / 2) ** 2)


def read(mesh, progress=None):
    """Everything above on a closed mesh: dict(points, faces, labels, surfaces, tangent, sigma, wavelength, h,
    share: how much of the area is read as flat or cylinder), or None when the shape is not made of them."""
    M = Mesh(mesh)
    got = noise_level(M)
    if got is None or not got[2]:
        return None
    sigma, lab, P, coarse = got
    L, P, sigma, wave = trusted(M, lab, P, sigma)
    proven = sum(p.area for p in P if p.area >= PROVE * (wave / 2) ** 2) / M.A.sum()
    if not P or (coarse and proven < PROVEN):
        return None
    if progress:
        progress(f"flats and cylinders: {len(P)} read, noise {sigma:.4f} mm over {wave:.1f} mm")
    while True:
        t = Together(M, L, P, sigma, wave)
        G = spread(M, L, P, 6 * sigma)
        for _ in range(2):
            t.relate(G)
            G = edges(M, L, P, t.lines(), sigma)
        T = t.lines()
        keep = ~(facets(M, G, P, T, wave) | thin(M, G, len(P)))
        if keep.all():
            break
        L = np.where(L >= 0, np.where(keep, np.cumsum(keep) - 1, -1)[L], -1)
        P = [p for p, k in zip(P, keep) if k]
        if not P:
            return None
    W, F, Lf = cut(M, sides(M, G, P, T, sigma), P, T)
    a = np.linalg.norm(np.cross(W[F[:, 1]] - W[F[:, 0]], W[F[:, 2]] - W[F[:, 0]]), axis=1)
    return dict(points=W, faces=F, labels=Lf, surfaces=P, tangent=T, sigma=sigma, wavelength=wave, h=M.h,
                share=float(a[Lf >= 0].sum() / a.sum()))


class Torus:
    """A ring torus. Its centre circle has radius major, the rolling ball radius r."""

    kind = "torus"

    def __init__(self, c, d, major, r):
        self.c, self.d, self.major, self.r = c, d, major, r

    def dist(self, X):
        D = X - self.c
        z = D @ self.d
        rho = np.linalg.norm(D - z[:, None] * self.d, axis=1)
        return np.hypot(rho - self.major, z) - self.r


def corner(X, plane, cylinder, sigma):
    """Quarter-round tangent to a plane and the end of a cylinder normal to it.

    In an axial section the distances x and y in from the two tangents obey
    (x-r)^2 + (y-r)^2 = r^2. Only the larger root puts both contacts on the
    far side of the sample. The median seeds an orthogonal-distance fit.
    """
    if not len(X) or 1 - abs(plane.d @ cylinder.d) > 1e-12:
        return None
    x, y = cylinder.dist(X), plane.dist(X)
    side, up = np.sign(np.median(x)), np.sign(np.median(y))
    if not side or not up:
        return None
    x, y = side * x, up * y
    r = np.median(x + y + np.sqrt(2 * np.maximum(x * y, 0)))
    if r <= 0:
        return None
    for _ in range(10):
        h = np.hypot(r - x, r - y)
        g = (2 * r - x - y) / np.maximum(h, 1e-12) - 1
        if g @ g < 1e-12:
            return None
        step = g @ (h - r) / (g @ g)
        r -= step
        if abs(step) < 1e-9:
            break
    major = cylinder.r + side * r
    if r <= 0 or major <= r or max(np.median(x), np.median(y)) > r:
        return None
    centre = plane.onto(cylinder.c[None])[0] + up * r * plane.d
    torus = Torus(centre, plane.d, major, r)
    if np.sqrt(np.mean(torus.dist(X) ** 2)) <= sigma:
        return torus
