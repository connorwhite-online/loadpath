"""scipy.ndimage.map_coordinates(G, coords, order=1, mode="nearest") compiled and
threaded over the points (numba, nogil). Each value is the eight corner
values summed a-outer, c-inner, each times wa * wb * wc in double, as
fieldjit._tri does (that one is checked against scipy bit for bit), cast
to the grid's dtype as map_coordinates hands it back. The signed-distance
shapes (shapes.MeshShape, Sweep, enclosure._GridShape) sample a few
million points per grid; map_coordinates was a quarter of their time
(2026-12-03 speed push, docs/development-notes/SPEED-LOG.md). `grid_sdf`,
`bilinear` and `box` do the whole read of a MeshShape or GridSDF, a
HeightField and a Box in one pass each, with the numpy expressions' own
order of operations: the same bits (tests/test_shapes_sign.py).

`sample` falls back to scipy without numba, for an integer or a
non-3-D grid, or with LOADPATH_TRILERP=scipy.
"""
from __future__ import annotations

import os

import numpy as np

try:
    import numba as nb
    from . import meshops as _meshops  # noqa: F401 - caps numba's threads (LOADPATH_THREADS)
except ImportError:  # pragma: no cover
    nb = None


def available() -> bool:
    return nb is not None and os.environ.get("LOADPATH_TRILERP") != "scipy"


if nb is not None:
    @nb.njit(cache=True, nogil=True, parallel=True)
    def _sample(G, X, Y, Z, out):
        n0, n1, n2 = G.shape
        for p in nb.prange(X.shape[0]):
            x, y, z = X[p], Y[p], Z[p]
            fx, fy, fz = np.floor(x), np.floor(y), np.floor(z)
            tx, ty, tz = x - fx, y - fy, z - fz
            i, j, k = int(fx), int(fy), int(fz)
            t = 0.0
            for a in range(2):
                ia = min(max(i + a, 0), n0 - 1)
                wa = 1.0 - tx if a == 0 else tx
                for b in range(2):
                    jb = min(max(j + b, 0), n1 - 1)
                    wb = 1.0 - ty if b == 0 else ty
                    for c in range(2):
                        kc = min(max(k + c, 0), n2 - 1)
                        wc = 1.0 - tz if c == 0 else tz
                        t += np.float64(G[ia, jb, kc]) * wa * wb * wc
            out[p] = t

    @nb.njit(cache=True, nogil=True)
    def _grid_sdf_few(G, P, origin, pitch, shift, lo, hi, least, out):
        n0, n1, n2 = G.shape
        zero = np.zeros(1, G.dtype)
        for p in range(P.shape[0]):
            x = (P[p, 0] - origin[0]) / pitch - shift
            y = (P[p, 1] - origin[1]) / pitch - shift
            z = (P[p, 2] - origin[2]) / pitch - shift
            if 0 <= x <= n0 - 1 and 0 <= y <= n1 - 1 and 0 <= z <= n2 - 1:
                i, j, k = nb.uint64(x), nb.uint64(y), nb.uint64(z)
                u, v, w = (min(i + nb.uint64(1), nb.uint64(n0 - 1)), min(j + nb.uint64(1), nb.uint64(n1 - 1)),
                           min(k + nb.uint64(1), nb.uint64(n2 - 1)))
                tx, ty, tz = x - i, y - j, z - k
                sx, sy, sz = 1.0 - tx, 1.0 - ty, 1.0 - tz
                t = np.float64(G[i, j, k]) * sx * sy * sz
                t += np.float64(G[i, j, w]) * sx * sy * tz
                t += np.float64(G[i, v, k]) * sx * ty * sz
                t += np.float64(G[i, v, w]) * sx * ty * tz
                t += np.float64(G[u, j, k]) * tx * sy * sz
                t += np.float64(G[u, j, w]) * tx * sy * tz
                t += np.float64(G[u, v, k]) * tx * ty * sz
                t += np.float64(G[u, v, w]) * tx * ty * tz
                out[p] = zero.dtype.type(t)
            else:
                q0 = max(max(lo[0] - P[p, 0], P[p, 0] - hi[0]), 0.0)
                q1 = max(max(lo[1] - P[p, 1], P[p, 1] - hi[1]), 0.0)
                q2 = max(max(lo[2] - P[p, 2], P[p, 2] - hi[2]), 0.0)
                out[p] = max(np.sqrt(q0 * q0 + q1 * q1 + q2 * q2), least)

    @nb.njit(cache=True, nogil=True, parallel=True)
    def _grid_sdf(G, P, origin, pitch, shift, lo, hi, least, out):
        n, size = P.shape[0], 4096
        for c in nb.prange((n + size - 1) // size):
            i, j = c * size, min((c + 1) * size, n)
            _grid_sdf_few(G, P[i:j], origin, pitch, shift, lo, hi, least, out[i:j])

    @nb.njit(cache=True, nogil=True)
    def _past_grid(G, P, origin, pitch, shift, lo, hi, least, a, b, reach, slip, out):
        n, m = P.shape[0], 0
        at, w, Q = np.empty(n, np.int64), np.empty(n), np.empty((n, 3))
        for p in range(n):
            for c in range(3):
                Q[m, c] = min(max(P[p, c], a[c]), b[c])
            u, v, t = P[p, 0] - Q[m, 0], P[p, 1] - Q[m, 1], P[p, 2] - Q[m, 2]
            w[m] = np.sqrt(u * u + v * v + t * t)
            if 0.0 < w[m] < reach:
                at[m] = p
                m += 1
        edge = np.empty(m)
        _grid_sdf_few(G, Q[:m], origin, pitch, shift, lo, hi, least, edge)
        for q in range(m):
            out[at[q]] = max(out[at[q]], edge[q] - w[q] - slip)

    @nb.njit(cache=True, nogil=True, parallel=True)
    def _bilinear(F, U, V, u0, v0, step, out):
        """F[m] (each a height grid) at the plane coordinates U, V into out[m]."""
        m, nu, nv = F.shape
        for p in nb.prange(U.shape[0]):
            fi = min(max((U[p] - u0) / step, 0.0), nu - 1.000001)
            fj = min(max((V[p] - v0) / step, 0.0), nv - 1.000001)
            i, j = int(np.floor(fi)), int(np.floor(fj))
            a, b = fi - i, fj - j
            for q in range(m):
                out[q, p] = ((1 - a) * (1 - b) * F[q, i, j] + a * (1 - b) * F[q, i + 1, j]
                             + (1 - a) * b * F[q, i, j + 1] + a * b * F[q, i + 1, j + 1])

    # (one thread: field graphs read boxes from pools of their own)
    @nb.njit(cache=True, nogil=True)
    def _box(P, c, h, out):
        for p in range(P.shape[0]):
            q0, q1, q2 = abs(P[p, 0] - c[0]) - h[0], abs(P[p, 1] - c[1]) - h[1], abs(P[p, 2] - c[2]) - h[2]
            a, b, d = max(q0, 0.0), max(q1, 0.0), max(q2, 0.0)
            out[p] = np.sqrt(a * a + b * b + d * d) + min(max(max(q0, q1), q2), 0.0)


# Points from which the kernels below take over from the shapes' own numpy
MANY = 20_000


def many(p, G=None, least: int | None = None) -> bool:
    """Whether the kernels take these points: a big (n, 3) float array, finite. least: how big, or None for MANY."""
    return (available() and isinstance(p, np.ndarray) and p.ndim == 2 and p.shape[1] == 3
            and len(p) >= (MANY if least is None else least)
            and p.dtype == np.float64 and (G is None or G.dtype.kind == "f") and bool(np.isfinite(p).all()))


def grid_sdf(G, p, origin, pitch, shift, lo, hi, least):
    """A sampled distance grid at p, `shift` cells in from its origin; past
    the grid the distance to the box lo..hi, at least `least`. Fewer than
    MANY points on the caller's own thread: a placement asks 1500 at a time,
    and waking the others costs more than reading them."""
    out = np.empty(len(p))
    few = len(p) < MANY
    read = _grid_sdf_few if few else _grid_sdf
    read(G, np.ascontiguousarray(p) if few else p, np.asarray(origin, float), float(pitch), float(shift),
         np.asarray(lo, float), np.asarray(hi, float), float(least), out)
    return out


def past_grid(d, G, p, origin, pitch, shift, lo, hi, least, reach, slip):
    """d (grid_sdf at p) raised, in place, at the points up to `reach` past
    the grid's outer samples (`slip` mm in from them): the value there less
    the way from there and `slip`, where that is more."""
    n = np.asarray(G.shape)
    a, b = origin + shift * pitch, origin + (n - 1 + shift) * pitch
    _past_grid(G, np.ascontiguousarray(p), np.asarray(origin, float), float(pitch), float(shift), np.asarray(lo, float),
               np.asarray(hi, float), float(least), a + slip, b - slip, float(reach), float(slip), d)
    return d


def bilinear(fields, u, v, origin, step):
    """Each of `fields` (equal height grids) at the plane coordinates (u, v)."""
    out = np.empty((len(fields), len(u)))
    _bilinear(np.stack(fields).astype(float), u, v, float(origin[0]), float(origin[1]), float(step), out)
    return out


def box(p, lo, hi):
    out = np.empty(len(p))
    _box(p, 0.5 * (lo + hi), 0.5 * (hi - lo), out)
    return out


def sample(G, coords):
    """map_coordinates(G, coords, order=1, mode="nearest"); coords (3, N)."""
    from scipy import ndimage
    G = np.asarray(G)
    coords = np.asarray(coords)
    if not available() or G.ndim != 3 or G.dtype.kind != "f" or coords.shape[1] < 2000:
        return ndimage.map_coordinates(G, coords, order=1, mode="nearest")
    # NaN or huge coordinates: leave them to scipy
    X, Y, Z = (np.ascontiguousarray(coords[i], np.float64) for i in range(3))
    if not (np.isfinite(X).all() and np.isfinite(Y).all() and np.isfinite(Z).all()) \
            or max(np.abs(X).max(), np.abs(Y).max(), np.abs(Z).max()) > 1e9:
        return ndimage.map_coordinates(G, coords, order=1, mode="nearest")
    out = np.empty(X.shape[0], np.float64)
    _sample(G, X, Y, Z, out)
    return out.astype(G.dtype, copy=False)


if nb is not None:
    @nb.njit(cache=True, nogil=True)
    def _to_face(px, py, pz, A, B, C, out):
        """The point of triangle ABC nearest to p, into out; its distance squared (Ericson, Real-Time Collision Detection, 5.1.5)."""
        abx, aby, abz = B[0] - A[0], B[1] - A[1], B[2] - A[2]
        acx, acy, acz = C[0] - A[0], C[1] - A[1], C[2] - A[2]
        apx, apy, apz = px - A[0], py - A[1], pz - A[2]
        d1, d2 = abx * apx + aby * apy + abz * apz, acx * apx + acy * apy + acz * apz
        bpx, bpy, bpz = px - B[0], py - B[1], pz - B[2]
        d3, d4 = abx * bpx + aby * bpy + abz * bpz, acx * bpx + acy * bpy + acz * bpz
        cpx, cpy, cpz = px - C[0], py - C[1], pz - C[2]
        d5, d6 = abx * cpx + aby * cpy + abz * cpz, acx * cpx + acy * cpy + acz * cpz
        va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
        if d1 <= 0 and d2 <= 0:
            v, w = 0.0, 0.0
        elif d3 >= 0 and d4 <= d3:
            v, w = 1.0, 0.0
        elif d6 >= 0 and d5 <= d6:
            v, w = 0.0, 1.0
        elif vc <= 0 and d1 >= 0 and d3 <= 0:
            v, w = d1 / (d1 - d3), 0.0
        elif vb <= 0 and d2 >= 0 and d6 <= 0:
            v, w = 0.0, d2 / (d2 - d6)
        elif va <= 0 and d4 - d3 >= 0 and d5 - d6 >= 0:
            w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
            v = 1.0 - w
        else:
            t = va + vb + vc
            if t == 0.0:                                    # a needle: its corners are its neighbours' too
                v, w = 0.0, 0.0
            else:
                v, w = vb / t, vc / t
        out[0], out[1], out[2] = A[0] + v * abx + w * acx, A[1] + v * aby + w * acy, A[2] + v * abz + w * acz
        return (px - out[0]) ** 2 + (py - out[1]) ** 2 + (pz - out[2]) ** 2

    @nb.njit(cache=True, nogil=True, parallel=True)
    def _near_faces(V, F, origin, pitch, reach, want, d2, face, foot):
        n0, n1, n2 = want.shape
        jobs = min(n0, 64)
        for job in nb.prange(jobs):
            a, b = job * n0 // jobs, (job + 1) * n0 // jobs
            lo, hi, q = np.empty(3), np.empty(3), np.empty(3)
            for f in range(F.shape[0]):
                A, B, C = V[F[f, 0]], V[F[f, 1]], V[F[f, 2]]
                for k in range(3):
                    lo[k], hi[k] = min(A[k], B[k], C[k]), max(A[k], B[k], C[k])
                i0 = max(a, int(np.ceil((lo[0] - reach - origin[0]) / pitch - 0.5)))
                i1 = min(b - 1, int(np.floor((hi[0] + reach - origin[0]) / pitch - 0.5)))
                if i1 < i0:
                    continue
                j0 = max(0, int(np.ceil((lo[1] - reach - origin[1]) / pitch - 0.5)))
                j1 = min(n1 - 1, int(np.floor((hi[1] + reach - origin[1]) / pitch - 0.5)))
                k0 = max(0, int(np.ceil((lo[2] - reach - origin[2]) / pitch - 0.5)))
                k1 = min(n2 - 1, int(np.floor((hi[2] + reach - origin[2]) / pitch - 0.5)))
                for i in range(i0, i1 + 1):
                    x = origin[0] + (i + 0.5) * pitch
                    bx = max(lo[0] - x, x - hi[0], 0.0) ** 2
                    for j in range(j0, j1 + 1):
                        y = origin[1] + (j + 0.5) * pitch
                        by = bx + max(lo[1] - y, y - hi[1], 0.0) ** 2
                        for k in range(k0, k1 + 1):
                            z = origin[2] + (k + 0.5) * pitch
                            if not want[i, j, k] or by + max(lo[2] - z, z - hi[2], 0.0) ** 2 >= d2[i, j, k]:
                                continue
                            d = _to_face(x, y, z, A, B, C, q)
                            if d < d2[i, j, k]:
                                d2[i, j, k], face[i, j, k] = d, f
                                foot[i, j, k, 0], foot[i, j, k, 1], foot[i, j, k, 2] = q[0], q[1], q[2]


def near_faces(V, F, origin, pitch, want, reach):
    """For the nodes `want` of a grid: distance to the nearest face of a mesh, that face and the point on it, exact up to `reach` mm
    (infinite past it). libigl's answer where it is not installed: each face looks at the nodes round it."""
    d2 = np.where(want, float(reach) ** 2 * (1 + 1e-12), 0.0)
    face, foot = np.full(want.shape, -1, np.int64), np.empty((*want.shape, 3))
    _near_faces(np.ascontiguousarray(V, float), np.ascontiguousarray(F, np.int64), np.asarray(origin, float), float(pitch), float(reach),
                np.ascontiguousarray(want), d2, face, foot)
    face, foot = face[want], foot[want]
    return np.where(face >= 0, np.sqrt(d2[want]), np.inf), face, foot
