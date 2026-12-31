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

    @nb.njit(cache=True, nogil=True, parallel=True)
    def _grid_sdf(G, P, origin, pitch, shift, lo, hi, least, out):
        n0, n1, n2 = G.shape
        zero = np.zeros(1, G.dtype)
        for p in nb.prange(P.shape[0]):
            x = (P[p, 0] - origin[0]) / pitch - shift
            y = (P[p, 1] - origin[1]) / pitch - shift
            z = (P[p, 2] - origin[2]) / pitch - shift
            if 0 <= x <= n0 - 1 and 0 <= y <= n1 - 1 and 0 <= z <= n2 - 1:
                fx, fy, fz = np.floor(x), np.floor(y), np.floor(z)
                tx, ty, tz = x - fx, y - fy, z - fz
                i, j, k = int(fx), int(fy), int(fz)
                t = 0.0
                for a in range(2):
                    ia = min(i + a, n0 - 1)
                    wa = 1.0 - tx if a == 0 else tx
                    for b in range(2):
                        jb = min(j + b, n1 - 1)
                        wb = 1.0 - ty if b == 0 else ty
                        for c in range(2):
                            kc = min(k + c, n2 - 1)
                            wc = 1.0 - tz if c == 0 else tz
                            t += np.float64(G[ia, jb, kc]) * wa * wb * wc
                out[p] = zero.dtype.type(t)
            else:
                q0 = max(max(lo[0] - P[p, 0], P[p, 0] - hi[0]), 0.0)
                q1 = max(max(lo[1] - P[p, 1], P[p, 1] - hi[1]), 0.0)
                q2 = max(max(lo[2] - P[p, 2], P[p, 2] - hi[2]), 0.0)
                out[p] = max(np.sqrt(q0 * q0 + q1 * q1 + q2 * q2), least)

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


def many(p, G=None) -> bool:
    """Whether the kernels take these points: a big (n, 3) float array, finite."""
    return (available() and isinstance(p, np.ndarray) and p.ndim == 2 and p.shape[1] == 3 and len(p) >= MANY
            and p.dtype == np.float64 and (G is None or G.dtype.kind == "f") and bool(np.isfinite(p).all()))


def grid_sdf(G, p, origin, pitch, shift, lo, hi, least):
    """A sampled distance grid at p, `shift` cells in from its origin; past
    the grid the distance to the box lo..hi, at least `least`."""
    out = np.empty(len(p))
    _grid_sdf(G, p, np.asarray(origin, float), float(pitch), float(shift), np.asarray(lo, float), np.asarray(hi, float),
              float(least), out)
    return out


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
