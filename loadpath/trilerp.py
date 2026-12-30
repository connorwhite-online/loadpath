"""scipy.ndimage.map_coordinates(G, coords, order=1, mode="nearest") compiled and
threaded over the points (numba, nogil). Each value is the eight corner
values summed a-outer, c-inner, each times wa * wb * wc in double, as
fieldjit._tri does (that one is checked against scipy bit for bit), cast
to the grid's dtype as map_coordinates hands it back. The signed-distance
shapes (shapes.MeshShape, Sweep, enclosure._GridShape) sample a few
million points per grid; map_coordinates was a quarter of their time
(2026-12-03 speed push, docs/development-notes/SPEED-LOG.md).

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
