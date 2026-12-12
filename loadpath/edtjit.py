"""Euclidean distance transform of a voxel set, compiled and parallel.

`distance(source)` is the distance, in nodes, from every node to the nearest True node of `source`:
`scipy.ndimage.distance_transform_edt(~source)`, exactly (Felzenszwalb and Huttenlocher's lower envelope
of parabolas along each axis in turn, in parallel over the lines), in a fifth of the time on a
10-million-node grid, which the envelope's ladder of ball radii runs five or six times. Without numba it
IS that scipy call. Checked against scipy on random sets in tests/test_edtjit.py.
"""
from __future__ import annotations

import numpy as np

try:
    import numba as _nb
except ImportError:  # pragma: no cover - numba is a dependency, kept optional
    _nb = None

_BIG = 1e18         # "no source on this line yet"; any real squared distance (< 1e12 on 10^6 nodes a side) is far under


if _nb is not None:
    @_nb.njit(cache=True, nogil=True, parallel=True)
    def _pass(a, axis):
        """Replace squared distances `a` by the min over the line of (q - p)^2 + a[p], along `axis`."""
        s = a.shape
        n = s[axis]
        o1, o2 = (1, 2) if axis == 0 else ((0, 2) if axis == 1 else (0, 1))
        for t in _nb.prange(s[o1] * s[o2]):
            i1, i2 = t // s[o2], t % s[o2]
            f = np.empty(n)
            v = np.empty(n, np.int64)
            z = np.empty(n + 1)
            d = np.empty(n)
            lo = _BIG
            for q in range(n):
                x = a[q, i1, i2] if axis == 0 else (a[i1, q, i2] if axis == 1 else a[i1, i2, q])
                f[q] = x
                lo = min(lo, x)
            if lo >= _BIG:
                continue
            k = 0
            v[0] = 0
            z[0] = -np.inf
            z[1] = np.inf
            for q in range(1, n):
                while True:
                    p = v[k]
                    sx = ((f[q] + q * q) - (f[p] + p * p)) / (2.0 * q - 2.0 * p)
                    if sx <= z[k]:
                        k -= 1
                    else:
                        break
                k += 1
                v[k] = q
                z[k] = sx
                z[k + 1] = np.inf
            k = 0
            for q in range(n):
                while z[k + 1] < q:
                    k += 1
                d[q] = (q - v[k]) * (q - v[k]) + f[v[k]]
            for q in range(n):
                if axis == 0:
                    a[q, i1, i2] = d[q]
                elif axis == 1:
                    a[i1, q, i2] = d[q]
                else:
                    a[i1, i2, q] = d[q]


def distance(source):
    """Distance in nodes from every node to the nearest True node of the 3-D bool array `source` (inf
    where there is none)."""
    source = np.asarray(source, bool)
    if _nb is None or source.ndim != 3:
        from scipy import ndimage
        return ndimage.distance_transform_edt(~source)
    a = np.where(source, 0.0, _BIG)
    for axis in (2, 1, 0):
        _pass(a, axis)
    out = np.sqrt(a)
    out[a >= _BIG] = np.inf
    return out
