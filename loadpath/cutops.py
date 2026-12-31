"""Compiled kernels for the cut-cell grids (cutcell.py) and the buckling check on them (nonlinear.py), on numba's
threads.

- `column_hits`: where columns along z cross a closed mesh, for cutcell._spans: the numpy path's hits and order, to
  the bit (tests/test_cutops.py).
- `share_columns`: cutcell.subcell_shares' running lengths, added in the numpy path's order: the same bits.
- `geometric_cells`: nonlinear._geometric_cut's element matrices, one cell at a time over its sub-cells. The numpy
  path took one sub-cell at a time over the cells, 512 batches of small arrays: 2.7-4.8 s a load case on the arm link's
  17k-cell buckling grid, over half of its whole check. The same sum in another order: equal to rounding.
- `inside_section`: handcalc.MeshSection's crossing count, the same bits.

`available()` is False without numba or with LOADPATH_CUTOPS=numpy, which restores the numpy paths.
"""
from __future__ import annotations

import os

import numpy as np

try:
    import numba as nb

    from . import (
        meshops as _meshops,  # noqa: F401 - caps numba's threads (LOADPATH_THREADS)
    )
except ImportError:  # pragma: no cover - numba is a dependency
    nb = None

__all__ = ["available", "column_hits", "geometric_cells", "inside_section", "share_columns"]


def available():
    return nb is not None and os.environ.get("LOADPATH_CUTOPS", "").lower() != "numpy"


if nb is not None:

    @nb.njit(cache=True, nogil=True)
    def _hit(tri, t, px, py):
        # (crosses, z, side) of the column at (px, py) and triangle t, in cutcell._spans' arithmetic
        ax, ay, bx, by, cx, cy = tri[t, 0, 0], tri[t, 0, 1], tri[t, 1, 0], tri[t, 1, 1], tri[t, 2, 0], tri[t, 2, 1]
        d = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if not abs(d) > 1e-18:
            return False, 0.0, 0.0
        l1 = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) / d
        l2 = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) / d
        l0 = 1.0 - l1 - l2
        if not (l0 >= 0 and l1 >= 0 and l2 >= 0):
            return False, 0.0, 0.0
        return True, l0 * tri[t, 0, 2] + l1 * tri[t, 1, 2] + l2 * tri[t, 2, 2], 1.0 if d > 0 else -1.0

    @nb.njit(cache=True, nogil=True, parallel=True)
    def _hits(tri, i0, i1, j0, j1, ox, oy, pitch, nj):
        n = len(tri)
        parts = min(64, max(1, n // 2000))
        found = np.zeros(parts + 1, np.int64)
        for p in nb.prange(parts):
            c = 0
            for t in range(n * p // parts, n * (p + 1) // parts):
                for i in range(i0[t], i1[t]):
                    for j in range(j0[t], j1[t]):
                        c += _hit(tri, t, ox + i * pitch, oy + j * pitch)[0]
            found[p + 1] = c
        for p in range(parts):
            found[p + 1] += found[p]
        col = np.empty(found[parts], np.int64)
        z = np.empty(found[parts])
        side = np.empty(found[parts])
        for p in nb.prange(parts):
            c = found[p]
            for t in range(n * p // parts, n * (p + 1) // parts):
                for i in range(i0[t], i1[t]):
                    for j in range(j0[t], j1[t]):
                        ok, zz, s = _hit(tri, t, ox + i * pitch, oy + j * pitch)
                        if ok:
                            col[c], z[c], side[c] = i * nj + j, zz, s
                            c += 1
        return col, z, side

    @nb.njit(cache=True, nogil=True)
    def _by_column(col, z, side, n_col):
        # by column, then z, then side. (Not in _hits: under parallel=True the small loops here each start threads.)
        start = np.zeros(n_col + 1, np.int64)
        for q in range(len(col)):
            start[col[q] + 1] += 1
        for c in range(n_col):
            start[c + 1] += start[c]
        at = start[:-1].copy()
        co, zo, so = np.empty(len(z), np.int64), np.empty(len(z)), np.empty(len(z))
        for q in range(len(col)):
            c = col[q]
            k = at[c]
            at[c] += 1
            zz, s = z[q], side[q]
            while k > start[c] and (zo[k - 1] > zz or (zo[k - 1] == zz and so[k - 1] > s)):
                zo[k], so[k] = zo[k - 1], so[k - 1]
                k -= 1
            zo[k], so[k] = zz, s
        for c in range(n_col):
            for k in range(start[c], start[c + 1]):
                co[k] = c
        return co, zo, so

    @nb.njit(cache=True, nogil=True)
    def _shares(out, col, q, sign):
        nz = out.shape[1] - 1
        for i in range(len(col)):
            k = min(int(q[i]), nz - 1)
            out[col[i], k] += sign * (1.0 - (q[i] - k))
        for i in range(len(col)):
            k = min(int(q[i]), nz - 1)
            out[col[i], k + 1] += sign * (q[i] - k)

    @nb.njit(cache=True, nogil=True, parallel=True)
    def _geo(u, edof, r, ind, mod, grads, c, h, out):
        nq = len(grads)
        for e in nb.prange(len(edof)):
            t = np.zeros((3, 11, 24))     # component c's rows of [I; R]
            for a in range(8):
                for k in range(3):
                    t[k, a, 3 * a + k] = 1.0
            for a in range(3):
                for k in range(3):
                    for j in range(24):
                        t[k, 8 + a, j] = r[e, 3 * a + k, j]
            ux = np.zeros((11, 3))
            for k in range(3):
                for a in range(11):
                    s = 0.0
                    for j in range(24):
                        s += t[k, a, j] * u[edof[e, j]]
                    ux[a, k] = s
            total = 0.0
            mean = np.zeros((3, 3))
            for q in range(nq):
                w = ind[e, q] / nq
                if w > 0:
                    total += w
                    for a in range(3):
                        for j in range(3):
                            mean[a, j] += w * grads[q, 8 + a, j]
            mean /= total
            kq = np.zeros((11, 11))
            g = np.empty((11, 3))
            gs = np.empty((11, 3))
            du = np.empty((3, 3))
            v = np.empty(6)
            sv = np.empty(6)
            for q in range(nq):
                w = ind[e, q] / nq
                if not w > 0:
                    continue
                for a in range(11):
                    for j in range(3):
                        g[a, j] = grads[q, a, j] - (mean[a - 8, j] if a >= 8 else 0.0)
                for i in range(3):
                    for j in range(3):
                        s = 0.0
                        for a in range(11):
                            s += ux[a, i] * g[a, j]
                        du[i, j] = s / h
                v[0], v[1], v[2] = du[0, 0], du[1, 1], du[2, 2]
                v[3], v[4], v[5] = du[0, 1] + du[1, 0], du[1, 2] + du[2, 1], du[2, 0] + du[0, 2]
                f = mod[e] * w * h
                for i in range(6):
                    s = 0.0
                    for j in range(6):
                        s += c[i, j] * v[j]
                    sv[i] = s * f
                for a in range(11):
                    x, y, z = g[a, 0], g[a, 1], g[a, 2]
                    gs[a, 0] = x * sv[0] + y * sv[3] + z * sv[5]
                    gs[a, 1] = x * sv[3] + y * sv[1] + z * sv[4]
                    gs[a, 2] = x * sv[5] + y * sv[4] + z * sv[2]
                for a in range(11):
                    for b in range(a, 11):
                        kq[a, b] += gs[a, 0] * g[b, 0] + gs[a, 1] * g[b, 1] + gs[a, 2] * g[b, 2]
            for a in range(11):
                for b in range(a):
                    kq[a, b] = kq[b, a]
            ke = np.zeros((24, 24))
            for k in range(3):
                kt = np.zeros((11, 24))
                for a in range(11):
                    for b in range(11):
                        for j in range(24):
                            kt[a, j] += kq[a, b] * t[k, b, j]
                for a in range(11):
                    for i in range(24):
                        x = t[k, a, i]
                        if x != 0.0:
                            for j in range(24):
                                ke[i, j] += x * kt[a, j]
            out[e] = ke

    @nb.njit(cache=True, nogil=True, parallel=True)
    def _inside(pu, pv, u0, v0, u1, v1, out):
        for p in nb.prange(len(pu)):
            a, b = pu[p], pv[p]
            odd = False
            for s in range(len(u0)):
                if (v0[s] > b) != (v1[s] > b) and u0[s] + (b - v0[s]) * (u1[s] - u0[s]) / (v1[s] - v0[s]) > a:
                    odd = not odd
            out[p] = odd


def column_hits(tri, i0, i1, j0, j1, ox, oy, pitch, dims):
    """(column, z, side) of every crossing of the columns (ox + i pitch, oy + j pitch) with the triangles, whose
    candidate columns are i0..i1, j0..j1: sorted by column i * dims[1] + j, then z, then side."""
    hits = _hits(np.ascontiguousarray(tri, np.float64), i0, i1, j0, j1, float(ox), float(oy), float(pitch), int(dims[1]))
    return _by_column(*hits, int(dims[0]) * int(dims[1]))


def share_columns(out, col, q, sign):
    """The length filled below each cell floor of a stretch end at q (in cells) in each column, into `out`."""
    _shares(out, col, q, float(sign))


def geometric_cells(u, edof, r, ind, mod, grads, c, h):
    """Geometric stiffness (m, 24, 24) of the cut cells `edof` at displacement u: bubble maps `r` (m, 9, 24), sub-cell
    shares `ind` (m, n^3), moduli `mod`, shape gradients at the sub-cells' centres `grads` (n^3, 11, 3), unit-modulus
    stiffness `c` (6, 6; fem.py's order)."""
    out = np.empty((len(edof), 24, 24))
    _geo(np.ascontiguousarray(u, np.float64), np.ascontiguousarray(edof, np.int64), np.ascontiguousarray(r, np.float64),
         np.ascontiguousarray(ind, np.float64), np.ascontiguousarray(mod, np.float64),
         np.ascontiguousarray(grads, np.float64), np.ascontiguousarray(c, np.float64), float(h), out)
    return out


def inside_section(pu, pv, u0, v0, u1, v1):
    """Whether a ray along +u from each point (pu, pv) crosses the segments (u0, v0)-(u1, v1) an odd number of times."""
    out = np.empty(len(pu), bool)
    _inside(*(np.ascontiguousarray(x, np.float64) for x in (pu, pv, u0, v0, u1, v1)), out)
    return out
