"""
Closest points on a triangle mesh, compiled: each query point against its
k candidate triangles in one pass (Ericson, Real-Time Collision Detection
5.1.5), in parallel over the points. The numpy route (fields.
_closest_on_triangles over k copies of every point) builds a dozen
(N k, 3) temporaries per call; here nothing but the answer is written.
Grid traversal is checked against all triangles on flats and slivers,
including a closest-point tie resolved by cell order. Batched filings
are checked against the whole grid on mixed facets and the Carrera
assembly, including sample coordinates, owners and cell order.
Triangle bounds are checked on rounded edges, a tie spanning cells
and the reopened Carrera windows against the unpruned search.
Repeated corners are checked against segment projections in every
corner order and on collapsed facets of the Carrera assembly. Exact
distance ties prefer a face with a normal, then keep visit order.
Without numba, brep._closest falls back to numpy.
"""
from __future__ import annotations

import numpy as np

try:
    import numba as _nb
except ImportError:  # pragma: no cover - numba is a dependency, kept optional
    _nb = None


def available() -> bool:
    return _nb is not None


def _fill_halves(tri, faces, points, owner):
    """Centroids of the three corner triangles and the central one."""
    for i in range(len(faces)):
        t = faces[i]
        j = 4 * i
        for d in range(3):
            a, b, c = tri[t, 0, d], tri[t, 1, d], tri[t, 2, d]
            ab, bc, ca = .5 * (a + b), .5 * (b + c), .5 * (c + a)
            points[j, d] = (a + ab + ca) / 3.
            points[j+1, d] = (b + bc + ab) / 3.
            points[j+2, d] = (c + ca + bc) / 3.
            points[j+3, d] = (ab + bc + ca) / 3.
        for k in range(4):
            owner[j+k] = t


def _fill_lattice(faces, frame, points, owner):
    """Emit the retained lattice in row order, followed by the three sides."""
    tri, sides, o, u, w, length, height, apex, nx, ny, counts = frame
    j = 0
    for i in range(len(tri)):
        dx = length[i] / max(nx[i] - 1, 1)
        dy = height[i] / max(ny[i] - 1, 1)
        for iy in range(ny[i]):
            y = iy * dy
            for ix in range(nx[i]):
                x = ix * dx
                # Height at x on the ascending or descending edge.
                if x <= apex[i]:
                    inside = y * max(apex[i], 1e-300) <= height[i] * x + 1e-9
                else:
                    inside = y * max(length[i] - apex[i], 1e-300) <= height[i] * (length[i] - x) + 1e-9
                if inside:
                    for d in range(3):
                        points[j, d] = o[i, d] + x * u[i, d] + y * w[i, d]
                    owner[j] = faces[i]
                    j += 1
    for i in range(len(tri)):
        for k in range(3):
            m = counts[i, k]
            for step in range(m):
                f = step / max(m - 1, 1)
                for d in range(3):
                    points[j, d] = tri[i, k, d] + f * sides[i, k, d]
                owner[j] = faces[i]
                j += 1
    return j


def _cell_keys(points, owner, first, lo, cell, dims, faces):
    """Flatten the XYZ cell and global face in a single integer per sample."""
    key = np.empty(len(points), np.int64)
    for i in range(len(points)):
        cid = 0
        for k in range(3):
            index = int(np.floor((points[i, k] - lo[k]) / cell))
            cid = cid * dims[k] + min(index, dims[k] - 1)
        key[i] = cid * faces + owner[i] + first
    return key


if _nb is not None:
    _fill_halves = _nb.njit(cache=True, nogil=True, boundscheck=True)(_fill_halves)
    _fill_lattice = _nb.njit(cache=True, nogil=True, boundscheck=True)(_fill_lattice)
    _cell_keys = _nb.njit(cache=True, nogil=True, boundscheck=True)(_cell_keys)

    @_nb.njit(cache=True, nogil=True, inline="always")
    def _one(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz):
        abx, aby, abz = bx - ax, by - ay, bz - az
        acx, acy, acz = cx - ax, cy - ay, cz - az
        apx, apy, apz = px - ax, py - ay, pz - az
        d1 = abx * apx + aby * apy + abz * apz
        d2 = acx * apx + acy * apy + acz * apz
        if d1 <= 0.0 and d2 <= 0.0:
            return ax, ay, az
        bpx, bpy, bpz = px - bx, py - by, pz - bz
        d3 = abx * bpx + aby * bpy + abz * bpz
        d4 = acx * bpx + acy * bpy + acz * bpz
        if d3 >= 0.0 and d4 <= d3:
            return bx, by, bz
        vc = d1 * d4 - d3 * d2
        # When A and B coincide, both dot products vanish. There is
        # no AB interior to test. Let the C and AC tests project onto
        # the remaining segment instead of dividing 0 by 0.
        if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0 and d1 > d3:
            t = d1 / (d1 - d3)
            return ax + t * abx, ay + t * aby, az + t * abz
        cpx, cpy, cpz = px - cx, py - cy, pz - cz
        d5 = abx * cpx + aby * cpy + abz * cpz
        d6 = acx * cpx + acy * cpy + acz * cpz
        if d6 >= 0.0 and d5 <= d6:
            return cx, cy, cz
        vb = d5 * d2 - d1 * d6
        if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
            t = d2 / (d2 - d6)
            return ax + t * acx, ay + t * acy, az + t * acz
        va = d3 * d6 - d5 * d4
        if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
            t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
            return bx + t * (cx - bx), by + t * (cy - by), bz + t * (cz - bz)
        s = va + vb + vc
        if s == 0.0:                       # degenerate triangle: its first corner
            return ax, ay, az
        v = vb / s
        w = vc / s
        return ax + abx * v + acx * w, ay + aby * v + acy * w, az + abz * v + acz * w

    @_nb.njit(cache=True, inline="always")
    def _has_area(tri, t):
        ux = tri[t, 1, 0] - tri[t, 0, 0]
        uy = tri[t, 1, 1] - tri[t, 0, 1]
        uz = tri[t, 1, 2] - tri[t, 0, 2]
        vx = tri[t, 2, 0] - tri[t, 0, 0]
        vy = tri[t, 2, 1] - tri[t, 0, 1]
        vz = tri[t, 2, 2] - tri[t, 0, 2]
        return uy*vz != uz*vy or uz*vx != ux*vz or ux*vy != uy*vx

    @_nb.njit(cache=True, inline="always")
    def _prefer_normal(tri, prev, t):
        # Only on a distance tie. A collapsed facet has no plane for
        # measuring the signed offset, even at a shared edge.
        return prev != t and not _has_area(tri, prev) and _has_area(tri, t)

    @_nb.njit(cache=True, nogil=True, parallel=True)
    def _closest_k(P, tri, cand, out, best):
        n, k = cand.shape
        for i in _nb.prange(n):
            px, py, pz = P[i, 0], P[i, 1], P[i, 2]
            dmin = np.inf
            for j in range(k):
                t = cand[i, j]
                qx, qy, qz = _one(px, py, pz, tri[t, 0, 0], tri[t, 0, 1], tri[t, 0, 2],
                                  tri[t, 1, 0], tri[t, 1, 1], tri[t, 1, 2], tri[t, 2, 0], tri[t, 2, 1], tri[t, 2, 2])
                d = (qx - px) ** 2 + (qy - py) ** 2 + (qz - pz) ** 2
                if d < dmin or (d == dmin and d < np.inf and _prefer_normal(tri, best[i], t)):
                    dmin = d
                    out[i, 0], out[i, 1], out[i, 2] = qx, qy, qz
                    best[i] = t


def closest_k(P, tri, cand):
    """Closest point to each P[i] over triangles tri[cand[i]]: (points
    (N, 3), the index of the triangle each lies on)."""
    P = np.ascontiguousarray(P, np.float64)
    out = np.empty_like(P)
    best = np.empty(len(P), np.int64)
    _closest_k(P, np.ascontiguousarray(tri, np.float64), np.ascontiguousarray(cand, np.int64), out, best)
    return out, best


if _nb is not None:
    @_nb.njit(cache=True, nogil=True, parallel=True)
    def _grid_closest(P, tri, bounds, lo, cell, dims, start, items, delta, max_ring, out, best, done):
        n = P.shape[0]
        nx, ny, nz = dims[0], dims[1], dims[2]
        for i in _nb.prange(n):
            px, py, pz = P[i, 0], P[i, 1], P[i, 2]
            ci = min(max(int(np.floor((px - lo[0]) / cell)), 0), nx - 1)
            cj = min(max(int(np.floor((py - lo[1]) / cell)), 0), ny - 1)
            ck = min(max(int(np.floor((pz - lo[2]) / cell)), 0), nz - 1)
            dmin = np.inf
            ok = False
            # A long triangle occurs in many cells. Keep a small table per
            # query (128 bytes). A slot collision only costs another projection.
            seen = np.full(16, -1, np.int64)
            for R in range(max_ring + 1):
                for a in range(max(0, ci - R), min(nx, ci + R + 1)):
                    for b in range(max(0, cj - R), min(ny, cj + R + 1)):
                        row = (a * ny + b) * nz
                        edge_ab = (a == ci - R) or (a == ci + R) or (b == cj - R) or (b == cj + R)
                        # On the rim, all c cells in this row form one
                        # contiguous slice of items, in the original visit
                        # order. Interior rows contribute just their ends.
                        for end in range(1 if edge_ab else 2):
                            if edge_ab:
                                left, right = max(0, ck - R), min(nz, ck + R + 1)
                            else:
                                left = ck - R if end == 0 else ck + R
                                if left < 0 or left >= nz:
                                    continue
                                right = left + 1
                            for s in range(start[row + left], start[row + right]):
                                t = items[s]
                                slot = t & 15
                                if seen[slot] == t:
                                    continue
                                seen[slot] = t
                                # Bound the whole triangle. Skipping a distant cell
                                # could defer its first visit past a tied neighbour.
                                dx = max(bounds[t, 0] - px, 0., px - bounds[t, 3])
                                dy = max(bounds[t, 1] - py, 0., py - bounds[t, 4])
                                dz = max(bounds[t, 2] - pz, 0., pz - bounds[t, 5])
                                if dx * dx + dy * dy + dz * dz > dmin:
                                    continue
                                qx, qy, qz = _one(px, py, pz, tri[t, 0, 0], tri[t, 0, 1], tri[t, 0, 2],
                                                  tri[t, 1, 0], tri[t, 1, 1], tri[t, 1, 2],
                                                  tri[t, 2, 0], tri[t, 2, 1], tri[t, 2, 2])
                                d = (qx - px) ** 2 + (qy - py) ** 2 + (qz - pz) ** 2
                                if d < dmin or (d == dmin and d < np.inf and _prefer_normal(tri, best[i], t)):
                                    dmin = d
                                    out[i, 0], out[i, 1], out[i, 2] = qx, qy, qz
                                    best[i] = t
                # every cell R + 1 or more away is at least R cells' width
                # from the point; a triangle there has all its points
                # within delta of its cells
                lb = R * cell - delta
                if lb > 0.0 and dmin <= lb * lb:
                    ok = True
                    break
                if R >= nx and R >= ny and R >= nz:
                    ok = dmin < np.inf
                    break
            done[i] = ok


class Grid:
    """Triangles filed in a uniform grid of `cell` mm through points on
    them no farther than cell / 2 from any of their points (`brep._reps`):
    a sliver goes into the cells along it, not into its bounding box."""

    def __init__(self, tri, cell, reps=None):
        self.tri = np.ascontiguousarray(tri, np.float64)
        self.cell = float(cell)
        self.lo = tri.reshape(-1, 3).min(0) - 1e-9
        hi = tri.reshape(-1, 3).max(0)
        self.dims = np.maximum(np.ceil((hi - self.lo) / cell).astype(np.int64), 1)
        self.delta = 0.5 * self.cell
        key = self._batched_keys() if reps is None else self._keys(*reps, 0)
        self.start = np.zeros(int(np.prod(self.dims)) + 1, np.int64)
        np.add.at(self.start, key // len(tri) + 1, 1)
        np.cumsum(self.start, out=self.start)
        np.remainder(key, len(tri), out=key)
        self.items = key
        self.bounds = self._triangle_bounds(hi)

    def _triangle_bounds(self, hi):
        from .surfacing import _probe_block_size, _probe_blocks

        # One float32 spacing at the mesh scale covers rounding to nearest
        # plus the much smaller float64 error in reconstructing an edge or
        # face point. An axis outside float32 range cannot reject a facet.
        info = np.finfo(np.float32)
        scale = np.maximum(-self.lo, hi)
        pad = np.where(scale > info.max, np.inf, np.maximum(scale * info.eps, info.tiny))
        bounds = np.empty((len(self.tri), 6), np.float32)
        block = _probe_block_size(2 * 3 * self.tri.itemsize)
        with np.errstate(over="ignore", under="ignore"):
            for rows in _probe_blocks(len(self.tri), block):
                a, b, c = self.tri[rows].transpose(1, 0, 2)
                bounds[rows, :3] = np.minimum(np.minimum(a, b), c) - pad
                bounds[rows, 3:] = np.maximum(np.maximum(a, b), c) + pad
        return bounds

    def _keys(self, R, owner, first):
        key = _cell_keys(R, owner, first, self.lo, self.cell, self.dims, len(self.tri))
        # Sort the private integer buffer in place. Many representatives
        # of a long triangle can land in the same cell.
        key.sort()
        keep = np.empty(len(key), bool)
        keep[:1] = True
        np.not_equal(key[1:], key[:-1], out=keep[1:])
        return key[keep]

    def _batched_keys(self):
        from .brep import _reps
        from .surfacing import _probe_block_size, _probe_blocks

        # Budget four representatives per ordinary facet (XYZ, owner, ijk,
        # cell). Long facets can still need a much larger lattice.
        block = _probe_block_size(4 * (3 + 1 + 3 + 1) * self.tri.itemsize)
        parts = [self._keys(*_reps(self.tri[rows], self.delta), rows.start)
                 for rows in _probe_blocks(len(self.tri), block)]
        if len(parts) == 1:
            return parts[0]
        # Owners are disjoint across batches. Sorting restores cell order
        # and increasing face index in each cell, including distance ties.
        key = np.concatenate(parts)
        key.sort()
        return key

    def closest(self, P, max_ring=64):
        """(points, triangle index, exact flag) for each of P."""
        P = np.ascontiguousarray(P, np.float64)
        out = np.empty_like(P)
        best = np.zeros(len(P), np.int64)
        done = np.zeros(len(P), np.bool_)
        _grid_closest(P, self.tri, self.bounds, self.lo, self.cell, self.dims, self.start, self.items,
                      self.delta, int(max_ring), out, best, done)
        return out, best, done
