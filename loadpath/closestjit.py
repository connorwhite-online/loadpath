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
Run compaction is checked against the unfiltered keys on every
Carrera sample and on shuffled, repeated and wide face IDs.
Centroids and radii are checked against NumPy at both sampling
thresholds and on every triangle in the Carrera assembly.
Lattice frames are checked against the NumPy construction on the
Carrera, including longest-edge ties and collapsed sides.
Shuffled duplicate filings and centroids rounded below the grid origin
are checked against the expected cell offsets and ordered face lists.
Compact offsets and face IDs are checked against 64-bit grids on
the Carrera and at ties, and across the signed 32-bit face ID limit.
Grid sizing and per-axis bounds are checked against explicit cells
on flat meshes and the original boxes on the full Carrera assembly.
Triangle bounds are checked on rounded edges, a tie spanning cells
and the reopened Carrera windows against the unpruned search.
Ring termination is checked at a rounded cell boundary, on both sides
of a flat mesh and against exhaustive projections on the Carrera.
Repeated corners are checked against segment projections in every
corner order and on collapsed facets of the Carrera assembly. Exact
distance ties prefer a face with a normal, then keep visit order.
Thin and collinear facets are checked in every corner order against
known feet and on the Carrera assembly against segment projections.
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


def _centroid_radii(tri):
    """One pass over the corners, with the same reduction order as NumPy."""
    centers = np.empty((len(tri), 3))
    radii = np.empty(len(tri))
    for i in range(len(tri)):
        for d in range(3):
            centers[i, d] = (0. + tri[i, 0, d] + tri[i, 1, d] + tri[i, 2, d]) / 3.
        farthest = 0.
        for j in range(3):
            delta = _diff(tri[i, j], centers[i])
            farthest = np.maximum(farthest, _dot(delta, delta))
        if not np.isfinite(farthest):
            return None
        # Sqrt is monotone. Squaring the spacing instead can move a
        # triangle across a sampling threshold by one rounding error.
        radii[i] = np.sqrt(farthest)
    return centers, radii


def _compiled_triangles(tri):
    return (hasattr(_centroid_radii, "py_func") and type(tri) is np.ndarray
            and tri.dtype == np.float64 and tri.shape[1:] == (3, 3) and len(tri)
            and tri.flags.c_contiguous and tri.flags.aligned and np.geterr()["under"] == "ignore")


def centroid_radii(tri):
    """Centroid and maximum corner distance for each reference triangle."""
    if _compiled_triangles(tri):
        result = _centroid_radii(tri)
        if result is not None:
            return result
    # Replay exceptional arithmetic under the caller's NumPy error policy.
    centers = tri.mean(axis=1)
    return centers, np.linalg.norm(tri - centers[:, None], axis=2).max(axis=1)


def _lattice_axes(tri):
    """Measure each edge once and build the local frame in triangle order."""
    n = len(tri)
    sides = np.empty_like(tri)
    lengths = np.empty((n, 3))
    origin = np.empty((n, 3))
    u = np.empty((n, 3))
    w = np.empty((n, 3))
    length = np.empty(n)
    height = np.empty(n)
    apex = np.empty(n)
    for i in range(n):
        base = 0
        for k in range(3):
            edge = _diff(tri[i, (k + 1) % 3], tri[i, k])
            for d in range(3):
                sides[i, k, d] = edge[d]
            lengths[i, k] = np.sqrt(_dot(edge, edge))
            if not np.isfinite(lengths[i, k]):
                return None
            # Match argmax on rounded lengths, including its first tie.
            if lengths[i, k] > lengths[i, base]:
                base = k
        length[i] = max(lengths[i, base], 1e-300)
        delta = _diff(tri[i, (base + 2) % 3], tri[i, base])
        x = 0.
        for d in range(3):
            origin[i, d] = tri[i, base, d]
            u[i, d] = sides[i, base, d] / length[i]
            x += delta[d] * u[i, d]
        apex[i] = x
        for d in range(3):
            w[i, d] = delta[d] - x * u[i, d]
        height[i] = np.sqrt(_dot(w[i], w[i]))
        if not np.isfinite(height[i]):
            return None
        for d in range(3):
            w[i, d] /= max(height[i], 1e-300)
    return sides, lengths, origin, u, w, length, height, apex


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


def _cell_key_runs(points, owner, first, lo, cell, dims, faces):
    """Emit one packed cell and face key per consecutive run of samples."""
    key = np.empty(len(points), np.int64)
    n = previous = 0
    for i in range(len(points)):
        cid = 0
        for k in range(3):
            index = int(np.floor((points[i, k] - lo[k]) / cell))
            # Even a centroid can round below lo at large translations.
            cid = cid * dims[k] + min(max(index, 0), dims[k] - 1)
        value = cid * faces + owner[i] + first
        # An adjacent repeat rewrites the last key. Keep nonadjacent
        # repeats until sorting brings them together.
        n += (i == 0) | (value != previous)
        key[n - 1] = value
        previous = value
    return key[:n]


def _unique_runs(key):
    """Compact the private sort buffer and retain only the distinct prefix."""
    n = previous = 0
    for i in range(len(key)):
        value = key[i]
        n += (i == 0) | (value != previous)
        key[n - 1] = value
        previous = value
    # The batches stay live until the final sort. A view would pin
    # one int64 per sample, including every discarded repeat.
    return key[:n].copy()


def _cell_index(key, cells, faces):
    """Consume sorted int64 keys and return cell offsets and ordered face IDs."""
    # The last offset counts all filings. Even a sparse subset of
    # representatives can refer to the last face of the mesh.
    dtype = np.int32 if max(len(key), faces - 1) <= np.iinfo(np.int32).max else np.int64
    items = np.empty(len(key), dtype)
    # Only the remainder is a face ID. Keep the quotient and all
    # indexing arithmetic wide, reusing the private key buffer.
    np.divmod(key, faces, out=(key, items))
    start = np.zeros(cells + 1, dtype)
    np.add.at(start[1:], key, dtype(1))
    np.cumsum(start, dtype=dtype, out=start)
    return start, items


# The dot-product minors subtract quantities of order length**4 to
# recover squared double area. Switch formulas when cancellation can
# cost half the significand. This never rounds a nonzero height to zero.
_THIN = np.finfo(np.float64).eps ** .25


def _diff(a, b):
    return a[0]-b[0], a[1]-b[1], a[2]-b[2]


def _dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def _cross(a, b):
    return a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]


def _base_weights(p, a, b, c):
    """Closest-point weights with AB the longest side, so C lies over AB."""
    ab, ac, ap = _diff(b, a), _diff(c, a), _diff(p, a)
    length2 = _dot(ab, ab)
    if length2 == 0.:
        return 1., 0., 0.
    x = _dot(ab, ap) / length2
    n = _cross(ab, ac)
    area2 = _dot(n, n)
    # n cross AB points up the altitude. Its dot with AC is |n|².
    # Below AB, or on a collapsed triangle, clamp to the base.
    h = _dot(_cross(n, ab), ap) / area2 if area2 else 0.
    if h <= 0.:
        t = min(max(x, 0.), 1.)
        return 1.-t, t, 0.
    wb = x - h * (_dot(ac, ab) / length2)
    wa = 1. - wb - h
    if wa >= 0. and wb >= 0.:
        return wa, wb, h
    # A negative weight puts the query outside the opposite edge.
    # At an obtuse apex both can be negative. Test both finite edges
    # before returning C when the perpendiculars fall beyond it.
    if wb < 0.:
        t = _dot(ap, ac) / _dot(ac, ac)
        if t <= 1.:
            t = max(t, 0.)
            return 1.-t, 0., t
    if wa < 0.:
        bc = _diff(c, b)
        t = _dot(_diff(p, b), bc) / _dot(bc, bc)
        if t <= 1.:
            t = max(t, 0.)
            return 0., 1.-t, t
    return 0., 0., 1.


def _thin_weights(p, a, b, c):
    ab, bc, ca = _diff(b, a), _diff(c, b), _diff(a, c)
    u, v, w = _dot(ab, ab), _dot(bc, bc), _dot(ca, ca)
    if u >= v and u >= w:
        return _base_weights(p, a, b, c)
    if v >= w:
        y, z, x = _base_weights(p, b, c, a)
    else:
        z, x, y = _base_weights(p, c, a, b)
    return x, y, z


def _thin_point(p, a, b, c):
    wa, wb, wc = _thin_weights(p, a, b, c)
    # Interpolate differences about the largest weight. A rounded sum
    # of world coordinates can make a segment beat a coincident face.
    if wb > wa and wb >= wc:
        a, b, wb = b, a, wa
    elif wc > wa and wc > wb:
        a, c, wc = c, a, wa
    u, v = _diff(b, a), _diff(c, a)
    return (a[0] + (wb*u[0] + wc*v[0]), a[1] + (wb*u[1] + wc*v[1]),
            a[2] + (wb*u[2] + wc*v[2]))


if _nb is not None:
    # Keep the same arithmetic available in the NumPy MeshForm path.
    for _fn in (_diff, _dot, _cross, _base_weights, _thin_weights, _thin_point):
        _nb.extending.register_jitable(_fn)

    _centroid_radii = _nb.njit(cache=True, nogil=True, boundscheck=True)(_centroid_radii)
    _lattice_axes = _nb.njit(cache=True, nogil=True, boundscheck=True)(_lattice_axes)
    _fill_halves = _nb.njit(cache=True, nogil=True, boundscheck=True)(_fill_halves)
    _fill_lattice = _nb.njit(cache=True, nogil=True, boundscheck=True)(_fill_lattice)
    _cell_key_runs = _nb.njit(cache=True, nogil=True, boundscheck=True)(_cell_key_runs)
    _unique_runs = _nb.njit(cache=True, nogil=True, boundscheck=True)(_unique_runs)

    @_nb.njit(cache=True, nogil=True, inline="always")
    def _one(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz):
        abx, aby, abz = bx - ax, by - ay, bz - az
        acx, acy, acz = cx - ax, cy - ay, cz - az
        apx, apy, apz = px - ax, py - ay, pz - az
        d1 = abx * apx + aby * apy + abz * apz
        d2 = acx * apx + acy * apy + acz * apz
        if d1 <= 0.0 and d2 <= 0.0:
            return ax, ay, az
        ab, ac = (abx, aby, abz), (acx, acy, acz)
        bc = cx-bx, cy-by, cz-bz
        ab2, ac2, bc2 = _dot(ab, ab), _dot(ac, ac), _dot(bc, bc)
        n = _cross(ab, ac)
        bound = _THIN * max(ab2, ac2, bc2)
        if _dot(n, n) <= bound*bound and min(ab2, ac2, bc2) > 0.:
            return _thin_point((px, py, pz), (ax, ay, az), (bx, by, bz), (cx, cy, cz))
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
    @_nb.njit(cache=True, inline="always")
    def _unseen_gap(x, origin, i, n, ring, cell, reach):
        """Distance along one axis to a filing outside the visited block,
        less the maximum reach of that filing. Expand the boundary before
        subtracting the query, which may be arbitrarily far from the grid."""
        gap = np.inf
        if i > ring:
            gap = x - (origin + (i - ring) * cell + reach)
        if i + ring + 1 < n:
            gap = min(gap, (origin + (i + ring + 1) * cell - reach) - x)
        return max(0., gap)

    @_nb.njit(cache=True, nogil=True, parallel=True)
    def _grid_closest(P, tri, bounds, lo, cell, dims, start, items, reach, box, max_ring, out, best, done):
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
                if R == 0 or dmin == np.inf:
                    continue
                # Every unseen filing is beyond at least one open side.
                # First try the cheap bound common to all six sides.
                lb = R * cell - reach
                if lb > 0. and dmin < lb * lb:
                    ok = True
                    break
                # The closest point also lies in the mesh box. Combine
                # the gap on each possible separating axis with the box
                # gaps on the other two. A clipped side contributes no
                # unseen cells. Keep ties in play for a better normal.
                ux = _unseen_gap(px, lo[0], ci, nx, R, cell, reach)
                uy = _unseen_gap(py, lo[1], cj, ny, R, cell, reach)
                uz = _unseen_gap(pz, lo[2], ck, nz, R, cell, reach)
                dx = max(box[0, 0] - px, 0., px - box[1, 0])
                dy = max(box[0, 1] - py, 0., py - box[1, 1])
                dz = max(box[0, 2] - pz, 0., pz - box[1, 2])
                if dmin < min(ux*ux + dy*dy + dz*dz,
                              dx*dx + uy*uy + dz*dz,
                              dx*dx + dy*dy + uz*uz):
                    ok = True
                    break
            done[i] = ok


class Grid:
    """Triangles filed in a uniform grid of `cell` mm through points on
    them no farther than cell / 2 from any of their points (`brep._reps`):
    a sliver goes into the cells along it, not into its bounding box.
    With `adapt_cell`, treat `cell` as a minimum and size the grid
    for roughly four million cells before rounding each dimension."""

    def __init__(self, tri, cell, reps=None, *, adapt_cell=False):
        self.tri = np.ascontiguousarray(tri, np.float64)
        # Reduce each coordinate separately, avoiding a three-value
        # reduction per corner. Size from the unpadded mesh extents.
        axes = tri.reshape(-1, 3).T
        lo = np.array([axis.min() for axis in axes])
        hi = np.array([axis.max() for axis in axes])
        if adapt_cell:
            size = np.maximum(hi - lo, 1e-9)
            cell = max(float(cell), float(np.prod(size) / 4e6) ** (1 / 3), 1e-6)
        self.cell = float(cell)
        self.lo = lo - 1e-9
        self.dims = np.maximum(np.ceil((hi - self.lo) / cell).astype(np.int64), 1)
        self.delta = 0.5 * self.cell
        key = self._batched_keys() if reps is None else self._keys(*reps, 0)
        self.start, self.items = _cell_index(key, int(np.prod(self.dims)), len(tri))
        del key
        # Rounding the query and a representative into cells can put
        # them two rings apart even at a separation below one cell.
        # Allow one float32 spacing across the grid as for the triangle
        # bounds. Translations enter in float64: budget four operations
        # at each endpoint (midpoint, two sums and centroid division).
        # Only relax the stopping bound, never the sampling.
        span = self.cell * self.dims.max()
        scale = max(np.max(-self.lo), np.max(hi))
        pad = np.finfo(np.float32).eps * span + 8 * np.finfo(float).eps * scale
        self._reach = self.delta + pad
        self._box = np.stack([self.lo - pad, hi + pad])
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
                for k in range(3):
                    a, b, c = self.tri[rows, :, k].T
                    bounds[rows, k] = np.minimum(np.minimum(a, b), c) - pad[k]
                    bounds[rows, k + 3] = np.maximum(np.maximum(a, b), c) + pad[k]
        return bounds

    def _keys(self, R, owner, first):
        # Adjacent lattice sites often share a cell and owner. Shorten
        # the sort, then merge repeats from other rows and sides.
        key = _cell_key_runs(R, owner, first, self.lo, self.cell, self.dims, len(self.tri))
        key.sort(kind="stable")
        return _unique_runs(key)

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
        key.sort(kind="stable")
        return key

    def closest(self, P, max_ring=64):
        """(points, triangle index, exact flag) for each of P."""
        P = np.ascontiguousarray(P, np.float64)
        out = np.empty_like(P)
        best = np.zeros(len(P), np.int64)
        done = np.zeros(len(P), np.bool_)
        _grid_closest(P, self.tri, self.bounds, self.lo, self.cell, self.dims, self.start, self.items,
                      self._reach, self._box, int(max_ring), out, best, done)
        return out, best, done
