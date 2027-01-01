"""Bound the peak deviation of a B-spline or NURBS over source triangles or edges.

The source position and its matching UV are both affine in barycentric
coordinates. The error vector therefore has the same second derivatives
as the spline. Bound their norms using control hulls on each span. This
works across knots provided first derivatives are continuous. Checked on
interior peaks, the Carrera's folded paint panels, six bounded height scans
and rational C3 repairs. Edge bounds also checked on the Carrera's six
reopened panels and both handle openings. The grouped span lookups
and polynomial hulls are checked against the original bounds and peak
locations on those panels, including the finer quintic nets. Midpoint
contacts on C3 grids are checked against independently clipped triangles
on six reopened Carrera networks. Batched height constraints were checked
on shared edges, sampled crowns and six Carrera windows through STEP
readback with and without ripple control. Collecting further batches
after the contact count exceeds the pole count was checked on an
oblique ripple, at the storage limit and on tighter windshield fits.
Restarting after each batch was checked against solving from the free
net on the Carrera windows and on a redundant contact with a tighter bound.
The polynomial second differences were
checked against direct cell norms on unequal spans and against the peak
intervals and witnesses on reopened Carrera faces and outlines.
Direct span scans were checked against grouped maxima on the disjoint
Carrera search and against slices on polynomial and rational panels.
Adaptive basis rows were compared with SciPy on the disjoint Carrera
trims and on polynomial and rational surfaces with repeated knots.
The quintic value kernel was checked against the original subdivision
paths and peak witnesses, including rejected Carrera fits.
Direct subdivision into child cells was checked against the original
midpoints and witnesses on these trims, rational patches and segments.
First-maximum selection during corner and midpoint copies was checked
against NumPy for scalar and XYZ deviations on the same inputs.
Sharing corner margins across deviation bounds was checked on a
quadratic with an interior maximum, on projection contacts and against
the original peak search on six reopened Carrera STEP windows.
Normal bounds on polynomial panels were checked against analytic slopes
and independent OpenCascade derivatives on the reopened Carrera trims.
The angular cone test was checked on a monotone cubic, a nearby slope
maximum and the peak intervals and witnesses of those same trims.
The corner and edge terms were compared with NumPy at each refinement.
Per-triangle normal limits were checked against analytic interior peaks
and OpenCascade corner, edge and interior samples on the Carrera trims.
Areas above the limit were checked on constant slopes at adjacent degree
limits, a ruled cubic, a bilinear saddle and independent samples on the
reopened Carrera faces.
Transverse projections and clipped fractions were compared with NumPy
throughout area refinement on those faces. Checked grouped refinement
against separate facet audits on six reopened Carrera panels and the
analytic area outside a circle on a bilinear saddle. Checked the sharper
area remainder on acute, obtuse and collapsed triangles. Compared
compiled clipping and edge choices with NumPy and the resulting area
intervals with OpenCascade derivatives on the same six panels.
Reusing the signed corner values and indexing the source facets
directly were checked against recomputing every corner after each
bisection on those panels, including restarts of unfinished facets.
Cell-local differences for the normal bounds were checked against
NumPy on unequal spans and the same six reopened panels.
In-place clipping sums were compared with separate gathers at every
subdivision of the six Carrera area audits, including restarts.
Paired spline normals were checked against full tangent batches on
unequal knot spans and at every probe of the six reopened panels.
Component bounds for the area pass were checked on a polynomial
height field, on rotated patches and against OpenCascade derivatives
on the same six panels. Resuming deferred splits was checked against
uninterrupted integration of the bilinear saddle and full restarts
on all six Carrera windows. The enclosing circle and shared corner
clearances for peak angles were checked against analytic interior
maxima and OpenCascade samples on those same windows.
The joint clearance test was checked on ruled and saddle patches
and against OpenCascade normals on the disjoint Carrera STEP faces.
Area bounds centred on the estimated threshold crossing were checked
on ruled cubics, reversed normals and the six reopened Carrera trims.
Component-wise NumPy projections were compared with the original
vector reductions on those same area refinements.
Selective quarter-span normal bounds were checked on a trimmed quintic,
a cubic with tightly spaced knots and the disjoint Carrera STEP faces.
Matching subdivision depth to the peak workload was checked against
analytic quintic slopes, a translated cubic and OpenCascade normals.
Cell-wise product bounds were compared with NumPy on unequal spans,
low-degree patches and the reopened disjoint Carrera panels.
Final area cuts on the affine normal interpolant were checked on a
bilinear saddle, ruled cubics and the reopened Carrera STEP faces.
Retiring oversized facets with these same cuts was checked on circular
arcs, a near-tangent ruled patch and tight Carrera area bounds.
Sampling the remaining curved cells in quarters was checked against
a cubic slope at acute and obtuse limits, collapsed UV edges and
reopened Carrera faces.
Localizing failed area cuts to the remaining contour was checked on
a quartic in both orientations, a quintic at a dyadic crossing and a
reopened Carrera panel.
Refining normal bounds during large area searches was checked on
trimmed quintic strips and the reopened Carrera contours.
Area bounds at rounded angular limits were checked on affine normals,
shallow cubic slopes and reversed quintic facets through their crossings.
Supplementary cuts were checked against analytic reversed slopes near
180 degrees, including thin facets, oblique axes and stationary points.
"""
import numpy as np
from numba import config, njit
from numba.extending import register_jitable

from .classa import _PANEL_DEGREES, _contract_u, _fill_basis_rows, _span_derivatives


def _check_precision(precision, limit):
    if limit is None or precision is None or not np.isfinite(precision) or not 0 < precision < limit:
        raise ValueError("triangle_precision must be positive and smaller than max_deviation")


def _indices(triangles, size):
    f = np.asarray(triangles)
    if (f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in "iu"
            or f.min() < 0 or f.max() >= size):
        raise ValueError("expected triangles indexing the supplied samples")
    return f


def _halve_breaks(t):
    t = np.sort(np.r_[t, (t[1:] + t[:-1])/2])
    if not np.all(np.diff(t) > 0):
        raise ValueError("knot spans too small to halve")
    return t


def _spans(basis, finer=False, rational=False):
    """Extract Bezier spans, then halve to localize off-trim curvature."""
    from .classa import _bezier_spans, _halves, _insert_spans
    from .surfacing import _BASIS_CACHE, _BASIS_CACHE_MAX_ENTRY

    # The callers pass identity bases. The mapping is independent of
    # the control points and reused across the panel's constrained solves.
    p = basis.k
    key = ("panel_spans", p, basis.t.tobytes(), finer, rational)
    if key in _BASIS_CACHE:
        return _BASIS_CACHE[key]
    t, counts = np.unique(basis.t, return_counts=True)
    B = _bezier_spans(basis) if not rational and 3 <= p <= 5 else None
    if B is None:
        # Endpoint jets alone do not recover higher degrees. Insert up to
        # multiplicity p so adjoining spans share a single control point.
        # Use convex combinations for weights to avoid cancellation.
        if counts[0] != p+1 or counts[-1] != p+1 or (counts[1:-1] >= p).any():
            raise ValueError("expected clamped spans with continuous first derivatives")
        B = _insert_spans(basis, t, counts)
    halve = _halves(p)
    for _ in range(2 if finer else 1):
        B = halve @ B.reshape(-1, p+1, B.shape[-1])
        t = _halve_breaks(t)
    spans = t, B.reshape(-1, B.shape[-1])
    if t.nbytes + B.nbytes <= _BASIS_CACHE_MAX_ENTRY:
        if len(_BASIS_CACHE) > 256:
            _BASIS_CACHE.clear()
        _BASIS_CACHE[key] = spans
    return spans


def _rational_second(cells, p, q):
    """Bound the three second partials on each unit Bezier rectangle."""
    w = cells[3]
    if not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("expected finite positive Bezier weights")
    # Translate to the first pole of each cell before bounding S = N/W.
    # Positive weights keep S in the hull of the Cartesian poles.
    cells[:3] -= (cells[:3, ..., :1, :1] / w[..., :1, :1]) * w
    radius = np.linalg.norm(cells[:3] / w, axis=0).max(axis=(-2, -1))

    def bound(d):
        # Match the derivative degree with a lower bound for W. Elevating
        # these local minima back to (p,q) gives convex combinations of
        # minima whose windows all include the corresponding weight.
        size = (p+2-d.shape[-2], q+2-d.shape[-1])
        windows = np.lib.stride_tricks.sliding_window_view(w, size, axis=(-2, -1))
        scaled = d / windows.min(axis=(-2, -1))
        dw = np.abs(scaled[3])
        # Bound (dN - S dW)/W and |dW|/W using the two control hulls.
        magnitude = np.linalg.norm(scaled[:3], axis=0) + radius[..., None, None]*dw
        return magnitude.max(axis=(-2, -1)), dw.max(axis=(-2, -1))

    u, v = p*np.diff(cells, axis=-2), q*np.diff(cells, axis=-1)
    su, wu = bound(u)
    sv, wv = bound(v)
    # Differentiate W*S = N twice, including both product terms for Suv.
    uu = bound((p-1)*np.diff(u, axis=-2))[0] + 2*wu*su
    vv = bound((q-1)*np.diff(v, axis=-1))[0] + 2*wv*sv
    uv = bound(q*np.diff(u, axis=-1))[0] + wu*sv + wv*su
    return uu, vv, uv


def _triangle_boxes(u, v, uv, triangles):
    """Span ranges depend on the projection, independent of pole heights."""
    # Store each corner in a contiguous row so min and max operate on
    # all the triangles or edges together.
    vertices = np.ascontiguousarray(triangles.T)
    i = u[1:-1].searchsorted(uv[:, 0])[vertices]
    j = v[1:-1].searchsorted(uv[:, 1])[vertices]
    x, y = i.min(axis=0), j.min(axis=0)
    return x, y, i.max(axis=0)-x, j.max(axis=0)-y


def _fixed_boxes(U, V, uv, triangles):
    """Prepare the coarse span lookup for a fixed polynomial projection."""
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    if 4*len(triangles)*np.dtype(np.intp).itemsize <= _BASIS_CACHE_MAX_ENTRY:
        u, v = _spans(U)[0], _spans(V)[0]
        return _box_reducer(len(v)-1, *_triangle_boxes(u, v, uv, triangles))
    return None


@njit(cache=True)
def _second_norm(cells, first, second, out):
    """Largest norm of a second difference in each polynomial Bezier cell."""
    di, dj = first
    ei, ej = second
    for i in range(cells.shape[1]):
        for j in range(cells.shape[2]):
            peak = 0.
            for a in range(cells.shape[3] - di - ei):
                for b in range(cells.shape[4] - dj - ej):
                    square = 0.
                    for c in range(cells.shape[0]):
                        # Match successive np.diff calls, including v before
                        # u for the mixed term. Keep the XYZ reduction order.
                        lo = cells[c, i, j, a+di, b+dj] - cells[c, i, j, a, b]
                        hi = cells[c, i, j, a+ei+di, b+ej+dj] - cells[c, i, j, a+ei, b+ej]
                        d = hi - lo
                        square += d*d
                    peak = np.maximum(peak, square)  # Propagate NaNs to the edge check.
            out[i, j] = np.sqrt(peak)


def _curvature(U, V, net, samples, triangles, finer=False, boxes=None):
    """Bound directional second derivatives on each Bezier rectangle."""
    rational = net.shape[-1] == 4
    u, Bu = _spans(U, finer, rational)
    v, Bv = _spans(V, finer, rational)
    p, q = U.k, V.k
    controls = Bu @ net.transpose(2, 0, 1) @ Bv.T
    cells = controls.reshape(len(controls), len(u)-1, p+1, len(v)-1, q+1).transpose(0, 1, 3, 2, 4)

    du, dv = np.diff(u)[:, None], np.diff(v)[None, :]
    # 2 |a b| <= a² + b². For a quotient, apply this in the local
    # unit square before transforming back to unequal parameter scales.
    if rational:
        uu, vv, uv = _rational_second(cells, p, q)
        bounds = np.stack(((uu+uv)/du**2, (vv+uv)/dv**2), axis=-1)
    else:
        if not config.DISABLE_JIT and cells.dtype == np.float64:
            # Reduce directly from the strided controls into three maxima
            # per cell without materializing the difference arrays.
            uu, vv, uv = np.empty((3, *cells.shape[1:3]))
            along_u, along_v = (1, 0), (0, 1)
            _second_norm(cells, along_u, along_u, uu)
            _second_norm(cells, along_v, along_v, vv)
            _second_norm(cells, along_v, along_u, uv)
        else:
            def maximum(d):
                # Each difference array is disposable. Keep the Euclidean norm's
                # sum of squares, but take only one square root per cell.
                np.square(d, out=d)
                for axis in range(1, len(d)):
                    d[0] += d[axis]
                return np.sqrt(d[0].max(axis=(-2, -1)))

            cells = np.ascontiguousarray(cells)
            del controls
            uu = maximum(np.diff(cells, 2, axis=-2))
            first_v = np.diff(cells, axis=-1)
            del cells
            vv = maximum(np.diff(first_v, axis=-1))
            uv = maximum(np.diff(first_v, axis=-2))
        mixed = p*q*uv/(du*dv)
        bounds = np.stack((p*(p-1)*uu/du**2 + mixed, q*(q-1)*vv/dv**2 + mixed), axis=-1)
    if boxes is not None:
        return boxes(bounds)
    return _box_maxima(bounds, *_triangle_boxes(u, v, samples, triangles))


def _box_maxima(bounds, x, y, nx, ny):
    """Maxima over inclusive span ranges, one pair per triangle."""
    return _box_reducer(bounds.shape[1], x, y, nx, ny)(bounds)


@njit(cache=True, boundscheck=True)
def _scan_boxes(bounds, x, y, nx, ny):
    """Visit the full span rectangle, including cells with no sample vertex."""
    result = np.empty((len(x), 2), dtype=bounds.dtype)
    for k in range(len(x)):
        a, b = x[k], y[k]
        u, v = bounds[a, b, 0], bounds[a, b, 1]
        for i in range(a, a + nx[k] + 1):
            for j in range(b, b + ny[k] + 1):
                # Propagate nonfinite bounds to the edge check in either axis.
                u = np.maximum(u, bounds[i, j, 0])
                v = np.maximum(v, bounds[i, j, 1])
        result[k, 0], result[k, 1] = u, v
    return result


def _box_indices(width, x, y, nx, ny, *, dense_size=None):
    """Group all touched cells by triangle if the index arrays fit."""
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    # Two doubles per gathered cell also cover the two retained index
    # arrays, since there are no more starts than gathered cells.
    sizes = (nx + 1)*(ny + 1)
    total = sizes.sum()
    if ((dense_size is not None and total >= dense_size)
            or total * 2 * np.dtype(float).itemsize > _BASIS_CACHE_MAX_ENTRY):
        return None
    starts = np.cumsum(sizes) - sizes
    owner = np.repeat(np.arange(len(x)), sizes)
    local = np.arange(len(owner)) - starts[owner]
    a, b = np.divmod(local, ny[owner] + 1)
    return (x[owner] + a)*width + y[owner] + b, starts


def _box_reducer(width, x, y, nx, ny):
    """Prepare only the fixed span indices, never the net-dependent bounds."""
    # Keep just four indices per triangle. A wide triangle can cover
    # many cells, and successive height trials change both maxima.
    if not config.DISABLE_JIT:
        return lambda bounds: _scan_boxes(bounds, x, y, nx, ny)

    # In NumPy gather each touched cell once per triangle, in contiguous groups.
    indices = _box_indices(width, x, y, nx, ny)
    if indices is not None:
        flat, starts = indices

        def gather(bounds):
            cells = np.take(bounds.reshape(-1, 2), flat, axis=0)
            return np.maximum.reduceat(cells, starts, axis=0)

        return gather

    def traverse(bounds):
        result = bounds[x, y]
        for a in range(nx.max()+1):
            for b in range(ny.max()+1):
                if a or b:
                    k = (nx >= a) & (ny >= b)
                    result[k] = np.maximum(result[k], bounds[x[k]+a, y[k]+b])
        return result

    return traverse


def _split_edges(cells, offset, ids, curvature, finer, best, precision, retired, work=None, *, prune=False):
    """Select edges in source order. Only prune when no local contacts are needed."""
    if work is None:
        work = np.empty((2, len(ids)), dtype=np.intp)
    elif work.ndim != 2 or work.shape[0] != 2 or work.shape[1] < len(ids):
        raise ValueError("invalid edge selection buffer")
    count, retired = _fill_edges(cells, offset, ids, curvature, finer, best, precision, retired, work, prune)
    return work[0, :count], work[1, :count], retired


@njit(inline="always")
def _below_peak(cell, offset, edges, best, roots):
    """Can the diagonal Bernstein terms cover all positive edge excesses?"""
    # Corner i contributes w_i² (best - |error_i|) to the clearance.
    # Share it only among incident edges exceeding best. By AM-GM the
    # two shares on edge ij cover at least 2 w_i w_j roots[i] roots[j].
    # A segment has just edge 0 and two unused zero coefficients.
    for i in range(len(cell)):
        count = int(edges[i] > best) + int(edges[(i+2) % 3] > best)
        if count:
            square = 0.
            for a in range(offset, cell.shape[1]):
                square += cell[i, a]**2
            margin = best - np.sqrt(square)
            if not margin > 0:
                return False
            roots[i] = np.sqrt(margin/count)
    for i in range(3):
        if edges[i] > best and not edges[i] - best < roots[i]*roots[(i+1) % 3]:
            return False
    return True


@njit(cache=True)
def _fill_edges(cells, offset, ids, curvature, finer, best, precision, retired, work, prune):
    """Compile only the numerical loop. NumPy owns the output arrays."""
    if not np.isfinite(best):
        raise ValueError("non-finite triangle bound")
    count = 0
    edges, roots = np.zeros(3, dtype=cells.dtype), np.empty(3, dtype=cells.dtype)
    for i, owner in enumerate(ids):
        # Taylor-expand at the unknown maximizer. The linear terms cancel
        # on taking the barycentric average. The remaining error is bounded
        # by 1/2 sum_{i<j} lambda_i lambda_j Q(p_i-p_j), Q(d)=d' curvature d.
        # In the degree-two Bernstein basis the vertex coefficients are
        # attained and the three edge coefficients are bounded as follows.
        upper = tight = -1.
        choice = 0
        # A segment has just one such coefficient between its endpoints.
        for j in range(1 if cells.shape[1] == 2 else 3):
            k = (j + 1) % 3
            du = cells[i, j, 0] - cells[i, k, 0]
            dv = cells[i, j, 1] - cells[i, k, 1]
            if offset == 3:  # scalar height error
                base = abs(cells[i, j, offset] + cells[i, k, offset])/2
            else:
                length2 = 0.
                for a in range(offset, cells.shape[2]):
                    x = cells[i, j, a] + cells[i, k, a]
                    length2 += x*x
                base = np.sqrt(length2)/2
            edge = base + (du*du*curvature[owner, 0] + dv*dv*curvature[owner, 1])/4
            if not np.isfinite(edge):
                raise ValueError("non-finite triangle bound")
            if prune:
                edges[j] = edge
            if edge > upper:  # first edge wins ties
                upper, choice = edge, j
            if len(finer):
                local = base + (du*du*finer[owner, 0] + dv*dv*finer[owner, 1])/4
                if not np.isfinite(local):
                    raise ValueError("non-finite triangle bound")
                tight = max(tight, local)
        if len(finer) and tight < best:
            # All vertex coefficients are already bounded by best.
            upper = best
        # Tighten even a cell within precision before recording its bound.
        if prune and upper > best and _below_peak(cells[i], offset, edges, best, roots):
            upper = best
        if upper > best + precision:
            work[0, count] = i
            work[1, count] = choice
            count += 1
        else:
            retired = max(retired, upper)
    return count, retired


@njit(cache=True, error_model="numpy")
def _quintic_values(knots, sites, work, rows):
    """Specialize the shared recurrence for the six active values of a panel."""
    for i, x in enumerate(sites):
        if not np.isfinite(x):
            return False
        start = _span_derivatives(knots, 5, x, work, 0)
        for j in range(6):
            value = work[0, j]
            if not np.isfinite(value):
                return False
            rows[i, start + j] = 0. + value  # match the identity spline's signed zero
    return True


def _basis_values(basis, sites, work):
    """Evaluate clamped identity splines at vertices and new edge midpoints."""
    if not config.DISABLE_JIT:
        # Scatter just the active columns. Keep both dense contractions
        # in _bound in their original order, since a rounding difference
        # can change which edge is bisected next.
        sites = np.ascontiguousarray(sites, dtype=float)
        if basis.k == 5:
            dense = np.zeros((len(sites), len(basis.c)))
            if _quintic_values(basis.t, sites, work, dense):
                return dense
        else:
            dense = np.zeros((1, len(sites), len(basis.c)))
            if _fill_basis_rows(basis.t, basis.k, sites, work, dense):
                return dense[0]
    return basis(sites)


@njit(cache=True)
def _pack_children(cells, rows, edges, children, offset):
    """Copy the inherited corners and average the UV and source coordinates."""
    n = len(rows)
    valid = True
    for i in range(n):
        row, a = rows[i], edges[i]
        b, c = (a + 1) % 3, (a + 2) % 3
        for j in range(cells.shape[2]):
            children[i, 0, j] = cells[row, a, j]
            children[n+i, 1, j] = cells[row, b, j]
            if cells.shape[1] == 3:
                children[i, 2, j] = children[n+i, 2, j] = cells[row, c, j]
        for j in range(offset):
            x = (cells[row, a, j] + cells[row, b, j]) / 2
            valid &= np.isfinite(x)
            children[i, 1, j] = x
    return valid


def _bisect_cells(cells, rows, k, offset):
    """Put left halves first to preserve witness ties. Leave midpoint errors to the spline."""
    n = len(rows)
    children = np.empty((2*n, *cells.shape[1:]), dtype=cells.dtype)
    mid = children[:n, 1]
    if (config.DISABLE_JIT or np.geterr()["under"] != "ignore"
            or not _pack_children(cells, rows, k, children, offset)):
        # Replay exceptional arithmetic under NumPy's error policy.
        a, b = cells[rows, k], cells[rows, (k + 1) % 3]
        children[:n, 0], children[n:, 1] = a, b
        mid[:, :offset] = (a[:, :offset] + b[:, :offset]) / 2
        if cells.shape[1] == 3:
            children[:n, 2] = children[n:, 2] = cells[rows, (k + 2) % 3]
    return children


@njit(cache=True)
def _start_cells(corners, faces, lengths, cells):
    """Gather error vectors and locate the first farthest referenced corner."""
    peak, owner, corner = -1., -1, -1
    for i in range(len(faces)):
        for j in range(faces.shape[1]):
            k = faces[i, j]
            if k < 0 or k >= len(corners) or not np.isfinite(lengths[k]):
                return -1, -1
            if lengths[k] > peak:
                peak, owner, corner = lengths[k], i, j
            for a in range(corners.shape[1]):
                cells[i, j, a] = corners[k, a]
    return owner, corner


@njit(cache=True)
def _finish_children(cells, offset, owners, rows, ids):
    """Share each evaluated midpoint and find the first largest distance."""
    n = len(rows)
    peak, index = -1., -1
    for i, row in enumerate(rows):
        ids[i] = ids[n+i] = owners[row]
        square = 0.
        for j in range(cells.shape[2]):
            value = cells[i, 1, j]
            cells[n+i, 0, j] = value
            if j >= offset:
                square += value * value
        if not np.isfinite(square):
            return -1, 0.
        # Take the root before comparing. Distinct squares can round
        # to the same length, in which case the first witness wins.
        distance = np.sqrt(square)
        if distance > peak:
            peak, index = distance, i
    return index, peak


def _bound(U, V, net, uv, points, triangles, precision, *, limit=None, boxes=None, basis=None,
           on_midpoints=None):
    """Enclose the largest corresponding-point distance and return a witness."""
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    rational = net.shape[-1] == 4
    curvature = _curvature(U, V, net, uv, triangles, boxes=boxes)
    finer = curvature[:0]
    samples = 0

    work_row = np.empty((1, max(U.k, V.k) + 1))
    offset = 2 + points.shape[1]

    def evaluate(x, weights=None):
        """Fill signed errors in the last columns, after UV and source position."""
        nonlocal samples
        samples += len(x)
        u = _basis_values(U, x[:, 0], work_row) if weights is None else weights[0]
        positions = u @ net.transpose(2, 0, 1)
        del u  # Release uncached vertex or midpoint rows before allocating the other axis.
        v = _basis_values(V, x[:, 1], work_row) if weights is None else weights[1]
        value = np.einsum('cij,ij->ic', positions, v)
        if rational:
            value = value[:, :3] / value[:, 3:]
        np.subtract(value, x[:, 2:offset], out=x[:, offset:])

    corners = np.empty((len(uv), offset + points.shape[1]), dtype=np.result_type(uv, points, net, float))
    corners[:, :2], corners[:, 2:offset] = uv, points
    evaluate(corners, basis)
    compiled = (not config.DISABLE_JIT and corners.dtype == np.float64 and offset in (3, 5)
                and np.geterr()["under"] == "ignore")
    lengths = np.linalg.norm(corners[:, offset:], axis=1)
    i = -1
    if (compiled and triangles.dtype == np.intp and triangles.flags.c_contiguous
            and triangles.flags.aligned):
        cells = np.empty((*triangles.shape, corners.shape[1]), dtype=corners.dtype)
        i, j = _start_cells(corners, triangles, lengths, cells)
    if i < 0:
        cells = corners[triangles]
        i, j = np.unravel_index(lengths[triangles].argmax(), triangles.shape)
    best, witness, owner = lengths[triangles[i, j]], cells[i, j].copy(), i
    del corners, lengths
    ids = np.arange(len(cells))
    # Contact collectors need every distance, not just the largest one.
    reduce_midpoints = compiled and on_midpoints is None
    retired = best
    work = None
    for _ in range(np.finfo(float).nmant):
        # Once a fit needs another constraint, only its witness matters.
        # If subdivision grew the active set, localize off-trim curvature
        # again to discard cells that cannot beat an attained distance.
        # Keep the original bisection order on all surviving cells.
        if limit is not None and not len(finer) and max(best, retired) > limit and len(ids) > len(triangles):
            finer = _curvature(U, V, net, uv, triangles, finer=True)
        # Most levels discard cells. Grow only if both halves survive
        # often enough to exceed the previous capacity.
        if work is None or work.shape[1] < len(ids):
            work = np.empty((2, len(ids)), dtype=np.intp)
        rows, k, retired = _split_edges(cells, offset, ids, curvature, finer, best, precision, retired,
                                       work, prune=on_midpoints is None)
        if not len(rows):
            return best, max(best, retired), int(owner), witness, samples
        # Fail closed before allocating children for a broad, flat ridge.
        n = len(rows)
        if n > max(len(triangles), _BASIS_CACHE_MAX_ENTRY // cells[0].nbytes):
            raise ValueError("triangle peak refinement exceeded the working set")
        cells = _bisect_cells(cells, rows, k, offset)
        # Evaluate in the left child and share the complete midpoint
        # (including its signed error) with the matching right child.
        mid = cells[:n, 1]
        evaluate(mid)
        i = -1
        if reduce_midpoints:
            child_ids = np.empty(2*n, dtype=ids.dtype)
            i, peak = _finish_children(cells, offset, ids, rows, child_ids)
            peak = np.float64(peak)
        if i < 0:
            # Replay nonfinite norms under the caller's error policy.
            selected = ids[rows]
            d = np.linalg.norm(mid[:, offset:], axis=1)
            if on_midpoints is not None:
                on_midpoints(selected, mid[:, :offset], d)
            cells[n:, 0] = mid
            i = d.argmax()
            peak = d[i]
            child_ids = np.concatenate((selected, selected))
        ids = child_ids
        if peak > best:
            best, witness, owner = peak, mid[i].copy(), ids[i]
        del mid
    raise ValueError("could not resolve triangle peak to the requested precision")


@njit(inline="always")
def _normal_row(row, order, peaks, components):
    """Collect squared norms and absolute components of each V difference."""
    for b in range(min(4-order, len(row))):
        if order == b == 0:
            continue
        peak = peaks[order, b]
        for s in range(len(row) - b):
            square = 0.
            for c in range(3):
                if b:
                    row[s, c] = row[s+1, c] - row[s, c]
                x = row[s, c]
                square += x*x
                if components is not None:
                    components[c, order, b] = np.maximum(components[c, order, b], abs(x))
            peak = np.maximum(peak, square)
        peaks[order, b] = peak


@njit(cache=True)
def _normal_differences(cells, peaks, components=None):
    """Reduce all nine first through third differences one Bezier cell at a time."""
    nu, nv = cells.shape[-2:]
    work = np.empty((nu, nv, 3))
    row = np.empty((nv, 3))
    for i in range(cells.shape[1]):
        for j in range(cells.shape[2]):
            xyz = None if components is None else components[:, :, :, i, j]
            # Match np.diff along U before V. Each U difference replaces
            # its first operand, leaving the next row intact for the next pair.
            for a in range(min(4, nu)):
                for r in range(nu - a):
                    for s in range(nv):
                        for c in range(3):
                            if a == 0:
                                x = cells[c, i, j, r, s]
                            else:
                                x = work[r+1, s, c] - work[r, s, c]
                            work[r, s, c] = row[s, c] = x
                    _normal_row(row, a, peaks[:, :, i, j], xyz)


def _normal_cell_bytes(ev):
    """Bound each derivative net by the size of the full XYZ control net."""
    return (ev.p+1) * (ev.q+1) * 3 * ev.A.itemsize


def _normal_depth(ev, cells, rows):
    """Budget one Bezier rectangle per pending midpoint."""
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    u, v = np.unique(ev.tu), np.unique(ev.tv)
    nu, nv = len(u)-1, len(v)-1
    depth = 1
    parts = 4
    footprint = None
    while parts**2 * nu * nv <= len(rows):
        if any(np.any(np.diff(t) < parts*np.spacing(t[1:])) for t in (u, v)):
            break
        # Keep the existing quarter grid available.
        size = parts**2 * nu * nv * _normal_cell_bytes(ev)
        if depth > 1:
            if size > _BASIS_CACHE_MAX_ENTRY:
                break
            # Descendants inherit the maximum over each source triangle.
            # Stop if its mean UV box is wider than a parent cell in
            # either axis. Finer grids still include the full interior.
            if footprint is None:
                width = np.ptp(cells[rows, :, :2], axis=1).mean(axis=0)
                footprint = max(width[0]*nu, width[1]*nv)
            if footprint * (parts//2) > 1:
                break
        depth += 1
        parts *= 2
    return depth


def _split_derivatives(d, levels):
    """Subdivide differences directly so large position offsets cancel first."""
    from .classa import _split_halves

    _, nu, nv, a, b = d.shape
    for _ in range(levels):
        both = _split_halves(a-1) @ d @ _split_halves(b-1).T
        kids = both.reshape(3, nu, nv, 2, a, 2, b)
        nu, nv = 2*nu, 2*nv
        d = kids.transpose(0, 1, 3, 2, 5, 4, 6).reshape(3, nu, nv, a, b)
    return d


@register_jitable
def _cross_bound(a, b, c):
    # Bound the norm and, during refinement, each absolute component.
    if c == 0:
        return a[0]*b[0]
    j, k = c%3 + 1, (c+1)%3 + 1
    return a[j]*b[k] + a[k]*b[j]


@register_jitable
def _normal_product_rule(d, c):
    """Bound Nuu, Nuv, Nvv for N = Su × Sv. The Suv × Suv term vanishes."""
    su, sv = d[1, 0], d[0, 1]
    uu, uv, vv = d[2, 0], d[1, 1], d[0, 2]
    uuv, uvv = d[2, 1], d[1, 2]
    a = _cross_bound(d[3, 0], sv, c) + 2*_cross_bound(uu, uv, c) + _cross_bound(su, uuv, c)
    b = _cross_bound(uuv, sv, c) + _cross_bound(uu, vv, c) + _cross_bound(su, uvv, c)
    h = _cross_bound(uvv, sv, c) + 2*_cross_bound(uv, vv, c) + _cross_bound(su, d[0, 3], c)
    return a, b, h


@njit(cache=True, error_model="numpy")
def _normal_products(peaks, p, q, du, dv, sparse):
    """Scale all nine differences and combine them one Bezier cell at a time."""
    channels, _, _, count = peaks.shape
    sums = np.empty((channels, 3, count))
    d = np.zeros((4, 4, channels))
    for i in range(count):
        # Sparse widths have already been gathered by span pair.
        u = du[i if sparse else i//len(dv)]
        v = dv[i if sparse else i%len(dv)]
        for a in range(min(p, 3)+1):
            for b in range(min(q, 3-a)+1):
                if a == b == 0:
                    continue
                for c in range(channels):
                    x = peaks[c, a, b, i]
                    if c == 0:
                        x = np.sqrt(x)
                    # Preserve the order of the NumPy scaling operations.
                    for j in range(a):
                        x *= (p-j)/u
                    for j in range(b):
                        x *= (q-j)/v
                    if not np.isfinite(x):
                        return None
                    d[a, b, c] = x
        for c in range(channels):
            sums[c, 0, i], sums[c, 1, i], sums[c, 2, i] = _normal_product_rule(d, c)
    return sums


def _normal_second_bounds(ev, uv, triangles, *, finer=False, extra=0):
    """Bound second derivatives of the unnormalized normal Su × Sv."""
    for basis in (ev._Bu, ev._Bv):
        _, counts = np.unique(basis.t, return_counts=True)
        # N must be C1 so the Taylor remainder is valid across knots.
        if np.any(counts[1:-1] > basis.k - 2):
            raise ValueError("expected C2 spline panel for normal bounds")
    u, Bu = _spans(ev._Bu, finer)
    v, Bv = _spans(ev._Bv, finer)
    net = Bu @ ev.A.transpose(2, 0, 1) @ Bv.T
    cells = net.reshape(3, len(u)-1, ev.p+1, len(v)-1, ev.q+1).transpose(0, 1, 3, 2, 4)
    del net
    # De Casteljau halves the parameter exactly. Subtracting adjacent
    # rounded breaks can overstate a short cell's width and underbound
    # its derivatives. Scale from the original knot interval instead.
    # Extra splits refine the derivative fields, so the differences
    # are still in units of their parent cell, even on the finer grid.
    parent = 4 if finer else 2
    parts = parent << extra
    for _ in range(extra):
        u, v = _halve_breaks(u), _halve_breaks(v)
    du = np.repeat(np.diff(u[::parts])/parent, parts)[:, None]
    dv = np.repeat(np.diff(v[::parts])/parent, parts)[None, :]

    def extent(t, sites):
        # Each halving can round a break by half an ulp on [0, 1].
        # Include both neighbors within the accumulated uncertainty.
        pad = (2+extra)*np.finfo(float).eps/2
        lo = (t[1:-1] + pad).searchsorted(sites)[vertices].min(axis=0)
        hi = (t[1:-1] - pad).searchsorted(sites)[vertices].max(axis=0)
        return lo, hi-lo

    vertices = np.ascontiguousarray(triangles.T)
    x, nx = extent(u, uv[:, 0])
    y, ny = extent(v, uv[:, 1])
    boxes = x, y, nx, ny
    # The fine pass visits only flagged triangles. When sparse, take
    # differences just on their full span rectangles, including interiors.
    # Extra levels are only used when the grid fits the pending batch.
    indices = None
    if finer and not extra:
        indices = _box_indices(dv.size, *boxes, dense_size=du.size*dv.size)
    if indices is not None:
        flat, starts = indices
        i, j = np.divmod(flat, dv.size)
        cells = cells[:, i, j]
        du, dv = du[i, 0], dv[0, j]

    sums = None
    channels = 4 if finer else 1
    if not extra and not config.DISABLE_JIT and cells.dtype == np.float64 and np.geterr()["under"] == "ignore":
        # Keep a singleton V axis for the sparse list of span pairs.
        grid = cells if indices is None else cells[:, :, None]
        # Only pay for component bounds during refinement.
        peaks = np.zeros((channels, 4, 4, *grid.shape[1:3]))
        _normal_differences(grid, peaks[0], peaks[1:] if finer else None)
        sums = _normal_products(peaks.reshape(channels, 4, 4, -1), ev.p, ev.q,
                                du.ravel(), dv.ravel(), indices is not None)
        if sums is not None and np.isfinite(sums).all():
            sums = sums.reshape(channels, 3, *cells.shape[1:-2])
        else:
            sums = None  # Replay exceptional arithmetic under NumPy's error policy.

    def magnitude(i, j):
        if i > ev.p or j > ev.q:
            return np.zeros((channels, *np.broadcast_shapes(du.shape, dv.shape)))
        d = np.diff(np.diff(cells, i, axis=-2), j, axis=-1)
        if extra:
            d = _split_derivatives(d, extra)
        norm = np.linalg.norm(d, axis=0).max(axis=(-2, -1))
        peak = np.stack((norm, *np.abs(d).max(axis=(-2, -1)))) if finer else norm[None]
        for k in range(i):
            peak *= (ev.p-k)/du
        for k in range(j):
            peak *= (ev.q-k)/dv
        return peak

    if sums is None:
        derivatives = {(i, j): magnitude(i, j) for i in range(4) for j in range(4-i) if i+j}
        sums = np.array([_normal_product_rule(derivatives, c) for c in range(channels)])
    # Keep NumPy's hypot rounding. On a height patch parallel higher
    # derivatives cross to zero. On a rotated patch the norms may win.
    norm = sums[0]
    if finer:
        x, y, z = sums[1:]
        norm = np.minimum(norm, np.hypot(np.hypot(x, y), z))
    a, b, c = norm
    # 2 |du dv| <= du² + dv² gives a diagonal quadratic bound Q.
    bounds = np.stack((a+b, c+b), axis=-1)
    if indices is not None:
        return np.maximum.reduceat(bounds, starts, axis=0)
    return _box_maxima(bounds, *boxes)


@njit(inline="always")
def _transverse(nx, ny, nz, a, b, c):
    return ny*c - nz*b, nz*a - nx*c, nx*b - ny*a


@njit(inline="always")
def _contract_normal(X, Y, B, D, q, out):
    # Accumulate both tangents in v pole order. The position drops
    # out of the unnormalized normal on a polynomial patch.
    a = b = c = d = e = f = 0.
    for l in range(q + 1):
        t, s = B[l], D[l]
        a += t * Y[l, 0]
        b += t * Y[l, 1]
        c += t * Y[l, 2]
        d += s * X[l, 0]
        e += s * X[l, 1]
        f += s * X[l, 2]
    x, y, z = _transverse(a, b, c, d, e, f)
    out[0], out[1], out[2] = x, y, z
    return np.isfinite(x) and np.isfinite(y) and np.isfinite(z)


@njit(cache=True)
def _dense_normals(X, Y, B, D, out):
    for n in range(len(out)):
        if not _contract_normal(X[n], Y[n], B[n], D[n], B.shape[1]-1, out[n]):
            return False
    return True


@njit(cache=True, error_model="numpy")
def _fill_panel_normals(A, tu, tv, u, v, U, V, X, Y, degrees, seen, out):
    p, q = _PANEL_DEGREES if degrees is None else degrees
    ub, vb = u.view(np.int64), v.view(np.int64)
    for n in range(len(u)):
        # Adjacent cells often split the same edge. A collision just
        # evicts an earlier site. Reuse only bit-identical parameters.
        slot = (ub[n] ^ vb[n]) % len(seen)
        r = seen[slot]
        if r >= 0 and ub[r] == ub[n] and vb[r] == vb[n]:
            out[n, 0], out[n, 1], out[n, 2] = out[r, 0], out[r, 1], out[r, 2]
            continue
        seen[slot] = n
        i = _span_derivatives(tu, p, u[n], U, 1)
        j = _span_derivatives(tv, q, v[n], V, 1)
        _contract_u(A, U, i, j, 0, X, degrees, Y)
        if not _contract_normal(X, Y, V[0], V[1], q, out[n]):
            return False
    return True


def _panel_normals(ev, sites):
    """Evaluate Su × Sv for paired probes of a polynomial panel."""
    if (not ev.rational and ev._end_spans and not config.DISABLE_JIT
            and np.geterr()["under"] == "ignore"):
        u, v = ev._parameters(*sites.T, None)
        # Match the evaluator's choice of dense or local u reduction.
        # Their rounding can differ at a strict angle limit.
        if ev._local_pairs(len(u), 1):
            p, q = ev.p, ev.q
            degrees = None if (p, q) == _PANEL_DEGREES else (p, q)
            U, V = np.zeros((2, p+1)), np.zeros((2, q+1))
            X, Y = np.empty((2, q+1, 3))
            # Use an odd modulus since dyadic midpoints share low zero bits.
            seen = np.full(len(u) | 1, -1, dtype=np.intp)
            out = np.empty((len(u), 3))
            if _fill_panel_normals(ev.A, ev.tu, ev.tv, u, v, U, V, X, Y, degrees, seen, out):
                return out
        else:
            (X, Y), (B, D) = ev._tensor_factors(u, v, 1, 0)
            out = np.empty((len(u), 3))
            if _dense_normals(X, Y, B, D, out):
                return out
    # Replay exceptional arithmetic under NumPy's error policy.
    d = ev.derivs(sites, order=1)
    return np.cross(d[1, 0], d[0, 1])


@njit(cache=True, boundscheck=True)
def _fill_normal_terms(cells, source, curvature, dot, sine, projection, q, transverse, ids):
    """Compute the four geometric inputs to the cone test in one pass."""
    for i in range(len(cells)):
        # Match the three-term reductions and normalization in NumPy.
        owner = i if ids is None else ids[i]
        a, b, c = source[owner]
        x = y = z = 0.
        for j in range(3):
            nx, ny, nz = cells[i, j, 2], cells[i, j, 3], cells[i, j, 4]
            if transverse:
                nx, ny, nz = _transverse(nx, ny, nz, a, b, c)
            x += nx
            y += ny
            z += nz
        x, y, z = x/3, y/3, z/3
        length = np.hypot(np.hypot(x, y), z) if transverse else np.sqrt(x*x + y*y + z*z)
        if not np.isfinite(length):
            return False
        if length > 0:
            x, y, z = x/length, y/length, z/length
        for j in range(3):
            u, v, nx, ny, nz = cells[i, j]
            # NumPy sums start at positive zero, even for a cancelling axis.
            dot[i, j] = 0. + nx*a + ny*b + nz*c
            dx, dy, dz = _transverse(nx, ny, nz, a, b, c)
            sine[i, j] = np.sqrt(dx*dx + dy*dy + dz*dz)
            if transverse:
                nx, ny, nz = dx, dy, dz
            projection[i, j] = 0. + nx*x + ny*y + nz*z
            k = (j + 1) % 3
            du, dv = u - cells[i, k, 0], v - cells[i, k, 1]
            q[i, j] = du*du*curvature[owner, 0] + dv*dv*curvature[owner, 1]
            if not (np.isfinite(dot[i, j]) and np.isfinite(sine[i, j])
                    and np.isfinite(projection[i, j]) and np.isfinite(q[i, j])):
                return False
    return True


def _normal_terms(cells, source, curvature, *, transverse=False, ids=None):
    """Project normals for the peak test or their cross products for area."""
    if not config.DISABLE_JIT and np.geterr()["under"] == "ignore":
        dot, sine, projection, q = np.empty((4, len(cells), 3))
        if _fill_normal_terms(cells, source, curvature, dot, sine, projection, q, transverse, ids):
            return dot, sine, projection, q

    # Replay exceptional arithmetic under NumPy's error policy.
    if ids is not None:
        source, curvature = source[ids], curvature[ids]
    # Keep the three-term reductions in corner order without forming
    # a full product tensor for each projection.
    u, v, x, y, z = np.moveaxis(cells, 2, 0)
    a, b, c = source.T[:, :, None]
    dot = 0. + x*a + y*b + z*c
    dx, dy, dz = y*c-z*b, z*a-x*c, x*b-y*a
    sine = np.sqrt(dx*dx + dy*dy + dz*dz)
    if transverse:
        x, y, z = dx, dy, dz

    def mean(t):
        return (0. + t[:, 0] + t[:, 1] + t[:, 2])/3

    i, j, k = mean(x), mean(y), mean(z)
    length = np.hypot(np.hypot(i, j), k) if transverse else np.sqrt(i*i + j*j + k*k)
    length = np.where(length > 0, length, 1.)
    projection = 0. + x*(i/length)[:, None] + y*(j/length)[:, None] + z*(k/length)[:, None]
    cu, cv = curvature.T[:, :, None]
    du = u - u[:, [1, 2, 0]]
    dv = v - v[:, [1, 2, 0]]
    q = du*du*cu + dv*dv*cv
    return dot, sine, projection, q


def _constant_normals(n, curvature):
    """Zero second derivative bounds make N affine. Equal corners then fix N."""
    return ~curvature.any(axis=1) & (n[:, 1:] == n[:, :1]).all(axis=(1, 2))


@njit(inline="always")
def _normal_radius(a, b, c):
    if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(c)):
        return np.nan
    x, y, z = _ordered3(a, b, c)
    t = x - (z-y)
    return z/8 if t <= 0 else z/(8 - 2*(t/x)*(t/y))


@njit(cache=True, boundscheck=True)
def _fill_normal_radii(q, radius):
    for i in range(len(q)):
        radius[i] = _normal_radius(q[i, 0], q[i, 1], q[i, 2])


def _normal_radii(q):
    """Bound the Taylor remainder using all three squared edge lengths.

    After scaling UV by the square roots of the two curvature bounds,
    q holds the squared edge lengths. The Taylor sum in _normal_enclosure
    is half the weighted variance of these three vertices, so it is at
    most half the squared radius of their smallest enclosing circle.
    For sorted lengths squared x <= y <= z, a diameter suffices if
    x+y <= z. Otherwise use the circumcircle and the cosine rule at the
    largest angle. Both ratios below are at most one, even on thin cells.
    """
    if not config.DISABLE_JIT and np.geterr()["under"] == "ignore":
        radius = np.empty(len(q))
        _fill_normal_radii(q, radius)
        return radius

    x, y, z = np.sort(q, axis=1).T
    t = x - (z-y)
    radius = z/8
    acute = t > 0
    u = t[acute]
    radius[acute] = z[acute]/(8 - 2*(u/x[acute])*(u/y[acute]))
    return radius


@register_jitable
def _cone_clearance(a, b, c):
    """Test all three normalized edge terms together, -1 <= a <= b <= c < 1.

    With x_i = w_i sqrt(m_i), clearance is bounded below by
    x² + y² + z² - 2(a yz + b xy + c xz), up to vertex order.
    If b <= 0 only the xz term can cost clearance, and x² + z² covers it.
    Otherwise complete the square in x. The remaining diagonal terms
    (1-b²)y² + (1-c²)z² cover at least 2 yz sqrt((1-b²)(1-c²)).
    """
    return (b <= 0) | (a + b*c < np.sqrt((1-b)*(1+b)*(1-c)*(1+c)))


@njit(cache=True, boundscheck=True)
def _cap_normal_cells(n, active, sines, q, upper, target):
    """Check the three edges in place, keeping NumPy's angle differences and sines."""
    margin, root, terms = np.empty(3), np.empty(3), np.empty(3)
    for i, row in enumerate(active):
        for j in range(3):
            x, y, z = n[row, j]
            margin[j] = np.sqrt(x*x + y*y + z*z) * sines[i, j]
            if not np.isfinite(margin[j]):
                return False
            root[j] = np.sqrt(margin[j])
        for j in range(3):
            k = (j + 1) % 3
            excess = q[row, j]/2 - (margin[j] + margin[k])
            scale = 2*root[j]*root[k]
            if excess > 0 and excess >= scale:
                break
            # Discard surplus beyond one full edge share. With a corner
            # on the cone, a nonpositive excess needs no diagonal terms.
            terms[j] = max(-scale, excess)/scale if scale else 0.
        else:
            a, b, c = _ordered3(terms[0], terms[1], terms[2])
            if _cone_clearance(a, b, c):
                upper[row] = target
    return True


def _normal_enclosure(cells, source, curvature, best, limit=None):
    """Angles at the corners and a bound over each complete UV triangle."""
    n = cells[:, :, 2:]
    dot, sine, projection, q = _normal_terms(cells, source, curvature)
    angles = np.arctan2(sine, dot)
    if not np.all(np.hypot(sine, dot) > 0):
        raise ValueError("undefined panel normal")

    # Taylor expansion at a barycentric point bounds the distance from
    # N to the linear interpolant by sum_{i<j} w_i w_j Q(p_i-p_j)/2.
    radius = _normal_radii(q)
    # Projection on a common axis bounds the length of every convex
    # combination from below. Only retire cells that also exclude N=0.
    floor = projection.min(axis=1)
    if not np.isfinite(radius).all() or not np.isfinite(floor).all():
        raise ValueError("non-finite normal bound")
    clear = floor > radius
    # For acute angles the circular cone through the worst corner is
    # convex. For obtuse angles use the same cone of positive combinations
    # with unit corner vectors. Divide the most negative cosine by the
    # length floor for their interpolant. The error ball adds its tangent angle.
    angle = angles.max(axis=1)
    behind = clear & (dot.min(axis=1) < 0)
    if behind.any():
        # Keep the measured angle for a constant field. Converting its
        # cosine back to an angle can put equality just over the limit.
        behind &= ~_constant_normals(n, curvature)
        norms = np.linalg.norm(n[behind], axis=2)
        cosine = (dot[behind]/norms).min(axis=1)
        lower = (projection[behind]/norms).min(axis=1)
        angle[behind] = np.arccos(np.maximum(-1., cosine/lower))
    # Even an affine field can cross the origin or leave an obtuse cone.
    # In those cases split along the variation of N as well as its error.
    refine = ~clear | behind
    if refine.any():
        values = n[refine]
        q[refine] += np.linalg.norm(values - values[:, [1, 2, 0]], axis=2)
    upper = np.full(len(n), np.inf)
    upper[clear] = np.minimum(np.pi, angle[clear] + np.arcsin(radius[clear]/floor[clear]))
    if not np.isfinite(upper[clear]).all():
        raise ValueError("non-finite normal angle")

    # Centre an acute cone on each facet normal, containing all corners.
    # Convexity gives the interpolant clearance at least sum(w_i m_i)
    # for corner clearances m_i. Multiply by sum(w_i) = 1. After
    # subtracting the Taylor bound, each w_i w_j has a deficit of
    # Q_ij/2 - (m_i + m_j). Test whether the three w_i² m_i terms
    # can absorb these deficits together, including any edge surplus.
    def cap(active, target):
        if not active.size:
            return
        sines = np.sin(target - angles[active])
        if not config.DISABLE_JIT and np.geterr()["under"] == "ignore":
            if _cap_normal_cells(n, active, sines, q, upper, target):
                return
        margin = np.linalg.norm(n[active], axis=2) * sines
        root = np.sqrt(margin)
        nxt = [1, 2, 0]
        excess = q[active]/2 - (margin + margin[:, nxt])
        scale = 2*root*root[:, nxt]
        possible = (excess <= 0) | (excess < scale)
        terms = np.divide(np.maximum(-scale, excess), scale, out=np.zeros_like(scale),
                          where=possible & (scale > 0))
        a, b, c = np.sort(terms, axis=1).T
        fits = possible.all(axis=1) & _cone_clearance(a, b, c)
        upper[active[fits & np.isfinite(margin).all(axis=1)]] = target

    peak = max(best, angles.max())
    if peak < np.pi/2:
        cap(np.flatnonzero(clear & (upper > peak)), peak)
    if limit is not None and limit < min(peak, np.pi/2):
        # The face peak can be far above the limit on an unrelated facet.
        # A smaller cone can still certify this entire cell below the limit.
        cap(np.flatnonzero(clear & ~behind & (angle <= limit) & (upper > limit)), limit)
    return angles, upper, q.argmax(axis=1)


def _normal_limit(cells, ids, angles, upper, limit_deg, precision_deg, split, over, unresolved):
    """Refine ambiguous cells even when they cannot raise the face peak."""
    # Compare in the reported units, including when the limit equals a witness.
    lower, high = np.degrees(angles.max(axis=1)), np.degrees(upper)
    for i in np.flatnonzero((high > limit_deg) | (lower > limit_deg)):
        owner = int(ids[i])
        if owner in over:
            continue
        if lower[i] <= limit_deg and high[i] - lower[i] > precision_deg:
            split[i] = True
            continue
        uv = cells[i, angles[i].argmax(), :2]
        witness = dict(triangle=owner, uv=uv.tolist(), angleDeg=float(lower[i]))
        if lower[i] > limit_deg:
            # One witness suffices for the original triangle, even if
            # another child was inconclusive. Never cancel a peak split.
            over[owner] = witness
            unresolved.pop(owner, None)
        elif owner not in unresolved or high[i] > unresolved[owner]["upperDeg"]:
            unresolved[owner] = dict(witness, upperDeg=float(high[i]))


def _midpoint_normals(children, normals):
    """Fill both copies of each midpoint after releasing the parent cells."""
    n = len(children)//2
    mid = children[:n, 1]
    mid[:, 2:] = normals(mid[:, :2])
    children[n:, 0] = mid


@njit(inline="always")
def _ordered3(a, b, c):
    if a > b:
        a, b = b, a
    if b > c:
        b, c = c, b
    if a > b:
        a, b = b, a
    return a, b, c


@njit(inline="always")
def _clip_fraction(a, b, c):
    """Clip a single affine field, returning NaN to request a NumPy replay."""
    if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(c)):
        return np.nan
    a, b, c = _ordered3(a, b, c)
    if c <= 0:
        return 0.
    if a >= 0:
        return 1.
    if not np.isfinite(c-a):
        return np.nan
    if b <= 0:
        return (c/(c-a)) * (c/(c-b))
    return 1 - (a/(a-b)) * (a/(a-c))


@njit(inline="always")
def _area_centre(cell, h):
    """Choose a centre near the zero contour of the signed corner field."""
    a, b, c = h
    if min(a, b, c) < 0 < max(a, b, c):
        # Find the lone sign and intersect both incident edges.
        if (a > 0) == (b > 0):
            i = 2
        elif (a > 0) == (c > 0):
            i = 1
        else:
            i = 0
        j, k = (i+1) % 3, (i+2) % 3
        s, t = .5*h[i]/(h[i]-h[j]), .5*h[i]/(h[i]-h[k])
        u, v = cell[i, 0], cell[i, 1]
        u += s*(cell[j, 0]-u) + t*(cell[k, 0]-u)
        v += s*(cell[j, 1]-v) + t*(cell[k, 1]-v)
    else:
        i = 0 if abs(a) <= abs(b) else 1
        if abs(c) < abs(h[i]):
            i = 2
        u, v = cell[i, 0], cell[i, 1]
    return u, v


@njit(cache=True, boundscheck=True)
def _fill_area_fractions(hull, transverse, projection, q, cosine, lo, hi, geometry, corner_error):
    """Bound and clip both fields together without gathering arrays of corners."""
    low, high = np.empty(3), np.empty(3)
    for i in range(len(q)):
        radius = _normal_radius(q[i, 0], q[i, 1], q[i, 2])
        if not np.isfinite(radius):
            return False
        for j in range(3):
            h = hull[i, j]
            plane = h + cosine * (projection[i, j] - transverse[i, j])
            if not (np.isfinite(h) and np.isfinite(plane)):
                return False
            low[j] = min(h, plane)
            high[j] = max(h, plane)
            if corner_error is not None:
                low[j] -= corner_error[i, j]
                high[j] += corner_error[i, j]
        lo[i] = _clip_fraction(low[0]-radius, low[1]-radius, low[2]-radius)
        hi[i] = _clip_fraction(high[0]+radius, high[1]+radius, high[2]+radius)
        if not (np.isfinite(lo[i]) and np.isfinite(hi[i])):
            return False
        if geometry is None or lo[i] == hi[i] or radius == 0.:
            continue
        cells, ids, curvature = geometry
        cell = cells[i]
        u, v = _area_centre(cell, hull[i])
        cu, cv = curvature[ids[i]]
        for j in range(3):
            du, dv = cell[j, 0]-u, cell[j, 1]-v
            error = (du*du*cu + dv*dv*cv)/2
            low[j] -= error
            high[j] += error
        lower = _clip_fraction(low[0], low[1], low[2])
        upper = _clip_fraction(high[0], high[1], high[2])
        # Keep the uniform result if the extra cuts fail or rounding
        # leaves disjoint intervals. Never retire a negative gap.
        if lower <= hi[i] and upper >= lo[i] and lower <= upper:
            lo[i] = max(lo[i], lower)
            hi[i] = min(hi[i], upper)
    return True


def _area_fractions(hull, transverse, projection, q, cosine, geometry=None, corner_error=None):
    """Intersect the uniform bounds with a second pair of affine cuts.

    In curvature-scaled UV the Taylor remainder is bounded by half
    the weighted variance. For any centre P, half the weighted mean
    squared distance to P exceeds that bound by half the squared
    distance from the evaluation point to P. The mean is affine in
    the barycentric weights and tight near P. Use the midpoint of the
    interpolated zero contour or the corner closest to the limit.
    The choice only affects tightness, never the validity of the cut.
    """
    if not config.DISABLE_JIT and np.geterr()["under"] == "ignore":
        lo, hi = np.empty((2, len(q)))
        if _fill_area_fractions(hull, transverse, projection, q, cosine, lo, hi, geometry, corner_error):
            return lo, hi

    # Replay exceptional arithmetic under NumPy's error policy.
    radius = _normal_radii(q)
    plane = hull + cosine * (projection - transverse)
    low, high = np.minimum(hull, plane), np.maximum(hull, plane)
    if corner_error is not None:
        low -= corner_error
        high += corner_error
    lo = _positive_fraction(low - radius[:, None])
    hi = _positive_fraction(high + radius[:, None])
    if geometry is not None:
        _tighten_area(*geometry, hull, low, high, lo, hi)
    return lo, hi


def _tighten_area(cells, ids, curvature, hull, low, high, lo, hi):
    """NumPy replay of the local cuts on cells with unresolved area."""
    rows = np.flatnonzero(hi > lo)
    if not len(rows):
        return
    uv, h = cells[rows, :, :2], hull[rows]
    centre = uv[np.arange(len(rows)), np.abs(h).argmin(axis=1)]
    x, y, z = h.T
    cut = np.flatnonzero(((x < 0) | (y < 0) | (z < 0)) & ((x > 0) | (y > 0) | (z > 0)))
    a, b, c = (h[cut] > 0).T
    i = np.where(a == b, 2, np.where(a == c, 1, 0))
    j, k = (i+1) % 3, (i+2) % 3
    v = h[cut, i]
    s = (.5*v/(v-h[cut, j]))[:, None]
    t = (.5*v/(v-h[cut, k]))[:, None]
    p = uv[cut, i]
    centre[cut] = p + (s*(uv[cut, j]-p) + t*(uv[cut, k]-p))
    cu, cv = curvature[ids[rows]].T
    du = uv[:, :, 0] - centre[:, 0, None]
    dv = uv[:, :, 1] - centre[:, 1, None]
    error = (du*du*cu[:, None] + dv*dv*cv[:, None])/2
    cuts = np.concatenate((low[rows] - error, high[rows] + error))
    lower, upper = _positive_fraction(cuts).reshape(2, -1)
    lower = np.maximum(lo[rows], lower)
    upper = np.minimum(hi[rows], upper)
    keep = lower <= upper
    lo[rows[keep]], hi[rows[keep]] = lower[keep], upper[keep]


def _positive_fraction(values):
    """Fraction of a triangle where an affine function is strictly positive."""
    if not np.isfinite(values).all():
        raise ValueError("non-finite normal area bound")
    a, b, c = np.sort(values, axis=1).T
    # A cut isolates one corner. Multiply the two edge fractions at
    # that corner, taking the complement if it is the negative one.
    fraction = ((a >= 0) & (c > 0)).astype(float)
    cut = (a < 0) & (c > 0)
    i = cut & (b <= 0)
    fraction[i] = (c[i]/(c[i]-a[i])) * (c[i]/(c[i]-b[i]))
    i = cut & (b > 0)
    fraction[i] = 1 - (a[i]/(a[i]-b[i])) * (a[i]/(a[i]-c[i]))
    return fraction


@njit(cache=True, boundscheck=True)
def _fill_area_edges(cells, rows, q, edge):
    """Select the first maximum without materializing three normal differences per cell."""
    for i, row in enumerate(rows):
        best = -1.
        for j in range(3):
            k = (j + 1) % 3
            x = cells[row, j, 2] - cells[row, k, 2]
            y = cells[row, j, 3] - cells[row, k, 3]
            z = cells[row, j, 4] - cells[row, k, 4]
            bound = np.sqrt(x*x + y*y + z*z) + q[row, j]/2
            if not np.isfinite(bound):
                return False
            if bound > best:
                best, edge[i] = bound, j
    return True


def _area_edges(cells, rows, q):
    # Bound the speed along each edge by its secant plus Q/2.
    # Even an affine normal field (Q = 0) can cross a circular cone.
    if not config.DISABLE_JIT and np.geterr()["under"] == "ignore":
        edge = np.empty(len(rows), dtype=np.intp)
        if _fill_area_edges(cells, rows, q, edge):
            return edge
    n = cells[rows, :, 2:]
    delta = n - n[:, [1, 2, 0]]
    return (np.linalg.norm(delta, axis=2) + q[rows]/2).argmax(axis=1)


def _restore_source_axes(source, a, b, c, curvature):
    """Keep thin facets from losing their tilt before a supplementary cut."""
    from .stripefield import _integers

    rows = np.flatnonzero(~curvature.any(axis=1))
    if not len(rows):
        return
    # A component of the cross product may subtract nearly equal
    # products. Form such axes exactly from the stored coordinates,
    # then rescale before converting back to double for normalization.
    e, f = b[rows] - a[rows], c[rows] - a[rows]
    j, k = [1, 2, 0], [2, 0, 1]
    left, right = e[:, j]*f[:, k], e[:, k]*f[:, j]
    # A difference smaller than both operands has lost leading digits.
    cancel = np.abs(source[rows]) < np.minimum(np.abs(left), np.abs(right))
    for i in rows[cancel.any(axis=1)]:
        p, q, r = _integers(np.concatenate((a[i], b[i], c[i]))).reshape(3, 3)
        u, v = q-p, r-p
        axis = u[j]*v[k] - u[k]*v[j]
        scale = max(abs(axis))
        if not scale:
            raise ValueError("degenerate source triangle")
        source[i] = axis / scale


def _supplementary_cuts(ev, cells, axes, curvature, degrees, precision):
    """Try one cut from the opposite axis on affine normal fields."""
    # Subtract in degrees (exact for 90 < L < 180). The passing side
    # now has angle to -axis *below* the supplement. Negate the field
    # and its transverse coefficient together to keep the strict cut.
    small = np.radians(180. - degrees)
    dot, t, projection, q = _normal_terms(cells, -axes, curvature, transverse=True)
    length = np.hypot(t, dot)
    error = length * (np.spacing(small) + np.spacing(np.arctan2(t, dot)))

    # A small angle can come from cancellation in the derivatives or
    # the cross product. Allow for the scale of the operands before
    # cancellation, even on a tiny trim near a stationary point.
    # Each derivative basis row has absolute sum <= 2*degree/min_span.
    size = np.abs(ev.A).max(axis=(0, 1))
    du = 2 * ev.p / np.diff(np.unique(ev.tu)).min()
    dv = 2 * ev.q / np.diff(np.unique(ev.tv)).min()
    j, k = [1, 2, 0], [2, 0, 1]
    normal = 2 * (du*size[j]) * (dv*size[k])
    a = np.abs(axes)
    x, y, z = (normal[j]*a[:, k] + normal[k]*a[:, j]).T
    scale = np.hypot(np.hypot(x, y), z) + np.sin(small)*(a @ normal)
    # One epsilon per term of both tensor contractions in Su x Sv.
    error += (2 * ((ev.p+1) + (ev.q+1)) * np.finfo(float).eps * scale)[:, None]
    # Only use the new cut when this costs less than rounding L alone.
    better = (error < np.spacing(np.radians(degrees))*length).all(axis=1)
    # The transverse length in _normal_terms squares its components.
    # Leave cuts in the underflow range to the existing refinement.
    better &= (length*np.sin(small) >= np.sqrt(np.finfo(float).tiny)).all(axis=1)
    if not better.any():
        return
    hull = -_area_field(dot[better], t[better], small)
    lo, hi = _area_fractions(hull, t[better], projection[better], q[better], -np.cos(small),
                             corner_error=error[better])
    for i, low, high in zip(np.flatnonzero(better), lo, hi):
        if 0 <= high-low <= precision:
            yield i, float(low), float(high)


def _area_candidates(entries, vertices, faces, curvature, source, limit_deg, *,
                     panel=None, precision=None):
    """Resolve constant and shallow angles before adaptive clipping."""
    from .stripefield import _integers

    if not entries:
        return entries
    idx = [entry["triangle"] for entry in entries]
    n = vertices[faces[idx], 2:]
    fixed = _constant_normals(n, curvature[idx])
    # An affine normal may turn in the plane perpendicular to the
    # source or change length along a single ray. Check the stored
    # vectors exactly: a rounded cross product can hide a small turn.
    affine = ~curvature[idx].any(axis=1)
    for i in np.flatnonzero(~fixed & affine):
        corners = _integers(n[i].ravel()).reshape(3, 3)
        axis = abs(corners[0]).argmax()
        scale = corners[:, axis]
        same_ray = (scale*scale[0] > 0).all() and (corners*scale[0] == scale[:, None]*corners[0]).all()
        fixed[i] = same_ray or not (corners @ _integers(source[idx[i]])).any()
    if not fixed.any() and (panel is None or limit_deg <= 90):
        return entries
    # Reuse the strict degree comparison. On a constant field a rounding
    # error in projection or conversion affects the entire area, however
    # many times we bisect.
    for i in np.flatnonzero(fixed):
        fraction = float(entries[i]["angleDeg"] > limit_deg)
        entries[i].update(lowerFraction=fraction, upperFraction=fraction)
    if panel is not None and limit_deg > 90:
        rows = np.flatnonzero(~fixed & affine)
        if len(rows):
            owners = np.asarray(idx)[rows]
            cuts = _supplementary_cuts(panel, vertices[faces[owners]], source[owners],
                                       curvature[owners], limit_deg, precision)
            for k, lo, hi in cuts:
                i = rows[k]
                entries[i].update(lowerFraction=lo, upperFraction=hi)
                fixed[i] = True
    return [entries[i] for i in np.flatnonzero(~fixed)]


def _area_field(dot, transverse, limit):
    # Subtract angles first to preserve equality at the limit.
    return np.hypot(transverse, dot) * np.sin(np.arctan2(transverse, dot) - limit)


# Midpoints 3, 4, 5 lie on edges 01, 12, 20. Keep edge order so Q/4
# applies componentwise even in the middle (point-reflected) triangle.
_QUARTERS = ((0, 3, 5), (3, 1, 4), (5, 4, 2), (4, 5, 3))


@njit(cache=True, boundscheck=True)
def _fill_quarter_area(cells, source, curvature, ids, hull, transverse, q, cosine, rows, lo, hi, margin):
    """Reuse one set of four triangles for all retiring cells."""
    nodes = np.empty((6, 5))
    values, norms, errors = np.zeros((3, 6))
    children = np.empty((4, 3, 5))
    owners = np.empty(4, dtype=np.intp)
    dot, t, projection, edges, h, error = np.empty((6, 4, 3))
    a, b = np.empty((2, 4))
    for i in rows:
        for j in range(3):
            for axis in range(5):
                x = cells[i, j, axis]
                nodes[j, axis] = x - cells[i, 0, axis] if axis < 2 else x
            values[j], norms[j] = hull[i, j], transverse[i, j]
            if margin is not None:
                errors[j] = margin[i, j]
        for j in range(3):
            k = (j+1) % 3
            for axis in range(5):
                nodes[j+3, axis] = nodes[j, axis]/2 + nodes[k, axis]/2
            values[j+3] = values[j]/2 + values[k]/2
            norms[j+3] = norms[j]/2 + norms[k]/2
            errors[j+3] = q[i, j]/8 + (errors[j]+errors[k])/2
        for r in range(4):
            owners[r] = ids[i]
            for j in range(3):
                k = _QUARTERS[r][j]
                for axis in range(5):
                    children[r, j, axis] = nodes[k, axis]
        if not _fill_normal_terms(children, source, curvature, dot, t, projection, edges, True, owners):
            return False
        for r in range(4):
            for j in range(3):
                k = _QUARTERS[r][j]
                edges[r, j] = q[i, j]/4
                h[r, j] = values[k] + cosine*(t[r, j] - norms[k])
                error[r, j] = errors[k]
        geometry = children, owners, curvature
        if not _fill_area_fractions(h, t, projection, edges, cosine, a, b, geometry, error):
            return False
        lower = max(lo[i], (a[0]+a[1]+a[2]+a[3])/4)
        upper = min(hi[i], (b[0]+b[1]+b[2]+b[3])/4)
        if lower <= upper:
            lo[i], hi[i] = lower, upper
    return True


def _quarter_area(cells, source, curvature, ids, hull, transverse, q, cosine, rows, lo, hi, margin=None):
    """Tighten retiring cells using the affine normal interpolant, without probes.

    Each midpoint normal differs from the true one by at most Q(edge)/8.
    The signed cone field is 1-Lipschitz, so interpolate these uncertainties
    along with the corner bounds. The remaining Taylor error on each of the
    four equal-area triangles uses half-length edges. Intersect with the
    original interval so neither cut can widen the result.
    """
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    if not config.DISABLE_JIT and np.geterr()["under"] == "ignore":
        if _fill_quarter_area(cells, source, curvature, ids, hull, transverse, q, cosine, rows, lo, hi, margin):
            return

    def quarters(values):
        mids = values/2 + values[:, [1, 2, 0]]/2
        return np.concatenate((values, mids), axis=1)[:, _QUARTERS]

    # Replay in batches so the child array fits the same working set.
    step = max(1, _BASIS_CACHE_MAX_ENTRY // (4*cells[0].nbytes))
    for start in range(0, len(rows), step):
        r = rows[start:start+step]
        parents = cells[r]
        # Work in local UV so a small edge at a large offset still halves.
        parents[:, :, :2] -= parents[:, :1, :2]
        children = quarters(parents).reshape(-1, 3, 5)
        owners = np.repeat(ids[r], 4)
        _, t, projection, _ = _normal_terms(children, source, curvature, transverse=True, ids=owners)
        # The axial part of the signed field is linear. Correct only
        # the transverse norm, preserving the original corner values.
        average = quarters(transverse[r]).reshape(-1, 3)
        h = quarters(hull[r]).reshape(-1, 3) + cosine*(t - average)
        error = np.column_stack((np.zeros((len(r), 3)), q[r]/8))[:, _QUARTERS]
        if margin is not None:
            error += quarters(margin[r])
        a, b = _area_fractions(h, t, projection, np.repeat(q[r]/4, 4, axis=0), cosine,
                               (children, owners, curvature), error.reshape(-1, 3))
        lower = np.maximum(lo[r], a.reshape(-1, 4).mean(axis=1))
        upper = np.minimum(hi[r], b.reshape(-1, 4).mean(axis=1))
        keep = lower <= upper
        lo[r[keep]], hi[r[keep]] = lower[keep], upper[keep]


def _area_margin(dot, transverse, ids, angle_error):
    """Sine is 1-Lipschitz. Scale angular error by the normal length."""
    if angle_error is None:
        return None
    return angle_error[ids, None] * np.hypot(transverse, dot)


def _sample_area_quarters(cells, source, curvature, normals, limit, ids, rows, lo, hi, capacity, ratio, *,
                          angle_error=None):
    """Stream one split and a final cut without queuing an oversized generation.

    Use actual spline normals at the three edge midpoints. If the four
    children still exceed their share of the gap, apply the same cut to
    the uncertain children once. Never queue these cells for bisection.
    """
    cosine = 0. if limit == np.pi/2 else np.cos(limit)

    def cross(a, b):
        return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]

    def probe(parents, owners, target=None):
        uv = parents[:, :, :2]
        end = uv[:, [1, 2, 0]]
        mid = (uv + end)/2
        samples = mid.reshape(-1, 2)
        values = np.column_stack((samples, normals(samples))).reshape(-1, 3, 5)
        nodes = np.concatenate((parents, values), axis=1)
        children = nodes[:, _QUARTERS].reshape(-1, 3, 5)
        child_ids = np.repeat(owners, 4)
        dot, t, projection, q = _normal_terms(children, source, curvature, transverse=True, ids=child_ids)
        hull = _area_field(dot, t, limit)
        error = _area_margin(dot, t, child_ids, angle_error)
        a, b = _area_fractions(hull, t, projection, q, cosine, (children, child_ids, curvature), error)
        count = len(samples)

        # A rounded midpoint need not lie on its edge. Use actual UV
        # areas and bound the three signed slivers between the original
        # boundary and the broken one by their full areas. The normal
        # bounds cover the whole source UV box, including those slivers.
        area = cross(uv[:, 1]-uv[:, 0], uv[:, 2]-uv[:, 0])[:, None]
        x, y, z = children[:, 0, :2], children[:, 1, :2], children[:, 2, :2]
        with np.errstate(divide="ignore", invalid="ignore"):
            weights = cross(y-x, z-x).reshape(-1, 4)/area
            slivers = cross(end-uv, mid-uv)/area
        valid = ((weights > 0).all(axis=1) & np.isfinite(weights).all(axis=1)
                 & np.isfinite(slivers).all(axis=1))
        weights[~valid] = 0.
        slivers[~valid] = 0.
        if target is not None:
            # Distribute the required reduction in proportion to each
            # cell's gap. This only selects probes. Acceptance still
            # uses both original tests on each complete source facet.
            gap = (weights * (b-a).reshape(-1, 4)).sum(axis=1)
            last = np.flatnonzero(np.repeat(gap > target, 4) & (b > a))
            if len(last):
                low, high, extra = probe(children[last], child_ids[last])
                count += extra
                intersect(last, a, b, low, high)
        # Bound the positive and complementary areas from below.
        # Subtract outward slivers from both. Inward slivers need
        # no credit. This preserves exact zero and one at full cuts.
        outside = np.maximum(-slivers, 0.).sum(axis=1)
        lower = (weights*a.reshape(-1, 4)).sum(axis=1) - outside
        upper = 1 - (weights*(1-b).reshape(-1, 4)).sum(axis=1) + outside
        lower[~valid], upper[~valid] = 0., 1.
        return lower, upper, count

    def intersect(r, low, high, a, b):
        a = np.maximum(low[r], a)
        b = np.minimum(high[r], b)
        keep = a <= b
        low[r[keep]], high[r[keep]] = a[keep], b[keep]

    # Keep even a fully active second level within the cell budget.
    family = len(_QUARTERS) + len(_QUARTERS)**2
    step = max(1, capacity // family)
    samples = 0
    for start in range(0, len(rows), step):
        r = rows[start:start+step]
        target = (hi[r]-lo[r])*ratio[ids[r]] if capacity >= family else None
        a, b, count = probe(cells[r], ids[r], target)
        samples += count
        intersect(r, lo, hi, a, b)
    return samples


def _normal_area(cells, source, curvature, normals, limit, precision, *, panel=None, angle_error=None):
    """Enclose the fraction above the angular limit on each source triangle."""
    args = cells, source, curvature, normals, limit, precision, panel, angle_error
    lo, hi, samples = _area_pass(*args, refine=panel is not None)
    if lo is None:
        # Tighter bounds can change the split order and the allocation of
        # final probes. Retry the original schedule before rejecting a facet.
        lo, hi, extra = _area_pass(*args, refine=False)
        samples += extra
    return lo, hi, samples


def _area_pass(cells, source, curvature, normals, limit, precision, panel, angle_error, *, refine):
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    roots = cells
    original = curvature
    count = len(roots)
    capacity = max(count, _BASIS_CACHE_MAX_ENTRY // cells[0].nbytes)
    pending = []
    available = _BASIS_CACHE_MAX_ENTRY
    ids = np.arange(count)
    lower, upper = np.zeros((2, count))
    cosine = 0. if limit == np.pi/2 else np.cos(limit)

    def sample_oversized(cells, ids, oversized, weight, lo, hi):
        gap = weight * np.bincount(ids, hi-lo, minlength=count)
        # An affine field already has exact interpolated midpoints.
        retry = oversized & (gap > precision) & curvature.any(axis=1)
        if not retry.any():
            return 0
        # At most one facet can exceed capacity in a batch of at most
        # twice that size. Keep the original probe allocation first:
        # a tighter bound can change which children receive a second cut.
        active = np.flatnonzero(retry[ids] & (hi > lo))
        ratio = np.zeros(count)
        ratio[retry] = precision/gap[retry]
        initial = lo[active], hi[active]
        probes = _sample_area_quarters(
            cells, source, curvature, normals, limit, ids, active, lo, hi, capacity, ratio,
            angle_error=angle_error)
        if panel is None or weight * np.bincount(ids, hi-lo, minlength=count)[retry].max() <= precision:
            return probes

        # A steep part of the facet may be far from the contour. The box
        # of these cells covers their midpoint cuts and rounding slivers.
        # Earlier cells still need the full facet bound.
        uv = cells[active, :, :2]
        box = np.array([uv.min(axis=(0, 1)), uv.max(axis=(0, 1))])
        del uv
        bound = _normal_second_bounds(panel, box, np.array([[0, 1]]), finer=True)
        if not (bound < curvature[retry]).any():
            return probes

        # Replay from the pre-sampling intervals on the smaller box.
        lo[active], hi[active] = initial
        return probes + _sample_area_quarters(
            cells, source, np.minimum(curvature, bound), normals, limit, ids, active, lo, hi,
            capacity, ratio, angle_error=angle_error)

    # Scope the projection, clipping and grouping arrays to a single
    # decision. Release them before building the next bisection batch.
    def select(cells, ids, depth, hull):
        nonlocal available, samples
        # For facet normal a, the sign of |N x a| cos L - (N.a) sin L
        # tests angle(N,a) > L. This function is 1-Lipschitz in N.
        # Bound the norm of the interpolated cross product above by
        # convexity and below by projection along its mean direction.
        # The two bounds exchange roles for an obtuse limit.
        dot, transverse, projection, q = _normal_terms(cells, source, curvature, transverse=True, ids=ids)
        if depth == 0:
            hull = _area_field(dot, transverse, limit)
        else:
            # Each pair of children shares one new corner. Only the
            # projection axis and error bounds depend on the new cell.
            n = len(cells)//2
            hull[:n, 1] = hull[n:, 0] = _area_field(dot[:n, 1], transverse[:n, 1], limit)
        margin = _area_margin(dot, transverse, ids, angle_error)
        lo, hi = _area_fractions(hull, transverse, projection, q, cosine, (cells, ids, curvature), margin)

        # Every bisection halves source area. Refine only cells that
        # contribute uncertainty to an unfinished original triangle.
        weight = 2.**(-depth)
        gap = weight * np.bincount(ids, hi-lo, minlength=count)
        split = (hi > lo) & (gap[ids] > precision)
        # Use the final cuts also when one facet alone would overflow
        # the next batch. There is no room to bisect it, but its current
        # cells may already certify the requested gap without more probes.
        rows = np.flatnonzero(split)
        oversized = None
        if len(rows) > capacity:
            sizes = np.bincount(ids[rows], minlength=count)
            if sizes.max() > capacity:
                oversized = sizes > capacity
                split &= ~oversized[ids]
                rows = np.flatnonzero(split)
                sizes[oversized] = 0
        final = np.flatnonzero((hi > lo) & ~split)
        if len(final):
            _quarter_area(cells, source, curvature, ids, hull, transverse, q, cosine, final, lo, hi, margin)
        if oversized is not None and capacity >= len(_QUARTERS):
            samples += sample_oversized(cells, ids, oversized, weight, lo, hi)
        # These clipping arrays are disposable. Suppress unfinished
        # contributions in place instead of gathering three subarrays.
        lo[split] = hi[split] = 0.
        lower[:] += weight * np.bincount(ids, lo, minlength=count)
        upper[:] += weight * np.bincount(ids, hi, minlength=count)
        if oversized is not None:
            gap = weight * np.bincount(ids, hi-lo, minlength=count)
            if not np.all(np.maximum(gap[oversized], upper[oversized]-lower[oversized]) <= precision):
                if curvature is not original:
                    return None, None, None
                raise ValueError("normal area refinement exceeded the working set")
        if not len(rows):
            return rows, None, None
        if len(rows) > capacity:
            # A facet's gap needs all its active descendants together.
            # Keep a prefix of whole facets. The rest can pause at this
            # split without losing the area already retired above.
            stop = sizes.cumsum().searchsorted(capacity, side="right")
            keep = ids[rows] < stop
            later = rows[~keep]
            # Share one cache entry across all saved batches. Copy only
            # the parents to bisect, their signed corners, IDs and edges.
            # The byte budget also implies len(later) <= capacity.
            size = len(later) * (cells[0].nbytes + hull[0].nbytes + ids.itemsize + rows.itemsize)
            if size <= available:
                edges = _area_edges(cells, later, q)
                pending.append((ids[later], cells[later], hull[later], edges, depth, size))
                available -= size
            else:
                # With no room for the batch, queue just its root IDs
                # and discard their partial sums before starting over.
                restart = stop + np.flatnonzero(sizes[stop:])
                pending.append((restart, None, None, None, 0, 0))
                lower[restart] = upper[restart] = 0.
            rows = rows[keep]
        return rows, _area_edges(cells, rows, q), hull

    samples = 0
    depth = 0
    hull = None
    while depth < np.finfo(float).nmant:
        rows, edge, hull = select(cells, ids, depth, hull)
        if rows is None:
            return None, None, samples
        if not len(rows):
            if not pending:
                return lower, upper, samples
            ids, cells, hull, edge, depth, size = pending.pop()
            if cells is None:
                cells = roots[ids]
                continue
            # These parents already passed select at the saved depth.
            # Their siblings have already contributed to the area sums.
            available += size
            rows = np.arange(len(ids))
        # Unlike a peak search, a contour can start with only one triangle
        # and grow to thousands of cells. Revisit the grid once a batch
        # can pay for every Bezier rectangle that fits the net budget.
        if refine and len(rows) * _normal_cell_bytes(panel) >= _BASIS_CACHE_MAX_ENTRY:
            refine = False
            levels = _normal_depth(panel, cells, rows)
            if levels > 2:
                # Bound the original triangles, including the full span
                # rectangles of any paused or restarted facets.
                local = _normal_second_bounds(panel, roots[:, :, :2].reshape(-1, 2),
                                              np.arange(3*count).reshape(-1, 3), finer=True, extra=levels-2)
                if (local < curvature).any():
                    curvature = np.minimum(curvature, local)
                del local
        cells = _bisect_cells(cells, rows, edge, 2)
        _midpoint_normals(cells, normals)
        # Copy signed values in the same corner order as the normals.
        # Leave the midpoint empty until its own angle is available.
        hull = _bisect_cells(hull[:, :, None], rows, edge, 0)[:, :, 0]
        ids = np.tile(ids[rows], 2)
        samples += len(rows)
        del rows, edge
        depth += 1
    if curvature is not original:
        return None, None, samples
    raise ValueError("could not resolve normal area to the requested precision")


def triangle_normal_peak(face, points, triangles, uv, precision_deg, *, limit_deg=None, area_precision=None):
    """Enclose the largest facet-to-spline angle on one polynomial C2 panel.

    Use the linear UV correspondence of triangle_peak and the first
    triangle's winding for the whole panel, as in paneltrim._normal_error.
    The returned UV and source triangle witness the lower angle in degrees.
    With a limit, overLimit gives one witness per exceeding triangle,
    not necessarily its maximum. An unresolved triangle has a bracket
    straddling the limit within precision_deg. Both lists use input order.
    area_precision bounds the interval width for the fraction of each
    listed source triangle above the limit. All other fractions are zero.
    areaSamples counts midpoint evaluations, including any repeated
    when unfinished triangles are processed in smaller groups.
    This double-precision check assumes the trim matches the projection.
    """
    from . import classa
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    ev = classa._face_eval(face)
    if (not isinstance(ev, classa._BSplineFace) or ev.wrap is not None or ev.rational
            or (ev.umin, ev.umax, ev.vmin, ev.vmax) != (0., 1., 0., 1.)):
        raise ValueError("expected a nonperiodic polynomial spline panel on the unit square")
    xyz, uv = np.asarray(points, float), np.asarray(uv, float)
    if (uv.ndim != 2 or uv.shape[1] != 2 or xyz.shape != (len(uv), 3) or not np.isfinite(xyz).all()
            or not np.isfinite(uv).all() or (uv < 0).any() or (uv > 1).any()
            or not np.isfinite(precision_deg) or precision_deg <= 0):
        raise ValueError("expected finite XYZ, unit UV samples and positive precision in degrees")
    faces = _indices(triangles, len(uv))
    limit = None
    if limit_deg is not None:
        if not 0 < limit_deg < 180:
            raise ValueError("normal limit must be between 0 and 180 degrees")
        limit = np.radians(limit_deg)
        over, unresolved = {}, {}
    if area_precision is not None and (limit is None or not 0 < area_precision < 1):
        raise ValueError("area_precision requires a normal limit and a fraction between 0 and 1")
    a, b, c = uv[faces].transpose(1, 0, 2)
    winding = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) - (b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
    a, b, c = xyz[faces].transpose(1, 0, 2)
    source = np.cross(b-a, c-a)
    curvature = _normal_second_bounds(ev, uv, faces)
    _restore_source_axes(source, a, b, c, curvature)
    lengths = np.linalg.norm(source, axis=1)
    if (winding == 0).any() or not (np.isfinite(lengths) & (lengths > 0)).all():
        raise ValueError("degenerate source triangle")
    source *= (np.sign(winding[0])/lengths)[:, None]

    def normals(sites):
        return _panel_normals(ev, sites)

    vertices = np.column_stack((uv, normals(uv)))
    cells = vertices[faces]
    if area_precision is None:
        del vertices
    ids = np.arange(len(faces))
    samples = len(uv)
    best, retired = -1., 0.
    precision = np.radians(precision_deg)
    for depth in range(np.finfo(float).nmant):
        angles, upper, edge = _normal_enclosure(cells, source[ids], curvature[ids], best, limit)
        if depth == 0 and area_precision is not None:
            facet_upper = upper
        i, j = np.unravel_index(angles.argmax(), angles.shape)
        if angles[i, j] > best:
            best, owner, witness = angles[i, j], ids[i], cells[i, j, :2].copy()
        split = upper > best + precision
        if limit is not None:
            _normal_limit(cells, ids, angles, upper, limit_deg, precision_deg, split, over, unresolved)
        retired = max(retired, upper[~split].max(initial=0.))
        rows = np.flatnonzero(split)
        if not len(rows):
            result = dict(lowerDeg=float(np.degrees(best)), upperDeg=float(np.degrees(max(best, retired))),
                          uv=witness.tolist(), triangle=int(owner), samples=samples)
            if limit is not None:
                result.update(limitDeg=float(limit_deg), overLimit=[over[k] for k in sorted(over)],
                              unresolved=[unresolved[k] for k in sorted(unresolved)])
            if area_precision is not None:
                entries = _area_candidates(result["overLimit"] + result["unresolved"],
                                           vertices, faces, curvature, source, limit_deg,
                                           panel=ev, precision=area_precision)
                result["areaSamples"] = 0
                if entries:
                    idx = [entry["triangle"] for entry in entries]
                    # Localize off-trim curvature on quarter spans. Area
                    # refinement follows the entire threshold contour.
                    local = _normal_second_bounds(ev, uv, faces[idx], finer=True)
                    # Even the first cut can pass through a sampled corner.
                    # Allow one ulp each for the limit conversion and atan2.
                    # Keep the tighter of the facet and panel bounds so a
                    # reversed neighbor cannot swamp a shallow crossing.
                    peak = np.minimum(facet_upper[idx], max(best, retired))
                    error = np.spacing(limit) + np.spacing(np.nextafter(peak, np.inf))
                    lo, hi, result["areaSamples"] = _normal_area(
                        vertices[faces[idx]], source[idx], np.minimum(local, curvature[idx]),
                        normals, limit, area_precision, panel=ev, angle_error=error)
                    for entry, a, b in zip(entries, lo, hi):
                        entry.update(lowerFraction=float(a), upperFraction=float(b))
            return result
        count = len(rows)
        if count > max(len(faces), _BASIS_CACHE_MAX_ENTRY // cells[0].nbytes):
            raise ValueError("normal peak refinement exceeded the working set")
        if depth == 0:
            # Rows still index source facets. Localize curvature once,
            # before every descendant inherits the same off-trim maxima.
            levels = _normal_depth(ev, cells, rows)
            if levels >= 2:
                local = _normal_second_bounds(ev, uv, faces[rows], finer=True, extra=levels-2)
                curvature[rows] = np.minimum(local, curvature[rows])
        cells = _bisect_cells(cells, rows, edge[rows], 2)
        _midpoint_normals(cells, normals)
        samples += count
        ids = np.tile(ids[rows], 2)
    raise ValueError("could not resolve triangle normal peak to the requested precision")


def triangle_peak(face, points, triangles, uv, precision):
    """Bound the error over complete projected triangles in source units.

    The caller supplies the planar correspondence used in trim_panel.
    Check trim topology separately. This evaluates the clamped C1 or smoother
    support at the supplied UV coordinates, including points on the rim.
    Rational panels require positive weights.
    """
    from . import classa

    return _triangle_peak(classa._face_eval(face), points, triangles, uv, precision)


def _triangle_peak(ev, points, triangles, uv, precision, basis=None, boxes=None):
    return _panel_peak(ev, points, uv, precision, triangles, loop=False, basis=basis, boxes=boxes)


def _loop_peak(ev, points, uv, precision):
    """Bound one closed trim in traversal order, including the last edge."""
    return _panel_peak(ev, points, uv, precision, None, loop=True)


def _panel_peak(ev, points, uv, precision, triangles, *, loop, basis=None, boxes=None,
                on_midpoints=None):
    """Evaluate a nonperiodic spline net in its local frame."""
    from . import classa

    if not isinstance(ev, classa._BSplineFace) or ev.wrap is not None or min(ev.p, ev.q) < 2:
        raise ValueError("expected a nonperiodic spline panel of degree at least two")
    if ev.rational and not (ev.A[..., 3] > 0).all():
        raise ValueError("expected positive panel weights")
    xyz, uv = np.asarray(points, float), np.asarray(uv, float)
    if (uv.ndim != 2 or xyz.shape != (len(uv), 3) or uv.shape != (len(xyz), 2) or not np.isfinite(xyz).all()
            or not np.isfinite(uv).all() or not np.isfinite(precision) or precision <= 0):
        raise ValueError("expected finite XYZ and UV samples and positive precision")
    if loop:
        ids = np.arange(len(uv))
        faces = np.column_stack((ids, np.roll(ids, -1)))
        if len(ids) < 3 or (uv == np.roll(uv, -1, axis=0)).all(axis=1).any():
            raise ValueError("expected a trim loop with nonzero edges")
    else:
        faces = _indices(triangles, len(uv))
    if (uv.min(0) < [ev.umin, ev.vmin]).any() or (uv.max(0) > [ev.umax, ev.vmax]).any():
        raise ValueError("sample outside spline parameter domain")
    # Large parameter offsets can round a half span onto the wrong part
    # of its control net. Move each axis toward zero before subdivision.
    shift = np.clip([0., 0.], [ev.umin, ev.vmin], [ev.umax, ev.vmax])
    U, V = ev._Bu, ev._Bv
    if shift.any():
        from scipy.interpolate import BSpline
        U, V = (BSpline(b.t-d, b.c, b.k) for b, d in zip((U, V), shift))
        uv = uv - shift
    if shift.any() or ev.rational:
        # Precomputed rows and ranges are for unshifted polynomial graphs.
        basis = boxes = None
    lo, hi, index, sample, n = _bound(U, V, ev.A, uv, xyz - ev.origin, faces, precision,
                                      basis=basis, boxes=boxes, on_midpoints=on_midpoints)
    if loop:
        a, b = uv[faces[index]]
        axis = np.argmax(abs(b-a))
        fraction = float((sample[axis] - a[axis]) / (b[axis] - a[axis]))
    if shift.any():
        sample[:2] += shift
        # The witness must still be representable in the caller's chart.
        point = ev.derivs(sample[None, :2], order=0)[0, 0][0]
        n += 1
        if not abs(np.linalg.norm((point-ev.origin) - sample[2:5]) - lo) <= precision:
            raise ValueError("parameter resolution cannot represent the peak witness")
    result = dict(lower=float(lo), upper=float(hi), samples=n,
                  uv=sample[:2].tolist(), point=(sample[2:5] + ev.origin).tolist())
    if loop:
        # As for zebra probes, each segment owns its starting vertex.
        if fraction == 1.:
            index, fraction = (index+1) % len(uv), 0.
        return dict(result, edge=index, fraction=fraction)
    return dict(result, triangle=index)


def _midpoint_contacts(target, capacity=None):
    """Keep the largest observed violation per retained source triangle."""
    hits = {}

    def collect(ids, samples, distances):
        for i in np.flatnonzero(distances > target):
            k = ids[i]
            if capacity is not None and len(hits) >= capacity and k not in hits:
                continue
            if k not in hits or distances[i] > hits[k][0]:
                hits[k] = distances[i], samples[i].copy()

    return hits, collect


def _grid_peak(surface, vertices, triangles, precision, target):
    """Collect sampled violations during the full XYZ check of a [0,1]² grid.

    The largest observed miss per source triangle can constrain the next
    projection. Only the global upper bound can accept the current fit.
    """
    from .classa import _BSplineFace

    ev = _BSplineFace.from_surface(surface)
    hits, collect = _midpoint_contacts(target)
    check = _panel_peak(ev, vertices[:, 2:], vertices[:, :2], precision, triangles,
                        loop=False, on_midpoints=collect)
    rows = np.array([point for _, point in hits.values()]).reshape(-1, 5)
    rows[:, 2:] += ev.origin
    return check, rows


class _HeightPeak:
    """Bound a quintic height fit in the fixed plane of the input samples."""

    def __init__(self, uv, z, triangles, shape, precision):
        from scipy.interpolate import BSpline
        from .surfacing import _BASIS_CACHE_MAX_ENTRY, _flat_knots

        self.U, self.V = [BSpline(_flat_knots(n, 5, False), np.eye(n), 5) for n in shape]
        self.shape, self.triangles = shape, triangles
        self.uv, self.z = uv, z
        self.gap = precision
        # Repeated trials share only the original vertex weights and coarse
        # span lookup. Recompute the hulls and adaptive samples for every net.
        self.basis = None
        if len(uv)*sum(shape)*np.dtype(float).itemsize <= _BASIS_CACHE_MAX_ENTRY:
            work = np.empty((1, self.U.k + 1))
            self.basis = _basis_values(self.U, uv[:, 0], work), _basis_values(self.V, uv[:, 1], work)
        self.boxes = _fixed_boxes(self.U, self.V, uv, triangles)

    def bound(self, h, *, limit=None, on_midpoints=None):
        return _bound(self.U, self.V, h.reshape(*self.shape, 1), self.uv, self.z[:, None],
                      self.triangles, self.gap, limit=limit, boxes=self.boxes, basis=self.basis,
                      on_midpoints=on_midpoints)

    def row(self, sample):
        return np.outer(self.U(sample[0]), self.V(sample[1])).ravel()


class _MeshPeak(_HeightPeak):
    """Add constraints at the largest misses without reweighting the RMS data."""

    def __init__(self, uv, z, triangles, shape, limit, precision):
        super().__init__(uv, z, triangles, shape, precision/2)
        self.rows, self.values = [], []
        # Half the requested interval covers the subdivision uncertainty.
        # Keep the other half for the independent STEP readback check.
        self.target = limit - precision

    def add_violation(self, h, *, batch=False):
        from .surfacing import _BASIS_CACHE_MAX_ENTRY

        limit = self.target + self.gap
        room = 1
        if batch:
            # The pole count limits a single batch. Older contacts still
            # occupy storage, but many are no longer binding. Charging
            # them against every batch stalls tight fits at one new row.
            remaining = _BASIS_CACHE_MAX_ENTRY // h.nbytes - len(self.rows)
            room = min(h.size, remaining)
        # Two triangles can nominate the same midpoint. Retain up to
        # one batch of (u, v, z) candidates and apply the remaining
        # dense row budget only after collapsing shared contacts.
        hits, collect = _midpoint_contacts(self.target, h.size) if room > 1 else ({}, None)
        _, hi, _, sample, _ = self.bound(h, limit=limit, on_midpoints=collect)
        if hi <= limit:
            return False
        # Always add the global witness first. Adjacent triangles can
        # report the same point on a shared edge, with the same height.
        contacts = {tuple(sample[:3]): sample}
        for _, point in sorted(hits.values(), key=lambda hit: -hit[0]):
            if len(contacts) >= room:
                break
            contacts[tuple(point)] = point
        for point in contacts.values():
            self.rows.append(self.row(point))
            self.values.append(point[2])
        return True

    def backoff(self, solve, t, floor, evaluate, h):
        from .surfacing import _limit_peak

        def peak(pair):
            worst = np.abs(evaluate(pair[1]) - self.z).max()
            if self.rows:
                worst = max(worst, np.abs(np.array(self.rows) @ pair[1] - self.values).max())
            return worst

        def at(w):
            w = max(w, floor)
            return w, solve(w)

        for _ in range(h.size):
            t, h = _limit_peak(at, t, (t, h), peak, self.target)
            if not self.add_violation(h):
                return t, h
        raise ValueError("could not resolve the peak over the panel triangles")

    def project(self, h0, evaluate, row, modes):
        from .surfacing import _BASIS_CACHE_MAX_ENTRY, _project_heights

        # Each witness adds a linear inequality in pole heights. Keep
        # the objective centred on the free net even when starting from
        # a previous active set. Redundant contacts can still leave.
        n = len(self.z)

        def sample(i):
            return row(i) if i < n else self.rows[i - n]

        def heights(h):
            return np.concatenate((evaluate(h), extra @ h))

        # Each retry appends constraints with the same free net and
        # fit metric. Keep the signed rows and both QR factors when a
        # full set fits. Larger nets can still replay a bounded prefix.
        active = [] if 3 * h0.nbytes * len(h0) <= _BASIS_CACHE_MAX_ENTRY else None
        path = [] if active is None else None
        for _ in range(h0.size):
            extra = np.asarray(self.rows).reshape(-1, h0.size)
            values = np.concatenate((self.z, self.values))
            args = h0, values, self.target, heights, sample, modes
            try:
                h, _ = _project_heights(*args, path=path, active=active)
            except ValueError:
                if not active:
                    raise
                # A new constraint can be dependent on the old active set.
                # Retry from the free net before rejecting the fit.
                active.clear()
                h, _ = _project_heights(*args, active=active)
            if not self.add_violation(h, batch=True):
                return h, np.sqrt(np.mean((evaluate(h) - self.z)**2))
        raise ValueError("could not project the peak over the panel triangles")
