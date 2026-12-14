"""Bound the peak deviation of a polynomial B-spline over source triangles.

The source position and its matching UV are both affine in barycentric
coordinates. The error vector therefore has the same second derivatives
as the spline. Bound their norms by their B-spline control hulls. This
works across knots provided first derivatives are continuous. Checked on
a quadratic with an interior peak and the Carrera's folded paint panels.
"""
import numpy as np


def _check_precision(precision, limit):
    if limit is None or precision is None or not np.isfinite(precision) or not 0 < precision < limit:
        raise ValueError("triangle_precision must be positive and smaller than max_deviation")


def _indices(triangles, size):
    f = np.asarray(triangles)
    if (f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in "iu"
            or f.min() < 0 or f.max() >= size):
        raise ValueError("expected triangles indexing the supplied samples")
    return f


def _spans(basis, finer=False):
    """Extract Bezier spans, then halve to localize off-trim curvature."""
    from .classa import _bezier_spans, _halves
    from .surfacing import _BASIS_CACHE, _BASIS_CACHE_MAX_ENTRY

    # The callers pass identity bases. The mapping is independent of
    # the control points and reused across the panel's constrained solves.
    p = basis.k
    key = ("panel_spans", p, basis.t.tobytes(), finer)
    if key in _BASIS_CACHE:
        return _BASIS_CACHE[key]
    t = np.unique(basis.t)
    if p == 2 and len(t) == 2 and len(basis.t) == 6:
        B = np.eye(3)
    elif 3 <= p <= 5:
        B = _bezier_spans(basis)
    else:
        B = None
    if B is None:
        raise ValueError("expected cubic to quintic panel spans with continuous endpoint jets")
    halve = _halves(p)
    for _ in range(2 if finer else 1):
        B = halve @ B.reshape(-1, p+1, B.shape[-1])
        t = np.sort(np.r_[t, (t[1:] + t[:-1])/2])
    spans = t, B.reshape(-1, B.shape[-1])
    if t.nbytes + B.nbytes <= _BASIS_CACHE_MAX_ENTRY:
        if len(_BASIS_CACHE) > 256:
            _BASIS_CACHE.clear()
        _BASIS_CACHE[key] = spans
    return spans


def _curvature(U, V, net, vertices, finer=False):
    """Bound directional second derivatives over each triangle's knot spans."""
    u, Bu = _spans(U, finer)
    v, Bv = _spans(V, finer)
    p, q = U.k, V.k
    controls = Bu @ net.transpose(2, 0, 1) @ Bv.T
    cells = controls.reshape(len(controls), len(u)-1, p+1, len(v)-1, q+1).transpose(0, 1, 3, 2, 4)

    def maximum(c):
        return np.linalg.norm(c, axis=0).max(axis=(-2, -1))

    du, dv = np.diff(u)[:, None], np.diff(v)[None, :]
    uu = p*(p-1)*maximum(np.diff(cells, 2, axis=-2))/du**2
    vv = q*(q-1)*maximum(np.diff(cells, 2, axis=-1))/dv**2
    uv = p*q*maximum(np.diff(np.diff(cells, axis=-1), axis=-2))/(du*dv)
    # 2 |du dv| <= du² + dv². Use all cells touched by the UV box.
    bounds = np.stack((uu+uv, vv+uv), axis=-1)
    i = u[1:-1].searchsorted(vertices[:, :, 0])
    j = v[1:-1].searchsorted(vertices[:, :, 1])
    x, y = i.min(axis=1), j.min(axis=1)
    nx, ny = i.max(axis=1)-x, j.max(axis=1)-y
    result = bounds[x, y]
    for a in range(nx.max()+1):
        for b in range(ny.max()+1):
            if a or b:
                k = (nx >= a) & (ny >= b)
                result[k] = np.maximum(result[k], bounds[x[k]+a, y[k]+b])
    return result


def _bound(U, V, net, uv, points, triangles, precision, *, limit=None):
    """Enclose the largest corresponding-point distance and return a witness."""
    from .surfacing import _BASIS_CACHE_MAX_ENTRY

    curvature = _curvature(U, V, net, uv[triangles])
    finer = None
    samples = 0

    def evaluate(x):
        nonlocal samples
        samples += len(x)
        positions = (U(x[:, 0]) @ net.transpose(2, 0, 1))
        delta = np.einsum('cij,ij->ic', positions, V(x[:, 1])) - x[:, 2:]
        return np.column_stack((x, delta))

    corners = evaluate(np.column_stack((uv, points)))
    offset = 2 + points.shape[1]
    cells = corners[triangles]
    ids = np.arange(len(cells))
    errors = np.linalg.norm(corners[:, offset:], axis=1)[triangles]
    i, j = np.unravel_index(errors.argmax(), errors.shape)
    best, witness, owner = errors[i, j], cells[i, j].copy(), i
    retired = best
    for _ in range(np.finfo(float).nmant):
        # Taylor-expand at the unknown maximizer. The linear terms cancel
        # on taking the barycentric average. The remaining error is bounded
        # by 1/2 sum_{i<j} lambda_i lambda_j Q(p_i-p_j), Q(d)=d' curvature d.
        # In the degree-two Bernstein basis the vertex coefficients are
        # attained and the three edge coefficients are bounded as follows.
        other = np.roll(cells, -1, axis=1)
        if points.shape[1] == 1:
            edge = np.abs(cells[:, :, offset] + other[:, :, offset])/2
        else:
            edge = np.linalg.norm(cells[:, :, offset:] + other[:, :, offset:], axis=2)/2
        delta2 = np.square(cells[:, :, :2] - other[:, :, :2])
        # Once a fit needs another constraint, only its witness matters.
        # If subdivision grew the active set, localize off-trim curvature
        # again to discard cells that cannot beat an attained distance.
        # Keep the original bisection order on all surviving cells.
        if finer is None and limit is not None and max(best, retired) > limit and len(ids) > len(triangles):
            finer = _curvature(U, V, net, uv[triangles], finer=True)
        if finer is not None:
            tight = edge + np.einsum("ijk,ik->ij", delta2, finer[ids])/4
        edge += np.einsum("ijk,ik->ij", delta2, curvature[ids])/4
        upper = np.maximum(np.maximum(edge[:, 0], edge[:, 1]), edge[:, 2])
        if not np.isfinite(upper).all() or not np.isfinite(best):
            raise ValueError("non-finite triangle bound")
        if finer is not None:
            # All three vertex coefficients are already bounded by best.
            upper[(tight < best).all(axis=1)] = best
        keep = upper > best + precision
        retired = max(retired, upper[~keep].max(initial=0.))
        if not keep.any():
            return best, max(best, retired), int(owner), witness, samples
        # Bisect the edge with the highest remaining coefficient.
        # A loose bound on a flat ridge can keep both children active.
        # Fail closed instead of allowing exponential temporary storage.
        ids = ids[keep]
        if len(ids) > max(len(triangles), _BASIS_CACHE_MAX_ENTRY // cells[0].nbytes):
            raise ValueError("triangle peak refinement exceeded the working set")
        k = edge[keep].argmax(axis=1)
        a, b, c = cells[keep][np.arange(len(ids))[:, None], (k[:, None] + np.arange(3)) % 3].transpose(1, 0, 2)
        mid = evaluate((a[:, :offset] + b[:, :offset])/2)
        d = np.linalg.norm(mid[:, offset:], axis=1)
        i = d.argmax()
        if d[i] > best:
            best, witness, owner = d[i], mid[i].copy(), ids[i]
        cells = np.concatenate((np.stack((a, mid, c), axis=1), np.stack((mid, b, c), axis=1)))
        ids = np.tile(ids, 2)
    raise ValueError("could not resolve triangle peak to the requested precision")


def triangle_peak(face, points, triangles, uv, precision):
    """Bound the error over complete projected triangles in source units.

    The caller supplies the planar correspondence used in trim_panel.
    Check trim topology separately. This evaluates the underlying polynomial
    support at the supplied UV coordinates, including points on the rim.
    """
    from . import classa

    ev = classa._face_eval(face)
    if (not isinstance(ev, classa._BSplineFace) or ev.rational or ev.wrap is not None
            or min(ev.p, ev.q) < 2):
        raise ValueError("expected a nonperiodic polynomial panel of degree at least two")
    xyz, uv = np.asarray(points, float), np.asarray(uv, float)
    if (uv.ndim != 2 or xyz.shape != (len(uv), 3) or uv.shape != (len(xyz), 2) or not np.isfinite(xyz).all()
            or not np.isfinite(uv).all() or not np.isfinite(precision) or precision <= 0):
        raise ValueError("expected finite XYZ and UV samples and positive precision")
    faces = _indices(triangles, len(uv))
    if (uv.min(0) < [ev.umin, ev.vmin]).any() or (uv.max(0) > [ev.umax, ev.vmax]).any():
        raise ValueError("sample outside spline parameter domain")
    lo, hi, index, sample, n = _bound(ev._Bu, ev._Bv, ev.A, uv, xyz - ev.origin, faces, precision)
    return dict(lower=float(lo), upper=float(hi), triangle=index, samples=n,
                uv=sample[:2].tolist(), point=(sample[2:5] + ev.origin).tolist())


class _MeshPeak:
    """Add constraints at the largest misses without reweighting the RMS data."""

    def __init__(self, uv, z, triangles, shape, limit, precision):
        from scipy.interpolate import BSpline
        from .surfacing import _flat_knots

        self.U, self.V = [BSpline(_flat_knots(n, 5, False), np.eye(n), 5) for n in shape]
        self.shape, self.triangles = shape, triangles
        self.uv, self.z = uv, z
        self.rows, self.values = [], []
        # Half the requested interval covers the subdivision uncertainty.
        # Keep the other half for the independent STEP readback check.
        self.target = limit - precision
        self.gap = precision/2

    def add_violation(self, h):
        net = h.reshape(*self.shape, 1)
        limit = self.target + self.gap
        _, hi, _, sample, _ = _bound(self.U, self.V, net, self.uv, self.z[:, None], self.triangles, self.gap,
                                     limit=limit)
        if hi <= limit:
            return False
        u, v, value = sample[:3]
        self.rows.append(np.outer(self.U(u), self.V(v)).ravel())
        self.values.append(value)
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
        from .surfacing import _project_heights

        # Each new witness is a linear inequality in pole heights. Always
        # project from the original unconstrained solution, allowing the
        # active set to drop adjacent witnesses when one becomes redundant.
        n = len(self.z)

        def sample(i):
            return row(i) if i < n else self.rows[i - n]

        def heights(h):
            return np.concatenate((evaluate(h), extra @ h))

        for _ in range(h0.size):
            extra = np.asarray(self.rows).reshape(-1, h0.size)
            values = np.concatenate((self.z, self.values))
            h, _ = _project_heights(h0, values, self.target, heights, sample, modes)
            if not self.add_violation(h):
                return h, np.sqrt(np.mean((evaluate(h) - self.z)**2))
        raise ValueError("could not project the peak over the panel triangles")
