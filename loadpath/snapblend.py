"""Blend a snapped primitive back into an existing spline without moving its rim.

Both supports use the same UV chart. Preserve the three boundary rows
needed for C2, or four for C3 to match curvature rates. Checked on a
false crown, rational arcs, a translated plane with repeated knots,
a rational frustum, a saddle, the generated remote and Carrera interiors.
The wider C3 correction and its second search after a shortened step
were checked on high-degree blends and reopened Carrera STEP faces,
including a door where the limiting curvature peak moved during the search.
Peak grids and sparse mode projections were compared with fresh grids
and dense projections on rational and polynomial charts. Batched peak
gradients were checked against separate complex steps and central differences.
The triangular rank check was compared with SVD on these solves and
on nearly dependent modes.
Distances are in source units. Check the STEP joins after sewing.
"""
from functools import lru_cache

import numpy as np

from . import surfacing as S


def plane_target(source, centre, normal):
    """Orthogonal projection in the original spline's parameterisation."""
    n = np.asarray(normal, float)
    c = np.asarray(centre, float)
    if n.shape != (3,) or c.shape != (3,) or not np.isfinite([n, c]).all() or not np.linalg.norm(n):
        raise ValueError("expected a point on the plane and a nonzero plane normal")
    n = n / np.linalg.norm(n)
    return source.with_poles(source.poles - ((source.poles - c) @ n)[..., None] * n)


def _aligned(source, target, u, v, continuity=2):
    """Give the two aligned charts a common basis with the requested continuity at the cuts."""
    if continuity not in (2, 3):
        raise ValueError("expected continuity 2 or 3")
    # A transition span needs independent jets at both ends, including
    # between a core cut and the unchanged outer edge on a single span.
    order = int(continuity)
    degree = 2 * order + 1
    charts = []
    for surface in (source, target):
        if surface.uperiodic or surface.vperiodic:
            raise ValueError("expected open clamped charts")
        g = surface.geom.Copy()
        g.IncreaseDegree(max(degree, source.udeg, target.udeg), max(degree, source.vdeg, target.vdeg))
        charts.append(S.Surface.from_geom(g))

    insertions = [dict(), dict()]
    for axis, (a, b) in zip(("u", "v"), (u, v)):
        if not 0 < a < b < 1:
            raise ValueError("expected two increasing interior cuts per direction")
        common = {}
        counts = []
        for chart in charts:
            knots, p, _ = chart._axis(axis)
            count = dict(zip(*np.unique(knots[p+1:-p-1], return_counts=True)))
            for t, m in count.items():
                common[t] = max(m, common.get(t, 0))
            counts.append(count)
        multiplicity = p - order
        for t in (a, b):
            if common.get(t, 0) > multiplicity:
                raise ValueError(f"a cut crosses a knot with less than C{order} continuity")
            common[t] = multiplicity
        for i, count in enumerate(counts):
            insertions[i][axis] = [t for t in sorted(common) for _ in range(common[t]-count.get(t, 0))]
    pair = [s.insert_knots(**k) for s, k in zip(charts, insertions)]
    if not all(np.array_equal(pair[0]._axis(a)[0], pair[1]._axis(a)[0]) for a in ("u", "v")):
        raise ValueError("incompatible knot spacing")
    return pair


def _weights(s):
    return np.ones(s.poles.shape[:2]) if s.weights is None else s.weights


def _bound(a, b):
    """Control hull of the difference at corresponding UV, including rational poles.

    For different weights, symmetrise the double sum in the numerator
    (A Wb - B Wa) over pairs of overlapping basis functions. Divide each
    coefficient by the corresponding positive product-weight coefficient.
    The actual displacement is a convex combination of these vectors.
    """
    p, q = a.poles, b.poles
    x, y = _weights(a), _weights(b)
    bound = np.linalg.norm(q-p, axis=2).max()
    if np.array_equal(x, y):
        return float(bound)
    m, n = x.shape
    for i in range(a.udeg+1):
        for j in range(-a.vdeg if i else 1, a.vdeg+1):
            k = np.s_[:m-i, max(-j, 0):n-max(j, 0)]
            l = np.s_[i:, max(j, 0):n-max(-j, 0)]
            w = (x[k] * y[l])[..., None]
            v = (x[l] * y[k])[..., None]
            d = ((q[l]-p[k])*w + (q[k]-p[l])*v) / (w+v)
            bound = max(bound, np.linalg.norm(d, axis=2).max())
    return float(bound)


def _segment(surface, a, b, c, d):
    g = surface.geom.Copy()
    g.Segment(a, b, c, d)
    return S.Surface.from_geom(g)


def place_target(source, target, *, u, v, continuity=2):
    """Rigidly align the primitive to minimise third derivatives of the edit.

    Optional before reblend. Useful when the primitive has some latitude
    within the tolerance. Preserve analytic radii and angles. Compare
    derivatives at common parameters with approximate physical scales
    from the two mean chord lengths. This minimises a quadratic smoothness
    surrogate, so recheck the distance and the actual reflections. Use
    the same continuity as the subsequent reblend.
    """
    old, new = _aligned(source, target, u, v, continuity)
    whole, moving = _splice(old, new, u, v, continuity)
    # Each derivative of the splice is linear in the moving poles. Their
    # common rigid motion therefore maps a row to A R + w t + fixed.
    # Eliminate t orthogonally before solving the rotation by Procrustes.
    # Centre each chart in its own frame. A constant offset has zero
    # derivative, even when the splice and source have different weights.
    centre = new.poles.mean(axis=(0, 1))
    origin = old.poles.mean(axis=(0, 1))
    source_net = old.poles - origin
    f = moving[..., None]
    fields = np.concatenate((f, f * (new.poles - centre), (1-f) * source_net), axis=2)
    x, wx = whole.quadrature("u")
    y, wy = whole.quadrature("v")
    lengths = [np.linalg.norm(p[-1] - p[0], axis=1).mean()
               for p in (old.poles, old.poles.swapaxes(0, 1))]
    if min(lengths) <= 0:
        raise ValueError("primitive placement needs two nonzero chord lengths")
    # Both charts are clamped on the same knots. Build the basis once,
    # then use each chart's denominator for all four third partials.
    U = dict(enumerate(S._coxdeboor(whole.uknots, whole.udeg, x, 3, through=True)))
    V = dict(enumerate(S._coxdeboor(whole.vknots, whole.vdeg, y, 3, through=True)))
    splice = whole._partials(U, V, values=fields, order=3)
    base = old._partials(U, V, values=source_net, order=3)
    rows = []
    for du, multiplicity in enumerate((1, 3, 3, 1)):
        dv = 3-du
        block = splice[du, dv]
        block[..., 4:] = base.pop((du, dv)) - block[..., 4:]
        weight = np.sqrt(multiplicity*np.outer(wx, wy)) / (lengths[0]**du * lengths[1]**dv)
        block *= weight[..., None]
        rows.append(block.reshape(-1, 7))
    system = np.vstack(rows)
    w, a, b = system[:, 0], system[:, 1:4], system[:, 4:]
    if not w @ w:
        raise ValueError("no movable interior basis")
    wa, wb = (w @ a)/(w @ w), (w @ b)/(w @ w)
    left, _, right = np.linalg.svd((a - w[:, None]*wa).T @ (b - w[:, None]*wb))
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
    return target.with_poles((target.poles - centre - wa) @ (left @ right) + wb + origin)


def _window(knots, p, lo, hi):
    """C3 transition from the original rim to the exact core in the aligned basis."""
    from math import comb
    from scipy.interpolate import insert

    # The septic with zero derivatives 1..3 at both ends minimizes
    # integrated squared fourth derivative. Its Bernstein coefficients
    # are four zeros and four ones. Elevate before inserting extra knots.
    ramp = [sum(comb(7, j)*comb(p-7, i-j) for j in range(4, min(i, 7)+1)) / comb(p, i)
            for i in range(p-3)]
    c = np.r_[ramp, np.ones(p+1), ramp[::-1]]
    n = len(knots)-p-1
    if len(c) == n:
        return c
    base = np.repeat([0., lo, hi, 1.], [p+1, p-3, p-3, p+1])
    for knot, count in zip(*np.unique(knots[p+1:-p-1], return_counts=True)):
        if knot != lo and knot != hi:
            base, c, _ = insert(knot, (base, c, p), count)
    return c[:n]  # FITPACK pads to the knot vector length.


def _splice(a, b, u, v, continuity):
    if continuity == 3:
        # A binary switch concentrates the entire edit next to the core
        # on high-degree spans. Use the spare rows on both sides instead.
        f = np.outer(_window(a.uknots, a.udeg, *u), _window(a.vknots, a.vdeg, *v))
        weights = a.weights
        if not np.array_equal(a.weights, b.weights):
            x, y = _weights(a), _weights(b)
            # Homogeneous weights are defined only up to a common factor.
            y = y * (x.mean() / y.mean())
            weights = (1-f)*x + f*y
            f = f*y / weights  # Cartesian target share, also used by place_target
        net = (1-f[..., None])*a.poles + f[..., None]*b.poles
        return S.Surface(net, a.udeg, a.vdeg, uknots=a.uknots, vknots=a.vknots, weights=weights), f

    active = []
    for axis, (lo, hi) in zip(("u", "v"), (u, v)):
        k, p, _ = a._axis(axis)
        active.append((k[:-p-1] < hi) & (k[p+1:] > lo))
    # Copy every basis function active inside the central rectangle.
    # The multiplicities and degree in _aligned leave the outer jets fixed.
    change = active[0][:, None] & active[1][None, :]
    net = np.where(change[..., None], b.poles, a.poles)
    weights = None
    if a.weights is not None or b.weights is not None:
        weights = np.where(change, _weights(b), _weights(a))
    whole = S.Surface(net, a.udeg, a.vdeg, uknots=a.uknots, vknots=a.vknots, weights=weights)
    return whole, change


def _band_basis(knots, degree, cuts, jets, freedom=1):
    """Lift the transition modes to one aligned axis."""
    # Two ends each consume 'jets' coefficients, including position.
    # With one coefficient left, the numerator correction on a band
    # is proportional to (t*(1-t))**jets. A second coefficient lets
    # it also vary by a linear factor, freeing the midpoint slope.
    p = 2*jets + freedom - 1
    mult = p+1-jets
    t = np.repeat([0., *cuts, 1.], [p+1, mult, mult, p+1])
    # Drop the outer rim jets. The first and last 'freedom' functions
    # are supported entirely outside the core. Elevate all columns at
    # once as independent control lines of a polynomial surface.
    columns = np.eye(len(t)-p-1)[:, jets:-jets]
    g = S.Surface(np.repeat(columns[..., None], 3, axis=2), p, 1, uknots=t).geom
    g.IncreaseDegree(degree, 1)
    extra = [k for k in knots[degree+1:-degree-1] if k not in cuts]
    lifted = S.Surface.from_geom(g).insert_knots(u=extra)
    if not np.array_equal(lifted.uknots, knots):
        raise ValueError("incompatible transition basis")
    return lifted.poles[..., 0]


def _chebyshev_quadrature(surface, axis, cuts):
    """Uniform in angle on each band, retaining its original parameter length."""
    _, degree, _ = surface._axis(axis)
    order = (degree + 1) * (2 if surface.weights is not None else 1)
    breaks = surface.breaks(axis)
    nodes, weights = [], []
    for lo, hi in zip((0., *cuts), (*cuts, 1.)):
        inner = breaks[(lo < breaks) & (breaks < hi)]
        if not len(inner):
            # Gauss-Chebyshev integrates polynomial products through degree 2p.
            t = (np.arange(order) + .5) * (np.pi / order)
            w = np.full(order, np.pi / order)
        else:
            # Additional knots split the integral, not the weight. In angle
            # the degree-2p products are trigonometric, so use a denser
            # Legendre rule on each smooth piece.
            angles = 2. * np.arctan2(np.sqrt(inner - lo), np.sqrt(hi - inner))
            t, w = S._quadrature(np.r_[0., angles, np.pi], 2 * order)
        nodes.append(lo + (hi - lo) * np.sin(t / 2.)**2)
        weights.append(w * ((hi - lo) / np.pi))
    return np.concatenate(nodes), np.concatenate(weights)


def _band_intervals(surface, axis, cuts, modes, chebyshev=False):
    """Quadrature, basis derivatives and supported modes on each side of the cuts."""
    knots, p, _ = surface._axis(axis)
    x, w = _chebyshev_quadrature(surface, axis, cuts) if chebyshev else surface.quadrature(axis)
    # Stream long axes so the collocation matrices on a finely knotted
    # chart need not contain every sample against every pole at once.
    step = max(1, S._BASIS_CACHE_MAX_ENTRY // (x.itemsize * len(modes)))
    for start in range(0, len(x), step):
        t = x[start:start+step]
        basis = S._coxdeboor(knots, p, t, 3, through=True)
        bounds = (0, *np.searchsorted(t, cuts), len(t))
        for lo, hi, a, b in zip((0., *cuts), (*cuts, 1.), bounds, bounds[1:]):
            if a < b:
                active = (knots[:-p-1] < hi) & (knots[p+1:] > lo)
                yield w[start+a:start+b], {d: B[a:b] for d, B in enumerate(basis)}, np.any(modes[active], axis=0)


def _band_system(old, whole, u, v, fields, source_net, lengths, curvature=False):
    """Reduce each rectangle locally, keeping a single global solve across cuts."""
    from scipy.linalg import qr

    factors = list(S._energy_terms("jerk", *lengths))

    def weighted_rows(U, V, local, weights, R):
        # The two charts share knots, but each has its own denominator.
        edit = whole._partials(U, V, values=local, order=3, include_lower=curvature)
        if curvature:
            # Freeze the frame and lower derivatives. The principal
            # term in the curvature-rate change is the normal part
            # of the third derivative of the correction.
            rates = _normal_rates(edit)
        else:
            base = old._partials(U, V, values=source_net, order=3)
        # Write straight into the column-major QR workspace. Each column
        # stacks the previous reduction and four weighted derivative grids.
        n = local.shape[2]
        rows = np.empty((len(R) + len(factors)*weights.size, n), order="F")
        rows[:len(R)] = R
        grids = rows[len(R):].reshape(len(factors), *weights.shape, n)
        for (du, dv, c), grid in zip(factors, grids):
            block = edit[du, dv]
            if curvature:
                block[..., -3:] = rates[du, dv]
            else:
                block[..., -3:] -= base[du, dv]
            np.multiply(block, np.sqrt(c*weights)[..., None], out=grid)
        return rows

    blocks = []
    for wx, U, active_u in u:
        for wy, V, active_v in v:
            active = active_u & active_v
            if not active.any():
                continue  # The fixed core adds only a constant to the objective.
            keep = np.r_[active, True, True, True]
            local = fields[..., keep]
            n = local.shape[2]
            step = max(1, S._BASIS_CACHE_MAX_ENTRY // (wy.nbytes * n))
            R = np.empty((0, n))
            for start in range(0, len(wx), step):
                k = slice(start, start+step)
                Bu = {d: B[k] for d, B in U.items()}
                rows = weighted_rows(Bu, V, local, np.outer(wx[k], wy), R)
                if not np.isfinite(rows).all():
                    if curvature:
                        return None  # Retain the prior fit on a singular frame.
                    raise ValueError("non-finite derivative in transition")
                # Raw QR returns compact R without constructing Q. We have
                # already checked every entry before handing it to LAPACK.
                R = qr(rows, mode="raw", overwrite_a=True, check_finite=False)[1]
                del rows
            # QR preserves the norm for any coefficients. Restore the zero
            # columns so modes shared by adjacent rectangles stay coupled.
            full = np.zeros((len(R), fields.shape[2]))
            full[:, keep] = R
            blocks.append(full)
    return np.vstack(blocks)


def _fair_band(old, whole, u, v, continuity, fair):
    """Fair the free band, retaining the peak fit if refinement needs more movement."""
    jets = int(continuity) + 1
    freedom = 2 if fair in ("hermite", "peak", "refined") else 1
    degree = 2*jets + freedom - 1
    if min(whole.udeg, whole.vdeg) < degree:
        # Elevate after splicing so the starting edit and exact core stay
        # the same. Keep both bases aligned for the movement hull.
        def raise_degree(s):
            g = s.geom.Copy()
            g.IncreaseDegree(max(s.udeg, degree), max(s.vdeg, degree))
            return S.Surface.from_geom(g)
        old, whole = raise_degree(old), raise_degree(whole)

    result = _band_fit(old, whole, u, v, jets, freedom)
    fallback = None
    if fair in ("peak", "refined"):
        # Use up to a full midpoint jet without raising the degree again.
        # Higher degrees magnify STEP rounding errors on short knot spans.
        available = min(whole.udeg, whole.vdeg) + 1 - 2*jets
        weighted = _band_fit(old, whole, u, v, jets, min(jets, available), chebyshev=True)
        hermite = result
        result = _peak_blend(hermite, weighted, u, v)
        if fair == "refined" and available > jets:
            # Give the richer fit its own search from Hermite. The best
            # fraction can shift when the limiting peak changes sides.
            # Six free coefficients can carry a position, slope and
            # second derivative at two interior sites. Using every spare
            # row on higher degrees can produce large cancelling poles.
            count = min(available, 2*int(continuity))
            fine = _band_fit(old, whole, u, v, jets, count, chebyshev=True)
            trial = _peak_blend(hermite, fine, u, v)
            if trial is not hermite:
                refined = _peak_blend(result, trial, u, v)
                if refined is not result:
                    fallback, result = result, refined
    return old, result, fallback


def _band_problem(old, whole, u, v, jets, freedom, chebyshev=False, curvature=False):
    A = _band_basis(whole.uknots, whole.udeg, u, jets, freedom)
    B = _band_basis(whole.vknots, whole.vdeg, v, jets, freedom)
    # At least one factor must vanish throughout the core. Apply the
    # correction to the numerator, keeping the splice denominator fixed.
    free = np.ones((A.shape[1], B.shape[1]), dtype=bool)
    free[freedom:-freedom, freedom:-freedom] = False
    i, j = np.nonzero(free)
    modes = A[:, None, i] * B[None, :, j]
    if whole.weights is not None:
        modes *= whole.weights.mean() / whole.weights[..., None]

    lengths = [np.linalg.norm(p[-1] - p[0], axis=1).mean()
               for p in (old.poles, old.poles.swapaxes(0, 1))]
    if min(lengths) <= 0:
        raise ValueError("transition fairing needs two nonzero chord lengths")
    origin = old.poles.mean(axis=(0, 1))
    source_net = old.poles - origin
    fields = np.concatenate((modes, whole.poles - origin), axis=2)
    us = _band_intervals(whole, "u", u, A[:, i], chebyshev)
    vs = list(_band_intervals(whole, "v", v, B[:, j], chebyshev))
    return modes, _band_system(old, whole, us, vs, fields, source_net, lengths, curvature)


def _band_fit(old, whole, u, v, jets, freedom, chebyshev=False):
    modes, R = _band_problem(old, whole, u, v, jets, freedom, chebyshev)
    delta = np.linalg.lstsq(R[:, :-3], -R[:, -3:], rcond=None)[0]
    return whole.with_poles(whole.poles + modes @ delta)


@lru_cache(maxsize=6)  # Two axes on the cut, span and refined span grids.
def _peak_tables(knots, degree, samples):
    """Only the basis is shared. Each trial still evaluates its own poles and weights."""
    tables = S._coxdeboor(np.frombuffer(knots), degree, np.frombuffer(samples), 3, through=True)
    for table in tables:
        table.setflags(write=False)
    return tuple(tables)


def _peak_basis(surface, axis, knots, *, refinement=1):
    T, degree, _ = surface._axis(axis)
    # Resolve squared derivatives, doubling for rational spans as in
    # Surface.quadrature. Include every cut in both nested grids.
    count = refinement * 2 * degree * (2 if surface.weights is not None else 1)
    t = np.linspace(knots[:-1], knots[1:], count, endpoint=False)
    x = np.r_[t.T.ravel(), knots[-1]]
    # Include knot multiplicities and the actual sample coordinates, even
    # when two grids have the same size. Keep large scans streaming.
    errors = np.geterr()
    if (T.dtype == x.dtype == np.float64 and errors["under"] == "ignore"
            and set(errors.values()) <= {"warn", "ignore"}
            and 4 * x.nbytes * (len(T) - degree - 1) <= S._BASIS_CACHE_MAX_ENTRY):
        return dict(enumerate(_peak_tables(T.tobytes(), degree, x.tobytes())))
    return dict(enumerate(S._coxdeboor(T, degree, x, 3, through=True)))


def _rates(jets):
    from .fairfit import _Exact
    # Batch the tensor evaluation but keep each reduction the original
    # size. A one-site dot product can round differently from a matvec.
    tensor, _ = _Exact.tensor(jets.reshape(-1, *jets.shape[-2:]))
    tensor = tensor.reshape(*jets.shape[:-2], 4)
    return np.sqrt((tensor*tensor) @ [1., 3., 3., 1.])


def _normal_rates(data):
    """Lift the physical curvature derivative back to normal vectors in the UV chart."""
    from .fairfit import _DERIVS, _Exact
    jets = np.stack([data[k][..., -3:].reshape(-1, 3) for k in _DERIVS], axis=1)
    tensor, _, (n, e, f, _) = _Exact.tensor(jets, frame=True)
    # Su = a e, Sv = b e + c f. Contract the symmetric cubic in each slot.
    a = _Exact._dot(e, jets[:, 0])
    b, c = _Exact._dot(e, jets[:, 1]), _Exact._dot(f, jets[:, 1])
    x, y, z, w = tensor.T
    xy, yz, zw = b*x + c*y, b*y + c*z, b*z + c*w
    l, m = b*xy + c*yz, b*yz + c*zw
    rates = (a*a*a*x, a*a*xy, a*l, b*l + c*m)
    shape = (*data[0, 0].shape[:2], 3)
    return {k: (r[:, None]*n).reshape(shape) for k, r in zip(_DERIVS[-4:], rates)}


def _rate_partials(jets):
    """Differentiate each limiting rate with respect to its nine vectors."""
    # Perturb one component per copy. Split large batches between
    # components so each reduction still sees every limiting site.
    n = jets.shape[1]*3
    grad = np.empty((n, len(jets)), dtype=jets.dtype)
    size = max(1, jets.size)*np.dtype(complex).itemsize
    step = max(1, S._BASIS_CACHE_MAX_ENTRY // size)
    for start in range(0, n, step):
        block = grad[start:start+step]
        D = np.empty((len(block), *jets.shape), complex)
        D[:] = jets
        i = np.arange(len(block))
        D.reshape(len(block), len(jets), n)[i, :, start+i] += 1.e-30j
        block[:] = _rates(D).imag / 1.e-30
    return grad.T.reshape(jets.shape).copy()


def _peak_gradients(surface, modes, jets, U, V):
    """Complex-step derivative of each limiting rate in every free band mode."""
    from scipy.sparse import csr_matrix
    from .fairfit import _DERIVS
    grad = _rate_partials(jets)
    rows = surface._partials(U, V, grid=False, rows=True, order=3, include_lower=True)
    # Each band mode touches few poles. Scan the contiguous pole grids
    # once, retaining every nonzero coefficient in the nine projections.
    net = modes.reshape(-1, modes.shape[2])
    col, row = np.divmod(np.flatnonzero(net.T != 0), len(net))
    active = csr_matrix((net[row, col], (row, col)), shape=net.shape)
    if np.isfinite(active.data).all() and all(np.isfinite(rows[k].data).all() for k in _DERIVS):
        return np.stack([(rows[k] @ active).toarray() for k in _DERIVS], axis=2) @ grad
    # Keep zero times a nonfinite coefficient visible to the solver.
    net = np.ascontiguousarray(net)
    return np.stack([rows[k] @ net for k in _DERIVS], axis=2) @ grad


def _minimax_step(R, centre, rates, gradients):
    """Minimise the largest linearised rate on a ball in QR coordinates.

    A correction d costs ||R d - centre||² plus a constant in the local
    least-squares model. Use the cost of no change as the radius limit.
    The dual maximises the minimum of a convex combination of the rate
    planes. Its dimension is the number of selected peaks.
    """
    from scipy.linalg import solve_triangular
    from scipy.optimize import minimize

    radius = np.linalg.norm(centre)
    g = solve_triangular(R, gradients.transpose(1, 0, 2).reshape(len(R), -1), trans="T")
    g = g.reshape(len(R), len(rates), 3).transpose(1, 0, 2)
    intercept = (rates + np.einsum("ijk,jk->i", g, centre)) / rates.max()
    H = (g * (radius / rates.max())).reshape(len(rates), -1)
    if not np.isfinite(H).all() or not np.isfinite(intercept).all():
        return None
    gram = H @ H.T

    def objective(w):
        t = gram @ w
        norm = np.sqrt(max(w @ t, 0.))
        return norm - w @ intercept, t / max(norm, np.finfo(float).eps) - intercept

    simplex = dict(type="eq", fun=lambda w: w.sum()-1, jac=lambda w: np.ones_like(w))
    fit = minimize(objective, np.full(len(rates), 1./len(rates)), jac=True, method="SLSQP",
                   bounds=[(0., None)]*len(rates), constraints=simplex, options={"ftol": 1.e-10})
    direction = (fit.x @ H).reshape(centre.shape)
    size = np.linalg.norm(direction)
    if not fit.success or not np.isfinite(size) or size <= np.finfo(float).eps:
        return None
    return solve_triangular(R, centre - radius*direction/size)


def _peak_jets(surface, U, V, poles):
    from .fairfit import _DERIVS
    # Write the nine derivatives directly in tensor() order. Each
    # coordinate stays contiguous across the grid. The quotient rule
    # needs a weight plane per derivative until the last subtraction.
    channels = poles.shape[-1]
    count = channels + int(surface.weights is not None)
    planes = np.empty((len(_DERIVS), count, len(U[0]), len(V[0])),
                      dtype=np.result_type(poles, float))
    surface._partials(U, V, values=poles, order=3, include_lower=True,
                      planes_out=dict(zip(_DERIVS, planes)))
    return planes[:, :channels].reshape(len(_DERIVS), channels, -1).transpose(2, 0, 1)


def _transition_regions(x, y):
    """Eight closed patches and eight joins outside the fixed core."""
    rows, cols = [[slice(a, b+1) for a, b in zip(t, t[1:])] for t in (x, y)]
    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            if i != 1 or j != 1:
                yield row, col
    for i in (1, 2):
        for j in (0, 2):
            yield slice(x[i], x[i]+1), cols[j]
            yield rows[j], slice(y[i], y[i]+1)


def _region_peaks(surface, u, v, origin):
    """Check each editable region on nested grids resolving every knot span."""
    from .fairfit import _DERIVS

    def axis(name, cuts):
        knots = surface.breaks(name)
        B = _peak_basis(surface, name, knots, refinement=2)
        per_span = (len(B[0])-1) // (len(knots)-1)
        return B, per_span * np.searchsorted(knots, (0., *cuts, 1.))

    U, x = axis("u", u)
    V, y = axis("v", v)
    poles = surface.poles - origin
    peaks = []
    for row, col in _transition_regions(x, y):
        B = {d: a[col] for d, a in V.items()}
        # Stream the grid, including when a short band has many knots.
        width = len(B[0])
        step = max(1, S._BASIS_CACHE_MAX_ENTRY // (width*len(_DERIVS)*3*poles.itemsize))
        peak = coarse = 0.
        for start in range(row.start, row.stop, step):
            A = {d: a[start:min(start+step, row.stop)] for d, a in U.items()}
            q = _rates(_peak_jets(surface, A, B, poles)).reshape(-1, width)
            if not np.isfinite(q).all():
                return None
            peak = max(peak, q.max())
            coarse = max(coarse, q[(start-row.start)%2::2, ::2].max(initial=0.))
        peaks.append((coarse, peak))
    return np.array(peaks)


def _full_band_rank(R):
    """Certify a well-conditioned upper triangular QR factor, else use SVD."""
    from scipy.linalg.blas import dtrmm
    from scipy.linalg.lapack import dtrtri

    n = R.shape[1]
    if R.shape == (n, n) and R.dtype == np.float64:
        # For any X, sigma_min(R) * ||X||_F >= 1 - ||I - R X||_F.
        # With m = sqrt(n*eps), require ||R||_F ||X||_F < 1/m and
        # residual < m. Then sigma_min / sigma_max > m*(1-m),
        # well above NumPy's m**2 cutoff even allowing O(m)
        # roundoff in the product. X is never used in the solve.
        margin = np.sqrt(n * np.finfo(float).eps)
        with np.errstate(all="ignore"):
            X, info = dtrtri(R)
            if not info and 0. < margin * np.linalg.norm(R) * np.linalg.norm(X) < 1.:
                residual = dtrmm(1., R, X, overwrite_b=True)
                residual.flat[::n+1] -= 1.
                if np.linalg.norm(residual) < margin:
                    return True
    return np.linalg.matrix_rank(R) == n


def _balanced_model(surface, u, v, polish_limit):
    """Factor the band energy once, including the optional pole penalty."""
    freedom = 8 if polish_limit is not None else 6
    modes, system = _band_problem(surface, surface, u, v, 4, freedom, curvature=True)
    if system is None:
        return None
    # Factor the three right-hand sides with the modes, without forming Q.
    n = modes.shape[2]
    if polish_limit is not None:
        # Extra modes can nearly cancel on the skin while pushing poles
        # far apart. Charge an RMS displacement of one tolerance across
        # movable poles the energy of the initial residual. Use the
        # Cartesian mode map so weights and degree elevation count.
        net = modes.reshape(-1, n)
        active = net[np.any(net != 0., axis=1)]
        weight = np.linalg.norm(system[:, -3:]) / np.sqrt(len(active)) / polish_limit
        penalty = np.zeros((len(active), n+3))
        np.multiply(active, weight, out=penalty[:, :n])
        system = np.vstack((system, penalty))
        del active, penalty
    reduced = np.linalg.qr(system, mode="r")[:n]
    del system  # Release the tall system before allocating the full grid.
    R, centre = reduced[:, :n], -reduced[:, n:]
    if not np.isfinite(reduced).all() or not _full_band_rank(R):
        return None
    return modes, R, centre


def _grid_peaks(q):
    """Local maxima on the two cuts in each direction and over the grid."""
    from scipy.ndimage import maximum_filter

    nu, nv = ((n-1)//3 for n in q.shape)
    seam = np.zeros(q.shape, bool)
    seam[nu:-1:nu] = (q == maximum_filter(q, size=(1, 3)))[nu:-1:nu]
    seam[:, nv:-1:nv] |= (q == maximum_filter(q, size=(3, 1)))[:, nv:-1:nv]
    return seam, q == maximum_filter(q, size=3)


def _balanced_proposal(surface, u, v, model, regional, missed=None):
    """Linearise the peaks at the current fit in the original band basis."""
    from scipy.linalg import solve_triangular

    modes, R, centre = model
    U, V = _peak_basis(surface, "u", (0., *u, 1.)), _peak_basis(surface, "v", (0., *v, 1.))
    shape = (len(U[0]), len(V[0]))
    nu, nv = ((n-1)//3 for n in shape)

    # Include potential new maxima from the unconstrained least-squares fit.
    poles = surface.poles - surface.poles.mean(axis=(0, 1))
    jets = _peak_jets(surface, U, V, poles)
    q = _rates(jets).reshape(shape)
    unconstrained = poles + modes @ solve_triangular(R, centre)
    other = _rates(_peak_jets(surface, U, V, unconstrained)).reshape(shape)
    if not np.isfinite(q).all() or not np.isfinite(other).all():
        return None
    seam, local = _grid_peaks(q)
    extra, shifted = _grid_peaks(other)
    join_peak = q[seam].max()
    seam |= extra
    rms = np.sqrt(np.mean(q*q))
    selected = ((local | seam) & (q > rms)) | (shifted & (other > rms))
    if missed is not None:
        selected |= missed
    limits = None
    if regional:
        # Compare predicted peaks relative to each patch and each movable
        # join. At a shared site use the most restrictive of these scales.
        limits = np.where(seam, join_peak, q.max())
        for k in _transition_regions(np.arange(4)*nu, np.arange(4)*nv):
            peak = q[k].max()
            if peak > 0:
                limits[k] = np.minimum(limits[k], peak)
                selected[k] |= (q[k] == peak) | ((other[k] == other[k].max()) & (other[k] > rms))
    # Bound the dense dual on noisy surfaces. The full scan still checks
    # every site, including those outside the linearised problem.
    i, j = np.nonzero(selected & (q > 0.))
    if not len(i) or not join_peak > 0 or len(i) > modes.shape[2]:
        return None
    rows = [{d: a[k] for d, a in basis.items()} for basis, k in ((U, i), (V, j))]
    G = _peak_gradients(surface, modes, jets[i*shape[1]+j], *rows)
    # Seek the same fractional reduction at the joins and across the chart.
    scale = q.max()/limits[i, j] if regional else np.where(seam[i, j], q.max()/join_peak, 1.)
    delta = _minimax_step(R, centre, q[i, j]*scale, G*scale[:, None, None])
    if delta is None:
        return None
    cuts = np.zeros(shape, bool)
    cuts[nu:-1:nu] = cuts[:, nv:-1:nv] = True
    end = surface.with_poles(surface.poles + modes @ delta)
    guard = U, V, cuts.ravel(), jets[cuts.ravel()], join_peak
    return end, delta, limits, guard


class _NonFiniteRate(ValueError):
    """A singular trial during a chart search."""


def _balanced_band(surface, u, v, *, regional=False, within_limit=None, polish_limit=None):
    """Keep the first feasible correction if a second search fails."""
    model = _balanced_model(surface, u, v, polish_limit)
    if model is None:
        return surface
    proposal = _balanced_proposal(surface, u, v, model, regional)
    if not regional or polish_limit is None:
        model = None  # Only Polish can reuse the modes and QR factor.
    if proposal is None:
        return surface
    end, delta, limits, guard = proposal
    best = _peak_blend(surface, end, u, v)
    fit = _check_band(surface, best, u, v, guard, regional, within_limit)
    if model is None or fit is surface or fit is end:
        return fit

    # A full step can overshoot a regional limit. The basis, cuts and
    # sample indices stay fixed along the line, but the maxima can move.
    U, V = guard[:2]
    poles = end.poles - surface.poles.mean(axis=(0, 1))
    q = _rates(_peak_jets(surface, U, V, poles)).reshape(limits.shape)
    if not np.isfinite(q).all():
        return fit
    if fit is best:
        # The chart search itself stopped short. Only retry if a peak
        # limiting the accepted step would overshoot at the full step.
        # It need not be a local maximum at either endpoint.
        poles = fit.poles - fit.poles.mean(axis=(0, 1))
        current = _rates(_peak_jets(fit, U, V, poles)).reshape(limits.shape)
        if not np.isfinite(current).all():
            return fit
        missed = (current == current.max()) & (q > limits)
    else:
        # A seam, regional or movement guard shortened the chart optimum.
        edges, maxima = _grid_peaks(q)
        missed = (edges | maxima) & (q > limits)
    if not missed.any():
        return fit

    # All searches above are on the same line. Project the accepted
    # pole change onto it to recover the net fraction after backtracking.
    # Translate the model ||R d - centre|| to the accepted point so the
    # second step spends only the remaining energy, including the original
    # pole penalty. The movement check still measures from the same source.
    change = end.poles - surface.poles
    squared = np.sum(change*change)
    if not squared > 0.:
        return fit
    fraction = np.sum(change*(fit.poles - surface.poles)) / squared
    if not 0. < fraction < 1.:
        return fit
    modes, R, centre = model
    shifted = modes, R, centre - fraction*(R @ delta)
    retry = _balanced_proposal(fit, u, v, shifted, regional, missed)
    del model, modes, R, shifted
    if retry is None:
        return fit
    end, _, _, guard = retry
    try:
        best = _peak_blend(fit, end, u, v)
        return _check_band(fit, best, u, v, guard, regional, within_limit)
    except _NonFiniteRate:
        return fit


def _check_band(surface, trial, u, v, guard, regional, within_limit):
    """Check the actual nonlinear field, shortening the trial if needed."""
    from scipy.optimize import minimize_scalar

    if trial is surface:
        return surface
    U, V, cuts, start, join_peak = guard
    # A new limiting point can appear between the selected seam maxima.
    # Shorten the step on the actual seam field, then repeat the grid guard.
    change = _peak_jets(surface, U, V, trial.poles - surface.poles)[cuts]

    def worst(t):
        return _rates(start + t*change).max()

    fraction = 1.
    if not worst(fraction) < join_peak:
        best = minimize_scalar(worst, bounds=(0., 1.), method="bounded")
        if not best.success or not best.fun < join_peak:
            return surface
        fraction = best.x
        end = surface.with_poles(surface.poles + fraction*(trial.poles - surface.poles))
        trial = _peak_blend(surface, end, u, v)
        if trial is not end:
            return surface
    if regional:
        # The global maximum can drop while a quieter patch gets worse.
        # Backtrack until every region improves on both grids. Shorter
        # steps must pass the original chart and join guards too.
        # A common origin keeps fixed endpoints numerically identical.
        origin = surface.poles.mean(axis=(0, 1))
        initial = _region_peaks(surface, u, v, origin)
        if initial is None or initial.min() <= 0:
            return surface
        # Stop halving once the squared correction is at roundoff
        # relative to the centred net.
        resolution = np.sqrt(np.finfo(float).eps)*np.linalg.norm(surface.poles - origin)

        def improves(candidate):
            current = _region_peaks(candidate, u, v, origin)
            return current is not None and np.all(current < initial)

        while True:
            if within_limit is None or within_limit(trial):
                if improves(trial):
                    break
            else:
                # Halving can discard nearly half the admissible correction.
                # Test the midpoint between this step and its half, checking
                # movement before the expensive scans. A failed midpoint
                # leaves the original backtracking sequence intact.
                mid = surface.with_poles(surface.poles + .75*(trial.poles - surface.poles))
                if (np.linalg.norm(mid.poles - surface.poles) > resolution
                        and within_limit(mid) and worst(.75*fraction) < join_peak
                        and improves(mid) and _peak_blend(surface, mid, u, v) is mid
                        and _passes_span_peaks(surface, mid, u, v)):
                    return mid
            fraction *= .5
            end = surface.with_poles(surface.poles + .5*(trial.poles - surface.poles))
            if np.linalg.norm(end.poles - surface.poles) <= resolution or not worst(fraction) < join_peak:
                return surface
            trial = _peak_blend(surface, end, u, v)
            if trial is not end:
                return surface
    return trial if _passes_span_peaks(surface, trial, u, v) else surface


def _passes_span_peaks(surface, trial, u, v):
    # An extra knot may hide a narrow spike on a join even when the
    # largest rate on the whole chart improves. Resolve those spans too.
    for axis, cross, fixed in (("u", "v", v), ("v", "u", u)):
        knots = surface.breaks(axis)
        if len(knots) <= 4:
            continue
        along = _peak_basis(surface, axis, knots)
        T, p, _ = surface._axis(cross)
        across = dict(enumerate(S._coxdeboor(T, p, np.asarray(fixed), 3, through=True)))
        A, B = (along, across) if axis == "u" else (across, along)

        def span_peak(s):
            net = s.poles - s.poles.mean(axis=(0, 1))
            return _rates(_peak_jets(s, A, B, net)).max()

        if not span_peak(trial) <= span_peak(surface):
            return False
    return True


def _peak_blend(left, right, u, v):
    """Search between same-basis fits for a lower peak of the curvature rate."""
    from scipy.optimize import minimize_scalar

    # Sample the physical tensor independently of either edit objective.
    # The two fits share every weight, so their jets interpolate linearly.
    change = right.poles - left.poles
    values = np.dstack((left.poles - left.poles.mean(axis=(0, 1)), change))

    def rates(t, samples):
        return _rates(samples[..., :3] + t*samples[..., 3:])

    def scanner(U, V):
        # Both endpoints and all trials use the same derivative fields.
        # Reuse them for compact grids and stream larger grids in strips.
        step = max(1, S._BASIS_CACHE_MAX_ENTRY // (len(V[0])*values.shape[2]*values.itemsize))

        def strips():
            for start in range(0, len(U[0]), step):
                rows = {d: B[start:start+step] for d, B in U.items()}
                yield start, _peak_jets(left, rows, V, values)

        cached = list(strips()) if len(U[0]) <= step else None

        def worst(t):
            peak, coarse, site = -np.inf, 0., None
            for start, jets in cached or strips():
                q = rates(t, jets)
                if not np.all(np.isfinite(q)):
                    raise _NonFiniteRate("non-finite curvature rate in transition")
                coarse = max(coarse, q.reshape(-1, len(V[0]))[start%2::2, ::2].max(initial=0.))
                i = q.argmax()
                if q[i] > peak:
                    peak, site = q[i], jets[i].copy()
            return peak, peak - coarse, site

        return worst

    # Anchor the search to the cuts so inserting a redundant knot does
    # not shift the trial sites.
    worst = scanner(_peak_basis(left, "u", (0., *u, 1.)), _peak_basis(left, "v", (0., *v, 1.)))
    a, da, first = worst(0.)
    b, db, last = worst(1.)
    # Search on just the limiting sites, adding any new maximizer found
    # on a full scan. The two endpoints are always candidates.
    best, error, fraction = (a, da, 0.) if a <= b else (b, db, 1.)
    active = [first, last]
    while True:
        samples = np.array(active)
        trial = minimize_scalar(lambda t: rates(t, samples).max(), bounds=(0., 1.), method="bounded")
        if not trial.success or trial.fun >= best:
            break
        peak, delta, site = worst(trial.x)
        if peak < best:
            best, error, fraction = peak, delta, trial.x
        if any(np.array_equal(site, row) for row in active):
            break
        active.append(site)
    # Retain Hermite when the gain is within the observed grid changes.
    if a - best <= da + error:
        return left
    # Verify the candidate on each actual knot span as well, including
    # narrow features between the search sites.
    x, y = left.breaks("u"), left.breaks("v")
    if len(x) > 4 or len(y) > 4:
        worst = scanner(_peak_basis(left, "u", x), _peak_basis(left, "v", y))
        a, da, _ = worst(0.)
        b, db, _ = worst(fraction)
        if a - b <= da + db:
            return left
    return right if fraction == 1. else left.with_poles(left.poles + fraction * change)


def reblend(source, target, *, u, v, tolerance, continuity=2, fair=False):
    """Insert an exact inner rectangle from another aligned Surface.

    Return (whole, patches, movement_bound), with patches[i][j] over
    consecutive u and v intervals, each rescaled to the unit square.
    The cuts are pairs of interior parameters in the original chart.
    Supply an aligned target over *all* of [0,1]². Position and the first
    two derivatives of the outer rim are unchanged. With continuity=3,
    also match third derivatives across the cuts and preserve them at
    the rim. This may raise the degree to seven. A septic window blends
    spare control rows across the entire transition in each direction.
    With fair=True, minimise the integrated squared third derivatives
    of the edit in a transition basis that preserves the core and rim
    jets. This may raise the degree to six for C2 or eight for C3.
    With fair="hermite", allow independent midpoint displacement and
    slope across each transition for the same objective. This costs a
    larger solve and requires at least degree seven for C2 or nine for C3.
    With continuity=3 and fair="peak", search between the Hermite fit
    and a second fit weighted towards both ends of each interval. Select
    by sampled peak curvature rate. Both fits keep the Hermite degree.
    This costs two solves and a search. With fair="refined" and degree
    at least twelve in both directions, also try a weighted fit with
    up to six free coefficients per transition in each direction. Compare
    against the peak result with the same sampling guard. Keep the peak
    fit if refinement exceeds the movement limit. This adds a larger
    solve and up to two searches. At lower degrees the two peak
    modes coincide. Recheck peaks on STEP readback because the search
    grid can miss local maxima.
    With fair="balanced", start from refined. At degree thirteen or
    higher in both directions, also try a local minimax correction
    targeting relative curvature-rate peaks across the chart and along
    the joins. It costs an extra band solve and search. Keep the earlier
    fit if the step fails its peak or movement checks.
    With fair="local", try a second correction from Balanced targeting
    each of the eight transition patches and eight joins outside the
    fixed core. Require lower sampled peaks on every one of them at two
    resolutions. This adds a band solve, searches and per-span checks.
    When Balanced fits, shorten the local step if necessary to stay
    within the movement limit. When a step exceeds the limit, also
    try the midpoint to its half step, with the same peak checks.
    Retain Balanced if the search fails.
    With fair="polish", start from a feasible Local result. At degree
    fifteen or higher in both directions, try one more regional solve
    with eight free coefficients per transition instead of six. Keep
    Local unless the wider step passes the same movement, chart, join
    and per-region checks. Penalise RMS pole displacement and limit each
    pole's change from Local to the movement tolerance as well.
    Try one further step if the checks shorten the chart optimum or
    if a peak limiting that optimum would exceed its regional limit at
    the full proposal. Linearise again from the accepted fit. Both steps
    share the original energy and movement limits.
    The extra solve and searches cost time even on rejection.
    Polishing never raises the Local degree.
    If both starting fits exceed the budget, Balanced and Local can
    still use the refined fit as a search origin. Only return a surface
    bounded against the original support at corresponding UVs.
    Check source mesh deviation, folds, clearance and comb quality separately.
    """
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("expected a finite positive movement tolerance")
    if fair not in (False, True, "hermite", "peak", "refined", "balanced", "local", "polish"):
        raise ValueError('expected fair=False, True, "hermite", "peak", "refined", "balanced", "local" or "polish"')
    if fair in ("peak", "refined", "balanced", "local", "polish") and continuity != 3:
        raise ValueError(f'fair="{fair}" needs continuity=3 for continuous third derivatives at the cuts')
    polish = fair == "polish"
    if polish:
        fair = "local"
    a, b = _aligned(source, target, u, v, continuity)
    whole, _ = _splice(a, b, u, v, continuity)
    fallback = None
    if fair:
        mode = "refined" if fair in ("balanced", "local") else fair
        a, whole, fallback = _fair_band(a, whole, u, v, continuity, mode)

    def movement(surface):
        if continuity == 3 and not np.array_equal(_weights(a), _weights(surface)):
            # A pole-by-pole comparison can charge for a change of rational
            # basis even when the two arcs nearly coincide. Bound the actual
            # difference on each knot rectangle, using the original degree.
            from .primitive_snap import _bound as rational_bound
            return rational_bound(source, surface, tolerance)
        return _bound(a, surface)

    balance = fair in ("balanced", "local") and min(whole.udeg, whole.vdeg) >= 13
    bound = movement(whole)
    if fallback is not None and bound > tolerance:
        limit = movement(fallback)
        if limit <= tolerance or not balance:
            whole, bound = fallback, limit

    # Movement is measured from the source, not accumulated over the
    # search. An infeasible refined net may still lead to a feasible
    # correction. Skip the retry if even a fixed core corner is too far.
    if balance and bound > tolerance:
        corners = np.linalg.norm(source(u, v) - target(u, v), axis=2)
        balance = np.isfinite(bound) and corners.max() <= tolerance

    def within_limit(candidate):
        return movement(candidate) <= tolerance

    if balance:
        for regional in ((False, True) if fair == "local" else (False,)):
            # Only backtrack for movement towards a certified starting fit.
            check = within_limit if regional and bound <= tolerance else None
            trial = _balanced_band(whole, u, v, regional=regional, within_limit=check)
            if trial is not whole:
                limit = movement(trial)
                if limit <= tolerance or bound > tolerance:
                    whole, bound = trial, limit
    # A C3 transition fixes four coefficients at each end. With eight
    # more, two interior sites can each vary through third order.
    if polish and bound <= tolerance and min(whole.udeg, whole.vdeg) >= 15:
        def stable(candidate):
            change = np.linalg.norm(candidate.poles - whole.poles, axis=2)
            return change.max() <= tolerance and within_limit(candidate)

        trial = _balanced_band(whole, u, v, regional=True, within_limit=stable, polish_limit=tolerance)
        if trial is not whole:
            limit = movement(trial)
            if limit <= tolerance:
                whole, bound = trial, limit
    if not bound <= tolerance:
        raise ValueError(f"reblend control hull {bound:g} exceeds movement tolerance {tolerance:g}")
    x, y = (0., *u, 1.), (0., *v, 1.)
    patches = [[_segment(whole, i, j, k, l) for k, l in zip(y, y[1:])] for i, j in zip(x, x[1:])]
    return whole, patches, bound


def _landing(source, side, centre, normal, fade):
    """Fade normal height into a plane over a one-span transverse chart.

    W(t) is a Bernstein polynomial with four ones on the plane side
    and all other control values zero. Its derivatives through order three vanish at
    both ends. The product W(t) * signed height is exact in the elevated
    basis. Neighbouring strips must share a transverse parameter on
    their common edge. Check corner continuity after assembly.
    """
    from scipy.special import comb

    axis, high = int(side[0] == "v"), int(side[1])
    knots, degree, periodic = source._axis(side[0])
    if periodic or len(knots) != 2*(degree+1) or source.weights is not None:
        raise ValueError("a landing needs one polynomial span across the strip")
    g = source.geom.Copy()
    g.IncreaseDegree(source.udeg + (0 if axis else fade), source.vdeg + (fade if axis else 0))
    elevated = S.Surface.from_geom(g)
    i, j = np.arange(degree+fade+1)[:, None], np.arange(degree+1)[None, :]
    product = comb(degree, j)*comb(fade, i-j)/comb(degree+fade, i)
    product *= (i-j > fade-4) if high else (i-j <= 3)
    shift = product @ ((source.poles.swapaxes(0, axis)-centre) @ normal)
    new = elevated.with_poles(elevated.poles - shift.swapaxes(0, axis)[..., None]*normal)
    return new, float(np.max(np.abs(shift)))


def snap_deck(shape, direction, *, tolerance):
    """Replace a nearly flat end of a closed spline body by a native plane.

    Direction selects the outside of the deck. The region must be a disc
    with one ring of full adjacent splines, one across each boundary edge.
    The tolerance bounds normal movement of the original deck and each
    edited neighbour by its control hull. The part's own perimeter lies
    beyond the new plane. Do not use across a marked sharp edge. Returns
    the solid and measurements. The caller must inspect the resulting
    solid and measure continuity on its STEP readback.
    """
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Pln, gp_Pnt, gp_Dir
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.Geom import Geom_BSplineSurface
    from . import classa, meshprimitive, step, stepedit

    axis = np.asarray(direction, float)
    if axis.shape != (3,) or not np.isfinite(axis).all() or not np.linalg.norm(axis):
        raise ValueError("expected a nonzero deck direction")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("expected a finite positive movement tolerance")
    axis = axis / np.linalg.norm(axis)
    model = stepedit.Model(shape)
    if model.open or model.solids != 1 or stepedit._count(shape, "SHELL") != 1 or not step.shape_valid(shape):
        raise ValueError("expected one closed spline solid")
    poles = [S.Surface.from_geom(BRep_Tool.Surface_s(f)).poles.reshape(-1, 3) for f in model.faces]
    height = max((p @ axis).min() for p in poles)
    deck = {i for i, p in enumerate(poles) if np.abs(p @ axis - height).max() <= tolerance}
    if not deck:
        raise ValueError("no near-planar deck within tolerance")
    check = classa.check(shape, faces=False, samples=36)
    if any(deck.intersection(model.by_edge[e][4]) for e in check["creases"] if e in model.by_edge):
        raise ValueError("refusing to remove a design crease on the deck")
    points = np.concatenate([poles[i] for i in sorted(deck)])
    plane = meshprimitive.fit_primitive(points, tolerance, kinds=("plane",))
    if plane is None:
        raise ValueError("deck outside plane tolerance")
    c, n = plane.params["c"], plane.params["n"]
    if n @ axis < 0:
        n = -n

    # With the normal fixed, the orthogonal least squares plane passes
    # through the area centroid. Constrain its offset by every control
    # point, even when a tiny corner patch has as many poles as the deck.
    props = GProp_GProps()
    for i in sorted(deck):
        area = GProp_GProps()
        BRepGProp.SurfaceProperties_s(model.faces[i], area)
        props.Add(area)
    centre = np.array(props.CentreOfMass().Coord())
    h = (points-c) @ n
    c = c + n * np.clip((centre-c) @ n, h.max()-tolerance, h.min()+tolerance)
    deck_bound = float(np.abs((points-c) @ n).max())

    # Traverse the band by topological adjacency. A second loop, a hole,
    # or an edge split across several neighbours must not be filled over.
    adjacent = [set() for _ in poles]
    sides = {}
    for _, edge, _, _, (i, j) in model.edges:
        adjacent[i].add(j)
        adjacent[j].add(i)
        if (i in deck) == (j in deck):
            continue
        k = j if i in deck else i
        f = model.faces[k]
        side = stepedit._edge_side(f, edge, BRep_Tool.Surface_s(f).Bounds())
        if not side or k in sides:
            raise ValueError("expected one full side per neighbouring patch")
        sides[k] = side
    seen, todo = set(), {min(deck)}
    while todo:
        i = todo.pop()
        seen.add(i)
        todo.update((adjacent[i] & deck) - seen)
    if seen != deck or not sides or any(len(adjacent[i] & sides.keys()) != 2 for i in sides):
        raise ValueError("deck must have one connected ring of neighbours")

    ring = []
    unused = set(sides)
    i = min(unused)
    while unused:
        source, reason = stepedit.to_surface(model.faces[i], nurbs=True)
        if reason:
            raise ValueError(f"not a rectangular landing: {reason}")
        side = sides[i]
        ring.append((source, side))
        unused.remove(i)
        if unused:
            choices = unused & adjacent[i]
            if not choices:
                raise ValueError("deck contains more than one boundary")
            i = min(choices)
    # The lowest degree giving three vanishing derivatives at both
    # ends is seven. On deep walls move the landing towards the deck
    # by adding zeros to the fade, keeping its law common to the ring.
    max_degree = max(s._axis(side[0])[1] for s, side in ring)
    for fade in range(7, Geom_BSplineSurface.MaxDegree_s() - max_degree + 1):
        edits = [_landing(s, side, c, n, fade) for s, side in ring]
        bound = max(d for _, d in edits)
        if bound <= tolerance:
            break
    else:
        raise ValueError("landing exceeds movement tolerance")
    patches, boundary = [], []
    for (_, side), (patch, _) in zip(ring, edits):
        edge = patch.geom.UIso if side[0] == "u" else patch.geom.VIso
        boundary.append(BRepBuilderAPI_MakeEdge(edge(float(side[1]))).Edge())
        patches.append(patch.face())
    wire = S.wire_of(boundary)
    if not wire.Closed():
        raise ValueError("projected deck boundary is open")
    patches.append(BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(*c), gp_Dir(*n)), wire, True).Face())
    others = [f for i, f in enumerate(model.faces) if i not in deck and i not in sides]
    solid = S.sew_solid(others + patches)
    return solid, dict(deck=sorted(deck), neighbours=sorted(sides), point=c.tolist(), normal=n.tolist(),
                       deckBound=deck_bound, neighbourBound=bound, fadeDegree=fade)
