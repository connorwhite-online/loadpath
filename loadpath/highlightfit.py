"""Fit a shallow panel by the variation of mirror stripes in its principal view.

Rays are orthographic along the normal of the principal plane. Reflected
strip lights run in four directions. The image derivatives below are checked
against finite differences of the mirror law and an analytic parabolic
cylinder. The six open paint faces of the Carrera are the comparison with
fairfit's covariant curvature variation on the same quintic control nets.
Local normal equations are checked against the dense spline Jacobian,
including at knot lines and clamped ends.
"""
import numpy as np

from . import classa, fairfit, surfacing as S


def zebra_field(jets, size, angles=np.arange(4)*np.pi/4):
    """Spatial rates of stripe direction (rad/mm) and log spacing (1/mm).

    Each row is the height derivatives x, y, xx, xy, yy, xxx, xxy, xyy,
    yyy in physical coordinates. Return (point, light, direction/spacing,
    x/y). Downweight rates where less than a stripe fits across the panel
    by g²/(g² + (pitch/size)²), so stationary highlights have finite cost.
    """
    jets = np.asarray(jets)
    angles = np.atleast_1d(angles)
    if jets.ndim != 2 or jets.shape[1] != 9 or not np.isfinite(jets).all():
        raise ValueError("expected a finite (points, 9) array of height derivatives")
    if not np.isfinite(size) or size <= 0:
        raise ValueError("expected a positive finite panel size")
    if angles.ndim != 1 or not len(angles) or not np.isfinite(angles).all():
        raise ValueError("expected finite strip orientations")
    p, q, xx, xy, yy, xxx, xxy, xyy, yyy = jets.T[:, :, None]
    c, s = np.cos(angles), np.sin(angles)
    # A reflected ray is (-2p, -2q, 1-p²-q²) up to scale. The light's
    # angular phase is atan2(a, b), its projected gradient g = N/L.
    a, b = -2*(p*c + q*s), 1 - p*p - q*q
    ax, ay = -2*(xx*c + xy*s), -2*(xy*c + yy*s)
    bx, by = -2*(p*xx + q*xy), -2*(p*xy + q*yy)
    L = a*a + b*b
    # When the ray points along the strip, both coordinates of atan2
    # vanish and there is no phase to differentiate.
    if (np.abs(L) <= (np.finfo(float).eps * np.abs(1 + p*p + q*q))**2).any():
        raise ValueError("singular reflection phase: ray parallel to strip")
    gx, gy = (b*ax - a*bx)/L, (b*ay - a*by)/L
    # Differentiate g. The mixed entry uses d(gx)/dy.
    lx, ly = 2*(a*ax + b*bx), 2*(a*ay + b*by)

    def second(u, v, product):
        return 2*(a*(p*u + q*v + product) - b*(c*u + s*v))

    hxx = (second(xxx, xxy, xx*xx + xy*xy) - gx*lx)/L
    hxy = (second(xxy, xyy, xx*xy + xy*yy) + by*ax - ay*bx - gx*ly)/L
    hyy = (second(xyy, yyy, xy*xy + yy*yy) - gy*ly)/L
    # The stripe tangent is perpendicular to g. Its angle changes at
    # det(g, dg)/|g|² and its spacing is pitch/|g|.
    d = gx*gx + gy*gy + (classa.STRIPE_PITCH/size)**2
    return np.stack([gx*hxy - gy*hxx, gx*hyy - gy*hxy,
                     -gx*hxx - gy*hxy, -gx*hxy - gy*hyy], -1).reshape(*d.shape, 2, 2) / d[..., None, None]


def _axes(uv, poles, span):
    """Differentiate the spline in physical lengths, once for all rounds."""
    return [[S.basis(n, 5, False, t, k) / length**k for k in range(4)]
            for n, t, length in zip(poles, uv.T, span)]


def _jets(uv, poles, span):
    U, V = _axes(uv, poles, span)
    return np.stack([(U[i][:, :, None] * V[j][:, None, :]).reshape(len(uv), -1)
                     for i, j in fairfit._DERIVS], axis=1)


class _JetBasis:
    """Group triangle samples by knot cell. A quintic has only 6 × 6
    supporting controls per cell, regardless of the overall panel size.
    Keep the input order for quadrature weights and line search.
    """

    def __init__(self, uv, poles, span):
        U, V = _axes(uv, poles, span)
        # Only interior knots separate the clamped spans. At 1 the
        # last span stays active, as in the basis evaluator.
        i, j = (np.searchsorted(S._flat_knots(n, 5, False)[6:-6], t, side="right")
                for n, t in zip(poles, uv.T))
        self.count = len(uv)
        self.n = poles[0] * poles[1]
        self.cells = []
        keys = i*poles[1] + j
        order = np.argsort(keys, kind="stable")
        for ids in np.split(order, np.flatnonzero(np.diff(keys[order])) + 1):
            a, b = i[ids[0]], j[ids[0]]
            cols = ((a + np.arange(6))[:, None]*poles[1] + b + np.arange(6)).ravel()
            left = [row[ids, a:a+6, None] for row in U]
            right = [row[ids, None, b:b+6] for row in V]
            W = np.stack([left[k]*right[l] for k, l in fairfit._DERIVS], axis=1)
            self.cells.append((ids, cols, W.reshape(len(ids), len(fairfit._DERIVS), len(cols))))

    def __matmul__(self, h):
        jets = np.empty((self.count, len(fairfit._DERIVS)), dtype=np.result_type(h, float))
        for ids, cols, W in self.cells:
            jets[ids] = W @ h[cols]
        return jets

    def normal_equations(self, dr, r):
        """Assemble J.T @ J and J.T @ r without a samples-by-net Jacobian."""
        H = np.zeros((self.n, self.n))
        g = np.zeros(self.n)
        for ids, cols, W in self.cells:
            local = (dr[ids] @ W).reshape(-1, len(cols))
            H[np.ix_(cols, cols)] += local.T @ local
            g[cols] += local.T @ r[ids].ravel()
        return H, g


def _normal_step(H, g, R, delta, band):
    """Gauss-Newton model plus a quadratic data term. Choose the data
    weight by discrepancy, matching the RMS budget for both energies."""
    from scipy.linalg import eigh
    from scipy.optimize import brentq

    A = R.T @ R
    if not np.trace(H):
        return np.zeros_like(g)
    scale = np.trace(A) / np.trace(H)
    H = H * scale
    # Unsupported corners can have null columns in both forms. A
    # roundoff-sized diagonal holds such increments at zero.
    H.flat[::len(g)+1] += np.finfo(float).eps * np.trace(H)
    e, Q = eigh(H, A + H)
    e = np.clip(e, 0, 1)
    d, f = Q.T @ (R.T @ delta), scale * (Q.T @ g)

    def move(t):
        return -Q @ (((1-t)*d + t*f) / ((1-t)*(1-e) + t*e))

    def excess(t):
        return np.mean((R @ move(t) + delta)**2) - band**2

    floor = len(g) * np.finfo(float).eps
    if excess(floor) > 0:
        return np.zeros_like(g)
    if excess(1-floor) <= 0:
        return move(1-floor)
    t = floor

    def test(w):
        nonlocal t
        x = np.exp(w)
        err = excess(x)
        if err <= 0:
            t = max(t, x)
        return err

    brentq(test, np.log(floor), np.log(1-floor))
    return move(t)


def _dense_step(J, r, R, delta, band):
    return _normal_step(J.T @ J, J.T @ r, R, delta, band)


def _peak_step(h, J, r, R, delta, rms, peak):
    """Solve in the null space of outward-moving active data rows.

    Every addition fixes another sample. Limit the remaining step at
    the first new contact with either side of the peak error interval.
    Shortening a step keeps both convex data constraints feasible.
    """
    from scipy.linalg import null_space

    active = np.zeros(len(delta), bool)
    eps = np.sqrt(np.finfo(float).eps)
    Q = None
    while True:
        if Q is None:
            move = _dense_step(J, r, R, delta, rms)
        else:
            if not Q.shape[1]:
                return np.zeros_like(h)
            move = Q @ _dense_step(J @ Q, r, R @ Q, delta, rms)
        de = R @ move
        contact = (np.abs(delta) >= peak*(1-eps)) & (np.abs(delta+de) > peak)
        if not (contact & ~active).any():
            break
        active |= contact
        Q = null_space(R[active])
    stop = ~active & (de != 0)
    if stop.any():
        limit = (np.sign(de[stop])*peak - delta[stop]) / de[stop]
        move *= np.clip(limit.min(), 0., 1.)
    return move


def _balanced_step(h, J, r, R, delta, rms, peak):
    """Seek descent in both stripe components at an active energy limit."""
    step = _peak_step(h, J, r, R, delta, rms, peak)
    rows = r.reshape(-1, 2, 2)
    jac = J.reshape(-1, 2, 2, len(h))
    gradients = np.einsum("ijk,ijkl->jl", rows, jac)
    slope = gradients @ step
    active = np.sum(rows**2, axis=(0, 2)) >= 1 - np.sqrt(np.finfo(float).eps)
    if not (active & (slope > 0)).any():
        return step
    # The sum can descend while one term increases. A second step
    # minimizing that term supplies a feasible segment. Intersect the
    # two first-order predictions on it to balance the rates of change.
    k = int(np.argmax(np.where(active, slope, -np.inf)))
    other = _peak_step(h, jac[:, k].reshape(-1, len(h)), rows[:, k].ravel(), R, delta, rms, peak)
    change = gradients @ (other - step)
    if change[k] < change[1-k]:
        t = (slope[k] - slope[1-k]) / (change[1-k] - change[k])
        step += np.clip(t, 0., 1.) * (other - step)
    return step


def _iterate(h, W, R, z, band, residual, rounds, peak=None):
    """Gauss-Newton and backtracking for each of the panel energies."""
    trail = []
    for _ in range(rounds):
        jets = W @ h
        r = residual(jets)
        # All points are independent. Differentiate with respect to
        # nine jet entries, then apply the exact spline chain rule.
        dr = np.stack([residual(jets + 1j*1e-30*d).imag / 1e-30 for d in np.eye(9)], -1)
        delta = R @ h - z
        if isinstance(W, _JetBasis):
            step = _normal_step(*W.normal_equations(dr, r), R, delta, band)
        else:
            J = (dr @ W).reshape(r.size, -1)
            if peak is None:
                step = _dense_step(J, r.ravel(), R, delta, band)
            else:
                step = _balanced_step(h, J, r.ravel(), R, delta, band, peak)
            del J
        if not step.any():
            break
        value = np.sum(r*r)
        fraction = 1.
        while fraction > np.sqrt(np.finfo(float).eps):
            trial = h + fraction*step
            field = residual(W @ trial)
            cost = np.sum(field**2)
            if cost < value:
                if peak is None:
                    break
                # Neither component may exceed its starting energy.
                terms = np.sum(field.reshape(len(field), -1, 2, 2)**2, axis=(0, 1, 3))
                error = R @ trial - z
                if (terms.max() <= 1 and abs(error).max() <= peak
                        and np.mean(error**2) <= band**2):
                    break
            fraction /= 2
        else:
            break
        h = trial
        trail.append(float(cost))
        if value - cost <= np.sqrt(np.finfo(float).eps)*value:
            break
    return h, trail


def fit_panel(points, triangles, band=0.5, poles=(10, 10), *, energy="highlight", rounds=5):
    """Fit the height of one shallow open panel. Return a trim-ready Surface.

    Start with fit_scattered_panel. Use a soft squared height penalty
    targeting 'band' mm RMS over the source vertices. Integrate the
    smoothness term on projected triangle centroids, excluding holes and
    unsupported corners. 'variation' uses fairfit's curvature residual.
    'balanced' follows that fit with up to 'rounds' angular updates,
    normalizing the two stripe energies separately. It holds both RMS
    and peak vertex errors to the variation fit's values. These bounds
    are sampled, so check the interiors and the exported trim as well.
    """
    if energy not in ("highlight", "variation", "balanced"):
        raise ValueError("expected highlight, variation or balanced")
    if isinstance(rounds, bool) or not isinstance(rounds, (int, np.integer)) or rounds < 1:
        raise ValueError("rounds must be a positive integer")
    P = np.asarray(points, float)
    start = S.fit_scattered_panel(P, band, poles)
    uv = start.sample_uv
    S._panel_loops(uv, triangles)
    origin = start.poles[0, 0]
    U, V = start.poles[-1, 0] - origin, start.poles[0, -1] - origin
    # Use the same principal frame as the initial fit, independent of
    # how far the unsupported corners extend above the plane.
    _, _, axes = np.linalg.svd(P - P.mean(0), full_matrices=False)
    normal = np.cross(axes[0], axes[1])
    span = np.array([U @ axes[0], V @ axes[1]])
    h0 = ((start.poles - origin) @ normal).ravel()
    z = (P - origin) @ normal
    R = S._rowbasis(*poles, 5, *uv.T).toarray()
    corners = uv[np.asarray(triangles)]
    a, b, c = corners.transpose(1, 0, 2)
    area = np.abs((b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) - (b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0]))
    area /= area.sum()
    # The balanced pass uses the variation fit as a hard reference.
    # Preserve the dense summation order for both: last-bit differences
    # can activate a different contact and change the subsequent steps.
    basis = _JetBasis if energy == "highlight" else _jets
    W = basis(corners.mean(1), poles, span)

    def residual(jets):
        if energy in ("variation", "balanced"):
            return fairfit.graph_variation(jets, area)
        field = zebra_field(jets, np.linalg.norm(span))
        return field.reshape(len(area), -1) * np.sqrt(area[:, None] / field.shape[1])

    h, trail = _iterate(h0.copy(), W, R, z, band, residual, rounds)
    if energy == "balanced":
        # Set relative weights from training samples alone. A spacing
        # field with a high absolute rate must not drown out direction.
        diff = R @ h - z
        peak = float(np.max(np.abs(diff)))
        rms = float(np.sqrt(np.mean(diff**2)))
        size = np.linalg.norm(span)
        weights = np.sqrt(area[:, None, None, None])
        field = weights * zebra_field(W @ h, size)
        scale = np.sqrt(np.sum(field**2, axis=(0, 1, 3)))

        def balanced(jets):
            values = weights * zebra_field(jets, size) / scale[:, None]
            return values.reshape(len(area), -1)

        trail = []
        if rms and scale.min() > 0:
            h, trail = _iterate(h, W, R, z, rms, balanced, rounds, peak)

    result = start.with_poles(start.poles + (h-h0).reshape(*poles, 1)*normal)
    result.sample_uv = uv
    error = np.abs(R @ h - z)
    result.fit = dict(start.fit, energy=energy, trail=trail, maxDeviation=float(error.max()),
                      rmsDeviation=float(np.sqrt(np.mean(error**2))), meanDeviation=float(error.mean()))
    return result
