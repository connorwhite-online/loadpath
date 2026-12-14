"""Fit orthographic reflection lines on an axis-aligned rectangular scan.

The two stripe phases are the screen components of the specular ray in
units of stripe pitch. Their level curves are zebra lines. The gradient
points across the lines and its magnitude is their local frequency.
Its derivative therefore measures changes of direction and spacing.
Checked on a tilted plane, a curved analytic graph and six Carrera windows.
"""
import numpy as np
from . import fairfit, surfacing as S


def field(jet, pitch=np.sin(np.deg2rad(5.))):
    """Return phase, gradient and Hessian for both orthographic stripe sets.

    Each row is the height's x,y,xx,xy,yy,xxx,xxy,xyy,yyy derivatives in
    physical screen coordinates. No wrapping or stripe threshold enters
    the fit. This rational expression also supports complex-step Jacobians.
    """
    jet = np.asarray(jet)
    if jet.ndim != 2 or jet.shape[1] != 9 or not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("expected nine height derivatives per row and a positive stripe pitch")
    slopes = jet[:, :2]
    first = jet[:, [[2, 3], [3, 4]]]
    second = jet[:, [[[5, 6], [6, 7]], [[6, 7], [7, 8]]]]
    # n=(-p,-q,1)/sqrt(B). Differentiate B * phase = -2*(p,q)/pitch twice.
    B = 1 + (slopes**2).sum(axis=1)
    dB = 2 * np.einsum("ni,nij->nj", slopes, first)
    ddB = 2 * (np.einsum("nij,nik->njk", first, first) + np.einsum("ni,nijk->njk", slopes, second))
    phase = -2 * slopes / (pitch * B[:, None])
    grad = (-2 * first / pitch - phase[:, :, None] * dB[:, None, :]) / B[:, None, None]
    cross = grad[:, :, :, None] * dB[:, None, None, :]
    hess = (-2 * second / pitch - phase[:, :, None, None] * ddB[:, None]
            - cross - cross.swapaxes(2, 3)) / B[:, None, None, None]
    return phase, grad, hess


def _residual(jet, diagonal, crossed=False):
    # Divide by local frequency to read turning and *relative* frequency
    # change. Regularize where a full stripe does not fit on the face.
    _, grad, hess = field(jet)
    if crossed:
        # A rotated stripe phase is the same linear combination of the
        # reflected components. Rotate *before* normalizing by frequency.
        # Each orientation then has its own local spacing and direction.
        rotate = np.array([[1., 1.], [-1., 1.]]) / np.sqrt(2)
        grad = np.concatenate((grad, rotate @ grad), axis=1)
        extra = rotate @ hess.reshape(len(jet), 2, 4)
        hess = np.concatenate((hess, extra.reshape(hess.shape)), axis=1)
    scale = np.sqrt(np.sum(grad**2, axis=2) + diagonal**-2)
    return (hess / scale[:, :, None, None]).reshape(len(jet), -1)


def _isotropic(jet, diagonal):
    """Integrate the relative field variation over all strip rotations.

    For a unit light direction l, the squared Hessian of l.phase is
    divided by l' A l, with A = grad grad' + I/diagonal². In A's
    eigenframe the mean of l l' / (l' A l) has diagonal entries
    1/(sqrt(a)*(sqrt(a)+sqrt(b))) and likewise for b. Thus the mean
    is inv(M), M = A + sqrt(det A) I. Use its symmetric square root
    so that rotating the lights preserves the Gauss-Newton model too.
    Double the energy to match the two perpendicular lights in _residual.
    """
    _, g, h = field(jet)
    a, b, c, d = g.reshape(-1, 4).T
    floor = diagonal**-2
    xx, xy, yy = a*a+b*b, a*c+b*d, c*c+d*d
    # Form det(A) without subtracting two large, nearly equal terms
    # along a cylinder. Use analytic operations for complex steps.
    root = np.sqrt((a*d-b*c)**2 + floor*(xx+yy+floor))
    trace = xx+yy+2*(floor+root)
    det_root = np.sqrt(root*trace)
    factor = np.sqrt(2 / (trace+2*det_root)) / det_root
    shift = floor+root+det_root
    R = np.stack([yy+shift, -xy, -xy, xx+shift], axis=1) * factor[:, None]
    return (R.reshape(-1, 2, 2) @ h.reshape(-1, 2, 4)).reshape(-1, 8)


def _matrix(poles, lengths, axes):
    def rows(i, j):
        return np.kron(S.basis(poles[0], 5, False, axes[0], i),
                       S.basis(poles[1], 5, False, axes[1], j)) / (lengths[0]**i * lengths[1]**j)
    return np.stack([rows(i, j) for i, j in fairfit._DERIVS], axis=1)


def _linearise(residual, jet, basis):
    perturbed = jet.astype(complex)
    partials = []
    for i in range(jet.shape[1]):
        perturbed[:, i] += 1e-30j
        partials.append(residual(perturbed).imag * 1e30)
        perturbed[:, i] -= 1e-30j
    J = np.stack(partials, axis=2) @ basis
    return J.reshape(-1, basis.shape[-1])


def fit(points, axis, band=.5, *, poles=(12, 12), energy="highlight", rounds=6):
    """Fit a quintic height patch, viewing along X, Y or Z (axis 0,1,2).

    Other coordinates must increase uniformly across rows and columns,
    respectively. 'fairfit' uses its exact curvature variation energy in
    the identical solver. 'highlight' adds two screen-axis stripe sets.
    'highlight4' includes the two diagonals too. 'isotropic' averages the
    same loss over all stripe angles in closed form. Normalize the stripe
    term against curvature variation at the least-squares start.
    The soft distance band sets a nominal RMS via
    the same Gaussian extreme-value scale as the panel fitter. An RMS
    penalty plus squared excess beyond the band still allows isolated
    misses. The reported maximum is the actual 3D grid miss.
    """
    from scipy.optimize import brentq
    X = np.asarray(points, float)
    if X.ndim != 3 or X.shape[2] != 3 or not np.isfinite(X).all():
        raise ValueError("expected a finite (mu, mv, 3) grid")
    if axis not in (0, 1, 2) or not np.isfinite(band) or band <= 0:
        raise ValueError("expected an axis and positive finite band")
    if energy not in ("fairfit", "highlight", "highlight4", "isotropic"):
        raise ValueError("unknown energy")
    if not isinstance(rounds, (int, np.integer)) or rounds < 1:
        raise ValueError("expected a positive round count")
    if len(poles) != 2 or any(not isinstance(n, (int, np.integer)) or not 6 <= n <= m
                              for n, m in zip(poles, X.shape)):
        raise ValueError("need six to sample-count poles on each axis")
    if (poles[0]*poles[1])**2 * X.itemsize > S._BASIS_CACHE_MAX_ENTRY:
        raise ValueError("highlight fitting requires a modest dense net")
    x, y = [i for i in range(3) if i != axis]
    lengths = (X[-1, 0, x] - X[0, 0, x], X[0, -1, y] - X[0, 0, y])
    axes = [np.linspace(0, 1, m) for m in X.shape[:2]]
    screen = np.stack(np.meshgrid(*[X[0, 0, i] + L*t for i, L, t in zip((x, y), lengths, axes)],
                                  indexing="ij"), axis=-1)
    if min(lengths) <= 0 or not np.allclose(X[:, :, [x, y]], screen, rtol=0, atol=np.finfo(np.float32).eps*max(lengths)):
        raise ValueError("expected an increasing uniform rectangular projection")
    diagonal = np.hypot(*lengths)
    # Three-point Gauss integrates the squared second-degree
    # third derivative of each quintic along the differentiated axis.
    q, weights = np.polynomial.legendre.leggauss(3)
    nodes = [(np.arange(n-5)[:, None] + (1+q)/2).ravel() / (n-5) for n in poles]
    quadrature = np.sqrt(np.kron(*[np.tile(weights, n-5) for n in poles]))[:, None]
    basis = _matrix(poles, lengths, nodes)
    # QR separates exactly on the rectangular grid. Only factor the two
    # short axes, avoiding the full samples-by-poles factorization.
    factors = [np.linalg.qr(S.basis(n, 5, False, t), mode="reduced") for n, t in zip(poles, axes)]
    Q, T = (np.kron(u, v) for u, v in zip(*factors))
    z = X[:, :, axis].ravel()
    if np.linalg.matrix_rank(T) < len(T):
        raise ValueError("singular sample basis")
    # In these coordinates the distance cost is identity plus the fixed
    # least-squares residual. Find its multiplier for each local model.
    origin = Q.T @ z

    def excess(h):
        error = Q @ h - z
        return error - np.clip(error, -band, band)

    # Measure the penalty increase over the least-squares solution, so
    # unavoidable scatter does not consume the smoothing allowance.
    power = S._peak_allowance(len(z), band) + np.sum(excess(origin)**2)
    inv = np.linalg.inv(T)
    basis = basis @ inv
    c = origin.copy()
    # Give the two terms equal importance at the shared least-squares
    # start. Only the training grid enters this normalization.
    def stripe_loss(jet):
        if energy == "isotropic":
            return _isotropic(jet, diagonal)
        return _residual(jet, diagonal, crossed=energy == "highlight4")

    if energy != "fairfit":
        initial = basis @ c
        stripe = np.linalg.norm(stripe_loss(initial) * quadrature)
        weight = np.linalg.norm(fairfit.graph_variation(initial) * quadrature) / stripe if stripe else 0.

    def residual(jet):
        variation = fairfit.graph_variation(jet)
        if energy != "fairfit":
            variation = np.column_stack((variation, weight * stripe_loss(jet)))
        return variation * quadrature

    for _ in range(rounds):
        jet = basis @ c
        r = residual(jet).ravel()
        J = _linearise(residual, jet, basis)
        w, V = np.linalg.eigh(J.T @ J)
        w = np.maximum(w, 0.)
        # The source penalty is ||c - origin||² + ||excess(c)||².
        # Its Hessian is bounded by 4I because Q has orthonormal columns.
        # Complete the square in this tangent upper bound. Its ball is
        # safe even if samples cross the band during the update.
        extra = excess(c)
        slack = power - np.sum((c - origin)**2) - extra @ extra
        offset = (c - origin + Q.T @ extra) / 2
        radius = np.sqrt(max(0., slack/2 + offset @ offset))
        rhs = V.T @ (J.T @ (J @ offset - r))
        if radius == 0 or not np.any(rhs):
            break

        def secular(a):
            return np.linalg.norm(rhs / (w + a)) - radius

        lo = np.finfo(float).eps * w[-1]
        hi = 2 * np.linalg.norm(rhs) / radius
        multiplier = lo if secular(lo) <= 0 else brentq(secular, lo, hi, xtol=np.finfo(float).tiny)
        step = V @ (rhs / (w + multiplier)) - offset
        while np.linalg.norm(step) > np.sqrt(np.finfo(float).eps * power):
            candidate = c + step
            if np.sum(residual(basis @ candidate)**2) < r @ r:
                c = candidate
                break
            step *= .5
        else:
            break
    net = np.empty((*poles, 3))
    net[:, :, axis] = (inv @ c).reshape(poles)
    net[:, :, x] = X[0, 0, x] + lengths[0] * S._greville(poles[0], 5)[:, None]
    net[:, :, y] = X[0, 0, y] + lengths[1] * S._greville(poles[1], 5)[None, :]
    surface = S.Surface(net, 5, 5)
    distance = np.linalg.norm(surface(*axes) - X, axis=2)
    surface.fit = dict(energy=energy, band=band, rmsDeviation=float(np.mean(distance**2)**.5),
                       maxDeviation=float(distance.max()), outsideBand=int((distance > band).sum()))
    return surface
