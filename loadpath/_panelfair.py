"""Simultaneous RMS and point constraints on a quintic panel.

Work in sample-orthonormal modes, with the fitted quadratic subtracted.
For coefficients C, least-squares coefficients F and diagonal jerk W, solve

    min sum(C * W C),   ||C-F||² <= budget,   ||A_i C - X_i||² <= peak².

The least-squares residual has already been deducted from the RMS budget.
A_i is a single sample row in modal coordinates. Only build rows for the
working set. Checked against a weighted normal equation with a known active
point and a quintic whose optimum is determined entirely by point limits.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.ndimage import maximum_filter
from scipy.optimize import nnls


def _inverse(diagonal, rows, weights):
    """Inverse action for diag(diagonal) + rows.T @ diag(weights) @ rows."""
    # With few contacts, eliminate the diagonal first (Woodbury). When
    # the RMS weight approaches zero, subtracting two very large responses
    # in the quadratic modes loses precision. Factor the full net instead.
    active = weights > 0
    rows, weights = rows[active], weights[active]
    if len(rows) < len(diagonal) and diagonal.min() >= 1:
        D = 1 / diagonal[:, None]
        U = rows * np.sqrt(weights[:, None])
        Z = U * D.T
        factor = cho_factor(np.eye(len(rows)) + Z @ U.T, check_finite=False)

        def solve(rhs):
            return D * rhs - Z.T @ cho_solve(factor, Z @ rhs, check_finite=False)
        return solve
    factor = cho_factor(np.diag(diagonal) + rows.T @ (weights[:, None] * rows), check_finite=False)
    return lambda rhs: cho_solve(factor, rhs, check_finite=False)


def _step(solve, rows, shift, residual, gradient, weights):
    """Maximize the local quadratic dual model with nonnegative multipliers.

    The negative Hessian is twice the Gram matrix of the constraint
    residuals pulled back through the inverse weighted normal matrix.
    The first row represents the single RMS constraint, summed over XYZ.
    """
    response = solve(np.column_stack((shift, rows.T)))
    H = np.empty((len(weights), len(weights)))
    H[0, 0] = np.sum(shift * response[:, :3])
    H[1:, 0] = H[0, 1:] = np.einsum('ij,ij->i', residual, rows @ response[:, :3])
    H[1:, 1:] = (rows @ response[:, 3:]) * (residual @ residual.T)
    # Normalize the constraints before Cholesky. Adjacent samples can
    # have dependent gradients, so damp unresolved directions at roundoff.
    # A quadratic can have zero RMS gradient and a nonzero point
    # violation. Leave a slack RMS multiplier at zero until a trial
    # actually exceeds that budget, avoiding division by a vanishing norm.
    start = int(weights[0] == 0 and gradient[0] < 0)
    H = H[start:, start:]
    scale = np.sqrt(H.diagonal())
    scale[scale == 0] = 1
    K = H / scale[:, None] / scale
    K.flat[::len(K)+1] += len(K) * np.finfo(float).eps
    R = np.linalg.cholesky(K).T
    rhs = R @ (weights[start:] * scale) + solve_triangular(R.T, gradient[start:] / (2 * scale), lower=True)
    step = np.zeros_like(weights)
    step[start:] = nnls(R, rhs)[0] / scale - weights[start:]
    return step


def fair_modes(Y, Bu, Bv, V, ratio, coeff, budget, peak, t, extra, targets):
    """Solve the dual by active-set Newton steps, rechecking the whole grid."""
    if budget <= 0 or t <= 0:
        raise ValueError("no RMS budget remains to correct peak error")
    nu, nv = Bu.shape[1], Bv.shape[1]
    w = np.r_[np.zeros(6), ratio]  # first positive jerk eigenvalue scaled to one
    # Leave room for Cartesian re-evaluation. A small positive RMS weight
    # breaks ties among zero-cost quadratics when only point limits bind.
    tol = np.sqrt(np.finfo(float).eps)
    limit = (peak * (1 - tol))**2
    budget *= 1 - tol
    weights = np.array([max(0., (1 - t) / t - tol)])
    ids = np.empty(0, dtype=int)
    A = np.empty((0, len(w)))
    X = np.empty((0, 3))

    if extra is not None:
        # The first basis index identifies each occupied tensor knot
        # span. Add its worst violation first, then inspect all the others
        # on the next iteration to avoid nearly redundant Newton rows.
        spans = extra.indices[extra.indptr[:-1]]
        upper = np.full(len(targets), np.inf)
        previous = None

    def stationary(y):
        alpha = y[0] + tol
        solve = _inverse(w + alpha, A, y[1:])
        C = solve(alpha * coeff + A.T @ (y[1:, None] * X))
        residual = A @ C - X
        g = np.empty_like(y)
        g[0] = np.sum((C - coeff)**2) - budget
        g[1:] = np.einsum('ij,ij->i', residual, residual) - limit
        value = np.sum(w[:, None] * C**2) + alpha * g[0] + y[1:] @ g[1:]
        return C, solve, value

    C, solve, value = stationary(weights)
    for _ in range(100):
        poles = (V @ C).reshape(nu, nv, 3)
        delta = (Bu @ poles.transpose(2, 0, 1) @ Bv.T).transpose(1, 2, 0) - Y
        excess = np.einsum('ijk,ijk->ij', delta, delta).ravel() - limit
        count = len(excess)
        if extra is not None:
            # Nonnegative B-spline rows sum to one. No sample moves
            # farther than the largest pole displacement. Accumulate this
            # bound until a sample could bind, then measure it again.
            flat = poles.reshape(-1, 3)
            if previous is not None:
                upper += np.linalg.norm(flat - previous, axis=1).max()
            previous = flat
            possible = upper >= peak * (1 - tol)
            possible[ids[ids >= count] - count] = True
            if possible.all():
                upper = np.linalg.norm(extra @ flat - targets, axis=1)
            else:
                upper[possible] = np.linalg.norm(extra[possible] @ flat - targets[possible], axis=1)
            excess = np.concatenate((excess, upper**2 - limit))
        rms = np.sum((C - coeff)**2) - budget
        active = weights[1:] > 0
        ids = ids[active]
        weights = np.r_[weights[0], weights[1:][active]]
        # At a stationary fit the dual gradients are the signed excesses.
        # Complementarity requires equality for every positive multiplier.
        if (excess.max() <= limit * tol and np.all(excess[ids] >= -limit * tol)
                and (abs(rms) <= budget * tol / 2 or (weights[0] == 0 and rms < 0))):
            return C
        excess[ids] = -np.inf
        # A single excursion often violates many adjacent samples.
        # Start at its peaks and revisit every sample on the next solve.
        grid = excess[:count].reshape(Y.shape[:2])
        grid[grid < maximum_filter(grid, size=3)] = -np.inf
        if extra is not None:
            off_grid = excess[count:]
            worst = np.full(len(w), -np.inf)
            np.maximum.at(worst, spans, off_grid)
            off_grid[off_grid < worst[spans]] = -np.inf
        new = np.flatnonzero(excess > limit * tol)
        # Bound the dense Newton system even for a very fine scan.
        room = 3 * len(w) - len(ids)
        if len(new) and room <= 0:
            break
        batch = min(len(w), room)
        if len(new) > batch:
            new = new[np.argpartition(excess[new], -batch)[-batch:]]
        regular = new[new < count]
        i, j = np.unravel_index(regular, Y.shape[:2])
        rows = (Bu[i, :, None] * Bv[j, None, :]).reshape(len(i), len(w))
        A = np.vstack((A[active], rows @ V))
        X = np.vstack((X[active], Y[i, j]))
        ids = np.r_[ids, regular]
        if len(regular) != len(new):
            scattered = new[new >= count]
            A = np.vstack((A, extra[scattered - count] @ V))
            X = np.vstack((X, targets[scattered - count]))
            ids = np.r_[ids, scattered]
        weights = np.r_[weights, np.zeros(len(new))]
        residual = A @ C - X
        gradient = np.r_[rms, np.einsum('ij,ij->i', residual, residual) - limit]
        step = _step(solve, A, C - coeff, residual, gradient, weights)
        # Shorten only if the dual objective fails to increase.
        for _ in range(np.finfo(float).nmant):
            trial = np.maximum(weights + step, 0.)
            next_C, next_solve, next_value = stationary(trial)
            if next_value >= value + 1.e-4 * (gradient @ step) - tol**2 * max(1., abs(value)) * len(w):
                C, solve, value, weights = next_C, next_solve, next_value, trial
                break
            step *= .5
        else:
            break
    raise ValueError("cannot resolve both limits on this panel net")
