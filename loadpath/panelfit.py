"""Fit one rectangular panel of a height scan, checked on analytic graphs.

Assumes a single smooth sheet filling the rectangle. Fit heights alone:
moving the in-plane poles could fold the sheet or pull its rim off the
requested window. A small control net limits ripple, then a penalty on
third derivatives damps curvature variation in the small-slope limit.
Checked against a rippled crown, a crown with four corner peaks and
the Carrera glass (docs/RESURFACE.md). Checked the constrained polish
on analytic scans and on the reopened joined Carrera windows. Compared
in-place inversion of the polish factor with triangular solves against
the identity on a two-span crown and the Carrera fits. Checked the
quarter-cell projection against both training grids on a rippled
crown and the joined windshield. Compared reusing signed contacts
against fresh solves at each windshield refit weight, on the Carrera
roof and rear glass repair endpoints and through two subdivisions of
a dented crown and the rear glass. Compared both
jerk weight searches with successive doublings on a quadratic fit. Checked
the factored band systems and steps against explicit sparse products
and solves, including overlapping quintic blocks, gapped rows and
exact cancellations. Checked factored damping and selective ray sums
against full accumulation on the joined Carrera fits and irregular
tensor supports. Compared in-place band excesses with NumPy
at adjacent floats on both limits and throughout the Carrera line searches.
Checked the band line search against scalar minima and the reopened
joined Carrera panels. Compared skipping inactive rays with complete
derivative scans on the same Newton steps. Checked reusing signed
errors after shortened steps against fresh projections on the Carrera
fits and smooth synthetic scans. Compared the shared excess kernel
with separate full and shortened trial kernels on those fits. Checked
the reversal repair and step length on a two-span crown and the
uncut Carrera roof. Checked the constrained turn correction on a
two-span crown and the joined Carrera windshield, including reverse
walks at intermediate station counts. Compared shared grid evaluations
with fresh combs and penalty rows at every windshield trial. Compared the
polynomial trial screens with fresh OpenCascade faces on the same nets.
Checked shorter return walks after a dense repair on an asymmetric
crown and across the reopened Carrera roof, including sections
between the transverse stations of the repair. Checked quarter-cell
bounds and local subdivision during turn correction on analytic scans
and the joined Carrera windshield. Checked subcell peaks after an
unblocked projection on a dented crown and the joined Carrera rear glass,
including a second subdivision at unresolved interior peaks.
Checked quintic degree elevation and its constrained polish on a
crown with isolated misses and on the reopened Carrera hood.
Checked the quarter-cell band refit on a crown and the joined windshield,
and its interpolation reserve on quadratic saddles, edge ripples,
mixed biquadratics and corrugated scans. Checked the split Bernstein
bound against off-centre errors on tensor cubics and the joined windshield.
"""
from functools import partial
from typing import NamedTuple

import numpy as np

from . import surfacing as sf
from .raster import njit

_POLISH_GRID = 72
_POLISH_TRIALS = 6


class _Axis(NamedTuple):
    n: int
    degree: int
    knots: np.ndarray
    B: np.ndarray
    inverse: np.ndarray
    rcond: float


def _layouts(a, seams):
    """Use the requested boundaries or bisect quintic spans automatically.
    Keep two samples per pole when adding spans automatically."""
    if len(seams):
        # Each requested boundary has at least three continuous derivatives.
        interior = (np.asarray(seams, float) - a[0]) / np.ptp(a)
        if interior.ndim != 1 or not (np.diff(np.r_[0., interior, 1.]) > 0).all():
            raise ValueError("seams must increase strictly inside the panel")
        for d, mult in ((4, 1), (5, 1), (5, 2)):
            n = d + 1 + mult * len(interior)
            if n <= len(a):
                knots = np.r_[np.zeros(d + 1), np.repeat(interior, mult), np.ones(d + 1)]
                yield d, knots
        return
    n = 3
    while n <= min(6, len(a)) or 2 * n <= len(a):
        d = min(5, n - 1)
        yield d, sf._flat_knots(n, d, False)
        n = n + 1 if n < 6 else 5 + 2 * (n - 5)


def _axis(a, d, knots):
    t = (a - a[0]) / np.ptp(a)
    B = sf._axis_basis(knots, d, False, t)
    U, s, Vt = np.linalg.svd(B, full_matrices=False)
    return _Axis(len(s), d, knots, B, (Vt.T / np.maximum(s, np.finfo(float).eps)) @ U.T, s[-1] / s[0])


def _bases(a, seams):
    return [_axis(a, d, knots) for d, knots in _layouts(a, seams)]


def _fair(z, A, B, h, E, tol):
    """Spend at most the least-squares residual energy on fairing.

    Weight the jerk term so the original net's penalty equals its squared
    residual. Hence even removing all jerk can at most double the squared
    residual. Keep the unpenalized net if the tail moves out of tolerance.
    """
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    jerk = h.ravel() @ (E @ h.ravel())
    if jerk <= 0:
        return h
    weight = np.sum((A @ h @ B.T - z)**2) / jerk
    gram = sparse.kron(A.T @ A, B.T @ B, format="csr")
    p = spsolve(gram + weight * E, (A.T @ z @ B).ravel()).reshape(h.shape)
    return p if np.percentile(abs(A @ p @ B.T - z), 99) <= tol else h


def fit_panel(x, y, z, tol, *, seams=((), ())):
    """Return an OpenCascade face and axial errors in the input units.

    x and y increase along array axes 0 and 1. Parameters 0..1 map
    linearly to each coordinate range. Optional seams are interior x and
    y coordinates in input units. On each such axis use exactly these knot
    locations with C3 or better continuity. Take the fewest poles that meet
    the p99 tolerance at the samples. If none do, report the best p99
    with pass=False. This does not grade the face or unseen samples.
    """
    x, y, z = (np.asarray(a, float) for a in (x, y, z))
    for a in (x, y):
        if a.ndim != 1 or len(a) < 3 or not np.isfinite(a).all() or not (np.diff(a) > 0).all():
            raise ValueError("panel axes need at least three finite, increasing coordinates")
    if z.shape != (len(x), len(y)) or not np.isfinite(z).all():
        raise ValueError("panel heights must fill the entire (len(x), len(y)) grid")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("panel tolerance must be finite and positive")

    # Solve the tensor least-squares problem with two small projections.
    # Centering keeps the jerk calculation independent of the height datum.
    offset = z.mean()
    z = z - offset
    xs, ys = seams
    us, vs = _bases(x, xs), _bases(y, ys)
    # The fairing Gram matrix squares the tensor basis condition number.
    pairs = sorted(((u, v) for u in us for v in vs if u.rcond * v.rcond > np.sqrt(np.finfo(float).eps)),
                   key=lambda uv: uv[0].n * uv[1].n)
    if not pairs:
        raise ValueError("panel samples do not support the requested knot layout")
    best, chosen = np.inf, None
    for u, v in pairs:
        if chosen is not None and best <= tol and u.n * v.n > chosen[2].size:
            break  # Same pole count: prefer the smaller tail error.
        h = u.inverse @ z @ v.inverse.T
        p99 = np.percentile(abs(u.B @ h @ v.B.T - z), 99)
        if p99 < best:
            best, chosen = p99, (u, v, h)
    if chosen is None:
        raise ValueError("no finite panel fit")

    u, v, h = chosen
    sx, sy = np.ptp(x), np.ptp(y)
    # Greville sites and the fairness integral depend on the basis alone.
    layout = sf.Surface(np.zeros((*h.shape, 3)), u.degree, v.degree, uknots=u.knots, vknots=v.knots)
    if best <= tol:
        h = _fair(z, u.B, v.B, h, layout.energy("jerk", sx, sy), tol)
    return _face(x, y, z, tol, layout, u, v, h, offset)


def _height_poles(x, y, layout, h, offset):
    px, py = x[0] + np.ptp(x) * layout.greville("u"), y[0] + np.ptp(y) * layout.greville("v")
    return np.stack(np.broadcast_arrays(px[:, None], py[None, :], h + offset), axis=-1)


def _height_fit(z, tol, u, v, h):
    error = u.B @ h @ v.B.T - z
    p99 = float(np.percentile(abs(error), 99))
    return {"poles": [u.n, v.n], "degree": [u.degree, v.degree], "rms": float(np.sqrt(np.mean(error**2))),
            "p99": p99, "max": float(abs(error).max()), "pass": bool(p99 <= tol)}


def _face(x, y, z, tol, layout, u, v, h, offset):
    poles = _height_poles(x, y, layout, h, offset)
    return layout.with_poles(poles).face(), _height_fit(z, tol, u, v, h)


@njit(cache=True)
def _band_products(u, v, nv, excess, gram):
    """Expand one active tensor row at a time, in training ray order."""
    up, ui, uv = u
    vp, vi, vv = v
    gram.fill(0.)
    gradient = np.zeros(len(gram))
    cols = np.empty(len(gram), dtype=np.uintp)
    basis = np.empty(len(gram))
    for k in range(len(excess)):
        if excess[k] == 0:
            continue
        i, j = divmod(k, len(vp) - 1)
        start, end = vp[j], vp[j + 1]
        count = 0
        # A full quintic V row gives six consecutive poles per U weight.
        # Canonical CSR is strictly ordered, so the endpoints suffice.
        if end - start == 6 and vi[end - 1] - vi[start] == 5:
            for a in range(up[i], up[i + 1]):
                first = np.uintp(ui[a] * nv + vi[start])
                cols[count] = first
                # The diagonal block needs only the lower triangle.
                for r in range(6):
                    weight = uv[a] * vv[start + r]
                    basis[count + r] = weight
                    row = first + np.uintp(r)
                    gradient[row] += weight * excess[k]
                    for t in range(r + 1):
                        gram[row, first + np.uintp(t)] += weight * basis[count + t]
                # The block against each earlier group lies below the diagonal.
                # Load its six weights once for all six rows of the block.
                for b in range(0, count, 6):
                    previous = cols[b]
                    weights = (basis[b], basis[b+1], basis[b+2], basis[b+3], basis[b+4], basis[b+5])
                    for r in range(6):
                        for t in range(6):
                            gram[first + np.uintp(r), previous + np.uintp(t)] += basis[count + r] * weights[t]
                count += 6
            continue

        # Short or irregular support needs individual column indices.
        for a in range(up[i], up[i + 1]):
            for b in range(start, end):
                cols[count] = ui[a] * nv + vi[b]
                basis[count] = uv[a] * vv[b]
                count += 1
        for a in range(count):
            row = cols[a]
            gradient[row] += basis[a] * excess[k]
            for b in range(a + 1):
                gram[row, cols[b]] += basis[a] * basis[b]
    return gradient


@njit(cache=True)
def _band_data(base, gram, lower, data):
    """Gather the symmetric product into CSR while checking its support."""
    intact = True
    for i in range(len(data)):
        data[i] = base[i] + gram[lower[i]]
        if data[i] == 0:
            intact = False
    return intact


@njit(cache=True)
def _pack_band(data, source, dest, band):
    """Overwrite the previous factorization with the permuted lower band."""
    band.fill(0.)
    for i in range(len(source)):
        band[dest[i]] = data[source[i]]


def _band_fits(n):
    return (hasattr(_band_products, "py_func")
            and n * n * np.dtype(float).itemsize <= sf._BASIS_CACHE_MAX_ENTRY)


def _pair_products(u, v, pairs):
    """Sum selected Gram entries from transposed axes in training ray order."""
    nv = len(v)
    sums = np.empty(len(pairs))
    products = np.empty((u.shape[1], v.shape[1]))
    other = np.empty_like(products)
    flat = products.ravel()
    for k, pair in enumerate(pairs):
        row, col = divmod(int(pair), len(u) * nv)
        a, b = divmod(row, nv)
        c, d = divmod(col, nv)
        # Round each weight first. Accumulate in C order, since sum()
        # can regroup terms and change the damped matrix.
        np.multiply.outer(u[a], v[b], out=products)
        np.multiply.outer(u[c], v[d], out=other)
        products *= other
        sums[k] = np.add.accumulate(flat, out=flat)[-1]
    return sums


def _tensor_damping(U, V, E, axes, gram):
    """Form the damped base on the jerk support, if it covers all overlaps.

    In exact arithmetic (U ⊗ V).T @ (U ⊗ V) = (U.T @ U) ⊗ (V.T @ V).
    Only use this grouping if both bounds on the ray-order sum round
    to the same value after damping and addition to the jerk term.
    """
    eps = np.finfo(float).eps
    if not all(((eps <= a.data) & (a.data <= 1.)).all() for a in (U, V)):
        return None
    u, v = (int(np.bincount(a.indices).max(initial=0)) for a in (U, V))
    # Each positive summand sees at most u*v+2 roundings in ray order,
    # u+v+1 in the product of axis Grams, plus one to form an endpoint.
    # With unit roundoff eps/2, (1-eps/2)^N >= 1-N*eps/2 >= 1/(1+N*eps).
    # The basis bounds keep all nonzero products normal.
    radius = (u*v + u + v + 4) * eps
    if radius >= 1:
        return None
    X, Y = ((a.T @ a).toarray() for a in (U, V))
    nv = V.shape[1]
    # Keep stored zeros in the same order as E.data.
    coords = E.tocoo(copy=False)
    i, j = coords.row, coords.col
    # Canonical CSR visits each pair once. Nonnegative terms cannot cancel.
    full = X[i // nv, j // nv] * Y[i % nv, j % nv]
    if np.count_nonzero(full) != np.count_nonzero(X) * np.count_nonzero(Y):
        return None

    m = U.shape[0] * V.shape[0]
    lower = np.maximum(i, j) * E.shape[0] + np.minimum(i, j)

    def damp(products, entries=slice(None)):
        # SciPy divides a sparse float matrix by multiplying by the reciprocal.
        return E.data[entries] + np.sqrt(eps) * products * (1 / m)

    base = damp(full * (1. - radius))
    uncertain = np.flatnonzero(base != damp(full * (1. + radius)))
    if not len(uncertain):
        return base, lower

    # Store the two axes in the idle Gram workspace. Bound the two
    # outer products together by the same memory budget as a Gram.
    # Each pair appears at most twice, once in each triangle.
    nu = U.shape[0] * U.shape[1]
    size = nu + V.shape[0] * nv
    weights = U.nnz * V.nnz
    if (size <= gram.size and 2 * m * gram.itemsize <= sf._BASIS_CACHE_MAX_ENTRY
            and len(uncertain) * m < 2 * weights):
        pairs, inverse = np.unique(lower[uncertain], return_inverse=True)
        # Replay only if this visits fewer ray/pair combinations
        # than the number of nonzero weights in the full expansion.
        if len(pairs) * m < weights:
            work = gram.ravel()
            x = U.T.toarray(out=work[:nu].reshape(U.shape[::-1]))
            y = V.T.toarray(out=work[nu:size].reshape(V.shape[::-1]))
            base[uncertain] = damp(_pair_products(x, y, pairs)[inverse], uncertain)
            return base, lower
    _band_products(*axes, nv, np.ones(m), gram)
    return damp(gram.ravel()[lower]), lower


def _band_system(J, E):
    """Assemble K + J_active.T @ J_active and J.T @ excess.

    J can be a sparse matrix or a pair of sparse tensor factors.
    A solve must finish before the next call reuses the CSR data.
    """
    from scipy import sparse

    if isinstance(J, tuple):
        U, V = J
    else:
        # An explicit row is its own tensor product with the scalar 1.
        U, V = J, sparse.csr_matrix([[1.]])
    m, n = U.shape[0] * V.shape[0], U.shape[1] * V.shape[1]
    if E.shape != (n, n):
        raise ValueError("expected a square jerk matrix indexed by height poles")
    fast = (_band_fits(n) and E.dtype == U.dtype == V.dtype == np.float64
            and E.format == U.format == V.format == "csr" and E.has_canonical_format
            and all(axis.has_canonical_format and (axis.data >= 0).all() for axis in (U, V)))
    # Active rows can leave the quadratic nullspace free. Dampen the Newton
    # step in the sample norm to keep the linear solve well posed.
    if fast:
        axes = [(axis.indptr, axis.indices, axis.data) for axis in (U, V)]
        gram = np.empty((n, n))
        damping = _tensor_damping(U, V, E, axes, gram) if isinstance(J, tuple) else None
        if damping is not None:
            scratch = E.copy()
            base, lower = damping
        else:
            _band_products(*axes, V.shape[1], np.ones(m), gram)
            gram += np.tril(gram, -1).T
            full = sparse.csr_matrix(gram)
            K = E + np.sqrt(np.finfo(float).eps) * full / m
            # Include the jerk support even where it cancels the damping.
            scratch = abs(E) + full
            scratch.sort_indices()
            i, j = scratch.nonzero()
            base = K.toarray(out=gram)[i, j]
            lower = np.maximum(i, j) * n + np.minimum(i, j)
    else:
        if isinstance(J, tuple):
            J = sparse.kron(U, V, format="csr")
        K = E + np.sqrt(np.finfo(float).eps) * (J.T @ J) / m

    def assemble(excess):
        if excess.shape != (m,):
            raise ValueError("expected one excess per training ray")
        if fast:
            gradient = _band_products(*axes, V.shape[1], excess, gram)
            if _band_data(base, gram.ravel(), lower, scratch.data):
                return scratch, gradient
            # Match SciPy's removal of exact cancellations for the solve.
            result = scratch.copy()
            result.eliminate_zeros()
            return result, gradient
        active = J[excess != 0]
        return K + active.T @ active, J.T @ excess

    return assemble


def _band_solver(shape):
    """Solve the damped height equations on one open tensor layout.

    The sample and jerk terms are Gram matrices. Damping in the full
    sample norm makes their sum positive definite for full-rank axes.
    Keep the shorter pole axis contiguous to narrow the band of
    overlapping basis functions.
    """
    from scipy.linalg import solveh_banded
    from scipy.sparse.linalg import spsolve

    nu, nv = shape
    n = nu * nv
    if not _band_fits(n):
        return spsolve
    order = np.arange(n)
    if nu < nv:
        order = order.reshape(shape).T.ravel()
    position = np.argsort(order)
    previous = source = dest = ab = None

    def solve(matrix, rhs):
        nonlocal previous, source, dest, ab
        # _band_system reuses a CSR object only while its support is
        # fixed. Repack the indices if a cancellation removed an entry.
        if matrix is not previous:
            indices = matrix.tocoo(copy=False)
            i, j = position[indices.row], position[indices.col]
            source = np.flatnonzero(i >= j)
            width = (i - j).max(initial=0) + 1
            dest = (i - j + width * j)[source]
            ab = np.empty((width, n), order="F")
            previous = matrix
        _pack_band(matrix.data, source, dest, ab.ravel(order="F"))
        try:
            step = solveh_banded(ab, rhs[order], lower=True, overwrite_ab=True)[position]
        except (ValueError, np.linalg.LinAlgError):
            return spsolve(matrix, rhs)
        # Roundoff can spoil symmetry or overwhelm the damping. Check
        # both triangles at the relative precision of the Newton test.
        if np.max(abs(matrix @ step - rhs)) <= np.sqrt(np.finfo(float).eps) * np.max(abs(rhs)):
            return step
        return spsolve(matrix, rhs)

    return solve


def _band_excess(heights, targets, band, errors=None):
    """Replace heights by signed excesses, optionally saving the uncut errors."""
    if len(heights) != len(targets):
        raise ValueError("expected one target per training ray")
    if errors is not None and len(errors) != len(heights):
        raise ValueError("expected one error per training ray")
    # An empty view keeps full and shortened trials on one compiled
    # signature without allocating a second grid for a full trial.
    _band_excess_inplace(heights, targets, band, heights[:0] if errors is None else errors)


@njit(cache=True)
def _band_excess_inplace(heights, targets, band, errors):
    save = len(errors) != 0
    for i in range(len(heights)):
        error = heights[i] - targets[i]
        if save:
            errors[i] = error
        heights[i] = error - min(max(error, -band), band)


def _band_step(error, slope, band, curvature, linear, *, overwrite=False):
    """Only compact in place when the caller supplies two separate scratch arrays."""
    if not overwrite:
        error, slope = error.copy(), slope.copy()
    return _band_step_inplace(error, slope, band, curvature, linear)


@njit(cache=True)
def _band_step_inplace(error, slope, band, curvature, linear):
    """Seek a minimum along a rejected Newton step, or return zero to backtrack.

    At h - t * delta, each ray has error e - t * s. Outside the band
    it contributes -s * excess to half the derivative and s² to its
    slope. The jerk term adds a linear derivative with nonnegative slope.
    """
    if len(error) != len(slope):
        raise ValueError("expected one slope per training ray")
    if not (curvature >= 0. and band >= 0.):
        return 0.
    lo, hi = 0., 1.
    t = hi
    n = len(error)
    for iteration in range(52):  # Cap derivative scans at the ordinary halving budget.
        derivative = t * curvature - linear
        second = curvature
        kept = 0
        for i in range(n):
            e = error[i] - t * slope[i]
            if iteration == 0:
                # At t=1 we know both endpoints. An affine error inside
                # the band at both stays inside throughout the step.
                # Preserve ray order for the two floating-point sums.
                if abs(e) <= band and -band <= error[i] <= band:
                    continue
                error[kept], slope[kept] = error[i], slope[i]
                kept += 1
            if abs(e) <= band:
                continue
            derivative -= (e - np.copysign(band, e)) * slope[i]
            second += slope[i] * slope[i]
        if iteration == 0:
            n = kept
        # The Newton test established descent at zero. A rejected
        # full step should bracket the minimum for this convex loss.
        if not np.isfinite(derivative) or not np.isfinite(second) or (t == 1. and derivative <= 0.):
            return 0.
        if derivative == 0.:
            return t
        if derivative > 0.:
            hi = t
        else:
            lo = t
        if hi - lo <= np.sqrt(np.finfo(np.float64).eps) * t:
            return t
        # The local quadratic is exact until a ray crosses a limit.
        # Bisect if its minimum leaves the derivative bracket.
        if second > 0.:
            trial = t - derivative / second
            if trial == t:
                return t
            if lo < trial < hi:
                t = trial
                continue
        t = (lo + hi) / 2
    return 0.


def _within_band(A, B, z, h, E, band):
    """Smooth inside a height band, paying squared distance past either side.

    Heights are in tolerance units. Scale integrated squared third derivatives
    by the least-squares net's energy. Removing all that energy is worth at
    most one squared tolerance of excess over all the rays combined.
    """
    from scipy import sparse

    shape = h.shape
    solve = _band_solver(shape)
    h = h.ravel()
    initial = h @ (E @ h)
    if initial <= 0:
        return None
    E = E / initial
    # Every line-search trial needs all the ray heights. On small nets
    # apply the two axes directly, keeping individual tensor rows local
    # to the active-set assembly. Keep sparse matvec for larger nets.
    factors = sparse.csr_matrix(A), sparse.csr_matrix(B)
    factored = _band_fits(h.size)
    J = factors if factored else sparse.kron(*factors, format="csr")
    eps = np.finfo(float).eps
    system = _band_system(J, E)
    targets = z.ravel()
    work = None
    if (factored and A.dtype == B.dtype == h.dtype == targets.dtype == E.dtype == np.float64
            and isinstance(band, (float, np.float64)) and np.isfinite(band)
            and set(np.geterr().values()) <= {"warn", "ignore"}):
        # A Newton step consumes the previous excess before backtracking.
        # Each trial can overwrite the same grid, even on rejection.
        work = np.empty((len(A), len(B)))

    def objective(p, errors=None):
        if work is not None:
            np.matmul(A @ p.reshape(shape), B.T, out=work)
            excess = work.ravel()
            _band_excess(excess, targets, band, errors)
        else:
            heights = (A @ p.reshape(shape) @ B.T).ravel() if factored else J @ p
            error = heights - targets
            excess = error - np.clip(error, -band, band)
        # Keep both dot products in their original order for the strict decrease test.
        Ep = E @ p
        return p @ Ep + excess @ excess, excess, Ep

    def steps(h, Eh, delta, error):
        # Keep the accepted errors intact until the full trial is judged.
        # Accepting it invalidates the previous grid.
        yield 1., None
        if work is not None and work.nbytes <= sf._BASIS_CACHE_MAX_ENTRY:
            # The rejected excess can hold the projected direction.
            if error is None:
                error = (A @ h.reshape(shape) @ B.T).ravel()
                error -= targets
            np.matmul(A @ delta.reshape(shape), B.T, out=work)
            t = _band_step(error, work.ravel(), band, delta @ (E @ delta), delta @ Eh, overwrite=True)
            # The search consumed both grids. Scoring each shorter trial
            # can refill them with its own uncut errors and excesses.
            if eps < t < 1. and t != .5:
                yield t, error
        # Always verify with the full objective. Retain ordinary halving
        # if rounding or a poor bracket defeats the proposed step.
        step = .5
        while step > eps:
            yield step, error
            step *= .5

    error = None
    value, excess, Eh = objective(h)
    for _ in range(100):  # safety cap on active-set changes, each step must lower the objective
        matrix, residual = system(excess)
        gradient = Eh + residual
        delta = solve(matrix, gradient)
        if not np.isfinite(delta).all():
            return None
        if delta @ gradient <= np.sqrt(eps) * value:
            break
        # The local quadratic changes when a sample enters or leaves the band.
        for step, scratch in steps(h, Eh, delta, error):
            trial = h - step * delta
            score, excess, Eh = objective(trial, scratch)
            if score < value:
                h, value, error = trial, score, scratch
                break
        else:
            break
    return h.reshape(A.shape[1], B.shape[1])


def _repair_fraction(minimum, error, change, angles, rotation):
    """Extend past minimum jerk only while both squared norms decrease.

    The projected repair already has lower jerk than the blend, so
    convexity keeps the whole segment inside the blend's jerk budget.
    For each residual r + t*d, its squared norm stops decreasing at
    -r.d / d.d. A constant residual gives no reason to extend.
    """
    fraction = 1.
    for r, d in ((error, change), (angles, rotation)):
        descent = -r @ d
        curvature = d @ d
        if not (curvature > 0 and descent > minimum * curvature):
            return minimum
        fraction = min(fraction, descent / curvature)
    return fraction


def _correct_turns(surface_at, span, stations, tol, start, blocked, fallback,
                   heights, evaluate, row, modes, ev, *, repair=None):
    """Nearest net to a rejected step in the same fit and jerk metric.

    At each bracketed leg, constrain the linearized angle to the smaller
    of the turn threshold and its magnitude at the starting blend. Keep
    the same objective and constraints when adding coarse turn witnesses.
    A dense repair already passed the long walk. Its projection callback
    retains the original angle penalty and the tighter ray bounds.
    """
    from . import highlight
    from .panel import _GRADE_GRIDS

    transform = tol * np.eye(start.size)
    rows, targets = [], []

    def include(axes, point, sections):
        penalty = highlight._bracket_penalty(
            surface, span, axes, transform, evaluator=ev, last_leg=repair is not None)
        if penalty is None:
            return
        P, a = penalty
        # The penalty divides angles by the threshold times sqrt(line count).
        bound = np.minimum(1 / np.sqrt(sections), abs(a + P @ (start - point)))
        if not np.all(bound > 0) or sum(map(len, rows)) + len(P) > start.size:
            raise ValueError("cannot constrain the turn correction")
        # Express every leg in the same displacement from the blocked net.
        rows.append(P / bound[:, None])
        targets.append((P @ (point - blocked) - a) / bound)

    def project():
        G = np.vstack(rows)

        def values(p):
            return np.concatenate((evaluate(p), G @ p))

        def constraint(i):
            return row(i) if i < heights.size else G[i - heights.size]

        rhs = np.concatenate([heights - evaluate(blocked), *targets])
        if repair is not None:
            return repair(rhs, values, constraint)
        shift, _ = sf._project_heights(np.zeros_like(blocked), rhs, 1., values, constraint, modes)
        return blocked + shift

    # The trial evaluator already holds basis rows for the dense walk.
    # Reset its local origin and poles whenever the trial changes.
    point = blocked
    if repair is None:
        surface = surface_at(blocked)
        ev._replace_polynomial_poles(surface.poles)
        include((stations, stations), blocked, len(stations))
        if not rows:
            return None
        include((stations[::2], stations[::2]), blocked, len(stations[::2]))
        point = project()

    # A dense walk can step past a different pair of extrema than a
    # coarse walk. Add witnesses once, within this correction trial.
    surface = surface_at(point)
    ev._replace_polynomial_poles(surface.poles)
    low, high = _GRADE_GRIDS
    walks = [(np.linspace(0., 1., n),)*2 for n in range(low, high + 1)]
    failed = [axes for axes in walks if not highlight._regular_span_combs(ev, axes, reverse=True)]
    if not failed:
        return point if repair is None else None

    # A full repair constrains just the last interior leg. Its
    # confirmation can move between adjacent sections as the earlier
    # turns move. Bisect the transverse intervals once, keeping every
    # original section and the same spacing along the walk.
    sections = stations
    if repair is not None:
        sections = np.linspace(0., 1., 2 * len(stations) - 1)
    count = len(rows)
    extra = []
    try:
        for t, _ in failed:
            # Densify only across the offending walk. The nonuniform
            # transverse axis supplies sections, never a derivative leg.
            across = np.union1d(t, sections)
            for grid in ((t, across), (across, t)):
                include(grid, point, len(across))
                extra.append(grid)
        if len(rows) > count:
            refined = project()
            if refined is None:
                return None
            ev._replace_polynomial_poles(surface_at(refined).poles)
            if all(highlight._regular_span_combs(ev, axes, reverse=True) for axes in walks + extra):
                return refined
    except (ValueError, np.linalg.LinAlgError):
        pass
    if repair is not None:
        return None
    # Do not trade a clear return walk on the shorter step for a
    # better fit when the extra constraints could not be satisfied.
    ev._replace_polynomial_poles(fallback)
    if any(highlight._regular_span_combs(ev, axes, reverse=True) for axes in failed):
        return None
    return point


def _repair_target(project, weight, E, jerk, *, refit=False):
    """Find the first doubling with lower jerk, keeping unused solves.

    For two weights, adding the two optimality inequalities cancels
    the common fit and turn cost. With the same ray bounds, increasing
    the weight therefore cannot increase optimal jerk. Turn repairs try
    the first doubling up front to save solves for later corrections.
    Refits need only the target, so bisect from the start to minimize
    worst-case solves. Break ties toward the smaller weight.
    """
    low, high = 1, _POLISH_TRIALS
    power = None
    best = None
    remaining = _POLISH_TRIALS - 1  # Already projected the ordinary step.
    while low < high:
        if refit:
            power = (low + high - 1) // 2  # high is excluded from the probes.
        else:
            power = low if power is None else (low + high) // 2
        w = weight * 2**power
        p, _ = project(w)
        remaining -= 1
        energy = p @ (E @ p)
        if not 0 <= energy < np.inf:
            raise ValueError("invalid repair energy")
        if energy < jerk:
            best = p, w
            high = power
        else:
            low = power + 1
    if best is None:
        raise ValueError("cannot reduce jerk within the repair budget")
    return *best, remaining


def _project_with_contacts(free, heights, evaluate, row, modes, seed):
    """Predict contacts by index and sign. Rebuild each row at the current scale."""
    args = free, heights, 1., evaluate, row, modes
    try:
        return sf._project_heights(*args, seed=seed)[0]
    except (ValueError, np.linalg.LinAlgError):
        if not seed:
            raise
        # The new metric can make the proposed contacts dependent.
        seed.clear()
        return sf._project_heights(*args, seed=seed)[0]


def _repair_projection(point, E, energy, weight, system, rhs, values, constraint, *, seed=None):
    """Keep a corrected repair inside its previous jerk budget.

    Both solves obey the same linear ray and angle bounds. When the
    first exceeds the budget, double the jerk weight as in the repair.
    The chord between their energies bounds the convex quadratic above.
    """
    # A finer subdivision appends rays to the previous constraints.
    # A turn correction in displacement coordinates starts afresh.
    if seed is None:
        seed = []

    def solve(w):
        free, modes = system(w)
        shift = _project_with_contacts(free - point, rhs, values, constraint, modes, seed)
        p = point + shift
        return p, p @ (E @ p)

    a, ja = solve(weight)
    if not 0 <= ja < np.inf:
        return None
    if ja < energy:
        return a
    b, jb = solve(2 * weight)
    if 0 <= jb < energy:
        p = a + ((ja - energy) / (ja - jb)) * (b - a)
        # The chord can touch the budget at a or round back onto it.
        return p if 0 <= p @ (E @ p) < energy else b


def _quarter_bounds(x, y, u, v, blend, offset, tol, step, sample, bounds, *,
                    refine=False, band=1., refine_above=1.):
    """Quarter points and optional subdivision for a turn correction."""
    return next(_subcell_bounds(x, y, u, v, blend, offset, tol, step, sample, bounds,
                                refine=refine, band=band, refine_above=refine_above))


def _subcell_axis(a, levels=()):
    """Interior fitting stations, disjoint from original and validation rays."""
    width = np.diff(a)
    t = (a[:-1, None] + width[:, None] * [.25, .75]).ravel()
    forbidden = np.r_[a, (a[:-1] + a[1:]) / 2]
    for parents in levels:
        forbidden = np.r_[forbidden, t]
        i = np.flatnonzero(parents)
        width = width[i // 2] / 2
        t = (t[i, None] + width[:, None] * [-.25, .25]).ravel()
    if np.intersect1d(t, forbidden).size or np.any(np.diff(t) <= 0):
        raise ValueError("cannot separate subcell rays from the original grids")
    return t


def _subcell_bounds(x, y, u, v, blend, offset, tol, step, sample, bounds, *,
                    refine, band, refine_above):
    """Extend the constraints to first hits inside each cell.

    Assume the same sheet continues between fitting rays. The four
    subcell centres avoid every withheld centre and edge midpoint.
    A full step targets the band. A fractional step must remove at
    least that fraction of each excess without creating new misses.
    Both band and subdivision threshold are in units of tolerance.
    Yield the ordinary bounds first. Only sample the finer rays when
    the caller requests a second set after accepting a correction.
    """
    def axis(a, basis, levels):
        t = _subcell_axis(a, levels)
        return t, sf._axis_basis(basis.knots, basis.degree, False, (t - a[0]) / np.ptp(a))

    def extend(bounds, rows, cols, radius):
        qx, A = axis(x, u, rows)
        qy, B = axis(y, v, cols)
        z = (sample(qx, qy) - offset) / tol
        error = abs(A @ blend @ B.T - z)
        heights, evaluate, row = bounds
        limit = radius + (1. - step) * np.maximum(error - radius, 0.)

        def values(p):
            h = A @ p.reshape(blend.shape) @ B.T
            return np.concatenate((evaluate(p), (h / limit).ravel()))

        def constraint(i):
            if i < heights.size:
                return row(i)
            a, b = divmod(i - heights.size, len(B))
            return np.outer(A[a], B[b]).ravel() / limit[a, b]

        return (np.concatenate((heights, (z / limit).ravel())), values, constraint), error

    bounds, error = extend(bounds, (), (), band)
    missed = error > refine_above
    if not refine or not missed.any():
        yield bounds
        return
    # Bisect only the rows and columns of flagged subcells.
    # Their product still gives a rectangular grid for the projector.
    rows, cols = missed.any(axis=1), missed.any(axis=0)
    bounds, error = extend(bounds, (rows,), (cols,), band)
    yield bounds

    # Only the unblocked polish asks for a second subdivision. Keep the
    # combined sample count within the cost of one full subdivision.
    peaks = error > band
    fine_rows, fine_cols = peaks.any(axis=1), peaks.any(axis=0)
    count = 4 * fine_rows.sum() * fine_cols.sum()
    if count and error.size + count <= 4 * missed.size:
        # Odd sixteenths are four times closer together than the quarter
        # points. Scale only their quadratic interpolation reserve.
        fine = 1. - (1. - band) / 16
        yield extend(bounds, (rows, fine_rows), (cols, fine_cols), fine)[0]


def _clear_refit(evaluator):
    """Check both directions. Short walks can expose a reversal missed by denser combs."""
    from . import highlight
    from .panel import _GRADE_GRIDS

    low, high = _GRADE_GRIDS
    walks = (np.linspace(0., 1., n) for n in range(low, high + 1))
    return all(highlight._regular_span_combs(evaluator, (t, t), reverse=True) for t in walks)


def _refit_limits(error):
    """Keep each grid's inliers within p99 and its tail within the peak.

    A band fit already trades jerk against the squared excesses. Freezing
    each excess individually can leave no direction that reduces jerk.
    Only the existing tail may redistribute its errors.
    """
    def bounds(r):
        p99 = np.percentile(r, 99)
        return np.where(r <= p99, p99, r.max())

    miss = abs(error)
    limit = bounds(miss)
    limit[::3, ::3] = np.minimum(limit[::3, ::3], bounds(miss[::3, ::3]))
    return limit.ravel()


def _polish_blend(x, y, z, tol, layout, u, v, blend, offset, E, stats, *,
                  sample=None, refine=False, select=lambda face, fit: (face, fit), refit_axes=None):
    """Seek a smoother net inside the error envelope of a graded blend.

    As in _fair, give jerk and residual equal cost at the starting net.
    Protect a blend's tail individually: a ray already beyond p99 must not
    get worse, and every other ray must stay within p99. Scale each
    constraint to unit width to reuse the scalar height projection.
    If this direction cannot lower jerk, try suppressing any extra
    curvature turns found between the grading stations. If a turn blocks
    an ordinary step, keep its accepted half step as a fallback until
    select has graded the correction in the export frame. Similarly,
    retain a full repair while trying to clear shorter walks within
    its tighter tail and jerk budgets. When the mesh is available,
    check quarter cells on ordinary steps. With refine, subdivide near
    peaks of the accepted step or excesses of a turn correction's blend.
    Keep the accepted step if these extra constraints cannot be met.

    For a quarter-cell refit, project on its existing expanded grid.
    Require lower jerk and lower RMS, p99 and peak on both grids.
    Keep the original axes for the published fit statistics.
    """
    from scipy.linalg import cholesky, cho_solve
    from scipy.linalg.lapack import dtrtri
    from . import classa, highlight

    n = blend.size
    if n * n * blend.itemsize > sf._BASIS_CACHE_MAX_ENTRY or stats["p99"] <= 0:
        return None
    A, B = u.B, v.B
    c = blend.ravel()
    Ec = E @ c
    jerk = c @ Ec
    if not 0 < jerk < np.inf:
        return None
    error = (A @ blend @ B.T - z).ravel()
    baseline = stats
    if refit_axes is None:
        limit = np.maximum(stats["p99"] / tol, abs(error))
    else:
        baseline = _height_fit(tol * z, tol, u, v, tol * blend)
        limit = _refit_limits(error.reshape(z.shape))
        if not np.all(limit > 0):
            return None
    residual = error @ error
    weight = residual / jerk
    normal = np.kron(A.T @ A, B.T @ B)
    rhs = (A.T @ z @ B).ravel()
    stations = np.linspace(0., 1., 2 * (_POLISH_GRID - 1) + 1)

    def evaluate(p):
        return (A @ p.reshape(blend.shape) @ B.T).ravel() / limit

    def row(i):
        return np.outer(A[i // len(B)], B[i % len(B)]).ravel() / limit[i]

    def system(weight):
        R = cholesky(normal + weight * E.toarray(), overwrite_a=True)
        free = cho_solve((R, False), rhs)
        # After the free solve the factor can hold its own inverse.
        # dtrtri leaves the zeros below the diagonal from cholesky intact.
        modes, info = dtrtri(R, overwrite_c=True)
        if info or not np.isfinite(modes).all():
            raise np.linalg.LinAlgError("Cannot invert the polish factor")
        return free, modes

    # Subdivision can tighten the original limits and append new rays.
    # As with refit weights, keep only indices and signs, never the QR.
    seed = [] if refit_axes is not None or sample is not None else None

    def project(weight):
        free, modes = system(weight)
        target = _project_with_contacts(free, z.ravel() / limit, evaluate, row, modes, seed)
        return target, (free, modes)

    penalty = None
    remaining = 0
    try:
        target, (free, modes) = project(weight)
        blocked_descent = (target - c) @ Ec >= 0
        if blocked_descent and refit_axes is not None:
            # Increase the jerk weight under the same ray constraints.
            target, _, _ = _repair_target(project, weight, E, jerk, refit=True)
        elif blocked_descent:
            # No positive step can reduce jerk. If bracketing exposes an
            # extra turn on the blend, penalize its linearized leg angles
            # a + P (h - c), at equal initial cost to the height residual.
            surface = layout.with_poles(_height_poles(x, y, layout, tol * blend, offset))
            penalty = highlight._bracket_penalty(surface, (np.ptp(x), np.ptp(y)),
                                                 (stations, stations), tol * np.eye(n))
            if penalty is None:
                return None
            P, angles = penalty
            energy = angles @ angles
            if not 0 < energy < np.inf:
                return None
            strength = residual / energy
            seed = None  # The turn penalty changes the objective.
            normal += strength * (P.T @ P)
            rhs += strength * (P.T @ (P @ c - angles))
            target, weight, remaining = _repair_target(project, weight, E, jerk)
            stats = dict(stats, turnRepair=True)
    except (ValueError, np.linalg.LinAlgError):
        return None  # Ill-conditioned solve or dependent active constraints.

    # Ordinary projections may exceed the jerk budget. Only a bracketed
    # repair can follow the fit and turn objectives past minimum jerk.
    delta = target - c
    curvature = delta @ (E @ delta)
    descent = -delta @ Ec
    if not (curvature > 0 and descent > 0):
        return None
    minimum = min(1., descent / curvature)
    fraction = minimum
    if penalty is not None and minimum < 1.:
        change = (A @ delta.reshape(blend.shape) @ B.T).ravel()
        fraction = _repair_fraction(minimum, error, change, angles, P @ delta)

    # The full rectangular chart keeps its clamped polynomial basis.
    # Share basis rows only. Moving the first pole also moves the origin.
    evaluator = classa._BSplineFace.from_surface(layout, cache_grid=True)

    def candidate(p, reference):
        net = p.reshape(blend.shape)
        if not np.all(abs(A @ net @ B.T - z).ravel() <= limit):
            return None
        fit = _height_fit(tol * z, tol, u, v, tol * net)
        if all(fit[key] < reference[key] for key in ("rms", "p99", "max")):
            return _height_poles(x, y, layout, tol * net, offset), fit

    def clear(poles, *axes):
        evaluator._replace_polynomial_poles(poles)
        return all(highlight._regular_span_combs(evaluator, (axis, axis), reverse=True) for axis in axes)

    blocked = None
    for attempt in range(_POLISH_TRIALS):
        trial = c + fraction * delta
        energy = trial @ (E @ trial)
        if not 0 <= energy < jerk:
            if fraction > minimum:
                fraction = minimum
                continue
            return None
        option = candidate(trial, baseline)
        if option is not None and clear(option[0], stations):
            poles, fit = option
            if refit_axes is None:
                break
            net = trial.reshape(blend.shape)
            coarse = _height_fit(tol * z[::3, ::3], tol, *refit_axes, tol * net)
            if (fit["max"] < stats["subcellMax"]
                    and all(coarse[key] < stats[key] for key in ("rms", "p99", "max"))
                    and _clear_refit(evaluator)):
                info = dict(stats, **coarse, projectedFraction=float(fraction), subcellMax=fit["max"])
                return select(layout.with_poles(poles).face(), info)
        blocked = trial if option is not None else None
        # Retry the jerk minimum before halving a rejected repair.
        fraction = minimum if fraction > minimum else fraction * .5
    else:
        return None

    # Keep each successful step as a fallback while refining it.
    turn = penalty is None and blocked is not None
    subcell = penalty is None and blocked is None and sample is not None and fit["p99"] > 0
    full_repair = penalty is not None and fraction == 1. and fit["p99"] > 0 and remaining >= 2
    if (turn or subcell or full_repair) and attempt + 1 < _POLISH_TRIALS:
        def surface_at(p):
            net = p.reshape(blend.shape)
            return layout.with_poles(_height_poles(x, y, layout, tol * net, offset))

        repair = None
        reference = fit
        if full_repair or subcell:
            # Protect the accepted step's tail as well as the blend's.
            miss = abs(A @ trial.reshape(blend.shape) @ B.T - z).ravel()
            limit = np.minimum(limit, np.maximum(fit["p99"] / tol, miss))
        if full_repair:
            # RMS may give back some of the gain over the blend to clear
            # the remaining reversal.
            blocked = trial
            reference = dict(fit, rms=stats["rms"])
            repair = partial(_repair_projection, trial, E, energy, weight, system)

        step = 2 * fraction if turn else fraction
        try:
            bounds = z.ravel() / limit, evaluate, row
            if subcell:
                # At half the grid pitch the quadratic interpolation
                # reserve is one quarter as large. Subdivide even inside
                # the band if an interior ray exceeds the training peak.
                band = 1. - stats.get("interpolationRms", 0.) / (4 * tol)
                levels = _subcell_bounds(x, y, u, v, trial.reshape(blend.shape), offset, tol,
                                         1., sample, bounds, refine=refine, band=band,
                                         refine_above=min(band, fit["max"] / tol))
                bounds = next(levels)
                heights, values, constraint = bounds
                p = None
                if np.any(abs(values(trial)[z.size:] - heights[z.size:]) > 1.):
                    # Project the free optimum to minimize the original
                    # fit and jerk cost under the enlarged set of bounds.
                    p = _project_with_contacts(free, heights, values, constraint, modes, seed)
            else:
                if turn and sample is not None:
                    bounds = _quarter_bounds(x, y, u, v, blend, offset, tol, step, sample, bounds, refine=refine)
                p = _correct_turns(surface_at, (np.ptp(x), np.ptp(y)), stations, tol, c, blocked, poles,
                                   *bounds, modes, evaluator, repair=repair)
        except (ValueError, np.linalg.LinAlgError):
            p = None

        # Each subcell fit must beat the ordinary step on all three
        # training errors and the original blend on jerk.
        def check(point, bounds):
            if point is None or not 0 <= point @ (E @ point) < (jerk if subcell else energy):
                return None
            corrected = candidate(point, reference)
            heights, values, _ = bounds
            if corrected is None:
                return None
            if heights.size > z.size and not np.all(abs(values(point)[z.size:] - heights[z.size:]) <= 1.):
                return None
            if clear(corrected[0], stations, stations[::2]):
                info = dict(stats, **corrected[1], projectedFraction=float(step))
                info["subcellCorrection" if subcell else "turnCorrection"] = True
                return select(layout.with_poles(corrected[0]).face(), info)

        picked = check(p, bounds)
        if picked is not None:
            # Allow two more solves only if the first correction still
            # misses a finer ray. Keep every existing bound and grade.
            if not subcell or attempt + 3 >= _POLISH_TRIALS:
                return picked
            try:
                finer = next(levels, None)
                if finer is None:
                    return picked
                heights, values, _ = finer
                start = len(bounds[0])
                if not np.any(abs(values(p)[start:] - heights[start:]) > 1.):
                    return picked

                def reuse(w):
                    return (free, modes) if w == weight else system(w)

                # The ray bounds here apply to absolute heights, so the
                # repair's origin is zero, unlike a turn correction.
                q = _repair_projection(np.zeros_like(c), E, jerk, weight, reuse, *finer, seed=seed)
            except (ValueError, np.linalg.LinAlgError):
                return picked
            refined = check(q, finer)
            return picked if refined is None else refined
    return select(layout.with_poles(poles).face(), dict(stats, **fit, projectedFraction=float(fraction)))


def _polish_elevated(face, x, y, z, tol, fit, *, select):
    """Try one richer basis when a passing fit cannot reach a uniform band.

    On its original basis the fair fit already trades squared residual
    against jerk. Elevate the same graph to the polish degree, increasing
    knot multiplicities with degree so the requested joins stay intact.
    Keep the original rays and protect each error above the original p99.
    """
    from OCP.BRep import BRep_Tool
    from OCP.gp import gp_Vec

    if min(fit["degree"]) >= 5:
        return None
    # Interpolate small height differences without the panel's datum.
    offset = z.mean()
    geom = BRep_Tool.Surface_s(face).Copy()
    geom.Translate(gp_Vec(0., 0., -offset))
    geom.IncreaseDegree(5, 5)
    nu, nv = geom.NbUPoles(), geom.NbVPoles()
    if nu > len(x) or nv > len(y) or (nu * nv)**2 * z.itemsize > sf._BASIS_CACHE_MAX_ENTRY:
        return None
    layout = sf.Surface.from_geom(geom)
    try:
        u, v = _axis(x, 5, layout.uknots), _axis(y, 5, layout.vknots)
    except np.linalg.LinAlgError:
        return None
    if u.rcond * v.rcond <= np.sqrt(np.finfo(float).eps):
        return None
    blend = layout.poles[..., 2] / tol
    E = layout.energy("jerk", np.ptp(x), np.ptp(y))
    return _polish_blend(x, y, (z - offset) / tol, tol, layout, u, v, blend, offset, E,
                         dict(fit, degreeElevated=True), select=select)


def _quarter_gap(targets):
    """Bound the local cubic's departure from the inner bilinear patch.

    Subtract the bilinear interpolant through the four inner quarters
    at all 16 stations. On the central square, split the remaining
    tensor cubic in half along each axis. Each piece lies in the convex
    hull of its Bernstein controls. This bounds the interpolant only,
    since a mesh can have a crease anywhere between samples.
    """
    # In coordinates on the central interval the stations are -1/2,
    # 0, 1, 3/2. The left half's first three cubic controls are f(0),
    # f(0) + f'(0)/6 and f(1/2) - f'(1/2)/6 in the Lagrange basis.
    # Reflect for the right half. The shared midpoint is the average
    # of the two controls beside it, so cannot increase the bound.
    left = np.array([[0, 36, 0, 0], [-6, 38, 6, -2], [-7, 32, 16, -5]])
    basis = np.vstack((left, left[::-1, ::-1])) / 36
    linear = np.array([[3, -1], [2, 0], [0, 2], [-1, 3]]) / 2
    cells = np.lib.stride_tricks.sliding_window_view(targets, (4, 4))[::3, ::3]
    gap = np.empty(cells.shape[:2])
    # Limit the temporary grids of 6 by 6 controls on large scans.
    rows = max(1, sf._BASIS_CACHE_MAX_ENTRY // (len(basis)**2 * gap.shape[1] * gap.itemsize))
    for start in range(0, len(gap), rows):
        z = cells[start:start + rows]
        z = z - z[..., 1:2, 1:2]
        residual = z - linear @ z[..., 1:3, 1:3] @ linear.T
        controls = basis @ residual @ basis.T
        gap[start:start + rows] = np.abs(controls).max(axis=(-2, -1))
    return gap


def _quarter_reserve(targets, *, edges=False, interior=False, split=False):
    """Estimate the half-pitch interpolation error from quarter stations.

    On a quadratic the error of linear interpolation at fraction t is
    proportional to t (1 - t). At either quarter it is three times the
    midpoint error on a half-width interval. Bilinear interpolation also
    reproduces the mixed term exactly. On a saddle the two pure terms
    can cancel inside a cell. With edges, take the largest mean square
    among the interior and each of the four edges before averaging cells.
    With interior, also check the four inner lines and estimate the
    central half-cell's bilinear error on the local tensor cubic.
    With split, include off-centre bends on that cubic as well.
    """
    interior = interior or split
    z = targets[::3, ::3]
    squared = 0.
    cells = 0.
    for i, u in ((1, .25), (2, .75)):
        edge = (1 - u) * z[:-1] + u * z[1:]
        for j, v in ((1, .25), (2, .75)):
            estimate = (1 - v) * edge[:, :-1] + v * edge[:, 1:]
            error = (targets[i::3, j::3] - estimate)**2
            squared += np.mean(error)
            if edges or interior:
                cells += error
    squared /= 4
    if edges or interior:
        def sides(a):
            if not interior:
                a = a[:, ::3]
            start, end = a[:-1:3], a[3::3]
            first = a[1::3] - (.75 * start + .25 * end)
            last = a[2::3] - (.25 * start + .75 * end)
            mean = (first**2 + last**2) / 2
            if interior:
                return np.maximum.reduce((mean[:, :-1:3], mean[:, 1::3],
                                          mean[:, 2::3], mean[:, 3::3]))
            return np.maximum(mean[:, :-1], mean[:, 1:])

        # Add only the excess so an inactive edge gives exactly the
        # original reserve and cannot trigger a duplicate solve.
        peak = np.maximum(sides(targets), sides(targets.T).T)
        if interior:
            # Cubic midpoint weights on [0, 1/4, 3/4, 1] are
            # [-1, 4, 4, -1] / 6. Subtract the four inner samples'
            # mean after applying both axes. The final /3 is below.
            def pairs(a):
                return (a[:-1:3] + a[3::3]) / 2, (a[1::3] + a[2::3]) / 2

            outer, inner = pairs(targets)
            corners, along_v = pairs(outer.T)
            along_u, middle = pairs(inner.T)
            gap = ((corners - middle) + 4 * ((middle - along_u) + (middle - along_v))) / 3
            peak = np.maximum(peak, gap.T**2)
            if split:
                peak = np.maximum(peak, (3 * _quarter_gap(targets))**2)
        squared += np.mean(np.maximum(peak - cells / 4, 0.))
    return np.sqrt(squared) / 3


def _refit_band(x, y, z, tol, offset, margin, layout, u, v, E, sample):
    """Resolve interpolation inside the cells without adding control points."""
    from . import classa

    try:
        qx, qy = (np.sort(np.r_[a, _subcell_axis(a)]) for a in (x, y))
        targets = (sample(qx, qy) - offset) / tol
    except ValueError:
        return  # A gap or indistinguishable rays. Keep the original result.
    targets[::3, ::3] = z
    a, b = _axis(qx, u.degree, u.knots), _axis(qy, v.degree, v.knots)
    if a.rcond * b.rcond <= np.sqrt(np.finfo(float).eps):
        return
    h = a.inverse @ targets @ b.inverse.T
    # The widest remaining gap is half a cell. Try the tightest
    # usable band first. Retain the earlier solves as fallbacks
    # even when the caller rejects a face on its full grade.
    coarse = margin / 4
    measured = _quarter_reserve(targets)
    reserves = (measured, coarse) if coarse < measured < 1 else (coarse,)
    envelope = _quarter_reserve(targets, edges=True)
    if reserves[0] < envelope < 1:
        reserves = (envelope, *reserves)
    interior = _quarter_reserve(targets, interior=True)
    if reserves[0] < interior < 1:
        reserves = (interior, *reserves)
    split = _quarter_reserve(targets, split=True)
    if reserves[0] < split < 1:
        reserves = (split, *reserves)
    for reserve in reserves:
        band = _within_band(a.B, b.B, targets, h, E, 1 - reserve)
        if band is None:
            continue
        peak = np.max(abs(a.B @ band @ b.B.T - targets))
        if not peak <= 1:
            continue

        patch = layout.with_poles(_height_poles(x, y, layout, tol * band, offset))
        ev = classa._BSplineFace.from_surface(patch, cache_grid=True)
        if not _clear_refit(ev):
            continue
        fit = _height_fit(tol * z, tol, u, v, tol * band)
        if fit["pass"]:
            fit.update(method="band", interpolationRms=float(reserve * tol),
                       subcellRefit=True, subcellMax=float(peak * tol))
            yield patch.face(), fit, partial(_polish_blend, qx, qy, targets, tol, layout, a, b,
                                             band, offset, E, fit, refit_axes=(u, v))


def _refair(x, y, z, tol, seams, *, polish=False, sample=None):
    """Yield faired candidates meeting the training tolerance on a regular grid.

    Reserve the RMS midpoint interpolation error estimated from the fitting
    samples alone. For a quadratic, the centre of a cell differs from the
    average of its corners by (second difference in x + that in y) / 8.
    Bisect quintic spans until the full comb passes or the data run out.
    A large interpolation reserve can force the spline to follow small
    ripples in the scan. After exhausting the ordinary polish candidates,
    retry the finest accurate layout with explicit subcell samples.
    """
    offset = z.mean()
    z = (z - offset) / tol
    laplace = np.diff(z, 2, axis=0)[:, 1:-1] + np.diff(z, 2, axis=1)[1:-1, :]
    margin = np.sqrt(np.mean(laplace**2)) / 8
    if margin >= 1:
        return
    sx, sy = np.ptp(x), np.ptp(y)
    # Start from the requested intervals. Refine the longer direction first
    # so a narrow strip does not get far more poles per mm across its width.
    retry = None
    breaks = [np.r_[a[0], c, a[-1]] for a, c in zip((x, y), seams)]
    while all(2 * (len(b) + 4) <= len(a) for a, b in zip((x, y), breaks)):
        axes = []
        for a, b in zip((x, y), breaks):
            knots = np.r_[np.zeros(5), (b - a[0]) / np.ptp(a), np.ones(5)]
            axes.append(_axis(a, 5, knots))
        u, v = axes
        if u.rcond * v.rcond <= np.sqrt(np.finfo(float).eps):
            break  # The preceding layout may still support a subcell refit.
        h = u.inverse @ z @ v.inverse.T
        layout = sf.Surface(np.zeros((*h.shape, 3)), 5, 5, uknots=u.knots, vknots=v.knots)
        E = layout.energy("jerk", sx, sy)
        band = _within_band(u.B, v.B, z, h, E, 1 - margin)
        if band is not None:
            face, fit = _face(x, y, tol * z, tol, layout, u, v, tol * band, offset)
            if fit["pass"]:
                if polish:
                    # Back off towards the smooth net until the caller's
                    # whole-face comb passes. Compare only training rays.
                    for i in range(1, _POLISH_TRIALS + 1):
                        fraction = 2. ** -i
                        trial = band + fraction * (h - band)
                        patch, stats = _face(x, y, tol * z, tol, layout, u, v, tol * trial, offset)
                        if stats["max"] < fit["max"] and stats["p99"] < fit["p99"]:
                            stats.update(method="band", interpolationRms=float(margin * tol),
                                         leastSquaresFraction=fraction)
                            # Only solve the constrained problem for a blend
                            # that has already passed the whole-face comb.
                            yield patch, stats, partial(_polish_blend, x, y, z, tol, layout, u, v,
                                                        trial, offset, E, stats)
                fit.update(method="band", interpolationRms=float(margin * tol))
                yield face, fit, None
                if polish and sample is not None:
                    retry = layout, u, v, E
        spans = [np.max(np.diff(b)) for b in breaks]
        for i, b in enumerate(breaks):
            if spans[i] > max(spans) / 2:
                breaks[i] = np.sort(np.r_[b, (b[1:] + b[:-1])/2])
    if retry is not None:
        yield from _refit_band(x, y, z, tol, offset, margin, *retry, sample)
