"""Fit one rectangular panel of a height scan, checked on analytic graphs.

Assumes a single smooth sheet filling the rectangle. Fit heights alone:
moving the in-plane poles could fold the sheet or pull its rim off the
requested window. A small control net limits ripple, then a penalty on
third derivatives damps curvature variation in the small-slope limit.
"""
import numpy as np

from . import surfacing as sf


def _bases(a):
    """One span up to quintic, then bisect quintic spans (C4 at knots).
    Keep two samples per pole for multi-span least squares."""
    t = (a - a[0]) / (a[-1] - a[0])
    n = 3
    while n <= min(6, len(a)) or 2 * n <= len(a):
        d = min(5, n - 1)
        B = sf.basis(n, d, False, t)
        yield n, d, B, np.linalg.pinv(B)
        n = n + 1 if n < 6 else 5 + 2 * (n - 5)


def _fair(z, u, v, h, sx, sy, tol):
    """Spend at most the least-squares residual energy on fairing.

    Weight the jerk term so the original net's penalty equals its squared
    residual. Hence even removing all jerk can at most double the squared
    residual. Keep the unpenalized net if the tail moves out of tolerance.
    """
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    nu, du, A, _ = u
    nv, dv, B, _ = v
    E = sf._energy(nu, nv, du, dv, False, False, "jerk", sx, sy)
    jerk = h.ravel() @ (E @ h.ravel())
    if jerk <= 0:
        return h
    weight = np.sum((A @ h @ B.T - z)**2) / jerk
    gram = sparse.kron(A.T @ A, B.T @ B, format="csr")
    p = spsolve(gram + weight * E, (A.T @ z @ B).ravel()).reshape(h.shape)
    return p if np.percentile(abs(A @ p @ B.T - z), 99) <= tol else h


def fit_panel(x, y, z, tol):
    """Return an OpenCascade face and axial errors in the input units.

    x and y increase along array axes 0 and 1. Parameters 0..1 map
    linearly to each coordinate range. Take the fewest poles that meet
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
    us, vs = list(_bases(x)), list(_bases(y))
    pairs = sorted(((u, v) for u in us for v in vs), key=lambda uv: uv[0][0] * uv[1][0])
    best, chosen = np.inf, None
    for u, v in pairs:
        if chosen is not None and best <= tol and u[0] * v[0] > chosen[2].size:
            break  # Same pole count: prefer the smaller tail error.
        h = u[3] @ z @ v[3].T
        p99 = np.percentile(abs(u[2] @ h @ v[2].T - z), 99)
        if p99 < best:
            best, chosen = p99, (u, v, h)
    if chosen is None:
        raise ValueError("no finite panel fit")

    u, v, h = chosen
    nu, du, A, _ = u
    nv, dv, B, _ = v
    sx, sy = np.ptp(x), np.ptp(y)
    if best <= tol:
        h = _fair(z, u, v, h, sx, sy, tol)
    px, py = x[0] + sx * sf._greville(nu, du), y[0] + sy * sf._greville(nv, dv)
    poles = np.stack(np.broadcast_arrays(px[:, None], py[None, :], h + offset), axis=-1)
    error = A @ h @ B.T - z
    p99 = float(np.percentile(abs(error), 99))
    return sf.Surface(poles, du, dv).face(), {
        "poles": [nu, nv], "degree": [du, dv], "rms": float(np.sqrt(np.mean(error**2))),
        "p99": p99, "max": float(abs(error).max()), "pass": bool(p99 <= tol)}
