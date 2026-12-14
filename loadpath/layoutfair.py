"""Fair a curved spline layout in its starting metric, including overhangs.

Sample a light field at infinity in orthographic views. For phase
f = 2(N.V)(N.L) - V.L, the gradient points across reflected stripes
and its length gives their frequency. The covariant Hessian measures
changes in both. Use three-point differences in the tangent frame of
the input face and integrate over physical area. The sparse adjoint
propagates to all three coordinates of each free pole, with no dense
pole-by-pole matrix. The outside rows preserve existing boundary jets.

Use this on untrimmed open rectangles with known UV correspondences
as in subdlayout.lay_on. Checked on a plane and a rational cylinder,
by directional differences and on the six-face CarConcept layout.
"""
import numpy as np
from scipy import sparse


def _lights(rotation):
    # Two orthogonal stripe families seen head on and from two 45 degree
    # oblique views. Rotate the entire rig for independent inspection.
    if not np.isscalar(rotation) or not np.isfinite(rotation):
        raise ValueError("expected a finite rotation in radians")
    a = rotation + np.arange(2) * (np.pi / 2)
    axes = np.stack((np.cos(a), np.sin(a), np.zeros(2)), axis=1)
    views = np.vstack(([0, 0, 1], (axes + [0, 0, 1]) / np.sqrt(2)))
    return np.repeat(views, 2, axis=0).T, np.tile(axes, (3, 1)).T


def _grid(s, axis, count):
    br = s.breaks(axis)
    x = np.r_[np.linspace(br[:-1], br[1:], count, endpoint=False).T.ravel(), br[-1]]
    a, b = np.diff(x)[:-1], np.diff(x)[1:]
    # Lagrange derivatives at each interior station on a nonuniform grid.
    def rows(l, m, r):
        return sparse.diags((l, m, r), (0, 1, 2), shape=(len(a), len(x)))
    return (x, (a+b)/2, rows(0*a, np.ones_like(a), 0*a),
            rows(-b/(a*(a+b)), (b-a)/(a*b), a/(b*(a+b))),
            rows(2/(a*(a+b)), -2/(a*b), 2/(b*(a+b))))


def _dot(x, y):
    return np.einsum('ij,ij->i', x, y)


def _scale(x, A):
    return A.multiply(x[:, None]).tocsr()


def _metric(s, density):
    if not isinstance(density, (int, np.integer)) or density < 2 or s.uperiodic or s.vperiodic:
        raise ValueError('expected an open rectangle and at least two intervals per span')
    u, wu, I, U, UU = _grid(s, 'u', density)
    v, wv, J, V, VV = _grid(s, 'v', density)
    du, dv, duu, duv, dvv = (sparse.kron(a, b, format='csr') for a, b in
                              [(U, J), (I, V), (UU, J), (U, V), (I, VV)])
    X = s(u, v).reshape(-1, 3)
    X = X - X.mean(0)
    a, b = du @ X, dv @ X
    E, F = _dot(a, a), _dot(a, b)
    cross = np.cross(a, b)
    area = np.linalg.norm(cross, axis=1)
    if not np.all(area > 0):
        raise ValueError('singular reference grid')
    # Tangent frame e1=a/|a|, e2=N x e1. Express e1,e2 in the (a,b) basis.
    t = 1/np.sqrt(E)
    q = np.sqrt(E)/area
    p = -F/E*q
    gx, gy = _scale(t, du), _scale(p, du) + _scale(q, dv)

    def cov(D):
        # Remove the tangential acceleration of the parameter curves.
        y = D @ X
        return D - _scale(t*_dot(a, y), gx) - _scale(p*_dot(a, y)+q*_dot(b, y), gy)

    A, B, C = map(cov, (duu, duv, dvv))
    h = sparse.vstack([_scale(t*t, A), _scale(t*p, A) + _scale(t*q, B),
                       _scale(p*p, A) + _scale(2*p*q, B) + _scale(q*q, C)], format='csr')
    weights = np.outer(wu, wv).ravel()*area
    return (u, v), (gx, gy), h, weights/weights.sum()


class _Field:
    def __init__(self, s, density, rotation):
        (u, v), self.g, self.h, self.w = _metric(s, density)
        x, y = np.meshgrid(u, v, indexing='ij')
        self.du, self.dv = [s.rows(x, y, *d) for d in [(1, 0), (0, 1)]]
        self.views, self.lights = _lights(rotation)

    def evaluate(self, poles, delta=None):
        a, b = self.du @ poles, self.dv @ poles
        cross = np.cross(a, b)
        area = np.linalg.norm(cross, axis=1, keepdims=True)
        if not np.all(area > 0):
            raise ValueError('undefined normal on evaluation grid')
        n = cross / area
        u, v = n @ self.views, n @ self.lights
        phase = 2*u*v
        # Constant phase has zero Hessian. Subtract it before differencing.
        phase -= phase[0].copy()
        xx, xy, yy = np.split(self.h @ phase, 3)
        energy = xx**2 + 2*xy**2 + yy**2
        if delta is None:
            x, y = (D @ phase for D in self.g)
            length = x*x + y*y
            # Direction is undefined at a stationary point. Reject slopes
            # indistinguishable from cancellation in the two stencils.
            bound = (abs(self.g[0]) + abs(self.g[1])) @ np.abs(phase)
            reliable = length > (np.finfo(float).eps * 6 * bound)**2
            turn = np.divide((x*xy-y*xx)**2+(x*yy-y*xy)**2, length,
                             out=np.zeros_like(length), where=reliable)
            def rms(z):
                return float(np.sqrt(self.w @ z.mean(1)))
            return dict(direction=rms(turn), spacing=rms(np.maximum(0, energy-turn)),
                        combined=rms(energy), mean=float(self.w @ np.sqrt(energy).mean(1)))

        mag = np.sqrt(delta**2 + energy)
        w = self.w[:, None] / len(self.views.T)
        loss = np.sum(w*(mag-delta))
        k = w / mag
        df = self.h.T @ np.vstack([k*xx, 2*k*xy, k*yy])
        df[0] -= df.sum(0)
        dn = 2*((df*v) @ self.views.T + (df*u) @ self.lights.T)
        dc = (dn - n*_dot(n, dn)[:, None])/area
        return loss, self.du.T @ np.cross(b, dc) + self.dv.T @ np.cross(dc, a)


def measure(s, *, reference=None, density=3, rotation=0.):
    """Return area-averaged Hessian length and RMS components in mm^-2.

    Supply the same reference surface (and parametrization) to both calls.
    The finite differences exclude the outermost station on each boundary.
    """
    ref = s if reference is None else reference
    if (s.uperiodic or s.vperiodic or s.udeg != ref.udeg or s.vdeg != ref.vdeg or
            not np.array_equal(s.uknots, ref.uknots) or not np.array_equal(s.vknots, ref.vknots)
            or not np.array_equal(s.weights, ref.weights)):
        raise ValueError('matching spline bases required')
    return _Field(ref, density, rotation).evaluate(s.poles.reshape(-1, 3))


def _preserve_frames(s, proposed):
    """Freeze the controls supporting a sampled reversal and recheck.

    The derivative of an open spline is local. A difficult corner should
    not prevent smoothing the rest of the face. For each newly affected
    sample, restore all poles influencing either tangent there. This ends
    in finitely many steps since every pass pins more controls.
    """
    from .surfaceedit import _span_grid
    u, v = (_span_grid(s.breaks(axis), 2*degree) for axis, degree in
            (("u", s.udeg), ("v", s.vdeg)))

    def normals(surface):
        return np.cross(surface.derivative(u, v, 1, 0), surface.derivative(u, v, 0, 1))

    base = normals(s)
    regular = np.any(base != 0, axis=2)
    fixed = np.zeros(s.poles.shape[:2], bool)
    while True:
        bad = regular & (np.sum(base*normals(proposed), axis=2) <= 0)
        if not bad.any():
            return proposed, int(fixed.sum())
        i, j = np.nonzero(bad)
        previous = fixed.sum()
        for order in ((1, 0), (0, 1)):
            rows = s.rows(u[i], v[j], *order)
            fixed.ravel()[rows.indices] = True
        if fixed.sum() == previous:
            return s, fixed.size
        poles = proposed.poles.copy()
        poles[fixed] = s.poles[fixed]
        proposed = s.with_poles(poles)


def fair(s, points, uv, *, tolerance=.5, density=2, maxiter=50, hold=3):
    """Return a faired layout surface using sampled covariant phase Hessians.

    A smooth L1 loss on the Hessian norm limits the influence of
    isolated sharp lips. The starting net supplies the metric. Use
    measure with a denser probe grid and different rig afterwards.
    Check the joins, orientation and reopened shape independently.

    Use corresponding source samples and normalized UV. Three fixed rows
    preserve position and both derivatives along each edge. The soft term
    is mean squared error plus squared excess beyond tolerance. The
    control movement penalty also anchors unsupported regions. Restore
    controls near sampled tangent reversals. This is a finite grid check,
    not a proof of regularity between stations.
    """
    from scipy.optimize import minimize

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('expected positive tolerance in mm')
    if not isinstance(hold, (int, np.integer)) or hold < 1 or 2*hold >= min(s.poles.shape[:2]):
        raise ValueError('leave at least one boundary row and one free control')
    if not isinstance(maxiter, (int, np.integer)) or maxiter < 1:
        raise ValueError('expected positive maxiter')
    uv, points = np.asarray(uv, float), np.asarray(points, float)
    if (uv.ndim != 2 or uv.shape[1] != 2 or not len(uv) or points.shape != (len(uv), 3)
            or not ((uv >= 0) & (uv <= 1)).all() or not np.isfinite(points).all()):
        raise ValueError("expected one normalized UV pair per finite XYZ sample")
    op = _Field(s, density, 0.)
    B = s.rows(*uv.T)
    offset = B @ s.poles.reshape(-1, 3) - points
    P = s.poles.reshape(-1, 3)
    free = np.zeros(s.poles.shape[:2], bool)
    free[hold:-hold, hold:-hold] = True
    free = free.ravel()
    B = B[:, free]
    delta = op.evaluate(P)['mean']
    scale = op.evaluate(P, delta)[0] if delta else 0.
    unit = tolerance**2

    def objective(x):
        shift = x.reshape(-1, 3)
        p = P.copy()
        p[free] += shift
        e, g = op.evaluate(p, delta)
        error = offset + B @ shift
        r = np.linalg.norm(error, axis=1)
        excess = np.maximum(0, r-tolerance)
        mass = 1 + excess/np.maximum(tolerance, r)
        cost = np.mean(r*r+excess*excess) + np.sum(shift*shift)/len(P)
        grad = B.T @ (error*mass[:, None])/len(error) + shift/len(P)
        return e/scale + cost/unit, (g[free]/scale + 2*grad/unit).ravel()

    x = np.zeros(3*free.sum())
    out = P.copy()
    count, converged = 0, True
    if scale > 0:
        sol = minimize(objective, x, jac=True, method='L-BFGS-B', options={'maxiter': maxiter})
        count, converged = int(sol.nit), bool(sol.success)
        if sol.fun < objective(x)[0]:
            out[free] += sol.x.reshape(-1, 3)
    result, fixed = _preserve_frames(s, s.with_poles(out.reshape(s.poles.shape)))
    if fixed:
        converged = False
        # Restoring some poles changes the trial. Reject it if the total
        # objective no longer improves, even when the geometry is valid.
        step = (result.poles.reshape(-1, 3) - P)[free].ravel()
        if objective(step)[0] >= objective(x)[0]:
            result = s.with_poles(s.poles.copy())
    out = result.poles.reshape(-1, 3)
    if hasattr(s, "sample_uv"):
        result.sample_uv = s.sample_uv.copy()
    return result, dict(
        iterations=count, converged=converged, tolerance=tolerance, protectedPoles=fixed,
        maxPoleMove=float(np.max(np.linalg.norm(out-P, axis=1))))
