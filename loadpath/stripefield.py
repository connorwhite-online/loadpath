"""Fair a panel using the reflected angle of parallel strip lights.

For phase theta the contours are the stripes. The vector grad theta is
normal to them and its length k is the angular frequency in radians/mm.
Its derivative is the covariant Hessian. In a tangent frame the squared
norm splits into |grad k|^2 and k^2 times the squared rate of turn of
the stripe direction. This stays meaningful as the frequency goes to
zero. Evaluate on the surface, without wrapping or tracing stripe lines.
Checked on a cylindrical section, a rippled graph and six Carrera scans.
"""
import numpy as np

from . import fairfit


def _unit(vector):
    x = np.asarray(vector, float)
    norm = np.linalg.norm(x)
    if x.shape != (3,) or not np.isfinite(norm) or not norm:
        raise ValueError("expected a finite nonzero direction")
    return x / norm


def _normal_projection(t, frame, ray):
    """Value, gradient and Hessian of n dot ray in the surface frame.

    The Weingarten equation gives dn = -B. A second derivative has
    tangential component -grad B and normal component -B squared.
    """
    n, e, f, b = frame
    a, p, q = n @ ray, e @ ray, f @ ray
    u, v, w = b.T
    h = np.stack((u*u + v*v, v*(u+w), v*v + w*w), 1)
    return (a[:, None], -b[:, :2] * p[:, None] - b[:, 1:] * q[:, None],
            -t[:, :3] * p[:, None] - t[:, 1:] * q[:, None] - h * a[:, None])


def _sym(a, b):
    """Sum of the two outer products, upper triangle."""
    return np.stack((2*a[:, 0]*b[:, 0], a[:, 0]*b[:, 1] + a[:, 1]*b[:, 0],
                     2*a[:, 1]*b[:, 1]), 1)


def _phase(view, across):
    """Derivatives of atan2(y, x), with denominators factored out.

    x and y are components of 2 (n dot view) n - view in the plane
    perpendicular to the light strips. Differentiate on either side of
    the phase cut identically. No conjugation, for complex-step slopes.
    """
    a, da, dda = view
    b, db, ddb = across
    x, y = 2*a*a - 1, 2*a*b
    dx, dy = 4*a*da, 2*(b*da + a*db)
    ddx = 4*a*dda + 2*_sym(da, da)
    ddy = 2*(b*dda + a*ddb + _sym(da, db))
    m = x*x + y*y
    g = x*dy - y*dx
    return g, m*(x*ddy - y*ddx) - _sym(g, x*dx + y*dy), m


class Field:
    """Optional term for fairfit.fair_fit, with orthographic strip lights.

    View points from the surface toward the observer. Angles in degrees
    run from camera right toward camera up, along the strips. Both sides
    are evaluated locally, with no visibility or occlusion test.
    """

    def __init__(self, strength=1., angles=(35., 125.), view=(0., 0., 1.), right=(1., 0., 0.)):
        self.strength = float(strength)
        self.view = _unit(view)
        up = _unit(np.cross(self.view, _unit(right)))
        right = np.cross(up, self.view)
        theta = np.radians(np.asarray(angles, float))
        if theta.ndim != 1 or not len(theta) or not np.isfinite(theta).all():
            raise ValueError("expected finite light angles in degrees")
        if not np.isfinite(self.strength) or self.strength < 0:
            raise ValueError("expected a finite nonnegative highlight strength")
        self.across = np.cos(theta[:, None])*up - np.sin(theta[:, None])*right

    def residual(self, t, frame):
        view = _normal_projection(t, frame, self.view)
        # Weight the Hessian by m². Lights parallel to the reflection
        # have undefined phase and contribute zero. The scale makes two
        # crossed lights agree with |grad B| for a nearly flat mirror.
        scale = np.sqrt(self.strength / (2 * len(self.across)))
        return np.hstack([_phase(view, _normal_projection(t, frame, axis))[1]
                          * [scale, np.sqrt(2)*scale, scale] for axis in self.across])


def metrics(surface, n=65, angle=35.):
    """Area RMS of unweighted phase Hessian and its two components, rad/mm².

    Sample cell centres independently from fitting quadrature. Exclude
    only singular phase directions. Return their excluded area fraction.
    """
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("expected at least two samples per direction")
    u = (np.arange(n) + .5) / n
    d = np.stack([surface.derivative(u, u, a, b).reshape(-1, 3) for a, b in fairfit._DERIVS], 1)
    t, area, frame = fairfit._Exact.tensor(d, frame=True)
    field = Field(angles=[angle])
    g, h, m = _phase(_normal_projection(t, frame, field.view),
                     _normal_projection(t, frame, field.across[0]))
    ok = m[:, 0] > np.finfo(float).eps
    if not np.isfinite(area).all() or not ok.any():
        raise ValueError("degenerate surface or singular reflected phase")
    h = h[ok] / m[ok]**2
    k = np.linalg.norm(g[ok], axis=1)
    p, q = (g[ok] / np.where(k > 0, k, 1.)[:, None]).T
    # Parallel and orthogonal projections of the two columns of H.
    # At a stationary point no direction exists, assign all to spacing.
    total = (h*h) @ [1., 2., 1.]
    direction = (q*h[:, 0]-p*h[:, 1])**2 + (q*h[:, 1]-p*h[:, 2])**2
    def rms(sq):
        return float(np.sqrt(np.average(np.maximum(sq, 0.), weights=area[ok])))
    return dict(fieldRms=rms(total), spacingRms=rms(total-direction), directionRms=rms(direction),
                excludedArea=float(area[~ok].sum()/area.sum()))
