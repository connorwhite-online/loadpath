"""Fair a panel using the reflected angle of parallel strip lights.

For phase theta the contours are the stripes. The vector grad theta is
normal to them and its length k is the angular frequency in radians/mm.
Its derivative is the covariant Hessian. In a tangent frame the squared
norm splits into |grad k|^2 and k^2 times the squared rate of turn of
the stripe direction. This stays meaningful as the frequency goes to
zero. Evaluate on the surface, without wrapping or tracing stripe lines.
Checked on a cylindrical section, a stationary phase on a cubic graph,
partly singular light directions and six reopened Carrera scans.
"""
import numpy as np

from . import fairfit


def _unit(vector):
    x = np.asarray(vector, float)
    norm = np.linalg.norm(x)
    if x.shape != (3,) or not np.isfinite(norm) or not norm:
        raise ValueError("expected a finite nonzero direction")
    return x / norm


def _shape_square(b):
    u, v, w = b.T
    vv = v*v
    return np.stack((u*u + vv, v*(u+w), vv + w*w)).T


def _normal_projection(t, frame, ray, square=None):
    """Value, gradient and Hessian of n dot ray in the surface frame.

    The Weingarten equation gives dn = -B. A second derivative has
    tangential component -grad B and normal component -B squared.
    """
    n, e, f, b = frame
    a, p, q = n @ ray, e @ ray, f @ ray
    if square is None:
        square = _shape_square(b)
    return (a[:, None], -b[:, :2] * p[:, None] - b[:, 1:] * q[:, None],
            -t[:, :3] * p[:, None] - t[:, 1:] * q[:, None] - square * a[:, None])


def _sym(a, b):
    """Sum of the two outer products, upper triangle."""
    return np.stack((2*a[:, 0]*b[:, 0], a[:, 0]*b[:, 1] + a[:, 1]*b[:, 0],
                     2*a[:, 1]*b[:, 1])).T


def _view_terms(view):
    """Reflected component along the view, independent of strip angle."""
    a, da, dda = view
    x = 2*a*a - 1
    dx = 4*a*da
    ddx = 4*a*dda + 2*_sym(da, da)
    return x, dx, ddx


def _phase(view, across, terms=None):
    """Derivatives of atan2(y, x), with denominators factored out.

    x and y are components of 2 (n dot view) n - view in the plane
    perpendicular to the light strips. Differentiate on either side of
    the phase cut identically. No conjugation, for complex-step slopes.
    """
    a, da, dda = view
    b, db, ddb = across
    x, dx, ddx = _view_terms(view) if terms is None else terms
    y = 2*a*b
    dy = 2*(b*da + a*db)
    ddy = 2*(b*dda + a*ddb + _sym(da, db))
    m = x*x + y*y
    h = m*(x*ddy - y*ddx)
    del ddy  # Drop the three columns before forming the gradient products.
    g = x*dy - y*dx
    return g, h - _sym(g, x*dx + y*dy), m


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

    def _per_light(self, t, frame, measure):
        # Share only within this frame. Each complex step changes the
        # derivatives, and different cage chunks may run concurrently.
        # Keep each derivative component contiguous across samples for
        # the broadcasts in _normal_projection and _phase. Leave the
        # three frame vectors in their original order for dot products.
        t = np.asfortranarray(t)
        frame = (*frame[:3], np.asfortranarray(frame[3]))
        square = _shape_square(frame[3])
        view = _normal_projection(t, frame, self.view, square)
        terms = _view_terms(view)

        # Reduce one light at a time so the temporary phase arrays do
        # not accumulate when the field has many directions.
        def evaluate(axis):
            across = _normal_projection(t, frame, axis, square)
            return measure(*_phase(view, across, terms))

        return [evaluate(axis) for axis in self.across]

    def _weights(self):
        # Weight the Hessian by m². Lights parallel to the reflection
        # have undefined phase and contribute zero. The scale makes two
        # crossed lights agree with |grad B| for a nearly flat mirror.
        scale = np.sqrt(self.strength / (2 * len(self.across)))
        return np.array([scale, np.sqrt(2)*scale, scale])

    def residual(self, t, frame):
        weights = self._weights()
        return np.hstack(self._per_light(t, frame, lambda g, h, m: h * weights))

    def _fixed_frame_partials(self, frame, B, dB, dt, out):
        """Differentiate the stripe Hessian through B and its gradient t.

        On the unit sphere of normals, _phase gives g and K scaled by m
        and m² respectively. Pull back along the normal map (dn = -B).
        The weighted surface Hessian is B K B - m (t contracted with g).
        At fixed slopes only B and t change. Never divide by m, even for
        singular reflections. Checked against direct complex steps.
        """
        n, e, f = frame

        def sphere(ray):
            # Hessian of a linear function on the sphere is -value * I.
            value = (n @ ray)[:, None]
            return value, np.column_stack((e @ ray, f @ ray)), -value * [1., 0., 1.]

        view = sphere(self.view)
        terms = _view_terms(view)
        weights = self._weights()
        u, v, w = B
        for i, axis in enumerate(self.across):
            g, K, m = _phase(view, sphere(axis), terms)
            rows = out[3*i:3*i+3]
            gx, gy = (-m*g).T
            rows[:] = gx*dt[:3] + gy*dt[1:]
            # Add dB K B and its transpose in packed symmetric order.
            # Only xx, xy and yy affect B.
            a, b, c = K.T
            m00, m01 = a*u + b*v, a*v + b*w
            m10, m11 = b*u + c*v, b*v + c*w
            rows[0, :3] += 2*(m00*dB[0] + m10*dB[1])
            rows[1, :3] += m01*dB[0] + (m00+m11)*dB[1] + m10*dB[2]
            rows[2, :3] += 2*(m01*dB[1] + m11*dB[2])
            rows *= weights[:, None, None]

    def metrics(self, surface, n=65):
        """Phase Hessian RMS and sampled peak (rad/mm²) in light order, independent of strength.

        Sample the surface once at n × n cell centres. Each light excludes
        only its own singular phase directions from its area averages.
        """
        if not isinstance(n, (int, np.integer)) or n < 2:
            raise ValueError("expected at least two samples per direction")
        u = (np.arange(n) + .5) / n
        d = np.stack([surface.derivative(u, u, a, b).reshape(-1, 3) for a, b in fairfit._DERIVS], 1)
        t, area, frame = fairfit._Exact.tensor(d, frame=True)
        del d  # Release the sampled jets before evaluating the lights.
        return self._per_light(t, frame, lambda g, h, m: _metrics(area, g, h, m))


def metrics(surface, n=65, angle=35.):
    """Area RMS of unweighted phase Hessian and its two components, rad/mm².

    Sample cell centres independently from fitting quadrature. Exclude
    only singular phase directions. Return their excluded area fraction.
    """
    return Field(angles=[angle]).metrics(surface, n)[0]


def _metrics(area, g, h, m):
    ok = m[:, 0] > np.finfo(float).eps
    if not np.isfinite(area).all() or not ok.any():
        raise ValueError("degenerate surface or singular reflected phase")
    # Most lights have a defined phase at every sample. Only gather
    # rows when a light loses area, once for all three RMS measures.
    excluded = 0.
    if not ok.all():
        excluded = float(area[~ok].sum()/area.sum())
        area, g, h, m = area[ok], g[ok], h[ok], m[ok]
    # Keep the three Hessian columns together for the row-wise norm
    # below, independent of whether boolean indexing copied the rows.
    h = np.divide(h, m**2, order="C")
    k = np.linalg.norm(g, axis=1)
    p, q = (g / np.where(k > 0, k, 1.)[:, None]).T
    # Parallel and orthogonal projections of the two columns of H.
    # At a stationary point no direction exists, assign all to spacing.
    total = (h*h) @ [1., 2., 1.]
    direction = (q*h[:, 0]-p*h[:, 1])**2 + (q*h[:, 1]-p*h[:, 2])**2
    def rms(sq):
        return float(np.sqrt(np.average(np.maximum(sq, 0.), weights=area)))
    return dict(fieldRms=rms(total), fieldPeak=float(np.sqrt(total.max())),
                spacingRms=rms(total-direction), directionRms=rms(direction),
                excludedArea=excluded)
