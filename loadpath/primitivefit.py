"""Snap an untrimmed, regular panel to a simpler exact NURBS surface.

Assume the parameter lines follow the generating curves. Check *movement*
at corresponding UV points on a grid augmented inside every knot interval,
including boundaries. This is a sampled limit relative to the fitted face,
not a continuous bound or a bound on the noisy mesh. Tested on the
generated remote top, rational conics, an extrusion and Porsche bodywork.
"""
import numpy as np

from . import families, surfacing as S


def _normal(face, u, v):
    return np.cross(face.derivative(u, v, 1, 0), face.derivative(u, v, 0, 1))


def _section(face, axis, t):
    """Basis for a fitted profile. Preserve separable rational weights."""
    knots, degree, _ = face._axis(axis)
    B = S._axis_basis(knots, degree, False, t)
    w = None
    if face.weights is not None:
        w = face.weights.mean(1 if axis == "u" else 0)
        B *= w
        B /= B.sum(1, keepdims=True)
    return knots, degree, B, w


def _turns(points, source=None, v=None):
    """Fit parallel orbits, then a line or a circular arc in the meridian."""
    # U curves of a revolution lie in planes with one normal. Their
    # projections perpendicular to that normal share a centre, even
    # when each orbit has a different radius. Eliminate radius per row
    # by subtracting its mean squared distance equation.
    origin = points.mean(axis=(0, 1))
    p = points - origin
    dp = p - p.mean(axis=0)
    axis = np.linalg.svd(dp.reshape(-1, 3), full_matrices=False)[2][-1]
    x, y = families._frame(axis)
    planar = p @ np.column_stack((x, y))
    sq = np.sum(planar**2, axis=-1)
    centre, _, rank, _ = np.linalg.lstsq(
        2 * (planar - planar.mean(axis=0)).reshape(-1, 2),
        (sq - sq.mean(axis=0)).ravel(), rcond=None)
    if rank < 2:
        return
    radial = planar - centre
    angle = np.unwrap(np.arctan2(radial[:, :, 1], radial[:, :, 0]), axis=0)
    sweep = (angle[-1] - angle[0]).mean()
    # Roundoff just above a quadrant can change the number of arc spans.
    quadrant = np.rint(sweep / (np.pi/2)) * (np.pi/2)
    if abs(sweep - quadrant) <= 16*np.finfo(float).eps*abs(sweep):
        sweep = quadrant
    if not 0 < abs(sweep) <= 2*np.pi:
        return
    start = radial[0].mean(axis=0)
    if not np.linalg.norm(start):
        return
    d = S._direction(start @ np.array([x, y]))
    origin = origin + centre[0]*x + centre[1]*y
    h = (p @ axis).mean(axis=0)
    r = np.linalg.norm(radial, axis=-1).mean(axis=0)
    ends = h[[0, -1]]

    def turn(profile):
        out = S.revolve(profile, origin, axis, sweep)
        # Existing quadratic arcs can occupy unequal knot intervals.
        if (source is not None and source.weights is not None and source.udeg == out.udeg
                and np.array_equal(np.diff(source.uknots) == 0, np.diff(out.uknots) == 0)):
            return S.Surface(out.poles, out.udeg, out.vdeg, uknots=source.uknots,
                             vknots=out.vknots, weights=out.weights)
        return out

    from OCP.Precision import Precision
    if np.ptp(ends) > Precision.Confusion_s():
        for kind, radius in [('cylinder', np.full(2, r.mean())),
                             ('cone', np.polyval(np.polyfit(h, r, 1), ends))]:
            if np.min(radius) > 0:
                line = origin + ends[:, None]*axis + radius[:, None]*d
                if source is not None and source.weights is not None and source.vdeg > 1:
                    # A straight ruling need not run at constant speed.
                    k, degree, B, w = _section(source, 'v', v)
                    g = np.linalg.lstsq(B, (h - ends[0])/(ends[1] - ends[0]), rcond=None)[0]
                    profile = S.Curve(line[0] + g[:, None]*(line[1] - line[0]), degree, knots=k, weights=w)
                else:
                    profile = S.Curve(line, 1)
                yield kind, turn(profile)

    # The meridian of a sphere has its centre on the rotation axis.
    # Moving the centre off-axis gives a constant-radius toroidal sweep.
    h0, intercept = np.linalg.lstsq(np.c_[2*h, np.ones_like(h)], r*r + h*h, rcond=None)[0]
    for kind, (r0, z0), radius in [('sphere', (0., h0), np.sqrt(max(0., intercept + h0*h0))),
                                   ('torus', *families._circle(np.c_[r, h]))]:
        if not radius > 0 or (kind == 'torus' and r0 <= radius):
            continue
        a = np.unwrap(np.arctan2(h - z0, r - r0))
        if Precision.Confusion_s() / radius < abs(a[-1] - a[0]) <= 2*np.pi:
            profile = S.arc(origin + d*r0 + axis*z0, radius, d, axis, a[0], a[-1] - a[0])
            yield kind, turn(profile)


def _developable(points, u, face, swapped):
    """An arbitrary B-spline section swept along one fixed direction."""
    k, degree, B, w = _section(face, 'v' if swapped else 'u', u)
    weights = None if w is None else np.repeat(w[:, None], 2, axis=1)
    profile = np.linalg.lstsq(B, points.mean(axis=1), rcond=None)[0]
    offsets = points.mean(axis=0)[[0, -1]] - points.mean(axis=(0, 1))
    yield 'extrusion', S.Surface(profile[:, None] + offsets, degree, 1, uknots=k, weights=weights)

    # A generalized cone has homothetic end sections. Require the same
    # sign of scale so that the apex cannot lie inside the panel.
    first = points[:, 0] - points[:, 0].mean(axis=0)
    last = points[:, -1] - points[:, -1].mean(axis=0)
    den = np.sum(first**2)
    scale = np.sum(first*last)/den if den else 0.
    if scale > 0:
        section = (first + scale*last)/(1 + scale**2)
        poles = np.linalg.lstsq(B, section, rcond=None)[0]
        ends = poles[:, None] * np.array([1., scale])[:, None] + points[:, [0, -1]].mean(axis=0)
        yield 'generalizedCone', S.Surface(ends, degree, 1, uknots=k, weights=weights)

    # A tangent developable C(u) + (a+b*v) C'(u). With end difference
    # D=b*C', the starting derivative is (D+a*D')/b. Solve those two
    # scalars, then solve for a polynomial C so its derivative lives in
    # the same basis after elevation. Stay on one side of the cuspidal edge.
    if degree < 2:
        return
    bezier = S.basis(degree+1, degree, False, u)
    deriv = S.basis(degree+1, degree, False, u, 1)
    delta = points[:, -1] - points[:, 0]
    fit = np.linalg.lstsq(bezier, np.column_stack((points[:, 0], delta)), rcond=None)[0]
    first_d, delta_d = np.hsplit(deriv @ fit, 2)
    (b, a), _, rank, _ = np.linalg.lstsq(
        np.column_stack((first_d.ravel(), -delta_d.ravel())), delta.ravel(), rcond=None)
    if rank == 2 and a*(a+b) > 0:
        design = np.vstack((bezier + a*deriv, bezier + (a+b)*deriv))
        curve = np.linalg.lstsq(design, np.vstack((points[:, 0], points[:, -1])), rcond=None)[0]
        tangent = np.linalg.lstsq(bezier, deriv @ curve, rcond=None)[0]
        ends = curve[:, None] + tangent[:, None]*np.array([a, a+b])[:, None]
        yield 'tangentDevelopable', S.Surface(ends, degree, 1)


def _plane(face, points, midrange=False):
    plane = families.fit_plane(points.reshape(-1, 3))
    if midrange:
        # Place the plane midway between extremes to minimise the
        # largest sampled displacement at this least-squares attitude.
        h = (points - plane.p["c"]) @ plane.p["n"]
        plane.p["c"] += (h.min() + h.max())/2 * plane.p["n"]
    poles = plane.closest(face.poles.reshape(-1, 3)).reshape(face.poles.shape)
    return face.with_poles(poles)


def _orient(s, swapped):
    if not swapped:
        return s
    return S.Surface(s.poles.swapaxes(0, 1), s.vdeg, s.udeg, uknots=s.vknots, vknots=s.uknots,
                     weights=None if s.weights is None else s.weights.T)


def _candidates(face, points, u, v):
    yield 'plane', _plane(face, points)
    directions = [(False, points, u), (True, points.swapaxes(0, 1), v)]
    for swapped, p, _ in directions:
        for kind, candidate in _turns(p, _orient(face, swapped), u if swapped else v):
            yield kind, _orient(candidate, swapped)
    for swapped, p, t in directions:
        for kind, candidate in _developable(p, t, face, swapped):
            yield kind, _orient(candidate, swapped)


def snap_panel(surface, tolerance=.5, *, samples=33):
    """Return (surface, report). Keep the original object on rejection.

    Try a plane first, then circular cylinders, cones, spheres, ring tori
    and ruled developables (extrusions, generalized cones and polynomial
    tangent sweeps) in both parameter directions. Preserve the
    orientation of the Jacobian at every check point. Recheck joins after
    snapping. A freeform report means no tested replacement qualified.
    """
    if surface.uperiodic or surface.vperiodic:
        raise ValueError("snap_panel needs an open, untrimmed panel")
    if not np.isfinite(tolerance) or tolerance <= 0 or not isinstance(samples, int) or samples < 3:
        raise ValueError("expected a positive finite tolerance and at least three samples")
    u = v = np.linspace(0, 1, samples)
    points = surface(u, v)

    def stations(axis, degree):
        k = surface.breaks(axis)
        return np.unique(np.r_[np.linspace(0, 1, 2*samples-1),
                               np.linspace(k[:-1], k[1:], degree+1).ravel()])

    a, b = stations('u', surface.udeg), stations('v', surface.vdeg)
    ref = surface(a, b)
    normal = _normal(surface, a, b)
    trials = {}
    for kind, candidate in _candidates(surface, points, u, v):
        miss = np.linalg.norm(candidate(a, b) - ref, axis=2)
        peak = float(miss.max())
        trials[kind] = min(peak, trials.get(kind, np.inf))
        if peak <= tolerance and np.all(np.sum(normal * _normal(candidate, a, b), axis=2) > 0):
            return candidate, dict(kind=kind, maxMove=peak, rmsMove=float(np.mean(miss**2)**.5), trials=trials)
    return surface, dict(kind="freeform", maxMove=0., rmsMove=0., trials=trials)


def snap_strip(left, centre, right, tolerance=.5, *, axis="u"):
    """Snap the middle face of a smooth, consistently oriented open strip.

    Adjacent edges run from the high parameter of one face to the low
    parameter of the next. Preserve both outer jets. Return the original
    strip if no primitive fits. A failed join raises before any surface
    is replaced. Checked on a crowned strip with two curved shoulders.
    """
    from . import surfaceedit as edit
    from .primitiveblend import reblend

    if axis not in ("u", "v"):
        raise ValueError("strip axis must be u or v")
    source = (left, centre, right)
    lo, hi = axis + "0", axis + "1"
    tol = edit.default_tolerances()
    for first, second in zip(source, source[1:]):
        if not edit._within(edit._measure_pair(first, hi, second, lo), 1, tol):
            raise ValueError("expected a connected tangent strip")
    snapped, report = snap_panel(centre, tolerance)
    if snapped is centre:
        return source, report
    a = reblend(snapped, left, lo, hi, tolerance=tolerance)
    b = reblend(snapped, right, hi, lo, tolerance=tolerance)
    join = edit._occt(a, snapped, b)
    if not join or join["edges"] != 2 or not edit._within(join, 2, tol):
        raise ValueError("could not sew both G2 joins")
    return (a, snapped, b), dict(report, joins=join,
                                neighbourBounds=[f.fit["movementBound"] for f in (a, b)])
