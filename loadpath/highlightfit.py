"""Fit a shallow panel by the variation of mirror stripes in its principal view.

Rays are orthographic along the normal of the principal plane. Reflected
strip lights run in four directions. The image derivatives below are checked
against finite differences of the mirror law and an analytic parabolic
cylinder. The six open paint faces of the Carrera are the comparison with
fairfit's covariant curvature variation on the same quintic control nets.
The weighted trial rows for C3 grids were checked against full fields on
flat, steep and nearly singular scans and the six reopened Carrera networks.
The packed weighted stripe Jacobian was compared with the full NumPy
columns on mixed slopes and both probe sets of the same six networks.
The paired energy sums were checked against NumPy on mixed scales and
on every line search trial for both Carrera probe sets.
The separate grid gradients were checked against NumPy contractions
at every linearization on those same networks.
Local normal equations are checked against the dense spline Jacobian,
including at knot lines and clamped ends. The guarded angular step
is checked on a nonuniform triangulation with a hole, the trim
integration against a piecewise degree-twenty polynomial, and the
whole-triangle peak term on a crest between samples. Reusing trial
results on a fixed projection is checked against the six Carrera nets.
The optional light refinement is checked on an oblique stripe maximum
and on the six trimmed Carrera faces after STEP readback. Screening
steps by distance first is checked on a crest between vertices.
The packed stripe field is checked against the NumPy mirror law on
mixed slopes and independent light sweeps on six reopened Carrera grids.
The all-angle peak search is checked against analytic oblique maxima
and direct light sweeps on the reopened Carrera panels.
The optional peak correction trains on triangle centroids. It is checked
at separate interior points on the six trimmed faces after STEP readback.
The blocked Jacobians and separate peak reductions are checked against
the same six control nets, their solver histories and STEP measurements.
Optional span refinement keeps the original projection and trim. Its
distance and reflection checks are compared on those reopened panels.
Reusing quadratic products and releasing the coarse working arrays are
checked against both distance losses on all six nets and STEP exports.
Further corrections on that net treat each trim loop separately. Their
peaks are checked on denser edge samples after reopening the STEP files.
Matching each fitting light separately is checked against moving peaks
and one-degree light sweeps on those same six faces.
The ordered polynomial products and final angle reconstruction were
checked against the original controls and winners of the Carrera scans.
Squaring the degree-six polynomials one probe at a time was checked
against the full products on mixed scales and both Carrera probe sets.
Forming and squaring the slope-frame coefficients in the same loop was
checked against the array products and independent light sweeps on
synthetic graphs and both sets of reopened Carrera grids.
The shared quadrant search is checked against explicit reflected control
nets and the peak values, witnesses and fits on both Carrera losses.
Subdivision with implicit reflection is checked against dense de Casteljau
products on cancelling weights, signed underflow, tied dyadic lights and
every peak search of six Carrera grids. The compiled path assumes the
same contraction order as the local matrix multiply, probed once before
use. Products that could round to signed zero use the matrix path.
Reusing peak locations after knot insertion is checked on a quintic
crown and the six reopened Carrera panels with both distance losses.
The optional one-degree trim sweep is checked against peaks moving
between lights and finer angular scans on the reopened Carrera faces.
The fused sweep is checked against full fields, tied and singular
directions, and both swept Carrera fits and their STEP measurements.
The one-third-degree sweep is checked at a crossing of two peak sites,
and between its lights on the six reopened Carrera faces.
Vectorizing across lights and reusing repeated trial scans are checked
against the full field, both Carrera losses and the reopened STEP faces.
Common light coordinates for comparing peak envelopes are checked on
analytic switches of the winning site and on reopened Carrera trims.
The optional continuous trim guard is checked on peak switches in
one-third-degree gaps and on denser edge probes of those six STEP faces.
Blocked stripe controls are checked against whole-array coefficients
and peak witnesses in both frames on the reopened Carrera trims.
Per-loop distance limits are checked on an off-centre crest and both
door openings of the Carrera after STEP readback. Shared span fits
are compared with independent trim solves on those six panels.
Protecting the variation fit's trim reflection peaks is checked on
a panel with a cutout and denser probes on the reopened Carrera trims.
The continuous interior guard is checked on a panel with a hole and
at separate interior probes on the six reopened Carrera paint faces.
The extra vertex, edge and interior checks are compared with independent
degree-two and degree-four triangle sites on both Carrera losses.
Separate trim vertex and midpoint guards are checked on a cutout panel
and against the reopened outlines of all six Carrera faces.
Separate centroid guards near and away from trims are checked on the
cutout panel and at independent sites on both Carrera losses.
The optional interior corner retry is checked at source vertices and
independent degree-two, four and five sites on the reopened Carrera faces.
Reordering reflection checks during backtracking is checked against
fixed-order fits and STEP readback for both losses on all six faces.
Reusing continuous light searches and collecting inactive linear
constraints before the next solve are checked against the original
control nets and STEP readbacks on both Carrera losses.
Sharing initial trim solves is checked against independent fits in
both sweep orders and the six Carrera panels with both losses.
Packing linear constraints for SLSQP is checked against the separate
callbacks, both Carrera control nets per face and the reopened STEPs.
"""
from copy import copy, deepcopy
from functools import cache
from math import comb
from typing import NamedTuple

import numpy as np
from numba import config, njit
from numba.extending import register_jitable

from . import classa, fairfit, surfacing as S


_ANGLES = np.arange(4)*np.pi/4
# Trisect each light interval. This keeps the original directions at
# every third index and leaves their midpoints for independent checks.
_REFINED_ANGLES = (_ANGLES[:, None] + np.arange(3)*np.pi/12).ravel()
# Start each interval at the exact fitting angle. This leaves the
# half-degree inspection lights between samples.
_SWEEP = (_REFINED_ANGLES[:, None] + np.deg2rad(np.arange(15))).ravel()
# Retain every whole degree exactly. As in the first refinement, keep
# midpoints free for inspection, including the interval across 180°.
_THIRDS = (_SWEEP[:, None] + np.deg2rad(np.arange(3)/3)).ravel()


def _trim_angles(sweep_lights):
    if sweep_lights in ("thirds", "continuous"):
        return _THIRDS
    return _SWEEP if sweep_lights else _REFINED_ANGLES


def zebra_field(jets, size, angles=_ANGLES):
    """Spatial rates of stripe direction (rad/mm) and log spacing (1/mm).

    Each row is the height derivatives x, y, xx, xy, yy, xxx, xxy, xyy,
    yyy in physical coordinates. Return (point, light, direction/spacing,
    x/y). Downweight rates where less than a stripe fits across the panel
    by g²/(g² + (pitch/size)²), so stationary highlights have finite cost.
    """
    jets = np.asarray(jets)
    angles = np.atleast_1d(angles)
    _check_field(jets, size, angles)
    if (not config.DISABLE_JIT and jets.dtype == angles.dtype == np.float64
            and np.ndim(size) == 0 and np.asarray(size).dtype == np.float64):
        # A full sweep needs one output vector per site and light. Write
        # these directly, without materializing the phase derivatives.
        out = np.empty((len(jets), 4*len(angles)))
        _trial_stripes(np.ascontiguousarray(jets), np.cos(angles), np.sin(angles),
                       (classa.STRIPE_PITCH/size)**2, not jets[:, :2].any(), None, None, out)
        return out.reshape(len(jets), len(angles), 2, 2)
    return _field_values(jets, size, angles)


def _field_values(jets, size, angles):
    """Use a shared light vector or a column of one checked angle per site."""
    terms = _stripe_terms(jets.T[:, :, None], np.cos(angles), np.sin(angles),
                          (classa.STRIPE_PITCH/size)**2, not jets[:, :2].any())
    d = terms[-1]
    return np.stack(terms[:-1], -1).reshape(*d.shape, 2, 2) / d[..., None, None]


def _check_field(jets, size, angles):
    if jets.ndim != 2 or jets.shape[1] != 9 or not np.isfinite(jets).all():
        raise ValueError("expected a finite (points, 9) array of height derivatives")
    if not np.isfinite(size) or size <= 0:
        raise ValueError("expected a positive finite panel size")
    if angles.ndim != 1 or not len(angles) or not np.isfinite(angles).all():
        raise ValueError("expected finite strip orientations")


@register_jitable
def _phase_cutoff(p, q):
    return (np.finfo(np.float64).eps * np.abs(1 + p*p + q*q))**2


@register_jitable(inline="always")
def _stripe_terms(derivatives, c, s, pitch2, normal, check_phase=True):
    """The same mirror law for a vectorized field or a single site and light."""
    p, q, xx, xy, yy, xxx, xxy, xyy, yyy = derivatives
    ax, ay = -2*(xx*c + xy*s), -2*(xy*c + yy*s)
    # In fairfit's tangent frames both slopes vanish identically. At
    # normal incidence the phase through second order is just a.
    if normal:
        return _stripe_rates(pitch2, ax, ay, -2*(xxx*c + xxy*s), -2*(xxy*c + xyy*s), -2*(xyy*c + yyy*s))
    # A reflected ray is (-2p, -2q, 1-p²-q²) up to scale. The light's
    # angular phase is atan2(a, b), its projected gradient g = N/L.
    a, b = -2*(p*c + q*s), 1 - p*p - q*q
    bx, by = -2*(p*xx + q*xy), -2*(p*xy + q*yy)
    L = a*a + b*b
    # When the ray points along the strip, both coordinates of atan2
    # vanish and there is no phase to differentiate.
    if check_phase and np.any(np.abs(L) <= _phase_cutoff(p, q)):
        raise ValueError("singular reflection phase: ray parallel to strip")
    gx, gy = (b*ax - a*bx)/L, (b*ay - a*by)/L
    # Differentiate g. The mixed entry uses d(gx)/dy.
    lx, ly = 2*(a*ax + b*bx), 2*(a*ay + b*by)

    def second(u, v, product):
        return 2*(a*(p*u + q*v + product) - b*(c*u + s*v))

    hxx = (second(xxx, xxy, xx*xx + xy*xy) - gx*lx)/L
    hxy = (second(xxy, xyy, xx*xy + xy*yy) + by*ax - ay*bx - gx*ly)/L
    hyy = (second(xyy, yyy, xy*xy + yy*yy) - gy*ly)/L
    return _stripe_rates(pitch2, gx, gy, hxx, hxy, hyy)


@register_jitable
def _stripe_rates(pitch2, gx, gy, hxx, hxy, hyy):
    # The stripe tangent is perpendicular to g. Its angle changes at
    # det(g, dg)/|g|² and its spacing is pitch/|g|.
    d = gx*gx + gy*gy + pitch2
    return gx*hxy - gy*hxx, gx*hyy - gy*hxy, -gx*hxx - gy*hxy, -gx*hxy - gy*hyy, d


@register_jitable
def _check_light_phases(row, c, s, pitch2, normal):
    # For real jets b² bounds L = a² + b² from below at every light.
    # Near unit slope check the actual lights before entering the
    # exception-free loop, even if this site never wins a maximum.
    p, q = row[0], row[1]
    b = 1 - p*p - q*q
    if b*b <= _phase_cutoff(p, q):
        for j in range(len(c)):
            _stripe_terms(row, c[j], s[j], pitch2, normal)


@njit(cache=True, error_model="numpy")
def _trial_stripes(jets, c, s, pitch2, normal, weights, factor, out):
    """Write a full stripe field or the weighted columns of a trial residual."""
    for i in range(len(jets)):
        row = jets[i]
        _check_light_phases(row, c, s, pitch2, normal)
        for j in range(len(c)):
            x, y, u, v, d = _stripe_terms(row, c[j], s[j], pitch2, normal, False)
            # Normalize before quadrature and the frozen balance factors.
            # Combining divisors can change a tie.
            x, y, u, v = x/d, y/d, u/d, v/d
            if weights is not None:
                x, y = x * weights[i] * factor[0], y * weights[i] * factor[0]
                u, v = u * weights[i] * factor[1], v * weights[i] * factor[1]
            out[i, 4*j], out[i, 4*j+1] = x, y
            out[i, 4*j+2], out[i, 4*j+3] = u, v


@njit(cache=True)
def _stripe_energies(stripes):
    """Sum each squared XY pair before accumulating over sites and lights."""
    direction = spacing = 0.
    for i in range(len(stripes)):
        for j in range(stripes.shape[1]):
            x, y = stripes[i, j, 0, 0], stripes[i, j, 0, 1]
            u, v = stripes[i, j, 1, 0], stripes[i, j, 1, 1]
            direction += x*x + y*y
            spacing += u*u + v*v
    return direction, spacing


@njit(cache=True)
def _grid_gradient_rows(partials, values, rows):
    """Accumulate the three J.T @ r contributions in one pass per site."""
    for i in range(len(partials)):
        for k in range(3):
            for m in range(9):
                rows[k, i, m] = 0.
        # Four curvature rows, then direction XY and spacing XY per light.
        # Preserve einsum's order within each sum, including the two
        # separate additions for X and Y, to keep slope ties unchanged.
        for j in range(partials.shape[1]):
            k = 0 if j < 4 else 1 + (j % 4) // 2
            for m in range(9):
                rows[k, i, m] += values[i, j] * partials[i, j, m]


def _zebra_blocks(net, count):
    """Slices covering count probe rows within the matrix cache budget."""
    row_bytes = net.shape[1]*net.shape[2]*net.itemsize
    block = max(1, S._BASIS_CACHE_MAX_ENTRY // row_bytes)
    for start in range(0, count, block):
        yield slice(start, start+block)


def _zebra_controls(jets, size, *, common_frame=False):
    """Homogeneous Bezier controls on one quadrant for both stripe rates.

    Let (u,v) be an unnormalized light, S = u²+v², D = a²+b²S and
    N = b∇a - a∇b, with a linear in the light. The phase gradient is
    √S N/D. Its direction and log-spacing rates share the positive
    degree-six denominator D (S |N|² + (pitch/size)² D²). Return squared
    norms in each site's slope frame for maxima. For peak differences
    keep the vectors in one common frame until after subdivision.
    """
    # The array products can need several times the size of the final
    # net. Build independent rows in blocks, then search the complete
    # net so a block boundary cannot change a tied winner or a bound.
    if common_frame:
        net = np.empty((7, len(jets), 6)).swapaxes(0, 1)
    else:
        net = np.empty((len(jets), 13, 3))
    for rows in _zebra_blocks(net, len(jets)):
        _write_zebra_controls(jets[rows], size, common_frame, net[rows])
    return net


@njit(cache=True)
def _stripe_product(a, b):
    """Multiply homogeneous polynomials in order, vectorizing across probes."""
    result = np.zeros((len(a)+len(b)-1, a.shape[1]))
    for i in range(len(a)):
        for j in range(len(b)):
            for k in range(a.shape[1]):
                result[i+j, k] += a[i, k] * b[j, k]
    return result


_SQUARE_WEIGHTS = np.array([comb(12, i) for i in range(13)], dtype=float)


@register_jitable(inline="always")
def _stripe_square(a, out):
    """Square one degree-six polynomial in the order of _stripe_product."""
    # Doubling cross terms would change the rounding of nearly tied peaks.
    for j in range(13):
        out[j] = 0.
    for i in range(7):
        for j in range(7):
            out[i+j] += a[i] * a[j]


@register_jitable
def _write_squares(dx, dy, sx, sy, den, x, y, out):
    """Write degree-twelve Bernstein controls using two fixed scratch rows."""
    _stripe_square(dx, x)
    _stripe_square(dy, y)
    for j in range(13):
        out[j, 0] = (x[j]+y[j]) / _SQUARE_WEIGHTS[j]
    _stripe_square(sx, x)
    _stripe_square(sy, y)
    for j in range(13):
        out[j, 1] = (x[j]+y[j]) / _SQUARE_WEIGHTS[j]
    _stripe_square(den, x)
    for j in range(13):
        out[j, 2] = x[j] / _SQUARE_WEIGHTS[j]


@njit(cache=True, error_model="numpy")
def _squared_zebra_controls(dx, dy, sx, sy, den, net):
    x, y = np.empty(13), np.empty(13)
    for p in range(len(net)):
        _write_squares(dx[:, p], dy[:, p], sx[:, p], sy[:, p], den[:, p], x, y, net[p])


@register_jitable
def _stripe_quadratic(a, b):
    """Product of linear forms, in increasing powers of v."""
    return 0. + a[0]*b[0], (0. + a[0]*b[1]) + a[1]*b[0], 0. + a[1]*b[1]


@register_jitable
def _stripe_quartic(a, b):
    """Convolve quadratic forms in the same order as the general product."""
    x, y, z = a
    p, q, r = b
    return 0. + x*p, 0. + x*q+y*p, 0. + x*r+y*q+z*p, 0. + y*r+z*q, 0. + z*r


@register_jitable
def _slope_polynomials(row, length, pitch2):
    """The five degree-six forms for one probe, with u along its slope."""
    # Fixed-length tuples keep the intermediate forms local to one site.
    # Keep the convolution order of _write_zebra_controls, including
    # the initial addition to zero for signed zero coefficients.
    p, q, xx, xy, yy, xxx, xxy, xyy, yyy = row
    c, s = (p/length, q/length) if length != 0. else (1., 0.)
    a = -2*length, -0.
    b = 1-p*p-q*q
    bx, by = -2*(p*xx+q*xy), -2*(p*xy+q*yy)

    def first(x, y, db):
        ax, ay = -2*(c*x+s*y), -2*(c*y-s*x)
        return (ax, ay), (b*ax-a[0]*db, b*ay-a[1]*db)

    ax, nx = first(xx, xy, bx)
    ay, ny = first(xy, yy, by)

    def second(x, y, product):
        v = p*x+q*y+product
        return 2*(a[0]*v-b*(c*x+s*y)), 2*(a[1]*v-b*(c*y-s*x))

    nxx = second(xxx, xxy, xx*xx+xy*xy)
    mixed = second(xxy, xyy, xx*xy+xy*yy)
    nyy = second(xyy, yyy, xy*xy+yy*yy)
    skew = by*ax[0]-bx*ay[0], by*ax[1]-bx*ay[1]
    nxy = mixed[0]-skew[0], mixed[1]-skew[1]
    nyx = mixed[0]+skew[0], mixed[1]+skew[1]

    def add(x, y):
        return x[0]+y[0], x[1]+y[1], x[2]+y[2]

    def times_s(v):
        return v, 0.*v, v

    D = add(_stripe_quadratic(a, a), times_s(b*b))
    norm2 = add(_stripe_quadratic(nx, nx), _stripe_quadratic(ny, ny))

    def shift(q):
        # Multiply a quartic by u² + v².
        r0, r1, r2, r3, r4 = q
        return 0. + r0, 0. + r1, 0. + r2+r0, 0. + r3+r1, 0. + r4+r2, 0. + r3, 0. + r4

    def rates(dx, dy, da, db):
        # Direction uses det(N, dN). The derivative of D cancels there,
        # but remains in log spacing.
        x, y = _stripe_quadratic(nx, dy), _stripe_quadratic(ny, dx)
        det = x[0]-y[0], x[1]-y[1], x[2]-y[2]
        dot = add(_stripe_quadratic(nx, dx), _stripe_quadratic(ny, dy))
        z0, z1, z2 = add(_stripe_quadratic(a, da), times_s(b*db))
        x = _stripe_quartic(norm2, (2*z0, 2*z1, 2*z2))
        y = _stripe_quartic(D, dot)
        return (shift(_stripe_quartic(D, det)),
                shift((x[0]-y[0], x[1]-y[1], x[2]-y[2], x[3]-y[3], x[4]-y[4])))

    dx, sx = rates(nxx, nxy, ax, bx)
    dy, sy = rates(nyx, nyy, ay, by)

    # Convolve D with W = (u² + v²) |N|² + pitch² D². The central
    # coefficient of W receives both shifted terms before the pitch term.
    u, v, w = norm2
    r, t, z = D
    d0, d1, d2, d3, d4 = _stripe_quartic(D, D)
    w0, w1, w2 = u+pitch2*d0, v+pitch2*d1, w+u+pitch2*d2
    w3, w4 = v+pitch2*d3, w+pitch2*d4
    den = (0. + r*w0, 0. + r*w1+t*w0, 0. + r*w2+t*w1+z*w0, 0. + r*w3+t*w2+z*w1,
           0. + r*w4+t*w3+z*w2, 0. + t*w4+z*w3, 0. + z*w4)
    return dx, dy, sx, sy, den


@njit(cache=True, error_model="numpy")
def _slope_controls(jets, length, pitch2, net):
    """Finish one probe before starting the next, without block-sized intermediates."""
    x, y = np.empty(13), np.empty(13)
    for i in range(len(jets)):
        dx, dy, sx, sy, den = _slope_polynomials(jets[i], length[i], pitch2)
        _write_squares(dx, dy, sx, sy, den, x, y, net[i])


def _write_zebra_controls(jets, size, common_frame, net):
    """Write one block of homogeneous stripe controls in probe order."""

    # Rows store coefficients in increasing powers of v, one column
    # per probe. Set u=1-t and v=t after multiplying the polynomials.
    def mul(a, b):
        if not config.DISABLE_JIT and a.dtype == b.dtype == np.float64:
            return _stripe_product(a, b)
        result = np.zeros((len(a)+len(b)-1, len(jets)))
        for i, row in enumerate(a):
            result[i:i+len(b)] += row*b
        return result

    def mul_s(a):
        # Multiplication by u²+v² only shifts and adds coefficients.
        result = np.zeros((len(a)+2, len(jets)))
        result[:-2] += a
        result[2:] += a
        return result

    p, q, xx, xy, yy, xxx, xxy, xyy, yyy = jets.T
    b = 1-p*p-q*q
    if (abs(b) <= np.finfo(float).eps*(1+p*p+q*q)).any():
        raise ValueError("singular reflection phase for a light perpendicular to the slope")
    if common_frame:
        # Comparing two maxima at the same light requires the same
        # angular parameter at every site. D can now have a mixed term.
        c, s = 1., 0.
        a = -2*np.array([p, q])
    else:
        # Put u along the slope so D has no mixed term. This avoids
        # cancellation near unit slope. Hold this frame fixed in x and y.
        length = np.hypot(p, q)
        # Retain NumPy hypot and the singularity check above. A different
        # frame normalization can change the winning probe for nearly tied peaks.
        pitch2 = (classa.STRIPE_PITCH/size)**2
        if (not config.DISABLE_JIT and jets.dtype == np.float64
                and np.ndim(pitch2) == 0 and np.asarray(pitch2).dtype == np.float64):
            _slope_controls(np.ascontiguousarray(jets), length, pitch2, net)
            return
        c = np.divide(p, length, out=np.ones_like(p), where=length != 0)
        s = np.divide(q, length, out=np.zeros_like(p), where=length != 0)
        a = -2*np.array([length, np.zeros_like(p)])

    def project(x, y):
        return np.array([c*x+s*y, c*y-s*x])

    S = np.array([[1.], [0.], [1.]])
    ax, ay = -2*project(xx, xy), -2*project(xy, yy)
    bx, by = -2*(p*xx+q*xy), -2*(p*xy+q*yy)
    nx, ny = b*ax-a*bx, b*ay-a*by
    D = mul(a, a) + S*b**2
    norm2 = mul(nx, nx) + mul(ny, ny)
    W = mul_s(norm2) + (classa.STRIPE_PITCH/size)**2*mul(D, D)

    def second(x, y, product):
        return 2*(a*(p*x+q*y+product) - b*project(x, y))

    nxx = second(xxx, xxy, xx*xx+xy*xy)
    mixed = second(xxy, xyy, xx*xy+xy*yy)
    nyy = second(xyy, yyy, xy*xy+yy*yy)
    skew = by*ax-bx*ay

    def rates(dx, dy, da, db):
        # Direction uses det(N, dN). The derivative of D cancels
        # there, but remains in the log spacing.
        det = mul(nx, dy) - mul(ny, dx)
        dot = mul(nx, dx) + mul(ny, dy)
        dD = 2*(mul(a, da) + S*(b*db))
        return mul_s(mul(D, det)), mul_s(mul(norm2, dD) - mul(D, dot))

    dx, sx = rates(nxx, mixed-skew, ax, bx)
    dy, sy = rates(mixed+skew, nyy, ay, by)
    den = mul(D, W)
    if common_frame:
        np.stack((dx.T, dy.T, sx.T, sy.T, den.T, abs(den.T)), axis=2, out=net)
        net /= np.array([comb(6, i) for i in range(7)])[None, :, None]
        return
    # Bound the squared norms directly. A constant rate can have a
    # rotating vector, whose component hull would need many splits.
    # Keep each probe's controls together for the hull scan and splits.
    if not config.DISABLE_JIT:
        _squared_zebra_controls(dx, dy, sx, sy, den, net)
        return
    net[:, :, 0] = (mul(dx, dx) + mul(dy, dy)).T
    net[:, :, 1] = (mul(sx, sx) + mul(sy, sy)).T
    net[:, :, 2] = mul(den, den).T
    net /= _SQUARE_WEIGHTS[None, :, None]


@njit(cache=True)
def _zebra_arcs(net, both, best, upper, factor):
    """Update squared peak bounds and return winning ends and arcs to split.

    At the root only, cover both quadrants with one set of controls.
    Reflection negates each odd coefficient in all three polynomials.
    The two quotients and both endpoints are therefore unchanged, but
    the sign test for positive rational weights differs by quadrant.
    """
    n = len(net)
    ends = np.full(2, -1, dtype=np.intp)
    for i in range(n):
        for j in (0, 12):
            w = net[i, j, 2]
            if w <= 0:
                raise ValueError("unresolved stripe denominator")
            for k in range(2):
                value = net[i, j, k] / w
                if value > best[k]:  # Keep the first endpoint on ties.
                    best[k] = value
                    ends[k] = 2*i + j//12

    # Reduce against the best endpoints of the entire batch.
    limit = best*factor
    keep = np.empty(2*n if both else n, dtype=np.bool_)
    for i in range(n):
        direct, reflected = True, both
        direction = spacing = -np.inf
        for j in range(13):
            x, y, w = net[i, j]
            if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(w)):
                raise ValueError("unresolved stripe denominator")
            direct = direct and w > 0
            reflected = reflected and (w < 0 if j % 2 else w > 0)
            if direct or reflected:
                direction = max(direction, x/w)
                spacing = max(spacing, y/w)
        # Only a positive-weight hull can retire an arc. A nonpositive
        # interior weight always forces subdivision, even on a flat field.
        small = direction <= limit[0] and spacing <= limit[1]
        keep[i] = not (direct and small)
        if both:
            keep[i+n] = not (reflected and small)
        if small and (direct or reflected):
            upper[0] = max(upper[0], direction)
            upper[1] = max(upper[1], spacing)
    return ends, np.flatnonzero(keep)


@njit(cache=True, fastmath={"contract"})
def _split_controls(net, rows, halves, both):
    """Gather, reflect and subdivide each arc directly into the child net."""
    # Every degree-12 midpoint weight is an integer multiple of 2**-12.
    # Above this cutoff even the low bit of each input times 2**-12
    # is representable. Below it a negative product can round to -0,
    # whose sign depends on how BLAS adds the omitted zero products.
    cutoff = np.finfo(np.float64).tiny * 2**12
    children = np.empty((len(rows), 26, 3))
    for i, row in enumerate(rows):
        reflected = both and row >= len(net)
        source = row - len(net) if reflected else row
        children[i, :, :] = 0.
        for j in range(13):
            sign = -1. if reflected and j % 2 else 1.
            x = sign * net[source, j, 0]
            y = sign * net[source, j, 1]
            w = sign * net[source, j, 2]
            if 0. < abs(x) < cutoff or 0. < abs(y) < cutoff or 0. < abs(w) < cutoff:
                return None
            # Column j contributes to left rows j..12 and right rows
            # 0..j. Keep the inner-product order and allow FMA as in @.
            for k in range(j, j+14):
                t = halves[k, j]
                children[i, k, 0] += x*t
                children[i, k, 1] += y*t
                children[i, k, 2] += w*t
    return children.reshape(-1, 13, 3)


@cache
def _split_matches_matmul():
    """BLAS and Numba need not contract multiply-adds the same way."""
    # In row 3, weights 1/8 and 3/8 nearly cancel for (1, -1/3).
    # The sign of a rounded weight decides whether a hull may retire.
    net = 1. / np.arange(1, 1+13*3).reshape(1, 13, 3)
    net[0, 1:, 0] = 0.
    net[0, 1, 0] = -1./3
    parents = net[[0, 0]]
    parents[1, 1::2] *= -1.
    expected = (_STRIPE_HALVES @ parents).reshape(-1, 13, 3)
    actual = _split_controls(net, np.arange(2), _STRIPE_HALVES, True)
    return np.array_equal(actual.view(np.uint64), expected.view(np.uint64))


def _zebra_children(net, rows, halves, both):
    """Bound the parent copies while preserving the complete child order."""
    if not config.DISABLE_JIT and halves is _STRIPE_HALVES and _split_matches_matmul():
        children = _split_controls(net, rows, halves, both)
        if children is not None:
            return children
    # The last few splits usually have only one or two surviving arcs.
    if not both and len(rows) * net[0].nbytes <= S._BASIS_CACHE_MAX_ENTRY:
        return (halves @ net[rows]).reshape(-1, 13, 3)
    children = np.empty((len(rows), 26, 3))
    for block in _zebra_blocks(net, len(rows)):
        selected = rows[block]
        if both:
            # At the root the second quadrant reuses the first net.
            # Within each sorted block the reflected rows still come last.
            parents = net[selected % len(net)]
            parents[selected.searchsorted(len(net)):, 1::2] *= -1.
        else:
            parents = net[selected]
        np.matmul(halves, parents, out=children[block])
        del parents
    return children.reshape(-1, 13, 3)


@njit(cache=True)
def _zebra_split(net, ids, start, depth, best, upper, factor, winners, parameters):
    """Record winning ends and propagate only the surviving arc intervals."""
    ends, rows = _zebra_arcs(net, depth == 0, best, upper, factor)
    width = 2.**(-depth)
    for k, i in enumerate(ends):
        if i >= 0:
            j, end = divmod(i, 2)
            winners[k] = ids[j]
            parameters[k] = start[j] + end*width

    # Match the left and right halves of each parent in subdivision order.
    arcs = np.empty(2*len(rows), dtype=np.intp)
    offsets = np.empty(2*len(rows))
    for i, row in enumerate(rows):
        arcs[2*i] = arcs[2*i+1] = ids[row]
        offsets[2*i] = start[row]
        offsets[2*i+1] = start[row] + .5*width
    return rows, arcs, offsets


_STRIPE_HALVES = classa._halves(12)


def zebra_peaks(jets, size, rtol):
    """Bound the maximum of each zebra_field rate over all light angles.

    The view and supplied spatial probes are fixed. Each result gives
    an attained lower rate at a probe index and angle in radians modulo
    π, and an upper rate within relative tolerance rtol. Units are rad/mm
    for direction and 1/mm for log spacing, as in zebra_field. Raise
    ValueError for a singular phase or if the requested relative accuracy
    cannot be reproduced in the original frame (e.g. cancellation near
    zero). These are floating-point bounds on rates, not angle errors.
    """
    jets = np.asarray(jets)
    if (jets.ndim != 2 or jets.shape[1] != 9 or not len(jets)
            or not np.isrealobj(jets) or not np.isfinite(jets).all()):
        raise ValueError("expected a nonempty finite real (points, 9) array of height derivatives")
    if not np.isfinite(size) or size <= 0:
        raise ValueError("expected a positive finite panel size")
    if not np.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("expected 0 < rtol < 1")
    jets = jets.astype(float, copy=False)
    net = _zebra_controls(jets, size)
    # Retain the root arc number. Its quadrant and probe index are
    # needed only for the two final witnesses, never during pruning.
    ids = np.arange(2*len(jets))
    start = np.zeros(len(ids))
    # Applying rtol to the squares leaves room for the original-frame
    # check. Form the factor in the caller's precision, then pass it in
    # the same float64 format as the controls, including for float16.
    factor = float(1 + rtol)
    best, upper = np.full(2, -1.), np.zeros(2)
    winners, parameters = np.zeros(2, dtype=np.intp), np.zeros(2)
    pending = [(net, ids, start, 0)]
    while pending:
        net, ids, start, depth = pending.pop()
        active, arcs, offsets = _zebra_split(net, ids, start, depth, best, upper, factor,
                                             winners, parameters)
        if not len(active):
            continue
        if depth >= np.finfo(float).nmant:
            raise ValueError("could not resolve stripe peaks at this tolerance")
        # Limit breadth for large sets of equally competitive probes.
        for i in range(0, len(active), len(jets)):
            rows = active[i:i+len(jets)]
            children = _zebra_children(net, rows, _STRIPE_HALVES, depth == 0)
            span = slice(2*i, 2*(i+len(rows)))
            pending.append((children, arcs[span], offsets[span], depth+1))

    result = {}
    for k, name in enumerate(("direction", "logSpacing")):
        arc, t = int(winners[k]), parameters[k]
        reflected, index = divmod(arc, len(jets))
        p, q = jets[index, :2]
        angle = (np.arctan2(q, p) + np.arctan2(-t if reflected else t, 1-t)) % np.pi
        angle = float(angle) if angle < np.pi else 0.
        value = zebra_field(jets[index:index+1], size, [angle])[0, 0, k]
        lower = float(np.hypot(*value))
        bound = float(np.sqrt(upper[k]))
        if (not np.isfinite(lower) or not bound <= lower*(1+rtol)
                or not abs(np.sqrt(best[k])-lower) <= lower*rtol):
            raise ValueError("could not reproduce stripe peak in the original frame")
        result[name] = dict(lower=lower, upper=max(lower, bound), index=index, angle=angle)
    return result


def _zebra_jacobian(jets, size, angles=_ANGLES, *, out=None, weights=None, factor=None):
    """d(zebra_field)/d(jets) for the real panel solver.

    Write the angular phase as Im log Z, with Z=b+i a. Its first
    three derivatives in the two slope variables follow from Zpp=Zqq=-2,
    Zpq=0. Reuse them for all nine columns of the chain rule. The caller
    has already checked for singular phases while computing the residual.
    Pass a column of angles to pair one light with each site. For the
    grid fit, write the weighted columns directly into its output block.
    """
    # Keep NumPy's complex arithmetic in both paths. A rounded phase
    # derivative can change a later active constraint at a tie.
    p, q = jets.T[:2, :, None]
    c, s = np.cos(angles), np.sin(angles)
    inv = 1 / (1-p*p-q*q - 2j*(p*c+q*s))
    P, Q = -2*(p+1j*c)*inv, -2*(q+1j*s)*inv
    fp, fq = P.imag, Q.imag
    fpp, fpq, fqq = (-2*inv-P*P).imag, (-P*Q).imag, (-2*inv-Q*Q).imag
    fppp, fppq = (2*P*(3*inv+P*P)).imag, (2*Q*(inv+P*P)).imag
    fpqq, fqqq = (2*P*(inv+Q*Q)).imag, (2*Q*(3*inv+Q*Q)).imag

    phase = fp, fq, fpp, fpq, fqq, fppp, fppq, fpqq, fqqq
    pitch2 = (classa.STRIPE_PITCH/size)**2
    if out is not None:
        if (out.shape != (len(jets), 4*fp.shape[1], 9) or jets.shape[1] != 9
                or np.shape(weights) != (len(jets),) or np.shape(factor) != (2,)):
            raise ValueError("expected a grid block with one weight per site and two stripe factors")
        _weighted_jacobian(jets, phase, pitch2, weights, factor, out)
        return out
    J = np.empty((9, 4, *fp.shape))
    _stripe_columns(jets.T[2:, :, None], phase, pitch2, J)
    return J.transpose(2, 3, 1, 0).reshape(len(jets), -1, 9)


@register_jitable
def _stripe_columns(derivatives, phase, pitch2, J):
    """Write the real chain rule for a single light or a broadcast array."""
    u, v, w, xxx, xxy, xyy, yyy = derivatives
    fp, fq, fpp, fpq, fqq, fppp, fppq, fpqq, fqqq = phase
    # u, v, w are the surface's xx, xy, yy derivatives. px and qx
    # differentiate the phase gradient gx with respect to p and q.
    gx, gy = fp*u+fq*v, fp*v+fq*w
    px, py = fpp*u+fpq*v, fpp*v+fpq*w
    qx, qy = fpq*u+fqq*v, fpq*v+fqq*w
    hxx = fp*xxx + fq*xxy + px*u + qx*v
    hxy = fp*xxy + fq*xyy + px*v + qx*w
    hyy = fp*xyy + fq*yyy + py*v + qy*w
    den = 1/(gx*gx+gy*gy+pitch2)
    x, y = gx*den, gy*den
    dx, dy = x*hxy-y*hxx, x*hyy-y*hxy
    sx, sy = -x*hxx-y*hxy, -x*hxy-y*hyy

    def column(i, a, b, xx, xy, yy):
        # A change in g affects both numerators and the visibility weight.
        drift = 2*(x*a+y*b)
        J[i, 0] = x*xy-y*xx + (a*hxy-b*hxx)*den - dx*drift
        J[i, 1] = x*yy-y*xy + (a*hyy-b*hxy)*den - dy*drift
        J[i, 2] = -x*xx-y*xy - (a*hxx+b*hxy)*den - sx*drift
        J[i, 3] = -x*xy-y*yy - (a*hxy+b*hyy)*den - sy*drift

    for i, (a, b, A, B, C) in enumerate(((fpp, fpq, fppp, fppq, fpqq),
                                         (fpq, fqq, fppq, fpqq, fqqq))):
        ax, bx, ay, by = A*u+B*v, B*u+C*v, A*v+B*w, B*v+C*w
        column(i, a*u+b*v, a*v+b*w,
               a*xxx+b*xxy+ax*u+bx*v, a*xxy+b*xyy+ax*v+bx*w, a*xyy+b*yyy+ay*v+by*w)
    column(2, fp, 0, 2*px, py, 0)
    column(3, fq, fp, 2*qx, qy+px, 2*py)
    column(4, 0, fq, 0, qx, 2*qy)
    # Third derivatives enter just the phase Hessian, linearly.
    J[5, 1] = J[5, 3] = J[8, 0] = J[8, 2] = 0.
    J[5, 0], J[5, 2] = -y*fp, -x*fp
    J[6, 0], J[6, 1], J[6, 2], J[6, 3] = x*fp-y*fq, -y*fp, -x*fq-y*fp, -x*fp
    J[7, 0], J[7, 1], J[7, 2], J[7, 3] = x*fq, x*fp-y*fq, -y*fq, -x*fq-y*fp
    J[8, 1], J[8, 3] = x*fq, -y*fq


@njit(cache=True, error_model="numpy")
def _weighted_jacobian(jets, phase, pitch2, weights, factor, out):
    """Use one light's scratch space and preserve the two weight multiplications."""
    values = np.empty(len(phase))
    for i in range(len(jets)):
        for j in range(phase[0].shape[1]):
            for k in range(len(phase)):
                values[k] = phase[k][i, j]
            J = out[i, 4*j:4*j+4].T
            _stripe_columns(jets[i, 2:], values, pitch2, J)
            for k in range(4):
                for m in range(9):
                    J[m, k] = J[m, k]*weights[i]*factor[k//2]


def _axes(uv, poles, span):
    """Differentiate the spline in physical lengths, once for all rounds."""
    return [[S.basis(n, 5, False, t, k) / length**k for k in range(4)]
            for n, t, length in zip(poles, uv.T, span)]


def _tensor_jets(U, V):
    # Keep the dense reference fit's summation order without retaining
    # nine separate tensor products alongside the stacked matrix.
    n = len(U[0])
    W = np.empty((n, len(fairfit._DERIVS), U[0].shape[1], V[0].shape[1]))
    for k, (i, j) in enumerate(fairfit._DERIVS):
        np.multiply(U[i][:, :, None], V[j][:, None, :], out=W[:, k])
    return W.reshape(n, len(fairfit._DERIVS), -1)


def _jets(uv, poles, span):
    return _tensor_jets(*_axes(uv, poles, span))


def _cell_indices(uv, poles):
    # Only interior knots separate the clamped spans. At 1 the
    # last span stays active, as in the basis evaluator.
    return tuple(np.searchsorted(S._flat_knots(n, 5, False)[6:-6], t, side="right")
                 for n, t in zip(poles, uv.T))


class _JetBasis:
    """Group triangle samples by knot cell. A quintic has only 6 × 6
    supporting controls per cell, regardless of the overall panel size.
    Keep the input order for quadrature weights and line search.
    """

    def __init__(self, uv, poles, span):
        U, V = _axes(uv, poles, span)
        i, j = _cell_indices(uv, poles)
        self.count = len(uv)
        self.n = poles[0] * poles[1]
        self.cells = []
        keys = i*poles[1] + j
        order = np.argsort(keys, kind="stable")
        for ids in np.split(order, np.flatnonzero(np.diff(keys[order])) + 1):
            a, b = i[ids[0]], j[ids[0]]
            cols = ((a + np.arange(6))[:, None]*poles[1] + b + np.arange(6)).ravel()
            left = [row[ids, a:a+6] for row in U]
            right = [row[ids, b:b+6] for row in V]
            self.cells.append((ids, cols, _tensor_jets(left, right)))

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
            # A single rate across multiple lights is a strided view.
            # Gather the current cell before flattening light and axis.
            slopes = dr[ids].reshape(len(ids), -1, dr.shape[-1])
            local = (slopes @ W).reshape(-1, len(cols))
            H[np.ix_(cols, cols)] += local.T @ local
            g[cols] += local.T @ r[ids].ravel()
        return H, g


def _normal_step(H, g, R, delta, band, loss="quadratic"):
    """Gauss-Newton model plus a quadratic data term. Choose the data
    weight by discrepancy, matching the RMS budget for both energies."""
    from scipy.linalg import eigh
    from scipy.optimize import brentq

    # IRLS for a continuous-slope loss: d² inside the band, then
    # (2 |d|³ / band + band²) / 3. Keep the discrepancy test in real mm.
    if loss == "cubic":
        weights = np.maximum(1., np.abs(delta) / band)
        A = R.T @ (weights[:, None] * R)
        gradient = R.T @ (weights * delta)
    else:
        A = R.T @ R
        gradient = R.T @ delta
    if not np.trace(H):
        return np.zeros_like(g)
    scale = np.trace(A) / np.trace(H)
    H = H * scale
    # Unsupported corners can have null columns in both forms. A
    # roundoff-sized diagonal holds such increments at zero.
    H.flat[::len(g)+1] += np.finfo(float).eps * np.trace(H)
    e, Q = eigh(H, A + H)
    e = np.clip(e, 0, 1)
    d, f = Q.T @ gradient, scale * (Q.T @ g)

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


def _edge_rule(a, b, poles):
    """Integrate squared height error along straight source edges.
    A biquintic restricted to a line is degree at most ten per knot
    cell, so eleven Gauss points integrate its squared error exactly.
    """
    cuts = [np.zeros((len(a), 1)), np.ones((len(a), 1))]
    for axis, n in enumerate(poles):
        knots = S._flat_knots(n, 5, False)[6:-6]
        offset = knots - a[:, axis, None]
        span = b[:, axis, None] - a[:, axis, None]
        t = np.divide(offset, span, out=np.zeros_like(offset), where=span != 0)
        cuts.append(np.clip(t, 0., 1.))
    cuts = np.sort(np.hstack(cuts), axis=1)
    widths = np.diff(cuts, axis=1)
    edge, cell = np.nonzero(widths)
    width = widths[edge, cell, None]
    t, w = S._quadrature(np.array([0., 1.]), 11)
    return np.repeat(edge, len(t)), (cuts[edge, cell, None] + width*t).ravel(), (width*w).ravel()


class _PeakObjective:
    """Minimize a bound on the worst miss by adding linear constraints.

    A point on the source mesh has fixed UV and height. Its two signed
    errors give two affine lower bounds on the peak, even when that point
    lies inside a source triangle. Reuse these bounds across angular steps.
    """

    def __init__(self, h, z, uv, tri, poles, precision):
        from .panelerror import _HeightPeak

        self.mesh = _HeightPeak(uv, z, tri, poles, precision)
        self.contacts = {}
        self.reset(h)

    def reset(self, h):
        # Compare every trial's upper bound to an attained distance on
        # the reference. Subdivision uncertainty cannot buy a worse fit.
        self.limit, self.upper, _, sample, _ = self.mesh.bound(h)
        self.contacts[tuple(sample[:3])] = self.mesh.row(sample)
        self._trial = None

    def seed_contacts(self, points):
        """Keep source (u, v, height) contacts, rebuilding rows in this basis."""
        for point in points:
            if point not in self.contacts:
                self.contacts[point] = self.mesh.row(point)

    def seed_vertices(self, h, R):
        # Seed the worst vertex of each occupied span pair, then
        # separate against the complete triangles as usual.
        used = np.unique(self.mesh.triangles)
        i, j = _cell_indices(self.mesh.uv[used], self.mesh.shape)
        keys = i*self.mesh.shape[1] + j
        order = np.lexsort((-abs(R @ h - self.mesh.z)[used], keys))
        first = order[np.r_[True, np.diff(keys[order]) != 0]]
        self.seed_contacts((*self.mesh.uv[k], self.mesh.z[k]) for k in used[first])

    def constraints(self, h, Q):
        B = np.array(list(self.contacts.values()))
        d = (B @ h - np.array(list(self.contacts))[:, 2])/self.limit
        M = B @ Q / self.limit
        rows = np.vstack((M, -M))
        rows[:, -1] = -1.
        return _peak_inequalities(rows, np.r_[-d, d])

    def separate(self, trial, t):
        lo, hi, _, sample, _ = self.mesh.bound(trial)
        point = tuple(sample[:3])
        if lo <= t*self.limit + self.mesh.gap or point in self.contacts:
            self._trial = trial.copy(), hi
            return False
        self.contacts[point] = self.mesh.row(sample)
        return True

    def upper_bound(self, trial):
        # Separation already bounded the complete step on this fixed mesh.
        # A shortened step or an exhausted exchange budget may need a new bound.
        if self._trial is not None and np.array_equal(trial, self._trial[0]):
            return self._trial[1]
        return self.mesh.bound(trial)[1]


def _peak_inequalities(A, upper, lower=None):
    """SLSQP form for upper or two-sided peak rows. Keep the lower rows
    first, as in LinearConstraint, and build the constant Jacobian once
    for all iterates and subsequent exchanges in this local solve.
    """
    # SLSQP copies these rows into a column-major matrix each iteration.
    if lower is None:
        J = np.negative(A, order="F")
        return dict(type="ineq", fun=lambda x: upper - A @ x, jac=lambda x: J)

    def margins(x):
        y = A @ x
        return np.concatenate((y - lower, upper - y))

    J = np.asfortranarray(np.vstack((A, -A)))
    return dict(type="ineq", fun=margins, jac=lambda x: J)


def _solver_constraints(bounds, initial):
    """Pack the constant peak Jacobians once for this SLSQP solve."""
    if len(bounds) <= 2:
        return bounds
    # Only the first (quadratic) block changes with x. Keep the other
    # blocks in order and preserve their individual products for identical
    # rounding. Contact exchanges can replace or append rows between solves.
    linear = bounds[1:]
    J = np.asfortranarray(np.vstack([row["jac"](initial) for row in linear]))
    values = [row["fun"] for row in linear]

    def margins(x):
        return np.concatenate([value(x) for value in values])

    return [bounds[0], dict(type="ineq", fun=margins, jac=lambda x: J)]


def _quadratic_callbacks(H, g, slack=None):
    """Value and gradient of xᵀ H x + 2 gᵀ x, or slack minus these costs.

    SLSQP requests values at trial points and gradients at accepted
    iterates. Share just the most recent product for this fixed model.
    The solver's float64 vector can change in place between callbacks.
    """
    linear = 2*g
    previous = saved = None

    def product(x):
        nonlocal previous, saved
        key = x.tobytes()
        if previous != key:
            saved = H @ x
            previous = key
        return saved

    def value(x):
        cost = (product(x) + linear) @ x
        return cost if slack is None else slack - cost

    def gradient(x):
        return (2 if slack is None else -2)*(product(x) + g)

    return value, gradient


@njit(cache=True, error_model="numpy")
def _scan_lights(jets, c, s, pitch2, normal):
    """Reduce the two squared rates without materializing the light field."""
    # Keep each rate contiguous across lights for the vectorized loop.
    maxima = np.full((2, len(c)), -np.inf)
    sites = np.zeros((2, len(c)), dtype=np.intp)
    for i in range(len(jets)):
        row = jets[i]
        _check_light_phases(row, c, s, pitch2, normal)
        for j in range(len(c)):
            x, y, u, v, d = _stripe_terms(row, c[j], s[j], pitch2, normal, False)
            # Normalize before squaring, in the same order as zebra_field.
            x, y, u, v = x/d, y/d, u/d, v/d
            direction = x*x + y*y
            spacing = u*u + v*v
            # Preserve the first winner on a tie. A nonfinite value
            # must never disappear behind a finite maximum.
            if direction > maxima[0, j] or np.isnan(direction):
                maxima[0, j] = direction
                sites[0, j] = i
            if spacing > maxima[1, j] or np.isnan(spacing):
                maxima[1, j] = spacing
                sites[1, j] = i
    return maxima.T, sites.T


def _light_maxima(jets, size, angles):
    """Squared rates and first maximizing site per light and rate.

    Real double sweeps need only the running maxima. Keep the blocked
    NumPy reduction for other precisions and when JIT is disabled.
    """
    jets, angles = np.asarray(jets), np.asarray(angles)
    if (not config.DISABLE_JIT and jets.dtype == angles.dtype == np.float64
            and np.asarray(size).dtype == np.float64):
        _check_field(jets, size, angles)
        # Use NumPy's original light vectors and pitch. One ulp can
        # change the active site or the outcome of a tight comparison.
        pitch2 = (classa.STRIPE_PITCH/size)**2
        maxima, sites = _scan_lights(np.ascontiguousarray(jets), np.cos(angles), np.sin(angles),
                                     pitch2, not jets[:, :2].any())
        if np.isfinite(maxima).all():
            return maxima, sites
    maxima = np.full((len(angles), 2), -np.inf)
    sites = np.zeros_like(maxima, dtype=np.intp)
    block = max(1, S._BASIS_CACHE_MAX_ENTRY // (4*len(angles)*max(8, jets.itemsize)))
    for start in range(0, len(jets), block):
        field = zebra_field(jets[start:start+block], size, angles)
        squared = (field*field).sum(axis=-1)
        local = squared.max(axis=0)
        sites = np.where(local > maxima, start + squared.argmax(axis=0), sites)
        np.maximum(maxima, local, out=maxima)
    return maxima, sites


def _light_slopes(jets, uv, poles, span, size, angles, kind, weights):
    # Each active site needs only its own light, even on a dense sweep.
    dr = _zebra_jacobian(jets, size, angles[:, None])
    J = dr.reshape(len(jets), 2, 2, 9)[np.arange(len(jets)), kind]
    return np.einsum("ij,ijk,ikl->il", weights, J, _jets(uv, poles, span))


_GUARD_RTOL = np.sqrt(np.finfo(float).eps)


def _guard_peaks(jets, size):
    try:
        return zebra_peaks(jets, size, _GUARD_RTOL)
    except ValueError:
        # The optional pass cannot establish improvement for a
        # singular light or a rate lost to numerical cancellation.
        return None


def _improves_peaks(peaks, reference):
    return bool(peaks and reference) and all(
        peaks[k]["upper"] < p["lower"] for k, p in reference.items())


def _height_jets(D, normal, span):
    sx, sy = span
    return np.column_stack([(D[i, j] @ normal) / (sx**i * sy**j) for i, j in fairfit._DERIVS])


def _peak_changes(reference, candidate, size, peaks, cache=None):
    from .zebradelta import zebra_change

    if not peaks:
        return None
    atol = _GUARD_RTOL * min(p["lower"] for p in peaks.values())
    try:
        return zebra_change(reference, candidate, size, atol, _cache=cache)
    except ValueError:
        return None


class _ZebraObjective:
    """Linearize both worst rates at their own sample and light.

    A local model can move the peak to another light or triangle. Only
    a fresh all-angle search can accept the trial. Use the same relative
    resolution as the roundoff margin in the quadratic constraints.
    """

    def __init__(self, jets, uv, poles, span, *, match_lights=False, sweep_lights=False, limits=None):
        self.size = np.linalg.norm(span)
        self.rtol = _GUARD_RTOL
        self.reference = _guard_peaks(jets, self.size)
        self.forms = []
        self.light_limits = None
        self.continuous = sweep_lights == "continuous"
        if not self.reference or not all(p["lower"] for p in self.reference.values()):
            return
        if match_lights:
            field = zebra_field(jets, self.size, _REFINED_ANGLES)
            squared = (field*field).sum(axis=-1)
            self.light_limits = squared.max(axis=0)
            if not np.isfinite(self.light_limits).all() or self.light_limits.min() <= 0:
                return
            # At each light's active site, d||r||/||r|| = r·dr / ||r||².
            # The maximizer can differ for every light and either rate.
            sites = squared.argmax(axis=0).ravel()
            light, kind = np.indices(self.light_limits.shape).reshape(2, -1)
            w = field[sites, light, kind] / self.light_limits.reshape(-1, 1)
            W = _jets(uv[sites], poles, span)
            dr = _zebra_jacobian(jets[sites], self.size, _REFINED_ANGLES)
            J = dr.reshape(len(sites), -1, 2, 2, 9)[np.arange(len(sites)), light, kind]
            self.light_slopes = np.einsum("ij,ijk,ikl->il", w, J, W)
            if not np.isfinite(self.light_slopes).all():
                return
            self.angles = _trim_angles(sweep_lights)
            if sweep_lights:
                # Seed the same twelve directions. The intervening lights
                # only add solver rows when a trial increases a maximum.
                self.skip_active = sweep_lights in ("thirds", "continuous")
                self.light_limits, self.sites = _light_maxima(jets, self.size, self.angles)
                if not np.isfinite(self.light_limits).all() or self.light_limits.min() <= 0:
                    return
                self.stride = len(self.angles) // len(_REFINED_ANGLES)
                self.base = jets, uv, poles, span
                self.active = set(zip(sites, light*self.stride, kind))
                if self.continuous:
                    from .zebradelta import _ReferenceCache
                    self.crossings = set()
                    self._arc_cache = _ReferenceCache()
                self._last_scan = None
        for k, key in enumerate(("direction", "logSpacing")):
            peak = self.reference[key]
            i, angle = peak["index"], peak["angle"]
            # A fixed budget can come from a different net. Only its
            # attained rate transfers, never its site or light angle.
            rate = peak["lower"] if limits is None else limits[key]["lower"]
            # Only these two samples need full quadratic forms.
            W = _jets(uv[[i]], poles, span)[0]
            r = zebra_field(jets[[i]], self.size, [angle])[0, 0, k] / rate
            dr = _zebra_jacobian(jets[[i]], self.size, [angle]).reshape(2, 2, 9)[k]
            J = dr @ W / rate
            self.forms.append((J.T @ J, J.T @ r, r @ r))

    def _scan_trial(self, trial):
        try:
            return _light_maxima(trial, self.size, self.angles)
        except ValueError:
            # A singular full step may still admit a shorter valid step.
            return None

    def _trial_lights(self, trial):
        # A new constraint can leave the proposed step unchanged. Grid
        # winners can then supply further rows as the active set grows.
        key = trial.shape, trial.dtype, trial.tobytes()
        if self._last_scan is None or key != self._last_scan[0]:
            self._last_scan = key, self._scan_trial(trial)
            self._changes_checked = False
        return self._last_scan[1]

    def separate_lights(self, trial, Q):
        """Add both sites at the worst relative rise in each light interval."""
        scan = self._trial_lights(trial)
        if scan is None:
            return None
        peaks, sites = scan
        ratio = peaks / self.light_limits
        if self.skip_active:
            # A full step can still violate an active linearization.
            # Don't let it hide another rising light in the same interval.
            # If the trial winner moved, its new row is still needed.
            for point, light, kind in self.active:
                if (self.sites[light, kind] == point and
                        (sites[light, kind], light, kind) in self.active):
                    ratio[light, kind] = 0.
        ratio = ratio.reshape(-1, self.stride, 2)
        interval, kind = np.where(ratio.max(axis=1) > 1)
        light = interval*self.stride + ratio.argmax(axis=1)[interval, kind]
        contacts = []
        for source in (self.sites, sites):
            for point in zip(source[light, kind], light, kind):
                if point not in self.active:
                    self.active.add(point)
                    contacts.append(point)
        if not contacts:
            return None
        index, light, kind = map(np.asarray, zip(*contacts))
        field = zebra_field(self.base[0][index], self.size, self.angles)
        r = field[np.arange(len(index)), light, kind]
        limit = np.sqrt(self.light_limits[light, kind])
        return self._light_rows(index, self.angles[light], kind, r, limit, Q)

    def _light_rows(self, index, angles, kind, r, limit, Q):
        jets, uv, poles, span = self.base
        # A newly dominant site's original norm can be strictly below
        # the loop limit L. Linearize ||r||/L there, preserving the slack.
        # At zero the norm has no unique slope. Backtracking still checks it.
        norm = np.linalg.norm(r, axis=1)
        den = (norm*limit)[:, None]
        w = np.divide(r, den, out=np.zeros_like(r), where=den > 0)
        rows = _light_slopes(jets[index], uv[index], poles, span, self.size, angles, kind, w) @ Q
        if not np.isfinite(rows).all():
            return None
        rows[:, -1] = -1.
        return _peak_inequalities(rows, -norm/limit)

    def _changes(self, trial, *, reference=None):
        # Reopened or materialized poles get their own full comparison.
        if reference is not None:
            return _peak_changes(reference, trial, self.size, self.reference)
        return _peak_changes(self.base[0], trial, self.size, self.reference, self._arc_cache)

    def separate_changes(self, trial, Q):
        """Add both winning sites at a rise between protected lights."""
        # A nonlinear rise at an already active light can mask a
        # different one between lights. Follow the line search to the
        # first fraction that passes this loop's grid. Jets are linear
        # in the heights. This predicts contacts only, never acceptance.
        scan = self._trial_lights(trial)
        # Unlike grid separation, a continuous search emits every winning
        # contact on its first visit. The reference and grid limits stay
        # fixed for this local model, and crossings are never removed.
        if self._changes_checked:
            return None
        base = self.base[0]
        delta = trial - base
        fraction = 1.
        while scan is None or not (scan[0] <= self.light_limits).all():
            fraction /= 2
            if fraction <= self.rtol:
                return None
            trial = base + fraction*delta
            # Shortened steps must not evict the full trial's grid.
            scan = self._scan_trial(trial)
        changes = self._changes(trial)
        if changes is None:
            return None
        self._changes_checked = True
        contacts = []
        for kind, name in enumerate(("direction", "logSpacing")):
            peak = changes[name]
            if peak["lower"] <= 0 or not peak["reference"]:
                continue
            for i in (peak["referenceIndex"], peak["candidateIndex"]):
                site = i, peak["angle"], kind
                if site not in self.crossings:
                    self.crossings.add(site)
                    contacts.append((*site, peak["reference"]))
        if not contacts:
            return None
        index, angles, kind, limit = map(np.asarray, zip(*contacts))
        field = zebra_field(base[index], self.size, angles)
        rows = np.arange(len(index))
        return self._light_rows(index, angles, kind, field[rows, rows, kind], limit, Q)

    def accepts(self, jets):
        if not self.forms or not _improves_peaks(_guard_peaks(jets, self.size), self.reference):
            return False
        if self.light_limits is None:
            return True
        # Check every site again, including peaks absent from the model.
        peaks, _ = _light_maxima(jets, self.size, self.angles)
        if not (peaks <= self.light_limits).all():
            return False
        if self.continuous:
            changes = self._changes(jets)
            return changes is not None and all(p["upper"] <= 0 for p in changes.values())
        return True


def _trim_indices(loops, triangles, uv):
    # The trim builder returns the original projected vertices in loop order.
    ids = {tuple(uv[i]): i for i in np.unique(triangles)}
    return [np.array([ids[tuple(q)] for q in loop]) for loop in loops]


class _TrimLimit:
    """Constrain one complete loop against the variation fit, including corners."""

    def __init__(self, loop, z, poles, precision, limit):
        from .panelerror import _HeightPeak

        i = np.arange(len(loop))
        segments = np.column_stack((i, np.roll(i, -1)))
        self.mesh = _HeightPeak(loop, z, segments, poles, precision/2)
        # Reserve the requested precision for the independent 3D check.
        self.cap = limit - precision

    def separate(self, trial, h, Q, active):
        """Cut a violating step at its own witness, independently of t."""
        _, upper, _, sample, _ = self.mesh.bound(trial)
        key = tuple(sample[:3])
        if upper <= self.cap or key in active:
            return None
        active.add(key)
        B = self.mesh.row(sample)[None, :]
        # Leave room for a change of witness and the subdivision gap.
        d = (B @ h - sample[2])/self.cap
        target = 1 - 2*self.mesh.gap/self.cap
        return _peak_inequalities(B @ Q / self.cap, target-d, -target-d)

    def accepts(self, trial, upper):
        # The whole-triangle bound already covers all its edges.
        return upper <= self.cap or self.mesh.bound(trial)[1] <= self.cap


class _TrimStripes:
    """Keep the variation fit's two all-angle peaks on one sampled loop."""

    def __init__(self, loop, poles, span, reference, normal):
        end = np.roll(loop, -1, axis=0)
        edge, t, _ = _edge_rule(loop, end, poles)
        self.uv = np.vstack((loop, loop[edge] + t[:, None]*(end[edge] - loop[edge])))
        self.span = span
        self.size = np.linalg.norm(span)
        self.rebase(poles)
        self.limits = self.measure(reference, normal)

    def measure(self, face, normal):
        jets = _height_jets(face.derivs(self.uv), normal, self.span)
        return _guard_peaks(jets, self.size)

    def rebase(self, poles):
        # Keep the same physical sites and reference through knot insertion.
        self.poles = poles
        self.basis = _JetBasis(self.uv, poles, self.span)

    def model(self, h):
        # The winner can move in both angle and position. Recompute its
        # derivatives each round, keeping the original rate as denominator.
        if not self.limits or not all(p["lower"] for p in self.limits.values()):
            return []
        return _ZebraObjective(self.basis @ h, self.uv, self.poles, self.span, limits=self.limits).forms

    def accepts(self, trial):
        return _improves_peaks(_guard_peaks(self.basis @ trial, self.size), self.limits)


def _extra_sites(corners):
    # Centroids and the degree-three rule can miss peaks near the
    # triangle boundary. Sample shared vertices and midpoints only once.
    vertices = np.unique(corners.reshape(-1, 2), axis=0)
    midpoints = (corners + np.roll(corners, 1, axis=1))/2
    edges = np.unique(midpoints.reshape(-1, 2), axis=0)
    # The middle three-point orbit of Dunavant's degree-eight rule
    # probes between the original off-centre sites and the vertices.
    # Keep the degree-two and degree-four STEP checks independent.
    a = .170569307751760
    middle = a*corners.sum(1, keepdims=True) + (1-3*a)*corners
    return vertices, edges, middle.reshape(-1, 2)


def _preserves_sites(before, after, normal, span, sites):
    """Check additional groups on the actual surfaces before building a larger model."""
    faces = [classa._BSplineFace.from_surface(s) for s in (before, after)]
    size = np.linalg.norm(span)
    for uv in sites:
        old, new = (_height_jets(face.derivs(uv), normal, span) for face in faces)
        changes = _peak_changes(old, new, size, _guard_peaks(old, size))
        if changes is None or not all(p["upper"] <= 0 for p in changes.values()):
            return False
    return True


class _TrimSolve(NamedTuple):
    x: np.ndarray
    success: bool


class _Guard:
    """Keep the curvature fit's mean square and peak height errors separately
    for each set of samples. Use source areas and lengths for triangle
    and trim weights to avoid foreshortening in the projection plane.
    """

    def __init__(self, h, R, z, P, uv, tri, poles, triangle_precision=None, *, parent_poles=None):
        self.samples = []
        self.original_ratio = None
        self.refining = parent_poles is not None
        self.rim_groups = None
        self.match_lights = False
        self.sweep_lights = False
        self.common_solves = None
        self.zebra = None
        self.interior_bases = ()
        self.interior = ()
        self.peak = None
        self.trims = ()
        self.stripes = ()
        if triangle_precision is not None:
            self.peak = _PeakObjective(h, z, uv, tri, poles, triangle_precision)

        def add(B, y, w):
            w = w / w.sum()
            delta = B @ h - y
            self.samples.append((B, y, w, w @ (delta**2), abs(delta).max(), (B.T*w) @ B))

        add(R, z, np.ones(len(z)))
        a, b, c = P[tri].transpose(1, 0, 2)
        C = S._rowbasis(*poles, 5, *uv[tri].mean(1).T).toarray()
        add(C, z[tri].mean(1), np.linalg.norm(np.cross(b-a, c-a), axis=1))

        # Include hole boundaries. Keep midpoint accuracy separately
        # from the integral, especially on long edges crossing knots.
        edges = np.stack([tri.ravel(), np.roll(tri, -1, axis=1).ravel()], axis=1)
        pairs, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        i, j = pairs[counts == 1].T
        E = S._rowbasis(*poles, 5, *((uv[i] + uv[j])/2).T).toarray()
        lengths = np.linalg.norm(P[i] - P[j], axis=1)
        add(E, (z[i] + z[j])/2, lengths)
        if self.refining:
            self.peak.seed_vertices(h, R)
            rim = np.unique(pairs[counts == 1])
            # Midpoint knots move the Gauss stations. The new rule still
            # integrates the squared error exactly, but its maximum need
            # not protect the maximum at the original stations.
            edge, t, _ = _edge_rule(uv[i], uv[j], parent_poles)
            a, b = i[edge], j[edge]
            q = uv[a] + t[:, None]*(uv[b] - uv[a])
            B = S._rowbasis(*poles, 5, *q.T)
            y = z[a] + t*(z[b] - z[a])
            self.parent_trim = B, y, abs(B @ h - y).max()
        edge, t, w = _edge_rule(uv[i], uv[j], poles)
        i, j = i[edge], j[edge]
        q = uv[i] + t[:, None]*(uv[j] - uv[i])
        G = S._rowbasis(*poles, 5, *q.T).toarray()
        add(G, z[i] + t*(z[j] - z[i]), lengths[edge]*w)
        if self.refining:
            # A corner can have much steeper reflection changes than
            # the nearest centroid. Include trim vertices and the Gauss
            # stations of every new knot cell, including holes.
            self.rim_uv = np.vstack((uv[rim], q))
            self.rim_basis = None
            # The first vertex of each sampled segment identifies its loop.
            self.rim_sources = np.r_[rim, i]

    def trim_branch(self):
        """Start a separate trim solve with the contacts found on the span fit."""
        # Share the fixed bases, quadrature and Gram matrices. tighten
        # replaces each sample budget, and separation adds peak contacts.
        # correct rebuilds the zebra and rim objectives for every step.
        branch = copy(self)
        branch.samples = self.samples.copy()
        branch.peak = copy(self.peak)
        branch.peak.contacts = self.peak.contacts.copy()
        return branch

    def split_rim(self, uv, loops, *, match_lights=False, sweep_lights=False):
        """Keep an improving outer edge from masking a worsening cutout."""
        self.match_lights = match_lights
        self.sweep_lights = sweep_lights
        if len(loops) == 1:
            self.rim_groups = [slice(None)]
            return
        # The trim walk returns the original projected vertices exactly.
        owner = {tuple(q): k for k, loop in enumerate(loops) for q in loop}
        groups = np.array([owner[tuple(q)] for q in uv[self.rim_sources]])
        self.rim_groups = [np.flatnonzero(groups == k) for k in range(len(loops))]

    def guard_rim(self, h, poles, span):
        if self.rim_basis is None:
            self.rim_basis = _JetBasis(self.rim_uv, poles, span)
        jets = self.rim_basis @ h
        self.rims = [(rows, _ZebraObjective(jets[rows], self.rim_uv[rows], poles, span,
                                          match_lights=self.match_lights, sweep_lights=self.sweep_lights))
                     for rows in self.rim_groups or [slice(None)]]
        return all(obj.forms for _, obj in self.rims)

    def accepts_rim(self, h):
        jets = self.rim_basis @ h
        return all(obj.accepts(jets[rows]) for rows, obj in self.rims)

    def add_interior(self, sites, poles, span):
        self.interior_bases += tuple((uv, _JetBasis(uv, poles, span)) for uv in sites)

    def preserves_interior(self, before, after, normal):
        # Adding local heights to world-space poles can round them. Check
        # the two materialized surfaces at the same sites before promotion.
        faces = [classa._BSplineFace.from_surface(s) for s in (before, after)]
        for obj, _ in ((self.zebra, None), *self.interior):
            _, uv, _, span = obj.base
            old, new = (_height_jets(face.derivs(uv), normal, span) for face in faces)
            changes = obj._changes(new, reference=old)
            if changes is None or not all(p["upper"] <= 0 for p in changes.values()):
                return False
        return True

    def tighten(self, h, original_ratio):
        """Start light refinement at the achieved distance limits.

        Sample locations, Gram matrices and signed peak contacts are
        independent of the fitted heights. Only their budgets change.
        """
        self.original_ratio = original_ratio
        self.peak.reset(h)
        if self.refining:
            B, y, _ = self.parent_trim
            self.parent_trim = B, y, abs(B @ h - y).max()
        for i, (B, y, w, _, _, gram) in enumerate(self.samples):
            d = B @ h - y
            self.samples[i] = B, y, w, w @ (d*d), abs(d).max(), gram

    def accepts(self, h, field):
        if self.refining:
            B, y, peak = self.parent_trim
            if not abs(B @ h - y).max() <= peak:
                return False
        if self.original_ratio is not None:
            original = field.reshape(len(field), -1, 2, 2)[:, ::3] * self.original_ratio[:, None]
            if not (np.sum(original**2, axis=(0, 1, 3)) <= 1).all():
                return False
        for B, y, w, limit, peak, _ in self.samples:
            d = B @ h - y
            if not (abs(d).max() <= peak and w @ (d*d) <= limit):
                return False
        return True

    def _light_rows(self, trial, W, Q):
        """Separate interior contacts first, then the trim loops."""
        extra = []
        if self.interior:
            for obj, basis in ((self.zebra, W), *self.interior):
                jets = basis @ trial
                row = obj.separate_lights(jets, Q)
                if row is None and not extra:
                    row = obj.separate_changes(jets, Q)
                if row is not None:
                    extra.append(row)
        if self.sweep_lights and not extra:
            # The first rim sweep can add mode-specific constraints, even
            # inactive ones. All later solves belong to this branch alone.
            self.common_solves = None
            jets = self.rim_basis @ trial
            for rows, obj in self.rims:
                row = obj.separate_lights(jets[rows], Q)
                if row is not None:
                    extra.append(row)
            if self.sweep_lights == "continuous" and not extra:
                for rows, obj in self.rims:
                    row = obj.separate_changes(jets[rows], Q)
                    if row is not None:
                        extra.append(row)
        return extra

    def _exchange_lights(self, trial, W, Q, fit, bounds, remaining):
        """Return the remaining exchange budget and whether to solve again."""
        while remaining:
            extra = self._light_rows(trial, W, Q)
            if not extra:
                break
            bounds.extend(extra)
            remaining -= 1
            # A nonlinear peak can rise while its tangent constraint
            # has slack. A converged minimum remains a minimum when we
            # add strictly inactive rows. Keep them for the next solve.
            if not fit.success:
                return remaining, True
            for row in extra:
                slack = row["fun"](fit.x)
                if not (np.isfinite(slack) & (slack > 0)).all():
                    return remaining, True
        return remaining, False

    def step(self, h, W, dr, r):
        """Minimise the two stripe energies and optional peak terms,
        constraining the stripes individually and the quadratic data losses.
        Each loss divided by its reference is xᵀ H x + 2 gᵀ x + cost.
        """
        from scipy.optimize import minimize

        # If a loop has no resolvable budget, retain the variation fit.
        if any(trim.cap <= 2*trim.mesh.gap for trim in self.trims):
            return np.zeros_like(h)
        forms = []

        def stripes(slopes, values):
            for k in range(2):
                # Keep each light's x and y components for one stripe term.
                H, g = W.normal_equations(slopes[:, :, k], values[:, :, k])
                forms.append((H, g, np.sum(values[:, :, k]**2)))

        slopes = dr.reshape(len(r), -1, 2, 2, dr.shape[-1])
        values = r.reshape(len(r), -1, 2, 2)
        stripes(slopes, values)
        energies = len(forms)
        if self.zebra is not None:
            forms.extend(self.zebra.forms)
            if self.refining:
                for _, obj in self.rims:
                    forms.extend(obj.forms)
                for obj, _ in self.interior:
                    forms.extend(obj.forms)
        terms = len(forms)
        # Share the distance target without adding another objective
        # weight for each opening. The new constraints are checked again
        # on the actual surface, including shortened steps.
        for loop in self.stripes:
            models = loop.model(h)
            if not models:
                return np.zeros_like(h)
            forms.extend(models)
        peak_end = len(forms)
        if self.original_ratio is not None:
            # Retain the original four-light limits as constraints only.
            ratio = self.original_ratio
            stripes(slopes[:, ::3]*ratio[:, None, None], values[:, ::3]*ratio[:, None])
        for B, y, w, limit, _, gram in self.samples:
            if not limit:
                return np.zeros_like(h)
            d = B @ h - y
            forms.append((gram/limit, B.T @ (w*d)/limit, w @ (d*d)/limit))
        H, g, cost = map(np.asarray, zip(*forms))
        forms.clear()  # The stacked arrays now own the model.
        # Use the joint quadratic metric for scaling. Drop unsupported
        # control directions at the numerical rank of the joint form.
        e, Q = np.linalg.eigh(H.sum(axis=0))
        eps = np.finfo(float).eps
        keep = e > len(e)*eps*e[-1]
        Q = Q[:, keep] / np.sqrt(e[keep])
        if self.peak is not None:
            if not self.peak.limit:
                return np.zeros_like(h)
            # The last variable t bounds the absolute height error divided
            # by the reference peak. It has no effect on the control net.
            Q = np.column_stack((Q, np.zeros(len(h))))
        # Release the unprojected stack before the second multiplication.
        H = Q.T @ H
        H, g = H @ Q, g @ Q
        A, b = H[:terms].sum(axis=0), g[:terms].sum(axis=0)
        initial = np.zeros(Q.shape[1])
        if self.peak is not None:
            A[-1, -1] = 1.
            initial[-1] = 1.
        if self.zebra is not None:
            # Scale the concentrated peak objective per height control.
            # Leave constraints and the actual acceptance tests unscaled.
            A /= h.size
            b /= h.size
            if self.refining:
                # Spend the extra spans on the whole-triangle error.
                # Keep its normalized squared peak at unit weight.
                A[-1, -1] = 1.

        # Leave roundoff room inside each model constraint. Backtracking
        # still checks the original bounds against the actual trial.
        cap = 1 - np.sqrt(eps)
        objective, gradient = _quadratic_callbacks(A, b)
        if self.rim_groups is not None or self.stripes:
            # Share the normalized distance bound t with every local
            # stripe peak. Require its predicted squared ratio <= 2t-1,
            # the tangent below t² at t=1. This keeps the constraints
            # convex and asks for the same fractional gain on each loop.
            # The line search still remeasures all angles at every site.
            first = energies if self.rim_groups is not None else terms
            g[first:peak_end, -1] -= 1
            cost[first:peak_end] += 2
        margins, jacobian = _quadratic_callbacks(H, g, cap - cost)
        bounds = [dict(type="ineq", fun=margins, jac=jacobian)]
        trim_active = [set() for _ in self.trims]
        active = [np.zeros(len(y), bool) for _, y, *_ in self.samples]
        if self.peak is not None:
            bounds.append(self.peak.constraints(h, Q))
            if self.zebra is not None:
                # Reserve one interval for contact separation and another
                # for the final upper bound against the attained distance.
                target = 1 - 2*self.peak.mesh.gap/self.peak.limit
                if target <= 0:
                    return np.zeros_like(h)
                # The initial vector is the unit vector along t.
                bounds.append(_peak_inequalities(initial[None, :], target))
                if self.match_lights:
                    # Ask for the same fractional gain at each light as
                    # at the all-angle peaks: 1 + slope @ step <= t.
                    slopes = [obj.light_slopes for _, obj in self.rims]
                    if self.interior:
                        slopes = [self.zebra.light_slopes, *slopes]
                        slopes.extend(obj.light_slopes for obj, _ in self.interior)
                    rows = np.vstack(slopes) @ Q
                    rows[:, -1] = -1.
                    bounds.append(_peak_inequalities(rows, -1.))
            # Limit exchanges per model to the number of height controls.
            # Backtracking still checks the actual peak if this is reached.
            remaining = h.size
        index = 0
        while True:
            # Replay only the optimizer result. Each branch still separates
            # its own contacts and checks the actual surface during descent.
            common = self.common_solves
            if common is not None and index < len(common):
                fit = common[index]
            else:
                fit = minimize(objective, initial, method="SLSQP", jac=gradient,
                               constraints=_solver_constraints(bounds, initial), options=dict(ftol=eps**.75))
                if common is not None:
                    common.append(_TrimSolve(fit.x.copy(), fit.success))
            index += 1
            # A stalled model solve can still give a descent direction.
            # Only the exact checks below and in the line search accept it.
            step = Q @ fit.x
            if not np.isfinite(step).all():
                return np.zeros_like(h)
            # Add only violated peak rows. The remaining thousands of
            # samples need no dense constraints in the small solve.
            count = len(bounds)
            for mask, (B, y, _, _, peak, _) in zip(active, self.samples):
                add = (abs(B @ (h + step) - y) > peak) & ~mask
                if add.any():
                    mask |= add
                    d = (B[add] @ h - y[add])/peak
                    bounds.append(_peak_inequalities(B[add] @ Q / peak, cap-d, -cap-d))
            if len(bounds) != count:
                continue
            if self.peak is None or not remaining or not self.peak.separate(h + step, fit.x[-1]):
                if self.trims and remaining:
                    trial = h + step
                    upper = self.peak.upper_bound(trial)
                    for trim, seen in zip(self.trims, trim_active):
                        if upper > trim.cap:
                            extra = trim.separate(trial, h, Q, seen)
                            if extra is not None:
                                bounds.append(extra)
                    if len(bounds) != count:
                        initial = fit.x
                        remaining -= 1
                        continue
                if (self.interior or self.sweep_lights) and remaining:
                    remaining, resolve = self._exchange_lights(h + step, W, Q, fit, bounds, remaining)
                    if resolve:
                        initial = fit.x
                        continue
                # The final correction starts on every RMS limit. If a
                # stalled solve moves outward, convexity rules out even
                # a shortened step along that direction.
                if self.zebra is not None and any(
                        (w*(B @ h - y)) @ (B @ step) > 0 for B, y, w, *_ in self.samples):
                    return np.zeros_like(h)
                return step
            bounds[1] = self.peak.constraints(h, Q)
            remaining -= 1
            initial = fit.x


def _reflection_checks(guard):
    """Independent vetoes on a trial net and its already computed centroid jets."""
    if guard.zebra is not None:
        yield lambda h, jets: guard.zebra.accepts(jets)
    if guard.refining:
        yield lambda h, jets: guard.accepts_rim(h)
    for obj, basis in guard.interior:
        yield lambda h, jets, obj=obj, basis=basis: obj.accepts(basis @ h)
    for loop in guard.stripes:
        yield lambda h, jets, loop=loop: loop.accepts(h)


def _iterate(h, W, R, z, band, residual, rounds, peak=None, *, jacobian=None, loss="quadratic", guard=None):
    """Gauss-Newton and backtracking for each of the panel energies."""
    trail = []
    objective = guard.peak if guard is not None else None
    jets = W @ h
    r = residual(jets)
    for _ in range(rounds):
        # All points are independent. Differentiate with respect to
        # nine jet entries, then apply the exact spline chain rule.
        if jacobian is not None:
            dr = jacobian(jets)
        else:
            dr = np.stack([residual(jets + 1j*1e-30*d).imag / 1e-30 for d in np.eye(9)], -1)
        delta = R @ h - z
        if guard is not None:
            step = guard.step(h, W, dr, r)
        elif isinstance(W, _JetBasis):
            H, g = W.normal_equations(dr, r)
            step = _normal_step(H, g, R, delta, band, loss)
            if loss == "cubic" and g @ step >= 0:
                # Reweighting can give an uphill direction or infeasible
                # discrepancy. Try ordinary RMS if no step succeeded yet.
                if trail:
                    break
                step = _normal_step(H, g, R, delta, band)
        else:
            J = (dr @ W).reshape(r.size, -1)
            if peak is None:
                step = _dense_step(J, r.ravel(), R, delta, band)
            else:
                step = _balanced_step(h, J, r.ravel(), R, delta, band, peak)
            del J
        del dr
        if not step.any():
            break
        value = np.sum(r*r)
        if objective is not None:
            value += (objective.upper/objective.limit)**2
            checks = list(_reflection_checks(guard))
        fraction = 1.
        while fraction > np.sqrt(np.finfo(float).eps):
            trial = h + fraction*step
            fraction /= 2
            if peak is not None:
                error = R @ trial - z
                if not (abs(error).max() <= peak and np.mean(error**2) <= band**2):
                    continue
            if objective is not None:
                # Separation usually has the full step's bound already.
                # Check each shorter step on its own before evaluating
                # every stripe when the distance budget is tight.
                upper = objective.upper_bound(trial)
                if not upper <= objective.limit:
                    continue
                if not all(trim.accepts(trial, upper) for trim in guard.trims):
                    continue
            jets = W @ trial
            field = residual(jets)
            squared = field**2
            cost = np.sum(squared)
            if not cost < value:
                continue
            if peak is None:
                break
            # Neither component may exceed its starting energy.
            terms = np.sum(squared.reshape(len(field), -1, 2, 2), axis=(0, 1, 3))
            if not terms.max() <= 1 or (guard is not None and not guard.accepts(trial, field)):
                continue
            if objective is None:
                break
            cost += (upper/objective.limit)**2
            if not cost < value:
                continue
            # The same local peak often blocks several successive halvings.
            # Try that check first on the next fraction of this step.
            # Only the order carries over. Every check must pass again.
            for i, accepts in enumerate(checks):
                if not accepts(trial, jets):
                    checks.insert(0, checks.pop(i))
                    break
            else:
                objective.upper = upper
                break
        else:
            break
        h, r = trial, field
        trail.append(float(cost))
        if value - cost <= np.sqrt(np.finfo(float).eps)*value:
            break
    return h, trail


class _TrimMode(NamedTuple):
    rounds: int
    match_lights: bool
    sweep_lights: bool | str
    protect_interior: bool = False


def _check_light_rounds(light_rounds, triangle_precision, zebra_refine=False, span_refine=False,
                        trim_rounds=0, match_lights=False, sweep_lights=False, protect_trims=False,
                        protect_stripes=False, protect_interior=False):
    if not isinstance(protect_trims, (bool, np.bool_)) or (protect_trims and triangle_precision is None):
        raise ValueError("protect_trims must be a boolean and requires triangle_precision when enabled")
    if not isinstance(protect_stripes, (bool, np.bool_)) or (protect_stripes and triangle_precision is None):
        raise ValueError("protect_stripes must be a boolean and requires triangle_precision when enabled")
    if isinstance(light_rounds, bool) or not isinstance(light_rounds, (int, np.integer)) or light_rounds < 0:
        raise ValueError("light_rounds must be a nonnegative integer")
    if light_rounds and triangle_precision is None:
        raise ValueError("light_rounds requires guarded fitting with triangle_precision")
    if not isinstance(zebra_refine, (bool, np.bool_)):
        raise ValueError("zebra_refine must be a boolean")
    if zebra_refine and not light_rounds:
        raise ValueError("zebra_refine requires positive light_rounds")
    if not isinstance(span_refine, (bool, np.bool_)) or (span_refine and not zebra_refine):
        raise ValueError("span_refine must be a boolean and requires zebra_refine when enabled")
    if isinstance(trim_rounds, bool) or not isinstance(trim_rounds, (int, np.integer)) or trim_rounds < 0:
        raise ValueError("trim_rounds must be a nonnegative integer")
    if trim_rounds and not span_refine:
        raise ValueError("trim_rounds requires span_refine")
    if not isinstance(match_lights, (bool, np.bool_)) or (match_lights and not trim_rounds):
        raise ValueError("match_lights must be a boolean and requires positive trim_rounds when enabled")
    if not isinstance(protect_interior, (bool, np.bool_)) or (protect_interior and not match_lights):
        raise ValueError("protect_interior must be a boolean and requires match_lights when enabled")
    mode = isinstance(sweep_lights, str) and sweep_lights in ("thirds", "continuous")
    if not (isinstance(sweep_lights, (bool, np.bool_)) or mode) or (sweep_lights and not match_lights):
        raise ValueError("sweep_lights expects a boolean, 'thirds' or 'continuous' and needs match_lights when enabled")


def fit_panel(points, triangles, band=0.5, poles=(10, 10), *, energy="highlight", rounds=5, loss="quadratic",
              triangle_precision=None, light_rounds=0, zebra_refine=False, span_refine=False,
              trim_rounds=0, match_lights=False, sweep_lights=False, protect_trims=False, protect_stripes=False,
              protect_interior=False):
    """Fit the height of one shallow open panel. Return a trim-ready Surface.

    Start with fit_scattered_panel. Use a soft squared height penalty
    targeting 'band' mm RMS over the source vertices. Integrate the
    smoothness term on projected triangle centroids, excluding holes and
    unsupported corners. 'variation' uses fairfit's curvature residual.
    With loss='cubic', increase the squared-error weight in proportion
    to distance beyond the band. This targets peaks without imposing
    a pointwise limit. Checked on the six trimmed Carrera paint faces.
    'balanced' follows that fit with up to 'rounds' angular updates,
    normalizing the two stripe energies separately. It holds both RMS
    and peak vertex errors to the variation fit's values. 'guarded'
    additionally keeps RMS and peak errors at triangle centroids and
    trim edge midpoints within the corresponding variation errors.
    RMS uses source area and edge length respectively. It also limits
    integrated squared height error along the trim, including holes.
    For 'guarded', supply triangle_precision in mm to also minimize
    squared peak height error across whole source triangles, normalized
    by the variation peak squared. Bound that error at fixed projected
    coordinates to the requested precision. Otherwise peaks are sampled.
    With triangle_precision and protect_trims, constrain the peak miss
    on each complete trim loop separately to its attained value on the
    variation fit. Keep those limits fixed through all later refinements.
    trimLimitsMm and trimUpperMm report the reference lower and final
    upper bounds in 3D, exterior first. trimReferenceKept marks an
    unchanged variation net, whose bounds can overlap. This option
    can trade some reflection quality for fidelity at an opening.
    With triangle_precision and protect_stripes, every changed fit must
    reduce the variation fit's worst direction and log-spacing rates
    separately on each trim loop. Search all light angles on its vertices
    and original Gauss stations. Keep these sites through knot insertion.
    Individual angles and positions between samples can still get worse.
    This can sacrifice some distance improvement for smoother reflections.
    With a triangle precision, 'light_rounds' adds up to that many steps
    with twelve light directions. Keep the four-light curvature limits,
    tighten all distance budgets to the peak fit and normalize the new
    stripe and peak terms at that fit. 'lightTrail' records the separate
    objective history. Zero leaves the original four-light fit unchanged.
    With positive light_rounds, zebra_refine tries one further step against
    the two worst rates over all light angles at the centroids. Require
    both peaks to fall while holding the achieved distance limits and
    both four- and twelve-light energies. See zebraAccepted for the result.
    With zebra_refine, span_refine tries another correction after inserting
    one midpoint knot per span in both directions. It prioritizes the
    normalized peak distance and keeps the same checks relative to the
    current fit. Both all-angle peaks must also fall on the trim vertices
    and new trim quadrature stations considered together. These sampled
    checks do not bound peaks between stations. Only a successful step
    increases the control count.
    spanAccepted reports that decision independently of zebraAccepted.
    After successful span refinement, trim_rounds allows further steps
    on that same net. Both peaks must fall at the centroids and on each
    sampled trim loop separately. Tighten all budgets after each accepted
    step and stop on the first failure. With this option trimPeakTrailMm
    lists the 3D distance upper bounds of the accepted extra steps.
    With match_lights, those steps must also preserve or lower each
    loop's two sampled maxima at each of the twelve fitting lights.
    Set sweep_lights=True to extend this check to every whole degree in
    the half turn. With sweep_lights='thirds', protect every third of a
    degree and keep adding rows for rising lights hidden by active ones
    within the same exchange budget. This can require more solves.
    Rates at intermediate angles or between trim samples can still rise.
    With sweep_lights='continuous', keep that grid and add constraints
    at increases between lights. Require a nonpositive upper bound on
    the change of each loop maximum across the entire half turn before
    accepting a step. A negative change at every angle on these sites
    does not bound the change between spatial samples.
    With match_lights, protect_interior also guards both interior peak
    rates at matching lights over the entire half turn during the extra
    trim steps. Guard the centroid and off-centre groups of the degree-three
    triangle rule separately. Also check the vertices, edge midpoints and
    the middle three-point orbit of the degree-eight rule as separate groups.
    If any extra interior check fails, retry from the same incumbent with
    all three groups in the model. When combined with sweep_lights='continuous',
    also guard centroids on triangles touching any trim vertex separately
    from the remaining centroids. Protect the vertices and edge midpoints
    of each trim loop separately at every light. A failed regional or trim
    check adds just that group to the model. Recheck the remaining groups
    after every retry. If a partial retry stalls, try one last solve with
    every remaining group. If the checks pass before that full model
    is needed, try to remove any rise at non-trim vertices and near
    the corners of interior triangles. Keep the checked step if this
    extra solve fails. Between sites the rates can still rise.
    'maxDeviation' still measures vertices. 'trianglePeak' reports the
    corresponding-point distance bounds for the returned surface in 3D.
    Check the exported trim independently.
    """
    result, = _panel_fits(points, triangles, band, poles, energy=energy, rounds=rounds, loss=loss,
                          triangle_precision=triangle_precision, light_rounds=light_rounds,
                          zebra_refine=zebra_refine, span_refine=span_refine, protect_trims=protect_trims,
                          protect_stripes=protect_stripes,
                          trim_modes=[_TrimMode(trim_rounds, match_lights, sweep_lights, protect_interior)])
    return result


def _panel_fits(points, triangles, band, poles=(10, 10), *, energy, rounds=5, loss, triangle_precision,
                light_rounds, zebra_refine, span_refine, protect_trims, trim_modes, protect_stripes=False):
    """Solve the common span once for a panel and loss. Return fits in mode order.

    Only the extra trim steps depend on the options in _TrimMode. The
    benchmark reads the surfaces without changing their shared geometry.
    """
    if triangle_precision is not None:
        if (energy != "guarded" or isinstance(triangle_precision, (bool, np.bool_))
                or not np.isfinite(triangle_precision) or triangle_precision <= 0):
            raise ValueError("triangle_precision requires guarded fitting and a positive finite value")
    if loss not in ("quadratic", "cubic"):
        raise ValueError("expected quadratic or cubic loss")
    if energy not in ("highlight", "variation", "balanced", "guarded"):
        raise ValueError("expected highlight, variation, balanced or guarded")
    if isinstance(rounds, bool) or not isinstance(rounds, (int, np.integer)) or rounds < 1:
        raise ValueError("rounds must be a positive integer")
    trim_modes = tuple(_TrimMode(*mode) for mode in trim_modes)
    for mode in trim_modes:
        _check_light_rounds(light_rounds, triangle_precision, zebra_refine, span_refine, mode.rounds,
                            mode.match_lights, mode.sweep_lights, protect_trims, protect_stripes, mode.protect_interior)
    P = np.asarray(points, float)
    start = S.fit_scattered_panel(P, band, poles)
    uv = start.sample_uv
    loops, _ = S._panel_loops(uv, triangles)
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
    # Both constrained passes use the variation fit as a hard reference.
    # Match the variation reference's summation order for each loss.
    # Last-bit differences can activate a different peak contact.
    basis = _JetBasis if energy == "highlight" or loss == "cubic" else _jets
    centres = corners.mean(1)
    W = basis(centres, poles, span)

    def residual(jets):
        if energy != "highlight":
            return fairfit.graph_variation(jets, area)
        field = zebra_field(jets, np.linalg.norm(span))
        return field.reshape(len(area), -1) * np.sqrt(area[:, None] / field.shape[1])

    def jacobian(jets):
        return _zebra_jacobian(jets, np.linalg.norm(span)) * np.sqrt(area[:, None, None] / len(_ANGLES))

    h, trail = _iterate(h0.copy(), W, R, z, band, residual, rounds,
                        jacobian=jacobian if energy == "highlight" else None, loss=loss)
    if protect_trims or protect_stripes:
        reference = start.with_poles(start.poles + (h-h0).reshape(*poles, 1)*normal)
    stripes = ()
    if protect_stripes:
        face = classa._BSplineFace.from_surface(reference)
        stripes = [_TrimStripes(loop, poles, span, face, normal) for loop in loops]
    if protect_trims:
        from .panelerror import _loop_peak

        outlines = _trim_indices(loops, triangles, uv)

        def bounds(surface):
            ev = classa._BSplineFace.from_surface(surface)
            return [_loop_peak(ev, P[idx], uv[idx], triangle_precision) for idx in outlines]

        limits = [p["lower"] for p in bounds(reference)]

        def protect(checks, shape):
            checks.trims = [_TrimLimit(uv[idx], z[idx], shape, triangle_precision, limit)
                            for idx, limit in zip(outlines, limits)]

    light_trail = []
    zebra_accepted = False
    correct = None
    if energy in ("balanced", "guarded"):
        # Set relative weights from training samples alone. A spacing
        # field with a high absolute rate must not drown out direction.
        diff = R @ h - z
        peak = float(np.max(np.abs(diff)))
        rms = float(np.sqrt(np.mean(diff**2)))
        size = np.linalg.norm(span)
        weights = np.sqrt(area[:, None, None, None])
        angles = _ANGLES
        field = weights * zebra_field(W @ h, size, angles)
        scale = np.sqrt(np.sum(field**2, axis=(0, 1, 3)))

        def balanced(jets):
            values = weights * zebra_field(jets, size, angles) / scale[:, None]
            return values.reshape(len(area), -1)

        trail = []
        if rms and scale.min() > 0:
            if energy == "guarded":
                if not isinstance(W, _JetBasis):
                    W = _JetBasis(centres, poles, span)
                guard = _Guard(h, R, z, P, uv, np.asarray(triangles), poles, triangle_precision)

                if protect_trims:
                    protect(guard, poles)
                guard.stripes = stripes

                def guarded_jacobian(jets):
                    # Bound the mirror-law temporaries by processing a
                    # block of samples at a time. Write the weighted rows
                    # in place in the final light, rate, axis order.
                    dr = np.empty((len(jets), len(angles)*4, 9))
                    block = max(1, S._BASIS_CACHE_MAX_ENTRY // dr[0].nbytes)
                    factors = (weights / scale[:, None])[..., None]
                    for start in range(0, len(jets), block):
                        rows = slice(start, start+block)
                        slopes = _zebra_jacobian(jets[rows], size, angles)
                        np.multiply(slopes.reshape(-1, len(angles), 2, 2, 9), factors[rows],
                                    out=dr[rows].reshape(-1, len(angles), 2, 2, 9))
                        del slopes
                    return dr

                h, trail = _iterate(h, W, R, z, rms, balanced, rounds, peak,
                                    jacobian=guarded_jacobian, guard=guard)
                if light_rounds:
                    angles = _REFINED_ANGLES
                    field = weights * zebra_field(W @ h, size, angles)
                    original = scale
                    scale = np.sqrt(np.sum(field**2, axis=(0, 1, 3)))
                    if scale.min() > 0:
                        guard.tighten(h, scale / original)
                        h, light_trail = _iterate(h, W, R, z, rms, balanced, light_rounds, peak,
                                                 jacobian=guarded_jacobian, guard=guard)
                if zebra_refine:
                    def correct(current, basis, rows, checks, shape):
                        nonlocal scale
                        jets = basis @ current
                        field = weights * zebra_field(jets, size, angles)
                        scale = np.sqrt(np.sum(field**2, axis=(0, 1, 3)))
                        four = np.sqrt(np.sum(field[:, ::3]**2, axis=(0, 1, 3)))
                        if not checks.interior_bases:
                            checks.zebra = _ZebraObjective(jets, centres, shape, span)
                        else:
                            checks.zebra = _ZebraObjective(jets, centres, shape, span, match_lights=True,
                                                           sweep_lights="continuous")
                            checks.interior = [
                                (_ZebraObjective(B @ current, q, shape, span, match_lights=True,
                                                 sweep_lights="continuous"), B)
                                for q, B in checks.interior_bases]
                            if not all(obj.forms for obj, _ in checks.interior):
                                return current, False
                        del jets, field
                        if not (four.min() > 0 and checks.zebra.forms):
                            return current, False
                        if checks.refining and not checks.guard_rim(current, shape, span):
                            return current, False
                        if checks.refining and checks.rim_groups is None:
                            # A new guard already has the current distances.
                            checks.original_ratio = scale / four
                        else:
                            checks.tighten(current, scale / four)
                        trial, accepted = _iterate(current, basis, rows, z, rms, balanced, 1, peak,
                                                   jacobian=guarded_jacobian, guard=checks)
                        return trial, bool(accepted)

                    h, zebra_accepted = correct(h, W, R, guard, poles)
            else:
                if loss == "cubic":
                    W = _jets(centres, poles, span)
                h, trail = _iterate(h, W, R, z, rms, balanced, rounds, peak)

    def finish(base, initial, heights, rows):
        shape = base.poles.shape[:2]
        result = base.with_poles(base.poles + (heights-initial).reshape(*shape, 1)*normal)
        result.sample_uv = uv
        error = np.abs(rows @ heights - z)
        result.fit = dict(start.fit, energy=energy, loss=loss, trail=trail.copy(), poles=list(shape),
                          maxDeviation=float(error.max()), rmsDeviation=float(np.sqrt(np.mean(error**2))),
                          meanDeviation=float(error.mean()))
        if triangle_precision is not None:
            from .panelerror import triangle_peak
            result.fit["trianglePeak"] = triangle_peak(result.face(), P, triangles, uv, triangle_precision)
        return result

    result = finish(start, h0, h, R)
    if span_refine:
        result.fit["spanAccepted"] = False
    if span_refine and correct is not None:
        # The projection and source triangles stay fixed across insertion.
        # Keep their contact locations, including peaks between vertices.
        # The coarse basis rows and distance bounds do not transfer.
        contacts = tuple(guard.peak.contacts)
        # The finished surface is the fallback. Drop the coarse sample
        # matrices and jets before building their larger replacements.
        del guard, W, R, field
        # The odd knots of the doubled uniform grid split each quintic
        # span without changing the surface or moving any UV station.
        knots = [S._knots(2*n-5, 5, False)[0][1::2] for n in poles]
        fine = result.insert_knots(*knots)
        shape = fine.poles.shape[:2]
        initial = ((fine.poles - origin) @ normal).ravel()
        rows = S._rowbasis(*shape, 5, *uv.T).toarray()
        basis = _JetBasis(centres, shape, span)
        checks = _Guard(initial, rows, z, P, uv, np.asarray(triangles), shape,
                        triangle_precision, parent_poles=poles)
        if protect_trims:
            protect(checks, shape)
        checks.stripes = stripes
        for loop in stripes:
            loop.rebase(shape)
        checks.peak.seed_contacts(contacts)

        def advance(current, incumbent, guard):
            trial, accepted = correct(current, basis, rows, guard, shape)
            if not accepted:
                return None
            # Recheck in 3D against the last accepted surface. Subdivision
            # on the new knots can change the interval at the same shape.
            candidate = finish(fine, initial, trial, rows)
            if not (candidate.fit["trianglePeak"]["upper"] < incumbent.fit["trianglePeak"]["lower"]
                    and candidate.fit["maxDeviation"] <= incumbent.fit["maxDeviation"]
                    and candidate.fit["rmsDeviation"] <= incumbent.fit["rmsDeviation"]):
                return None
            if guard.interior and not guard.preserves_interior(incumbent, candidate, normal):
                return None
            candidate.fit["spanAccepted"] = True
            return trial, candidate

        first = advance(initial, result, checks)
        if first is not None:
            span_heights, result = first

    # Matching modes start from the same span with the same twelve rim
    # lights. Until rim separation, only the interior option changes the
    # model. Keep the shared prefix local to this panel and loss.
    matched = [m.protect_interior for m in trim_modes if m.rounds and m.match_lights]
    common = {key: [] for key in set(matched) if matched.count(key) > 1}
    results = []
    for mode in trim_modes:
        fitted = result
        trim_trail = []
        if mode.rounds and result.fit["spanAccepted"]:
            current = span_heights
            branch = checks.trim_branch() if len(trim_modes) > 1 else checks
            branch.split_rim(uv, loops, match_lights=mode.match_lights, sweep_lights=mode.sweep_lights)
            pending = []
            corner_sites = ()
            if mode.protect_interior:
                # Keep the (3, 1, 1)/5 sites separate from the centroids.
                other = (corners.sum(1, keepdims=True) + 2*corners)/5
                branch.add_interior([other.reshape(-1, 2)], shape, span)
                pending.append(_extra_sites(corners))
                if mode.sweep_lights == "continuous":
                    # The pooled centroid peak can move from the interior
                    # to a trim. Include corner contacts on holes as well
                    # as the outer boundary. Skip a redundant pooled check.
                    adjacent = np.isin(triangles, branch.rim_sources).any(axis=1)
                    if adjacent.any() and not adjacent.all():
                        pending.extend(((centres[~adjacent],), (centres[adjacent],)))
                        # A trim vertex can dominate the pooled vertex peak.
                        # Bisect the gap from each interior triangle corner
                        # to its corresponding off-centre degree-three site.
                        inside = np.setdiff1d(triangles, branch.rim_sources)
                        near = (corners[~adjacent] + other[~adjacent])/2
                        corner_sites = (uv[inside], near.reshape(-1, 2))
                    # A decreasing peak on the pooled rim can mask a rise
                    # on a cutout, or at midpoints between high corners.
                    for loop in loops:
                        midpoints = loop + .5*(np.roll(loop, -1, axis=0) - loop)
                        pending.extend(((loop,), (midpoints,)))
            if mode.match_lights:
                branch.common_solves = common.get(mode.protect_interior)
            for _ in range(mode.rounds):
                update = advance(current, fitted, branch)
                # Retries and later rounds start with branch-specific contacts.
                branch.common_solves = None
                while update is not None and pending:
                    # Keep the three extra site checks together. Each trim
                    # or region enters the solve independently. Once added,
                    # the model checks it on the actual world-space poles
                    # of every later candidate. Each set can trigger one retry.
                    remaining, failed = [], []
                    for groups in pending:
                        if _preserves_sites(fitted, update[1], normal, span, groups):
                            remaining.append(groups)
                        else:
                            failed.extend(groups)
                    if not failed:
                        # With the pending checks satisfied, spend at most
                        # one more solve on interior corners. Isolate new
                        # contacts so a failed retry cannot affect later steps.
                        if corner_sites and not _preserves_sites(fitted, update[1], normal, span, corner_sites):
                            retry = branch.trim_branch()
                            retry.add_interior(corner_sites, shape, span)
                            candidate = advance(current, fitted, retry)
                            if candidate is not None and all(
                                    _preserves_sites(fitted, candidate[1], normal, span, g) for g in pending):
                                update, branch = candidate, retry
                                corner_sites = ()
                        break
                    pending = remaining
                    branch.add_interior(failed, shape, span)
                    update = advance(current, fitted, branch)
                    if update is None and pending:
                        # Each group also contributes to the objective.
                        # Modelling all of them can steer a stalled step
                        # toward a direction that passes every check.
                        branch.add_interior([q for groups in pending for q in groups], shape, span)
                        pending = []
                        update = advance(current, fitted, branch)
                if update is None:
                    break
                current, fitted = update
                trim_trail.append(fitted.fit["trianglePeak"]["upper"])
        if fitted is result and len(trim_modes) > 1:
            # A rejected correction shares the unchanged geometry, but
            # the span reference must never pick up a trim trail.
            fitted = copy(result)
            fitted.fit = deepcopy(result.fit)
        if protect_trims or protect_stripes:
            kept = np.array_equal(fitted.poles, reference.poles)
        if protect_stripes and not kept:
            # Adding the local heights to world coordinates rounds poles.
            # Verify the returned net, including after knot insertion.
            face = classa._BSplineFace.from_surface(fitted)
            if not all(_improves_peaks(loop.measure(face, normal), loop.limits) for loop in stripes):
                raise ValueError("could not verify trim stripe limits on the fitted surface")
        if protect_trims:
            peaks = bounds(fitted)
            if not kept and not all(p["upper"] <= limit for p, limit in zip(peaks, limits)):
                raise ValueError("could not verify trim limits on the fitted surface")
            fitted.fit.update(trimLimitsMm=limits.copy(), trimUpperMm=[p["upper"] for p in peaks],
                              trimReferenceKept=kept)
        if mode.rounds:
            fitted.fit["trimPeakTrailMm"] = trim_trail
        if light_rounds:
            fitted.fit["lightTrail"] = light_trail.copy()
        if zebra_refine:
            fitted.fit["zebraAccepted"] = zebra_accepted
        results.append(fitted)
    return results
