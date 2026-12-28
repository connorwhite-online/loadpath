"""Fair a panel using the reflected angle of parallel strip lights.

For phase theta the contours are the stripes. The vector grad theta is
normal to them and its length k is the angular frequency in radians/mm.
Its derivative is the covariant Hessian. In a tangent frame the squared
norm splits into |grad k|^2 and k^2 times the squared rate of turn of
the stripe direction. This stays meaningful as the frequency goes to
zero. Evaluate on the surface, without wrapping or tracing stripe lines.
Checked on a cylindrical section, a stationary phase on a cubic graph,
a translated parabola with a singular light direction, a rational
periodic spline, a skew parabolic corner and six reopened Carrera scans.
Checked fixed inspection grids, including inset lines and knot spans,
against fresh sampling across changing views on six reopened Carrera
faces, a folded chart and a rational patch. Compared batched views with
separate one-light and multi-light calls on these surfaces, including
singular directions and tied peaks.
Compared compiled peak locations and area statistics with NumPy on
these scans and on rational spline patches. Checked perimeter refinement
on a stationary cubic and local interior refinement on a modulated cubic.
Compared both with dense scans on reopened Carrera panels. Checked
competing interior peaks against complete subdivisions on a paraboloid
and six reopened Carrera panels. Checked tiled interior scans on a
compact cubic ridge and against Open Cascade derivatives on these panels.
Checked local refinement after a full scan on a modulated cubic, a skew
parabolic corner and against finer scans on the six reopened panels.
Checked the first interior lines against explicit samples on a weighted
periodic spline and Open Cascade derivatives on the six reopened panels.
Checked gap midpoint refinement against direct samples on a cubic ridge
and Open Cascade derivatives on the six reopened Carrera panels.
Compared short gap rankings with stable sorts on tied and masked grids.
Compared compiled and NumPy peak selection with direct eight-neighbour
checks on masked grids and with sweeps on six reopened Carrera panels.
Checked perimeter span probes on a narrow cubic ridge and against
Open Cascade derivatives on the six reopened Carrera panels.
Checked local perimeter refinement against full subdivisions on a
cubic, singular light directions and six reopened Carrera panels.
Compared batched edge subdivisions with individual windows on
nonuniform grids, including gaps only a few floats wide.
Checked competing perimeter maxima on a tilted parabola and sparse
scans against full subdivisions of the same panels. Compared perimeter
rankings with explicit walks on tied and masked rings and Open Cascade
derivatives on the reopened panels.
Checked shared refinement grids against separate evaluations on these panels,
rational splines, periodic seams and collapsed edges. Checked batched
curvature frames against separate lights on a folded chart and against
unbatched sweeps on the reopened panels.
Checked singular boundary filtering on triangular polynomial and rational
patches, periodic seams and triangular regions of the reopened panels.
Checked tangent rank at interior folds on planar and parabolic charts,
weighted splines and folded spans of the reopened Carrera windows.
Compared fused peak searches and area sums with separate NumPy lights
on oblique and masked charts and sweeps on the reopened panels.
Checked vectorized sample loops against scalar scans and fits on the
six windows, including unweighted peak locations and STEP readback.
Checked fixed-slope stripe derivatives against NumPy and direct complex
steps and compared the resulting fits on the six Carrera windows.
Checked direct complex Hessian writes against separate phase arrays
on oblique and singular lights and both slope steps of the six fits.
Checked four-direction compression against full angular normal equations
and dense light sweeps on the six Carrera windows.
Checked span probes on a compact cubic ridge, a folded chart and
the six reopened Carrera panels against denser interior grids.
Checked blocked light projections against separate matrix-vector products
and compared full, local and perimeter sweeps on the reopened panels.
Compared batched area reports with individual NumPy reductions on tied
and masked grids and with the original sweeps on six reopened STEP faces.
Checked peak and area reductions across light blocks against separate
NumPy lights on tied, masked and overflow-prone samples and against
Open Cascade derivatives on the six reopened panels.
Checked single-site light blocks against separate lights at a singular
phase and in corner refinements on the six reopened Carrera panels.
Checked fused graph phase blocks against separate lights on near-grazing
graphs and the vertex and midpoint retries on the Carrera trims.
Compared packed span frames with NumPy on rational
splines and both sets of six reopened Carrera C3 networks.
Checked selective NumPy replay against separate lights on a parabolic
mirror and oblique sweeps with a singular reflection on each Carrera panel.
"""
from functools import lru_cache
from itertools import repeat

import numpy as np

from . import fairfit


def _unit(vector):
    x = np.asarray(vector, float)
    norm = np.linalg.norm(x)
    if x.shape != (3,) or not np.isfinite(norm) or not norm:
        raise ValueError("expected a finite nonzero direction")
    return x / norm


# Keep a gradient and symmetric Hessian as pairs and triples. The same
# formulas work on columns in NumPy and on one sample in the compiled loop.
def _shape_square(b):
    u, v, w = b
    vv = v*v
    return u*u + vv, v*(u+w), vv + w*w


def _projection(t, b, square, a, p, q):
    """Value, gradient and Hessian of n dot ray in the surface frame.

    The Weingarten equation gives dn = -B. A second derivative has
    tangential component -grad B and normal component -B squared.
    """
    u, v, w = b

    def second(j):
        return -t[j]*p - t[j+1]*q - square[j]*a

    return a, (-u*p - v*q, -v*p - w*q), (second(0), second(1), second(2))


def _normal_projection(t, frame, ray, square=None):
    n, e, f, b = frame
    if t.ndim != 2 or t.shape[1] != 4:
        raise ValueError("expected four components of the curvature gradient")
    if square is None:
        square = _shape_square(b.T)
    return _projection(t.T, b.T, square, n @ ray, e @ ray, f @ ray)


def _sym(a, b):
    """Sum of the two outer products, upper triangle."""
    return 2*a[0]*b[0], a[0]*b[1] + a[1]*b[0], 2*a[1]*b[1]


def _view_terms(view):
    """Reflected component along the view, independent of strip angle."""
    a, da, dda = view
    aa = _sym(da, da)

    def second(j):
        return 4*a*dda[j] + 2*aa[j]

    return 2*a*a - 1, (4*a*da[0], 4*a*da[1]), (second(0), second(1), second(2))


def _phase_components(view, across, terms):
    """Derivatives of atan2(y, x), with denominators factored out.

    x and y are components of 2 (n dot view) n - view in the plane
    perpendicular to the light strips. Differentiate on either side of
    the phase cut identically. No conjugation, for complex-step slopes.
    """
    a, da, dda = view
    b, db, ddb = across
    x, dx, ddx = terms
    y = 2*a*b
    m = x*x + y*y

    def first(j):
        dy = 2*(b*da[j] + a*db[j])
        return x*dy - y*dx[j], x*dx[j] + y*dy

    g0, z0 = first(0)
    g1, z1 = first(1)
    g = g0, g1
    correction = _sym(g, (z0, z1))
    ab = _sym(da, db)

    def second(j):
        ddy = 2*(b*dda[j] + a*ddb[j] + ab[j])
        # Keep m on the left even for long complex steps. NumPy can
        # reverse the multiply when reusing a temporary in place.
        term = x*ddy - y*ddx[j]
        return m*term - correction[j]

    return g, (second(0), second(1), second(2)), m


def _phase(view, across, terms=None):
    if terms is None:
        terms = _view_terms(view)
    g, h, m = _phase_components(view, across, terms)
    return np.stack(g).T, np.stack(h).T, m[:, None]


# Four lights amortized block setup on the Carrera sweeps.
_MIN_BLOCK_LIGHTS = 4


def _strip_blocks(n, e, f, axes):
    """Return batches of three projected columns per light, or None for separate products."""
    if len(axes) < _MIN_BLOCK_LIGHTS:
        return None
    from .surfacing import _probe_block_size, _probe_blocks
    # Budget two copies of the 16 frame and gradient components
    # per light to leave room for packed columns and projections.
    block = _probe_block_size(2 * 16 * n.itemsize * len(n))
    if block < _MIN_BLOCK_LIGHTS:
        return None

    def project(part):
        # Keep one column per product. A wide multiply can round
        # differently at a singular phase or split a tied maximum.
        rays = axes[part, :, None]
        return tuple((a @ rays)[..., 0] for a in (n, e, f))

    return ((part, project(part)) for part in _probe_blocks(len(axes), block))


def _strip_projections(n, e, f, axes):
    """Project a sweep in light order, including repeated and masked rays."""
    blocks = _strip_blocks(n, e, f, axes)
    if blocks is None:
        for axis in axes:
            yield n @ axis, e @ axis, f @ axis
    else:
        for _, dots in blocks:
            yield from zip(*dots)
            del dots


def _direction2(p, q, xx, xy, yy):
    """Squared projection of the Hessian columns perpendicular to the phase gradient."""
    return (q*xx - p*xy)**2 + (q*xy - p*yy)**2


def _sphere(value, p, q):
    # The Hessian of a linear function on the sphere is -value * I.
    return value, (p, q), (-value, -value*0., -value)


def _pullback(view, across, terms, B):
    g, (a, b, c), m = _phase_components(view, across, terms)
    u, v, w = B
    return (-m*g[0], -m*g[1]), (a*u + b*v, a*v + b*w, b*u + c*v, b*v + c*w)


def _form_change(product, u, v, w):
    # dB K B and its transpose, in packed symmetric order.
    a, b, c, d = product
    return 2*(a*u + c*v), b*u + (a+d)*v + c*w, 2*(b*v + d*w)


@lru_cache(maxsize=1)
def _phase_jit():
    try:
        from numba import config, njit
        from numba.extending import register_jitable
    except Exception:  # Keep NumPy usable without a working JIT.
        return None
    if config.DISABLE_JIT:
        return None
    for fn in (_shape_square, _projection, _sym, _view_terms, _phase_components, _direction2,
               _sphere, _pullback, _form_change):
        register_jitable(fn)
    return njit


@lru_cache(maxsize=1)
def _partial_kernel():
    """Apply the stripe chain rule to the seven fixed-slope columns."""
    njit = _phase_jit()
    if njit is None:
        return None

    @njit(cache=True)
    def evaluate(eye, strip, B, dB, dt, weights, rows):
        count = B.shape[1]
        # Store only the two gradient and four matrix coefficients.
        # Access each of the 21 result columns in sample order to avoid
        # competing writes to cache sets on power-of-two grids.
        coeff = np.empty((6, count))
        for i in range(count):
            view = _sphere(eye[0][i], eye[1][i], eye[2][i])
            across = _sphere(strip[0][i], strip[1][i], strip[2][i])
            curvature = B[0, i], B[1, i], B[2, i]
            (gx, gy), product = _pullback(view, across, _view_terms(view), curvature)
            coeff[0, i], coeff[1, i] = gx, gy
            for k in range(4):
                coeff[k+2, i] = product[k]
        # Reduce validity across all samples so the inner loop can
        # vectorize. A single nonfinite entry still replays the Jacobian.
        valid = True
        for j in range(7):
            for i in range(count):
                change = None
                if j < 3:  # Only xx, xy and yy affect B.
                    product = coeff[2, i], coeff[3, i], coeff[4, i], coeff[5, i]
                    change = _form_change(product, dB[0, j, i], dB[1, j, i], dB[2, j, i])
                for k in range(3):
                    v = coeff[0, i]*dt[k, j, i] + coeff[1, i]*dt[k+1, j, i]
                    if change is not None:
                        v += change[k]
                    value = v * weights[k]
                    valid &= np.isfinite(value)
                    rows[k, j, i] = value
        return valid

    return evaluate


@lru_cache(maxsize=1)
def _residual_kernel():
    """Fuse real phase derivatives, either for inspection or for a weighted fit."""
    njit = _phase_jit()
    if njit is None:
        return None

    # Independent sites can run in vector lanes. Use IEEE division
    # even at a singular phase and replay that light in NumPy before
    # consuming any of its results. Keep the peak search outside.
    @njit(cache=True, error_model="numpy")
    def evaluate(t, b, eye, strip, weights, out, area=None):
        # A batched reduction can merge overflow warnings. Replay the
        # light in NumPy if the weighted sums could exceed float range.
        if area is not None:
            limit = np.finfo(np.float64).max / (len(t) + 1)
        valid = True
        for i in range(len(t)):
            curvature = b[i, 0], b[i, 1], b[i, 2]
            gradient = t[i, 0], t[i, 1], t[i, 2], t[i, 3]
            square = _shape_square(curvature)
            view = _projection(gradient, curvature, square, eye[0][i], eye[1][i], eye[2][i])
            across = _projection(gradient, curvature, square, strip[0][i], strip[1][i], strip[2][i])
            g, h, m = _phase_components(view, across, _view_terms(view))
            if weights is None:
                mm = m*m
                xx, xy, yy = h[0]/mm, h[1]/mm, h[2]/mm
                total = xx*xx + 2*(xy*xy) + yy*yy
                out[0, i] = total
                valid &= (m > np.finfo(np.float64).eps) & np.isfinite(mm) & np.isfinite(total)
                if area is not None:
                    k = np.sqrt(g[0]*g[0] + g[1]*g[1])
                    p, q = (g[0]/k, g[1]/k) if k > 0 else g
                    direction = _direction2(p, q, xx, xy, yy)
                    out[1, i] = total * area[i]
                    out[2, i] = max(total - direction, 0.) * area[i]
                    out[3, i] = direction * area[i]
                    valid &= np.isfinite(k) & (abs(out[1, i]) <= limit) & (abs(out[3, i]) <= limit)
            else:
                for j in range(3):
                    out[i, j] = h[j]*weights[j]
        return valid

    return evaluate


@lru_cache(maxsize=1)
def _graph_phase_kernel():
    """Unnormalized Hessians for a light block with a real frame and curvature."""
    njit = _phase_jit()
    if njit is None:
        return None

    @njit(cache=True)
    def evaluate(t, b, eye, strip, h, m):
        for i in range(len(t)):
            curvature = b[i, 0], b[i, 1], b[i, 2]
            gradient = t[i, 0], t[i, 1], t[i, 2], t[i, 3]
            square = _shape_square(curvature)
            view = _projection(gradient, curvature, square, eye[0][i], eye[1][i], eye[2][i])
            terms = _view_terms(view)
            for j in range(len(h)):
                across = _projection(gradient, curvature, square, strip[0][j, i], strip[1][j, i], strip[2][j, i])
                _, cols, m[j, i] = _phase_components(view, across, terms)
                for k in range(3):
                    h[j, i, k] = cols[k]
    return evaluate


@lru_cache(maxsize=1)
def _peak_kernel():
    """Reduce independent lights in one call, reusing one row of squared norms."""
    njit = _phase_jit()
    if njit is None:
        return None
    evaluate = _residual_kernel()

    @njit(cache=True, error_model="numpy")
    def reduce(t, b, eye, dots, values, indices, peaks, area=None):
        for j in range(len(dots[0])):
            strip = dots[0][j], dots[1][j], dots[2][j]
            valid = evaluate(t, b, eye, strip, None, values, area)
            if valid:
                i = values[0].argmax()
                indices[j], peaks[j] = i, values[0, i]
            else:
                # Placeholder until the NumPy replay of this light.
                indices[j], peaks[j] = -1, 0.
            if area is not None:
                # This light has consumed all three projection rows. Reuse
                # them for NumPy's contiguous weighted sums over the sites.
                if not valid:
                    values[1:] = 0.
                for k in range(3):
                    dots[k][j] = values[k+1]
    return reduce


def _point_peaks(t, frame, view, blocks, uv):
    """Share a single sample across lights, e.g. halfway from a corner."""
    b = frame[3].T
    square = _shape_square(b)
    eye = _normal_projection(t, frame, view, square)
    terms = _view_terms(eye)
    rows = []
    for _, dots in blocks:
        across = _projection(t.T, b, square, *dots)
        _, h, m = _phase_components(eye, across, terms)
        # Exclude parallel reflections before division. Keep a one-row
        # matrix product per light to preserve the individual norms.
        ok = m[:, 0] > np.finfo(float).eps
        _, total = _hessian_and_norm2(np.stack(h, axis=-1)[ok], m[ok, :, None])
        peaks = iter(np.sqrt(total[:, 0]).tolist())
        rows.extend((next(peaks), uv[0].tolist(), 1) if valid else (None, None, 0) for valid in ok)
    return rows


def _block_metrics(t, b, eye, blocks, count, area):
    """Keep one light's workspace. Area scans reuse each block's projection storage."""
    reduce = _peak_kernel()
    values = np.empty((1 if area is None else 4, len(t)))
    indices = np.empty(count, dtype=np.intp)
    peaks = np.empty(count)
    sums = np.empty((count, 3)) if area is not None else None
    for part, dots in blocks:
        reduce(t, b, eye, dots, values, indices[part], peaks[part], area)
        if sums is not None:
            # The last axis is still the original contiguous sequence of
            # sites for one light. Preserve NumPy's pairwise sum order.
            for k in range(3):
                dots[k].sum(axis=1, out=sums[part, k])
        del dots  # Release all three projections before allocating the next block.
    retry = np.flatnonzero(indices < 0).tolist()
    if retry:
        indices[retry] = 0
    return indices, peaks, sums, retry


def _area_mass(area, count):
    if not (type(area) is np.ndarray and area.dtype == np.float64
            and area.flags.aligned and area.shape == (count,) and np.isfinite(area).all()):
        return None
    with np.errstate(over="ignore"):
        mass = area.sum()
    return mass if mass > 0 and np.isfinite(mass) else None


def _ray_metrics(evaluate, t, b, eyes, strips, count, *, area, mass, centres, uv, select=None):
    """Share the reduction workspace across successive view and strip pairs."""
    values = np.empty((1 if area is None else 4, len(t)))
    if area is not None:
        sums = np.zeros((count, 3))
        peaks = np.zeros(count)
        indices = np.zeros(count, dtype=np.intp)
        selected = [None]*count if select is not None else None
    else:
        rows = [None]*count
    retry = []
    # Consume the strip before projecting the next block. A local
    # reference to the last strip would pin all three projection arrays.
    for j in range(count):
        if not evaluate(t, b, next(eyes), next(strips), None, values, area):
            retry.append(j)
            continue
        if area is None:
            rows[j] = _peak_summary(uv, values[0]) if select is None else select(values[0])
            continue
        i = values[0].argmax()
        indices[j], peaks[j] = i, values[0, i]
        values[1:].sum(axis=1, out=sums[j])
        if select is not None:
            selected[j] = select(values[0])

    if area is not None:
        rows = _area_rows(sums, mass, peaks, indices, centres)
        if select is not None:
            rows = list(zip(rows, selected))
    return rows, retry


def _area_rows(sums, mass, peaks, indices, centres):
    # Leave zero placeholders for lights that NumPy will replay.
    rms = np.sqrt(sums / mass)
    floor = _COMPONENT_ROUNDOFF*np.where(np.isfinite(rms[:, 0]), rms[:, 0], 0.)
    components = rms[:, 1:]
    components[components < floor[:, None]] = 0.
    results = zip(rms.tolist(), np.sqrt(peaks).tolist(), indices.tolist())
    return [_metric_row(r, peak, i, centres, 0.) for r, peak, i in results]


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

    _mix = None

    def _compressed(self):
        """Private fit basis. Keep the actual lights for per-axis inspection.

        In _phase_components, y and its derivatives are linear in the
        across axis, m and z are at most quadratic and g is linear.
        So each weighted Hessian entry contains only harmonics 1 and 3.
        Their cardinal interpolant at four 45-degree steps has kernel
        (cos(d) + cos(3d))/2 = 2 cos(d)^3 - cos(d).
        """
        count = len(self.across)
        if count <= 4:
            return self
        # Nearly parallel camera vectors can lose orthogonality in
        # the cross product. The cosine kernel needs unit directions
        # in one plane, up to rounding in normalization and dot products.
        tol = 16 * np.finfo(float).eps
        if (self.across.dtype != np.float64 or self.view.dtype != np.float64
                or not np.all(np.abs(self.across @ self.view) <= tol)
                or not np.all(np.abs(np.sum(self.across**2, axis=1) - 1) <= tol)
                or not abs(self.view @ self.view - 1) <= tol):
            return self
        a = self.across[0]
        basis = Field(self.strength, [0., 45., 90., 135.], self.view, np.cross(a, self.view))
        cos = self.across @ basis.across.T
        # Discard the tall orthogonal factor. This preserves inner
        # products of residuals and their derivatives even for repeated
        # lights. Correct for _weights averaging over four directions.
        basis._mix = np.linalg.qr(cos * (2*cos*cos - 1), mode="r") * np.sqrt(4 / count)
        return basis

    def _light_frame(self, t, frame):
        # Share only within this frame. Each complex step changes the
        # derivatives, and different cage chunks may run concurrently.
        # Keep each derivative component contiguous across samples for
        # the broadcasts in _normal_projection and _phase. Leave the
        # three frame vectors in their original order for dot products.
        t = np.asfortranarray(t)
        frame = (*frame[:3], np.asfortranarray(frame[3]))
        square = _shape_square(frame[3].T)

        def project(axis):
            return _normal_projection(t, frame, axis, square)

        view = project(self.view)
        return view, _view_terms(view), project

    def _per_light(self, t, frame, measure, *, lights=slice(None)):
        view, terms, project = self._light_frame(t, frame)
        return [measure(*_phase(view, project(axis), terms)) for axis in self.across[lights]]

    def _weights(self):
        # Weight the Hessian by m². Lights parallel to the reflection
        # have undefined phase and contribute zero. The scale makes two
        # crossed lights agree with |grad B| for a nearly flat mirror.
        scale = np.sqrt(self.strength / (2 * len(self.across)))
        return np.array([scale, np.sqrt(2)*scale, scale])

    def _packed_frame(self, count, n, e, f, *arrays, dtype=np.float64):
        """Check shapes, mutable lights and NumPy diagnostics before packed evaluation."""
        errors = np.geterr()
        return (errors["under"] == "ignore" and set(errors.values()) <= {"ignore", "warn"}
                and all(type(a) is np.ndarray and a.dtype == dtype and a.flags.aligned
                        for a in (n, e, f, *arrays))
                and all(type(a) is np.ndarray and a.dtype == np.float64 and a.flags.aligned
                        for a in (self.view, self.across))
                and n.shape == e.shape == f.shape == (count, 3)
                and self.view.shape == (3,) and self.across.shape[1:] == (3,))

    @staticmethod
    def _packed_weights(weights):
        # Mutating strength after construction can promote the result.
        return (type(weights) is np.ndarray and weights.dtype == np.float64
                and weights.flags.aligned and weights.shape == (3,))

    def _packed_kernel(self, t, frame, weights=None):
        n, e, f, b = frame
        if not (self._packed_frame(len(t), n, e, f, t, b)
                and t.shape[1:] == (4,) and b.shape == n.shape):
            return None
        # Tensor samples are contiguous by site, graph residuals by component.
        if weights is None:
            if not (t.flags.c_contiguous and b.flags.c_contiguous):
                return None
        elif not (self._packed_weights(weights) and t.flags.f_contiguous and b.flags.f_contiguous):
            return None
        return _residual_kernel()

    def _packed_residual(self, t, frame, weights):
        n, e, f, b = frame
        evaluate = self._packed_kernel(t, frame, weights)
        if evaluate is None:
            return None
        # Retain NumPy's dot-product order. Batching rays together
        # changes rounding and can redirect a constrained solve.
        eye = n @ self.view, e @ self.view, f @ self.view
        out = np.empty((len(t), 3*len(self.across)), order="F")
        for i, axis in enumerate(self.across):
            strip = n @ axis, e @ axis, f @ axis
            columns = out[:, 3*i:3*i+3]
            evaluate(t, b, eye, strip, weights, columns)
            if not np.isfinite(columns).all():
                return None  # Replay with NumPy diagnostics.
        return out

    def _complex_residual(self, t, frame, weights):
        # The gradient enters the phase Hessian but is never returned
        # by the fit. Keep NumPy's complex products and weight each
        # Hessian column in place of stacking and copying each light.
        view, terms, project = self._light_frame(t, frame)
        for i, axis in enumerate(self.across):
            across = project(axis)
            if i + 1 == len(self.across):
                del project  # Release the three square columns before the last Hessian.
            h = _phase_components(view, across, terms)[1]
            if i == 0:  # Avoid holding the output through the first phase calculation.
                out = np.empty((len(t), 3*len(self.across)), dtype=t.dtype, order="F")
            for j in range(3):
                np.multiply(h[j], weights[j], out=out[:, 3*i+j])
            del h, across
        return out

    def residual(self, t, frame):
        rows = self._residual(t, frame)
        if self._mix is None:
            return rows
        return (self._mix @ rows.T.reshape(4, 3*len(t))).reshape(12, len(t)).T

    def _residual(self, t, frame):
        weights = self._weights()
        if type(self) is Field and len(t) > 1:
            if (type(t) is np.ndarray and t.dtype == np.complex128 and self._packed_weights(weights)
                    and self._packed_frame(len(t), *frame, t, dtype=np.complex128)
                    and t.shape[1:] == (4,) and frame[3].shape == (len(t), 3)):
                return self._complex_residual(t, frame, weights)
            result = self._packed_residual(t, frame, weights)
            if result is not None:
                return result
        return np.hstack(self._per_light(t, frame, lambda g, h, m: h * weights))

    def _fixed_frame_partials(self, frame, B, dB, dt, out):
        self._light_partials(frame, B, dB, dt, out)
        if self._mix is not None:
            out[:] = (self._mix @ out.reshape(4, -1)).reshape(out.shape)

    def _light_partials(self, frame, B, dB, dt, out):
        """Differentiate the stripe Hessian through B and its gradient t.

        On the unit sphere of normals, _phase gives g and K scaled by m
        and m² respectively. Pull back along the normal map (dn = -B).
        The weighted surface Hessian is B K B - m (t contracted with g).
        At fixed slopes only B and t change. Never divide by m, even for
        singular reflections. Checked against direct complex steps.
        """
        n, e, f = frame

        def projection(ray):
            return n @ ray, e @ ray, f @ ray

        eye = projection(self.view)
        weights = self._weights()
        count = len(n)
        # Retain the order of the NumPy dot products, including at
        # grazing incidence. The output is a slice of the Jacobian.
        if (type(self) is Field and count > 1
                and self._packed_frame(count, n, e, f, B, dB, dt, out, weights)
                and B.shape == (3, count) and dB.shape == (3, 3, count) and dt.shape == (4, 7, count)
                and out.shape == (3*len(self.across), 7, count) and out.flags.writeable
                and weights.shape == (3,)):
            evaluate = _partial_kernel()
            if evaluate is not None:
                for i, axis in enumerate(self.across):
                    rows = out[3*i:3*i+3]
                    if not evaluate(eye, projection(axis), B, dB, dt, weights, rows):
                        break  # Replay with NumPy diagnostics.
                else:
                    return

        view = _sphere(*eye)
        terms = _view_terms(view)
        for i, axis in enumerate(self.across):
            (gx, gy), product = _pullback(view, _sphere(*projection(axis)), terms, B)
            rows = out[3*i:3*i+3]
            np.multiply(gx, dt[:3], out=rows)
            rows += gy*dt[1:]
            for row, change in zip(rows, _form_change(product, *dB)):
                row[:3] += change
            rows *= weights[:, None, None]

    def _numpy_rows(self, t, frame, lights, area, centres, uv, select=None):
        if uv is not None:
            return self._per_light(t, frame, lambda g, h, m: _sample_peak(uv, h, m, select), lights=lights)
        return self._per_light(t, frame, lambda g, h, m: _metrics(area, g, h, m, centres, select), lights=lights)

    def _inspect(self, t, frame, *, area=None, centres=None, uv=None, lights=slice(None), select=None):
        def numpy_rows(selected=lights):
            return self._numpy_rows(t, frame, selected, area, centres, uv, select)

        if type(self) is not Field or len(self.across) == 1:
            return numpy_rows()
        if len(t) < 2:
            if not len(t) or uv is None or select is not None or not self._packed_frame(1, *frame, t):
                return numpy_rows()
            blocks = _strip_blocks(*frame[:3], self.across[lights])
            if blocks is None:
                return numpy_rows()
            try:
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    return _point_peaks(t, frame, self.view, blocks, uv)
            except FloatingPointError:
                return numpy_rows()  # Replay each light with the caller's diagnostics.
        evaluate = self._packed_kernel(t, frame)
        if evaluate is None:
            return numpy_rows()
        # Centre lights share the denominator unless a phase is masked.
        # Row zero holds unweighted squared norms for the first maximum.
        # Keep the three area products contiguous for NumPy's pairwise sums.
        mass = _area_mass(area, len(t)) if uv is None else None
        if uv is None and mass is None:
            return numpy_rows()
        n, e, f, b = frame
        # Pack each component once for the whole sweep. Leave the ray
        # products in their original layout to preserve rounding.
        t, b = np.asfortranarray(t), np.asfortranarray(b)
        eye = n @ self.view, e @ self.view, f @ self.view
        axes = self.across[lights]
        # Competing peaks need the entire power row before it is reused.
        blocks = _strip_blocks(n, e, f, axes) if select is None else None
        if blocks is not None:
            indices, peaks, sums, retry = _block_metrics(t, b, eye, blocks, len(axes), area)
            if uv is None:
                rows = _area_rows(sums, mass, peaks, indices, centres)
            else:
                rows = list(zip(np.sqrt(peaks).tolist(), uv[indices].tolist(), [len(uv)]*len(axes)))
        else:
            strips = _strip_projections(n, e, f, axes)
            rows, retry = _ray_metrics(evaluate, t, b, repeat(eye), strips, len(axes),
                                       area=area, mass=mass, centres=centres, uv=uv, select=select)
        if retry:
            # Replay masked phases and possible overflows on one shared
            # NumPy frame, keeping the original order of the lights.
            # Local searches may select a nonconsecutive subset of lights.
            selected = np.arange(len(self.across))[lights][retry]
            for j, row in zip(retry, numpy_rows(selected)):
                rows[j] = row
        return rows

    def metrics(self, surface, n=65, *, boundary=False, boundary_factor=1, peak_factor=1,
                span_samples=None, boundary_span_samples=None, boundary_peak_factor=1, boundary_peaks=1,
                interior_peaks=1, local_peak_factor=1, inset_factor=1, gap_factor=1, gap_cells=1):
        """Phase Hessian RMS and sampled peak (rad/mm²) in light order, independent of strength.

        Sample the surface once at n × n cell centres. Each light excludes
        its own singular phase directions from area averages. On native
        splines, omit zero-area sites before building tangent frames.
        A wholly degenerate centre grid still fails.
        Multi-light sweeps can use Numba. Single lights stay on NumPy
        to avoid compilation for one-off checks. For repeated views of
        the same centre, inset, span or perimeter samples, see InspectionGrid.

        With boundary=True, also locate fieldPeak at fieldPeakUV and
        report boundaryPeak and boundaryPeakUV separately. Check both
        endpoints of each centre line and the four corners of the UV
        square, including periodic seams. These are samples, not bounds
        or trim curves. boundarySamples counts regular sites with defined
        phase. If none remain, both boundary peak fields are None.
        For native splines, also check clamped sides and corners for
        singular frames identifiable from the control net.

        With boundary=True, boundary_factor splits each gap between
        perimeter sites into that many equal UV intervals. This retains
        the original sites and gives 4 * (n + 1) * boundary_factor samples
        before filtering, without changing the interior grid or RMS values.

        With boundary=True, boundary_peak_factor further subdivides
        the two gaps adjacent to each light's strongest perimeter sample.
        At a corner this checks both incident sides. boundarySamples includes
        the additional valid sites for that light. With boundary_peaks=k,
        also refine up to k-1 other strict local maxima in descending order
        on the initial perimeter. A narrow peak between unselected sites can
        still be missed. Use boundary_factor for wider coverage.

        With boundary=True on a native spline, boundary_span_samples=k
        also checks k Chebyshev nodes inside every nonempty knot span
        along each side. Merge these sites with the perimeter grid
        before selecting local peaks and subdividing their adjacent
        gaps. Local probes can move, so a refined peak can decrease.
        Interior peaks and area averages stay fixed.

        With peak_factor > 1, refine fieldPeak and fieldPeakUV around
        each light's strongest centre. Subdivide the gaps to both adjacent
        centres along each axis, stopping short of the UV boundary. Recheck
        the surface at the new sites without changing the area averages.
        With interior_peaks=k, search up to k-1 additional local maxima,
        strongest first. Each must exceed its eight neighbours where
        present. Ignore missing frames and singular phases per light.
        This local search can miss a stronger peak elsewhere.
        With interior_peaks="all", subdivide every gap along both axes,
        including the half-gaps to the edges. Inspect all combinations
        strictly inside the square, ((n + 1) * peak_factor - 1)² sites
        including the original centres. This is still a finite scan.

        With interior_peaks="all", local_peak_factor further subdivides
        the two gaps on each axis around each light's full-grid winner.
        Use sites from the grid with both factors multiplied together.
        The perimeter stays separate. Ties keep the earlier sample.
        This can miss a stronger peak outside that neighbourhood. Only
        fieldPeak and fieldPeakUV can change.

        With inset_factor > 1, also inspect the first line inside each
        edge on a grid subdivided by this factor. These lines lie
        1 / (2 * n * inset_factor) from the edges in UV. They can catch
        a competing peak near an edge away from the winning window.
        Only fieldPeak and fieldPeakUV can change. The perimeter itself
        still requires boundary=True.

        With gap_factor > 1, check the midpoints of all rectangles
        between adjacent centre lines, including half-gaps at the edges.
        Subdivide each light's winning rectangle by gap_factor along
        both axes, excluding the perimeter. Keep the midpoint even for
        odd factors. With gap_cells=k, take up to k rectangles with
        the strongest midpoint samples, in UV order on ties. Adjacent
        rectangles can both qualify. A stronger peak in an unselected
        rectangle can still be missed.
        Only fieldPeak and fieldPeakUV can change.

        For native splines, span_samples=k also searches a k × k grid
        of Chebyshev nodes inside each nonempty knot cell. This samples
        narrow spans and both sides of knots without relying on the
        strongest centre. Only fieldPeak and fieldPeakUV can change.
        The resulting peak is still a sample, not an upper bound.
        """
        complete = isinstance(interior_peaks, str) and interior_peaks == "all"
        if not complete and (isinstance(interior_peaks, bool)
                             or not isinstance(interior_peaks, (int, np.integer)) or interior_peaks < 1):
            raise ValueError('interior_peaks must be a positive integer or "all"')
        for name, factor in (("peak_factor", peak_factor),
                             ("local_peak_factor", local_peak_factor),
                             ("gap_factor", gap_factor), ("gap_cells", gap_cells),
                             ("boundary_peak_factor", boundary_peak_factor),
                             ("boundary_peaks", boundary_peaks)):
            if isinstance(factor, bool) or not isinstance(factor, (int, np.integer)) or factor < 1:
                raise ValueError(f"{name} must be a positive integer")
        if boundary_peak_factor != 1 and not boundary:
            raise ValueError("boundary_peak_factor requires boundary=True")
        if boundary_peaks > 1 and boundary_peak_factor == 1:
            raise ValueError("boundary_peaks requires boundary_peak_factor > 1")
        if gap_cells > 1 and gap_factor == 1:
            raise ValueError("gap_cells requires gap_factor > 1")
        if local_peak_factor > 1 and not complete:
            raise ValueError('local_peak_factor requires interior_peaks="all"')
        if (complete or interior_peaks > 1) and peak_factor == 1:
            raise ValueError("interior_peaks requires peak_factor > 1")
        sampler = _GridSampler(surface, n, boundary, boundary_factor, boundary_span_samples,
                               span_samples=span_samples, inset_factor=inset_factor)
        u, native = sampler.u, sampler.native
        jets, check = sampler.jets, sampler.check
        locate = boundary or peak_factor > 1 or inset_factor > 1 or gap_factor > 1 or span_samples is not None
        t, area, frame, centres = sampler.centres(locate, packed_frame=len(self.across) > 1)
        candidates = None
        if complete or interior_peaks == 1:
            rows = self._inspect(t, frame, area=area, centres=centres)
        else:
            select = _interior_selector(u, centres, int(interior_peaks), multi_light=len(self.across) > 1)
            pairs = self._inspect(t, frame, area=area, centres=centres, select=select)
            rows = [row for row, _ in pairs]
            candidates = [points for _, points in pairs]
        del t, area, frame

        # Match subdivision factors across the perimeter, peak windows
        # and inset lines. Only build whole-axis basis tables for grids
        # that need repeated slices.
        grids = {}

        def inspection_grid(factor):
            if factor not in grids:
                reuse = factor > 1 and factor in (peak_factor, inset_factor, gap_factor)
                grids[factor] = sampler.grid(factor, reuse=reuse)
            return grids[factor]

        window_rows = len(u) if native else 1
        if complete:
            factor = int(peak_factor)
            axis, sample = inspection_grid(factor)
            # Two disjoint products skip the n² centres already inspected.
            # Keep their winner on ties, then prefer new U lines in UV order.
            inside = np.arange(1, len(axis)-1)
            extra = inside[inside % factor != 0]
            self._grid_peaks(rows, sampler.tiles(self, sample, extra, inside, axis))
            self._grid_peaks(rows, sampler.tiles(self, sample, inside[factor-1::factor], extra, axis))
            if local_peak_factor > 1:
                # Subdivide the original gaps directly. Interpolating between
                # rounded neighbours can move a site across a knot. Only the
                # axis is dense, each light still visits just its own window.
                local = int(local_peak_factor)
                fine, fine_jets = inspection_grid(factor*local)
                self._refine_peaks(fine_jets, axis[1:-1], rows, local, fine, window_rows, check, None)
        elif peak_factor > 1:
            shared = peak_factor in (boundary_factor, inset_factor)
            axis, sample = inspection_grid(int(peak_factor)) if shared else (None, jets)
            self._refine_peaks(sample, u, rows, int(peak_factor), axis, window_rows, check, candidates)
        inset = None
        if inset_factor > 1 and not (complete and inset_factor == peak_factor):
            inset = inspection_grid(int(inset_factor))
        if inset is not None or span_samples is not None:
            self._grid_peaks(rows, sampler.interior(inset, span_samples, field=self))
        if gap_factor > 1 and not (complete and gap_factor == peak_factor and gap_factor % 2 == 0):
            axis, probe = inspection_grid(int(gap_factor))
            self._gap_peaks(jets, probe, u, rows, int(gap_factor), int(gap_cells), axis, window_rows, check)
        if boundary:
            grid, grid_jets = inspection_grid(int(boundary_factor))
            axes, sides, corners, samples = sampler.perimeter(
                grid, grid_jets, boundary_span_samples, int(boundary_peaks), multi_light=len(self.across) > 1)
            rim = self._boundary(rows, *samples)
            del samples
            if boundary_peak_factor > 1:
                self._refine_boundary(jets, axes, rows, rim, int(boundary_peak_factor), sides, corners, check)
        return rows

    def _refine_boundary(self, jets, axes, rows, rim, factor, sides, corners, check):
        # Record both incident edges of a winning corner before updating
        # either one. A light with no defined boundary phase has no winner.
        edges = {}
        for i, (_, points, _) in enumerate(rim):
            for point in points:
                for axis, end in enumerate(point):
                    if end in (0., 1.):
                        groups = edges.setdefault((axis, end), {})
                        groups.setdefault(point[1-axis], []).append(i)

        # Keep the same U-side then V-side tie order as the full perimeter,
        # regardless of which light encountered a side first.
        for (axis, end), groups in sorted(edges.items()):
            # Adjacent winners share a gap. Build its tangent frames once,
            # then slice by UV after filtering to keep each search independent.
            grid = axes[1-axis]
            centres = sorted(groups)
            sites, bounds = _boundary_windows(grid, centres, factor)
            if not len(sites):
                continue
            fixed = np.array([end])
            x, y = (fixed, sites) if axis == 0 else (sites, fixed)
            t, frame, uv, _ = self._probe_frames(
                jets(x, y), _grid_uv(x, y), check, sides, corners, packed_frame=len(self.across) > 1)
            windows = uv[:, 1-axis].searchsorted(bounds)
            for window, centre in zip(windows, centres):
                lights = groups[centre]
                part = slice(*window)
                peaks = self._inspect(t[part], tuple(a[part] for a in frame), uv=uv[part], lights=lights)
                for i, (peak, point, count) in zip(lights, peaks):
                    rows[i]["boundarySamples"] += count
                    if peak is not None and peak > rows[i]["boundaryPeak"]:
                        rows[i].update(boundaryPeak=peak, boundaryPeakUV=point)

    def _grid_peaks(self, rows, tiles):
        for t, frame, uv in tiles:
            _update_peaks(rows, self._inspect(t, frame, uv=uv))
            # Release streamed tiles before building the next set of jets.
            del t, frame, uv

    def _refine_peaks(self, jets, u, rows, factor, grid, window_rows, check, candidates):
        from .surfaceedit import _span_grid

        # Share each window only among lights that selected it. Grouping
        # can change evaluation order, so keep the rank for each light.
        groups = {}
        for i, row in enumerate(rows):
            points = [row["fieldPeakUV"]] if candidates is None else candidates[i]
            for rank, point in enumerate(points):
                groups.setdefault(tuple(point), {})[i] = rank
        nodes = np.r_[0., u, 1.]

        # Along either axis the original centres occur every factor
        # samples. Keep the half-gaps at the ends, excluding 0 and 1.
        original = np.zeros(2*factor+1, bool)
        original[::factor] = True
        axes = {}

        def refine(t):
            if t not in axes:
                i = nodes.searchsorted(t)
                start = int(i == 1)
                stop = 2*factor + 1 - int(i == len(u))
                if grid is None:
                    arg = values = _span_grid(nodes[i-1:i+2], factor)[start:stop]
                else:
                    offset = (i-1)*factor
                    arg = slice(offset+start, offset+stop)
                    values = grid[arg]
                axes[t] = values, original[start:stop], arg
            return axes[t]

        def probes(a, b):
            (x, old_x, ix), (y, old_y, iy) = refine(a), refine(b)
            uv = _grid_uv(x, y)
            # Skip sites already inspected, including the original winner.
            fresh = ~np.outer(old_x, old_y).ravel()
            return jets(ix, iy)[fresh], uv[fresh]

        self._inspect_windows(groups, probes, rows, window_rows, 2*factor+1, check)

    def _gap_peaks(self, jets, probe, u, rows, factor, limit, grid, window_rows, check):
        from .surfaceedit import _span_grid

        # Midpoints compete independently of the existing peaks. A weaker
        # midpoint can still lead to a stronger sample in its rectangle.
        if factor % 2:
            mid = _span_grid(np.r_[0., u, 1.], 2)[1::2]
            d = jets(mid, mid)
        else:
            ix = slice(factor//2, None, factor)
            mid = grid[ix]
            d = probe(ix, ix)
        t, frame, uv, _ = self._probe_frames(d, _grid_uv(mid, mid), check,
                                             packed_frame=len(self.across) > 1)
        del d

        def select(total, ok=slice(None)):
            # Each rectangle has its own interior even if its neighbour
            # ranks higher. Restore the UVs after any per-light masks.
            ids = _gap_indices(total, limit)
            return float(np.sqrt(total[ids[0]])), uv[ok][ids].tolist(), len(total)

        groups = {}
        peaks = self._inspect(t, frame, uv=uv, select=select if limit > 1 else None)
        for i, (peak, points, _) in enumerate(peaks):
            if peak is None:
                continue
            if limit == 1:
                points = [points]
            if peak > rows[i]["fieldPeak"]:
                rows[i].update(fieldPeak=peak, fieldPeakUV=points[0])
            for rank, cell in enumerate(u.searchsorted(points)):
                groups.setdefault(tuple(cell), {})[i] = rank
        del t, frame, uv

        def interval(i):
            # Include the original centre lines but exclude 0 and 1.
            return np.arange(max(1, i*factor), min(len(grid)-1, (i+1)*factor+1))

        def probes(a, b):
            x, y = interval(a), interval(b)
            fresh = ~np.outer(x % factor == 0, y % factor == 0)
            if factor % 2 == 0:
                fresh &= ~np.outer(x % factor == factor//2, y % factor == factor//2)
            return probe(x, y)[fresh.ravel()], _grid_uv(grid[x], grid[y])[fresh.ravel()]

        self._inspect_windows(groups, probes, rows, window_rows, factor+1, check)

    def _inspect_windows(self, groups, probes, rows, window_rows, width, check):
        # Stack at most one centre grid's worth of rows, or one window
        # if taller. Adapters can change dtype between calls. Keep those
        # grids separate so concatenation cannot promote their derivatives.
        batch = max(1, window_rows // width)
        winning = [-1] * len(rows)  # Earlier samples win ties.
        items = list(groups.items())
        for start in range(0, len(items), batch):
            block = items[start:start+batch]
            ds, sites = zip(*(probes(*point) for point, _ in block))
            d = ds[0] if len(ds) == 1 else np.concatenate(ds)
            uv = sites[0] if len(sites) == 1 else np.concatenate(sites)
            t, frame, uv, valid = self._probe_frames(d, uv, check, packed_frame=len(self.across) > 1)
            # Split after filtering. Keep each light's ray products and
            # tie order even if another window lost a collapsed grid line.
            offset = kept = 0
            for (_, ranks), window in zip(block, sites):
                lights = list(ranks)
                stop = offset + len(window)
                count = np.count_nonzero(valid[offset:stop])
                part = slice(kept, kept + count)
                peaks = self._inspect(t[part], tuple(x[part] for x in frame), uv=uv[part], lights=lights)
                for i, (peak, point, _) in zip(lights, peaks):
                    current = rows[i]["fieldPeak"]
                    if peak is not None and (peak > current or (peak == current and ranks[i] < winning[i])):
                        rows[i].update(fieldPeak=peak, fieldPeakUV=point)
                        winning[i] = ranks[i]
                offset, kept = stop, kept + count

    def _boundary(self, rows, t, frame, sites, select):
        if select is None:
            rim = [(peak, [point] if point is not None else [], count)
                   for peak, point, count in self._inspect(t, frame, uv=sites)]
        else:
            rim = self._inspect(t, frame, uv=sites, select=select)
        for row, (peak, points, count) in zip(rows, rim):
            row.update(boundaryPeak=peak, boundaryPeakUV=points[0] if points else None,
                       boundarySamples=count)
        return rim

    @staticmethod
    def _probe_frames(d, uv, check, sides=None, corners=(), *, packed_frame=False):
        # A chart can collapse at a probe. No tangent frame exists there.
        area = np.linalg.norm(fairfit._Exact._cross(d[:, 0], d[:, 1]), axis=1)
        if not np.isfinite(area).all():
            raise ValueError("nonfinite boundary area" if sides is not None else "nonfinite probe area")
        regular = area > 0 if check is None else np.ones(len(area), dtype=bool)
        for axis, end in sides or ():
            regular[uv[:, axis] == end] = False
        for u0, v0 in corners:
            regular[(uv[:, 0] == u0) & (uv[:, 1] == v0)] = False
        if check is not None:
            check(d, regular, area, uv)
        if not regular.all():
            d, uv = d[regular], uv[regular]
        # Filtering can change the layout. Let tensor check the surviving rows.
        t, _, frame = fairfit._Exact.tensor(d, frame=True, packed_frame=packed_frame)
        return t, frame, uv, regular


class _GridSampler:
    """Build centre frames before any higher precision or apex shift for later probes."""

    def __init__(self, surface, n, boundary, boundary_factor, boundary_span_samples, *,
                 span_samples=None, inset_factor=1):
        from .surfacing import Surface

        if not isinstance(n, (int, np.integer)) or n < 2:
            raise ValueError("expected at least two samples per direction")
        for name, factor in (("boundary_factor", boundary_factor), ("inset_factor", inset_factor)):
            if isinstance(factor, bool) or not isinstance(factor, (int, np.integer)) or factor < 1:
                raise ValueError(f"{name} must be a positive integer")
        if boundary_factor != 1 and not boundary:
            raise ValueError("boundary_factor requires boundary=True")
        self.u = (np.arange(n) + .5) / n
        native = (isinstance(surface, Surface)
                  and getattr(surface.derivative, "__func__", None) is Surface.derivative)
        if boundary_span_samples is not None and not boundary:
            raise ValueError("boundary_span_samples requires boundary=True")
        for name, count in (("span_samples", span_samples), ("boundary_span_samples", boundary_span_samples)):
            if count is None:
                continue
            if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
                raise ValueError(f"{name} must be a positive integer")
            if not native:
                raise ValueError(f"{name} requires a native spline surface")
        self.surface = surface
        self.native = native
        self.check = None
        if native:
            # Translate before weighting. Cancellation of the world origin
            # can otherwise turn a singular reflection into a false peak.
            self.poles = surface.poles - surface.poles[0, 0]
            self.planar = False
            if getattr(surface._basis, "__func__", None) is Surface._basis:
                self.check = _rank_filter(surface)

    def _evaluate(self, U, V):
        d = fairfit._grid_jets(self.surface, U, V, self.poles)
        if self.planar:
            # A folded plane has no curvature, even near the fold.
            d[:, 2:] = 0.
        return d

    def jets(self, x, y):
        surface = self.surface
        if self.native:
            U = {k: surface._basis("u", x, k) for k in range(4)}
            V = {k: surface._basis("v", y, k) for k in range(4)}
            return self._evaluate(U, V)
        # Respect custom derivative implementations and surface adapters.
        return np.stack([surface.derivative(x, y, a, b).reshape(-1, 3)
                         for a, b in fairfit._DERIVS], 1)

    def centres(self, locate, *, packed_frame):
        surface, u, check = self.surface, self.u, self.check
        centres = u if locate else None
        d = self.jets(u, u)
        if check is not None:
            normal = fairfit._Exact._cross(d[:, 0], d[:, 1])
            area = np.sqrt(fairfit._Exact._dot(normal, normal))
            # Preserve tensor's NumPy diagnostics on a wholly collapsed grid.
            if np.any(area > 0) and np.isfinite(area).all():
                regular = np.ones(len(area), dtype=bool)
                check(d, regular, area, u)
                if not regular.any():
                    raise ValueError("degenerate surface")
                if not regular.all():
                    # Denser probes near a fold can amplify roundoff
                    # through third derivatives. Evaluate them in extended
                    # precision where available, or use the exact plane.
                    d = d[regular]
                    self.planar = _coplanar(surface.poles)
                    if self.planar:
                        d[:, 2:] = 0.
                    else:
                        self.poles = surface.poles.astype(np.longdouble) - surface.poles[0, 0]
                    if centres is not None:
                        centres = _grid_uv(u, u)[regular]
            del normal, area
        t, area, frame = fairfit._Exact.tensor(d, frame=True, packed_frame=packed_frame)
        return t, area, frame, centres

    def grid(self, factor, *, reuse=False):
        surface, u = self.surface, self.u
        axis = np.r_[0., u, 1.]
        if factor > 1:
            from .surfaceedit import _span_grid
            axis = _span_grid(axis, factor)
        # The perimeter and interior can share basis rows even when
        # they need different translations of the control net.
        if not reuse or self.check is None:
            return axis, lambda x, y: self.jets(axis[x], axis[y])
        U = [surface._basis("u", axis, k) for k in range(4)]
        V = [surface._basis("v", axis, k) for k in range(4)]

        def sample(x, y):
            return self._evaluate({k: A[x] for k, A in enumerate(U)},
                                  {k: B[y] for k, B in enumerate(V)})
        return axis, sample

    def tiles(self, field, jets, x, y, axis=None):
        if not len(x) or not len(y):
            return
        # A snapshot has no lights yet. As for centres, let one-off
        # inspections pack frames when they know there are several lights.
        probe = Field._probe_frames if field is None else field._probe_frames
        packed = field is not None and len(field.across) > 1
        # Keep UV order and at most one centre grid's worth of jets.
        budget = len(self.u)**2
        step = max(1, budget // len(y))
        for i in range(0, len(x), step):
            for j in range(0, len(y), budget):
                u, v = x[i:i+step], y[j:j+budget]
                uv = _grid_uv(u, v) if axis is None else _grid_uv(axis[u], axis[v])
                yield probe(jets(u, v), uv, self.check, packed_frame=packed)[:3]

    def interior(self, inset, span_samples, *, field=None):
        # Probe the inset corners once, before the span sites and any
        # translation to a boundary apex. Earlier samples keep ties.
        if inset is not None:
            axis, jets = inset
            inside = np.arange(1, len(axis)-1)
            ends = inside[[0, -1]]
            yield from self.tiles(field, jets, ends, inside, axis)
            yield from self.tiles(field, jets, inside[1:-1], ends, axis)
        if span_samples is not None:
            x, y = _span_sites(self.surface, int(span_samples))
            yield from self.tiles(field, self.jets, x, y)

    def perimeter(self, grid, grid_jets, boundary_span_samples, limit=1, *, multi_light=False):
        surface = self.surface
        axes = grid, grid
        if boundary_span_samples is not None:
            # Add each axis's probes only to the sides it runs along.
            # The merged grids can differ in both length and spacing.
            x, y = _span_sites(surface, int(boundary_span_samples))
            axes = np.union1d(grid, x), np.union1d(grid, y)

            def grid_jets(i, j):
                return self.jets(axes[0][i], axes[1][j])

        sides = corners = ()
        if self.native:
            sides, corners, apex = _singular_boundary(surface)
            if apex is not None:
                # Centre the perimeter derivatives at the collapsed
                # vertex. Nearby regular tangents can be very short.
                self.poles = surface.poles.astype(self.poles.dtype, copy=False) - apex
        # Two thin grids cover the perimeter once without changing the
        # centre quadrature or repeating the interior for each light.
        ends = [0, -1]
        grids = [(ends, slice(None)), (slice(1, -1), ends)]
        d = np.concatenate([grid_jets(x, y) for x, y in grids])
        u, v = axes
        uv = np.concatenate([_grid_uv(u[x], v[y]) for x, y in grids])
        t, frame, sites, regular = Field._probe_frames(d, uv, self.check, sides, corners)
        select = None
        if limit > 1:
            select = _boundary_selector(len(v), uv, regular, limit, multi_light=multi_light)
        return axes, sides, corners, (t, frame, sites, select)


def _update_peaks(rows, peaks):
    for row, (peak, point, _) in zip(rows, peaks):
        if peak is not None and peak > row["fieldPeak"]:
            row.update(fieldPeak=peak, fieldPeakUV=point)


def _view_metrics(fields, count, t, frame, *, area=None, centres=None, uv=None):
    """Inspect one fixed tile across camera positions, in field then light order."""
    def separate():
        return [row for field in fields
                for row in field._inspect(t, frame, area=area, centres=centres, uv=uv)]

    if len(t) < 2:
        return separate()
    mass = _area_mass(area, len(t)) if uv is None else None
    if uv is None and mass is None:
        return separate()
    for field in fields:
        evaluate = field._packed_kernel(t, frame)
        if evaluate is None:
            return separate()

    n, e, f, b = frame

    def project(axis):
        # Preserve individual dot products near singular or tied sites.
        return n @ axis, e @ axis, f @ axis

    def eyes():
        for field in fields:
            yield from repeat(project(field.view), len(field.across))

    strips = (project(axis) for field in fields for axis in field.across)
    rows, retry = _ray_metrics(evaluate, np.asfortranarray(t), np.asfortranarray(b),
                               eyes(), strips, count, area=area, mass=mass, centres=centres, uv=uv)
    if retry:
        # Replay only the affected view and light, including duplicates.
        owners = [(field, i) for field in fields for i in range(len(field.across))]
        for j in retry:
            field, i = owners[j]
            rows[j], = field._numpy_rows(t, frame, [i], area, centres, uv)
    return rows


class InspectionGrid:
    """Snapshot fixed probe frames for repeated zebra inspections.

    Pass a Field to metrics for each new view or set of lights. As in
    Field.metrics, inset_factor and span_samples add interior peak sites
    without changing the centre quadrature. Store frames for all these
    sites and any requested perimeter. Rebuild after editing the surface
    or changing the sampling. Use Field.metrics directly for one-off
    checks and light-dependent peak refinement. Use sweep to inspect
    a sequence of camera positions together.
    """

    def __init__(self, surface, n=65, *, boundary=False, boundary_factor=1, boundary_span_samples=None,
                 inset_factor=1, span_samples=None):
        sampler = _GridSampler(surface, n, boundary, boundary_factor, boundary_span_samples,
                               span_samples=span_samples, inset_factor=inset_factor)
        # The caller may use just one light. Keep construction independent of Numba.
        locate = boundary or inset_factor > 1 or span_samples is not None
        self._centres = sampler.centres(locate, packed_frame=False)
        inset = sampler.grid(int(inset_factor), reuse=True) if inset_factor > 1 else None
        self._interior = tuple(sampler.interior(inset, span_samples))
        self._rim = None
        if boundary:
            if inset is not None and boundary_factor == inset_factor:
                grid, jets = inset
            else:
                grid, jets = sampler.grid(int(boundary_factor))
            _, _, _, self._rim = sampler.perimeter(grid, jets, boundary_span_samples)

    def metrics(self, field):
        """Return fresh Field.metrics reports in light order, including per-light exclusions."""
        t, area, frame, centres = self._centres
        rows = field._inspect(t, frame, area=area, centres=centres)
        if self._interior:
            field._grid_peaks(rows, self._interior)
        if self._rim is not None:
            field._boundary(rows, *self._rim)
        return rows

    def sweep(self, fields):
        """Return one metrics list per Field, in input order.

        For several views with few lights, share the packed curvature
        and reduction buffers one tile at a time. This can use Numba
        even with one light per view. A single view or a sweep with
        wide light sets keeps the usual per-view light batching.
        """
        fields = list(fields)
        if len(fields) < 2 or any(type(field) is not Field or len(field.across) >= _MIN_BLOCK_LIGHTS
                                  for field in fields):
            return [self.metrics(field) for field in fields]

        count = sum(len(field.across) for field in fields)
        t, area, frame, centres = self._centres
        rows = _view_metrics(fields, count, t, frame, area=area, centres=centres)
        for t, frame, uv in self._interior:
            _update_peaks(rows, _view_metrics(fields, count, t, frame, uv=uv))
        if self._rim is not None:
            t, frame, uv, _ = self._rim
            peaks = _view_metrics(fields, count, t, frame, uv=uv)
            for row, (peak, point, samples) in zip(rows, peaks):
                row.update(boundaryPeak=peak, boundaryPeakUV=point, boundarySamples=samples)

        result = []
        start = 0
        for field in fields:
            stop = start + len(field.across)
            result.append(rows[start:stop])
            start = stop
        return result


def _boundary_windows(grid, centres, factor):
    """Subdivide each selected edge gap once and keep each peak's UV bounds."""
    from .surfaceedit import _span_rows

    ids = grid.searchsorted(centres)
    left, right = np.maximum(ids-1, 0), np.minimum(ids+1, len(grid)-1)
    # At a corner both indices select the same gap. Neighbouring
    # winners can also request a common gap from opposite ends.
    gaps = np.union1d(left, right-1)
    ends = grid[gaps+1]
    rows = _span_rows(grid[gaps], ends, factor)
    # Rows are ordered and disjoint. After rounding, exclude repeated
    # values and either endpoint without scanning the entire edge.
    inside = rows[:, 1:]
    sites = inside[(inside > rows[:, :-1]) & (inside < ends[:, None])]
    return sites, grid[np.column_stack((left, right))]


def _gap_indices(power, limit):
    """Rank valid gap midpoints by decreasing squared norm, breaking ties in UV order."""
    # For k <= floor(log2(n)), k linear scans stay within the work of
    # sorting n sites. Mask only the copy so the caller can read the peak.
    if limit < len(power).bit_length():
        remaining = power.copy()
        ids = []
        for _ in range(limit):
            i = remaining.argmax()  # First surviving site wins a tie.
            if not np.isfinite(remaining[i]):
                break  # Preserve the stable sort's handling of NaNs.
            ids.append(i)
            remaining[i] = -np.inf
        else:
            return ids
    return np.argsort(-power, kind="stable")[:limit]


def _peak_indices(power, local, limit):
    """First global maximum, then strict local maxima in stable sample order."""
    best = power.argmax()
    local[best] = False
    other = np.flatnonzero(local)
    return np.concatenate(([best], _rank_secondary(power, other, limit)))


def _rank_secondary(power, other, limit):
    if len(other) < 2:
        return other[:limit-1]
    order = np.argsort(-power[other], kind="stable")[:limit-1]
    return other[order]


@lru_cache(maxsize=1)
def _boundary_kernel():
    """Keep the first winner and a short stable list of strict perimeter peaks."""
    njit = _phase_jit()
    if njit is None:
        return None

    @njit(cache=True)
    def rank(power, left, right, ids):
        best = power.argmax()
        ids[0] = best  # The global winner need not be strict.
        count = 1
        for i, value in enumerate(power):
            if i == best or not (value > power[left[i]] and value > power[right[i]]):
                continue
            # Visit in sample order, moving only strictly smaller peaks.
            j = count
            while j > 1 and value > power[ids[j-1]]:
                if j < len(ids):
                    ids[j] = ids[j-1]
                j -= 1
            if j < len(ids):
                ids[j] = i
                count = min(count+1, len(ids))
        return count

    return rank


def _boundary_selector(n, uv, regular, limit, *, multi_light=False):
    """Rank peaks on a rectangular grid with n sites along the V axis."""
    # Walk the two thin grids as a closed loop to find neighbours.
    # Keep the original sample order for ties. A missing frame or
    # undefined phase breaks the walk at that site.
    u0, u1 = np.arange(2*n).reshape(2, n)
    bottom, top = np.arange(2*n, len(uv)).reshape(-1, 2).T
    loop = np.concatenate((u0, top, u1[::-1], bottom[::-1]))
    left, right = np.empty((2, len(uv)), dtype=int)
    left[loop], right[loop] = np.roll(loop, 1), np.roll(loop, -1)
    indices = np.flatnonzero(regular)
    # Cap insertion at floor(log2(site count)) entries so the worst
    # case stays within the work of sorting the whole perimeter.
    rank = _boundary_kernel() if multi_light and limit < len(uv).bit_length() else None
    ranked = np.empty(limit, dtype=np.intp) if rank is not None else None

    def select(total, ok=slice(None)):
        if len(total) == len(uv):
            power = total
        else:
            power = np.full(len(uv), -np.inf, dtype=total.dtype)
            power[indices[ok]] = total
        # Strict secondary peaks cannot share a gap with each other
        # or the winner, so each new site counts once per light.
        if (rank is not None and type(power) is np.ndarray and power.dtype == np.float64
                and power.flags.aligned and power.flags.c_contiguous):
            count = rank(power, left, right, ranked)
            ids = ranked[:count]
        else:
            local = (power > power[left]) & (power > power[right])
            ids = _peak_indices(power, local, limit)
        return float(np.sqrt(power[ids[0]])), uv[ids].tolist(), len(total)

    return select


@lru_cache(maxsize=1)
def _interior_kernel():
    """Screen strict interior peaks one row at a time, including edge sites."""
    njit = _phase_jit()
    if njit is None:
        return None

    @njit(cache=True)
    def collect(grid, best, indices):
        n = len(grid)
        count = 0
        for i in range(n):
            for j in range(n):
                value = grid[i, j]
                # Most sites already lose to a neighbour in the same row.
                if j > 0 and not (value > grid[i, j-1]):
                    continue
                if j+1 < n and not (value > grid[i, j+1]):
                    continue
                strict = True
                for k in (i-1, i+1):
                    if 0 <= k < n:
                        for col in range(max(0, j-1), min(n, j+2)):
                            strict &= value > grid[k, col]
                if strict and i*n+j != best:
                    indices[count] = i*n+j
                    count += 1
        return count

    return collect


def _interior_selector(u, centres, limit, *, multi_light=False):
    """Choose competing centres on each light's unweighted squared norms."""
    n = len(u)
    # Restore the original neighbourhood after removing collapsed frames.
    # Each light may additionally lose a different set of phases.
    sites = None
    if centres.ndim == 2:
        a, b = u.searchsorted(centres).T
        sites = a*n + b

    collect = _interior_kernel() if multi_light else None
    # A disjoint 2 x 2 block can contain at most one strict peak.
    # Reuse the index buffer across lights, including partial edge blocks.
    indices = np.empty(((n+1)//2)**2, dtype=np.intp) if collect is not None else None

    def select(total, ok=slice(None)):
        if len(total) == n*n:
            power = total
        else:
            power = np.full(n*n, -np.inf, dtype=total.dtype)
            power[ok if sites is None else sites[ok]] = total
        grid = power.reshape(n, n)
        if (collect is not None and type(grid) is np.ndarray and grid.dtype == np.float64
                and grid.flags.aligned and grid.flags.c_contiguous):
            best = power.argmax()
            count = collect(grid, best, indices)
            other = _rank_secondary(power, indices[:count], limit)
            points = [(u[best // n], u[best % n])]
            points.extend((u[i // n], u[i % n]) for i in other)
            return points

        # A strict peak beats the two neighbours in its column, then
        # the maximum of up to three sites in each adjacent column.
        # Work down contiguous rows without padding a grid per light.
        local = np.empty(grid.shape, bool)
        local[0] = True
        np.greater(grid[1:], grid[:-1], out=local[1:])
        local[:-1] &= grid[:-1] > grid[1:]
        vertical = np.empty_like(grid)
        vertical[0] = grid[0]
        np.maximum(grid[:-1], grid[1:], out=vertical[1:])
        np.maximum(vertical[:-1], grid[1:], out=vertical[:-1])
        local[:, 1:] &= grid[:, 1:] > vertical[:, :-1]
        local[:, :-1] &= grid[:, :-1] > vertical[:, 1:]
        ids = _peak_indices(power, local.ravel(), limit)
        return list(zip(u[ids // n], u[ids % n]))

    return select


def _span_sites(surface, count):
    # Cluster probes near each span end, where the strongest rates
    # can lie. Avoid evaluating an ambiguous derivative at a knot
    # even when an interior site rounds onto the endpoint.
    nodes = (1 + np.polynomial.chebyshev.chebpts1(count)) / 2

    def sites(axis):
        breaks = surface.breaks(axis)
        lo, hi = breaks[:-1, None], breaks[1:, None]
        t = lo + (hi - lo) * nodes
        return np.unique(t[(lo < t) & (t < hi)])

    return sites("u"), sites("v")


def _grid_uv(x, y):
    return np.column_stack((np.repeat(x, len(y)), np.tile(y, len(x))))


def _rank_filter(surface):
    """Check small Jacobians exactly before inverting the surface metric."""
    # Estimate the scale of a minor from the two largest coordinate
    # ranges and the derivative recurrence on the narrowest support.
    # The screen only selects work. It never rejects a small determinant.
    a, b = sorted(np.ptp(surface.poles, axis=(0, 1)))[-2:]
    limit = float(a) * float(b) * float(np.finfo(float).eps)
    for axis in ("u", "v"):
        knots, p, _ = surface._axis(axis)
        width = (knots[p+1:-1] - knots[1:-p-1]).min()
        limit *= 2*p*(p+1) / float(width)
    if surface.weights is not None:
        ratio = float(surface.weights.max()) / float(surface.weights.min())
        limit *= ratio * ratio

    def check(d, regular, area, sites):
        suspects = np.flatnonzero(regular & (area <= limit))
        if len(suspects):
            uv = sites[suspects] if sites.ndim == 2 else np.column_stack(
                [sites[i] for i in divmod(suspects, len(sites))])
            for i, jet in zip(suspects, _exact_jets(surface, uv)):
                if jet is None:
                    regular[i] = False
                else:
                    # Cancellation can hide a nonzero tangent or a
                    # higher derivative needed for its curvature rate.
                    d[i] = jet

    return check


def _integers(values):
    """Clear a common denominator without rounding any stored coordinate."""
    from math import lcm

    pairs = [x.as_integer_ratio() for x in values]
    scale = lcm(*(d for _, d in pairs))
    return np.array([n*(scale//d) for n, d in pairs], dtype=object)


def _coplanar(poles):
    """A rational surface stays in the affine hull of its Cartesian poles."""
    p = _integers(poles.ravel()).reshape(-1, 3)
    offsets = p - p[0]
    a = next((row for row in offsets if any(row)), None)
    if a is None:
        return True
    for b in offsets:
        n = [a[i-2]*b[i-1] - a[i-1]*b[i-2] for i in range(3)]
        if any(n):
            return not any(offsets @ np.array(n, dtype=object))
    return True


def _exact_jets(surface, uv):
    """Resolve suspect frames on the active support. Yield None at rank loss."""
    from fractions import Fraction
    from math import comb

    @lru_cache(None)
    def basis(axis, t):
        # As in _coxdeboor use the right derivative at repeated knots
        # and the left limit at the last open endpoint. Every denominator
        # below spans the selected nonempty interval.
        knots, p, periodic = surface._axis(axis)
        count = len(knots) - p - 1 - p*periodic
        if periodic:
            t %= 1.
        span = min(knots.searchsorted(t, side="right") - 1, len(knots) - p - 2)
        x = Fraction(t)
        T = {i: Fraction(knots[i]) for i in range(span-p, span+p+2)}
        rows = [{span: 1}]
        for k in range(1, p+1):
            indices = range(span-k, span+1)
            scaled = [{i: v/(T[i+k]-T[i]) for i, v in row.items()} for row in rows]
            q = scaled[0]
            rows = [{i: (x-T[i])*q.get(i, 0) + (T[i+k+1]-x)*q.get(i+1, 0)
                     for i in indices}]
            if k > p-3:
                rows.extend({i: k*(r.get(i, 0)-r.get(i+1, 0)) for i in indices}
                            for r in scaled)
        # One scale for all orders cancels in the homogeneous quotient.
        rows.extend({} for _ in range(4-len(rows)))
        weights = _integers(r.get(i, 0) for r in rows for i in indices)
        return tuple(i % count for i in indices), weights.reshape(4, -1)

    @lru_cache(None)
    def support(rows, cols):
        ij = np.ix_(rows, cols)
        xyz = surface.poles[ij].reshape(-1, 3)
        net = _integers(np.c_[xyz, np.ones(len(xyz))].ravel()).reshape(-1, 4)
        if surface.weights is not None:
            net *= _integers(surface.weights[ij].ravel())[:, None]
        return net

    # A single vanishing derivative along an entire parameter line
    # can account for many suspect sites. Test its homogeneous control
    # coefficients once before evaluating the other basis at every site.
    for axis in range(2):
        if len(uv) > 1 and np.all(uv[:, axis] == uv[0, axis]):
            indices, weights = basis("uv"[axis], uv[0, axis])
            other = tuple(range(surface.poles.shape[1-axis]))
            net = support(indices, other) if axis == 0 else support(other, indices)
            if axis == 1:
                net = net.reshape(len(other), len(indices), 4).swapaxes(0, 1)
            if not any(weights[1] @ net.reshape(len(indices), -1)):
                yield from (None for _ in uv)
                return

    orders = ((0, 0), *fairfit._DERIVS)
    for u, v in uv:
        i, U = basis("u", u)
        j, V = basis("v", v)
        coefficients = np.stack([np.outer(U[a], V[b]) for a, b in orders])
        H = coefficients.reshape(len(orders), -1) @ support(i, j)
        # W² S_i = W H_i.xyz - W_i H.xyz. Test all tangent minors.
        a, b = H[0, 3]*H[1:3, :3] - H[1:3, 3:]*H[0, :3]
        if not any(a[k]*b[k-1] != a[k-1]*b[k] for k in range(3)):
            yield None
            continue
        # Differentiate W S = H.xyz before rounding to the frame dtype.
        W = dict(zip(orders, H[:, 3]))
        S = {}
        for (a, b), xyz in zip(orders, H[:, :3]):
            for i, j in fairfit._DERIVS:
                if i <= a and j <= b and W[i, j]:
                    xyz = xyz - comb(a, i)*comb(b, j)*W[i, j]*S[a-i, b-j]
            S[a, b] = xyz / Fraction(W[0, 0])
        yield [S[key] for key in fairfit._DERIVS]


def _collinear(p, a, b):
    """Test the stored coordinates exactly. A tiny angle can be regular."""
    # Clear a common denominator per coordinate. This scales both
    # legs equally on that axis, preserving rank without rounding.
    direction = None
    for x, y, z in zip(p, a, b):
        if x == y == z:
            continue
        nx, dx = x.as_integer_ratio()
        ny, dy = y.as_integer_ratio()
        nz, dz = z.as_integer_ratio()
        u = (ny*dx - nx*dy)*dz
        v = (nz*dx - nx*dz)*dy
        if direction is None:
            direction = u, v
        elif u*direction[1] != v*direction[0]:
            return False
    return True


def _dependent_rows(edge, weights, i, j):
    if weights is None or np.array_equal(weights[i], weights[j]):
        return True  # Identical rows give a zero transverse derivative.
    # Repeated Cartesian rows can trace different curves when weighted.
    # A common weight scale still gives identical curves. If all poles
    # lie on a line, both tangents lie on it for any weights.
    from fractions import Fraction

    scale = Fraction(weights[i, 0]) / Fraction(weights[j, 0])
    if all(Fraction(a) == scale * Fraction(b) for a, b in zip(weights[i], weights[j])):
        return True
    other = next(p for p in edge if not np.array_equal(p, edge[0]))
    return all(_collinear(edge[0], other, p) for p in edge)


def _singular_boundary(surface):
    """Roundoff in a singular tangent frame can manufacture a huge peak."""
    sides, corners, tips = [], [], []
    ends = ((0, 0, 1), (1, -1, -2))
    for axis, wraps in enumerate((surface.uperiodic, surface.vperiodic)):
        if wraps:
            continue  # A periodic seam blends rows.
        poles = surface.poles.swapaxes(0, axis)
        weights = None if surface.weights is None else surface.weights.swapaxes(0, axis)
        for end, i, j in ends:
            edge = poles[i]
            if np.all(edge == edge[0]):  # Constant for any positive weights.
                sides.append((axis, end))
                tips.append(edge[0])
            elif np.array_equal(edge, poles[j]) and _dependent_rows(edge, weights, i, j):
                sides.append((axis, end))

    if not surface.uperiodic and not surface.vperiodic:
        # At a doubly clamped corner, weights and knot widths only
        # scale the two adjacent control polygon legs.
        p = surface.poles
        for u, i, a in ends:
            for v, j, b in ends:
                if _collinear(p[i, j], p[a, j], p[i, b]):
                    corners.append((u, v))
    apex = tips[0] if tips and all(np.array_equal(t, tips[0]) for t in tips[1:]) else None
    return sides, corners, apex


def metrics(surface, n=65, angle=35., *, boundary=False, boundary_factor=1, peak_factor=1,
            span_samples=None, boundary_span_samples=None, boundary_peak_factor=1, boundary_peaks=1,
            interior_peaks=1, local_peak_factor=1, inset_factor=1, gap_factor=1, gap_cells=1):
    """Area RMS of unweighted phase Hessian and its two components, rad/mm².

    Sample cell centres independently from fitting quadrature. Report
    the area fraction excluded by singular phase directions.
    See Field.metrics for boundary, inset, gap, local, full-grid and knot span peak inspection.
    """
    return Field(angles=[angle]).metrics(surface, n, boundary=boundary, boundary_factor=boundary_factor,
                                        peak_factor=peak_factor, span_samples=span_samples,
                                        boundary_span_samples=boundary_span_samples,
                                        boundary_peak_factor=boundary_peak_factor, boundary_peaks=boundary_peaks,
                                        interior_peaks=interior_peaks, local_peak_factor=local_peak_factor,
                                        inset_factor=inset_factor, gap_factor=gap_factor,
                                        gap_cells=gap_cells)[0]


def _hessian_and_norm2(h, m):
    """Unweighted phase Hessian and its squared Frobenius norm."""
    # Keep the three Hessian columns together for the row-wise norm,
    # independent of whether boolean indexing copied the rows.
    h = np.divide(h, m**2, order="C")
    return h, (h*h) @ [1., 2., 1.]


def _sample_peak(uv, h, m, select=None):
    ok = m[:, 0] > np.finfo(float).eps
    if not ok.any():
        return None, None if select is None else [], 0
    if not ok.all():
        uv, h, m = uv[ok], h[ok], m[ok]
    _, total = _hessian_and_norm2(h, m)
    if select is not None:
        return select(total, ok)
    return _peak_summary(uv, total)


def _peak_summary(uv, total):
    i = total.argmax()
    return float(np.sqrt(total[i])), uv[i].tolist(), len(uv)


def _metrics(area, g, h, m, centres=None, select=None):
    ok = m[:, 0] > np.finfo(float).eps
    if not np.isfinite(area).all() or not ok.any():
        raise ValueError("degenerate surface or singular reflected phase")
    # Most lights have a defined phase at every sample. Only gather
    # rows when a light loses area, once for all three RMS measures.
    excluded = 0.
    if not ok.all():
        excluded = float(area[~ok].sum()/area.sum())
        area, g, h, m = area[ok], g[ok], h[ok], m[ok]
    h, total = _hessian_and_norm2(h, m)
    k = np.linalg.norm(g, axis=1)
    p, q = (g / np.where(k > 0, k, 1.)[:, None]).T
    # At a stationary point no direction exists, assign all to spacing.
    direction = _direction2(p, q, *h.T)
    row = _summary(area, total, direction, centres, excluded, ok)
    return row if select is None else (row, select(total, ok))


def _summary(area, total, direction, centres, excluded=0., ok=None):
    def rms(sq):
        return np.sqrt(np.average(np.maximum(sq, 0.), weights=area))

    i = None
    if centres is not None:
        i = total.argmax()
        if ok is not None and not ok.all():
            i = np.flatnonzero(ok)[i]
    return _report((rms(total), rms(total-direction), rms(direction)), total.max(), i, centres, excluded)


# Each component can be a difference of products as large as the whole.
# Below eight roundings (normalization, two products and subtraction,
# twice) a vanishing turn can depend on summation order.
_COMPONENT_ROUNDOFF = 4.*np.finfo(float).eps


def _report(rms, peak, i, centres, excluded=0.):
    floor = _COMPONENT_ROUNDOFF*rms[0] if np.isfinite(rms[0]) else 0.
    spacing, turn = (0. if v < floor else float(v) for v in rms[1:])
    return _metric_row((float(rms[0]), spacing, turn), float(np.sqrt(peak)), i, centres, excluded)


def _metric_row(rms, peak, i, centres, excluded):
    total, spacing, turn = rms
    row = dict(fieldRms=total, fieldPeak=peak,
               spacingRms=spacing, directionRms=turn,
               excludedArea=excluded)
    if centres is not None:
        if centres.ndim == 2:  # A folded grid retains only its regular sites.
            row["fieldPeakUV"] = centres[i].tolist()
        else:
            a, b = divmod(i, len(centres))
            row["fieldPeakUV"] = [float(centres[a]), float(centres[b])]
    return row
