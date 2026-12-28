"""Optional reflection-line fitting after fairfit or on a tensor-product panel.

Use the same angular light pattern as surfacequality.zebra_image with
orthographic cameras. The phase gradient g is perpendicular to a stripe
and its magnitude is inversely proportional to stripe spacing. Its
covariant derivative H splits into the change of stripe frequency and
the change of stripe direction multiplied by frequency. Their squared
norms sum to |H|². This weights turns where stripes actually appear.

A reflected ray parallel to the strip lights has no azimuth. With q the
squared length perpendicular to the lights, fit q² H, which goes to zero
at that pole and needs no angular unwrap or numerical denominator.
Integrate squared residuals in physical area over all requested views.
This is a local surface measure, without visibility or camera foreshortening.
Checked against finite differences of reflected angles on curved graphs
and against fairfit's limit derivatives, including the control-point Jacobian.
Trimmed STEP sampling checked against pointwise classification on a curved
panel with an opening and six reimported Carrera faces. Grid derivatives
checked against paired probes on polynomial and rational trims and an
exactly singular tangent. Bounded multi-view STEP measurements checked
against full fields on a curved opening and reopened Carrera faces.
Per-view energies checked against dense fields with repeated and oblique
lights, and complex residuals checked one view at a time.
Streaming STEP derivatives checked against all nine paired derivatives
on trimmed splines and the reopened Carrera windows.
Spacing energy checked against the balanced residual projection and
graph jets with a weak spacing signal or a pure turn.
Fused STEP light energies checked against NumPy on reopened Carrera
faces, repeated and oblique lights, and unresolved phase gradients.
Direction resolution checked on a weak gradient and reopened Carrera
patches under independent affine changes of the two parameter units.
"""
from __future__ import annotations

from copy import copy
from functools import cached_property, lru_cache
from time import perf_counter

import numpy as np
from scipy import sparse

from . import fairfit as ff, subd


def _unit(x):
    x = np.asarray(x, float)
    if x.shape != (3,) or not np.isfinite(x).all() or not np.linalg.norm(x):
        raise ValueError("expected a finite nonzero 3-vector")
    return x / np.linalg.norm(x)


def _views(views):
    """A constant azimuth offset has no effect on the derivatives."""
    out = []
    for v, axis in views:
        a = _unit(axis)
        x = _unit(np.cross(a, np.eye(3)[np.argmin(abs(a))]))
        out.append((_unit(v), x, np.cross(x, a)))
    if not out:
        raise ValueError("expected at least one (view direction, light axis) pair")
    return out


def _outer(x, y):
    return x[:, None] * y[None, :]


def _energies(H, p, q, with_spacing):
    # Subtracting turn from total loses small signals near a pure turn.
    xx, xy, yx, yy = H
    return (xx**2 + xy**2 + yx**2 + yy**2,
            (xy*p - xx*q)**2 + (yy*p - yx*q)**2,
            (xx*p + xy*q)**2 + (yx*p + yy*q)**2 if with_spacing else None)


@lru_cache(maxsize=1)
def _energy_kernel():
    """Fuse one STEP light after the usual NumPy normal projections."""
    from numba import config, njit
    from numba.extending import register_jitable

    if config.DISABLE_JIT:
        return None
    register_jitable(_energies)

    @njit(cache=True, error_model="numpy")
    def evaluate(view, side, up, sx, sy, scale, total, turn, spacing, column):
        # Scalar version of the two reflected jets in _Field.field.
        # Both mixed entries matter: the sum of outer products can
        # round differently when the last two terms swap places.
        def ray(light, direct, i):
            r, s, K = view
            z, w, J = light

            def first(j):
                return -2*(r[i]*w[j, i] + z[i]*s[j, i])

            def second(j, k):
                return -2*(r[i]*J[j, k, i] + z[i]*K[j, k, i]
                           + s[j, i]*w[k, i] + w[j, i]*s[k, i])

            return (direct - 2*r[i]*z[i], first(0), first(1),
                    second(0, 0), second(0, 1), second(1, 0), second(1, 1))

        valid = True
        for i in range(len(scale)):
            x, xu, xv, X0, X1, X2, X3 = ray(side, sx, i)
            y, yu, yv, Y0, Y1, Y2, Y3 = ray(up, sy, i)
            a, b = x*yu - y*xu, x*yv - y*xv
            h, k = x*xu + y*yu, x*xv + y*yv
            m = x*x + y*y
            H = (m*(x*Y0 - y*X0) - (a*h + h*a), m*(x*Y1 - y*X1) - (a*k + h*b),
                 m*(x*Y2 - y*X2) - (b*h + k*a), m*(x*Y3 - y*X3) - (b*k + k*b))
            length = np.sqrt(a*a + b*b)
            change = length*scale[i]
            live = change > np.sqrt(np.finfo(np.float64).eps)
            divisor = length if live else 1.
            t, u, v = _energies(H, a/divisor, b/divisor, True)
            # An inactive direction can hide length or projection overflow.
            # Replay this view in NumPy to preserve its diagnostics.
            valid &= np.isfinite(change) & np.isfinite(t) & np.isfinite(u) & np.isfinite(v)
            total[i, column] = t
            turn[i, column] = u*live
            spacing[i, column] = v if live else t
        return valid

    return evaluate


class _Field(ff._Exact):
    """Use fairfit's span derivatives, area weights and complex-step Jacobian."""

    _shared_axes = ()
    _local_grid = False
    _uv_area = 1.

    def derivs(self, C):
        # Keep coordinate offsets from producing spurious high derivatives.
        return super().derivs(C - C[0])

    def field(self, D, *, energies=False, spacing=None):
        """Return H and A or their energies, optionally filling spacing per view."""
        t, da = self.tensor(D)
        u, v = D[:, 0], D[:, 1]
        n = self._cross(u, v) / da[:, None]
        # Same orthonormal tangent frame as _Exact.tensor.
        e = u / np.sqrt(self._dot(u, u))[:, None]
        f = self._cross(n, e)
        a = self._dot(e, u)
        b, c = self._dot(e, v), da / a
        l = self._dot(n, D[:, 2]) / a**2
        m = (self._dot(n, D[:, 3]) / a - b*l) / c
        h = (self._dot(n, D[:, 4]) - b*b*l - 2*b*c*m) / c**2
        B = np.column_stack((l, m, m, h)).reshape(-1, 2, 2)
        # Keep the original matrix product, then process a contiguous
        # row of sites per component for all light projections.
        B2 = (B @ B).transpose(1, 2, 0).copy()
        B = B.transpose(1, 2, 0).copy()
        T = t.T[[0, 1, 1, 2, 1, 2, 2, 3]].reshape(2, 2, 2, -1)

        projections = {}

        def normal(p):
            # Weingarten: normal derivatives projected onto a fixed vector.
            key = p.tobytes() if self._shared_axes else None
            if key in projections:
                return projections[key]
            np_ = n @ p
            tangent = np.array((e @ p, f @ p))
            g = -np.einsum("ijp,jp->ip", B, tangent)
            H = -np.einsum("ijkp,kp->ijp", T, tangent) - np_*B2
            if key in self._shared_axes:
                projections[key] = np_, g, H
            return np_, g, H

        def reflection(p):
            # Projection of view - 2 (view.n) n onto p, with gradient and Hessian.
            z, w, J = normal(p)
            return (view @ p - 2*r*z, -2*(r*w + z*s),
                    -2*(r*J + z*K + _outer(s, w) + _outer(w, s)))

        evaluate = None
        shape = (len(D), len(self.views))
        dtype = np.result_type(D, float)
        if energies:
            total, turn = np.empty(shape, dtype), np.empty(shape, dtype)
            scale = self._length_scale(da)
            if self._local_grid and type(D) is np.ndarray and D.dtype == np.float64:
                errors = np.geterr()
                if (type(spacing) is np.ndarray and spacing.shape == shape and spacing.dtype == dtype
                        and spacing.flags.c_contiguous and spacing.flags.writeable and spacing.flags.aligned
                        and errors["under"] == "ignore" and set(errors.values()) <= {"ignore", "warn"}):
                    evaluate = _energy_kernel()
        else:
            fields = np.empty((*shape, 2, 2), dtype)
            gradients = np.empty((*shape, 2), dtype)
        for i, (view, side, up) in enumerate(self.views):
            r, s, K = normal(view)
            if evaluate is not None and evaluate((r, s, K), normal(side), normal(up), view @ side, view @ up,
                                                  scale, total, turn, spacing, i):
                continue
            x, dx, X = reflection(side)
            y, dy, Y = reflection(up)
            # g = grad(atan2(y, x)) = A/q. Differentiate and symmetrise.
            A = x*dy - y*dx
            half = x*dx + y*dy
            H = (x*x + y*y) * (x*Y - y*X)
            H -= _outer(A, half) + _outer(half, A)
            if energies:
                live, length = self._length(A[0], A[1], scale)
                entries = H[0, 0], H[0, 1], H[1, 0], H[1, 1]
                t, u, v = _energies(entries, A[0]/length, A[1]/length, spacing is not None)
                total[:, i], turn[:, i] = t, u*live
                if spacing is not None:
                    spacing[:, i] = np.where(live, v, t)
            else:
                fields[:, i], gradients[:, i] = H.transpose(2, 0, 1), A.T
        return (total, turn, da) if energies else (fields, gradients, da)

    # Optional residual weights for frequency and direction. They are
    # fitted once on the starting shape. Metrics always use physical units.
    coefficients = None

    def _length_scale(self, da):
        # The area derivative is per unit UV. Measure phase change in
        # coordinates normalized to the face box, independent of knot
        # units and grid density. Fitting uses its original unit domains.
        return np.sqrt(da.real if self._uv_area == 1. else da.real * self._uv_area)

    @staticmethod
    def _length(x, y, scale):
        # Analytic length for the complex step. Ignore direction when the
        # phase change over one local length is below numerical resolution.
        length = np.sqrt(x*x + y*y)
        live = length.real*scale > np.sqrt(np.finfo(float).eps)
        return live, np.where(live, length, 1.)

    def split(self, H, A, da):
        live, length = self._length(A[:, :, 0], A[:, :, 1], self._length_scale(da)[:, None])
        d = A / length[:, :, None]
        tangent = np.stack((-d[:, :, 1], d[:, :, 0]), axis=2)
        turn = np.einsum("pvij,pvj->pvi", H, tangent)
        return live, d, turn

    def residual(self, D, energy=None, qw=None, rows=slice(None)):
        H, A, da = self.field(D)
        r = H.reshape(len(D), len(self.views), 4)
        if self.coefficients is not None:
            w, t = self.coefficients
            live, d, turn = self.split(H, A, da)
            spacing = np.einsum("pvij,pvj->pvi", H, d)
            resolved = np.concatenate((w*spacing, t*turn), axis=2)
            r = np.where(live[:, :, None], resolved, w*r)
        return r.reshape(len(D), -1) * np.sqrt(da*self.w[rows]/len(self.views))[:, None]

    def _sample_metrics(self, D):
        spacing = np.empty((len(D), len(self.views)), np.result_type(D, float))
        total, turn, da = self.field(D, energies=True, spacing=spacing)
        values = np.column_stack((total.mean(1), turn.mean(1), spacing.mean(1)))
        return da, values

    def _integrands(self, C):
        return self._sample_metrics(self.derivs(C))

    def metrics(self, C, per_face=False):
        da, values = self._integrands(C)
        weights = self.w * da

        def stats(w, sums):
            if not w:
                return None
            q = np.sqrt(sums / w)
            return dict(fieldRms=float(q[0]), directionRms=float(q[1]), spacingRms=float(q[2]),
                        area=float(w), energy=float(sums[0]))

        result = stats(weights.sum(), weights @ values)
        if per_face:
            sums = np.zeros((self.count, 3))
            np.add.at(sums, self.root, weights[:, None]*values)
            areas = np.bincount(self.root, weights, minlength=self.count)
            result["faces"] = [stats(w, row) for w, row in zip(areas, sums)]
        return result


def _cage_field(H, views, active_faces=None, order=1):
    if order not in ff._GAUSS:
        raise ValueError("expected quadrature order 1 or 2")
    X = _Field(H, order)
    X.root = H.root[X.face_of]
    X.count = len(H.cage.Q)
    if active_faces is not None:
        ids = np.asarray(active_faces)
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= X.count).any():
            raise ValueError("active_faces must be control quad indices")
        keep = np.isin(X.root, ids)
        X.W, X.cols, X.w, X.root = (a[keep] for a in (X.W, X.cols, X.w, X.root))
    if not len(X.w):
        raise ValueError("no regular spans to evaluate")
    # Three world-axis views, each with two perpendicular light directions.
    axes = np.eye(3)
    X.views = _views(views if views is not None else [(v, a) for v in axes for a in axes if not v @ a])
    return X


class _PanelField(_Field):
    def __init__(self, surface, views):
        u, wu = surface.quadrature("u")
        v, wv = surface.quadrature("v")
        self.w = np.outer(wu, wv).ravel()
        self.n_pts = len(self.w)
        self.n = surface.poles.size // 3
        uv = np.column_stack((np.repeat(u, len(v)), np.tile(v, len(u))))
        self._compile_stencils([surface.rows(*uv.T, du, dv).tocoo() for du, dv in ff._DERIVS])
        self.views = _views(views)


def _panel_views(surface, views, direction=None):
    p = surface.poles
    a, b = (p[-1]-p[0]).mean(axis=0), (p[:, -1]-p[:, 0]).mean(axis=0)
    axis = _unit(np.cross(a, b) if direction is None else direction)
    if views is None:
        views = [(axis, a), (axis, np.cross(axis, a))]
    return axis, views


def measure(cage, *, level=2, order=1, views=None, per_face=False):
    """Area RMS of stripe-gradient change, in radians per squared length.

    views contains (orthographic view vector, stripe axis) pairs in world
    coordinates. As in fairfit, skip spans touching a crease or star point.
    order=2 uses two Gauss points per span axis instead of a midpoint.
    With per_face=True, faces with no samples have value None.
    """
    X = _cage_field(subd.Hierarchy(cage, level), views, order=order)
    return X.metrics(cage.V, per_face)


def measure_panel(surface, *, views=None):
    """Measure a full rectangular Surface, without trim loops."""
    _, views = _panel_views(surface, views)
    return _PanelField(surface, views).metrics(surface.poles.reshape(-1, 3))


class _StepField(_Field):
    """Area quadrature at cell centres inside or on a STEP trim."""

    def __init__(self, face, views, grid):
        from collections import Counter
        from OCP.BRepTools import BRepTools
        from . import classa

        if not isinstance(grid, (int, np.integer)) or grid < 2:
            raise ValueError("expected grid of at least two cells per direction")
        evaluator = classa._face_eval(face)
        spline = isinstance(evaluator, classa._BSplineFace)
        u0, u1, v0, v1 = evaluator.bounds if spline else BRepTools.UVBounds_s(face)
        x = (np.arange(grid) + .5) / grid
        us, vs = u0 + (u1-u0)*x, v0 + (v1-v0)*x
        # If even the untrimmed batch fits the paired evaluator, build
        # its small coordinate table directly. A cut can only shrink it.
        reuse = spline and evaluator._local_pairs(len(us)*len(vs), 3)
        uv = (classa._GridUV(us, vs) if reuse else
              np.column_stack([np.repeat(us, grid), np.tile(vs, grid)]))
        # Reuse classifications between trim boxes only in a single UV chart.
        if spline and evaluator.wrap is None:
            inside = classa._spline_inside(face, uv, us, vs)
        else:
            inside = classa._inside(face, uv)
        count = np.count_nonzero(inside)
        if not count:
            raise ValueError("no samples inside face")
        self.views = _views(views)
        # Share only byte-identical directions, including signed zeros.
        # The projections themselves belong to just one block of sites.
        counts = Counter(p.tobytes() for frame in self.views for p in frame)
        self._shared_axes = {key for key, count in counts.items() if count > 1}
        self._uv_area = (u1-u0)*(v1-v0)
        self.w = np.full(count, self._uv_area/grid**2)
        # A trim can leave too few sites for local support. Decide once
        # for the whole face, including the last partial block.
        self._grid = None
        if reuse and evaluator._local_pairs(count, 3):
            # Only pay for compiling light evaluation on spline grids
            # already large enough for the compiled derivative path.
            self._local_grid = True
            self._grid = evaluator, us, vs, inside.reshape(len(us), len(vs))
        else:
            d = evaluator.derivs(uv[inside])
            self.D = np.stack([d[key] for key in ff._DERIVS], axis=1)

    def _blocks(self, blocks):
        if self._grid is None:
            return ((rows, self.D[rows]) for rows in blocks)
        evaluator, us, vs, mask = self._grid
        return evaluator._trimmed_blocks(us, vs, mask, len(self.w), blocks, packed=ff._DERIVS)

    @cached_property
    def D(self):
        # Explicit requests for the full table still get paired probe order.
        _, data = next(self._blocks([slice(0, len(self.w))]))
        self._grid = None
        return data

    def derivs(self, C):
        return self.D

    def _integrands(self, C):
        from .surfacing import _probe_block_size, _probe_blocks

        # Keep the same projection batches as full fields (nine XYZ
        # derivatives, six components per view, seven per shared axis).
        width = max(9*3, 6*len(self.views), 7*len(self._shared_axes))
        block = _probe_block_size(width*self.w.itemsize)
        count = len(self.w)
        if count <= block + 1:
            return self._sample_metrics(self.D)
        da = np.empty(count)
        values = np.empty((count, 3))
        for rows, D in self._blocks(_probe_blocks(count, block)):
            da[rows], values[rows] = self._sample_metrics(D)
        return da, values


def measure_face(face, *, views, grid=64):
    """Sample the *trimmed* STEP face at regular UV cell centres.

    Area-weighted in real units. Increase grid to audit convergence, as
    a narrow feature or a collapsed end can fall between sample lines.
    """
    field = _StepField(face, views, grid)
    result = field.metrics(None)
    if result is None or not np.isfinite(result["fieldRms"]):
        raise ValueError("undefined reflection field on the sampled face")
    return dict(result, samples=len(field.w))


def _errors(error):
    d = np.linalg.norm(error, axis=1)
    return dict(rms=float(np.sqrt(np.mean(d**2))), max=float(d.max()), p99=float(np.percentile(d, 99)))


def _solve(X, C, M, target, basis, band, rounds, valid, strength=1., balance=False):
    """Normalise by initial optical energy, then add mean squared excess
    distance in band units, independent of the station count. Inside the band
    all samples are free. Outside, use the vector to the nearest point
    on each sample's band ball. A step penalty in sample space keeps the
    unconstrained nullspace well posed. It is absent from the score.
    """
    from scipy.sparse.linalg import spsolve

    if not np.isfinite(band) or band <= 0 or not isinstance(rounds, int) or rounds < 1:
        raise ValueError("expected a positive band and positive integral rounds")
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("expected a positive finite strength")
    C = C.copy()
    B = sparse.kron(sparse.eye(3), M, format="csr") @ basis / band
    # Restrict the tradeoff to samples an edit can move. Extra faces
    # outside the active footprint must not dilute its band penalty.
    B.eliminate_zeros()
    affected = np.diff(B.indptr).reshape(3, -1).any(axis=0)
    n = max(1, int(affected.sum()))
    damp = (B.T @ B)/n
    start = X.metrics(C)
    if balance:
        terms = np.array([start["spacingRms"], start["directionRms"]])
        # Equal starting shares of the *same* integrated energy. If one
        # term is absent, retain the ordinary joint objective.
        if terms.min() > np.sqrt(np.finfo(float).eps)*start["fieldRms"]:
            weights = 1/terms
            X.coefficients = weights*start["fieldRms"]/np.linalg.norm(weights*terms)
    initial = start["energy"]/strength
    before = dict(start, **_errors(M @ C - target))

    def score(P):
        d = (M @ P - target) / band
        radius = np.linalg.norm(d, axis=1) * affected
        excess = d * (1 - 1/np.maximum(radius, 1))[:, None]
        energy = X.energy(P)
        return energy/initial + np.sum(excess**2)/n, excess, radius > 1, energy

    trail = []
    if initial > 0 and basis.shape[1]:
        value, excess, active, energy = score(C)
        for _ in range(rounds):
            r, J = X.linearise(C, None)
            J = J @ basis
            A = B[np.tile(active, 3)]
            K = (J.T @ J)/initial + (A.T @ A)/n + damp
            rhs = J.T @ r / initial + B.T @ ff._v(excess)/n
            step = spsolve(K.tocsc(), -rhs)
            if not np.isfinite(step).all() or -step @ rhs <= np.finfo(float).eps * value:
                break
            delta = ff._m(basis @ step)
            alpha = 1.
            while alpha > np.sqrt(np.finfo(float).eps):
                candidate = C + alpha*delta
                if valid(candidate):
                    result = score(candidate)
                    # Never exchange a rougher reflection for a smaller distance.
                    if result[0] < value and result[3] < energy*(1 - np.sqrt(np.finfo(float).eps)):
                        C = candidate
                        value, excess, active, energy = result
                        trail.append(dict(score=float(value), step=alpha, energy=float(energy),
                                          outside=int(active.sum())))
                        break
                alpha *= .5
            else:
                break
    after = dict(X.metrics(C), **_errors(M @ C - target))
    return C, dict(before=before, after=after, band=float(band), strength=float(strength), trail=trail,
                   balance=X.coefficients is not None, views=len(X.views), samples=len(target),
                   affectedSamples=int(affected.sum()), energySamples=len(X.w))


def polish(cage, mesh, *, band=.5, strength=1., level=2, order=1, rounds=4, views=None,
           active_faces=None, symmetry=None, balance=False):
    """Polish a fair_fit cage without changing the input. Return cage, report.

    Closest mesh points at the original fine limit vertices are fixed
    correspondences. Distance to those points bounds nearest mesh distance
    there. Hold declared symmetry of increments and freeze crease vertices.
    active_faces limits the optical objective to those cage quads and the
    edit to their control points and mirror images. The band covers all
    affected samples including neighbouring faces. No inter-sample
    guarantee is implied.
    Supply symmetry as in fairfit when the cage declares only mirror indices.
    The score is strength times the energy relative to its starting value
    plus mean squared distance beyond the band, in band units. A smaller
    strength favours closer fits. Only steps lowering both field energy
    and score are eligible. order controls quadrature as in measure.
    With balance=True and both terms resolved, give frequency and direction
    equal initial weight. The trail records weighted energy. The before and
    after measurements always report the unweighted field.
    """
    t0 = perf_counter()
    H = subd.Hierarchy(cage, level)
    X = _cage_field(H, views, active_faces, order)
    Z = ff._symmetry_basis(cage, symmetry)[0]
    if Z is None:
        Z = sparse.eye(cage.n*3, format="csr")
    if active_faces is not None:
        controls = np.zeros(cage.n, bool)
        controls[X.cols[(X.W != 0).any(axis=1)]] = True
        Z = Z[:, np.asarray(abs(Z[np.tile(controls, 3)]).sum(axis=0)).ravel() != 0]
    if cage.crease.any():
        fixed = np.tile(cage.sharpness != 0, 3)
        Z = Z[:, np.asarray(abs(Z[fixed]).sum(axis=0)).ravel() == 0]
    target = subd._closest(mesh, H.M @ cage.V, subd._edge_for(mesh))[0]
    original = subd._folds(H, cage.V)

    def valid(C):
        return not np.setdiff1d(subd._folds(H, C), original).size and not ff._collapsed(H, H.M @ C)

    result = copy(cage)
    result.V, report = _solve(X, cage.V, H.M, target, Z, band, rounds, valid, strength, balance)
    report.update(seconds=perf_counter()-t0, order=order, level=level, folds=len(subd._folds(H, result.V)))
    return result, report


def polish_panel(surface, source, *, band=.5, strength=1., rounds=4, views=None, direction=None):
    """Polish a rectangular B-spline height graph above a uniform source grid.

    source[i,j] gives a 3D station for u=i/(nu-1), v=j/(nv-1). All poles
    move parallel to direction (default normal of the mean chord frame).
    Its projection onto the perpendicular plane stays fixed. Supply a graph
    with one-to-one projection along that direction. Returns Surface, report.
    As in polish, strength is the cost of the initial reflection field,
    in units of mean squared excess distance relative to the band.
    """
    t0 = perf_counter()
    source = np.asarray(source, float)
    if source.ndim != 3 or source.shape[-1] != 3 or min(source.shape[:2]) < 2 or not np.isfinite(source).all():
        raise ValueError("source must be a finite (nu,nv,3) grid")
    axis, views = _panel_views(surface, views, direction)
    X = _PanelField(surface, views)
    M = surface.rows(np.linspace(0., 1., len(source))[:, None], np.linspace(0., 1., source.shape[1]))
    basis = sparse.kron(axis[:, None], sparse.eye(X.n), format="csr")
    P, report = _solve(X, surface.poles.reshape(-1, 3), M, source.reshape(-1, 3), basis,
                       band, rounds, lambda C: True, strength)
    report["seconds"] = perf_counter()-t0
    return surface.with_poles(P.reshape(surface.poles.shape)), report
