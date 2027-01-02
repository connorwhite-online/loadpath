"""Fit orthographic reflection lines on an axis-aligned rectangular scan.

The two stripe phases are the screen components of the specular ray in
units of stripe pitch. Their level curves are zebra lines. The gradient
points across the lines and its magnitude is their local frequency.
Its derivative therefore measures changes of direction and spacing.
Checked on a tilted plane, a curved analytic graph and six Carrera windows.
Batched screen derivatives were checked against nine separate complex
steps for all three stripe losses and STEP readback on the six windows.
Checked backtracking after a new triangle constraint on a scalar
projection and the reopened Carrera windshield under 32 lights.
Checked angular compression on a nearly unconstrained graph, a guarded
side panel and the six reopened windows under 32 strip lights.
The mixed quadratic and quartic refinement was checked against both
pure losses on a synthetic crown and six reopened Carrera windows.
Adaptive mixed perimeter weighting was checked against arc length
and complex steps on tilted jets and offset lights on the six windows.
The quadratic face and sixth-power rim fit was checked on unequal
spans, a crowned scan and the same six windows after STEP readback.
Adding a sixth power on the face with separate descent on the rim
was checked against complex steps and independent lights after STEP.
Checked a stalled face and rim retry against complex-step gradients,
a synthetic crown and the six reopened windows under offset lights.
Screening shortened mixed steps on the rim assumes pointwise lighting.
Compared with full evaluations on unequal grids, a stalled crown and
six Carrera windows with crossed, dense and compressed strip lights.
Checked the rim-only power correction against a full-grid evaluation
on oblique jets and the six windows, including both slope steps.
Sharing the initial mixed residual was checked against fresh evaluations
on unequal grids and the fitted nets and STEP bounds on all six windows.
Whole-grid refinement assumes a rectangular height scan across C3 seams.
Local derivative rows were checked against the full recurrence on
unequal spans, repeated seams and the six Carrera networks.
Checked against independent reflection samples on the reopened Carrera
networks and a synthetic scan with unequal spans. Its weighted stripe
Jacobian was checked against complex steps with frozen light weights.
Screening shorter steps at scan stations and their midpoints was checked
on a rippled graph with unequal patches and the reopened Carrera windshield.
Balancing conflicting directional derivatives was checked on cubic height
scans with moving contacts and the six reopened Carrera networks.
The optional comb correction assumes uniformly spaced open sections.
Its angular derivatives were checked against complex steps and its
reflection peaks against six reopened Carrera networks.
Its choice of reversal intervals was checked against the bracketed
walk at flat rests and at the one-degree threshold.
The optional patch peak step was checked against separate light sweeps
on unequal synthetic patches and six reopened Carrera networks.
A further local step includes newly limiting samples and lights. Its
perimeter and patch peaks were checked on the reopened scans and a
synthetic crown with unequal spans.
The rim correction integrates each projected edge separately.
Checked against independent light sweeps on a synthetic crown and
the outer edges of the six reopened Carrera windows.
The subsequent perimeter sweep checks both maxima for each whole
degree. Checked at offset lights and stations on the same windows
and an unequal-span crown.
Crossing the return walks with knot-aligned sections and steering
away from bracketed turns were checked on a two-span ripple and
the Carrera windshield with shifted sections and integrated arcs.
Targeting the last interior leg was checked on an asymmetric crown
and the joined Carrera roof.
Reusing spline rows and retrying failed return walks first were
checked against fresh grids on unequal spans and both Carrera probe sets.
The shared quintic recurrence and stripe-only edge gradients were
checked against separate derivative orders and full grid losses on
unequal spans and both Carrera probe sets.
Rectangular probe evaluation of the initial heights and their step
was checked against paired products on the six Carrera networks.
Screening step fractions by remaining travel was checked on tied
contacts and against full scans on both Carrera probe sets.
Paired peak derivatives were compared with one light at a time on
mixed slopes and both probe densities of the same six networks.
Knot-aligned combs on open height graphs were checked against individual
sections on unequal spans and a density sweep across the windshield seams.
Packing real line-search trials and summing the two stripe energies
were checked against separate array operations on the same grids.
The separable fit and refinement equations are checked against dense Kronecker
products and complex steps on rectangular quintic nets.
Splitting each local Gram matrix by derivative order was checked against
dense Jacobians and the original products on six Carrera windows.
Accumulating the tensor contractions in place was checked against
separate products on rectangular grids and the same reopened panels.
Packing derivative columns in blocks was checked against whole arrays
on unequal grids and the six Carrera windows under 2 and 32 lights.
Basis products assume fixed axes within a fit. Reuse across linearizations
is checked against uncached products and the six Carrera windows.
Reusing active constraints is checked against fresh projections and the
triangle bounds of six reopened Carrera windows.
Fixed triangle vertex rows and knot spans are checked against fresh
bounds on a moving peak with interleaved probes and six Carrera scans.
The optional rim loss is checked against line integrals on a tilted
graph and independent reflection scans of the reopened windows.
The balanced rim model linearizes variation before taking its sixth
power. Shared slope derivatives were checked against separate loss
evaluations, dense derivatives and the reopened Carrera doors.
The optional focus step assumes that larger local variation at a scan
edge warrants more weight. Repeated steps and perimeter backtracking
were checked on the same reopened scans and synthetic height fields.
Edge energy weighting uses the same local sixth power as the rim
integral. Checked on synthetic edge peaks and both Carrera door scans.
Interpolating opposing edge trials assumes fixed corner jets and affine
point constraints. Checked on a Gaussian crest and the reopened −X door.
Shortening repeated energy steps uses a local quadratic only to propose
a step length. Checked on crowned crests and the reopened +X door.
Interior focus adds a bounded area penalty at persistent maxima, checked
against independent samples on a synthetic scan and reopened Carrera STEP.
Following a maximum back to the perimeter and retrying a rejected
edge penalty were checked on a decaying sine surface and the Carrera roof.
Extra peak probes in focused steps were checked against dense scans
and local searches on decaying sines and the reopened Carrera rear glass.
Paired peak probes assume pointwise built-in lighting. Checked against
separate jets on unequal axes, tied maxima and six Carrera windows.
Comb screening reuses the two fixed axes of each trial graph. Checked
against fresh faces on all three height axes and six Carrera windows.
Reuse of the last real sixth-power evaluation assumes fixed lighting and
basis within a fit. Checked against fresh evaluations through a rejected
step and a retry with different edge weights.
Fixed-slope derivatives are checked against nine complex steps on flat,
steep and obliquely lit graphs, including singular strip directions.
Updating one residual at a time was checked on reused derivative
buffers and against the full products on six Carrera windows.
Contiguous derivative columns are checked against sample-major jets
on rectangular grids and six reopened Carrera windows.
Optional curvature comb repair is checked on projected height scans
and the six reopened Carrera windows with screen-space reflection losses.
The retry for a visible bump targets excess reversals of the original
projection. The retry weights directional smoothing by the surface
area of that projection. Checked against tangent cross products on
a rippled scan and the six reopened Carrera windows.
Bracketed reversals were checked on mixed turn walks and a dense
comb sweep on the reopened Carrera windshield.
Higher-order quadrature for newly affected sections is checked against
quintic bending integrals, rippled scans and dense STEP sections.
The bending per projected cell and its transverse strip width are checked
against projected tangents and the reopened Carrera windshield under strip lights.
The two directional bending terms were checked against the full nine
derivatives on rectangular nets and STEP readback on six Carrera windows.
Reusing the first height correction across triangle witnesses was checked
against fresh projections and STEP readback on six Carrera windows.
Strip widths at excess turns were checked against tangent cross products
on a tilted graph and on rippled scans and the reopened Carrera windows.
Shared turn gradients were compared with independent assemblies on
mixed walks and the reopened Carrera windows.
Reusing the accepted retry's bump readings is checked against fresh
comb reports on a near-edge bump and six reopened Carrera windows.
Polish rollback is checked against shorter fits of the reopened Carrera
windshield and independent triangle certificates after dense rejections.
The extra turn check during higher-power fitting is checked against
the rear glass at independent comb densities after STEP export.
"""
import numpy as np
from . import fairfit, surfacing as S
from .stripefield import Field


def field(jet, pitch=np.sin(np.deg2rad(5.))):
    """Return phase, gradient and Hessian for both orthographic stripe sets.

    Each row is the height's x,y,xx,xy,yy,xxx,xxy,xyy,yyy derivatives in
    physical screen coordinates. No wrapping or stripe threshold enters
    the fit. This rational expression also supports complex-step Jacobians.
    """
    jet = np.asarray(jet)
    if jet.ndim != 2 or jet.shape[1] != 9 or not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("expected nine height derivatives per row and a positive stripe pitch")
    slopes = jet[:, :2]
    first = jet[:, [[2, 3], [3, 4]]]
    second = jet[:, [[[5, 6], [6, 7]], [[6, 7], [7, 8]]]]
    # n=(-p,-q,1)/sqrt(B). Differentiate B * phase = -2*(p,q)/pitch twice.
    B = 1 + (slopes**2).sum(axis=1)
    dB = 2 * np.einsum("ni,nij->nj", slopes, first)
    ddB = 2 * (np.einsum("nij,nik->njk", first, first) + np.einsum("ni,nijk->njk", slopes, second))
    phase = -2 * slopes / (pitch * B[:, None])
    grad = (-2 * first / pitch - phase[:, :, None] * dB[:, None, :]) / B[:, None, None]
    cross = grad[:, :, :, None] * dB[:, None, None, :]
    hess = (-2 * second / pitch - phase[:, :, None, None] * ddB[:, None]
            - cross - cross.swapaxes(2, 3)) / B[:, None, None, None]
    return phase, grad, hess


def _residual(jet, diagonal, crossed=False):
    # Divide by local frequency to read turning and *relative* frequency
    # change. Regularize where a full stripe does not fit on the face.
    _, grad, hess = field(jet)
    if crossed:
        # A rotated stripe phase is the same linear combination of the
        # reflected components. Rotate *before* normalizing by frequency.
        # Each orientation then has its own local spacing and direction.
        rotate = np.array([[1., 1.], [-1., 1.]]) / np.sqrt(2)
        grad = np.concatenate((grad, rotate @ grad), axis=1)
        extra = rotate @ hess.reshape(len(jet), 2, 4)
        hess = np.concatenate((hess, extra.reshape(hess.shape)), axis=1)
    scale = np.sqrt(np.sum(grad**2, axis=2) + diagonal**-2)
    return (hess / scale[:, :, None, None]).reshape(len(jet), -1)


def _isotropic(jet, diagonal):
    """Integrate the relative field variation over all strip rotations.

    For a unit light direction l, the squared Hessian of l.phase is
    divided by l' A l, with A = grad grad' + I/diagonal². In A's
    eigenframe the mean of l l' / (l' A l) has diagonal entries
    1/(sqrt(a)*(sqrt(a)+sqrt(b))) and likewise for b. Thus the mean
    is inv(M), M = A + sqrt(det A) I. Use its symmetric square root
    so that rotating the lights preserves the Gauss-Newton model too.
    Double the energy to match the two perpendicular lights in _residual.
    """
    _, g, h = field(jet)
    a, b, c, d = g.reshape(-1, 4).T
    floor = diagonal**-2
    xx, xy, yy = a*a+b*b, a*c+b*d, c*c+d*d
    # Form det(A) without subtracting two large, nearly equal terms
    # along a cylinder. Use analytic operations for complex steps.
    root = np.sqrt((a*d-b*c)**2 + floor*(xx+yy+floor))
    trace = xx+yy+2*(floor+root)
    det_root = np.sqrt(root*trace)
    factor = np.sqrt(2 / (trace+2*det_root)) / det_root
    shift = floor+root+det_root
    R = np.stack([yy+shift, -xy, -xy, xx+shift], axis=1) * factor[:, None]
    return (R.reshape(-1, 2, 2) @ h.reshape(-1, 2, 4)).reshape(-1, 8)


def _axes(poles, lengths, axes, transforms, knots=None):
    # Transform each 1D derivative before forming the tensor product.
    basis = []
    for axis, (n, length, t) in enumerate(zip(poles, lengths, axes)):
        if knots is None:
            values = [S.basis(n, 5, False, t, i) / length**i for i in range(4)]
        else:
            # Take right derivatives at a repeated seam and close the last span.
            t = np.clip(np.atleast_1d(np.asarray(t, float)), 0, 1)
            jet = S._open_basis(knots[axis], 5, t, 3, through=True)
            values = [B / length**i for i, B in enumerate(jet)]
        if transforms is not None:
            values = [B @ transforms[axis] for B in values]
        basis.append(values)
    return basis


def _matrix(poles, lengths, axes, transforms=None):
    # Fill the final tensor in (sample, derivative, pole) order. Stacking
    # nine full Kronecker products would duplicate the largest basis.
    u, v = _axes(poles, lengths, axes, transforms)
    mu, nu = u[0].shape
    mv, nv = v[0].shape
    rows = np.empty((mu, mv, len(fairfit._DERIVS), nu, nv), dtype=np.result_type(u[0], v[0]))
    for k, (i, j) in enumerate(fairfit._DERIVS):
        np.multiply(u[i][:, None, :, None], v[j][None, :, None, :], out=rows[:, :, k])
    return rows.reshape(mu*mv, len(fairfit._DERIVS), nu*nv)


def _column_jet(left, v):
    # Write each derivative straight into its contiguous column. The
    # leading axes of left include any batches of local probe grids.
    shape = (len(fairfit._DERIVS), *left[0].shape[:-1], v[0].shape[-2])
    jets = np.empty(shape, dtype=np.result_type(left[0], v[0]))
    for k, (a, b) in enumerate(fairfit._DERIVS):
        np.matmul(left[a], v[b].swapaxes(-1, -2), out=jets[k])
    return jets.reshape(len(jets), -1).T


class _TensorBasis:
    """Keep the two spline axes separate on tensor quadrature grids."""

    def __init__(self, poles, lengths, nodes, transforms, *, columns=True, knots=None):
        self.u, self.v = _axes(poles, lengths, nodes, transforms, knots)
        self.grid = tuple(map(len, nodes))
        self.poles = poles
        self.columns = columns
        self._products = {}
        self._product_bytes = 0

    def __matmul__(self, c):
        net = c.reshape(self.poles)
        left = [B @ net for B in self.u]
        if self.columns:
            return _column_jet(left, self.v)
        jets = [left[i] @ self.v[j].T for i, j in fairfit._DERIVS]
        return np.stack(jets, axis=-1).reshape(-1, len(jets))

    def adjoint(self, rows, derivs=fairfit._DERIVS):
        """Apply the transpose to one or more sets of local derivatives."""
        rhs = np.zeros((*rows.shape[:-3], *self.poles))
        for a, (i, j) in enumerate(derivs):
            rhs += self.u[i].T @ rows[..., a] @ self.v[j]
        return rhs

    def normal_equations(self, partials, delta, r):
        """Compute J.T @ J and J.T @ (J @ delta - r) without forming J.

        At a sample, J is the product of the local residual derivatives
        and the nine tensor basis rows. Contract the residual components
        first, leaving one small Gram matrix per sample.
        """
        derivs = fairfit._DERIVS
        n, components, width = partials.shape
        third = derivs.index((3, 0))

        def project(p, step, values):
            error = (p @ step)[:, :, 0] - values
            return error[:, None, :] @ p

        def products(p, out):
            # A single P.T @ P can dispatch a symmetric rank-k update for
            # every tiny matrix. Separate the third derivatives to keep
            # two rectangular products, each summing over all lights.
            for rows in (slice(None, third), slice(third, None)):
                np.matmul(p[:, :, rows].swapaxes(1, 2), p, out=out[:, rows])

        # Graph derivatives are contiguous along the sample axis. Packing
        # them in blocks keeps the original columns alive alongside the
        # local matrices and both vectors. Only do so if this saves space.
        # Allow for the packed rows, their product and the subtraction.
        per_site = components * (width + 2) * partials.itemsize
        block = max(1, S._BASIS_CACHE_MAX_ENTRY // per_site)
        overlap = n * width * (width + 2) * partials.itemsize
        values = r.reshape(n, components)
        if partials.flags.c_contiguous or partials.nbytes <= overlap + block * per_site:
            p = np.ascontiguousarray(partials)
            del partials
            rhs = self.adjoint(project(p, (self @ delta)[:, :, None], values).reshape(*self.grid, width))
            local = np.empty((n, width, width), dtype=p.dtype)
            products(p, local)
            del p
        else:
            step = (self @ delta)[:, :, None]
            projected = np.empty((n, 1, width), dtype=np.result_type(partials, step, r))
            local = np.empty((n, width, width), dtype=partials.dtype)
            for start in range(0, n, block):
                sites = slice(start, start + block)
                p = np.ascontiguousarray(partials[sites])
                projected[sites] = project(p, step[sites], values[sites])
                products(p, local[sites])
                del p
            del partials, step
            rhs = self.adjoint(projected.reshape(*self.grid, width))
            del projected

        return self._hessian(derivs, local), rhs.ravel()

    def _hessian(self, derivs, local):
        """Lift the local Gram matrices for the listed derivatives to pole space."""
        # Contract the shorter pole axis first. Its pair products occur
        # once per derivative pair, the longer ones only once per group.
        nu, nv = self.poles
        width = len(derivs)
        local = local.reshape(*self.grid, width, width)
        if nu > nv:
            reversed_orders = [(j, i) for i, j in derivs]
            gram = self._gram(self.v, self.u, reversed_orders, local.swapaxes(0, 1)).T
        else:
            gram = self._gram(self.u, self.v, derivs, local)
        # From (u,u',v,v') to the flattened pole order (u,v),(u',v').
        H = gram.reshape(nu, nu, nv, nv).transpose(0, 2, 1, 3).reshape(nu*nv, nu*nv)
        return H + H.T

    def _gram(self, u, v, derivs, local):
        from scipy.linalg.blas import dgemm

        nu, nv = u[0].shape[1], v[0].shape[1]
        gram = np.zeros((nu*nu, nv*nv))

        def pairs(axis, i, k, start=0, stop=None):
            # Many derivative pairs use the same two orders on this
            # axis. Only the weights change between solves. Bound all
            # retained products for both axes together, including blocks.
            key = (axis is self.u, i, k, start, stop)
            if key in self._products:
                return self._products[key]
            x, y = axis[i][:, start:stop], axis[k]
            product = (x[:, :, None] * y[:, None, :]).reshape(len(x), -1)
            if self._product_bytes + product.nbytes <= S._BASIS_CACHE_MAX_ENTRY:
                self._products[key] = product
                self._product_bytes += product.nbytes
            return product

        errors = np.geterr()
        direct = (u[0].dtype == v[0].dtype == local.dtype == np.float64
                  and errors["under"] == "ignore" and set(errors.values()) <= {"warn", "ignore"})

        def add(target, left, right, *, transpose=False):
            # Accumulate the transposed product so BLAS sees contiguous
            # columns without packing either factor or the output. Keep
            # NumPy for partial column blocks and strict diagnostics.
            if direct and target.flags.c_contiguous:
                target[:] = dgemm(1., right.T, left.T, trans_b=transpose,
                                  beta=1., c=target.T, overwrite_c=True).T
            else:
                target += (left.T if transpose else left) @ right

        # Take one triangle in (v order, u order). All terms with the
        # same pair of v derivatives share the right factor, so sum their
        # u contractions first. This leaves 10 right factors for 45 terms.
        groups = {}
        for a, (i, j) in enumerate(derivs):
            for b, (k, l) in enumerate(derivs):
                if (j, i) >= (l, k):
                    groups.setdefault((j, l), []).append((a, b, i, k))

        # Each extra v pole expands to one whole axis matrix of products.
        # Bound the temporary even for long, narrow control nets.
        width = max(1, S._BASIS_CACHE_MAX_ENTRY // v[0].nbytes)
        block = np.empty((nu*nu, local.shape[1]))
        for (j, l), terms in groups.items():
            block.fill(0.)
            for a, b, i, k in terms:
                weight = local[:, :, a, b].copy()
                if a == b:
                    weight *= .5  # Add the transpose once at the end.
                add(block, pairs(u, i, k), weight, transpose=True)
            for start in range(0, nv, width):
                add(gram[:, start*nv:(start+width)*nv], block, pairs(v, j, l, start, start+width))
        return gram


class _ScreenLoss:
    """Curvature and orthographic stripes at the same quadrature sites."""

    def __init__(self, jet, energy, diagonal, quadrature):
        self.energy = energy
        self.diagonal = diagonal
        self.quadrature = quadrature
        # Balance both terms at the least-squares start on the training grid.
        stripe = np.linalg.norm(self._stripes(jet) * quadrature)
        self.weight = np.linalg.norm(fairfit.graph_variation(jet) * quadrature) / stripe if stripe else 0.

    def _stripes(self, jet):
        if self.energy == "isotropic":
            return _isotropic(jet, self.diagonal)
        return _residual(jet, self.diagonal, crossed=self.energy == "highlight4")

    def __call__(self, jet):
        return np.column_stack((fairfit.graph_variation(jet), self.weight * self._stripes(jet))) * self.quadrature

    def partials(self, jet):
        # Batch independent complex steps, keeping sites contiguous.
        # Curvature mixes all four third derivatives in the tangent frame.
        n = len(jet)
        steps = np.empty((9, 9, n), complex)
        steps[:] = jet.T[:, None, :]
        np.einsum("iin->in", steps)[:] += 1e-30j
        curvature = fairfit.graph_variation(steps.reshape(9, -1).T).reshape(9, n, 4)

        # For any stripe phase F(p,q), the third derivatives only enter
        # Hessian slot ij as F_p z_xij + F_q z_yij. Frequency and the
        # isotropic transform depend only on lower derivatives. Perturb
        # xxx and yyy together to read both coefficients from xx and yy.
        steps[8, 5] += 1e-30j
        stripes = self.weight * self._stripes(steps[:, :6].reshape(9, -1).T).reshape(6, n, -1)
        out = np.zeros((n, 4 + stripes.shape[2], 9))
        out[:, :4] = ((curvature * self.quadrature).imag * 1e30).transpose(1, 2, 0)
        values = (stripes * self.quadrature).imag * 1e30
        out[:, 4:, :5] = values[:5].transpose(1, 2, 0)
        pair = values[5].reshape(n, -1, 4)[:, :, ::3]
        # Per light, rows xx, xy, yx, yy against columns xxx, xxy, xyy, yyy.
        third = out[:, 4:, 5:].reshape(n, -1, 4, 4)
        third[:, :, 0, :2] = pair
        third[:, :, 1, 1:3] = pair
        third[:, :, 2, 1:3] = pair
        third[:, :, 3, 2:] = pair
        return out


def _partials(residual, jet, *, face_slopes=None):
    # Bound the complex step matrix. Larger screens use one column at a time.
    if isinstance(residual, _ScreenLoss) and 9 * jet.size * np.dtype(complex).itemsize <= S._BASIS_CACHE_MAX_ENTRY:
        return residual.partials(jet)
    if isinstance(residual, _GridLoss):
        return residual.partials(jet)
    # Each perturbation and the graph formulas read one column at a time.
    # Custom fields may change the residual, so differentiate those in full.
    graph = isinstance(residual, _GraphLoss) and (residual.field is None or type(residual.field) is Field)
    perturbed = jet.astype(complex, order="F")
    for i in range(2 if graph else jet.shape[1]):
        perturbed[:, i] += 1e-30j
        if face_slopes is None:
            values = residual(perturbed).imag
        else:
            # Both rim losses use the same perturbed graph. Extract
            # the area term before applying the local sixth power and
            # replacing surface weights by arc lengths on edge rows.
            raw, square = _variation(perturbed, residual.field)
            face_slopes[:, :, i] = (raw * residual.weights).imag * 1e30
            weights = _rim_weights(perturbed, residual.weights, residual.rim)
            values = (raw * square * weights).imag
            del raw, square
        if i == 0:
            # Keep only the two slope columns during the complex light
            # evaluations. Their work arrays can be larger than the jets.
            count = 2 if graph else jet.shape[1]
            partials = np.empty((*values.shape, count), dtype=values.dtype)
        np.multiply(values, 1e30, out=partials[:, :, i])
        del values  # The imaginary view retains the whole complex residual.
        perturbed[:, i] -= 1e-30j
    if graph:
        del perturbed
        partials = _complete_partials(residual, jet, partials)
    return partials


def _complete_partials(residual, jet, slopes):
    # The analytic derivatives fill entire sample columns. Keep
    # them contiguous until the per-sample matrix products below.
    columns = np.empty((slopes.shape[1], jet.shape[1], len(jet)), dtype=slopes.dtype)
    columns[:, :2] = slopes.transpose(1, 2, 0)
    partials = columns.transpose(2, 0, 1)
    residual.fixed_slope_partials(jet, partials[:, :, 2:])
    return partials


def _linearise(residual, jet, basis):
    J = np.ascontiguousarray(_partials(residual, jet)) @ basis
    return J.reshape(-1, basis.shape[-1])


def _penalize_turns(H, g, penalty, energy, delta):
    # Linearize the offending angular excursions only for the proposal.
    # The original nonlinear acceptance energies stay unchanged.
    rows, angles = penalty
    weighted = energy * rows.T
    H += weighted @ rows
    g += weighted @ (rows @ delta - angles)


def _normal_equations(basis, residual, jet, delta, r):
    if isinstance(basis, _TensorBasis):
        if isinstance(residual, _GridLoss):
            H, g = basis.normal_equations(residual.linearize(basis, jet, r), delta, r)
            if residual.penalty is not None:
                _penalize_turns(H, g, residual.penalty, residual.reference[0], delta)
            return H, g
        return basis.normal_equations(_partials(residual, jet), delta, r)
    J = _linearise(residual, jet, basis)
    return J.T @ J, J.T @ (J @ delta - r)


def _smooth_sections(basis, jet, delta, weights, section_weights):
    """A local turn correction can move a bump to a neighbouring section.
    Fair the full span along each affected axis in the proposal only.
    The third height derivative has units of curvature per length, like
    the variation residual. Backtracking still uses the original loss.
    """
    scale = weights * np.sqrt(section_weights)
    orders = ((3, 0), (0, 3))
    pure = [fairfit._DERIVS.index(order) for order in orders]

    if isinstance(basis, _TensorBasis):
        # Each residual depends on just its own third derivative. Perturb
        # both together, preserving the complex-step rounding of _partials.
        slope = (1e-30j * scale).imag * 1e30
        error = slope * (basis @ delta)[:, pure] - jet[:, pure] * scale
        rhs = basis.adjoint((error * slope).reshape(*basis.grid, 2), orders)
        local = np.zeros((len(jet), 2, 2))
        local[:, 0, 0], local[:, 1, 1] = (slope * slope).T
        return basis._hessian(orders, local), rhs.ravel()

    def directional(values):
        return values[:, pure] * scale

    return _normal_equations(basis, directional, jet, delta, directional(jet).ravel())


def _balanced_rim_equations(basis, loss, jet, delta, r):
    """Model the sixth power of a locally affine variation vector.

    At one site write the weighted residual as R = x |x|², absorbing
    the cube root of the residual weight into x. The Hessian of
    |x|⁶/2 has transverse and radial factors 3 and 15 times |x|⁴.
    J.T @ J for R gives 1 and 9. Rescale the two parts of J, and
    counter-scale R in its radial direction to preserve J.T @ R.
    """
    values = r.reshape(len(jet), -1)
    # Retain only the two complex-step columns for the face solve.
    # Custom lighting still differentiates each full loss separately.
    slopes = None
    if loss.field is None or type(loss.field) is Field:
        slopes = np.empty((*values.shape, 2))
    partials = np.ascontiguousarray(_partials(loss, jet, face_slopes=slopes))
    length = np.linalg.norm(values, axis=1, keepdims=True)
    unit = np.divide(values, length, out=np.zeros_like(values), where=length > 0)
    transverse, radial = np.sqrt(3.), np.sqrt(15./9.)
    along = np.einsum("ij,ijk->ik", unit, partials)
    partials *= transverse
    # Apply one row at a time to leave room for the saved slopes.
    for i in range(unit.shape[1]):
        partials[:, i] += (radial - transverse) * unit[:, i:i+1] * along
    del along, unit, length
    H, g = basis.normal_equations(partials, delta, r / radial)
    del partials

    # At the current RMS variation the two terms have equal energy
    # density. Freeze that scale for this solve. The face integral
    # excludes the extra line weights on the four edges.
    quadratic = _GraphLoss(loss.field, loss.weights)
    residual = quadratic(jet).ravel()
    area = np.sum(loss.weights**2 * np.sqrt(1 + np.sum(jet[:, :2]**2, axis=1, keepdims=True)))
    scale = ((residual @ residual) / area)**2
    if slopes is None:
        Q, b = _normal_equations(basis, quadratic, jet, delta, residual)
    else:
        partials = _complete_partials(quadratic, jet, slopes)
        del slopes
        partials = np.ascontiguousarray(partials)
        Q, b = basis.normal_equations(partials, delta, residual)
    return H + scale * Q, g + scale * b


def _quadrature(poles, order, *, boundary=False):
    q, weights = np.polynomial.legendre.leggauss(order)
    nodes = [(np.arange(n-5)[:, None] + (1+q)/2).ravel() / (n-5) for n in poles]
    axes = [np.tile(weights, n-5) for n in poles]
    if boundary:
        # Include all four edges and corners in the peak check without
        # assigning surface area to the extra samples.
        nodes = [np.r_[0., t, 1.] for t in nodes]
        axes = [np.pad(w, 1) for w in axes]
    return nodes, np.sqrt(np.kron(*axes))[:, None]


def _variation(jet, highlights):
    """Area-weighted residual and squared local norm before quadrature."""
    r = fairfit.graph_variation(jet, highlights=highlights)
    return r, _local_square(jet, r)


def _local_square(jet, r):
    # r already contains sqrt(dA). Remove it from the local norm so
    # higher powers still integrate against one factor of area. Use
    # products without conjugation for the complex-step Jacobian.
    area = np.sqrt(1 + np.sum(jet[:, :2]**2, axis=1, keepdims=True))
    return np.sum(r*r, axis=1, keepdims=True) / area


def _quartic(jet, highlights, quadratic_weight=0.):
    """Residual for the area integral of s² + quadratic_weight*s, s = |variation|²."""
    r, square = _variation(jet, highlights)
    return r * np.sqrt(square + quadratic_weight)


def _sextic(jet, highlights):
    """Residual for the area integral of the sixth power of local variation."""
    r, square = _variation(jet, highlights)
    return r * square


def _rim_rule(poles, order):
    """Line quadrature on the four edges of the padded quintic grid.

    Give each edge the projected width of its clamped end basis function.
    Its integral across a span of width h is h/(degree+1). In the same
    [-1,1] coordinates as the area weights this is 2/(degree+1).
    Corners enter the peak check but carry no point mass.
    """
    degree = 5
    nu, nv = (n - degree for n in poles)
    u, v = order*nu, order*nv
    grid = np.arange((u+2)*(v+2)).reshape(u+2, v+2)
    rows = np.r_[grid[1:-1, 0], grid[1:-1, -1], grid[0, 1:-1], grid[-1, 1:-1]]
    tangent = np.repeat([0, 1], [2*u, 2*v])
    q = np.polynomial.legendre.leggauss(order)[1]
    return rows, tangent, np.sqrt(np.tile(q, 2*(nu+nv)) * (2/(degree+1)))


def _rim_weights(jet, weights, rim):
    if rim is not None:
        # Replace sqrt(surface area) by sqrt(arc length) on edge rows.
        # Keep the slope dependence in the complex-step derivative.
        rows, tangent, w = rim
        slope = jet[rows, :2]
        area = np.sqrt(1 + np.sum(slope*slope, axis=1))
        speed = np.sqrt(1 + jet[rows, tangent]**2)
        weights = weights.astype(np.result_type(jet, weights))
        weights[rows, 0] = w * np.sqrt(speed/area)
    return weights


def _weighted_sixth(jet, highlights, weights, rim):
    return _sextic(jet, highlights) * _rim_weights(jet, weights, rim)


def _sixth_sampler(basis, field):
    """Share unweighted samples between trial solves and the area/peak check."""
    previous = None
    fixed = field is None or type(field) is Field

    def sample(c):
        nonlocal previous
        # A line search or certificate can reject the most recent trial.
        # Match the actual QR coordinates, independent of acceptance order.
        key = c.tobytes() if fixed and c.dtype == np.float64 else None
        if previous is not None and previous[0] == key:
            return previous[1]
        jet = basis @ c
        r, square = _variation(jet, field)
        values = jet, r * square, square
        if key is not None and len(key) + sum(x.nbytes for x in values) <= S._BASIS_CACHE_MAX_ENTRY:
            previous = key, values
        return values

    return sample


def _refined_peak_falls(nodes, lengths, field, heights, square, candidate, trial):
    """Sample both nets at the same sites around both sets of local maxima."""
    from scipy.ndimage import maximum_filter

    def stations(t, f, i, j):
        # A parabola through three neighbours predicts a sub-grid
        # maximum. Account for unequal spacing, and on a boundary
        # take the first or last three nodes into the face.
        b = i.clip(1, len(t)-2)
        a, c = b-1, b+1
        left, right = t[b]-t[a], t[c]-t[b]
        up = (f[b, j]-f[a, j])/left
        down = (f[b, j]-f[c, j])/right
        delta = np.divide(up*right - down*left, 2*(up+down),
                          out=np.zeros_like(up), where=up+down > 0)
        vertex = (t[b] + delta).clip(t[a], t[c])
        return np.stack((t[i], vertex, (t[a]+t[b])/2, (t[b]+t[c])/2), axis=1)

    def probes(values):
        grid = values.reshape(tuple(map(len, nodes)))
        i, j = np.nonzero(grid == maximum_filter(grid, size=3))
        return stations(nodes[0], grid, i, j), stations(nodes[1], grid.T, j, i)

    # Re-evaluate the actual spline, including mixed derivatives.
    # On a plateau every site can be a maximum. Limit each batch to
    # the number of jets in the original quadrature grid.
    points = [np.vstack(pair) for pair in zip(probes(square), probes(trial))]
    count, width = points[0].shape
    batch = max(1, square.size // width**2)
    # Combine both nets only if all their jets fit in one batch.
    # A custom lighting law may depend on which rows it sees together.
    nets = (heights - heights[0, 0], candidate - candidate[0, 0])
    paired = 2*count <= batch and (field is None or type(field) is Field)
    if paired:
        nets = (np.stack(nets)[:, None],)

    def rows(n, x):
        # Moving vertices stay out of the shared grid cache.
        return S._coxdeboor(S._flat_knots(n, 5, False), 5, x, 3, through=True)

    peaks = np.array([square.max(), trial.max()])
    nu, nv = heights.shape
    for start in range(0, count, batch):
        x, y = (t[start:start+batch].ravel() for t in points)
        if nu == nv:
            # Identical normalized knots, possibly different physical lengths.
            both = rows(nu, np.concatenate((x, y)))
            axes = ([B[:len(x)] for B in both], [B[len(x):] for B in both])
        else:
            axes = rows(nu, x), rows(nv, y)
        u, v = ([B.reshape(-1, width, n) / length**a for a, B in enumerate(basis)]
                for basis, n, length in zip(axes, heights.shape, lengths))
        for k, net in enumerate(nets):
            jet = _column_jet([B @ net for B in u], v)
            values = _variation(jet, field)[1]
            if paired:
                peaks = np.maximum(peaks, values.reshape(2, -1).max(axis=1))
            else:
                peaks[k] = np.maximum(peaks[k], values.max())
    return peaks[1] < peaks[0]


class _GraphLoss:
    """Area or rim weighted curvature and reflection variation."""

    def __init__(self, field, weights, power=2, rim=None, *, quadratic_weight=0., area_scale=None):
        self.field, self.weights = field, weights
        self.power, self.rim = power, rim
        self.quadratic_weight = quadratic_weight
        self.area_scale = area_scale
        if area_scale is not None:
            # Include the four zero-mass corners to preserve the signs
            # of zero derivatives when the quadrature weights are applied.
            self.edge_rows = np.flatnonzero(weights[:, 0] == 0)

    def _sixth_scale(self, square):
        # Preserve the pure sextic rim, even at zero variation. Only
        # the face has a quadratic term under the square root.
        return np.where(self.weights > 0, np.sqrt(square*square + self.quadratic_weight), square)

    def __call__(self, jet):
        if self.power == 6:
            if self.quadratic_weight:
                r, square = _variation(jet, self.field)
                return r * self._sixth_scale(square) * _rim_weights(jet, self.weights, self.rim)
            if self.area_scale is not None:
                # Only edge quadrature has a changing multiplier. Keep
                # the full graph for the face and both complex slope steps.
                r = fairfit.graph_variation(jet, highlights=self.field)
                rows = self.edge_rows
                edge = r[rows]
                r *= self.area_scale
                r[rows] = edge * _local_square(jet[rows], edge)
                return r * _rim_weights(jet, self.weights, self.rim)
            return _weighted_sixth(jet, self.field, self.weights, self.rim)
        if self.power == 4:
            weights = _rim_weights(jet, self.weights, self.rim)
            return _quartic(jet, self.field, self.quadratic_weight) * weights
        return fairfit.graph_variation(jet, highlights=self.field) * self.weights

    def decreases_on_face_and_rim(self, trial, previous):
        # Area weights vanish on the padded boundary. Corner rows
        # carry zero mass in both integrals.
        interior = self.weights[:, 0] > 0
        return all(np.sum(trial[rows]**2) < np.sum(previous[rows]**2)
                   for rows in (interior, ~interior))

    def _rim_screen(self, previous, trial):
        """Check the rim first while halving a step that raised its energy."""
        if self.rim is None or (self.field is not None and type(self.field) is not Field):
            return None
        errors = np.geterr()
        if errors["under"] != "ignore" or not set(errors.values()) <= {"ignore", "warn"}:
            return None  # Preserve full evaluations for strict diagnostics.
        # Match the full reduction order, including the four zero-mass
        # corners. The quadrature rule itself walks one side at a time.
        rows = np.flatnonzero(self.weights[:, 0] == 0)
        reference = np.sum(previous.reshape(trial.shape)[rows]**2)
        if not reference < np.sum(trial[rows]**2) < np.inf:
            return None
        sites, tangent, w = self.rim
        rule = np.searchsorted(rows, sites), tangent, w
        edge = _GraphLoss(self.field, self.weights[rows], self.power, rule,
                          quadratic_weight=self.quadratic_weight)

        def rises(jet):
            value = np.sum(edge(jet[rows])**2)
            # Shorter BLAS products can round differently. Replay the
            # whole trial when the comparison loses half its digits.
            return np.isfinite(value) and value - reference > np.sqrt(np.finfo(float).eps) * value

        return rises

    def face_and_rim_gradients(self, basis, jet, r):
        """Return the two energies and their half-gradients at a stalled fit."""
        values = r.reshape(len(jet), -1)
        local = np.einsum("ni,nij->nj", values, _partials(self, jet))
        interior = self.weights[:, 0] > 0
        energy = np.array([np.sum(values[rows]**2) for rows in (interior, ~interior)])
        split = np.stack((interior, ~interior))[:, :, None] * local
        gradients = basis.adjoint(split.reshape(2, *basis.grid, -1))
        return energy, gradients.reshape(2, -1)

    def fixed_slope_partials(self, jet, out):
        # At fixed slopes the frame, surface area and arc length are
        # constant. Both slope columns still use the complete loss above.
        fairfit._graph_partials(jet, self.field, out)
        if self.power == 2:
            out *= self.weights[:, :, None]
            return
        weights = _rim_weights(jet, self.weights, self.rim)
        if self.area_scale is None:
            self._power_partials(jet, out, weights)
        else:
            # Preserve sample-contiguous columns for the contractions
            # below. Gathering into sample-major order changes rounding.
            rows = self.edge_rows
            edge = out[rows].transpose(1, 2, 0).copy().transpose(2, 0, 1)
            self._power_partials(jet[rows], edge, weights[rows])
            out *= self.area_scale
            out *= self.weights[:, :, None]
            out[rows] = edge

    def _power_partials(self, jet, out, weights):
        # For s = (r.r)/area use r sqrt(s + k), r sqrt(s² + k) or r s.
        # At r=0 both mixed losses have derivative sqrt(k) times dr.
        # At fixed slopes each component is quadratic in the second
        # derivatives plus linear in the thirds, including the stripe
        # Hessian. Scaling these by t and t² scales r by t². Its
        # derivative at t=1 recovers 2r without revisiting the lights.
        direction = jet[:, 2:] * [.5, .5, .5, 1., 1., 1., 1.]
        r = np.einsum("ijk,ik->ij", out, direction)
        area = np.sqrt(1 + np.sum(jet[:, :2]**2, axis=1, keepdims=True))
        square = np.sum(r*r, axis=1, keepdims=True) / area
        dot = np.einsum("ij,ijk->ik", r, out) / area
        if self.power == 4:
            scale = np.sqrt(square + self.quadratic_weight)
            change = np.divide(dot, scale, out=np.zeros_like(dot), where=scale > 0)
        elif self.quadratic_weight:
            scale = self._sixth_scale(square)
            change = np.divide(2*square*dot, scale, out=np.zeros_like(dot), where=scale > 0)
        else:
            scale, change = square, 2*dot
        # Apply the rank-one correction one residual at a time.
        # A full outer product duplicates all seven columns for
        # every light, even though each row is independent.
        for i in range(out.shape[1]):
            row = out[:, i]
            row *= scale
            row += r[:, i:i+1] * change
            row *= weights


def _mixed_start(basis, c, field, weights, *, rim=None, balance_rim=False):
    """Freeze the projected peak and reuse its samples for the first real trial."""
    jet = basis @ c
    raw, square = _variation(jet, field)
    peak = float(square.max())
    if rim is None:
        loss = _GraphLoss(field, weights, 4, quadratic_weight=peak)
    elif not (peak > 0):
        return None, None
    elif balance_rim:
        loss = _GraphLoss(field, weights, 6, rim, quadratic_weight=peak*peak)
    else:
        loss = _GraphLoss(field, weights, 6, rim, area_scale=peak)

    # As in _sixth_sampler, custom fields may depend on evaluation order.
    if ((field is not None and type(field) is not Field) or c.dtype != np.float64
            or c.nbytes + jet.nbytes + raw.nbytes + square.nbytes > S._BASIS_CACHE_MAX_ENTRY):
        return loss, None
    initial = c.tobytes(), jet, raw, square

    # A new trial, even a rejected one, ends the lifetime of the seed.
    # Subsequent evaluations and every complex step use the ordinary loss.
    def evaluate(trial):
        nonlocal initial
        saved, initial = initial, None
        if saved is not None and trial.dtype == np.float64 and trial.tobytes() == saved[0]:
            _, samples, r, s = saved
            if rim is None:
                scale = np.sqrt(s + loss.quadratic_weight)
            elif loss.area_scale is not None:
                scale = np.where(weights > 0, peak, s)
            else:
                scale = loss._sixth_scale(s) if loss.quadratic_weight else s
            return samples, r * scale * _rim_weights(samples, weights, rim)
        del saved  # Release a mismatched grid before allocating the next one.
        samples = basis @ trial
        return samples, loss(samples)

    return loss, evaluate


def _repair_screen(repaired, *, protect_retry=False, peaks=None):
    """Compare trials against one accepted repair at each comb density.

    Key peaks by requested grid, keeping the adaptive default separate.
    Record a retry's readings separately until it passes both checks.
    """
    from . import classa

    # The cheap turn screen omits bump angles. A face can pass it
    # and still have a self-cancelling bump, or an extra turn between
    # stations found when the grader refines around a small bump.
    baseline = {} if peaks is None else peaks.copy()
    reject_visible = False

    def preserves(polished, grid=None, *, record=None):
        nonlocal reject_visible
        # Once a visible trial has lost to a clean default comb, the
        # next backtrack can lose on a single bump. Fixed grids and
        # already visible baselines still need the actual peak angles.
        if grid is None and reject_visible and classa._visible_panel_bump(polished):
            return False
        after, = classa.face_metrics(polished, grid=grid)
        if after["singular"] or after["extrema"] > after["extremaLimit"]:
            return False
        bump = after["bump"]["deg"]
        if record is not None:
            record[grid] = bump
        # After a successful bump correction, even a sublimit rise
        # on the nested grid can reintroduce a visible lobe between
        # stations. Keep the retry's measured peak there as a ceiling.
        if bump < classa.KINK_DEG and not (protect_retry and grid is not None):
            return True
        if grid not in baseline:
            before, = classa.face_metrics(repaired, grid=grid)
            baseline[grid] = before["bump"]["deg"]
        if grid is None:
            reject_visible = baseline[grid] < classa.KINK_DEG
        return bump <= baseline[grid]

    return preserves


def fit(points, axis, band=.5, *, poles=(12, 12), energy="highlight", rounds=6, highlights=None,
        peak_samples=None, refine=0, peak_triangles=None, triangle_precision=None, refine_loss="quadratic",
        focus_steps=1, focus_interior=False, focus_edge_energy=False, balance_rim=False, compress_lights=False):
    """Fit a quintic height patch, viewing along X, Y or Z (axis 0,1,2).

    Other coordinates must increase uniformly across rows and columns,
    respectively. 'fairfit' uses its exact curvature variation energy in
    the identical solver. 'highlight' adds two screen-axis stripe sets.
    'highlight4' includes the two diagonals too. 'isotropic' averages the
    same loss over all stripe angles in closed form. Normalize the stripe
    term against curvature variation at the least-squares start.
    'angular' adds a stripefield.Field in local screen coordinates with Z
    along the projection axis. Only this mode accepts a custom field.
    With compress_lights=True, evaluate a built-in Field of more than
    four lights in four directions preserving the joint squared norm.
    This can change rounding and decisions at ties. The input field
    retains all directions for inspection. Use the full field for custom
    subclasses or a poorly conditioned soft solve. When requested,
    fit["lightsCompressed"] records whether compression was used.
    The soft distance band sets a nominal RMS via
    the same Gaussian extreme-value scale as the panel fitter. An RMS
    penalty plus squared excess beyond the band still allows isolated
    misses. The reported maximum is the actual 3D grid miss.

    Optionally provide extra (u, v, x, y, z) peak_samples on the same
    uniform projection. After the soft fit, project the net into the
    distance band on the grid and these probes using the final local
    fairing metric. This can consume additional RMS. Check the resulting
    ripple and between-sample error independently. With peak_samples,
    refine sets the maximum number of further Gauss-Newton steps. These
    must reduce the selected loss within the projected training RMS
    and point limits. The point limits alone leave gaps between probes.
    With refine_loss='repair', leave a regular projected net unchanged.
    Otherwise spend one step reducing curvature variation alone to remove
    extra comb turns. If a visible bump remains, spend one available
    step retrying from the projection with a penalty on excess turns.
    Weight each excess turn by the surface width perpendicular to
    its walk, relative to the mean surface area per projected length.
    Integrate directional smoothing over the surface, in proportion
    to the share of sections with excess reversals summed over the
    forward and reverse walks. The retry must pass the default bump
    and turn checks and introduce no new or larger visible bump on
    the finest nested comb. If it succeeds and another step remains,
    try adding reversals revealed by bracketing a confirmation.
    Count these extra walks toward smoothing only where both directions
    reveal excess turns by bracketing alone. If this increases the
    smoothing share, weight the bending per projected cell by the
    surface width perpendicular to its walk. Use six Gauss points per
    span and require descent on the original rule too.
    Retain the first retry if the second increases the peak angle on
    the finest nested comb.
    Use remaining steps on the original combined loss,
    keeping the sampled comb regular and the three-point Gauss integral
    of curvature variation below its starting value. Shorten polishing
    steps that fail the default turn check or grow a bump to or beyond
    KINK_DEG. Keep the last polish that also passes on the finest
    nested grid, retaining the retry's peak angle or better there
    after a successful retry. If none pass, keep the unpolished
    repair. Repair can leave a visible bump. Stripe energy can
    increase relative to the irregular fit.
    repairStatus is 'skipped', 'accepted' or 'fallback'. A failed repair
    returns the original projected net, which may still have extra turns.
    With 'angular' or 'fairfit', refine_loss='quartic' targets local
    concentrations by integrating the fourth power of the combined
    variation norm during refinement. 'mixed' adds the squared norm
    to penalize variation away from the peaks. Scale its contribution
    to match the quartic term at the strongest interior Gauss sample
    of the projected net and freeze that scale across refinement steps.
    With balance_rim=True in mixed mode, compare that initial maximum
    with the edges and corners. If the perimeter peaks higher, include
    the same mixed energy along each edge, weighted by arc length and
    the projected width of the clamped end basis. Require the area and
    edge integrals to decrease separately at each accepted step.
    rimStatus is 'interior' for the ordinary mixed solve, 'accepted'
    for a successful edge solve or 'fallback' for the projected net
    if no edge step passed. The round budget does not change.
    Neither peak nor RMS at any individual light is guaranteed to fall.
    'mixed_rim' integrates the squared norm over the face and the sixth
    power along its four edges, using the widths of the clamped end
    bases. Match their densities at the projected peak over the face,
    rim and corners. Keep this scale fixed throughout refinement.
    Set balance_rim=True here to add the sixth power on the face and
    require separate decreases of the combined face integral and the
    perimeter integral. rimStatus is 'accepted' or 'fallback' as above.
    In either balanced mixed mode, if halving fails and one integral
    initially rises, retry within the round by shifting the proposal
    toward that integral. Both original descent checks still apply.
    'sextic' spends the first refine // 2 rounds on quartic refinement
    and the rest on the sixth power. Keep the quartic result unless the
    sampled maximum of the same local norm also falls, including the
    boundary. 'rim' adds a perimeter integral to the sixth power when the quartic
    maximum lies on an edge. The surface integral alone must still
    decrease relative to the quartic result. In rim mode, rimStatus is
    'interior' for ordinary sextic refinement, 'accepted' for an accepted
    edge trial or 'fallback' when an edge trial keeps the quartic net.
    Set balance_rim=True in 'rim' or 'focus' to also target distributed
    variation on perimeter steps before interior weighting. Model the
    sixth power after linearizing local variation and add the quadratic
    area loss scaled to match it at the current RMS variation. This
    changes proposals only. The original acceptance tests still apply.
    'focus' reserves the last focus_steps rounds (default one) for
    successive reweighting after at least two rounds of 'rim'. By
    default only continue while an accepted net peaks on the perimeter.
    Each step scales the edge residuals by local variation divided by
    peak variation. Set focus_edge_energy=True to use the ratio of
    their sixth powers, concentrating the step on the strongest peaks.
    A narrow peak can move between steps or cause an earlier rejection.
    Set focus_interior=True to use remaining rounds when the retained
    net peaks strictly inside. Add an area penalty proportional to
    the product of the successive squared local-to-peak norm ratios.
    Backtrack until the original area integral and closed-grid peak
    both fall. If the maximum moves to an edge, keep the accumulated
    area penalty and use the edge rule there. Omit the edge term while
    the maximum is inside. Both locations share the same step budget.
    Preserve corner derivatives through order three in both stages.
    On repeated sixth-power edge steps, first try shortening a
    peak-reducing step that overshoots the area minimum. Require the
    shorter step to lower the quadratic area integral as well. Once
    interior weighting starts, use the regular backtracking search instead.
    If a smaller edge peak still fails the original area test, retry with
    half the edge penalty, including after an interior step. A retry
    consumes a round and keeps the accumulated area weights.
    If two edge trials fail opposite peak and integral checks, try
    one interpolation within the current round. Recheck the actual
    losses and bounds, including a staggered peak scan.
    Focused steps must also reduce the sampled peak after adding
    probes near the local maxima of both nets. Parabolic estimates
    only locate probes. The spline determines the values. This is
    still a sampled test and can miss a maximum between probes.
    focusStatus reports 'skipped' if
    no step was tried, 'accepted' if any succeeded or 'fallback' if
    none succeeded. focusAttempts and focusAccepted give the counts.
    These options use OpenCascade to screen faces for curvature wiggles.
    From the quartic stage on, the finest fitting grid also checks
    reversals using both ends of the threshold-crossing interval.
    RMS variation and individual light peaks can increase.
    Checked on a rippled height scan and six reopened Carrera windows.

    To bound error over whole source triangles, pass triples of
    zero-based indices into peak_samples as peak_triangles, and a positive
    triangle_precision below band in model units. UV and XYZ are affine
    across each triangle. The caller is responsible for domain coverage.
    Recheck the full triangle bound on each refinement. If the peak moves,
    constrain the new location and retry from the last certified net.
    Before shortening a retry, project the old endpoint through the
    added constraints. A repeated constraint leaves the certified net
    in place if the triangle bound still fails.
    """
    from scipy.optimize import brentq
    X = np.asarray(points, float)
    if X.ndim != 3 or X.shape[2] != 3 or not np.isfinite(X).all():
        raise ValueError("expected a finite (mu, mv, 3) grid")
    if axis not in (0, 1, 2) or not np.isfinite(band) or band <= 0:
        raise ValueError("expected an axis and positive finite band")
    if (not isinstance(refine, (int, np.integer)) or refine < 0
            or (refine and peak_samples is None)):
        raise ValueError("refine must be a nonnegative count and requires peak_samples when positive")
    if refine_loss not in ("quadratic", "repair", "mixed", "mixed_rim", "quartic", "sextic", "rim", "focus"):
        raise ValueError("expected quadratic, repair, mixed, mixed_rim, quartic, sextic, rim or focus refine_loss")
    if refine_loss == "repair" and not refine:
        raise ValueError("repair refine_loss requires positive refine")
    if refine_loss not in ("quadratic", "repair") and (not refine or energy not in ("angular", "fairfit")):
        raise ValueError(f"{refine_loss} refine_loss requires positive refine and angular or fairfit energy")
    if refine_loss in ("sextic", "rim") and refine < 2:
        raise ValueError(f"{refine_loss} refine_loss requires at least two refinement rounds")
    if refine_loss == "focus" and refine < 3:
        raise ValueError("focus refine_loss requires at least three refinement rounds")
    if (not isinstance(focus_steps, (int, np.integer)) or isinstance(focus_steps, bool)
            or focus_steps < 1 or (focus_steps != 1 and refine_loss != "focus")):
        raise ValueError("focus_steps must be a positive integer and requires focus when changed")
    if refine_loss == "focus" and int(focus_steps) > int(refine) - 2:
        raise ValueError("focus_steps must leave at least two refinement rounds for rim")
    if not isinstance(focus_interior, (bool, np.bool_)) or (focus_interior and refine_loss != "focus"):
        raise ValueError("focus_interior must be boolean and requires focus when enabled")
    if not isinstance(focus_edge_energy, (bool, np.bool_)) or (focus_edge_energy and refine_loss != "focus"):
        raise ValueError("focus_edge_energy must be boolean and requires focus when enabled")
    if not isinstance(balance_rim, (bool, np.bool_)) or (balance_rim and refine_loss not in (
            "mixed", "mixed_rim", "rim", "focus")):
        raise ValueError("balance_rim must be boolean and requires mixed, mixed_rim, rim or focus when enabled")
    if peak_triangles is not None or triangle_precision is not None:
        from . import panelerror
        if peak_triangles is None or peak_samples is None:
            raise ValueError("expected peak_triangles indexing peak_samples")
        panelerror._check_precision(triangle_precision, band)
    if not isinstance(compress_lights, (bool, np.bool_)) or (compress_lights and energy != "angular"):
        raise ValueError("compress_lights must be boolean and needs angular energy when enabled")
    if energy == "angular":
        if highlights is None:
            highlights = Field()
        elif not isinstance(highlights, Field):
            raise ValueError("expected a stripefield.Field")
    elif highlights is not None:
        raise ValueError("a stripefield.Field requires angular energy")
    if energy not in ("fairfit", "highlight", "highlight4", "isotropic", "angular"):
        raise ValueError("unknown energy")
    if not isinstance(rounds, (int, np.integer)) or rounds < 1:
        raise ValueError("expected a positive round count")
    if len(poles) != 2 or any(not isinstance(n, (int, np.integer)) or not 6 <= n <= m
                              for n, m in zip(poles, X.shape)):
        raise ValueError("need six to sample-count poles on each axis")
    # Products and squared axis sizes can exceed a narrow NumPy integer.
    poles = tuple(map(int, poles))
    if (poles[0]*poles[1])**2 * X.itemsize > S._BASIS_CACHE_MAX_ENTRY:
        raise ValueError("highlight fitting requires a modest dense net")
    x, y = [i for i in range(3) if i != axis]
    lengths = (X[-1, 0, x] - X[0, 0, x], X[0, -1, y] - X[0, 0, y])
    axes = [np.linspace(0, 1, m) for m in X.shape[:2]]
    screen = np.stack(np.meshgrid(*[X[0, 0, i] + L*t for i, L, t in zip((x, y), lengths, axes)],
                                  indexing="ij"), axis=-1)
    if min(lengths) <= 0 or not np.allclose(X[:, :, [x, y]], screen, rtol=0, atol=np.finfo(np.float32).eps*max(lengths)):
        raise ValueError("expected an increasing uniform rectangular projection")
    diagonal = np.hypot(*lengths)
    # Three-point Gauss integrates the squared second-degree
    # third derivative of each quintic along the differentiated axis.
    nodes, quadrature = _quadrature(poles, 3)
    # QR of a tensor product factors into two small, independent QRs.
    # Forming the full tall design matrix and factoring it dominates
    # large scans. Apply Q and its adjoint by axis as well, so increasing
    # the scan density never builds a (samples x poles) matrix.
    Qs, Ts = zip(*(np.linalg.qr(S.basis(n, 5, False, t), mode="reduced")
                   for n, t in zip(poles, axes)))
    Qu, Qv = Qs
    z = X[:, :, axis]
    if any(np.linalg.matrix_rank(t) < len(t) for t in Ts):
        raise ValueError("singular sample basis")
    # In these coordinates the distance cost is identity plus the fixed
    # least-squares residual. Find its multiplier for each local model.
    def adjoint(values):
        return (Qu.T @ values.reshape(z.shape) @ Qv).ravel()

    origin = adjoint(z)

    def excess(h):
        error = (Qu @ h.reshape(poles) @ Qv.T - z).ravel()
        return error - np.clip(error, -band, band)

    # Measure the penalty increase over the least-squares solution, so
    # unavoidable scatter does not consume the smoothing allowance.
    power = S._peak_allowance(z.size, band) + np.sum(excess(origin)**2)
    inv = [np.linalg.inv(t) for t in Ts]
    # Keep the dense solve for small grids. For a larger derivative
    # basis, use the same separable equations as high-order refinement.
    entries = len(quadrature) * len(fairfit._DERIVS) * poles[0] * poles[1]
    if entries * X.itemsize > S._BASIS_CACHE_MAX_ENTRY:
        # The screen-space losses reduce within each sample. Preserve
        # their row layout since a different reduction can round differently.
        basis = _TensorBasis(poles, lengths, nodes, inv, columns=energy in ("fairfit", "angular"))
    else:
        basis = _matrix(poles, lengths, nodes, inv)
    c = origin.copy()
    full_field = highlights
    if compress_lights and type(highlights) is Field:
        highlights = highlights._compressed()
    jet = basis @ c
    if energy in ("fairfit", "angular"):
        residual = _GraphLoss(highlights, quadrature)
    else:
        residual = _ScreenLoss(jet, energy, diagonal, quadrature)

    multiplier = None
    r = residual(jet).ravel()
    remaining = int(rounds)
    while remaining:
        remaining -= 1
        # The source penalty is ||c - origin||² + ||excess(c)||².
        # Its Hessian is bounded by 4I because Q has orthonormal columns.
        # Complete the square in this tangent upper bound. Its ball is
        # safe even if samples cross the band during the update.
        extra = excess(c)
        slack = power - np.sum((c - origin)**2) - extra @ extra
        offset = (c - origin + adjoint(extra)) / 2
        radius = np.sqrt(max(0., slack/2 + offset @ offset))
        H, g = _normal_equations(basis, residual, jet, offset, r)
        w, V = np.linalg.eigh(H)
        w = np.maximum(w, 0.)
        rhs = V.T @ g
        del H, g  # Release the soft system before assembling the next one.
        if radius == 0 or not np.any(rhs):
            break

        def secular(a):
            return np.linalg.norm(rhs / (w + a)) - radius

        lo = np.finfo(float).eps * w[-1]
        hi = 2 * np.linalg.norm(rhs) / radius
        multiplier = lo if secular(lo) <= 0 else brentq(secular, lo, hi, xtol=np.finfo(float).tiny)
        # A weak distance penalty can leave near-null bending modes.
        # If the damped system can lose half the working digits, replay
        # from the original net in the full basis. Only one restart.
        if (highlights is not full_field
                and w[0] + multiplier <= np.sqrt(np.finfo(float).eps) * (w[-1] + multiplier)):
            highlights = full_field
            residual = _GraphLoss(highlights, quadrature)
            c = origin.copy()
            jet = basis @ c
            r = residual(jet).ravel()
            multiplier = None
            remaining = int(rounds)
            continue
        step = V @ (rhs / (w + multiplier)) - offset
        while np.linalg.norm(step) > np.sqrt(np.finfo(float).eps * power):
            candidate = c + step
            # Reuse the accepted derivatives and residual in the next round.
            trial = basis @ candidate
            values = residual(trial)
            if np.sum(values**2) < r @ r:
                c, jet, r = candidate, trial, values.ravel()
                break
            step *= .5
        else:
            break
    net = np.empty((*poles, 3))
    net[:, :, axis] = inv[0] @ c.reshape(poles) @ inv[1].T
    net[:, :, x] = X[0, 0, x] + lengths[0] * S._greville(poles[0], 5)[:, None]
    net[:, :, y] = X[0, 0, y] + lengths[1] * S._greville(poles[1], 5)[None, :]
    surface = S.Surface(net, 5, 5)
    if peak_samples is not None:
        samples = np.asarray(peak_samples, float)
        if (samples.ndim != 2 or samples.shape[1] != 5 or not len(samples)
                or not np.isfinite(samples).all() or np.any((samples[:, :2] < 0) | (samples[:, :2] > 1))):
            raise ValueError("expected finite peak_samples rows (u, v, x, y, z) with u, v in [0, 1]")
        probes = samples[:, [0, 1, x+2, y+2, axis+2]]
        U, W = S._height_rows(X[:, :, [x, y, axis]], surface.uknots, surface.vknots, probes)
        # Eigenvectors of the final damped Gauss-Newton system in pole
        # coordinates. For a stationary fit use the sample metric alone.
        transform = np.kron(*inv)
        modes = transform @ V
        keep = np.ones_like(w) if multiplier is None else multiplier / (w + multiplier)
        Bu, Bv = (q @ t for q, t in zip(Qs, Ts))

        values = probes[:, 4]
        limit = band
        certify = check = None
        if peak_triangles is not None:
            from .classa import _BSplineFace
            faces = panelerror._indices(peak_triangles, len(samples))
            used, inverse = np.unique(faces.ravel(), return_inverse=True)
            mesh = samples[used, 2:], inverse.reshape(faces.shape), samples[used, :2]
            witnesses = []
            installed = set()
            limit -= triangle_precision

            # The scan is an open polynomial graph. Only the height poles
            # change. Reuse the spline bases and recenter each trial exactly
            # as for a fresh face, including all three error components.
            ev = _BSplineFace.from_surface(surface)
            boxes = panelerror._fixed_boxes(ev._Bu, ev._Bv, mesh[2], mesh[1])
            # The probe rows use the same quintic axes as the triangle
            # evaluator. Gather once if other probes interrupt the mesh.
            nvertices = len(used)
            prefix = used[-1] == nvertices - 1  # sorted unique indices
            gathered = None
            if not prefix and nvertices * sum(poles) * U.itemsize <= S._BASIS_CACHE_MAX_ENTRY:
                gathered = U[used], W[used]

            def certify(heights):
                nonlocal check, U, W, values
                ev.origin[axis] = heights[0, 0]
                ev.A[:, :, axis] = heights - ev.origin[axis]
                # Take fresh views when witnesses grow U and W. Do not
                # keep the old probe matrices alive across projections.
                basis = (U[:nvertices], W[:nvertices]) if prefix else gathered
                peak = panelerror._triangle_peak(ev, *mesh, triangle_precision/2, basis, boxes)
                # Leave half the interval for a separate STEP readback check.
                if peak["upper"] <= band - triangle_precision/2:
                    check = peak
                    return True
                # The lower bound at this witness exceeds the projection
                # limit. Feed it back to the next constrained solve.
                u, v = peak["uv"]
                # Different sheets can have different heights at one UV.
                # Reinstalling the exact same slab cannot tighten a retry.
                # As on a whole grid, keep the last certified net instead.
                contact = (u, v, peak["point"][axis])
                if check is not None and contact in installed:
                    raise ValueError("cannot resolve a repeated triangle constraint")
                installed.add(contact)
                witnesses.append(peak["uv"])
                U = np.vstack((U, S.basis(poles[0], 5, False, [u])))
                W = np.vstack((W, S.basis(poles[1], 5, False, [v])))
                values = np.append(values, peak["point"][axis])
                return False

        warm = None
        first_batch = [] if certify is not None else None

        def project(trial, directions, weights):
            return S._limit_heights(z, Bu, Bv, values, U, W, trial, directions, weights, limit,
                                    warm=warm, first_batch=first_batch)

        for _ in range(modes.shape[0] + 1):
            # Project from the soft net each time. A new constraint can
            # release earlier ones, especially along nearly flat edges.
            heights = project(net[:, :, axis], modes, keep)
            if heights is None:
                raise ValueError("cannot satisfy peak_samples on this control net")
            if certify is None or certify(heights):
                break
        else:
            raise ValueError("could not resolve the peak over the supplied triangles")
        first_batch = None  # Refinement changes both the free net and its metric.
        if refine:
            del V, modes  # Refinement builds a new eigensystem at the projected net.
            # Predict active points during the multiplier search only,
            # after fixing the initial RMS ceiling.
            warm = S._HeightActiveSet()
            if refine_loss != "quadratic":
                from .classa import _BSplineFace
                from .paneltrim import _MIDPOINT_GRID, _regular_trim

                comb = _BSplineFace.from_surface(surface, cache_grid=True)

                def trial_face(candidate):
                    trial = net.copy()
                    trial[:, :, axis] = candidate
                    return S.Surface(trial, 5, 5).face()

                def regular(candidate, inspect=None):
                    # Spreading a local peak out can add a curvature turn
                    # elsewhere. Check before committing a triangle bound.
                    face = trial_face(candidate)
                    # A recurring bump can rule out the polish before
                    # walking all four fixed grids again.
                    if inspect is not None and not inspect(face):
                        return False
                    comb.origin[axis] = candidate[0, 0]
                    comb.A[:, :, axis] = candidate - comb.origin[axis]
                    return _regular_trim(face, nested_comb=True, evaluator=comb,
                                         bracket_turns=refine_loss != "repair")

            if refine_loss == "quadratic":
                heights = _refine(heights, project, basis, residual, origin, Ts, transform,
                                  refine, multiplier, certify)
            elif refine_loss == "mixed_rim":
                nodes, weights = _quadrature(poles, 9, boundary=True)
                basis = _TensorBasis(poles, lengths, nodes, inv)
                # For s = |variation|² and M = max s, integrate M² s
                # over the face and s³ over the clamped edge strips.
                start = (Ts[0] @ heights @ Ts[1].T).ravel()
                projected, rim = heights, _rim_rule(poles, 9)
                loss, evaluate = _mixed_start(basis, start, highlights, weights, rim=rim,
                                              balance_rim=balance_rim)
                if loss is not None:
                    heights = _refine(heights, project, basis, loss, origin, Ts, transform,
                                      refine, None, certify, screen=regular, evaluate=evaluate,
                                      accept_loss=loss.decreases_on_face_and_rim if balance_rim else None)
                accepted = heights is not projected
            elif refine_loss == "repair":
                from . import classa

                repair_status = "skipped"
                if not regular(heights):
                    # A relative stripe loss can favour extra curvature
                    # turns. First find a regular point inside the same
                    # RMS ball and slabs, resetting the loss multiplier.
                    curvature = _GraphLoss(None, quadrature)
                    start = heights
                    heights = _refine(start, project, basis, curvature, origin, Ts, transform,
                                      1, None, certify, screen=regular)
                    repair_status = "fallback" if heights is start else "accepted"
                    if heights is not start and refine > 1:
                        def variation(h):
                            c = (Ts[0] @ h @ Ts[1].T).ravel()
                            return np.sum(curvature(basis @ c)**2)

                        ceiling = variation(start)
                        repaired = trial_face(heights)
                        remaining = refine - 1
                        metrics, = classa.face_metrics(repaired)
                        inspect = _repair_screen(repaired, peaks={None: metrics["bump"]["deg"]})
                        if metrics["bump"]["deg"] >= classa.KINK_DEG:
                            # Retry from the same RMS ball. The turn gradients
                            # use a local graph with height in coordinate 2.
                            graph = net[:, :, [x, y, axis]]
                            graph[:, :, 2] = start
                            walks = (np.linspace(0, 1, _MIDPOINT_GRID),)*2
                            projection = S.Surface(graph, 5, 5)
                            # Both retries start on this same projection.
                            ordinary = {} if remaining > 1 else None
                            retry_basis, retry_loss, retry_screen = basis, curvature, regular
                            # Preserve the ordinary retry as a fallback. A
                            # bracket can reveal an extra reversal but its
                            # correction may worsen the fine-grid bump.
                            for augment in (False, True):
                                if not remaining:
                                    break
                                coverage = np.zeros(2)
                                penalty = _bracket_penalty(projection, lengths, walks, transform,
                                                           excess=True, coverage=coverage, augment=augment,
                                                           ordinary=ordinary)
                                if penalty is None:
                                    break
                                new_sections = False
                                if not augment:
                                    ordinary_coverage = coverage
                                elif np.any(coverage > ordinary_coverage):
                                    # Both walks found a missed reversal. Resolve
                                    # bending across sections too. The pure third
                                    # derivative is quadratic along the walk but
                                    # still quintic across it, so its square needs
                                    # six Gauss points before area weighting.
                                    new_sections = True
                                    sites, weights = _quadrature(poles, 6)
                                    retry_basis = _TensorBasis(poles, lengths, sites, inv)
                                    retry_loss = _GraphLoss(None, weights)
                                    # Keep the original three-point descent test
                                    # as well as the finer solve's own test.
                                    initial = curvature(basis @ (Ts[0] @ start @ Ts[1].T).ravel()).ravel()
                                    initial_energy = initial @ initial

                                    def retry_screen(h):
                                        return variation(h) < initial_energy and regular(h)

                                remaining -= 1
                                bound = check
                                retry = _refine(start, project, retry_basis, retry_loss, origin, Ts, transform,
                                                1, None, certify, screen=retry_screen,
                                                turn_penalty=(penalty, coverage, new_sections))
                                if retry is start:
                                    break
                                face = trial_face(retry)
                                after, = classa.face_metrics(face)
                                peaks = {None: after["bump"]["deg"]}
                                if (after["wiggle"] or after["singular"]
                                        or not inspect(face, _MIDPOINT_GRID, record=peaks)):
                                    # certify() already installed the retry's bound.
                                    check = bound
                                    break
                                heights = retry
                                inspect = _repair_screen(face, protect_retry=True, peaks=peaks)
                            del ordinary
                        polished = []

                        def preserve(h):
                            return variation(h) < ceiling and regular(h, inspect)

                        def certify_polish(h):
                            if certify is not None and not certify(h):
                                return False
                            polished.append((h, check))
                            return True

                        bound = check
                        if remaining:
                            _refine(heights, project, basis, residual, origin, Ts, transform,
                                    remaining, None, certify_polish, screen=preserve)
                        # Accepted steps decrease the combined loss. Check
                        # the best first, outside line search and retries.
                        check = bound
                        for candidate, certificate in reversed(polished):
                            if inspect(trial_face(candidate), _MIDPOINT_GRID):
                                heights, check = candidate, certificate
                                break
            else:
                # Start with the fourth power. A direct jump to the sixth
                # can concentrate the correction at a few extreme samples.
                nodes, weights = _quadrature(poles, 6)
                basis = _TensorBasis(poles, lengths, nodes, inv)
                rim = evaluate = None
                if refine_loss == "mixed":
                    # Keep both terms in the same units. Match their local
                    # energies before quadrature and without the area factor.
                    start = (Ts[0] @ heights @ Ts[1].T).ravel()
                    loss, evaluate = _mixed_start(basis, start, highlights, weights)
                    if balance_rim:
                        # Keep the original grid and linearization for interior
                        # peaks, including the rounding of the unpadded solve.
                        closed, area = _quadrature(poles, 6, boundary=True)
                        padded = _TensorBasis(poles, lengths, closed, inv)
                        edge = (padded @ start)[area[:, 0] == 0]
                        if _variation(edge, highlights)[1].max() > loss.quadratic_weight:
                            basis, weights = padded, area
                            rim = _rim_rule(poles, 6)
                            evaluate = None  # The initial samples used the unpadded grid.
                            loss = _GraphLoss(highlights, weights, 4, rim,
                                              quadratic_weight=loss.quadratic_weight)
                else:
                    loss = _GraphLoss(highlights, weights, 4)

                # Reset the multiplier when changing physical units.
                staged = int(refine) - int(focus_steps) if refine_loss == "focus" else refine
                first = staged if refine_loss in ("quartic", "mixed") else staged // 2
                projected = heights
                heights = _refine(heights, project, basis, loss, origin, Ts, transform,
                                  first, None, certify, screen=regular, evaluate=evaluate,
                                  accept_loss=loss.decreases_on_face_and_rim if rim is not None else None)
                if refine_loss == "mixed" and balance_rim:
                    accepted = heights is not projected
                if refine_loss in ("sextic", "rim", "focus"):
                    nodes, weights = _quadrature(poles, 9, boundary=True)
                    basis = _TensorBasis(poles, lengths, nodes, inv)
                    sample = _sixth_sampler(basis, highlights)

                    def measures(h):
                        _, powered, square = sample((Ts[0] @ h @ Ts[1].T).ravel())
                        return square, np.sum((powered * weights)**2)

                    def at_edge(square):
                        return square[weights == 0].max() == square.max()

                    peak_trial = None

                    def shorter_edge(h, integral, candidate, energy6):
                        # Repeated sixth powers can concentrate the step
                        # past the area minimum. Fit A(t)-A(0) = b*t+a*t²
                        # through the midpoint and the rejected endpoint.
                        rise = energy6 - integral
                        mid = measures((h + candidate) / 2)[1]
                        slope = 4 * (mid - integral) - rise
                        if slope >= 0:
                            return None
                        # Positive rise and negative slope put the vertex
                        # strictly between the current net and the midpoint.
                        fraction = -slope / (2 * (rise - slope))
                        mixed = h + fraction * (candidate - h)

                        # A smaller sixth moment can spread variation over
                        # the rest of the face. Preserve the quadratic fit
                        # objective too, on the same area quadrature.
                        quadratic = _GraphLoss(highlights, weights)

                        def energy(net):
                            c = (Ts[0] @ net @ Ts[1].T).ravel()
                            return np.sum(quadratic(basis @ c)**2)

                        return mixed if energy(mixed) < energy(h) else None

                    def valid_edge(h, square, mixed, trial, evaluate):
                        # Both endpoints share the frozen corner poles. The
                        # RMS budget, rim weights and triangle witnesses can
                        # change between solves, so check all current limits.
                        grid_error = Bu @ mixed @ Bv.T - z
                        probe_error = np.einsum("ij,ij->i", U @ mixed, W) - values
                        if not (np.all(abs(grid_error) <= limit) and np.all(abs(probe_error) <= limit)):
                            return False

                        def costs(net):
                            c = (Ts[0] @ net @ Ts[1].T).ravel()
                            return np.linalg.norm(c - origin), np.sum(evaluate(c)[1]**2)

                        new_rms, new_loss = costs(mixed)
                        rms, loss = costs(h)
                        if not (new_rms <= rms and new_loss < loss):
                            return False
                        # A peak can move between Gauss sites. Also test
                        # their midpoints, including all four edges.
                        axes = [np.r_[0., (t[1:] + t[:-1])/2, 1.] for t in nodes]
                        staggered = _TensorBasis(poles, lengths, axes, None)

                        def peak(net):
                            jet = staggered @ (net - net[0, 0]).ravel()
                            return _variation(jet, highlights)[1].max()

                        if not peak(mixed) < peak(h) or not regular(mixed):
                            return False
                        if not _refined_peak_falls(nodes, lengths, highlights, h, square, mixed, trial):
                            return False
                        if certify is not None:
                            try:
                                if not certify(mixed):
                                    return False
                            except ValueError:
                                # As in _refine, only the previous net has
                                # a bound when subdivision runs out of room.
                                return False
                        return True

                    def attempt(h, square, integral, rule, count, *, hold_corners=False, density=None):
                        nonlocal check, peak_trial
                        local = weights if density is None else weights * np.sqrt(1 + density)

                        def evaluate(c):
                            # Only real trials share samples. Complex slope
                            # steps still differentiate the complete loss.
                            jet, powered, _ = sample(c)
                            return jet, powered * _rim_weights(jet, local, rule)

                        # With active interior weights the area test runs
                        # inside the line search. Remember why it rejected
                        # a step even if _refine returns the original net.
                        area_blocked = cleared = False

                        def improves(trial, energy6):
                            nonlocal area_blocked, cleared
                            lower = trial.max() < square.max()
                            if lower and energy6 < integral:
                                cleared = True
                                return True
                            if lower and energy6 >= integral:
                                area_blocked = True
                            return False

                        def focus_screen(candidate):
                            trial, energy6 = measures(candidate)
                            if density is not None:
                                if not improves(trial, energy6):
                                    return False
                            elif trial.max() >= square.max() or energy6 >= integral:
                                # A pure edge trial that fails an original
                                # check can still supply a retry or a blend.
                                return regular(candidate)
                            return (regular(candidate)
                                    and _refined_peak_falls(nodes, lengths, highlights, h, square, candidate, trial))

                        previous = check
                        sixth = _GraphLoss(highlights, local, 6, rule)
                        screen = focus_screen if hold_corners else regular
                        candidate = _refine(h, project, basis, sixth, origin, Ts, transform,
                                            count, None, certify, screen=screen, hold_corners=hold_corners,
                                            evaluate=evaluate,
                                            balance_rim=balance_rim and rule is not None and density is None)
                        if candidate is not h:
                            trial, energy6 = measures(candidate)
                            if improves(trial, energy6):
                                return candidate, trial, energy6, False
                            if hold_corners and rule is not None and density is None:
                                # An accepted retry can only lower the area
                                # ceiling, so the saved endpoint stays above it.
                                mixed = None
                                if area_blocked and energy6 > integral:
                                    peak_trial = candidate, energy6
                                    if focus_edge_energy and successes:
                                        mixed = shorter_edge(h, integral, candidate, energy6)
                                elif energy6 < integral and peak_trial is not None:
                                    # Opposing trials. Interpolate to the
                                    # current area ceiling on the secant.
                                    other, high = peak_trial
                                    fraction = (integral - energy6) / (high - energy6)
                                    mixed = candidate + fraction * (other - candidate)
                                if mixed is not None:
                                    trial, energy6 = measures(mixed)
                                    if trial.max() < square.max() and energy6 < integral:
                                        cleared = True
                                        if valid_edge(h, square, mixed, trial, evaluate):
                                            return mixed, trial, energy6, False
                        # A smaller integral can still hide a sharper local
                        # peak. Restore the matching triangle bound on fallback.
                        check = previous
                        # Once both measures fell, a comb or distance
                        # rejection must not trigger a penalty retry.
                        return h, square, integral, area_blocked and not cleared

                    square, integral = measures(heights)
                    rim = None
                    if refine_loss in ("rim", "focus") and at_edge(square):
                        rim = _rim_rule(poles, 9)
                    start = heights
                    heights, square, integral, _ = attempt(start, square, integral, rim, staged - first)
                    accepted = heights is not start
                    if refine_loss == "focus":
                        attempts = successes = 0
                        edge = rim if accepted else None
                        density = None
                        retry = False
                        while attempts < focus_steps and square.max() > 0:
                            rule = None
                            if at_edge(square):
                                if edge is None:
                                    # Only a successful interior correction can
                                    # introduce an edge step without a rim fit.
                                    if density is None:
                                        break
                                    edge = _rim_rule(poles, 9)
                                rows, tangent, w = edge
                                # Freeze the local norm or energy ratio from the
                                # accepted net. The rim rule already accounts for
                                # arc length. A retry only halves the penalty.
                                if retry:
                                    scale = np.sqrt(.5)
                                else:
                                    ratio = square[rows, 0] / square.max()
                                    scale = ratio**3 if focus_edge_energy else np.sqrt(ratio)
                                edge = rows, tangent, w * scale
                                rule = edge
                            elif focus_interior:
                                # Keep pressure on persistent interior peaks
                                # even if a later step targets the perimeter.
                                ratio = square / square.max()
                                density = ratio if density is None else density * ratio
                            else:
                                break
                            start = heights
                            attempts += 1
                            heights, square, integral, retry = attempt(
                                start, square, integral, rule, 1, hold_corners=True, density=density)
                            if heights is not start:
                                successes += 1
                            elif rule is None or not retry:
                                break
        net[:, :, axis] = heights
        surface = S.Surface(net, 5, 5)
    distance = np.linalg.norm(surface(*axes) - X, axis=2)
    surface.fit = dict(energy=energy, band=band, rmsDeviation=float(np.mean(distance**2)**.5),
                       maxDeviation=float(distance.max()), outsideBand=int((distance > band).sum()))
    if peak_samples is not None:
        delta = np.einsum("ij,ij->i", U[:len(probes)] @ heights, W[:len(probes)]) - probes[:, 4]
        surface.fit.update(peakSamples=len(probes), maxProbeDeviation=float(np.max(abs(delta))))
        if peak_triangles is not None:
            surface.fit.update(trianglePeak=check, triangleWitnessUV=witnesses)
    if highlights is not None:
        surface.fit["highlightStrength"] = highlights.strength
    if compress_lights:
        surface.fit["lightsCompressed"] = highlights is not full_field
    if refine_loss != "quadratic":
        surface.fit["refineLoss"] = refine_loss
    if refine_loss == "repair":
        surface.fit["repairStatus"] = repair_status
    if refine_loss == "focus":
        status = "accepted" if successes else "fallback" if attempts else "skipped"
        surface.fit.update(focusStatus=status, focusAttempts=attempts, focusAccepted=successes)
    if refine_loss in ("rim", "focus") or (refine_loss in ("mixed", "mixed_rim") and balance_rim):
        surface.fit["rimStatus"] = "interior" if rim is None else ("accepted" if accepted else "fallback")
    return surface


class _GridLoss:
    """Freeze the balance of the three losses at the first real evaluation."""

    def __init__(self, weight, size, angles, *, penalty=None):
        self.penalty = penalty
        self.curvature = _GraphLoss(None, weight)
        self.size, self.angles = size, np.atleast_1d(angles)
        self.factor = None

    def _can_pack(self, jet):
        from . import highlightfit

        return (self.factor is not None and not highlightfit.config.DISABLE_JIT
                and self.angles.ndim == 1 and self.curvature.weights.shape == (len(jet), 1)
                and jet.dtype == self.angles.dtype == self.curvature.weights.dtype == np.float64)

    def __call__(self, jet):
        from . import classa, highlightfit

        curvature = self.curvature(jet)
        # The first evaluation needs both unscaled fields. Subsequent
        # real trials with one weight per site can write directly into
        # the packed residual. Leave broadcasting to NumPy.
        if self._can_pack(jet):
            highlightfit._check_field(jet, self.size, self.angles)
            values = np.empty((len(jet), 4 + 4*len(self.angles)))
            values[:, :4] = curvature
            highlightfit._trial_stripes(np.ascontiguousarray(jet), np.cos(self.angles), np.sin(self.angles),
                                        (classa.STRIPE_PITCH/self.size)**2, not jet[:, :2].any(),
                                        self.curvature.weights[:, 0], self.factor, values[:, 4:])
            return values
        rates = self._weighted_stripes(jet)
        initial = self.factor is None
        if initial:
            # Match the two rates together to curvature. Keep their
            # scales separate so spacing cannot swamp direction.
            scale = np.sqrt(np.sum(rates**2, axis=(0, 1, 3)))
            norm = np.linalg.norm(curvature)
            if not norm or not np.all(scale > 0):
                raise ValueError("degenerate stripe refinement")
            self.factor = norm / (np.sqrt(2.) * scale)
        rates *= self.factor[:, None]
        values = np.column_stack((curvature, rates.reshape(len(jet), -1)))
        if initial:
            self.reference = self.energies(values)
            if not np.all(np.isfinite(self.reference)):
                raise ValueError("nonfinite stripe refinement")
        return values

    def _weighted_stripes(self, jet):
        from . import highlightfit

        rates = highlightfit.zebra_field(jet, self.size, self.angles)
        rates *= self.curvature.weights[:, :, None, None]
        return rates

    def edge_energies(self, jet):
        """Compare a trial side using the two frozen scales from edge_gradients."""
        rates = self._weighted_stripes(jet)
        rates *= self.factor[:, None]
        return np.einsum("ijkl,ijkl->k", rates, rates)

    @staticmethod
    def energies(values):
        from . import highlightfit

        stripes = values[:, 4:].reshape(len(values), -1, 2, 2)
        # Follow the packed trial's reduction order. Complex steps and
        # other layouts retain NumPy's own traversal and precision.
        if not highlightfit.config.DISABLE_JIT and values.dtype == np.float64 and values.flags.c_contiguous:
            rates = highlightfit._stripe_energies(stripes)
        else:
            rates = np.einsum('ijkl,ijkl->k', stripes, stripes)
        return np.array([np.sum(values[:, :4]**2), *rates])

    def linearize(self, basis, jet, r):
        """Save one J.T @ r row per energy before the solve discards the partials."""
        from . import highlightfit

        p = self.partials(jet)
        values = r.reshape(p.shape[:2])
        n = len(jet)
        rows = np.empty((3, n, 9))
        if not highlightfit.config.DISABLE_JIT and values.dtype == np.float64 and values.flags.c_contiguous:
            highlightfit._grid_gradient_rows(p, values, rows)
        else:
            np.einsum("ni,nij->nj", values[:, :4], p[:, :4], out=rows[0])
            self._stripe_rows(values[:, 4:], p[:, 4:], rows[1:])
        self.gradients = basis.adjoint(rows.reshape(3, *basis.grid, 9)).reshape(3, -1)
        return p

    @staticmethod
    def _stripe_rows(values, partials, rows):
        n = len(values)
        np.einsum("nlka,nlkaj->knj", values.reshape(n, -1, 2, 2),
                  partials.reshape(n, -1, 2, 2, 9), out=rows)

    def edge_gradients(self, basis, jet):
        # The initial curvature norm sets the stripe scales. Only the two
        # stripe integrals enter the descent problem for each open side.
        values = self(jet)
        # Keep the strided layout of the grid Jacobian so the compiled
        # stripe kernel can reuse its existing specialization.
        partials = np.empty((*values.shape, 9))[:, 4:]
        self._stripe_partials(jet, partials)
        rows = np.empty((2, len(jet), 9))
        self._stripe_rows(values[:, 4:], partials, rows)
        return basis.adjoint(rows.reshape(2, *basis.grid, 9)).reshape(2, -1)

    def partials(self, jet):
        out = np.empty((len(jet), 4 + 4*len(self.angles), 9))
        out[:, :4] = _partials(self.curvature, jet)
        self._stripe_partials(jet, out[:, 4:])
        return out

    def _stripe_partials(self, jet, out):
        from . import highlightfit

        # The real evaluation has already checked every phase. Reuse
        # the mirror-law derivatives for all nine jet columns.
        n = len(self.angles)
        # Budget for the NumPy fallback's derivative and transpose.
        # The packed path only needs the complex phase arrays.
        block = max(1, S._BASIS_CACHE_MAX_ENTRY // (2 * out[0].nbytes))
        packed = self._can_pack(jet)
        for start in range(0, len(jet), block):
            rows = slice(start, start+block)
            if packed:
                highlightfit._zebra_jacobian(jet[rows], self.size, self.angles, out=out[rows],
                                             weights=self.curvature.weights[rows, 0], factor=self.factor)
                continue
            dr = highlightfit._zebra_jacobian(jet[rows], self.size, self.angles)
            target = out[rows].reshape(-1, n, 2, 2, 9)
            np.multiply(dr, self.curvature.weights[rows, :, None], out=out[rows])
            target *= self.factor[:, None, None]
            del dr


def _slope_mix(a, b):
    """Minimize the largest relative slope on the segment from a to b.

    The upper envelope of the lines has a minimum at an endpoint
    or a pairwise crossing. Prefer the original direction on a tie.
    """
    fractions = [0., 1.]
    for i in range(len(a)):
        for j in range(i):
            x, y = a[i] - a[j], b[i] - b[j]
            if x < 0 < y or y < 0 < x:
                fractions.append(x / (x-y))
    return min(fractions, key=lambda t: np.max(a + t*(b-a)))


def _turn_leg(z, along, across, length, i, j):
    """Signed normal curvature change times arc length, and its pole gradient."""
    A, B, C = along
    V, W = across
    x, y = B @ (z @ V), A @ (z @ W)
    m = 1 + x*x
    g = m + y*y
    k = (C @ (z @ V))/(m*np.sqrt(g))

    def dk(q):
        row = C[q]/(m[q]*np.sqrt(g[q])) - k[q]*x[q]*(2/m[q] + 1/g[q])*B[q]
        return np.outer(row, V) - (k[q]*y[q]/g[q])*np.outer(A[q], W)

    # Match the comb's left-endpoint arc rule even on a reversed walk.
    ds = abs(length)*np.sqrt(m[i:j])/(len(A)-1)
    arc = ds.sum()
    d_arc = np.outer((ds*x[i:j]/m[i:j]) @ B[i:j], V)
    change = k[i] - k[j]
    return change*arc, (dk(i)-dk(j))*arc + change*d_arc


def _walk_lengths(speed_rows, t, step):
    """Arc increments from the departure speeds, padded for _open_rows."""
    path = t[::step]
    return speed_rows[:, ::step] * np.abs(np.diff(path, append=path[-1]))


def _turn_weights(combs, span, axes):
    """Weight a turn by its strip width perpendicular to the walk.

    The leg already uses arc length. Divide the surface area element
    by the walk speed to avoid counting that stretch twice. Normalize
    by the mean width (total area divided by projected walk span).
    Freeze the weights at the projection, as for directional smoothing.
    """
    shape = tuple(map(len, axes))
    # Squared section speeds per projected length are 1 + slope².
    u, v = (np.abs(speed/length).reshape(shape) for (speed, _), length in zip(combs, span))
    area = np.sqrt(np.maximum(1., u*u + v*v - 1.))
    du, dv = (np.diff(np.r_[t[0], (t[:-1] + t[1:])/2, t[-1]]) for t in axes)
    area /= du @ area @ dv
    # Rows index transverse strips, columns index stations along a walk.
    return dv[:, None]*(area/u).T, du[:, None]*(area/v)


def _bracket_penalty(whole, span, axes, transform, *, evaluator=None, last_leg=False, excess=False,
                     coverage=None, augment=False, ordinary=None):
    """Penalize curvature turns revealed by bracketing or ordinary excess turns.

    A shared evaluator must already hold the current net of whole.
    In excess mode the ordinary walks determine whether to retry.
    With augment=True, require additional local corrections where only
    the bracketed walk exceeded the allowance. Include these walks in
    coverage only if both directions agree. An optional ordinary row
    cache belongs to one fixed projection, span and pair of axes.
    """
    from . import classa

    if evaluator is None:
        evaluator = classa._BSplineFace.from_surface(whole)
    _, _, combs = classa._screen_grid(evaluator, *axes, combs_only=True)
    if combs is None:
        return
    heights = whole.poles[:, :, 2]
    z = heights - heights[0, 0]
    shape = tuple(map(len, axes))
    eps = np.radians(classa.KINK_DEG)
    limit = classa.EXTREMA_OPEN
    tables = None
    confirmed = np.empty(max(shape), dtype=np.intp)
    primary, extra = [], []
    weights = _turn_weights(combs, span, axes) if excess else None
    for axis, (speed, curvature) in enumerate(combs):
        # The leg derivative assumes equal intervals along the walk.
        # A crossed grid may be nonuniform in the transverse direction.
        if not np.array_equal(axes[axis], np.linspace(0, 1, shape[axis])):
            continue
        speed_rows = np.moveaxis(speed.reshape(shape), axis, -1)
        hidden_forward = set()
        for step in (1, -1):
            K = np.moveaxis(curvature.reshape(shape), axis, -1)[:, ::step]
            seg = _walk_lengths(speed_rows, axes[axis], step)
            K, ds, active = classa._open_rows(K, seg, eps)
            _, revisit = classa._count_open_rows(K, ds, active, eps, limit, not excess or augment)
            for r, bracket in revisit:
                if not excess and not bracket:
                    continue
                if ordinary is not None and (axis, step, r) in ordinary:
                    # This walk already exceeded the allowance after the
                    # rest test. It cannot also supply a bracket-only leg.
                    if not bracket:
                        saved = ordinary[axis, step, r]
                        if len(primary) + len(extra) + len(saved) > z.size:
                            return
                        primary.extend(saved)
                        if coverage is not None:
                            coverage[axis] += 1
                    continue
                k, d = K[r], ds[r]
                # Bracketing can start the next leg one sample before
                # confirmation. A fresh sum from that extreme can reuse
                # an already consumed sample or round across the threshold.
                turns, _ = classa._turn_walk(k, d, eps, bracket, confirmed)
                turns = classa._turns_between_rests(k, d, turns, eps)
                if len(turns) <= limit or (bracket and len(classa._open_turns(k, d, eps)) > limit):
                    continue
                if tables is None:
                    # Reuse the cached uniform quintic rows only for an
                    # exact knot match. A displaced seam changes the jet.
                    knots = whole.uknots, whole.vknots
                    if all(np.array_equal(t, S._flat_knots(n, 5, False)) for t, n in zip(knots, z.shape)):
                        knots = None
                    tables = _axes(z.shape, span, axes, None, knots=knots)
                along = [a[::step] for a in tables[axis][:3]]
                across = [a[r] for a in tables[1-axis][:2]]
                # Each direction of travel measures the share of the
                # span with excess turns. Count a section once per walk,
                # even when several legs need corrections.
                supplemental = excess and bracket
                if coverage is not None:
                    if not supplemental:
                        coverage[axis] += 1
                    elif step == 1:
                        hidden_forward.add(r)
                    elif r in hidden_forward:
                        # A one-sided bracket guides only a local correction.
                        # Agreement on this section counts both walks.
                        coverage[axis] += 2
                # The network correction excludes the leg to the boundary.
                # A panel retry targets only reversals above the allowance.
                legs = turns[-2:-1] if last_leg else turns[:-1]
                if excess:
                    legs = turns[limit:]
                if len(primary) + len(extra) + len(legs) > z.size:
                    return
                terms = extra if supplemental else primary
                for i in legs:
                    value, row = _turn_leg(z.T if axis else z, along, across, span[axis], i, confirmed[i])
                    # Locate the excess turn at its extremum, not at the
                    # later station confirming it. Network walks retain
                    # their equal weight per transverse section.
                    if excess:
                        unit = eps/np.sqrt(weights[axis][r, ::step][i])
                    else:
                        unit = eps*np.sqrt(shape[1-axis])
                    terms.append(((row.T if axis else row).ravel()/unit, value/unit))
                if ordinary is not None and not bracket:
                    # Retain rows before the transform. Changing the size
                    # of the matrix product can change its rounding.
                    ordinary[axis, step, r] = primary[-len(legs):]
    if primary and (not augment or extra):
        primary.extend(extra)
        rows, angles = zip(*primary)
        if coverage is not None:
            coverage /= shape[::-1]
        return np.vstack(rows) @ transform, np.asarray(angles)


def _regular_span_combs(evaluator, axes, *, reverse=False):
    """Check complete open sections with the actual UV length of each interval."""
    from . import classa

    _, _, combs = classa._screen_grid(evaluator, *axes, combs_only=True)
    if combs is None:
        return False
    eps = np.radians(classa.KINK_DEG)
    # Inactive sections and flat rests can only remove turns. If a
    # raw walk exceeds the limit, keep NumPy's exact threshold sums.
    if (hasattr(classa._clear_span_walks, "py_func") and all(t.dtype == np.float64 for t in axes)
            and classa._clear_span_walks(combs, *axes, eps, classa.EXTREMA_OPEN, reverse)):
        return True
    shape = tuple(map(len, axes))
    for axis, (speed, curvature) in enumerate(combs):
        t = axes[axis]
        k = np.moveaxis(curvature.reshape(shape), axis, -1)
        speed_rows = np.moveaxis(speed.reshape(shape), axis, -1)
        for step in ((1, -1) if reverse else (1,)):
            ds = _walk_lengths(speed_rows, t, step)
            turns = classa._open_comb_peak(k[:, ::step], ds, eps, bracket=True, stop_on_excess=True)
            if turns > classa.EXTREMA_OPEN:
                return False
    return True


def _crossed_grids(axes):
    """Repeat each uniform walk at the knot-aligned transverse stations."""
    from .panel import _GRADE_GRIDS

    # A narrow band of reversals can fall between the transverse
    # sections of a square. Adding stations *along* the walk can
    # also hide it, so keep the original intervals on that axis.
    low, high = _GRADE_GRIDS
    for n in range(low, high+1):
        t = np.linspace(0, 1, n)
        yield t, axes[1]
        yield axes[0], t


def _forward_reflections(heights, knots, span):
    # The vertical ray component changes sign at unit slope. An
    # all-angle peak near that horizon can be singular between stations.
    # Bound each physical partial by its derivative control polygon.
    bounds = []
    for net, t, length in zip((heights, heights.T), knots, span):
        widths = t[6:-1] - t[1:-6]
        slopes = 5*np.diff(net, axis=0) / (length * widths[:, None])
        bounds.append(np.max(np.abs(slopes)))
    return np.hypot(*bounds) < 1


def _patch_peaks(basis, c, axes, cuts, size):
    """Bound both rates over all light angles at each patch's span stations."""
    from . import highlightfit

    # A shared edge belongs to both patches, even on unequal spans.
    indices = np.arange(np.prod(basis.grid)).reshape(basis.grid)
    u, v = (np.searchsorted(t, breaks) for t, breaks in zip(axes, cuts))
    jets = basis @ c
    reference = []
    for a, b in zip(u, u[1:]):
        for s, t in zip(v, v[1:]):
            sites = indices[a:b+1, s:t+1].ravel()
            peaks = highlightfit._guard_peaks(jets[sites], size)
            if not peaks:
                raise ValueError("unresolved stripe peak")
            reference.append((sites, peaks))
    return reference, _peak_gradients(basis, jets, size, _peak_sites(reference))


def _peak_sites(envelopes):
    return [(ix[peaks[key]["index"]], peaks[key]["angle"], k)
            for ix, peaks in envelopes for k, key in enumerate(("direction", "logSpacing"))]


def _rim_sites(grid):
    sites = np.arange(np.prod(grid)).reshape(grid)
    return np.r_[sites[0], sites[1:-1, [0, -1]].ravel(), sites[-1]]


def _rim_lights(basis, c, size):
    """Seed the fitting lights but check each whole degree on the perimeter."""
    from . import highlightfit

    rim = _rim_sites(basis.grid)
    jets = basis @ c
    angles = highlightfit._SWEEP
    limits, sites = highlightfit._light_maxima(jets[rim], size, angles)
    if not np.isfinite(limits).all() or limits.min() <= 0:
        raise ValueError("degenerate perimeter light")
    stride = len(angles) // len(highlightfit._REFINED_ANGLES)
    winners = [(rim[sites[i, k]], angles[i], k)
               for i in range(0, len(angles), stride) for k in (0, 1)]
    seen = set(winners)

    def improve(trial, blockers):
        rates, current = highlightfit._light_maxima(trial[rim], size, angles)
        if np.all(rates < limits):
            return True
        if not np.isfinite(rates).all():
            return False
        # Take the worst relative rise in each fitting interval.
        # A new winner can hide a rise at the old site, so include both.
        ratio = (rates / limits).reshape(-1, stride, 2)
        interval, kind = np.where(ratio.max(axis=1) >= 1)
        light = interval*stride + ratio.argmax(axis=1)[interval, kind]
        for source in (sites, current):
            for i, k in zip(light, kind):
                # Bound the extra gradient matrix by the existing Gram
                # budget. Every trial still has to pass the full sweep.
                if len(seen) >= len(c):
                    return False
                row = rim[source[i, k]], angles[i], k
                if row not in seen:
                    seen.add(row)
                    blockers.append(row)
        return False

    return improve, _peak_gradients(basis, jets, size, winners)


def _local_peaks(basis, c, size, envelopes):
    """Guard the outside of the unsplit scan separately from interior peaks."""
    from . import highlightfit

    # If the largest attained rate lies on the rim, lowering every
    # patch below its old witness already lowers that rim maximum.
    jets = basis @ c
    m, n = basis.grid
    for key in ("direction", "logSpacing"):
        ix, peaks = max(envelopes, key=lambda pair: pair[1][key]["lower"])
        i, j = divmod(ix[peaks[key]["index"]], n)
        if 0 < i < m-1 and 0 < j < n-1:
            rim = _rim_sites(basis.grid)
            peaks = highlightfit._guard_peaks(jets[rim], size)
            if not peaks:
                raise ValueError("unresolved stripe peak on the perimeter")
            envelopes = envelopes + [(rim, peaks)]
            break

    # A perimeter witness may already be a patch objective.
    winners = list(dict.fromkeys(_peak_sites(envelopes)))
    return envelopes, _peak_gradients(basis, jets, size, winners)


def _peak_gradients(basis, jets, size, sites):
    """Differentiate specific lights and stations at the current net."""
    from . import highlightfit

    winners, angles, kinds = zip(*sites)
    points = jets[list(winners)]
    angles = np.asarray(angles)[:, None]
    fields = highlightfit._field_values(points, size, angles)
    jac = highlightfit._zebra_jacobian(points, size, angles).reshape(-1, 2, 2, 9)
    gradients = []
    for r, (site, k) in enumerate(zip(winners, kinds)):
        # Preserve the single-site column layout for this dot product.
        # A strided pair can take a different summation path at a tie.
        weights = fields[r, 0, k] @ np.asfortranarray(jac[r, k])
        i, col = divmod(site, basis.grid[1])
        row = sum(w * np.outer(basis.u[p][i], basis.v[q][col])
                  for w, (p, q) in zip(weights, fairfit._DERIVS))
        gradients.append(row.ravel())
    return gradients


def _edge_losses(poles, span, nodes, weights, inverse, knots, c):
    """Integrate each stripe energy on each open side of the height grid."""
    from . import highlightfit

    edges = []
    for axis in (0, 1):
        # Fix one coordinate and integrate the other on its actual spans.
        # The constant projected length cancels in the normalized gradient
        # and in comparisons on the same edge.
        weight = np.sqrt(weights[1-axis])[:, None]
        for endpoint in (0., 1.):
            axes = list(nodes)
            axes[axis] = np.array([endpoint])
            edge = _TensorBasis(poles, span, axes, inverse, knots=knots)
            model = _GridLoss(weight, np.linalg.norm(span), highlightfit._REFINED_ANGLES)
            edges.append((edge, model, model.edge_gradients(edge, edge @ c)))
    return edges


def _peak_model(basis, c, origin, loss, local):
    """Share the linearization and factorization across contact changes."""
    jet = basis @ c
    r = loss(jet).ravel()
    partial = loss.linearize(basis, jet, r)
    delta = c - origin
    H, rhs = basis.normal_equations(partial, delta, r)
    budget = np.linalg.norm(delta)
    if not budget:
        return
    # The first step scales damping by the right hand side for a
    # fit from the origin. For a correction about the accepted net,
    # scale it by the local residual gradient over the same budget.
    damping = np.linalg.norm(loss.gradients.sum(axis=0) if local else rhs) / budget
    L = np.linalg.cholesky(H + damping * np.eye(len(c)))

    def direction(gradients, contacts):
        return _peak_direction(basis, partial, delta, loss, L, gradients, contacts)

    return direction


def _common_descent(L, objectives, contacts=None):
    """Find a descent direction shared by all objectives in the L L.T metric."""
    from scipy.linalg import solve_triangular
    from scipy.optimize import nnls

    # Find the shortest convex combination of unit objective gradients
    # plus nonnegative multiples of the outward contact normals. A soft
    # sum-to-one row changes only the length because all multipliers
    # scale together. A zero result means no common descent.
    if contacts is None:
        contacts = np.empty((0, L.shape[0]))
    rows = np.vstack((objectives, contacts))
    D = solve_triangular(L, rows.T, lower=True).T
    norm = np.linalg.norm(D, axis=1)
    if not np.all(norm > 0):
        return
    D /= norm[:, None]
    scale = np.r_[np.ones(len(objectives)), np.zeros(len(contacts))]
    try:
        y, _ = nnls(np.vstack((D.T, scale)), np.r_[np.zeros(L.shape[0]), 1.])
    except RuntimeError:  # NNLS exhausted its iteration budget.
        return
    d = solve_triangular(L.T, -(D.T @ y))
    if not np.all(objectives @ d < 0):
        return
    return d


def _peak_direction(basis, partial, delta, loss, L, gradients, contacts):
    """Seek common descent in the damped Gauss-Newton metric."""
    d = _common_descent(L, np.vstack((loss.gradients, gradients, delta)), contacts)
    if d is None:
        return
    # Stop at the first quadratic minimum among RMS and the three
    # integrated energies. The peak envelopes need an actual line search.
    dr = (partial @ (basis @ d)[:, :, None])[:, :, 0]
    energy = loss.energies(dr)
    if np.all(energy > 0):
        return d * min(-(delta @ d) / (d @ d), np.min(-(loss.gradients @ d) / energy))


def _peak_step(heights, grid, Bu, Bv, rows, targets, limit, precision, transform, direction, *, exchange=False):
    """Limit against every height. Optionally re-solve with newly limiting rows."""
    U, V = rows
    block = S._probe_block_size((U.shape[1] + 2*V.shape[1] + 2) * heights.itemsize)
    rectangle = S._probe_rectangle(U, V, block)

    def evaluate(net, values):
        values[:grid.size] = (Bu @ net @ Bv.T).ravel()
        S._probe_heights(net, U, V, block, rectangle, values[grid.size:])

    error = np.empty(grid.size + len(targets))
    evaluate(heights, error)
    error[:grid.size] -= grid.ravel()
    error[grid.size:] -= targets
    # Use the subdivision margin to identify nearly binding rows and
    # keep the dense contact matrix within the existing Gram budget.
    near = np.flatnonzero(np.abs(error) >= limit - precision/2)
    if len(near) > heights.size:
        return
    signs = np.sign(error[near])
    # Compare the proposed motion to the remaining travel on each
    # side. Adding the motion to the error first could round a small
    # crossing back onto the limit. These bounds survive every retry.
    lower, upper = -limit - error, limit - error
    shift = error  # Reuse the scan buffer for each proposed motion.
    while True:
        n = near.searchsorted(grid.size)
        i, j = np.divmod(near[:n], grid.shape[1])
        extra = near[n:] - grid.size
        u = np.vstack((Bu[i], U[extra]))
        v = np.vstack((Bv[j], V[extra]))
        active = (u[:, :, None] * v[:, None, :]).reshape(len(near), heights.size)
        d = direction((signs[:, None] * active) @ transform)
        if d is None:
            return
        change = (transform @ d).reshape(heights.shape)
        evaluate(change, shift)
        # Only crossings can shorten a full step. Preserve scan order
        # for ties and ignore stationary rows even at a tight contact.
        crossing = np.flatnonzero(((shift < lower) | (shift > upper)) & (shift != 0))
        if not len(crossing):
            return change if np.any(shift) else None
        motion = shift[crossing]
        fractions = np.where(motion > 0, upper[crossing], lower[crossing]) / motion
        first = fractions.argmin()
        fraction = min(1., fractions[first])
        # A previously slack sample can stop the entire step. Add the
        # first such contact, then recompute which rows actually bind.
        # Its outward sign is the side crossed, even across zero error.
        if exchange and fraction < 1 and len(near) < heights.size:
            index = crossing[first]
            if index not in near:
                pos = near.searchsorted(index)
                near = np.insert(near, pos, index)
                signs = np.insert(signs, pos, np.sign(shift[index]))
                continue
        if fraction > 0:
            return change * fraction
        return


def _refine_grid(X, whole, samples, fixed, witnesses, vertices, faces, peak, precision, *,
                 peak_regions=None):
    """Refine the unsplit quintic height grid, optionally reducing patch peaks."""
    from . import classa, highlightfit, panelerror
    from .paneltrim import _regular_trim

    whole.fit["stripeRefinement"] = "fallback"
    knots = whole.uknots, whole.vknots
    poles = whole.poles.shape[:2]
    if (poles[0]*poles[1])**2 * X.itemsize > S._BASIS_CACHE_MAX_ENTRY:
        return whole
    span = X[-1, -1, :2] - X[0, 0, :2]
    size = np.linalg.norm(span)
    Bu, Bv = (S._axis_basis(k, 5, False, np.linspace(0, 1, m)) for k, m in zip(knots, X.shape))
    Q, T = zip(*(np.linalg.qr(B) for B in (Bu, Bv)))
    if any(np.linalg.matrix_rank(t) < len(t) for t in T):
        return whole
    inverse = [np.linalg.inv(t) for t in T]
    z = X[:, :, 2]
    origin = (Q[0].T @ z @ Q[1]).ravel()
    # Integrate on the actual spans, including short spans beside a seam.
    # Six Gauss nodes integrate squared quintic polynomials exactly.
    breaks = tuple(np.unique(k) for k in knots)
    order = 6
    nodes, weights = zip(*(S._quadrature(t, order) for t in breaks))
    basis = _TensorBasis(poles, span, nodes, inverse, knots=knots)
    weight = np.sqrt(np.kron(*weights))[:, None]
    base = whole.poles[:, :, 2]

    loss = _GridLoss(weight, size, highlightfit._REFINED_ANGLES)
    rows, targets = S._height_constraints(X, *knots, samples, fixed, witnesses)
    warm = S._HeightActiveSet()
    limit = peak - precision

    def project(trial, modes, keep):
        return S._limit_heights(z, Bu, Bv, targets, *rows, trial, modes, keep, limit, warm=warm)

    def candidate(heights):
        net = whole.poles.copy()
        net[:, :, 2] = heights
        return S.Surface(net, 5, 5, uknots=knots[0], vknots=knots[1])

    # A reversal can lie between the standard sections, or between
    # two scan stations. Nest the midpoints without shifting the
    # stations. Check each density that fits the grid budget.
    grids = sorted({n for m in X.shape[:2] for n in (m, 2*m-1)
                    if n*n*3*X.itemsize <= S._BASIS_CACHE_MAX_ENTRY})

    # Uniform scan grids can straddle a turn at a knot. Divide each
    # span into as many cells as integration nodes and include their
    # midpoints. Even a short span then gets the full section count.
    axes = tuple(np.r_[np.linspace(t[:-1], t[1:], 2*order, endpoint=False, axis=1).ravel(), t[-1]]
                 for t in breaks)
    check_spans = len(axes[0])*len(axes[1])*3*X.itemsize <= S._BASIS_CACHE_MAX_ENTRY

    # The projection changes only Z. Share the bounded spline row
    # cache across trials, never heights, curvature or trim decisions.
    comb = classa._BSplineFace.from_surface(whole, cache_grid=True)

    def trial_comb(heights):
        comb.origin[2] = heights[0, 0]
        comb.A[:, :, 2] = heights - comb.origin[2]
        return comb

    def regular(heights, *, reverse=False):
        face = candidate(heights).face()
        panel = classa._CombFace(face, evaluator=trial_comb(heights))
        for m in grids:
            metrics = classa._comb_metrics(face, m, [panel], bracket_turns=True)[0]
            if metrics["wiggle"] or metrics["singular"]:
                return False
        if check_spans and not _regular_span_combs(comb, axes, reverse=reverse):
            return False
        return _regular_trim(face, nested_comb=True, evaluator=comb, bracket_turns=True)

    check = None

    def certify(heights):
        nonlocal witnesses, rows, targets, check
        trial = candidate(heights)
        check, hits = panelerror._grid_peak(trial, vertices, faces, precision/2, limit)
        if check["upper"] <= peak - precision/2:
            return True
        additions = sorted(set(map(tuple, hits)) - set(map(tuple, witnesses)))
        if not additions:
            raise ValueError("cannot resolve a moving stripe constraint")
        witnesses = np.vstack((witnesses, additions))
        rows, targets = S._height_constraints(X, *knots, samples, fixed, witnesses)
        return False

    try:
        # Shorten a step that introduces a reversal before adding
        # triangle contacts for the new trial.
        transform = np.kron(*inverse)
        heights = _refine(base, project, basis, loss, origin, T, transform, 1, None, certify,
                          screen=regular,
                          accept_loss=lambda values, _: np.all(loss.energies(values) < loss.reference))
    except (ValueError, np.linalg.LinAlgError):  # Singular phase or projection on a trial.
        return whole
    if heights is base:
        return whole

    def checked(heights, incumbent, certificate):
        # Recheck in XYZ. A rejected trial and its extra contacts must leave
        # the incumbent control net, probe statistics and certificate intact.
        trial = candidate(heights)
        net = trial.poles
        d = np.linalg.norm(np.moveaxis(Bu @ net.transpose(2, 0, 1) @ Bv.T, 0, -1) - X, axis=2)
        rms = float(np.sqrt(np.mean(d**2)))
        extra = float(S._height_peak(net, rows, samples))
        if not (rms <= incumbent.fit["rmsDeviation"] and d.max() <= peak and extra <= peak
                and S._height_peak(net, rows, witnesses, len(samples)) <= peak):
            return incumbent
        trial.fit = dict(incumbent.fit, stripeRefinement="accepted", trianglePeak=certificate,
                         triangleWitnessUV=witnesses[:, :2].tolist(), peakSampleMax=extra,
                         gridMaxDeviation=float(d.max()), rmsDeviation=rms, meanDeviation=float(d.mean()),
                         maxDeviation=max(float(d.max()), extra, certificate["upper"]))
        return trial

    incumbent = checked(heights, whole, check)
    if peak_regions is None or incumbent is whole or not check_spans:
        return incumbent
    if not _forward_reflections(heights, knots, span):
        return incumbent
    incumbent.fit["stripePeakRefinement"] = "fallback"

    def coordinates(net):
        return (T[0] @ net @ T[1].T).ravel()

    def improved_peaks(jets, envelopes, blockers=None):
        updated = []
        for ix, peaks in envelopes:
            current = highlightfit._guard_peaks(jets[ix], size)
            if not highlightfit._improves_peaks(current, peaks):
                if blockers is None or not current:
                    return
                for k, key in enumerate(("direction", "logSpacing")):
                    if current[key]["upper"] >= peaks[key]["lower"]:
                        blockers.append((ix[current[key]["index"]], current[key]["angle"], k))
                continue
            updated.append((ix, current))
        if len(updated) == len(envelopes):
            return updated

    walks = tuple(np.linspace(0, 1, n) for n in basis.grid)

    # A rectangular quadrature walk can miss a narrow band of bad
    # sections across the shorter axis. Also walk both axes at the
    # denser spacing before and after the local correction.
    correction_walks = [walks]
    if len(walks[0]) != len(walks[1]):
        correction_walks.append((max(walks, key=len),)*2)

    def uniform_grids(sections, *, sweep=False):
        sizes = list(grids)
        if sweep:
            from .panel import _GRADE_GRIDS

            # A light correction can bring back a bracketed turn on
            # a coarser return walk. Check every uniform density between
            # the panel grades, even when the finer walks are clear.
            low, high = _GRADE_GRIDS
            sizes.extend(range(low, high+1))
        # Only identical uniform squares can stand in for one another.
        # Neither a rectangular walk nor knot-aligned axes suffice.
        covered = {len(u) for u, v in sections if len(u) == len(v)}
        return [(np.linspace(0, 1, n),)*2 for n in dict.fromkeys(sizes) if n not in covered]

    def repair_turns(result, envelopes):
        # A turn may disappear on a dense walk but persist at intermediate
        # resolutions. Screen a uniform walk at the quadrature density in
        # both directions, separately from the knot-aligned peak stations.
        penalty = _bracket_penalty(result, span, walks, transform)
        if penalty is None:
            return result, envelopes
        base = result.poles[:, :, 2]
        model = _GridLoss(weight, size, highlightfit._REFINED_ANGLES, penalty=penalty)
        repaired = _refine(base, project, basis, model, origin, T, transform, 1, None, certify,
                           screen=regular,
                           accept_loss=lambda values, _: np.all(model.energies(values) < model.reference))
        if repaired is base or not _forward_reflections(repaired, knots, span):
            return result, envelopes
        evaluator = trial_comb(repaired)
        screens = [walks, axes] + uniform_grids([walks])
        if not all(_regular_span_combs(evaluator, grid, reverse=True) for grid in screens):
            return result, envelopes
        updated = improved_peaks(scan @ coordinates(repaired), envelopes)
        if updated is None:
            return result, envelopes
        trial = checked(repaired, result, check)
        if trial is result:
            return result, envelopes
        trial.fit["stripeCombRepair"] = "accepted"
        return trial, updated

    def peak_pass(start, c, reference, gradients, *, local, edges=(), lights=None):
        base = start.poles[:, :, 2]
        model = _GridLoss(weight, size, highlightfit._REFINED_ANGLES)
        solve = _peak_model(basis, c, origin, model, local)
        if solve is None:
            return start, reference

        def propose():
            return _peak_step(base, z, Bu, Bv, rows, targets, limit, precision, transform,
                              lambda contacts: solve(gradients, contacts), exchange=local)

        def redirect(extra, motion, fallback):
            rising = [g for g in extra if g @ motion > 0]
            if rising:
                gradients.extend(rising)
                retry = propose()
                if retry is not None:
                    return retry
            return fallback

        step = propose()
        if step is None:
            return start, reference
        screens = []
        if local:
            screens = correction_walks + uniform_grids(correction_walks, sweep=lights is not None)
        steer = lights is not None
        if steer:
            screens.extend(_crossed_grids(axes))
        failed = None
        for i in range(32):
            trial = base + step
            step *= .5
            point = coordinates(trial)
            if np.linalg.norm(point - c) <= np.sqrt(np.finfo(float).eps) * np.linalg.norm(c - origin):
                break
            if not _forward_reflections(trial, knots, span):
                continue
            if not np.all(model.energies(model(basis @ point)) < model.reference):
                continue
            # Retry competing patch peaks on the full step. In the
            # perimeter sweep a new light may also block a shorter step.
            blockers = []
            jets = scan @ point
            if lights is not None and not lights(jets, blockers):
                envelopes = None
            elif failed is not None and not _regular_span_combs(trial_comb(trial), failed, reverse=True):
                # Only a retry can reach this point. The lights above
                # can still add blockers, but patch peaks no longer can.
                continue
            else:
                envelopes = improved_peaks(jets, reference, blockers if local and i == 0 else None)
            if envelopes is None:
                if blockers:
                    extra = _peak_gradients(scan, scan @ c, size, blockers)
                    step = redirect(extra, point - c, step)
                continue
            if any(not np.all(loss.edge_energies(edge @ point) < loss.reference[1:])
                   for edge, loss, _ in edges):
                continue
            if not regular(trial, reverse=local):
                continue
            # A retry that got here has passed the previous failed grid
            # on this very trial. Check every remaining grid on it too.
            failed = next((grid for grid in screens if grid is not failed
                           and not _regular_span_combs(comb, grid, reverse=True)), None)
            if failed is not None:
                # Try one new direction that also lowers the rising
                # squared turn angles. Screen the new step in full.
                if steer:
                    steer = False
                    penalty = _bracket_penalty(candidate(trial), span, failed, transform)
                    if penalty is not None:
                        legs, angles = penalty
                        step = redirect(legs * angles[:, None], point - c, step)
                continue
            bound, _ = panelerror._grid_peak(candidate(trial), vertices, faces, precision/2, limit)
            if bound["upper"] <= peak - precision/2:
                result = checked(trial, start, bound)
                if result is not start:
                    return result, envelopes
        return start, reference

    try:
        c = coordinates(heights)
        scan = _TensorBasis(poles, span, axes, inverse, knots=knots)
        reference, gradients = _patch_peaks(scan, c, axes, peak_regions, size)
        result, envelopes = peak_pass(incumbent, c, reference, gradients, local=False)
        if result is incumbent:
            return incumbent
        result.fit["stripePeakRefinement"] = "accepted"
        incumbent = result
        incumbent, envelopes = repair_turns(incumbent, envelopes)
        # Do not use peak correction to step over an unresolved reversal.
        evaluator = trial_comb(incumbent.poles[:, :, 2])
        if not all(_regular_span_combs(evaluator, grid, reverse=True) for grid in correction_walks):
            return incumbent
        # An improvement in the worst perimeter rates can hide an
        # increase along one side. After the local peak step, seek
        # common descent with each side's two line integrals as well.
        # Then keep all those checks and protect individual lights.
        patch_count = len(envelopes)
        for correction in ("stripePeakCorrection", "stripeRimCorrection", "stripeLightCorrection"):
            c = coordinates(incumbent.poles[:, :, 2])
            # Recompute the perimeter witnesses from the patch envelopes
            # alone. The limiting station may have moved on or off the rim.
            reference, gradients = _local_peaks(scan, c, size, envelopes[:patch_count])
            edges = ()
            if correction != "stripePeakCorrection":
                edges = _edge_losses(poles, span, nodes, weights, inverse, knots, c)
                for _, _, side_gradients in edges:
                    gradients.extend(side_gradients)
            lights = None
            if correction == "stripeLightCorrection":
                lights, light_gradients = _rim_lights(scan, c, size)
                gradients.extend(light_gradients)
            result, envelopes = peak_pass(incumbent, c, reference, gradients, local=True,
                                          edges=edges, lights=lights)
            if result is incumbent:
                break
            result.fit[correction] = "accepted"
            incumbent = result
        return incumbent
    except (ValueError, np.linalg.LinAlgError):
        # An unresolved envelope or singular model preserves the last
        # certified step, including any accepted curvature repair.
        return incumbent


def _refine(heights, project, basis, residual, origin, Ts, transform, count, multiplier, certify, *,
            screen=None, hold_corners=False, evaluate=None, balance_rim=False, accept_loss=None,
            turn_penalty=None):
    """Reoptimize fairing inside the measured point limits and RMS ball.

    QR makes squared training error a constant plus ||c - origin||².
    For a fixed RMS multiplier, metric projection solves the local
    quadratic with the point limits. Increasing the multiplier decreases
    the optimal distance to origin. Keep the last feasible net if a
    projection fails or the multiplier search exhausts its budget.
    """
    from functools import lru_cache
    from scipy.optimize import brentq

    def coordinates(net):
        return (Ts[0] @ net @ Ts[1].T).ravel()

    if evaluate is None:
        def evaluate(c):
            jet = basis @ c
            return jet, residual(jet)

    def projected(rhs, alpha):
        damped = w + alpha
        free = centre + V @ (rhs / damped)
        trial = (transform @ free).reshape(heights.shape)
        if hold_corners:
            trial[fixed] = heights[fixed]
        return project(trial, modes, alpha / damped)

    def solve(rhs, multiplier):
        # Bracket from the soft solve's multiplier, then use the
        # monotone distance residual to avoid repeated dense projections.
        lo = np.finfo(float).eps * w[-1]
        alpha = max(lo, multiplier or np.linalg.norm(rhs) / budget)
        best = None
        hi = np.inf

        # Bracketing and Brent revisit the two endpoints. Keep only their
        # scalar gaps. A feasible trial already updated best, and a new
        # triangle constraint or linearization starts a fresh search.
        @lru_cache(maxsize=2)
        def excess(alpha):
            nonlocal best, hi
            candidate = projected(rhs, alpha)
            if candidate is None:
                return np.nan
            gap = np.linalg.norm(coordinates(candidate) - origin) - budget
            if gap <= 0 and alpha < hi:
                hi, best = alpha, candidate
            return gap

        for _ in range(24):
            gap = excess(alpha)
            if not np.isfinite(gap):
                break
            if gap > 0:
                lo = alpha
                if best is not None:
                    break
                alpha *= 2
            elif alpha == lo or gap == 0:
                break
            else:
                alpha = max(lo, alpha/2)
        if best is None:
            return None, multiplier
        if gap > 0 and lo < hi:
            try:
                brentq(excess, lo, hi, xtol=np.finfo(float).tiny,
                       rtol=np.sqrt(np.finfo(float).eps), maxiter=24, disp=False)
            except ValueError:
                # The projection can become singular within the bracket.
                pass
        return best, hi

    def backtrack(best, *, project_anchor=False):
        anchor = heights
        rim_rises = None
        for attempt in range(32):
            if attempt:
                best = (anchor + best)/2
            trial = coordinates(best)
            if np.linalg.norm(trial - c) <= np.sqrt(np.finfo(float).eps) * budget:
                break
            # A projected anchor can be outside the RMS ball. The
            # intersection of the segment with that ball is an interval.
            if project_anchor and attempt and np.linalg.norm(trial - origin) > budget:
                break
            if rim_rises is not None:
                if rim_rises(basis @ trial):
                    continue
                rim_rises = None  # Resume full checks for the rest of this line.
            next_jet, values = evaluate(trial)
            if (np.sum(values**2) < r @ r
                    and (accept_loss is None or accept_loss(values, r.reshape(values.shape)))
                    and (screen is None or screen(best))):
                return best, trial, next_jet, values
            if project_anchor and not attempt:
                # The incumbent can meet the original limit but lack the
                # extra margin for triangle subdivision and STEP readback.
                anchor = project(heights, modes, np.ones_like(w))
                if anchor is None:
                    return
            if (not attempt and type(residual) is _GraphLoss
                    and accept_loss == residual.decreases_on_face_and_rim):
                rim_rises = residual._rim_screen(r, values)

    def balance_step(best):
        nonlocal split
        # A positive first derivative persists under small halvings.
        # Tilt the linear term toward the worst relative rate, keeping
        # the common Hessian and the total reference weight.
        if isinstance(residual, _GridLoss):
            energy, gradients = residual.reference, residual.gradients
        elif isinstance(residual, _GraphLoss) and residual.rim is not None and accept_loss is not None:
            # Only rebuild the two component derivatives on a stall.
            # Active triangle constraints can change the step, not the jet.
            if split is None:
                split = residual.face_and_rim_gradients(basis, jet, r)
            energy, gradients = split
        else:
            return
        if not np.all(energy > 0):
            return
        relative = gradients / energy[:, None]
        a = relative @ (coordinates(best) - c)
        i = np.argmax(a)
        if a[i] <= 0:
            return
        shift = V.T @ (gradients.sum(axis=0) - relative[i]*energy.sum())
        other = projected(rhs + shift, multiplier)
        if other is None:
            return
        b = relative @ (coordinates(other) - c)
        fraction = _slope_mix(a, b)
        if not fraction:
            return
        # The fixed-multiplier endpoint only estimates the response.
        # Solve again for the RMS ball and all current point constraints.
        mixed, _ = solve(rhs + fraction*shift, multiplier)
        if mixed is not None:
            return backtrack(mixed, project_anchor=True)

    c = coordinates(heights)
    budget = np.linalg.norm(c - origin)
    if budget <= np.finfo(float).eps * np.linalg.norm(origin):
        return heights
    centre = origin
    if hold_corners:
        # At a clamped corner derivatives through order three use only
        # poles i+j <= 3 counted from that corner. Restrict motion to
        # the null space of those rows of the QR-to-pole transform.
        i, j = np.indices(heights.shape)
        fixed = np.minimum(i, heights.shape[0]-1-i) + np.minimum(j, heights.shape[1]-1-j) <= 3
        if fixed.all():
            return heights
        Q = np.linalg.qr(transform[fixed.ravel()].T, mode="complete")[0]
        space = Q[:, fixed.sum():]
        # Closest point to the RMS centre on the allowed affine plane.
        # Test feasibility against the original ball throughout.
        centre = c + space @ (space.T @ (origin - c))

    jet, values = evaluate(c)
    r = values.ravel()
    del values
    equations = _balanced_rim_equations if balance_rim else _normal_equations
    for _ in range(count):
        H, g = equations(basis, residual, jet, c - centre, r)
        if turn_penalty is not None:
            penalty, coverage, new_sections = turn_penalty
            _penalize_turns(H, g, penalty, r @ r, c - centre)
            # Ordinarily integrate squared bending over surface area.
            # If both walks missed a reversal, penalize the bending
            # carried by each projected cell. A steep cell represents
            # more surface, so apply its area ratio before squaring.
            # Freeze that ratio so flattening the slope earns no credit.
            area = np.sqrt(1 + np.sum(jet[:, :2]**2, axis=1, keepdims=True))
            weights = residual.weights * (area if new_sections else np.sqrt(area))
            section_weights = coverage
            if new_sections:
                # A wider strip carries the bend farther across the face.
                # Project the transverse tangent perpendicular to each
                # walk. Its length is the cell area divided by walk speed.
                # Apply this width to the residual, before squaring.
                speed = np.sqrt(1 + jet[:, :2]**2)
                section_weights = coverage * (area / speed)**2
            smooth, rhs = _smooth_sections(basis, jet, c - centre, weights, section_weights)
            H += smooth
            g += rhs
        if hold_corners:
            w, V = np.linalg.eigh(space.T @ H @ space)
            V = space @ V
        else:
            w, V = np.linalg.eigh(H)
        w = np.maximum(w, 0.)
        modes = transform @ V
        if hold_corners:
            # Enforce exact zeros even after the basis changes.
            modes[fixed.ravel()] = 0.
        rhs = V.T @ g
        del H, g
        if not np.any(rhs):
            break

        split = None
        # A moving peak adds a point constraint, not a new linearization.
        # Reuse the Jacobian, eigensystem and original RMS budget. Limit
        # retries as in the initial projection and retain the last safe net.
        for retry in range(c.size + 1):
            best, multiplier = solve(rhs, multiplier)
            if best is None:
                return heights
            # A newly added witness may exclude the old endpoint from
            # the tighter projection slabs. Halving toward it can undo
            # the projection and generate that same witness indefinitely.
            # The grid solver handles its own balanced step below.
            step = backtrack(best, project_anchor=retry > 0 and not isinstance(residual, _GridLoss))
            if step is None and isinstance(basis, _TensorBasis):
                step = balance_step(best)
            if step is None:
                return heights
            best, trial, next_jet, values = step
            del step
            if certify is not None:
                try:
                    if not certify(best):
                        continue
                except ValueError:
                    # Subdivision may exhaust its working set or precision
                    # on this trial. Only the previous net has a bound.
                    return heights
            c, heights = trial, best
            jet, r = next_jet, values.ravel()
            # Only a certified step ends the retries on these modes.
            # Release them before assembling the next linearization.
            del V, modes
            break
        else:
            break
    return heights
