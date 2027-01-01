"""
Freeform surfacing: smooth B-spline surfaces drawn from curves.

A product's outside is drawn as curves: a few section curves across it, the
silhouettes it shows from the front, the side and the top, a part line. A
surfacing package (Alias, Fusion's form tools, Rhino) builds the skin
through them. Built instead from boxes, cylinders and fillets, or from
blended distance fields, the skin picks up what nobody drew: a lump where
two blends overlap, a phantom ridge where one blend runs into another, a
flat spot where a fillet runs out. This module builds the skin the
surfacing way, on OpenCascade, so a script can do what a surfacing artist
does:

- `Curve` / `Surface`: NURBS with explicit knots and positive weights.
  `arc` and `revolve` construct exact conics and surfaces of revolution.
  `Surface.insert_knots` adds local control without moving the skin.
  Rational grid derivatives through third order checked against sparse
  rows at repeated knots and the general quotient rule on Porsche blends.
  Packed derivative grids checked against separate products on polynomial
  and rational charts, including the Carrera C3 peak searches. Checked
  channel-last views on unequal grids and reopened Carrera windows.
  Sparse rational derivatives checked against paired evaluations at
  clamped ends and repeated knots, and on the same C3 searches.
  Polynomial fairness matrices checked against separate sparse products
  on repeated and periodic knots and the joined Carrera windows.
  Local quintic rows on explicit knots checked against the full recurrence
  at repeated seams, on the joined panels and on six Carrera networks.
- `spline` / `fit_curve`: a curve through or near points (open or closed),
  C2 everywhere;
- `fit_surface`: one B-spline surface through a grid of points, least
  squares with a fairing term (the surface's bending energy), so it lies on
  the points and bends no more than they ask. Periodic in either direction
  for closed sections. One surface is C2 inside, so it has no edges of its
  own to show;
- `fit_panel`: minimize third derivatives within a measured RMS budget,
  optionally limiting peak error, checked on quadratic crowns and sampled
  Porsche bodywork. Repeated height projections are checked against
  fresh projections and the triangle bounds on six reopened Carrera windows.
  First-batch reuse checked against fresh solves with appended witnesses,
  changed violations and the same six windows after STEP readback.
  Blocked probe scans are checked against full products on those windows
  and on a panel grid with an off-grid constraint in the final block;
- `fit_scattered_panel`: the quintic height fit for unstructured points,
  checked on a rotated quadratic and Porsche roof and glass vertices.
  Active height constraints checked against close and redundant rows,
  multiplier releases and fresh QR on the joined Carrera panels.
  Deferring the orthogonal factor was checked against full QR on
  scattered samples, the joined windows and disjoint Carrera trims.
  Replaying projection steps after appending triangle witnesses was
  checked against fresh solves on six Carrera windows and on active
  sets with releases, ties and a changed worst sample.
  Restarting from the binding rows was checked against prefix replay
  on those six reopened windows, including ripple and edge fairing,
  and on releases, rounded residuals and parallel constraints.
  Predicting a single release was checked against fresh QR on
  adjacent contacts and on the six Carrera windows through STEP.
  Checked competing releases against fresh QR on coupled samples
  and the joined Carrera windshield's quarter-cell projections.
  Checked contact predictions across weight changes on a coupled
  height fit and against fresh projections on the joined windshield.
  Bounded residuals checked against prescribed minimum-norm solutions,
  sparse Carrera samples and the same six reopened windows.
  Predicting fully binding residuals checked on opposite contacts
  and against bounded least squares on six sparse Carrera panels.
  Normal tilt across the support checked on a rotated quadratic,
  an interior ridge and sparse Carrera fits through STEP readback.
  Retrying a tighter support in the same plane checked on a skew
  sample distribution and the six Carrera windows.
  Shared constraint rows checked at the cache limit and against the
  full projection history with and without wavelength weighting.
  Wavelength-weighted fourth derivatives checked on a mixed quartic,
  a rippled crown and six Carrera panels through STEP readback.
  Edge-normal jerk checked on a polynomial rectangle, a sampled crown
  and the same six reopened Carrera supports and trims.
  The extra trim energy for dense refits is checked on a polynomial
  graph and the disjoint Carrera trims. Reuse of uniform energy
  terms is checked against fresh products on mixed-size grids and
  all 163 disjoint Carrera cuts through STEP export.
  Local quintic basis values and derivatives match the full recurrence
  at knots and adjacent floats and throughout the Carrera search.
  Dense tensor rows, including physical derivative scales, checked
  against broadcast products on clamped and mixed-span panels and
  throughout the disjoint Carrera fit and fairing search.
  `scattered_refinements` trades some fairness for lower peak error,
  checked on tilted and peak-limited panels.
  `trim_panel` restores the projected rim and openings, checked on a
  notched panel with a hole and the Porsche hood;
- `fit_panel_grid`: a rectangular network of quintic patches sharing
  position and the first three derivatives, checked on sewn STEP joins.
  Blocked XYZ peak checks were compared with full scans on six Carrera
  networks and a quadratic with its largest error in the final block.
  Reusing the rectangular XYZ products was checked against paired
  rows on mixed scans with appended contacts and both Carrera probe sets.
  Indexed probe bases were checked against dense rows on the same six
  networks with extra grid probes and on shuffled repeated coordinates.
  Rectangular scans mixed with scattered probes and triangle contacts
  were checked against paired products and the reopened Carrera patches.
  Reusing a fixed rectangle through a multiplier search was checked
  against fresh scans with changing targets, contacts and block sizes.
  Reusing both probe axes across panels was checked against fresh fits
  and reopened STEP networks on all six windows. Triangle constraints
  were checked on those networks and a crown peaking inside a triangle.
  Reusing probe rows during triangle correction was checked against
  fresh projections on the crown and the same six STEP networks.
  Optional stripe refinement was checked on those reopened networks
  and a synthetic height scan with unequal knot spans;
- `fair_patch`: the variational patch. A surface (a height over a plane)
  pinned where it must be (a flat plateau, a known edge) and otherwise as
  fair as it can be: the minimum-bending surface between the constraints.
  That is a loft from a body up to a flat face with no ridge or dip nobody
  asked for;
- `network`: a Gordon surface through a curve network (sections one way,
  rails the other), every curve interpolated exactly;
- `loft`: closed sections swept along, optionally held to rails: each
  section is warped smoothly so it passes through every rail, then the
  network is surfaced;
- `fill`: an N-sided patch filling a boundary, held G0 (position) or G1
  (tangent) to the faces round it (OpenCascade's BRepFill_Filling, whose
  bounded constraints stop at G1). Where curvature has to carry across,
  build the region as one surface instead (`fit_surface`, `network`,
  `fair_patch` are C2 inside), and check edges with
  `surfacequality.edge_continuity`;
- `face`, `sew_solid`, `mesh`, `write_step`, `sdf`: the result as a
  face, a closed solid, a trimesh, a STEP file a CAD user can open, and a
  signed distance function for loadpath's field pipelines (an exact skin
  in, a field model's cuts and halves on it). STEP trim curves checked
  on a quintic panel and the Carrera windows after compact exports.

`booleans` (fuse, cut, common) joins and trims the results on copies, checks
the outcome and reports instead of raising; `softedge.soften` rounds chosen
edges in a guarded worker process and reports the edges it skipped; `brepcheck` has `check(shape)`, an exact
`bbox`, and `feature_preview` (hidden-line silhouette and crease drawings);
`sections` builds sections with corner radii whose points correspond and fits
creased skins as panels that share their crease lines; `recess.pocket`
cuts recesses and openings with a floor parallel to the skin; `regionpull`
pulls a selected region of a NURBS skin and `regionpull.compare` measures what moved;
`groove.groove` cuts a part line along a curve projected onto the skin;
`depthskin.carve` builds a body mesh from depth pictures in chosen directions;
`trim.trim` cuts a skin along a direction (no nearest-point snapping);
`extrude.extrude` makes a drafted, rounded solid from a plan outline;
`tube.dome` and `tube.fit_tube` close a lofted tube at a tip, `tube.roll_seam` places its seam.

`surfacequality` checks what comes out (curvature, zebra, continuity across
edges); `sketchmatch` measures it against the designer's sketches.

Parameters run 0..1 in both directions on everything fitted here. Needs the
OpenCascade bindings (`pip install "loadpath[step]"`).
"""
from __future__ import annotations

from collections import OrderedDict, namedtuple
from functools import lru_cache
from threading import Lock

import numpy as np

_BASIS_CACHE: dict = {}
_BASIS_CACHE_MAX_ENTRY = 2 << 20     # bytes: a matrix larger than this is not kept


def _occ():
    try:
        import OCP  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise ImportError("surfacing needs OpenCascade: pip install 'loadpath[step]'") from e


# ---- B-spline bases, read from OpenCascade itself ---------------------------

def _knots(n, degree, periodic):
    """(knots, mults) for n poles: uniform, clamped at both ends (open) or
    uniform with no ends (periodic). Parameter 0..1."""
    if periodic:
        k = np.linspace(0.0, 1.0, n + 1)
        return k, np.ones(n + 1, int)
    nk = n - degree + 1
    if nk < 2:
        raise ValueError(f"{n} poles are too few for degree {degree}")
    k = np.linspace(0.0, 1.0, nk)
    m = np.ones(nk, int)
    m[0] = m[-1] = degree + 1
    return k, m


def _arr1(vals, kind="real"):
    from OCP.OCP.collections import Array1_double, Array1_int
    a = (Array1_double if kind == "real" else Array1_int)(1, len(vals))
    for i, v in enumerate(vals):
        a.SetValue(i + 1, float(v) if kind == "real" else int(v))
    return a


def _curve(poles, degree=3, periodic=False, *, knots=None, weights=None):
    """A Geom_BSplineCurve on 0..1, optionally rational."""
    from OCP.Geom import Geom_BSplineCurve
    from OCP.gp import gp_Pnt
    from OCP.OCP.collections import Array1_gp_Pnt as TColgp_Array1OfPnt
    P = np.asarray(poles, float)
    n = len(P)
    k, m = _knots(n, degree, periodic) if periodic or knots is None else np.unique(knots, return_counts=True)
    a = TColgp_Array1OfPnt(1, n)
    for i, p in enumerate(P):
        a.SetValue(i + 1, gp_Pnt(*map(float, p)))
    args = (_arr1(k), _arr1(m, "int"), degree, periodic)
    if weights is not None:
        return Geom_BSplineCurve(a, _arr1(weights), *args)
    return Geom_BSplineCurve(a, *args)


def _flat_knots(n, degree, periodic):
    """The flat knot vector of n poles on 0..1: clamped, or (periodic) the
    uniform knots carried `degree` spans past both ends, whose n + degree
    functions wrap onto the n poles."""
    if periodic:
        return (np.arange(n + 2 * degree + 1) - degree) / n
    k, m = _knots(n, degree, False)
    return np.repeat(k, m)


def _validated_knots(knots, n, degree, periodic):
    """Full (multiplicity-expanded) knots. Open axes are clamped on [0,1]."""
    if not 1 <= degree <= 25 or n <= degree:
        raise ValueError(f"need degree 1..25 and more poles than degree, got {n} poles, degree {degree}")
    if knots is None:
        return _flat_knots(n, degree, periodic)
    t = np.array(knots, float)
    if periodic:
        if not np.array_equal(t, _flat_knots(n, degree, True)):
            raise ValueError("only uniform periodic knots are supported")
        return t
    if t.shape != (n + degree + 1,) or not np.isfinite(t).all() or (np.diff(t) < 0).any():
        raise ValueError(f"expected {n + degree + 1} finite, nondecreasing knots including repeats")
    k, m = np.unique(t, return_counts=True)
    if k[0] != 0 or k[-1] != 1 or m[0] != degree + 1 or m[-1] != degree + 1:
        raise ValueError("knots must start at 0 and end at 1, each repeated degree + 1 times")
    if (np.diff(k) <= np.spacing(k[1:])).any():
        raise ValueError("distinct knots are too close to resolve")
    if (m[1:-1] > degree).any():
        raise ValueError("interior knot multiplicity cannot exceed degree")
    return t


def _validated_weights(weights, shape):
    if weights is None:
        return None
    from OCP.gp import gp
    w = np.array(weights, float)
    if w.shape != shape or not np.isfinite(w).all() or (w <= gp.Resolution_s()).any():
        raise ValueError(f"expected finite positive weights of shape {shape}")
    return w


def _axis_basis(knots, degree, periodic, t, deriv=0):
    """Unweighted basis on one axis, including right derivatives at interior knots."""
    t = np.atleast_1d(np.asarray(t, float))
    if not isinstance(deriv, (int, np.integer)) or deriv < 0:
        raise ValueError("derivative orders must be nonnegative integers")
    if periodic:
        return basis(len(knots) - 2 * degree - 1, degree, True, t, deriv)
    return _open_basis(knots, degree, np.clip(t, 0, 1), deriv)


def _quadrature(breaks, order):
    """Gauss-Legendre abscissae and weights on each nonempty span."""
    x, w = np.polynomial.legendre.leggauss(order)
    r = np.diff(breaks)[:, None] / 2
    return (breaks[:-1, None] + r * (1 + x)).ravel(), (r * w).ravel()


def _coxdeboor(T, p, t, deriv=0, *, through=False):
    """Every degree-p B-spline on the flat knots T at t (len(t), len(T)-p-1),
    or its derivative of order `deriv` (Cox-de Boor and its derivative
    recurrence). With through=True return orders 0..deriv in a list.
    The last non-empty span is closed on the right."""
    if deriv > p and not through:
        return np.zeros((len(t), len(T) - p - 1))
    # A k-th derivative starts at degree p-k. For a complete jet,
    # propagate all active derivatives alongside the basis recurrence.
    derivatives = []
    nT = len(T)
    N = np.zeros((len(t), nT - 1))
    span = np.nonzero(T[1:] > T[:-1])[0]
    j = span[np.clip(np.searchsorted(T[span], t, side="right") - 1, 0, len(span) - 1)]
    N[np.arange(len(t)), j] = 1.0
    for d in range(1, p + 1):
        # The two terms use adjacent entries of the same span widths.
        widths = T[d:] - T[:-d]
        with np.errstate(divide="ignore", invalid="ignore"):
            if deriv > p - d:
                scale = np.where(widths > 0, d / widths, 0.0)
                if not through:
                    N = N[:, :-1] * scale[:-1] - N[:, 1:] * scale[1:]
                    continue
                derivatives = [B[:, :-1] * scale[:-1] - B[:, 1:] * scale[1:]
                               for B in (N, *derivatives)]
            inv = np.where(widths > 0, 1.0 / widths, 0.0)
        N = ((t[:, None] - T[None, :-d - 1]) * inv[:-1] * N[:, :-1]
             + (T[None, d + 1:] - t[:, None]) * inv[1:] * N[:, 1:])
    if through:
        return [N, *derivatives, *(np.zeros_like(N) for _ in range(int(deriv)-p))]
    return N


@lru_cache(maxsize=1)
def _quintic_basis_kernel():
    """Evaluate just the active columns of a clamped quintic basis."""
    from .raster import njit

    @njit(cache=True)
    def fill(knots, t, deriv, rows):
        for x, row in zip(t, rows):
            # At a knot take the right span, except at the last endpoint.
            j = min(np.searchsorted(knots, x, side="right") - 1, len(row) - 1)
            row[j] = 1.
            for d in range(1, 6):
                carry = 0.
                for k in range(j-d+1, j+1):
                    # Each denominator contains the nonempty span j.
                    # Scatter the old entry to columns k-1 and k in
                    # _coxdeboor's order, including its reciprocal rounding.
                    lo, hi = knots[k], knots[k+d]
                    if d <= 5 - deriv:
                        inv = 1. / (hi - lo)
                        value = row[k]
                        row[k-1] = carry + (hi - x) * inv * value
                        carry = (x - lo) * inv * value
                    else:
                        term = row[k] * (d / (hi - lo))
                        row[k-1] = carry - term
                        carry = term
                row[j] = carry

    return fill


def _resolved_quintic(T):
    # The local recurrence needs six clamped knots at both ends. Very
    # short spans can overflow even an inactive term in the full table.
    # Keep its floating-point behaviour below one ulp of the unit domain.
    if not (isinstance(T, np.ndarray) and T.ndim == 1 and T.dtype == np.float64
            and len(T) >= 12 and T[0] == T[5] == 0 < T[6] and T[-7] < 1 == T[-6] == T[-1]):
        return False
    widths = np.diff(T)
    return np.all((widths == 0) | (widths >= np.finfo(float).eps))


def _open_basis(T, degree, x, deriv, *, through=False, uniform=False):
    """Open basis at clipped parameters, optionally including lower orders."""
    if (degree == 5 and x.ndim == 1 and np.isfinite(x).all()
            and isinstance(deriv, (int, np.integer)) and 0 <= deriv <= degree
            and np.geterr()["under"] == "ignore" and (uniform or _resolved_quintic(T))
            and hasattr(_quintic_basis_kernel(), "py_func")):
        # Only six columns per row can contribute, even for a much wider net.
        def rows(order):
            B = np.zeros((len(x), len(T) - 6))
            _quintic_basis_kernel()(T, x, order, B)
            return B

        return [rows(i) for i in range(deriv + 1)] if through else rows(int(deriv))
    return _coxdeboor(T, degree, x, deriv, through=through)


def basis(n, degree, periodic, t, deriv=0):
    """(len(t), n) matrix: row a holds every pole's weight at parameter t[a]
    (deriv k: the weights of the k-th derivative). The same numbers
    OpenCascade evaluates for the curve it builds from the poles (checked in
    the tests against `_basis_occ`), computed here in a single batch."""
    t = np.asarray(t, float)
    key = (n, degree, bool(periodic), deriv, t.tobytes())
    if key in _BASIS_CACHE:
        return _BASIS_CACHE[key]
    # a field is queried on grids, so a parameter repeats: u is one value for a whole slice and v
    # repeats down its columns. The recurrence runs on the distinct values and is expanded after
    # (the same numbers; it was most of the Pro's fine remesh, run on every point)
    if len(t) > 64:
        tu, inv = np.unique(t, return_inverse=True)
        if 4 * len(tu) < len(t):
            return basis(n, degree, periodic, tu, deriv)[inv]
    T = _flat_knots(n, degree, periodic)
    if periodic:
        N = _coxdeboor(T, degree, np.mod(t, 1.0), deriv)
        B = np.zeros((len(t), n))
        for i in range(n + degree):
            B[:, i % n] += N[:, i]
    else:
        B = _open_basis(T, degree, np.clip(t, 0., 1.), deriv, uniform=True)
    # only the fitting's own parameter sets are worth keeping (the same few
    # evaluated every iteration); an evaluation at a field's query points is
    # new every call and large (95k points x the poles: 70 MB), and 256 of
    # them held 18 GB: the Pro's fine remesh ran out of memory on it
    if B.nbytes <= _BASIS_CACHE_MAX_ENTRY:
        if len(_BASIS_CACHE) > 256:
            _BASIS_CACHE.clear()
        _BASIS_CACHE[key] = B
    return B


def _basis_occ(n, degree, periodic, t, deriv=0):
    """`basis` read from OpenCascade itself, one unit pole at a time (slow;
    the tests hold `basis` to it)."""
    _occ()
    from OCP.gp import gp_Pnt, gp_Vec
    t = np.asarray(t, float)
    B = np.zeros((len(t), n))
    for j in range(n):
        poles = np.zeros((n, 3))
        poles[j, 0] = 1.0
        c = _curve(poles, degree, periodic)
        p, v1, v2, v3 = gp_Pnt(), gp_Vec(), gp_Vec(), gp_Vec()
        for a, ta in enumerate(t):
            if deriv == 0:
                B[a, j] = c.Value(float(ta)).X()
            elif deriv == 1:
                c.D1(float(ta), p, v1)
                B[a, j] = v1.X()
            elif deriv == 2:
                c.D2(float(ta), p, v1, v2)
                B[a, j] = v2.X()
            else:
                c.D3(float(ta), p, v1, v2, v3)
                B[a, j] = v3.X()
    return B


def _gram(n, degree, periodic, a, b, knots=None):
    """The (n, n) matrix of integrals over 0..1 of (a-th derivative of pole
    i's weight) x (b-th derivative of pole j's), exact (Gauss points on
    every knot span). Sparse, banded."""
    from scipy import sparse
    T = _flat_knots(n, degree, periodic) if knots is None else knots
    key = ("gram", degree, bool(periodic), a, b, T.tobytes())
    if key in _BASIS_CACHE:
        return _BASIS_CACHE[key]
    br = np.unique(np.clip(T, 0.0, 1.0))
    t, wt = _quadrature(br, degree + 1)
    Ba = sparse.csr_matrix(_axis_basis(T, degree, periodic, t, a))
    Bb = Ba if a == b else sparse.csr_matrix(_axis_basis(T, degree, periodic, t, b))
    G = (Ba.T @ sparse.diags(wt) @ Bb).tocsr()
    if len(_BASIS_CACHE) > 256:
        _BASIS_CACHE.clear()
    _BASIS_CACHE[key] = G
    return G


_ENERGY = {"bending": (1.0, 0.0), "jerk": (0.0, 1.0)}


class _UniformEnergyTerms:
    """Keep unweighted Gram products until their combined size fills the cache.

    A dense refit can revisit more than sixteen terms across a few small
    grids. Allow three bending and four jerk terms per layout, still within
    the original storage budget of sixteen full-sized matrices.
    """

    _Info = namedtuple("CacheInfo", "hits misses maxsize currsize")
    _layouts = 16
    _max_terms = _layouts * (3 + 4)

    def __init__(self):
        self._lock = Lock()
        self.cache_clear()

    def cache_clear(self):
        with self._lock:
            self._terms = OrderedDict()
            self._hits = self._misses = self._bytes = 0

    def cache_info(self):
        with self._lock:
            return self._Info(self._hits, self._misses, self._max_terms, len(self._terms))

    def __call__(self, nu, nv, udeg, vdeg, up, vp, a, b):
        key = nu, nv, udeg, vdeg, up, vp, a, b
        with self._lock:
            if key in self._terms:
                self._hits += 1
                self._terms.move_to_end(key)
                return self._terms[key]
            self._misses += 1

        # Form the product outside the lock. Concurrent fits can share
        # the first result, each applying its own physical weights.
        U, V = _gram(nu, udeg, up, a, a), _gram(nv, vdeg, vp, b, b)
        term = np.kron(U.toarray(), V.toarray())
        with self._lock:
            if key not in self._terms:
                self._terms[key] = term
                self._bytes += term.nbytes
            self._terms.move_to_end(key)
            while len(self._terms) > self._max_terms or self._bytes > self._layouts * _BASIS_CACHE_MAX_ENTRY:
                self._bytes -= self._terms.popitem(last=False)[1].nbytes
            return self._terms[key]


_uniform_energy_term = _UniformEnergyTerms()


def _energy(nu, nv, udeg, vdeg, up, vp, energy="bending", su=1.0, sv=1.0, *,
            dense=False, knots=(None, None), fourth=0.):
    """The surface map's fairness energy as a quadratic form (sparse by default) in the
    poles (nu*nv square), integrated over the patch in real lengths (the u
    side `su` mm long, the v side `sv`):

    - "bending": the thin plate, Suu^2 + 2 Suv^2 + Svv^2. Its minimum is the
      shape a thin elastic sheet takes through the constraints. Curvature
      itself is free to jump in slope where a constraint ends.
    - "jerk": the variation of curvature, Suuu^2 + 3 Suuv^2 + 3 Suvv^2 +
      Svvv^2. Its minimum changes curvature as slowly as the constraints
      allow, so a sweep leaves a flat plateau with curvature growing from
      zero and reflections flow through without a bend.
    - (wb, wj): both, weighted (jerk in mm^2 against bending).
    - On smooth quintics, fourth adds the squared norm of the fourth
      derivatives with this weight in mm^2 relative to unit jerk.
    """
    from scipy import sparse

    def gram(a, b):
        if (dense and knots[0] is None and knots[1] is None
                and (nu * nv)**2 * np.dtype(float).itemsize <= _BASIS_CACHE_MAX_ENTRY):
            return _uniform_energy_term(nu, nv, udeg, vdeg, up, vp, a, b)
        U, V = _gram(nu, udeg, up, a, a, knots[0]), _gram(nv, vdeg, vp, b, b, knots[1])
        return np.kron(U.toarray(), V.toarray()) if dense else sparse.kron(U, V)

    return _fairness_matrix(gram, nu * nv, energy, su, sv, packed=dense, fourth=fourth)


def _energy_weights(energy):
    wb, wj = _ENERGY[energy] if isinstance(energy, str) else map(float, energy)
    return wb, wj


def _energy_terms(energy, su, sv, *, fourth=0.):
    from math import comb
    wb, wj = _energy_weights(energy)
    for order, weight in ((2, wb), (3, wj), (4, fourth)):
        if weight:
            for a in range(order, -1, -1):
                b = order - a
                c = weight * comb(order, a) * (su * sv) / (su ** (2 * a) * sv ** (2 * b))
                yield a, b, c


def _fairness_matrix(gram, n, energy, su, sv, *, packed=False, fourth=0.):
    from scipy import sparse
    E = 0. if packed else sparse.csr_matrix((n, n))
    for a, b, c in _energy_terms(energy, su, sv, fourth=fourth):
        E = E + c * gram(a, b)
    return E if packed else E.tocsr()


_SOLVE_RIDGE = 1e-10  # fraction of the mean diagonal in the normal equations


def _solve_sparse(R, rhs, E, hard=None, eps=1e-12):
    """min |R x - rhs|^2 + x'Ex, with hard rows (H x = h) kept by Lagrange
    multipliers (a hair of give, so rows that say the same thing twice do
    not make the system singular; `eps` as an array is each row's own give,
    1 / its weight: a weighted least-squares row without squaring the
    system's condition). Sparse throughout."""
    n = E.shape[0]
    A = (R.T @ R + E).tocsc() if R is not None and R.shape[0] else E.tocsc()
    b = R.T @ rhs if R is not None and R.shape[0] else np.zeros((n, rhs.shape[1] if rhs is not None else 1))
    return _solve_normal(A, b, hard, eps)


def _solve_normal(A, b, hard=None, eps=1e-12):
    """Apply the same stabilization and constraints to preassembled systems."""
    from scipy import sparse
    from scipy.sparse.linalg import splu
    n = A.shape[0]
    tr = A.diagonal().mean()
    A = A + (_SOLVE_RIDGE * tr) * sparse.identity(n, format="csc")
    if hard is None or hard[0].shape[0] == 0:
        return splu(A).solve(np.asarray(b))
    H, h = sparse.csr_matrix(hard[0]), np.asarray(hard[1], float)
    m = H.shape[0]
    hs = abs(H).max() or 1.0
    give = (eps * hs * hs / tr) * np.ones(m) if np.isscalar(eps) else np.asarray(eps, float)
    K = sparse.bmat([[A, H.T], [H, -sparse.diags(give)]], format="csc")
    return splu(K).solve(np.vstack([np.asarray(b), h]))[:n]


def _second_difference(n, periodic):
    """(n, n) or (n-2, n) second differences of the poles: the discrete
    bending of a control polygon."""
    if periodic:
        D = np.zeros((n, n))
        for i in range(n):
            D[i, (i - 1) % n], D[i, i], D[i, (i + 1) % n] = 1.0, -2.0, 1.0
        return D
    D = np.zeros((max(n - 2, 0), n))
    for i in range(n - 2):
        D[i, i:i + 3] = (1.0, -2.0, 1.0)
    return D


# ---- curves -----------------------------------------------------------------

def chord_params(P, closed=False):
    """Chord-length parameters of points along a polyline, 0..1 (for a
    closed one, 1 is back at the first point, which is not repeated)."""
    P = np.asarray(P, float)
    Q = np.vstack([P, P[:1]]) if closed else P
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    s = s / s[-1] if s[-1] > 0 else np.linspace(0, 1, len(Q))
    return s[:-1] if closed else s


def resample(P, n, closed=False, start=None):
    """n points evenly spaced by arc length along a polyline. For a closed
    one, `start` (a point) picks where the first lands: the polyline point
    nearest it (keep sections of a loft starting at the same place, or the
    surface twists)."""
    P = np.asarray(P, float)
    if closed and start is not None:
        i = int(np.argmin(np.linalg.norm(P - np.asarray(start, float), axis=1)))
        P = np.roll(P, -i, axis=0)
    t = chord_params(P, closed)
    Q = np.vstack([P, P[:1]]) if closed else P
    tt = np.r_[t, 1.0] if closed else t
    u = np.linspace(0, 1, n, endpoint=not closed)
    return np.column_stack([np.interp(u, tt, Q[:, k]) for k in range(P.shape[1])])


class Curve:
    """B-spline or NURBS curve on 0..1, with the OpenCascade curve in
    `geom`. Optional `weights` are positive, one per 3D pole. Supply the
    full clamped `knots` including repetitions for a non-uniform curve."""

    def __init__(self, poles, degree=3, periodic=False, *, knots=None, weights=None):
        self.poles = np.asarray(poles, float)
        if self.poles.ndim != 2 or self.poles.shape[1] != 3 or not np.isfinite(self.poles).all():
            raise ValueError("curve poles must be finite xyz triples")
        self.degree, self.periodic = int(degree), bool(periodic)
        if self.degree != degree:
            raise ValueError("curve degree must be an integer")
        self.knots = _validated_knots(knots, len(self.poles), self.degree, self.periodic)
        self.weights = _validated_weights(weights, (len(self.poles),))
        self.geom = _curve(self.poles, self.degree, self.periodic, knots=self.knots, weights=self.weights)

    def __call__(self, t):
        return self.derivative(t, 0)

    def sample(self, n):
        return self(np.linspace(0, 1, n, endpoint=not self.periodic))

    def derivative(self, t, k=1):
        """k-th parametric derivative, taking the right limit at internal knots."""
        if not isinstance(k, (int, np.integer)) or k < 0:
            raise ValueError("derivative order must be a nonnegative integer")
        return self._derivatives(t, (k,))[0]

    def _derivatives(self, t, orders):
        """Contract only the active span, sharing lower derivatives for curvature."""
        from math import comb
        from scipy.interpolate import BSpline

        t = np.atleast_1d(np.asarray(t, float))
        # Remove the common translation before taking differences, especially
        # for a short rational arc far from the document origin.
        P = self.poles if 0 in orders else self.poles - self.poles[0]
        if self.weights is not None:
            w = self.weights[:, None]
            P = np.concatenate((P * w, w), axis=1)
        if self.periodic:
            P = np.concatenate((P, P[:self.degree]))
            t = np.mod(t, 1.0)
        else:
            t = np.clip(t, 0, 1)
        spline = BSpline.construct_fast(self.knots, np.ascontiguousarray(P), self.degree)

        def evaluate(d):
            if d > self.degree:
                return np.zeros((*t.shape, P.shape[1]))
            return spline(t, nu=d)

        if self.weights is None:
            return [evaluate(d) for d in orders]
        # Differentiate W C = sum_i B_i w_i P_i. Even a quadratic arc has
        # nonzero derivatives above degree two because W varies along it.
        w, c = [], []
        for d in range(max(orders) + 1):
            h = evaluate(d)
            w.append(h[..., 3:])
            num = h[..., :3]
            for j in range(1, min(d, self.degree) + 1):
                num -= comb(d, j) * w[j] * c[d - j]
            c.append(num / w[0])
        return [c[d] for d in orders]

    def curvature(self, n=200):
        """Curvature (1/mm) at n even parameters."""
        t = np.linspace(0, 1, n, endpoint=not self.periodic)
        d1, d2 = self._derivatives(t, (1, 2))
        return np.linalg.norm(np.cross(d1, d2), axis=1) / np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-30)

    def edge(self):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
        return BRepBuilderAPI_MakeEdge(self.geom).Edge()


def _turn(angle):
    """Unit arc as joined rational quadratics, each at most a quadrant.
    The odd poles are the intersections of the two end tangents."""
    if not np.isscalar(angle) or not 0 < abs(angle) <= 2 * np.pi:
        raise ValueError("angle must be nonzero and at most one full turn in radians")
    n = int(np.ceil(abs(angle) / (np.pi / 2)))
    t = np.linspace(0, angle, 2 * n + 1)
    w = np.ones(len(t))
    w[1::2] = np.cos(angle / (2 * n))
    poles = np.column_stack([np.cos(t), np.sin(t)]) / w[:, None]
    if abs(angle) == 2 * np.pi:
        poles[-1] = poles[0]
    return poles, w, np.r_[0., np.repeat(np.linspace(0, 1, n + 1), 2), 1.]


def _xyz(v):
    v = np.asarray(v, float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("expected a finite xyz triple")
    return v


def _direction(v):
    v = _xyz(v)
    length = np.linalg.norm(v)
    if not 0 < length < np.inf:
        raise ValueError("expected a nonzero direction, with independent axes for an arc")
    return v / length


def arc(centre, radii, x=(1, 0, 0), y=(0, 1, 0), start=0.0, angle=2 * np.pi):
    """Exact circular or elliptical arc as a clamped quadratic Curve.
    `radii` is one radius or a pair along x and the component of y normal
    to x. `start` and signed sweep `angle` are in radians, from x toward y.
    The curve parameter runs from 0 to 1 and is nonlinear in angle."""
    r = np.asarray(radii, float)
    if r.shape not in ((), (2,)) or not np.isfinite(r).all() or np.any(r <= 0):
        raise ValueError("expected one or two finite positive radii")
    if not np.isscalar(start) or not np.isfinite(start):
        raise ValueError("expected a finite start angle in radians")
    x = _direction(x)
    normal = _direction(np.cross(x, _direction(y)))
    y = np.cross(normal, x)
    xy, w, knots = _turn(angle)
    c, s = np.cos(start), np.sin(start)
    xy = xy @ [[c, s], [-s, c]]
    return Curve(_xyz(centre) + (xy * r) @ [x, y], 2, knots=knots, weights=w)


def revolve(profile, origin=(0, 0, 0), axis=(0, 0, 1), angle=2 * np.pi):
    """Sweep a Curve by a signed right-handed angle in radians about the
    axis through origin. The returned Surface runs around the turn in u
    and along the original profile in v. A full turn closes at a clamped
    seam. As with a loft, the caller must check for self-intersections."""
    from OCP.Precision import Precision
    z, origin = _direction(axis), _xyz(origin)
    d = profile.poles - origin
    h = d @ z
    radial = d - h[:, None] * z
    tangent = np.cross(z, d)
    eps = Precision.Confusion_s()
    if np.linalg.norm(radial, axis=1).max() <= eps:
        raise ValueError("cannot revolve a profile lying on the axis")
    if np.ptp(h) <= eps:
        # An arc concentric with the turn sweeps just a curve. Squared
        # radius minus a constant has numerator of degree at most 2p on
        # each span. Test 2p+1 points there, including the two endpoints.
        breaks = np.unique(np.clip(profile.knots, 0, 1))
        t = np.linspace(breaks[:-1], breaks[1:], 2 * profile.degree + 1).ravel()
        points = np.array([profile.geom.Value(float(v)).Coord() for v in t])
        if np.ptp(np.linalg.norm(np.cross(z, points - origin), axis=1)) <= eps:
            raise ValueError("cannot revolve a profile of constant height and radius")
    xy, w, knots = _turn(angle)
    poles = (profile.poles + (xy[:, 0, None, None] - 1) * radial + xy[:, 1, None, None] * tangent)
    # Each orbit shares the same denominator. Multiplying by the profile
    # weights leaves its rational basis exactly unchanged on every meridian.
    weights = np.broadcast_to(w[:, None], poles.shape[:2])
    if profile.weights is not None:
        weights = weights * profile.weights
    return Surface(poles, 2, profile.degree, vperiodic=profile.periodic,
                   uknots=knots, vknots=profile.knots, weights=weights)


def fit_curve(points, n_poles=None, closed=False, degree=3, fair=0.02, params=None):
    """A C2 curve near `points` (an ordered polyline, 2D or 3D): least
    squares with a bending penalty `fair` (relative), so pencil wobble is
    smoothed out rather than followed. Closed curves come out periodic."""
    _occ()
    P = np.asarray(points, float)
    dim = P.shape[1]
    if dim == 2:
        P = np.column_stack([P, np.zeros(len(P))])
    n = int(n_poles or max(degree + 1, min(len(P) // 3, 40)))
    t = chord_params(P, closed) if params is None else np.asarray(params, float)
    B = basis(n, degree, closed, t)
    D = _second_difference(n, closed)
    lam = fair * len(P) / n
    A = B.T @ B + lam * D.T @ D
    C = np.linalg.solve(A + 1e-12 * np.eye(n), B.T @ P)
    c = Curve(C, degree, closed)
    c.dim = dim
    c.fit_error = float(np.linalg.norm(B @ C - P, axis=1).max())
    return c


def spline(points, closed=False, degree=3):
    """A curve through every point (as many poles as points)."""
    P = np.asarray(points, float)
    if len(P) <= degree:
        raise ValueError("spline: need more points than the degree")
    return fit_curve(P, n_poles=len(P), closed=closed, degree=degree, fair=0.0)


# ---- surfaces ---------------------------------------------------------------

@lru_cache(maxsize=64)
def _surface_knots(n, degree, periodic, knots):
    """Validate one axis layout, including for renderers without OCCT."""
    t = _validated_knots(knots, n, degree, periodic)
    uniform = knots is None or np.array_equal(t, _flat_knots(n, degree, periodic))
    return t, uniform


@lru_cache(maxsize=64)
def _surface_occ_knots(n, degree, periodic, knots):
    """Build kernel arrays only when building geometry. OCCT copies them."""
    k, m = _knots(n, degree, periodic) if knots is None or periodic else np.unique(knots, return_counts=True)
    return _arr1(k), _arr1(m, "int")


@lru_cache(maxsize=1)
def _grid_quotient_kernel():
    """Fuse the rational third-order recurrence to avoid full-grid temporaries."""
    from .raster import njit

    @njit(error_model="numpy", cache=True)
    def quotient(data, out=None):
        """Dehomogenize a complete third-order jet in place or into separate XYZ arrays."""
        # Each grid stores one derivative of (W P, W), channels first.
        # Preserve the general Leibniz subtraction order for nearly cancelling terms.
        P, V, VV, VVV, U, UV, UVV, UU, UUV, UUU = data
        # Inspection keeps the inputs for NumPy's diagnostics if a result
        # is non-finite. In-place grid evaluation leaves the weights intact.
        dst, dv, dvv, dvvv, du, duv, duvv, duu, duuv, duuu = data if out is None else out
        for c in range(P.shape[0]-1):
            for k in range(P.shape[1]):
                w, wu, wv = P[-1, k], U[-1, k], V[-1, k]
                wuu, wuv, wvv = UU[-1, k], UV[-1, k], VV[-1, k]
                p = P[c, k] / w
                v = (V[c, k] - p*wv) / w
                vv = (VV[c, k] - v*(2*wv) - p*wvv) / w
                u = (U[c, k] - p*wu) / w
                uv = (UV[c, k] - u*wv - v*wu - p*wuv) / w
                uu = (UU[c, k] - u*(2*wu) - p*wuu) / w
                dst[c, k], dv[c, k], dvv[c, k] = p, v, vv
                du[c, k], duv[c, k], duu[c, k] = u, uv, uu
                dvvv[c, k] = (VVV[c, k] - vv*(3*wv) - v*(3*wvv) - p*VVV[-1, k]) / w
                duvv[c, k] = (UVV[c, k] - uv*(2*wv) - u*wvv - vv*wu - v*(2*wuv) - p*UVV[-1, k]) / w
                duuv[c, k] = (UUV[c, k] - uu*wv - uv*(2*wu) - u*(2*wuv) - v*wuu - p*UUV[-1, k]) / w
                duuu[c, k] = (UUU[c, k] - uu*(3*wu) - u*(3*wuu) - p*UUU[-1, k]) / w

    # Use the vectorized recurrence when compilation is unavailable or disabled.
    return quotient if hasattr(quotient, "py_func") else None


class Surface:
    """A tensor-product B-spline or NURBS. Poles (nu,nv,3) are Cartesian.
    Optional positive weights have shape (nu,nv). Give full knot vectors
    including repetitions, clamped at 0 and 1, or omit for uniform knots.
    Periodic directions use the uniform basis. Checked against OpenCascade
    jets and exact circles, including after homogeneous knot insertion."""

    def __init__(self, poles, udeg=3, vdeg=3, uperiodic=False, vperiodic=False, *,
                 uknots=None, vknots=None, weights=None):
        self._init_net(poles, udeg, vdeg, uperiodic, vperiodic, uknots, vknots, weights)
        self.geom = self._build()

    def _init_net(self, poles, udeg, vdeg, uperiodic, vperiodic, uknots, vknots, weights):
        # Stable summation order even when a sparse solve returned column-major poles.
        self.poles = np.ascontiguousarray(poles, float)
        if self.poles.ndim != 3 or self.poles.shape[-1] != 3 or not np.isfinite(self.poles).all():
            raise ValueError("expected a finite rectangular grid of [x, y, z] poles")
        self.udeg, self.vdeg = int(udeg), int(vdeg)
        if (self.udeg, self.vdeg) != (udeg, vdeg):
            raise ValueError("surface degrees must be integers")
        self.uperiodic, self.vperiodic = bool(uperiodic), bool(vperiodic)
        nu, nv = self.poles.shape[:2]
        def axis(n, degree, periodic, knots):
            if knots is not None:
                t = np.asarray(knots, float)
                if t.ndim != 1:
                    raise ValueError("expected a one-dimensional knot vector")
                knots = tuple(t)
            return _surface_knots(n, degree, periodic, knots)

        tu, uu = axis(nu, self.udeg, self.uperiodic, uknots)
        tv, uv = axis(nv, self.vdeg, self.vperiodic, vknots)
        self.uknots, self.vknots = tu.copy(), tv.copy()
        self.uniform = uu and uv
        self.weights = _validated_weights(weights, (nu, nv))
        self.fit = {}

    @classmethod
    def from_geom(cls, g):
        """Copy an open clamped Geom_BSplineSurface, normalizing its UV domains.
        Face trimming is a separate operation (see stepedit.to_surface)."""
        from OCP.Geom import Geom_BSplineSurface
        if not isinstance(g, Geom_BSplineSurface) or g.IsUPeriodic() or g.IsVPeriodic():
            raise ValueError("expected a nonperiodic B-spline surface")

        def normalized(seq):
            t = np.array([seq.Value(i) for i in range(seq.Lower(), seq.Upper() + 1)])
            if t[0] == 0 and t[-1] == 1:
                return t, None
            t = (t - t[0]) / (t[-1] - t[0])
            return t, np.unique(t)

        nu, nv = g.NbUPoles(), g.NbVPoles()
        u, v = range(1, nu + 1), range(1, nv + 1)
        pole = g.Pole
        poles = np.fromiter((pole(i, j).Coord() for i in u for j in v), (float, 3), nu*nv).reshape(nu, nv, 3)
        weights = None
        if g.IsURational() or g.IsVRational():
            weight = g.Weight
            weights = np.fromiter((weight(i, j) for i in u for j in v), float, nu*nv).reshape(nu, nv)
        tu, ku = normalized(g.UKnotSequence())
        tv, kv = normalized(g.VKnotSequence())
        # SetUKnots/SetVKnots cannot change multiplicities. Rebuild if
        # normalization rounded distinct knots together, or for a custom builder.
        if (cls is not Surface or (ku is not None and len(ku) != g.NbUKnots())
                or (kv is not None and len(kv) != g.NbVKnots())):
            return cls(poles, g.UDegree(), g.VDegree(), uknots=tu, vknots=tv, weights=weights)
        # Validate as usual, then copy the kernel net instead of sending
        # every pole and weight back through Python.
        out = cls.__new__(cls)
        out._init_net(poles, g.UDegree(), g.VDegree(), False, False, tu, tv, weights)
        out.geom = g.Copy()
        if ku is not None:
            out.geom.SetUKnots(_arr1(ku))
        if kv is not None:
            out.geom.SetVKnots(_arr1(kv))
        return out

    def _build(self):
        from OCP.Geom import Geom_BSplineSurface
        from OCP.gp import gp_Pnt
        from OCP.OCP.collections import Array2_gp_Pnt, Array2_double
        nu, nv, _ = self.poles.shape
        ku, mu = _surface_occ_knots(nu, self.udeg, self.uperiodic, None if self.uniform else tuple(self.uknots))
        kv, mv = _surface_occ_knots(nv, self.vdeg, self.vperiodic, None if self.uniform else tuple(self.vknots))
        a = Array2_gp_Pnt(1, nu, 1, nv)
        w = Array2_double(1, nu, 1, nv) if self.weights is not None else None
        for i, row in enumerate(self.poles):
            for j, point in enumerate(row.tolist()):
                a.SetValue(i + 1, j + 1, gp_Pnt(*point))
                if w is not None:
                    w.SetValue(i + 1, j + 1, float(self.weights[i, j]))
        args = (a,) if w is None else (a, w)
        return Geom_BSplineSurface(*args, ku, kv, mu, mv,
                                   self.udeg, self.vdeg, self.uperiodic, self.vperiodic)

    def with_poles(self, poles):
        """Replace only the Cartesian control net. Keep the parameterization."""
        out = Surface(poles, self.udeg, self.vdeg, self.uperiodic, self.vperiodic,
                      uknots=self.uknots, vknots=self.vknots, weights=self.weights)
        return self._copy_ranges(out)

    def _copy_ranges(self, out):
        for key in ("x_range", "z_range"):
            if hasattr(self, key):
                setattr(out, key, getattr(self, key))
        return out

    def insert_knots(self, u=(), v=()):
        """Return the same open surface with extra interior knots (repeats add multiplicity)."""
        if self.uperiodic or self.vperiodic:
            raise ValueError("knot insertion requires an open surface")
        g = self.geom.Copy()
        for t, p, extra, insert in ((self.uknots, self.udeg, u, g.InsertUKnots),
                                   (self.vknots, self.vdeg, v, g.InsertVKnots)):
            extra = np.atleast_1d(np.asarray(extra, float))
            if extra.size:
                if extra.ndim != 1 or not ((0 < extra) & (extra < 1)).all():
                    raise ValueError("insert knots strictly inside (0,1)")
                _validated_knots(np.sort(np.r_[t, extra]), len(t) - p - 1 + len(extra), p, False)
                k, m = np.unique(extra, return_counts=True)
                insert(_arr1(k), _arr1(m, "int"), 0.0, True)
        out = Surface.from_geom(g)
        if (len(out.uknots) != len(self.uknots) + np.size(u) or
                len(out.vknots) != len(self.vknots) + np.size(v)):
            raise ValueError("OpenCascade could not resolve all requested knots")
        return self._copy_ranges(out)

    def _expanded_net(self):
        """One pole and optional weight per basis function of the full
        knots. Periodic bases past the last span wrap onto the first poles."""
        if not (self.uperiodic or self.vperiodic):
            return self.poles, self.weights
        pad = [(0, self.udeg if self.uperiodic else 0), (0, self.vdeg if self.vperiodic else 0)]
        w = None if self.weights is None else np.pad(self.weights, pad, mode="wrap")
        return np.pad(self.poles, [*pad, (0, 0)], mode="wrap"), w

    def _axis(self, axis):
        if axis == "u":
            return self.uknots, self.udeg, self.uperiodic
        if axis == "v":
            return self.vknots, self.vdeg, self.vperiodic
        raise ValueError("axis must be 'u' or 'v'")

    def breaks(self, axis):
        return np.unique(np.clip(self._axis(axis)[0], 0, 1))

    def greville(self, axis):
        knots, p, periodic = self._axis(axis)
        if periodic:
            raise ValueError("expected an open axis")
        return np.convolve(knots[1:-1], np.ones(p) / p, mode="valid")

    def _basis(self, axis, t, d):
        knots, p, periodic = self._axis(axis)
        if self.uniform:
            return basis(self.poles.shape[0 if axis == "u" else 1], p, periodic, t, d)
        return _axis_basis(knots, p, periodic, t, d)

    def _evaluate(self, u, v, du, dv, grid, rows, *, values=None):
        # Differentiate W R = B w by Leibniz. R is either every control
        # coefficient (sparse, for editing) or its contraction with the
        # poles or other per-pole channels in the same Cartesian basis.
        if any(not isinstance(d, (int, np.integer)) or d < 0 for d in (du, dv)):
            raise ValueError("derivative orders must be nonnegative integers")
        u, v = (np.atleast_1d(np.asarray(x, float)) for x in (u, v))
        if not grid:
            u, v = (x.ravel() for x in np.broadcast_arrays(u, v))
        rational = self.weights is not None
        Bu = {a: self._basis("u", u, a) for a in (range(du + 1) if rational else [du])}
        Bv = {b: self._basis("v", v, b) for b in (range(dv + 1) if rational else [dv])}
        return self._partials(Bu, Bv, grid, rows, values=values)[du, dv]

    def _partials(self, Bu, Bv, grid=True, rows=False, *, values=None, order=None, include_lower=False,
                  planes_out=None):
        """Contract basis derivatives for one total order or through a given order.

        With order set, include_lower also returns the lower orders.
        For rational grids these are already needed by the quotient rule.
        For dense grids, planes_out can supply disjoint channel-first
        buffers keyed by derivative, including a final plane for weights.
        """
        from math import comb
        quotient = None
        rational = self.weights is not None
        if rows:
            from scipy import sparse
            Bu = {a: sparse.csr_matrix(x) for a, x in Bu.items()}
            Bv = {b: sparse.csr_matrix(x) for b, x in Bv.items()}

            def scale_rows(op, factors):
                # Keep the quotient recurrence in CSR. Each derivative can
                # have different support at a knot or after cancellation.
                data = op.data * np.repeat(factors.ravel(), np.diff(op.indptr))
                return sparse.csr_matrix((data, op.indices, op.indptr), shape=op.shape)
        else:
            P = self.poles if values is None else values
            if rational and (not grid or order is None):
                w = self.weights[..., None]
                P = np.concatenate((P * w, w), axis=2)
            if grid:
                planes = P.transpose(2, 0, 1)
                if rational and order is not None:
                    # Weight directly in the layout consumed by both
                    # contractions, avoiding two full copies of the net.
                    weighted = np.empty((len(planes)+1, *self.weights.shape),
                                        dtype=np.result_type(planes, self.weights))
                    np.multiply(planes, self.weights, out=weighted[:-1])
                    weighted[-1] = self.weights
                    planes = weighted
                elif order is not None:
                    # Multi-channel grid solves reuse each plane across
                    # many partials. Pack it once before the products.
                    planes = np.ascontiguousarray(planes)
                # The kernel consumes a complete triangular set in insertion
                # order, with the same number of sites in every grid.
                if (rational and order == 3 and planes.dtype == np.float64
                        and tuple(Bu) == tuple(Bv) == (0, 1, 2, 3)
                        and all(type(x) is np.ndarray and x.ndim == 2 and x.dtype == np.float64
                                and x.shape == basis[0].shape for basis in (Bu, Bv) for x in basis.values())
                        and set(np.geterr().values()) <= {"warn", "ignore"}):
                    quotient = _grid_quotient_kernel()
        W, R = {}, {}
        for a, A in Bu.items():
            if grid and not rows:
                contracted = A @ planes
            for b, B in Bv.items():
                if order is not None:
                    if a+b > order or (a+b < order and not (rational or include_lower)):
                        continue
                if rows:
                    x = _rowkron(A, B)
                    if not rational:
                        R[a, b] = x
                        continue
                    # _rowkron owns its entries. Apply the column weights
                    # before coalescing any repeated indices, as in multiply.
                    x.data = x.data * self.weights.ravel()[x.indices]
                    x.sum_duplicates()
                    W[a, b] = np.asarray(x.sum(axis=1))
                else:
                    # Contract one direction first for grids, so cost grows
                    # with the sum and not the product of the pole counts.
                    if grid:
                        out = None if planes_out is None else planes_out.get((a, b))
                        x = np.matmul(contracted, B.T, out=out)
                        if quotient is not None:
                            R[a, b] = x
                            continue
                        # Dense grid products have shape (channels, u, v).
                        # Expose the view directly on each small probe grid.
                        x = x.transpose(1, 2, 0) if x.ndim == 3 else np.moveaxis(x, 0, -1)
                    else:
                        x = np.einsum("ai,ijc,aj->ac", A, P, B)
                    if not rational:
                        R[a, b] = x
                        continue
                    W[a, b], x = x[..., -1:], x[..., :-1]
                # The dense numerator is a fresh contraction, disjoint from
                # its last (weight) channel. Accumulate directly into it.
                for i in range(a + 1):
                    for j in range(0 if i else 1, b + 1):
                        factor = comb(a, i) * comb(b, j) * W[i, j]
                        r = R[a - i, b - j]
                        if rows:
                            x = x - scale_rows(r, factor)
                        else:
                            x -= r * factor
                if rows:
                    R[a, b] = scale_rows(x, 1 / W[0, 0])
                else:
                    x /= W[0, 0]
                    R[a, b] = x
        if quotient is not None:
            quotient(tuple(x.reshape(len(planes), -1) for x in R.values()))
            R = {key: x[:-1].transpose(1, 2, 0) for key, x in R.items()}
        if order is not None and not include_lower:
            return {key: value for key, value in R.items() if sum(key) == order}
        return R

    def rows(self, u, v, du=0, dv=0):
        """CSR operator on flattened Cartesian poles, one row per (u,v) pair."""
        return self._evaluate(u, v, du, dv, False, True)

    def derivative(self, u, v, du=0, dv=0, grid=True):
        """Partial derivative, on a tensor grid or at paired parameters."""
        return self._evaluate(u, v, du, dv, grid, False)

    def __call__(self, u, v, grid=True):
        return self.derivative(u, v, grid=grid)

    def quadrature(self, axis):
        """Nodes and weights of the fairness integral along one axis.
        Double the polynomial rule for a varying rational denominator."""
        _, degree, _ = self._axis(axis)
        order = (degree + 1) * (2 if self.weights is not None else 1)
        return _quadrature(self.breaks(axis), order)

    def _axis_gram(self, axis, d):
        t, p, periodic = self._axis(axis)
        return _gram(len(t) - 1 - p * (2 if periodic else 1), p, periodic, d, d, t)

    def gram(self, du, dv):
        """Integral of products of basis derivatives on the knot cells.

        Polynomial products separate exactly by axis. Rational products
        couple both parameters, so integrate the quotient derivatives
        directly, in batches. Quadrature here approximates the energy,
        never the geometry or the bound on pole displacement.
        """
        from scipy import sparse
        if self.weights is None:
            return sparse.kron(self._axis_gram("u", du), self._axis_gram("v", dv), format="csr")

        u, wu = self.quadrature("u")
        v, wv = self.quadrature("v")
        n = self.poles.size // 3
        G = sparse.csr_matrix((n, n))
        for start in range(0, u.size * v.size, 4096):
            i, j = np.divmod(np.arange(start, min(start + 4096, u.size * v.size)), v.size)
            B = self.rows(u[i], v[j], du, dv)
            G = G + B.T @ sparse.diags(wu[i] * wv[j]) @ B
        return G.tocsr()

    def _polynomial_energy(self, terms):
        """Combine tensor products on their common index set before building CSR."""
        from scipy import sparse

        def entries(axis, orders):
            # Different derivatives can have different zeros. Keep each
            # pair of poles that interacts in at least one term.
            grams = {d: self._axis_gram(axis, d).toarray() for d in set(orders)}
            mask = np.logical_or.reduce(list(grams.values()))
            i, j = np.nonzero(mask)
            return i, j, {d: g[mask] for d, g in grams.items()}

        ur, uc, U = entries("u", (a for a, _, _ in terms))
        vr, vc, V = entries("v", (b for _, b, _ in terms))
        data = np.zeros((len(ur), len(vr)))
        for a, b, c in terms:
            data += c * np.outer(U[a], V[b])

        nu, nv = self.poles.shape[:2]
        row = nv * ur[:, None] + vr
        col = nv * uc[:, None] + vc
        E = sparse.csr_matrix((data.ravel(), (row.ravel(), col.ravel())), shape=(nu * nv, nu * nv))
        E.eliminate_zeros()  # unused combinations and exact cancellations
        return E

    def energy(self, energy="bending", su=1.0, sv=1.0):
        """Fairness quadratic form in the Cartesian poles with knots and weights fixed."""
        n = self.poles.size // 3
        # The packed product has at most n² float64 entries. Keep the
        # sparse path for wider types and for coupled rational bases.
        if (self.weights is None and n * n * self.poles.itemsize <= _BASIS_CACHE_MAX_ENTRY
                and np.result_type(float, su, sv) == np.float64):
            energy = _energy_weights(energy)
            terms = list(_energy_terms(energy, su, sv))
            if terms and all(np.isfinite(c) for _, _, c in terms):
                return self._polynomial_energy(terms)
        return _fairness_matrix(self.gram, n, energy, su, sv)

    def grid(self, nu=60, nv=60):
        u = np.linspace(0, 1, nu, endpoint=not self.uperiodic)
        v = np.linspace(0, 1, nv, endpoint=not self.vperiodic)
        return u, v, self(u, v)

    def face(self, tol=1e-6):
        return face(self, tol)


@lru_cache(maxsize=16)
def _panel_quadratics(samples, poles, degree, knots):
    """Discrete orthogonal quadratics on a uniform grid and their exact
    B-spline pole coordinates. Checked on a dense interpolating crown."""
    t = np.linspace(-1., 1., samples)
    mean_square = np.mean(t * t)
    modes = np.stack([np.ones_like(t), t, t * t - mean_square])
    # The pole coordinates for t and t² average the interior knots
    # of each basis function and their pairwise products. This avoids
    # inverting an ill-conditioned collocation matrix near the ends.
    k = _flat_knots(poles, degree, False) if knots is None else np.asarray(knots)
    window = np.lib.stride_tricks.sliding_window_view(2 * k[1:-1] - 1, degree)
    linear = window.mean(axis=1)
    square = (degree * linear**2 - (window**2).mean(axis=1)) / (degree - 1)
    net = np.column_stack([np.ones_like(linear), linear, square - mean_square])
    return modes / np.sum(modes**2, axis=1, keepdims=True), net


def _panel_base(X, nu, nv, degree, knots):
    """Project onto the six total-degree ≤ 2 modes of a sampled panel."""
    u, U = _panel_quadratics(len(X), nu, degree, knots[0])
    v, V = _panel_quadratics(X.shape[1], nv, degree, knots[1])
    C = u @ (X - X[0, 0]).transpose(2, 0, 1) @ v.T
    C[:, 1, 2] = C[:, 2, 1:] = 0.
    return (U @ C @ V.T).transpose(1, 2, 0) + X[0, 0]


def _fair_to_rms(X, Bu, Bv, u, v, up, vp, degree, energy, tolerance, lengths=None, *,
                 knots=(None, None), max_deviation=None):
    """Minimum integrated energy at a given grid RMS. The residual grows
    monotonically with the multiplier of E (discrepancy principle). Remove
    the zero-energy polynomial first so strong fairing cannot shrink a
    panel towards the origin. Checked on a quadratic with known scatter."""
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("rms_tolerance must be positive and finite")
    if energy not in ("bending", "jerk"):
        raise ValueError("rms_tolerance requires bending or jerk energy")
    if any(np.linalg.matrix_rank(B) < B.shape[1] for B in (Bu, Bv)):
        raise ValueError("rms_tolerance needs independent samples for every pole in each direction")

    if lengths is not None and degree == 3:  # fit_panel's uniform open cubic grid
        mu, nu = Bu.shape
        mv, nv = Bv.shape
        base = _panel_base(X.reshape(mu, mv, 3), nu, nv, degree, knots)
        diff = Bu @ base.transpose(2, 0, 1) @ Bv.T - X.T.reshape(3, mu, mv)
        if np.linalg.norm(diff) <= np.sqrt(len(X)) * tolerance and (
                max_deviation is None or np.linalg.norm(diff, axis=0).max() <= max_deviation):
            return base.reshape(-1, 3)
        return _rms_solve(X, base.reshape(-1, 3), Bu, Bv, up, vp, degree, energy, tolerance, lengths, knots, max_deviation)

    # The kernel consists of affine maps for bending, quadratics for
    # jerk. A periodic polynomial can only be constant on that axis.
    a, b = np.meshgrid(u, v, indexing="ij")
    order = 2 if energy == "jerk" else 1
    D = np.column_stack([(a**i * b**j).ravel() for i in range(order + 1)
                         for j in range(order + 1 - i) if not (up and i or vp and j)])
    trend = D @ np.linalg.lstsq(D, X, rcond=None)[0]

    def project(L, data, M):
        return np.einsum("ia,abk,jb->ijk", L, data.reshape(L.shape[1], M.shape[1], 3),
                         M, optimize=True).reshape(-1, 3)

    base = project(np.linalg.pinv(Bu), trend, np.linalg.pinv(Bv))
    Y = X - trend
    budget = len(X) * tolerance**2
    if np.sum(Y**2) <= budget and (max_deviation is None or np.linalg.norm(Y, axis=1).max() <= max_deviation):
        if up or vp:
            raise ValueError("rms_tolerance allows the periodic surface to collapse")
        return base

    nu, nv = Bu.shape[1], Bv.shape[1]
    if lengths is not None or (nu * nv)**2 * X.itemsize > _BASIS_CACHE_MAX_ENTRY:
        # Keep large nets sparse. Uniform cubics reuse the packed bands
        # even when their measured spans differ.
        return _rms_solve(X, base, Bu, Bv, up, vp, degree, energy, tolerance, lengths, knots, max_deviation)

    # Diagonalize once per layout. The eigenvectors are orthonormal
    # in the sample metric A. The increase in squared residual is the
    # squared change in coefficients (Pythagoras).
    from scipy.linalg import eigh
    key = ("modes", Bu.shape, Bv.shape, u.tobytes(), v.tobytes(), up, vp, degree, energy)
    if key not in _BASIS_CACHE:
        A = np.kron(Bu.T @ Bu, Bv.T @ Bv)
        E = _energy(nu, nv, degree, degree, up, vp, energy).toarray()
        E *= np.trace(A) / np.trace(E)
        values, modes = eigh(E, A)
        values[:D.shape[1]] = 0  # known polynomial kernel
        _BASIS_CACHE[key] = values, modes
    values, modes = _BASIS_CACHE[key]
    coeff = modes.T @ project(Bu.T, Y, Bv.T)
    floor = np.sum((project(Bu, modes @ coeff, Bv) - Y)**2)

    def trial(weight):
        candidate = coeff / (1 + weight * values[:, None])
        return candidate, np.sqrt((floor + np.sum((candidate - coeff)**2)) / len(X))

    return base + modes @ _rms_limit(trial, tolerance, nu, nv)


def _limit_peak(at, hi, best, peak, limit):
    """Back off smoothing to a measured feasible point without changing
    the basis. RMS decreases towards zero weight. Peak error need not be
    monotone, so require a feasible least-squares endpoint when backing
    off, and retain only evaluated, feasible candidates."""
    from scipy.optimize import brentq

    if peak(best) <= limit:
        return best
    best = at(0.)
    initial_peak = peak(best)
    if initial_peak > limit:
        raise ValueError(f"least-squares peak {initial_peak:.6g} exceeds max_deviation {limit:g}")

    def excess(weight):
        nonlocal best
        candidate = at(weight)
        miss = peak(candidate) - limit
        if miss <= 0:
            best = candidate
        return miss

    brentq(excess, 0., hi, xtol=np.finfo(float).tiny, rtol=1e-10)
    return best


def _rms_solve(Y, base, Bu, Bv, up, vp, degree, energy, tolerance, lengths, knots, max_deviation):
    """Banded or sparse normal equations for a layout without cached modes."""
    from scipy import sparse
    from scipy.linalg import solveh_banded
    from scipy.sparse.linalg import splu

    nu, nv = Bu.shape[1], Bv.shape[1]

    def apply(U, V, values):
        xyz = values.reshape(U.shape[1], V.shape[1], 3).transpose(2, 0, 1)
        return ((U @ xyz) @ V.T).transpose(1, 2, 0).reshape(-1, 3)

    def peak(poles):
        return np.linalg.norm(apply(Bu, Bv, poles) - Y, axis=1).max()

    residual = Y - apply(Bu, Bv, base)
    if lengths is not None and degree == 3 and max(nu, nv) <= 20:
        # fit_panel supplies physical lengths and a uniform open cubic layout.
        A, terms = _panel_bands(len(Bu), len(Bv), nu, nv)
        E = _fairness_matrix(lambda a, b: terms[a, b], nu * nv, energy, *lengths, packed=True)
        E *= A[0].mean() / E[0].mean()

        rhs = apply(Bu.T, Bv.T, residual)

        def panel_trial(weight):
            poles = base + solveh_banded(A + weight * E, rhs, lower=True)
            return poles, np.linalg.norm(apply(Bu, Bv, poles) - Y) / np.sqrt(len(Y))

        return _rms_limit(panel_trial, tolerance, nu, nv, peak, max_deviation)

    quintic_panel = lengths is not None and degree == 5
    lengths = lengths or (1., 1.)
    A, rhs = _grid_normal(Bu, Bv, residual.reshape(len(Bu), len(Bv), 3))
    E = _energy(nu, nv, degree, degree, up, vp, energy, *lengths, knots=knots).tocsc()
    E *= A.diagonal().mean() / E.diagonal().mean()

    # On open axes only degree + 1 consecutive functions overlap.
    # Pack the lower band once for the repeated Cholesky solves.
    width = degree * (nv + 1)

    def band(matrix):
        lower = sparse.tril(matrix, format="coo")
        ab = np.zeros((width + 1, matrix.shape[0]))
        ab[lower.row - lower.col, lower.col] = lower.data
        return ab

    banded = not (up or vp) and width <= 64
    if banded:
        A, E = band(A), band(E)

    def trial(weight):
        if weight == 0. and quintic_panel:
            # The unregularized tensor system can be numerically singular
            # even with a full-rank basis along each axis.
            delta = apply(np.linalg.pinv(Bu), np.linalg.pinv(Bv), residual)
        else:
            matrix = A + weight * E
            delta = solveh_banded(matrix, rhs, lower=True) if banded else splu(matrix).solve(rhs)
        candidate = base + delta
        return candidate, np.linalg.norm(apply(Bu, Bv, candidate) - Y) / np.sqrt(len(Y))

    return _rms_limit(trial, tolerance, nu, nv, peak, max_deviation, quintic_panel=quintic_panel)


def _rms_limit(trial, tolerance, nu, nv, peak=None, max_deviation=None, *, quintic_panel=False):
    """Bracket the largest admissible weight, keeping the feasible side."""
    from scipy.optimize import brentq

    trial = lru_cache(maxsize=2)(trial)  # Brent rechecks both bracket endpoints
    best_weight = 0.
    best, minimum = trial(0.)
    if minimum > tolerance:
        label = "minimum RMS" if quintic_panel else "best RMS"
        raise ValueError(f"{label} {minimum:.6g} exceeds {tolerance:g} with {nu} x {nv} poles")

    def residual(weight):
        nonlocal best, best_weight
        candidate, rms = trial(weight)
        if rms <= tolerance:
            best, best_weight = candidate, weight
        return rms - tolerance

    lo, hi = 0., 1.
    while residual(hi) < 0:
        # The limiting quadratic may already meet RMS while missing the
        # peak. In that case RMS alone has no root at any finite weight.
        if max_deviation is not None and peak(best) > max_deviation:
            return _limit_peak(lambda w: trial(w)[0], hi, best, peak, max_deviation)
        lo, hi = hi, 16 * hi
        if hi > 1 / np.finfo(float).eps:
            raise ValueError("cannot resolve the RMS budget near the polynomial fit")
    brentq(residual, lo, hi, xtol=np.finfo(float).tiny, rtol=4 * np.finfo(float).eps if quintic_panel else 1e-7)
    if max_deviation is not None:
        return _limit_peak(lambda w: trial(w)[0], best_weight, best, peak, max_deviation)
    return best


def _grid_normal(Bu, Bv, X):
    """Normal equations of the tensor grid, without forming a row per sample."""
    from scipy import sparse

    def gram(B):
        if B.shape[1] ** 2 * B.itemsize > _BASIS_CACHE_MAX_ENTRY:
            B = sparse.csr_matrix(B)
        return sparse.csr_matrix(B.T @ B)

    A = sparse.kron(gram(Bu), gram(Bv), format="csc")
    b = (Bu.T @ X.transpose(2, 0, 1) @ Bv).transpose(1, 2, 0).reshape(-1, 3)
    return A, b


def fit_surface(points, poles=(16, 16), uperiodic=False, vperiodic=False, degree=3, fair=1e-5,
                u=None, v=None, energy="bending", *, tolerance=None, rms_tolerance=None):
    """One C2 B-spline surface near a grid of points `points` (mu, mv, 3)
    (rows along u, columns along v; a periodic direction does not repeat
    its first row). `fair` (relative to the data) weighs the fairness
    energy (`energy`: "bending", "jerk" or weights of both, see `_energy`)
    against the points: 0 follows them as closely as the poles allow, more
    smooths. The fit's deviation is in `.fit`.

    With `rms_tolerance` in mm, keep the pole count fixed and minimize
    bending or jerk within the grid RMS budget. This overrides `fair`
    and cannot be combined with the adaptive maximum-error fit.

    With `tolerance` in mm, use an open grid with `u` and `v` increasing
    strictly from 0 to 1. Here `poles` sets upper limits. Start with one
    span each way, adding simple knots where they reduce squared error
    most per pole. Once the maximum miss fits, smooth up to `fair` within
    the budget. Check `.fit["withinTolerance"]` for the result at the grid
    samples. On a miss the best measured fit is returned with that flag
    false. Checked on a C2 shoulder with a known off-centre knot."""
    X = np.asarray(points, float)
    mu, mv, _ = X.shape
    nu, nv = int(poles[0]), int(poles[1])
    u = np.linspace(0, 1, mu, endpoint=not uperiodic) if u is None else np.asarray(u, float)
    v = np.linspace(0, 1, mv, endpoint=not vperiodic) if v is None else np.asarray(v, float)
    if tolerance is not None:
        if rms_tolerance is not None:
            raise ValueError("choose either tolerance or rms_tolerance")
        if uperiodic or vperiodic:
            raise ValueError("adaptive fitting requires an open grid")
        return _adaptive_surface(X, (nu, nv), degree, float(fair), u, v, energy, float(tolerance))
    if X.shape[2] != 3 or not mu or not mv or not np.isfinite(X).all():
        raise ValueError("expected a nonempty finite grid of 3D points")
    if u.shape != (mu,) or v.shape != (mv,) or not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise ValueError("expected one finite parameter per grid row and column")
    if not isinstance(degree, (int, np.integer)) or not 1 <= degree <= 25 or min(nu, nv) <= degree:
        raise ValueError("need degree 1..25 and more poles than the degree on both axes")
    if rms_tolerance is None and (not np.isfinite(fair) or fair < 0):
        raise ValueError("need finite nonnegative fair")
    Bu, Bv = basis(nu, degree, uperiodic, u), basis(nv, degree, vperiodic, v)
    if rms_tolerance is not None:
        if degree < (3 if energy == "jerk" else 2):
            raise ValueError("degree too low for the requested fairness energy")
        P = _fair_to_rms(X.reshape(-1, 3), Bu, Bv, u, v, uperiodic, vperiodic,
                         degree, energy, float(rms_tolerance)).reshape(nu, nv, 3)
    elif fair == 0:
        _energy_weights(energy)
        # The singular values of Bu (x) Bv are the pairwise products.
        # Keep _solve_sparse's ridge, including for undersampled grids,
        # without constructing the grid-by-poles matrix or its Gramian.
        Uu, su, Vu = np.linalg.svd(Bu, full_matrices=False)
        Uv, sv, Vv = np.linalg.svd(Bv, full_matrices=False)
        sigma = np.outer(su, sv)
        ridge = _SOLVE_RIDGE * np.sum(sigma ** 2) / (nu * nv)
        # Suppress roundoff in null directions (e.g. repeated parameters).
        sigma[sigma <= sigma[0, 0] * np.finfo(float).eps * max(mu, mv, nu, nv)] = 0
        Y = Uu.T @ X.transpose(2, 0, 1) @ Uv
        P = np.moveaxis(Vu.T @ (Y * (sigma / (sigma ** 2 + ridge))) @ Vv, 0, -1)
    else:
        A, b = _grid_normal(Bu, Bv, X)
        E = _energy(nu, nv, degree, degree, uperiodic, vperiodic, energy)
        P = _solve_normal(A + (fair * mu * mv) * E, b).reshape(nu, nv, 3)
    s = Surface(P, degree, degree, uperiodic, vperiodic)
    d = np.linalg.norm(s(u, v) - X, axis=-1)
    s.fit = {"maxDeviation": float(d.max()), "meanDeviation": float(d.mean()),
             "rmsDeviation": float(np.sqrt(np.mean(d**2))), "poles": [nu, nv]}
    if rms_tolerance is not None:
        s.fit.update(rmsTolerance=float(rms_tolerance), energy=energy)
    return s


def _knot_basis(t, degree, knots):
    """Orthogonal factorization of the sample basis on one axis."""
    from scipy.interpolate import BSpline
    B = BSpline.design_matrix(t, knots, degree).toarray()
    return np.linalg.qr(B)


def _truncated_powers(t, degree, sites):
    # Either half truncated power gives the same direction modulo a
    # polynomial. Use the shorter half to reduce cancellation.
    return np.maximum((t[:, None] - sites) * np.where(sites < 0.5, -1, 1), 0) ** degree


def _power_products(t, k, degree, data):
    """Inner products of every (k - t)_+^degree with the columns of data.

    Only samples before k contribute. Prefix sums of t^j times each
    column give all the products via the binomial theorem without a
    sample-by-candidate matrix. Both t and k are increasing.
    """
    from math import comb
    end = np.searchsorted(t, k) - 1
    w = data[:end[-1] + 1]
    x = t[:len(w), None]
    result = w.cumsum(axis=0)[end]
    for j in range(1, degree + 1):
        w = w * x
        result *= k[:, None]
        result += ((-1)**j * comb(degree, j)) * w.cumsum(axis=0)[end]
    return result


def _knot_contenders(t, degree, sites, Q, residual):
    """Screen long axes in linear time for a fixed degree and pole budget.
    Mirror the second half to sum from the same end as _truncated_powers.
    """
    m, n = len(sites), Q.shape[1]
    data = np.column_stack((Q, residual.transpose(1, 0, 2).reshape(len(t), -1)))
    products = np.empty((m, data.shape[1]))
    norm2 = np.empty(m)
    scale = np.minimum(sites, 1 - sites)
    for idx, x, rows in ((np.flatnonzero(sites < .5), t, data),
                         (np.flatnonzero(sites >= .5)[::-1], 1 - t[::-1], data[::-1])):
        if idx.size:
            products[idx] = _power_products(x, scale[idx], degree, rows)
            norm2[idx] = _power_products(x, scale[idx], 2 * degree, np.ones((len(x), 1)))[:, 0]
    # h perpendicular to the current space is H - Q (Q' H). Compute
    # ||h||^2 and ||h' residual|| from the inner products alone.
    coefficients = products[:, :n]
    d2 = norm2 - np.einsum("ij,ij->i", coefficients, coefficients)
    score = np.linalg.norm(products[:, n:] - coefficients @ (Q.T @ data[:, n:]), axis=1)

    # Cancellation is worst near existing knots. Estimate roundoff from
    # the absolute sum of binomial terms (k + t)^p <= (2k)^p per sample
    # and the accumulation length. Re-score overlapping gain intervals
    # and all unresolved denominators by direct orthogonal projection.
    bound = (2 * scale)**degree * np.sqrt(len(t))
    eps = np.finfo(float).eps * (len(t) + 2 * degree)
    e2 = eps * bound**2
    e1 = eps * bound * np.linalg.norm(residual)
    lower = np.divide(np.maximum(score - e1, 0)**2, d2 + e2, where=d2 > e2, out=np.zeros_like(d2))
    return np.flatnonzero((score + e1)**2 >= lower.max() * (d2 - e2))


def _knot_gain(t, degree, candidates, H, Q, residual):
    """Adding a simple knot k adds just (t-k)_+^degree to the spline space.
    Project it off the old space and normalise it. The residual along that
    direction gives the exact least-squares gain without a refit per knot."""
    # Reuse cached powers on short grids. Screen through quintic only,
    # and only if the moments have fewer columns than the dense powers.
    idx = None
    columns = Q.shape[1] + residual.shape[0] * residual.shape[2]
    if H is None and degree <= 5 and len(candidates) > columns:
        idx = _knot_contenders(t, degree, candidates, Q, residual)
        candidates = candidates[idx]
    # Bound scratch space on long, narrow grids.
    step = max(1, _BASIS_CACHE_MAX_ENTRY // t.nbytes)
    best = (-1.0, None)
    for start in range(0, len(candidates), step):
        h = H if H is not None else _truncated_powers(t, degree, candidates[start:start + step])
        h = h - Q @ (Q.T @ h)
        scores = h.T @ residual
        d2 = np.einsum("ij,ij->j", h, h)
        gains = np.einsum("cij,cij->i", scores, scores) / np.maximum(d2, np.finfo(float).tiny)
        i = gains.argmax()
        if gains[i] > best[0]:
            best = gains[i], (start + i if idx is None else idx[start + i])
    return best


def _fit_smoother(s, Ru, Rv, rhs, samples, energy):
    """Return the pole solve as a function of smoothing strength.

    QR has already reduced the data to one row per pole. For small open
    polynomial nets the entire normal matrix fits in the basis scratch
    budget. Assemble it once, using the same span integrals and ridge
    as Surface.energy and _solve_sparse. Keep large nets sparse.
    """
    n = len(rhs)
    if n * n * rhs.itemsize > _BASIS_CACHE_MAX_ENTRY:
        A, b = _grid_normal(Ru, Rv, rhs.reshape(len(Ru), len(Rv), 3))
        E = s.energy(energy) * samples
        return lambda w: _solve_normal(A + w * E, b)

    data = np.kron(Ru.T @ Ru, Rv.T @ Rv)
    target = np.kron(Ru.T, Rv.T) @ rhs
    penalty = np.zeros_like(data)
    rules = {axis: s.quadrature(axis) for axis in ("u", "v")}
    grams = {}

    def gram(axis, d):
        if (axis, d) not in grams:
            x, wt = rules[axis]
            B = s._basis(axis, x, d)
            grams[axis, d] = B.T @ (wt[:, None] * B)
        return grams[axis, d]

    for a, b, c in _energy_terms(energy, 1., 1.):
        penalty += c * np.kron(gram("u", a), gram("v", b))
    penalty *= samples
    for matrix in (data, penalty):
        matrix.flat[::n + 1] += _SOLVE_RIDGE * matrix.diagonal().mean()
    return lambda w: np.linalg.solve(data + w * penalty, target)


def _adaptive_surface(X, budget, degree, fair, u, v, energy, tolerance):
    from scipy.optimize import brentq

    if not (np.isfinite(tolerance) and tolerance > 0 and np.isfinite(fair) and fair >= 0):
        raise ValueError("need finite positive tolerance and nonnegative fair")
    if X.shape[2] != 3 or not np.isfinite(X).all():
        raise ValueError("expected a finite grid of 3D points")
    if not isinstance(degree, (int, np.integer)) or not 1 <= degree <= 25 or min(*budget, *X.shape[:2]) <= degree:
        raise ValueError("need degree 1..25 and more samples and poles than the degree on both axes")
    for t, n in zip((u, v), X.shape):
        if t.shape != (n,) or t[0] != 0 or t[-1] != 1 or not np.all(np.diff(t) > 0):
            raise ValueError("adaptive grid parameters must increase strictly from 0 to 1")

    centre = X.mean(axis=(0, 1))
    Y = X - centre
    knots = [_flat_knots(degree + 1, degree, False) for _ in range(2)]
    # Any subset of the interpolation knots (averages of consecutive
    # interior parameters) gives independent columns on the samples.
    sites = []
    for t, limit in zip((u, v), budget):
        if min(len(t), limit) == degree + 1:
            sites.append(np.empty(0))
        else:
            k = np.lib.stride_tricks.sliding_window_view(t[1:-1], degree).mean(axis=1)
            sites.append(np.unique(k[(k > 0) & (k < 1)]))
    powers = [_truncated_powers(t, degree, k) if t.nbytes * len(k) <= _BASIS_CACHE_MAX_ENTRY else None
              for t, k in zip((u, v), sites)]
    factors = [_knot_basis(t, degree, k) for t, k in zip((u, v), knots)]
    coords = np.ascontiguousarray(Y.transpose(2, 0, 1))
    lowest, selected = np.inf, None
    while True:
        # Orthogonal projection onto the tensor-product space gives the
        # residual directly. Defer the pole solves and OpenCascade build.
        a, b = factors[0][0], factors[1][0]
        error = coords - a @ (a.T @ coords @ b) @ b.T
        peak = np.sqrt(np.einsum("cij,cij->ij", error, error).max())
        if selected is None or peak < lowest:
            lowest, selected = peak, (tuple(knots), tuple(factors))
        active = [i for i in (0, 1) if factors[i][0].shape[1] < budget[i] and sites[i].size]
        if peak <= tolerance or not active:
            # Check the true miss before accepting a borderline projection.
            # Roundoff is amplified on ill-conditioned parameter grids.
            (ku, kv), ((Qu, Ru), (Qv, Rv)) = selected
            P = (np.linalg.solve(Ru, Qu.T) @ coords @ np.linalg.solve(Rv, Qv.T).T).transpose(1, 2, 0)
            trial = Surface(P + centre, degree, degree, uknots=ku, vknots=kv)
            lowest = np.linalg.norm(X - trial(u, v), axis=2).max()
            if lowest <= tolerance or not active:
                peak, s = lowest, trial
                break
        gains = []
        # A new row of poles can only fix the part of the residual in the
        # existing column space of the other axis (and conversely).
        for axis in active:
            t, basis, other = (u, a, b) if axis == 0 else (v, b, a)
            residual = error.swapaxes(1, axis + 1) @ other
            gain, index = _knot_gain(t, degree, sites[axis], powers[axis], basis, residual)
            gains.append((gain / other.shape[1], axis, index))
        _, axis, index = max(gains)
        knots[axis] = np.sort(np.append(knots[axis], sites[axis][index]))
        sites[axis] = np.delete(sites[axis], index)
        if powers[axis] is not None:
            powers[axis] = np.delete(powers[axis], index, axis=1)
        factors[axis] = _knot_basis((u, v)[axis], degree, knots[axis])

    weight = 0.0
    if fair and peak <= tolerance:
        rhs = (Qu.T @ coords @ Qv).transpose(1, 2, 0).reshape(-1, 3)
        solve = _fit_smoother(s, Ru, Rv, rhs, len(u) * len(v), energy)
        accepted = None
        # Use the evaluator's exact arithmetic at the tolerance boundary.
        Bu, Bv = s._basis("u", u, 0), s._basis("v", v, 0)

        def excess(w):
            nonlocal accepted, weight
            if w == 0:
                return peak - tolerance
            poles = np.ascontiguousarray(solve(w).reshape(P.shape) + centre)
            # Only the poles change in this search. Reuse the two bases
            # and construct an OpenCascade surface once for the winner.
            delta = (Bu @ poles.transpose(2, 0, 1)) @ Bv.T - X.transpose(2, 0, 1)
            miss = np.linalg.norm(delta, axis=0).max() - tolerance
            # Keep only measured feasible trials. The largest miss need
            # not increase monotonically with smoothing.
            if miss <= 0 and w > weight:
                accepted, weight = poles, float(w)
            return miss

        if excess(fair) > 0:
            brentq(excess, 0.0, fair)
        if accepted is not None:
            s = s.with_poles(accepted)
    d = np.linalg.norm(s(u, v) - X, axis=2)
    s.fit = {"maxDeviation": float(d.max()), "meanDeviation": float(d.mean()),
             "rmsDeviation": float(np.sqrt(np.mean(d**2))), "poles": list(s.poles.shape[:2]),
             "tolerance": tolerance, "withinTolerance": bool(d.max() <= tolerance), "fair": weight}
    return s


@lru_cache(maxsize=8)
def _panel_bands(mu, mv, nu, nv):
    """Lower bands of the sample Gram matrix and the four jerk terms.

    Only four consecutive cubics overlap per axis. Each nonzero in the
    tensor product is the product of two 1D entries. Cache just the
    layout-dependent terms so spans and RMS budgets can change freely.
    """
    Bu = basis(nu, 3, False, np.linspace(0, 1, mu))
    Bv = basis(nv, 3, False, np.linspace(0, 1, mv))
    width = 3 * nv + 3
    offset, col = np.indices((width + 1, nu * nv))
    row = col + offset
    keep = (row < nu * nv) & (np.abs(row % nv - col % nv) <= 3)
    i, j = row[keep], col[keep]

    def pack(U, V):
        out = np.zeros(keep.shape)
        out[keep] = U[i // nv, j // nv] * V[i % nv, j % nv]
        return out

    terms = {(a, 3-a): pack(_gram(nu, 3, False, a, a).toarray(),
                            _gram(nv, 3, False, 3-a, 3-a).toarray()) for a in range(4)}
    return pack(Bu.T @ Bu, Bv.T @ Bv), terms


def _panel_axis(samples, poles, seams):
    """A quintic knot sequence with a double knot at each shared sample."""
    seams = np.asarray(seams)
    if seams.ndim != 1 or (seams.size and seams.dtype.kind not in "iu"):
        raise ValueError("seams must be interior row or column indices")
    if not isinstance(poles, (int, np.integer)) or poles < 6:
        raise ValueError("need 6 to sample-count poles per patch")
    return _panel_layout(samples, poles, tuple(seams))


@lru_cache(maxsize=16)
def _panel_layout(samples, poles, seams):
    """Only sample indices, no measurements, enter the knot sequence."""
    indices = np.array((0, *seams, samples - 1), dtype=int)
    if (np.diff(indices) < poles - 1).any():
        raise ValueError("need 6 to sample-count poles per patch, with seams in increasing order")
    cuts = indices / (samples - 1)
    # Joined quintics lose four independent rows at a seam. A double
    # knot is exactly C3, so this retains every remaining degree of freedom.
    spans = [np.linspace(a, b, poles - 4)[1:-1] for a, b in zip(cuts, cuts[1:])]
    knots = np.sort(np.r_[np.zeros(6), np.concatenate(spans), np.repeat(cuts[1:-1], 2), np.ones(6)])
    return cuts, knots


@lru_cache(maxsize=16)
def _panel_extraction(knots, cuts):
    """Knot insertion is linear in the poles. Apply it to the identity
    once per small layout to get the extraction matrix for every row."""
    from scipy.interpolate import BSpline
    spline = BSpline(knots, np.eye(len(knots) - 6), 5)
    for t in cuts:
        spline = spline.insert_knot(t, 3)
    return spline.c


def fit_panel_grid(points, rms_tolerance, *, u_seams=(), v_seams=(), poles=(8, 8),
                   max_deviation=None, peak_method="backoff", peak_samples=None,
                   peak_triangles=None, triangle_precision=None, refine_stripes=False,
                   refine_stripe_peaks=False):
    """Fit one grid of uniformly spaced samples as a network of C3 patches.

    Seams are increasing interior row (u) and column (v) indices. Each seam
    sample enters the global RMS budget once. `max_deviation` caps the
    miss at every sample before splitting. `poles` is the net size per
    patch. Return (whole, patches), with patches[i][j] normalized to [0,1]
    in each direction. Check the whole for ripple across seams and sew
    the pieces to check the joins. Large networks use a sparse solve.
    Assumes one smooth skin with no designed creases or missing samples.
    With max_deviation, 'backoff' reduces smoothing globally. 'project'
    corrects individual violations in the fairing metric and can preserve
    smoother regions. 'fair' solves for smoothing and point constraints
    together on modest nets. Optional peak_samples are (u, v, x, y, z)
    rows in the whole panel's parameterization. Use 'fair' for general
    measurements or 'project' for extra heights on a regular XY scan.

    With 'project', supply peak_triangles indexing peak_samples and a
    positive triangle_precision below max_deviation to bound the full
    XYZ miss between samples. UV and XYZ interpolate affinely across
    each supplied triangle. The caller supplies coverage. If the initial
    fit fails the bound, retries reserve triangle_precision from the peak
    budget on all samples. The fit report keeps the original probe
    statistics and records added constraints in triangleWitnessUV.
    maxDeviation includes the trianglePeak upper bound. Check the split
    faces and grade the joins separately.

    With peak_triangles, refine_stripes=True tries one reflection-line
    refinement of the whole height net before splitting. Keep the original
    fit unless integrated curvature variation and both sampled stripe
    rates (direction and log spacing viewed along Z) decrease within
    the original grid RMS and deviation limits. Individual lights and
    local peaks may worsen. Inspect fit["stripeRefinement"] for the
    outcome and check the exported faces under other lights.

    With refine_stripes, refine_stripe_peaks=True tries a second step
    after an accepted first step on a shallow graph. The derivative
    control nets must bound the slope below one throughout. Require
    both worst rates over all light angles to decrease on each patch's
    knot-aligned sample grid, including shared edges. Keep the same
    integrated and deviation checks. Peaks between stations and under
    individual lights can worsen.
    Inspect fit["stripePeakRefinement"] for skipped, fallback or accepted.
    After an accepted step, try to remove extra curvature turns seen
    only by bracketing a reversal. A successful correction records
    fit["stripeCombRepair"] = "accepted" and must again lower both peak
    rates on every patch while preserving the same checks.

    Once the curvature walk is clear in both directions, try one local
    correction. Include samples that would stop the step and lights
    that would set new maxima. Keep it only if both peak rates drop
    again on every patch and on the combined outer perimeter at the
    same knot-aligned stations. The integrated rates must fall and
    the error and comb checks must pass. Inspect
    fit.get("stripePeakCorrection") for "accepted".

    After that correction, try one more step with the same checks.
    Require integrated stripe direction and log-spacing variation to
    fall separately on each of the four outer sides as well. Success
    records fit["stripeRimCorrection"] = "accepted".

    Finally try to lower both perimeter maxima separately at every
    whole degree of strip orientation. Keep all preceding checks.
    Repeat the uniform curvature walks between the two panel grades
    at knot-aligned transverse stations in both directions.
    Success records fit["stripeLightCorrection"] = "accepted".
    Maxima between these lights or stations can still rise.
    """
    X = np.asarray(points, float)
    if X.ndim != 3 or X.shape[-1] != 3:
        raise ValueError("expected a finite (mu, mv, 3) grid")
    u, ku = _panel_axis(X.shape[0], poles[0], u_seams)
    v, kv = _panel_axis(X.shape[1], poles[1], v_seams)
    shape = len(ku) - 6, len(kv) - 6
    if not isinstance(refine_stripes, (bool, np.bool_)) or (refine_stripes and peak_triangles is None):
        raise ValueError("refine_stripes must be boolean and requires peak_triangles when enabled")
    if not isinstance(refine_stripe_peaks, (bool, np.bool_)) or (refine_stripe_peaks and not refine_stripes):
        raise ValueError("refine_stripe_peaks must be boolean and requires refine_stripes when enabled")
    probe_rows = None
    if peak_triangles is not None or triangle_precision is not None:
        from . import panelerror
        if peak_method != "project" or peak_samples is None or peak_triangles is None:
            raise ValueError("peak_triangles require peak_method='project' and peak_samples")
        panelerror._check_precision(triangle_precision, max_deviation)
        # Only the new contacts change between solves. Keep even a scan
        # too large for the shared basis cache local to this grid.
        peak_samples = _panel_samples(peak_samples)
        probe_rows = _height_rows(X, ku, kv, peak_samples, indexed=True)
    whole = _quintic_panel(X, rms_tolerance, shape, ku, kv, max_deviation,
                            peak_method=peak_method, peak_samples=peak_samples, probe_rows=probe_rows)
    if peak_triangles is not None:
        faces = panelerror._indices(peak_triangles, len(peak_samples))
        used, inverse = np.unique(faces.ravel(), return_inverse=True)
        vertices, faces = peak_samples[used], inverse.reshape(faces.shape)
        witnesses = np.empty((0, 5))
        gap = triangle_precision / 2
        target = max_deviation - triangle_precision
        # Check the original fit first. On correction reserve half the
        # interval for subdivision and half for independent STEP readback.
        retries = shape[0] * shape[1]
        for attempt in range(retries + 1):
            check, hits = panelerror._grid_peak(whole, vertices, faces, gap, target)
            if check["upper"] <= (max_deviation - gap if attempt else max_deviation):
                whole.fit.update(trianglePeak=check, triangleWitnessUV=witnesses[:, :2].tolist(),
                                 maxDeviation=max(whole.fit["maxDeviation"], check["upper"]))
                break
            if attempt == retries:
                raise ValueError("could not resolve the peak over the supplied triangles")
            # Shared edges can supply the same contact from both sides.
            # A first failure may need only a tighter vertex limit.
            # Subsequent failures must add at least one new constraint.
            additions = sorted(set(map(tuple, hits)) - set(map(tuple, witnesses)))
            if attempt and not additions:
                raise ValueError("cannot resolve a triangle violation at this coordinate scale")
            if additions:
                witnesses = np.vstack((witnesses, additions))
            # Refit from the original grid so old contacts can release.
            whole = _quintic_panel(X, rms_tolerance, shape, ku, kv, target, peak_method="project",
                                    peak_samples=peak_samples, probe_rows=probe_rows, witnesses=witnesses)
        if refine_stripes:
            from .highlight import _refine_grid
            if refine_stripe_peaks:
                whole.fit["stripePeakRefinement"] = "skipped"
            whole = _refine_grid(X, whole, peak_samples, probe_rows, witnesses, vertices, faces,
                                 max_deviation, triangle_precision,
                                 peak_regions=(u, v) if refine_stripe_peaks else None)
    _record_peak(whole, max_deviation)
    # Insert knots to full internal multiplicity without refitting. The
    # resulting adjacent control nets overlap by their common boundary.
    from scipy.interpolate import BSpline
    if hasattr(BSpline, "insert_knot"):  # SciPy >= 1.13
        # Each pole row is a single vector-valued spline coefficient.
        # Insert in both directions without a round trip through CAD.
        net = whole.poles
        for cuts, knots in ((u, ku), (v, kv)):
            if len(cuts) > 2:
                n = len(net)
                if n * (n + 3 * (len(cuts) - 2)) * net.itemsize <= _BASIS_CACHE_MAX_ENTRY:
                    E = _panel_extraction(tuple(knots), tuple(cuts[1:-1]))
                    net = (E @ net.reshape(n, -1)).reshape(len(E), *net.shape[1:])
                else:
                    spline = BSpline(knots, net, 5)
                    for t in cuts[1:-1]:
                        spline = spline.insert_knot(t, 3)
                    net = spline.c
            net = net.swapaxes(0, 1)
    else:
        net = whole.insert_knots(u=np.repeat(u[1:-1], 3), v=np.repeat(v[1:-1], 3)).poles
    nu, nv = poles
    patches = []
    for i in range(len(u) - 1):
        row = []
        for j in range(len(v) - 1):
            a, b = i * (nu - 1), j * (nv - 1)
            row.append(Surface(net[a:a+nu, b:b+nv].copy(), 5, 5))
        patches.append(row)
    return whole, patches


@lru_cache(maxsize=4)
def _quintic_blocks(mu, mv, ku, kv):
    """Sample-orthonormal basis and jerk terms per reflection block.

    Reversal preserves each derivative Gram matrix on a symmetric knot
    sequence. All even and odd combinations are retained, regardless of
    the shape of the data. A non-symmetric axis uses one full block.
    Only the layout is cached, never the data or its physical lengths.
    """
    from itertools import product
    from scipy.linalg import solve_triangular

    def axis(m, knots):
        k = np.asarray(knots)
        n = len(k) - 6
        B = _axis_basis(k, 5, False, np.linspace(0, 1, m))
        grams = [_gram(n, 5, False, a, a, k).toarray() for a in range(4)]
        eye = np.eye(n)
        groups = [eye]
        if np.max(abs(k + k[::-1] - 1)) <= np.finfo(float).eps:
            groups = [(eye + eye[::-1])[:, :(n+1)//2], (eye - eye[::-1])[:, :n//2]]
        for Q in groups:
            # B Q R^-1 has orthonormal columns. Factor each axis once
            # so each aspect ratio needs only an ordinary eigensolve.
            R = np.linalg.qr(B @ Q, mode="r")
            T = solve_triangular(R.T, Q.T, lower=True).T
            yield T, [T.T @ G @ T for G in grams]

    return [(np.kron(U, V), {(a, 3-a): np.kron(Gu[a], Gv[3-a]) for a in range(4)})
            for (U, Gu), (V, Gv) in product(axis(mu, ku), axis(mv, kv))]


_PANEL_LAYOUTS = 8


@lru_cache(maxsize=_PANEL_LAYOUTS)
def _quintic_modes(mu, mv, lengths, ku, kv):
    """Reuse the eigensystem for different budgets on the same panel.
    Uniform sample counts and knots determine the sample metric. Include
    the physical lengths, never the measured coordinates or fitted poles."""
    weights = list(_energy_terms("jerk", *lengths))
    values, modes = [], []
    for Q, terms in _quintic_blocks(mu, mv, ku, kv):
        w, M = np.linalg.eigh(sum(c * terms[a, b] for a, b, c in weights))
        values.append(w)
        modes.append(Q @ M)
    w = np.concatenate(values)
    order = np.argsort(w)
    return w[order], np.hstack(modes)[:, order]


def _record_peak(s, max_deviation):
    if max_deviation is not None:
        if not (s.fit["maxDeviation"] <= max_deviation and s.fit["rmsDeviation"] <= s.fit["rmsTolerance"]):
            raise ValueError("cannot resolve both error bounds at this coordinate scale")
        s.fit["maxDeviationLimit"] = float(max_deviation)
    return s


def _check_peak(max_deviation):
    if max_deviation is not None and (not np.isfinite(max_deviation) or max_deviation <= 0):
        raise ValueError("max_deviation must be positive and finite")


_PROBE_CACHE = OrderedDict()
_PROBE_LOCK = Lock()


def _probe_basis(knots, parameters):
    """Reuse either axis independently of measured heights and the other axis."""
    from scipy.interpolate import BSpline

    key = knots, parameters
    with _PROBE_LOCK:
        if key in _PROBE_CACHE:
            _PROBE_CACHE.move_to_end(key)
            return _PROBE_CACHE[key]

    # Build outside the lock. Another fit may have populated this axis.
    basis = BSpline(knots, np.eye(len(knots) - 6), 5)(np.frombuffer(parameters))
    with _PROBE_LOCK:
        basis = _PROBE_CACHE.setdefault(key, basis)
        _PROBE_CACHE.move_to_end(key)
        # Allow both axes of each panel while retaining the matrix budget
        # of one full-sized table per layout. Keys use one float per row.
        size = sum(b.nbytes for b in _PROBE_CACHE.values())
        while len(_PROBE_CACHE) > 2 * _PANEL_LAYOUTS or size > _PANEL_LAYOUTS * _BASIS_CACHE_MAX_ENTRY:
            size -= _PROBE_CACHE.popitem(last=False)[1].nbytes
    return basis


class _IndexedProbeBasis:
    """Gather just the requested rows of a repeated scan axis, in probe order."""

    def __init__(self, basis, indices):
        self.basis = basis
        self.indices = indices
        self.shape = (len(indices), basis.shape[1])
        self.dtype = basis.dtype

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, rows):
        return self.basis.take(self.indices[rows], axis=0)


def _panel_samples(peak_samples):
    samples = np.asarray(peak_samples, float)
    if (samples.ndim != 2 or samples.shape[1] != 5 or not len(samples) or not np.isfinite(samples).all()
            or (samples[:, :2] < 0).any() or (samples[:, :2] > 1).any()):
        raise ValueError("expected finite peak_samples rows (u, v, x, y, z) with u, v in [0, 1]")
    return samples


class _AppendedProbeBasis:
    """Scan a fixed basis and new contacts as one, copying only a crossing block."""

    def __init__(self, fixed, contacts):
        self.fixed, self.contacts = fixed, contacts
        self.shape = (len(fixed) + len(contacts), fixed.shape[1])
        self.dtype = fixed.dtype

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, rows):
        # Projection requests contiguous blocks or sorted active indices.
        n = len(self.fixed)
        if isinstance(rows, slice):
            start, stop, _ = rows.indices(len(self))
            if stop <= n:
                return self.fixed[rows]
            if start >= n:
                return self.contacts[start-n:stop-n]
            return np.concatenate((self.fixed[start:], self.contacts[:stop-n]))
        split = rows.searchsorted(n)
        if split == len(rows):
            return self.fixed[rows]
        return np.concatenate((self.fixed[rows[:split]], self.contacts[rows[split:]-n]))


def _height_rows(X, ku, kv, samples, *, indexed=False, cache=True):
    """On a rectangular height scan the XY coordinates are affine in UV."""
    from scipy.interpolate import BSpline

    def probe_axis(knots, t):
        n = len(knots) - 6
        capacity = _BASIS_CACHE_MAX_ENTRY // (n * t.itemsize)
        if not cache:
            return BSpline(knots, np.eye(n), 5)(t)
        if len(t) <= capacity:
            return _probe_basis(tuple(knots), t.tobytes())
        if indexed and capacity:
            # A subset with too many distinct coordinates already rules
            # out a cached basis. Avoid sorting an entire scattered scan.
            stride = len(t) // (capacity + 1)
            sites = np.unique(t[::stride])
            if stride > 1 and len(sites) <= capacity:
                sites = np.unique(t)
            # Index only exact repeats, and only if the table plus its
            # row indices is smaller than the original dense matrix.
            size = sites.nbytes * n + len(t) * np.dtype(np.intp).itemsize
            if len(sites) <= capacity and size < t.nbytes * n:
                table = _probe_basis(tuple(knots), sites.tobytes())
                return _IndexedProbeBasis(table, np.searchsorted(sites, t))
        return BSpline(knots, np.eye(n), 5)(t)

    lo, hi = X[0, 0, :2], X[-1, -1, :2]
    for axis, n in enumerate(X.shape[:2]):
        xy = np.linspace(lo[axis], hi[axis], n)
        reference = xy[:, None] if axis == 0 else xy[None, :]
        tol = 64 * np.finfo(float).eps * np.max(np.abs(xy))
        if lo[axis] == hi[axis] or np.max(np.abs(X[:, :, axis] - reference)) > tol:
            raise ValueError("height probes require a uniform rectangular XY grid")
        expected = lo[axis] + (hi[axis] - lo[axis]) * samples[:, axis]
        if np.max(np.abs(expected - samples[:, axis+2])) > tol:
            raise ValueError("peak_samples XY must match their grid parameters with 'project'")
    return probe_axis(ku, samples[:, 0]), probe_axis(kv, samples[:, 1])


def _height_constraints(X, tu, tv, samples, fixed, witnesses):
    heights = samples[:, 4]
    if witnesses is None or not len(witnesses):
        return fixed, heights
    # Transient contacts must not evict reusable probe axes.
    contacts = _height_rows(X, tu, tv, witnesses, cache=False)
    rows = tuple(map(_AppendedProbeBasis, fixed, contacts))
    return rows, np.concatenate((heights, witnesses[:, 4]))


def _height_peak(P, extra, targets, start=0):
    # Verify all three coordinates even though the solver moves only Z.
    # Budget both bases, three U @ P products, XYZ targets and errors.
    U, W = extra
    block = _probe_block_size((U.shape[1] + 4 * W.shape[1] + 6) * P.itemsize)
    net = P.transpose(2, 0, 1)
    rectangle = _probe_rectangle(U, W, block) if not start and len(targets) >= 2*block else None
    if rectangle is not None:
        first, end, height, u, v = rectangle
        # Apply the padded basis to all three coordinates with the
        # usual block shape. Only complete blocks can share its rows.
        end = min(end, len(targets))
        product = (u @ net)[:, :height]
        width = len(v)
        del rectangle, u
    else:
        first = end = 0
    peak = 0.
    for rows in _probe_blocks(len(targets), block):
        if rows.stop <= end and first <= rows.start and rows.stop - rows.start == block:
            # A full block may start partway along a grid row. Evaluate
            # the enclosing rows and compare only this block's targets.
            lo, skip = divmod(rows.start - first, width)
            hi = (rows.stop - first + width - 1) // width
            # Keep each coordinate contiguous across the probe rows.
            points = np.einsum('kij,lj->kil', product[:, lo:hi], v)
            delta = points.reshape(3, -1).T[skip:skip+block]
        else:
            # Keep crossing blocks, short tails and appended contacts
            # in the same groups as a fully scattered scan.
            indices = slice(start + rows.start, start + min(rows.stop, len(targets)))
            delta = np.einsum('kij,ij->ik', U[indices] @ net, W[indices])
        delta -= targets[rows, 2:]
        peak = np.maximum(peak, np.linalg.norm(delta, axis=1).max())
    return peak


class _HeightActiveSet:
    """Active constraints for repeated projections on one height grid.

    Keep the grid basis, existing probe rows and each mode matrix fixed.
    New witnesses may be appended. Pass a new matrix when changing modes.
    The weights and free net can change on every call.
    """

    def __init__(self):
        self.modes = self.rows = self.signs = self.projected = None
        self.probe_axes = self.rectangle = None


def _probe_block_size(row_bytes):
    # Align successive blocks alike and leave room to absorb a lone tail.
    capacity = max(2, int(_BASIS_CACHE_MAX_ENTRY // row_bytes) - 1)
    return 1 << (capacity.bit_length() - 1)


def _probe_blocks(count, block):
    start = 0
    while start < count:
        stop = start + block
        if stop == count - 1:  # A single-row GEMV can round differently.
            stop += 1
        yield slice(start, stop)
        start = stop


def _probe_rectangle(U, W, block, *, warm=None):
    """Find a row-major grid at either end of the fixed probes, in scan order."""
    if isinstance(U, _AppendedProbeBasis):
        U, W = U.fixed, W.fixed
    if not (isinstance(U, _IndexedProbeBasis) and isinstance(W, _IndexedProbeBasis)):
        return None
    if len(U) < 2 * block:
        return None
    # Only the fixed indexed axes and the product shape determine the
    # layout. Remember failed searches too, but keep the padded basis
    # local to this projection. Contacts and targets can change on retry.
    key = U, W, block
    if warm is not None and warm.probe_axes == key:
        layout = warm.rectangle
    else:
        layout = _find_probe_rectangle(U, W, block)
        if warm is not None:
            warm.probe_axes, warm.rectangle = key, layout
    if layout is None:
        return None
    first, height, width = layout
    end = first + height * width
    # Match the ordinary block shape. Shortening U @ z can
    # change the BLAS kernel and the rounding at a tight limit.
    basis = np.zeros((block, U.shape[1]), dtype=U.dtype)
    basis[:height] = U[first:end:width]
    return first, end, height, basis, W[first:first+width]


def _find_probe_rectangle(U, W, block):
    for step in (1, -1):
        u, w = U.indices[::step], W.indices[::step]
        # The first constant U run suggests a width. No change in
        # the first block plus one returns zero and rules out this end.
        width = int(np.argmax(u[:block+1] != u[0]))
        if width < 2:
            continue
        # Bound the axis products by one block and each comparison by
        # the matrix budget. Only exact index matches can share a row.
        height = min(block, len(u) // width, _BASIS_CACHE_MAX_ENTRY // width)
        a, b = (t[:height*width].reshape(height, width) for t in (u, w))
        good = np.all(a == a[:, :1], axis=1) & np.all(b == b[:1], axis=1)
        if not good.all():
            height = int(np.argmin(good))
        # A single full block already costs one matrix product.
        if height * width >= 2 * block:
            first = 0 if step == 1 else len(u) - height * width
            return first, height, width
    return None


def _probe_heights(z, U, W, block, rectangle, out):
    """Write one height per probe, preserving the original block reductions."""
    if rectangle is not None:
        first, end, height, u, v = rectangle
        # Keep the same inner dot product and one result per probe.
        np.einsum('ij,kj->ik', (u @ z)[:height], v, out=out[first:end].reshape(height, len(v)))
    for rows in _probe_blocks(len(out), block):
        # Keep crossing and partial blocks in their original shape,
        # including any appended contacts.
        if (rectangle is not None and first <= rows.start and rows.stop <= end
                and rows.stop - rows.start == block):
            continue
        np.einsum('ij,ij->i', U[rows] @ z, W[rows], out=out[rows])


def _limit_heights(grid, Bu, Bv, probes, U, W, P, modes, keep, peak, *, warm=None, first_batch=None):
    """Project the heights into slabs using only active point constraints.

    XY is reproduced by the affine part of the spline. Each bound is
    therefore linear in the height poles. Evaluate all rows in factored
    form. Build the dual system only for active rows and violations.

    For append-only probes with the grid, P, modes, keep and peak fixed,
    pass an empty list as first_batch and reuse it across calls. Use warm
    instead when the free net or the weights can change.
    """
    from scipy.linalg import solve_triangular
    from scipy.optimize import nnls

    # Keep the two basis slices, U @ z, targets and errors together.
    block = _probe_block_size((U.shape[1] + 2 * W.shape[1] + 2) * P.itemsize)
    rectangle = _probe_rectangle(U, W, block, warm=warm)

    def residual(z, *, predicting=False):
        a = (Bu @ z @ Bv.T - grid).ravel()
        # A grid violation already rules out the free net. The predicted
        # first batch is independent of which probes violate the limit.
        # Always scan every probe before accepting a net.
        if predicting and np.any(np.abs(a) > peak):
            return a
        if len(probes) <= block:
            b = np.einsum('ij,ij->i', U[:] @ z, W[:]) - probes
            return np.concatenate((a, b))
        # Preserve global row order for the active-set selection.
        error = np.empty(a.size + len(probes), dtype=np.result_type(a, U, W, z, probes))
        error[:a.size] = a
        b = error[a.size:]
        _probe_heights(z, U, W, block, rectangle, b)
        b -= probes
        return error

    reuse = warm is not None and warm.modes is modes
    start = error = residual(P, predicting=reuse)
    Z = P
    active = np.empty(0, dtype=int)
    target = peak * (1 - np.sqrt(np.finfo(float).eps))
    for iteration in range(P.size + 1):
        new = np.flatnonzero(np.abs(error) > peak)
        if len(new) == 0:
            # A single cold batch already costs the minimum. Only start
            # predicting after a projection needed more than one batch.
            if warm is not None and (iteration > 1 or (reuse and iteration)):
                warm.modes = modes
                warm.rows = active
                warm.signs = sign[alpha > 0]
                warm.projected = M if len(active) == len(M) else M[alpha > 0]
            return Z
        predicted = reuse and iteration == 0
        if predicted:
            # Solve the restricted problem with the current weights. If its
            # optimum satisfies every slab it also solves the full problem.
            # Otherwise the next batch adds the newly violated points.
            sel, sign = warm.rows, warm.signs
        else:
            # Cap work on dense scans. Check every point again after each
            # batch, retaining previous rows only for positive multipliers.
            batch = P.size // 2
            if len(new) > batch:
                new = new[np.argpartition(np.abs(error[new]), -batch)[-batch:]]
                # Partitioning can interleave grid and probe indices.
                # Match the grid-first order of U0 and V0 below.
                new.sort()
            sel = np.union1d(active, new) if len(active) else new
            sign = np.sign(error[sel])
        if iteration == 0 and first_batch and warm is None:
            # The same ordered rows and signed free errors give the same
            # first dual problem. Appending a probe can change rounding
            # in the last block, so compare the actual errors too.
            indices, initial, binding, corrected = first_batch[0]
            if np.array_equal(sel, indices) and np.array_equal(start[sel], initial):
                Z, active = corrected, binding
                error = residual(Z)  # Include every new witness.
                continue
        # Selection is sorted with grid rows first. Reuse the signed
        # projected rows while the basis and mode matrix are fixed.
        ng = sel.searchsorted(grid.size)
        k = sel[ng:] - grid.size
        if predicted:
            M = warm.projected
        else:
            i, j = np.divmod(sel[:ng], grid.shape[1])
            U0 = np.concatenate((Bu[i], U[k]))
            V0 = np.concatenate((Bv[j], W[k]))
            rows = (U0[:, :, None] * V0[:, None, :]).reshape(len(sel), -1)
            M = (rows * sign[:, None]) @ modes
        if len(start) == grid.size and len(k):
            # Only these probe values enter the dual right-hand side.
            # Use the original free net even after adding more violations.
            b = np.einsum('ij,ij->i', U[k] @ P, W[k]) - probes[k]
            initial = np.concatenate((start[sel[:ng]], b))
        else:
            initial = start[sel]
        H = (M * keep) @ M.T
        # The dual minimizes .5 a' H a - rhs' a for nonnegative a.
        # Cholesky converts that to nonnegative least squares. Damp
        # dependent rows at roundoff when probes coincide with the grid.
        H.flat[::len(H)+1] += np.finfo(float).eps * len(H) * H.diagonal().max()
        try:
            L = np.linalg.cholesky(H)
            a = solve_triangular(L, sign * initial - target, lower=True, check_finite=False)
            alpha = nnls(L.T, a)[0]
        except (np.linalg.LinAlgError, RuntimeError):
            break
        active = sel[alpha > 0]
        if len(active) > P.size:
            break
        previous = Z
        Z = P - (modes @ (keep * (alpha @ M))).reshape(P.shape)
        if not np.isfinite(Z).all() or np.array_equal(Z, previous):
            break
        if iteration == 0 and first_batch is not None and warm is None:
            if sel.nbytes + initial.nbytes + active.nbytes + Z.nbytes <= _BASIS_CACHE_MAX_ENTRY:
                first_batch[:] = [(sel, initial, active, Z)]
        error = residual(Z)
    if reuse:
        # A bad prediction (including a reversal of all active signs)
        # must not turn a feasible projection into a failed solve.
        warm.modes = None
        return _limit_heights(grid, Bu, Bv, probes, U, W, P, modes, keep, peak, warm=warm)
    return None


def _limit_peaks(X, Bu, Bv, P, inverse, peak):
    """Project a fitted net into the sample balls in its fairing metric.

    Each violation contributes a tangent plane to its 3D error ball.
    Solve only for the active multipliers. Each row factors into a pair
    of spline basis rows and the current error direction. The inverse
    normal matrix is identical in all three coordinate directions.
    """
    p0 = P.reshape(-1, 3)

    def residual(p):
        return (Bu @ p.reshape(P.shape).transpose(2, 0, 1) @ Bv.T).transpose(1, 2, 0) - X

    start = delta = residual(p0)
    poles = p0
    ids, normals, rows, responses = [], [], [], []
    # Leave room for rounding when evaluating the corrected poles.
    target = peak * (1 - np.sqrt(np.finfo(float).eps))
    for _ in range(p0.size):  # cap relinearizations by the available degrees of freedom
        sq = np.einsum('ijk,ijk->ij', delta, delta)
        i, j = np.unravel_index(sq.argmax(), sq.shape)
        if sq[i, j] <= peak**2:
            return poles.reshape(P.shape)
        normal = delta[i, j] / np.sqrt(sq[i, j])
        if (i, j) in ids:
            normals[ids.index((i, j))] = normal
        else:
            ids.append((i, j))
            normals.append(normal)
            row = np.outer(Bu[i], Bv[j]).ravel()
            rows.append(row)
            responses.append(inverse(row))
        while ids:
            n = np.asarray(normals)
            R = np.asarray(responses)
            gram = (np.asarray(rows) @ R.T) * (n @ n.T)
            rhs = np.einsum('ij,ij->i', start[tuple(zip(*ids))], n) - target
            try:
                weights = np.linalg.solve(gram, rhs)
            except np.linalg.LinAlgError:
                return None
            if weights.min() >= 0:
                break
            drop = weights.argmin()
            for active in (ids, normals, rows, responses):
                active.pop(drop)
        else:
            return None
        poles = p0 - R.T @ (weights[:, None] * n)
        delta = residual(poles)
    return None


def _peak_allowance(count, peak):
    """Starting smoothing energy in the sample metric. Estimate a typical
    normal displacement from the Gaussian maximum scale for N samples.
    Only an estimate for the initial weight. Both limits are checked in 3D.
    """
    return count * peak**2 / (2 * np.log(count))


def _correct_panel(X, Bu, Bv, rms, peak, P, inverse, least_squares, ls_inverse):
    """Apply pointwise limits. Retry in the grid metric if a projection
    uses too much RMS or the fairing metric loses rank at a quadratic.
    """
    def squared_error(p):
        d = (Bu @ p.transpose(2, 0, 1) @ Bv.T).transpose(1, 2, 0) - X
        return np.sum(d**2)

    count = len(Bu) * len(Bv)
    if squared_error(least_squares) > count * peak**2:
        raise ValueError("maximum error limit is below the minimum RMS of this panel net")
    candidate = _limit_peaks(X, Bu, Bv, P, inverse, peak)
    if candidate is None or squared_error(candidate) > count * rms**2:
        candidate = _limit_peaks(X, Bu, Bv, least_squares, ls_inverse, peak)
    if candidate is None:
        raise ValueError("could not resolve maximum error with this panel net")
    return candidate


def _sparse_peaks(X, Bu, Bv, lengths, knots, rms, peak, initial):
    """Large nets need only a sparse factorization and one solve per
    new active point. The fit and projection share the same weight."""
    from scipy.sparse.linalg import splu

    nu, nv = Bu.shape[1], Bv.shape[1]
    count = len(Bu) * len(Bv)
    offset = X.mean(axis=(0, 1))
    A, rhs = _grid_normal(Bu, Bv, X - offset)
    E = _energy(nu, nv, 5, 5, False, False, "jerk", *lengths, knots=knots).tocsc()
    E *= A.diagonal().mean() / E.diagonal().mean()

    def error(p):
        return np.linalg.norm(Bu @ p.transpose(2, 0, 1) @ Bv.T - X.transpose(2, 0, 1)) / np.sqrt(count)

    def trial(weight):
        solve = splu(A + weight * E).solve
        p = solve(rhs).reshape(nu, nv, 3) + offset
        return (p, solve), error(p)

    (ls, ls_inverse), floor = trial(0.)
    target = min(rms, np.sqrt(floor**2 + _peak_allowance(count, peak) / count))
    # A pure quadratic can lie inside even the reduced budget. Apply
    # its correction in the sample metric instead of bracketing infinity.
    if error(initial) <= target:
        P, inverse = initial, ls_inverse
    else:
        P, inverse = _rms_limit(trial, target, nu, nv)
    return _correct_panel(X, Bu, Bv, rms, peak, P, inverse, ls, ls_inverse)


def _quintic_panel(points, rms_tolerance, poles, ku=None, kv=None, max_deviation=None, *,
                    peak_method="backoff", peak_samples=None, probe_rows=None, witnesses=None):
    """Fit an open grid with minimum integrated squared third derivatives
    within a specified RMS point error (same units as points). Assumes
    evenly spaced sections in each direction. Mean section lengths set
    the aspect ratio. Small nets use a dense eigensolve.
    Checked against a sampled quadratic crown and noisy panel in test_surfacing.
    """
    from scipy.optimize import brentq

    if peak_method not in ("backoff", "project", "fair"):
        raise ValueError("peak_method must be 'backoff', 'project' or 'fair'")
    project = peak_method == "project"
    fair = max_deviation is not None and peak_method == "fair"
    _check_peak(max_deviation)
    degree = 5
    X = np.asarray(points, float)
    nu, nv = poles
    if X.ndim != 3 or X.shape[-1] != 3 or not np.isfinite(X).all():
        raise ValueError("expected a finite (mu, mv, 3) grid")
    mu, mv, _ = X.shape
    if not (degree < nu <= mu and degree < nv <= mv):
        raise ValueError("need 6 to sample-count poles per direction")
    if not np.isfinite(rms_tolerance) or rms_tolerance <= 0:
        raise ValueError("expected a positive RMS tolerance")
    lengths = [np.linalg.norm(np.diff(X, axis=i), axis=-1).sum(axis=i).mean() for i in (0, 1)]
    if min(lengths) <= 0:
        raise ValueError("collapsed panel direction")

    def axis(n, m, knots):
        t = np.linspace(0, 1, m)
        if knots is None:
            return basis(n, degree, False, t), _flat_knots(n, degree, False)
        key = ("panel", degree, m, knots.tobytes())
        if key not in _BASIS_CACHE:
            B = _axis_basis(knots, degree, False, t)
            if B.nbytes > _BASIS_CACHE_MAX_ENTRY:
                return B, knots
            if len(_BASIS_CACHE) > 256:
                _BASIS_CACHE.clear()
            _BASIS_CACHE[key] = B
        return _BASIS_CACHE[key], knots

    Bu, tu = axis(nu, mu, ku)
    Bv, tv = axis(nv, mv, kv)

    extra = None
    if peak_samples is not None:
        from scipy.interpolate import BSpline
        if not fair and not (project and max_deviation is not None):
            raise ValueError("peak_samples requires max_deviation and peak_method='fair' or 'project'")
        samples = _panel_samples(peak_samples) if probe_rows is None else peak_samples
        if project:
            if probe_rows is None:
                probe_rows = _height_rows(X, tu, tv, samples, indexed=True)
            extra, heights = _height_constraints(X, tu, tv, samples, probe_rows, witnesses)
        else:
            extra = _rowkron(BSpline.design_matrix(samples[:, 0], tu, degree),
                             BSpline.design_matrix(samples[:, 1], tv, degree))

    def extra_peak(P, targets, start=0):
        if project:
            return _height_peak(P, extra, targets, start)
        points = extra @ P.reshape(-1, 3)
        return np.linalg.norm(points - targets[:, 2:], axis=1).max()

    def grid(P):
        return np.moveaxis((Bu @ P.transpose(2, 0, 1)) @ Bv.T, 0, -1)

    def result(P, d, *, check_peak=False):
        # Use the very same scan to accept a trial and report its peak.
        grid_max = float(d.max())
        if check_peak and max_deviation is not None and not grid_max <= max_deviation:
            return None
        if extra is not None:
            additional = float(extra_peak(P, samples))
            if check_peak and not additional <= max_deviation:
                return None
            # Check added contacts even on the early quadratic return.
            # Keep their errors separate from the supplied probe statistic.
            if witnesses is not None and not extra_peak(P, witnesses, len(samples)) <= max_deviation:
                return None
        s = Surface(P, degree, degree, uknots=ku, vknots=kv)
        s.fit = dict(rmsTolerance=float(rms_tolerance), rmsDeviation=float(np.sqrt(np.mean(d**2))),
                     maxDeviation=grid_max, meanDeviation=float(d.mean()), poles=[nu, nv])
        if max_deviation is not None:
            s.fit["peakMethod"] = peak_method
        if extra is not None:
            s.fit.update(peakSampleCount=len(samples), peakSampleMax=additional,
                         gridMaxDeviation=grid_max, maxDeviation=max(additional, grid_max))
        return s

    # A quadratic has exactly zero cost, even on nonuniform networks.
    key = tuple(tu), tuple(tv)
    base = _panel_base(X, nu, nv, degree, key)
    Y = X - grid(base)
    d = np.linalg.norm(Y, axis=-1)
    base_within_rms = np.mean(d**2) <= rms_tolerance**2
    if base_within_rms:
        s = result(base, d, check_peak=True)
        if s is not None:
            return s

    # The first six modes span the quadratics (1, u, v, uu, uv, vv).
    # Use direct regularized solves for large nets or when the largest
    # jerk mode obscures the first nonzero eigenvalue in double precision.
    if (nu * nv)**2 * X.itemsize <= _BASIS_CACHE_MAX_ENTRY:
        w, V = _quintic_modes(mu, mv, tuple(lengths), *key)
    else:
        w = None
    if w is None or w[6] <= len(w) * np.finfo(float).eps * w[-1]:
        if fair:
            raise ValueError("fair peak fitting needs a well-conditioned dense panel basis, "
                             "use peak_method='project' for large networks")
        if project and extra is not None:
            raise ValueError("height probes require a well-conditioned dense panel layout")
        # For projection the first solve has no peak constraint. If the
        # zero-energy quadratic already meets RMS there is no finite
        # weight to bracket. Start the pointwise correction there.
        if project and base_within_rms:
            P = base
        else:
            P = _rms_solve(X.reshape(-1, 3), base.reshape(-1, 3), Bu, Bv, False, False, degree,
                           "jerk", rms_tolerance, lengths, (tu, tv),
                           None if project else max_deviation).reshape(nu, nv, 3)
        if project and max_deviation is not None and np.linalg.norm(grid(P) - X, axis=2).max() > max_deviation:
            P = _sparse_peaks(X, Bu, Bv, lengths, (tu, tv), rms_tolerance, max_deviation, P)
        return result(P, np.linalg.norm(grid(P) - X, axis=-1))

    rhs = (Bu.T @ Y.transpose(2, 0, 1) @ Bv).transpose(1, 2, 0)
    coeff = V.T @ rhs.reshape(-1, 3)

    def evaluate(c):
        P = (V @ c).reshape(nu, nv, 3) + base
        return P, np.linalg.norm(grid(P) - X, axis=-1)

    least_squares, d = evaluate(coeff)
    minimum = np.sum(d**2)
    budget = mu * mv * rms_tolerance**2 - minimum
    if budget < 0:
        raise ValueError(f"minimum RMS deviation {np.sqrt(np.mean(d**2)):.6g} exceeds tolerance")
    # At multiplier lambda each mode shrinks by 1/(1+lambda*w).
    # Parameterize by the fraction removed from the least costly mode.
    ratio = w[6:] / w[6]

    def removed(t):
        return t * ratio / ((1 - t) + t * ratio)

    power = np.sum(coeff[6:]**2, axis=1)

    def fraction(budget):
        return 1.0 if power.sum() <= budget else brentq(
            lambda x: power @ removed(x)**2 - budget, 0, 1, xtol=np.finfo(float).tiny)

    if project and extra is not None:
        U, W = extra
        # Allow one further least-squares residual's worth of smoothing
        # for the mesh detail actively constrained by the extra samples.
        allowance = _peak_allowance(mu * mv, max_deviation) + minimum
        t = fraction(min(budget, allowance))
        for weight in (t, 0.):
            keep = np.r_[np.ones(6), 1 - removed(weight)]
            P = base.copy()
            P[:, :, 2] += (V @ (coeff[:, 2] * keep)).reshape(nu, nv)
            Z = _limit_heights(X[:, :, 2], Bu, Bv, heights, U, W, P[:, :, 2], V, keep, max_deviation)
            if Z is None:
                continue
            P[:, :, 2] = Z
            d = np.linalg.norm(grid(P) - X, axis=-1)
            if d.max() <= max_deviation and np.mean(d**2) <= rms_tolerance**2:
                s = result(P, d, check_peak=True)
                if s is not None:
                    return s
        raise ValueError("could not resolve both error bounds with peak_samples")

    t = fraction(budget)
    # Stay on the feasible side even when the modal residual and the
    # evaluated Cartesian grid differ by rounding near the root.
    def fit_at(fraction):
        c = coeff.copy()
        c[6:] *= (1 - removed(fraction))[:, None]
        return evaluate(c)

    P, d = fit_at(t)
    if np.mean(d**2) > rms_tolerance**2:
        # Estimate the correction from the derivative of the squared
        # modal residual. Recheck in Cartesian space after each step.
        slope = 2 * (power @ (removed(t) * ratio / ((1 - t) + t * ratio)**2))
        excess = np.sum(d**2) - mu * mv * rms_tolerance**2
        step = max(np.spacing(t), excess / slope) if slope else np.spacing(t)
        while t > 0 and np.mean(d**2) > rms_tolerance**2:
            t = max(0., t - step)
            P, d = fit_at(t)
            step *= 2
        if np.mean(d**2) > rms_tolerance**2:
            raise ValueError("cannot resolve the RMS tolerance at this coordinate scale")
    if fair:
        s = result(P, d, check_peak=True)
        if s is not None:
            return s
        from ._panelfair import fair_modes

        # No feasible fit can have an RMS larger than its peak limit.
        # Start nearer the constrained solution if the RMS bound is loose.
        peak_budget = mu * mv * max_deviation**2 - minimum
        if peak_budget < 0:
            raise ValueError("maximum error limit is below the minimum RMS of this panel net")
        if peak_budget < budget:
            t = fraction(peak_budget)
        targets = None if extra is None else samples[:, 2:] - extra @ base.reshape(-1, 3)
        try:
            c = fair_modes(Y, Bu, Bv, V, ratio, coeff, budget, max_deviation, t, extra, targets)
        except (np.linalg.LinAlgError, RuntimeError) as exc:
            raise ValueError("cannot resolve both limits on this panel net") from exc
        P, d = evaluate(c)
    elif max_deviation is not None and peak_method == "backoff":
        P, d = _limit_peak(fit_at, t, (P, d), lambda fit: fit[1].max(), max_deviation)
    elif max_deviation is not None and d.max() > max_deviation:
        # LS residuals are orthogonal to the displacement from fairing.
        allowance = _peak_allowance(mu * mv, max_deviation)
        if allowance < budget:
            t = fraction(allowance)
            P, d = fit_at(t)
        if d.max() > max_deviation:
            keep = np.r_[np.ones(6), 1 - removed(t)]
            P = _correct_panel(X, Bu, Bv, rms_tolerance, max_deviation, P, lambda b: V @ (keep * (V.T @ b)),
                               least_squares, lambda b: V @ (V.T @ b))
            d = np.linalg.norm(grid(P) - X, axis=-1)
    return result(P, d)


def fit_panel(points, rms_tolerance, poles=(12, 12), *, degree=3, max_deviation=None,
              peak_method="backoff", peak_samples=None):
    """Fairest open patch within an RMS distance of a uniform sample grid.
    Default cubic. Use degree=5 for a quintic fit on modest control nets.

    Minimize integrated squared third derivatives in physical coordinates.
    Lengths are mean grid-line lengths, so a short span costs more than a
    long one. This approximates curvature variation on shallow panels.
    The tolerance bounds 3D distances at corresponding parameters, not the
    largest error or the distance to the mesh between samples.
    With `max_deviation`, the default reduces smoothing if necessary to
    bound each sample too. Raises if the RMS fit and the unsmoothed
    least-squares endpoint both miss this limit. Quintics also support
    the 'project' and 'fair' options described in fit_panel_grid.
    With 'fair' or 'project', peak_samples may supply extra (u, v, x, y, z)
    rows on modest control nets. With 'project', grid and sample XY must
    map linearly to UV on a rectangular height field.
    The peak limit covers these and the grid. RMS and mean errors
    still use the uniform grid alone. Both parameters lie in [0, 1].
    """
    if degree == 5:
        s = _quintic_panel(points, rms_tolerance, poles, max_deviation=max_deviation,
                            peak_method=peak_method, peak_samples=peak_samples)
        return _record_peak(s, max_deviation)
    if peak_method != "backoff" or peak_samples is not None:
        raise ValueError("peak_samples and methods other than 'backoff' require degree=5")
    _check_peak(max_deviation)
    if degree != 3:
        raise ValueError("fit_panel supports degree 3 or 5")
    X = np.asarray(points, float)
    if X.ndim != 3 or X.shape[2] != 3 or not np.isfinite(X).all():
        raise ValueError("fit_panel needs a finite (m, n, 3) grid")
    mu, mv, _ = X.shape
    nu, nv = poles
    if not (4 <= nu <= mu and 4 <= nv <= mv):
        raise ValueError("fit_panel needs 4 to sample-count poles per direction")
    if not np.isfinite(rms_tolerance) or rms_tolerance <= 0:
        raise ValueError("rms_tolerance must be finite and positive")
    lengths = [np.linalg.norm(np.diff(X, axis=i), axis=2).sum(axis=i).mean() for i in (0, 1)]
    if min(lengths) <= 0:
        raise ValueError("fit_panel needs two nonzero spans")
    u, v = np.linspace(0, 1, mu), np.linspace(0, 1, mv)
    Bu, Bv = basis(nu, 3, False, u), basis(nv, 3, False, v)
    P = _fair_to_rms(X.reshape(-1, 3), Bu, Bv, u, v, False, False, 3, "jerk", rms_tolerance, lengths,
                     max_deviation=max_deviation)
    s = Surface(P.reshape(nu, nv, 3))
    d = np.linalg.norm(s(u, v) - X, axis=2)
    s.fit = {"maxDeviation": float(d.max()), "meanDeviation": float(d.mean()),
             "rmsDeviation": float(np.sqrt(np.mean(d**2))), "rmsTolerance": float(rms_tolerance), "poles": [nu, nv]}
    return _record_peak(s, max_deviation)


_ProjectionStep = namedtuple("_ProjectionStep", "key ids rows rhs weights factors h size")
_ActiveHeights = namedtuple("_ActiveHeights", "ids signs rows factors")


def _project_heights(h0, z, peak, evaluate, row, modes, *, path=None, active=None, seed=None):
    """Constrain scalar heights in the fit metric. For h = h0 - modes @ d
    the excess penalised objective is proportional to d.T @ d. A signed
    row per active sample gives an exact linear constraint on d.

    Pass an empty list for either active (the last binding system) or
    path (a bounded prefix of pivots). Keep h0, peak and modes fixed.
    Only append samples between calls and recheck every trial.

    For changing weights on the same samples, pass a seed list instead.
    It keeps only sample indices and signs. Retry with an empty list
    if the proposed contacts cannot be resolved.
    """
    from scipy.linalg import qr_delete, qr_insert
    from scipy.linalg.lapack import dgeqrf, dgeqrf_lwork, dorgqr, dtrtrs

    margin = np.sqrt(np.finfo(float).eps)
    target = peak * (1 - margin)
    start = err = evaluate(h0) - z
    h = h0
    ids, rows = [], []
    track_signs = active is not None or seed is not None
    # The active rows are independent. Keep their right hand sides
    # and multipliers in the same order through insertions and drops.
    rhs = np.empty(min(len(z), len(h0)))
    weights = np.empty_like(rhs)
    factors = None
    rank_tol = np.finfo(float).eps * len(h0)

    def lower_factor(r):
        minimum = rank_tol * np.abs(r).max()
        if not np.abs(r.diagonal()).min() > minimum:
            raise ValueError("cannot resolve dependent max_deviation constraints")
        return np.asfortranarray(r.T)

    def multipliers(r, values):
        # Both solves use the same lower triangle. Avoid a second
        # dispatch and copy of the active matrix for the transpose.
        lower = lower_factor(r)
        y, info = dtrtrs(lower, values, lower=True)
        candidate, status = dtrtrs(lower, y, lower=True, trans=1)
        if info or status or not np.isfinite(candidate).all():
            raise ValueError("cannot resolve max_deviation multipliers")
        return candidate, y

    def first_release(candidate, neg):
        # Move from the current nonnegative multipliers toward the
        # proposed ones until the first multiplier reaches zero.
        old = weights[neg]
        steps = old / (old - candidate[neg])
        first = steps.argmin()
        return neg[first], steps[first]

    def worst_error(heights):
        errors = evaluate(heights) - z
        return errors, np.argmax(np.abs(errors))

    def remember():
        # Cache a prefix only. Never keep a final answer. The QR factors
        # and signed rows are read-only on subsequent insertions.
        if step != len(path) or abs(err[i]) <= peak:
            return
        size = (path[-1].size if path else 0) + sum(a.nbytes for a in factors)
        # The list copies share immutable signed rows. Each pivot adds
        # at most one new row, even when it releases several contacts.
        size += h.nbytes + rows[-1].nbytes + n * (rhs.itemsize + weights.itemsize)
        if size <= _BASIS_CACHE_MAX_ENTRY:
            path.append(_ProjectionStep(key, ids.copy(), rows.copy(), rhs[:n].copy(),
                                        weights[:n].copy(), factors, h, size))

    def bounded_contacts():
        # For independent sample rows A, write A.T = Q R. Given
        # residuals e in [-target, target], the shortest correction
        # is d = Q R^-T (start - e). Q preserves length, so bounded
        # least squares in e can find contacts on either side. Use only
        # the proposed contacts, then refactor and check the dual.
        from scipy.linalg import solve_triangular
        from scipy.optimize import lsq_linear

        samples = np.array([row(j) @ modes for j in range(len(z))])
        r = np.linalg.qr(samples.T, mode="r")
        transform = solve_triangular(lower_factor(r), np.eye(len(z)), lower=True)
        data = transform @ start

        def contacts(mask):
            indices = np.flatnonzero(mask).tolist()
            sides = mask[indices].tolist()
            signed = [side * samples[j] for j, side in zip(indices, sides, strict=True)]
            return _ActiveHeights(indices, sides, signed, np.linalg.qr(np.asarray(signed).T))

        # The negative gradient at e = 0 predicts a corner for tight
        # limits. It minimizes the convex objective if every component
        # of the negative gradient there still points out of the box.
        # Confirm with fresh QR and the actual errors before skipping BVLS.
        sides = np.sign(transform.T @ data)
        dual = transform.T @ (data - transform @ (target * sides))
        if (sides * dual > 0).all():
            try:
                trial = contacts(sides)
                h, errors, j = solve_contacts(trial)
                if abs(errors[j]) <= peak:
                    return trial, h, errors, j
            except (ValueError, np.linalg.LinAlgError):
                pass

        result = lsq_linear(transform, data, bounds=(-target, target), method="bvls")
        if not result.success or not result.active_mask.any():
            raise ValueError("cannot resolve bounded max_deviation residuals")
        trial = contacts(result.active_mask)
        return trial, *solve_contacts(trial)

    def solve_contacts(contacts):
        ids, signs, _, factors = contacts
        n = len(ids)
        rhs[:n] = signs * start[ids] - target
        candidate, y = multipliers(factors[1], rhs[:n])
        if candidate.min() < 0:
            raise ValueError("max_deviation constraints need a fresh projection")
        weights[:n] = candidate
        h = h0 - modes @ (factors[0] @ y)
        return h, *worst_error(h)

    i = np.argmax(np.abs(err))
    signs = []
    if active and abs(err[i]) > peak:
        # A fresh QR solved the last active set. Only the right hand
        # sides can change through rounding when more samples arrive.
        # Recompute the dual solution, assigning zero to all new rows.
        ids, signs, rows, factors = active[0]
        h, err, i = solve_contacts(active[0])
        ids, signs, rows = ids.copy(), signs.copy(), rows.copy()
    elif seed and abs(err[i]) > peak:
        # A changed metric changes every signed row. Predict which
        # contacts survive by dropping negative multipliers together.
        # This is only a proposal. Refactor the survivors, check the
        # dual again and let any released sample re-enter below.
        signed = [side * (row(j) @ modes) for j, side in seed]
        r = np.linalg.qr(np.asarray(signed).T, mode="r")
        values = np.array([side * start[j] - target for j, side in seed])
        candidate, _ = multipliers(r, values)
        for (j, side), a, w in zip(seed, signed, candidate, strict=True):
            if w >= 0:
                ids.append(j)
                signs.append(side)
                rows.append(a)
        if ids:
            factors = np.linalg.qr(np.asarray(rows).T)
            h, err, i = solve_contacts(_ActiveHeights(ids, signs, rows, factors))

    # A site can leave the active set as a neighbour becomes binding.
    # Bound the number of pivots by the number of samples.
    resume = None
    for step in range(len(z) + 1):
        if abs(err[i]) <= peak or i in ids or len(ids) == len(h0):
            break
        sign = np.sign(err[i])
        value = sign * start[i] - target
        if path is not None:
            # Appending a row can change the rounding of the starting
            # matrix product. Match the actual right hand side as well.
            key = i, sign, value
            if step < len(path):
                saved = path[step]
                if saved.key == key:
                    errors, j = worst_error(saved.h)
                    # Only predict a further violation. A final or
                    # ambiguous trial still needs fresh QR.
                    if abs(errors[j]) > peak and j not in saved.ids:
                        resume = saved
                        ids, h, err, i = saved.ids, saved.h, errors, j
                        continue
                del path[step:]
        # Replay only reads the active indices. Restore mutable state
        # once, at the last matching pivot before the solve continues.
        if resume is not None:
            ids, rows = resume.ids.copy(), resume.rows.copy()
            n = len(ids)
            rhs[:n], weights[:n] = resume.rhs, resume.weights
            factors = resume.factors
            resume = None
        ids.append(i)
        if track_signs:
            signs.append(sign)
        rows.append(sign * (row(i) @ modes))
        n = len(ids)
        rhs[n-1] = value
        weights[n-1] = 0.

        # An added sample appends one column to the transposed system.
        # Use the updated factors only to find a further violation. Resolve
        # close columns and the final net by fresh Householder QR.
        # Stop predicting if the new column loses the target margin.
        if factors is not None and n < len(h0):
            try:
                factors = qr_insert(*factors, rows[-1], n-1, which="col", rcond=margin)
                candidate, y = multipliers(factors[1], rhs[:n])
                # Several multipliers can turn negative together, yet
                # releasing the first may restore all the others. Try
                # just that deletion and verify slack before committing.
                drop = None
                feasible = candidate.min() >= 0
                if not feasible:
                    neg = np.flatnonzero(candidate < 0)
                    if neg[-1] < n-1:
                        drop = neg[0] if len(neg) == 1 else first_release(candidate, neg)[0]
                        factors = qr_delete(*factors, drop, which="col", overwrite_qr=True)
                        reduced = np.concatenate((rhs[:drop], rhs[drop+1:n]))
                        candidate, y = multipliers(factors[1], reduced)
                        feasible = candidate.min() >= 0
                if feasible:
                    proposal = h0 - modes @ (factors[0] @ y)
                    errors, j = worst_error(proposal)
                    if (abs(errors[j]) > peak and j not in ids
                            and (drop is None or abs(errors[ids[drop]]) < target)):
                        if drop is not None:
                            n -= 1
                            rhs[:n] = reduced
                            del ids[drop], rows[drop]
                            if track_signs:
                                del signs[drop]
                            if path is not None:
                                # qr_delete can return views retaining the
                                # larger factors outside the prefix budget.
                                factors = tuple(a.copy(order="K") for a in factors)
                        weights[:n] = candidate
                        h, err, i = proposal, errors, j
                        if path is not None:
                            remember()
                        continue
                    # An appended sample could change this rejection.
                    path = None
            except (ValueError, np.linalg.LinAlgError):
                pass

        while ids:
            # QR avoids squaring the condition number for nearby samples.
            # The triangular factor determines which multiplier to
            # release. Expand the reflectors only if all can stay.
            n = len(ids)
            work, info = dgeqrf_lwork(len(h0), n)
            if info:
                raise ValueError("cannot size max_deviation factorization")
            packed, tau, _, info = dgeqrf(np.asarray(rows).T, lwork=int(work), overwrite_a=True)
            if info:
                raise ValueError("cannot factor max_deviation constraints")
            r = np.triu(packed[:n])
            candidate, y = multipliers(r, rhs[:n])
            if candidate.min() >= 0:
                _, work, info = dorgqr(packed, tau, lwork=-1, overwrite_a=True)
                if info:
                    raise ValueError("cannot size max_deviation orthogonal factor")
                q, _, info = dorgqr(packed, tau, lwork=int(work[0]), overwrite_a=True)
                if info:
                    raise ValueError("cannot expand max_deviation orthogonal factor")
                # Keep the row-major product order of NumPy's reduced QR.
                q = np.ascontiguousarray(q)
                factors = q, r
                h = h0 - modes @ (q @ y)
                err, i = worst_error(h)
                weights[:n] = candidate
                if path is not None:
                    remember()
                break
            drop, step_size = first_release(candidate, np.flatnonzero(candidate < 0))
            weights[:n] += step_size * (candidate - weights[:n])
            weights[drop:n-1] = weights[drop+1:n]
            rhs[drop:n-1] = rhs[drop+1:n]
            del ids[drop], rows[drop]
            if track_signs:
                del signs[drop]
        else:
            break
    else:
        # A released sample can return at the opposite limit. After
        # exhausting the pivots, try residual coordinates only where
        # the sample rows can be independent.
        if abs(err[i]) > peak and len(z) <= len(h0):
            (ids, signs, rows, factors), h, err, i = bounded_contacts()
    if not abs(err[i]) <= peak:
        raise ValueError("could not resolve max_deviation with this panel net")
    if active is not None and ids:
        active[:] = [_ActiveHeights(ids, signs, rows, factors)]
    if seed is not None:
        seed[:] = zip(ids, signs, strict=True)
    return h, np.sqrt(np.mean(err**2))


@lru_cache(maxsize=1)
def _panel_row_kernel():
    """Write the two-axis products directly into the dense panel matrix."""
    from .raster import njit

    @njit(cache=True, error_model="numpy")
    def fill(U, V, scale, out):
        valid = True
        for i in range(len(U)):
            for j in range(U.shape[1]):
                u = U[i, j]
                if scale == 1. or u == 0.:
                    # Outside the support, keep even the signs of zero
                    # products with derivative weights on the other axis.
                    for k in range(V.shape[1]):
                        out[i, j, k] = u * V[i, k]
                        valid &= np.isfinite(out[i, j, k])
                else:
                    for k in range(V.shape[1]):
                        out[i, j, k] = u * V[i, k] / scale
                        valid &= np.isfinite(out[i, j, k])
        return valid

    return fill


def _panel_rows(U, V, scale=1.):
    """One row per paired sample. Divide after multiplying to preserve rounding."""
    n = U.shape[1] * V.shape[1]
    if (U.dtype == V.dtype == np.float64 and len(U) == len(V)
            and scale > 0. and np.isfinite(scale) and np.geterr()["under"] == "ignore"
            and hasattr(_panel_row_kernel(), "py_func")):
        out = np.empty((len(U), U.shape[1], V.shape[1]))
        if _panel_row_kernel()(U, V, scale, out):
            return out.reshape(-1, n)
        del out  # Replay nonfinite arithmetic with NumPy's diagnostics.
    rows = (U[:, :, None] * V[:, None, :]).reshape(-1, n)
    if scale != 1.:
        rows /= scale
    return rows


def _trim_jerk(nu, nv, u, v, sx, sy, faces):
    """Integrate the linear interpolant of squared jerk on each projected triangle."""
    a, b, c = faces.T
    twice = (u[b] - u[a]) * (v[c] - v[a]) - (u[c] - u[a]) * (v[b] - v[a])
    # One third of each UV area goes to each corner. _energy_terms
    # supplies the physical Jacobian and the derivative length scales.
    w = np.bincount(faces.ravel(), np.repeat(np.abs(twice) / 6, 3), minlength=len(u))
    n = nu * nv
    block = max(1, _BASIS_CACHE_MAX_ENTRY // (u.itemsize * n))
    E = np.zeros((n, n))
    for start in range(0, len(u), block):
        sl = slice(start, start + block)
        for du, dv, factor in _energy_terms("jerk", sx, sy):
            U = basis(nu, 5, False, u[sl], du)
            V = basis(nv, 5, False, v[sl], dv)
            D = _panel_rows(U, V)
            E += factor * (D.T @ (w[sl, None] * D))
    return E


def fit_scattered_panel(points, rms_tolerance, poles=(10, 10), *, max_deviation=None, peak_method="backoff",
                        triangles=None, triangle_precision=None, ripple_wavelength=None, edge_jerk_width=None,
                        max_tilt_deg=None, max_poles=None):
    """Quintic support surface for scattered samples of one shallow panel.

    Assume a single height over the principal plane, with equal confidence
    per point. Minimise integrated squared third derivatives subject to an
    RMS height error of at most `rms_tolerance` (same units as the points). Returns
    the untrimmed rectangle in the original frame. The budget applies at
    the samples, not to extrapolated corners or a folded sheet.
    To suppress short ripples, set `ripple_wavelength` in the same units
    as the points. This adds squared fourth derivatives, weighted so
    the two energies contribute equally for a sinusoid of that wavelength.
    Shorter waves cost more relative to jerk. Check the curvature comb
    and vertex errors again, as both can change within the same budget.
    To damp curvature changes near the four edges of the support rectangle,
    set `edge_jerk_width` to a positive length in point units. This weights
    the integral along each edge of the squared third height derivative
    perpendicular to it in the principal plane. The edges can lie outside
    the trim. No data points or positional constraints are added there.
    With `max_deviation`, 'backoff' reduces smoothing along the same
    path and needs a feasible least-squares endpoint when backing off.
    'project' constrains individual heights in the fairing metric and
    reduces smoothing only if that correction consumes too much RMS.
    Check the resulting trim for ripple and between-sample error.
    Supply triangles and triangle_precision together to bound the same
    peak over the entire piecewise planar mesh. Only the peak constraints
    use new samples. The RMS budget still applies to input vertices.
    To guard against steep excursions between sparse samples, set
    `max_tilt_deg` to the allowed tilt of the normal from the principal
    plane normal. The conservative bound covers the entire support,
    including corners outside a trim. It does not bound distances to
    unsampled geometry. With `max_poles=(mu, mv)`, retry rejected fits
    by adding one pole per direction up to each axis limit. Return the
    first passing net. If all fail, retry the same layouts along the
    edges of the minimum-area rectangle enclosing the projected points,
    long edge first, only if this reduces the support area. This can
    avoid extrapolating into steep empty corners. The plane normal and
    all limits stay fixed. Without `max_poles` check only the original net.
    Check the curvature comb again after adding poles. A lower tilt
    can still introduce more curvature reversals.
    `sample_uv` holds each sample's projected parameters for trim_panel.
    """
    return _fit_scattered_panel(points, rms_tolerance, poles, max_deviation=max_deviation,
                                peak_method=peak_method, triangles=triangles,
                                triangle_precision=triangle_precision, ripple_wavelength=ripple_wavelength,
                                edge_jerk_width=edge_jerk_width, max_tilt_deg=max_tilt_deg,
                                max_poles=max_poles)


def _panel_tilt_bound(surface, axes):
    """Upper bound in degrees for a scattered graph's full normal field."""
    from scipy.interpolate import BSpline
    from .panelerror import _spans

    def slopes(axis):
        # Difference the actual world poles before extraction. Even a
        # graph can lose its affine XY coordinates at a large offset.
        knots = surface.uknots, surface.vknots
        t = knots[axis]
        width = t[6:-1] - t[1:-6]
        d = np.diff(surface.poles, axis=axis) @ axes.T
        d /= width[:, None, None] if axis == 0 else width[None, :, None]

        # The derivative has degree four along its own axis. The common
        # positive factor of five cancels from the component ratios.
        def spans(i):
            t = knots[i]
            if i == axis:
                t = t[1:-1]
            basis = BSpline(t, np.eye(d.shape[i]), 4 if i == axis else 5)
            return _spans(basis)[1]

        u, v = spans(0), spans(1)
        net = u @ d.transpose(2, 0, 1) @ v.T
        a, b = (5, 6) if axis == 0 else (6, 5)
        cells = net.reshape(3, len(u)//a, a, len(v)//b, b)
        along, across, rise = cells[axis], cells[1-axis], cells[2]
        if not (along > 0).all():
            raise ValueError("cannot bound panel tilt with a reversed tangent")
        # With positive denominators, a ratio of Bernstein sums is
        # bounded by the extreme ratio of the corresponding coefficients.
        return [np.max(np.abs(component / along), axis=(1, 3)) for component in (across, rise)]

    # Scale the tangents to (1, uy, uz) and (vx, 1, vz) in each cell.
    # Bound their cross product from above in XY and below along Z.
    uy, uz = slopes(0)
    vx, vz = slopes(1)
    normal = 1 - uy*vx
    if not (normal > 0).all():
        raise ValueError("cannot bound panel tilt with a reversed normal")
    lateral = np.hypot(uz + uy*vz, vz + vx*uz)
    return float(np.degrees(np.arctan2(lateral, normal)).max())


def _check_panel_tilt(panel, axes, limit):
    bound = _panel_tilt_bound(panel, axes)
    if not bound <= limit:
        raise ValueError("panel normal tilt bound exceeds max_tilt_deg")
    panel.fit.update(tiltBoundDeg=bound, maxTiltDeg=limit)


def _scattered_energy(nu, nv, sx, sy, wavelength, *, edge_jerk_width=None, dense=True):
    # A plane wave of wave number k pays k^6 in jerk and k^8 in the
    # fourth derivatives. The mixed terms make this independent of angle.
    fourth = 0. if wavelength is None else (wavelength / (2 * np.pi))**2
    E = _energy(nu, nv, 5, 5, False, False, "jerk", sx, sy, dense=dense, fourth=fourth)
    if edge_jerk_width is None:
        return E

    from scipy import sparse

    def edge_forms(n):
        # Sample across the two ends, integrate along the other axis.
        D = basis(n, 5, False, [0., 1.], 3)
        G = _gram(n, 5, False, 0, 0)
        if dense:
            return D.T @ D, G.toarray()
        D = sparse.csr_matrix(D)
        return D.T @ D, G

    Du, Gu = edge_forms(nu)
    Dv, Gv = edge_forms(nv)
    kron = np.kron if dense else sparse.kron
    # The squared normal derivative contributes length^-6. The
    # transverse span supplies the line element in physical units.
    E += (edge_jerk_width * sy / sx**6) * kron(Du, Gv)
    E += (edge_jerk_width * sx / sy**6) * kron(Gu, Dv)
    return E


def _fit_scattered_panel(points, rms_tolerance, poles, *, max_deviation, peak_method,
                         triangles=None, triangle_precision=None, trim=None, ripple_wavelength=None,
                         edge_jerk_width=None, max_tilt_deg=None, max_poles=None):
    """Use trim only for the refit's objective and triangles only for peak constraints."""
    P = np.asarray(points, float)
    nu, nv = poles
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 6 or not np.isfinite(P).all():
        raise ValueError("fit_scattered_panel needs at least six finite 3D points")
    if peak_method not in ("backoff", "project"):
        raise ValueError("peak_method must be 'backoff' or 'project'")
    if ripple_wavelength is not None:
        ripple_wavelength = float(ripple_wavelength)
        if not np.isfinite(ripple_wavelength) or ripple_wavelength <= 0:
            raise ValueError("ripple_wavelength must be positive and finite")
    if edge_jerk_width is not None:
        edge_jerk_width = float(edge_jerk_width)
        if not np.isfinite(edge_jerk_width) or edge_jerk_width <= 0:
            raise ValueError("edge_jerk_width must be positive and finite")
    _check_peak(max_deviation)
    if triangles is not None or triangle_precision is not None:
        from . import panelerror
        panelerror._check_precision(triangle_precision, max_deviation)
        triangles = panelerror._indices(triangles, len(P))
    if not np.isfinite(rms_tolerance) or rms_tolerance <= 0 or min(nu, nv) < 6:
        raise ValueError("fit_scattered_panel needs a positive RMS budget and at least six poles per direction")
    centre = P.mean(axis=0)
    _, _, axes = np.linalg.svd(P - centre, full_matrices=False)
    axes[2] = np.cross(axes[0], axes[1])
    frame, samples = _scattered_frame(P, centre, axes)

    if max_tilt_deg is not None:
        max_tilt_deg = float(max_tilt_deg)
        if not 0 < max_tilt_deg < 90:
            raise ValueError("max_tilt_deg must be between 0 and 90 degrees")
    mu, mv = nu, nv
    if max_poles is not None:
        if max_tilt_deg is None:
            raise ValueError("max_poles requires max_tilt_deg")
        from operator import index
        try:
            mu, mv = map(index, max_poles)
        except (TypeError, ValueError):
            raise ValueError("max_poles must contain two integer counts") from None
        if mu < nu or mv < nv:
            raise ValueError("max_poles must allow the initial pole counts")

    initial = nu, nv

    def try_layouts(frame, samples):
        nu, nv = initial
        while True:
            try:
                panel = _solve_scattered_net(P, frame, samples, (nu, nv), rms_tolerance,
                                             max_deviation=max_deviation, peak_method=peak_method,
                                             triangles=triangles, triangle_precision=triangle_precision,
                                             trim=trim, ripple_wavelength=ripple_wavelength,
                                             edge_jerk_width=edge_jerk_width)
                if max_tilt_deg is not None:
                    _check_panel_tilt(panel, frame[1], max_tilt_deg)
                return panel
            except ValueError:
                if nu == mu and nv == mv:
                    raise
                nu, nv = min(nu + 1, mu), min(nv + 1, mv)

    try:
        return try_layouts(frame, samples)
    except ValueError:
        if max_poles is None:
            raise
        rotated = _tight_panel_axes(P, centre, axes)
        if rotated is None:
            raise
        tighter, samples = _scattered_frame(P, centre, rotated)
        if np.prod(tighter[-2:]) >= np.prod(frame[-2:]):
            raise
    panel = try_layouts(tighter, samples)
    panel.fit["reoriented"] = True
    return panel


def _scattered_frame(P, centre, axes):
    x, y, z = ((P - centre) @ axes.T).T
    sx, sy = np.ptp(x), np.ptp(y)
    if sy <= np.finfo(float).eps * sx:
        raise ValueError("fit_scattered_panel needs samples spanning a plane")
    u, v = (x - x.min()) / sx, (y - y.min()) / sy
    if np.linalg.matrix_rank(np.column_stack([np.ones_like(u), u, v, u*u, u*v, v*v])) < 6:
        raise ValueError("samples do not determine a quadratic panel")
    return (centre, axes, x.min(), y.min(), sx, sy), (u, v, z)


def _tight_panel_axes(P, centre, axes):
    from shapely import MultiPoint

    # Keep the same height field and handedness. Only the in-plane
    # knot directions and the extrapolation beyond the sample hull change.
    xy = (P - centre) @ axes[:2].T
    box = MultiPoint(xy / np.ptp(xy, axis=0).max()).minimum_rotated_rectangle
    if box.geom_type != "Polygon":
        return None
    edges = np.diff(np.asarray(box.exterior.coords)[:3], axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    i = lengths.argmax()
    if not lengths[i] > 0:
        return None
    a, b = edges[i] / lengths[i]
    u, v, normal = axes
    return np.array([a*u + b*v, a*v - b*u, normal])


def _solve_scattered_net(P, frame, samples, poles, rms_tolerance, *, max_deviation, peak_method,
                         triangles, triangle_precision, trim, ripple_wavelength, edge_jerk_width):
    """Solve one pole layout in the given frame of the principal plane."""
    from scipy.linalg import eigh
    from scipy.optimize import brentq

    centre, axes, x0, y0, sx, sy = frame
    u, v, z = samples
    nu, nv = poles
    # The eigensolve needs dense forms. For small panels assemble them
    # directly, avoiding sparse conversions and products for each fit.
    n = nu * nv
    rows = _BASIS_CACHE_MAX_ENTRY // (n * P.itemsize)
    dense = True
    if max(n, len(P)) <= rows:
        Bu, Bv = basis(nu, 5, False, u), basis(nv, 5, False, v)
        R = _panel_rows(Bu, Bv)
        A = R.T @ R
    elif 4 * n <= rows:
        # Many samples on a small net: the four square forms (A, E,
        # A+E, modes) fit together, but the design matrix does not.
        # Accumulate its products a block at a time, keeping only the
        # one-dimensional bases for the repeated height evaluations.
        Bu, Bv = basis(nu, 5, False, u), basis(nv, 5, False, v)
        A, rhs = np.zeros((n, n)), np.zeros(n)
        for start in range(0, len(P), rows):
            sl = slice(start, start + rows)
            block = _panel_rows(Bu[sl], Bv[sl])
            A += block.T @ block
            rhs += block.T @ z[sl]
            del block
        R = None
    else:
        dense = False
        R = _rowbasis(nu, nv, 5, u, v)
        A = (R.T @ R).toarray()
    E = _scattered_energy(nu, nv, sx, sy, ripple_wavelength, edge_jerk_width=edge_jerk_width, dense=dense)
    if not dense:
        E = E.toarray()
    if trim is not None:
        # Count the visible part once more. Keep the full rectangle
        # term so unsampled corners still have a well-defined solution.
        E += _trim_jerk(nu, nv, u, v, sx, sy, trim)
    # Diagonalise both forms once. Their sum is positive definite even
    # with unsampled corners: only quadratics cost zero jerk, and the
    # samples determine all six quadratic coefficients. Balance units first.
    scale = np.trace(A) / np.trace(E)
    E *= scale
    e, Q = eigh(E, A + E)
    e[:6] = 0
    a = 1 - e
    b = Q.T @ (rhs if R is None else R.T @ z)

    def evaluate(h):
        if R is not None:
            return R @ h
        return np.einsum("ai,ai->a", Bu @ h.reshape(nu, nv), Bv)

    def solve(t):
        # t/(1-t) is the jerk weight. At t=1 keep just the best quadratic.
        if t == 1:
            return Q[:, :6] @ b[:6]
        return Q @ ((1-t) * b / ((1-t) * a + t * e))

    def error(t):
        return np.sqrt(np.mean((evaluate(solve(t)) - z)**2))

    # Modes below machine precision in the data term have no reliable
    # least-squares solution. Keep a positive floor for both limits.
    floor = np.finfo(float).eps * len(e)
    if error(1) <= rms_tolerance:
        t = 1
    else:
        if error(floor) > rms_tolerance:
            raise ValueError("panel RMS budget unreachable with this pole net")
        # As in fit_panel, keep the feasible side of the root even when
        # the last rounding step would put the reported RMS over budget.
        t = floor

        def residual(w):
            nonlocal t
            candidate = np.exp(w)
            excess = error(candidate) - rms_tolerance
            if excess <= 0:
                t = max(t, candidate)
            return excess

        brentq(residual, np.log(floor), 0)
    X = x0 + sx * _greville(nu, 5)
    Y = y0 + sy * _greville(nv, 5)
    heights = solve(t)
    mesh = None
    if triangles is not None:
        from . import panelerror
        mesh = panelerror._MeshPeak(np.column_stack((u, v)), z, triangles, (nu, nv),
                                    max_deviation, triangle_precision)
    limit = mesh.target if mesh is not None else max_deviation
    if (limit is not None and peak_method == "project"
            and (np.max(np.abs(evaluate(heights) - z)) > limit
                 or (mesh is not None and mesh.add_violation(heights)))):
        # On a thin trim, cancellation in 1 - e can leave a negative
        # sample eigenvalue. Shift the lower projection weight past this
        # roundoff before taking the inverse square root of the metric.
        lower = floor - min(0., a.min())
        if max_deviation < rms_tolerance and error(lower) > max_deviation:
            raise ValueError("max_deviation is below the attainable RMS on this panel net")

        def row(i):
            if R is None:
                return np.outer(Bu[i], Bv[i]).ravel()
            return R[i] if isinstance(R, np.ndarray) else R[[i]].toarray().ravel()

        # A pure quadratic gives a singular metric. Retain a small data
        # weight so even that endpoint can correct a local peak.
        upper = max(lower, min(t, 1 - np.sqrt(np.finfo(float).eps)))

        def constrained(w):
            nonlocal heights, t
            weight = np.clip(np.exp(w), lower, upper)
            metric = (1 - weight) * a + weight * e
            if metric.min() <= 0:
                raise ValueError("cannot resolve a positive metric for max_deviation")
            modes = Q * np.sqrt((1 - weight) / metric)
            if mesh is not None:
                candidate, rms = mesh.project(solve(weight), evaluate, row, modes)
            else:
                candidate, rms = _project_heights(solve(weight), z, max_deviation, evaluate, row, modes)
            if rms <= rms_tolerance:
                t, heights = weight, candidate
            return rms - rms_tolerance

        if constrained(np.log(upper)) > 0:
            if constrained(np.log(lower)) > 0:
                raise ValueError("could not meet both max_deviation and RMS with this panel net")
            brentq(constrained, np.log(lower), np.log(upper))
    elif mesh is not None and peak_method == "backoff":
        t, heights = mesh.backoff(solve, t, floor, evaluate, heights)
    elif max_deviation is not None and peak_method == "backoff":
        # Keep the weight of the actual peak-limited fit for subsequent refinement.
        t, heights = _limit_peak(lambda w: (max(w, floor), solve(max(w, floor))), t, (t, heights),
                                 lambda pair: np.max(np.abs(evaluate(pair[1]) - z)), max_deviation)
    net = np.stack(np.broadcast_arrays(X[:, None], Y[None, :], heights.reshape(nu, nv)), -1)
    s = Surface(net @ axes + centre, 5, 5)
    s.sample_uv = np.column_stack([u, v])
    # The optional outlier pass reuses this frame, even for equal principal
    # lengths, and the dimensional penalty instead of the balanced one.
    penalty = scale * t / (1 - t) if 1 - t > floor else None
    s._scattered = centre, axes, X[0], Y[0], sx, sy, penalty
    if triangles is not None:
        # Translating the poles back to world coordinates can lose more
        # than the available headroom on a small, far-off-origin panel.
        check = panelerror.triangle_peak(s.face(), P, triangles, s.sample_uv, triangle_precision/2)
        if check["upper"] > max_deviation:
            raise ValueError("world-space panel exceeds max_deviation")
        s._peak_triangles = triangles.copy(), triangle_precision
    d = np.abs(evaluate(heights) - z)
    s.fit = {"maxDeviation": float(d.max()), "meanDeviation": float(d.mean()),
             "rmsDeviation": float(np.sqrt(np.mean(d**2))), "rmsTolerance": float(rms_tolerance), "poles": [nu, nv]}
    if ripple_wavelength is not None:
        s.fit["rippleWavelength"] = ripple_wavelength
    if edge_jerk_width is not None:
        s.fit["edgeJerkWidth"] = edge_jerk_width
    if max_deviation is not None and peak_method == "project":
        s.fit["peakMethod"] = peak_method
    return _record_peak(s, max_deviation)


def scattered_refinements(points, base):
    """Yield lower-peak quintic fits in the frame of a fit_scattered_panel.

    Supply the original points in the original order. A single reweighted
    solve adds a squared residual weight to each observation (one IRLS
    step toward a fourth-power loss), with unit extra weight at the RMS.
    Halve the original fairing penalty to allow a closer fit. Try the whole
    move, then halve it back towards the original until the improvement
    is lost to roundoff. No candidate may increase the actual vertex RMS.
    Recheck any triangle and normal tilt constraints from the base.

    Trim and grade each candidate before accepting it. The stronger pull
    towards isolated samples can introduce a ripple. Keep base if none
    qualify, including when the original was already a quadratic.
    """
    if not hasattr(base, "_scattered"):
        raise ValueError("base must come from fit_scattered_panel")
    centre, axes, x0, y0, sx, sy, penalty = base._scattered
    P = np.asarray(points, float)
    uv = base.sample_uv
    if P.shape != (len(uv), 3) or not np.isfinite(P).all():
        raise ValueError("expected the original panel samples")
    x, y, z = ((P - centre) @ axes.T).T
    tol = np.sqrt(np.finfo(float).eps)
    if not (np.allclose(x, x0 + sx * uv[:, 0], rtol=0, atol=tol*sx)
            and np.allclose(y, y0 + sy * uv[:, 1], rtol=0, atol=tol*sy)):
        raise ValueError("panel samples must match the original order")
    rms, peak = base.fit["rmsDeviation"], base.fit["maxDeviation"]
    if penalty is None or rms <= tol * sx:
        return
    nu, nv = base.poles.shape[:2]
    n = nu * nv
    h = ((base.poles - centre) @ axes[2]).ravel()
    # Only the normal equations need a dense pole-by-pole array.
    block = max(1, _BASIS_CACHE_MAX_ENTRY // (P.itemsize * n))

    def rows():
        for start in range(0, len(P), block):
            sl = slice(start, start + block)
            U = basis(nu, 5, False, uv[sl, 0])
            V = basis(nv, 5, False, uv[sl, 1])
            yield sl, _panel_rows(U, V)

    A = (penalty / 2) * _scattered_energy(nu, nv, sx, sy, base.fit.get("rippleWavelength"),
                                        edge_jerk_width=base.fit.get("edgeJerkWidth"))
    b = np.zeros(n)
    residual = np.empty_like(z)
    for sl, R in rows():
        residual[sl] = R @ h - z[sl]
        w = 1 + (residual[sl] / rms)**2
        A += R.T @ (w[:, None] * R)
        b += R.T @ (w * z[sl])
    if not np.isclose(np.sqrt(np.mean(residual**2)), rms, rtol=tol, atol=tol*sx):
        raise ValueError("panel heights must match the original samples")
    try:
        move = np.linalg.solve(A, b) - h
    except np.linalg.LinAlgError:
        return
    delta = np.empty_like(z)
    for sl, R in rows():
        delta[sl] = R @ move
    if not np.isfinite(delta).all() or residual @ delta >= 0:
        return
    step = 1.
    while step > tol:
        d = np.abs(residual + step * delta)
        high, error = float(d.max()), float(np.sqrt(np.mean(d*d)))
        if high < peak * (1 - tol) and error <= rms:
            candidate = Surface(base.poles + (step*move).reshape(nu, nv, 1) * axes[2], 5, 5)
            candidate.sample_uv = uv.copy()
            candidate.fit = dict(base.fit, maxDeviation=high, meanDeviation=float(d.mean()), rmsDeviation=error)
            if "maxTiltDeg" in base.fit:
                try:
                    _check_panel_tilt(candidate, axes, base.fit["maxTiltDeg"])
                except ValueError:
                    step *= .5
                    continue
            if hasattr(base, "_peak_triangles"):
                from .panelerror import triangle_peak
                triangles, precision = base._peak_triangles
                try:
                    check = triangle_peak(candidate.face(), P, triangles, uv, precision/2)
                except ValueError:
                    # An unresolved bound disqualifies only this trial.
                    check = None
                if check is not None and check["upper"] <= base.fit["maxDeviationLimit"] - precision/2:
                    yield candidate
            else:
                yield candidate
        step *= .5


def _panel_loops(uv, triangles):
    """Walk the unpaired half-edges. A height graph projects with
    consistent winding everywhere, even around a hole."""
    f = np.asarray(triangles)
    if (f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in "iu"
            or f.min() < 0 or f.max() >= len(uv)):
        raise ValueError("expected triangles indexing the fitted samples")
    a, b, c = uv[f].transpose(1, 0, 2)
    area = (b[:, 0]-a[:, 0]) * (c[:, 1]-a[:, 1]) - (b[:, 1]-a[:, 1]) * (c[:, 0]-a[:, 0])
    reverse = bool(np.all(area < 0))
    if not reverse and not np.all(area > 0):
        raise ValueError("folded, degenerate or inconsistently wound panel in the sample plane")
    if reverse:
        f = f[:, ::-1]
    # One sort by unordered endpoints. An interior edge must occur
    # exactly twice, once in each direction. Keep the unpaired edges in
    # lexicographic order so each trim starts at the same vertex.
    i, j = f.ravel(), np.roll(f, -1, axis=1).ravel()
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    order = np.lexsort((hi, lo))
    i, j, lo, hi = i[order], j[order], lo[order], hi[order]
    paired = (lo[1:] == lo[:-1]) & (hi[1:] == hi[:-1])
    if (paired[:-1] & paired[1:]).any() or (paired & (i[1:] == i[:-1])).any():
        raise ValueError("overlapping or nonmanifold panel triangles")
    rim = ~(np.r_[False, paired] | np.r_[paired, False])
    following = dict(zip(i[rim].tolist(), j[rim].tolist()))
    if len(following) != rim.sum() or set(following) != set(following.values()):
        raise ValueError("panel outlines must be disjoint closed loops")
    loops = []
    while following:
        i = start = next(iter(following))
        loop = []
        while True:
            loop.append(i)
            i = following.pop(i)
            if i == start:
                break
        loops.append(uv[loop])
    loops.sort(key=_signed_area, reverse=True)
    if not loops or _signed_area(loops[0]) <= 0 or any(_signed_area(h) >= 0 for h in loops[1:]):
        raise ValueError("expected a single connected panel")
    return loops, reverse


def trim_panel(panel, triangles):
    """Trim a fit_scattered_panel surface to the sampled mesh footprint.

    Give the original triangle indices into the fitted points. One welded,
    consistently wound sheet, possibly with holes. Keep the projected
    polygon exactly, lifting each segment onto the spline. This preserves
    concavities and corner locations without interpolating a curve across
    a gap or pulling the surface back to noisy boundary heights.
    """
    return _trim_panel_with_loops(panel, triangles)[0]


def _trim_panel_with_loops(panel, triangles):
    """Return the face and the exact straight-sided UV loops used to build it."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepLib import BRepLib
    from OCP.Geom2d import Geom2d_Line
    from OCP.gp import gp_Dir2d, gp_Pnt2d

    loops, reverse = _panel_loops(panel.sample_uv, triangles)

    def wire(loop):
        edges = []
        for a, delta in zip(loop, np.roll(loop, -1, axis=0) - loop):
            line = Geom2d_Line(gp_Pnt2d(*a), gp_Dir2d(*delta))
            edges.append(BRepBuilderAPI_MakeEdge(line, panel.geom, 0., np.linalg.norm(delta)).Edge())
        return wire_of(edges)

    maker = BRepBuilderAPI_MakeFace(panel.geom, wire(loops[0]), True)
    for hole in loops[1:]:
        maker.Add(wire(hole))
    face = maker.Face()
    if reverse:
        face.Reverse()
    if not BRepLib.BuildCurves3d_s(face) or not BRepCheck_Analyzer(face).IsValid():
        raise ValueError("invalid panel trim, check for intersecting outlines")
    return face, loops


def fair_patch(x_range, z_range, pins, poles=(24, 24), fair=1e-3, soft=None, degree=3, slopes=None, pin_weight=1e4,
               energy="bending"):
    """A height field y(x, z) over a rectangle, as one B-spline surface: the
    fairest surface that passes through `pins`, (k, 3)
    points (x, y, z) held exactly (or, when there are more of them than a
    quarter of the poles, by `pin_weight`), and near `soft`, (k, 4) points (x, y, z,
    weight). `slopes`, (k, 5) (x, z, dy/dx, dy/dz, weight), holds the
    surface's slope at points (a flat plateau is slope 0 at its edge: the
    sweep leaves it tangent). This is a loft that nobody has to draw: from
    a body's face up to a flat plateau, with no ridge or dip between them
    that the pins do not ask for.

    `energy` says what fairest means (`_energy`): "bending" (least bending:
    a thin elastic sheet), "jerk" (least change of curvature: the sweep
    leaves a plateau with its curvature growing from zero, so reflections
    run through the plateau's edge without a bend; use degree 5 for it), or
    (wb, wj) for both.

    Returns a Surface whose u runs along x, v along z, and whose points are
    (x, y(x, z), z); its `height(x, z)` evaluates y directly (vectorized)."""
    from scipy import sparse
    nu, nv = poles
    x0, x1 = map(float, x_range)
    z0, z1 = map(float, z_range)
    U = lambda x: (np.asarray(x, float) - x0) / (x1 - x0)   # noqa: E731
    V = lambda z: (np.asarray(z, float) - z0) / (z1 - z0)   # noqa: E731
    rows, rhs = [], []
    hard = None
    if pins is not None and len(pins):
        pins = np.asarray(pins, float)
        Hb = _rowbasis(nu, nv, degree, U(pins[:, 0]), V(pins[:, 2]))
        if len(pins) <= nu * nv // 4:
            hard = (Hb, pins[:, 1:2])                  # few: held exactly
        else:                                          # many (a plateau's area): more rows than poles, so held by weight
            rows.append(Hb * np.sqrt(pin_weight))
            rhs.append(pins[:, 1:2] * np.sqrt(pin_weight))
    if soft is not None and len(soft):
        soft = np.asarray(soft, float)
        Sb = _rowbasis(nu, nv, degree, U(soft[:, 0]), V(soft[:, 2]))
        sw = np.sqrt(soft[:, 3:4])
        rows.append(sparse.diags(sw[:, 0]) @ Sb)
        rhs.append(soft[:, 1:2] * sw)
    if slopes is not None and len(slopes):
        sl = np.asarray(slopes, float)
        uu, vv = U(sl[:, 0]), V(sl[:, 1])
        sw = sparse.diags(np.sqrt(sl[:, 4]))
        # d/dx = d/du / (x1 - x0)
        Du = _rowbasis(nu, nv, degree, uu, vv, du=1) / (x1 - x0)
        Dv = _rowbasis(nu, nv, degree, uu, vv, dv=1) / (z1 - z0)
        rows += [sw @ Du, sw @ Dv]
        rhs += [sw @ sl[:, 2:3], sw @ sl[:, 3:4]]
    R = sparse.vstack(rows).tocsr() if rows else None
    b = np.vstack(rhs) if rhs else np.zeros((0, 1))
    E = _energy(nu, nv, degree, degree, False, False, energy, x1 - x0, z1 - z0)
    Y = _solve_sparse(R, b, fair * E, hard).reshape(nu, nv)
    # poles: the x and z of a uniform clamped net are not exactly the
    # Greville abscissae, so place them there so x(u) and z(v) are linear
    gu = _greville(nu, degree)
    gv = _greville(nv, degree)
    PX = x0 + gu * (x1 - x0)
    PZ = z0 + gv * (z1 - z0)
    poles3 = np.stack(np.broadcast_arrays(PX[:, None], Y, PZ[None, :]), -1)
    s = Surface(poles3, degree, degree)
    s.x_range, s.z_range = (x0, x1), (z0, z1)
    s.height_poles = Y
    s.height = lambda x, z, _s=s: _height(_s, x, z)
    s.height_grad = lambda x, z, _s=s: _height_grad(_s, x, z)
    if pins is not None and len(pins):
        s.fit = {"pinError": float(np.abs(s.height(pins[:, 0], pins[:, 2]) - pins[:, 1]).max())}
    return s


def _greville(n, degree):
    flat = _flat_knots(n, degree, False)
    return np.array([flat[i + 1:i + 1 + degree].mean() for i in range(n)])


def _rowbasis(nu, nv, degree, u, v, du=0, dv=0, up=False, vp=False, vdegree=None):
    """Sparse (len(u), nu*nv): row a holds every pole's weight at (u[a],
    v[a]) (du, dv: of that partial derivative)."""
    from scipy import sparse
    u, v = np.asarray(u, float), np.asarray(v, float)
    Bu = sparse.csr_matrix(basis(nu, degree, up, u if up else np.clip(u, 0, 1), du))
    Bv = sparse.csr_matrix(basis(nv, vdegree or degree, vp, v if vp else np.clip(v, 0, 1), dv))
    return _rowkron(Bu, Bv)


def _rowkron(A, B):
    """The row-wise Kronecker product of two sparse matrices with the same
    number of rows."""
    from scipy import sparse
    A, B = A.tocsr(), B.tocsr()
    A.sort_indices()
    B.sort_indices()
    m, na, nb = A.shape[0], A.shape[1], B.shape[1]
    ca, cb = np.diff(A.indptr), np.diff(B.indptr)
    # BSpline.design_matrix stores exactly degree + 1 entries per
    # sample, including zeros at knots. Form all outer products at once
    # without constructing three extra arrays of per-entry indices.
    if m and np.all(ca == ca[0]) and np.all(cb == cb[0]):
        indices = A.indices.reshape(m, -1, 1) * nb + B.indices.reshape(m, 1, -1)
        data = A.data.reshape(m, -1, 1) * B.data.reshape(m, 1, -1)
        return sparse.csr_matrix((data.ravel(), indices.ravel(), np.arange(m+1) * (data.size // m)),
                                 shape=(m, na * nb))
    cnt = ca * cb
    row = np.repeat(np.arange(m), cnt)
    start = np.r_[0, np.cumsum(cnt)]
    k = np.arange(start[-1]) - np.repeat(start[:-1], cnt)
    cbr = np.maximum(np.repeat(cb, cnt), 1)
    ia = np.repeat(A.indptr[:-1], cnt) + k // cbr
    ib = np.repeat(B.indptr[:-1], cnt) + k % cbr
    return sparse.csr_matrix((A.data[ia] * B.data[ib], (row, A.indices[ia] * nb + B.indices[ib])), shape=(m, na * nb))


def _basis_fast(n, degree, t, deriv=0):
    """The clamped basis (kept by name for callers): `basis`."""
    return basis(n, degree, False, np.asarray(t, float), deriv)


def _height(s, x, z):
    x0, x1 = s.x_range
    z0, z1 = s.z_range
    nu, nv = s.height_poles.shape
    u = np.clip((np.asarray(x, float) - x0) / (x1 - x0), 0, 1)
    v = np.clip((np.asarray(z, float) - z0) / (z1 - z0), 0, 1)
    Bu, Bv = _basis_fast(nu, s.udeg, u), _basis_fast(nv, s.vdeg, v)
    return np.einsum("ai,ij,aj->a", Bu, s.height_poles, Bv)


def _height_grad(s, x, z):
    x0, x1 = s.x_range
    z0, z1 = s.z_range
    nu, nv = s.height_poles.shape
    u = np.clip((np.asarray(x, float) - x0) / (x1 - x0), 0, 1)
    v = np.clip((np.asarray(z, float) - z0) / (z1 - z0), 0, 1)
    Bu, Bv = _basis_fast(nu, s.udeg, u), _basis_fast(nv, s.vdeg, v)
    Du, Dv = _basis_fast(nu, s.udeg, u, 1), _basis_fast(nv, s.vdeg, v, 1)
    gx = np.einsum("ai,ij,aj->a", Du, s.height_poles, Bv) / (x1 - x0)
    gz = np.einsum("ai,ij,aj->a", Bu, s.height_poles, Dv) / (z1 - z0)
    return gx, gz


def height_sdf(s, side=+1):
    """A signed distance (near enough: first order, exact on a plane) to a
    height-field surface from `fair_patch`, negative on the -y side (side
    +1: the solid is behind the surface, y below it) or the +y side (-1)."""
    def f(P):
        P = np.asarray(P, float)
        h = s.height(P[:, 0], P[:, 2])
        gx, gz = s.height_grad(P[:, 0], P[:, 2])
        return side * (P[:, 1] - h) / np.sqrt(1.0 + gx * gx + gz * gz)
    return f


# ---- networks and lofts -----------------------------------------------------

def _cardinal(knots, t, periodic):
    """(len(t), len(knots)) weights: cubic spline interpolation through
    values at `knots` (0..1), evaluated at t, as a linear map (each column
    is the spline through a unit value at one knot). Periodic splines treat
    1 as 0; open ones are not-a-knot."""
    from scipy.interpolate import CubicSpline
    knots = np.asarray(knots, float)
    n = len(knots)
    if n == 1:
        return np.ones((len(t), 1))
    if n == 2 and not periodic:
        a = (np.asarray(t) - knots[0]) / (knots[1] - knots[0])
        return np.column_stack([1 - a, a])
    W = np.zeros((len(t), n))
    for j in range(n):
        y = np.zeros(n)
        y[j] = 1.0
        if periodic:
            cs = CubicSpline(np.r_[knots, knots[0] + 1.0], np.r_[y, y[0]], bc_type="periodic")
            W[:, j] = cs(np.mod(np.asarray(t) - knots[0], 1.0) + knots[0])
        else:
            bc = "not-a-knot" if n > 3 else "natural"
            W[:, j] = CubicSpline(knots, y, bc_type=bc)(t)
    return W


def network(u_curves, v_curves, u_at, v_at, uperiodic=False, vperiodic=False, samples=(80, 80),
            poles=(24, 24), fair=1e-6):
    """A Gordon surface through a curve network, then one B-spline surface
    fitted to it.

    `u_curves`: curves running along u (callables t -> (k, 3) points, t in
    0..1, e.g. Curve), one at each v in `v_at`; `v_curves`: running along
    v, one at each u in `u_at`. The curves must meet: u_curves[i](u_at[j])
    == v_curves[j](v_at[i]) (`loft` makes them). The Gordon surface
    S = Lu + Lv - T (Gordon 1969) interpolates every curve exactly; the
    fitted B-spline lies within `.fit["maxDeviation"]` of it."""
    mu, mv = samples
    us = np.linspace(0, 1, mu, endpoint=not uperiodic)
    vs = np.linspace(0, 1, mv, endpoint=not vperiodic)
    Cu = np.stack([np.asarray(c(us)) for c in u_curves])          # (I, mu, 3)
    Cv = np.stack([np.asarray(c(vs)) for c in v_curves])          # (J, mv, 3)
    Q = np.stack([[np.asarray(u_curves[i](np.array([u_at[j]])))[0] for j in range(len(u_at))]
                  for i in range(len(v_at))])                      # (I, J, 3)
    Wv = _cardinal(v_at, vs, vperiodic)                            # (mv, I)
    Wu = _cardinal(u_at, us, uperiodic)                            # (mu, J)
    Lu = np.einsum("bi,iak->abk", Wv, Cu)
    Lv = np.einsum("aj,jbk->abk", Wu, Cv)
    T = np.einsum("aj,bi,ijk->abk", Wu, Wv, Q)
    G = Lu + Lv - T
    s = fit_surface(G, poles, uperiodic, vperiodic, fair=fair)
    mismatch = max(float(np.linalg.norm(np.asarray(v_curves[j](np.array([v_at[i]])))[0] - Q[i, j]))
                   for i in range(len(v_at)) for j in range(len(u_at)))
    s.fit["networkMismatch"] = mismatch
    s.gordon = G
    return s


class _Polyline:
    """A closed or open polyline as a curve: t in 0..1 by arc length."""

    def __init__(self, P, closed):
        self.P = np.asarray(P, float)
        self.closed = closed
        self.t = chord_params(self.P, closed)

    def __call__(self, t):
        t = np.asarray(t, float)
        Q = np.vstack([self.P, self.P[:1]]) if self.closed else self.P
        tt = np.r_[self.t, 1.0] if self.closed else self.t
        if self.closed:
            t = np.mod(t, 1.0)
        return np.column_stack([np.interp(t, tt, Q[:, k]) for k in range(3)])


def loft(sections, v_at=None, rails=None, closed=True, n=96, poles=(24, 16), fair=1e-6, start=None):
    """A surface through closed (or open) section curves, in order along v.

    `sections`: (k, 3) point loops (or callables); each is resampled by arc
    length starting nearest `start` (a point, or a callable of the section
    index), so the sections line up. `v_at`: where each sits along v
    (default: by the distance between section centroids). `rails`: curves
    (callables v -> point, or (m, 3) polylines running from the first
    section to the last) the surface must pass through: a silhouette, a
    part line. Each section is warped smoothly round its loop so it meets
    every rail (the rail's point on that section is the section point
    nearest it), and the network of sections and rails is surfaced as a
    Gordon surface (`network`). u runs round the sections (periodic when
    closed), v along the loft."""
    secs = []
    for i, s in enumerate(sections):
        P = np.asarray(s(np.linspace(0, 1, 4 * n, endpoint=not closed)) if callable(s) else s, float)
        st = start(i) if callable(start) else start
        secs.append(resample(P, n, closed, st))
    secs = np.stack(secs)                                           # (I, n, 3)
    I = len(secs)
    if v_at is None:
        c = secs.mean(axis=1)
        d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        v_at = d / d[-1]
    v_at = np.asarray(v_at, float)
    u = np.linspace(0, 1, n, endpoint=not closed)
    if not rails:
        sec_curves = [_Polyline(P, closed) for P in secs]
        vs = np.linspace(0, 1, 64)
        Wv = _cardinal(v_at, vs, False)
        G = np.einsum("bi,iak->abk", Wv, secs)
        sf = fit_surface(G, poles, closed, False, fair=fair, u=u, v=vs)
        sf.sections = secs
        return sf
    rail_fns = []
    for r in rails:
        if callable(r):
            rail_fns.append(r)
        else:
            rail_fns.append(_Polyline(np.asarray(r, float), False))
    # the rail's point on each section (the rail point nearest the section),
    # where round the section it falls, and where along the rail
    J = len(rail_fns)
    hit = np.zeros((I, J, 3))
    t_hit = np.zeros((I, J))
    u_at_each = np.zeros((I, J))
    tr = np.linspace(0, 1, 801)
    for j, rf in enumerate(rail_fns):
        R = rf(tr)
        for i in range(I):
            d = np.linalg.norm(R[:, None, :] - secs[i][None, :, :], axis=-1)
            a, b = np.unravel_index(np.argmin(d), d.shape)
            hit[i, j], t_hit[i, j], u_at_each[i, j] = R[a], tr[a], u[b]
    u_at = np.median(u_at_each, axis=0)
    order = np.argsort(u_at)
    u_at, rail_fns, hit, t_hit = u_at[order], [rail_fns[k] for k in order], hit[:, order], t_hit[:, order]
    # warp each section so it passes through every rail at u_at
    W = _cardinal(u_at, u, closed)                                  # (n, J)
    warped = []
    for i in range(I):
        sec = _Polyline(secs[i], closed)
        warped.append(secs[i] + W @ (hit[i] - sec(u_at)))
    warped = np.stack(warped)
    sec_curves = [_Polyline(P, closed) for P in warped]
    # each rail as a curve in v: the rail itself, reparameterized so it
    # reaches each section's hit at that section's v
    from scipy.interpolate import PchipInterpolator
    rail_curves = []
    for j in range(J):
        tv = PchipInterpolator(v_at, t_hit[:, j])
        rail_curves.append(lambda v, _f=rail_fns[j], _t=tv: _f(np.clip(_t(np.asarray(v, float)), 0, 1)))
    sf = network(sec_curves, rail_curves, u_at, v_at, uperiodic=closed, samples=(n, 80), poles=poles, fair=fair)
    sf.sections = warped
    sf.rail_u = u_at
    return sf


# ---- OpenCascade: faces, fills, solids, meshes, STEP --------------------------

def face(s, tol=1e-6):
    """The OpenCascade face of a Surface (or a Geom surface)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    g = s.geom if isinstance(s, Surface) else s
    return BRepBuilderAPI_MakeFace(g, tol).Face()


_CONT = {"G0": "GeomAbs_C0", "G1": "GeomAbs_G1", 0: "GeomAbs_C0", 1: "GeomAbs_G1"}


def fill(boundary, continuity="G1", points=(), degree=3, n_on_curve=15, iterations=2, max_degree=8,
         max_segments=9, tol_3d=1e-4, tol_ang=0.01, tol_curv=0.1):
    """An N-sided patch over a closed boundary.

    `boundary`: a list of (edge, support face or None, continuity) or of
    edges (then `continuity` for all, held to the face each edge already
    bounds when one is given as (edge, face)). An edge with a support face
    is held to it G0 (position), G1 (tangent plane) or G2 (curvature); one
    without is a free boundary curve. G0 and G1 go to OpenCascade's
    BRepFill_Filling; that cannot hold a bounded edge G2, so a boundary
    with any G2 edge is built by `cap` (the variational patch, which also
    takes G0 and G1 edges and is the fairer of the two). `points`: (k, 3)
    points the patch passes through (G0/G1 only). Returns (face, {"G0",
    "G1", "G2"}: the largest deviation from each constraint, mm / radians /
    1/mm)."""
    _occ()
    conts = [(it[2] if isinstance(it, tuple) and len(it) > 2 else continuity) for it in boundary]
    if any(c in ("G2", 2) for c in conts):
        if len(points):
            raise ValueError("fill: a G2 fill (cap) takes no interior points")
        face_, err = cap([(it if isinstance(it, tuple) else (it, None)) for it in boundary], continuity)
        return face_, {k: err[k] for k in ("G0", "G1", "G2")} | {"G1": float(np.radians(err["G1"]))}
    from OCP import GeomAbs
    from OCP.BRepFill import BRepFill_Filling
    from OCP.gp import gp_Pnt
    f = BRepFill_Filling(degree, n_on_curve, iterations, False, tol_3d, 1e-5, tol_ang, tol_curv,
                         max_degree, max_segments)
    for item in boundary:
        if isinstance(item, tuple):
            e = item[0]
            sup = item[1] if len(item) > 1 else None
            c = item[2] if len(item) > 2 else continuity
        else:
            e, sup, c = item, None, continuity
        if c not in _CONT:
            raise ValueError(f"fill: continuity is G0, G1 or G2, got {c!r}")
        order = getattr(GeomAbs, _CONT[c])
        if sup is None:
            f.Add(e, GeomAbs.GeomAbs_C0, True)
        else:
            f.Add(e, sup, order, True)
    for p in points:
        f.Add(gp_Pnt(*map(float, p)))
    f.Build()
    if not f.IsDone():
        raise RuntimeError("fill: OpenCascade could not build the patch")
    err = {"G0": float(f.G0Error()), "G1": float(f.G1Error()), "G2": float(f.G2Error())}
    return f.Face(), err


def wire_of(edges):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeWire
    w = BRepBuilderAPI_MakeWire()
    for e in edges:
        w.Add(e)
    return w.Wire()


def _edge_face_map():
    from OCP.OCP.collections import IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as Map
    return Map()


def boundary_edges(shape):
    """Free edges of a face or shell (bounding one face only)."""
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    m = _edge_face_map()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, m)
    from OCP.BRep import BRep_Tool
    from OCP.TopoDS import TopoDS
    out = []
    for i in range(1, m.Extent() + 1):
        faces = list(m.FindFromIndex(i))
        if len(faces) != 1:
            continue
        e = TopoDS.Edge(m.FindKey(i))
        if BRep_Tool.IsClosed_s(e, TopoDS.Face(faces[0])):     # a periodic face's seam
            continue
        if BRep_Tool.Degenerated_s(e):                         # a pole (a tube's tip, a sphere's end): one point, not a gap
            continue
        out.append(e)
    return out


def free_edge_report(shape, limit=20):
    """Where the free edges are: [{"at": midpoint, "length": mm, "gap": distance
    to the nearest other free edge}], longest first, and the worst gap (the
    largest nearest-neighbour distance: roughly how far apart the faces that
    should meet are)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    es = boundary_edges(shape)
    info = []
    for e in es:
        c = BRepAdaptor_Curve(e)
        a, b = c.FirstParameter(), c.LastParameter()
        mid = c.Value(0.5 * (a + b))
        n = 8
        pts = np.array([[q.X(), q.Y(), q.Z()] for q in (c.Value(a + (b - a) * k / n) for k in range(n + 1))])
        info.append((np.array([mid.X(), mid.Y(), mid.Z()]), float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())))
    mids = np.array([i[0] for i in info]).reshape(-1, 3)
    out = []
    for k, (m, L) in enumerate(info):
        d = np.linalg.norm(mids - m, axis=1)
        d[k] = np.inf
        out.append({"at": [round(float(x), 3) for x in m], "length": round(L, 3), "gap": round(float(d.min()), 4) if len(d) > 1 else None})
    out.sort(key=lambda r: -r["length"])
    gaps = [r["gap"] for r in out if r["gap"] is not None]
    return {"count": len(out), "edges": out[:limit], "worstGap": max(gaps) if gaps else None}


def sew_solid(faces, tol=1e-3):
    """Faces sewn into one closed solid (raises if they do not close)."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.ShapeFix import ShapeFix_Solid
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL
    from OCP.TopoDS import TopoDS, TopoDS_Shell
    sh = sew(faces, tol)
    if not sh.IsNull() and sh.ShapeType() == TopAbs_FACE:
        # A single closed revolution (e.g. a torus) sews to the face itself.
        # Only a shell lets IsClosed check whether every edge is paired.
        shell = TopoDS_Shell()
        builder = BRep_Builder()
        builder.MakeShell(shell)
        builder.Add(shell, sh)
    elif not sh.IsNull() and sh.ShapeType() == TopAbs_SHELL:
        shell = TopoDS.Shell(sh)
    else:
        # Taking just the first shell of a compound would discard other faces.
        raise RuntimeError("sew_solid: the faces did not sew into one shell")
    if not BRep_Tool.IsClosed_s(shell):
        fr = free_edge_report(shell, limit=3)
        first = fr["edges"][0] if fr["edges"] else {}
        raise RuntimeError(f"sew_solid: the shell has unpaired edges: {fr['count']} free, worst gap {fr['worstGap']} mm "
                           f"(tolerance {tol}), longest at {first.get('at')} length {first.get('length')} mm; "
                           f"S.free_edge_report(shell) lists them")
    shell.Closed(True)
    solid = BRepBuilderAPI_MakeSolid(shell).Solid()
    fx = ShapeFix_Solid(solid)
    fx.Perform()
    result = fx.Solid()
    if not BRepCheck_Analyzer(result).IsValid():
        raise RuntimeError("sew_solid: the sewn solid is invalid")
    return result


def sew(faces, tol=1e-3):
    """Faces (or Surfaces) sewn along their shared edges into one shape (a
    shell, open or closed), for `surfacequality.edge_continuity`, meshing
    or STEP. `sew_solid` when they close."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    sw = BRepBuilderAPI_Sewing(tol)
    for f in faces:
        sw.Add(f.face() if isinstance(f, Surface) else f)
    sw.Perform()
    return sw.SewedShape()


def mesh(shape, tolerance=0.02, angle=0.1):
    """A trimesh of any OpenCascade shape (or Surface), tessellated to
    `tolerance` mm."""
    import trimesh
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    if isinstance(shape, Surface):
        shape = shape.face()
    BRepMesh_IncrementalMesh(shape, tolerance, False, angle, True)
    V, F, off = [], [], 0
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        fc = TopoDS.Face(ex.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(fc, loc)
        if tri is not None:
            tr = loc.Transformation()
            pts = np.array([[p.X(), p.Y(), p.Z()] for p in
                            (tri.Node(i).Transformed(tr) for i in range(1, tri.NbNodes() + 1))])
            T = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)]) - 1
            if fc.Orientation() == TopAbs_REVERSED:
                T = T[:, ::-1]
            V.append(pts)
            F.append(T + off)
            off += len(pts)
        ex.Next()
    if not V:
        return trimesh.Trimesh()
    m = trimesh.Trimesh(np.vstack(V), np.vstack(F), process=True)
    m.merge_vertices(digits_vertex=5)
    return m


def _write_full_precision_step(transfer, path):
    """Format the transferred model locally, without changing OCCT's global
    STEP settings. Checked on translated planar C3 joins and Porsche panels."""
    from io import BytesIO
    from pathlib import Path
    from OCP.StepData import StepData_StepWriter

    writer = StepData_StepWriter(transfer.Model())
    # One leading digit and 16 decimal places round-trip a binary64.
    # Suppressing trailing zeros can truncate the exponent on long fields.
    writer.FloatWriter().SetFormat("%.16E")
    writer.FloatWriter().SetZeroSuppress(False)
    writer.SendModel(transfer.WS().Protocol())
    stream = BytesIO()
    if not writer.Print(stream):
        raise RuntimeError(f"write_step: could not serialize {path}")
    Path(path).write_bytes(stream.getbuffer())


def write_step(shapes, path, names=None, *, full_precision=False):
    """Write OpenCascade shapes (or Surfaces) with their UV trim curves. Use
    `full_precision=True` for 17 significant digits when rounding control
    points would disturb a curvature comb on readback."""
    from OCP.BRep import BRep_Builder
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Controller, STEPControl_Writer
    from OCP.TopoDS import TopoDS_Compound
    if not isinstance(shapes, (list, tuple)):
        shapes = [shapes]
    comp = TopoDS_Compound()
    b = BRep_Builder()
    b.MakeCompound(comp)
    for s in shapes:
        b.Add(comp, s.face() if isinstance(s, Surface) else s)
    # Compact STEP exports can leave pcurves disabled process-wide.
    # Reprojecting a 3D edge on import can lose even an exact UV side.
    STEPControl_Controller.Init_s()
    mode = "write.surfacecurve.mode"
    previous = Interface_Static.IVal_s(mode)
    if previous != 1 and not Interface_Static.SetIVal_s(mode, 1):
        raise RuntimeError("write_step: could not enable STEP surface curves")
    try:
        w = STEPControl_Writer()
        if w.Transfer(comp, STEPControl_AsIs) != IFSelect_RetDone:
            raise RuntimeError(f"write_step: could not transfer shapes for {path}")
    finally:
        if previous != 1:
            Interface_Static.SetIVal_s(mode, previous)
    if full_precision:
        _write_full_precision_step(w, path)
    elif w.Write(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"write_step: could not write {path}")
    return str(path)


def sdf(shape, pitch=0.5, bounds=None, band=3.0, interp="linear"):
    """A signed distance function (callable on (N, 3) points, mm, negative
    inside) of a closed solid or watertight mesh: exact within `band` mm of
    the skin (to the tessellation, 0.01 mm), sampled on a `pitch` grid and
    trilinear between nodes. For field pipelines that cut, shell and split
    a skin drawn here.

    Beyond `band` the grid holds a voxel distance transform, which steps.
    A smooth blend (smin with radius k) reads the field up to k away, so
    give it band >= k (and bounds that reach that far: outside the grid the
    field is only the distance to the grid's box), or the blend inherits the
    steps as ripples. And with
    interp="cubic" the field between nodes is a cubic spline (C2), so a
    blended surface has no kinks at the grid's planes either (trilinear
    leaves its gradient stepping every `pitch`, which shows in reflections)."""
    import trimesh
    from scipy.interpolate import RegularGridInterpolator
    m = shape if isinstance(shape, trimesh.Trimesh) else mesh(shape, tolerance=min(0.01, 0.05 * pitch))
    if bounds is not None:
        lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    else:
        lo, hi = m.bounds
    F, org, p = _sdf_grid(m, lo - 4 * pitch, hi + 4 * pitch, pitch, band)
    axes = [org[i] + np.arange(F.shape[i]) * p for i in range(3)]
    far = float(np.abs(F).max())
    if interp == "cubic":
        from scipy import ndimage
        coef = ndimage.spline_filter(F.astype(np.float64), order=3, mode="nearest")

        def gi(Q):
            return ndimage.map_coordinates(coef, ((Q - org) / p).T, order=3, prefilter=False, mode="nearest")
    elif interp == "linear":
        gi = RegularGridInterpolator(axes, F, bounds_error=False, fill_value=None)
    else:
        raise ValueError(f"interp: 'linear' or 'cubic', not {interp!r}")

    def f(P):
        P = np.asarray(P, float)
        Q = np.clip(P, [a[0] for a in axes], [a[-1] for a in axes])
        out = gi(Q)
        # outside the grid: distance to the grid box plus the boundary value
        d = np.linalg.norm(P - Q, axis=1)
        return np.where(d > 0, np.maximum(out, 0) + d, out)
    f.mesh, f.grid, f.far = m, (F, org, p), far
    return f


def _sdf_grid(m, lo, hi, p, band):
    """Signed distance on a grid: sign from the winding number, distance
    exact (point to triangle) within `band`, a Euclidean transform beyond."""
    import igl
    from scipy import ndimage
    n = np.ceil((hi - lo) / p).astype(int) + 1
    axes = [lo[i] + np.arange(n[i]) * p for i in range(3)]
    V = np.asarray(m.vertices, float)
    Fc = np.asarray(m.faces, np.int64)
    inside = np.zeros(tuple(n), bool)
    yz = np.stack(np.meshgrid(axes[1], axes[2], indexing="ij"), -1).reshape(-1, 2)
    step = max(1, int(3_000_000 // len(yz)))
    for i in range(0, n[0], step):
        xs = axes[0][i:i + step]
        P = np.column_stack([np.repeat(xs, len(yz)), np.tile(yz, (len(xs), 1))])
        w = igl.fast_winding_number(V, Fc, P)
        inside[i:i + len(xs)] = (np.abs(w) > 0.5).reshape(len(xs), n[1], n[2])
    F = (ndimage.distance_transform_edt(~inside) - ndimage.distance_transform_edt(inside)) * p
    near = np.abs(F) <= band + p
    idx = np.nonzero(near)
    P = lo + np.column_stack(idx) * p
    out = np.empty(len(P))
    for s in range(0, len(P), 2_000_000):
        d2 = igl.point_mesh_squared_distance(P[s:s + 2_000_000], V, Fc)[0]
        out[s:s + 2_000_000] = np.sqrt(np.maximum(d2, 0))
    F[idx] = np.where(inside[idx], -out, out)
    return F.astype(np.float32), lo, p


# ---- curvature-continuous blends, caps, cuts and edits -----------------------
#
# What follows joins surfaces the way a surfacing artist does: a blend or a
# cap that carries the neighbours' curvature across the edge (G2), so a
# reflection runs over the join without a bend, and edits that move a
# surface and leave it as fair as before.

def _edge_frames(face, edge, s):
    """`_edge_frame1` along one edge, or along several that run head to
    tail (a list): walked as one curve by arc length."""
    if not isinstance(edge, (list, tuple)):
        return _edge_frame1(face, edge, s)
    if len(edge) == 1:
        return _edge_frame1(face, edge[0], s)
    probes = [_edge_frame1(face, e, np.array([0.0, 1.0])) for e in edge]
    scale = max(sum(q["length"] for q in probes), 1e-9)
    order = _chain([(q["polyline"][0], q["polyline"][-1]) for q in probes], 1e-3 * scale)
    lens = np.array([probes[i]["length"] for i, _ in order])
    cum = np.r_[0.0, np.cumsum(lens)] / lens.sum()
    s = np.asarray(s, float)
    k = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(order) - 1)
    out = None
    for j, (i, rev) in enumerate(order):
        sel = np.nonzero(k == j)[0]
        if not len(sel):
            continue
        loc = np.clip((s[sel] - cum[j]) / max(cum[j + 1] - cum[j], 1e-30), 0, 1)
        fr = _edge_frame1(face, edge[i], 1.0 - loc if rev else loc)
        if out is None:
            out = {key: np.zeros((len(s),) + v.shape[1:]) for key, v in fr.items() if isinstance(v, np.ndarray) and key != "polyline"}
        for key in out:
            out[key][sel] = fr[key]
    line = np.vstack([probes[i]["polyline"][::-1] if rev else probes[i]["polyline"] for i, rev in order])
    out["polyline"] = line
    out["length"] = float(lens.sum())
    out["closed"] = bool(np.linalg.norm(line[0] - line[-1]) < 1e-6 * max(out["length"], 1.0))
    return out


def _edge_frame1(face, edge, s):
    """Along an edge of a face, at arc-length fractions `s` (0..1): the
    points P, the face's unit normal N, the unit direction d in the tangent
    plane square to the edge and pointing out of the face, the second
    derivative c2 of the face's own curve leaving in that direction (so a
    curve that starts with d and c2 continues the face G2), and what the
    face's second fundamental form needs (J: 3D tangent -> uv step, II: its
    2x2 matrix about N)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Vec
    from OCP.TopAbs import TopAbs_IN
    ce = BRepAdaptor_Curve(edge)
    t0, t1 = ce.FirstParameter(), ce.LastParameter()
    tt = np.linspace(t0, t1, 4001)
    pts = np.array([[q.X(), q.Y(), q.Z()] for q in (ce.Value(float(a)) for a in tt)])
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    length = float(arc[-1])
    t = np.interp(np.asarray(s, float), arc / max(length, 1e-30), tt)
    n = len(t)
    closed = bool(np.linalg.norm(pts[0] - pts[-1]) < 1e-7 * max(length, 1.0))
    if face is None:                       # a free curve: position and tangent only
        Pf, Tf = np.zeros((n, 3)), np.zeros((n, 3))
        p, tv = gp_Pnt(), gp_Vec()
        for i, ti in enumerate(t):
            ce.D1(float(ti), p, tv)
            Pf[i] = (p.X(), p.Y(), p.Z())
            Tf[i] = np.array([tv.X(), tv.Y(), tv.Z()]) / max(tv.Magnitude(), 1e-30)
        zz = np.zeros((n, 3))
        return {"P": Pf, "T": Tf, "N": zz, "d": zz, "c2": zz, "J": np.zeros((n, 2, 3)), "II": np.zeros((n, 2, 2)),
                "uv": np.zeros((n, 2)), "length": length, "closed": closed, "polyline": pts}
    surf = BRep_Tool.Surface_s(face)
    c2d = BRep_Tool.CurveOnSurface_s(edge, face, 0.0, 0.0)
    if c2d is None:
        raise ValueError("the edge does not lie on the face (no curve in the face's parameters)")
    P, T, N, D, C2 = (np.zeros((n, 3)) for _ in range(5))
    J, II, UV = np.zeros((n, 2, 3)), np.zeros((n, 2, 2)), np.zeros((n, 2))
    p, tv = gp_Pnt(), gp_Vec()
    q, su, sv, suu, svv, suv = gp_Pnt(), gp_Vec(), gp_Vec(), gp_Vec(), gp_Vec(), gp_Vec()
    v3 = lambda g: np.array([g.X(), g.Y(), g.Z()])   # noqa: E731
    for i, ti in enumerate(t):
        ce.D1(float(ti), p, tv)
        uv = c2d.Value(float(ti))
        surf.D2(uv.X(), uv.Y(), q, su, sv, suu, svv, suv)
        Su, Sv, Suu, Svv, Suv = v3(su), v3(sv), v3(suu), v3(svv), v3(suv)
        nn = np.cross(Su, Sv)
        nn /= max(np.linalg.norm(nn), 1e-30)
        tg = v3(tv)
        tg /= max(np.linalg.norm(tg), 1e-30)
        d = np.cross(nn, tg)
        d /= max(np.linalg.norm(d), 1e-30)
        Ji = np.linalg.pinv(np.column_stack([Su, Sv]))
        P[i], T[i], N[i], D[i], J[i], UV[i] = v3(q), tg, nn, d, Ji, (uv.X(), uv.Y())
        II[i] = [[nn @ Suu, nn @ Suv], [nn @ Suv, nn @ Svv]]
    # which way is out of the face: step in uv from the middle sample
    k = n // 2
    w = J[k] @ D[k]
    ub = [surf.Bounds()[i] for i in range(4)]
    span = max(min(abs(ub[1] - ub[0]), abs(ub[3] - ub[2])), 1e-9)
    span = span if np.isfinite(span) and span < 1e50 else 1.0
    eps = 1e-3 * span / max(np.linalg.norm(w), 1e-30)
    inside = BRepClass_FaceClassifier(face, gp_Pnt2d(*(UV[k] + eps * w)), 1e-9).State() == TopAbs_IN
    outside = BRepClass_FaceClassifier(face, gp_Pnt2d(*(UV[k] - eps * w)), 1e-9).State() == TopAbs_IN
    if inside and not outside:
        D = -D
    W = np.einsum("nij,nj->ni", J, D)
    surf_c2 = np.zeros((n, 3))
    for i, ti in enumerate(t):
        surf.D2(UV[i, 0], UV[i, 1], q, su, sv, suu, svv, suv)
        surf_c2[i] = W[i, 0] ** 2 * v3(suu) + 2 * W[i, 0] * W[i, 1] * v3(suv) + W[i, 1] ** 2 * v3(svv)
    return {"P": P, "T": T, "N": N, "d": D, "c2": surf_c2, "J": J, "II": II, "uv": UV, "length": length,
            "closed": closed, "polyline": pts}


def _polyline_distance(Q, P):
    """Distance from each point of Q to the polyline P."""
    A, B = P[:-1], P[1:]
    AB = B - A
    L2 = np.maximum((AB * AB).sum(1), 1e-30)
    out = np.empty(len(Q))
    for i in range(0, len(Q), 256):
        q = Q[i:i + 256]
        tt = np.clip(np.einsum("qsk,sk->qs", q[:, None, :] - A[None], AB) / L2, 0, 1)
        d = np.linalg.norm(q[:, None, :] - (A[None] + tt[..., None] * AB[None]), axis=-1)
        out[i:i + 256] = d.min(1)
    return out


_BEZ3 = np.array([[1 / 5, 1 / 10, 1 / 30], [1 / 10, 2 / 15, 1 / 10], [1 / 30, 1 / 10, 1 / 5]])   # quadratic Bernstein Gram


def _section_poles(fa, fb, la, lb, ca, cb):
    """The six poles of every quintic section from side a to side b, for
    lead lengths la, lb (mm): position, direction and (for G2) the face's
    own second derivative at each end."""
    ka = 1.0 if ca == "G2" else 0.0
    kb = 1.0 if cb == "G2" else 0.0
    la, lb = la[..., None], lb[..., None]
    Q0 = fa["P"] + 0 * la
    Q1 = Q0 + la * fa["d"] / 5
    Q2 = Q0 + 2 * la * fa["d"] / 5 + ka * la ** 2 * fa["c2"] / 20
    Q5 = fb["P"] + 0 * lb
    Q4 = Q5 + lb * fb["d"] / 5
    Q3 = Q5 + 2 * lb * fb["d"] / 5 + kb * lb ** 2 * fb["c2"] / 20
    return np.stack([Q0, Q1, Q2, Q3, Q4, Q5], axis=-2)


def _smooth1d(x, closed, passes):
    x = np.array(x, float)
    for _ in range(passes):
        if closed:
            x = 0.25 * np.roll(x, 1) + 0.5 * x + 0.25 * np.roll(x, -1)
        else:
            y = x.copy()
            y[1:-1] = 0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:]
            x = y
    return x


def blend(a, b, continuity="G2", lead=1.0, n=24, tol=5e-4, max_n=400):
    """One surface across the gap between two edges, continuing both faces.

    `a`, `b`: (face, edge), the edge on that face's boundary (or cut into
    it, `cut`). `continuity`: "G2" (default: position, tangent plane and
    curvature carried over from each face, so a reflection crosses both
    joins without a bend), "G1" or "G0", or a pair, one for each side.

    Every section across the blend is a quintic curve that leaves face a
    as that face's own curve would (same direction, same curvature) and
    arrives on face b the same way. How far each face's shape reaches into
    the blend (the lead) is not drawn: it is the length that makes the
    section change its curvature least (the least integral of its third
    derivative squared), found for every section and smoothed along the
    edge. `lead` scales it (a number or a pair): above 1 the faces carry
    further and the middle tightens, below 1 the blend turns sooner and
    sits flatter against the gap.

    The edges are walked by arc length, b turned (and, for closed loops,
    rotated) to line up with a. Returns a Surface (u along the edges, cubic;
    v across, quintic) with `.fit` = {"G0": the largest gap to either edge,
    mm, "lead": mean leads, "sections": how many}; sew it between the
    faces. Sections are added until the gap is under `tol`."""
    _occ()
    ca, cb = (continuity, continuity) if isinstance(continuity, str) else continuity
    for c in (ca, cb):
        if c not in ("G0", "G1", "G2"):
            raise ValueError(f"blend: continuity is G0, G1 or G2, got {c!r}")
    la_s, lb_s = (float(lead), float(lead)) if np.isscalar(lead) else map(float, lead)
    probe_a = _edge_frames(a[0], a[1], np.linspace(0, 1, 65))
    probe_b = _edge_frames(b[0], b[1], np.linspace(0, 1, 65))
    closed = probe_a["closed"] and probe_b["closed"]
    # how b's walk maps onto a's: direction, and for loops the start
    Pa, Pb = probe_a["P"][:-1], probe_b["P"][:-1]
    best = (np.inf, 1, 0.0)
    for sgn in (1, -1):
        Q = Pb if sgn == 1 else probe_b["P"][::-1][:-1]
        for sh in (range(64) if closed else [0]):
            c = float(np.linalg.norm(Pa - np.roll(Q, -sh, axis=0), axis=1).sum())
            if not closed:
                c = float(np.linalg.norm(probe_a["P"] - (probe_b["P"] if sgn == 1 else probe_b["P"][::-1]), axis=1).sum())
            if c < best[0]:
                best = (c, sgn, sh / 64.0)
    _, sgn, shift = best
    leads = None
    while True:
        s = np.linspace(0, 1, n, endpoint=False) if closed else _greville(n, 3)
        sb = np.mod(s + shift, 1.0) if sgn == 1 else np.mod(1.0 - s - shift, 1.0)
        if not closed:
            sb = s if sgn == 1 else 1.0 - s
        fa, fb = _edge_frames(a[0], a[1], s), _edge_frames(b[0], b[1], sb)
        if ca == "G0" or cb == "G0":
            gap = fb["P"] - fa["P"]
            gdir = gap / np.maximum(np.linalg.norm(gap, axis=1, keepdims=True), 1e-30)
            if ca == "G0":
                fa = {**fa, "d": gdir}
            if cb == "G0":
                fb = {**fb, "d": -gdir}
        L = np.linalg.norm(fb["P"] - fa["P"], axis=1)
        # the lead that changes curvature least, per section
        g = np.linspace(0.25, 1.75, 13)
        ka, kb = np.meshgrid(g, g, indexing="ij")
        la = ka[None] * L[:, None, None]
        lb = kb[None] * L[:, None, None]
        Q = _section_poles({k: v[:, None, None, :] for k, v in fa.items() if k in ("P", "d", "c2")},
                           {k: v[:, None, None, :] for k, v in fb.items() if k in ("P", "d", "c2")}, la, lb, ca, cb)
        D3 = Q[..., 3:, :] - 3 * Q[..., 2:5, :] + 3 * Q[..., 1:4, :] - Q[..., 0:3, :]
        en = np.einsum("...ik,ij,...jk->...", D3, _BEZ3, D3).reshape(n, -1)
        j = en.argmin(1)
        if leads is None:
            # found once, on the first (coarse) walk, and smoothed along the
            # edge; finer walks read it off, so the lead does not ripple
            leads = (s.copy(), _smooth1d(ka.ravel()[j] * L, closed, 8), _smooth1d(kb.ravel()[j] * L, closed, 8))
        per = 1.0 if closed else None
        la = np.interp(s, leads[0], leads[1], period=per) * la_s
        lb = np.interp(s, leads[0], leads[2], period=per) * lb_s
        Q = _section_poles(fa, fb, la, lb, ca, cb)                    # (n, 6, 3)
        B = basis(n, 3, closed, s)
        poles = np.linalg.solve(B, Q.reshape(n, -1)).reshape(n, 6, 3)
        sf = Surface(poles, 3, 5, uperiodic=closed)
        um = np.linspace(0, 1, 4 * n + 1)[:-1] + 0.5 / (4 * n)
        ga = _polyline_distance(sf(um, np.array([0.0]))[:, 0], probe_a["polyline"]).max()
        gb = _polyline_distance(sf(um, np.array([1.0]))[:, 0], probe_b["polyline"]).max()
        if max(ga, gb) <= tol or n >= max_n:
            break
        n = min(max_n, int(np.ceil(n * 1.6)))
    sf.fit = {"G0": float(max(ga, gb)), "lead": [float(la.mean()), float(lb.mean())], "sections": int(n),
              "continuity": [ca, cb]}
    return sf


def _chain(ends, tol):
    """Order open edges (by their end points) head to tail round a loop:
    [(index, reversed)]."""
    left = list(range(len(ends)))
    order = [(left.pop(0), False)]
    tip = ends[order[0][0]][1]
    while left:
        dist = [(min(np.linalg.norm(ends[i][0] - tip), np.linalg.norm(ends[i][1] - tip)), i) for i in left]
        dmin, i = min(dist)
        if dmin > tol:
            raise ValueError(f"the boundary edges do not close into one loop (a gap of {dmin:.3g} mm)")
        rev = np.linalg.norm(ends[i][1] - tip) < np.linalg.norm(ends[i][0] - tip)
        order.append((i, rev))
        tip = ends[i][0] if rev else ends[i][1]
        left.remove(i)
    return order


def _curve2d(points, closed):
    """A cubic B-spline through 2D points (a curve in a surface's
    parameters), periodic when closed."""
    from OCP.Geom2d import Geom2d_BSplineCurve
    from OCP.gp import gp_Pnt2d
    from OCP.OCP.collections import Array1_gp_Pnt2d
    P = np.asarray(points, float)
    n = len(P)
    t = np.linspace(0, 1, n, endpoint=False) if closed else _greville(n, 3)
    C = np.linalg.solve(basis(n, 3, closed, t), P)
    arr = Array1_gp_Pnt2d(1, n)
    for i, c in enumerate(C):
        arr.SetValue(i + 1, gp_Pnt2d(float(c[0]), float(c[1])))
    k, m = _knots(n, 3, closed)
    return Geom2d_BSplineCurve(arr, _arr1(k), _arr1(m, "int"), 3, closed), t


def _edge_on(surface, points_uv, closed):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.BRepLib import BRepLib
    c2, _ = _curve2d(points_uv, closed)
    e = BRepBuilderAPI_MakeEdge(c2, surface).Edge()
    BRepLib.BuildCurves3d_s(e)
    return e


def _area(shape):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, g)
    return float(g.Mass())


def cap(boundary, continuity="G2", poles=(20, 20), energy=None, tol=2e-4, max_poles=56, margin=0.2, degree=3,
        weights=(1e4, 1e3, 1e2),
        samples=None, lead=1.0, steep=2.0):
    """An N-sided patch over a closed boundary that carries its neighbours'
    curvature across: one B-spline surface, trimmed to the boundary.

    `boundary`: [(edge, face)] or [(edge, face, "G0" | "G1" | "G2")], the
    edges closing one loop, each on the face it bounds. The patch is the
    fairest surface (`energy`, see `_energy`) that meets every edge in
    position, shares the neighbour's tangent plane there (G1) and its
    curvature square to the edge (G2). With position and tangent plane held
    all along an edge, the curvature along the edge is already shared, so
    the one direction across it completes curvature continuity.

    The patch is laid over the boundary's best plane (it must project onto
    that plane as a simple loop) and is free in all three coordinates, so a
    tube's end closes as a dome that leaves the tube's wall tangent. Poles
    are added until every edge is met within `tol` mm.

    Returns (face, {"G0" mm, "G1" degrees, "G2" 1/mm: the largest departure
    from each, measured between the constraint points, "poles"})."""
    _occ()
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from scipy import sparse
    items = []
    for it in boundary:
        if not isinstance(it, tuple):
            it = (it, None)
        e, f = it[0], it[1] if len(it) > 1 else None
        c = (it[2] if len(it) > 2 else continuity) if f is not None else "G0"
        if c not in ("G0", "G1", "G2"):
            raise ValueError(f"cap: continuity is G0, G1 or G2, got {c!r}")
        items.append((e, f, c))
    if energy is None:
        energy = "jerk" if any(c == "G2" for _, _, c in items) else "bending"
    lengths = []
    for e, f, c in items:
        ce = BRepAdaptor_Curve(e)
        tt = np.linspace(ce.FirstParameter(), ce.LastParameter(), 200)
        pts = np.array([[q.X(), q.Y(), q.Z()] for q in (ce.Value(float(a)) for a in tt)])
        lengths.append(float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()))
    total = sum(lengths)

    def frames(per_len):
        out = []
        for (e, f, c), ln in zip(items, lengths):
            m = max(9, int(np.ceil(per_len * ln / total)))
            fr = _edge_frames(f, e, np.linspace(0, 1, m))
            if fr["closed"]:
                fr = {k: (v[:-1] if isinstance(v, np.ndarray) and len(v) == m else v) for k, v in fr.items()}
            fr["cont"] = c
            out.append(fr)
        return out

    probe = frames(120)
    allP = np.vstack([fr["P"] for fr in probe])
    c0 = allP.mean(0)
    _, _, Vt = np.linalg.svd(allP - c0, full_matrices=False)
    e1, e2 = Vt[0], Vt[1]
    plane = lambda P: np.column_stack([(P - c0) @ e1, (P - c0) @ e2])     # noqa: E731
    uvp = plane(allP)
    lo, hi = uvp.min(0), uvp.max(0)
    pad = margin * (hi - lo).max()
    lo, hi = lo - pad, hi + pad
    su, sv = hi - lo
    Lc = float(np.sqrt(su * sv))
    nu, nv = map(int, poles)
    while True:
        m_total = int(samples or 5 * (nu + nv))
        frs = frames(m_total)
        P = np.vstack([fr["P"] for fr in frs])
        Nn = np.vstack([fr["N"] for fr in frs])
        m = len(P)
        uv = (plane(P) - lo) / (su, sv)
        # a direction across the boundary in the plane: the edge's tangent, turned
        evs = []
        ctr = (plane(P).mean(0) - lo) / (su, sv)
        off = 0
        for fr in frs:
            tp = np.column_stack([fr["T"] @ e1, fr["T"] @ e2])
            tp /= np.maximum(np.linalg.norm(tp, axis=1, keepdims=True), 1e-9)
            en_ = np.column_stack([-tp[:, 1], tp[:, 0]])
            # pointing into the loop (the way the neighbour's face continues)
            inward = (ctr - uv[off:off + len(en_)]) * (su, sv)
            en_ *= np.sign((en_ * inward).sum(1) + 1e-12)[:, None]
            evs.append(en_)
            off += len(en_)
        ev = np.vstack(evs)
        g1 = np.concatenate([np.full(len(fr["P"]), fr["cont"] != "G0") for fr in frs])
        g2 = np.concatenate([np.full(len(fr["P"]), fr["cont"] == "G2") for fr in frs])
        rb = lambda du=0, dv=0: _rowbasis(nu, nv, degree, uv[:, 0], uv[:, 1], du, dv) / (su ** du * sv ** dv)   # noqa: E731
        B0, Bu, Bv, Buu, Buv, Bvv = rb(), rb(1, 0), rb(0, 1), rb(2, 0), rb(1, 1), rb(0, 2)
        N = nu * nv
        E1 = _energy(nu, nv, degree, degree, False, False, energy, su, sv)
        E = sparse.block_diag([E1, E1, E1], format="csr")
        dot = lambda M, rowsel: sparse.hstack([sparse.diags(Nn[rowsel, k]) @ M[rowsel] for k in range(3)])   # noqa: E731
        # weights: each kind of row scaled to the energy's own size, then
        # position far above tangency above curvature
        es = float(E1.diagonal().mean())
        nrm = lambda M: max(float(M.multiply(M).sum()) / N, 1e-300)     # noqa: E731
        w0 = weights[0] * es / nrm(B0)
        w1 = weights[1] * es / nrm(Bu + Bv)
        w2 = weights[2] * es / nrm(Buu + Bvv)
        # rows, each with a right side c0 + lam c1 + lam^2 c2 in the lead lam
        z = lambda k: np.zeros(k)                                         # noqa: E731
        rows = [sparse.block_diag([B0, B0, B0])]
        rhs = [(P.T.reshape(-1), z(3 * m), z(3 * m))]
        give = [np.full(3 * m, 1.0 / w0)]
        i1 = np.nonzero(g1)[0]
        i2 = np.nonzero(g2)[0]
        Be = sparse.diags(ev[:, 0]) @ Bu + sparse.diags(ev[:, 1]) @ Bv
        Bee = sparse.diags(ev[:, 0] ** 2) @ Buu + sparse.diags(2 * ev[:, 0] * ev[:, 1]) @ Buv + sparse.diags(ev[:, 1] ** 2) @ Bvv
        if len(i1):
            # the patch leaves the edge as the neighbour arrives: across the
            # boundary its first derivative is the neighbour's own direction
            # out of its face, lam long
            # (the direction across the boundary in the plane, lifted into
            # the neighbour's tangent plane: what the patch's derivative is
            # when it continues the neighbour as laid out over the plane.
            # Where the neighbour stands steep to the plane, a tube's wall,
            # the lift runs away: there it is held to `steep` long, along
            # the neighbour's own way out.)
            pn = np.cross(e1, e2)
            e3 = np.outer(ev[:, 0], e1) + np.outer(ev[:, 1], e2)
            npn = Nn @ pn
            safe = np.where(np.abs(npn) > 1e-9, npn, 1e-9)
            lift = e3 - ((Nn * e3).sum(1) / safe)[:, None] * pn[None]
            dall = np.vstack([fr["d"] for fr in frs])
            lift *= np.sign((lift * dall).sum(1) + 1e-300)[:, None]
            ln = np.linalg.norm(lift, axis=1)
            dn = np.where((ln > steep)[:, None], steep * dall, lift)
            rows += [dot(Bu, i1), dot(Bv, i1), sparse.block_diag([Be[i1]] * 3)]
            rhs += [(z(len(i1)), z(len(i1)), z(len(i1))), (z(len(i1)), z(len(i1)), z(len(i1))),
                    (z(3 * len(i1)), dn[i1].T.reshape(-1), z(3 * len(i1)))]
            give += [np.full(2 * len(i1), 1.0 / w1), np.full(3 * len(i1), 1.0 / w1)]
        if len(i2):
            wn = np.einsum("nij,nj->ni", np.vstack([fr["J"] for fr in frs]), dn)
            kn = np.einsum("ni,nij,nj->n", wn, np.vstack([fr["II"] for fr in frs]), wn)
            rows.append(dot(Bee, i2))
            rhs.append((z(len(i2)), z(len(i2)), kn[i2]))
            give.append(np.full(len(i2), 1.0 / w2))
        C = sparse.vstack(rows).tocsr()
        c = np.column_stack([np.concatenate([r[k] for r in rhs]) for k in range(3)])
        X3 = _solve_sparse(None, np.zeros((0, 3)), E, (C, c), np.concatenate(give))      # X = X3 @ (1, lam, lam^2)
        lam = float(lead)
        X = X3 @ np.array([1.0, lam, lam * lam])
        sf = Surface(np.stack([X[k * N:(k + 1) * N].reshape(nu, nv) for k in range(3)], -1), degree, degree)
        err = _cap_errors(sf, items, lengths, plane, lo, (su, sv))
        if err["G0"] <= tol or max(nu, nv) >= max_poles:
            break
        nu, nv = min(max_poles, int(np.ceil(nu * 1.4))), min(max_poles, int(np.ceil(nv * 1.4)))
    # the trimmed face: every boundary edge as a curve in the patch's parameters
    ends, pcs = [], []
    for (e, f, c), ln in zip(items, lengths):
        k = max(12, int(np.ceil(160 * ln / total)))
        fr = _edge_frames(f, e, np.linspace(0, 1, k, endpoint=False) if _is_closed_edge(e) else _greville(k, 3))
        pcs.append(((plane(fr["P"]) - lo) / (su, sv), fr["closed"] and _is_closed_edge(e)))
        ends.append((fr["polyline"][0], fr["polyline"][-1]))
    mw = BRepBuilderAPI_MakeWire()
    if len(items) == 1 and pcs[0][1]:
        loop = pcs[0][0]
        if _signed_area(loop) < 0:
            loop = loop[::-1]
        mw.Add(_edge_on(sf.geom, loop, True))
    else:
        order = _chain(ends, 1e-3 * Lc)
        loop = np.vstack([pcs[i][0][::-1] if rev else pcs[i][0] for i, rev in order])
        flip = _signed_area(loop) < 0
        for i, rev in (order[::-1] if flip else order):
            uvs = pcs[i][0][::-1] if (rev != flip) else pcs[i][0]
            # the ends exactly at the corner the next edge starts from
            a_end, b_end = ends[i][1] if (rev != flip) else ends[i][0], ends[i][0] if (rev != flip) else ends[i][1]
            full = np.vstack([(plane(a_end[None]) - lo) / (su, sv), uvs, (plane(b_end[None]) - lo) / (su, sv)])
            mw.Add(_edge_on(sf.geom, _resample2d(full, len(uvs)), False))
    face_ = BRepBuilderAPI_MakeFace(sf.geom, mw.Wire(), True).Face()
    err["poles"] = [nu, nv]
    err["surface"] = sf
    return face_, err


def _is_closed_edge(e):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    ce = BRepAdaptor_Curve(e)
    a, b = ce.Value(ce.FirstParameter()), ce.Value(ce.LastParameter())
    return a.Distance(b) < 1e-7


def _signed_area(loop):
    x, y = loop[:, 0], loop[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _resample2d(P, n):
    """n points along a 2D polyline at the Greville parameters of an n-pole
    cubic (so `_curve2d` interpolates them), ends kept."""
    t = chord_params(P)
    g = _greville(n, 3)
    return np.column_stack([np.interp(g, t, P[:, k]) for k in range(2)])


def _cap_errors(sf, items, lengths, plane, lo, size):
    """How well a cap meets its boundary, measured between its constraint
    points: gap (mm), angle between tangent planes (degrees), jump in the
    curvature square to the edge (1/mm)."""
    g0 = g1 = g2 = 0.0
    nu, nv, _ = sf.poles.shape
    for (e, f, c) in items:
        fr = _edge_frames(f, e, (np.arange(97) + 0.5) / 97)
        uv = (plane(fr["P"]) - lo) / size
        D = {k: (_rowbasis(nu, nv, sf.udeg, uv[:, 0], uv[:, 1], *k) @ sf.poles.reshape(-1, 3)) / (size[0] ** k[0] * size[1] ** k[1])
             for k in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))}
        g0 = max(g0, float(np.linalg.norm(D[0, 0] - fr["P"], axis=1).max()))
        if c == "G0":
            continue
        n = np.cross(D[1, 0], D[0, 1])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        g1 = max(g1, float(np.degrees(np.arccos(np.clip(np.abs((n * fr["N"]).sum(1)), -1, 1))).max()))
        if c != "G2":
            continue
        # the cap's curvature in the neighbour's direction d, against the neighbour's
        Jc = np.stack([np.linalg.pinv(np.column_stack([a, b])) for a, b in zip(D[1, 0], D[0, 1])])
        w = np.einsum("nij,nj->ni", Jc, fr["d"])
        sgn = np.sign((n * fr["N"]).sum(1))
        kc = (w[:, 0] ** 2 * (n * D[2, 0]).sum(1) + 2 * w[:, 0] * w[:, 1] * (n * D[1, 1]).sum(1)
              + w[:, 1] ** 2 * (n * D[0, 2]).sum(1)) * sgn
        wn = np.einsum("nij,nj->ni", fr["J"], fr["d"])
        kn = np.einsum("ni,nij,nj->n", wn, fr["II"], wn)
        g2 = max(g2, float(np.abs(kc - kn).max()))
    return {"G0": g0, "G1": g1, "G2": g2}


def cut(face_, loop, keep="outside", n=None):
    """An opening cut into a face along a closed curve lying on (or near)
    it: `loop`, (k, 3) points round the opening, is projected onto the
    face's surface and interpolated there, so the new edge lies on the
    surface exactly. keep="outside" returns the face with the hole,
    "inside" the piece cut out, "both" the pair. The hole's edge is the
    new face's last edge (`boundary_edges(...)[-1]`, or `hole_edge`), ready
    for `blend` or `cap`."""
    _occ()
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt
    from OCP.TopoDS import TopoDS
    f = face_.face() if isinstance(face_, Surface) else face_
    surf = BRep_Tool.Surface_s(f)
    L = np.asarray(loop, float)
    if np.linalg.norm(L[0] - L[-1]) < 1e-9:
        L = L[:-1]
    L = resample(L, int(n or max(24, min(len(L), 96))), closed=True)
    uv = np.zeros((len(L), 2))
    pr = GeomAPI_ProjectPointOnSurf()
    for i, p in enumerate(L):
        pr.Init(gp_Pnt(*map(float, p)), surf)
        if pr.NbPoints() == 0:
            raise ValueError("cut: a loop point does not project onto the face")
        uv[i] = pr.LowerDistanceParameters()
    if _signed_area(uv) < 0:
        uv = uv[::-1]
    e = _edge_on(surf, uv, True)
    inner = BRepBuilderAPI_MakeFace(surf, BRepBuilderAPI_MakeWire(e).Wire(), True).Face()
    mf = BRepBuilderAPI_MakeFace(f)
    mf.Add(TopoDS.Wire(BRepBuilderAPI_MakeWire(e).Wire().Reversed()))
    outer = mf.Face()
    if keep == "inside":
        return inner
    if keep == "both":
        return outer, inner
    return outer


def hole_edges(face_):
    """The edges of a face's inner wires (its openings), one list per hole."""
    from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
    from OCP.TopAbs import TopAbs_WIRE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    outer = BRepTools.OuterWire_s(face_)
    out = []
    ex = TopExp_Explorer(face_, TopAbs_WIRE)
    while ex.More():
        w = TopoDS.Wire(ex.Current())
        if not w.IsSame(outer):
            we, es = BRepTools_WireExplorer(w, face_), []
            while we.More():
                es.append(we.Current())
                we.Next()
            out.append(es)
        ex.Next()
    return out


def _opened_seams(old, new):
    """Closed directions lost in the edit, using OpenCascade's closure test."""
    return [axis for axis, was, now in (("u", old.geom.IsUClosed, new.geom.IsUClosed),
                                        ("v", old.geom.IsVClosed, new.geom.IsVClosed))
            if was() and not now()]


def edit(s, moves, hold=(), freeze=2, energy="bending"):
    """Move a surface by handles and leave it as fair as it was.

    `moves`: [(u, v, (dx, dy, dz))], points of the surface (by parameter)
    and where each should go. `hold`: [(u, v)], points that must stay. The
    change is the fairest one that does it: the displacement field with the
    least `energy` (`_energy`) through the handles, so a pulled point takes
    a smooth swell of surface with it and no ripple, and what was fair
    stays fair. `freeze`: how many pole rows along each open side stay
    exactly as they are (2 keeps the surface's position and tangent there,
    3 its curvature too, so joins made with `blend`/`cap` keep their
    continuity; 0 lets the sides move; a dict {"u0": n, "u1": n, "v0": n,
    "v1": n} sets each side on its own). Returns a new Surface; `.fit`
    reports the largest handle miss and any formerly closed directions
    opened by the edit. Knot vectors and rational weights stay fixed,
    so the displacement uses the surface's own basis."""
    nu, nv, _ = s.poles.shape
    N = nu * nv
    free = np.ones((nu, nv), bool)
    # `freeze`: one count for every open side, or {"u0": n, "u1": n, "v0": n, "v1": n} (a side left out is free)
    fz = freeze if isinstance(freeze, dict) else dict.fromkeys(("u0", "u1", "v0", "v1"), freeze)
    if not s.uperiodic:
        if fz.get("u0"):
            free[:fz["u0"]] = False
        if fz.get("u1"):
            free[-fz["u1"]:] = False
    if not s.vperiodic:
        if fz.get("v0"):
            free[:, :fz["v0"]] = False
        if fz.get("v1"):
            free[:, -fz["v1"]:] = False
    idx = np.nonzero(free.ravel())[0]
    pts = [(m[0], m[1], np.asarray(m[2], float)) for m in moves] + [(h[0], h[1], np.zeros(3)) for h in hold]
    u = np.array([p[0] for p in pts], float)
    v = np.array([p[1] for p in pts], float)
    d = np.array([p[2] for p in pts], float)
    H = s.rows(u, v)[:, idx]
    dP = np.zeros((N, 3))
    if len(idx) and len(pts):
        Ef = s.energy(energy)[idx][:, idx]
        # If the requested derivative vanishes identically (e.g. jerk
        # on a bilinear patch), minimise the displacement itself.
        if not Ef.diagonal().any():
            Ef = s.gram(0, 0)[idx][:, idx]
        dP[idx] = _solve_sparse(None, np.zeros((0, 3)), Ef, (H, d))
    out = s.with_poles(s.poles + dP.reshape(nu, nv, 3))
    out.fit = {"handleError": float(np.linalg.norm(H @ dP[idx] - d, axis=1).max()) if len(pts) else 0.0,
               "openedSeams": _opened_seams(s, out)}
    return out


def _signed_distance(surf, P):
    """Signed distance from points to a surface: + on the side its normal
    (Su x Sv) points."""
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt, gp_Vec
    out = np.zeros(len(P))
    pr = GeomAPI_ProjectPointOnSurf()
    q, su, sv = gp_Pnt(), gp_Vec(), gp_Vec()
    for i, p in enumerate(np.asarray(P, float)):
        pr.Init(gp_Pnt(*map(float, p)), surf)
        if pr.NbPoints() == 0:
            out[i] = np.nan
            continue
        u, v = pr.LowerDistanceParameters()
        surf.D1(u, v, q, su, sv)
        n = su.Crossed(sv)
        d = np.array([p[0] - q.X(), p[1] - q.Y(), p[2] - q.Z()])
        out[i] = np.sign(d @ np.array([n.X(), n.Y(), n.Z()]) + 1e-300) * pr.LowerDistance()
    return out


def _split(face_, tool):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
    from OCP.OCP.collections import List_TopoDS_Shape
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    a, b = List_TopoDS_Shape(), List_TopoDS_Shape()
    a.Append(face_)
    b.Append(tool)
    sp = BRepAlgoAPI_Splitter()
    sp.SetArguments(a)
    sp.SetTools(b)
    sp.Build()
    out, ex = [], TopExp_Explorer(sp.Shape(), TopAbs_FACE)
    while ex.More():
        out.append(TopoDS.Face(ex.Current()))
        ex.Next()
    return out


def _edges_of(face_):
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    out, ex = [], TopExp_Explorer(face_, TopAbs_EDGE)
    while ex.More():
        e = TopoDS.Edge(ex.Current())
        if not any(e.IsSame(o) for o in out):
            out.append(e)
        ex.Next()
    return out


def _sample_points(face_, k=40):
    m = mesh(face_, 0.2, 0.3)
    c = np.asarray(m.triangles_center)
    return c[np.linspace(0, len(c) - 1, min(k, len(c))).astype(int)]


def setback(face_a, face_b, radius, keep=None):
    """Face a cut back from where it crosses face b: the part of a further
    than `radius` from b's surface, on one side of b. Returns (the kept
    face, its new edges, which lie `radius` from b). `keep`: a point near
    the part of a to keep (default: its larger side of b). The cut is a's
    intersection with b's surface offset by the radius, so the new edge
    lies on a exactly."""
    _occ()
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_OffsetSurface
    fa = face_a.face() if isinstance(face_a, Surface) else face_a
    fb = face_b.face() if isinstance(face_b, Surface) else face_b
    sb = BRep_Tool.Surface_s(fb)
    if keep is not None:
        side = float(np.sign(_signed_distance(sb, np.asarray(keep, float)[None])[0]))
    else:
        parts = _split(fa, fb)
        big = max(parts, key=_area)
        side = float(np.sign(np.nanmedian(_signed_distance(sb, _sample_points(big)))))
    tool = BRepBuilderAPI_MakeFace(Geom_OffsetSurface(sb, side * radius), *sb.Bounds(), 1e-6).Face()
    parts = _split(fa, tool)
    if len(parts) < 2:
        raise ValueError(f"setback: the faces do not cross, or not further than the radius {radius} apart")

    def score(q):
        d = side * _signed_distance(sb, _sample_points(q))
        if keep is not None:
            return -float(np.linalg.norm(_sample_points(q, 200) - np.asarray(keep, float), axis=1).min()) if np.nanmedian(d) > radius else -np.inf
        return _area(q) if np.nanmedian(d) > radius else -np.inf
    kept = max(parts, key=score)
    new = []
    for e in _edges_of(kept):
        ce = BRepAdaptor_Curve(e)
        tt = np.linspace(ce.FirstParameter(), ce.LastParameter(), 7)[1:-1]
        pts = np.array([[q.X(), q.Y(), q.Z()] for q in (ce.Value(float(a)) for a in tt)])
        if np.nanmax(np.abs(side * _signed_distance(sb, pts) - radius)) < 1e-3 * max(radius, 1.0):
            new.append(e)
    if not new:
        raise ValueError("setback: found no edge at the radius on the kept face")
    return kept, new


def fillet(face_a, face_b, radius, continuity="G2", lead=1.0, keep=(None, None), tol=5e-4):
    """Two crossing faces joined by a curvature-continuous blend in place
    of their sharp intersection: each face is cut back to `radius` (a
    number, or one for each face) from the other's surface and a `blend`
    is laid across. Unlike a rolling-ball fillet (an arc: tangent, with a
    jump in curvature where it starts), the blend leaves each face with
    that face's own curvature.

    `keep`: a point near the part of each face to keep (default: each
    face's larger side of the other). Returns (face a cut back, the blend
    Surface, face b cut back); sew them."""
    ra, rb = (float(radius), float(radius)) if np.isscalar(radius) else map(float, radius)
    ka, ea = setback(face_a, face_b, ra, keep[0])
    kb, eb = setback(face_b, face_a, rb, keep[1])
    return ka, blend((ka, ea), (kb, eb), continuity, lead, tol=tol), kb
