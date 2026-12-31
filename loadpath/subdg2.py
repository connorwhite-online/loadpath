"""
Curvature-continuous caps at a subdivision surface's star points
(subdlines.py's rectangles, subd.py's patch writer).

A Catmull-Clark limit surface is C2 everywhere but at its star points
(cage vertices with 3, 5 or more edges): there it has a tangent plane and
no curvature (the normal curvature depends on the side it is approached
from, and at 5 edges and up it grows without bound), so no patches fitted
to it meet with one curvature there. Round a star point the surface is
not a finite set of polynomials either (a ring of three bicubics per face
at every halving), which is why the rectangles used to halve their knots
five times toward it and still only fit: G1 to 0.2-1.7 degrees and
curvature jumps of 0.3-16 /mm on an arm link's edges, measured.

Here the piece round each star point is replaced by a cap that is G2 by
construction (a freeform-spline cap: a polynomial composed with the
parameters, Prautzsch 1997, Reif 1998, whose least degree for curvature
continuity is the bi-6 used here; taken into the surface round it as
Levin 2006 and Zorin 2006 blend a subdivision surface with a polynomial):

- on a face with the star point at (0, 0) the limit surface outside
  [0, a]^2, a = 2^-(k+1) of a cage edge, is bicubic on each cell of the
  knots a, 2a, .. 1/2, 1 and C2 across them (after one subdivision every
  face has at most one star point, so this holds from 1/2 down, whatever
  the face's other corners). The rectangle's bicubic B-spline carries
  those knots and is fitted to limit points outside [0, a]^2 only: there
  it IS the limit surface (to round-off, `caps.outsideCaps`), so
  rectangles meet C2 along every line. Inside the cell it is trimmed away.
- over the star point's tangent plane (x, y; z along the limit normal)
  the surface is a height graph. q(x, y) is the least-squares quadric
  through the limit points of the cell and the ring round it.
- the cap covers [0, b]^2 of each face, b = a 2^m (m rings). It keeps the
  rings' own (x, y), carried on C2 into the cell (bicubic), and in the
  cell takes z = q(x, y): a piece of the quadric's graph whatever the
  parameters do, so the n caps are one smooth surface at the star point
  and across the lines into it, where the parameters are only C0. q of a
  bicubic is bi-6: the cap's degree.
- from a to b the difference D = q(x, y) - z is taken to zero by Hermite
  interpolation of its 2-jet at a (value, first and second derivative),
  in u, in v, and their product in the corner: C2 to the quadric inside,
  C2 to the rectangle outside, and C2 across the lines, since there both
  rectangles are the limit surface in parameters that carry on C2 and D's
  jets do too. The interpolant (`_blend`) also has no third derivative at
  b, so the cap adds no break in the slope of the curvature comb across
  its outer edge (G3 there is the limit's own, a bicubic's across a knot).
  That is seven conditions, one polynomial of degree 6, the cap's degree:
  nothing to choose. (The quintic Hermite functions used before are the
  least-jerk interpolant of the two 2-jets and leave that break: median
  0.7 /mm^2 on a pebble's 624 cap-to-rectangle edges, 0.05 now, against
  0.1 between two rectangles.)

So each face round a star point gives one bi-6 B-spline patch (knots 0, a,
.. b, each C2: 7 + 4m poles a side). Since it is C2 to its rectangle in the
rectangle's own parameters, `join` writes the two as one untrimmed bi-6
face; where the file would grow past its budget (`joinable`) the cap stays
a face of its own and the rectangle is trimmed along its own parameter
lines u = b, v = b at that corner.

The size is a measured choice (docs/SURFACE.md). The quadric cell cannot
carry the surface's own change of curvature, and the rings must make the
whole difference up: a cell of a quarter of an edge with one ring put a
ridge of +-0.8 /mm round a 7-valent point and bent the zebra stripes
round every star point, G2 to round-off all the while. With the cell the
smallest the samples fix (1/16 of an edge, 0.1 mm) and two rings (to 1/4)
the surface outside a tenth of a millimetre is the limit's own to a
micron and the stripes run through.

The surface moves off the limit by |D| (`caps.offLimit`; it counts
against the patches' third of the tolerance like any patch error).

What the cap adds to the curvature (`caps.curvatureAdded`) has a floor
that no cap of this kind gets under, and the caps sit at 1.5 times it.
The limit's curvature near a star point depends on the direction and
keeps doing so at every scale (the second-order eigenfunctions are not
quadrics of the first-order ones): its mean curvature along the cell's
edge swings by `caps.curvatureRipple` (half the range) round the star
point, the cell has one curvature tensor, so along that edge the cap is
off the limit's curvature by at least the swing. Measured: the swing is
the same at cells of 1/8, 1/16 and 1/32 of an edge (median 0.06 /mm of
added curvature on a pebble at all three), and a quadric chosen to make
the added curvature least (a least-squares problem in its six
coefficients) lowers the median by 1%. A wider blend lowers the rate of
change and not the amount. So the dimple a curvature map shows at a star
point is the limit's own, a face wide (on a cage whose limit points lie
on a sphere the limit's mean curvature is 5 to 10% off at half an edge
from a 3- or 5-valent point and 12 to 25% at an eighth), and the lever
is the surface the cage defines there, not the cap. Tried and dropped
for that reason (docs/SURFACE.md): a guide of degree 3 to 6 through the
limit's points round a cap half a face wide, with only the 2-jet's
misfit blended at the cap's edge. On the sphere it halves the cap's
curvature error at a 5-valent point; on fitted cages the limit's swing at
the cap's edge is more than a polynomial follows and the misfit's blend
doubles the added curvature and the distance moved.

Assumed: no crease at the star point or on its faces (those keep the
fitted corner), and the cap's piece of the surface is a graph over the
tangent plane with the parameters not folded (checked; else a smaller
cell, and past the smallest the fitted corner).

Checked against: a quadric's own graph (the cap reproduces it to
round-off, including a millimetre patch metres from the origin), a
cubic's (the cap leaves it with no third derivative across the outer
edge), a sphere (cages of cube and icosahedron connectivity
with their limit points on it: the caps' mean curvature is as close to
1/R as the limit's own on the rings, and what they add is between 1 and
2 times the limit's swing), cages of cube, icosahedron and hexagonal-prism connectivity
with 3-, 5- and 6-valent points (the n faces at each star point have one
normal and one curvature tensor, and every edge of the solid is G1 and G2
to 1e-6 degrees and 1e-6 /mm as OpenCascade evaluates the faces:
tests/test_subdg2.py), and the fitted cages of an arm link (two) and a
holed pebble with 3- to 9-valent points (docs/SURFACE.md). Not checked:
a part with creases beside its star points beyond the small cages of
tests/test_subd.py.

For cage-layout STEP, an isolated smooth star can use one cap per whole
quad. The blend still ends after two rings. Extra spans carry the exact
bicubic limit out to the other sides of the quad. Checked on rotated
rounded-cube quads and a fading crease after STEP readback.
"""
from __future__ import annotations

import numpy as np

LEVELS = 4           # the quadric cell is 2^-(k+1) of a cage edge at level k: 3 is the smallest the samples (1/16
                     # of an edge) fix, 4 the smallest the finer ones do (`subdlines.finer_grids`)
DEFAULT = (3, 2)     # (level, rings): the cell 1/16 of an edge and the blend over the two rings outside it, to 1/4
DEGREE = 6           # a quadric of a bicubic
WEAK = 1e-4          # weight of the limit's points inside a cap's quadric cell on the rectangle under it (trimmed
                     # away there; the rows only pick one of the surfaces the rows outside leave free)


def cell(k):
    """The quadric cell's side at level k, in cage edges."""
    return 2.0 ** -(k + 1)


def size(k, m):
    """A cap's outer edge, in cage edges: the cell and m rings round it,
    each twice the last."""
    return cell(k) * 2 ** m


def halvings(k):
    """Knots halved toward a star point capped at level k: down to its
    quadric cell."""
    return k + 1


def rings(P):
    """The rings a cap's pole array was built with."""
    return (P.shape[0] - DEGREE - 1) // (DEGREE - 2)


def knots(m, degree=DEGREE):
    """The cap's knots and multiplicities (both directions) in its own
    parameter (0 at the star point, 1 at its outer edge): the cell's edge
    2^-m and each ring's, C2."""
    k = np.r_[0.0, 2.0 ** -np.arange(m, -1, -1.0)]
    return k, np.r_[degree + 1, np.full(m, degree - 2), degree + 1]


def _design(t, m, degree=DEGREE, nu=0):
    from scipy.interpolate import BSpline
    k, mu = knots(m, degree)
    kn = np.repeat(k, mu)
    bs = BSpline(kn, np.eye(len(kn) - degree - 1), degree)
    return bs(np.clip(np.asarray(t, float), 0.0, 1.0), nu=nu)


def _blend(third=True):
    """The functions that carry a 2-jet at 0 to nothing at 1: h_k (k = 0, 1,
    2; coefficients by rising power) has k-th derivative 1 at 0, its other
    derivatives up to the second zero there, and its derivatives up to the
    third zero at 1: seven conditions, so one polynomial of degree 6 each,
    the cap's own degree. Without `third` the quintic Hermite functions
    (derivatives up to the second zero at 1), which have the least integral
    of the third derivative squared among all functions with those end
    jets but leave a third derivative at 1: a break in the slope of the
    curvature comb across the cap's outer edge."""
    from math import factorial
    n = 7 if third else 6
    A = np.zeros((n, n))
    for j in range(3):                                           # derivatives at 0
        A[j, j] = factorial(j)
    for j in range(n - 3):                                       # derivatives at 1
        A[3 + j] = [factorial(k) / factorial(k - j) if k >= j else 0.0 for k in range(n)]
    return np.linalg.solve(A, np.eye(n)[:, :3]).T


class _Tables:
    """What every cap of m rings shares in its own parameter: the
    collocation points, the map from the rectangle's samples on the rings
    (outside the cell) to the bicubic that is the rings there and carries
    on C2 inside, from samples to degree-6 poles, from samples on the cell
    to a degree-6 polynomial, and from that polynomial to the poles of its
    Hermite continuation to zero at the end of the blend."""

    def __init__(self, m, blend=None):
        from numpy.polynomial import polynomial as Pn
        from scipy.special import comb
        self.m = m
        self.blend = blend
        a = 2.0 ** -m
        c = 0.5 - 0.5 * np.cos(np.pi * np.arange(9) / 8)         # Chebyshev points, ends included
        self.inner = a * c
        self.t = np.concatenate([self.inner] + [lo + lo * c[1:] for lo in a * 2.0 ** np.arange(m)])
        n = len(self.t)
        self.B6 = [_design(self.t, m, nu=k) for k in range(3)]
        self.pinv = np.linalg.pinv(self.B6[0])
        # the rings' bicubic from the samples outside the cell and the corner itself
        self.N3 = [_design(self.t, m, 3, nu=k) for k in range(3)]
        N3 = self.N3[0]
        ring = ~((self.t < a - 1e-12)[:, None] & (self.t < a - 1e-12)[None, :])
        self.outside = ring.copy()
        ring[0, 0] = True
        self.ring = ring.ravel()
        K = np.einsum("ia,jb->ijab", N3, N3).reshape(n * n, N3.shape[1] ** 2)
        self.ring_fit = np.linalg.pinv(K[self.ring])
        far = np.maximum(self.t[:, None], self.t[None, :])
        self.cell_edge = np.abs(far - a) < 1e-12                 # samples along the cell's two outer sides
        d = DEGREE
        # Bernstein polynomials on the cell in powers of x = t / a
        bern = np.zeros((d + 1, d + 1))
        for i in range(d + 1):
            p = Pn.polymul(Pn.polypow([0, 1], i), Pn.polypow([1, -1], d - i)) * comb(d, i)
            bern[i, :len(p)] = p
        V = np.stack([Pn.polyval(self.inner / a, bern[i]) for i in range(d + 1)], 1)     # (9, 7)
        self.to_poly = np.linalg.pinv(V)                                                 # (7, 9)
        jets = np.stack([[Pn.polyval(1.0, Pn.polyder(bern[i], k)) / a ** k if k else Pn.polyval(1.0, bern[i])
                          for k in range(3)] for i in range(d + 1)])                     # (7, 3)
        # Hermite functions on [a, end]: h_k has k-th derivative 1 at a, every
        # other derivative up to the second zero at a, and every derivative up
        # to the third zero at end (`_blend`)
        # A whole cage face can carry more rings than the blend. Leave
        # the remaining spans exactly on the bicubic limit surface.
        end = 1.0 if blend is None else a * 2 ** blend
        out = (self.t > a) & (self.t <= end)
        w = end - a
        x = (self.t[out] - a) / w
        herm = np.stack([Pn.polyval(x, h) * w ** k for k, h in enumerate(_blend())], -1)
        ext = np.zeros((n, d + 1))
        ext[self.t <= a] = V
        ext[out] = herm @ jets.T
        self.extend = ext                                        # samples of the continuation
        self.to_poles = self.pinv @ ext


_tables = {}


def tables(m, blend=None):
    key = (m, blend)
    if key not in _tables:
        _tables[key] = _Tables(m, blend)
    return _tables[key]


def quadric(P):
    """Least-squares q(x, y) = c0 + c1 x + c2 y + c3 x^2 + c4 x y + c5 y^2
    through points P (n, 3) given in the frame: its coefficients and the
    largest |q - z| left."""
    x, y = P[:, 0], P[:, 1]
    M = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
    c = np.linalg.lstsq(M, P[:, 2], rcond=None)[0]
    return c, float(np.abs(M @ c - P[:, 2]).max())


def qval(c, x, y):
    return c[0] + c[1] * x + c[2] * y + c[3] * x * x + c[4] * x * y + c[5] * y * y


def frame(o, n):
    """An orthonormal frame at o with z along n: (o, R) with rows x, y, z."""
    n = n / np.linalg.norm(n)
    a = np.eye(3)[int(np.argmin(np.abs(n)))]
    x = np.cross(n, a)
    x /= np.linalg.norm(x)
    return o, np.stack([x, np.cross(n, x), n])


def _mean_curvature(Bs, P, up=None):
    """Mean curvature of the tensor surface with poles P on the grid of
    the design matrices Bs = [values, first, second derivatives]; with
    `up`, signed for the normal on up's side (the same for every face round
    a star point, whichever way its parameters run)."""
    e = lambda a, b: np.einsum("ia,abk,jb->ijk", Bs[a], P, Bs[b])          # noqa: E731
    Su, Sv, Suu, Suv, Svv = e(1, 0), e(0, 1), e(2, 0), e(1, 1), e(0, 2)
    N = np.cross(Su, Sv)
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-300)
    E, F, G = (Su * Su).sum(2), (Su * Sv).sum(2), (Sv * Sv).sum(2)
    L, M, Nn = (Suu * N).sum(2), (Suv * N).sum(2), (Svv * N).sum(2)
    H = (E * Nn - 2 * F * M + G * L) / np.maximum(2 * (E * G - F * F), 1e-300)
    return H if up is None else H * np.sign((N @ up).sum())


def cap(Xg, fr, c, m):
    """The cap's poles from the rectangle's surface sampled on tables(m).t
    x tables(m).t (times the cap's size) out from the star point's corner
    (Xg, world coordinates), the star point's frame and quadric. Only the
    samples on the rings are read: inside the cell the rectangle is
    trimmed away and may be anything. Also {"moved": the largest |D|,
    "jacobian": of (x, y) over the samples (one sign: the parameters do
    not fold and the piece is a graph), "curvature": the largest change
    of mean curvature on the rings against the rectangle's own, 1/mm,
    "limit": the rectangle's own mean curvature along the cell's edge
    (least, largest; signed for the frame's side)}."""
    T = tables(m)
    o, R = fr
    n = len(T.t)
    nb = T.N3[0].shape[1]
    # The continuation amplifies errors in second derivatives in both
    # directions. Keep the world offset out of both fits and their jets.
    Lp = (T.ring_fit @ (Xg.reshape(n * n, 3)[T.ring] - o)).reshape(nb, nb, 3)
    P, moved, jac = _cap_poles(T, Lp, R, c)
    Hl = _mean_curvature(T.N3, Lp, R[2])
    dH = np.abs(_mean_curvature(T.B6, P, R[2]) - Hl)[T.outside]
    return P + o, {"moved": moved, "jacobian": jac,
                   "curvature": float(dH.max()), "limit": (float(Hl[T.cell_edge].min()), float(Hl[T.cell_edge].max()))}


def _cap_poles(T, Lp, R, c):
    """Blend the shared quadric into the rings' bicubic poles relative to the star point."""
    Xl = np.einsum("ia,abk,jb->ijk", T.N3[0], Lp, T.N3[0])
    L = Xl @ R.T
    ni = len(T.inner)
    Li = L[:ni, :ni]
    D = qval(c, Li[..., 0], Li[..., 1]) - Li[..., 2]
    Dc = T.to_poly @ D @ T.to_poly.T                             # bi-6 on the cell, Bernstein
    E = T.to_poles @ Dc @ T.to_poles.T                           # poles of its continuation to zero
    P = np.einsum("ai,ijk,bj->abk", T.pinv, Xl, T.pinv, optimize=T.blend is not None) + E[..., None] * R[2]
    Ju = np.einsum("ia,abk,jb->ijk", T.N3[1], Lp, T.N3[0]) @ R.T
    Jv = np.einsum("ia,abk,jb->ijk", T.N3[0], Lp, T.N3[1]) @ R.T
    moved = T.extend @ Dc @ T.extend.T
    return P, float(np.abs(moved).max()), Ju[..., 0] * Jv[..., 1] - Ju[..., 1] * Jv[..., 0]


def cage_caps(H, C, tolerance):
    """One B-spline per quad around an isolated smooth star point, indexed
    by face with its sample-grid rotation. The limit is exactly bicubic on
    the dyadic rings outside the first sample cell. Only the corner sample
    lies inside that cell, so the complete grid fixes the bicubic extension
    used by the cap (including its one free pole at the corner).
    """
    from .subd import _ring_normals, _twins
    from .subdlines import finer_grids

    cage, G = H.cage, H.G
    ev = cage.valence[cage.Q] != 4
    eligible = cage.valence != 4
    blocked = (ev.sum(axis=1) > 1) | (cage.sharpness[cage.Q] > 0).any(axis=1)
    eligible[cage.Q[blocked]] = False
    stars = {}
    for q, k in np.argwhere(eligible[cage.Q]):
        stars.setdefault(cage.Q[q, k], []).append((q, -int(k)))
    if not stars:
        return {}

    X = H.M @ C
    N = _ring_normals(cage, C, np.where(ev.any(axis=1))[0])
    caps = {}

    def fit_star(v, faces, grids):
        o = grids[0][0, 0]
        if not np.any(N[v]):
            return
        fr = frame(o, N[v])
        # The cell and its first ring, as in subdlines.lay_out.
        points = np.concatenate([x[:3, :3].reshape(-1, 3) for x in grids])
        c, res = quadric((points - o) @ fr[1].T)
        if res > tolerance / 3:
            return
        s = len(grids[0]) - 1
        m = int(np.log2(s))
        T = tables(m, DEFAULT[1])
        fit = np.linalg.pinv(_design(np.arange(s + 1) / s, m, 3))
        group = {}
        for (q, r), x in zip(faces, grids):
            Lp = np.einsum("ia,abk,jb->ijk", fit, x - o, fit, optimize=True)
            P, moved, jac = _cap_poles(T, Lp, fr[1], c)
            if not (moved <= tolerance / 3 and jac.min() > 0):
                return
            group[q] = (r, P + o)
        caps.update(group)

    for v, faces in stars.items():
        fit_star(v, faces, [np.rot90(X[G[q]], r) for q, r in faces])
    # As for the rectangle layout, sample one level deeper locally
    # where the blend would otherwise exceed the patch budget.
    retry = {v: fs for v, fs in stars.items() if fs[0][0] not in caps}
    if retry:
        fine = finer_grids(H, C, [q for fs in retry.values() for q, _ in fs], normals=False)
        for v, faces in retry.items():
            if all(q in fine for q, _ in faces):
                fit_star(v, faces, [np.rot90(fine[q][0], r) for q, r in faces])

    # Two star faces across an outer edge share a fitted curve when
    # uncapped. Never replace just one side with an exact bicubic edge.
    twins = _twins(cage)[0].reshape(-1, 4)
    fitted = set(np.flatnonzero(ev.any(axis=1))) - caps.keys()
    while fitted:
        for q in twins[fitted.pop()]:
            if q in caps:
                del caps[q]
                fitted.add(q)
    return caps


def evaluate(P, u, v):
    """A cap's points at (u, v) in [0, 1] (arrays of the same length)."""
    m = rings(P)
    return np.einsum("ia,abk,ib->ik", _design(u, m), P, _design(v, m))


def normals(P, u, v):
    """A cap's unit normals at (u, v) in [0, 1]."""
    m = rings(P)
    N = np.cross(np.einsum("ia,abk,ib->ik", _design(u, m, nu=1), P, _design(v, m)),
                 np.einsum("ia,abk,ib->ik", _design(u, m), P, _design(v, m, nu=1)))
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-300)


POLES = 300_000      # what joining may add to a file: about 25 MB of STEP


def _joined_breaks(bu, bv, caps, m):
    """A rectangle's breakpoints with its caps' own knots on them."""
    def side(br, at_end):
        br = np.asarray(br, float)
        for key, (size, _) in caps.items():
            t = size * knots(m)[0]
            br = np.r_[br, br[-1] - t if at_end(key) else br[0] + t]
            br.sort()
        return br[np.r_[True, np.diff(br) > 1e-9]]
    return side(bu, lambda key: key[0] != "0"), side(bv, lambda key: key[1] != "0")


def joinable(rects, m, budget=None):
    """Which rectangles (poles, breaks u, breaks v, caps) take their caps in
    as one face (`join`). A joined face costs four poles a span and
    direction where a bicubic has one, 3.5 times an optimized arm link's
    file when every one is joined (593 faces for 1697), so the
    joins that save most faces a pole go first until the file's poles
    reach `budget` (default: POLES more than unjoined)."""
    gain, apart = [], 0
    for i, (P, bu, bv, caps) in enumerate(rects):
        n = P.shape[0] * P.shape[1]
        apart += n
        if not caps:
            continue
        own = n + sum(c.shape[0] * c.shape[1] for _, c in caps.values())
        apart += own - n
        U, V = _joined_breaks(bu, bv, caps, m)
        n6 = (4 * len(U) - 1) * (4 * len(V) - 1)
        saves = len(caps) - (outline(bu, bv, {k: s for k, (s, _) in caps.items()}) is None)
        if saves > 0:
            gain.append(((n6 - own) / saves, n6 - own, i))
    budget = apart + POLES if budget is None else budget
    out, total = set(), apart
    for _, more, i in sorted(gain):
        if total + more > budget:
            break
        total += more
        out.add(i)
    return out


def join(poles, bu, bv, caps, m):
    """A rectangle and the caps at its corners as one B-spline face.

    A cap is C2 to its rectangle across its outer edge in the rectangle's
    own parameters (its blend takes the difference's 2-jet to zero there),
    and both are polynomials of degree 6 or less between the knots, so the
    two together are one element of the bi-6 C2 splines over the
    rectangle's knots and the caps': no trimming, no approximation, and a
    face a rectangle instead of one more for every corner at a star point.
    What it costs is poles, four a knot span and direction for one.

    `poles`, `bu`, `bv`: the bicubic (its breakpoints); `caps`: {"00" | "a0"
    | "ab" | "0b": (the cap's size, its poles, u along the rectangle's u)}.
    Returns (poles, breaks u, breaks v) and the largest distance between
    the face and its pieces (round-off when the caps fit)."""
    from scipy.interpolate import BSpline

    from .subdlines import basis
    ends = {"u": (float(bu[0]), float(bu[-1])), "v": (float(bv[0]), float(bv[-1]))}
    U, V = _joined_breaks(bu, bv, caps, m)

    def collocate(t):
        """Chebyshev points a span (its ends shared) and the inverse of the
        degree-6 basis there."""
        c = 0.5 - 0.5 * np.cos(np.pi * np.arange(DEGREE + 1) / DEGREE)
        x = np.unique(np.r_[t[0], (t[:-1, None] + np.diff(t)[:, None] * c[1:]).ravel()])
        kn = np.repeat(t, np.r_[DEGREE + 1, np.full(len(t) - 2, DEGREE - 2), DEGREE + 1].astype(int))
        B = BSpline.design_matrix(x, kn, DEGREE).toarray()
        return x, B, np.linalg.pinv(B)

    (xu, Bu, iu), (xv, Bv, iv) = collocate(U), collocate(V)
    o = poles[0, 0]
    X = np.einsum("ia,abk,jb->ijk", basis(bu, xu), poles - o, basis(bv, xv), optimize=True)
    for key, (size, P) in caps.items():
        su = (xu - ends["u"][0] if key[0] == "0" else ends["u"][1] - xu) / size
        sv = (xv - ends["v"][0] if key[1] == "0" else ends["v"][1] - xv) / size
        i, j = np.flatnonzero(su <= 1 + 1e-9), np.flatnonzero(sv <= 1 + 1e-9)
        X[np.ix_(i, j)] = np.einsum("ia,abk,jb->ijk", _design(su[i], m), P - o, _design(sv[j], m), optimize=True)
    W = np.einsum("ai,ijk,bj->abk", iu, X, iv, optimize=True)
    err = float(np.abs(np.einsum("ia,abk,jb->ijk", Bu, W, Bv, optimize=True) - X).max())
    return (W + o, U, V), err


def outline(bu, bv, capped):
    """A rectangle's outline in its own parameters with a square cut out
    at each capped corner (`capped`: {"00" | "a0" | "ab" | "0b": the cap's
    size}), counter-clockwise: [(u, v)], or None when the caps cover all
    of it (a rectangle one face across with star points at all its
    corners)."""
    u0, u1, v0, v1 = float(bu[0]), float(bu[-1]), float(bv[0]), float(bv[-1])
    cs = dict(capped)
    pts = []
    B = cs.get("00")
    pts += [(u0, v0 + B), (u0 + B, v0 + B), (u0 + B, v0)] if B else [(u0, v0)]
    B = cs.get("a0")
    pts += [(u1 - B, v0), (u1 - B, v0 + B), (u1, v0 + B)] if B else [(u1, v0)]
    B = cs.get("ab")
    pts += [(u1, v1 - B), (u1 - B, v1 - B), (u1 - B, v1)] if B else [(u1, v1)]
    B = cs.get("0b")
    pts += [(u0 + B, v1), (u0 + B, v1 - B), (u0, v1 - B)] if B else [(u0, v1)]
    same = lambda p, q: abs(p[0] - q[0]) < 1e-9 and abs(p[1] - q[1]) < 1e-9          # noqa: E731
    while True:
        n = len(pts)
        # two caps side by side on a rectangle one face across: the outline
        # runs to their shared corner and straight back
        drop = [i for i in range(n) if same(pts[i], pts[(i + 1) % n]) or same(pts[i - 1], pts[(i + 1) % n])]
        if not drop or n < 3:
            break
        pts.pop(drop[0])
    if len(pts) < 4:
        return None
    area = 0.5 * sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(pts, pts[1:] + pts[:1]))
    return pts if area > 1e-9 else None


def vertex_continuity(shape, min_faces=3, at=None, reach=None):
    """Every vertex of a B-rep where `min_faces` or more faces meet (a
    star point's caps; a corner of four rectangles), each face evaluated at
    the vertex itself: [{"point", "faces", "G1" (degrees: the largest angle
    between two faces' normals), "G2" (1/mm: the largest difference of
    normal curvature between two faces, over tangent directions every 15
    degrees), "curvature" (the largest principal curvature there)}].
    `edge_continuity` samples inside each edge and never the point where
    the patches of a star point all meet; this does. `at` (points) and
    `reach` keep only the vertices that close to one of them."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepLProp import BRepLProp_SLProps
    from OCP.gp import gp_Dir
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_VERTEX
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS

    from .surfacing import _edge_face_map
    m = _edge_face_map()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_VERTEX, TopAbs_FACE, m)
    tree = None
    if at is not None and len(at):
        from scipy.spatial import cKDTree
        tree = cKDTree(np.asarray(at, float))
    out = []
    for i in range(1, m.Extent() + 1):
        vx = TopoDS.Vertex(m.FindKey(i))
        p = BRep_Tool.Pnt_s(vx)
        p = np.array([p.X(), p.Y(), p.Z()])
        if tree is not None and tree.query(p)[0] > reach:
            continue
        faces = []
        for f in m.FindFromIndex(i):
            f = TopoDS.Face(f)
            if not any(f.IsSame(g) for g in faces):
                faces.append(f)
        if len(faces) < min_faces:
            continue
        rows = []
        for f in faces:
            uv = BRep_Tool.Parameters_s(vx, f)
            pr = BRepLProp_SLProps(BRepAdaptor_Surface(f), float(uv.X()), float(uv.Y()), 2, 1e-9)
            if not pr.IsNormalDefined():
                continue
            nn = pr.Normal()
            n = np.array([nn.X(), nn.Y(), nn.Z()])
            sgn = -1.0 if f.Orientation() == TopAbs_REVERSED else 1.0
            if not pr.IsCurvatureDefined():
                rows.append((sgn * n, None))
                continue
            k1, k2 = pr.MaxCurvature(), pr.MinCurvature()
            d1, d2 = gp_Dir(), gp_Dir()
            pr.CurvatureDirections(d1, d2)
            d1 = np.array([d1.X(), d1.Y(), d1.Z()])
            rows.append((sgn * n, (sgn * k1, sgn * k2, d1)))
        if len(rows) < min_faces:
            continue
        n0 = rows[0][0]
        g1 = max(float(np.degrees(np.arctan2(np.linalg.norm(np.cross(n0, r[0])), n0 @ r[0]))) for r in rows)
        _, Rf = frame(p, np.mean([r[0] for r in rows], axis=0))
        ks = []
        for n, cur in rows:
            if cur is None:
                continue
            k1, k2, d1 = cur
            row = []
            for th in np.radians(np.arange(0, 180, 15)):
                d = np.cos(th) * Rf[0] + np.sin(th) * Rf[1]
                d = d - (d @ n) * n
                d /= np.linalg.norm(d)
                c2 = (d @ d1) ** 2
                row.append(k1 * c2 + k2 * (1 - c2))
            ks.append(row)
        ks = np.array(ks)
        out.append({"point": p.tolist(), "faces": len(faces), "G1": g1,
                    "G2": float(np.ptp(ks, axis=0).max()) if len(ks) > 1 else 0.0,
                    "curvature": float(np.abs(ks).max()) if len(ks) else 0.0})
    return out
