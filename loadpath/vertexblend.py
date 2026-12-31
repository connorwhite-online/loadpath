"""
Curvature-continuous (G2) blends along the sharp edges of a solid, with the
corners where they meet: `round_edges`.

OpenCascade's rolling ball (`softedge`) lays an arc: tangent to its faces, with
a jump in curvature 1/r along both trim lines and a sphere at each corner. A
zebra stripe kinks on every one of those lines. Here the blend leaves each face
with that face's own curvature, and so does the patch at a three-edge corner.

    body, rep = round_edges(body, "all", 3.0)
    body, rep = round_edges(body, lambda e: on_rim(e), 1.5)

`radius` is the setback: each trim line lies `radius` from the other face,
where a rolling ball of that radius would touch two square faces. The section is
fuller than an arc of the same setback and tighter in the middle; report["tightest"]
is its least radius at the sharpest edge chosen. Ask for more setback where stress
sets the least radius.

Method. Take the signed distances d1, d2, d3 to the faces meeting at a corner
as coordinates. They map space smoothly (the map is affine for planes), and a
smooth map keeps G2 contact, so each shape is drawn once in distance space and
carried over. With u = 1 - d / r, and u = 0 past the setback:

- edge: phi(u1) + phi(u2) = 1, phi(u) = (1 + a) u^3 - a u^4. phi, phi' and phi''
  vanish at u = 0, so the section meets each face with that face's curvature.
  More a lowers the peak curvature until the peak splits in two, a wobble a
  zebra shows; a is the largest without one at the widest angle chosen;
- corner whose three edges all turn the same way: phi(u1) + phi(u2) + phi(u3) = 1.
  Where one u is zero this is the edge's own section, so the corner runs into
  its three edges with C2 level sets. Laid as three four-sided faces meeting
  in the middle;
- corner where one edge turns the other way (the top of a pocket's corner):
  that edge's section is a C2 path, and the rim section is swept along it at a
  distance; offsets of a C2 path are C2, so one four-sided face does it;
- corner of more than three faces: the faces are read as nested intersections and
  unions, and each joint takes the smooth least (or most) of its parts' distances
  by the same phi (`_Field`). Its zero set is the edges' own sections once the
  other faces are a setback away, so one C2 surface covers the corner. It is laid
  as a ring of four-sided faces round a middle point. A far face starts to act
  inside them, where a spline misses curvature by a span's worth; the poles beside
  each seam are moved to agree there (`_seams`), by far less than the setback.

An edge may also end on a face that is not blended (the section is cut there),
meet one other blended edge across a sharp one (a mitre), run on smoothly into
the next edge, or close on itself. The original faces keep their own surfaces and
are only retrimmed. Faces are splines through points solved to round-off, refined
until they miss by less than `tol`.

`level=True` lets the setback of a ring round a curved wall grow (never shrink) until
its trim line there runs level. A hole through a round bar has a trim line that climbs
twice a turn, and the wall's curvature along such a line turns eight times whatever
draws it. On a 10 mm hole in a 20 mm bar the setback goes from 1.5 to at most 3.1 mm.

Not done, and reported instead of guessed: a corner of more than three faces with an
edge left sharp or that no single direction sees whole,
different radii meeting at a corner (blend separate edges in separate calls),
a mitre between edges turning opposite ways, and a radius that uses up an edge
or a face. `body` comes back unchanged with report["failed"] in those cases.

Checked on boxes, slanted corners, pockets and steps, a boss on a plate, drilled
spheres, spires and roofs with up to six edges at a point: against `classa` with no original, against the closed-form
section, and by volume (tests/test_vertexblend.py).
"""
from __future__ import annotations

import time
from functools import lru_cache

import numpy as np

from . import booleans as B

SHARP_DEGREES = 5.0                    # as softedge: a smaller turn is a smooth join
DEGREE = 7
FINEST = 16                            # most spans across half a section
CURL = 0.5                             # setbacks over which two crossing limits of a flat face are rounded into one
WEB = 128                              # most spans across a quarter of a corner of many faces
CLOSURE = 5e-8                         # largest fit miss / part size, under classa's A+ gap limit (2.5e-7)
CURVATURE_GAIN = 2400.0                # curvature error of a fit <= this x miss / radius^2 (600 / 2 mm radius on a boss)


class _Coarse(Exception):
    """A section needs more spans than it was given."""


def _tolerance(size, r):
    """Fit miss that keeps the gap under the A+ limit and, on a nearly flat face, the error in
    curvature under what turns a stripe by a fifth of classa's one degree where stripes start to show."""
    from .classa import STRIPE_PITCH
    return min(CLOSURE * size, np.tan(np.radians(0.2)) * STRIPE_PITCH / size * r * r / CURVATURE_GAIN)


class _Fail(ValueError):
    pass


# ---- shapes in distance space -------------------------------------------------

class _Shape:
    """phi(u) = (1 + a) u^3 - a u^4 and the sections, corners and saddles it draws."""

    def __init__(self, a):
        self.a = a

    def phi(self, u):
        return (1 + self.a) * u**3 - self.a * u**4

    def dphi(self, u):
        return 3 * (1 + self.a) * u**2 - 4 * self.a * u**3

    def radial(self, *dirs):
        """The point rho * dir on sum phi = 1, for directions with entries >= 0."""
        w = np.stack(np.broadcast_arrays(*dirs), -1).astype(float)
        rho = (w**3).sum(-1) ** (-1 / 3)
        for _ in range(30):
            u = rho[..., None] * w
            step = (self.phi(u).sum(-1) - 1) / (self.dphi(u) * w).sum(-1)
            rho = rho - step
            if np.abs(step).max() < 1e-15:
                break
        return rho[..., None] * w

    def section(self, s):
        """(u_i, u_j) along the section, s = 0 on face i to s = 1 on face j."""
        s = np.asarray(s, float)
        c, n = np.cos(s * np.pi / 2), np.sin(s * np.pi / 2)
        return self.radial(np.where(s == 1, 0.0, c), np.where(s == 0, 0.0, n))

    def corner(self, a, b):
        """(u_m, u_m+1, u_m+2) on the corner's face nearest original face m; a and b
        run 0 to 1/2, the same angle as `section`'s s."""
        ta, tb = np.tan(a * np.pi / 2), np.tan(b * np.pi / 2)
        return self.radial(np.ones_like(ta), ta, tb)

    def saddle(self, s, e):
        """Distances / r (material positive for a convex rim) at the corner whose edge
        (1, 2) turns against the other two: s along that edge's section, e down the rim's."""
        p, w = self.section(s), self.section(e)
        n = self.dphi(p)
        n = n / np.linalg.norm(n, axis=-1, keepdims=True)
        xy = p - 1 + (1 - w[..., :1]) * n
        return np.concatenate((xy, 1 - w[..., 1:]), -1)

    def read(self, angle):
        """Between two planes `angle` degrees apart (180 is flat), setback 1: (tightest radius,
        the degrees a dip in the middle of the curvature turns the section, 0 for a single peak)."""
        A, s = np.radians(angle), np.linspace(0, 1, 801)
        X = np.linalg.solve(np.array([[0, 1], [np.sin(A), -np.cos(A)]]), (1 - self.section(s)).T).T
        d1 = np.gradient(X, s, axis=0)
        d2 = np.gradient(d1, s, axis=0)
        speed = np.linalg.norm(d1, axis=1)
        k = (np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / speed**3)[3:-3]
        at = (np.cumsum(speed) * (s[1] - s[0]))[3:-3]
        m, q = len(k) // 2, int(np.argmax(k))
        return 1 / k.max(), float(np.degrees((k[q] - k[m]) * abs(at[q] - at[m])))


@lru_cache(maxsize=256)
def _shape(angle):
    """The section with the most quartic whose curvature has no visible dip between two humps:
    under half of the one degree classa calls a wiggle. Wider angles take less quartic."""
    lo, hi = 0.0, 1.0
    for _ in range(12):
        a = 0.5 * (lo + hi)
        lo, hi = (a, hi) if _Shape(a).read(angle)[1] < 0.5 else (lo, a)
    return _Shape(lo)


# ---- the faces of the solid as distance functions -----------------------------

class _Support:
    """A face's surface, carried on past its trims. d > 0 on the material side."""

    def __init__(self, face):
        from OCP.BRep import BRep_Tool
        from OCP.Geom import Geom_Plane
        from OCP.TopAbs import TopAbs_REVERSED
        self.face = face
        self.geom = BRep_Tool.Surface_s(face)
        self.sign = 1.0 if face.Orientation() == TopAbs_REVERSED else -1.0
        self.plane = isinstance(self.geom, Geom_Plane)
        if self.plane:
            pos = self.geom.Pln().Position()
            self.o = np.array(pos.Location().Coord())
            self.x, self.y = np.array(pos.XDirection().Coord()), np.array(pos.YDirection().Coord())
            self.n = np.cross(self.x, self.y)

    def _jet(self, u, v):
        from OCP.gp import gp_Pnt, gp_Vec
        p, *d = gp_Pnt(), gp_Vec(), gp_Vec(), gp_Vec(), gp_Vec(), gp_Vec()
        out = np.empty((len(u), 6, 3))
        for k in range(len(u)):
            self.geom.D2(float(u[k]), float(v[k]), p, *d)      # p, u, v, uu, vv, uv
            out[k, 0] = p.X(), p.Y(), p.Z()
            for m, w in enumerate(d):
                out[k, m + 1] = w.X(), w.Y(), w.Z()
        return out

    def normal(self, uv):
        """Unit normal at (u, v), into the material."""
        if self.plane:
            return np.tile(self.sign * self.n, (len(uv), 1))
        j = self._jet(*np.asarray(uv, float).T)
        n = np.cross(j[:, 1], j[:, 2])
        return self.sign * n / np.linalg.norm(n, axis=1, keepdims=True)

    def foot(self, X, uv):
        """(signed distance, its gradient, foot parameters), from a nearby start `uv`."""
        if self.plane:
            r = X - self.o
            return self.sign * (r @ self.n), np.tile(self.sign * self.n, (len(X), 1)), np.c_[r @ self.x, r @ self.y]
        uv = np.array(uv, float)
        for _ in range(12):
            j = self._jet(*uv.T)
            r = j[:, 0] - X
            g = np.einsum("nij,nj->ni", j[:, 1:3], r)
            H = np.einsum("nij,nkj->nik", j[:, 1:3], j[:, 1:3])
            H[:, 0, 0] += np.einsum("ni,ni->n", j[:, 3], r)
            H[:, 1, 1] += np.einsum("ni,ni->n", j[:, 4], r)
            c = np.einsum("ni,ni->n", j[:, 5], r)
            H[:, 0, 1] += c
            H[:, 1, 0] += c
            try:
                step = np.linalg.solve(H, g[..., None])[..., 0]
            except np.linalg.LinAlgError:
                raise _Fail("a face curves too tightly for this radius") from None
            uv -= step
            if (np.linalg.norm(j[:, 1:3], axis=2) * np.abs(step)).max() < 1e-13 * (1 + np.abs(X).max()):
                break
        j = self._jet(*uv.T)
        n = np.cross(j[:, 1], j[:, 2])
        n *= self.sign / np.linalg.norm(n, axis=1, keepdims=True)
        return np.einsum("ni,ni->n", X - j[:, 0], n), n, uv


def _solve(X, rows, size):
    """Newton for three conditions per point. `rows(X)` -> (residuals (n, 3), gradients (n, 3, 3))."""
    for _ in range(40):
        f, J = rows(X)
        try:
            step = np.linalg.solve(J, f[..., None])[..., 0]
        except np.linalg.LinAlgError:
            raise _Fail("the faces run parallel within the radius") from None
        X = X - step
        worst = np.abs(step).max()
        if not np.isfinite(worst) or worst > 100 * size:
            break
        if worst < 1e-13 * size:
            return X
    if worst < 1e-10 * size:
        return X
    raise _Fail("no blend of this radius fits between the faces")


class _At:
    """`_solve` rows for distances to supports, keeping each one's foot as the next start."""

    def __init__(self, supports, starts, targets, extra=None):
        self.s, self.uv, self.t, self.extra = supports, list(starts), targets, extra

    def __call__(self, X):
        d, g = [], []
        for k, s in enumerate(self.s):
            a, b, self.uv[k] = s.foot(X, self.uv[k])
            d.append(a - self.t[k])
            g.append(b)
        if self.extra is not None:
            a, b = self.extra(X, d, g)
            d, g = d[:2] + [a], g[:2] + [b]
        return np.stack(d, 1), np.stack(g, 1)


# ---- corners of any number of faces --------------------------------------------

def _trees(faces, ops):
    """Every way to read a corner as nested intersections (ops[k] > 0) and unions of its faces, where
    ops[k] joins faces[k] to the next one round. Each face appears once (Dobkin et al. 1988 show one
    such formula always exists for a polygon, which a corner is, seen from its point)."""
    @lru_cache(maxsize=None)
    def chain(i, j):
        if i == j:
            return [faces[i % n]]
        out = []
        for k in range(i, j):
            for a in chain(i, k):
                for b in chain(k + 1, j):
                    op, kids = ops[k % n], []
                    for x in (a, b):
                        kids += x[1] if isinstance(x, tuple) and x[0] == op else [x]
                    out.append((op, kids))
        return out
    n = len(faces)
    return [t for i in range(n) for t in chain(i, i + n - 1)]


def _nestings(faces):
    """Every nesting of intersections and unions that uses each of a few faces once."""
    @lru_cache(maxsize=None)
    def of(part):
        if len(part) == 1:
            return [part[0]]
        out = {}
        for bits in range(1, 2 ** (len(part) - 1)):              # part[0] always on the first side
            b = tuple(x for k, x in enumerate(part[1:]) if bits >> k & 1)
            a = tuple(x for x in part if x not in b)
            for x in of(a):
                for y in of(b):
                    for op in (1, -1):
                        kids = []
                        for z in (x, y):
                            kids += z[1] if isinstance(z, tuple) and z[0] == op else [z]
                        t = op, sorted(kids, key=repr)
                        out[repr(t)] = t
        return list(out.values())
    return of(tuple(faces))


def _leaves(t):
    return {t} if not isinstance(t, tuple) else set().union(*map(_leaves, t[1]))


def _depth(t):
    return 0 if not isinstance(t, tuple) else 1 + max(map(_depth, t[1]))


def _across(t, m, a):
    """The part of the tree through which face a acts on face m: what m is joined to, a's share of it."""
    kid = next(x for x in t[1] if m in _leaves(x))
    if a in _leaves(kid):
        return _across(kid, m, a)
    return next(x for x in t[1] if a in _leaves(x))


class _Field:
    """One smooth function of the distances to a corner's faces, zero on the blended surface. Joining
    two parts at level g solves phi(1 - (h1 - g) / r) + phi(1 - (h2 - g) / r) = 1: on g = 0 that is the
    edge's own section, and where the others are further than r it is the nearer part itself, so the
    corner runs into its edges as one C2 surface."""

    def __init__(self, supports, starts, tree, r, shape):
        self.s, self.start, self.tree, self.r, self.shape = supports, starts, tree, r, shape

    def distances(self, X, uv=None):
        out = {}
        for f, s in self.s.items():
            start = None if s.plane else (np.tile(self.start[f], (len(X), 1)) if uv is None or f not in uv else uv[f])
            d, g, foot = s.foot(X, start)
            if uv is not None:
                uv[f] = foot
            out[f] = d, g
        return out

    def read(self, D, tree=None):
        """(value, gradient) of a part of the tree, from `distances`."""
        tree = self.tree if tree is None else tree
        if not isinstance(tree, tuple):
            return D[tree]
        op, kids = tree
        g, n = self.join([(op * h, op * n) for h, n in (self.read(D, k) for k in kids)], self.r)
        return op * g, op * n

    def join(self, parts, r):
        """(value, gradient) of the smooth least of several."""
        H, G = (np.stack(x, 1) for x in zip(*parts))
        g = H.min(1)
        for _ in range(60):
            u = (1 - (H - g[:, None]) / r).clip(0)
            step = (self.shape.phi(u).sum(1) - 1) / self.shape.dphi(u).sum(1) * r
            g = g - step
            if np.abs(step).max() < 1e-15 * r:
                break
        w = self.shape.dphi((1 - (H - g[:, None]) / r).clip(0))
        return g, (w[..., None] * G).sum(1) / w.sum(1)[:, None]


# ---- splines through solved points --------------------------------------------

def _knots(spans, degree=DEGREE):
    k = np.linspace(0, 1, spans + 1)
    return np.r_[[0.0] * degree, k, [1.0] * degree]


def _nodes(t, degree):
    return np.convolve(t[1:-1], np.ones(degree) / degree, mode="valid").clip(0, 1)


def _interpolate(t, degree, values):
    from scipy.interpolate import make_interp_spline
    return make_interp_spline(_nodes(t, degree), values, k=degree, t=t, check_finite=False).c


def _spline(t, c, degree=DEGREE):
    from scipy.interpolate import BSpline
    return BSpline(t, c, degree)


def _mids(t):
    k = np.unique(t)
    return (k[:-1, None] + (k[1:] - k[:-1])[:, None] * np.array([0.13, 0.5, 0.87])).ravel()


class _Patch:
    """A fitted face over the unit square, `at(U, V)` its exact points at flat arrays of parameters."""

    def __init__(self, at, vspans, tol, uspans=None, strict=True, gap=0.0):
        from . import surfacing as S
        tv = _knots(vspans)
        nv, mv = _nodes(tv, DEGREE), _mids(tv)
        for u in (0.0, 0.5, 1.0):                                # the basis across, on its own, before spending on the one along
            c = _interpolate(tv, DEGREE, at(np.full(len(nv), u), nv))
            miss = np.linalg.norm(_spline(tv, c)(mv) - at(np.full(len(mv), u), mv), axis=1).max()
            if miss > tol and strict:
                raise _Coarse(float(miss))
        last = np.inf
        for spans, degree in ([(1, 1)] if uspans is None else []) + [(n, DEGREE) for n in ((uspans,) if uspans else (1, 2, 4, 8, 16, 32, 64, 128))]:
            tu = _knots(spans, degree)
            nu = _nodes(tu, degree)
            U, V = np.meshgrid(nu, nv, indexing="ij")
            X = at(U.ravel(), V.ravel()).reshape(len(nu), len(nv), 3)
            P = _interpolate(tv, DEGREE, _interpolate(tu, degree, X).swapaxes(0, 1)).swapaxes(0, 1)
            self.s = S.Surface(P, degree, DEGREE, uknots=tu, vknots=tv)
            u, v = _mids(tu), _mids(tv)[1::3]
            if uspans is None and degree == 1:
                v = v[[0, len(v) // 2]]
            U, V = np.meshgrid(u, v, indexing="ij")
            self.miss = float(np.linalg.norm(self.s(u, v).reshape(-1, 3) - at(U.ravel(), V.ravel()), axis=1).max())
            # A wall drawn through points has knots of its own, and past them refining buys little.
            if self.miss <= tol or (self.miss <= gap and last < 8 * self.miss):
                break
            last = self.miss
        self.at, self.geom = at, self.s.geom
        self.sides = {}


def _line2d(p, q, a, b):
    """The pcurve running p to q while the edge's parameter runs a to b."""
    from OCP.Geom2d import Geom2d_BSplineCurve
    from OCP.gp import gp_Pnt2d
    from OCP.OCP.collections import Array1_double, Array1_gp_Pnt2d, Array1_int
    P, K, M = Array1_gp_Pnt2d(1, 2), Array1_double(1, 2), Array1_int(1, 2)
    for i, (x, t) in enumerate(((p, a), (q, b)), 1):
        P.SetValue(i, gp_Pnt2d(float(x[0]), float(x[1])))
        K.SetValue(i, float(t))
        M.SetValue(i, 2)
    return Geom2d_BSplineCurve(P, K, M, 1)


def _curve2d(uv, t, degree):
    from OCP.Geom2d import Geom2d_BSplineCurve
    from OCP.gp import gp_Pnt2d
    from OCP.OCP.collections import Array1_double, Array1_gp_Pnt2d, Array1_int
    c = _interpolate(t, degree, uv)
    k, m = np.unique(t, return_counts=True)
    P, K, M = Array1_gp_Pnt2d(1, len(c)), Array1_double(1, len(k)), Array1_int(1, len(k))
    for i, p in enumerate(c, 1):
        P.SetValue(i, gp_Pnt2d(float(p[0]), float(p[1])))
    for i in range(len(k)):
        K.SetValue(i + 1, float(k[i]))
        M.SetValue(i + 1, int(min(m[i], degree + 1)))
    return Geom2d_BSplineCurve(P, K, M, degree)


# ---- the solid's topology -----------------------------------------------------

def _map(shape, kind):
    from OCP.OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as Map
    from OCP.TopExp import TopExp
    m = Map()
    TopExp.MapShapes_s(shape, kind, m)
    return m


def _each(shape, kind):
    from OCP.TopExp import TopExp_Explorer
    ex = TopExp_Explorer(shape, kind)
    while ex.More():
        yield ex.Current()
        ex.Next()


class _Solid:
    """Faces, edges and vertices by number, and which meet where."""

    def __init__(self, shape):
        from OCP.BRep import BRep_Tool
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX, TopAbs_WIRE, TopAbs_FORWARD
        from OCP.BRepTools import BRepTools_WireExplorer
        from OCP.TopoDS import TopoDS
        from OCP.TopExp import TopExp
        self.shape = shape
        self.fm, self.em, self.vm = (_map(shape, k) for k in (TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX))
        self.faces = {self.fm.FindIndex(f): TopoDS.Face(f) for f in _each(shape, TopAbs_FACE)}
        self.edges = {i: TopoDS.Edge(self.em.FindKey(i).Oriented(TopAbs_FORWARD)) for i in range(1, self.em.Extent() + 1)}
        self.wires, self.sides, self.ends = {}, {i: [] for i in self.edges}, {}
        for f, face in self.faces.items():
            fwd = TopoDS.Face(face.Oriented(TopAbs_FORWARD))
            self.wires[f] = []
            for w in _each(fwd, TopAbs_WIRE):
                we, loop = BRepTools_WireExplorer(TopoDS.Wire(w), fwd), []
                while we.More():
                    e = we.Current()
                    i, o = self.em.FindIndex(e), e.Orientation() == TopAbs_FORWARD
                    loop.append((i, o))
                    self.sides[i].append((f, o))
                    we.Next()
                if len(loop) != sum(1 for _ in _each(w, TopAbs_EDGE)):
                    raise _Fail(f"face {f} has a wire that does not chain")
                self.wires[f].append(loop)
        self.at = {}
        for i, e in self.edges.items():
            a, b = TopExp.FirstVertex_s(e), TopExp.LastVertex_s(e)
            if a.IsNull() or b.IsNull():
                raise _Fail(f"edge {i} has no ends")
            self.ends[i] = self.vm.FindIndex(a), self.vm.FindIndex(b)
            if BRep_Tool.Degenerated_s(e):
                continue
            for v in set(self.ends[i]):
                self.at.setdefault(v, []).append(i)
        self.supports, self.spines = {}, {}

    def support(self, f):
        if f not in self.supports:
            self.supports[f] = _Support(self.faces[f])
        return self.supports[f]

    def point(self, v):
        from OCP.BRep import BRep_Tool
        from OCP.TopoDS import TopoDS
        return np.array(BRep_Tool.Pnt_s(TopoDS.Vertex(self.vm.FindKey(v))).Coord())

    def range(self, e):
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        c = BRepAdaptor_Curve(self.edges[e])
        return c.FirstParameter(), c.LastParameter()

    def curve(self, e, t):
        """Points and derivatives of edge e (of its smooth stand-in, once made)."""
        if e in self.spines:
            return tuple(c(np.asarray(t, float)) for c in self.spines[e])
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.gp import gp_Pnt, gp_Vec
        c = BRepAdaptor_Curve(self.edges[e])
        out = np.empty((len(t), 3, 3))
        p, a, b = gp_Pnt(), gp_Vec(), gp_Vec()
        for k, x in enumerate(t):
            c.D2(float(x), p, a, b)
            out[k] = p.Coord(), a.Coord(), b.Coord()
        return out[:, 0], out[:, 1], out[:, 2]

    def smooth_spines(self, chosen, size):
        """Stand-ins for edges that OpenCascade holds as fitted splines (a boolean's intersection
        curve is only C1 in places, and sections square to it would inherit its wobble): the
        true crossing of the two surfaces, spaced evenly along its length."""
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.GeomAbs import GeomAbs_BezierCurve, GeomAbs_BSplineCurve, GeomAbs_OtherCurve
        from scipy.interpolate import make_interp_spline
        for e, (_, fi, fj, *_rest) in chosen.items():
            if BRepAdaptor_Curve(self.edges[e]).GetType() not in (GeomAbs_BSplineCurve, GeomAbs_BezierCurve, GeomAbs_OtherCurve):
                continue
            lo, hi = self.range(e)
            sup = [self.support(fi), self.support(fj)]
            q = t = np.linspace(lo, hi, 129)
            fine = np.linspace(lo, hi, 4097)
            for _ in range(6):
                C, T = self.curve(e, t)[:2]
                T = T / np.linalg.norm(T, axis=1, keepdims=True)
                at = _At(sup, [self.on(e, fi, t), self.on(e, fj, t)], [np.zeros(len(t))] * 2,
                         lambda X, *_: (((X - C) * T).sum(1), T))
                c = make_interp_spline(q, _solve(C, at, size), k=DEGREE)
                self.spines[e] = c, c.derivative(), c.derivative(2)
                speed = np.linalg.norm(self.spines[e][1](fine), axis=1)
                if speed.max() / speed.min() - 1 < 1e-9:
                    break
                far = np.r_[0, np.cumsum(0.5 * (speed[1:] + speed[:-1]))]
                t = np.interp(np.linspace(0, far[-1], len(q)), far, fine)
                t[0], t[-1] = lo, hi

    def on(self, e, f, t):
        """Edge e's parameters on face f at t."""
        from OCP.BRep import BRep_Tool
        if self.support(f).plane:
            P = self.curve(e, t)[0] - self.support(f).o
            return np.c_[P @ self.support(f).x, P @ self.support(f).y]
        lo, hi = self.range(e)
        c = BRep_Tool.CurveOnSurface_s(self.edges[e], self.faces[f], lo, hi)
        return np.array([c.Value(float(x)).Coord() for x in np.clip(t, lo, hi)])

    def turn(self, e):
        """(most degrees between the two faces' normals, +1 convex or -1 concave, face i, face j, least degrees), or None
        for an edge that does not lie between two different faces."""
        if len(self.sides[e]) != 2 or self.sides[e][0][0] == self.sides[e][1][0]:
            return None
        (fi, oi), (fj, oj) = self.sides[e]
        lo, hi = self.range(e)
        t = np.linspace(lo, hi, 9)[1:-1]
        T = self.curve(e, t)[1]
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        ni, nj = (-self.support(f).normal(self.on(e, f, t)) for f in (fi, fj))      # outward
        from OCP.TopAbs import TopAbs_FORWARD
        into = np.cross(nj, T) * (1 if oj == (self.faces[fj].Orientation() == TopAbs_FORWARD) else -1)
        angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(ni, nj), axis=1), (ni * nj).sum(1)))
        bend = (into * ni).sum(1)
        sign = -1 if bend.sum() > 0 else 1
        if angle.min() > SHARP_DEGREES and (sign * bend > 0).any():
            raise _Fail(f"edge {e} turns from convex to concave")
        return float(angle.max()), sign, fi, fj, float(angle.min())


# ---- blending -----------------------------------------------------------------

def _swings(k):
    """Times a closed curve's curvature turns by a hundredth of its range or more."""
    k = np.roll(k, -int(np.argmax(k)))
    turns, way, last = 0, -1, k[0]
    for x in np.r_[k, k[0]]:
        if (x - last) * way > 0:
            last = x
        elif abs(x - last) > 0.01 * np.ptp(k):
            turns, way, last = turns + 1, -way, x
    return turns + 1


class _Round:
    def __init__(self, solid, chosen, r, tol, vspans, size, shape):
        self.shape = shape
        self.S, self.r, self.tol, self.nv, self.size = solid, r, tol, vspans, size
        self.gap = 0.2 * CLOSURE * size                         # a miss that is still no visible gap
        self.chosen = chosen                                    # edge -> (sign, face i, face j)
        self.patches, self.made, self.lean, self.reach = [], {}, {}, {}
        self.vertices, self.springs, self.trims, self.links, self.sections = {}, {}, {}, {}, {}
        from OCP.BRep import BRep_Builder
        self.b = BRep_Builder()

    # vertices and edges

    def vertex(self, v, X):
        """The new corner at X near old vertex v, made once."""
        from OCP.gp import gp_Pnt
        from OCP.TopoDS import TopoDS_Vertex
        near = self.vertices.setdefault(v, [])
        for P, V in near:
            if np.linalg.norm(P - X) < 20 * self.tol + 1e-9 * self.size:
                return V
        V = TopoDS_Vertex()
        self.b.MakeVertex(V, gp_Pnt(*map(float, X)), self.etol)
        near.append((X, V))
        return V

    @property
    def etol(self):
        return max(1e-6, 4 * self.tol, 2 * self.gap)       # the least a boolean leaves on its own edges

    def edge(self, curve, a, b, Va, Vb):
        from OCP.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED
        from OCP.TopoDS import TopoDS_Edge
        from OCP.TopLoc import TopLoc_Location
        E = TopoDS_Edge()
        self.b.MakeEdge(E, curve, self.etol)
        self.b.Add(E, Va.Oriented(TopAbs_FORWARD))
        self.b.Add(E, Vb.Oriented(TopAbs_REVERSED))
        self.b.Range(E, float(a), float(b), True)
        return dict(E=E, a=a, b=b, Va=Va, Vb=Vb, loc=TopLoc_Location())

    def lay(self, rec, geom, c2d, loc=None, other=None):
        """Give an edge its curve on a surface (`other`: its second one, on a closed surface)."""
        args = (c2d,) if other is None else (c2d, other)
        self.b.UpdateEdge(rec["E"], *args, geom, loc or rec["loc"], self.etol)
        self.b.Range(rec["E"], float(rec["a"]), float(rec["b"]), False)

    # corners

    def kind(self, v):
        """How the blended edges at v end: a dict with "kind" and what it needs."""
        S = self.S
        here = [e for e in S.at[v] if e in self.chosen]
        if v in self.made:
            return self.made[v]
        rest = [e for e in S.at[v] if e not in self.chosen]
        faces = sorted({f for e in S.at[v] for f, _ in S.sides[e]})
        out = None
        closed = [e for e in here if S.ends[e] == (v, v)]
        where = f"at {np.round(S.point(v), 3).tolist()}"
        smooth_rest = all((t := S.turn(e)) is None or t[0] <= SHARP_DEGREES for e in rest)
        if closed or (len(here) == 2 and self._runs_on(v, *here)):
            if len(here) > (1 if closed else 2) or not smooth_rest:
                raise _Fail(f"a sharp edge runs into the middle of a blended one {where}")
            out = dict(kind="along", plane=self._cut(v, here[0], rest))
        elif len(faces) > 3 and len(faces) == len(S.at[v]) == len(here):
            out = dict(kind="web")
        elif len(faces) != 3 or len(S.at[v]) != 3:
            raise _Fail(f"a corner of {len(faces)} faces and {len(S.at[v])} edges {where}, {len(here)} of them blended; "
                        "past three faces every edge there has to be")
        else:
            signs = [self.chosen[e][0] for e in here]
            if len(here) == 3:
                odd = [e for e, s in zip(here, signs) if signs.count(s) == 1]
                out = dict(kind="saddle", odd=odd[0]) if odd else dict(kind="corner")
            elif len(here) == 2:
                if signs[0] != signs[1]:
                    raise _Fail(f"a convex and a concave edge meet across a sharp one {where}")
                out = dict(kind="mitre", rest=rest[0])
            else:
                out = dict(kind="end")
        out["faces"], out["here"], out["rest"] = faces, here, rest
        self.made[v] = out
        if out["kind"] == "web":
            self._web(v, out)
        return out

    def _web(self, v, k):
        """The field of a corner of many faces, and where each edge's own section gives way to it."""
        from OCP.BRepClass3d import BRepClass3d_SolidClassifier
        from OCP.gp import gp_Pnt
        from OCP.TopAbs import TopAbs_IN
        S, r = self.S, self.r
        V, where = S.point(v), f"at {np.round(S.point(v), 3).tolist()}"
        ring, loop = [], [k["here"][0]]                          # the faces in order round the corner, ring[n] before loop[n]
        f = self.chosen[loop[0]][1]
        while True:
            ring.append(f)
            _, a, b, *_ = self.chosen[loop[-1]]
            f = b if a == f else a
            e = [x for x in k["here"] if x not in loop and f in self.chosen[x][1:3]]
            if len(e) != 1:
                break
            loop.append(e[0])
        if len(loop) != len(k["here"]):
            raise _Fail(f"the faces do not make one ring {where}")
        ops = [self.chosen[e][0] for e in loop]
        N = {f: S.support(f).normal(np.zeros((1, 2)) if (q := self._uv(v, f)) is None else q[None])[0] for f in ring}
        rng = np.random.default_rng(0)
        way = rng.normal(size=(300, 3))
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        way = way[np.min([np.abs(way @ n) for n in N.values()], axis=0) > 0.03]
        inside = BRepClass3d_SolidClassifier(S.shape)
        eps = 1e-3 * min([r] + [np.linalg.norm(np.diff(S.curve(e, S.range(e))[0], axis=0)) or r for e in loop])
        truth = []
        for w in way:
            inside.Perform(gp_Pnt(*map(float, V + eps * w)), 1e-9)
            truth.append(inside.State() == TopAbs_IN)

        # faces cut from one plane count once: two ridges in line have a slope between them on both sides
        same = {}
        for f in ring:
            same[f] = next((g for g in same.values() if S.support(f).plane and S.support(g).plane and N[f] @ N[g] > 1 - 1e-12), f)
        own = list(dict.fromkeys(same.values()))
        if len(own) < len(ring) and len(own) > 6:
            raise _Fail(f"too many faces of one plane {where}")

        def holds(t):
            if not isinstance(t, tuple):
                return way @ N[t] > 0
            return (np.all if t[0] > 0 else np.any)([holds(x) for x in t[1]], axis=0)
        fits = [t for t in (_trees(ring, ops) if len(own) == len(ring) else _nestings(own)) if (holds(t) == truth).all()]
        if not fits:
            raise _Fail(f"the {len(ring)} faces {where} do not nest into one corner")
        tree = min(fits, key=_depth)
        k.update(ring=ring, loop=loop, up=self._up(-np.array([N[f] for f in ring]), where),
                 field=_Field({f: S.support(f) for f in own}, {f: self._uv(v, f) for f in own}, tree, r, self.shape))
        # What bounds the flat part of each face: the trim lines of its two edges where they cross, or a curve
        # between them where a line bends first under a face further round: [(edge, sign, part)], one part
        # where both edges join m to the same one, else two whose crossing the curve rounds off
        k["same"], k["link"] = same, {m: [] for m in ring}
        for n, m in enumerate(ring):
            e, g = loop[n - 1], loop[n]
            parts = [_across(tree, same[m], same[ring[n - 1]]), _across(tree, same[m], same[ring[(n + 1) % len(ring)]])]
            if parts[0] is parts[1]:
                k["link"][m] = [(None, ops[n], parts[0])]
            elif any(isinstance(x, tuple) for x in parts):
                both = [(e, ops[n - 1], parts[0]), (g, ops[n], parts[1])]
                cross = self._cross(v, k, m, both)
                if any(self._last_felt(v, k, x, m, []) > self._along(v, x[0], cross) - 1e-9 * r for x in both):
                    k["link"][m] = both
        k["stop"] = {e: self._reach(v, e, k) for e in loop}

    def _cross(self, v, k, m, both):
        """Where the two curves that bound face m's flat part cross."""
        field, uv = k["field"], {}

        def rows(X):
            D = field.distances(X, uv)
            h = [field.read(D, part) for _, _, part in both]
            d, n = D[k["same"][m]]
            return (np.stack([d, *(x[0] - sign * self.r for x, (_, sign, _) in zip(h, both))], 1),
                    np.stack([n, *(x[1] for x in h)], 1))
        a, b = (next(f for f in self.chosen[e][1:3] if f != m) for e, *_ in both)
        X, _ = self._near(v, (m, a, b), [np.zeros(1), *(np.full(1, sign * self.r) for _, sign, _ in both)])
        return _solve(X, rows, self.size)[0]

    def _along(self, v, e, X):
        """How far along edge e from corner v the section through X lies, mm."""
        lo, hi, first, speed = self._ends(v, e)
        t0 = lo if first else hi
        return abs(speed) * (self._param(e, np.array([t0]), X[None])[0] - t0) * (1 if first else -1)

    def _ends(self, v, e):
        lo, hi = self.S.range(e)
        first = self.S.ends[e][0] == v
        return lo, hi, first, np.linalg.norm(self.S.curve(e, [lo if first else hi])[1][0])

    def _last_felt(self, v, k, link, m, others):
        """How far along an edge from the corner its trim line on face m still bends to other faces, mm."""
        field, (e, _, part) = k["field"], link
        lo, hi, first, speed = self._ends(v, e)
        g = next(f for f in self.chosen[e][1:3] if f != m)
        s = np.array([0.0 if self.chosen[e][1] == m else 1.0])

        def felt(x):
            t = np.array([lo + x / speed if first else hi - x / speed])
            D = field.distances(self.section_at(e, t, s)[0])
            return (abs(field.read(D, part)[0][0] - D[k["same"][g]][0][0]) > 1e-12 * self.size
                    or any(sign * field.read(D, other)[0][0] < (1 + CURL) * self.r for _, sign, other in others if other is not part))
        far = [x for x in np.linspace(0, 8, 65)[1:] * self.r if x < speed * (hi - lo) and felt(x)]
        a = max(far, default=0.0)
        b = a + self.r / 8
        for _ in range(30):
            m_ = 0.5 * (a + b)
            a, b = (m_, b) if felt(m_) else (a, m_)
        return b

    @staticmethod
    def _up(N, where):
        """The direction from which every face at the corner is seen, as squarely as can be."""
        from scipy.optimize import nnls
        # nearest point of the normals' hull to the origin
        w = nnls(np.vstack([N.T, np.full(len(N), 10.0)]), np.r_[0, 0, 0, 10.0])[0]
        up = w @ N
        size = np.linalg.norm(up)
        if size < 0.1 or (N @ (up / size)).min() < 0.1:
            raise _Fail(f"no one direction sees every face of the corner {where}")
        return up / size

    def _reach(self, v, e, k):
        """The curve t(s) where edge e's section gives way to the corner: past it no other face is felt."""
        S, r, field = self.S, self.r, k["field"]
        sign, fi, fj, *_ = self.chosen[e]
        lo, hi = S.range(e)
        first = S.ends[e][0] == v
        out = 1.0 if first else -1.0
        speed = np.linalg.norm(S.curve(e, [lo if first else hi])[1][0])
        ring = k["ring"]
        ends, onset = [], []
        for f, g in ((fi, fj), (fj, fi)):
            i = ring.index(f)
            other = k["loop"][i - 1] if k["loop"][i] == e else k["loop"][i]
            h = next(x for x in self.chosen[other][1:3] if x != f)
            links = k["link"][f]
            if not links:                                        # the trim lines of the two edges cross on f
                X, _ = self._near(v, (f, g, h), [np.zeros(1), np.full(1, sign * r), np.full(1, self.chosen[other][0] * r)])
                ends.append(self._param(e, np.array([lo if first else hi]), X)[0])
                onset.append((h, self.chosen[other][0] * r))
                continue
            mine = (e, sign, links[0][2]) if links[0][0] is None else next(x for x in links if x[0] == e)
            far = self._last_felt(v, k, mine, f, links)
            ends.append((lo if first else hi) + out * (far + 0.25 * r) / speed)
            onset.append(None)
        s = np.linspace(0, 1, 65)[1:-1]

        def curve(s, c):
            """Along the line where each end's own neighbour starts to be felt, near that end: a gap
            between the two would be a sliver no spline resolves."""
            lines = [np.full(len(s), x) if on is None else self._param(
                e, np.full(len(s), x), self._near(
                    v, (fi, fj, on[0]), [*(sign * r * (1 - self.shape.section(s))).T, np.full(len(s), on[1])])[0])
                for x, on in zip(ends, onset)]
            w = s**3 * (10 - 15 * s + 6 * s**2)
            return (1 - w) * lines[0] + w * lines[1] + c * (4 * s * (1 - s))**3

        def clear(c):
            t = curve(s, out * c)
            if (t < lo).any() or (t > hi).any():
                raise _Fail(f"radius {r} uses up edge {e} near {np.round(S.point(v), 3).tolist()}")
            return np.abs(field.read(field.distances(self.section_at(e, t, s)[0]))[0]).max() < 1e-11 * self.size
        c, d = 0.0, 0.0
        if not clear(0.0):
            d = 0.25 * r / speed
            while not clear(d):
                c, d = d, 2 * d
            for _ in range(12):
                m = 0.5 * (c + d)
                c, d = (c, m) if clear(m) else (m, d)
            d *= 1.02
        return lambda s: curve(s, out * d)

    def section_at(self, e, t, s):
        """Points of edge e's blend at edge parameters t and section parameters s."""
        S = self.S
        sign, fi, fj, *_ = self.chosen[e]
        C, T = self.slice(e, t)
        d = sign * self.r * (1 - self.shape.section(s)) * self.grown(e, t)
        at = _At([S.support(fi), S.support(fj)], [S.on(e, fi, t), S.on(e, fj, t)], [d[:, 0], d[:, 1]],
                 lambda X, *_: (((X - C) * T).sum(1), T))
        return _solve(C, at, self.size), at

    def grown(self, e, t):
        """How many setbacks from faces i and j edge e's blend reaches at t (n, 2): 1 unless `level`ed."""
        return self.reach[e](t) if e in self.reach else 1.0

    def level(self):
        """Let the setback of a ring grow so its trim line on a curved wall runs level. A line that climbs and
        falls twice round a hole turns its curvature eight times, however exactly it is drawn, since the
        wall's curvature along it goes with the square of its tilt: that shows as a ripple. The setback
        never falls under the one asked for."""
        from scipy.interpolate import make_interp_spline
        S = self.S
        for e, (sign, fi, fj, *_) in self.chosen.items():
            if S.ends[e][0] != S.ends[e][1] or self.kind(S.ends[e][0])["kind"] != "along":
                continue
            t = np.linspace(*S.range(e), 129)
            grow = np.ones((len(t), 2))
            for w, (f, g) in enumerate(((fi, fj), (fj, fi))):
                if S.support(f).plane:
                    continue
                X, at = self.section_at(e, t, np.full(len(t), float(w)))
                D = np.gradient(X, t, axis=0)[1:-1]
                j = S.support(f)._jet(*at.uv[w][1:-1].T)
                m = S.support(f).normal(at.uv[w][1:-1])
                a = np.linalg.solve(np.einsum("nij,nkj->nik", j[:, 1:3], j[:, 1:3]), np.einsum("nij,nj->ni", j[:, 1:3], D)[..., None])[..., 0]
                bend = ((a[:, :1]**2 * j[:, 3] + a[:, 1:]**2 * j[:, 4] + 2 * a[:, :1] * a[:, 1:] * j[:, 5]) * m).sum(1) / (D * D).sum(1)
                if _swings(bend) <= 4:
                    continue
                centre = X[:-1].mean(0)
                n = np.linalg.svd(X[:-1] - centre)[2][2]
                n *= np.sign(((X - S.curve(e, t)[0]) @ n).mean())     # away from the edge
                climb = (X - centre) @ n
                if np.ptp(climb) < 1e-6 * self.size:
                    continue
                goal = np.full(len(climb), climb.max())
                C, T = self.slice(e, t)
                uv = [at.uv[w].copy()]

                def rows(Y):
                    d, m, uv[0] = S.support(f).foot(Y, uv[0])
                    return (np.stack([d, ((Y - C) * T).sum(1), (Y - centre) @ n - goal], 1),
                            np.stack([m, T, np.tile(n, (len(Y), 1))], 1))
                Y = _solve(X, rows, self.size)
                other = S.support(g).foot(Y, at.uv[1 - w])[0]
                grow[:, 1 - w] = sign * other / self.r
            if grow.max() > 1 + 1e-9:
                grow[-1] = grow[0]
                self.reach[e] = make_interp_spline(t, grow, k=DEGREE, bc_type="periodic")

    def _param(self, e, t, X):
        """The parameters whose sections of edge e hold the points X."""
        lo, hi = self.S.range(e)
        h = 1e-6 * (hi - lo)
        for _ in range(40):
            f, g = (((X - C) * N).sum(1) for C, N in (self.slice(e, t), self.slice(e, t + h)))
            step = f * h / (g - f)
            t = t - step
            if np.abs(step).max() < 1e-13 * (1 + abs(hi - lo)):
                break
        return t

    def _runs_on(self, v, e, f):
        T = [self._tangent(v, x) for x in (e, f)]
        return T[0] @ T[1] < -np.cos(np.radians(SHARP_DEGREES)) and self.chosen[e][0] == self.chosen[f][0]

    def _tangent(self, v, e):
        """Edge e's direction leaving v."""
        lo, hi = self.S.range(e)
        first = self.S.ends[e][0] == v
        d = self.S.curve(e, [lo if first else hi])[1][0]
        return d / np.linalg.norm(d) * (1 if first else -1)

    def _cut(self, v, e, rest):
        """The normal of the plane two successive blends share at v: square to the edge, unless other
        (smooth) edges leave v on either side. The trim lines must end on those, so it holds them:
        on a sloping skin a pocket's upright joints are not square to its rim."""
        T = self._tangent(v, e)
        a = [self._tangent(v, x) for x in rest]
        if not a:
            return None
        away = [x for x in a[1:] if np.linalg.norm(np.cross(x, a[0])) > 1e-6]
        n = np.cross(a[0], away[0]) if away else T - (T @ a[0]) * a[0]
        n /= np.linalg.norm(n)
        if abs(n @ T) < np.sin(np.radians(SHARP_DEGREES)):
            raise _Fail(f"an edge leaves the blended one at too flat an angle at {np.round(self.S.point(v), 3).tolist()}")
        return n

    def _uv(self, v, f):
        from OCP.BRep import BRep_Tool
        from OCP.TopoDS import TopoDS
        s = self.S.support(f)
        if s.plane:
            return None
        return np.array(BRep_Tool.Parameters_s(TopoDS.Vertex(self.S.vm.FindKey(v)), self.S.faces[f]).Coord())

    def _near(self, v, faces, targets, extra=None):
        """Points near corner v at the given distances from `faces`, and their feet."""
        n = len(targets[0])
        starts = [None if (q := self._uv(v, f)) is None else np.tile(q, (n, 1)) for f in faces]
        at = _At([self.S.support(f) for f in faces], starts, targets, extra)
        X = _solve(np.tile(self.S.point(v), (n, 1)), at, self.size)
        return X, at

    def _stop(self, e, v, s, first):
        """Edge parameter of the section's end at v, for each s."""
        S, r = self.S, self.r
        sign, fi, fj, *_ = self.chosen[e]
        lo, hi = S.range(e)
        k = self.kind(v)
        t = np.full(len(s), lo if first else hi, float)
        if k["kind"] == "along" and k["plane"] is None:
            return t
        if k["kind"] == "web":
            return k["stop"][e](s)
        d = sign * r * (1 - self.shape.section(s))
        targets = [d[:, 0], d[:, 1]]
        if k["kind"] == "along":
            third, V = None, S.point(v)
        else:
            third = next(f for f in k["faces"] if f not in (fi, fj))
        if k["kind"] == "mitre":
            wall = fi if fi in {f for f, _ in S.sides[k["rest"][0]]} else fj
            w = [fi, fj].index(wall)
            targets.append(d[:, w])
        elif k["kind"] == "end":
            targets.append(np.zeros(len(s)))
        elif third is not None:
            targets.append(np.full(len(s), (sign if k["kind"] == "corner" else -sign) * r))
        if third is None:
            X, _ = self._near(v, (fi, fj), targets, lambda X, *_: ((X - V) @ k["plane"], np.tile(k["plane"], (len(X), 1))))
        else:
            X, _ = self._near(v, (fi, fj, third), targets)
        return self._param(e, t, X)

    def slice(self, e, t):
        """Points of edge e and the normals of the planes its sections lie near: square to the edge, or,
        where one face has smooth joints leaving at both ends, holding their direction. A pocket's rim
        on a slope turns its corner in a tilted loop, and planes square to that cross within the radius."""
        if e not in self.lean:
            S = self.S
            here = [self.kind(v) for v in S.ends[e]]
            self.lean[e] = None
            for f in self.chosen[e][1:3]:
                a = [next((self._tangent(v, x) for x in k["rest"] if any(g == f for g, _ in S.sides[x])), None)
                     if k["kind"] == "along" else None for v, k in zip(S.ends[e], here)]
                if S.ends[e][0] != S.ends[e][1] and a[0] is not None and a[1] is not None and not S.support(f).geom.IsUPeriodic():
                    self.lean[e] = a[0], a[1] * np.sign(a[0] @ a[1])
                    break
        C, T, _ = self.S.curve(e, t)
        T = T / np.linalg.norm(T, axis=1, keepdims=True)
        if self.lean[e] is not None:
            lo, hi = self.S.range(e)
            w = ((np.asarray(t) - lo) / (hi - lo))[:, None]
            a = (1 - w) * self.lean[e][0] + w * self.lean[e][1]
            a /= np.linalg.norm(a, axis=1, keepdims=True)
            T = T - (T * a).sum(1, keepdims=True) * a
            T /= np.linalg.norm(T, axis=1, keepdims=True)
        return C, T

    def run(self, e):
        """The blend face of edge e: u along the edge, v from face i to face j."""
        S = self.S
        sign, fi, fj, *_ = self.chosen[e]
        va, vb = S.ends[e]
        cache = {}

        def limits(s):
            for x in set(s.tolist()) - cache.keys():
                cache[x] = None
            todo = np.array([x for x, y in cache.items() if y is None])
            if len(todo):
                a, b = self._stop(e, va, todo, True), self._stop(e, vb, todo, False)
                if not (a < b).all():
                    raise _Fail(f"radius {self.r} uses up edge {e}")
                cache.update(zip(todo.tolist(), zip(a, b)))
            return np.array([cache[x] for x in s.tolist()]).T

        def solve(q, s):
            a, b = limits(s)
            t = a + (b - a) * q
            return self.section_at(e, t, s)

        p = _Patch(lambda q, s: solve(q, s)[0], 2 * self.nv, self.tol, strict=self.nv < FINEST, gap=self.gap)
        p.name, p.edge = f"edge {e}", e
        self.patches.append(p)
        # springs, on the original faces
        tq = p.s.uknots if p.s.udeg > 1 else _knots(1)
        for w, (f, iso) in enumerate(((fi, 0.0), (fj, 1.0))):
            X = p.s([0.0, 1.0], [iso])[:, 0]
            V = [self.vertex(va, X[0]), self.vertex(vb, X[1])]
            rec = self.edge(p.geom.VIso(iso), 0, 1, *V)
            self.lay(rec, p.geom, _line2d((0, iso), (1, iso), 0, 1))
            sup = S.support(f)
            if sup.plane:                                        # the iso-curve in the plane's own axes, pole by pole
                c = self._flat(p.geom.VIso(iso), sup)
            else:
                c = self._traced(sup, len(np.unique(tq)) - 1, lambda q: solve(q, np.full(len(q), iso))[1].uv[w],
                                 lambda q: p.s(q, [iso])[:, 0], p.miss)
            self.lay_on(rec, f, c)
            self.springs[e, f] = rec
        # sections, shared with the neighbour at each end
        for iso, v in ((0.0, va), (1.0, vb)):
            k = self.kind(v)
            halves = ((0.0, 0.5), (0.5, 1.0)) if k["kind"] in ("corner", "web") else ((0.0, 1.0),)
            p.sides[iso] = []
            for a, b in halves:
                P = p.s([iso], [a, b])[0]
                made = next((x for x in self.sections.get(v, []) if k["kind"] in ("along", "mitre")), None)
                if made is not None:                            # laid by the other blend here (or by this one, closed)
                    flip = np.linalg.norm(p.s([iso], [0.0])[0, 0] - made["start"]) > np.linalg.norm(p.s([iso], [1.0])[0, 0] - made["start"])
                    q0, q1 = (1.0, 0.0) if flip else (0.0, 1.0)
                    if made["owner"] is p:
                        # a seam: the wire runs up it at u = 1 (its first curve) and down it at u = 0
                        self.lay(made, p.geom, _line2d((iso, 0), (iso, 1), 0, 1), other=made["c2d"])
                    else:
                        self.lay(made, p.geom, _line2d((iso, q0), (iso, q1), 0, 1))
                    p.sides[iso].append((made, not flip))
                    continue
                rec = self.edge(p.geom.UIso(iso), a, b, self.vertex(v, P[0]), self.vertex(v, P[1]))
                c = _line2d((iso, a), (iso, b), a, b)
                self.lay(rec, p.geom, c)
                rec.update(start=P[0], owner=p, c2d=c, of=e, half=a)
                self.sections.setdefault(v, []).append(rec)
                p.sides[iso].append((rec, True))
                if k["kind"] == "end":
                    third = next(f for f in k["faces"] if f not in (fi, fj))
                    self.link(v, third, rec, p.geom.UIso(iso), lambda s: solve(np.full(len(s), iso), s)[0], self._uv(v, third))

    def _flat(self, curve, sup):
        """A spline curve lying in a plane, in that plane's parameters."""
        from OCP.Geom2d import Geom2d_BSplineCurve
        from OCP.gp import gp_Pnt2d
        from OCP.OCP.collections import Array1_double, Array1_gp_Pnt2d, Array1_int
        n, k = curve.NbPoles(), curve.NbKnots()
        P, K, M = Array1_gp_Pnt2d(1, n), Array1_double(1, k), Array1_int(1, k)
        for i in range(1, n + 1):
            d = np.array(curve.Pole(i).Coord()) - sup.o
            P.SetValue(i, gp_Pnt2d(float(d @ sup.x), float(d @ sup.y)))
        for i in range(1, k + 1):
            K.SetValue(i, curve.Knot(i))
            M.SetValue(i, curve.Multiplicity(i))
        return Geom2d_BSplineCurve(P, K, M, curve.Degree())

    def _traced(self, sup, spans, feet, points, miss):
        """A pcurve through `feet(q)`, fine enough that it follows `points(q)` in space (a line
        passing close by a sphere's pole swings round it in parameters)."""
        near = max(2 * self.tol, 0.1 * self.gap, 2 * miss)
        while spans <= 512:
            t = _knots(spans)
            c = _curve2d(feet(_nodes(t, DEGREE)), t, DEGREE)
            m = _mids(t)
            on = np.array([sup.geom.Value(*c.Value(float(x)).Coord()).Coord() for x in m])
            if np.linalg.norm(on - points(m), axis=1).max() <= near:
                return c
            spans *= 2
        raise _Fail("a trim line cannot be followed on its face")

    def lay_on(self, rec, f, c2d):
        from OCP.BRep import BRep_Tool
        from OCP.TopLoc import TopLoc_Location
        loc = TopLoc_Location()
        self.lay(rec, BRep_Tool.Surface_s(self.S.faces[f], loc), c2d, loc)

    def link(self, v, f, rec, curve, points, uv0):
        """An edge new to face f at corner v (a cut section, or the rim of a saddle)."""
        sup = self.S.support(f)
        if sup.plane:
            c = self._flat(curve, sup)
        else:
            c = self._traced(sup, 2 * self.nv, lambda q: sup.foot(points(q), np.tile(uv0, (len(q), 1)))[2], points, self.patches[-1].miss)
        self.lay_on(rec, f, c)
        self.links.setdefault((v, f), []).append(rec)

    def web(self, v, k):
        """The corner's face in quarters: one at each point where two of its bounding curves meet, all
        reaching to one middle point. Points come from a map spread over the plane square to `up`."""
        S, field, ring, loop, up = self.S, k["field"], k["ring"], k["loop"], k["up"]
        flat = np.linalg.svd(up[None])[2][1:]

        def section(e, m):
            """Points of e's end section, q running from face m to the other."""
            fwd = self.chosen[e][1] == m

            def at(q):
                s = q if fwd else 1 - q
                return self.section_at(e, self._stop(e, v, s, S.ends[e][0] == v), s)[0]
            return at

        def link(m, links, A, B):
            way = (B - A) / np.linalg.norm(B - A)

            def at(q):
                P = A + q[:, None] * (B - A)
                uv = {}

                def rows(X):
                    D = field.distances(X, uv)
                    parts = [(sign * h, sign * g) for sign, (h, g) in ((x[1], field.read(D, x[2])) for x in links)]
                    h, g = parts[0] if len(parts) == 1 else field.join(parts, CURL * self.r)
                    d, n = D[k["same"][m]]
                    return (np.stack([d, h - self.r, (X - P) @ way], 1),
                            np.stack([n, g, np.tile(way, (len(X), 1))], 1))
                return _solve(P, rows, self.size)
            return at
        ends = np.array([0.0, 1.0])
        sides = []                                               # (points from one end to the other, edge or None, face it starts on)
        for n, m in enumerate(ring):
            links = k["link"][m]
            if links:
                A, B = section(loop[n - 1], ring[n - 1])(ends)[1], section(loop[n], m)(ends)[0]
                sides.append((link(m, links, A, B), None, m))
            sides.append((section(loop[n], m), loop[n], m))
        mids = [c(np.array([0.5]))[0] for c, *_ in sides]
        centre = np.mean(mids, axis=0)

        def drop(P):
            """Onto the blend, straight along `up`."""
            uv = {}

            def rows(X):
                h, g = field.read(field.distances(X, uv))
                return np.c_[h, (X - P) @ flat.T], np.stack([g, *np.broadcast_to(flat[:, None], (2, len(X), 3))], 1)
            return _solve(P, rows, self.size)
        centre = drop(centre[None])[0]
        spokes, halves, mid = {}, {}, None

        def half(i, start):
            """The half of side i by its start (or its end), leaving that end: (record, does it run that way)."""
            _, e, m = sides[i]
            if e is not None:
                m = m if start else next(x for x in self.chosen[e][1:3] if x != m)
                first = self.chosen[e][1] == m
                return next(x for x in self.sections[v] if x["of"] == e and (x["half"] == 0) == first), first
            return halves.get((i, start)), True
        from .classa import STRIPE_PITCH
        spans = max(WEB // 4, 2 * self.nv)
        while True:
            made = []
            for i in range(len(sides)):
                # w = 0 runs up side i, u = 0 back down the side before
                here, back = sides[i][0], sides[i - 1][0]
                K, M, L = here(np.zeros(1))[0], mids[i], mids[i - 1]

                def at(U, W, here=here, back=back, K=K, M=M, L=L):
                    a, ia = np.unique(U, return_inverse=True)
                    b, ib = np.unique(W, return_inverse=True)
                    A, B = here(a / 2)[ia], back(1 - b / 2)[ib]
                    U, W = U[:, None], W[:, None]
                    P = ((1 - W) * A + W * (L + U * (centre - L)) + (1 - U) * B + U * (M + W * (centre - M))
                         - (1 - U) * (1 - W) * K - U * (1 - W) * M - (1 - U) * W * L - U * W * centre)
                    return drop(P)
                p = _Patch(at, spans, self.tol, uspans=spans, strict=False, gap=self.gap)
                p.name, p.edge, p.face, p.probe = f"corner {v}", None, sides[i][2], (0.0, 0.0)
                g = np.linspace(0, 1, 17)
                turn = np.cross(p.s.derivative(g, g, 1, 0), p.s.derivative(g, g, 0, 1)) @ up
                if turn.min() * turn.max() <= 0:
                    raise _Fail(f"the corner at {np.round(S.point(v), 3).tolist()} is too bent to lay out")
                made.append(p)
            left = self._seams(v, sides, made, up, flat)
            q = np.linspace(0, 1, 37)
            off = max([0.0] + [np.linalg.norm(x - y, axis=1).max() for i, (c, e, _) in enumerate(sides) if e is None for x, y in
                               ((made[i].s(q, [0.0])[:, 0], c(q / 2)), (made[(i + 1) % len(made)].s([0.0], q)[0], c(1 - q / 2)))])
            # how far the inside strays from the field is only shape; what shows is a seam or a gap
            if left <= np.tan(np.radians(0.2)) * STRIPE_PITCH / self.size * self.r and off <= max(self.tol, self.gap):
                break
            if spans >= WEB:
                raise _Fail(f"the corner at {np.round(S.point(v), 3).tolist()} cannot be laid smoothly")
            spans *= 2
        for p in made:
            p.strays, p.miss = p.miss, off
        for i, p in enumerate(made):
            self.patches.append(p)
            P = p.s([0.0, 1.0], [0.0, 1.0])
            mid = mid or self.vertex(v, P[1, 1])
            loop_ = []
            for j, start, q, curve, tip in ((i, True, lambda x: (x, 0.0), lambda p=p: p.geom.VIso(0.0), P[1, 0]),
                                            ((i - 1) % len(sides), False, lambda x: (0.0, x), lambda p=p: p.geom.UIso(0.0), P[0, 1])):
                rec, first = half(j, start)
                if rec is None:
                    m = sides[j][2]
                    rec = halves[j, start] = self.edge(curve(), 0, 1, self.vertex(v, P[0, 0]), self.vertex(v, tip))
                    c = sides[j][0]
                    self.link(v, m, rec, curve(), (lambda x, c=c: c(x / 2)) if start else (lambda x, c=c: c(1 - x / 2)), self._uv(v, m))
                to = (q(0.0), q(1.0)) if first else (q(1.0), q(0.0))
                self.lay(rec, p.geom, _line2d(*to, rec["a"], rec["b"]))
                loop_.append((rec, first))
            for j, q, curve, tip in ((i, lambda x: (1.0, x), p.geom.UIso(1.0), P[1, 0]),
                                     ((i - 1) % len(sides), lambda x: (x, 1.0), p.geom.VIso(1.0), P[0, 1])):
                if j not in spokes:
                    spokes[j] = self.edge(curve, 0, 1, self.vertex(v, tip), mid)
                self.lay(spokes[j], p.geom, _line2d(q(0.0), q(1.0), 0, 1))
                loop_.append((spokes[j], True))
            p.loop = [loop_[0], loop_[2], _flip(loop_[3]), _flip(loop_[1])]

    def _seams(self, v, sides, made, up, flat):
        """Even out what fitting leaves: the third derivative of the field jumps where a far face starts to be
        felt, and a spline through its points misses the curvature there by about one span's worth, differently
        on either side of a seam. As heights along `up` over the plane square to it, matching slope and curvature
        across a seam is linear in the poles. So the two rows of poles next to each side move, along `up`, by the
        least that makes both agree with the neighbour."""
        from scipy.sparse import coo_matrix, csr_matrix, vstack
        from scipy.sparse.linalg import spsolve
        n = made[0].s.poles.shape[0]
        if any(p.s.poles.shape[:2] != (n, n) for p in made):
            raise _Coarse(0.0)
        q = np.r_[0.0, _mids(made[0].s.uknots), 1.0]
        t = made[0].s.uknots
        E = np.eye(n)
        basis = [_spline(t, E).derivative(k)(x) if k else _spline(t, E)(x) for k in range(3) for x in (q, np.zeros(1), np.ones(1))]
        along, lo, hi = basis[0::3], basis[1::3], basis[2::3]

        def jets(X):
            """Slope and curvature across a curve, as weights on the derivatives (u, v, uu, uv, vv) of height, given
            those of the point: X (5, n, 3)."""
            x = np.einsum("knj,ij->kni", X, flat)
            J = np.stack([x[0], x[1]], 2)                        # d(x, y) / d(u, v)
            return x, np.linalg.inv(J)

        def across(X, nu):
            """(n, 5) weights for the slope along nu, and for the curvature along nu."""
            x, inv = jets(X)
            a = np.einsum("nij,nj->ni", inv, nu)                 # nu in (u, v)
            bend = np.stack([a[:, 0]**2, 2 * a[:, 0] * a[:, 1], a[:, 1]**2], 1)
            slope = np.c_[a, np.zeros((len(a), 3))]
            drift = np.einsum("nk,kni->ni", bend, x[2:])         # what the map's own bending adds
            b = np.einsum("nij,nj->ni", inv, drift)
            return slope, np.c_[-b, bend]

        def derivatives(p, side):
            """Basis rows (5, len(q), n * n) of a corner patch along w = 0, u = 0, u = 1 or w = 1."""
            k, end = {"w0": (1, lo), "u0": (0, lo), "u1": (0, hi), "w1": (1, hi)}[side]
            out = []
            for a, b in ((1, 0), (0, 1), (2, 0), (1, 1), (0, 2)):
                U, W = (along[a], np.repeat(end[b], len(q), 0)) if k else (np.repeat(end[a], len(q), 0), along[b])
                out.append((U[:, :, None] * W[:, None, :]).reshape(len(q), -1))
            return np.stack(out)
        # an edge's own end section is a spline these knots hold exactly: take it as it is
        nodes = _nodes(t, DEGREE)
        for i, (_, e, m) in enumerate(sides):
            if e is None:
                continue
            p = next(p for p in self.patches if p.edge == e)
            for k, x in ((i, nodes / 2), ((i + 1) % len(made), 1 - nodes / 2)):
                x = x if self.chosen[e][1] == m else 1 - x
                c = _interpolate(t, DEGREE, p.s([0.0 if self.S.ends[e][0] == v else 1.0], x)[0])
                made[k].s.poles[(slice(None), 0) if k == i else (0, slice(None))] = c
        rows, rhs = [], []
        scale = self.r
        N = n * n

        def add(items, target, weight):
            """items: [(patch, (len(q), N) rows)]"""
            M = coo_matrix((len(q), N * len(made)))
            blocks = [None] * len(made)
            for i, r in items:
                r = csr_matrix(r * weight)
                blocks[i] = r if blocks[i] is None else blocks[i] + r
            from scipy.sparse import hstack
            M = hstack([b if b is not None else csr_matrix((len(q), N)) for b in blocks]).tocsr()
            rows.append(M)
            rhs.append(target * weight)
        for i in range(len(made)):
            here = made[i]
            # the spoke from the middle of side i: this patch's u = 1, the next one's w = 1
            j = (i + 1) % len(made)
            A, B = derivatives(here, "u1"), derivatives(made[j], "w1")
            XA, XB = (np.einsum("knm,mj->knj", D, p.s.poles.reshape(-1, 3)) for D, p in ((A, here), (B, made[j])))
            T = XA[1] @ flat.T
            nu = np.c_[-T[:, 1], T[:, 0]] / np.linalg.norm(T, axis=1, keepdims=True)
            for wa, wb, weight in zip(across(XA, nu), across(XB, nu), (1.0, scale)):
                a, b = np.einsum("nk,knm->nm", wa, A), np.einsum("nk,knm->nm", wb, B)
                h = b @ (made[j].s.poles.reshape(-1, 3) @ up) - a @ (here.s.poles.reshape(-1, 3) @ up)
                add([(i, a), (j, -b)], h, weight)
            # the outer sides: along side i this patch's w = 0 (its first half) and the next one's u = 0 (its second)
            _, e, m = sides[i]
            for k, name, s in ((i, "w0", q / 2), (j, "u0", 1 - q / 2)):
                D, poles = derivatives(made[k], name), made[k].s.poles.reshape(-1, 3)
                X = np.einsum("knm,mj->knj", D, poles)
                T = X[0 if name == "w0" else 1] @ flat.T
                nu = np.c_[-T[:, 1], T[:, 0]] / np.linalg.norm(T, axis=1, keepdims=True)
                if e is not None:
                    p = next(p for p in self.patches if p.edge == e)
                    iso = 0.0 if self.S.ends[e][0] == v else 1.0
                    w = s if self.chosen[e][1] == m else 1 - s
                    Y = np.stack([p.s.derivative([iso], w, a, b)[0] for a, b in ((1, 0), (0, 1), (2, 0), (1, 1), (0, 2))])
                else:
                    P = np.einsum("nm,mj->nj", (along[0][:, :, None] * np.repeat(lo[0], len(q), 0)[:, None, :]).reshape(len(q), -1)
                                  if name == "w0" else (np.repeat(lo[0], len(q), 0)[:, :, None] * along[0][:, None, :]).reshape(len(q), -1), poles)
                    sup = self.S.support(m)
                    if sup.plane:
                        Y = np.zeros((5, len(q), 3))
                        Y[0], Y[1] = sup.x, sup.y
                    else:
                        j2 = sup._jet(*sup.foot(P, np.tile(self._uv(v, m), (len(P), 1)))[2].T)
                        Y = np.stack([j2[:, 1], j2[:, 2], j2[:, 3], j2[:, 5], j2[:, 4]])
                for wa, wb, weight in zip(across(X, nu), across(Y, nu), (1.0, scale)):
                    a = np.einsum("nk,knm->nm", wa, D)
                    add([(k, a)], np.einsum("nk,kn->n", wb, Y @ up) - a @ (poles @ up), weight)
        M, y = vstack(rows).tocsc(), np.concatenate(rhs)
        g = np.arange(n)
        ring = np.minimum(np.minimum(g[:, None], n - 1 - g[:, None]), np.minimum(g[None], n - 1 - g[None]))
        number = np.full((len(made), n, n), -1)
        inner = (ring == 1) | (ring == 2)
        number[:, inner] = np.arange(len(made) * inner.sum()).reshape(len(made), -1)
        count = number.max() + 1
        for i in range(len(made)):                               # a seam's own poles move with both its patches
            number[i, -1, 1:-1] = number[(i + 1) % len(made), 1:-1, -1] = np.arange(count, count + n - 2)
            count += n - 2
        at = np.flatnonzero(number.ravel() >= 0)
        spread = csr_matrix((np.ones(len(at)), (at, number.ravel()[at])), shape=(number.size, count))
        M = (M @ spread).tocsc()
        H = (M.T @ M).tocsc()
        from scipy.sparse import identity
        x = spsolve(H + 1e-12 * H.diagonal().mean() * identity(count, format="csc"), M.T @ y)
        left = np.abs(y - M @ x).reshape(-1, len(q)).max(1)
        move = spread @ x
        from . import surfacing
        for p, d in zip(made, move.reshape(len(made), n, n)):
            p.s = surfacing.Surface(p.s.poles + d[..., None] * up, DEGREE, DEGREE, uknots=t, vknots=t)
            p.geom = p.s.geom
        return float(left.max())

    def corner(self, v):
        k = self.kind(v)
        if k["kind"] == "web":
            self.web(v, k)
        if k["kind"] not in ("corner", "saddle"):
            return
        _S, r = self.S, self.r
        of = {x["of"]: [] for x in self.sections[v]}
        for x in self.sections[v]:
            of[x["of"]].append(x)

        def half(m, n):
            """The section half beside face m, of the edge between m and n."""
            e = next(e for e in k["here"] if {m, n} == set(self.chosen[e][1:3]))
            first = self.chosen[e][1] == m
            return next(x for x in of[e] if (x["half"] == 0) == first), first

        if k["kind"] == "corner":
            sign = self.chosen[k["here"][0]][0]
            f = k["faces"]
            spokes, mid = {}, None
            for m in range(3):
                a, b, c = f[m], f[(m + 1) % 3], f[(m + 2) % 3]

                def at(U, W, order=(a, b, c)):
                    d = sign * r * (1 - self.shape.corner(U / 2, W / 2))
                    return self._near(v, order, list(d.T))[0]
                p = _Patch(at, self.nv, self.tol, uspans=self.nv, strict=self.nv < FINEST, gap=self.gap)
                p.name, p.edge = f"corner {v}", None
                self.patches.append(p)
                P = p.s([0.0, 1.0], [0.0, 1.0])
                mid = mid or self.vertex(v, P[1, 1])
                # u runs towards b (w = 0 there), w towards c
                sides = []
                for (g, q) in ((b, lambda x: (x, 0.0)), (c, lambda x: (0.0, x))):
                    rec, first = half(a, g)
                    lo, hi = rec["a"], rec["b"]
                    ends = (q(0.0), q(1.0)) if first else (q(1.0), q(0.0))
                    self.lay(rec, p.geom, _line2d(*ends, lo, hi))
                    sides.append((rec, first))
                for g, q, curve, corner in ((b, lambda x: (1.0, x), p.geom.UIso(1.0), P[1, 0]),
                                            (c, lambda x: (x, 1.0), p.geom.VIso(1.0), P[0, 1])):
                    key = frozenset((a, g))
                    if key not in spokes:
                        spokes[key] = self.edge(curve, 0, 1, self.vertex(v, corner), mid)
                    self.lay(spokes[key], p.geom, _line2d(q(0.0), q(1.0), 0, 1))
                    sides.append((spokes[key], True))
                # counter-clockwise: w = 0 up, u = 1 up, w = 1 down, u = 0 down
                p.loop = [sides[0], sides[2], _flip(sides[3]), _flip(sides[1])]
            return
        odd = k["odd"]
        rim = [e for e in k["here"] if e != odd]
        sign = self.chosen[rim[0]][0]
        a, b = self.chosen[odd][1:3]
        top = next(f for f in k["faces"] if f not in (a, b))

        def at(U, W):
            return self._near(v, (a, b, top), list((sign * r * self.shape.saddle(U, W)).T))[0]
        p = _Patch(at, 2 * self.nv, self.tol, uspans=2 * self.nv, strict=self.nv < FINEST, gap=self.gap)
        p.name, p.edge = f"corner {v}", None
        self.patches.append(p)
        low = of[odd][0]
        self.lay(low, p.geom, _line2d((0, 0), (1, 0), 0, 1))
        sides = []
        for wall, u in ((a, 0.0), (b, 1.0)):
            e = next(e for e in rim if wall in self.chosen[e][1:3])
            up = self.chosen[e][1] == wall
            self.lay(of[e][0], p.geom, _line2d((u, 0 if up else 1), (u, 1 if up else 0), 0, 1))
            sides.append((of[e][0], up))
        P = p.s([0.0, 1.0], [1.0])[:, 0]
        high = self.edge(p.geom.VIso(1.0), 0, 1, self.vertex(v, P[0]), self.vertex(v, P[1]))
        self.lay(high, p.geom, _line2d((0, 1), (1, 1), 0, 1))
        self.link(v, top, high, p.geom.VIso(1.0), lambda s: at(s, np.ones(len(s))), self._uv(v, top))
        p.loop = [(low, True), sides[1], (high, False), _flip(sides[0])]

    # putting the solid back together

    def trim(self, e):
        """An unblended edge, cut back where a blend passes its ends."""
        from OCP.BRep import BRep_Tool
        from OCP.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED
        from OCP.TopoDS import TopoDS
        if e in self.trims:
            return self.trims[e]
        S = self.S
        E = S.edges[e]
        lo, hi = S.range(e)
        out, ends = [], []
        for v, t0, other in zip(S.ends[e], (lo, hi), (hi, lo)):
            old = TopoDS.Vertex(S.vm.FindKey(v))
            if v not in self.vertices:
                out.append(t0)
                ends.append(old)
                continue
            best = None
            for P, V in self.vertices[v]:
                t = t0
                for _ in range(40):
                    C, T, _A = S.curve(e, [t])
                    step = ((P - C[0]) @ T[0]) / (T[0] @ T[0])
                    t += step
                    if abs(step) < 1e-14 * (1 + abs(hi - lo)):
                        break
                gap = np.linalg.norm(S.curve(e, [t])[0][0] - P)
                if best is None or gap < best[0]:
                    best = gap, t, V
            if best[0] > 1e-5 * self.size:
                raise _Fail(f"the blend does not end on edge {e} (off by {best[0]:.2g} mm)")
            self.b.UpdateVertex(best[2], max(BRep_Tool.Tolerance_s(best[2]), best[0] * 1.01))
            out.append(best[1])
            ends.append(best[2])
        if not out[0] < out[1]:
            raise _Fail(f"radius {self.r} uses up edge {e}")
        N = TopoDS.Edge(E.EmptyCopied())
        self.b.Add(N, ends[0].Oriented(TopAbs_FORWARD))
        self.b.Add(N, ends[1].Oriented(TopAbs_REVERSED))
        self.b.Range(N, float(out[0]), float(out[1]), False)
        self.trims[e] = dict(E=N, Va=ends[0], Vb=ends[1])
        return self.trims[e]

    def _face(self, geom, loc, loops, orientation):
        from OCP.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED
        from OCP.TopoDS import TopoDS_Face, TopoDS_Wire
        F = TopoDS_Face()
        self.b.MakeFace(F, geom, loc, 1e-7)
        for loop in loops:
            W = TopoDS_Wire()
            self.b.MakeWire(W)
            for rec, fwd in loop:
                self.b.Add(W, rec["E"].Oriented(TopAbs_FORWARD if fwd else TopAbs_REVERSED))
            W.Closed(True)
            self.b.Add(F, W)
        return F.Oriented(orientation)

    def old_face(self, f):
        """Face f with its blended edges swapped for springs and the rest cut back; None if untouched."""
        from OCP.BRep import BRep_Tool
        from OCP.TopLoc import TopLoc_Location
        S = self.S
        loops, touched = [], False
        for loop in S.wires[f]:
            new = []
            for e, fwd in loop:
                if e in self.chosen:
                    rec = self.springs[e, f]
                    touched = True
                elif any(v in self.vertices for v in S.ends[e]):
                    rec = self.trim(e)
                    touched = True
                else:
                    rec = dict(E=S.edges[e], Va=None, Vb=None)
                new.append((rec, fwd, S.ends[e][1 if fwd else 0]))
            out = []
            for n, (rec, fwd, v) in enumerate(new):
                out.append((rec, fwd))
                nxt, nf, _ = new[(n + 1) % len(new)]
                end, start = (rec["Vb"] if fwd else rec["Va"]), (nxt["Va"] if nf else nxt["Vb"])
                if end is not None and start is not None and not end.IsSame(start):
                    links = list(self.links.get((v, f), []))
                    while not end.IsSame(start):
                        link = next((x for x in links if end.IsSame(x["Va"]) or end.IsSame(x["Vb"])), None)
                        if link is None:
                            raise _Fail(f"face {f} does not close near {np.round(S.point(v), 3).tolist()}")
                        links.remove(link)
                        out.append((link, link["Va"].IsSame(end)))
                        end = link["Vb"] if out[-1][1] else link["Va"]
            loops.append(out)
        if not touched:
            return None
        loc = TopLoc_Location()
        return self._face(BRep_Tool.Surface_s(S.faces[f], loc), loc, loops, S.faces[f].Orientation())

    def new_face(self, p):
        from OCP.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED
        from OCP.TopLoc import TopLoc_Location
        if p.edge is not None:
            sign, fi, fj, *_ = self.chosen[p.edge]
            up = [(r, f) for r, f in p.sides[1.0]]
            down = [_flip(x) for x in reversed(p.sides[0.0])]
            p.loop = [(self.springs[p.edge, fi], True), *up, (self.springs[p.edge, fj], False), *down]
            f = fi
            probe = np.array([[0.5, 0.0]])
        else:
            f, probe = p.face, np.array([p.probe])
        # outward where the blend lies on an original face, the same way as that face
        u, v = probe[0]
        n = np.cross(p.s.derivative([u], [v], 1, 0), p.s.derivative([u], [v], 0, 1))[0, 0]
        X = p.s([u], [v])[0]
        sup = self.S.support(f)
        inward = sup.foot(X, None if sup.plane else np.array([self._start(p, f)]))[1][0]
        return self._face(p.geom, TopLoc_Location(), [p.loop], TopAbs_REVERSED if n @ inward > 0 else TopAbs_FORWARD)

    def _start(self, p, f):
        if p.edge is not None:
            lo, hi = self.S.range(p.edge)
            return self.S.on(p.edge, f, [0.5 * (lo + hi)])[0]
        return self._uv(p.vertex, f)

    def build(self):
        from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL
        from OCP.TopoDS import TopoDS_Shell, TopoDS_Solid
        S = self.S
        for v in {v for e in self.chosen for v in S.ends[e]}:
            self.kind(v)
        for e in self.chosen:
            self.run(e)
        for v in list(self.sections):
            n = len(self.patches)
            self.corner(v)
            for m, p in enumerate(self.patches[n:]):
                k = self.kind(v)
                p.vertex = v
                if k["kind"] == "web":
                    continue
                if k["kind"] == "corner":
                    p.face, p.probe = k["faces"][m], (0.0, 0.0)
                else:
                    p.face, p.probe = self.chosen[k["odd"]][1], (0.0, 0.0)
        old = {f: self.old_face(f) for f in S.faces}
        out = TopoDS_Solid()
        self.b.MakeSolid(out)
        for shell in _each(S.shape, TopAbs_SHELL):
            N = TopoDS_Shell()
            self.b.MakeShell(N)
            mine = {S.fm.FindIndex(f) for f in _each(shell, TopAbs_FACE)}
            for f in mine:
                self.b.Add(N, old[f] or S.faces[f])
            for p in self.patches:
                if (self.chosen[p.edge][1] if p.edge is not None else p.face) in mine:
                    self.b.Add(N, self.new_face(p))
            N.Closed(True)
            self.b.Add(out, N)
        return out


def _flip(x):
    return x[0], not x[1]


def _choose(solid, edges):
    """Edge numbers wanted, and which sharp ones there are."""
    from .softedge import edge_list
    turn = {e: solid.turn(e) for e in solid.edges if e in {x for v in solid.at.values() for x in v}}
    sharp = {e: (*t[1:], t[0]) for e, t in turn.items() if t is not None and t[0] > SHARP_DEGREES}
    if isinstance(edges, str):
        if edges not in ("all", "convex", "concave"):
            raise ValueError('edges: "all", "convex", "concave", a callable, or a list of edges or their indices')
        want = {"all": (1, -1), "convex": (1,), "concave": (-1,)}[edges]
        return {e: x for e, x in sharp.items() if x[0] in want}
    if callable(edges):
        return {e: x for e, x in sharp.items() if edges(solid.edges[e])}
    listed = edge_list(solid.shape)
    out = {}
    for x in edges:
        e = solid.em.FindIndex(listed[x] if isinstance(x, (int, np.integer)) else x)
        if e not in sharp:
            raise _Fail(f"edge {x if isinstance(x, (int, np.integer)) else e} is not a sharp edge of this body")
        out[e] = sharp[e]
    return out


def _merged(solid):
    """The solid with faces that carry on in one surface made one, or None if there are none."""
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    u = ShapeUpgrade_UnifySameDomain(solid, True, True, False)
    u.Build()
    out = B.solids(u.Shape())
    fewer = len(out) == 1 and len(list(_each(out[0], _FACE()))) < len(list(_each(solid, _FACE())))
    return out[0] if fewer and B.is_valid(out[0]) else None


def _FACE():
    from OCP.TopAbs import TopAbs_FACE
    return TopAbs_FACE


def round_edges(body, edges="all", radius=1.0, *, tol=None, level=False):
    """Blend sharp edges of a solid with curvature continuity, corners included.

    `edges`: "all", "convex", "concave", a callable on a TopoDS_Edge, or a list of
    edges or `softedge.edge_list` indices. `radius`: setback in mm (module
    docstring). `tol`: the most a blend face may miss its exact shape, mm
    (default `_tolerance`). `level`: let the setback grow round a curved wall so its trim
    line runs level (module docstring). Returns (shape, report); on failure the body is
    unchanged and report["failed"] says why and where."""
    t0 = time.perf_counter()
    body = B._shape(body)
    rep = {"ok": False, "operation": "G2 round", "radius": float(radius)}
    if not np.isfinite(radius) or radius <= 0:
        return body, dict(rep, failed="radius must be positive")
    parts = B.solids(body)
    if len(parts) != 1:
        return body, dict(rep, failed=f"expected one solid, got {len(parts)}")
    size = B.size(body)
    tol = _tolerance(size, float(radius)) if tol is None else float(tol)
    try:
        solid = _Solid(parts[0])
        chosen = _choose(solid, edges)
        if not chosen:
            return body, dict(rep, failed="no sharp edge chosen")
        solid.smooth_spines(chosen, size)
        shape = _shape(round(180 - min(x[3] for x in chosen.values()), 1))
        rep["tightest"] = float(radius * shape.read(180 - max(x[4] for x in chosen.values()))[0])
        for spans in (2, 4, 8, FINEST):
            made = _Round(solid, chosen, float(radius), tol, spans, size, shape)
            try:
                if level:
                    made.level()
                out = made.build()
                break
            except _Coarse:
                continue
        miss = float(max(p.miss for p in made.patches))
        if miss > max(tol, CLOSURE * size):                     # past the gap limit; between the two, curvature alone suffers
            worst = max(made.patches, key=lambda p: p.miss)
            raise _Fail(f"the blend at {worst.name} cannot be fitted within {max(tol, CLOSURE * size):.2g} mm (misses by {miss:.2g})")
    except _Fail as e:
        # a boolean leaves flush faces split, and the split makes a corner of its own
        whole = _merged(parts[0]) if isinstance(edges, str) or callable(edges) else None
        if whole is not None:
            out, again = round_edges(whole, edges, radius, tol=tol, level=level)
            return (out, again) if again["ok"] else (body, again)
        return body, dict(rep, failed=str(e))
    rep.update(edges=len(chosen), corners=sum(k["kind"] in ("corner", "saddle", "web") for k in made.made.values()),
               faces=len(made.patches), miss=miss, tol=float(tol), within=bool(miss <= tol), seconds=round(time.perf_counter() - t0, 3))
    if not B.is_valid(out):
        return body, dict(rep, failed="the blended solid is invalid (a radius too large for a face, or faces that touch?)")
    before, after = B.volume(body), B.volume(out)
    # Every point moved lies within the setback of an edge, in the wedge of two faces.
    length = sum(np.linalg.norm(np.diff(solid.curve(e, np.linspace(*solid.range(e), 33))[0], axis=0), axis=1).sum() for e in chosen)
    if after <= 0 or abs(after - before) > 2 * length * radius**2:
        return body, dict(rep, failed=f"volume went from {before:.6g} to {after:.6g} mm3, more than the edges can explain")
    return out, dict(rep, ok=True, volume=[before, after])
