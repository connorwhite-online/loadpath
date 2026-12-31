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
  distance; offsets of a C2 path are C2, so one four-sided face does it.

An edge may also end on a face that is not blended (the section is cut there),
meet one other blended edge across a sharp one (a mitre), run on smoothly into
the next edge, or close on itself. The original faces keep their own surfaces and
are only retrimmed. Faces are splines through points solved to round-off, refined
until they miss by less than `tol`.

Not done, and reported instead of guessed: corners of more than three faces,
different radii meeting at a corner (blend separate edges in separate calls),
a mitre between edges turning opposite ways, and a radius that uses up an edge
or a face. `body` comes back unchanged with report["failed"] in those cases.

Checked on boxes, slanted corners, pockets and steps, a boss on a plate and
drilled spheres: against `classa` with no original, against the closed-form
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

class _Round:
    def __init__(self, solid, chosen, r, tol, vspans, size, shape):
        self.shape = shape
        self.S, self.r, self.tol, self.nv, self.size = solid, r, tol, vspans, size
        self.gap = 0.2 * CLOSURE * size                         # a miss that is still no visible gap
        self.chosen = chosen                                    # edge -> (sign, face i, face j)
        self.patches, self.made, self.lean = [], {}, {}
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
        elif len(faces) != 3 or len(S.at[v]) != 3:
            raise _Fail(f"a corner of {len(faces)} faces and {len(S.at[v])} edges {where}; only three of each are blended")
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
        return out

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
        h = 1e-6 * (hi - lo)
        for _ in range(40):
            f, g = (((X - C) * N).sum(1) for C, N in (self.slice(e, t), self.slice(e, t + h)))
            step = f * h / (g - f)
            t = t - step
            if np.abs(step).max() < 1e-13 * (1 + abs(hi - lo)):
                break
        return t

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
            C, T = self.slice(e, t)
            d = sign * self.r * (1 - self.shape.section(s))
            at = _At([S.support(fi), S.support(fj)], [S.on(e, fi, t), S.on(e, fj, t)], [d[:, 0], d[:, 1]],
                     lambda X, *_: (((X - C) * T).sum(1), T))
            return _solve(C, at, self.size), at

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
            halves = ((0.0, 0.5), (0.5, 1.0)) if k["kind"] == "corner" else ((0.0, 1.0),)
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
        self.links[v, f] = rec

    def corner(self, v):
        k = self.kind(v)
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
                    link = self.links.get((v, f))
                    if link is None:
                        raise _Fail(f"face {f} does not close near {np.round(S.point(v), 3).tolist()}")
                    out.append((link, link["Va"].IsSame(end)))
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


def round_edges(body, edges="all", radius=1.0, *, tol=None):
    """Blend sharp edges of a solid with curvature continuity, corners included.

    `edges`: "all", "convex", "concave", a callable on a TopoDS_Edge, or a list of
    edges or `softedge.edge_list` indices. `radius`: setback in mm (module
    docstring). `tol`: the most a blend face may miss its exact shape, mm
    (default `_tolerance`). Returns (shape, report); on failure the body is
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
                out = made.build()
                break
            except _Coarse:
                continue
        miss = max(p.miss for p in made.patches)
        if miss > max(tol, CLOSURE * size):                     # past the gap limit; between the two, curvature alone suffers
            worst = max(made.patches, key=lambda p: p.miss)
            raise _Fail(f"the blend at {worst.name} cannot be fitted within {max(tol, CLOSURE * size):.2g} mm (misses by {miss:.2g})")
    except _Fail as e:
        return body, dict(rep, failed=str(e))
    rep.update(edges=len(chosen), corners=sum(k["kind"] in ("corner", "saddle") for k in made.made.values()),
               faces=len(made.patches), miss=miss, tol=float(tol), within=bool(miss <= tol), seconds=round(time.perf_counter() - t0, 3))
    if not B.is_valid(out):
        return body, dict(rep, failed="the blended solid is invalid (a radius too large for a face, or faces that touch?)")
    before, after = B.volume(body), B.volume(out)
    # Every point moved lies within the setback of an edge, in the wedge of two faces.
    length = sum(np.linalg.norm(np.diff(solid.curve(e, np.linspace(*solid.range(e), 33))[0], axis=0), axis=1).sum() for e in chosen)
    if after <= 0 or abs(after - before) > 2 * length * radius**2:
        return body, dict(rep, failed=f"volume went from {before:.6g} to {after:.6g} mm3, more than the edges can explain")
    return out, dict(rep, ok=True, volume=[before, after])
