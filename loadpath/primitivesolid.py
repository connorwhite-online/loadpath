"""A solid straight from the flats and cylinders of a noisy mesh: one face per surface, true lines and arcs where they
meet, one spline face over each blend that is neither.

`primitiveread` cuts the mesh along the edges, so which face meets which, and in what order round each border, is the
mesh's own record. Every border between two regions becomes one edge that both faces share, so the shell closes by
construction and is never sewn (sewing broke 28 of the under arm's flats). A region the read surfaces do not hold is
flattened as rigidly as it goes and gets one cubic spline face, held to its borders' curves and, where it joins a
surface smoothly, to that surface's normal; its stiffness is the most that still fits the mesh to the noise.

A face whose border crosses itself (corners closer together than the mesh can show) lets go of the mesh round its
shortest edges, which the blend beside it takes over. A result stands only if it is one valid closed solid per body,
with the mesh's own openings, and as near the mesh as its noise and facets allow; anything else is declined and the
usual route runs.

Assumes the blends are few: a shape that is mostly freeform is a cage's job (`SHARE`). Checked against the SO-ARM101
arms and a boxy pod, on jittered copies (docs/TRUTH-EVALS.md).
"""
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numba as nb
import numpy as np

from . import primitiveread as R
from .productfit import _measure, declines
from .selfx import crossing_deeper

SHARE = 0.5               # of the area read as flats and cylinders: under half, the part is a blend with flats on it
ON = 0.004                # mm: an exact border's curve lies this near its surfaces (STEP's own reading tolerance is 0.01)
GAP = 0.02                # mm: a blend's border may miss its curve by this, the edge's stated tolerance
ROUNDS = 25
LAID = 0.01               # of the weight of a mesh point: moves the surface by a hundredth of what the evening took off it
SPECK = 4                 # facets: two each way from its middle, too few to show any surface


def _pnt(p):
    from OCP.gp import gp_Pnt

    return gp_Pnt(float(p[0]), float(p[1]), float(p[2]))


def _dir(d):
    from OCP.gp import gp_Dir

    return gp_Dir(float(d[0]), float(d[1]), float(d[2]))


def _arclen(X):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]


def _array(cls, values, make=None):
    a = cls(1, len(values))
    for i, v in enumerate(values):
        a.SetValue(i + 1, make(v) if make else v)
    return a


def _through(t, X):
    """The C2 cubic through points X at parameters t: (poles, knots, multiplicities, degree). OpenCascade's own fitter
    leaves the points by up to 7 mm between them."""
    from scipy.interpolate import make_interp_spline

    b = make_interp_spline(t, X, k=min(3, len(X) - 1))
    return (b.c, *np.unique(b.t, return_counts=True), b.k)


def _spline(X):
    from OCP.Geom import Geom_BSplineCurve
    from OCP.OCP.collections import Array1_double, Array1_gp_Pnt, Array1_int

    X = X[np.r_[True, np.linalg.norm(np.diff(X, axis=0), axis=1) > 1e-7]]
    if len(X) < 2:
        raise ValueError("a border with no length")
    c, u, m, k = _through(_arclen(X), X)
    return Geom_BSplineCurve(_array(Array1_gp_Pnt, c, _pnt), _array(Array1_double, u, float), _array(Array1_int, m, int), k)


def _pcurve(uv, t):
    from OCP.Geom2d import Geom2d_BSplineCurve
    from OCP.gp import gp_Pnt2d
    from OCP.OCP.collections import Array1_double, Array1_gp_Pnt2d, Array1_int

    c, u, m, k = _through(t, uv)
    return Geom2d_BSplineCurve(_array(Array1_gp_Pnt2d, c, lambda q: gp_Pnt2d(float(q[0]), float(q[1]))),
                               _array(Array1_double, u, float), _array(Array1_int, m, int), k)


def _area(face):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, g)
    return abs(g.Mass())


def _valid(shape):
    from OCP.BRepCheck import BRepCheck_Analyzer

    return BRepCheck_Analyzer(shape).IsValid()


def _drawn(face, area, blend=False):
    """Whether the face can be drawn: triangulated as finely as the final check does, it covers its area right up to
    its edges and, a blend, does not run through itself. Validity alone passes faces the mesher then leaves empty."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    BRepMesh_IncrementalMesh(face, 0.01, False, 0.1, False)
    t = BRep_Tool.Triangulation_s(face, TopLoc_Location())
    if t is None:
        return False
    X = np.array([[p.X(), p.Y(), p.Z()] for p in (t.Node(i + 1) for i in range(t.NbNodes()))])
    F = np.array([t.Triangle(i + 1).Get() for i in range(t.NbTriangles())]).reshape(-1, 3)
    if not len(F):
        return False
    sides = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    have, ex = set(map(tuple, sides.tolist())), TopExp_Explorer(face, TopAbs_EDGE)
    while ex.More():
        q = BRep_Tool.PolygonOnTriangulation_s(TopoDS.Edge(ex.Current()), t, TopLoc_Location())
        ex.Next()
        ids = [] if q is None else [q.Node(i + 1) for i in range(q.NbNodes())]
        if not ids or any((min(e), max(e)) not in have for e in zip(ids[:-1], ids[1:]) if e[0] != e[1]):
            return False
    T = X[F - 1]
    if abs(np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum() / 2 - area) >= 0.05 * area:
        return False
    return not (blend and len(crossing_deeper(X, F - 1, GAP)))


def _astray(e, face, s, t, q):
    """How far along the surface a reader handed only the surface and the edge's curve puts the border from where it was drawn (uv q at t):
    some readers rebuild the 2-D curves, and a surface folding just outside its border sends them astray."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.ShapeFix import ShapeFix_Edge
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS_Edge, TopoDS_Face

    bb, bare, alone = BRep_Builder(), TopoDS_Edge(), TopoDS_Face()
    bb.MakeEdge(bare, BRep_Tool.Curve_s(e, 0.0, 1.0), GAP)
    bb.Range(bare, float(t[0]), float(t[-1]))
    bb.MakeFace(alone, s, TopLoc_Location(), GAP)
    ShapeFix_Edge().FixAddPCurve(bare, alone, False, GAP)
    c = BRep_Tool.CurveOnSurface_s(bare, alone, 0.0, 1.0)
    if c is None:
        return np.inf
    p = np.array([[v.X(), v.Y()] for v in (c.Value(float(x)) for x in t)])
    return np.linalg.norm(p - q, axis=1).max()


def _shoelace(Q):
    return 0.5 * float(np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1]))


def _forward(X):
    """Steps that run back on themselves dropped."""
    while len(X) > 2:
        d = np.diff(X, axis=0)
        n = np.linalg.norm(d, axis=1)
        b = np.flatnonzero(((d[1:] * d[:-1]).sum(1) <= 0) | (n[1:] * n[:-1] == 0))
        if not len(b):
            break
        keep = np.ones(len(X), bool)
        last = -2
        for i in b:
            if i > last + 1:
                keep[i + 1] = False
                last = i
        X = X[keep]
    return X


@nb.njit(cache=True)
def _onward(on, opp, comp):
    """The border half-edge each border half-edge leads to, turning round its end inside its own region."""
    out = np.empty(len(on), np.int64)
    for q in range(len(on)):
        k = on[q]
        while True:
            k = k - 2 if k % 3 == 2 else k + 1
            if comp[opp[k] // 3] != comp[k // 3]:
                break
            k = opp[k]
        out[q] = k
    return out


class _Edge:
    def __init__(self, shape):
        from OCP.BRep import BRep_Tool
        from OCP.BRepAdaptor import BRepAdaptor_Curve

        self.shape, self.curve = shape, BRep_Tool.Curve_s(shape, 0.0, 1.0)
        a = BRepAdaptor_Curve(shape)
        self.range = a.FirstParameter(), a.LastParameter()

    def at(self, t):
        return np.array([[p.X(), p.Y(), p.Z()] for p in (self.curve.Value(float(x)) for x in t)])


class Kept:
    """Points, edges and blends already made, by what they were made from: a repair round makes only what changed."""

    def __init__(self):
        self.vertex, self.edge, self.blend, self.opp = {}, {}, {}, None

    def opposite(self, F, n):
        """Each half-edge's twin in the face across it."""
        if self.opp is None:
            a, b = F.ravel(), F[:, [1, 2, 0]].ravel()
            key, back = a * n + b, b * n + a
            o = np.argsort(key)
            self.opp = o[np.searchsorted(key, back, sorter=o)]
            if not np.array_equal(key[self.opp], back):
                raise ValueError("an open mesh")
        return self.opp


class Shell:
    """The regions, their borders and the edges and faces they become."""

    def __init__(self, W, F, L, P, T, sigma, h, kept, strict=True):
        self.W, self.F, self.L, self.P, self.T, self.sigma, self.h, self.kept, self.strict = W.copy(), F, L, P, T, sigma, h, kept, strict
        self.C, w, o = W[F].mean(1), np.cross(W[F[:, 1]] - W[F[:, 0]], W[F[:, 2]] - W[F[:, 0]]), kept.opposite(F, len(W))
        self.fa = np.linalg.norm(w, axis=1) / 2
        self.N = w / np.maximum(2 * self.fa, 1e-30)[:, None]
        adj = np.stack([np.arange(len(o)) // 3, o // 3], 1)[np.arange(len(o)) < o]
        self.n, self.comp = R._parts(adj, L[adj[:, 0]] == L[adj[:, 1]], len(F))
        self.label = np.zeros(self.n, int)
        self.label[self.comp] = L
        self.area = np.bincount(self.comp, self.fa)
        self._borders()
        self._merge()

    # ---- borders ----
    def _borders(self):
        """Each region's loops of half-edges, then the chains between the corners where a third region starts."""
        F, comp, opp = self.F, self.comp, self.kept.opposite(self.F, len(self.W))
        on = np.flatnonzero(np.repeat(comp, 3) != comp[opp // 3])                # half-edge 3f+i runs from corner i of face f to the next
        a, b = F.ravel()[on].tolist(), F[:, [1, 2, 0]].ravel()[on].tolist()
        name = dict(zip(on.tolist(), zip(a, b)))
        self.other = dict(zip(name.values(), (opp[on] // 3).tolist()))            # the face across each border half-edge
        self.own = dict(zip(name.values(), (on // 3).tolist()))
        nxt = {name[i]: name[j] for i, j in zip(on.tolist(), _onward(on, opp, comp).tolist())}
        deg = Counter(x for x, _ in self.own)
        self.chain, self.loops, seen, walked = {}, defaultdict(list), set(), []
        for s in self.own:
            if s in seen:
                continue
            loop, e = [], s
            while e not in seen:
                seen.add(e)
                loop.append(e)
                e = nxt[e]
            m, across = len(loop), [int(comp[self.other[e]]) for e in loop]
            walked.append((int(comp[self.own[s]]), loop, across, {i for i in range(m) if across[i] != across[i - 1] or deg[loop[i][0]] > 2}))
        ends = self._seams(walked)
        for c, loop, across, cuts in walked:
            m = len(loop)
            cuts = sorted(cuts | {i for i in range(m) if loop[i][0] in ends}) or [min(range(m), key=lambda i: loop[i][0])]
            parts = []
            for q, i in enumerate(cuts):
                k = (cuts[(q + 1) % len(cuts)] - i) % m or m
                vs = [loop[i][0]] + [loop[(i + x) % m][1] for x in range(k)]
                d, back = across[i], c > across[i]
                vs = vs[::-1] if back else vs
                key = (min(c, d), max(c, d), vs[0], vs[1])
                self.chain[key] = vs
                parts.append((key, back))
            self.loops[c].append(parts)

    def _seams(self, walked):
        """A cylinder that goes all the way round is closed by a seam from one rim to the other, which takes a corner
        on each at the same angle: {region: the two}, clear of its other openings. A rim's point is moved along it to
        get there; a corner that is there already stays."""
        self.seam, ends, by = {}, set(), defaultdict(list)
        for c, loop, across, cuts in walked:
            if self.label[c] >= 0 and self.P[self.label[c]].kind == "cylinder":
                by[c].append((loop, across, cuts))
        for c, ls in sorted(by.items()):
            s = self.P[self.label[c]]
            x, y = R._frame(s.d)

            def angle(vs):
                d = self.W[vs] - s.c
                return np.arctan2(d @ y, d @ x)

            rims, taken = [], []
            for loop, across, cuts in ls:
                vs = [e[0] for e in loop]
                a = np.unwrap(angle(vs + vs[:1]))
                if abs(a[-1] - a[0]) > np.pi:
                    rims.append((vs, across, {vs[i] for i in cuts} | (ends & set(vs))))
                else:
                    taken.append((a.min(), a.max()))
            if len(rims) != 2:
                continue
            rims.sort(key=lambda q: -len(q[2]))
            fixed = sorted(rims[0][2]) or rims[0][0]     # a corner of the one with corners, else any point of it
            t = angle(fixed)
            room = [min((min((u - lo) % (2 * np.pi), (hi - u) % (2 * np.pi)) if (u - lo) % (2 * np.pi) > hi - lo else -1.0
                         for lo, hi in taken), default=0.0) for u in t]
            a = fixed[int(np.argmax(room))]
            vs, across, corners = rims[1]
            turn = np.abs((angle(vs) - angle([a])[0] + np.pi) % (2 * np.pi) - np.pi)
            i = min((i for i in range(len(vs)) if vs[i] not in corners or turn[i] < 1e-9), key=lambda i: turn[i], default=None)
            if i is None:
                continue
            b, k = vs[i], int(self.label[across[i]])
            for _ in range(5):
                u, d = angle([a])[0], self.W[b] - s.c
                X = (s.c + (d @ s.d) * s.d + s.r * (np.cos(u) * x + np.sin(u) * y))[None]
                if k >= 0:
                    X, _ = R.place(self.P, self.T, [tuple(sorted((k, int(self.label[c]))))], X, np.inf)
                self.W[b] = X[0]
            ends |= {a, b}
            self.seam[c] = a, b
        return ends

    def _merge(self):
        """Corners nearer than a facet that one point on all their surfaces can stand for become one, and the chain
        between them goes; so does a loop too short to hold a facet."""
        u, at = {}, defaultdict(set)

        def root(i):
            while u.get(i, i) != i:
                i = u[i]
            return i

        self.root = root
        for key, vs in self.chain.items():
            for x in (vs[0], vs[-1]):
                at[x] |= {k for k in (int(self.label[key[0]]), int(self.label[key[1]])) if k >= 0}
        gone = set()
        for key, vs in self.chain.items():
            a, b, n = root(vs[0]), root(vs[-1]), _arclen(self.W[vs])[-1]
            if a == b:
                if n < (4 * self.h if vs[0] != vs[-1] else 2 * self.h):
                    gone.add(key)
                continue
            if n > 4 * self.h or np.linalg.norm(self.W[a] - self.W[b]) > self.h:
                continue
            ks = [self.P[k] for k in at[vs[0]] | at[vs[-1]] | at[a] | at[b]]

            def off(x):
                return max((abs(float(p.dist(x[None])[0])) for p in ks), default=0.0)

            x = min((self.W[a], self.W[b], (self.W[a] + self.W[b]) / 2), key=off).copy()
            for _ in range(20):
                if off(x) < 1e-9:
                    break
                x = x - np.linalg.pinv(np.array([p.normal(x[None])[0] for p in ks]), rcond=0.02) @ np.array([p.dist(x[None])[0] for p in ks])
            if off(x) < ON and np.linalg.norm(x - self.W[a]) < 2 * self.h:
                gone.add(key)
                m = min(a, b)
                u[max(a, b)] = m
                self.W[m] = x
                at[m] |= at[a] | at[b]
        self.gone = gone
        for c in self.loops:
            self.loops[c] = [q for q in ([p for p in lp if p[0] not in gone] for lp in self.loops[c]) if q]

    def _vertex(self, i):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex

        i = self.root(i)
        key = (i, *self.W[i].round(9))
        if key not in self.kept.vertex:
            self.kept.vertex[key] = BRepBuilderAPI_MakeVertex(_pnt(self.W[i])).Vertex()
        return self.kept.vertex[key]

    def ends(self, key):
        vs = self.chain[key]
        X = self.W[vs]
        X[0], X[-1] = self.W[self.root(vs[0])], self.W[self.root(vs[-1])]
        return X, self.root(vs[0]) == self.root(vs[-1])

    def _points(self, key, fine):
        """The chain's points, even along it and on the surfaces either side."""
        X, closed = self.ends(key)
        ks = [int(self.label[c]) for c in key[:2] if self.label[c] >= 0]
        if len(ks) < 2:                                  # beside a blend the border is where the labels stop: evened out along the surface
            for _ in range(10):
                Z = X.copy()
                Z[1:-1] = (X[:-2] + X[2:]) / 2
                if ks:
                    Z = self.P[ks[0]].onto(Z)
                Z[0], Z[-1] = X[0], X[-1]
                X = Z
        half = len(X) // 2
        X = np.r_[_forward(X[:half + 1]), _forward(X[half:])[1:]] if closed else _forward(X)
        s = _arclen(X)
        t = np.linspace(0, s[-1], int(np.clip(np.ceil(s[-1] * fine / (2 * self.h)), 4 if closed else 2, 400)) + 1)
        q = np.stack([np.interp(t, s, X[:, k]) for k in range(3)], 1)
        if len(ks) == 1:
            q = self.P[ks[0]].onto(q)
        elif len(ks) == 2:
            q, _ = R.place(self.P, self.T, [tuple(sorted(ks))] * len(q), q, np.inf)
        q[0], q[-1] = X[0], X[-1]
        return q

    def edge(self, key):
        vs = self.chain[key]
        a, b = (int(self.label[c]) for c in key[:2])
        X, closed = self.ends(key)
        name = (self.root(vs[0]), vs[1], vs[-2], self.root(vs[-1]), len(vs), max(a, -1), max(b, -1), *X[0].round(9), *X[-1].round(9))
        if name not in self.kept.edge:
            self.kept.edge[name] = _Edge(self._make_edge(key, X, closed, [self.P[k] for k in (a, b) if k >= 0], (a, b)))
        return self.kept.edge[name]

    def _make_edge(self, key, X, closed, ks, pair):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
        from OCP.Geom import Geom_Circle
        from OCP.gp import gp_Ax2, gp_Circ

        A, B = self._vertex(self.chain[key][0]), self._vertex(self.chain[key][-1])
        if len(ks) == 2:
            p, q = sorted(ks, key=lambda s: s.kind != "plane")
            along = abs(p.d @ q.d)
            if not closed and (pair in self.T or pair[::-1] in self.T or q.kind == "plane"
                               or (p.kind == "plane" and along < 1e-9) or (p.kind != "plane" and 1 - along < 1e-12)):
                m = BRepBuilderAPI_MakeEdge(A, B)
                if m.IsDone():
                    return m.Edge()
            elif p.kind == "plane" and q.kind == "cylinder" and 1 - along < 1e-12:
                o = q.c + ((p.c - q.c) @ p.d) / (q.d @ p.d) * q.d
                x = X[0] - o
                d = q.d * (np.sign((np.cross(X[:-1] - o, X[1:] - o) @ q.d).sum()) or 1.0)
                c = Geom_Circle(gp_Circ(gp_Ax2(_pnt(o), _dir(d), _dir(x)), q.r))
                y, e = np.cross(d, x), X[-1] - o
                turn = 2 * np.pi if closed else float(np.arctan2(e @ y, e @ x) % (2 * np.pi))
                m = BRepBuilderAPI_MakeEdge(c, A, B, 0.0, turn)
                if m.IsDone():
                    return m.Edge()
        for fine in (1, 2, 4):
            Y = self._points(key, fine)
            c = _spline(Y)
            Z = np.array([[v.X(), v.Y(), v.Z()] for v in (c.Value(float(t)) for t in np.linspace(c.FirstParameter(), c.LastParameter(), 8 * len(Y)))])
            if max((np.abs(p.dist(Z)).max() for p in ks), default=0.0) < ON:
                break
        m = BRepBuilderAPI_MakeEdge(c, A, B, c.FirstParameter(), c.LastParameter())
        if not m.IsDone():
            raise ValueError("a border's curve does not end at its corners")
        return m.Edge()

    def other_side(self, c):
        """The faces across region c's borders."""
        return np.array([self.other[e] if self.comp[self.own[e]] == c else self.own[e]
                         for lp in self.loops[c] for k, _ in lp for e in zip(self.chain[k][:-1], self.chain[k][1:])])

    # ---- faces ----
    def face(self, c):
        """Region c's surface inside its borders."""
        from OCP.BRep import BRep_Builder
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
        from OCP.BRepLib import BRepLib
        from OCP.Geom import Geom_CylindricalSurface, Geom_Plane
        from OCP.gp import gp_Ax3
        from OCP.ShapeFix import ShapeFix_Face
        from OCP.TopAbs import TopAbs_REVERSED
        from OCP.TopoDS import TopoDS_Face, TopoDS_Wire

        s = self.P[self.label[c]]
        J = np.flatnonzero(self.comp == c)
        flip = float((self.fa[J] * (self.N[J] * s.normal(self.C[J])).sum(1)).sum()) < 0
        ax = gp_Ax3(_pnt(s.c), _dir(s.d))
        x, y = (np.array([v.X(), v.Y(), v.Z()]) for v in (ax.XDirection(), ax.YDirection()))
        round_ = s.kind == "cylinder"
        bb, face = BRep_Builder(), TopoDS_Face()
        bb.MakeFace(face, Geom_CylindricalSurface(ax, s.r) if round_ else Geom_Plane(ax), 1e-7)
        area, rims, seam = 0.0, {}, [self.root(v) for v in self.seam.get(c, ())]
        for keys in self.loops[c]:
            at = [i for i, (k, rev) in enumerate(keys) if self.root(self.chain[k][-1 if rev else 0]) in seam]
            keys = keys[at[0]:] + keys[:at[0]] if at else keys               # a rim starts at its seam
            loop = [(self.edge(k), rev) for k, rev in keys]
            if flip:
                loop = [(e, not rev) for e, rev in reversed(loop)]
            ts = [np.linspace(*e.range, 24) for e, _ in loop]
            X = np.vstack([e.at(t)[::-1 if rev else 1] for (e, rev), t in zip(loop, ts)])
            off = np.abs(s.dist(X)).reshape(-1, 24).max(1)
            if off.max() > GAP:
                raise ValueError(f"a border {off.max():.3f} mm off its surface")
            d = X - s.c
            uv = np.stack([d @ x, d @ y], 1)
            if round_:
                uv = np.stack([np.unwrap(np.arctan2(uv[:, 1], uv[:, 0])), d @ s.d], 1)
                if seam:                                 # one turn, from the seam round to it again
                    d = self.W[seam[0]] - s.c
                    u0, way = np.arctan2(d @ y, d @ x), uv[-1, 0] - uv[0, 0]
                    lo = uv[:, 0].min() if abs(way) < np.pi else uv[0 if way > 0 else -1, 0]
                    uv[:, 0] -= 2 * np.pi * (np.floor((lo - u0) / (2 * np.pi)) if abs(way) < np.pi else np.round((lo - u0) / (2 * np.pi)))
                    if abs(way) > np.pi:
                        rims[way > 0] = [(e, rev, uv[24 * q:24 * q + 24][::-1 if rev else 1], ts[q], off[q]) for q, (e, rev) in enumerate(loop)], uv, X[0]
                        continue
                elif abs(uv[-1, 0] - uv[0, 0]) > np.pi:
                    raise ValueError("a full turn with nowhere for its seam")
            area += _shoelace(uv) * (s.r if round_ else 1.0)
            wire = TopoDS_Wire()
            bb.MakeWire(wire)
            for q, (e, rev) in enumerate(loop):
                tol = float(max(1e-5, 1.5 * off[q]))
                if round_:
                    bb.UpdateEdge(e.shape, _pcurve(uv[24 * q:24 * q + 24][::-1 if rev else 1], ts[q]), face, tol)
                elif off[q] > 1e-7:
                    bb.UpdateEdge(e.shape, tol)
                bb.Add(wire, e.shape.Oriented(TopAbs_REVERSED) if rev else e.shape)
            bb.Add(face, wire)
        if seam:
            if len(rims) != 2:
                raise ValueError("a full turn without its two rims")
            (up, uv, X), (down, uw, Y) = rims[True], rims[False]             # along the bottom, up the seam, back along the top, down it
            m = BRepBuilderAPI_MakeEdge(*(self._vertex(min(seam, key=lambda v: np.linalg.norm(self.W[v] - p))) for p in (X, Y)))
            if not m.IsDone():
                raise ValueError("a seam with no length")
            e, wire = m.Edge(), TopoDS_Wire()
            t = np.array([0.0, np.linalg.norm(Y - X)])
            right, left = (_pcurve(np.array([p, q]), t) for p, q in ((uv[-1], uw[0]), (uv[0], uw[-1])))
            bb.UpdateEdge(e, right, left, face, 1e-5)
            bb.MakeWire(wire)
            for half, line in ((up, e), (down, e.Reversed())):
                for f, rev, q, t, o in half:
                    bb.UpdateEdge(f.shape, _pcurve(q, t), face, float(max(1e-5, 1.5 * o)))
                    bb.Add(wire, f.shape.Oriented(TopAbs_REVERSED) if rev else f.shape)
                bb.Add(wire, line)
            bb.Add(face, wire)
            area += _shoelace(np.vstack([uv, uw])) * s.r
        if round_:
            BRepLib.SameParameter_s(face, 1e-4)
        if area < self.h ** 2:
            raise ValueError("a sliver between corners the mesh cannot tell apart")

        def good(f):                                     # a border the wrong way round holds the rest of the plane
            return _valid(f) and abs(_area(f) - area) < 0.1 * area + 0.01 and _drawn(f, _area(f))

        if not good(face):
            fx = ShapeFix_Face(face)
            fx.Perform()
            face = fx.Face()
        if not good(face):
            raise ValueError("a border that crosses itself")
        return face.Reversed() if flip else face

    def blend(self, c):
        """One spline face over region c."""
        name = (int((self.comp == c).sum()), frozenset(id(self.edge(k)) for lp in self.loops[c] for k, _ in lp))
        if name not in self.kept.blend:
            self.kept.blend[name] = self._make_blend(c)
        return self.kept.blend[name]

    def _make_blend(self, c):
        from OCP.BRep import BRep_Builder
        from OCP.BRepLib import BRepLib
        from OCP.Geom import Geom_BSplineSurface
        from OCP.OCP.collections import Array1_double, Array1_int, Array2_gp_Pnt
        from OCP.ShapeFix import ShapeFix_Face
        from OCP.TopAbs import TopAbs_REVERSED
        from OCP.TopoDS import TopoDS_Face, TopoDS_Wire
        from scipy.spatial import cKDTree

        J = np.flatnonzero(self.comp == c)
        vi, inv = np.unique(self.F[J], return_inverse=True)
        F, X0 = inv.reshape(-1, 3).astype(np.int64), self.W[vi]
        X, chains = X0.copy(), {}
        for loop in self.loops[c]:                       # border points go onto the curves the neighbours use, the inside evens out behind
            for key, _ in loop:
                e, idx = self.edge(key), np.searchsorted(vi, self.chain[key])
                t = np.linspace(*e.range, max(40, 4 * len(idx)))
                s, own = _arclen(e.at(t)), _arclen(self.W[self.chain[key]])
                t = np.interp(own / max(own[-1], 1e-12), s / max(s[-1], 1e-12), t)
                X[idx], chains[key] = e.at(t), (e, t, idx)
        rim = np.zeros(len(X), bool)
        rim[np.concatenate([q[2] for q in chains.values()])] = True
        near = _neighbour_mean(F, len(X))
        for _ in range(8):
            X[~rim] = 0.5 * X[~rim] + 0.5 * (near @ X)[~rim]
        uv = _flatten(X, F)
        area = 0.5 * np.linalg.norm(np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]), axis=1).sum()

        rows = []                                        # samples of each border: (loop's key, t, uv, points, normals or nan)
        for loop in self.loops[c]:
            for key, _ in loop:
                e, t0, idx = chains[key]
                t = np.linspace(*e.range, int(np.clip(len(idx), 6, 60)))
                q, p = np.stack([np.interp(t, t0, uv[idx, k]) for k in (0, 1)], 1), e.at(t)
                n, k = np.full(p.shape, np.nan), int(self.label[key[1] if key[0] == c else key[0]])
                if k >= 0:                               # smooth where the blend's own faces along it lean no further than a region's may
                    vs = self.chain[key]
                    f = [self.own[h] if self.comp[self.own[h]] == c else self.other[h] for h in zip(vs[:-1], vs[1:])]
                    if np.median(np.abs((self.N[f] * self.P[k].normal(self.C[f])).sum(1))) > R.LEAN:
                        n = self.P[k].normal(p)
                rows.append((key, t, q, p, n))
        Ub, Yb, Nb = (np.concatenate([r[k] for r in rows]) for k in (2, 3, 4))
        Nb = _agreeing(Ub, Yb, Nb, self.h)
        # the mesh speaks for the inside; near the border it still zigzags across the curve
        use = ~rim
        if use.any():
            use &= cKDTree(X[rim]).query(X0)[0] > 1.5 * self.h
        U, Y = (uv[use], X0[use]) if use.sum() > 20 else (np.r_[uv, uv[F].mean(1)], np.r_[X, X[F].mean(1)])
        poles, knots = _fit(U, Y, Ub, Yb, Nb, uv, X, area, self.h, 1.5 * self.sigma)

        n = poles.shape[:2]
        net = Array2_gp_Pnt(1, n[0], 1, n[1])
        for i in range(n[0]):
            for j in range(n[1]):
                net.SetValue(i + 1, j + 1, _pnt(poles[i, j]))
        ku, kv = (np.unique(k, return_counts=True) for k in knots)
        s = Geom_BSplineSurface(net, _array(Array1_double, ku[0], float), _array(Array1_double, kv[0], float),
                                _array(Array1_int, ku[1], int), _array(Array1_int, kv[1], int), 3, 3)
        bb, face, flat, it = BRep_Builder(), TopoDS_Face(), 0.0, iter(rows)
        bb.MakeFace(face, s, 1e-7)
        for loop in self.loops[c]:
            wire, Q = TopoDS_Wire(), []
            bb.MakeWire(wire)
            for key, rev in loop:
                _, t, q, _, _ = next(it)
                e = chains[key][0].shape
                if self.strict and _astray(e, face, s, t, q) > self.h / 2:
                    raise ValueError("a blend that folds at its border")
                bb.UpdateEdge(e, _pcurve(q, t), face, GAP)
                bb.Add(wire, e.Oriented(TopAbs_REVERSED) if rev else e)
                Q.append(q[::-1] if rev else q)
            flat += _shoelace(np.concatenate(Q))
            bb.Add(face, wire)
        BRepLib.SameParameter_s(face, GAP)
        fx = ShapeFix_Face(face)
        fx.Perform()
        face = fx.Face()
        # flattened near enough to true size: a face half as big again is folded or inside out
        if not (_valid(face) and abs(flat) / 1.5 - 0.05 < _area(face) < abs(flat) * 1.5 + 0.05 and _drawn(face, _area(face), True)):
            raise ValueError("a blend that folds")
        return face


# ---- blends ------------------------------------------------------------------------------------------------------

def _neighbour_mean(F, n):
    import scipy.sparse as sp

    e = R._edges_of(F)
    e = np.r_[e, e[:, ::-1]]
    B = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return sp.diags(1 / np.maximum(np.asarray(B.sum(1)).ravel(), 1)) @ B


def _flatten(X, F, rounds=30):
    """The patch laid flat with its lengths kept as near as its shape allows: as rigid as possible (Liu et al. 2008)
    from the conformal map; long side along u, normals up."""
    import igl
    import scipy.sparse as sp
    import scipy.sparse.linalg as sl

    rim = np.asarray(igl.boundary_loop(F))
    d = np.linalg.norm(X[rim] - X[rim[0]], axis=1)
    r = igl.lscm(X, F, np.array([rim[0], rim[int(d.argmax())]]), np.array([[0.0, 0.0], [d.max(), 0.0]]))
    uv = np.nan_to_num(np.asarray(r[1] if isinstance(r[0], (bool, np.bool_)) else r[0]).reshape(-1, 2))

    def up(uv):
        a, b = uv[F[:, 1]] - uv[F[:, 0]], uv[F[:, 2]] - uv[F[:, 0]]
        return uv if (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() > 0 else uv * [1, -1]

    uv = up(uv)
    T = X[F]
    e, g = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    n = np.linalg.norm(e, axis=1)
    x = e / np.maximum(n, 1e-12)[:, None]
    a = (g * x).sum(1)
    Z = np.zeros((len(F), 3, 2))
    Z[:, 1, 0], Z[:, 2, 0], Z[:, 2, 1] = n, a, np.maximum(np.linalg.norm(g - a[:, None] * x, axis=1), 1e-9)
    cot, row, col, val = np.zeros((len(F), 3)), [], [], []
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        u, v = Z[:, i] - Z[:, k], Z[:, j] - Z[:, k]
        cot[:, k] = np.clip((u * v).sum(1) / np.maximum(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]), 1e-9), 0.02, 50)
        row += [F[:, i], F[:, j], F[:, i], F[:, j]]
        col += [F[:, j], F[:, i], F[:, i], F[:, j]]
        val += [-cot[:, k], -cot[:, k], cot[:, k], cot[:, k]]
    L = sp.csc_matrix((np.concatenate(val), (np.concatenate(row), np.concatenate(col))), shape=(len(X),) * 2)
    lu = sl.splu(L + 1e-9 * sp.identity(len(X), format="csc"))
    for _ in range(rounds):
        S = sum(cot[:, k, None, None] * np.einsum("ni,nj->nij", uv[F[:, (k + 1) % 3]] - uv[F[:, (k + 2) % 3]],
                                                  Z[:, (k + 1) % 3] - Z[:, (k + 2) % 3]) for k in range(3))
        U, _, Vt = np.linalg.svd(np.nan_to_num(S))
        U[:, :, 1] *= np.sign(np.linalg.det(U @ Vt))[:, None]
        Q, b = U @ Vt, np.zeros((len(X), 2))
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            g = cot[:, k, None] * np.einsum("nij,nj->ni", Q, Z[:, i] - Z[:, j])
            for c in (0, 1):
                b[:, c] += np.bincount(F[:, i], g[:, c], len(X)) - np.bincount(F[:, j], g[:, c], len(X))
        uv = lu.solve(b)
        uv = np.nan_to_num(uv - uv.mean(0))
    return up(uv @ np.linalg.eigh(np.cov(uv.T))[1][:, ::-1])


def _basis(t, x, slope=False):
    """The cubic basis on knots t at x (sparse rows), or its slope."""
    import scipy.sparse as sp
    from scipy.interpolate import BSpline

    x, n = np.clip(x, t[3], t[-4] - 1e-12), len(t) - 4
    if not slope:
        return BSpline.design_matrix(x, t, 3).tocsr()
    B = BSpline.design_matrix(x, t[1:-1], 2).tocsr()     # the slope: differences of the next lower basis
    g = 3 / (t[4:-1] - t[1:-4])
    D = sp.diags([-g, g], [0, 1], shape=(n - 1, n))
    return (B @ D).tocsr()


def _rows(A, B):
    """Row by row products of two sparse bases."""
    import scipy.sparse as sp

    m = A.shape[0]

    def dense(S):
        k = np.diff(S.indptr)
        r, p = np.repeat(np.arange(m), k), np.arange(S.nnz) - np.repeat(S.indptr[:-1], k)
        i, v = np.zeros((m, max(k.max(), 1)), int), np.zeros((m, max(k.max(), 1)))
        i[r, p], v[r, p] = S.indices, S.data
        return i, v

    (i, v), (j, w) = dense(A), dense(B)
    I = (i[:, :, None] * B.shape[1] + j[:, None, :]).reshape(m, -1)
    return sp.csr_matrix(((v[:, :, None] * w[:, None, :]).ravel(), (np.repeat(np.arange(m), I.shape[1]), I.ravel())),
                         shape=(m, A.shape[1] * B.shape[1]))


def _agreeing(U, Y, N, h):
    """The border normals N a smooth face can take: not where, within a facet or so, the border itself or another
    normal leans out of the tangent plane. Held there all the same, they left 21 of the under arm's 92 blends off
    their borders and rippled."""
    from scipy.spatial import cKDTree

    held = np.isfinite(N[:, 0])
    p = cKDTree(U).query_pairs(1.5 * h, output_type="ndarray")
    p = np.r_[p, p[:, ::-1]]
    i, j = p[held[p[:, 0]]].T
    d = Y[j] - Y[i]
    n = np.linalg.norm(d, axis=1)
    off = (n > 1e-6) & (np.abs((d * N[i]).sum(1)) > np.sqrt(1 - R.LEAN ** 2) * n)
    off |= held[j] & ((N[i] * np.nan_to_num(N[j])).sum(1) < R.LEAN)
    N = N.copy()
    N[i[off]] = np.nan
    return N


def _fit(U, Y, Ub, Yb, Nb, uv, X, area, h, aim):
    """The stiffest bicubic spline surface over the flat patch that comes within `aim` (RMS, off the surface: a point
    may slide along it) of the mesh's points and GAP of its borders: (poles, (knots u, knots v)). Knot spans from four
    facets down to one; a region that still will not go has a crease in it and is refused. The patch's own points X, where it
    was laid flat from, count for LAID of the mesh's: beside the border, where the mesh says nothing, they stop the
    surface folding."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as sl

    lo, hi = uv.min(0), uv.max(0)
    pad = 0.02 * (hi - lo).max() + 1e-3
    lo, hi = lo - pad, hi + pad
    dens, hold, smooth = area / len(U), 400 * area / len(Ub), np.isfinite(Nb[:, 0])     # a border point counts 20 times its share
    three = sp.identity(3)
    for span in (4 * h, 2 * h, h):
        m = [int(np.clip(np.ceil((hi[i] - lo[i]) / span), 2, 60)) for i in (0, 1)]
        t = [np.r_[[lo[i]] * 3, np.linspace(lo[i], hi[i], m[i] + 1), [hi[i]] * 3] for i in (0, 1)]
        n = [len(k) - 4 for k in t]

        def at(q, du=False, dv=False):
            return _rows(_basis(t[0], q[:, 0], du), _basis(t[1], q[:, 1], dv))

        D = [[sp.csr_matrix(np.diff(np.eye(k), o, axis=0)) for o in (0, 1, 2)] for k in n]
        g = [(hi[i] - lo[i]) / m[i] for i in (0, 1)]
        E = sum(w * (K.T @ K) for w, K in ((g[1] / g[0] ** 3, sp.kron(D[0][2], D[1][0])), (g[0] / g[1] ** 3, sp.kron(D[0][0], D[1][2])),
                                           (2 / (g[0] * g[1]), sp.kron(D[0][1], D[1][1]))))       # the thin plate's energy
        B = at(Ub)
        Z, w = at(uv), LAID * area / len(uv)
        H, b, tilt = hold * (B.T @ B) + w * (Z.T @ Z) + 1e-9 * dens * sp.identity(n[0] * n[1]), hold * (B.T @ Yb) + w * (Z.T @ X), None
        if smooth.any():
            N = sp.csr_matrix(Nb[smooth])
            tilt = sum(K.T @ K for K in (_rows(at(Ub[smooth], du=True), N), _rows(at(Ub[smooth], dv=True), N))) * hold * h ** 2
        soft, V = 30 * dens, U.copy()
        for i in range(7):
            A = at(V)
            K, r = dens * (A.T @ A) + H + soft * E, dens * (A.T @ Y) + b
            C = sl.spsolve(K.tocsc(), r) if tilt is None else sl.spsolve((sp.kron(K, three) + tilt).tocsc(), r.ravel()).reshape(-1, 3)
            d, u, v = Y - A @ C, at(V, du=True) @ C, at(V, dv=True) @ C
            a, c, e, x, y = (u * u).sum(1), (v * v).sum(1), (u * v).sum(1), (d * u).sum(1), (d * v).sum(1)
            step = np.stack([c * x - e * y, a * y - e * x], 1) / np.maximum(a * c - e * e, 1e-9)[:, None]
            V = np.clip(V + step * np.minimum(1, h / np.maximum(np.linalg.norm(step, axis=1), 1e-12))[:, None], lo, hi)
            w = np.cross(u, v)
            off = (d * w).sum(1) / np.maximum(np.linalg.norm(w, axis=1), 1e-12)
            miss = max(np.sqrt((off ** 2).mean()) / aim, np.linalg.norm(B @ C - Yb, axis=1).max() / GAP)
            if not np.isfinite(miss):
                raise ValueError("a blend with no area")
            if i and miss < 1:
                return C.reshape(*n, 3), t
            if i:
                soft /= 6
    raise ValueError("a blend with a crease in it")


# ---- the whole ---------------------------------------------------------------------------------------------------

def _half(s, c, turn=True):
    """The faces of one half of region c: where it turns, past what one surface leans within itself, the side of the
    turn (a crease in it then becomes a border); else across its long side."""
    J = np.flatnonzero(s.comp == c)
    X, w = s.C[J] - np.average(s.C[J], axis=0, weights=s.fa[J]), s.fa[J]
    if turn:
        import scipy.sparse as sp

        at, n = np.full(len(s.comp), -1), len(J)
        at[J] = np.arange(n)
        i, j = np.repeat(np.arange(n), 3), at[(s.kept.opp.reshape(-1, 3)[J] // 3).ravel()]
        A = sp.csr_matrix((np.ones((j >= 0).sum()), (i[j >= 0], j[j >= 0])), shape=(n, n)) + sp.identity(n)
        N = s.N[J] * w[:, None]
        for _ in range(4):                               # as far as two facets' lengths: past the mesh's own scatter, short of a blend
            N = A @ N
        N /= np.maximum(np.linalg.norm(N, axis=1), 1e-30)[:, None]
        d = N - np.average(N, axis=0, weights=w)
        side = d @ np.linalg.eigh((d * w[:, None]).T @ d)[1][:, 2] > 0
        for _ in range(4):                               # the cut runs even, and leaves no crumbs
            side = A @ np.where(side, 1.0, -1.0) > 0
        k, comp = R._parts(np.stack(A.nonzero(), 1), np.equal(*(side[q] for q in A.nonzero())), n)
        side ^= np.bincount(comp, w, k)[comp] < 4 * s.h ** 2
        if 0 < side.sum() < n:
            m = [np.average(N[q], axis=0, weights=w[q]) for q in (side, ~side)]
            if m[0] @ m[1] < R.LEAN * np.linalg.norm(m[0]) * np.linalg.norm(m[1]):
                return J[side]
    return J[X @ np.linalg.eigh(X.T @ X)[1][:, 2] > 0]


def _let_go(L, s, J):
    """Faces J to the blend next to them, or a new one where there is none."""
    from scipy.spatial import cKDTree

    b = np.setdiff1d(np.flatnonzero(L < 0), J)
    d, i = cKDTree(s.C[b]).query(s.C[J]) if len(b) else (np.full(len(J), np.inf), None)
    near = d < 2 * s.h
    L[J] = L.min(initial=0) - 1
    if near.any():
        L[J[near]] = L[b[i[near]]]


def faces(got, progress=None):
    """Every region of `primitiveread.read`'s result as a face, letting go round what does not build: (Shell, the
    closed OpenCascade shell), or a ValueError."""
    from scipy.spatial import cKDTree

    W, F, L, P, T, sigma, h = (got[k] for k in ("points", "faces", "labels", "surfaces", "tangent", "sigma", "h"))
    L, kept, tree = np.where(L < 0, -1, L), Kept(), cKDTree(W[F].mean(1))
    failed = set()
    for rd in range(ROUNDS):
        s = Shell(W, F, L, P, T, sigma, h, kept, rd < ROUNDS // 5)      # a spur never splits clean: its 2-D curve goes in the file
        for _ in range(12):                              # a blend with a hole through it does not lie flat: halves, told apart by label
            ringed = [c for c in range(s.n) if s.label[c] < 0 and len(s.loops[c]) > 1]
            if not ringed:
                break
            for c in ringed:
                L[_half(s, c, False)] = L.min() - 1
            s = Shell(W, F, L, P, T, sigma, h, kept, rd < ROUNDS // 5)
        out, fail, order = [], [], []
        for exact in (True, False):
            if not exact and fail:
                break
            for c in range(s.n):
                if (s.label[c] >= 0) == exact and s.loops[c]:
                    try:
                        out.append(s.face(c) if exact else s.blend(c))
                        order.append(c)
                    except Exception as exc:
                        if not declines(exc):
                            raise
                        fail.append(c)
        if progress:
            progress(f"solid: {len(out)} faces, {len(fail)} to repair")
        if not fail:
            shell = _shell(out)
            flaws = _flaws(shell, order)
            if not flaws:
                return s, shell
            if progress:
                progress(f"solid: {len(flaws)} spots to repair")
            for c, at in flaws:                          # a face that comes out empty, or two that run through each other
                J = np.flatnonzero(s.comp == c) if at is None else np.asarray(tree.query_ball_point(at, 2 * h), int)
                J = J[L[J] >= 0]
                if len(J):
                    _let_go(L, s, J)
                else:
                    L[_half(s, c)] = L.min() - 1
            continue
        for c in fail:
            J = np.flatnonzero(s.comp == c)
            if s.label[c] < 0:
                again = J.tobytes() in failed            # split and joined back: only new ground helps
                failed.add(J.tobytes())
                if not again and s.area[c] >= 4 * h * h:
                    L[_half(s, c)] = L.min() - 1
                    continue
                beside = L[s.other_side(c)]
                if not again and (beside < 0).any():                 # too small to split: part of the blend it shares most border with
                    k, n = np.unique(beside[beside < 0], return_counts=True)
                    L[J] = k[n.argmax()]
                    continue
                J = np.asarray(tree.query_ball_point(s.C[J].mean(0), 2 * h + np.sqrt(s.area[c] / np.pi)))
            elif s.area[c] >= (32 + 16 * rd) * h * h:    # round the shortest pieces of its outline, wider each time
                ks = sorted((_arclen(W[s.chain[k]])[-1], k) for lp in s.loops[c] for k, _ in lp)[:1 + rd]
                near = np.unique(np.concatenate([tree.query_ball_point(W[s.chain[k][len(s.chain[k]) // 2]], (2 + rd) * h) for _, k in ks]).astype(int))
                J = near[s.comp[near] == c]
            _let_go(L, s, J)
    raise ValueError(f"{len(fail)} faces that will not build")


def _shell(fs):
    from OCP.BRep import BRep_Builder
    from OCP.BRepCheck import BRepCheck_NoError, BRepCheck_Shell
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shell

    bb, shell = BRep_Builder(), TopoDS_Shell()
    bb.MakeShell(shell)
    for f in fs:
        bb.Add(shell, f)
    q = BRepCheck_Shell(shell)
    if q.Closed(False) != BRepCheck_NoError or q.Orientation(False) != BRepCheck_NoError:
        raise ValueError("the faces do not close")
    shell.Closed(True)
    BRepTools.Clean_s(shell)                             # each face was triangulated on its own
    return shell


def _flaws(shell, regions):
    """What only shows with the faces together and read back from a STEP, as the final check sees them: (region, None)
    for a face that comes out invalid or empty, (region, point) where it runs through another."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid

    from . import step
    from .stepedit import Model
    from .subd import tessellate

    with TemporaryDirectory() as tmp:
        step.write_step(BRepBuilderAPI_MakeSolid(shell).Solid(), str(Path(tmp) / "a.step"), pcurves=True, decimals=None)
        back = step.read_step(str(Path(tmp) / "a.step"))
    fs = Model(back).faces
    if len(fs) != len(regions):
        raise ValueError("a STEP that reads back with other faces")
    bad = [i for i, f in enumerate(fs) if not _valid(f)]
    m, ids = tessellate(back, deflection=0.01)
    m.merge_vertices()
    F = np.asarray(m.faces)
    keep = (F != np.roll(F, 1, axis=1)).all(1)
    F, ids = F[keep], ids[keep]
    x = crossing_deeper(m.vertices, F, GAP)
    empty = np.union1d(np.setdiff1d(np.arange(len(regions)), ids), bad).astype(int)
    return [(regions[i], None) for i in empty] + [(regions[ids[i]], m.vertices[F[i]].mean(0)) for i in x]


def solid(got, progress=None):
    """The closed solid of `primitiveread.read`'s result, or a ValueError."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid

    from .step import _volume

    s, shell = faces(got, progress)
    out = BRepBuilderAPI_MakeSolid(shell).Solid()
    if _volume(out) < 0:
        raise ValueError("an inside-out solid")
    if not _valid(out):
        raise ValueError("an invalid solid")
    kinds = Counter(s.P[k].kind if k >= 0 else "blend" for k in s.label[[c for c in range(s.n) if s.loops[c]]])
    return out, dict(kinds)


def _without_specks(mesh):
    """The mesh without loose bits under `SPECK` facets across, a noisy field's own litter,
    and how many there were."""
    bodies = mesh.split(only_watertight=False, repair=False)
    h = float(np.median(mesh.edges_unique_length))
    keep = [b for b in bodies if np.linalg.norm(b.extents) >= SPECK * h]
    if not keep or len(keep) == len(bodies):
        return mesh, 0
    import trimesh

    return trimesh.util.concatenate(keep), len(bodies) - len(keep)


def recover(source, out, tolerance, target, check, progress):
    """`resurface`'s result for a mesh of flats and cylinders under noise, or None. It is held to the mesh both ways at
    the noise measured on its own flats, and carries its Class-A grade without being declined for it: a machined part's
    edges are meant to be there."""
    from . import subd

    if not source.is_watertight or not source.is_winding_consistent:
        return None
    tol, start = min(tolerance or np.inf, subd.pick_tolerance(noise=0.0)[0]), time.perf_counter()
    try:
        source, specks = _without_specks(source)
        got = R.read(source, progress)
        if got is None or got["share"] < SHARE:
            return None
        stages = dict(read=round(time.perf_counter() - start, 3))
        shape, kinds = solid(got, progress)
        stages["fit"] = round(time.perf_counter() - start - stages["read"], 3)
        patch = dict(layout="primitives", faces=kinds, share=round(got["share"], 3), surfaces=len(got["surfaces"]),
                     tangent=len(got["tangent"]) // 2, specks=specks)
        with TemporaryDirectory(dir=Path(out).parent if out else None) as tmp:
            trial = Path(tmp) / Path(out).name if out else None
            r = _measure(shape, patch, source, trial, tol, target, check, stages, sigma=got["sigma"], gap=GAP, pcurves=True)
            if trial:
                trial.replace(out)
            return dict(r, step=str(out) if out else None)
    except Exception as exc:
        if not declines(exc):
            raise
        if progress:
            progress(f"flats and cylinders declined ({exc})")
        return None
