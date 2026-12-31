"""A solid straight from the flats and cylinders of a noisy mesh: one face per surface, true lines and arcs where they
meet, one spline face over each blend that is neither.

`primitiveread` cuts the mesh along the edges, so which face meets which, and in what order round each border, is the
mesh's own record. Every border between two regions becomes one edge that both faces share, so the shell closes by
construction and is never sewn (sewing broke 28 of the under arm's flats). A region the read surfaces do not hold is
flattened as rigidly as it goes and gets one cubic spline face, held to its borders' curves and, where it joins a
surface smoothly, to that surface's normal; its stiffness is the most that still fits the mesh to the noise.

At a round that turns a corner, a torus tangent to the plane and cylinder
guides the shared borders if it fits the interior to the same noise as a spline.

A face whose border crosses itself (corners closer together than the mesh can show) lets go of the mesh round its
shortest edges, which the blend beside it takes over. A result stands only if it is one valid closed solid per body,
with the mesh's own openings, and as near the mesh as its noise and facets allow; anything else is declined and the
usual route runs.

Assumes the blends of a noisy mesh are few: a shape that is mostly freeform is a cage's job (`SHARE`). A clean one cut
along its creases (`creasedread`) may be all blends; there, joins that the mesh runs smoothly across are fitted smooth
(`Shell.settle`). Checked against the SO-ARM101 arms and a boxy pod, on jittered copies, three shells of the Ploopy
mouse and, for `_eased`, an Amazing Hand wrist (docs/development-notes/TRUTH-EVALS.md).
"""
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numba as nb
import numpy as np

from . import primitiveread as R
from .creasedread import LOW
from .productfit import _measure, declines
from .selfx import crossing_deeper

SHARE = 0.5               # of the area read as flats and cylinders: under half, the part is a blend with flats on it
ON = 0.004                # mm: an exact border's curve lies this near its surfaces (STEP's own reading tolerance is 0.01)
DRAWN = 0.01               # mm: how near its edges and faces a solid is drawn to be checked
CALM = 30 ** 1.5         # a skin's stiffness against changes in bending, of the points' own density: what is shorter than 2 pi 30^(1/4) = 15 mm is evened out
ACROSS = np.pi * CALM ** (1 / 6)  # mm: half the shortest wave CALM lets through, as far as a ruffled border can shake a skin
GAP = 0.02                # mm: a blend's border may miss its curve by this, the edge's stated tolerance
ROUNDS = 25
SMOOTH = 0.1              # degrees: two faces that meet within this are smooth (Class-A practice, see classa)
WORST = 0.5               # of the worst miss: what is let go in one round, the rest may settle once it has
LEANS = 20.0              # degrees: faces that meet within this (R.LEAN's own) are tried as smooth
SPANS = 120                # knot spans a face's side may have where the mesh is clean: some seconds' fit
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


def _drawn(face, area, blend=False, slack=0.0, stands=None):
    """Whether the face can be drawn: triangulated as finely as the final check does, it covers its area right up to
    its edges and, a blend, does not run through itself, nor `stands` off the mesh or folds between the points it was fitted to.
    Validity alone passes faces the mesher then leaves empty."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    BRepMesh_IncrementalMesh(face, DRAWN, False, 0.1, False)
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
    if abs(np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum() / 2 - area) >= 0.05 * area + slack:
        return False
    if stands is not None and stands(X, T):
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


def _unzigzag(X, move, round_, rounds=20):
    """The line's points that may move evened out without drawing it in (Taubin 1995): plain evening took a border round a
    small boss to half its area, onto the ground it was drawn to stay clear of."""
    X = X.copy()
    for step in (0.5, -0.53) * rounds:
        if round_:
            d = (np.roll(X[:-1], 1, 0) + np.roll(X[:-1], -1, 0)) / 2 - X[:-1]
            X = np.vstack([X[:-1] + step * d, X[:1] + step * d[:1]])
        else:
            X[1:-1] += step * np.where(move[1:-1, None], (X[:-2] + X[2:]) / 2 - X[1:-1], 0)
    return X


def _unhooked(X, h):
    """The line without the hook it may start with, back along the one it leaves: from its end straight to the last point,
    within a net's widest span, that it has gone further round to than a half circle over the same chord, and at least over
    the first facet. The mesh's own facets lead it there, not the surface. h: facet sizes on its two sides."""
    s, far = _arclen(X), np.linalg.norm(X - X[0], axis=1)
    back = np.flatnonzero((s <= min(4 * h.max(), s[-1] / 2)) & ((s > np.pi / 2 * far) | (far < h.min())))
    k = back[-1]
    return np.r_[X[0] + np.linspace(0, 1, k + 1)[:, None] * (X[k] - X[0]), X[k + 1:]] if k > 1 else X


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


class _Lapped(ValueError):
    """A region that laid flat comes down on itself, shapes of their own joined by a neck, or that goes round an opening and
    meets itself, which a face made of its outline would close."""

    def __init__(self, why, whole=False):
        super().__init__(why)
        self.whole = whole                               # cut however small it is


def _handles(F):
    """How many openings the patch goes round and meets itself behind: none where its points, sides and faces count as a disc's
    with holes. A point its border passes twice counts as two."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(F)
    h = np.stack([F, np.roll(F, -1, axis=1)], 2).reshape(-1, 2)
    _, at, uses = np.unique(np.sort(h, axis=1), axis=0, return_inverse=True, return_counts=True)
    by, two = np.argsort(at.ravel(), kind="stable"), uses[at.ravel()] == 2
    i, j = by[two[by]].reshape(-1, 2).T                  # the two half-edges of each inner side, run opposite ways
    nxt = lambda e: e - e % 3 + (e + 1) % 3              # noqa: E731
    fans, fan = connected_components(coo_matrix((np.ones(2 * len(i)), (np.r_[i, nxt(i)], np.r_[nxt(j), j])), shape=(3 * n,) * 2), False)
    rim = np.flatnonzero(~two)
    loops = connected_components(coo_matrix((np.ones(len(rim)), (fan[rim], fan[nxt(rim)])), shape=(fans,) * 2), False)[0] - fans + len(np.unique(fan[rim])) if len(rim) else 0
    return (2 - loops - (fans - len(uses) + n)) // 2


class _Creased(ValueError):
    """A region no single smooth face follows, which of its points it leaves, and whether the net was too coarse for its
    facets: then a smaller region is all it takes."""

    def __init__(self, off, coarse=False):
        super().__init__("a blend with a crease in it")
        self.off, self.coarse = off, coarse


class _Unbuilt(ValueError):
    """Faces of Shell s, regions cs of it, that will not build in one go."""

    def __init__(self, s, cs):
        super().__init__("faces that will not build")
        self.shell, self.regions = s, cs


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
        self.vertex, self.edge, self.blend, self.fit, self.opp = {}, {}, {}, {}, None
        self.begun = None                                # points, regions' fits to them, borders let go and corners: where the same regions' moved points start from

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

    def of(self, s, moved):
        """What Shell s was made of, save what holds one of the points that have `moved` since."""
        new, F = Kept(), moved[s.F].any(1)
        new.opp, new.begun = self.opp, self.begun
        new.vertex = {k: v for k, v in self.vertex.items() if not moved[k[0]]}
        same = np.setdiff1d(np.arange(s.n), s.comp[F])
        ids = {id(s.edge(k)) for c in same for lp in s.loops[c] for k, _ in lp}
        new.edge = {k: e for k, e in self.edge.items() if id(e) in ids}
        for c in same:
            name = s._name(c)
            for had, has in ((self.blend, new.blend), (self.fit, new.fit)):
                if name in had:
                    has[name] = had[name]
        return new


class Shell:
    """The regions, their borders and the edges and faces they become."""

    def __init__(self, W, F, L, P, T, sigma, h, kept, strict=True, skin=None, turn=None, held=None):
        self.W, self.F, self.L, self.P, self.T, self.sigma, self.kept, self.strict = W.copy(), F, L, P, T, sigma, kept, strict
        self.skin, self.turn, self.held = skin, turn, held      # the clean surface the borders of a smooth region follow, the angle of its sharp edges, which points lie on them; or None
        self.C, w, o = W[F].mean(1), np.cross(W[F[:, 1]] - W[F[:, 0]], W[F[:, 2]] - W[F[:, 0]]), kept.opposite(F, len(W))
        self.fa = np.linalg.norm(w, axis=1) / 2
        self.N = w / np.maximum(2 * self.fa, 1e-30)[:, None]
        adj = np.stack([np.arange(len(o)) // 3, o // 3], 1)[np.arange(len(o)) < o]
        self.n, self.comp = R._parts(adj, L[adj[:, 0]] == L[adj[:, 1]], len(F))
        self.label = np.zeros(self.n, int)
        self.label[self.comp] = L
        self.area = np.bincount(self.comp, self.fa)
        self.h = np.bincount(self.comp, self.fa * h) / np.maximum(self.area, 1e-30)       # each region's own facet size
        self.lean, self.fitted, self.guided = {}, {}, set()
        self._borders()
        if skin is not None:                             # a smooth border that closes on itself has no corner where it happens to start
            for key, vs in self.chain.items():
                if vs[0] == vs[-1] and self.soft(key).all():
                    self.W[vs[0]] = skin(_unzigzag(self.W[vs], np.ones(len(vs), bool), True)[:1])[0]
        self._merge()

    def _rounds(self, wave):
        """Where a blend reads as a rolling ball, draw its borders toward the
        contact circles. The shared corners must stay put. Use the first sine
        mode (least bending with pinned ends) to taper the shift to zero there.
        Keep the spline for the residual where those neighbours do not agree
        to GAP on one exact torus.
        """
        for c in np.flatnonzero(self.label < 0):
            # One independent bump for the one new number, the ball radius (R.trusted).
            if self.area[c] < (wave / 2) ** 2 or len(self.loops[c]) != 1:
                continue
            keys = [key for key, _ in self.loops[c][0]]
            labels = [self.label[key[0] if key[1] == c else key[1]] for key in keys]
            if min(labels) < 0:
                continue
            planes = [k for k in sorted(set(labels)) if self.P[k].kind == "plane"]
            cylinders = sorted(set(labels).difference(planes))
            pairs = [(p, a) for p in planes for a in cylinders if 1 - abs(self.P[p].d @ self.P[a].d) < 1e-12]
            if not pairs:
                continue
            inside = np.setdiff1d(self.F[self.comp == c], np.concatenate([self.chain[k] for k in keys]))
            if len(inside) <= 20:                       # as in _solve, too few points clear of the border
                continue
            for p, a in pairs:
                t = R.corner(self.W[inside], self.P[p], self.P[a], 1.5 * self.sigma)
                if t is None:
                    continue
                for key, k in zip(keys, labels):
                    vs, n = self.chain[key], self.P[k]
                    X = self.W[vs]
                    if k == p:
                        D = X - t.c
                        radial = D - (D @ t.d)[:, None] * t.d
                        shift = (t.major / np.maximum(np.linalg.norm(radial, axis=1), 1e-12) - 1)[:, None] * radial
                    elif k == a or (k in cylinders and abs(n.r - t.r) < R.SEE * self.sigma
                                    and abs(n.d @ t.d) < np.sin(np.radians(LEANS))):
                        shift = -((X - t.c) @ n.d)[:, None] * n.d
                    else:
                        continue
                    arc = _arclen(X)
                    if arc[-1] > 0:
                        Y = X + np.sin(np.pi * arc / arc[-1])[:, None] * shift
                        self.W[vs[1:-1]] = n.onto(Y[1:-1])
                        self.guided.add(key)
                break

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
        self.chain, self.loops, self.turns, seen, walked = {}, defaultdict(list), set(), set(), []
        for s in self.own:
            if s in seen:
                continue
            loop, e = [], s
            while e not in seen:
                seen.add(e)
                loop.append(e)
                e = nxt[e]
            m, across = len(loop), [int(comp[self.other[e]]) for e in loop]
            walked.append((int(comp[self.own[s]]), loop, across, {i for i in range(m) if across[i] != across[i - 1] or deg[loop[i][0]] > 2} | self._corners(loop)))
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

    def _corners(self, loop):
        """Where a sharp line of a clean mesh turns as sharply itself: no one curve goes round there."""
        if self.skin is None:
            return set()
        if self.kept.begun:                              # the same as in the fits that are begun from
            return {i for i, e in enumerate(loop) if e in self.kept.begun[3]}
        X = self.W[[a for a, _ in loop]]
        d = np.roll(X, -1, 0) - X
        d /= np.maximum(np.linalg.norm(d, axis=1), 1e-30)[:, None]
        sharp = (self.N[[self.own[e] for e in loop]] * self.N[[self.other[e] for e in loop]]).sum(1) < np.cos(self.turn)
        at = set(np.flatnonzero(sharp & np.roll(sharp, 1) & ((d * np.roll(d, 1, 0)).sum(1) < np.cos(self.turn))).tolist())
        self.turns |= {loop[i] for i in at}
        return at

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
        was = self.kept.begun and self.kept.begun[2]     # the same borders as the fits that are begun from
        for key, vs in self.chain.items():
            a, b, n, h = root(vs[0]), root(vs[-1]), _arclen(self.W[vs])[-1], self.h[list(key[:2])].min()
            if a == b:
                if key in was if was is not None else n < (4 * h if vs[0] != vs[-1] else 2 * h):
                    gone.add(key)
                continue
            if key not in was if was is not None else n > 4 * h or np.linalg.norm(self.W[a] - self.W[b]) > h:
                continue
            ks = [self.P[k] for k in at[vs[0]] | at[vs[-1]] | at[a] | at[b]]

            def off(x):
                return max((abs(float(p.dist(x[None])[0])) for p in ks), default=0.0)

            x = min((self.W[a], self.W[b], (self.W[a] + self.W[b]) / 2), key=off).copy()
            for _ in range(20):
                if off(x) < 1e-9:
                    break
                x = x - np.linalg.pinv(np.array([p.normal(x[None])[0] for p in ks]), rcond=0.02) @ np.array([p.dist(x[None])[0] for p in ks])
            if off(x) < ON and np.linalg.norm(x - self.W[a]) < 2 * h:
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
            move = np.ones(len(X), bool) if self.skin is None else self.soft(key)      # a clean mesh's sharp line is exact
            if self.skin is not None:
                X[1:-1] = _unzigzag(X, move, closed and move.all())[1:-1]
                if move[1:-1].all() and not closed:
                    h = self.h[list(key[:2])]
                    X = _unhooked(_unhooked(X, h)[::-1], h)[::-1]
            for _ in range(10 if self.skin is None else 0):
                Z = X.copy()
                Z[1:-1] = (X[:-2] + X[2:]) / 2
                if ks:
                    Z = self.P[ks[0]].onto(Z)
                Z[0], Z[-1] = X[0], X[-1]
                X = Z
            if self.skin is not None and move.any():
                move = np.ones(len(X), bool) if move[1:-1].all() else move
                X[1:-1] = np.where(move[1:-1, None], self.skin(X[1:-1]), X[1:-1])
        half = len(X) // 2
        X = np.r_[_forward(X[:half + 1]), _forward(X[half:])[1:]] if closed else _forward(X)
        s = _arclen(X)
        t = np.linspace(0, s[-1], int(np.clip(np.ceil(s[-1] * fine / (2 * self.h[list(key[:2])].min())), 4 if closed else 2, 400)) + 1)
        q = np.stack([np.interp(t, s, X[:, k]) for k in range(3)], 1)
        if len(ks) == 1:
            q = self.P[ks[0]].onto(q)
        elif len(ks) == 2:
            q, _ = R.place(self.P, self.T, [tuple(sorted(ks))] * len(q), q, np.inf)
        q[0], q[-1] = X[0], X[-1]
        return q

    def soft(self, key):
        """Where along the chain the mesh runs on smoothly from one region to the other."""
        return np.isfinite(self.leans(key)[:, 0])

    def leans(self, key):
        """The one normal both sides share at each point of the chain, or nan where the mesh turns a corner there: a steep
        one, or along a sharp line of the CAD mesh's own (`held`). The turn alone does not tell: a tight rounding's facets turn as
        much where a skin runs into it."""
        if key not in self.lean:
            vs = np.array(self.chain[key])

            def along(n):
                n = np.vstack([n[:1], n[:-1] + n[1:], n[-1:]])
                for _ in range(3):
                    n[1:-1] = n[:-2] + 2 * n[1:-1] + n[2:]
                return n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]

            N = []
            for c in key[:2]:
                f = np.array([self.own[e] if self.comp[self.own[e]] == c else self.other[e] for e in zip(vs[:-1], vs[1:])])
                N.append(along(self.N[f] * self.fa[f, None]))
            turn = np.arccos(np.clip((N[0] * N[1]).sum(1), -1, 1))
            line = np.zeros(len(vs), bool)
            if self.held is not None:                    # a cut may touch a line with one point: it takes two
                on = self.held[vs[:-1]] & self.held[vs[1:]]
                line = np.r_[on, False] | np.r_[False, on]
            n = N[0] + N[1]
            n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
            n[(turn > np.arccos(R.LEAN)) | (line & (turn > LOW))] = np.nan
            self.lean[key] = n
        return self.lean[key]

    def edge(self, key):
        vs = self.chain[key]
        a, b = (int(self.label[c]) for c in key[:2])
        X, closed = self.ends(key)
        name = (self.root(vs[0]), vs[1], vs[-2], self.root(vs[-1]), len(vs), max(a, -1), max(b, -1), *X[0].round(9), *X[-1].round(9),
                *self.h[list(key[:2])].round(9))         # as fine as the regions beside it now: one kept from a coarser neighbour dented the skin
        if key in self.guided:                            # repairs can change the torus without changing either end
            name += (X[1:-1].tobytes(),)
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

    def calm(self, c):
        """Which of `other_side`'s borders are no sharp line."""
        e = [(self.own[e], self.other[e]) for lp in self.loops[c] for k, _ in lp for e in zip(self.chain[k][:-1], self.chain[k][1:])]
        a, b = np.array(e).T
        return (self.N[a] * self.N[b]).sum(1) > np.cos(self.turn)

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
            # A long guided trim can turn between the usual 24 samples. Resolve it
            # at the spacing of its mesh chain (SO-ARM101 under arm, cylinder end).
            count = max([24] + [len(self.chain[k]) for k, _ in keys if round_ and k in self.guided])
            ts = [np.linspace(*e.range, count) for e, _ in loop]
            X = np.vstack([e.at(t)[::-1 if rev else 1] for (e, rev), t in zip(loop, ts)])
            off = np.abs(s.dist(X)).reshape(-1, count).max(1)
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
                        rims[way > 0] = [(e, rev, uv[count * q:count * q + count][::-1 if rev else 1], ts[q], off[q]) for q, (e, rev) in enumerate(loop)], uv, X[0]
                        continue
                elif abs(uv[-1, 0] - uv[0, 0]) > np.pi:
                    raise ValueError("a full turn with nowhere for its seam")
            area += _shoelace(uv) * (s.r if round_ else 1.0)
            wire = TopoDS_Wire()
            bb.MakeWire(wire)
            for q, (e, rev) in enumerate(loop):
                tol = float(max(1e-5, 1.5 * off[q]))
                if round_:
                    bb.UpdateEdge(e.shape, _pcurve(uv[count * q:count * q + count][::-1 if rev else 1], ts[q]), face, tol)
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
        if area < self.h[c] ** 2:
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

    def _name(self, c):
        return int((self.comp == c).sum()), frozenset(id(self.edge(k)) for lp in self.loops[c] for k, _ in lp)

    def blend(self, c):
        """One spline face over region c."""
        name = self._name(c)
        if name not in self.kept.blend:
            self.kept.blend[name] = self._make_blend(c)
        return self.kept.blend[name]

    def fit(self, cs):
        """The surfaces of regions cs fitted side by side, in processes: the solver holds Python's lock."""
        from .fairfit import _threads
        from .pools import helpers

        jobs = {}
        for c in sorted(cs, key=lambda c: -self.area[c]):
            try:                                         # one whose borders will not build says so again when its face is asked for
                if self._name(c) not in self.kept.blend:
                    jobs[c] = self._job(c)
            except Exception as exc:
                if not declines(exc):
                    raise
        self.fitted = {c: (jobs[c], got) for c, got in zip(jobs, helpers(_solve, [j[0] for j in jobs.values()], _threads()))}

    def _make_blend(self, c):
        if self.skin is not None and _handles(self.F[self.comp == c]):
            raise _Lapped("a blend round an opening", True)
        if c in self.fitted:
            job, got = self.fitted[c]
        else:
            job = self._job(c)
            try:
                got = _solve(*job[0])
            except _Creased as exc:
                got = exc
        if isinstance(got, _Creased):
            got.off = np.flatnonzero(self.comp == c)[got.off]
        if isinstance(got, Exception):
            raise got
        face = self._built(c, *got[:3], *job[1])
        if self.skin is not None:
            self.kept.fit[self._name(c)] = got, job[1]
        return face

    def _built(self, c, poles, knots, uvs, keys, chains):
        """A fitted surface inside its borders, as a face."""
        from OCP.BRep import BRep_Builder
        from OCP.BRepLib import BRepLib
        from OCP.Geom import Geom_BSplineSurface
        from OCP.OCP.collections import Array1_double, Array1_int, Array2_gp_Pnt
        from OCP.ShapeFix import ShapeFix_Face
        from OCP.TopAbs import TopAbs_REVERSED
        from OCP.TopoDS import TopoDS_Face, TopoDS_Wire

        n = poles.shape[:2]
        net = Array2_gp_Pnt(1, n[0], 1, n[1])
        for i in range(n[0]):
            for j in range(n[1]):
                net.SetValue(i + 1, j + 1, _pnt(poles[i, j]))
        ku, kv = (np.unique(k, return_counts=True) for k in knots)
        s = Geom_BSplineSurface(net, _array(Array1_double, ku[0], float), _array(Array1_double, kv[0], float),
                                _array(Array1_int, ku[1], int), _array(Array1_int, kv[1], int), 3, 3)
        bb, face, flat, it = BRep_Builder(), TopoDS_Face(), 0.0, zip(keys, uvs)
        bb.MakeFace(face, s, 1e-7)
        for loop in self.loops[c]:
            wire, Q = TopoDS_Wire(), []
            bb.MakeWire(wire)
            for key, rev in loop:
                (_, t, _, _), q = next(it)
                e = chains[key][0].shape
                if self.strict and _astray(e, face, s, t, q) > self.h[c] / 2:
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
        # flattened near enough to true size: a face half as big again is folded or inside out. A clean mesh knows the size
        # itself, and OpenCascade's integral does not: 123.8 mm^2 for a 109.4 mm^2 strip whose triangles add up right
        slack = 0 if self.skin is None else self.h[c] / 2 * sum(_arclen(e.at(t))[-1] for e, t, _ in chains.values())      # a cut may run half a facet off the mesh's
        near = self.skin is not None or abs(flat) / 1.5 - 0.05 < _area(face) < abs(flat) * 1.5 + 0.05
        if not (_valid(face) and near and _drawn(face, _area(face) if self.skin is None else self.area[c], True, slack, self.skin and (lambda X, T: self._off(X, T, c)))):
            raise ValueError("a blend that folds")
        return face

    def _off(self, X, T, c):
        """Whether region c's face, drawn with points X and triangles T, stands off the clean mesh by more than half a facet, a
        wave the mesh would show, or is turned over on a facet's area or more, which hangs OpenCascade's mesher."""
        import igl

        J = np.flatnonzero(self.comp == c)
        at, F = np.unique(self.F[J], return_inverse=True)
        X = np.vstack([T.mean(1), X])
        d, f = igl.point_mesh_squared_distance(X, self.W[at], F.reshape(-1, 3).astype(np.int64))[:2]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        if np.linalg.norm(n[(n * self.N[J[f[:len(T)]]]).sum(1) < 0], axis=1).sum() / 2 >= self.h[c] ** 2:
            return True
        far = X[np.sqrt(d) > self.h[c] / 2]              # off its own facets, which cut corners: the mesh itself has the say
        return bool(len(far)) and np.linalg.norm(far - self.skin(far), axis=1).max() > self.h[c] / 2

    def _fits(self, order):
        """The fits the faces came from, by region: one kept from an earlier round names its borders by that round's regions."""
        fits = {}
        for c in order:
            if self.label[c] < 0:
                (poles, knots, uvs, state), (keys, chains) = self.kept.fit[self._name(c)]
                was = {id(chains[row[0]][0]): (row, q, chains[row[0]]) for row, q in zip(keys, uvs)}
                now = [(key, *was[id(self.edge(key))]) for lp in self.loops[c] for key, _ in lp]
                fits[c] = ((poles, knots, [q for _, _, q, _ in now], state),
                           ([(key, *row[1:]) for key, row, _, _ in now], {key: ch for key, _, _, ch in now}))
        return fits

    def settle(self, faces, order):
        """The faces fitted again to one normal along every border where they already meet nearly smooth: first the mean of
        the two their own fits came to, which knows the surface better than the facets beside the cut do, each weighed by how
        little it bends there (a point off by as much turns the normal by that much: a rounding's own would shake the skin
        beside it); then, where one
        side could not lean so far, the one that bends more follows the other, no two neighbours at once. Where the mesh will not let either
        (a crease that fades) that stretch is let go."""
        from .fairfit import _threads
        from .pools import helpers

        fits = self._fits(order)
        met, bent, long, at = defaultdict(dict), {}, {}, {}
        for c, (fit, (keys, _)) in fits.items():
            for (key, _, p, _), q in zip(keys, fit[2]):
                met[key][c], bent[key, c] = _normals(*fit[:2], q), max(_bends(*fit[:2], q), 1 / np.linalg.norm(np.ptp(self.W, 0)))
                at[key], long[key] = p, np.linalg.norm(np.gradient(p, axis=0), axis=1)
                other = key[1] if key[0] == c else key[0]
                if self.label[other] >= 0:
                    s = self.P[self.label[other]]
                    J = self.comp == other
                    n = s.normal(p)
                    met[key][other] = n * (np.sign((self.fa[J] * (self.N[J] * s.normal(self.C[J])).sum(1)).sum()) or 1.0)

        stays = {}
        for key, p in at.items():                        # a crease of the mesh's own, however shallow, stays one
            s, own = _arclen(p), _arclen(self.W[self.chain[key]])
            stays[key] = np.interp(s / max(s[-1], 1e-12), own / max(own[-1], 1e-12), ~self.soft(key)) > 0.5

        def turn(key, two=met):
            a, b = (two[key][k] for k in key[:2])
            return np.where(stays[key], 180.0, np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1))))

        def left(key, two=met):                          # mm of a border still to be made smooth
            t = turn(key, two)
            return long[key][(t > SMOOTH) & (t < LEANS)].sum()

        new = {}
        for lead in (False, True, True):
            todo = {c: sum(left(row[0]) for row in keys) for c, (_, (keys, _)) in fits.items()}
            pick, held = [], set()
            for c in sorted((c for c in todo if todo[c] > 0), key=lambda c: len(fits[c][0][3][1])):          # small faces give way
                if not lead or c not in held:
                    pick.append(c)
                    held |= {k for row in fits[c][1][0] if left(row[0]) > 0 for k in row[0][:2]}
            jobs, pick = [], pick[::-1]                      # the largest first, or the last would be waited for alone
            for c in pick:
                (_, knots, uvs, state), (keys, _) = fits[c]
                Ns, off = [], []
                for key, _, p, _ in keys:
                    other, near = key[1] if key[0] == c else key[0], turn(key)
                    n, s = met[key][other], _arclen(p)
                    if not lead:                         # at a corner the borders' own directions fix the normal already
                        n = n if self.label[other] >= 0 else n * (bent[key, c] / bent[key, other]) ** 2 + met[key][c]
                        d = np.gradient(p, axis=0)
                        n = n - (n * d).sum(1)[:, None] * d / np.maximum((d * d).sum(1), 1e-30)[:, None]
                        if self.root(self.chain[key][0]) != self.root(self.chain[key][-1]):
                            near = np.where(np.minimum(s, s[-1] - s) < self.h[c] / 2, 180.0, near)
                    elif bent.get((key, other), 0) > bent[key, c]:
                        near = np.full(len(near), 180.0)
                    Ns.append(n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None])
                    off.append(near)
                jobs.append((knots, state, uvs, np.concatenate([p for _, _, p, _ in keys]), np.concatenate(Ns), np.concatenate(off),
                             self.h[c], 1.5 * self.sigma))
            for c, got in zip(pick, helpers(_refit, jobs, _threads())):
                if isinstance(got, Exception):
                    if not declines(got):
                        raise got
                    continue
                keys = [row[0] for row in fits[c][1][0]]
                two = {key: {**met[key], c: _normals(*got[:2], q)} for key, q in zip(keys, got[2])}
                if not lead or sum(left(key, two) for key in keys) < todo[c]:
                    new[c] = got
                    for key in keys:
                        met[key][c] = two[key][c]
        faces = list(faces)
        for c, got in new.items():
            try:
                faces[order.index(c)] = self._built(c, *got, *fits[c][1])
            except Exception as exc:
                if not declines(exc):
                    raise
        return faces

    def eased(self, order, sag):
        """How far each point of the mesh moves for the skins to run on past the cuts along smooth ground:
        onto the fit that holds such a cut no harder than it needs to (`_ease`). What lies beyond follows, less with the
        distance. `sag`: how far off the facets the surface may be at each. And the fits to go on from (`Kept.begun`)."""
        import scipy.sparse as sp
        from scipy.sparse.linalg import spsolve

        move, times, beyond, eased, begun = np.zeros(self.W.shape), np.zeros(len(self.W)), [], set(), {}
        stay, smooth = np.zeros(len(self.W), bool), {}
        for key, vs in self.chain.items():
            smooth[key] = bool((self.label[list(key[:2])] < 0).all() and self.soft(key).mean() > 0.5)       # one line, one kind
            if not smooth[key]:
                stay[vs] = True
        for c, ((_, t, uvs, state), (keys, chains)) in self._fits(order).items():
            if np.ndim(state[3]):                        # not a plate
                begun[c] = [row[0] for row in keys], t, uvs, state
            cut = [smooth[row[0]] for row in keys]
            if not any(cut):
                continue
            vi, F = np.unique(self.F[self.comp == c], return_inverse=True)
            rim = np.zeros(len(vi), bool)
            for row in keys:
                rim[np.searchsorted(vi, self.chain[row[0]])] = True
            F = F.reshape(-1, 3)
            fair = _ease(t, state, uvs, [row[2] for row in keys], cut, self.h[c], 1.5 * self.sigma,
                         np.r_[sag[vi][~rim], sag[vi][F].mean(1)])
            if fair is None:
                continue
            C, state, uvs, part = fair
            U = state[0]
            eased.add(c)
            begun[c] = [row[0] for row in keys], t, uvs, state
            on = [(vi[~rim], U[:(~rim).sum()], part[:(~rim).sum(), None])]
            for (key, s, _, _), q, free in zip(keys, uvs, cut):
                if free:
                    on.append((np.array(self.chain[key]), np.stack([np.interp(chains[key][1], s, q[:, k]) for k in (0, 1)], 1), 1))
                    beyond.append(sum(key[:2]) - c)
            for vs, q, much in on[len(on[0][0]) == 0:]:
                n = _normals(C, t, q)                    # along the surface a point may lie anywhere
                np.add.at(move, vs, much * n * ((_rows(_basis(t[0], q[:, 0]), _basis(t[1], q[:, 1])) @ C - self.W[vs]) * n).sum(1)[:, None])
                np.add.at(times, vs, 1)
        move /= np.maximum(times, 1)[:, None]
        move[stay] = 0
        for d in set(beyond) - eased:
            vi, F = np.unique(self.F[self.comp == d], return_inverse=True)
            rim = np.zeros(len(vi), bool)
            for lp in self.loops[d]:
                for key, _ in lp:
                    rim[np.searchsorted(vi, self.chain[key])] = True
            if rim.all():
                continue
            A = sp.identity(len(vi), format="csr") - _neighbour_mean(F.reshape(-1, 3), len(vi))
            move[vi[~rim]] = spsolve(A[~rim][:, ~rim].tocsc(), -(A[~rim][:, rim] @ move[vi[rim]])).reshape(-1, 3)
        return move, begun

    def _job(self, c):
        """What `_solve` needs to fit region c, all numbers, and its borders' samples and chains."""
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
                if self.skin is None:
                    t = np.interp(own / max(own[-1], 1e-12), s / max(s[-1], 1e-12), t)
                else:
                    t = t[_abreast(self.W[self.chain[key]], own, e.at(t), s)]
                chains[key] = e, t, idx
                if self.skin is None:                    # a clean mesh lies flat as it is, and its borders' samples slide to their places
                    X[idx] = e.at(t)
        rows = []                                        # samples of each border: (loop's key, t, points, normals or nan)
        for loop in self.loops[c]:
            for key, _ in loop:
                e, _, idx = chains[key]
                t = np.linspace(*e.range, int(np.clip(len(idx), 6, 60 if self.skin is None else 400)))
                p = e.at(t)
                n, k = np.full(p.shape, np.nan), int(self.label[key[1] if key[0] == c else key[0]])
                if k >= 0 and self.skin is None:         # smooth where the blend's own faces along it lean no further than a region's may
                    vs = self.chain[key]
                    f = [self.own[h] if self.comp[self.own[h]] == c else self.other[h] for h in zip(vs[:-1], vs[1:])]
                    if np.median(np.abs((self.N[f] * self.P[k].normal(self.C[f])).sum(1))) > R.LEAN:
                        n = self.P[k].normal(p)
                rows.append((key, t, p, n))
        clean = None
        if self.skin is not None:                        # facing as the mesh does round each face: a CAD mesh has stray slivers back to front
            round_ = np.zeros(X0.shape)
            np.add.at(round_, F, (self.fa[J, None] * self.N[J])[:, None])
            clean = self.skin(X0[F].mean(1)), self.fa[J], round_[F].sum(1)
        start = None
        if self.kept.begun and c in self.kept.begun[1]:
            keys, knots, uvs, (V, Y, share, soft, face) = self.kept.begun[1][c]
            uvs, beside = dict(zip(keys, uvs)), cKDTree(Y)   # a border too short to have been one starts from the points beside it
            uvs = [uvs[key] if len(uvs.get(key, ())) == len(p) else V[beside.query(p)[1]] for key, _, p, _ in rows]
            by, rim = (self.W - self.kept.begun[0])[vi], np.isin(np.arange(len(vi)), np.concatenate([ch[2] for ch in chains.values()]))
            start = knots, uvs, (V, Y + np.r_[by[~rim], by[F].mean(1)], share, soft, face)
        return (X, X0, F, [(*chains[key][1:], t, p, n) for key, t, p, n in rows], self.h[c], 1.5 * self.sigma, clean, start), (rows, chains)


# ---- blends ------------------------------------------------------------------------------------------------------

def _neighbour_mean(F, n):
    import scipy.sparse as sp

    e = R._edges_of(F)
    e = np.r_[e, e[:, ::-1]]
    B = sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return sp.diags(1 / np.maximum(np.asarray(B.sum(1)).ravel(), 1)) @ B


def _abreast(A, a, B, b):
    """For each point of the line A the one of B beside it, in order: where only part of a line was straightened, equal
    shares of the length drift off by more than a narrow strip is wide. Lengths a and b so far tell passes apart."""
    from scipy.spatial.distance import cdist

    near = np.maximum.accumulate((cdist(A, B, "sqeuclidean") + (0.1 * (a[:, None] / max(a[-1], 1e-12) * b[-1] - b)) ** 2).argmin(1))
    near[0], near[-1] = 0, len(B) - 1
    return near


def _solve(X, X0, F, borders, h, aim, clean, start=None):
    """A region's spline surface, from its mesh (X with the border points on their curves, X0 as they were), its borders
    (their points' parameters and numbers, then samples: parameter, point, normal) and, where the mesh is clean, the middles,
    areas and normals of its faces: (poles, knots, each border's samples in the plane). `start`: a fit to nearly the same."""
    from scipy.spatial import cKDTree

    if start and (got := _again(*start, [q[3] for q in borders], h, aim)):
        return got
    X, rim = X.copy(), np.zeros(len(X), bool)
    rim[np.concatenate([q[1] for q in borders])] = True
    near = _neighbour_mean(F, len(X))
    for _ in range(0 if clean else 8):
        X[~rim] = 0.5 * X[~rim] + 0.5 * (near @ X)[~rim]
    uv = _flatten(X, F)
    if clean and clean[1][_overlaps(uv, F)].sum() > h * h:
        raise _Lapped("a blend that does not lie flat")
    area = 0.5 * np.linalg.norm(np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]), axis=1).sum()
    Ub = np.concatenate([np.stack([np.interp(t, t0, uv[idx, k]) for k in (0, 1)], 1) for t0, idx, t, _, _ in borders])
    Yb, Nb = (np.concatenate([q[k] for q in borders]) for k in (3, 4))
    Nb = _agreeing(Ub, Yb, Nb, h)
    # the mesh speaks for the inside; near the border it still zigzags across the curve
    use, share = ~rim, None
    if clean:                                            # a clean one speaks right up to it, between its points too
        U, Y = np.r_[uv[use], uv[F].mean(1)], np.r_[X0[use], clean[0]]
        share = clean[1] / 2                             # each speaks for the area round it: the facets are finer where it bends
        share = np.r_[np.bincount(F.ravel(), np.repeat(share / 3, 3), len(X))[use], share]
    else:
        if use.any():
            use &= cKDTree(X[rim]).query(X0)[0] > 1.5 * h
        U, Y = (uv[use], X0[use]) if use.sum() > 20 else (np.r_[uv, uv[F].mean(1)], np.r_[X, X[F].mean(1)])
    try:
        poles, knots, Ub, (V, soft) = _fit(U, Y, Ub, Yb, Nb, uv, X, area, h, aim, share=share, face=clean and clean[2])
    except _Creased as exc:
        off = np.zeros(len(X), bool)
        if clean:
            k = use.sum()
            off[np.flatnonzero(use)[exc.off[:k]]] = True
            off[F[exc.off[k:]]] = True
            for _ in range(2):                           # as far as the fit's own reach round them
                off[np.unique(F[off[F].any(1)])] = True
        exc.off = off[F].all(1)
        raise
    return poles, knots, np.split(Ub, np.cumsum([len(q[2]) for q in borders])[:-1]), (V, Y, share, soft, clean and clean[2])


def _border(F):
    """A patch's directed border edges."""
    e = F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    n = F.max() + 1
    return e[~np.isin(e[:, 0] * n + e[:, 1], e[:, 1] * n + e[:, 0])]


def _overlaps(uv, F):
    """The faces of a flat patch that lie over another part of it: its border winds round them twice."""
    e, c, out = _border(F), uv[F].mean(1), np.zeros(len(F), bool)
    for k in range(0, len(F), 2000):
        a, b = uv[e[:, 0]] - c[k:k + 2000, None], uv[e[:, 1]] - c[k:k + 2000, None]
        out[k:k + 2000] = np.arctan2(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0], (a * b).sum(-1)).sum(1) > 3 * np.pi
    return out


def _spans(X, F):
    """Triangles from each border edge of a patch across the gap beside it, to the nearest border point that faces it: a sheet
    over its slots."""
    e = _border(F)
    n = F.max() + 1
    f = F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    own = np.flatnonzero(np.isin(f[:, 0] * n + f[:, 1], e[:, 0] * n + e[:, 1])) // 3
    T = X[F[own]]
    out = np.cross(X[e[:, 1]] - X[e[:, 0]], np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]))
    out /= np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]
    mid, made = X[e].mean(1), []
    for k in range(len(e)):
        d = X[e[:, 0]] - mid[k]
        r = np.linalg.norm(d, axis=1)
        far = np.where((d @ out[k] > 0.5 * r) & (out @ out[k] < 0) & ~np.isin(e[:, 0], e[k]), r, np.inf)     # within 60 degrees of straight across
        j = far.argmin()
        if np.isfinite(far[j]):
            made.append([e[k, 1], e[k, 0], e[j, 0]])
    return np.array(made, np.int64).reshape(-1, 3)


def _flatten(X, F, rounds=30):
    """The patch laid flat with its lengths kept as near as its shape allows: as rigid as possible (Liu et al. 2008)
    from the conformal map; long side along u, normals up. Where two arms of a curved patch, either side of a slot, would come
    down on each other, the slot is laid as part of it, so that it stays open."""
    import igl

    rim = np.asarray(igl.boundary_loop(F))
    d = np.linalg.norm(X[rim] - X[rim[0]], axis=1)
    r = igl.lscm(X, F, np.array([rim[0], rim[int(d.argmax())]]), np.array([[0.0, 0.0], [d.max(), 0.0]]))
    uv = np.nan_to_num(np.asarray(r[1] if isinstance(r[0], (bool, np.bool_)) else r[0]).reshape(-1, 2))

    def up(uv):
        a, b = uv[F[:, 1]] - uv[F[:, 0]], uv[F[:, 2]] - uv[F[:, 0]]
        return uv if (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() > 0 else uv * [1, -1]

    uv = _rigid(X, F, up(uv), rounds)
    over = int(_overlaps(up(uv), F).sum())
    if over:                                             # they come apart slowly: as long as they do
        G = np.r_[F, _spans(X, F)]
        for _ in range(8):
            held = _rigid(X, G, up(uv), rounds)
            left = int(_overlaps(up(held), F).sum())
            if left >= over:
                break
            uv, over = held, left
            if not over:
                break
    return up(uv @ np.linalg.eigh(np.cov(uv.T))[1][:, ::-1])


def _rigid(X, F, uv, rounds):
    """The flat patch uv moved until each triangle keeps its shape in X as near as its neighbours let it."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as sl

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
    return uv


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


def _banded(K, r):
    """K x = r for a spline surface's K: symmetric, and banded by its short side's poles (four times faster than a
    general sparse solver on the mouse shell's faces)."""
    from scipy.linalg import solveh_banded

    K = K.tocoo()
    low = K.row >= K.col
    i, j = K.row[low] - K.col[low], K.col[low]
    n, m = K.shape[0], int(i.max()) + 1
    return solveh_banded(np.bincount(i * n + j, K.data[low], n * m).reshape(m, n), r, lower=True, check_finite=False)


def _slid(V, Y, C, at, h, lo, hi):
    """Points Y's places V on the surface moved to where it comes nearest them, by up to h."""
    for _ in range(2):
        d, u, v = Y - at(V) @ C, at(V, du=True) @ C, at(V, dv=True) @ C
        a, c, e, x, y = (u * u).sum(1), (v * v).sum(1), (u * v).sum(1), (d * u).sum(1), (d * v).sum(1)
        step = np.stack([c * x - e * y, a * y - e * x], 1) / np.maximum(a * c - e * e, 1e-9)[:, None]
        V = np.clip(V + step * np.minimum(1, h / np.maximum(np.linalg.norm(step, axis=1), 1e-12))[:, None], lo, hi)
    return V


def _stiff(t, by=None):
    """The thin plate's energy, its bending, on a net of evenly spaced knots t; or with a weight `by` for each pole, that of the
    change in bending: a plate pulls every curved skin flat between the points that hold it, and wavy where they do."""
    import scipy.sparse as sp
    from math import comb

    n, o = [len(k) - 4 for k in t], 2 if by is None else 3
    D = [[sp.csr_matrix(np.diff(np.eye(k), i, axis=0)) for i in range(o + 1)] for k in n]
    g, E = [k[4] - k[3] for k in t], 0
    for a in range(o + 1):
        K = sp.kron(D[0][a], D[1][o - a])
        w = comb(o, a) * g[0] ** (1 - 2 * a) * g[1] ** (1 - 2 * (o - a))
        if by is not None:                               # the mean of the poles each difference is taken over
            w = sp.diags(w * 2.0 ** -o * (sp.kron(abs(D[0][a]), abs(D[1][o - a])) @ by.ravel()))
        E = E + (w * (K.T @ K) if by is None else K.T @ w @ K)
    return E


def _calm(t, soft, dens, h):
    """The energy of a skin as stiff as `soft` says at each pole against changes in bending; and as a plate against waves
    shorter than two facets, h, which the points cannot tell of: let go of the first it would fold there."""
    return _stiff(t, soft) + dens * (h / np.pi) ** 4 * _stiff(t)


def _graded(soft, n):
    """Nowhere more than one step stiffer than at the next pole: a tight spot beside stiff ones cannot bend to what it needs."""
    from scipy.ndimage import minimum_filter

    while ((new := np.minimum(soft, 6 ** 1.5 * minimum_filter(soft.reshape(n), 3).ravel())) < soft).any():
        soft = new
    return soft


def _normals(poles, t, q):
    C = poles.reshape(-1, 3)
    u, v = (_rows(_basis(t[0], q[:, 0], k == 0), _basis(t[1], q[:, 1], k == 1)) @ C for k in (0, 1))
    n = np.cross(u, v)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]


def _bends(poles, t, q):
    """How sharply a spline surface bends at the points q, 1/mm: RMS of the normal's turn over the way, in u and in v."""
    C, n = poles.reshape(-1, 3), _normals(poles, t, q)

    def at(q):
        return _rows(_basis(t[0], q[:, 0]), _basis(t[1], q[:, 1])) @ C

    p, turn = at(q), []
    for i, k in enumerate(t):
        step = np.zeros(2)
        step[i] = (k[4] - k[3]) / 10
        near = np.where(q + step > [k[-1] for k in t], q - step, q + step)
        turn.append(np.linalg.norm(_normals(poles, t, near) - n, axis=1) / np.maximum(np.linalg.norm(at(near) - p, axis=1), 1e-12))
    return float(np.sqrt((np.max(turn, axis=0) ** 2).mean()))


def _refit(t, state, uvs, Yb, N, turn, h, aim):
    """`_fit`'s surface once more, square to the normals N at the border points where the faces met within LEANS: (poles,
    knots, each border's samples), to the same `aim` and GAP and within SMOOTH; on the same net, then one twice as fine."""
    import scipy.sparse as sp
    from scipy.interpolate import RectBivariateSpline
    from scipy.spatial import cKDTree

    V0, Y, share, soft, face = state
    knots, by = t, np.ndim(soft) and RectBivariateSpline(*(np.arange(len(k) - 4) for k in t), soft.reshape(len(t[0]) - 4, -1), kx=1, ky=1)
    part, area, three = share / share.mean(), share.sum(), sp.identity(3)
    dens, hold = area / len(Y), 400 * area / len(Yb)
    square = hold * (GAP / 3 / np.tan(np.radians(SMOOTH / 2))) ** 2            # half of SMOOTH weighs as much as a third of GAP
    lo, hi = (np.array([k[i] for k in t]) for i in (0, -1))
    fine = [np.r_[[k[0]] * 3, np.linspace(k[0], k[-1], 2 * (len(k) - 7) + 1), [k[-1]] * 3] for k in t]
    near, on = turn < LEANS, turn < LEANS
    for k in range(8):
        if not on.any():
            break
        t = t if k == 0 or len(max(fine, key=len)) >= SPANS + 7 else fine
        Nb = sp.csr_matrix(N[on])

        def at(q, du=False, dv=False, t=t):
            return _rows(_basis(t[0], q[:, 0], du), _basis(t[1], q[:, 1], dv))

        E = _calm(t, by(*(np.linspace(0, len(k) - 5, len(q) - 4) for k, q in zip(knots, t))).ravel(), dens, h) if by else soft * _stiff(t)
        V, Vb = V0, np.concatenate(uvs)
        for i in range(6):
            A, B = at(V), at(Vb)
            K = dens * (A.T.multiply(part).tocsr() @ A) + hold * (B.T @ B) + E + 1e-9 * dens * sp.identity(B.shape[1])
            r = dens * (A.T.multiply(part).tocsr() @ Y) + hold * (B.T @ Yb)
            S = [_rows(at(Vb[on], du=q == 0, dv=q == 1), Nb) for q in (0, 1)]
            C = _banded(sp.kron(K, three) + square * sum(q.T @ q for q in S), r.ravel()).reshape(-1, 3)
            V, Vb = _slid(V, Y, C, at, h, lo, hi), _slid(Vb, Yb, C, at, h, lo, hi)
            off, gap = Y - at(V) @ C, np.linalg.norm(at(Vb) @ C - Yb, axis=1)
            miss = np.degrees(np.arccos(np.clip((_normals(C, t, Vb) * N).sum(1), -1, 1)))
            over = (_normals(C, t, V[-len(face):]) * face).sum(1) < 0            # folded, as in `_fit`
            if i and np.sqrt((part * (off ** 2).sum(1)).mean()) < aim and gap.max() < GAP and share[-len(face):][over].sum() < h * h and miss[on].max() < SMOOTH / 2 and miss[near].max() < LEANS:
                return C.reshape(len(t[0]) - 4, -1, 3), t, np.split(Vb, np.cumsum([len(q) for q in uvs])[:-1])
        if k:                                            # let go where it leans least well, a knot span either way
            bad = Yb[on & (miss > max(SMOOTH / 2, WORST * miss[on].max()))]
            if len(bad):
                on &= cKDTree(bad).query(Yb)[0] > h / 2
    raise _Creased(np.zeros(0, bool))


def _let(t, state, U, Yb, hold, h, reach, cut):
    """A skin on the net t to its state's points and its borders' Yb, each held by `hold`: as stiff as the state says, less round
    where it misses by more than `reach`, squared, or a border that is no `cut` by more than GAP: (poles, state, U)."""
    import scipy.sparse as sp

    V, Y, share, soft, face = state
    n, lo, hi = [len(k) - 4 for k in t], *(np.array([k[i] for k in t]) for i in (0, -1))
    part, dens = share / share.mean(), share.sum() / len(Y)

    def at(q, du=False, dv=False):
        return _rows(_basis(t[0], q[:, 0], du), _basis(t[1], q[:, 1], dv))

    for i in range(20):
        A, B = at(V), at(U)
        Aw, Bw = A.T.multiply(part).tocsr(), B.T.multiply(hold).tocsr()
        C = _banded(dens * (Aw @ A) + Bw @ B + _calm(t, soft, dens, h) + 1e-9 * dens * sp.identity(n[0] * n[1]), dens * (Aw @ Y) + Bw @ Yb)
        V, U = _slid(V, Y, C, at, h, lo, hi), _slid(U, Yb, C, at, h, lo, hi)
        if i:
            T = at(V).T.multiply(part).tocsr()
            bad = T @ (((Y - at(V) @ C) ** 2).sum(1) - reach) > 0
            bad |= at(U).T @ (~cut & (np.linalg.norm(at(U) @ C - Yb, axis=1) > GAP)).astype(float) > 0
            if not bad.any():
                break
            soft = _graded(np.where(bad & (soft > CALM * dens / 6 ** 9), soft / 6 ** 1.5, soft), n)
    return C, (V, Y, share, soft, face), U


def _ease(t, state, uvs, P, cut, h, aim, sag):
    """`_fit`'s skin once more on the same net, its borders' samples P held only where that is no `cut`: (poles, the state it
    ends in, its borders' samples, how much of each point's move to take: less and less to ACROSS from the cuts), or None where
    it has nothing to run on from, all of it that near to them. Stiff again beside them, it lets go where it misses by more than
    `aim` and what the facets there `sag`: ten of them that all lean the wrong way are not a form."""
    from scipy.spatial import cKDTree

    V, Y, share, soft, face = state
    n, area, U, Yb = [len(k) - 4 for k in t], share.sum(), np.concatenate(uvs), np.concatenate(P)
    cut = np.repeat(cut, [len(q) for q in uvs])
    hold = np.where(cut, 1, 20) * 20 * area / len(Yb)    # an edge as in `_fit`; a cut a twentieth: any less gains nothing (checked down to one mesh point's)
    mid = np.stack(np.meshgrid(*[np.convolve(k[1:-1], np.ones(3) / 3, "valid") for k in t], indexing="ij"), 2).reshape(-1, 2)
    if (away := cKDTree(U[cut]).query(V)[0] / ACROSS).max() < 1:
        return None
    soft = np.where(cKDTree(U[cut]).query(mid)[0] < ACROSS, CALM * area / len(Y), np.broadcast_to(soft, n[0] * n[1]))
    C, state, U = _let(t, (V, Y, share, soft, face), U, Yb, hold, h, aim ** 2 + sag ** 2, cut)
    return C, state, np.split(U, np.cumsum([len(q) for q in uvs])[:-1]), (1 + np.cos(np.pi * np.minimum(away, 1))) / 2


def _again(t, uvs, state, P, h, aim):
    """`_solve`'s answer from a fit to nearly the same points and borders, on its net and as stiff; or None where that will not
    do. Begun anew it came out otherwise far from anything that had moved: on a net half as fine in one of the Ploopy mouse's
    flanks, whose reflections had been the calmer for it."""
    U, Yb = np.concatenate(uvs), np.concatenate(P)
    C, state, U = _let(t, state, U, Yb, 400 * state[2].sum() / len(Yb), h, aim ** 2, np.zeros(len(U), bool))
    V, Y, share, _, face = state
    A, B = (_rows(_basis(t[0], q[:, 0]), _basis(t[1], q[:, 1])) for q in (V, U))
    over = (_normals(C, t, V[-len(face):]) * face).sum(1) < 0
    if not ((share * ((Y - A @ C) ** 2).sum(1)).sum() < aim ** 2 * share.sum() and np.linalg.norm(B @ C - Yb, axis=1).max() < GAP
            and share[-len(face):][over].sum() < h * h):
        return None
    return C.reshape(len(t[0]) - 4, -1, 3), t, np.split(U, np.cumsum([len(q) for q in P])[:-1]), state


def _fit(*job, share=None, face=None):
    """`_laid`, on a clean mesh by the change in bending first: it leaves a skin's reflections smooth. A narrow blend that runs
    round corners too short for it takes the plate; so does one whose equations it leaves too near singular."""
    if share is not None:
        try:
            return _laid(*job, share, face, calm=True)
        except (ValueError, np.linalg.LinAlgError):
            pass
    return _laid(*job, share, face)


def _laid(U, Y, Ub, Yb, Nb, uv, X, area, h, aim, share=None, face=None, calm=False):
    """The stiffest bicubic spline surface over the flat patch that comes within `aim` (RMS, off the surface: a point
    may slide along it) of the mesh's points and GAP of its borders: (poles, (knots u, knots v)). Knot spans from four
    facets down to one; a region that still will not go has a crease in it and is refused. The patch's own points X, where it
    was laid flat from, count for LAID of the mesh's: beside the border, where the mesh says nothing, they stop the
    surface folding. `calm`: stiff against changes in bending, and let go only round a miss (`_calm`, `_graded`): one
    stiffness for all had left waves the whole length of the Ploopy mouse's flanks. Tried and worse: pulling harder each round
    at the border points that miss (Hestenes 1969); one crooked corner then shook the whole skin off, or back onto the plate,
    on 8 of the 24 biggest fits of its button cover, where this leaves 1."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as sl

    lo, hi = uv.min(0), uv.max(0)
    pad = 0.02 * (hi - lo).max() + 1e-3
    lo, hi = lo - pad, hi + pad
    slide, dens, hold, smooth = share is not None, area / len(U), 400 * area / len(Ub), np.isfinite(Nb[:, 0])     # a border point counts 20 times its share
    three, part = sp.identity(3), np.ones(len(U)) if share is None else share / share.mean()
    m = None
    for span in (4 * h, 2 * h, h, h / 2)[:4 if slide else 3]:       # a clean mesh's facets, read at their middles too, carry half their size
        m, was = [int(np.clip(np.ceil((hi[i] - lo[i]) / span), 2, SPANS if slide else 60)) for i in (0, 1)], m
        if slide and m == was:
            break
        t = [np.r_[[lo[i]] * 3, np.linspace(lo[i], hi[i], m[i] + 1), [hi[i]] * 3] for i in (0, 1)]
        n = [len(k) - 4 for k in t]

        def at(q, du=False, dv=False):
            return _rows(_basis(t[0], q[:, 0], du), _basis(t[1], q[:, 1], dv))

        plate = _stiff(t)
        Z, w0 = at(uv), LAID * area / len(uv)
        if slide:                                        # the mesh alone first: the samples start on its zigzag, and pinned there would crumple the surface
            A = at(U)
            At = A.T.multiply(part).tocsr()
            C = _banded(dens * (At @ A + 30 * plate) + w0 * (Z.T @ Z) + 1e-9 * dens * sp.identity(n[0] * n[1]), dens * (At @ Y) + w0 * (Z.T @ X))
            Ub = _slid(_slid(Ub, Yb, C, at, h, lo, hi), Yb, C, at, h, lo, hi)
        B = at(Ub)
        H, b, tilt = hold * (B.T @ B) + w0 * (Z.T @ Z) + 1e-9 * dens * sp.identity(n[0] * n[1]), hold * (B.T @ Yb) + w0 * (Z.T @ X), None
        if smooth.any():
            N = sp.csr_matrix(Nb[smooth])
            tilt = sum(K.T @ K for K in (_rows(at(Ub[smooth], du=True), N), _rows(at(Ub[smooth], dv=True), N))) * hold * h ** 2
        soft, V, Vb, missed = 30 * dens, U.copy(), Ub, []
        E = soft * plate
        if calm:                                         # as stiff over the same length, 2 pi 30^(1/4) = 15 mm
            soft = np.full(n[0] * n[1], CALM * dens)
            E = _calm(t, soft, dens, h)
        for i in range(20):
            A = at(V)
            At = A.T if share is None else A.T.multiply(part).tocsr()
            K, r = dens * (At @ A) + H + E, dens * (At @ Y) + b
            if tilt is not None:                         # the three coordinates together: too wide a band
                C = sl.spsolve((sp.kron(K, three) + tilt).tocsc(), r.ravel()).reshape(-1, 3)
            else:
                C = _banded(K, r) if slide else sl.spsolve(K.tocsc(), r)
            d, u, v = Y - A @ C, at(V, du=True) @ C, at(V, dv=True) @ C
            a, c, e, x, y = (u * u).sum(1), (v * v).sum(1), (u * v).sum(1), (d * u).sum(1), (d * v).sum(1)
            step = np.stack([c * x - e * y, a * y - e * x], 1) / np.maximum(a * c - e * e, 1e-9)[:, None]
            V = np.clip(V + step * np.minimum(1, h / np.maximum(np.linalg.norm(step, axis=1), 1e-12))[:, None], lo, hi)
            w = np.cross(u, v)
            off = (d * w).sum(1) / np.maximum(np.linalg.norm(w, axis=1), 1e-12)
            if slide and i:                              # what has settled lies square off the surface; what is beside it is not on it
                off = np.linalg.norm(d, axis=1)
            gap = np.linalg.norm(B @ C - Yb, axis=1)
            if slide:                                    # a border point too: only its distance off the surface is a miss
                Vb = _slid(Vb, Yb, C, at, h, lo, hi)
                B = at(Vb)
                gap = np.linalg.norm(B @ C - Yb, axis=1)
                H, b = hold * (B.T @ B) + w0 * (Z.T @ Z) + 1e-9 * dens * sp.identity(n[0] * n[1]), hold * (B.T @ Yb) + w0 * (Z.T @ X)
            miss = max(np.sqrt((part * off ** 2).mean()) / aim, gap.max() / GAP)
            if not np.isfinite(miss):
                raise ValueError("a blend with no area")
            over = np.zeros(len(off), bool)
            if slide:                                    # near everywhere and folded: it must face the way the mesh does
                over[-len(face):] = (w[-len(face):] * face).sum(1) < 0
            if i and miss < 1 and part[over].sum() * dens < h * h:
                return C.reshape(*n, 3), t, Vb, (V, soft)
            missed.append(miss)
            if i > 5 and miss > 0.95 * missed[-4]:       # three more rounds have not brought it nearer
                break
            if calm and i:                               # let go only where it misses: one tight spot does not ripple the whole skin
                touch = A.T.multiply(part).tocsr()
                bad = touch @ off ** 2 > aim ** 2 * (touch @ np.ones(len(off)))
                bad |= touch @ over.astype(float) > 0
                bad |= B.T @ (gap > GAP).astype(float) > 0
                soft = _graded(np.where(bad & (soft > CALM * dens / 6 ** 9), soft / 6 ** 1.5, soft), n)
                E = _calm(t, soft, dens, h)
            elif 0 < i < 6:
                soft /= 6
                E = soft * plate
    raise _Creased((np.abs(off) > 3 * aim) | over, slide and max(hi - lo) > SPANS * h / 2)



# ---- the whole ---------------------------------------------------------------------------------------------------

def _half(s, c, turn=True):
    """The faces of one half of region c: where it turns, past what one surface leans within itself, the side of the
    turn (a crease in it then becomes a border); else across its long side."""
    J = np.flatnonzero(s.comp == c)
    X, w = s.C[J] - np.average(s.C[J], axis=0, weights=s.fa[J]), s.fa[J]
    if turn:
        n, A = len(J), _beside(s, J)
        N = s.N[J] * w[:, None]
        for _ in range(4):                               # as far as two facets' lengths: past the mesh's own scatter, short of a blend
            N = A @ N
        N /= np.maximum(np.linalg.norm(N, axis=1), 1e-30)[:, None]
        d = N - np.average(N, axis=0, weights=w)
        side = _even(s, J, A, d @ np.linalg.eigh((d * w[:, None]).T @ d)[1][:, 2] > 0)
        if 0 < side.sum() < n:
            m = [np.average(N[q], axis=0, weights=w[q]) for q in (side, ~side)]
            if m[0] @ m[1] < R.LEAN * np.linalg.norm(m[0]) * np.linalg.norm(m[1]):
                return J[side]
    side = X @ np.linalg.eigh(X.T @ X)[1][:, 2] > 0
    if s.skin is not None:
        even = _even(s, J, _beside(s, J), side)
        side = even if 0 < even.sum() < len(J) else side
    return J[side]


def _neck(s, c):
    """The faces of region c on one side of its narrowest neck: of the lines across its slowest wave (Cheeger's bound), the one
    shortest for the area it cuts off."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as sl

    J = np.flatnonzero(s.comp == c)
    A = (_beside(s, J) - sp.identity(len(J))).tocoo()
    f, T = J[A.row], s.W[s.F]
    ends = np.linalg.norm(np.roll(T, -1, 1) - T, axis=2)
    at = np.full(len(s.comp), -1)
    at[J] = np.arange(len(J))
    k = at[(s.kept.opp.reshape(-1, 3)[f] // 3)] == A.col[:, None]
    w = (ends[f] * k).sum(1)
    G = sp.csr_matrix((w, (A.row, A.col)), shape=A.shape)
    G = (G + G.T) / 2
    M, L = s.fa[J], sp.diags(np.asarray(G.sum(1)).ravel()) - G
    y = sl.eigsh(L.tocsc(), 2, M=sp.diags(M).tocsc(), sigma=-1e-6 * L.diagonal().max() / M.max(), v0=np.ones(len(J)))[1][:, 1]
    o = np.argsort(y)
    r = np.empty(len(o), int)
    r[o] = np.arange(len(o))
    G = G.tocoo()
    lo, hi = np.minimum(r[G.row], r[G.col]), np.maximum(r[G.row], r[G.col])
    across = np.cumsum(np.bincount(lo, G.data, len(o)) - np.bincount(hi, G.data, len(o)))[:-1] / 2     # each side is there twice
    a = np.cumsum(M[o])
    k = (across / np.minimum(a, a[-1] - a)[:-1]).argmin()
    return J[o[:k + 1]]


def _beside(s, J):
    """Which of faces J share a side, each its own neighbour too."""
    import scipy.sparse as sp

    at, n = np.full(len(s.comp), -1), len(J)
    at[J] = np.arange(n)
    i, j = np.repeat(np.arange(n), 3), at[(s.kept.opp.reshape(-1, 3)[J] // 3).ravel()]
    return sp.csr_matrix((np.ones((j >= 0).sum()), (i[j >= 0], j[j >= 0])), shape=(n, n)) + sp.identity(n)


def _even(s, J, A, side):
    """A cut of the faces J of one region (True on one side) made to run even, and to leave no crumbs."""
    for _ in range(4):
        side = A @ np.where(side, 1.0, -1.0) > 0
    k, comp = R._parts(np.stack(A.nonzero(), 1), np.equal(*(side[q] for q in A.nonzero())), len(J))
    return side ^ (np.bincount(comp, s.fa[J], k)[comp] < 4 * s.h[s.comp[J[0]]] ** 2)


def _let_go(L, s, J):
    """Faces J to the blend next to them, or a new one where there is none."""
    from scipy.spatial import cKDTree

    b = np.setdiff1d(np.flatnonzero(L < 0), J)
    d, i = cKDTree(s.C[b]).query(s.C[J]) if len(b) else (np.full(len(J), np.inf), None)
    near = d < 2 * s.h[s.comp[J]]
    L[J] = L.min(initial=0) - 1
    if near.any():
        L[J[near]] = L[b[i[near]]]


def _joined(L, s, c, failed):
    """Region c given to the blend it shares most border with, if there is one: across a sharp line only where there is no other way,
    and not to one that it makes a region with that has failed already."""
    beside = L[s.other_side(c)]
    if s.skin is not None:
        calm = s.calm(c)
        beside = beside[calm] if (beside[calm] < 0).any() else beside
    k, n = np.unique(beside[beside < 0], return_counts=True)
    for to in k[np.argsort(-n, kind="stable")]:
        if np.flatnonzero((L == to) | (s.comp == c)).tobytes() not in failed:
            L[s.comp == c] = to
            return True
    return False


def faces(got, progress=None, kept=None):
    """Every region of `primitiveread.read`'s result as a face, letting go round what does not build: (Shell, the
    closed OpenCascade shell), or a ValueError. `kept`: what the last build left to use again; then no repairs, the
    error says which faces are to blame."""
    from scipy.spatial import cKDTree

    W, F, L, P, T, sigma, h = (got[k] for k in ("points", "faces", "labels", "surfaces", "tangent", "sigma", "h"))
    once = kept is not None
    L, kept, tree = L.copy() if got.get("skin") else np.where(L < 0, -1, L), kept or Kept(), cKDTree(W[F].mean(1))
    failed = set()
    for rd in range(ROUNDS):
        s = Shell(W, F, L, P, T, sigma, h, kept, rd < ROUNDS // 5, got.get("skin"), got.get("turn"), got.get("held"))      # a spur never splits clean: its 2-D curve goes in the file
        for _ in range(12):                              # a blend round a rim does not lie flat: halves, told apart by label (a smooth region is tried with its holes)
            ringed = [c for c in range(s.n) if s.label[c] < 0 and len(s.loops[c]) > 1 and s.skin is None]
            if not ringed:
                break
            for c in ringed:
                L[_half(s, c, False)] = L.min() - 1
            s = Shell(W, F, L, P, T, sigma, h, kept, rd < ROUNDS // 5, got.get("skin"), got.get("turn"), got.get("held"))
        if s.skin is None and not once:
            s._rounds(got["wavelength"])
        out, fail, order, spots, coarse, lapped = [], [], [], {}, {}, {}
        for exact in (True, False):
            if not exact and fail:
                break
            if not exact and s.skin is not None:
                s.fit([c for c in range(s.n) if s.label[c] < 0 and s.loops[c]])
            for c in range(s.n):
                if (s.label[c] >= 0) == exact and s.loops[c]:
                    try:
                        out.append(s.face(c) if exact else s.blend(c))
                        order.append(c)
                    except Exception as exc:
                        if not declines(exc):
                            raise
                        fail.append(c)
                        if isinstance(exc, _Lapped):
                            lapped[c] = exc.whole
                        spots[c], coarse[c] = getattr(exc, "off", []), getattr(exc, "coarse", False)
        if progress:
            progress(f"solid: {len(out)} faces, {len(fail)} to repair")
        if not fail:
            shell = _shell(out)
            flaws = _flaws(shell, order)
            if not flaws:
                if s.skin is None:
                    return s, shell
                return (not once and _eased(s, order, dict(got, labels=L), progress)) or (s, _settled(s, out, order, shell, progress))
            if progress:
                progress(f"solid: {len(flaws)} spots to repair")
            if once:
                raise _Unbuilt(s, [c for c, _ in flaws])
            for c, at in flaws:                          # a face that comes out empty, or two that run through each other
                J = np.flatnonzero(s.comp == c) if at is None else np.asarray(tree.query_ball_point(at, 2 * s.h[c]), int)
                J = J[L[J] >= 0]
                if len(J):
                    _let_go(L, s, J)
                elif s.area[c] >= 4 * s.h[c] ** 2 or not _joined(L, s, c, failed):
                    L[_half(s, c)] = L.min() - 1
            continue
        if once:
            raise _Unbuilt(s, fail)
        for c in fail:
            J = np.flatnonzero(s.comp == c)
            if s.label[c] < 0:
                again = J.tobytes() in failed            # split and joined back: only new ground helps
                failed.add(J.tobytes())
                if c in lapped and (lapped[c] or s.area[c] >= 4 * s.h[c] ** 2):
                    L[_neck(s, c)] = L.min() - 1
                    continue
                if coarse[c] and not again:
                    L[_half(s, c, False)] = L.min() - 1
                    continue
                if s.skin is not None and len(spots[c]):     # only there does the region need faces of its own
                    cut = J[_even(s, J, _beside(s, J), np.isin(J, spots[c]))]
                    if 0 < s.fa[cut].sum() < s.area[c] / 4:
                        L[cut] = L.min() - 1
                        continue
                if not again and s.area[c] >= 4 * s.h[c] ** 2:
                    L[_half(s, c)] = L.min() - 1
                    continue
                if not again and _joined(L, s, c, failed):       # too small to split
                    continue
                ball = np.asarray(tree.query_ball_point(s.C[J].mean(0), 2 * s.h[c] + np.sqrt(s.area[c] / np.pi)))
                if s.skin is not None:                   # on this side of the sharp lines, one region of its own
                    ball = np.union1d(ball, J)
                    i, j = _beside(s, ball).nonzero()
                    flat = (s.N[ball[i]] * s.N[ball[j]]).sum(1) > np.cos(s.turn)
                    _, k = R._parts(np.stack([i, j], 1), flat, len(ball))
                    L[ball[np.isin(k, k[np.isin(ball, J)])]] = L.min() - 1
                    continue
                J = ball
            elif s.area[c] >= (32 + 16 * rd) * s.h[c] ** 2:    # round the shortest pieces of its outline, wider each time
                ks = sorted((_arclen(W[s.chain[k]])[-1], k) for lp in s.loops[c] for k, _ in lp)[:1 + rd]
                near = np.unique(np.concatenate([tree.query_ball_point(W[s.chain[k][len(s.chain[k]) // 2]], (2 + rd) * s.h[c]) for _, k in ks]).astype(int))
                J = near[s.comp[near] == c]
            _let_go(L, s, J)
    raise ValueError(f"{len(fail)} faces that will not build")


def _eased(s, order, got, progress):
    """`faces` again, from skins that no cut of ours ruffles: where a skin was parted from a tighter bend along smooth ground the
    cut is no edge, only a row of the mesh's own points, and those lie off the surface by up to what their facets sag. Pinned to
    them like to an edge, the skins beside the Ploopy mouse's long slots rippled. So each skin is fitted once more, holding only
    its true edges, and the points of the mesh, the cut's too, go onto it: one face still, so nothing new is joined. None goes
    further off its facet than `unfacet` lets it, or than GAP. None where that will not build."""
    from .unfacet import surface

    V, most = got["reach"]
    W, (move, begun) = got["points"], s.eased(order, most / 3)
    a, b, was = (move ** 2).sum(1), (move * (W - V)).sum(1), ((W - V) ** 2).sum(1)
    c = np.maximum(np.maximum(most, GAP) ** 2 - was, 0)  # as much of its way as keeps it that near: one left behind would be a bump
    to = W + move * np.clip((np.sqrt(b * b + a * c) - b) / np.maximum(a, 1e-30), 0, 1)[:, None]
    fair, last, s.kept.begun = (to != W).any(1), W, (W, begun, s.gone, s.turns)
    for _ in range(4):
        X = np.where(fair[:, None], to, W)
        if not fair.any():
            return None
        if progress:
            progress(f"skins eased off their cuts: {int(fair.sum())} points moved, {np.linalg.norm(X - W, axis=1).max():.3f} mm at most")
        try:
            return faces(dict(got, points=X, skin=surface(X, got["faces"], got["turn"])), progress, s.kept.of(s, (X != last).any(1)))
        except _Unbuilt as exc:
            s, last = exc.shell, X
            anew = [c for c in exc.regions if begun.pop(c, None)]          # begun anew first, then left as it was
            fair[s.F[np.isin(s.comp, np.setdiff1d(exc.regions, anew))]] = False
        except Exception as exc:
            if not declines(exc):
                raise
            return None
    return None


def _settled(s, out, order, shell, progress):
    """The closed shell with its smooth joins made so, face by face as far as they hold together."""
    new = s.settle(out, order)
    for _ in range(4):
        try:
            better = _shell(new)
            flaws = _flaws(better, order)
        except Exception as exc:
            if not declines(exc):
                raise
            break
        if progress:
            progress(f"smooth joins: {sum(a is not b for a, b in zip(new, out))} faces fitted again, {len(flaws)} spots to undo")
        if not flaws:
            return better
        for c, _ in flaws:
            new[order.index(c)] = out[order.index(c)]
    return shell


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
    regions = np.asarray(regions)[_same_faces(Model(shell).faces, fs)]
    bad = [i for i, f in enumerate(fs) if not _valid(f)]
    m, ids = tessellate(back, deflection=DRAWN)
    m.merge_vertices()
    F = np.asarray(m.faces)
    keep = (F != np.roll(F, 1, axis=1)).all(1)
    F, ids = F[keep], ids[keep]
    x = crossing_deeper(m.vertices, F, GAP)
    empty = np.union1d(np.setdiff1d(np.arange(len(regions)), ids), bad).astype(int)
    if not len(empty) and not len(x):                    # one drawn short of its own border leaves the skin open: the face that is most round the gap
        e = np.sort(np.stack([F, np.roll(F, -1, axis=1)], 2).reshape(-1, 2), axis=1)
        _, at, n = np.unique(e, axis=0, return_inverse=True, return_counts=True)
        gap = np.where(n[at.ravel()] % 2 == 1, np.linalg.norm(m.vertices[e[:, 0]] - m.vertices[e[:, 1]], axis=1), 0)           # four at a diagonal two faces share is `_undoubled`'s
        empty = np.bincount(np.repeat(ids, 3), gap).argmax()[None] if gap.any() else empty
    return [(regions[i], None) for i in empty] + [(regions[ids[i]], m.vertices[F[i]].mean(0)) for i in x]


def _same_faces(a, b):
    """Which of the faces a each of b is, by where its middle is and how large it is: a STEP is not always read in the order
    it was written."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    def key(f):
        g = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f, g)
        p = g.CentreOfMass()
        return [p.X(), p.Y(), p.Z(), np.sqrt(abs(g.Mass()))]

    d = np.nan_to_num(cdist([key(f) for f in b], [key(f) for f in a]), nan=1e6, posinf=1e6)     # an empty face has no middle: it is what is left over
    return linear_sum_assignment(d)[1]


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
    """`resurface`'s result for a mesh of flats and cylinders under noise, or for a clean one with whole sharp lines
    (`creasedread`), or None. It is held to the mesh both ways at the noise measured on it, and carries its Class-A grade
    without being declined for it: a machined part's edges are meant to be there."""
    from . import creasedread, subd

    if not source.is_watertight or not source.is_winding_consistent:
        return None
    tol = min(tolerance or np.inf, subd.pick_tolerance(noise=0.0)[0])
    source, specks = _without_specks(source)
    for layout, read in (("primitives", R.read), ("creases", creasedread.read)):
        start = time.perf_counter()
        try:
            crossed = False
            if layout == "creases":
                source, crossed = creasedread.untangled(source)
                if crossed and progress:
                    progress("the input runs through itself: only its solid part is taken")
            got = read(source, progress)
            if got is None or got.get("share", 1.0) < SHARE:
                continue
            stages = dict(read=round(time.perf_counter() - start, 3))
            shape, kinds = solid(got, progress)
            stages["fit"] = round(time.perf_counter() - start - stages["read"], 3)
            patch = dict(layout=layout, faces=kinds, surfaces=len(got["surfaces"]), tangent=len(got["tangent"]) // 2, specks=specks)
            if crossed:
                patch["crossedItself"] = True
            if "share" in got:
                patch["share"] = round(got["share"], 3)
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
                progress(f"{layout} declined ({exc})")
    return None
