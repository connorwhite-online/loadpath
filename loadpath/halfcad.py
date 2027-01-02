"""
A ribbed enclosure half built as a CAD solid from what it is made of; `halfstep` reads the same off its delivered mesh.

A prototype (#270): `write` makes the file and says how it stands to the delivered STL. Nothing delivers it yet.

- The exterior is the filleted polyhedron its hull's flats and rounds are (`convex`); what it has drawn into it is cut from that. A
  lathe's outside or a free one is not built here.
- The room is the same with every flat moved in by the wall and the rounds as much smaller: an exact offset. A port's recess has the wall
  round it. Ribs are one section, `skinribs._blend`'s legs with curves that end in no curvature, carried along each wall and turned round
  each corner (`rib`); where two cross, the solids do.
- A mount is its outline's lines and arcs extruded, where that is what it is (`prism`), else its planes and cylinders; levels drawn a few um
  apart are one (`_levels`).
- Where a mount stands on the wall, a blend of the same section runs along the edge and turns round its outer corners (`blends`).
  BRepFilletAPI makes none of these feet: legs of 0.6 mm by posts 1.2 mm wide, two runs closer than that.

The desk hub of evals/products, 2027-01-02 (failing joins of `loadpath surface-check`, all of them: gaps G0, creases G1, curvature kinks;
corners: the STL's corners over 0.03 mm off; `write`'s own seconds on a shared 4-core box):

    half                 joins, halfstep's file   joins here    faces   MB           corners   s
    base (no ribs)        270 / 4,339 / 139        1 / 72 / 141   562    4.8 -> 0.75   5 %       65
    cover (snap pockets)  207 / 2,367 / 136        2 / 3 / 172    271    2.3 -> 0.33   18 %      20
    7 x 3 crossing ribs   1,559 / 15,431 / 286     0 / 0 / 619    1,018  18.7 -> 2.2   23 %      77

The kinks are the designer's own rounds (an arc meets a flat), and a blend or a rib turning round one of them or round a sharp corner.
Not built as skinribs.solid has it: a rib going on over the wall round a recess (it ends there), the round in plan where two ribs cross
(here a sharp inside corner; 0.28 mm), a rib keeping clear of a part's room, a blend onto a recess's wall, one beside another closer than
both (left sharp), draft, and what `joined_up` closes.
"""
from __future__ import annotations

from itertools import pairwise

import numpy as np

FLAT = 1e-3        # mm: how near a drawn corner is to the line or circle it belongs to
WELD = 1e-5


# ---- OpenCascade, short ------------------------------------------------------------------------------------------------

def _p(v):
    from OCP.gp import gp_Pnt
    return gp_Pnt(*(float(x) for x in v))


def _p3(q):
    return np.array([q.X(), q.Y(), q.Z()])


def _d(v):
    from OCP.gp import gp_Dir
    return gp_Dir(*(float(x) for x in v))


def _all(shape, kind):
    from OCP.OCP.collections import (
        IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as Map,
    )
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    m = Map()
    TopExp.MapShapes_s(shape, {"edge": TopAbs_EDGE, "face": TopAbs_FACE, "solid": TopAbs_SOLID}[kind], m)
    cast = {"edge": TopoDS.Edge, "face": TopoDS.Face, "solid": TopoDS.Solid}[kind]
    return [cast(m.FindKey(i)) for i in range(1, m.Extent() + 1)]


def _bool(op, a, b, fuzzy=WELD):
    """a op b, `b` a list of solids."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.OCP.collections import List_TopoDS_Shape
    b = [q for q in b if q is not None]
    if not b:
        return a
    o = {"cut": BRepAlgoAPI_Cut, "fuse": BRepAlgoAPI_Fuse, "common": BRepAlgoAPI_Common}[op]()
    A, B = List_TopoDS_Shape(), List_TopoDS_Shape()
    A.Append(a)
    for q in b:
        B.Append(q)
    o.SetArguments(A)
    o.SetTools(B)
    o.SetFuzzyValue(fuzzy)
    o.SetRunParallel(False)
    o.SetNonDestructive(True)
    o.Build()
    if not o.IsDone():
        raise RuntimeError(f"{op} failed")
    return o.Shape()


def volume(shape) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    return float(g.Mass())


def _unify(shape, tries=((1e-4, 1e-6),)):
    """Faces on one surface joined, and edges on one line: at the first of `tries` (mm, rad) that leaves a sound solid."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    had = volume(shape), area(shape)
    for mm, rad in tries:
        u = ShapeUpgrade_UnifySameDomain(BRepBuilderAPI_Copy(shape).Shape(), True, True, False)
        u.SetLinearTolerance(mm)
        u.SetAngularTolerance(rad)
        u.Build()
        out = u.Shape()
        if BRepCheck_Analyzer(out).IsValid() and abs(volume(out) - had[0]) < mm * had[1] and len(_all(out, "solid")) == len(_all(shape, "solid")):
            return out
    return shape


# ---- drawn shapes, recognised ------------------------------------------------------------------------------------------

class Poly:
    """A convex body of flats with rounded edges: N x <= D, each edge rounded by the radius `rounds` has for its two flats. `moved`: the
    same with every flat moved in by t, its rounds t smaller, which is its offset."""

    def __init__(self, N, D, rounds):
        self.N, self.D, self.rounds = np.asarray(N, float), np.asarray(D, float), dict(rounds)

    def moved(self, t):
        return Poly(self.N, self.D - t, {k: r - t for k, r in self.rounds.items()})

    def on(self, p, tol=1e-4) -> bool:
        """Whether p is on the surface. (One radius all over.)"""
        r = max(self.rounds.values(), default=0.0)
        u = self.N @ p - self.D + r
        k = np.flatnonzero(u > 1e-9)
        if not len(k):
            return r < 1e-9 and bool(u.max() > -tol)
        return abs(np.linalg.norm(np.linalg.pinv(self.N[k]) @ u[k]) - r) < tol if r > 1e-9 else bool(u.max() < tol)

    def solid(self):
        from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
        from scipy.optimize import linprog
        from scipy.spatial import HalfspaceIntersection
        n = len(self.N)
        r = linprog([0, 0, 0, -1], np.c_[self.N, np.ones(n)], self.D, bounds=[(None, None)] * 3 + [(0, None)])
        if not r.success or r.x[3] <= 0:
            return None
        X = HalfspaceIntersection(np.c_[self.N, -self.D], r.x[:3]).intersections
        X = X[np.unique(np.round(X, 7), axis=0, return_index=True)[1]]
        on = np.abs(X @ self.N.T - self.D) < 1e-6
        faces = []
        for k in range(n):
            P = X[on[:, k]]
            if len(P) < 3:
                continue
            u = np.linalg.svd(np.eye(3) - np.outer(self.N[k], self.N[k]))[0][:, 0]
            v = np.cross(self.N[k], u)
            c = P - P.mean(0)
            faces.append(P[np.argsort(np.arctan2(c @ v, c @ u))])
        out = _sewn(faces)
        mk, any_ = BRepFilletAPI_MakeFillet(out), False
        for e in _all(out, "edge"):
            a, b = _ends(e)
            both = np.flatnonzero((np.abs(self.N @ a - self.D) < 1e-5) & (np.abs(self.N @ b - self.D) < 1e-5))
            r = self.rounds.get(tuple(sorted(both[:2].tolist())), 0.0)
            if r > 1e-3:
                mk.Add(float(r), e)
                any_ = True
        if any_:
            mk.Build()
            if not mk.IsDone():
                raise RuntimeError("rounds of the exterior failed")
            out = mk.Shape()
        return _all(out, "solid")[0]


def _ends(e):
    from OCP.BRep import BRep_Tool
    from OCP.TopExp import TopExp
    a, b = (BRep_Tool.Pnt_s(q) for q in (TopExp.FirstVertex_s(e), TopExp.LastVertex_s(e)))
    return np.array([a.X(), a.Y(), a.Z()]), np.array([b.X(), b.Y(), b.Z()])


def _sewn(polys):
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakePolygon,
        BRepBuilderAPI_MakeSolid,
        BRepBuilderAPI_Sewing,
    )
    from OCP.BRepLib import BRepLib
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    sew = BRepBuilderAPI_Sewing(1e-5)
    for P in polys:
        w = BRepBuilderAPI_MakePolygon()
        for q in P:
            w.Add(_p(q))
        w.Close()
        sew.Add(BRepBuilderAPI_MakeFace(w.Wire(), True).Face())
    sew.Perform()
    ex = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL)
    s = BRepBuilderAPI_MakeSolid(TopoDS.Shell(ex.Current())).Solid()
    BRepLib.OrientClosedSolid_s(s)
    return s


def convex(mesh):
    """The `Poly` whose facets are the outside of `mesh`'s hull, or None where that is not what it is."""
    from .halfstep import _flats
    from .mechfit import cylinders
    hull = mesh.convex_hull
    flats = [(n, float(n @ p)) for p, n, _ in _flats(hull)]
    N, D = np.array([n for n, _ in flats]), np.array([d for _, d in flats])
    rounds = {}
    cyl = [c for c in cylinders(hull, tol=2e-3, cover=20.0) if c.shaft]
    for i in range(len(N)):
        for j in range(i + 1, len(N)):
            way = np.cross(N[i], N[j])
            if np.linalg.norm(way) < 1e-6:
                continue
            way /= np.linalg.norm(way)
            for c in cyl:
                at, r = np.asarray(c.at, float), 0.5 * c.d
                if abs(abs(way @ c.axis) - 1) < 1e-6 and max(abs(N[i] @ at + r - D[i]), abs(N[j] @ at + r - D[j])) < 5e-3:
                    rounds[i, j] = round(r, 3)
    return Poly(N, D, rounds)


def _loops(mesh, axis, level):
    """The outline of a prism's cap: loops of points (u, v) at `level` along `axis`, from its own edges."""
    F, V = np.asarray(mesh.faces), np.asarray(mesh.vertices)
    cap = np.flatnonzero((np.abs(V[F] @ axis - level) < 1e-4).all(1))
    E = np.r_[F[cap][:, [0, 1]], F[cap][:, [1, 2]], F[cap][:, [2, 0]]]
    have = {(a, b) for a, b in E.tolist()}
    nxt = {a: b for a, b in E.tolist() if (b, a) not in have}
    out = []
    while nxt:
        a, loop = next(iter(nxt)), []
        while a in nxt:
            loop.append(a)
            a = nxt.pop(a)
        out.append(V[loop])
    return out


def _arcs(P, tol=2e-3):
    """A closed outline (points in a plane, 2D) as [("line", a, b) | ("arc", a, mid, b)]: runs of four and more equal turns on one circle are
    one arc."""
    keep = np.ones(len(P), bool)                              # (points on a straight line are none)
    for _ in range(3):
        Q = P[keep]
        a, b = np.roll(Q, 1, 0), np.roll(Q, -1, 0)
        L = np.maximum(np.linalg.norm(b - a, axis=1), 1e-12)
        h = np.abs((b - a)[:, 0] * (Q - a)[:, 1] - (b - a)[:, 1] * (Q - a)[:, 0]) / L
        idx = np.flatnonzero(keep)
        drop = np.flatnonzero(h < 2e-5)
        drop = drop[np.r_[True, np.diff(drop) > 1]] if len(drop) else drop
        if not len(drop):
            break
        keep[idx[drop]] = False
    P = P[keep]
    n = len(P)

    def circle(Q):
        A = np.c_[2 * Q, np.ones(len(Q))]
        x, *_ = np.linalg.lstsq(A, (Q ** 2).sum(1), rcond=None)
        r = np.sqrt(max(x[2] + x[0] ** 2 + x[1] ** 2, 0.0))
        return x[:2], r, np.abs(np.linalg.norm(Q - x[:2], axis=1) - r).max()
    d = np.roll(P, -1, 0) - P
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = np.angle(np.exp(1j * (ang - np.roll(ang, 1))))     # at each point
    start = int(np.argmax(np.abs(turn)))
    P = np.roll(P, -start, 0)
    turn = np.roll(turn, -start)
    Q = np.r_[P, P[:1]]
    out, i = [], 0
    while i < n:
        j = i + 1
        best = None
        while j + 1 <= n and abs(turn[j % n]) < np.radians(35) and (j == i + 1 or turn[j % n] * turn[i + 1] > 0):
            j += 1
            if j - i >= 3:
                c, r, off = circle(Q[i:j + 1])
                if off > tol or r > 500:
                    break
                best = j
        if best is None:
            out.append(("line", Q[i], Q[i + 1]))
            i += 1
        else:
            c, r, _ = circle(Q[i:best + 1])
            runs = (i, best) if best - i < n else (i, i + n // 2, best)         # (a whole circle in two)
            for g, h in pairwise(runs):
                m = (Q[(g + h) // 2] if h - g > 1 else 0.5 * (Q[g] + Q[h])) - c
                out.append(("arc", Q[g], c + m * r / np.linalg.norm(m), Q[h]))
            i = best
    return out


def prism(mesh, axis=None):
    """`mesh` as an extruded outline of lines and arcs, or None where it is none."""
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeWire,
    )
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.gp import gp_Vec
    N, A = np.asarray(mesh.face_normals), np.asarray(mesh.area_faces)
    V = np.asarray(mesh.vertices)
    for w in [axis] if axis is not None else list(np.eye(3)) + [N[np.argmax(A)]]:
        c = np.abs(N @ w)
        if ((c > 1e-4) & (c < 1 - 1e-6) & (A > 1e-6)).any():
            continue
        t = V @ w
        lo, hi = t.min(), t.max()
        if (np.minimum(t - lo, hi - t) > 1e-3).any():
            continue
        u = np.cross(w, np.eye(3)[np.argmin(np.abs(w))])
        u /= np.linalg.norm(u)
        v = np.cross(w, u)
        faces = []
        for L in _loops(mesh, w, lo):
            def up(q, u=u, v=v, low=lo * w):
                return _p(q[0] * u + q[1] * v + low)
            mk = BRepBuilderAPI_MakeWire()
            for s in _arcs(np.c_[L @ u, L @ v]):
                mk.Add(BRepBuilderAPI_MakeEdge(up(s[1]), up(s[2])).Edge() if s[0] == "line" else
                       BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(up(s[1]), up(s[2]), up(s[3])).Value()).Edge())
            if not mk.IsDone():
                return None
            f = BRepBuilderAPI_MakeFace(mk.Wire(), True)
            faces.append(f.Face())
        faces = [BRepPrimAPI_MakePrism(f, gp_Vec(*(float(q) for q in (hi - lo) * w))).Shape() for f in faces]
        faces.sort(key=lambda s: -abs(volume(s)))
        out = _bool("cut", faces[0], faces[1:]) if len(faces) > 1 else faces[0]
        from OCP.BRepLib import BRepLib
        s = _all(out, "solid")[0]
        BRepLib.OrientClosedSolid_s(s)
        if abs(volume(s) - mesh.volume) < 0.01 * mesh.volume + 0.01:
            return s
    return None


def drawn(mesh, notes=None):
    """[solids]: a drawn mesh's bodies, each extruded outline as one, the rest on its planes and cylinders (`halfstep.solid`)."""
    from . import halfstep
    out = []
    for m in mesh.split(only_watertight=False):
        if abs(m.volume) < 1e-4:
            continue
        s = prism(m)
        how = "prism"
        if s is None:
            s, *_ = halfstep.solid(m, halfstep._of_mesh(m), curved=False)
            s, how = _unify(s, ((1e-3, 2e-3), (1e-4, 1e-5))), "faces"
        if notes is not None:
            notes.append((how, round(float(m.volume), 3), round(volume(s), 3), len(_all(s, "face"))))
        out += _all(s, "solid")
    return out


# ---- the half ----------------------------------------------------------------------------------------------------------

def _tm(shape):
    """The facets of a study's shape."""
    from .shapes import MeshShape, trimesh_from_manifold
    from .sharp import exact_manifold
    m = (shape.mesh if isinstance(shape, MeshShape) else trimesh_from_manifold(exact_manifold(shape))).copy()
    m.merge_vertices()
    return m


SNAP = 0.006       # mm: drawn faces square to an axis this near one level are on it: a lip's own ends came 0.001 to 0.003 mm apart


def rib_profile(b, high, r):
    """Half a rib's section as two curves of six points (across, up from the wall), foot then top: `skinribs._blend`'s legs, 2 r at the
    foot and 0.35 b at the top, shortened in proportion where the rib is too low for both. Each curve ends with no curvature."""
    foot, top = 2 * r, min(0.35 * b, 0.45 * b)
    k = min(1.0, high / (foot + top))
    s, f, t = 0.5 * b, foot * k, top * k
    lines = (np.array([s, 0.0]), np.array([foot, 0.0]), np.array([0.0, f])), (np.array([s, high]), np.array([0.0, -t]), np.array([-top, 0.0]))
    return [[v + A, v + 0.7 * A, v + 0.35 * A, v + 0.35 * B, v + 0.7 * B, v + B] for v, A, B in lines]


def rib(room, axis, at, high, b, r):
    """[solids] of one rib that runs all round the `room` (Poly) in the plane `axis` = `at`: one section, carried along each flat of the wall
    and turned round each rounded corner."""
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeWire,
    )
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.Geom import Geom_BezierCurve
    from OCP.gp import gp_Vec
    from OCP.OCP.collections import Array1_gp_Pnt
    from scipy.optimize import linprog
    from scipy.spatial import HalfspaceIntersection
    o = [k for k in range(3) if k != axis]
    N, D = room.N[:, o], room.D - room.N[:, axis] * at
    if (np.abs(room.N[:, axis]) * np.linalg.norm(N, axis=1) > 1e-6).any():
        raise RuntimeError("a rib across a wall that leans along it")
    side = np.flatnonzero(np.linalg.norm(N, axis=1) > 0.5)
    N, D = N[side], D[side]
    q = linprog([0, 0, -1], np.c_[N, np.ones(len(N))], D, bounds=[(None, None)] * 2 + [(0, None)])
    X = HalfspaceIntersection(np.c_[N, -D], q.x[:2]).intersections
    w = np.eye(3)[axis]

    def up(p2):
        v = np.zeros(3)
        v[axis], v[o[0]], v[o[1]] = at, *p2
        return v

    def section(p, n):                                       # at p on the wall, n the way up off it
        curve = [[p + x * w + y * n for x, y in Q] for Q in rib_profile(b, high, r)]
        curve += [[z - 2 * ((z - p) @ w) * w for z in Q][::-1] for Q in curve[::-1]]
        m = BRepBuilderAPI_MakeWire()
        for i, Q in enumerate(curve):
            if i and np.linalg.norm(curve[i - 1][-1] - Q[0]) > 1e-7:             # a side, or the top's flat
                m.Add(BRepBuilderAPI_MakeEdge(_p(curve[i - 1][-1]), _p(Q[0])).Edge())
            c = Array1_gp_Pnt(1, 6)
            for j, z in enumerate(Q):
                c.SetValue(j + 1, _p(z))
            m.Add(BRepBuilderAPI_MakeEdge(Geom_BezierCurve(c)).Edge())
        deep = -0.3 * n
        for x, y in ((curve[3][-1], curve[3][-1] + deep), (curve[3][-1] + deep, curve[0][0] + deep), (curve[0][0] + deep, curve[0][0])):
            m.Add(BRepBuilderAPI_MakeEdge(_p(x), _p(y)).Edge())
        return BRepBuilderAPI_MakeFace(m.Wire(), True).Face()
    out, cut = [], {}
    for i in range(len(N)):
        on = X[np.abs(X @ N[i] - D[i]) < 1e-6]
        on = on[np.argsort(on @ np.array([-N[i][1], N[i][0]]))][[0, -1]]
        t = (on[1] - on[0]) / np.linalg.norm(on[1] - on[0])
        ends = []
        for e, s in ((on[0], 1), (on[1], -1)):
            j = next(j for j in range(len(N)) if j != i and abs(N[j] @ e - D[j]) < 1e-6)
            R = max(room.rounds.get(tuple(sorted((int(side[i]), int(side[j])))), 0.0), 0.0)
            turn = np.arccos(np.clip(N[i] @ N[j], -1, 1))
            if R < 1e-6:                                     # a sharp corner: both run on into it
                ends.append(e)
                continue
            if R <= high + 0.05:
                raise RuntimeError("a rib round a corner tighter than it is high")
            ends.append(e + s * R * np.tan(turn / 2) * t)
            if i < j:
                cut[i, j] = (ends[-1], R, turn)
        out.append(_solidify(BRepPrimAPI_MakePrism(section(up(ends[0]), up(-N[i]) - at * w), gp_Vec(*(float(z) for z in up(ends[1]) - up(ends[0])))).Shape()))
    for (i, j), (p, R, turn) in cut.items():
        n, m = up(N[i]) - at * w, up(N[j]) - at * w
        x = np.cross(n, m)
        out.append(_revolved(section(up(p), -n), up(p) - R * n, x / np.linalg.norm(x), turn))
    return out


def _levels(meshes, sure=()):
    """For each axis the levels the drawn flats square to it lie on, the widest first; `sure` [(axis, level)] before all."""
    got = [[] for _ in range(3)]
    for m in meshes:
        N, A, C = np.asarray(m.face_normals), np.asarray(m.area_faces), np.asarray(m.triangles_center)
        for k in range(3):
            f = np.flatnonzero(np.abs(N[:, k]) > 1 - 1e-5)
            at, i = np.unique(np.round(C[f, k], 5), return_inverse=True)
            got[k] += list(zip(np.bincount(i, A[f], minlength=len(at)), at))
    out = []
    for k in range(3):
        has = [float(z) for a, z in sure if a == k]
        for _, z in sorted(got[k], reverse=True):
            if all(abs(z - q) > SNAP for q in has):
                has.append(float(z))
        out.append(np.sort(has))
    return out


def _snapped(m, levels):
    V = np.asarray(m.vertices, float).copy()
    for k, L in enumerate(levels):
        if len(L):
            z = L[np.abs(V[:, k, None] - L).argmin(1)]
            V[:, k] = np.where(np.abs(V[:, k] - z) < SNAP, z, V[:, k])
    import trimesh

    from .shapes import manifold_from_trimesh, trimesh_from_manifold
    try:                                                     # (what the move shut to nothing goes: manifold3d joins it up)
        q = trimesh_from_manifold(manifold_from_trimesh(trimesh.Trimesh(V, m.faces, process=False)).simplify(1e-4))
    except ValueError:
        return m
    q.merge_vertices()
    return q if q.is_watertight and abs(q.volume - m.volume) < SNAP * m.area else m


def _box(lo, hi):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    return BRepPrimAPI_MakeBox(_p(lo), _p(hi)).Solid()


def _recesses(study, ext, mesh, wall):
    """The meshes of what is drawn into the exterior and has its wall round it (skinribs.Interior._filled)."""
    from .shapes import MeshShape, trimesh_from_manifold
    from .sharp import exact_manifold
    from .skinribs import Interior
    from .spec import skin_openings
    it = Interior.__new__(Interior)
    ops = study.raw["skin"].get("openings") if isinstance(study.raw["skin"], dict) else None
    it.study, it.ext, it.wall0, it.openings = study, ext, wall, skin_openings(ops, ext, study.base_dir) if ops else []
    left = exact_manifold(MeshShape(mesh.convex_hull)) - exact_manifold(it._filled(ops))
    return [trimesh_from_manifold(q) for q in left.decompose() if q.volume() > 0.05]


def _grown(solid, t):
    """`solid` and all within `t` of it."""
    from OCP.BRepLib import BRepLib
    from OCP.BRepOffset import BRepOffset_Skin
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffsetShape
    from OCP.GeomAbs import GeomAbs_Arc
    mk = BRepOffsetAPI_MakeOffsetShape()
    mk.PerformByJoin(solid, float(t), 1e-4, BRepOffset_Skin, False, False, GeomAbs_Arc)
    if not mk.IsDone():
        raise RuntimeError("offset of a recess failed")
    out = _all(mk.Shape(), "solid")[0]
    BRepLib.OrientClosedSolid_s(out)
    return out


def build(study, report, notes=None):
    """{"sharp": the half with no fillet, "room": Poly, "mounts": [solids], "cuts": [solids], "half"}."""
    from .shapes import MeshShape, shape_from_spec, trimesh_from_manifold
    from .sharp import exact_manifold
    from .step import shape_to_trimesh
    notes = [] if notes is None else notes
    raw = study.raw["skin"]
    wall, b = float(report["wall"]), float(report["ribWidth"])
    half = study.design_space[0]
    ext = shape_from_spec(raw["of"], study.base_dir) if isinstance(raw, dict) and raw.get("of") else half
    E = _tm(ext)
    hull = convex(E)
    openings = [_tm(k.shape) for k in study.keep_out if k.opening]
    cut = [q for m in openings for q in drawn(m, notes)]
    # what the exterior has drawn into it that no opening takes
    left = exact_manifold(MeshShape(E.convex_hull)) - exact_manifold(ext)
    for m in openings:
        left = left - exact_manifold(MeshShape(m))
    for q in left.decompose():
        if q.volume() > 0.05:
            cut += drawn(trimesh_from_manifold(q), notes)
    body = hull.solid()
    lo, hi = (np.asarray(v, float) for v in half.bounds())
    elo, ehi = (np.asarray(v, float) for v in ext.bounds())
    far = np.where(np.abs(lo - elo) > 1e-3, lo, elo - 5), np.where(np.abs(hi - ehi) > 1e-3, hi, ehi + 5)
    body = _bool("common", body, [_box(*far)])
    room = hull.moved(wall).solid()
    ribs = [(int(a), float(c), float(h)) for a, c, h in report.get("ribPlanes") or [] if h >= 0.05]
    if ribs:
        room = _bool("cut", room, [q for a, c, h in ribs for q in rib(hull.moved(wall), a, c, h, b, 0.25 * wall)])
    # a recess the exterior is drawn with (a port's mouth) has the wall round it too, where skinribs measures the wall from its faces
    lined = [_grown(q, wall) for m in _recesses(study, ext, E, wall) for q in drawn(m, notes)]
    room = _bool("cut", room, lined)
    unmade = ["where a rib meets the wall round a recess it ends there: skinribs takes it over"] if ribs and lined else []
    # a room that goes into the wall, behind the study's own skin, is cut as drawn before the mounts go in (a snap's pocket)
    shell = exact_manifold(half) - exact_manifold(MeshShape(shape_to_trimesh(hull.moved(wall).solid(), deflection=0.01, angle=0.2).convex_hull))
    into = [(k, _tm(k.shape)) for k in study.keep_out if not (k.opening or k.bore or getattr(k, "body", None))]
    skin = float((raw.get("thickness") if isinstance(raw, dict) else raw) or wall)
    for k, m in into:
        if (shell ^ exact_manifold(k.shape)).volume() < 1e-2:
            continue
        if (-np.asarray(ext.sdf(np.asarray(m.vertices))) > skin - 0.05).all():
            body = _bool("cut", body, drawn(m, notes))
        else:
            unmade.append(f"what {k.id} takes of the wall")
    meshes = [_tm(m.shape) for m in study.preserve if m.id != "skin"]
    flats = [(int(k), float(d * n[k])) for t in (0.0, wall) for n, d in zip(hull.N, hull.D - t) for k in [np.argmax(np.abs(n))] if abs(n[k]) > 1 - 1e-9]
    levels = _levels(meshes, flats + [(k, v) for q in far for k, v in enumerate(q)])
    # (a part's own way in cuts what is drawn, where it meets it; a bore cuts the finished half)
    ways = [exact_manifold(k.shape) for k in study.keep_out if k.cuts and not k.bore]
    for i, m in enumerate(meshes):
        solid = exact_manifold(MeshShape(m))
        for w in ways:
            if (solid ^ w).volume() > 1e-3:
                solid = solid - w
                meshes[i] = trimesh_from_manifold(solid)
                meshes[i].merge_vertices()
    cut += [q for k in study.keep_out if k.cuts and k.bore for q in drawn(_tm(k.shape), notes)]
    mounts = [q for m in meshes for q in drawn(_snapped(m, levels), notes)]
    mounts += [q for m in _bridges(mounts, room, wall, 0.25 * wall) for q in _all(_bool("common", m, [body]), "solid")]
    return {"body": body, "room": room, "mounts": mounts, "cuts": cut, "poly": hull, "wall": wall, "far": far, "unmade": unmade}


def _bridges(mounts, room, wall, gap):
    """What fills the gaps under `gap` between a mount and the wall it is drawn along: no powder leaves them, and skinribs.solid's fillet
    shuts them. The face that looks at the wall, carried on into it."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
    from OCP.gp import gp_Vec
    at, out = _inside(room), []
    for m in mounts:
        for f in _all(m, "face"):
            got = _amid(f)
            if got is None:
                continue
            p, n = got
            if not at(p + 1e-4 * n):
                continue
            far = next((x for x in np.arange(0.01, gap + 0.01, 0.01) if not at(p + x * n)), None)
            if far is not None and area(f) > 0.25 * wall * wall:
                by, c = far + 0.3 * wall, BRepAdaptor_Surface(f)
                if c.GetType() == GeomAbs_Plane:
                    out += _all(BRepPrimAPI_MakePrism(f, gp_Vec(*(float(q) for q in by * n))).Shape(), "solid")
                elif c.GetType() == GeomAbs_Cylinder:        # (a sector of a ring: a face carried straight on is no cylinder, and slow to cut)
                    a, r = c.Cylinder().Axis(), c.Cylinder().Radius()
                    x = np.array([a.Direction().X(), a.Direction().Y(), a.Direction().Z()])
                    u0, u1, v0, v1 = c.FirstUParameter(), c.LastUParameter(), c.FirstVParameter(), c.LastVParameter()
                    P = [_p3(c.Value(u0, v)) for v in (v0, v1)]
                    o = np.array([a.Location().X(), a.Location().Y(), a.Location().Z()])
                    e = (P[0] - o) - ((P[0] - o) @ x) * x
                    e *= by / r * (1 if ((p - o) - ((p - o) @ x) * x) @ n > 0 else -1)
                    w = BRepBuilderAPI_MakePolygon(*(_p(q) for q in (P[0], P[1], P[1] + e, P[0] + e)), True).Wire()
                    turn = _turn(P[0] - o, x, 1e-3) + o - _p3(c.Value(u0 + 1e-3, v0))
                    out.append(_revolved(BRepBuilderAPI_MakeFace(w, True).Face(), o, x if np.linalg.norm(turn) < 1e-5 * r else -x, u1 - u0))
    return [_solidify(q) for q in out]


def _amid(f):
    """(a point well inside a face, the outward normal there)."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepLProp import BRepLProp_SLProps
    from OCP.BRepTopAdaptor import BRepTopAdaptor_FClass2d
    from OCP.gp import gp_Pnt2d
    from OCP.TopAbs import TopAbs_IN, TopAbs_REVERSED
    s, k = BRepAdaptor_Surface(f), BRepTopAdaptor_FClass2d(f, 1e-7)
    for t in (0.5, 0.35, 0.65, 0.2, 0.8):
        for q in (0.5, 0.35, 0.65, 0.2, 0.8):
            u = s.FirstUParameter() + t * (s.LastUParameter() - s.FirstUParameter())
            v = s.FirstVParameter() + q * (s.LastVParameter() - s.FirstVParameter())
            if k.Perform(gp_Pnt2d(u, v)) == TopAbs_IN:
                x = BRepLProp_SLProps(s, u, v, 1, 1e-6)
                if not x.IsNormalDefined():
                    return None
                a, n = x.Value(), x.Normal()
                return np.array([a.X(), a.Y(), a.Z()]), np.array([n.X(), n.Y(), n.Z()]) * (-1 if f.Orientation() == TopAbs_REVERSED else 1)
    return None


def area(shape) -> float:
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, g)
    return float(g.Mass())


def _normals(e, faces):
    """(middle of an edge, the outward normals of its faces there)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepLProp import BRepLProp_SLProps
    from OCP.ShapeAnalysis import ShapeAnalysis_Surface
    from OCP.TopAbs import TopAbs_REVERSED
    c = BRepAdaptor_Curve(e)
    p = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
    out = []
    for f in faces:
        uv = ShapeAnalysis_Surface(BRep_Tool.Surface_s(f)).ValueOfUV(p, 1e-4)
        n = BRepLProp_SLProps(BRepAdaptor_Surface(f), uv.X(), uv.Y(), 1, 1e-6).Normal()
        out.append(np.array([n.X(), n.Y(), n.Z()]) * (-1 if f.Orientation() == TopAbs_REVERSED else 1))
    return np.array([p.X(), p.Y(), p.Z()]), out


def _by_edge(shape):
    """[(edge, [its two faces])]."""
    from OCP.OCP.collections import (
        IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as Map,
    )
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    m = Map()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, m)
    return [(TopoDS.Edge(m.FindKey(i)), [TopoDS.Face(f) for f in m.FindFromIndex(i)]) for i in range(1, m.Extent() + 1)]


def _inside(shape):
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN
    k = BRepClass3d_SolidClassifier(shape)

    def at(p):
        k.Perform(_p(p), 1e-7)
        return k.State() == TopAbs_IN
    return at


class _Face:
    """Whether a point is on a face, near its own surface."""

    def __init__(self, f):
        from OCP.BRep import BRep_Tool
        from OCP.BRepTopAdaptor import BRepTopAdaptor_FClass2d
        from OCP.ShapeAnalysis import ShapeAnalysis_Surface
        self.s, self.k = ShapeAnalysis_Surface(BRep_Tool.Surface_s(f)), BRepTopAdaptor_FClass2d(f, 1e-6)

    def __call__(self, p, tol=2e-3):
        from OCP.TopAbs import TopAbs_IN, TopAbs_ON
        uv = self.s.ValueOfUV(_p(p), 1e-5)
        return np.linalg.norm(_p3(self.s.Value(uv)) - p) < tol and self.k.Perform(uv) in (TopAbs_IN, TopAbs_ON)


def _span(on, p, t, most, step=0.01):
    """How far from p along `t` the face `on` goes on, `most` at most."""
    if all(on(p + x * t) for x in most * np.array([1.0, 0.75, 0.5, 0.25, 0.1])):
        return most
    x = step
    while x <= most + 1e-9 and on(p + x * t):
        x += step
    return min(x - step, most)


class Foot:
    """One edge where something stands on the wall: points a, b, its tangent at `p` (the middle), the outward normals of wall and mount there,
    the circle it is on (centre, axis, angle) or None, and the legs of its blend."""


def read_feet(shape, wall_at, r):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line
    out = []
    for e, F in _by_edge(shape):
        if len(F) != 2:
            continue
        p, N = _normals(e, F)
        a, b = _ends(e)
        if N[0] @ N[1] > 0.995 or np.linalg.norm(a - b) < 1e-3 or not wall_at(p):
            continue
        f = Foot()
        # (the wall's face is the one still on the wall a little way off the edge)
        c = BRepAdaptor_Curve(e)
        u = 0.5 * (c.FirstParameter() + c.LastParameter())
        from OCP.gp import gp_Pnt, gp_Vec
        q, v = gp_Pnt(), gp_Vec()
        c.D1(u, q, v)
        T = np.array([v.X(), v.Y(), v.Z()])
        f.T = T / np.linalg.norm(T)
        side = []
        for i in (0, 1):
            t = np.cross(N[i], f.T)
            t *= np.sign(t @ N[1 - i])
            side.append(t / np.linalg.norm(t))
        have = [_Face(q) for q in F]
        if not all(q(p + 2e-3 * t, 1e-3) for q, t in zip(have, side)):        # an outer edge: its faces go off the other way
            continue
        on = [wall_at(p + 2e-3 * t) for t in side]
        if all(on):                                          # (the wall's own corner: it has no fillet)
            continue
        w = 0 if on[0] else 1
        f.a, f.b, f.p, f.w, f.m, f.tw, f.tm, f.e = a, b, p, N[w], N[1 - w], side[w], side[1 - w], e
        f.circle = None
        if c.GetType() == GeomAbs_Circle:
            k = c.Circle()
            o, x = k.Location(), k.Axis().Direction()
            o, x = np.array([o.X(), o.Y(), o.Z()]), np.array([x.X(), x.Y(), x.Z()])
            f.circle = (o, x, float(c.LastParameter() - c.FirstParameter()))
            f.a = np.array([(z := c.Value(c.FirstParameter())).X(), z.Y(), z.Z()])
        elif c.GetType() != GeomAbs_Line:
            f.circle = "free"
        f.legs = [min(_span(q, x, t, r) for x in ([p] if f.circle else [p, 0.9 * a + 0.1 * b, 0.1 * a + 0.9 * b]))
                  for t, q in ((f.tw, have[w]), (f.tm, have[1 - w]))]
        out.append(f)
    return out


LEAST = 0.12       # mm: a blend with a shorter leg than this is left out: the step there is no higher than the wall's own tolerance


def _blade(v, tw, tm, legs):
    """The section of a blend: a face between the corner `v` and a curve with no curvature at its ends, where it lies on the wall and on the
    mount. Its middle is where the parabola `skinribs._blend` draws has it."""
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeWire,
    )
    from OCP.Geom import Geom_BezierCurve
    from OCP.OCP.collections import Array1_gp_Pnt
    A, B = legs[0] * tw, legs[1] * tm
    P = [v + A, v + 0.7 * A, v + 0.35 * A, v + 0.35 * B, v + 0.7 * B, v + B]
    c = Array1_gp_Pnt(1, 6)
    for i, q in enumerate(P):
        c.SetValue(i + 1, _p(q))
    w = BRepBuilderAPI_MakeWire()
    w.Add(BRepBuilderAPI_MakeEdge(Geom_BezierCurve(c)).Edge())
    w.Add(BRepBuilderAPI_MakeEdge(_p(P[5]), _p(v)).Edge())
    w.Add(BRepBuilderAPI_MakeEdge(_p(v), _p(P[0])).Edge())
    return BRepBuilderAPI_MakeFace(w.Wire(), True).Face()


def _solidify(s):
    from OCP.BRepLib import BRepLib
    s = _all(s, "solid")[0]
    BRepLib.OrientClosedSolid_s(s)
    return s


def _revolved(face, o, x, angle):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1
    return _solidify(BRepPrimAPI_MakeRevol(face, gp_Ax1(_p(o), _d(x)), float(angle)).Shape())


def _turn(v, x, angle):
    import trimesh
    return trimesh.transformations.rotation_matrix(angle, x)[:3, :3] @ v


def _side_at(f, p):
    """The mount's outward normal at the end `p` of a foot."""
    if not f.circle:
        return f.m
    return _turn(f.m, f.circle[1], 0.5 * f.circle[2] * (-1 if np.linalg.norm(p - f.a) < 1e-3 else 1))


def blends(feet_):
    """([solids], [the feet left without]): a blend along each foot, and round each outer corner between two."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec
    good = [f for f in feet_ if f.circle != "free" and min(f.legs) >= LEAST]
    left = [f for f in feet_ if f not in good]

    def meet(f, g):
        return next((p for p in (f.a, f.b) for q in (g.a, g.b) if np.linalg.norm(p - q) < 1e-3), None)
    # one line, one blend, and where it runs on as an arc: no step where a vertex cuts it in two
    runs = []
    for i, f in enumerate(good):
        for g in good[i + 1:]:
            p = meet(f, g)
            if p is None:
                continue
            if f.circle or g.circle:
                if abs(_side_at(f, p) @ _side_at(g, p)) > 0.999 and max(abs(a - b) for a, b in zip(f.legs, g.legs)) < 0.1:
                    runs.append((f, g, p))
            elif f.w @ g.w > 0.999 and f.m @ g.m > 0.999:
                runs.append((f, g, p))
    out, least = [], {}
    corners = []
    for i, f in enumerate(good):
        for g in good[i + 1:]:
            p = meet(f, g)
            if p is None or f.circle or g.circle or f.w @ g.w < 0.9999 or abs(f.m @ g.m) > 0.999:
                continue
            if (f.a + f.b - 2 * p) @ g.m > 0:                # an outer corner: one foot runs off behind the other's face
                continue
            corners.append((f, g, p))
    for _ in range(40):                                      # the same legs on both sides of a corner, or the turn round it ends in a step
        before = [tuple(f.legs) for f in good]
        for f, g, p in corners + runs:
            f.legs = g.legs = [min(a, b) for a, b in zip(f.legs, g.legs)]
        if before == [tuple(f.legs) for f in good]:
            bad = 0
            for f, g, p in corners:
                x = np.cross(f.tw, g.tw)
                angle = float(np.arctan2(np.linalg.norm(x), f.tw @ g.tw))
                try:
                    least[id(f), id(g)] = _revolved(_blade(p, f.tw, f.tm, f.legs), p, x / np.linalg.norm(x), angle)
                except Exception:  # noqa: BLE001 - OpenCascade turns no section whose end it takes for a pole's (0.35 by 0.3 mm): a hair less does
                    f.legs, bad = [0.985 * f.legs[0], 0.99 * f.legs[1]], bad + 1
            if not bad:
                break
    out += least.values()
    for f in good:
        if f.circle:
            o, x, angle = f.circle
            # (the normals are the middle's: turned back to where the arc starts)
            tw, tm = (_turn(t, x, -0.5 * angle) for t in (f.tw, f.tm))
            out.append(_revolved(_blade(f.a, tw, tm, f.legs), o, x, angle))
        else:
            out.append(_solidify(BRepPrimAPI_MakePrism(_blade(f.a, f.tw, f.tm, f.legs), gp_Vec(*(float(q) for q in f.b - f.a))).Shape()))
    return out, left


def _joined(shape, add):
    """`shape` with `add` on it, or None where OpenCascade makes no sound solid of it."""
    from .step import shape_valid
    had, most = volume(shape), sum(map(volume, add)) + 1e-3
    for fuzzy in (WELD, 1e-7, 1e-4):
        t = _bool("fuse", shape, add, fuzzy)
        if -1e-4 < volume(t) - had < most and len(_all(t, "solid")) == 1 and shape_valid(t):
            return t
    return None


def _added(shape, add, left):
    """`shape` with as many of `add` on it as it takes; the rest go to `left`."""
    if (t := _joined(shape, add)) is not None:
        return t
    if len(add) == 1:
        left += add
        return shape
    n = len(add) // 2
    return _added(_added(shape, add[:n], left), add[n:], left)


def _touching(solids, gap=1e-3):
    """The solids in groups whose boxes touch."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from scipy.sparse.csgraph import connected_components
    B = []
    for q in solids:
        b = Bnd_Box()
        BRepBndLib.AddOptimal_s(q, b)
        lo, hi = b.CornerMin(), b.CornerMax()
        B.append([[lo.X(), lo.Y(), lo.Z()], [hi.X(), hi.Y(), hi.Z()]])
    if not B:
        return []
    B = np.array(B)
    near = (B[:, None, 0] < B[None, :, 1] + gap).all(-1)
    _, c = connected_components(near & near.T, directed=False)
    return [[solids[i] for i in np.flatnonzero(c == k)] for k in range(c.max() + 1)]


def half(study, report, notes=None):
    """The half as a solid, blended, cut, and what was left without a blend."""
    b = build(study, report, notes)
    s = _all(_unify(_bool("fuse", _bool("cut", b["body"], [b["room"]]), b["mounts"])), "solid")[0]
    add, left = blends(read_feet(s, b["poly"].moved(b["wall"]).on, 0.5 * b["wall"]))
    add = [_all(_bool("common", q, [b["body"]]), "solid") for q in add]
    add = [q for qs in add for q in qs]
    whole = s
    for group in _touching(add):
        whole = _added(whole, group, left)
    out = _unify(_bool("cut", whole, b["cuts"]))
    return out, left, b


def write(study, mesh, report: dict, path: str, name=None) -> dict:
    """The half as a STEP file built from its construction, and how it stands to the delivered `mesh`: {"ok", "faces", "volume",
    "meshVolume", "cornersOff": mm the farthest corner of the STL is off it, "cornersOver": the share of them over 2 TOL, "plain": the feet
    (and blends) left without one, "unmade": what of the construction is not built here, "seconds", "why"}. Nothing delivers this yet: see the module's docstring."""
    import time

    from .halfstep import TOL
    from .sharp import mesh_distance
    from .step import shape_to_trimesh, shape_valid, write_step
    t0, out = time.time(), {"ok": False, "meshVolume": round(float(mesh.volume), 3)}
    try:
        shape, left, b = half(study, report)
    except Exception as exc:  # noqa: BLE001 - whatever OpenCascade or the recognition stops at, there is no CAD half
        return {**out, "why": f"{type(exc).__name__}: {exc}"}
    d = np.abs(mesh_distance(shape_to_trimesh(shape, deflection=0.005, angle=0.15), mesh.vertices, cap=2.0))
    out.update(volume=round(volume(shape), 3), faces=len(_all(shape, "face")), plain=len(left), unmade=b["unmade"], cornersOff=round(float(d.max()), 4),
               cornersOver=round(float((d > 2 * TOL).mean()), 4))
    if not (shape_valid(shape) and len(_all(shape, "solid")) == 1):
        out["why"] = "not one valid solid"
    elif not write_step(shape, path, name=name, verify=True).get("readBackValid"):
        out["why"] = "the file does not read back as a valid solid"
    return {**out, "ok": "why" not in out, "seconds": round(time.time() - t0, 1)}
