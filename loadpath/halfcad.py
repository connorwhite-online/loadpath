"""
A ribbed enclosure half built as a CAD solid from what it is made of; `halfstep` reads the same off its delivered mesh.

`halfstep.deliver` puts this file in place of that one (`instead`) where the solid is valid and reads back, is nowhere further from the
delivered STL than a face of its material and process may be out (dfm_reference.face_accuracy) or else from the same half read at half the
STL's grid, has what is drawn where the STL has it, goes no deeper into a part's room, and has no more joins that open, crease or jump
(`_no_worse`). Anything else, and a half the optimizer grew, keeps the file read off the mesh, and the report says why ("construction").

- The exterior is the filleted polyhedron its hull's flats and rounds are (`convex`); what it has drawn into it is cut from that. A
  lathe's outside or a free one is not built here.
- The room is the same with every flat moved in by the wall. Its corners are not the exterior's rounds offset, which jump in curvature as
  those do, but a curve that leaves each flat with none (`Room`): in front of the offset by 0.02 mm at most, 0.05 in a corner of three, so the
  wall is nowhere thinner. The STL keeps the offset. A half with ribs, flats that are not square, or something that stands on part of a corner
  (the desk hub's base: its lip's ends, two posts) still has the exact offset, every foot on it drawn to match. A port drawn hollow is lined a
  wall thick down to its floor, its edge rounded (`_lining`, as `skinribs.Interior.under`); another recess has the wall round it. Ribs are
  one section, `skinribs._blend`'s legs with curves that end in no curvature, carried along each wall and turned round each corner (`rib`).
- A mount is its outline's lines and arcs extruded, where that is what it is (`prism`), else its planes and cylinders; levels drawn a few um
  apart are one (`_levels`). A slot between two that a rib's width does not fit into is filled (`skinribs.between`, for both).
- Where a mount stands on the wall, a blend of the same section runs along the edge and turns round its outer corners (`blends`). It
  follows the wall round its corner (`Poly.walk`), and two that face each other go half the way each. What stands in a pocket has none.
  BRepFilletAPI makes none of these feet: legs of 0.6 mm by posts 1.2 mm wide, two runs closer than that.

The desk hub of evals/products, 2027-01-02, its halves drawn anew with the lips and straps of `lipruns.straight` (`joins`: gaps G0, creases
G1, curvature kinks; of the kinks 68 on the cover are drawn arcs that meet a flat, the designer's own rounds and their offset):

    half    joins of halfstep's file   joins here, 55cbfd3d -> now       faces    farthest from the STL
    cover   322 / 2,752 / 142          0 / 2 / 132 -> 0 / 0 / 92         198      0.27 mm   delivered
    base    229 / 3,214 / 136          4 / 53 / 162 -> 0 / 0 / 124       292      0.38 mm   delivered

The base is 0.297 mm off the half read on half the STL's grid, where 0.3 is allowed: at the corners of its lip, where it is the STL that is
0.38 mm off its own finer reading.

Round an outer corner of a mount a blend is one patch whose edge begins and ends with no curvature (`_corner`); round a drawn arc it is turned
with that arc, and meets the straight runs beside it with the arc's own jump in curvature.

Not built as skinribs.solid has it: a rib going on over the wall round a recess (it ends there, and the half is refused), the
round in plan where two ribs cross (a sharp inside corner; 0.28 mm), a rib keeping clear of a part's room, draft.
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

    def out(self, p):
        """(how far p is outside, the outward way there)."""
        r = max(self.rounds.values(), default=0.0)
        u = self.N @ p - self.D + r
        k = np.flatnonzero(u > 1e-9)
        if not len(k) or r < 1e-9:
            i = int(np.argmax(u))
            return u[i] - r, self.N[i]
        x = np.linalg.pinv(self.N[k]) @ u[k]
        return np.linalg.norm(x) - r, x / np.linalg.norm(x)

    def walk(self, p, t, leg, ok=None, steps=60):
        """From p on the surface, `leg` along it, started along t, in the plane of t and the normal at p: (how far it got while `ok`(point, way
        in), and where: the point, the way, the way in, 1 / the radius it turns in there); the last None where it went straight."""
        n = -self.out(p)[1]
        t = t - (t @ n) * n
        t /= np.linalg.norm(t)
        side, q, got, ds = np.cross(t, n), p, 0.0, leg / steps
        for _ in range(steps):
            z = q + ds * t
            for _ in range(3):
                d, m = self.out(z)
                m = m - (m @ side) * side
                z = z - d * m / (m @ m)
            if ok is not None and not ok(z, -m):
                break
            q, n, got = z, -m / np.linalg.norm(m), got + ds
            t = np.cross(n, side) * (1 if np.cross(n, side) @ t > 0 else -1)
        if abs((q - p) @ n) < 1e-7:
            return got, None
        r = max(self.rounds.values(), default=0.0)
        k = int((self.N @ q - self.D + r > 1e-7).sum())
        return got, (q, t, n, 1.0 / r if k > 1 else 0.0)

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


EASE = 1.19        # of a round's radius: how far from its corner the curve that takes its place leaves the flat


class Room(Poly):
    """`poly`'s own room where its flats stand square to each other, every round of it drawn anew as a curve that leaves each flat with no
    curvature (`_blade`'s, EASE radii long): the exact offset of a designer's plain round jumps in curvature where its arc begins, and the
    inner wall is ours. It lies in front of the offset round everywhere, by 0.02 mm at most and 0.05 in a corner at 1.8 mm, so the wall is
    nowhere thinner; no point of it bends tighter."""

    @classmethod
    def of(cls, poly):
        """None where two flats that a round joins are not square, or the rounds are not one size all round."""
        r = set(poly.rounds.values())
        N, n = poly.N, len(poly.N)
        square = [(i, j) for i in range(n) for j in range(i + 1, n) if abs(N[i] @ N[j]) < 1e-9]
        if n != 6 or len(square) != 12 or np.abs(np.abs(N).max(1) - 1).max() > 1e-9 or set(poly.rounds) != set(square) or len(r) != 1 or min(r) < 0.3:
            return None
        out = cls(poly.N, poly.D, {})
        out.leg = EASE * min(r)
        return out

    def depths(self, p):
        return self.D - self.N @ p

    def on(self, p, tol=1e-4) -> bool:
        u = self.depths(p)
        k = np.flatnonzero(u < self.leg)
        if u.min() < -tol or not len(k):
            return False
        if len(k) == 1:
            return bool(u.min() < tol)
        a, b = np.sort(u)[:2]                                # (in a corner of three, where nothing of ours stands, by its two nearest)
        return self._off(a, b)[0] < tol

    def _off(self, a, b):
        """How far (a, b), the depths under two flats, is from the curve between them, and the foot there."""
        x = np.linspace(0.0, 1.0, 801)
        C = np.column_stack([_ease(x), _ease(1.0 - x)]) * self.leg
        i = int(np.clip(np.argmin(np.hypot(C[:, 0] - a, C[:, 1] - b)), 1, 799))
        best = np.inf, None
        for q, w in ((C[i - 1], C[i]), (C[i], C[i + 1])):
            d = w - q
            z = q + np.clip((np.array([a, b]) - q) @ d / (d @ d), 0, 1) * d
            best = min(best, (float(np.hypot(*(z - [a, b]))), tuple(z)))
        return best

    def corner(self, p, tol=1e-4):
        """(i, j, t) where p is on the curve between the flats i and j, or on one of them: t from 0, where the curve leaves i, to 1 on j.
        Before 0 and past 1, the mm to there. j is None on a flat nowhere near another."""
        u = self.depths(p)
        i, j = (int(k) for k in np.argsort(u)[:2])
        if u[j] >= self.leg - tol:
            return i, j, -max(u[j] - self.leg, 0.0)
        i, j = min(i, j), max(i, j)
        x = np.linspace(0.0, 1.0, 801)
        k = int(np.argmin(np.hypot(_ease(1 - x) * self.leg - u[i], _ease(x) * self.leg - u[j])))
        lo, hi = x[max(k - 1, 0)], x[min(k + 1, 800)]
        for _ in range(60):                                  # (one of the two falls all the way, the other rises)
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if (_ease(1 - m) - _ease(m)) * self.leg < u[i] - u[j] else (lo, m)
        return i, j, 0.5 * (lo + hi)

    def inside(self, P):
        """How far each of P is within the room, mm (< 0: in the wall), by the same curves `solid` is made of: `skinribs.solid`'s inner wall.
        In a corner of three it is the distance within the patch's own sections, right to a hundredth where it is small."""
        u = self.D - P @ self.N.T
        axis = np.abs(self.N).argmax(1)
        a = np.stack([u[:, axis == k].min(1) for k in range(3)], 1)           # the depth under the nearer flat of each pair
        out, L = a.min(1), self.leg
        k = np.flatnonzero((a < L).sum(1) == 2)
        b = np.sort(a[k], axis=1)
        out[k] = self._over(b[:, 0], b[:, 1])
        k = np.flatnonzero((a < L).all(1))
        if len(k):
            q = np.maximum(a[k], 0.0) / L
            x = np.linspace(0.0, 1.0, 2001)
            s = 1.0 - np.interp(q[:, 2], _ease(x)[::-1], _ease(1 - x)[::-1])
            s_ = np.maximum(s, 1e-3)
            out[k] = np.minimum(out[k], np.maximum(s_ * self._over(*(L * (1.0 - (1.0 - q[:, i]) / s_) for i in (0, 1))), -L))
        return out

    def _over(self, a, b):
        """How far (a, b), depths under two flats, is off the curve between them, to the room's side."""
        from scipy.spatial import cKDTree
        if not hasattr(self, "_near"):
            x = np.linspace(0.0, 1.0, 4001)
            n = np.column_stack([-_ease_slope(1 - x), -_ease_slope(x)])
            self._near = (cKDTree(C := self.leg * np.column_stack([_ease(x), _ease(1 - x)])), C, n / np.linalg.norm(n, axis=1)[:, None])
        tree, C, n = self._near
        k = tree.query(np.column_stack([a, b]))[1]
        return (a - C[k, 0]) * n[k, 0] + (b - C[k, 1]) * n[k, 1]

    def walk(self, p, t, leg, ok=None, steps=60):
        """`Poly.walk`, here also with the wall from p to there, as lines and curves (`_piece`). Aslant to a corner it ends where that begins."""
        i, j, x = self.corner(p)
        n = self._in(i, j, x)
        t = t - (t @ n) * n
        t /= np.linalg.norm(t)
        ds, got, along = leg / steps, 0.0, np.cross(self.N[i], self.N[j])
        if x <= 0 and abs(t @ self.N[j]) < 1e-9 or 0 < x < 1 and abs(t @ along) > 1 - 1e-9:        # level with the corner: straight
            for _ in range(steps):
                if ok is not None and not ok(p + (got + ds) * t, n):
                    break
                got += ds
            return got, None
        if x <= 0:                                           # the corner it goes to, and whether that is square ahead
            ahead = [(self.depths(p)[k] - self.leg) / (t @ self.N[k]) for k in range(len(self.N)) if k != i and t @ self.N[k] > 1e-9]
            k = [k for k in range(len(self.N)) if k != i and t @ self.N[k] > 1e-9][int(np.argmin(ahead))]
            j, x = k, -max(self.depths(p)[k] - self.leg, 0.0)
            square = abs(t @ np.cross(self.N[i], self.N[j])) < 1e-9
            if not square or -x >= leg - 1e-9:
                for _ in range(steps):
                    z = p + (got + ds) * t
                    if got + ds > -x + 1e-9 or ok is not None and not ok(z, n):
                        break
                    got += ds
                return got, None
        # along the curve: s mm from where it begins, by a table
        X = np.linspace(0.0, 1.0, 801)
        C = self.leg * np.column_stack([_ease(X), _ease(1.0 - X)])
        S = np.r_[0.0, np.cumsum(np.hypot(*np.diff(C, axis=0).T))]
        foot = p + self.depths(p)[i] * self.N[i] + self.depths(p)[j] * self.N[j]
        one, two = -self.N[j], -self.N[i]                    # (along i off the corner, along j)

        def at(s):
            """(the point, the way on, the way into the room, t)."""
            if s <= 0:
                return foot + (self.leg - s) * one, -one, two, 0.0
            if s >= S[-1]:
                return foot + (self.leg + s - S[-1]) * two, two, one, 1.0
            q = float(np.interp(s, S, X))
            return foot + self.leg * (_ease(q) * one + _ease(1 - q) * two), _ease_slope(q) * one - _ease_slope(1 - q) * two, self._in(i, j, q), q
        s0 = x if x <= 0 else float(np.interp(x, X, S)) if x < 1 else S[-1]
        sign = 1.0 if at(s0 + 1e-9)[1] @ t > 0 else -1.0
        for _ in range(steps):
            z, _w, m, _q = at(s0 + sign * (got + ds))
            if ok is not None and not ok(z, m):
                break
            got += ds
        s1 = s0 + sign * got
        if got == 0 or max(s0, s1) <= 1e-9 or min(s0, s1) >= S[-1] - 1e-9:
            return got, None
        z, w, m, q = at(s1)
        w = sign * w / np.linalg.norm(w)
        lo, hi = sorted((s0, s1))
        back = [[at(lo)[0], at(0.0)[0]]] if lo < -1e-7 else []
        ta, tb = at(lo)[3], at(hi)[3]
        back.append(_piece([foot + self.leg * (c * one + d * two) for c, d in zip(PATH, PATH[::-1])], ta, tb))
        back += [[at(S[-1])[0], at(hi)[0]]] if hi > S[-1] + 1e-7 else []
        # (they end where the point they come from is, to the last digit)
        back = back if sign > 0 else [e[::-1] for e in back[::-1]]
        back[0][0], back[-1][-1] = p, z
        bend = 0.0
        if 0 < s1 < S[-1]:
            e = min(1e-4, q, 1 - q)
            x1, y1 = _ease_slope(q), -_ease_slope(1 - q)
            x2, y2 = ((_ease_slope(u + e) - _ease_slope(u - e)) / (2 * e) for u in (q, 1 - q))
            bend = abs(x1 * y2 - y1 * x2) / np.hypot(x1, y1) ** 3 / self.leg
        return got, (z, w, m, bend, back)

    def _in(self, i, j, x):
        """The way into the room at `corner`'s (i, j, x)."""
        if x <= 0:
            return -self.N[i]
        if x >= 1:
            return -self.N[j]
        m = _ease_slope(1 - x) * self.N[j] + _ease_slope(x) * self.N[i]
        return m / np.linalg.norm(m)

    def solid(self):
        sharp = Poly(self.N, self.D, {}).solid()
        L, corners, fill = self.leg, {}, []
        for e in _all(sharp, "edge"):
            a, b = _ends(e)
            d = (b - a) / np.linalg.norm(b - a)
            i, j = np.argsort(np.abs(self.depths(0.5 * (a + b))))[:2]
            if np.linalg.norm(b - a) < 2 * L + 0.1:
                raise RuntimeError("no room between two of the room's corners")
            from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
            from OCP.gp import gp_Vec
            go = b - a - 2 * L * d
            fill.append(_solidify(BRepPrimAPI_MakePrism(_blade(a + L * d, -self.N[i], -self.N[j], (L, L)), gp_Vec(*(float(q) for q in go))).Shape()))
            corners.setdefault(tuple(np.round(a, 4)), []).append(d)
            corners.setdefault(tuple(np.round(b, 4)), []).append(-d)
        for p, d in corners.items():
            d = sorted(d, key=lambda q: int(np.argmax(np.abs(q))))             # (as `inside` takes them)
            if len(d) != 3 or (c := _inner_corner(np.array(p), np.array(d), (L, L, L))) is None:
                raise RuntimeError("a corner of the room would not close")
            fill.append(c)
        out = _all(_unify(_bool("cut", sharp, fill)), "solid")
        if len(out) != 1:
            raise RuntimeError("the room's corners left more than one room")
        return out[0]


def room_of(exterior, wall, ribs=False):
    """The one inner wall of a half, for its STL (`skinribs.solid`) and its STEP (`build`): a `Room`, or None where it is the exterior's plain
    offset: round an exterior that is no body of square flats with one round, and in a half with ribs (`rib` goes round that offset)."""
    if ribs:
        return None
    try:
        return Room.of(convex(exterior).moved(wall))
    except RuntimeError:
        return None


PATH = (1.0, 0.7, 0.35, 0.0, 0.0, 0.0)


def _ease(x):
    """`_blade`'s curve: how far under the one flat it is, of its leg; under the other, the same the other way round."""
    from math import comb
    return sum(w * comb(5, i) * x ** i * (1 - x) ** (5 - i) for i, w in enumerate(PATH[:3]))


def _ease_slope(x):
    from math import comb
    return sum(5 * (b - a) * comb(4, i) * x ** i * (1 - x) ** (4 - i) for i, (a, b) in enumerate(pairwise(PATH)))


def _piece(P, a, b):
    """The control points of a Bezier curve between its parameters a and b."""
    def split(Q, t):
        one, two = [], []
        while len(Q):
            one.append(Q[0])
            two.append(Q[-1])
            Q = [(1 - t) * x + t * y for x, y in pairwise(Q)]
        return one, two[::-1]
    P = [np.asarray(q, float) for q in P]
    P = split(P, b)[0] if b < 1 else P
    return split(P, a / b)[1] if a > 0 else list(P)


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
    if len(flats) < 4:
        raise RuntimeError("the exterior is no body of flats with rounded edges")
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
    # (from a corner, or where its longest line begins: begun inside an arc, that one came in two)
    start = int(np.argmax(np.abs(turn)) if np.abs(turn).max() > np.radians(35) else np.argmax(np.linalg.norm(d, axis=1)))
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
    return _tangent(out, tol)


def _tangent(segs, tol):
    """`segs` of `_arcs`, where an arc runs within 3 degrees of the line it meets, tangent to it: its facets' corners are rounded, and the
    first of them no more than near where the arc began. The circle touches the lines beside it, and its ends are where it does."""
    segs, n = [list(s) for s in segs], len(segs)

    def unit(v):
        return v / max(np.linalg.norm(v), 1e-12)
    for i, s in enumerate(segs):
        if s[0] != "arc":
            continue
        a, m, b = s[1:]
        A = 2 * np.array([m - a, b - a])
        if abs(np.linalg.det(A)) < 1e-12:
            continue
        c = np.linalg.solve(A, [m @ m - a @ a, b @ b - a @ a])
        r, rows, k = np.linalg.norm(a - c), [], np.sign((m - a)[0] * (b - m)[1] - (m - a)[1] * (b - m)[0])
        for p, j in ((a, i - 1), (b, (i + 1) % n)):
            q = segs[j]
            if q[0] != "line" or j == i:
                continue
            t = unit(q[2] - q[1])
            if abs(unit(p - c) @ t) < np.sin(np.radians(3.0)):
                rows.append((j, k * np.array([-t[1], t[0]]), q[1] if j == i - 1 or (j < 0) else q[2]))      # the line, the way to the centre off it
        if not rows:
            continue
        # the nearest centre and radius to what was read, the distance to each line the radius
        M, y = np.array([[*w, -1.0] for _, w, _ in rows]), np.array([w @ p for _, w, p in rows])
        x = np.array([*c, r])
        x = x + np.linalg.pinv(M) @ (y - M @ x)
        ends = {j: x[:2] - x[2] * w for j, w, _ in rows}
        new = {1: ends.get(i - 1, a), 3: ends.get((i + 1) % n, b)}
        if i - 1 == (i + 1) % n or max(np.linalg.norm(new[1] - a), np.linalg.norm(new[3] - b)) > 50 * tol or np.linalg.norm(x[:2] - c) > 10 * tol:
            continue
        s[1], s[2], s[3] = new[1], x[:2] + x[2] * unit(m - c), new[3]
        if i - 1 in ends:
            segs[i - 1][2] = s[1]
        if (i + 1) % n in ends:
            segs[(i + 1) % n][1] = s[3]
    return [tuple(s) for s in segs]


def _outline(L, w):
    """The face within the loop of points `L`, flat across `w`, its sides lines and arcs; or None."""
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeWire,
    )
    from OCP.GC import GC_MakeArcOfCircle
    u = np.cross(w, np.eye(3)[np.argmin(np.abs(w))])
    u /= np.linalg.norm(u)
    v, low = np.cross(w, u), (L[0] @ w) * w

    def up(q):
        return _p(q[0] * u + q[1] * v + low)
    mk = BRepBuilderAPI_MakeWire()
    for s in _arcs(np.c_[L @ u, L @ v]):
        mk.Add(BRepBuilderAPI_MakeEdge(up(s[1]), up(s[2])).Edge() if s[0] == "line" else
               BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(up(s[1]), up(s[2]), up(s[3])).Value()).Edge())
    return BRepBuilderAPI_MakeFace(mk.Wire(), True).Face() if mk.IsDone() else None


def prism(mesh, axis=None):
    """`mesh` as an extruded outline of lines and arcs, or None where it is none."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec
    N, A = np.asarray(mesh.face_normals), np.asarray(mesh.area_faces)
    V = np.asarray(mesh.vertices)
    for w in [axis] if axis is not None else list(np.eye(3)) + [N[np.argmax(A)]]:
        c = np.abs(N @ w)
        if ((c > 1e-4) & (c < 1 - 1e-6) & (A > 1e-6)).any():
            continue
        t = V @ w
        lo, hi = t.min(), t.max()
        caps = t[np.asarray(mesh.faces)[(c > 0.5) & (A > 1e-6)]]           # (a side may be cut in lengths)
        if (np.minimum(caps - lo, hi - caps) > 1e-3).any():
            continue
        faces = []
        for L in _loops(mesh, w, lo):
            f = _outline(L, w)
            if f is None:
                return None
            faces.append(f)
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
    """(what is drawn into the exterior and has its wall round it, as meshes; the ports that are lined a wall thick down to their own
    floor: (opening, axis, sign, where)), as `skinribs.Interior._filled` has them."""
    from .shapes import MeshShape, trimesh_from_manifold
    from .sharp import exact_manifold
    from .skinribs import Interior, _exact
    from .spec import skin_openings
    it = Interior.__new__(Interior)
    ops = study.raw["skin"].get("openings") if isinstance(study.raw["skin"], dict) else None
    it.study, it.ext, it.wall0, it.openings = study, _exact(ext, 2 * wall), wall, skin_openings(ops, ext, study.base_dir) if ops else []
    left = exact_manifold(MeshShape(mesh.convex_hull)) - exact_manifold(it._filled(ops))
    for _, port, *_ in it.lined:
        left = left - exact_manifold(port)
    return [trimesh_from_manifold(q) for q in left.decompose() if q.volume() > 0.05], [(_tm(port), *floor) for _, port, *floor in it.lined]


def _lining(port, axis, sign, floor, wall, floors, beside=(), b=0.0, seams=()):
    """[solids]: the wall round a port drawn hollow: its outline a wall wider, from outside to the port's floor, where its edge is rounded as
    a rib's top is. The floor is the drawn one of `floors` where that is near what was read. Between it and a part `beside` that stands
    on the same wall, what a disc as wide as a rib (`b`) does not go into is the lining's too, as in `skinribs.solid`. `seams`: [(axis, at, sign)] the
    faces the halves part at: a part that ends there is taken to go on past it, as the lining does. (The wedge between the two was
    filled from the stop's top corner, in an arc that came out 0.13 degrees off level with the parting face.)"""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffset
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.GeomAbs import GeomAbs_Arc
    from OCP.gp import gp_Vec
    from OCP.TopAbs import TopAbs_WIRE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    w = sign * np.eye(3)[axis]
    at = min(floors, key=lambda z: abs(z - floor), default=floor)
    at = at if abs(at - floor) < 0.25 * wall else floor
    out = []
    for m in port.split(only_watertight=False):
        p = prism(m, np.eye(3)[axis])
        if p is None:
            raise RuntimeError("a lined port that is no outline carried straight on")
        cap = max((f for f in _all(p, "face") if (q := _amid(f)) is not None and q[1] @ w > 0.999), key=area)
        def wider(f, t):
            mk = BRepOffsetAPI_MakeOffset(f, GeomAbs_Arc)
            mk.Perform(float(t))
            return BRepBuilderAPI_MakeFace(TopoDS.Wire(TopExp_Explorer(mk.Shape(), TopAbs_WIRE).Current()), True).Face()
        face, here, start = wider(cap, wall), float(_amid(cap)[0] @ w), float((np.asarray(m.vertices) @ w).min())
        for q in beside:
            # (its outline a little way under the floor, and at the wall: the less of the two is there all the way)
            cut = [_section(q, w, sign * at - x, here) for x in (0.02, 0.5 * wall)]
            if None in cut or volume(_bool("common", _slab(face, w), [_slab(wider(min(cut, key=area), b), w)])) < 1e-4:
                continue
            side = min(cut, key=area)
            for k, z, up in seams:
                if k != axis and abs(max(up * x[k] for e in _all(side, "edge") for x in _ends(e)) - up * z) < 1e-3:
                    side = max(_all(_joined_flat(side, _moved(side, 2 * wall * up * np.eye(3)[k])), "face"), key=area)
            both = _all(_joined_flat(face, side), "face")
            if len(both) == 1:
                face = _valleys(both[0], wider, 0.125 * wall)
        face = _moved(face, (start - here) * w)
        s = _solidify(BRepPrimAPI_MakePrism(face, gp_Vec(*(float(q) for q in (sign * at - start) * w))).Shape())
        # its edge at the floor: what the rounding takes off, along each line and round each arc
        off = []
        for e, F in _by_edge(s):
            p, N = _normals(e, F)
            if abs(p @ w - sign * at) > 1e-5 or len(F) != 2:
                continue
            k = int(np.argmax([n @ w for n in N]))
            if N[k] @ w < 0.999 or abs(N[1 - k] @ w) > 1e-6:
                continue
            f = Foot()
            _edge(f, e)
            f.legs, f.tw, f.tm = [0.35 * wall] * 2, -N[1 - k], -w       # (both into the lining)
            off += _run(f)
        s = _bool("cut", s, off)
        out += _all(s, "solid")
    return out


def _valleys(face, wider, deep):
    """An outline with each corner that looks in filled by the arc that touches both its sides and whose middle is `deep` off them: where the
    parabola `skinribs._blend` fills it with has it. (One radius for all, that of a square corner, left 0.40 mm where a rib meets the
    round of a port's lining at 130 degrees.)"""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt, gp_Vec

    def off(p, shapes):
        v = BRepBuilderAPI_MakeVertex(_p(p)).Vertex()
        return min(BRepExtrema_DistShapeShape(v, q).Value() for q in shapes)
    edges, at, out = _all(face, "edge"), [], face
    for e in edges:
        c, two = BRepAdaptor_Curve(e), []
        for u, way in ((c.FirstParameter(), 1), (c.LastParameter(), -1)):
            q, d = gp_Pnt(), gp_Vec()
            c.D1(u, q, d)
            two.append((_p3(q), way * np.array([d.X(), d.Y(), d.Z()]) / d.Magnitude()))
        at += two
    for i, (p, t) in enumerate(at):
        for q, u in at[i + 1:]:
            if np.linalg.norm(p - q) > 1e-4 or not -0.995 < t @ u < 0.98:
                continue
            m = (t + u) / np.linalg.norm(t + u)
            if off(p + 0.02 * m, [face]) < 1e-5:             # (the outline's own way there: an outer corner)
                continue
            r = deep / (1 - np.sqrt(0.5 * (1 - t @ u)))      # (what it is between two straight sides)
            fill = None
            for _ in range(6):
                more = _all(_bool("cut", wider(wider(face, r), -r), [face]), "face")
                fill = min(more, key=lambda f: off(p, [f]), default=None)
                if fill is None:
                    break
                mid = [x for x in (_middle(e) for e in _all(fill, "edge")) if off(x, edges) > 1e-4]
                got = max((off(x, edges) for x in mid), default=0.0)
                if got <= 0 or abs(got / deep - 1) < 0.01:
                    break
                r *= deep / got
            if fill is not None:
                out = _joined_flat(out, fill)
                out = max(_all(out, "face"), key=area)
    return out


def _middle(e):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    c = BRepAdaptor_Curve(e)
    return _p3(c.Value(0.5 * (c.FirstParameter() + c.LastParameter())))


def _slab(face, w):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec
    return _solidify(BRepPrimAPI_MakePrism(face, gp_Vec(*(float(q) for q in w))).Shape())


def _joined_flat(f, g):
    """Two faces in one plane as one."""
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    g = g if _amid(f)[1] @ _amid(g)[1] > 0 else g.Reversed()
    u = ShapeUpgrade_UnifySameDomain(_bool("fuse", f, [g]), True, True, False)
    u.Build()
    return u.Shape()


def _section(mesh, w, level, here):
    """The outline of `mesh` across `w` at `level`, as a face put at `here`; None where it has none, or more than one."""
    import trimesh
    cut = trimesh.intersections.slice_mesh_plane(mesh, -w, level * w, cap=True)
    if not len(cut.faces):
        return None
    cut.merge_vertices()
    loops = _loops(cut, w, float(level))
    if len(loops) != 1:
        return None
    f = _outline(loops[0], w)
    return None if f is None else _moved(f, (here - level) * w)


def _moved(shape, by):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf, gp_Vec
    from OCP.TopoDS import TopoDS
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(*(float(q) for q in by)))
    return TopoDS.Face(BRepBuilderAPI_Transform(shape, t, True).Shape())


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


def _exterior(study):
    """The designer's exterior, whole."""
    from .shapes import shape_from_spec
    raw = study.raw["skin"]
    return shape_from_spec(raw["of"], study.base_dir) if isinstance(raw, dict) and raw.get("of") else study.design_space[0]


def build(study, report, notes=None, smooth=True):
    """{"sharp": the half with no fillet, "room": Poly, "mounts": [solids], "cuts": [solids], "half"}."""
    from .shapes import MeshShape, trimesh_from_manifold
    from .sharp import exact_manifold
    from .skinribs import between
    from .step import shape_to_trimesh
    notes = [] if notes is None else notes
    raw = study.raw["skin"]
    wall, b = float(report["wall"]), float(report["ribWidth"])
    half, ext = study.design_space[0], _exterior(study)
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
    ribs = [(int(a), float(c), float(h)) for a, c, h in report.get("ribPlanes") or [] if h >= 0.05]
    inner = (room_of(E, wall, bool(ribs)) if smooth else None) or hull.moved(wall)
    room = inner.solid()
    if ribs:
        room = _bool("cut", room, [q for a, c, h in ribs for q in rib(hull.moved(wall), a, c, h, b, 0.25 * wall)])
    # a recess the exterior is drawn with (a port's mouth) has the wall round it too, where skinribs measures the wall from its faces
    deep, ports = _recesses(study, ext, E, wall)
    lined = [_grown(q, wall) for m in deep for q in drawn(m, notes)]
    stand = [m.shape for m in study.preserve if m.id != "skin"]
    meshes = [_tm(m) for m in stand] + between(stand, [k.shape for k in study.keep_out if k.opening not in ("cut", "air") and not k.bore], b)
    flats = [(int(k), float(d * n[k])) for t in (0.0, wall) for n, d in zip(hull.N, hull.D - t) for k in [np.argmax(np.abs(n))] if abs(n[k]) > 1 - 1e-9]
    levels = _levels(meshes, flats + [(k, v) for q in far for k, v in enumerate(q)])
    # (as the mounts below are drawn: 1e-5 mm off the side it touches, an arc ended 0.003 mm short of it)
    beside = [q for m in meshes for q in _snapped(m, levels).split(only_watertight=False)]
    seams = [(k, float(z[k]), s_) for z, e, s_ in ((lo, elo, -1.0), (hi, ehi, 1.0)) for k in range(3) if abs(z[k] - e[k]) > 1e-3]
    for port, axis, sign, floor in ports:
        n = np.asarray(E.face_normals)[:, axis]
        # (the floor looks back at the way in)
        floors = np.unique(np.round(np.asarray(E.triangles_center)[np.abs(n + sign) < 1e-6, axis], 5))
        lined += _lining(port, axis, sign, floor, wall, floors, beside, b, seams)
    room = _bool("cut", room, lined)
    unmade = ["where a rib meets the wall round a recess it ends there: skinribs takes it over"] if ribs and lined else []
    if float(report.get("swell") or 0.0) > 0.01:
        unmade.append("the wall swells round a mount")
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
    each = [drawn(_snapped(m, levels), notes) for m in meshes]
    # (one drawn right through the wall ends within it: its own facets' round and the exterior's, 0.4 degrees apart, met in a crease outside)
    within, skinned = hull.moved(0.4 * wall).solid(), _bool("cut", body, [room])
    each = [[_held_in(q, within, skinned) for q in qs] for qs in each]
    mounts = [q for qs in each for q in qs]
    # what stands in a pocket behind the skin keeps its edges (skinribs.solid: a fillet there was cut off at the pocket's sides)
    bare = [q for m, qs in zip(meshes, each) if _in_pocket(m, ext, skin, into) for q in qs]
    mounts += [q for m in _bridges(mounts, room, wall, 0.25 * wall, b) for q in _all(_bool("common", m, [body]), "solid")]
    return {"body": body, "room": room, "mounts": mounts, "cuts": cut, "bare": bare, "lined": lined, "poly": hull, "inner": inner, "wall": wall, "far": far, "unmade": unmade}


def _held_in(mount, within, wall):
    """`mount` without what it has past `within`, where that is all in the wall anyway."""
    over = _bool("cut", mount, [within])
    if volume(over) < 1e-6 or volume(_bool("cut", over, [wall])) > 1e-5:
        return mount
    got = _all(_bool("common", mount, [within]), "solid")
    return got[0] if len(got) == 1 else mount


def _in_pocket(m, ext, skin, into):
    lo, hi = m.bounds
    P = np.array(np.meshgrid(*np.c_[lo, hi])).reshape(3, -1).T
    P = P[-np.asarray(ext.sdf(P)) > skin]
    return bool(len(P)) and any((np.asarray(k.shape.sdf(P)) < 0.1).all() for k, _ in into if (-np.asarray(ext.sdf(np.asarray(_.vertices))) > skin - 0.05).all())


def _bridges(mounts, room, wall, gap, b):
    """What fills the gaps under `gap` between a mount and the wall it is drawn along: no powder leaves them, and skinribs.solid's fillet
    shuts them; and one that a rib's width (`b`) does not go into, from half a cube of that, as its `joined_up` does (behind a stop whose
    back leans off the wall, up to 0.4 mm: left open at one end of it). The face that looks at the wall, carried on into it."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
    from OCP.gp import gp_Vec
    at, out = _inside(room), []
    for m in mounts:
        for f in _all(m, "face"):
            got = _amid(f)
            if got is None or area(f) <= 0.25 * wall * wall:
                continue
            p, n = got
            # (all of it: one that leans off the wall it ends at left a slit 0.07 mm wide behind a post, shut by its own blends)
            gaps = [next((x for x in np.arange(0.01, b, 0.01) if not at(q + x * m)), np.inf) for q, m in (*_spots(f), *_spots(f, FINE)) if at(q + 1e-4 * m)]
            far = max(gaps) if gaps and np.isfinite(max(gaps)) else None
            if far is not None and (far <= gap or area(f) * np.mean(gaps) > 0.5 * b ** 3):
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


FINE = tuple(np.linspace(0.02, 0.98, 25))       # (a stop's back that runs into the wall lay free of it over 0.6 mm of 9, 0.05 off: a pocket at one end)


def _spots(f, at=(0.5, 0.3, 0.7, 0.1, 0.9)):
    """[(a point on a face, the outward normal there)], the middle first."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepLProp import BRepLProp_SLProps
    from OCP.BRepTopAdaptor import BRepTopAdaptor_FClass2d
    from OCP.gp import gp_Pnt2d
    from OCP.TopAbs import TopAbs_IN, TopAbs_REVERSED
    s, k = BRepAdaptor_Surface(f), BRepTopAdaptor_FClass2d(f, 1e-7)
    for t in at:
        for q in at:
            u = s.FirstUParameter() + t * (s.LastUParameter() - s.FirstUParameter())
            v = s.FirstVParameter() + q * (s.LastVParameter() - s.FirstVParameter())
            if k.Perform(gp_Pnt2d(u, v)) == TopAbs_IN:
                x = BRepLProp_SLProps(s, u, v, 1, 1e-6)
                if x.IsNormalDefined():
                    n = x.Normal()
                    yield _p3(x.Value()), np.array([n.X(), n.Y(), n.Z()]) * (-1 if f.Orientation() == TopAbs_REVERSED else 1)


def _curve(e) -> str:
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    return str(BRepAdaptor_Curve(e).GetType()).split(".")[-1]


def _amid(f):
    """(a point well inside a face, the outward normal there), or None."""
    return next(_spots(f), None)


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


def _on_any(solids):
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_ON
    ks = [BRepClass3d_SolidClassifier(q) for q in solids]

    def at(p):
        for k in ks:
            k.Perform(_p(p), 1e-4)
            if k.State() == TopAbs_ON:
                return True
        return False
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
    the circle it is on (centre, axis, angle) or None, and the legs of its blend. `bend`: where it crosses one of `Room`'s corners (`_bend`)."""
    bend = None


def _edge(f, e):
    """Of a Foot what its edge says: the ends, the middle, the tangent there, the circle."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line
    from OCP.gp import gp_Pnt, gp_Vec
    c = BRepAdaptor_Curve(e)
    q, v = gp_Pnt(), gp_Vec()
    c.D1(0.5 * (c.FirstParameter() + c.LastParameter()), q, v)
    T = np.array([v.X(), v.Y(), v.Z()])
    f.e, f.p, f.T, f.circle = e, _p3(q), T / np.linalg.norm(T), None
    f.a, f.b = _ends(e)
    if c.GetType() == GeomAbs_Circle:
        k = c.Circle()
        x = k.Axis().Direction()
        f.circle = (_p3(k.Location()), np.array([x.X(), x.Y(), x.Z()]), float(c.LastParameter() - c.FirstParameter()))
        f.a = _p3(c.Value(c.FirstParameter()))
    elif c.GetType() != GeomAbs_Line:                        # (a flat cuts a curved corner square across in a line that is none by name)
        way, u, v = f.b - f.a, c.FirstParameter(), c.LastParameter()
        off = max(np.linalg.norm(np.cross(_p3(c.Value(u + k * (v - u))) - f.a, way)) for k in (0.25, 0.5, 0.75)) / max(np.linalg.norm(way), 1e-9)
        f.circle = None if off < 1e-5 else "free"


def _bends(torn, room, at, r):
    """[Foot]: one for each run of the edges `torn`, which lie end to end on one flat side of a mount and on one curved corner of the `room`.
    `f.bend`: the corner's line where that side meets it, the ways off it along the two flats, how far the curve begins, and from where to
    where on it the foot goes (0 to 1: all of it). What lies on no such corner is left in `torn`."""
    runs, left = {}, []
    for f in torn:
        ends = [room.corner(q, 2e-3) for q in (f.a, f.p, f.b)]
        i, j, x = ends[1]
        if not 0 < x < 1 or max(abs(room.N[k] @ f.m) for k in (i, j)) > 1e-6 or room.depths(f.p)[[k for k in range(len(room.N)) if k not in (i, j)]].min() < room.leg - 2e-3:
            left.append(f)
            continue
        span = []
        for q in (f.a, f.b):
            u = room.depths(q)
            span.append(0.0 if u[j] > room.leg - 2e-3 else 1.0 if u[i] > room.leg - 2e-3 else room.corner(q)[2])
        runs.setdefault((i, j, tuple(np.round(f.m, 6) + 0.0), round(float(f.p @ f.m), 3)), []).append((min(span), max(span), f))
    out = []
    for (i, j, _m, _d), got in runs.items():
        got.sort(key=lambda q: q[:2])
        while got:
            a, b, f = got.pop(0)
            while got and got[0][0] < b + 2e-3:
                b = max(b, got.pop(0)[1])
            u = room.depths(f.p)
            f.bend, f.circle, f.tw = (f.p + room.N[i] * u[i] + room.N[j] * u[j], -room.N[j], -room.N[i], room.leg, a, b), None, f.m / np.linalg.norm(f.m)
            rows = _rows(f, 1.0, 1.0)
            f.a, f.b = rows[1][0], rows[1][-1]
            # along the corner nothing bends: as far as it is free, half the way to what stands beside it
            free = 2 * r
            for t in (a + 0.02, 0.5 * (a + b), b - 0.02):
                n, z = room._in(i, j, t), _at(f.bend, t)
                x = next((x for x in np.arange(0.02, 2 * r + 0.02, 0.02) if at(z + x * f.tw + 2e-3 * n)), np.inf)
                free = min(free, x)
            f.legs, f.ends, f.room = [min(r, 0.5 * free), f.legs[1]], (None, None), room
            out.append(f)
    torn[:] = left
    return out


def _at(bend, t):
    p, one, two, L, *_ = bend
    return p + L * (_ease(1 - t) * two + _ease(t) * one)


def _rows(f, u, v):
    """(the control points of the blend of Foot f across a curved corner, legs u and v: six along the corner by six across; those of its foot
    line, and of its upper edge)."""
    p, one, two, L, a, b = f.bend
    path = [c * one + d * two for c, d in zip(PATH, PATH[::-1])]
    foot, ups = _piece([p + L * q for q in path], a, b), _piece([one + two - q for q in path], a, b)
    # where the mount ends on the corner the way up is its own edge's, from half the way on; all the way, where it is so at the other end too
    far = {k: ups[5 - 5 * k] for k in (0, 1)}
    for k, up in getattr(f, "up", {}).items():
        same = np.linalg.norm(far[k] - up) < 1e-6
        for i in range(6) if same else range(3) if k == 0 else range(3, 6):
            ups[i] = up

    def row(x, y):
        return [q + y * up + x * f.tw for q, up in zip(foot, ups)]
    return [row(u * q, 0.0) for q in PATH[:3]] + [row(0.0, v * q) for q in PATH[2::-1]], row(0.0, 0.0), row(0.0, v)


def _round_bend(f):
    """The blend of Foot f across a curved corner of the room: the section of the runs it joins, its every height carried along the corner's own
    curve that much further in, legs as much shorter. One patch of degree 5 by 5: at both ends it goes off along the flat and has no curvature
    across, as the runs there."""
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeSolid,
        BRepBuilderAPI_MakeWire,
        BRepBuilderAPI_Sewing,
    )
    from OCP.Geom import Geom_BezierCurve, Geom_BezierSurface
    from OCP.OCP.collections import Array1_gp_Pnt, Array2_gp_Pnt
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from .step import shape_valid

    def patch(rows):
        g = Array2_gp_Pnt(1, len(rows), 1, 6)
        for i, r in enumerate(rows):
            for j, q in enumerate(r):
                g.SetValue(i + 1, j + 1, _p(q))
        return BRepBuilderAPI_MakeFace(Geom_BezierSurface(g), 1e-7).Face()

    def curve(r):
        g = Array1_gp_Pnt(1, 6)
        for j, q in enumerate(r):
            g.SetValue(j + 1, _p(q))
        return BRepBuilderAPI_MakeEdge(Geom_BezierCurve(g)).Edge()
    grid, low, high = _rows(f, *f.legs)
    foot = grid[0]
    sew = BRepBuilderAPI_Sewing(1e-6)
    sew.Add(patch(grid))
    sew.Add(patch([foot, low]))
    side = BRepBuilderAPI_MakeWire(curve(low))
    for e in (BRepBuilderAPI_MakeEdge(_p(low[5]), _p(high[5])).Edge(), curve(high), BRepBuilderAPI_MakeEdge(_p(high[0]), _p(low[0])).Edge()):
        side.Add(e)
    sew.Add(BRepBuilderAPI_MakeFace(side.Wire(), True).Face())
    for k in (0, 5):                                          # (across the corner's own curve, wherever on it the foot ends)
        sew.Add(_blade(low[k], f.tw, (high[k] - low[k]) / np.linalg.norm(high[k] - low[k]), (f.legs[0], float(np.linalg.norm(high[k] - low[k])))))
    sew.Perform()
    ex = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL)
    if not ex.More():
        raise RuntimeError("a blend across the room's corner would not close")
    s = _solidify(BRepBuilderAPI_MakeSolid(TopoDS.Shell(ex.Current())).Solid())
    if not shape_valid(s) or volume(s) <= 0:
        raise RuntimeError("a blend across the room's corner is no solid")
    return s


def _run(f, past=None, by=0.0):
    """[solids]: the blend along one edge: its section carried along a line, or turned about a circle's axis. `past`, `by`: instead of along the edge,
    on from that end of it, so far."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.gp import gp_Vec
    if f.bend:
        if past is None:
            return [_round_bend(f)]
        # on from that end of it: the rest of the corner, and along the flat past it
        from copy import copy
        g, far = copy(f), np.linalg.norm(past - f.b) < np.linalg.norm(past - f.a)
        *c, a, b = f.bend
        g.bend = (*c, b, 1.0) if far else (*c, 0.0, a)
        more = [_round_bend(g)] if g.bend[5] - g.bend[4] > 1e-3 else []
        q, way, up = (c[0] + c[3] * c[2], c[2], c[1]) if far else (c[0] + c[3] * c[1], c[1], c[2])
        return more + [_solidify(BRepPrimAPI_MakePrism(_blade(q, f.tw, up, f.legs), gp_Vec(*(float(x) for x in by * way))).Shape())]
    if f.circle:
        o, x, angle = f.circle
        # (the ways are the middle's: turned back to where the arc starts)
        tw, tm = (_turn(t, x, -0.5 * angle) for t in (f.tw, f.tm))
        return [_revolved(_blade(f.a, tw, tm, f.legs), o, x, angle)]
    if getattr(f, "curved", None) is not None and past is None:
        return [_curved_run(f.curved[0], f.legs[1], f.a, f.b)]
    ends, a, go = getattr(f, "ends", (None, None)), f.a, f.b - f.a
    if past is not None:
        a, go = past, (by if np.linalg.norm(past - f.b) < np.linalg.norm(past - f.a) else -by) * go / np.linalg.norm(go)
    if ends[0] is not None:                                  # (at the leg it came to have, and at this end of the edge)
        ends = (f.room.walk(a, f.tw, f.legs[0])[1], None)
    return [_solidify(BRepPrimAPI_MakePrism(_blade(a, f.tw, f.tm, f.legs, ends), gp_Vec(*(float(q) for q in go))).Shape())]


def read_feet(shape, wall_at, r, room=None, bare=None):
    """The Feet of `shape`: the edges where something meets what it stands on, by `wall_at`(point): 0 a part drawn (and what fills a slot between two), 1 a port's lining,
    2 the wall. Two of one kind meet with no fillet: the wall in its own corners, two parts as drawn. `room`: the Poly the wall is on, which a blend
    follows round its corner. `bare`(point): of what stands there none has a fillet."""
    out, torn, at = [], [], _inside(shape)

    def on_wall(p):
        return wall_at(p) == 2
    for e, F in _by_edge(shape):
        if len(F) != 2:
            continue
        p, N = _normals(e, F)
        a, b = _ends(e)
        if N[0] @ N[1] > 0.995 or np.linalg.norm(a - b) < 1e-3 or not wall_at(p):
            continue
        f = Foot()
        # (the wall's face is the one still on the wall a little way off the edge)
        _edge(f, e)
        side = []
        for i in (0, 1):
            t = np.cross(N[i], f.T)
            t *= np.sign(t @ N[1 - i])
            side.append(t / np.linalg.norm(t))
        have = [_Face(q) for q in F]
        if not all(q(p + 2e-3 * t, 1e-3) for q, t in zip(have, side)):        # an outer edge: its faces go off the other way
            continue
        on = [wall_at(p + 2e-3 * t) for t in side]
        if on[0] == on[1]:
            continue
        w = 0 if on[0] > on[1] else 1
        f.w, f.m, f.tw, f.tm = N[w], N[1 - w], side[w], side[1 - w]
        if bare is not None and bare(p):
            continue
        if isinstance(room, Room) and on[w] == 2 and f.circle == "free":
            # (what was joined out of several pieces crosses the corner in as many: one foot, `_bends`)
            f.legs = [0.0, _span(have[1 - w], p, f.tm, r)]
            torn.append(f)
            continue
        ends = [p] if f.circle else [p, 0.9 * a + 0.1 * b, 0.1 * a + 0.9 * b]
        f.legs, f.ends = [min(_span(q, x, t, r) for x in ends) for t, q in ((f.tw, have[w]), (f.tm, have[1 - w]))], (None, None)
        if f.circle and f.circle != "free":
            # (round a hollow corner it stays short of the axis, where its turn would come to a point)
            to = f.circle[0] - f.p
            far = np.linalg.norm(to - (to @ f.circle[1]) * f.circle[1])
            f.legs = [min(x, 0.9 * far) if t @ to > 0.5 * far else x for x, t in zip(f.legs, (f.tw, f.tm))]
        if room is not None and on[w] == 2 and f.circle and f.circle != "free":
            # (turned about its axis it lies flat: it ends where the wall's round begins)
            o, x, angle = f.circle
            for k in np.linspace(-0.5, 0.5, 9) * angle:
                q, t = o + _turn(p - o, x, k), _turn(f.tw, x, k)
                while f.legs[0] > LEAST and room.walk(q, t, f.legs[0], None, 24)[1] is not None:
                    f.legs[0] -= 0.02
                # (and goes half the way to what stands beside it, as a straight one does, where that leaves most of it)
                got = room.walk(q + 2e-3 * t, t, 2 * r, lambda z, n: not at(z + 2e-3 * n), 24)[0]
                if 2 * (r - SHARE) < got < 2 * r - 1e-6:
                    f.legs[0] = min(f.legs[0], 0.5 * got)
        if room is not None and on[w] == 2 and not f.circle:
            # the wall goes on past this face of it, round its corner, and past the parting face, where the half is cut off flat. What
            # stands beside it has a blend as well: each half the way, and the wall is seen between them
            def free(z, n):
                return not at(z + 2e-3 * n)
            got = min(room.walk(x, f.tw, 2 * r, free, 24)[0] for x in ends)
            f.legs[0] = leg = min(r, 0.5 * got if got < 2 * r - 1e-6 else r)
            f.room, (_, turn) = room, room.walk(p, f.tw, leg)
            while turn is not None and len(turn) > 4 and len(turn[4]) > 1 and len(turn[4][0]) == 6 and leg > 0.5 * r:
                leg -= 0.01                                  # (begun on the curve it ends on it: `_Curved`)
                f.legs[0], turn = leg, room.walk(p, f.tw, leg)[1]
            if turn is not None and turn[3] == 0.0 and len(turn) < 5:          # (past the round onto the next flat: no blend is that long)
                continue
            f.ends = (turn, None)
        out.append(f)
    if torn:
        out += _bends(torn, room, at, r)
    out += torn                                              # (what came to no whole crossing)
    for f in torn:
        f.legs, f.ends = [0.0, 0.0], (None, None)
    # round an outer corner a blend reaches what stands off it cornerwise too: a post beside a lip's end, under it
    for i, f in enumerate(out if room is not None else []):
        for g in out[i + 1:]:
            p = next((a for a in (f.a, f.b) for b in (g.a, g.b) if np.linalg.norm(a - b) < 1e-3), None)
            if p is None or f.circle or g.circle or f.bend or g.bend or f.ends[0] is not None or g.ends[0] is not None or f.w @ g.w < 0.9999 or abs(f.m @ g.m) > 0.999 \
                    or (f.a + f.b - 2 * p) @ g.m > 0 or not on_wall(p):
                continue
            got = min(room.walk(p, k * f.tw + (1 - k) * g.tw, 2 * r, lambda z, n: not at(z + 2e-3 * n), 24)[0] for k in np.linspace(0.1, 0.9, 9))
            if got < 2 * r - 1e-6:                           # (a corner's patch stands 1.04 legs out at its middle: `_corner`)
                f.legs[0], g.legs[0] = min(f.legs[0], 0.47 * got), min(g.legs[0], 0.47 * got)
    return out


SHARE = 0.25       # mm a leg may be shorter for its neighbour's sake: the run it goes on as gets the shorter leg too
LEAST = 0.12       # mm: a blend with a shorter leg than this is left out: the step there is no higher than the wall's own tolerance


def _blade(v, tw, tm, legs, ends=(None, None)):
    """The section of a blend: a face between the corner `v` and a curve that leaves the wall, and comes onto the mount, along each and with
    its curvature: none where that is flat. Its middle is where the parabola `skinribs._blend` draws has it. `ends`: for a wall that turns
    within the leg (`Poly.walk`), where the leg ends, the way there, the way off the surface, its curvature toward that."""
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeWire,
    )
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.Geom import Geom_BezierCurve
    from OCP.OCP.collections import Array1_gp_Pnt
    half, back = [], []
    for t, leg, end in zip((tw, tm), legs, ends):
        if end is None:
            half.append([v + leg * t, v + 0.7 * leg * t, v + 0.35 * leg * t])
            back.append([])
        else:
            t0, (at, t, up, k, *wall) = t, end
            half.append([at, at - 0.3 * leg * t, at - 0.65 * leg * t + 1.25 * k * (0.3 * leg) ** 2 * up])
            if wall:                                         # (the wall as `Room.walk` gives it)
                back.append(wall[0])
                continue
            # back along the wall itself: its round, and the flat before it
            o, n = at + up / k, np.cross(np.cross(t0, tm), t0)
            a = o - n / np.linalg.norm(n) * np.sign(n @ tm) / k
            m = 0.5 * (a + at) - o
            back.append([o + m / np.linalg.norm(m) / k, a])
    P = half[0] + half[1][::-1]

    def curve(P):
        c = Array1_gp_Pnt(1, 6)
        for i, q in enumerate(P):
            c.SetValue(i + 1, _p(q))
        return BRepBuilderAPI_MakeEdge(Geom_BezierCurve(c)).Edge()
    w = BRepBuilderAPI_MakeWire()
    w.Add(curve(P))
    w.Add(BRepBuilderAPI_MakeEdge(_p(P[5]), _p(v)).Edge())
    if ends[0] is not None and len(ends[0]) > 4:
        for q in back[0]:
            w.Add(curve(q) if len(q) == 6 else BRepBuilderAPI_MakeEdge(_p(q[0]), _p(q[1])).Edge())
    elif back[0]:
        mid, a = back[0]
        if np.linalg.norm(a - v) > 1e-6:
            w.Add(BRepBuilderAPI_MakeEdge(_p(v), _p(a)).Edge())
        w.Add(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(_p(a), _p(mid), _p(P[0])).Value()).Edge())
    else:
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


def _times(*polys):
    """The product of polynomials in two variables, each the (m + 1, n + 1) coefficients of its Bernstein form, as such. None of it cancels."""
    from math import comb

    from scipy.signal import convolve2d

    def scale(a):
        return np.outer([comb(a.shape[0] - 1, i) for i in range(a.shape[0])], [comb(a.shape[1] - 1, j) for j in range(a.shape[1])]).astype(float)
    out = polys[0]
    for q in polys[1:]:
        got = convolve2d(out * scale(out), q * scale(q))
        out = got / scale(got)
    return out


def _on_the_wall(C, along, s, x, h, up):
    """Control points (m, n, 3) of c(x(u, v)) + s(u, v) `along` + h(u, v) `up`, c the curve whose six points are `C`: what stands h off a wall
    that is that curve carried `along`. s, x, h as `_times` takes them, of one degree."""
    from math import comb
    one = np.ones(x.shape)
    out = 0.0
    for j, c in enumerate(C):                                # (the curve's own Bernstein form, of the polynomial x)
        b = _times(np.array([[float(comb(5, j))]]), *[x] * j, *[one - x] * (5 - j))
        out = out + b[..., None] * c
    lift = np.ones([4 * (k - 1) + 1 for k in x.shape])
    return out + _times(s, lift)[..., None] * along + _times(h, lift)[..., None] * up


ROUND = 0.34       # (`_corner`'s, at a right angle)
ROUND_ = np.array([[1, 0], [1, ROUND], [1, 2 * ROUND], [2 * ROUND, 1], [ROUND, 1], [0, 1]], float)


class _Curved:
    """What the blends at a mount's corner that stands in a curved corner of the `Room` are made of: the wall there as six points of a curve
    from the mount's own corner `p` on, `leg` mm long, and the way `up` the mount's edge. Every one of them is a height off that wall, by the
    same law, so each leaves it, and meets the next, with the same curvature, exactly: the patch round the corner is of degree 25 by 25."""

    def __init__(self, room, p, way, leg, up):
        got, end = room.walk(p, way, leg)
        i, j, a = room.corner(p)
        b = room.corner(end[0])[2] if end is not None else a
        if end is None or not 0 < a < 1 or not 0 <= b <= 1 or len(end[4]) != 1:
            raise RuntimeError("a mount's corner by the end of the room's")
        self.C, self.p, self.up, self.leg = np.array(end[4][0]), p, up, got
        self.C[0] = p
        self.g = np.cross(room.N[i], room.N[j])

    def section(self, high):
        """The blend's section across the wall's curve, as one row of points: from the wall up to the mount's edge."""
        x = np.array([PATH])
        return _on_the_wall(self.C, self.g, 0 * x, x, high * x[:, ::-1], self.up)[0]


def _face(P):
    """A Bezier patch of the control points P (m, n, 3)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_BezierSurface
    from OCP.OCP.collections import Array2_gp_Pnt
    g = Array2_gp_Pnt(1, len(P), 1, len(P[0]))
    for i, row in enumerate(P):
        for j, q in enumerate(row):
            g.SetValue(i + 1, j + 1, _p(q))
    return BRepBuilderAPI_MakeFace(Geom_BezierSurface(g), 1e-7).Face()


def _line(P):
    """An edge of the control points P: a Bezier curve, a line where there are two."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.Geom import Geom_BezierCurve
    from OCP.OCP.collections import Array1_gp_Pnt
    if len(P) == 2:
        return BRepBuilderAPI_MakeEdge(_p(P[0]), _p(P[1])).Edge()
    c = Array1_gp_Pnt(1, len(P))
    for i, q in enumerate(P):
        c.SetValue(i + 1, _p(q))
    return BRepBuilderAPI_MakeEdge(Geom_BezierCurve(c)).Edge()


def _sheet(*edges):
    """The flat face within edges end to end."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    w = BRepBuilderAPI_MakeWire()
    for e in edges:
        w.Add(_line(e))
    return BRepBuilderAPI_MakeFace(w.Wire(), True).Face()


def _closed(faces):
    """The solid within `faces`, or None."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from .step import shape_valid
    sew = BRepBuilderAPI_Sewing(1e-6)
    for f in faces:
        sew.Add(f)
    sew.Perform()
    ex = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL)
    if not ex.More():
        return None
    s = _solidify(BRepBuilderAPI_MakeSolid(TopoDS.Shell(ex.Current())).Solid())
    return s if shape_valid(s) and volume(s) > 0 else None


def _curved_run(c, high, a, b):
    """The blend along the wall's own corner from a to b, `c` a `_Curved` at a."""
    top, by, P, D = c.p + high * c.up, b - a, c.section(high), c.C - SUNK * c.up
    s = _closed([_face([q, q + by]) for q in (P, D)]
                + [_sheet((q, w), (w, w + by), (w + by, q + by), (q + by, q)) for q, w in ((top, D[0]), (P[0], D[-1]))]
                + [_sheet(P + t * by, (top + t * by, D[0] + t * by), D + t * by, (D[-1] + t * by, P[0] + t * by)) for t in (0, 1)])
    if s is None:
        raise RuntimeError("a blend in the room's corner would not close")
    return s


SUNK = 0.1         # mm such a blend goes into the wall: drawn down to the wall itself, two curves that part as a cube does were taken to cross


def _curved_corner(c, way, legs):
    """The blend round a mount's corner at c.p, from the run along the wall's curve (`way` of its blend's leg: the wall's straight one) to that
    across it."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.Geom import Geom_BezierSurface
    from OCP.Geom2d import Geom2d_BezierCurve
    from OCP.gp import gp_Pnt2d
    from OCP.OCP.collections import Array1_gp_Pnt2d, Array2_gp_Pnt
    from OCP.TopLoc import TopLoc_Location
    E, up = np.array(PATH), legs[1] * np.array(PATH[::-1])
    S = _on_the_wall(c.C, legs[0] * way, np.outer(ROUND_[:, 0], E), np.outer(ROUND_[:, 1], E), np.outer(np.ones(6), up), c.up)
    top, foot = c.p + legs[1] * c.up, c.p + legs[0] * way
    # its foot on the wall: drawn in the wall's own two ways, along its curve and along its line
    g = Array2_gp_Pnt(1, 6, 1, 2)
    for i, q in enumerate(c.C):
        g.SetValue(i + 1, 1, _p(q - SUNK * c.up))
        g.SetValue(i + 1, 2, _p(q - SUNK * c.up + legs[0] * way))
    wall, w = Geom_BezierSurface(g), BRepBuilderAPI_MakeWire()
    down = SUNK * c.up
    for P, line in ((ROUND_[:, ::-1], S[:, 0] - down), (((1, 0), (0, 0)), c.C[::-1] - down), (((0, 0), (0, 1)), (c.p - down, foot - down))):
        q = Array1_gp_Pnt2d(1, len(P))
        for i, (x, y) in enumerate(P):
            q.SetValue(i + 1, gp_Pnt2d(float(x), float(y)))
        # (drawn in both: the curve in space that OpenCascade makes of the other is 1e-5 mm off)
        e = _line(line)
        BRep_Builder().UpdateEdge(e, Geom2d_BezierCurve(q), wall, TopLoc_Location(), 1e-7)
        w.Add(e)
    P, Q, D = c.section(legs[1]), np.array([c.p + legs[0] * q * way + x * c.up for q, x in zip(PATH, up)]), c.C - down
    return _closed([_face(S), _face([S[:, 0], S[:, 0] - down]), BRepBuilderAPI_MakeFace(wall, w.Wire(), True).Face(),
                    _sheet(P, (top, D[0]), D, (D[-1], P[0])), _sheet(Q, (top, D[0]), (D[0], foot - down), (foot - down, foot))])


def _corner(p, one, two, tm, legs):
    """The blend round an outer corner at `p`, from the run that leaves the mount along `one` to that along `two`: the runs' own section, as
    wide at each height as a curve round the corner is that begins and ends with no curvature, as the runs beside it have along
    themselves. (Turned about the corner it met them with the curvature of a circle.) One patch of degree 5 by 5; None where OpenCascade
    sews no solid of it."""
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeSolid,
        BRepBuilderAPI_MakeWire,
        BRepBuilderAPI_Sewing,
    )
    from OCP.Geom import Geom_BezierCurve, Geom_BezierSurface
    from OCP.OCP.collections import Array1_gp_Pnt, Array2_gp_Pnt
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from .step import shape_valid
    c = float(one @ two)
    k = 0.34 * np.sqrt((1 - c) / (1 + c))                    # (of the way to where the two runs' edges meet, and as far again: at 0.3 it turned
    # most at two places, flatter between them)
    a, b = ((v - c * u) / np.linalg.norm(v - c * u) for u, v in ((one, two), (two, one)))
    round_ = [one, one + k * a, one + 2 * k * a, two + 2 * k * b, two + k * b, two]
    across = [(legs[0] * q, 0.0) for q in (1.0, 0.7, 0.35)] + [(0.0, legs[1] * q) for q in (0.35, 0.7, 1.0)]

    def curve(P):
        q = Array1_gp_Pnt(1, 6)
        for i, x in enumerate(P):
            q.SetValue(i + 1, _p(x))
        return BRepBuilderAPI_MakeEdge(Geom_BezierCurve(q)).Edge()
    grid = Array2_gp_Pnt(1, 6, 1, 6)
    for i, r in enumerate(round_):
        for j, (x, y) in enumerate(across):
            grid.SetValue(i + 1, j + 1, _p(p + x * r + y * tm))
    sew = BRepBuilderAPI_Sewing(1e-6)
    sew.Add(BRepBuilderAPI_MakeFace(Geom_BezierSurface(grid), 1e-7).Face())
    for r in (one, two):
        sew.Add(_blade(p, r, tm, legs))
    w = BRepBuilderAPI_MakeWire(curve([p + legs[0] * r for r in round_]))
    w.Add(BRepBuilderAPI_MakeEdge(_p(p + legs[0] * two), _p(p)).Edge())
    w.Add(BRepBuilderAPI_MakeEdge(_p(p), _p(p + legs[0] * one)).Edge())
    sew.Add(BRepBuilderAPI_MakeFace(w.Wire(), True).Face())
    sew.Perform()
    ex = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL)
    if not ex.More():
        return None
    s = BRepBuilderAPI_MakeSolid(TopoDS.Shell(ex.Current())).Solid()
    s = _solidify(s)
    return s if shape_valid(s) and volume(s) > 0 else None


def _inner_corner(p, d, legs):
    """What fills the corner at `p` that three flats square to each other make, `d` the ways into the open along their three edges: as far
    along each as the blends of the other two reach (`legs`). In it the section of the blend along d[2], moved up that edge, shrinks toward
    the far corner of its square as the other two blends' sections do: one patch of degree 5 by 5 that meets all three with their tangents and
    with no curvature across, and comes down to a point on the flat square to d[2]. (Each run on to the others, mitred, left a notch where
    `skinribs.solid` has the deepest fill: 0.3 mm beside a snap hook of a desk hub.)"""
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeSolid,
        BRepBuilderAPI_MakeWire,
        BRepBuilderAPI_Sewing,
    )
    from OCP.Geom import Geom_BezierCurve, Geom_BezierSurface
    from OCP.OCP.collections import Array1_gp_Pnt, Array2_gp_Pnt
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from .step import shape_valid
    A = np.asarray(d, float) * np.asarray(legs, float)[:, None]
    a = np.array([1.0, 0.7, 0.35, 0.0, 0.0, 0.0])
    b = a[::-1]

    def at(x, y, z):
        return p + np.array([x, y, z]) @ A

    def curve(P):
        q = Array1_gp_Pnt(1, 6)
        for i, x in enumerate(P):
            q.SetValue(i + 1, _p(x))
        return BRepBuilderAPI_MakeEdge(Geom_BezierCurve(q)).Edge()

    def line(u, v):
        return BRepBuilderAPI_MakeEdge(_p(at(*u)), _p(at(*v))).Edge()
    grid = Array2_gp_Pnt(1, 6, 1, 6)
    for i in range(6):
        for j in range(6):
            grid.SetValue(i + 1, j + 1, _p(at(1 - (1 - a[j]) * (1 - b[i]), 1 - (1 - b[j]) * (1 - b[i]), a[i])))
    sew = BRepBuilderAPI_Sewing(1e-6)
    sew.Add(BRepBuilderAPI_MakeFace(Geom_BezierSurface(grid), 1e-7).Face())
    # the three sections it begins at, each a face of the block the corner is, and the three flats
    for edge, u, v, o in ((curve([at(x, y, 1) for x, y in zip(a, b)]), (1, 0, 1), (0, 1, 1), (0, 0, 1)),
                          (curve([at(1, y, z) for y, z in zip(b, a)]), (1, 0, 1), (1, 1, 0), (1, 0, 0)),
                          (curve([at(x, 1, z) for x, z in zip(b, a)]), (0, 1, 1), (1, 1, 0), (0, 1, 0))):
        w = BRepBuilderAPI_MakeWire(edge)
        w.Add(line(v, o))
        w.Add(line(o, u))
        sew.Add(BRepBuilderAPI_MakeFace(w.Wire(), True).Face())
    for q in (((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)), ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)), ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))):
        w = BRepBuilderAPI_MakeWire()
        for u, v in pairwise((*q, q[0])):
            w.Add(line(u, v))
        sew.Add(BRepBuilderAPI_MakeFace(w.Wire(), True).Face())
    sew.Perform()
    ex = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL)
    if not ex.More():
        return None
    s = _solidify(BRepBuilderAPI_MakeSolid(TopoDS.Shell(ex.Current())).Solid())
    return s if shape_valid(s) and volume(s) > 0 else None


def _inner_corners(good):
    """[solids]: `_inner_corner` at each point where three straight blends meet between three flats square to each other, the blends cut
    back to where it begins."""
    ends, out = {}, []
    for f in good:
        if not f.circle and not f.bend and f.ends[0] is None:
            for p, q in ((f.a, f.b), (f.b, f.a)):
                ends.setdefault(tuple(np.round(p, 3) + 0.0), []).append((f, p, q))
    for met in ends.values():
        if len(met) != 3:
            continue
        L = [np.linalg.norm(q - p) for _f, p, q in met]
        d = np.array([(q - p) / x for (_f, p, q), x in zip(met, L)])
        # how far the blends beside an edge reach along each of its flats
        legs, sure = np.full(3, np.nan), np.abs(d @ d.T - np.eye(3)).max() < 1e-6
        for i, (f, _p0, _q) in enumerate(met):
            for t, leg in zip((f.tw, f.tm), f.legs):
                k = int(np.argmax(d @ t))
                sure &= k != i and d[k] @ t > 1 - 1e-6 and not abs(legs[k] - leg) > 1e-6
                legs[k] = leg
        if not sure or not np.isfinite(legs).all() or any(x < 2 * leg for x, leg in zip(L, legs)):
            continue
        p = np.mean([p for _f, p, _q in met], axis=0)
        if (s := _inner_corner(p, d, legs)) is None:
            continue
        out.append(s)
        for (f, p0, _q), w, leg in zip(met, d, legs):
            if p0 is f.a:
                f.a = f.a + leg * w
            else:
                f.b = f.b + leg * w
    return out


def _side_at(f, p):
    """The mount's outward normal at the end `p` of a foot."""
    if not f.circle:
        return f.m
    return _turn(f.m, f.circle[1], 0.5 * f.circle[2] * (-1 if np.linalg.norm(p - f.a) < 1e-3 else 1))


def _in_the_rooms_corner(f, g, p):
    """The blend round the corner at `p` of a mount that stands in a curved corner of the `Room`, between its foot along that curve and the one
    across; or None, where it is none such."""
    if g.bend:
        f, g = g, f
    if not f.bend or g.bend or g.ends[0] is None or len(g.ends[0]) < 5:
        return None
    up = np.cross(f.m, g.m)
    up *= np.sign(up @ g.tm) / np.linalg.norm(up)
    try:
        c = _Curved(g.room, p, g.tw, g.legs[0], up)
        at = _Curved(g.room, g.a, g.tw, g.legs[0], up)
        q = _curved_corner(c, f.tw, f.legs)
    except RuntimeError:
        return None
    if q is not None:
        f.up = {**getattr(f, "up", {}), int(np.linalg.norm(p - f.b) < np.linalg.norm(p - f.a)): up}
        g.curved = (at,)
    return q


def blends(feet_):
    """([solids], [the feet left without]): a blend along each foot, and round each outer corner between two."""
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
            if f.circle or g.circle or f.bend or g.bend:
                if abs(_side_at(f, p) @ _side_at(g, p)) > 0.999 and max(abs(a - b) for a, b in zip(f.legs, g.legs)) < SHARE:
                    runs.append((f, g, p))
            elif f.w @ g.w > 0.999 and f.m @ g.m > 0.999:
                runs.append((f, g, p))
    out, least = [], {}
    corners = []
    for i, f in enumerate(good):
        for g in good[i + 1:]:
            p = meet(f, g)
            if p is None or f.circle or g.circle or f.bend and g.bend or not (f.bend or g.bend) and f.w @ g.w < 0.9999 or abs(f.m @ g.m) > 0.999:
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
                if (q := _in_the_rooms_corner(f, g, p)) is not None:
                    least[id(f), id(g)] = [q]
                    continue
                if f.bend or g.bend or f.ends[0] is not None or g.ends[0] is not None:          # (the wall turns under one of them: the two mitred)
                    one, two = (_run(f, p, 1.5 * f.legs[0]), _run(g, p, 1.5 * f.legs[0]))
                    least[id(f), id(g)] = [q for x in one for q in _all(_bool("common", x, two), "solid")]
                    continue
                x = np.cross(f.tw, g.tw)
                angle = float(np.arctan2(np.linalg.norm(x), f.tw @ g.tw))
                if angle < np.radians(120) and (q := _corner(p, f.tw, g.tw, f.tm, f.legs)) is not None:
                    least[id(f), id(g)] = [q]
                    continue
                try:
                    least[id(f), id(g)] = [_revolved(_blade(p, f.tw, f.tm, f.legs), p, x / np.linalg.norm(x), angle)]
                except Exception:  # noqa: BLE001 - OpenCascade turns no section whose end it takes for a pole's (0.35 by 0.3 mm): a hair less does
                    f.legs, bad = [0.985 * f.legs[0], 0.99 * f.legs[1]], bad + 1
            if not bad:
                break
    out += [q for qs in least.values() for q in qs]
    out += _inner_corners(good)
    out += [q for f in good for q in _run(f)]
    return out, left


SPECK = 0.03       # mm3: room a blend may shut off and fill, a cube of 0.3 mm: no powder leaves it


def _joined(shape, add):
    """`shape` with `add` on it, or None where OpenCascade makes no sound solid of it."""
    from .step import shape_valid
    had, most = volume(shape), sum(map(volume, add)) + SPECK
    # (the looser, the earlier a blend's thin end is cut off: 0.35 degrees at 1e-4. Many at once come together at the first two or not)
    for fuzzy in (WELD, 1e-7) if len(add) > 1 else (WELD, 1e-7, 3e-6, 3e-5, 1e-4):
        t = _bool("fuse", shape, add, fuzzy)
        if -1e-4 < volume(t) - had < most and len(_all(t, "solid")) == 1 and shape_valid(t):
            # (all of each is in it: where two blends cross in a corner one came out valid with the corner left hollow)
            at = _inside(t)
            if all(at(p) for q in add for p in _points(q)):
                return t
    return None


def _points(solid, n=6):
    """Points within a solid, off a grid over its box."""
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    b = Bnd_Box()
    BRepBndLib.AddOptimal_s(solid, b)
    lo, hi = _p3(b.CornerMin()), _p3(b.CornerMax())
    P = lo + (np.stack(np.meshgrid(*[np.arange(n) + 0.5] * 3, indexing="ij"), -1).reshape(-1, 3) / n) * (hi - lo)
    at = _inside(solid)
    return [p for p in P if at(p)]


def _added(shape, add, left):
    """`shape` with as many of `add` on it as it takes; the rest go to `left`. All at once, or one by one along the part, and what one refused
    once more after the others: 22 that touch each other in a desk hub's corner came out as no solid together, and each by itself sound."""
    if (t := _joined(shape, add)) is not None:
        return t
    if len(add) > 1:
        add = sorted(add, key=lambda q: tuple(np.round(np.mean([_ends(e)[0] for e in _all(q, "edge")], axis=0), 3)))
        for _ in range(2):
            rest = []
            for q in add:
                if (t := _joined(shape, [q])) is None:
                    rest.append(q)
                else:
                    shape = t
            add = rest
            if not add:
                break
    left += add
    return shape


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


def _no_hollow(s):
    """`s` with every space shut in it solid, as `skinribs.solid` leaves it: no powder leaves one. (A stop's back leans off the wall it ends at
    by up to 0.4 mm, and its feet shut the wedge behind it.)"""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCP.BRepClass3d import BRepClass3d
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    ex, n = TopExp_Explorer(s, TopAbs_SHELL), 0
    while ex.More():
        ex.Next()
        n += 1
    return s if n < 2 else _solidify(BRepBuilderAPI_MakeSolid(BRepClass3d.OuterShell_s(_all(s, "solid")[0])).Solid())


def half(study, report, notes=None):
    """The half as a solid, blended, cut, and what was left without a blend. Its room has `Room`'s corners where every foot of a mount crosses
    one whole or stays clear of it; where something stands on part of a corner it keeps the exact offset's rounds, whose feet `_blade` and
    `Poly.walk` can draw from anywhere on them."""
    for smooth in (True, False):
        b = build(study, report, notes, smooth)
        s = _all(_unify(_bool("fuse", _bool("cut", b["body"], [b["room"]]), b["mounts"])), "solid")[0]
        poly, lining = b["inner"].on, _on_any(b["lined"])
        feet = read_feet(s, lambda p: 2 if poly(p) else int(lining(p)), 0.5 * b["wall"], b["inner"], _on_any(b["bare"]))
        if not isinstance(b["inner"], Room) or not any(f.circle == "free" for f in feet):
            break
    add, left = blends(feet)
    add = [_all(_bool("common", q, [b["body"]]), "solid") for q in add]
    add = [q for qs in add for q in qs]
    whole = s
    for group in _touching(add):
        whole = _added(whole, group, left)
    whole = _no_hollow(whole)
    out = _unify(_bool("cut", whole, b["cuts"]))
    return out, left, b


def joins(path) -> dict:
    """{"G0", "G1", "kink": the joins of a STEP file that open, crease or jump in curvature past `classa`'s limits, every one of them,
    "kinkDrawn": those of the last between two flats, cylinders, spheres or the like: an arc drawn to meet a flat, the designer's own or one
    of its offset, which no surface of ours is part of}."""
    from . import classa
    from .step import read_step
    shape = read_step(path)
    r = classa.check(shape, detail=True, limit=10 ** 6, faces=False)
    got, faces = [q["metric"] for q in r["failures"]], classa._topology(shape, seams=True)[0]
    arcs = {"GeomAbs_Plane", "GeomAbs_Cylinder", "GeomAbs_Cone", "GeomAbs_Sphere", "GeomAbs_Torus"}
    return {**{k: got.count(k) for k in ("G0", "G1", "kink")},
            "kinkDrawn": sum(q["metric"] == "kink" and all(_type(faces[i]) in arcs for i in q["faces"]) for q in r["failures"])}


def _no_worse(new: dict, old: dict) -> bool:
    """A join that opens is read no further, nor one that creases for its curvature: so many are not closed, not smooth, not even."""
    a, b = (np.cumsum([q[k] for k in ("G0", "G1", "kink")]) for q in (new, old))
    return bool((a <= b).all())


GRID = 0.3         # mm: the step `skinribs.solid` meshes a room at


def _read_finer(study, report):
    """The half as `skinribs.solid` draws it, read at half the step of its own grid."""
    from .skinribs import Interior, Ribs, solid
    it = Interior(study, report["wall"], report["ribWidth"])
    planes = [(a, c) for a, c, _ in report["ribPlanes"]]
    it.prepare(planes)
    return solid(it, Ribs(report["wall"], report["ribWidth"], planes, [h for *_, h in report["ribPlanes"]]), pitch=0.5 * GRID)[0]


def _finer(study, report, mesh, tess, limit, out) -> bool:
    """Whether the solid is within `limit` of the half read on a finer grid, both ways; `out` is told."""
    from .sharp import mesh_distance
    if not report or not report.get("ribPlanes"):
        return False
    fine = _read_finer(study, report)
    off = [max(float(np.abs(mesh_distance(a, b.vertices, cap=2.0)).max()) for a, b in ((m, fine), (fine, m))) for m in (mesh, tess)]
    out["meshOff"] = {"mesh": round(off[0], 4), "solid": round(off[1], 4)}
    return off[1] <= limit


def stands_to(study, mesh, tess, room, legs, report=None) -> dict:
    """How the solid's own facets `tess` stand to the delivered `mesh`: {"farthest": mm between the two, either way, "cornersOff": mm the farthest corner of the mesh is off it,
    "cornersOver": the share of them over 2 TOL, "drawnOff": the farthest of those on a face that was drawn (the outside, and a mount past
    the `legs` of its foot), "offLimit": what a face of this material and process may be out, "meshOff": where the mesh is further off than
    that, how far it and the solid are off the same half read at half the mesh's grid step: the solid has to be within the limit of that
    one (a room's corner 1.6 mm wide, half shut by the 0.3 mm grid, stood 0.45 off a desk hub's own drawing), "intrudes": mm it goes deeper
    into a part's room than the mesh, "why": where one of them is too much}."""
    from .dfm_reference import face_accuracy
    from .halfstep import TOL
    from .sharp import mesh_distance
    V = np.asarray(mesh.vertices, float)
    d, back = np.abs(mesh_distance(tess, V, cap=2.0)), np.abs(mesh_distance(mesh, tess.vertices, cap=2.0))
    ext = np.abs(mesh_distance(_tm(_exterior(study)), V, cap=1.0)) < 1e-3
    deep = np.array([-room.out(p)[0] for p in V]) > legs + TOL        # past the foot of a blend
    mounts = np.zeros(len(V), bool)
    for m in study.preserve:
        if m.id != "skin":
            mounts |= np.abs(mesh_distance(_tm(m.shape), V, cap=1.0)) < 1e-3
    fixed = ext | mounts & deep
    limit, why = face_accuracy(study.material, study.process, float(np.ptp(mesh.bounds, axis=0).max()))
    out = {"farthest": round(float(max(d.max(), back.max())), 4), "cornersOff": round(float(d.max()), 4), "cornersOver": round(float((d > 2 * TOL).mean()), 4),
           "drawnOff": round(float(d[fixed].max(initial=0.0)), 4), "offLimit": limit}
    # how deep each goes into what has to stay free
    P = [np.r_[m.vertices, m.sample(40000, seed=0)] for m in (tess, mesh)]
    more = []
    for k in study.keep_out:
        room_ = _tm(k.shape)
        into = []
        for q in P:
            q = q[((q > room_.bounds[0]) & (q < room_.bounds[1])).all(1)]
            d = mesh_distance(room_, q, cap=2.0, signed=True) if len(q) else np.zeros(0)
            # (its sign is the nearest facet's, which past a sharp rim may look the other way: a point 1.3 mm off a lip's room read as in it)
            d, q = d[d < -2 * TOL], q[d < -2 * TOL]
            into.append(-float(d[room_.contains(q)].min(initial=0.0)) if len(q) else 0.0)
        more.append((k.id, into[0] - into[1]))
    out["intrudes"] = round(max([v for _, v in more], default=0.0), 4)
    if limit is None:
        out["why"] = why
    # (a grid moves what it reads by a cell's diagonal at most: what is further off than that no finer one clears)
    elif out["farthest"] > limit and (out["farthest"] > limit + 3 ** 0.5 * GRID or not _finer(study, report, mesh, tess, limit, out)):
        out["why"] = f"{out['farthest']:.2f} mm from the STL, where a face may be {limit:g} mm out ({why})"
    elif out["drawnOff"] > 2 * TOL:
        out["why"] = f"a drawn face is {out['drawnOff']:.3f} mm off the STL's"
    elif (worst := max(more, key=lambda q: q[1], default=(None, 0.0)))[1] > 2 * TOL:
        out["why"] = f"{worst[1]:.3f} mm deeper into {worst[0]} than the STL"
    return out


def write(study, mesh, report: dict, path: str, name=None) -> dict:
    """The half as a STEP file built from its construction, and how it stands to the delivered `mesh`: {"ok", "faces", "area": by kind,
    "volume", "meshVolume", `stands_to`'s, "plain": the feet (and blends) left without one, "unmade": what of the construction is not built
    here, "joins", "seconds", "why": where not ok}."""
    import os
    import time

    from .step import shape_to_trimesh, shape_valid, write_step
    t0, out = time.time(), {"ok": False, "path": None, "meshVolume": round(float(mesh.volume), 3)}

    def done(why=None):
        return {**out, **({"why": why} if why else {"ok": True, "path": path}), "seconds": round(time.time() - t0, 1)}
    try:
        shape, left, b = half(study, report)
        if not (shape_valid(shape) and len(_all(shape, "solid")) == 1):
            return done("not one valid solid")
        kind = [(_KINDS.get(_type(f), "free"), area(f)) for f in _all(shape, "face")]
        out.update(faces={k: sum(q == k for q, _ in kind) for k in dict.fromkeys(k for k, _ in kind)}, volume=round(volume(shape), 3),
                   plain=len(left), unmade=b["unmade"])
        out["area"] = {k: round(sum(a for q, a in kind if q == k), 1) for k in out["faces"]}
        got = stands_to(study, mesh, shape_to_trimesh(shape, deflection=0.005, angle=0.15), b["poly"].moved(b["wall"]), 0.5 * b["wall"], report)
        why = got.pop("why", None)
        out.update(got)
        if why or b["unmade"]:
            return done(why or "; ".join(b["unmade"]))
        if not write_step(shape, path, name=name, verify=True).get("readBackValid"):
            os.remove(path)
            return done("the file does not read back as a valid solid")
        out.update(joins=joins(path), bytes=os.path.getsize(path))
    except Exception as exc:  # noqa: BLE001 - whatever OpenCascade or the recognition stops at, there is no CAD half
        if os.path.exists(path):
            os.remove(path)
        return done(f"{type(exc).__name__}: {exc}")
    return done()


_KINDS = {"GeomAbs_Plane": "plane", "GeomAbs_Cylinder": "cylinder", "GeomAbs_Sphere": "sphere"}


def _type(f) -> str:
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    return str(BRepAdaptor_Surface(f).GetType()).split(".")[-1]


def instead(study, mesh, report: dict, was: dict, path: str, name=None) -> dict:
    """What a half's STEP is: this construction at `path` where it is right (`write`) and no worse in its joins than the one `halfstep.write`
    made of the mesh there, whose report is `was`; else that one, with "construction": why not this."""
    import os
    if report.get("format") != "loadpath.structure/1":
        return {**was, "construction": {"ok": False, "why": "what the optimizer or a feel design grew has no drawn construction"}}
    mine = path + ".cad.step"
    got = write(study, mesh, report, mine, name)
    if got["ok"] and was.get("ok"):
        before = joins(path)
        if not _no_worse(got["joins"], before):
            os.remove(mine)
            got = {**got, "ok": False, "path": None, "why": f"its joins read {got['joins']}, the STL's own file {before}"}
        got["joinsOfMesh"] = before
    if not got["ok"]:
        return {**was, "construction": got}
    os.replace(mine, path)
    return {**got, "path": path, "from": "construction", "seconds": round(got["seconds"] + was.get("seconds", 0.0), 1)}
