"""
A delivered enclosure half as a STEP solid, from the shapes it was made of.

`skinribs.solid` makes a half by exact cuts on meshes: the exterior, less a room (its wall moved in by the wall's thickness, with
ribs of one width), plus the mounts as drawn. The mesh that comes out knows none of this, but the study and the report beside it do:
its faces by construction are

- a flat or a round of the exterior as the designer gave it, read off its facets;
- the same, moved in by the wall: the room's own walls;
- a side of a rib: a plane half a rib's width off one the report lists (`ribPlanes`);
- a flat or a round of something drawn: a mount, a lip, an opening, a room or a pocket;
- a round of the exterior that is no cylinder: a corner where three rounds meet, a sphere; a lathe's outside, one turned surface
  (`turned`); and the same moved in by the wall;
- a rib's top and its feet, at the profile `skinribs.solid` draws a rib by (`ridges`).

`surfaces` lists them. `put` moves the mesh's points that are on them, to within what the room's grid leaves (TOL), onto them exactly,
and the triangles that lie on one become one face of it. What is left and runs straight along an axis (the fillet at a mount's foot)
goes on one smooth curve through its own points (`sweeps`): the only surface here that is read off the delivered mesh. The rest (where
ribs cross, or end on a mount; a freely curved outside) stays in facets, each a small plane, and is counted.

The solid stands only if OpenCascade finds it valid, it is closed and one body, no corner of the STL is farther than 2 TOL from it, no
point of it is farther than that from the STL, and its volume is the STL's. Two of these give way where a curved face stands for facets,
since a facet's middle is inside the round its corners are on: between corners the STEP may stand over the STL by as much as the facets
rise inside that face (`ownFacets`: the tolerance the exterior was exported with, or the room's grid; at most RISE) and TOL more, and the
volume may differ by that much over the curved faces' area. Otherwise the same is tried with the planes and cylinders alone, and if that
is not right either no file is written and the reason is returned.

`seams`: a curved face is built on the edges of the triangles beside it, chords, and bows out from under them. Each such edge is put
where the two faces meet, or, where they are nearly tangent, on the curved face with the facet beside it bent to it. Still apart are
edges whose corners are themselves a few um off the surface (up to 0.005 mm), and those of a true plane that a fillet runs out on.

The halves of evals/products, 2027-01-02, before `seams` (facets: their share of the surface; "flat": planes and cylinders alone, as before the curved
faces; farthest: mm between STEP and STL anywhere; CPU s of `write`, shared 4-core box):

    half            facets, flat   facets now   corners off   farthest   ownFacets   CPU, flat -> now
    desk hub            27%          10%          0.028         0.083      0.082         77 -> 135
    Omi base            87%          16%          0.026         0.037      0.039         88 -> 63
    Omi cover           70%          22%          0.026         0.041      0.040        193 -> 166
    band pod            47%          28%          0.026         0.048      0.049        133 -> 88

What is left is where ribs cross or end on a mount, the feet of mounts on a turned wall, and on the band pod the wall inside its rounded
corners, whose exterior came 0.049 mm coarse: there a corner would move more than NEAR. `brep.smooth_brep` over the same facets folds
(12,325 patches, 18,125 mm2 of faces on 13,813 mm2 of hub).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

TOL = 0.015        # mm: how near a triangle's corners are to a surface it lies on: a round given as 40 facets is 0.009 mm inside its circle
BOW = 0.02         # mm: a flat of a mesh is one facet of something round where a round through it would bow out by less than this
RISE = 0.1         # mm: how far a rib's facets, as the room's grid cut them, may stand inside the profile it was drawn at
COARSE = 0.05      # mm: how far a drawn round's own facets may stand inside it
NEAR = 0.026       # mm: how far a corner is moved onto a drawn round, at most: 2 TOL less what the check's own chords take
GAP = 2e-5         # mm: two faces farther apart than this along their own edge have a gap
BULGE = 0.35       # of its chord: how far the edge where a curved face meets another may stand off it
SIMPLE = 1e-3      # mm: what the room's grid cut a flat or a round into is joined up again within this


def _flats(mesh, bow=BOW):
    """The flats of a drawn mesh: (point, normal, box) of each group of facets in one plane, but for the facets of a round."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    A, ang = np.asarray(mesh.face_adjacency), np.asarray(mesh.face_adjacency_angles)
    n, fa = len(mesh.faces), np.asarray(mesh.area_faces)
    on = ang < 1e-3
    _, c = connected_components(sp.coo_matrix((np.ones(on.sum()), (A[on, 0], A[on, 1])), shape=(n, n)), directed=False)
    area = np.bincount(c, fa)
    L = np.linalg.norm(np.diff(np.asarray(mesh.vertices)[np.asarray(mesh.face_adjacency_edges)], axis=1)[:, 0], axis=1)
    # a facet of a round turns a little at its longer sides; a flat turns a lot, or is wide for what it turns
    edge = np.concatenate([c[A[~on, 0]], c[A[~on, 1]]])
    turn = np.concatenate([ang[~on]] * 2)
    side = np.concatenate([L[~on]] * 2)
    small = turn < np.radians(25.0)
    around = np.bincount(edge[small], side[small], minlength=len(area))
    least = np.full(len(area), np.pi)
    np.minimum.at(least, edge[small], turn[small])
    width = 2.0 * area / np.maximum(around, 1e-9)
    out = []
    V, F, N = np.asarray(mesh.vertices, float), np.asarray(mesh.faces), np.asarray(mesh.face_normals)
    for k in np.flatnonzero((around == 0) | (width * least / 8.0 > bow)):
        f = np.flatnonzero(c == k)
        nrm = (N[f] * fa[f][:, None]).sum(0)
        if area[k] < 1e-4 or not np.linalg.norm(nrm):
            continue
        nrm /= np.linalg.norm(nrm)
        for a in range(3):                                   # (square to an axis but for rounding: it was drawn square)
            if abs(nrm[a]) > 1 - 1e-9:
                nrm = np.eye(3)[a] * np.sign(nrm[a])
        P = V[np.unique(F[f])]
        out.append((P.mean(0), nrm, (P.min(0), P.max(0))))
    return out


def _leaves(shape):
    from .shapes import Boolean, Union

    todo, out = [shape], []
    while todo:
        q = todo.pop()
        if isinstance(q, Boolean):
            todo += q.parts
        elif isinstance(q, Union):
            todo += q.shapes
        else:
            out.append(q)
    return out


def _of(shape):
    """The planes and cylinders a shape is bounded by (brep.Surf), its meshes read."""
    import trimesh

    from .brep import Surf, _shape_surfaces
    from .mechfit import cylinders
    from .shapes import MeshShape

    out = []
    for q in _leaves(shape):
        if not isinstance(q, MeshShape):
            got = _shape_surfaces(q, [])
            if got:
                out += got
                continue
            m = q.to_manifold().to_mesh()
            mesh = trimesh.Trimesh(np.asarray(m.vert_properties[:, :3], float), m.tri_verts)
        else:
            mesh = q.mesh
        mesh = mesh.copy()
        mesh.merge_vertices()
        for p, n, box in _flats(mesh):
            out.append(Surf("plane", p=p, n=n, box=box, disk=None))
        for c in cylinders(mesh, tol=2e-3, cover=40.0):
            lo, hi = min(s[0] for s in c.spans), max(s[1] for s in c.spans)
            ax = np.asarray(c.axis, float)
            k = int(np.argmax(np.abs(ax)))
            ax = np.eye(3)[k] * np.sign(ax[k]) if abs(ax[k]) > 1 - 1e-8 else ax
            at = np.asarray(c.at, float) - (np.asarray(c.at, float) @ ax) * ax
            out.append(Surf("cylinder", p0=np.round(at, 5) + lo * ax, axis=ax, r=round(0.5 * float(c.d), 5), length=float(hi - lo),
                            shaft=bool(c.shaft)))
    return out


def _of_mesh(mesh):
    from .shapes import MeshShape

    return _of(MeshShape(mesh))


def surfaces(study, report: dict) -> list:
    """[(Surf, what)]: every plane and cylinder the half is bounded by, by construction, the surest first."""
    from .brep import Surf

    wall, b = float(report.get("wall") or 0.0), float(report.get("ribWidth") or 0.0)
    space = study.design_space if isinstance(study.design_space, (list, tuple)) else [study.design_space]
    out = []
    for q in (q for s in space for q in _of(s)):
        out.append((q, "outside"))
        if q.kind == "plane":
            for s in (1.0, -1.0):                            # (a drawn box's planes do not say which side is out)
                out.append((Surf("plane", p=q.p - s * wall * q.n, n=q.n, box=None, disk=None), "wall"))
        elif (r := q.r - wall * (1 if getattr(q, "shaft", True) else -1)) > 0.05:
            out.append((Surf("cylinder", p0=q.p0, axis=q.axis, r=r, length=q.length), "wall"))
    from .shapes import MeshShape

    for q in (q for s in space for q in _leaves(s) if isinstance(q, MeshShape)):
        out += turned(q.mesh, wall)
    ribs = report.get("ribPlanes") or []
    for high in sorted({round(h, 6) for _, _, h in ribs if h >= 0.05}):       # (skinribs.solid draws no rib lower than this)
        for q, what in list(out):
            if what == "wall" and q.kind == "plane":
                for s in (1.0, -1.0):
                    out.append((Surf("plane", p=q.p - s * high * q.n, n=q.n, box=None, disk=None), "rib"))
    for a, c, _ in ribs:
        for s in (-0.5, 0.5):
            p = np.zeros(3)
            p[a] = c + s * b
            out.append((Surf("plane", p=p, n=np.eye(3)[a], box=None, disk=None), "rib"))
    for r in (*study.preserve, *study.keep_out):
        if r.id != "skin" and not getattr(r, "body", False):   # (a part's own shape bounds its room, not the half)
            out += [(q, r.id) for q in _of(r.shape)]
    return out


def _on(mesh, surfs, tol):
    """brep.label: the surface each triangle lies on, k + 1, 0 for none."""
    from .brep import label

    return label(mesh, surfs, tol)


def put(mesh, surfs, tol=TOL):
    """(the mesh with the points that lie on `surfs` on them exactly, the surface of each triangle, mm the farthest point moved).
    A point of several is put where they meet; where they do not meet within 2 `tol` of it, it stays where it is."""
    from .brep import ISLAND, islands
    from .narrowband import face_cross

    lab = _on(mesh, surfs, tol)
    round_ = np.array([False, *(hasattr(s, "onto") for s in surfs)])
    if round_.any():                                         # (a few facets inside a round, by chance on some other surface too)
        new = islands(mesh, lab, ISLAND, {i: s for i, s in enumerate(surfs, 1) if round_[i]}, tol=NEAR)
        lab = np.where(round_[new], new, lab)
    V, F = np.asarray(mesh.vertices, float).copy(), np.asarray(mesh.faces, np.int64)
    k = np.flatnonzero(lab)
    pair = np.unique(np.c_[F[k].ravel(), np.repeat(lab[k], 3)], axis=0)
    X = V.copy()
    groups = {}
    first = np.flatnonzero(np.r_[True, pair[1:, 0] != pair[:-1, 0]]) if len(pair) else []
    for i, j in zip(first, np.r_[first[1:], len(pair)].astype(int) if len(pair) else []):
        groups.setdefault(tuple(pair[i:j, 1].tolist()), []).append(pair[i, 0])

    def onto(s, P):
        if s.kind == "plane":
            return P - ((P - s.p) @ s.n)[:, None] * s.n
        if hasattr(s, "onto"):
            return s.onto(P)
        d = P - s.p0
        t = d @ s.axis
        return s.p0 + t[:, None] * s.axis + s.normal(P) * s.r

    for key, v in groups.items():
        on, P = [surfs[i - 1] for i in key], V[v]
        if len(on) > 1:
            for _ in range(30):
                r = np.stack([np.einsum("ij,ij->i", P - onto(s, P), s.normal(P)) for s in on], 1)
                if np.abs(r).max() < 1e-10:
                    break
                N = np.stack([s.normal(P) for s in on], 1)
                P = P - np.einsum("nij,nj->ni", np.linalg.pinv(N, rcond=0.02), r)
        else:
            P = onto(on[0], P)
        far = np.linalg.norm(P - V[v], axis=1) > max([2 * tol, *(getattr(s, "within", None) or 0.0 for s in on)])
        P[far] = V[v][far]
        X[v] = P
    # a triangle that turned over on the way goes back, its corners with it; but for a sliver of a drawn round, inside its one face
    round_ = round_[lab]
    was, now = face_cross(V, F), face_cross(X, F)
    for _ in range(20):
        bad = ((was * now).sum(1) <= 0) & ~round_
        if not bad.any():
            break
        X[np.unique(F[bad])] = V[np.unique(F[bad])]
        now = face_cross(X, F)
    import trimesh

    return trimesh.Trimesh(X, F, process=False), lab, float(np.linalg.norm(X - V, axis=1).max(initial=0.0))


class Carried:
    """A profile carried along an axis, one smooth surface. `h`, a cubic spline, is the profile over its own length. Straight (`c`
    None): the profile is (along `t`, along `n`) and the surface's parameters are (length of profile, along `axis`): a fillet or a
    low rib between two places where something crosses it. Round (`c`, a point of the axis): the profile is (out from the axis,
    along it) and the parameters are (angle, length of profile): a turned outside, or its wall."""
    lean = 0.9
    bow = 0.0                                                # mm the facets it stands for rise off it, at most

    def __init__(self, axis, t, n, h, c=None, span=None, within=None, role=None):
        self.axis, self.t, self.n, self.h, self.c, self.span, self.role = axis, t, n, h, c, span, role
        if c is None and np.cross(axis, n) @ t < 0:          # (`normal` would be minus OpenCascade's, and every face on it refused)
            raise ValueError("a straight profile's (axis, n, t) is left-handed")
        self.kind, self.turns = ("swept", False) if c is None else ("turned", True)
        self.within = within
        self._u = np.linspace(h.t[0], h.t[-1], 4001)
        self._q, self._d = h(self._u), h.derivative()(self._u)
        from scipy.spatial import cKDTree
        self._near = cKDTree(self._q)

    def key(self):
        return (self.kind, *np.round(self.axis, 6), *np.round(self.n, 6), *np.round(np.r_[self.span if self.c is None else self.c], 4),
                *np.round(self.h.c.ravel(), 5))

    def flat(self, P):
        """The points in the profile's plane."""
        if self.c is None:
            return np.c_[P @ self.t, P @ self.n]
        d = P - self.c
        z = d @ self.axis
        return np.c_[np.linalg.norm(d - z[:, None] * self.axis, axis=1), z]

    def _at(self, P):
        q = self.flat(P)
        i = self._near.query(q)[1]
        for _ in range(2):
            d = self._d[i]
            step_ = np.einsum("ij,ij->i", q - self._q[i], d) / np.einsum("ij,ij->i", d, d)
            u = np.clip(self._u[i] + step_, self._u[0], self._u[-1])
        return q, u

    def uv(self, P):
        _, u = self._at(P)
        if self.c is None:
            return np.c_[u, P @ self.axis]
        d = P - self.c
        return np.c_[np.arctan2(d @ self.n, d @ self.t), u]

    def dist(self, P):
        q, u = self._at(P)
        return np.linalg.norm(q - self.h(u), axis=1)

    def inside(self, P, tol=1e-3):
        if self.c is not None:
            return self.flat(P)[:, 0] > 0.05
        z = P @ self.axis
        return (z >= self.span[0] - tol) & (z <= self.span[1] + tol)

    def _out(self, P):
        """The direction(s) the profile's first coordinate runs along at each point."""
        if self.c is None:
            return np.broadcast_to(self.t, P.shape), self.n
        d = P - self.c
        d = d - (d @ self.axis)[:, None] * self.axis
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12), self.axis

    def normal(self, P):
        """Along du x dv of `geom`: step._cylinder_region takes from it which way round the surface a face's edges run."""
        d = self.h.derivative()(self._at(P)[1])
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        a, b = self._out(P)
        return (d[:, :1] * b - d[:, 1:] * a) * (1.0 if self.c is None else -1.0)

    def onto(self, P):
        q = self.h(self._at(P)[1])
        a, b = self._out(P)
        if self.c is None:
            return q[:, :1] * a + q[:, 1:] * b + (P @ self.axis)[:, None] * self.axis
        return self.c + q[:, :1] * a + q[:, 1:] * b

    def geom(self):
        if self.turns:                                       # (each its own: an edge keeps one curve a surface, and two faces that
            return self._make()                              # meet where the angle starts again need theirs a turn apart)
        if not hasattr(self, "_geom"):                       # (one surface for all its pieces, so that they join again)
            self._geom = self._make()
        return self._geom

    def _make(self):
        from OCP.Geom import (
            Geom_BSplineCurve,
            Geom_BSplineSurface,
            Geom_SurfaceOfRevolution,
        )
        from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt
        from OCP.OCP.collections import (
            Array1_double,
            Array1_gp_Pnt,
            Array1_int,
            Array2_gp_Pnt,
        )

        def arrays(x, y):
            a, b = Array1_double(1, len(x)), Array1_int(1, len(x))
            for i, (q, r) in enumerate(zip(x, y)):
                a.SetValue(i + 1, float(q))
                b.SetValue(i + 1, int(r))
            return a, b
        k, c = self.h.t, self.h.c
        ku, mu = arrays(*np.unique(k, return_counts=True))
        if self.c is not None:
            poles = Array1_gp_Pnt(1, len(c))
            for i in range(len(c)):
                poles.SetValue(i + 1, gp_Pnt(*(float(x) for x in self.c + c[i, 0] * self.t + c[i, 1] * self.axis)))
            return Geom_SurfaceOfRevolution(Geom_BSplineCurve(poles, ku, mu, 3),
                                            gp_Ax1(gp_Pnt(*map(float, self.c)), gp_Dir(*map(float, self.axis))))
        v0, v1 = self.span[0] - 0.01, self.span[1] + 0.01
        poles = Array2_gp_Pnt(1, len(c), 1, 2)
        for i in range(len(c)):
            for j, v in enumerate((v0, v1)):
                poles.SetValue(i + 1, j + 1, gp_Pnt(*(float(x) for x in c[i, 0] * self.t + c[i, 1] * self.n + v * self.axis)))
        kv, mv = arrays((v0, v1), (2, 2))
        return Geom_BSplineSurface(poles, ku, kv, mu, mv, 3, 1)


class Ball(Carried):
    """A rounded corner: a sphere, its poles on `axis`. The parameters are (angle, latitude), OpenCascade's own."""

    def __init__(self, axis, t, n, c, r, within=None, role=None):
        self.axis, self.t, self.n, self.c, self.r, self.within, self.role = axis, t, n, c, float(r), within, role
        self.kind, self.turns = "turned", True

    def key(self):
        return ("ball", *np.round(self.c, 5), round(self.r, 5))

    def uv(self, P):
        d = P - self.c
        return np.c_[np.arctan2(d @ self.n, d @ self.t), np.arcsin(np.clip(d @ self.axis / np.maximum(np.linalg.norm(d, axis=1), 1e-12), -1, 1))]

    def dist(self, P):
        return np.abs(np.linalg.norm(P - self.c, axis=1) - self.r)

    def normal(self, P):
        return (P - self.c) / np.maximum(np.linalg.norm(P - self.c, axis=1, keepdims=True), 1e-12)

    def onto(self, P):
        return self.c + self.r * self.normal(P)

    def _make(self):
        from OCP.Geom import Geom_SphericalSurface
        from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt

        return Geom_SphericalSurface(gp_Ax3(gp_Pnt(*map(float, self.c)), gp_Dir(*map(float, self.axis)), gp_Dir(*map(float, self.t))), self.r)


def _curve(Q, w, off, flat=0.45):
    """The cubic spline over its own length through the points `Q` in order, curvature continuous and as calm as `off` mm allows, or
    None. Between two points over `flat` apart (wider than the room's grid: a straight run joined up) it stays straight."""
    from scipy.interpolate import BSpline, splprep

    L = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    P, W = [Q[:1]], [w[:1]]
    for i, d in enumerate(L):
        k = int(np.ceil(d / flat)) * 3 if flat and d > flat else 1
        t = np.arange(1, k + 1)[:, None] / k
        P.append(Q[i] + t * (Q[i + 1] - Q[i]))
        W.append(np.r_[np.full(k - 1, 1.0), w[i + 1]])
    P, W = np.concatenate(P), np.concatenate(W)
    u = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if len(P) < 4 or (np.diff(u) < 1e-6).any():
        return None
    try:
        (t, c, k), _ = splprep(P.T, w=W / off, u=u, k=3, s=0.5 * len(P) if off > 2e-4 else 0)
    except (ValueError, TypeError):
        return None
    h = BSpline(t, np.array(c).T, 3)
    return h if np.isfinite(h.c).all() else None


def _heaps(Q, gap):
    """The group of each point of `Q`: those nearer than `gap` to one another are one."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    p = cKDTree(Q).query_pairs(gap, output_type="ndarray")
    return connected_components(sp.coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(len(Q), len(Q))), directed=False)


def _stretches(mesh, on, angle):
    """[triangles] of each connected stretch of those `on`, no fold over `angle` degrees inside it."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    adj = np.asarray(mesh.face_adjacency)
    k = on[adj].all(1) & (np.asarray(mesh.face_adjacency_angles) < np.radians(angle))
    i = np.flatnonzero(on)
    _, c = connected_components(sp.coo_matrix((np.ones(k.sum()), (adj[k, 0], adj[k, 1])), shape=(len(on),) * 2), directed=False)
    o = i[np.argsort(c[i], kind="stable")]
    return np.split(o, np.flatnonzero(np.diff(c[o])) + 1) if len(o) else []


def _pieces(F, on):
    """[triangles] of each stretch of those `on`, joined corner to corner."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    i = np.flatnonzero(on)
    if not len(i):
        return []
    v, inv = np.unique(F[i], return_inverse=True)
    inv = inv.reshape(-1, 3)
    _, c = connected_components(sp.coo_matrix((np.ones(2 * len(i)), (inv[:, :2].ravel(), inv[:, 1:].ravel())), shape=(len(v),) * 2), directed=False)
    c = c[inv[:, 0]]
    o = np.argsort(c, kind="stable")
    return np.split(i[o], np.flatnonzero(np.diff(c[o])) + 1)


def _bow(V, F, f, one):
    """mm the middles of the triangles `f` and of their sides lie off the surface, at most: a chord's own rise, or a bulge between points."""
    T = V[F[f]]
    return float(one.dist(np.r_[T.mean(1), 0.5 * (T[:, 0] + T[:, 1]), 0.5 * (T[:, 1] + T[:, 2]), 0.5 * (T[:, 2] + T[:, 0])]).max())


def turned(mesh, wall=0.0, least=1.0):
    """[(Carried, what)] of a drawn mesh's round shapes that are no cylinder: each smooth stretch of its facets that is the same all
    round an axis (a lathe's outside, a rounded corner), through its own points, and that stretch moved in by the `wall`. The mesh's
    own facets rise up to 2 TOL over it, no more."""
    from .brep import label

    V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
    N, A, C = np.asarray(mesh.face_normals), np.asarray(mesh.area_faces), np.asarray(mesh.triangles_center)
    lab = label(mesh, _of_mesh(mesh), 2e-3)
    uses = np.bincount(F.ravel(), minlength=len(V))
    out = []
    for f in sorted(_stretches(mesh, lab == 0, 20.0), key=lambda f: -A[f].sum()):
        if A[f].sum() < least or len(f) < 8 or any(s.dist(V[np.unique(F[f])]).max() < 4e-3 for s, what in out if what == "outside"):
            continue
        # a surface turned about (d, p): at each point the normal, the axis and the way to it lie in one plane
        w = np.sqrt(A[f])[:, None]
        mid = C[f].mean(0)
        v = np.unique(F[f])
        on = np.ones(len(v), bool)
        for _ in range(2):                                   # (again without a corner that something was cut out at, on a facet)
            ball = np.linalg.lstsq(np.c_[2 * (V[v[on]] - mid), np.ones(on.sum())], ((V[v[on]] - mid) ** 2).sum(1), rcond=None)[0]
            r = np.sqrt(max(ball[3] + ball[:3] @ ball[:3], 0.0))
            on = np.abs(np.linalg.norm(V[v] - mid - ball[:3], axis=1) - r) < 2e-3
            if on.mean() < 0.9:
                break
        centre, r = np.round(mid + ball[:3], 4), round(r, 4)
        if r < 200 and on.mean() > 0.9 and np.abs(np.linalg.norm(V[v[on]] - centre, axis=1) - r).max() < 2.2e-3:
            m = mid - centre                                 # (its poles square to its middle, far off)
            k = np.eye(3)[int(np.argmin(np.abs(m)))]
            d = np.cross(m, k) / np.linalg.norm(np.cross(m, k))
            t = m / np.linalg.norm(m)
            one = Ball(d, t, np.cross(d, t), centre, r, role="outside")
            one.bow = _bow(V, F, f, one)
            one.within = min(max(TOL, one.bow + 5e-3), NEAR)
            out.append((one, "outside"))
            if wall and (ri := one.r - wall * np.sign((np.einsum("ij,ij->i", one.normal(C[f]), N[f]) * A[f]).sum())) > 0.05:
                out.append((Ball(d, t, one.n, centre, ri, one.within, "wall"), "wall"))
                out[-1][0].bow = one.bow
            continue
        _, _, M = np.linalg.svd(np.c_[np.cross(C[f] - mid, N[f]), -N[f]] * w, full_matrices=False)
        d = M[-1, :3]
        if np.linalg.norm(d) < 1e-6:
            continue
        m = M[-1, 3:] / np.linalg.norm(d)
        d = d / np.linalg.norm(d)
        k = int(np.argmax(np.abs(d)))
        if abs(d[k]) > 1 - 1e-4:                             # (square to an axis but for its facets)
            d = np.eye(3)[k]
        p = mid + np.cross(m, d)
        # (the facets' normals give it to a tenth of a millimetre where something is cut out of them; the corners at one height are a ring)
        q = V[v] - p
        z = q @ d
        q = q - z[:, None] * d
        ring = np.zeros(len(v), int)
        ring[o] = np.r_[0, np.cumsum(np.diff(z[o := np.argsort(z)]) > 1e-3)]
        many = np.maximum(np.bincount(ring), 1)[ring]
        S = np.c_[2 * q, (q ** 2).sum(1)]
        S = S - np.stack([np.bincount(ring, x)[ring] for x in S.T], 1) / many[:, None]
        move = np.linalg.lstsq(S[:, :3], S[:, 3], rcond=1e-6)[0]
        if np.linalg.norm(move) < 0.5:
            p = p + move
        box = 0.5 * (V[v].min(0) + V[v].max(0))
        p = box + ((p - box) @ d) * d if np.linalg.norm(np.cross(p - box, d)) < 0.02 else p          # (all the way round: the middle)
        p = p - ((p - mid) @ d) * d
        t = np.cross(d, np.eye(3)[int(np.argmin(np.abs(d)))])
        t /= np.linalg.norm(t)
        n = np.cross(d, t)
        q = V[v] - p
        z = q @ d
        Q = np.c_[np.linalg.norm(q - z[:, None] * d, axis=1), z]
        nc, c = _heaps(Q, 4e-3)
        if nc < 4:
            continue
        G = np.c_[np.bincount(c, Q[:, 0]), np.bincount(c, Q[:, 1])] / np.bincount(c)[:, None]
        o = _in_order(G)
        h = _curve(G[o], np.ones(nc), 1e-4, flat=0)
        if h is None:
            continue
        one = Carried(d, t, n, h, c=p, role="outside")
        bow, own = _bow(V, F, f, one), np.bincount(F[f].ravel(), minlength=len(V))[v] == uses[v]
        # (a corner it shares with something cut out of it is on a facet, not on the round)
        if one.dist(V[v[own]]).max(initial=0.0) > 4e-3 or max(bow, one.dist(V[v]).max()) > COARSE:
            continue
        one.bow, one.within = bow, min(max(TOL, bow + 5e-3), NEAR)
        out.append((one, "outside"))
        if wall:
            away = np.sign((np.einsum("ij,ij->i", one.normal(C[f]), N[f]) * A[f]).sum())
            u = np.linspace(h.t[0], h.t[-1], max(40, 4 * nc))
            e = h.derivative()(u)
            e /= np.linalg.norm(e, axis=1, keepdims=True)
            I = h(u) - wall * away * np.c_[e[:, 1], -e[:, 0]]
            ok = np.einsum("ij,ij->i", np.gradient(I, axis=0), e) > 0        # (tighter than the wall: nothing is left of it inside)
            I[:, 0] = np.where(np.abs(I[:, 0]) < 2e-3, 0.0, I[:, 0])         # (its middle)
            if ok.sum() > 8 and (I[ok, 0] >= 0).all() and (np.diff(np.flatnonzero(ok)) == 1).all():
                if (hi := _curve(I[ok], np.ones(ok.sum()), 1e-4, flat=0)) is not None:
                    out.append((Carried(d, t, n, hi, c=p, within=one.within, role="wall"), "wall"))
                    out[-1][0].bow = bow
    return out


def _in_order(G):
    """The points of a curve, given in no order, along it: from the one farthest along, the nearest left each time."""
    left = list(range(len(G)))
    a = int(np.argmax(np.linalg.norm(G - G.mean(0), axis=1)))
    a = int(np.argmax(np.linalg.norm(G - G[a], axis=1)))
    o = [a]
    left.remove(a)
    while left:
        k = int(np.argmin(np.linalg.norm(G[left] - G[o[-1]], axis=1)))
        o.append(left.pop(k))
    return np.array(o)


def ridges(surfs, report) -> list:
    """[(axis, where on it, tallest, way up, level of the wall, b, r)]: each rib of the report on each flat wall it can stand on, `b` wide,
    with fillets of `r`, as skinribs.solid draws them."""
    wall, b = float(report.get("wall") or 0.0), float(report.get("ribWidth") or 0.0)
    out = {}
    for q, what in surfs:
        if what == "wall" and q.kind == "plane":
            for a, c, h in report.get("ribPlanes") or []:
                if h >= 0.05 and abs(q.n[a]) < 1e-6:
                    for n in (q.n, -q.n):
                        out.setdefault((int(a), round(c, 5), *np.round(n, 6), round(float(n @ q.p), 5)), (int(a), float(c), float(h), n, float(n @ q.p), b, 0.25 * wall))
    return list(out.values())


def _ridge(b, high, r, step=0.03):
    """A rib's profile as skinribs.solid draws it, points (across, up from the wall) in order: `b` wide, `high` over the wall."""
    from .skinribs import _blend

    def field(s, z):
        return _blend(z, -_blend(0.5 * b - np.abs(s), high - z, 0.35 * b), 2 * r)
    # (from a point under it each ray meets it once)
    t = np.linspace(-1, 1, 2401) * np.arctan(0.5 * b + 2 * r)
    lo, up = np.zeros(len(t)), np.full(len(t), (high + 1.5) / np.cos(t).min())
    for _ in range(50):
        d = 0.5 * (lo + up)
        part = field(d * np.sin(t), d * np.cos(t) - 1.0) < 0
        lo, up = np.where(part, d, lo), np.where(part, up, d)
    Q = np.c_[lo * np.sin(t), lo * np.cos(t) - 1.0]
    u = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    Q = np.c_[tuple(np.interp(np.linspace(0, u[-1], int(u[-1] / step) + 2), u, x) for x in Q.T)]
    on = 0.5 * b + 2 * r + np.arange(0.45, 0.01, -step)          # (a cell of the grid on, along the wall)
    on = np.c_[on, 0.0 * on]
    return np.r_[on * [-1.0, 1.0], Q, on[::-1]]


def _on_ridges(V, F, N, A, left, held, ribs, least):
    """[Carried]: the ribs' own fillets and tops, at the profile they were drawn at. `V`, `left` and `held` are brought up to date.
    The height is the one the corners along its middle have: a rib is as tall as its strength needs there, the report has the tallest."""
    out = []
    for a, c, tall, n, level, b, r in ribs:
        ax = np.cross(n, np.eye(3)[a])
        i = np.flatnonzero(left)
        s, z = V[:, a] - c, V @ n - level
        near = (np.abs(s) < 0.5 * b + 2 * r + 0.4) & (z > -0.03) & (z < tall + 0.03)
        i = i[near[F[i]].all(1) & (np.abs(N[i] @ ax) < 0.02)]
        mid = np.unique(F[i])
        mid = mid[np.abs(s[mid]) < 0.15 * b]
        if A[i].sum() < least or not len(mid):
            continue
        k, many = np.unique(np.round(z[mid] / 0.01), return_counts=True)
        done = []
        for h in k[np.argsort(-many, kind="stable")][:4] * 0.01:
            if h < 0.05 or any(abs(h - x) < 0.015 for x in done):
                continue
            done.append(h)
            on = np.abs(z[mid] - h) < 0.01
            h = float(np.median(z[mid][on]))
            Q = _ridge(b, tall if abs(h - tall) < TOL else h, r)
            if (one := _curve(Q + [c, level], np.ones(len(Q)), 1e-3, flat=0)) is None:
                continue
            shape = Carried(ax, np.eye(3)[a], n, one, span=(0.0, 0.0))
            i = i[left[i]]
            v = np.unique(F[i])
            ok = np.zeros(len(V), bool)
            ok[v] = shape.dist(V[v]) <= np.where(held[v], TOL, 2 * TOL)
            on = np.zeros(len(F), bool)
            on[g := i[ok[F[i]].all(1)]] = True
            on[g] = np.abs(np.einsum("ij,ij->i", shape.normal(V[F[g]].mean(1)), N[g])) > shape.lean
            for g in _pieces(F, on):
                if A[g].sum() < least:
                    continue
                v = np.unique(F[g])
                y = V[v] @ ax
                shape.span = (y.min(), y.max())
                if (bow := _bow(V, F, g, shape)) > RISE:
                    continue
                piece = Carried(ax, shape.t, n, one, span=shape.span)
                piece.bow = bow
                V[v[~held[v]]] = piece.onto(V[v[~held[v]]])
                held[v] = True
                left[g] = False
                out.append(piece)
    return out


def sweeps(mesh, lab, ribs=(), least=0.3):
    """(the mesh with the points of its straight fillets and low ribs on one smooth profile each, [Carried]): of the triangles no
    drawn surface holds (`lab` 0), each stretch over `least` mm2 that runs along x, y or z: the `ribs` (`ridges`) at the profile they
    were drawn at, then what is left on a calm curve through its own points. A point shared with anything else stays. Where two profiles meet in one stretch (a rib's foot on a wall, then on a mount) the larger is taken first, then what is
    left; a triangle on none stays a facet."""
    import trimesh

    V, F = np.asarray(mesh.vertices, float).copy(), np.asarray(mesh.faces, np.int64)
    N, A = np.asarray(mesh.face_normals), np.asarray(mesh.area_faces)
    left, held = lab == 0, np.zeros(len(V), bool)
    held[F[~left]] = True
    out = _on_ridges(V, F, N, A, left, held, ribs, least)
    for a in (0, 1, 2) * 3:
        ax = np.eye(3)[a]
        for f in _stretches(mesh, left & (np.abs(N[:, a]) < 0.01), 35.0):
            if A[f].sum() < least or len(f) < 6:
                continue
            n = (N[f] * A[f][:, None]).sum(0)
            n[a] = 0.0
            if np.linalg.norm(n) < 1e-9:
                continue
            n /= np.linalg.norm(n)
            f = f[N[f] @ n > 0.17]                               # (past 80 degrees it is no height over its own width)
            t = np.cross(ax, n)
            v, inv = np.unique(F[f], return_inverse=True)
            inv = inv.reshape(-1, 3)
            Q = np.c_[V[v] @ t, V[v] @ n]
            got = _profile(Q, inv, A[f], held[v])
            if got is None:
                continue
            h, on = got
            on = on[inv].all(1)
            if A[f[on]].sum() < least:
                continue
            g = f[on]
            v = np.unique(F[g])
            z = V[v] @ ax
            one = Carried(ax, t, n, h, span=(z.min(), z.max()))
            # its own facets may stand inside the curve (the grid puts six points round a rib's top), the corners may not
            one.bow = _bow(V, F, g, one)
            turn = np.einsum("ij,ij->i", one.normal(V[F[g]].mean(1)), N[g])
            g = g[np.abs(turn) > one.lean] if one.bow <= COARSE else g[:0]
            if A[g].sum() < least:
                continue
            v = np.unique(F[g])
            free = v[~held[v]]
            V[free] = one.onto(V[free])
            held[v] = True
            out.append(one)
            left[g] = False
    return trimesh.Trimesh(V, F, process=False), out


def _bends(Q, least=0.05):
    """How many times the curve through `Q` turns the other way, a turn under `least` rad in all not counted."""
    a = np.unwrap(np.arctan2(*np.diff(Q, axis=0).T[::-1]))
    n, way, far = 0, 0, a[0]
    for x in a:
        if way and (x - far) * way < -least or not way and abs(x - far) > least:
            n, way, far = n + bool(way), 1 if x > far else -1, x
        elif (x - far) * way > 0:
            far = x
    return n


def _profile(Q, T, area, held):
    """(the curve through the points `Q` of the triangles `T`, seen along the axis, which points are within TOL of it), or None: the
    places most of the area is at first, and none beside one of those at another height."""
    nc, g = _heaps(Q, 0.02)
    if nc < 3:
        return None
    w = np.where(held, 100.0, 1.0)                               # (a point shared with a drawn face is where it is)
    m = np.bincount(g, w)
    G = np.c_[np.bincount(g, w * Q[:, 0]), np.bincount(g, w * Q[:, 1])] / m[:, None]
    much = np.bincount(g[T].ravel(), np.repeat(area, 3), minlength=nc)
    take = []
    for k in np.argsort(-much):
        if all(abs(G[k, 0] - G[j, 0]) > max(0.03, 0.2 * abs(G[k, 1] - G[j, 1])) for j in take):
            take.append(int(k))
    take = np.array(take)
    for _ in range(4):
        o = take[np.argsort(G[take, 0])]
        if len(o) < 3 or not 0.05 < np.ptp(G[o, 0]) < 8.0:
            return None
        for off in (0.014, 0.01, 7e-3, 5e-3, 3e-3):                 # (the calmest first)
            if (h := _curve(G[o], np.ones(len(o)), off)) is None:
                continue
            one = Carried(-np.eye(3)[2], np.eye(3)[0], np.eye(3)[1], h, span=(0, 0))
            d = one.dist(np.c_[Q, np.zeros(len(Q))])
            if d[np.isin(g, o)].max() <= TOL and _bends(h(one._u)) <= max(_bends(G[o]), 1):
                return h, d <= TOL
        # the place that turns the curve most for what it holds goes
        d = np.abs(np.diff(np.arctan2(*np.diff(G[o], axis=0).T[::-1])))
        if len(d) < 2:
            return None
        take = np.delete(o, 1 + int(np.argmax(d / np.sqrt(much[o[1:-1]] + 1e-6))))
    return None


def solid(mesh, surfs, notes=None, curved=True, ribs=()):
    """(OpenCascade solid, the mesh it was built on, mm moved, [the curved surfaces used]): the closed `mesh` with one face on each stretch of `surfs`, its
    other triangles planar faces. Raises RuntimeError where that is not a valid solid of the mesh's volume."""
    from . import step
    from .shapes import Cylinder, manifold_from_trimesh, trimesh_from_manifold
    from .sharp import mesh_distance

    notes = [] if notes is None else notes
    at, lab, moved = put(mesh, surfs)
    at, swept = sweeps(at, lab, ribs) if curved else (at, [])
    try:
        man = manifold_from_trimesh(at)
    except ValueError:                                       # (moved points shut a sliver: the mesh as it came)
        man, moved = manifold_from_trimesh(mesh), 0.0
    for tol in (SIMPLE, 0.1 * SIMPLE, None):
        built = step._clean_cut(step._drop_specks(trimesh_from_manifold(man if tol is None else man.simplify(tol))))
        # (manifold3d does not hold to `tol` everywhere: a pendant's lid lost a corner 0.086 mm off, at 0 as well)
        if np.abs(mesh_distance(built, mesh.vertices, cap=1.0)).max() <= 2 * TOL:
            break
    used = {int(i) for i in np.unique(lab) if i}
    round_ = [Cylinder(s.p0, s.p0 + s.length * s.axis, s.r) for i, s in enumerate(surfs, 1) if i in used and s.kind == "cylinder"]
    swept += [s for i, s in enumerate(surfs, 1) if i in used and s.kind == "turned"]
    for s in swept:
        s.within = None                                      # (`put` is done: a corner it left off a round makes no face on it now)
    rise = max((s.bow for s in swept), default=0.0)
    shape = step._mesh_solid(built, round_ + swept, float(built.volume), notes, slack=max(TOL, rise) * float(built.area))
    shape, met = seams(shape)
    notes.append({"seams": met})
    return step._unify(shape), built, moved, swept


def _foot(s, P, q, turns=12):
    """The point of an adaptor's surface nearest P, from (u, v) near it: ((u, v), the point, its normal)."""
    from OCP.gp import gp_Pnt, gp_Vec

    o, a, b = gp_Pnt(), gp_Vec(), gp_Vec()
    # (a spline ends where its knots do: a reader has nothing past there, though here it would still give a value)
    ends = np.array([[s.FirstUParameter(), s.FirstVParameter()], [s.LastUParameter(), s.LastVParameter()]])
    ends[:, [s.IsUPeriodic(), s.IsVPeriodic()]] = [[-np.inf], [np.inf]]
    for k in range(turns):
        s.D1(float(q[0]), float(q[1]), o, a, b)
        J, c = np.array([a.Coord(), b.Coord()]).T, np.array(o.Coord())
        d = np.linalg.lstsq(J, P - c, rcond=None)[0]
        if k == turns - 1 or np.abs(J @ d).max() < 1e-9:
            break
        q = np.clip(q + d, *ends)
    n = np.cross(J[:, 0], J[:, 1])
    return q, c, n / max(np.linalg.norm(n), 1e-30)


def _bspline(Q, t0, t1, flat):
    """The polynomial through Q at even steps from t0 to t1, as a curve in space or in (u, v) (`flat`)."""
    from math import comb

    from OCP.Geom import Geom_BSplineCurve
    from OCP.Geom2d import Geom2d_BSplineCurve
    from OCP.gp import gp_Pnt, gp_Pnt2d
    from OCP.OCP.collections import Array1_double, Array1_gp_Pnt, Array1_gp_Pnt2d, Array1_int

    n = len(Q) - 1
    t = np.linspace(0, 1, n + 1)[:, None]
    B = np.array([comb(n, k) for k in range(n + 1)]) * t ** np.arange(n + 1) * (1 - t) ** (n - np.arange(n + 1))
    C = np.linalg.solve(B, Q)
    C[0], C[-1] = Q[0], Q[-1]
    poles = (Array1_gp_Pnt2d if flat else Array1_gp_Pnt)(1, n + 1)
    for i, q in enumerate(C):
        poles.SetValue(i + 1, (gp_Pnt2d if flat else gp_Pnt)(*map(float, q)))
    knots, mults = Array1_double(1, 2), Array1_int(1, 2)
    for i, v in enumerate((t0, t1)):
        knots.SetValue(i + 1, float(v))
        mults.SetValue(i + 1, n + 1)
    return (Geom2d_BSplineCurve if flat else Geom_BSplineCurve)(poles, knots, mults, n)


def _bent(face, curves, least):
    """The planar triangle `face` as a surface that passes through `curves` ({an edge's number in it: points along it}) and keeps its
    other edges straight, or None. Over the triangle's plane it stands up by products of two of its corner weights, each nothing
    along the two edges it is not for."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.Geom import Geom_BezierSurface
    from OCP.gp import gp_Pnt
    from OCP.OCP.collections import Array2_gp_Pnt
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Wire

    edges, ex = [], TopExp_Explorer(face, TopAbs_EDGE)
    while ex.More():
        edges.append(TopoDS.Edge(ex.Current()))
        ex.Next()
    if len(edges) != 3:
        return None
    ends = []
    for e in edges:
        t0, t1 = BRep_Tool.Range_s(e)
        c = BRep_Tool.Curve_s(e, t0, t1)
        q = [np.array(c.Value(float(t)).Coord()) for t in (t0, t1)]
        ends.append(q[::-1] if e.Orientation() == TopAbs_REVERSED else q)
    order = [0, *(k for k in (1, 2) if np.linalg.norm(ends[k][0] - ends[0][1]) < 1e-7)]
    order += [k for k in range(3) if k not in order]
    A, B, C = (ends[k][0] for k in order)
    n = np.cross(B - A, C - A)
    twice = float(np.linalg.norm(n))
    if twice < 1e-9:
        return None
    n, x = n / twice, (B - A) / np.linalg.norm(B - A)
    y = np.cross(n, x)
    flat = np.array([[(P - A) @ x, (P - A) @ y] for P in (A, B, C)])
    M = np.linalg.inv(np.column_stack([flat, np.ones(3)]).T)

    def stands(q):
        """Each product at plane points q: (points, 3 edges x 5)."""
        w = np.column_stack([q, np.ones(len(q))]) @ M.T
        return np.column_stack([w[:, i] * w[:, j] * (w[:, i] - w[:, j]) ** k for i, j in ((0, 1), (1, 2), (2, 0)) for k in range(5)])
    put = {k: np.column_stack([(Q - A) @ x, (Q - A) @ y]) for k, Q in curves.items()}
    cols = np.repeat([k in curves for k in order], 5)
    J = np.vstack([stands(q) for q in put.values()])[:, cols]
    up = np.concatenate([(Q - A) @ n for Q in curves.values()])
    c = np.linalg.lstsq(J, up, rcond=1e-10)[0]
    if np.abs(J @ c - up).max() > 0.5 * least:
        return None
    lo, hi = flat.min(0), flat.max(0)
    for q in put.values():
        lo, hi = np.minimum(lo, q.min(0)), np.maximum(hi, q.max(0))
    lo, hi = lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)
    # degree 2 + 4 in either way at most: a Bezier patch of degree 6 over the box round it holds it exactly
    t = np.linspace(0, 1, 7)
    G = lo + np.stack(np.meshgrid(t, t, indexing="ij"), -1).reshape(-1, 2) * (hi - lo)
    Z = (stands(G)[:, cols] @ c).reshape(7, 7)
    from math import comb
    W = np.linalg.inv(np.array([comb(6, k) for k in range(7)]) * t[:, None] ** np.arange(7) * (1 - t[:, None]) ** (6 - np.arange(7)))
    Z = W @ Z @ W.T
    poles = Array2_gp_Pnt(1, 7, 1, 7)
    for i in range(7):
        for j in range(7):
            q = lo + np.array([i, j]) / 6 * (hi - lo)
            poles.SetValue(i + 1, j + 1, gp_Pnt(*map(float, A + q[0] * x + q[1] * y + Z[i, j] * n)))
    bb, out, wire = BRep_Builder(), TopoDS_Face(), TopoDS_Wire()
    bb.MakeFace(out, Geom_BezierSurface(poles), 1e-7)
    bb.MakeWire(wire)
    for k, e in enumerate(edges):
        t0, t1 = BRep_Tool.Range_s(e)
        q = put.get(k)
        if q is None:
            P = ends[k][::-1] if e.Orientation() == TopAbs_REVERSED else ends[k]
            q = np.array([[(p - A) @ x, (p - A) @ y] for p in P])
        bb.UpdateEdge(e, _bspline((q - lo) / (hi - lo), t0, t1, True), out, 1e-7)
        bb.Add(wire, e)
    bb.Add(out, wire)
    return (out, [A, B, C]) if BRepCheck_Analyzer(out).IsValid() else None


def seams(shape, least=GAP, steps=6):
    """`shape`, a solid of `step._mesh_solid`, with every edge of a curved face put where its two faces meet: (the solid, {"edges": those
    apart by over `least` before, "left": still, "worst": mm at one left, "bow": mm at the widest that is mended, "bent": [the
    corners of each facet bent to its edge], "chords": [(from, to, mm the edge now stands off it)]}).

    `_mesh_solid` gives a curved face the edges of the triangles beside it, chords: the face bows out from under its own edge, by
    0.05 mm on a desk hub, and the file had a gap as wide along it that only the edge's tolerance covered. Between the same corners
    the edge now runs on both faces. Where the two are so nearly tangent that they do not meet near the chord, the edge is the
    curved face's own there and the facet beside it is bent to it; a true plane stays one, and then the chord stays too."""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.GeomAbs import GeomAbs_Plane
    from OCP.OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as Map
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS, TopoDS_Shell

    from .step import _count
    from .surfacing import _edge_face_map

    m, which, bb, at = _edge_face_map(), Map(), BRep_Builder(), TopLoc_Location()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, m)
    TopExp.MapShapes_s(shape, TopAbs_FACE, which)
    surf = [None] + [BRepAdaptor_Surface(TopoDS.Face(which.FindKey(i))) for i in range(1, which.Extent() + 1)]
    level = [s is not None and s.GetType() == GeomAbs_Plane for s in surf]

    def plane(i):
        q = surf[i].Plane()
        d = np.array(q.Axis().Direction().Coord())
        return d, float(d @ np.array(q.Location().Coord()))
    sides, wide = {}, set()
    for i in range(1, m.Extent() + 1):
        two = [which.FindIndex(f) for f in m.FindFromIndex(i)]
        if len(two) != 2 or two[0] == two[1]:
            continue
        if level[two[0]] and level[two[1]]:
            (a, d), (b, h) = plane(two[0]), plane(two[1])
            if abs(a @ b) > 1 - 1e-10 and abs(d - h * np.sign(a @ b)) < 1e-4:
                wide.update(two)                             # a triangle of a larger flat
        else:
            sides[i] = two
    moved, bends, apart, left = {}, {}, 0, []
    for i, two in sides.items():
        S = [surf[k] for k in two]
        e = TopoDS.Edge(m.FindKey(i))
        t0, t1 = BRep_Tool.Range_s(e)
        old = BRep_Tool.Curve_s(e, t0, t1)
        ts = np.linspace(t0, t1, steps + 1)
        X = np.array([old.Value(float(t)).Coord() for t in ts])
        flat = [BRep_Tool.CurveOnSurface_s(e, TopoDS.Face(which.FindKey(k)), t0, t1) for k in two]
        UV = [np.array([c.Value(float(t)).Coord() for t in ts]) for c in flat]
        on = [np.array([s.Value(*map(float, q)).Coord() for q in uv]) for s, uv in zip(S, UV)]
        gap = float(np.linalg.norm(on[0] - on[1], axis=1).max())
        if gap <= least:
            continue
        apart += 1
        T = X[-1] - X[0]
        long = np.linalg.norm(T)
        T = T / max(long, 1e-30)
        Y, off = X.copy(), 0.0
        for k in range(1, steps):
            for _ in range(20):
                feet = [_foot(s, Y[k], uv[k]) for s, uv in zip(S, UV)]
                N, r = np.array([n for _, _, n in feet]), np.array([(Y[k] - c) @ n for _, c, n in feet])
                for uv, (q, _, _) in zip(UV, feet):
                    uv[k] = q
                if np.abs(r).max() < 1e-8:
                    break
                d = -np.linalg.lstsq(np.vstack([N, T]), np.append(r, 0.0), rcond=1e-3)[0]
                Y[k] += d * min(1.0, 0.25 * long / max(np.linalg.norm(d), 1e-30))
            off = max(off, np.abs(r).max(), 0.0 if np.linalg.norm(Y[k] - X[k]) < BULGE * long else 1.0)
            if off > 0.5 * least:
                break
        facet = [k for k in two if level[k]]
        own = None
        if facet and facet[0] not in wide:                   # the curved face's own side of the edge, from corner to corner
            j = two.index(facet[0])
            w = np.linspace(0, 1, steps + 1)[:, None]
            own = on[1 - j] + (1 - w) * (X[0] - on[1 - j][0]) + w * (X[-1] - on[1 - j][-1])
        moved[i] = {"edge": e, "two": two, "old": old, "flat": flat, "gap": gap, "own": own, "facet": facet[0] if facet else None,
                    "chord": (X[0], X[-1], float(np.linalg.norm(Y - X, axis=1).max()))}
        if off > 0.5 * least:
            bends[i] = moved.pop(i)
            continue
        bb.UpdateEdge(e, _bspline(Y, t0, t1, False), at, 1e-7)
        for k, uv in zip(two, UV):
            if not level[k]:
                bb.UpdateEdge(e, _bspline(uv, t0, t1, True), TopoDS.Face(which.FindKey(k)), 1e-7)

    def back(keys):
        for i in keys:
            q = bends[i] = moved.pop(i)
            bb.UpdateEdge(q["edge"], q["old"], at, 1e-7)
            for k, c in zip(q["two"], q["flat"]):
                if not level[k]:
                    bb.UpdateEdge(q["edge"], c, TopoDS.Face(which.FindKey(k)), 1e-7)

    def sound(k):
        return BRepCheck_Analyzer(TopoDS.Face(which.FindKey(k))).IsValid()
    # a facet's edge that runs into its others first, each alone; then all those of a curved face that is still not right
    for only in (True, False):
        bad = {k for k in {k for q in moved.values() for k in q["two"] if level[k] or not only} if (level[k] or not only) and not sound(k)}
        back([i for i, q in moved.items() if bad & set(q["two"])])
    # the facets beside what is left
    todo, new, bent, bow = {}, {}, [], 0.0
    for i, q in bends.items():
        if q["own"] is None:
            left.append(q["gap"])
        else:
            todo.setdefault(q["facet"], []).append(i)
    for k, keys in todo.items():
        face, curves = TopoDS.Face(which.FindKey(k)), {}
        ex, n = TopExp_Explorer(face, TopAbs_EDGE), 0
        while ex.More():
            i = m.FindIndex(ex.Current())
            if i in keys:
                curves[n] = bends[i]["own"]
            elif i in moved:                                 # (one it had in its own plane)
                t0, t1 = BRep_Tool.Range_s(moved[i]["edge"])
                c = BRep_Tool.Curve_s(moved[i]["edge"], t0, t1)
                curves[n] = np.array([c.Value(float(t)).Coord() for t in np.linspace(t0, t1, steps + 1)])
            ex.Next()
            n += 1
        made = _bent(face, curves, least)
        if made is None:
            left += [bends[i]["gap"] for i in keys]
            continue
        new[k], corners = made
        bent.append(corners)
        bow = max(bow, *(bends[i]["gap"] for i in keys))
        for i in keys:
            t0, t1 = BRep_Tool.Range_s(bends[i]["edge"])
            bb.UpdateEdge(bends[i]["edge"], _bspline(bends[i]["own"], t0, t1, False), at, 1e-7)
    out = shape
    if new and _count(shape, "solid") == 1:
        shell, ex = TopoDS_Shell(), TopExp_Explorer(shape, TopAbs_FACE)
        bb.MakeShell(shell)
        while ex.More():
            bb.Add(shell, new.get(which.FindIndex(ex.Current()), ex.Current()))
            ex.Next()
        shell.Closed(True)
        out = BRepBuilderAPI_MakeSolid(shell).Solid()
    return out, {"edges": apart, "bent": bent, "chords": [q["chord"] for q in moved.values()],
                 "bow": round(max([bow, *(q["gap"] for q in moved.values())]), 4), "left": len(left), "worst": round(max(left, default=0.0), 4)}


def kinds(shape, surfs):
    """[(what, mm2)] of each face, in OpenCascade's order: a plane or a cylinder by construction, a free surface, and a facet: a
    triangle, or a few in one plane, of what is curved."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.GeomAbs import GeomAbs_BezierSurface, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    planes = [s for s in surfs if s.kind == "plane"]
    N = np.array([s.n for s in planes]).reshape(-1, 3)
    D = np.array([s.n @ s.p for s in planes])
    out = []
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        f = TopoDS.Face(ex.Current())
        s = BRepAdaptor_Surface(f)
        g = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f, g)
        if s.GetType() == GeomAbs_Plane:
            d, o = s.Plane().Axis().Direction(), s.Plane().Location()
            d, o = np.array([d.X(), d.Y(), d.Z()]), np.array([o.X(), o.Y(), o.Z()])
            c = N @ d
            k = "plane" if len(N) and ((np.abs(np.abs(c) - 1) < 1e-7) & (np.abs(D * np.sign(c) - d @ o) < 1e-4)).any() else "facet"
        else:
            k = {GeomAbs_Cylinder: "cylinder", GeomAbs_Sphere: "sphere", GeomAbs_BezierSurface: "facet"}.get(s.GetType(), "free")     # (`_bent`)
        out.append((k, float(g.Mass())))
        ex.Next()
    return out


def _try(mesh, surfs, curved, ribs=()) -> dict:
    """What `write` reports of the solid on `surfs`, with its "shape", or with the "why" there is none."""
    import trimesh

    from .sharp import mesh_distance
    from .step import _count as count
    from .step import shape_to_trimesh, shape_valid

    out = {}
    try:
        shape, _, moved, used = solid(mesh, surfs, notes := [], curved, ribs)
        if not shape_valid(shape) or count(shape, "solid") != 1:
            raise RuntimeError("not one valid solid")
    except RuntimeError as exc:
        return {"why": str(exc)}
    out["shape"] = shape
    made = kinds(shape, surfs)
    out["faces"] = {k: sum(q == k for q, _ in made) for k in dict.fromkeys(k for k, _ in made)}
    out["area"] = {k: round(sum(a for q, a in made if q == k), 1) for k in out["faces"]}
    back = shape_to_trimesh(shape, deflection=0.004)
    P = mesh.vertices[::max(1, len(mesh.vertices) // 40000)]
    S = back.sample(40000, seed=0)
    d, e = np.abs(mesh_distance(back, P, cap=1.0)), np.abs(mesh_distance(mesh, S, cap=1.0))
    met = next((n["seams"] for n in notes if "seams" in n), {})
    bent, chords, bow = met.pop("bent", []), met.pop("chords", []), met.get("bow", 0.0)
    met["facetsBent"] = len(bent)
    rise = max([s.bow for s in used] + [bow])
    out.update(volume=round(float(back.volume), 3), farthest=round(float(max(d.max(), e.max())), 4), cornersOff=round(float(d.max()), 4),
               moved=round(moved, 4), ownFacets=round(rise, 4))
    if notes:
        out["notes"] = notes
    # No corner of the STL is over 2 TOL off. A curved face stands over the STL's own facets as far as they rise inside the round they
    # are of (the tolerance the designer exported with, the room's grid); what else is over 2 TOL off is between the two, along a
    # curved face's edge, which is a chord as well; or it is where such a face stood off that chord and its edge now runs (`seams`).
    S, far = S[e > 2 * TOL], e[e > 2 * TOL]
    near = np.min([s.dist(S) for s in used] or [np.full(len(S), np.inf)], axis=0) if len(S) else np.zeros(0)
    for c in (c for c in surfs if c.kind == "cylinder" and len(S)):                 # (a bore or a round is no less a curved face)
        t = (S - c.p0) @ c.axis
        r = np.abs(np.linalg.norm(S - c.p0 - t[:, None] * c.axis, axis=1) - c.r)
        near = np.minimum(near, np.where((t > -TOL) & (t < c.length + TOL), r, np.inf))
    if bent and len(S):
        T = trimesh.Trimesh(np.reshape(bent, (-1, 3)), np.arange(3 * len(bent)).reshape(-1, 3), process=False)
        near = np.where(np.linalg.norm(trimesh.proximity.closest_point(T, S)[0] - S, axis=1) <= bow + 1e-3, 0.0, near)
    for a, b, by in chords if len(S) else ():
        t = np.clip((S - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
        near[np.linalg.norm(a + t[:, None] * (b - a) - S, axis=1) <= by + 1e-3] = 0.0
    off = d.max() > 2 * TOL or e.max() > max(2 * TOL, rise + TOL) or (near > np.maximum(5e-3, rise + 5e-3 - far)).any()
    # a true round holds more than its facets did, a hole less: that much at most
    soft = sum(out["area"].get(k, 0.0) * max(TOL, rise if k != "cylinder" else 0.0) for k in ("cylinder", "sphere", "free"))
    soft += bow * sum(0.5 * float(np.linalg.norm(np.cross(b - a, c - a))) for a, b, c in bent)
    if off or abs(back.volume - mesh.volume) > 1e-3 * mesh.volume + soft:
        out["why"] = f"{out['farthest']:.3f} mm from the STL and {back.volume - mesh.volume:.2f} mm3 off it"
    return out


def write(study, mesh, report: dict, path: str, name=None) -> dict:
    """The half `mesh` (as delivered) of `study` as a STEP file at `path`, or why not. `report`: its loadpath.structure report.
    {"ok", "path", "faces": {plane, cylinder, free, facet}, "area", "volume", "meshVolume", "farthest": mm between the two
    surfaces, "seconds", "why": where not ok}. A file is written only when it is right."""
    from .step import write_step

    t0 = time.time()
    out = {"ok": False, "path": None, "meshVolume": round(float(mesh.volume), 3)}
    mesh = mesh.copy()
    mesh.merge_vertices()
    made = surfaces(study, report)
    every, ribs = [s for s, _ in made], ridges(made, report)
    for curved in (True, False):                             # (where the curved faces make no right solid: flats and bores alone)
        got = _try(mesh, every if curved else [s for s in every if not hasattr(s, "onto")], curved, ribs)
        shape = got.pop("shape", None)
        if "why" not in got:
            wrote = write_step(shape, path, name=name, verify=True)
            if wrote.get("readBackValid"):
                return {**out, **got, "ok": True, "path": path, "bytes": os.path.getsize(path), "seconds": round(time.time() - t0, 1)}
            os.remove(path)
            got["why"] = "the file does not read back as a valid solid"
        if curved:
            out["curvedRefused"] = got["why"]
    out.update(got)
    return {**out, "seconds": round(time.time() - t0, 1)}


def deliver(study_path: str, design_dir: str) -> dict:
    """`write` for a half as `loadpath enclosure --run` leaves it: a .step beside its .stl. A half the optimizer or a switch or feel
    design made has its exterior, the skin moved in from it and what is drawn; what was grown is facets."""
    import trimesh

    from .enclosure import _delivered
    from .spec import study_from_dict

    with open(study_path) as fh:
        raw = json.load(fh)
    stl, report = _delivered(design_dir, raw["name"])
    if stl is None or not os.path.exists(stl):
        return {"ok": False, "path": None, "why": "no delivered part"}
    if (report or {}).get("format") != "loadpath.structure/1":
        skin = raw.get("skin")
        report = {"wall": skin.get("thickness") if isinstance(skin, dict) else skin}
    return write(study_from_dict(raw, base_dir=os.path.dirname(os.path.abspath(study_path))), trimesh.load(stl, force="mesh"), report,
                 os.path.splitext(stl)[0] + ".step", name=raw["name"])


def main(argv=None) -> int:
    """python -m loadpath.halfstep HALF.study.json DESIGN_DIR: the STEP of a half `loadpath enclosure --run` delivered."""
    import argparse

    ap = argparse.ArgumentParser(prog="python -m loadpath.halfstep", description=main.__doc__)
    ap.add_argument("study")
    ap.add_argument("design")
    a = ap.parse_args(argv)
    r = deliver(a.study, a.design)
    print(json.dumps(r, indent=1))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
