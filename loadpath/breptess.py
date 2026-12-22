"""
A closed triangle mesh from a B-rep, stitched by its topology.

OpenCascade cuts each edge of a solid into points once and hands both faces
beside it the same points, so a closed solid has a closed mesh by
construction. Each face still carries its own copy of them, evaluated on its
own surface, and the copies differ by up to the edge's tolerance (real files
hold edges good to 0.01 mm and worse). Welding them by position therefore
leaves cracks at tight tolerances and closes real detail at loose ones.
`tessellate` joins them by identity instead: node k of an edge in one face
is node k of the same edge in the other. No distance is involved.

Triangles of no area are kept: a sliver across a tolerant edge is what holds
its two neighbours together, and dropping it opens the mesh (NIST CTC-04:
264 slivers dropped, 264 open edges).

Where OpenCascade's mesher gives up on a face (it does on slits of no area
left by a modeller's fillets, and on some plain chamfer cones), `_fill`
triangulates that face here, from the points its edges already have, on the
face's own surface to the same chord error, so the solid still closes and
nothing about the shape is guessed.

Checked against the volume OpenCascade integrates from the exact surfaces
(tests/test_cadimport.py, and every source of `loadpath.evals.truth`, whose
solids agree to within 0.007 mm of mean offset at a 0.05 mm chord error).
"""
from __future__ import annotations

import numpy as np

__all__ = ["tessellate"]


def _as(kind, shape):
    """A shape as the Face, Edge or Wire it is (cadquery-ocp 7 and 8 name the cast differently)."""
    from OCP.TopoDS import TopoDS
    return (getattr(TopoDS, kind + "_s", None) or getattr(TopoDS, kind))(shape)


class _ShapeIndex:
    """Numbers shapes by identity (IsSame: one topological shape in one
    place, whichever way round it is used)."""

    def __init__(self):
        self.of, self.n = {}, 0

    def __call__(self, shape):
        from OCP.TopAbs import TopAbs_FORWARD
        shape = shape.Oriented(TopAbs_FORWARD)
        row = self.of.setdefault(hash(shape), [])
        for other, i in row:
            if shape.IsSame(other):
                return i
        row.append((shape, self.n))
        self.n += 1
        return self.n - 1


def _find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _odd(pairs):
    pairs = np.sort(np.asarray(pairs, np.int64).reshape(-1, 2), axis=1)
    u, n = np.unique(pairs, axis=0, return_counts=True)
    return u[n % 2 == 1]


def _bounded_by(T, segs):
    """Whether a face's triangles end exactly at its edges' points."""
    return np.array_equal(_odd(T[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)), _odd(segs))


def tessellate(shape, tolerance: float, angle: float = 0.2):
    """(mesh, owner, faces) of an OpenCascade shape: a trimesh whose faces
    share nodes wherever the shape's faces share an edge, the index into
    `faces` of the B-rep face each triangle came from, and those faces in
    explorer order. `tolerance` mm chord error, `angle` rad between
    neighbouring facets. mesh.metadata["crossed"] lists faces whose boundary
    crosses itself in the file: closed, but only as good as that boundary."""
    import trimesh
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location

    BRepMesh_IncrementalMesh(shape, tolerance, False, angle, True)
    V, F, owner, faces = [], [], [], []
    edges, corners = _ShapeIndex(), _ShapeIndex()
    along = {}                       # edge -> (its nodes, their parameters) in the first face that had it
    crossed = []
    missed = []                      # faces OpenCascade could not mesh
    at = {}                          # vertex -> a node on it
    joins = []
    off = 0
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        f = _as("Face", ex.Current())
        fi = len(faces)
        faces.append(f)
        ex.Next()
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(f, loc)
        if tri is None or tri.NbTriangles() == 0:
            missed.append(fi)
            continue
        nn, nt = tri.NbNodes(), tri.NbTriangles()
        P = np.array([(p.X(), p.Y(), p.Z()) for p in map(tri.Node, range(1, nn + 1))], float).reshape(-1, 3)
        if not loc.IsIdentity():
            tr = loc.Transformation()
            M = np.array([[tr.Value(r, c) for c in range(1, 5)] for r in range(1, 4)])
            P = P @ M[:, :3].T + M[:, 3]
        T = np.array([tri.Triangle(i).Get() for i in range(1, nt + 1)], np.int64).reshape(-1, 3) - 1 + off
        cuts, segs = [], []
        ee = TopExp_Explorer(f, TopAbs_EDGE)
        while ee.More():
            e = _as("Edge", ee.Current())
            ee.Next()
            # a seam is met twice, once each way round: its orientation picks the side
            poly = BRep_Tool.PolygonOnTriangulation_s(e, tri, loc)
            if poly is not None:
                nodes = [poly.Node(i) - 1 + off for i in range(1, poly.NbNodes() + 1)]
                cuts.append((e, poly, nodes))
                segs += zip(nodes[:-1], nodes[1:])
        if not _bounded_by(T, segs):
            missed.append(fi)            # meshed, but not out to its edges
            continue
        V.append(P)
        F.append(T[:, ::-1] if f.Orientation() == TopAbs_REVERSED else T)
        owner.append(np.full(nt, fi))
        for e, poly, nodes in cuts:
            k = edges(e)
            if k not in along:
                along[k] = nodes, [poly.Parameter(i) for i in range(1, poly.NbNodes() + 1)]
            elif len(along[k][0]) == len(nodes):
                joins += zip(along[k][0], nodes)
            for v, n in ((TopExp.FirstVertex_s(e), nodes[0]), (TopExp.LastVertex_s(e), nodes[-1])):
                if not v.IsNull():
                    joins.append((at.setdefault(corners(v), n), n))
        off += nn
    for fi in missed:
        got = _fill(faces[fi], edges, along, corners, at, off, tolerance, angle)
        if got is None:
            continue
        P, T, more, folded = got
        if folded:
            crossed.append(fi)
        V.append(P)
        F.append(T[:, ::-1] if faces[fi].Orientation() == TopAbs_REVERSED else T)
        owner.append(np.full(len(T), fi))
        joins += more
        off += len(P)
    if not V:
        return trimesh.Trimesh(), np.zeros(0, np.int64), faces
    V, F, owner = np.concatenate(V), np.concatenate(F), np.concatenate(owner)
    parent = list(range(len(V)))
    for a, b in joins:
        a, b = _find(parent, a), _find(parent, b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    root = np.array([_find(parent, i) for i in range(len(V))], np.int64)
    F = root[F]
    keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
    m = trimesh.Trimesh(V, F[keep], process=False)
    m.remove_unreferenced_vertices()
    m.metadata["crossed"] = crossed
    return m, owner[keep], faces


# ---- faces OpenCascade could not mesh ------------------------------------------------

def _fill(face, edges, along, corners, at, off, tolerance, angle):
    """(points, triangles, joins, folded) of a face from its edges' points, or None
    when its boundary cannot be read. Points are numbered from `off`; edges
    no neighbour has cut yet are cut here and recorded in `along`."""
    import manifold3d as m3d
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.GCPnts import GCPnts_TangentialDeflection
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_WIRE
    from OCP.TopExp import TopExp, TopExp_Explorer

    face = _as("Face", face.Oriented(TopAbs_FORWARD))
    surf = BRepAdaptor_Surface(face, False)

    def on(uv):
        p = surf.Value(float(uv[0]), float(uv[1]))
        return p.X(), p.Y(), p.Z()

    P, UV, joins, loops = [], [], [], []
    wx = TopExp_Explorer(face, TopAbs_WIRE)
    while wx.More():
        loop = []
        ex = BRepTools_WireExplorer(_as("Wire", wx.Current()), face)
        wx.Next()
        while ex.More():
            e = ex.Current()
            ex.Next()
            pc = BRep_Tool.CurveOnSurface_s(e, face, 0.0, 0.0)
            if pc is None:
                return None
            ends = BRepAdaptor_Curve(e)
            k = edges(e)
            if BRep_Tool.Degenerated_s(e):
                t = [ends.FirstParameter(), ends.LastParameter()]
                nodes = [None, None]
            elif k in along:
                nodes, t = along[k]
            else:
                cut = GCPnts_TangentialDeflection(ends, angle, tolerance)
                t = [cut.Parameter(i) for i in range(1, cut.NbPoints() + 1)]
                nodes = [None] * len(t)
            q = [pc.Value(float(x)) for x in t]
            mine = list(range(off + len(P), off + len(P) + len(t)))
            UV += [(a.X(), a.Y()) for a in q]
            P += [on((a.X(), a.Y())) for a in q]
            if nodes[0] is not None:
                joins += zip(nodes, mine)
            elif not BRep_Tool.Degenerated_s(e):
                along[k] = mine, t
            for v, n in ((TopExp.FirstVertex_s(e), mine[0]), (TopExp.LastVertex_s(e), mine[-1])):
                if not v.IsNull():
                    joins.append((at.setdefault(corners(v), n), n))
            run = mine[::-1] if e.Orientation() == TopAbs_REVERSED else mine
            # each edge ends where the next begins: that point is met once
            loop += [(n - off) for n in run[:-1]]
            joins.append((run[-1], ("next", len(loops), len(loop))))
        if len(loop) > 2:
            loops.append(loop)
        else:
            loops.append([])
    # a run's last point is the next run's first
    joins = [(a, b if not isinstance(b, tuple) else off + loops[b[1]][b[2] % len(loops[b[1]])])
             for a, b in joins if not isinstance(b, tuple) or loops[b[1]]]
    loops = [q for q in loops if q]
    if not loops:
        return None
    P, UV = np.asarray(P, float), np.asarray(UV, float)
    # the parameter plane, each way stretched to millimetres
    size = []
    pt, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    for u, v in UV[:: max(1, len(UV) // 50)]:
        surf.D1(float(u), float(v), pt, du, dv)
        size.append((du.Magnitude(), dv.Magnitude()))
    size = np.maximum(np.mean(size, axis=0), 1e-9)
    flat = np.concatenate(loops)
    T = np.asarray(m3d.triangulate([UV[q] * size for q in loops]), np.int64).reshape(-1, 3)
    if len(T) == 0:
        return None
    T = flat[T]
    X = UV[T] * size
    a, b = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]
    turned = 0.5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    # folded by more than the chord error could along its whole boundary
    rim = sum(float(np.linalg.norm(np.diff(UV[q + q[:1]] * size, axis=0), axis=1).sum()) for q in loops)
    folded = -turned[turned < 0].sum() > tolerance * rim
    P, UV, T = _refine(P, UV, T, size, on, tolerance)
    return P, T + off, joins, folded


def _refine(P, UV, T, size, on, tolerance, rounds=20):
    """Turn a triangulation of a face's boundary points into one within
    `tolerance` of its surface: interior edges are flipped to Delaunay in the
    stretched parameter plane and split on the surface where they cut it by
    more than that. Boundary edges are never touched: the neighbours own them."""
    P, UV, T = [tuple(p) for p in P.tolist()], [tuple(q) for q in UV.tolist()], [tuple(t) for t in T.tolist()]
    T = [t for t in T if len(set(t)) == 3]
    su, sv = float(size[0]), float(size[1])

    def rel(i, o):
        return (UV[i][0] - UV[o][0]) * su, (UV[i][1] - UV[o][1]) * sv

    def area(a, b, c):
        (bx, by), (cx, cy) = rel(b, a), rel(c, a)
        return bx * cy - by * cx

    def in_circle(a, b, c, d):
        (ax, ay), (bx, by), (cx, cy) = rel(a, d), rel(b, d), rel(c, d)
        L = max(abs(ax), abs(ay), abs(bx), abs(by), abs(cx), abs(cy)) or 1.0
        det = ((ax * ax + ay * ay) * (bx * cy - by * cx) - (bx * bx + by * by) * (ax * cy - ay * cx)
               + (cx * cx + cy * cy) * (ax * by - ay * bx))
        return det > 1e-10 * L ** 4

    def sides():
        of = {}
        for i, (a, b, c) in enumerate(T):
            for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
                of[(x, y)] = (i, z)
        return of

    def flip():
        of = sides()
        todo = [k for k in of if k[0] < k[1]]
        budget = 50 * len(T) + 1000
        while todo and budget:
            budget -= 1
            a, b = todo.pop()
            if (a, b) not in of or (b, a) not in of:
                continue
            (i, c), (j, d) = of[(a, b)], of[(b, a)]
            if c == d or (c, d) in of or (d, c) in of or area(a, d, c) <= 0 or area(d, b, c) <= 0:
                continue
            if not in_circle(a, b, c, d):
                continue
            T[i], T[j] = (a, d, c), (d, b, c)
            del of[(a, b)], of[(b, a)]
            for k, t in ((i, T[i]), (j, T[j])):
                x, y, z = t
                of[(x, y)], of[(y, z)], of[(z, x)] = (k, z), (k, x), (k, y)
            todo += [(a, d), (d, b), (b, c), (c, a)]

    flip()
    for _ in range(rounds):
        of = sides()
        cut, busy = [], set()
        for (a, b), (i, c) in of.items():
            if a > b or (b, a) not in of:
                continue
            j, d = of[(b, a)]
            if i in busy or j in busy:
                continue
            if area(*T[i]) <= 0 or area(*T[j]) <= 0:
                continue                 # a boundary that crosses itself folds over here: no surface to follow
            uv = 0.5 * (UV[a][0] + UV[b][0]), 0.5 * (UV[a][1] + UV[b][1])
            q = on(uv)
            if sum((x - 0.5 * (y + z)) ** 2 for x, y, z in zip(q, P[a], P[b])) > tolerance ** 2:
                cut.append((a, b, c, d, i, j, uv, q))
                busy |= {i, j}
        if not cut:
            break
        for a, b, c, d, i, j, uv, q in cut:
            n = len(P)
            P.append(q)
            UV.append(uv)
            T[i], T[j] = (a, n, c), (n, b, c)
            T += [(b, n, d), (n, a, d)]
        flip()
    return np.asarray(P, float), np.asarray(UV, float), np.asarray(T, np.int64).reshape(-1, 3)
