"""
A delivered enclosure half as a STEP solid, from the shapes it was made of.

`skinribs.solid` makes a half by exact cuts on meshes: the exterior, less a room (its wall moved in by the wall's thickness, with
ribs of one width), plus the mounts as drawn. The mesh that comes out knows none of this, but the study and the report beside it do:
every face of it that is a plane or a cylinder by construction is one of

- a flat or a round of the exterior as the designer gave it, read off its facets;
- the same, moved in by the wall: the room's own walls;
- a side of a rib: a plane half a rib's width off one the report lists (`ribPlanes`);
- a flat or a round of something drawn: a mount, a lip, an opening, a room or a pocket.

`surfaces` lists them. `put` moves the mesh's points that are on them, to within what the room's grid leaves (TOL), onto them exactly,
and the triangles that lie on one become one face of it: a plane where the wall is flat, a cylinder where it is round. What lies on
none (the fillets along a rib's foot and top, a corner of three rounds, a freely curved outside) stays in facets, each a small plane,
and is counted. No surface is fitted to the delivered mesh.

The solid stands only if OpenCascade finds it valid, it is closed and one body, its volume is the mesh's, and no point of either is
farther than 2 TOL from the other. Otherwise no file is written and the reason is returned.

Checked on 2027-01-01 on four halves, none more than 0.016 mm from its STL: the desk hub of evals/products (213 planes, 48 cylinders,
24,208 facets on 27% of the surface) and, of the Omi pendant, whose maker's outside is one free curved mesh, the base (301, 82, 29,411
on 87%) and the cover (349, 52, 34,013 on 70%); and the band pod, grown by the optimizer, with no rib to name (48, 101, 27,423 on 47%).
What is missing for more: `brep.smooth_brep` over the same facets folds (12,325 patches, 18,125 mm2 of faces on 13,813 mm2 of hub).
The fillets are known too (`skinribs._blend` draws a parabola between two walls), but not where each ends: a rib's, a web's, a
mount's and a room's run into one another.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

TOL = 0.015        # mm: how near a triangle's corners are to a surface it lies on: a round given as 40 facets is 0.009 mm inside its circle
BOW = 0.02         # mm: a flat of a mesh is one facet of something round where a round through it would bow out by less than this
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


def surfaces(study, report: dict) -> list:
    """[(Surf, what)]: every plane and cylinder the half is bounded by, by construction, the surest first."""
    from .brep import Surf

    wall, b = float(report.get("wall") or 0.0), float(report.get("ribWidth") or 0.0)
    given = study.design_space if isinstance(study.design_space, (list, tuple)) else [study.design_space]
    out = []
    for q in (q for s in given for q in _of(s)):
        out.append((q, "outside"))
        if q.kind == "plane":
            for s in (1.0, -1.0):                            # (a drawn box's planes do not say which side is out)
                out.append((Surf("plane", p=q.p - s * wall * q.n, n=q.n, box=None, disk=None), "wall"))
        elif (r := q.r - wall * (1 if getattr(q, "shaft", True) else -1)) > 0.05:
            out.append((Surf("cylinder", p0=q.p0, axis=q.axis, r=r, length=q.length), "wall"))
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
    from .narrowband import face_cross

    lab = _on(mesh, surfs, tol)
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
        far = np.linalg.norm(P - V[v], axis=1) > 2 * tol
        P[far] = V[v][far]
        X[v] = P
    # a triangle that turned over on the way goes back, its corners with it
    was, now = face_cross(V, F), face_cross(X, F)
    for _ in range(20):
        bad = (was * now).sum(1) <= 0
        if not bad.any():
            break
        X[np.unique(F[bad])] = V[np.unique(F[bad])]
        now = face_cross(X, F)
    import trimesh

    return trimesh.Trimesh(X, F, process=False), lab, float(np.linalg.norm(X - V, axis=1).max(initial=0.0))


class Swept:
    """A profile carried straight along an axis: a fillet or a low rib between two places where something crosses it. `h`, a cubic
    spline, is the profile (across, out) over its own length u; (u, along the axis) are the surface's parameters."""
    kind, lean = "swept", 0.9

    def __init__(self, axis, t, n, h, lo, hi):
        self.axis, self.t, self.n, self.h, self.lo, self.hi = axis, t, n, h, np.asarray(lo, float), np.asarray(hi, float)
        self._u = np.linspace(self.lo[0], self.hi[0], 4001)
        self._q = h(self._u)

    def key(self):
        return ("swept", *np.round(self.axis, 6), *np.round(self.n, 6), *np.round(np.r_[self.lo, self.hi], 4), *np.round(self.h.c.ravel(), 5))

    def uv(self, P):
        return np.c_[np.interp(P @ self.t, self._q[:, 0], self._u), P @ self.axis]

    def dist(self, P):
        u = self.uv(P)[:, 0]
        q, d = self.h(u), self.h.derivative()(u)
        x, y = P @ self.t - q[:, 0], P @ self.n - q[:, 1]
        return np.hypot(x, y) if len(P) == 0 else np.where((u > self.lo[0]) & (u < self.hi[0]),
                                                            np.abs(x * d[:, 1] - y * d[:, 0]) / np.linalg.norm(d, axis=1), np.hypot(x, y))

    def inside(self, P, tol=1e-3):
        q = self.uv(P)
        return ((q >= self.lo - tol) & (q <= self.hi + tol)).all(1)

    def normal(self, P):
        d = self.h.derivative()(self.uv(P)[:, 0])
        v = d[:, :1] * self.n - d[:, 1:] * self.t
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def geom(self):
        from OCP.Geom import Geom_BSplineSurface
        from OCP.gp import gp_Pnt
        from OCP.OCP.collections import Array1_double, Array1_int, Array2_gp_Pnt

        k, c = self.h.t, self.h.c
        v0, v1 = self.lo[1] - 0.01, self.hi[1] + 0.01
        poles = Array2_gp_Pnt(1, len(c), 1, 2)
        for i in range(len(c)):
            for j, v in enumerate((v0, v1)):
                poles.SetValue(i + 1, j + 1, gp_Pnt(*(float(x) for x in c[i, 0] * self.t + c[i, 1] * self.n + v * self.axis)))

        def arrays(x, y):
            a, b = Array1_double(1, len(x)), Array1_int(1, len(x))
            for i, (q, r) in enumerate(zip(x, y)):
                a.SetValue(i + 1, float(q))
                b.SetValue(i + 1, int(r))
            return a, b
        ku, mu = arrays(*np.unique(k, return_counts=True))
        kv, mv = arrays((v0, v1), (2, 2))
        return Geom_BSplineSurface(poles, ku, kv, mu, mv, 3, 1)


def sweeps(mesh, lab, least=1.0):
    """(the mesh with the points of its straight fillets and low ribs on one smooth profile each, [Swept]): of the triangles no
    drawn surface holds (`lab` 0), each stretch over `least` mm2 that runs along x, y or z: three quarters of a desk hub's. A
    point shared with anything else stays; a triangle it leaves off the profile stays a facet."""
    import scipy.sparse as sp
    import trimesh
    from scipy.interpolate import make_interp_spline
    from scipy.sparse.csgraph import connected_components

    V, F = np.asarray(mesh.vertices, float).copy(), np.asarray(mesh.faces, np.int64)
    N, A, adj = np.asarray(mesh.face_normals), np.asarray(mesh.area_faces), np.asarray(mesh.face_adjacency)
    soft = np.asarray(mesh.face_adjacency_angles) < np.radians(35.0)
    left, out = lab == 0, []
    uses = np.bincount(F.ravel(), minlength=len(V))
    for a in range(3):
        on = left & (np.abs(N[:, a]) < 0.01)
        k = on[adj].all(1) & soft
        _, c = connected_components(sp.coo_matrix((np.ones(k.sum()), (adj[k, 0], adj[k, 1])), shape=(len(F), len(F))), directed=False)
        ar = np.bincount(c, A * on)
        order = np.argsort(c, kind="stable")
        start = np.searchsorted(c[order], np.arange(len(ar) + 1))
        for b in np.flatnonzero(ar > least):
            f = order[start[b]:start[b + 1]]
            n = (N[f] * A[f][:, None]).sum(0)
            n[a] = 0.0
            if len(f) < 8 or np.linalg.norm(n) < 1e-9:
                continue
            n /= np.linalg.norm(n)
            if (N[f] @ n).min() < 0.17:                          # (past 80 degrees it is no height over its own width)
                continue
            ax = np.eye(3)[a]
            t = np.cross(ax, n)
            v, inv = np.unique(F[f], return_counts=True)
            own = inv == uses[v]
            x, y, z = V[v] @ t, V[v] @ n, V[v] @ ax
            lo, hi = x.min(), x.max()
            if not 0.2 < hi - lo < 3.0:
                continue
            # the room's grid cuts a straight run at the same few places over and over: one point for each, the spline through them
            o = np.argsort(x, kind="stable")
            g = np.r_[0, np.cumsum(np.diff(x[o]) > 0.04)]
            w = np.where(own[o], 1.0, 100.0)
            at, high = (np.bincount(g, w * q[o]) / np.bincount(g, w) for q in (x, y))
            if len(at) < 4:
                continue
            at[0], at[-1] = lo, hi
            u = np.r_[0.0, np.cumsum(np.hypot(np.diff(at), np.diff(high)))]
            one = Swept(ax, t, n, make_interp_spline(u, np.c_[at, high], k=3), (0.0, z.min()), (u[-1], z.max()))
            if one.dist(V[v]).max() > TOL or (np.diff(one._q[:, 0]) <= 0).any():
                continue
            q = one.h(one.uv(V[v[own]])[:, 0])
            V[v[own]] = q[:, :1] * t + q[:, 1:] * n + z[own, None] * ax
            out.append(one)
            left[f] = False
    return trimesh.Trimesh(V, F, process=False), out


def solid(mesh, surfs, notes=None):
    """(OpenCascade solid, the mesh it was built on, mm moved): the closed `mesh` with one face on each stretch of `surfs`, its
    other triangles planar faces. Raises RuntimeError where that is not a valid solid of the mesh's volume."""
    from . import step
    from .shapes import Cylinder, manifold_from_trimesh, trimesh_from_manifold
    from .sharp import mesh_distance

    notes = [] if notes is None else notes
    at, lab, moved = put(mesh, surfs)
    at, swept = sweeps(at, lab)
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
    area = float(np.asarray(mesh.area_faces)[[i > 0 and surfs[i - 1].kind == "cylinder" for i in lab]].sum())
    shape = step._mesh_solid(built, round_ + swept, float(built.volume), notes, slack=TOL * (area + float(built.area)))
    return step._unify(shape), built, moved


def kinds(shape, surfs):
    """[(what, mm2)] of each face, in OpenCascade's order: a plane or a cylinder by construction, a free surface, and a facet: a
    triangle, or a few in one plane, of what is curved."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere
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
            k = "cylinder" if s.GetType() == GeomAbs_Cylinder else "sphere" if s.GetType() == GeomAbs_Sphere else "free"
        out.append((k, float(g.Mass())))
        ex.Next()
    return out


def write(study, mesh, report: dict, path: str, name=None) -> dict:
    """The half `mesh` (as delivered) of `study` as a STEP file at `path`, or why not. `report`: its loadpath.structure report.
    {"ok", "path", "faces": {plane, cylinder, free, facet}, "area", "volume", "meshVolume", "farthest": mm between the two
    surfaces, "seconds", "why": where not ok}. A file is written only when it is right."""
    from .sharp import mesh_distance
    from .step import _count as count
    from .step import shape_to_trimesh, shape_valid, write_step

    t0 = time.time()
    out = {"ok": False, "path": None, "meshVolume": round(float(mesh.volume), 3)}
    mesh = mesh.copy()
    mesh.merge_vertices()
    surfs = [s for s, _ in surfaces(study, report)]
    try:
        shape, _, moved = solid(mesh, surfs, notes := [])
        if not shape_valid(shape) or count(shape, "solid") != 1:
            raise RuntimeError("not one valid solid")
    except RuntimeError as exc:
        return {**out, "why": str(exc), "seconds": round(time.time() - t0, 1)}
    made = kinds(shape, surfs)
    out["faces"] = {k: sum(q == k for q, _ in made) for k in dict.fromkeys(k for k, _ in made)}
    out["area"] = {k: round(sum(a for q, a in made if q == k), 1) for k in out["faces"]}
    back = shape_to_trimesh(shape, deflection=0.004)
    P = mesh.vertices[::max(1, len(mesh.vertices) // 40000)]
    far = max(float(np.abs(mesh_distance(back, P, cap=1.0)).max()), float(np.abs(mesh_distance(mesh, back.sample(40000, seed=0), cap=1.0)).max()))
    out.update(volume=round(float(back.volume), 3), farthest=round(far, 4), moved=round(moved, 4))
    if notes:
        out["notes"] = notes
    # a true round holds more than its facets did, a hole less: by TOL over its area at most
    if far > 2 * TOL or abs(back.volume - mesh.volume) > 1e-3 * mesh.volume + TOL * out["area"].get("cylinder", 0.0):
        out["why"] = f"{far:.3f} mm from the STL and {back.volume - mesh.volume:.2f} mm3 off it"
    else:
        wrote = write_step(shape, path, name=name, verify=True)
        if wrote.get("readBackValid"):
            out.update(ok=True, path=path, bytes=os.path.getsize(path))
        else:
            os.remove(path)
            out["why"] = "the file does not read back as a valid solid"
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
