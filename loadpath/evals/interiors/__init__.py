"""Real products for judging interiors: `python -m loadpath.evals.interiors NAME OUT_DIR`.

Each product is an openly licensed design whose maker published both the housing and the exact shape of what goes
inside. Its module takes only the OUTER surface of the housing (`outer`), the openings the maker cut and the
components' own CAD, and writes an ordinary `loadpath enclosure` brief. The maker's own interior is written beside it
(`original/`), so the two can be cut open at the same planes. Issue #168; the reviews are in docs/INTERIOR-REVIEWS.md.

Files are fetched by url and sha256 (`evals/truth/manifest.json`), never committed. A module's docstring says where each
number comes from, and marks what is assumed.
"""
from __future__ import annotations

import importlib
import json
import os

import numpy as np

from ...shapes import sound

PRODUCTS = ("tinywatch", "multisensor", "omi", "ubo", "neardap", "pi3case")
HOLE_OFF = 1.0          # mm^2 of a hole more than 0.15 mm (a printer's own scatter) from the maker's edge; right ones read under 0.4


def source(source_id: str) -> str:
    """Local path of a pinned source."""
    from ..truth import fetch
    return fetch.fetch(next(s for s in fetch.load_manifest()["sources"] if s["id"] == source_id))[0]


def solids(path: str, tol: float = 0.04) -> list:
    """Every solid of a STEP file as a trimesh, in the file's frame."""
    import tempfile

    import trimesh
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.STEPControl import STEPControl_Reader
    from OCP.StlAPI import StlAPI_Writer
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    rd = STEPControl_Reader()
    if int(rd.ReadFile(path)) != 1:
        raise ValueError(f"{path}: not a readable STEP file")
    rd.TransferRoots()
    ex, out = TopExp_Explorer(rd.OneShape(), TopAbs_SOLID), []
    with tempfile.TemporaryDirectory() as d:
        while ex.More():
            s, f = ex.Current(), os.path.join(d, "s.stl")
            BRepMesh_IncrementalMesh(s, tol, False, 0.25)
            if StlAPI_Writer().Write(s, f):
                m = trimesh.load(f, force="mesh")
                if len(m.faces):
                    out.append(m)
            ex.Next()
    return out


def named(path: str, tol: float = 0.04) -> list:
    """[(name path, mesh)] of every part of a STEP assembly, each at its place in the assembly."""
    import trimesh
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.collections import Sequence_TDF_Label
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDF import TDF_Label
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    def label(x):
        a = TDataStd_Name()
        return a.Get().ToExtString() if x.FindAttribute(TDataStd_Name.GetID_s(), a) else "?"

    doc, rd = TDocStd_Document(TCollection_ExtendedString("d")), STEPCAFControl_Reader()
    rd.SetNameMode(True)
    if int(rd.ReadFile(path)) != 1:
        raise ValueError(f"{path}: not a readable STEP file")
    rd.Transfer(doc)
    tool, shapes = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()), []

    def walk(x, at, above):
        above = above + "/" + label(x)
        if not tool.IsAssembly_s(x):
            shapes.append((above, tool.GetShape_s(x).Moved(at)))
            return
        kids = Sequence_TDF_Label()
        tool.GetComponents_s(x, kids)
        for i in range(1, kids.Length() + 1):
            ref = TDF_Label()
            tool.GetReferredShape_s(kids.Value(i), ref)
            walk(ref, at.Multiplied(tool.GetLocation_s(kids.Value(i))), above)

    free = Sequence_TDF_Label()
    tool.GetFreeShapes(free)
    for i in range(1, free.Length() + 1):
        walk(free.Value(i), TopLoc_Location(), "")
    out = []
    for name, sh in shapes:
        BRepMesh_IncrementalMesh(sh, tol, False, 0.3, True)
        V, F, ex = [], [], TopExp_Explorer(sh, TopAbs_FACE)
        while ex.More():
            f, loc = TopoDS.Face(ex.Current()), TopLoc_Location()
            t = BRep_Tool.Triangulation_s(f, loc)
            if t is not None:
                n, tr = len(V), loc.Transformation()
                V += [(q.X(), q.Y(), q.Z()) for q in (t.Node(k).Transformed(tr) for k in range(1, t.NbNodes() + 1))]
                step = -1 if f.Orientation() == TopAbs_REVERSED else 1
                F += [[n + k - 1 for k in t.Triangle(j).Get()][::step] for j in range(1, t.NbTriangles() + 1)]
            ex.Next()
        if F:
            out.append((name, trimesh.Trimesh(V, F)))
    return out


def union(meshes: list):
    """One closed body of many solids. A solid whose tessellation is not closed (a vendor's connector model with a
    missing face) goes in as its convex hull, which can only take more room than the part."""
    import manifold3d as m3
    import trimesh
    ms = []
    for m in meshes:
        for q in (m, m.convex_hull):
            if q.volume < 0:
                q = q.copy()
                q.invert()
            k = m3.Manifold(m3.Mesh(np.asarray(q.vertices, np.float32), np.asarray(q.faces, np.uint32)))
            if k.status() == m3.Error.NoError and k.volume() > 0:
                ms.append(k)
                break
    r = m3.Manifold.batch_boolean(ms, m3.OpType.Add).to_mesh()
    return trimesh.Trimesh(r.vert_properties[:, :3], r.tri_verts)


def board_body(parts: list, toward: list, gap: float = 0.2, detail: float = 0.0):
    """An assembled board as one body: a chip drawn a solder joint above the board is stretched `gap` mm
    `toward` it. Edges under `detail` mm are collapsed.
    (`loadpath enclosure` wraps a component of several bodies, for minutes, and grows it.)"""
    big = max(parts, key=lambda m: abs(m.volume))
    legs = []
    for m in parts:
        if m is not big:
            c = m.copy()
            c.apply_translation(gap * np.asarray(toward, float) * (1 if (m.centroid - big.centroid) @ toward < 0 else -1))
            legs.append(c)
    import manifold3d as m3
    import trimesh
    ps = sorted(_manifold(union(parts + legs)).decompose(), key=lambda k: -k.volume())
    keep = [ps[0]] + [k for k in ps[1:] if k.volume() > 0.02 * ps[0].volume()]        # a loose pin or label is dropped
    r = m3.Manifold.batch_boolean(keep, m3.OpType.Add).simplify(detail).to_mesh()
    shells = trimesh.Trimesh(r.vert_properties[:, :3], r.tri_verts, process=False).split(only_watertight=False)
    return union([q for q in shells if q.volume > 0])           # closed voids inside a chip are filled


def outer(shells: list, plugs: list, pitch: float = 0.3):
    """The housing's outside alone, solid: its printed parts and a plug in each opening united and sealed
    (`envelope.seal_mesh`), so none of the maker's interior reaches the brief. An opening wider than the seal's probe and
    left unplugged would let it run round the inside, so a hollow result is refused. The faces are the
    parts' own; what the seal gives fills them from 0.5 mm inside. Clipped to the parts' convex hull: the seal moved this set's flat backs out by up to
    0.26 mm (2026-12-31), and no sealed skin can lie outside the hull."""
    import trimesh

    from ... import envelope
    u = union(shells + plugs)
    hull = union(shells).convex_hull
    s, _ = envelope.seal_mesh(u.vertices, u.faces, pitch=pitch)
    import fast_simplification as fs      # the marched skin has a triangle per cell; 0.02 mm is under any printer
    v, f = fs.simplify(np.asarray(s.vertices, np.float32), np.asarray(s.faces, np.int32), target_reduction=0.8, agg=3)
    r = trimesh.boolean.intersection([union([trimesh.Trimesh(v, f)]), hull], engine="manifold")
    if r.volume < 0.6 * hull.volume:
        raise ValueError(f"the outside came out hollow ({r.volume:.0f} of the hull's {hull.volume:.0f} mm^3): plug every opening")
    return sound((_manifold(u) + _manifold(_within(r, 0.5))) ^ _manifold(hull))


def _within(m, depth: float, pitch: float = 0.3):
    """The solid `depth` mm inside `m`, on a grid: what fills a housing while its own faces stay the outside. The skin marched over them
    cut teeth 0.3 mm deep into every sharp edge, and a watch's strap groove had them where the maker's runs clean."""
    import trimesh
    from skimage.measure import marching_cubes

    from ...shapes import MeshShape
    lo, hi = m.bounds
    ax = [np.arange(lo[i] - 2 * pitch, hi[i] + 3 * pitch, pitch) for i in range(3)]
    far = np.full([len(a) for a in ax], 1.0)
    sh = MeshShape(m)
    for i, x in enumerate(ax[0]):                                        # (a layer at a time: a desktop computer has 25 million points)
        q = np.stack(np.meshgrid([x], ax[1], ax[2], indexing="ij"), -1).reshape(-1, 3)
        far[i] = np.asarray(sh.sdf(q)).reshape(far.shape[1:])
    v, f, _, _ = marching_cubes(far, -depth, spacing=(pitch,) * 3)
    r = trimesh.Trimesh(v + [a[0] for a in ax], f)
    if r.volume < 0:
        r.invert()
    return r


def box(lo, hi):
    import trimesh
    return trimesh.creation.box(bounds=[lo, hi])


def mouth(maker, axis, at, lo, hi, a, b):
    """The maker's own hole: what their case leaves open at `at` along the axis, inside a window (lo to hi in the other two),
    from a to b. Drawn as boxes, the vents came out with square ends and stopped short of the side walls they run down."""
    import trimesh
    from shapely.geometry import box as window
    from shapely.ops import unary_union
    k = "xyz".index(axis)
    i, j = [q for q in range(3) if q != k]
    T = np.eye(4)[[i, j, k, 3]]                                          # to (i, j, k): a plane with the axis up
    T[2, 3] = -at
    cut = lambda m: unary_union(m.section(plane_normal=np.eye(3)[k], plane_origin=at * np.eye(3)[k]).to_2D(to_2D=T)[0].polygons_full)
    left = window(*lo, *hi).intersection(cut(maker.convex_hull)).difference(cut(maker)).buffer(-0.15, join_style="mitre").buffer(0.15, join_style="mitre").simplify(0.005)   # a gap where two parts meet is no hole
    hole = max(getattr(left, "geoms", [left]), key=lambda q: q.area)
    m = trimesh.creation.extrude_polygon(hole, b - a)
    m.apply_translation([0, 0, a - at])
    m.apply_transform(np.linalg.inv(T))
    if m.volume < 0:
        m.invert()
    return m


def _manifold(m):
    import manifold3d as m3
    return m3.Manifold(m3.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)))


def minus(a, *cuts):
    import manifold3d as m3
    return sound(_manifold(a) - m3.Manifold.batch_boolean([_manifold(c) for c in cuts], m3.OpType.Add))


def outside_kept(out: str, built: list = (), depth: float = 0.5, off: float = 0.15, around: float = 2.0) -> dict:
    """{opening: {"shut": mm^2, "opened": mm^2}}: how far the brief's holes differ from the maker's, for a product written
    to `out`. Read `depth` under the outside within `around` of each opening: plastic the brief leaves where the maker's
    parts are open, and a hole where the maker has plastic (read 0.1 mm under it too), both only more than `off` from the maker's edge.

    A finished part is judged against its brief, so a hole drawn wrong in the brief passes every reading there: the Pi 3
    case went into the README with square vents that stopped short of the maker's round ones (2026-12-31), and a room sensor's
    light, which shines through 0.5 mm the maker leaves, got a hole right through (2027-01-02).
    `built`: the delivered parts' files, read in the brief's place: what loadpath itself did to a hole drawn right."""
    import glob

    import trimesh

    from ...shapes import MeshShape
    load = lambda f: trimesh.load(os.path.join(out, f), force="mesh")
    with open(glob.glob(os.path.join(out, "*.brief.json"))[0]) as fh:
        brief = json.load(fh)
    with open(os.path.join(out, "original", "product.json")) as fh:
        parts = json.load(fh)["parts"]
    skin, holes = load(brief["exterior"]), {o["id"]: load(o["shape"]) for o in brief["openings"]}
    asked = MeshShape(sound(_manifold(union([trimesh.load(f, force="mesh") for f in built]))) if built else minus(skin, *holes.values()))
    # a product whose outside is already sunk where a hole starts: read from the closed outside, holes filled to its hull
    hull = _manifold(skin.convex_hull)
    whole = sound(_manifold(union([skin, *holes.values()])) ^ hull)
    maker = MeshShape(sound(_manifold(union([load(os.path.join("original", q["shape"])) for q in parts]))))
    r = {}
    for k, h in holes.items():
        ax = np.vstack([np.eye(3), -np.eye(3)])                  # the skin round this hole alone, a point per 0.04 mm^2
        patch = trimesh.intersections.slice_mesh_plane(whole, ax, np.vstack([[h.bounds[0] - around] * 3, [h.bounds[1] + around] * 3]))
        n = int(patch.area / 0.04)
        P, f = trimesh.sample.sample_surface(patch, n, seed=1)
        each, near = patch.area / n, MeshShape(h)

        def under(mm):
            Q = P - mm * patch.face_normals[f]
            Q = Q[near.exact_sdf(Q) < around]
            return asked.exact_sdf(Q), maker.exact_sdf(Q)
        (a, m), (film, kept) = under(depth), under(0.1)          # (a film over a hole is thinner than `off` is from it)
        r[k] = {"shut": round(float(((a < 0) & (m > off)).sum() * each), 2),
                "opened": round(float(max(((a > 0) & (m < -off)).sum(), ((film > 0) & (kept < -0.05)).sum()) * each), 2)}
    return r


def write(name: str, out: str, as_built: bool = False, build=None) -> str:
    """Write product `name` into `out`; returns the brief's path. `as_built`: the components fixed where the maker put
    them, so only the interior round them is loadpath's."""
    out = os.path.abspath(out)
    os.makedirs(os.path.join(out, "original"), exist_ok=True)
    brief, meshes, original, product = (build or importlib.import_module(f"{__name__}.{name}").build)()
    for k, m in meshes.items():
        sound(_manifold(m)).export(os.path.join(out, k + ".stl"))
    for k, m in original.items():
        m.export(os.path.join(out, "original", k + ".stl"))
    with open(os.path.join(out, "original", "product.json"), "w") as fh:        # `loadpath interior` reads it
        json.dump(product, fh, indent=1)
    if as_built:
        at = {c["id"]: c["shape"] for c in product["components"]}
        ways = {o["id"]: o["inward"] for o in brief["openings"]}
        lined = {c["id"]: c["alignTo"]["opening"] for c in brief["components"] if c.get("alignTo")}
        for c in brief["components"]:
            for k in ("rotate", "alignTo", "against", "near", "size", "recess"):
                c.pop(k, None)
            c.update(place="given", shape=os.path.normpath(os.path.join("original", at[c["id"]])) if c["id"] in at else c["shape"])
        plug = brief["loads"].get("connector")
        if plug:                                             # out of the opening its socket is lined up with
            way = ways[lined[plug["component"]]]
            plug["out"] = {"+": "-", "-": "+"}[way[0]] + way[1]
    path = os.path.join(out, name + ".brief.json")
    with open(path, "w") as fh:
        json.dump(brief, fh, indent=1)
    return path
