"""
Tests for cadimport.py: a part brought in from CAD as a draft study. Run:
`python3 tests/test_cadimport.py` (about half a minute; the STEP tests skip
without OpenCascade, loadpath[step]).

The test part is a link: a 60 x 30 x 8 mm plate held by four M3 bolts
(counterbored at one end) with a 10 mm bearing bore at the other end.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import trimesh  # noqa: E402

from loadpath.cadimport import detect_features, heal_mesh, import_part, load_part, suggest_setup  # noqa: E402
from loadpath.shapes import Box, Cylinder, trimesh_from_manifold  # noqa: E402
from loadpath.step import available  # noqa: E402
from loadpath.tasks import check_study  # noqa: E402

BOLTS = [(6.0, 7.0), (6.0, 23.0), (18.0, 7.0), (18.0, 23.0)]   # x, y of the M3 holes
BORE = (48.0, 15.0, 5.0)                                         # x, y, r of the bearing bore


def _link_mesh():
    body = Box([0, 0, 0], [60, 30, 8]).to_manifold()
    for x, y in BOLTS:
        body = body - Cylinder([x, y, -1], [x, y, 9], 1.7).to_manifold()
        body = body - Cylinder([x, y, 5], [x, y, 9], 3.0).to_manifold()    # counterbore 3 mm deep
    body = body - Cylinder([BORE[0], BORE[1], -1], [BORE[0], BORE[1], 9], BORE[2]).to_manifold()
    # trimesh_from_manifold tessellates cylinders coarsely; refine for the fit
    return trimesh_from_manifold(body)


def _link_step(path):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    s = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), gp_Pnt(60, 30, 8)).Shape()

    def cut(s, x, y, z0, h, r):
        c = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z0), gp_Dir(0, 0, 1)), r, h).Shape()
        return BRepAlgoAPI_Cut(s, c).Shape()

    for x, y in BOLTS:
        s = cut(s, x, y, -1, 10, 1.7)
        s = cut(s, x, y, 5, 4, 3.0)
    s = cut(s, BORE[0], BORE[1], -1, 10, BORE[2])
    w = STEPControl_Writer()
    w.Transfer(s, STEPControl_AsIs)
    assert w.Write(str(path)) == IFSelect_RetDone


def _check_link(feats, exact):
    bolts = [b for b in feats["bores"] if b["kind"] == "bolt"]
    bores = [b for b in feats["bores"] if b["kind"] == "bore"]
    assert len(bolts) == 4, [b["r"] for b in feats["bores"]]
    assert len(bores) == 1, bores
    tol = 1e-6 if exact else 0.05
    for b in bolts:
        assert abs(b["r"] - 1.7) < tol and b["through"], b
        rs = sorted(s["r"] for s in b["segments"])
        assert len(rs) == 2 and abs(rs[1] - 3.0) < tol, rs    # the counterbore is a step of the same bore
        assert abs(abs(b["axis"][2]) - 1) < 1e-6
    assert abs(bores[0]["r"] - BORE[2]) < tol and bores[0]["through"]
    assert abs(bores[0]["center"][0] - BORE[0]) < 0.05
    # the bolts open onto both big faces; the mount is a bolted face holding all four
    mounts = [i for i in feats["interfaces"] if i["kind"] == "bolted-face"]
    assert mounts and len(mounts[0]["bores"]) == 4, feats["interfaces"]
    s = suggest_setup(feats, 50.0)
    assert s["support"] == mounts[0]["id"]
    assert s["load"] == bores[0]["id"]
    f = np.asarray(s["force"])
    assert abs(np.linalg.norm(f) - 50.0) < 1e-2
    assert f[2] < -49.0              # square to the lever (along x), so straight down


def test_heal_closes_a_cracked_mesh():
    m = _link_mesh()
    assert m.is_watertight
    cracked = m.copy()
    cracked.update_faces(np.arange(len(m.faces)) != 7)        # drop a triangle: an open shell
    cracked.remove_unreferenced_vertices()
    assert not cracked.is_watertight
    healed, rep = heal_mesh(cracked)
    assert healed.is_watertight and rep["loops"] == 1
    assert abs(healed.volume - m.volume) / m.volume < 0.01


def test_mesh_features_and_draft_study():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "link.stl")
        _link_mesh().export(path)
        part = load_part(path)
        feats = detect_features(part)
        assert feats["source"] == "mesh"
        _check_link(feats, exact=False)
        out = import_part(path, os.path.join(d, "study"), force=50.0)
        study = out["study"]
        sdir = os.path.join(d, "study")
        r = check_study(study, sdir)
        assert r["ok"], r
        assert study["supports"][0]["region"].endswith("-hole")
        assert study["loadCases"][0]["loads"][0]["distribution"] == "bearing"
        # every preserved region is a closed mesh inside the part
        for p in study["preserve"]:
            m = trimesh.load(os.path.join(sdir, p["shape"]["path"]), force="mesh")
            assert m.is_watertight and m.volume < part.mesh.volume
        assert os.path.exists(os.path.join(sdir, "link.features.json"))


def test_bolt_counterbored_from_both_ends_has_distinct_head_and_far_ends():
    """A wheel's M3 holes counterbored at both ends (the thin part between
    the two steps) gave head == far and a NaN ring axis (servo holder,
    2026-11-30)."""
    from loadpath.cadimport import _bolt_ends

    b = {"p0": [-31.0, 0, 0], "p1": [31.0, 0, 0], "r": 1.5, "segments": [
        {"r": 3.1, "p0": [-31.0, 0, 0], "p1": [31.0, 0, 0]},
        {"r": 1.5, "p0": [-24.0, 0, 0], "p1": [24.9, 0, 0]}]}
    head, far, r = _bolt_ends(b, np.array([1.0, 0, 0]), np.array([40.0, 0, 0]))
    assert np.linalg.norm(head - far) > 40 and r == 3.1
    assert np.isfinite(head).all() and np.isfinite(far).all()


def test_hole_keep_out_shares_no_wall_with_its_ring():
    """A bolt's hole (counterbore included) and the washer ring kept round it
    must not share a surface: coincident faces come out of a run as
    non-manifold edges (a bottom arm's eight bolts, 2026-11-30)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "link.stl")
        _link_mesh().export(path)
        out = import_part(path, os.path.join(d, "s"), force=50.0)
        study = out["study"]
        holes = [k for k in study["keepOut"] if k["id"].endswith("-hole")]
        keeps = {p["id"]: p for p in study["preserve"]}
        assert holes
        for h in holes:
            assert h["shape"]["type"] == "subtract", h["id"]
            ring = h["shape"]["shapes"][1]
            assert ring["path"] == keeps[h["id"].replace("-hole", "-keep")]["shape"]["path"]
        r = check_study(study, os.path.join(d, "s"))
        assert r["ok"], r


def test_grown_space_clears_mating_faces():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "link.stl")
        _link_mesh().export(path)
        out = import_part(path, os.path.join(d, "s"), space="box", grow=5.0)
        study = out["study"]
        clears = [k for k in study["keepOut"] if k["id"].endswith("-clear")]
        assert clears and all(k["bore"] is False for k in clears)
        r = check_study(study, os.path.join(d, "s"))
        assert r["ok"], r


def test_step_features_are_exact():
    if not available():
        print("  (skipped: no OpenCascade)")
        return
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "link.step")
        _link_step(path)
        part = load_part(path)
        assert part.mesh.is_watertight
        feats = detect_features(part)
        assert feats["source"] == "brep"
        _check_link(feats, exact=True)


def test_step_as_mesh_shape_and_cli():
    if not available():
        print("  (skipped: no OpenCascade)")
        return
    with tempfile.TemporaryDirectory() as d:
        _link_step(os.path.join(d, "link.step"))
        study = {"name": "s", "designSpace": [{"type": "mesh", "path": "link.step"}],
                 "keepOut": [{"id": "bore", "shape": {"type": "cylinder", "p0": [48, 15, -1], "p1": [48, 15, 9],
                                                      "r": 5}}],
                 "supports": [{"shape": {"type": "box", "min": [-1, -1, -1], "max": [1, 31, 9]}}],
                 "loadCases": [{"name": "a", "loads": [{"region": "bore", "force": [0, 0, -10]}]}],
                 "material": "petg", "goal": {"volumeFraction": 0.4}}
        r = check_study(study, d)
        assert r["ok"], r
        out = subprocess.run([sys.executable, "-m", "loadpath", "import", os.path.join(d, "link.step"),
                              "--out", os.path.join(d, "o")], capture_output=True, text=True, cwd=ROOT)
        assert out.returncode == 0, out.stderr
        rep = json.loads(out.stdout)
        assert rep["ok"] and rep["bolts"] == 4 and rep["bores"] == 1
        drafted = json.load(open(rep["study"]))
        assert check_study(drafted, os.path.join(d, "o"))["ok"]


def _l_bracket_mesh():
    """A solid L: a 40 x 30 x 5 foot with two M4 clearance holes down into
    the bench, a 40 x 5 x 40 upright with an 8 mm shaft hole near its top."""
    foot = Box([0, 0, 0], [40, 30, 5]).to_manifold()
    up = Box([0, 25, 0], [40, 30, 40]).to_manifold()
    body = foot + up
    for x in (10.0, 30.0):
        body = body - Cylinder([x, 10, -1], [x, 10, 6], 2.25).to_manifold()
    body = body - Cylinder([20, 24, 32], [20, 31, 32], 4.0).to_manifold()
    return trimesh_from_manifold(body)


def test_l_bracket_given_setup_seats_not_slabs():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "bracket.stl")
        m = _l_bracket_mesh()
        m.export(path)
        r = import_part(path)
        s = r["summary"]
        assert s["bolts"] == 2 and s["bores"] == 1, s
        assert s["mountingFaces"] <= 6, s                  # not every chamfer and step
        mount = next(i["id"] for i in s["interfaces"] if i["kind"] == "bolted-face")
        shaft = next(i["id"] for i in s["interfaces"] if i["kind"] == "bore")
        out = subprocess.run([sys.executable, "-m", "loadpath", "import", path, "--out", os.path.join(d, "o"),
                              "--material", "pa12", "--process", "sls", "--support", mount,
                              "--load", f"{shaft}=0,0,-250", "--load", f"{shaft}=80,0,0", "--space", "box"],
                             capture_output=True, text=True, cwd=ROOT)
        assert out.returncode == 0, out.stderr
        rep = json.loads(out.stdout)
        assert rep["todo"] == [], rep["todo"]
        assert "suggested" not in rep and len(rep["setup"]["loads"]) == 2
        st = json.load(open(rep["study"]))
        assert st["material"] == "pa12" and st["process"] == "sls"
        # one load case per --load, none dropped
        assert [c["loads"][0]["force"] for c in st["loadCases"]] == [[0, 0, -250], [80, 0, 0]]
        # grown past the part, bolts get a head and driver path and the shaft bore runs through
        assert sum(k["id"].endswith("-driver") for k in st["keepOut"]) == 2
        # (the hole's own keep-out, and its path on out of the space)
        ko = next(k for k in st["keepOut"] if k["id"] == f"{shaft}-path")["shape"]
        ys = [c[k][1] for c in (ko.get("shapes") or [ko]) for k in ("p0", "p1")]
        assert max(ys) - min(ys) > 40
        assert check_study(st, os.path.join(d, "o"))["ok"]
        # the bolts keep washer seats, not a plate: well under the foot's volume
        keep = [trimesh.load(os.path.join(d, "o", p["shape"]["path"]), force="mesh") for p in st["preserve"]
                if p["id"].startswith(mount)]
        assert keep and sum(k.volume for k in keep) < 0.25 * 40 * 30 * 5
        # --ring: exact tubes round the bores, wall readable in the study
        r = import_part(path, os.path.join(d, "r"), ring=3.0, support=mount, loads=[(shaft, [0, 0, -250])])
        tubes = [p["shape"] for p in r["study"]["preserve"] if p["shape"]["type"] == "cylinder"]
        assert tubes and all(abs(t["r"] - t["rInner"] - 3.0) < 1e-9 for t in tubes)
        assert check_study(r["study"], os.path.join(d, "r"))["ok"]


def test_step_countersink_is_an_exact_cone_in_the_hole_keep_out():
    """A countersunk M3 hole in a STEP part: the conical face is found, the
    bolt's head is at the cone's wide end, and the study's hole keep-out has
    the cone (not steps)."""
    if not available():
        return
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    s = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), gp_Pnt(30, 20, 8)).Shape()
    for x, y in ((8, 10), (22, 10)):
        s = BRepAlgoAPI_Cut(s, BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, -1), gp_Dir(0, 0, 1)), 1.7, 10).Shape()).Shape()
        # 90 degree countersink, 3.2 mm radius at the top face (z = 8), narrowing to the bore radius
        s = BRepAlgoAPI_Cut(s, BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(x, y, 8 - 1.5), gp_Dir(0, 0, 1)),
                                                    1.7, 3.2, 1.5).Shape()).Shape()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "cs.step")
        w = STEPControl_Writer()
        w.Transfer(s, STEPControl_AsIs)
        w.Write(path)
        part = load_part(path)
        feats = detect_features(part)
        cs = [c for b in feats["bores"] for c in b.get("countersinks", [])]
        assert len(cs) == 2, feats["bores"]
        assert all(abs(c["r0"] - 1.7) < 0.02 and abs(c["r1"] - 3.2) < 0.02 for c in cs), cs
        assert all(abs(c["p1"][2] - 8.0) < 0.02 for c in cs), cs
        out = import_part(path, os.path.join(d, "o"), force=20.0)
        text = json.dumps(out["study"])
        assert '"type": "cone"' in text


def test_pockets_at_both_ends_of_a_hole_are_two_segments_not_one_full_length():
    """Equal-radius head pockets at the two ends of a through hole were merged
    into one cylinder along the whole hole, cutting the part's own rings loose
    (SO-ARM102 wrist link, 2026-11-30)."""
    body = Box([0, 0, 0], [30, 30, 20]).to_manifold()
    body = body - Cylinder([15, 15, -1], [15, 15, 21], 1.7).to_manifold()
    body = body - Cylinder([15, 15, -1], [15, 15, 4], 3.0).to_manifold()
    body = body - Cylinder([15, 15, 16], [15, 15, 21], 3.0).to_manifold()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "p.stl")
        trimesh_from_manifold(body).export(path)
        feats = detect_features(load_part(path))
    (b,) = feats["bores"]
    big = sorted((s for s in b["segments"] if s["r"] > 2.5), key=lambda s: s["p0"][2])
    assert len(big) == 2
    assert max(abs(s["p1"][2] - s["p0"][2]) for s in big) < 6.0



def test_washers_on_tangent_bolts_leave_a_closed_keep():
    """Two bolts a washer-diameter apart made rings exactly tangent and a non-manifold edge in the kept mesh
    (Voron Trident umbilical mount, 2026-12-22): the keep must stay a closed mesh."""
    from loadpath.cadimport import washer_r

    r = 2.3
    pitch = 2 * washer_r(r)
    body = Box([0, 0, 0], [40, 20, 6]).to_manifold()
    for x in (20 - pitch / 2, 20 + pitch / 2):
        body = body - Cylinder([x, 10, -1], [x, 10, 7], r).to_manifold()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "p.stl")
        trimesh_from_manifold(body).export(path)
        out = import_part(path, os.path.join(d, "s"))
        for p in out["study"]["preserve"]:
            m = trimesh.load(os.path.join(d, "s", p["shape"]["path"]), force="mesh")
            assert m.is_watertight, p["id"]


def _assembly_step(path, parts):
    """A STEP assembly of [(name, shape)], one product each."""
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopLoc import TopLoc_Location
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    doc = TDocStd_Document(TCollection_ExtendedString("t"))
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    root = tool.NewShape()
    TDataStd_Name.Set_s(root, TCollection_ExtendedString("machine"))
    for name, shape in parts:
        leaf = tool.AddShape(shape, False)
        TDataStd_Name.Set_s(leaf, TCollection_ExtendedString(name))
        tool.AddComponent(root, leaf, TopLoc_Location())
    tool.UpdateAssemblies()
    w = STEPCAFControl_Writer()
    w.SetNameMode(True)
    w.Transfer(doc)
    w.Write(path)


def _box(lo, hi):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    return BRepPrimAPI_MakeBox(gp_Pnt(*lo), gp_Pnt(*hi)).Shape()


def _rod(x, y, z, r, h, cut=None, turn=0.0):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    seam = gp_Dir(float(np.cos(turn)), float(np.sin(turn)), 0)
    c = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0, 0, 1), seam), r, h).Shape()
    return c if cut is None else BRepAlgoAPI_Cut(cut, c).Shape()


def _holed_plate():
    """A 160 x 40 x 10 plate with holes of radius 4 finished by other walls
    (at x = 20, 45, 70) and four cut-outs whose arcs are not holes."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse

    def rod(x, y=20):
        return _rod(x, y, -1, 4, 12)

    def fuse(a, b):
        return BRepAlgoAPI_Fuse(a, b).Shape()

    cuts = [fuse(rod(20), _box((20, 20, -1), (24, 24, 11))),                   # teardrop: walls tangent to the arc
            BRepAlgoAPI_Common(rod(45), _box((40, 10, -1), (47.5, 30, 11))).Shape(),   # D: a flat 2.5 from the axis
            fuse(rod(70), _box((68, 20, -1), (72, 25.5, 11))),                 # keyway
            rod(95, 37),                                                       # notch open on the edge
            fuse(fuse(rod(110, 15), rod(110, 25)), _box((106, 15, -1), (114, 25, 11))),   # slot
            fuse(rod(130), _box((130, 20, -1), (145, 35, 11)))]                # arc on a pocket's corner
    plate = _box((0, 0, 0), (160, 40, 10))
    for c in cuts:
        plate = BRepAlgoAPI_Cut(plate, c).Shape()
    return plate


def test_a_hole_is_read_from_its_closed_wall_not_its_arc():
    """Printed holes cut as teardrops (the SO-ARM101's) cover 270 degrees and
    were all missed; notches, slots and pocket corners must stay out."""
    if not available():
        return
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "plate.step")
        _assembly_step(path, [("plate", _holed_plate())])
        out = import_part(path, os.path.join(d, "s"))
        feats, study = out["features"], out["study"]
        assert sorted(round(b["center"][0]) for b in feats["bores"]) == [20, 45, 70], feats["bores"]
        flats = {round(b["center"][0]): b["segments"][0].get("flats") for b in feats["bores"]}
        assert not flats[20] and not flats[70]
        (flat,) = flats[45]
        assert abs(flat["offset"] - 2.5) < 1e-3 and np.allclose(flat["n"], [1, 0, 0], atol=1e-4)
        # the hole kept clear stops at the flat, and the study is sound
        from loadpath.shapes import shape_from_spec
        clear = [shape_from_spec(k["shape"], os.path.join(d, "s")) for k in study["keepOut"]]
        inside, behind = (min(float(k.sdf(np.array([[45 + x, 20, 5.0]]))[0]) for k in clear) for x in (2.3, 2.7))
        assert inside < 0 < behind, (inside, behind)
        assert check_study(study, os.path.join(d, "s"))["ok"]


def test_every_face_kind_filled_here_closes_to_the_exact_volume():
    """OpenCascade's mesher gives up on some valid faces (chamfer cones and slits on Flipper One and the
    Stealthburner). Every face is refused here in turn, then all at once, so each kind goes through `_fill`."""
    if not available():
        print("  (skipped: no OpenCascade)")
        return
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from loadpath import breptess

    def edges(s):
        ex, out = TopExp_Explorer(s, TopAbs_EDGE), []
        while ex.More():
            e = TopoDS.Edge(ex.Current())
            ex.Next()
            if not any(e.IsSame(q) for q in out):
                out.append(e)
        return out

    s = _rod(10, 10, -1, 4, 12, _box((0, 0, 0), (30, 20, 10)))
    f = BRepFilletAPI_MakeFillet(s)
    for e in edges(s)[:4]:
        f.Add(2.0, e)
    s = f.Shape()
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_Circle
    c = BRepFilletAPI_MakeChamfer(s)
    ring = [e for e in edges(s) if BRepAdaptor_Curve(e).GetType() == GeomAbs_Circle
            and abs(BRepAdaptor_Curve(e).Circle().Radius() - 4) < 1e-6]
    c.Add(0.4, ring[0])
    s = c.Shape()
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(s, g, 1e-6)
    real = breptess._bounded_by
    n = len(breptess.tessellate(s, 0.05)[2])
    try:
        for refuse in [*range(n), None]:
            seen = iter(range(n))
            breptess._bounded_by = lambda T, segs: refuse is not None and next(seen) != refuse
            m, owner, faces = breptess.tessellate(s, 0.05)
            assert m.is_watertight, refuse
            assert len(set(owner.tolist())) == n, refuse
            assert abs(m.volume - g.Mass()) < 0.05 * m.area / 4, (refuse, m.volume, g.Mass())
    finally:
        breptess._bounded_by = real


def test_an_assembly_is_read_by_part():
    if not available():
        print("  (skipped: no OpenCascade)")
        return
    from loadpath.stepparts import AssemblyError
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "a.step")
        _assembly_step(path, [("plate", _rod(10, 10, -1, 2, 7, _box((0, 0, 0), (40, 20, 5)))),
                              ("screw", _rod(10, 10, -1, 2, 7))])
        try:
            import_part(path)
            raise SystemError("an assembly was read as one part")
        except AssemblyError as e:
            assert {p["name"] for p in e.parts} == {"plate", "screw"} and "--part" in str(e)
        r = import_part(path, os.path.join(d, "o"), part="plate")
        assert [round(b["r"], 3) for b in r["features"]["bores"]] == [2.0]
        whole = load_part(path)                      # a mesh shape reads the whole file
        assert whole.bodies == 2 and whole.pieces == 1 and whole.mesh.is_watertight
        assert not detect_features(whole)["bores"]   # the screw fills the hole


def test_bodies_that_touch_on_curved_faces_join_without_folds():
    """A peg in its hole shares a cylinder with it: joined as meshes the two walls' facets leave slivers of no
    thickness (Open Duck Mini stand, 2026-12-22). A plug that fills its hole flush leaves nothing: the box again."""
    if not available():
        print("  (skipped: no OpenCascade)")
        return
    from loadpath.cadimport import _fuse_exact
    plugged = _rod(20, 10, 0, 3, 6, _box((0, 0, 0), (40, 20, 6)))
    m = _fuse_exact([plugged, _rod(20, 10, 0, 3, 6, turn=0.05)], 0.05)[0]
    assert len(m.faces) == 12 and abs(m.volume - 4800) < 1e-6


def test_a_mesh_is_written_so_it_reads_back_closed():
    """A step lower than a float32 rounding (a ring that ends on the plane of a nut trap) left flattened triangles
    in the STL that read as open edges (Duck stand, Flipper One's rail). Two solids meeting along one edge cannot
    be an STL at all."""
    from loadpath.cadimport import _write_mesh
    from loadpath.shapes import shape_from_spec
    step = Box([0, 0, 200], [10, 10, 206]).to_manifold() + Box([2, 2, 201], [8, 8, 206 + 1e-6]).to_manifold()
    touch = Box([0, 0, 0], [5, 5, 5]).to_manifold() + Box([5, 5, 0], [10, 10, 5]).to_manifold()
    with tempfile.TemporaryDirectory() as d:
        for man, ext in ((step, ".stl"), (touch, ".obj")):
            m = trimesh_from_manifold(man)
            name = _write_mesh(m, os.path.join(d, "m.stl"))
            assert name == "m" + ext, name
            back = shape_from_spec({"type": "mesh", "path": name}, d)
            assert abs(back.to_manifold().volume() - m.volume) < 1e-3


TESTS = [test_l_bracket_given_setup_seats_not_slabs, test_heal_closes_a_cracked_mesh, test_mesh_features_and_draft_study, test_grown_space_clears_mating_faces,
         test_step_features_are_exact, test_step_as_mesh_shape_and_cli,
         test_step_countersink_is_an_exact_cone_in_the_hole_keep_out,
         test_bolt_counterbored_from_both_ends_has_distinct_head_and_far_ends, test_hole_keep_out_shares_no_wall_with_its_ring,
         test_pockets_at_both_ends_of_a_hole_are_two_segments_not_one_full_length, test_washers_on_tangent_bolts_leave_a_closed_keep,
         test_every_face_kind_filled_here_closes_to_the_exact_volume, test_an_assembly_is_read_by_part,
         test_bodies_that_touch_on_curved_faces_join_without_folds, test_a_mesh_is_written_so_it_reads_back_closed,
         test_a_hole_is_read_from_its_closed_wall_not_its_arc]

if __name__ == "__main__":
    failed = 0
    for t in TESTS:
        t0 = time.time()
        try:
            t()
            print(f"PASS {t.__name__} ({time.time() - t0:.1f}s)")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"\n{'all %d passed' % len(TESTS) if not failed else '%d failed' % failed}")
    sys.exit(1 if failed else 0)
