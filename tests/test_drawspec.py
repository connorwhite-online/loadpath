"""What a shop needs beside the shape: every tolerance marked and worked out again, datums from the mounting, a sheet per part."""
# ci-group: step
import copy
import json
import math
import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

pytest.importorskip("OCP")
ezdxf = pytest.importorskip("ezdxf")

from loadpath import drawing as D                      # noqa: E402
from loadpath import drawset, drawspec                 # noqa: E402


def _cut(shape, *cyls):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    for x, y, z, r, h in cyls:
        shape = BRepAlgoAPI_Cut(shape, BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0, 0, 1)), r, h).Shape()).Shape()
    return shape


def _box(x, y, z, dx, dy, dz):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), dx, dy, dz).Shape()


def _write(shapes, path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    w = STEPControl_Writer()
    was = Interface_Static.IVal_s("write.step.assembly") if hasattr(Interface_Static, "IVal_s") else Interface_Static.IVal("write.step.assembly")
    put = getattr(Interface_Static, "SetIVal_s", None) or Interface_Static.SetIVal
    put("write.step.assembly", 0)                      # one product of several bodies, as many CAD programs write it
    w.Transfer(shapes[0] if len(shapes) == 1 else D._compound(shapes), STEPControl_AsIs)
    put("write.step.assembly", was)
    assert w.Write(str(path)) == IFSelect_RetDone
    return str(path)


CHAIN = {"name": "lid gap", "axis": "z", "gap": {"min": 0.05, "max": 0.5}, "links": [
    {"id": "housing", "part": "plate", "planes": [0, 20], "process": "milled"},
    {"id": "board", "planes": [20, 18.4], "tol": 0.1, "source": "datasheet"},
    {"id": "lid", "part": "lid", "planes": [18.4, 0.275], "process": "milled"}]}
SPEC = {"part": "plate", "process": "milled", "material": "6061-T6", "mount": {"face": [70, 40, 0]}, "chains": [CHAIN],
        "holes": [{"at": [12, 10, 5], "bolt": "M6", "otherPart": "clearance"}, {"at": [40, 30, 15], "fit": "slip", "mate": 5},
                  {"at": [60, 38, 15], "thread": "M4", "depth": 6}]}


@pytest.fixture(scope="module")
def plate(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("plate")
    s = _cut(_box(0, 0, 0, 80, 50, 20), (12, 10, -1, 3.3, 30), (40, 30, 8, 2.5, 30), (60, 38, 10, 1.65, 30))
    return _write([s], tmp / "plate.step")


@pytest.fixture(scope="module")
def ordered(plate):
    order = drawspec.load(copy.deepcopy(SPEC))
    return order, D.draw(plate, plate[:-5] + ".svg", spec=order)


def _asked(rep, what):
    return next((" ".join(d["spec"]), a) for d in rep["dimensions"] for a in d.get("asked", []) if a["what"] == what)


def test_tolerances_are_worked_out_and_marked(ordered):
    order, rep = ordered
    lo, hi = map(float, re.search(r"FINISHED \u00d8(\S+) TO \u00d8(\S+)", _asked(rep, "fit")[0]).groups())
    assert 5.004 <= lo < hi <= 5.024                   # ISO 286 H7/g6 at 5 mm: 0.004 to 0.024 of clearance on a 5.000 pin
    text, _ = _asked(rep, "bolt")
    assert 0 < float(re.search(r"POSITION \u00d8(\S+)", text)[1]) <= 0.6 and "[C" in text      # floating: H - F, less the process's own
    assert any("M4" in " ".join(d.get("spec", [])) for d in rep["dimensions"])
    link = next(d for d in rep["dimensions"] if d["kind"] == "chain")
    assert link["printed"].startswith("20.00 \u00b1") and "[C" in link["printed"]
    assert {m["kind"] for m in rep["marks"]} == {"C", "G", "S"} and all(m["text"] for m in rep["marks"])
    g = D.grade(rep)
    assert g["pass"], g
    assert not drawspec.check_chains(order, [rep], whole=False)


def test_the_datum_is_the_face_it_mounts_on(ordered, plate):
    a = next(d for d in ordered[1]["datums"] if d["letter"] == "A")
    assert a["k"] == int(np.argmax(np.abs(np.array(ordered[1]["frame"])[:, 2]))) and a["what"] != "FLAT FACE"
    # nobody said how this one mounts, what of or how it is made: listed, not filled in
    bare = D.draw(plate, plate[:-5] + "-bare.svg", spec={"holes": [{"at": [30, 10, 5], "bolt": "M6"}]})
    assert any("NO HOLE THERE" in c for c in bare["conflicts"])
    assert {"PROCESS", "MATERIAL", "GENERAL TOLERANCE"} <= set(bare["open"])
    assert not [m for m in bare["marks"] if m["kind"] == "C"]


def test_a_study_gives_the_fits_screws_and_datums(plate):
    study = {"name": "plate", "material": "6061-t6", "milling": {"axes": 3},
             "keepOut": [{"id": "pin", "fit": "slip", "mate": 5, "shape": {"type": "cylinder", "p0": [40, 30, 8], "p1": [40, 30, 21], "r": 2.5}}],
             "fasteners": [{"id": "cap", "size": "M6", "seat": [12, 10, 20], "direction": "-z", "grip": 20, "end": "face"},
                           {"id": "tap", "size": "M4", "seat": [60, 38, 20], "direction": "-z", "grip": 0.5, "end": "thread", "threadLength": 6}]}
    rep = D.draw(plate, plate[:-5] + "-study.svg", study=study)
    what = {d["letter"]: d["what"] for d in rep["datums"]}
    assert "SCREWS CLAMP" in what["A"] and "LOCATES IT" in what["B"] and "LOCATES IT" in what["C"]
    assert _asked(rep, "fit") and _asked(rep, "bolt") and D.grade(rep)["pass"]


@pytest.mark.parametrize("what", ["no mark", "loose fit", "wide position", "loose chain"])
def test_the_grader_fails_a_wrong_tolerance(ordered, tmp_path, what):
    order, rep = ordered
    rep = json.loads(open(rep["json"]).read())
    if what == "loose chain":
        d = next(d for d in rep["dimensions"] if d["kind"] == "chain")
        d["printed"] = re.sub(r"\u00b1\S+", "\u00b10.50", d["printed"])
        assert drawspec.check_chains(order, [rep], whole=False)
        return
    old, new = {"no mark": (r" ?\[C\d+\]$", ""), "loose fit": (r"5\.023", "5.043"),
                "wide position": (r"POSITION \S+", "POSITION %%c0.90")}[what]
    doc = ezdxf.readfile(rep["dxf"])
    hit = [t for t in doc.modelspace().query("TEXT") if not t.dxf.text.startswith("    ") and re.search(old, t.dxf.text)]
    assert hit
    for t in hit:
        was = t.dxf.text.replace("%%c", "\u00d8")
        t.dxf.text = re.sub(old, new, t.dxf.text)
        for d in rep["dimensions"]:                      # the report says the same wrong thing: the arithmetic has to catch it
            for k in ("spec", "lines"):
                d[k] = [t.dxf.text.replace("%%c", "\u00d8") if x == was else x for x in d.get(k, [])]
    rep["dxf"] = str(tmp_path / "bad.dxf")
    doc.saveas(rep["dxf"])
    g = D.grade(rep)
    assert g["tolerances"] and not g["pass"]


@pytest.mark.parametrize("spec, says", [
    ({"tolerence": "x"}, "tolerence"), ({"process": "milled", "holes": [{"at": [12, 10, 5]}]}, "one of fit"),
    ({"process": "whittled"}, "whittled")])
def test_a_spec_that_does_not_fit_the_part_is_refused(plate, tmp_path, spec, says):
    with pytest.raises(ValueError, match=says):
        D.draw(plate, str(tmp_path / "x.svg"), spec=spec)


def test_several_bodies_get_a_sheet_each_and_an_assembly(tmp_path):
    """A base, two equal posts (one turned) and a lid: three sheets' worth of parts, four pieces."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf
    base, lid = _cut(_box(0, 0, 0, 60, 40, 8), (30, 20, -1, 4, 20)), _box(0, 0, 28, 60, 40, 5)
    post = _cut(_box(5, 5, 8, 10, 14, 20), (10, 10, 7, 2, 30))
    t = gp_Trsf()
    t.SetRotation(gp_Ax1(gp_Pnt(30, 20, 0), gp_Dir(0, 0, 1)), math.pi)
    f = _write([base, post, BRepBuilderAPI_Transform(post, t, True).Shape(), lid], tmp_path / "stand.step")
    found = drawset.pieces(f)
    assert sorted(p.count for p in found) == [1, 1, 2]
    lid_name = next(p.name for p in found if len(D._faces_of(p.shape)) == 6)
    rep = drawset.draw_set(f, str(tmp_path / "s.svg"), spec={"process": "fdm", "material": "pla", "parts": {lid_name: {"material": "abs"}}})
    assert len(rep["parts"]) == 3 and all(os.path.exists(p["dxf"]) for p in rep["parts"])
    assert {q["material"] for q in rep["assembly"]["items"]} == {"pla", "abs"}
    g = drawset.grade_set(rep)
    assert g["pass"], g
    rep["assembly"]["items"][0]["count"] += 1
    assert not drawset.grade_set(rep)["pass"]
    with pytest.raises(ValueError, match="no part 'leg'"):
        drawset.draw_set(f, str(tmp_path / "t.svg"), spec={"parts": {"leg": {}}})


def test_a_modelled_thread_is_read_off_its_flank():
    """M8 x 1.25: a ruled spline swept seven turns, and the slivers of root and crest it leaves, are one threaded wall."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.GeomAPI import GeomAPI_PointsToBSplineSurface
    from OCP.gp import gp_Pnt
    from OCP.OCP.collections import Array2_gp_Pnt
    a = np.linspace(0, 14 * math.pi, 141)
    G = Array2_gp_Pnt(1, 4, 1, len(a))
    for i, r in enumerate(np.linspace(3.39, 4.085, 4)):
        for j, q in enumerate(a):
            G.SetValue(i + 1, j + 1, gp_Pnt(10 + r * math.cos(q), r * math.sin(q), 1.25 * q / (2 * math.pi) + 0.5 * (r - 3.39)))
    face = BRepBuilderAPI_MakeFace(GeomAPI_PointsToBSplineSurface(G).Surface(), 1e-6).Face()
    assert D._flank(face) is not None
    assert all(D._flank(f) is None for f in D._faces_of(_cut(_box(0, 0, 0, 20, 20, 20), (10, 10, -1, 4, 30))))
    segs = [D.Seg(k * 1.25, k * 1.25 + 0.3, r, r, 6.0) for k in range(1, 6) for r in (3.39, 4.085)]
    got = D._threaded(np.array([10.0, 0, 0]), np.array([0.0, 0, 1]), segs, D._flanks_of(face))
    assert len(got) == 1 and got[0].r0 == 3.39
    major, pitch, left = got[0].thread
    assert major == pytest.approx(8.17) and pitch == pytest.approx(1.25, abs=0.002) and not left
