"""Shop drawings: every hole called out, every printed number true to the STEP, and a grader that can fail."""
# ci-group: step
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


def _write(shape, path):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_AsIs)
    assert w.Write(str(path)) == IFSelect_RetDone
    return str(path)


def _bracket(tmp, turn=0.0):
    """80 x 50 x 20 block: a 6.6 through hole with an 11 x 6.5 counterbore, a 5 mm blind hole 12 deep with a drill
    point, a 4.5 hole countersunk to 9 at 90 degrees, a 3.3 hole from the back 8 deep, and one across the corner."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf

    def ax(p, d):
        return gp_Ax2(gp_Pnt(*p), gp_Dir(*d))

    def cyl(p, d, r, h):
        return BRepPrimAPI_MakeCylinder(ax(p, d), r, h).Shape()
    s = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 80.0, 50.0, 20.0).Shape()
    down, up = (0, 0, -1), (0, 0, 1)
    tools = [cyl((12.345, 10, 21), down, 3.3, 22), cyl((12.345, 10, 20), down, 5.5, 6.5),
             cyl((40, 30, 20), down, 2.5, 12), BRepPrimAPI_MakeCone(ax((40, 30, 8), down), 2.5, 0.0, 2.5 / math.tan(math.radians(59))).Shape(),
             cyl((65, 12, 21), down, 2.25, 22), BRepPrimAPI_MakeCone(ax((65, 12, 20), down), 4.5, 2.25, 2.25).Shape(),
             cyl((60, 38, 0), up, 1.65, 8), cyl((80 - 6, 50 - 6, 10), (1, 1, 0), 2.0, 20)]
    for t in tools:
        s = BRepAlgoAPI_Cut(s, t).Shape()
    if turn:
        t = gp_Trsf()
        t.SetRotation(gp_Ax1(gp_Pnt(3, 4, 5), gp_Dir(1, 2, 3)), turn)
        s = BRepBuilderAPI_Transform(s, t, True).Shape()
    return _write(s, tmp / "bracket.step")


@pytest.fixture(scope="module")
def drawn(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("drawing")
    return D.draw(_bracket(tmp), str(tmp / "sheet.svg"))


def _lines(rep):
    return [" / ".join(d["lines"]) for d in rep["dimensions"] if d["kind"] == "hole"]


def test_holes_are_called_out_as_a_machinist_reads_them(drawn):
    t = _lines(drawn)
    assert "\u00d86.60 THRU / CBORE \u00d811.00 x 6.50 DEEP" in t
    assert "\u00d85.00 x 12.00 DEEP / DRILL POINT 118\u00b0" in t
    assert "\u00d84.50 THRU / CSK \u00d89.00 x 90\u00b0" in t
    assert "\u00d83.30 x 8.00 DEEP" in t
    # square to no view: its own view, and its axis placed from the datums
    skew = next(d for d in drawn["dimensions"] if d["kind"] == "hole" and "ALONG" in d["lines"][-1])
    assert "FLOOR CENTRED AT" in skew["lines"][1]
    assert skew["view"].startswith("along-") and skew["lines"][0].startswith("\u00d84.00")
    assert len(t) == 5
    assert drawn["sheet"] in ("A3", "A2")              # the drill's point does not ask for a bigger sheet


def test_positions_are_ordinates_from_flat_datums_and_the_sheet_grades_true(drawn):
    assert {d["what"] for d in drawn["datums"]} == {"FLAT FACE"}
    assert not drawn["notDimensioned"]
    at = {d["printed"] for d in drawn["dimensions"] if d["kind"] == "position"}
    assert {"12.35", "12.34"} & at or {"67.65", "67.66"} & at        # 12.345 from one end or the other
    g = D.grade(drawn["json"])
    assert g["pass"], g
    assert g["worst"] <= 0.0051 and g["holes"] >= 6 and g["namedBores"] >= 4 and g["checked"] > 20


def test_the_dxf_is_full_size_with_real_dimensions(drawn):
    doc = ezdxf.readfile(drawn["dxf"])
    assert not doc.audit().errors
    dims = list(doc.modelspace().query("DIMENSION"))
    big = [e for e in dims if e.dimtype == 0]
    assert sorted(float(e.dxf.text.strip("()")) for e in big) == [20.0, 50.0, 80.0]
    for e in big:                                        # measured in the file, whatever the sheet's scale
        k = 0 if e.dxf.angle == 0 else 1
        assert abs(abs(e.dxf.defpoint2[k] - e.dxf.defpoint3[k]) - float(e.dxf.text.strip("()"))) < 1e-6
    r = {round(c.dxf.radius, 3) for c in doc.modelspace().query("CIRCLE ARC") if c.dxf.layer == "VISIBLE"}
    assert {3.3, 5.5, 2.5, 2.25, 4.5} <= r


@pytest.mark.parametrize("what", ["ordinate", "diameter", "missing hole"])
def test_the_grader_fails_a_wrong_sheet(drawn, tmp_path, what):
    doc, rep = ezdxf.readfile(drawn["dxf"]), json.loads(open(drawn["json"]).read())
    if what == "ordinate":
        e = next(e for e in doc.modelspace().query("DIMENSION") if e.dimtype == 6 and abs(float(e.dxf.text)) > 1)
        e.dxf.text = f"{float(e.dxf.text) + 0.02:.2f}"
    elif what == "diameter":
        t = next(t for t in doc.modelspace().query("TEXT") if "%%c6.60" in t.dxf.text)
        t.dxf.text = t.dxf.text.replace("6.60", "6.80")
    else:
        rep["dimensions"] = [d for d in rep["dimensions"] if d["kind"] != "hole" or "5.00" not in d["lines"][0]]
    rep["dxf"] = str(tmp_path / "bad.dxf")
    doc.saveas(rep["dxf"])
    g = D.grade(rep)
    assert not g["pass"]
    assert bool(g["missingHoles"]) == (what == "missing hole")


def test_a_part_turned_in_space_gets_the_same_sheet(drawn, tmp_path):
    rep = D.draw(_bracket(tmp_path, turn=0.7), str(tmp_path / "turned.svg"), projection="first")
    assert np.allclose(sorted(rep["size"]), [20, 50, 80], atol=1e-5)

    def sizes(r):
        return sorted(re.sub(r"AXIS.*", "", t) for t in _lines(r))
    assert sizes(rep) == sizes(drawn)
    assert D.grade(rep)["pass"]


def test_a_mouth_on_a_curve_gives_the_floor_not_a_depth(tmp_path):
    """A blind hole into the side of a round bar has no one depth: its floor is placed from the datum."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    bar = BRepPrimAPI_MakeCylinder(15.0, 60.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(4, 0, 25), gp_Dir(1, 0, 0)), 4.0, 30.0).Shape()
    rep = D.draw(_write(BRepAlgoAPI_Cut(bar, hole).Shape(), tmp_path / "bar.step"), str(tmp_path / "bar.svg"))
    line = next(t for t in _lines(rep) if "8.00" in t)
    assert "DEEP" not in line and "FLOOR AT" in line
    # a turned part: its outside diameter, measured from its axis
    assert [d["printed"] for d in rep["dimensions"] if d["kind"] == "outside"] == ["30.00"]
    assert sum("AXIS OF \u00d830.00 OUTSIDE" == d["what"] for d in rep["datums"]) == 2
    assert D.grade(rep)["pass"], D.grade(rep)


def test_the_hatch_covers_exactly_the_cut_metal(tmp_path):
    """Through the 6.6 and 11 bore's axis: the 50 x 20 slice less the two steps. A cut face with an edge out of order spills."""
    part = D.read_part(_bracket(tmp_path))
    _, tris, _ = D._cut(part["shape"], np.array([1.0, 0, 0]), 12.345, 200.0)
    area = sum(np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) / 2 for t in tris)
    assert area == pytest.approx(50 * 20 - 11 * 6.5 - 6.6 * 13.5, rel=1e-6)


def test_a_bore_drawn_as_two_half_walls_is_one_diameter_and_no_radius(tmp_path):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    s = BRepPrimAPI_MakeBox(40.0, 30.0, 10.0).Shape()
    for x in (1, -1):
        ax = gp_Ax2(gp_Pnt(15, 12, -1), gp_Dir(0, 0, 1), gp_Dir(x, 0, 0))
        s = BRepAlgoAPI_Cut(s, BRepPrimAPI_MakeCylinder(ax, 5.0, 12.0, math.pi).Shape()).Shape()
    rep = D.draw(_write(s, tmp_path / "halves.step"), str(tmp_path / "halves.svg"))
    assert "\u00d810.00 THRU" in _lines(rep)
    assert not [d for d in rep["dimensions"] if d["kind"] == "radius"]
    assert D.grade(rep)["pass"]


def test_a_mesh_is_refused_with_the_reason(tmp_path):
    with pytest.raises(ValueError, match="STEP"):
        D.draw(str(tmp_path / "part.stl"))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
