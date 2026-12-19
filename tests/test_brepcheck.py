"""check(), exact bbox and the feature-line preview.

Run: python3 tests/test_brepcheck.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest

pytest.importorskip("OCP")
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere

from loadpath import brepcheck as C


def test_check_a_good_box():
    r = C.check(BRepPrimAPI_MakeBox(10, 20, 30).Shape())
    assert r["ok"] and r["solids"] == 1 and r["faces"] == 6 and r["free_edges"] == 0
    assert r["volume"] == pytest.approx(6000, rel=1e-6) and r["size"] == pytest.approx([10, 20, 30])


def test_check_flags_inside_out_and_open():
    box = BRepPrimAPI_MakeBox(10, 10, 10).Shape()
    r = C.check(box.Reversed())
    assert not r["ok"] and r["inside_out"] == 1 and r["volume"] < 0
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    f = TopExp_Explorer(box, TopAbs_FACE).Current()          # one face alone is an open shell
    r = C.check(f)
    assert not r["ok"] and r["free_edges"] == 4 and r["solids"] == 0
    fr = r["free_edge_report"]                                # where they are
    assert fr["count"] == 4 and len(fr["edges"]) == 4 and all(len(e["at"]) == 3 for e in fr["edges"])
    assert "worst gap" in r["summary"]


def test_a_sphere_pole_is_not_a_free_edge_and_sew_solid_says_where():
    r = C.check(BRepPrimAPI_MakeSphere(10.0).Shape())
    assert r["free_edges"] == 0                               # its poles are degenerate edges, not gaps
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from loadpath import surfacing as S
    box = BRepPrimAPI_MakeBox(10, 10, 10).Shape()
    faces, ex = [], TopExp_Explorer(box, TopAbs_FACE)
    while ex.More():
        faces.append(ex.Current())
        ex.Next()
    with pytest.raises(RuntimeError, match="worst gap"):
        S.sew_solid(faces[:5])                               # a box missing one face


def test_bbox_is_exact_on_a_curved_solid():
    s = BRepPrimAPI_MakeSphere(10.0).Shape()
    lo, hi = C.bbox(s)
    assert hi == pytest.approx([10, 10, 10], abs=1e-3) and lo == pytest.approx([-10, -10, -10], abs=1e-3)


def test_feature_preview_of_a_box():
    pytest.importorskip("PIL")
    p = Path(tempfile.mkdtemp()) / "f.png"
    counts = C.feature_preview(BRepPrimAPI_MakeBox(40, 20, 10).Shape(), p, ("front", "top"))
    assert counts["front"][1] == 12                          # a box has 12 crease edges
    from PIL import Image
    a = np.asarray(Image.open(p))
    assert a.shape[1] == 1400 and (a < 128).sum() > 500       # lines were drawn


def test_any_view_and_the_objects_own_front():
    d, right, up = C._basis("az90")                              # camera round on +x: the world's "side"
    assert d == pytest.approx(C._basis("side")[0], abs=1e-9)
    d, _, _ = C._basis("front", frame=((1, 0, 0), (0, 0, 1)))    # an object facing +x: its front view looks along -x
    assert d == pytest.approx((-1, 0, 0), abs=1e-9)
    d, _, up = C._basis("az30el20")
    assert d[2] < 0 and up @ d == pytest.approx(0, abs=1e-9)    # camera above, looking down
    pytest.importorskip("PIL")
    p = Path(tempfile.mkdtemp()) / "g.png"
    counts = C.feature_preview(BRepPrimAPI_MakeBox(40, 20, 10).Shape(), p, ("front", "az30el20"), frame=((1, 0, 0), (0, 0, 1)))
    assert counts["az30el20"][1] == 12


def test_fast_check_agrees_on_a_box():
    box = BRepPrimAPI_MakeBox(10, 20, 30).Shape()
    a, b = C.check(box), C.check(box, fast=True)
    assert b["fast"] and b["ok"] == a["ok"] and b["volume"] == pytest.approx(a["volume"], rel=1e-3)
    assert not C.check(box.Reversed(), fast=True)["ok"]


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
