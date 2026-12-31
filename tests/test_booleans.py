"""Safe booleans: valid result, expected solids, inputs untouched, clean failure.

Run: python3 tests/test_booleans.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest

pytest.importorskip("OCP")
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from loadpath import booleans as B


def box(x, y, z, dx, dy, dz):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), dx, dy, dz).Shape()


def test_fuse_overlapping_boxes():
    a, b = box(0, 0, 0, 10, 10, 10), box(5, 5, 5, 10, 10, 10)
    s, rep = B.fuse(a, b)
    assert rep["ok"] and rep["solids"] == 1
    assert abs(B.volume(s) - (2000 - 125)) < 1.0


def test_coincident_face_attach():
    a, b = box(0, 0, 0, 10, 10, 10), box(10, 2, 2, 5, 5, 5)      # shares part of a face
    s, rep = B.fuse(a, b)
    assert rep["ok"] and len(B.solids(s)) == 1 and abs(B.volume(s) - 1125) < 1.0


def test_near_coincident_faces():
    a, b = box(0, 0, 0, 10, 10, 10), box(10 - 1e-7, 2, 2, 5, 5, 5)
    s, rep = B.fuse(a, b)
    assert rep["ok"] and len(B.solids(s)) == 1


def test_inputs_are_not_edited():
    a, b = box(0, 0, 0, 10, 10, 10), box(5, 5, 5, 10, 10, 10)
    va, vb = B.volume(a), B.volume(b)
    from loadpath.surfacing import mesh
    ha, hb = mesh(a).vertices.copy(), mesh(b).vertices.copy()
    B.fuse(a, b)
    B.cut(a, b)
    assert (B.volume(a), B.volume(b)) == (va, vb)
    assert (mesh(a).vertices == ha).all() and (mesh(b).vertices == hb).all()


def test_cut_and_common():
    a = box(0, 0, 0, 10, 10, 10)
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(5, 5, -1), gp_Dir(0, 0, 1)), 2, 12).Shape()
    s, rep = B.cut(a, cyl)
    assert rep["ok"] and abs(B.volume(s) - (1000 - np_pi() * 4 * 10)) < 1.0
    s, rep = B.common(a, cyl)
    assert rep["ok"] and abs(B.volume(s) - np_pi() * 4 * 10) < 1.0


def np_pi():
    import math
    return math.pi


def test_disjoint_fuse_fails_cleanly():
    a, b = box(0, 0, 0, 10, 10, 10), box(50, 0, 0, 10, 10, 10)
    s, rep = B.fuse(a, b)                 # two solids, one expected: no raise, input back
    assert not rep["ok"] and rep["skipped"] == [0] and "solids" in rep["failed"]
    assert s is not None and abs(B.volume(s) - 1000) < 1.0
    s, rep = B.fuse(a, b, expect_solids=2)
    assert rep["ok"] and rep["solids"] == 2


def test_list_skips_only_the_bad_tool():
    a = box(0, 0, 0, 10, 10, 10)
    tools = [box(10, 2, 2, 3, 3, 3), box(80, 0, 0, 1, 1, 1), box(-3, 2, 2, 3, 3, 3)]
    s, rep = B.fuse(a, tools)
    assert rep["skipped"] == [1] and len(B.solids(s)) == 1
    assert abs(B.volume(s) - (1000 + 27 * 2)) < 1.0


def test_keep_largest_drops_a_split_off_sliver():
    a = box(0, 0, 0, 10, 10, 10)
    tool = box(0.05, -1, -1, 0.02, 12, 12)                          # a slit that leaves a 0.05 mm sliver on the face
    _, plain = B.cut(a, tool)
    assert not plain["ok"] and "2 solids" in plain["failed"]
    s, rep = B.cut(a, tool, keep_largest=True)
    assert rep["ok"] and rep["solids"] == 1
    assert rep["steps"][0]["dropped"] and rep["steps"][0]["dropped"][0] < 6.0
    assert abs(B.volume(s) - 993.0) < 1.0


def test_nonuniform_scale_is_checked():
    a = box(0, 0, 0, 10, 20, 30)
    s, rep = B.scale(a, (2.0, 1.0, 0.5), about=(0, 0, 0))
    assert rep["ok"] and abs(B.volume(s) - 6000.0) < 20 and B.is_valid(s)
    bad, rep = B.scale(a, (0.0, 1.0, 1.0))
    assert not rep["ok"] and bad is not None


def test_inset_shrinks_a_box_and_refuses_a_collapse():
    a = box(0, 0, 0, 20, 20, 20)
    s, rep = B.inset(a, 2.0)
    assert rep["ok"] and abs(B.volume(s) - 16 ** 3) < 40
    thin = box(0, 0, 0, 20, 20, 3)
    t, rep = B.inset(thin, 2.0)
    assert not rep["ok"] and abs(B.volume(t) - 1200.0) < 1.0        # unchanged


def test_a_cut_that_did_nothing_is_not_taken(monkeypatch):
    """OpenCascade returned a jug whole, valid and with one solid, when the tool for its inside ended flush with its rim."""
    a, b = box(0, 0, 0, 10, 10, 10), box(1, 1, 1, 8, 8, 9)
    run, calls = B._run, []

    def lazy(op, x, y, fuzzy):
        calls.append(op)
        return x if len(calls) == 1 else run(op, x, y, fuzzy)

    monkeypatch.setattr(B, "_run", lazy)
    s, rep = B.cut(a, b)
    assert rep["ok"] and abs(B.volume(s) - (1000 - 576)) < 1
    assert "never meet" in rep["steps"][0]["attempts"][0]["why"]
    monkeypatch.setattr(B, "_run", lambda op, x, y, fuzzy: x if op == "cut" else run(op, x, y, fuzzy))
    with pytest.raises(RuntimeError, match="never meet"):
        B.sure(B.cut(a, b))


def test_fast_mode_and_budget():
    a, b = box(0, 0, 0, 10, 10, 10), box(5, 5, 5, 10, 10, 10)
    s, rep = B.fuse(a, b, fast=True)
    assert rep["ok"] and abs(B.volume(s) - 1875) < 2
    assert [t["strategy"] for t in rep["steps"][0]["attempts"]] == ["plain"]          # no probe, first strategy accepted
    s, rep = B.fuse(a, [b, box(20, 20, 20, 5, 5, 5)], budget=0.0)                     # nothing may start
    assert not rep["ok"] and "budget" in rep["failed"] and abs(B.volume(s) - 1000) < 1


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
