"""groove: a part line cut along a projected curve.

Run: python3 tests/test_groove.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest

pytest.importorskip("OCP")
pytest.importorskip("trimesh")
from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere

from loadpath import booleans as B
from loadpath import groove as G


def line(R_=50.0, n=9, half=30.0):
    y = np.linspace(-half, half, n)
    return np.c_[np.full(n, 5.0), y, np.full(n, R_ + 5.0)]        # above the ball: projection puts it on the skin


def test_project_curve_lands_on_the_skin():
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()
    p, n, rep = G.project_curve(ball, line(), (0, 0, -1))
    assert rep["ok"] and np.allclose(np.linalg.norm(p, axis=1), 50.0, atol=0.05)


def test_groove_removes_strip_area_times_depth():
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()
    res, rep = G.groove(ball, line(), width=3.0, depth=2.0, direction=(0, 0, -1))
    assert rep["ok"], rep
    length = 60.0 * 50.0 / 50.0                                     # a straight chord in y, projected arc is a bit longer
    assert rep["removed"] == pytest.approx(3.0 * 2.0 * length, rel=0.05)
    assert B.is_valid(res) and len(B.solids(res)) == 1


def test_lip_removes_more():
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()
    _, plain = G.groove(ball, line(), 3.0, 2.0)
    _, lipped = G.groove(ball, line(), 3.0, 2.0, lip=(2.0, 0.5))
    assert lipped["ok"] and lipped["removed"] > plain["removed"] * 1.2


def test_miss_is_reported_not_snapped():
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()
    c = line()
    c[4, 0] = 80.0                                                  # one point off the ball
    res, rep = G.groove(ball, c, 3.0, 2.0)
    assert not rep["ok"] and "no skin" in rep["failed"]


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
