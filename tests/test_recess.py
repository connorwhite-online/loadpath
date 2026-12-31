"""pocket: recess and opening that follow the surface.

Run: python3 tests/test_recess.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest

pytest.importorskip("OCP")
from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere

from loadpath import booleans as B
from loadpath import recess as R


def ring(r, R_=50.0, n=48, cx=0.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = cx + r * np.cos(t), r * np.sin(t)
    return np.c_[x, y, np.sqrt(R_**2 - x**2 - y**2)]               # on the sphere's top


def test_recess_follows_a_curved_skin():
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()
    out = ring(15.0)
    res, rep = R.pocket(ball, out, depth=3.0, direction=(0, 0, -1))
    assert rep["ok"], rep
    area = 0.5 * 48 * 15.0**2 * np.sin(2 * np.pi / 48)             # the polygon's own area
    assert rep["removed"] == pytest.approx(area * 3.0, rel=0.01)    # parallel floor: area x depth
    assert B.is_valid(res) and len(B.solids(res)) == 1


def test_draft_narrows_the_floor():
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()
    out = ring(15.0)
    _, straight = R.pocket(ball, out, depth=4.0)
    _, drafted = R.pocket(ball, out, depth=4.0, draft=10.0)
    assert drafted["ok"] and drafted["removed"] < 0.97 * straight["removed"]


def test_opening_goes_through():
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()
    res, rep = R.pocket(ball, ring(10.0), depth=None)
    assert rep["ok"] and B.volume(res) < B.volume(ball) - 0.9 * np.pi * 100 * 100


def test_bad_outline_reports_instead_of_raising():
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()
    res, rep = R.pocket(ball, np.zeros((3, 3)), depth=2.0)
    assert not rep["ok"] and res is not None


def test_winding_does_not_matter_and_project_replaces_heights():
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()
    out = ring(15.0)
    _, a = R.pocket(ball, out, depth=3.0)
    _, b = R.pocket(ball, out[::-1], depth=3.0)
    flat = out.copy()
    flat[:, 2] = 70.0                                   # wrong heights, above the skin
    _, c = R.pocket(ball, flat, depth=3.0, project=True)
    assert a["ok"] and b["ok"] and c["ok"]
    assert b["removed"] == pytest.approx(a["removed"], rel=0.01) and c["removed"] == pytest.approx(a["removed"], rel=0.02)


def test_zero_clearance_and_depth_are_refused():
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()
    _, r = R.pocket(ball, ring(15.0), depth=3.0, clearance=0)
    assert not r["ok"] and "clearance" in r["failed"]
    _, r = R.pocket(ball, ring(15.0), depth=-1)
    assert not r["ok"]


def test_a_sampled_round_outline_makes_one_smooth_wall():
    from loadpath import classa
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()
    res, rep = R.pocket(ball, ring(15.0), depth=3.0, round_top=0.8, round_floor=0.8)
    assert rep["ok"], rep
    graded = classa.check(res)
    assert graded["class"] in ("A", "A+"), graded["counts"]              # 48 points in, no 48 facets out
    assert graded["counts"]["creases"] == 0


def test_a_rounding_that_does_not_fit_is_reported():
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()
    _, rep = R.pocket(ball, ring(15.0), depth=1.0, round_top=0.8, round_floor=0.8)
    assert not rep["ok"] and rep["failed"]


def test_many_outlines_share_one_layer():
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()
    outs = [ring(8.0, cx=-20.0), ring(8.0, cx=20.0), ring(8.0) + np.array([500.0, 0, 0])]     # the last is off the ball
    res, rep = R.pocket_many(ball, outs, depth=2.0)
    assert rep["ok"] and [e["ok"] for e in rep["each"]] == [True, True, False]
    one = [R.pocket(ball, o, depth=2.0)[1]["removed"] for o in outs[:2]]
    assert rep["removed"] == pytest.approx(sum(one), rel=0.02)


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
