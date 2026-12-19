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


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
