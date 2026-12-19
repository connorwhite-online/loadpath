"""trim: cut a skin along a direction.

Run: python3 tests/test_trim.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest

pytest.importorskip("OCP")
from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere

from loadpath import trim as T

R_ = 50.0


def ring(r, n=96):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = r * np.cos(t), r * np.sin(t)
    return np.c_[x, y, np.sqrt(R_**2 - x**2 - y**2)]


def shell():
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    ex = TopExp_Explorer(BRepPrimAPI_MakeSphere(R_).Shape(), TopAbs_SHELL)
    return (getattr(TopoDS, "Shell_s", None) or TopoDS.Shell)(ex.Current())


def test_inside_cap_area():
    res, rep = T.trim(shell(), ring(20.0), (0, 0, -1), keep="inside", reach=30)
    assert rep["ok"], rep
    cap = 2 * np.pi * R_ * (R_ - np.sqrt(R_**2 - 20.0**2))
    assert rep["areaAfter"] == pytest.approx(cap, rel=0.01)
    assert rep["areaAfter"] + 0 < rep["areaBefore"]


def test_outside_keeps_the_rest():
    res, rep = T.trim(shell(), ring(20.0), (0, 0, -1), keep="outside", reach=30)
    cap = 2 * np.pi * R_ * (R_ - np.sqrt(R_**2 - 20.0**2))
    assert rep["ok"] and rep["areaAfter"] == pytest.approx(4 * np.pi * R_**2 - cap, rel=0.01)


def test_steep_wall_follows_the_direction_not_the_nearest_point():
    # a circle near the equator, cut along z: the cut wall is vertical, so the area matches the projected cap
    res, rep = T.trim(shell(), ring(45.0), (0, 0, -1), keep="inside", reach=30)
    cap = 2 * np.pi * R_ * (R_ - np.sqrt(R_**2 - 45.0**2))
    assert rep["ok"] and rep["areaAfter"] == pytest.approx(cap, rel=0.01)


def test_without_reach_both_walls_are_cut():
    res, rep = T.trim(shell(), ring(20.0), (0, 0, -1), keep="inside")
    cap = 2 * np.pi * R_ * (R_ - np.sqrt(R_**2 - 20.0**2))
    assert rep["ok"] and rep["areaAfter"] == pytest.approx(2 * cap, rel=0.01)


def test_outline_off_the_skin_reports():
    far = ring(20.0) + np.array([500.0, 0, 0])
    res, rep = T.trim(shell(), far, (0, 0, -1))
    assert not rep["ok"]


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
