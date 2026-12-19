"""extrude: drafted rounded solid from a plan outline.

Run: python3 tests/test_extrude.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest

pytest.importorskip("OCP")
from loadpath import extrude as X

PLATE = [(0, 0), (60, 0), (60, 30), (0, 30)]


def test_rounded_plate_volume_is_exact():
    s, rep = X.extrude(PLATE, 6.0, 12.0)
    area = 60 * 30 - (4 - np.pi) * 36
    assert rep["ok"], rep
    assert rep["volume"] == pytest.approx(area * 12, rel=2e-3) and rep["faces"] == 10   # 4 planes + 4 cylinders + 2 caps


def test_draft_leans_the_walls_in_exactly():
    s, rep = X.extrude(PLATE, 0.0, 10.0, draft=5.0)                  # sharp corners: an exact frustum
    t = 10 * np.tan(np.radians(5))
    a0, a1 = 60 * 30, (60 - 2 * t) * (30 - 2 * t)
    assert rep["ok"] and rep["volume"] == pytest.approx(10 / 3 * (a0 + a1 + np.sqrt(a0 * a1)), rel=2e-3)


def test_winding_and_placement():
    s, rep = X.extrude(PLATE[::-1], 6.0, 12.0, origin=(0, 0, 20), normal=(0, 0, 1))
    lo, hi = np.array(rep["bbox"][0]), np.array(rep["bbox"][1])
    assert rep["ok"] and lo[2] == pytest.approx(20, abs=1e-3) and hi[2] == pytest.approx(32, abs=1e-3)
    s, rep = X.extrude(PLATE, 6.0, 12.0, normal=(1, 0, 0))            # stands along +x
    lo, hi = np.array(rep["bbox"][0]), np.array(rep["bbox"][1])
    assert rep["ok"] and hi[0] - lo[0] == pytest.approx(12, abs=1e-3)


def test_collapse_is_reported():
    s, rep = X.extrude(PLATE, 0.0, 40.0, draft=30.0)
    assert not rep["ok"] and "collapsed" in rep["failed"]


def test_rounded_and_drafted_together_keep_ten_faces():
    s, rep = X.extrude(PLATE, 6.0, 12.0, draft=3.0, origin=(5, 5, 0))
    lo, hi = np.array(rep["bbox"][0]), np.array(rep["bbox"][1])
    assert rep["ok"] and rep["faces"] == 10 and lo[0] == pytest.approx(5, abs=1e-3) and hi[1] == pytest.approx(35, abs=1e-3)


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
