"""depthskin: a body from depth pictures, undercuts from the side ones.

Run: python3 tests/test_depthskin.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")
pytest.importorskip("skimage")

from loadpath import depthskin as D

R_, r_ = 20.0, 6.0


def torus():
    return trimesh.creation.torus(R_, r_, 96, 48)


def test_ball_from_front_and_back():
    ball = trimesh.creation.icosphere(4, 15.0)
    views = [D.render(ball, d, 0.5) for d in ((0, 0, -1), (0, 0, 1))]
    m, rep = D.carve(views, pitch=0.5)
    assert rep["ok"] and rep["volume"] == pytest.approx(ball.volume, rel=0.03)


def clamp():
    def box(lo, hi):
        b = trimesh.creation.box(np.subtract(hi, lo))
        b.apply_translation((np.add(lo, hi)) / 2)
        return b
    return trimesh.util.concatenate([box((-10, -10, 0), (10, 10, 3)), box((-10, -10, 9), (10, 10, 12)),
                                     box((-10, -10, 3), (-6, 10, 9))])


def test_the_gap_of_a_clamp_needs_the_side_picture():
    c = clamp()
    vol = 2 * 20 * 20 * 3 + 4 * 20 * 6                    # slabs + post
    tb = [D.render(c, d, 0.5) for d in ((0, 0, -1), (0, 0, 1))]
    m2, r2 = D.carve(tb, pitch=0.5)
    m3, r3 = D.carve(tb + [D.render(c, (-1, 0, 0), 0.5)], pitch=0.5)
    assert r2["volume"] > 1.5 * vol                        # top and bottom alone fill the gap
    assert r3["volume"] == pytest.approx(vol, rel=0.05) and r3["watertight"]


def test_disagreeing_pictures_report():
    ball = trimesh.creation.icosphere(3, 10.0)
    a = D.render(ball, (0, 0, -1), 0.5)
    b = D.render(ball, (0, 0, 1), 0.5)
    b.origin = (500.0, 0.0, 0.0)
    m, rep = D.carve([a, b], pitch=0.5)
    assert m is None and not rep["ok"]


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
