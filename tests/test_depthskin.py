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


def test_skin_from_one_picture_trimmed_to_an_outline():
    pytest.importorskip("OCP")
    pytest.importorskip("scipy")
    ball = trimesh.creation.icosphere(5, 30.0)
    v = D.render(ball, (0, 0, -1), 0.4)
    # a circle of radius 10 round the top, in the picture's own mm (x along columns, y along rows)
    d, u, vv = v.axes()
    c = np.array([(0.0 - np.asarray(v.origin) @ u), (0.0 - np.asarray(v.origin) @ vv)])
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    outline = c + 10.0 * np.c_[np.cos(t), np.sin(t)]
    face, rep = D.skin_from_depth(v, outline)
    assert rep["ok"], rep
    cap = 2 * np.pi * 30.0 * (30.0 - np.sqrt(30.0**2 - 10.0**2))
    assert rep["areaAfter"] == pytest.approx(cap, rel=0.02) and rep["fit"]["maxDeviation"] < 0.15


def test_a_hole_in_the_picture_fails_instead_of_fitting_across_it():
    ball = trimesh.creation.icosphere(4, 15.0)
    v = D.render(ball, (0, 0, -1), 0.5)
    v.depth[20:30, 20:30] = np.nan
    face, rep = D.skin_from_depth(v, np.array([[8, 8], [24, 8], [24, 24], [8, 24]]) * 1.0)
    assert face is None and "no depth" in rep["failed"]


def test_16_bit_depth_file_roundtrip():
    import tempfile
    tmp_path = Path(tempfile.mkdtemp())
    PIL = pytest.importorskip("PIL")
    from PIL import Image
    ball = trimesh.creation.icosphere(3, 15.0)
    v = D.render(ball, (0, 0, -1), 0.5)
    raw = np.where(np.isnan(v.depth), 0, np.round(v.depth / 0.01) + 1).astype(np.uint16)       # 0.01 mm per unit, 0 = none
    Image.fromarray(raw).save(tmp_path / "d.png")
    w = D.load_depth(tmp_path / "d.png", v.direction, pixel=0.5, scale=0.01, offset=-0.01, origin=v.origin)
    assert np.nanmax(np.abs(w.depth - v.depth)) < 0.011 and np.array_equal(np.isnan(w.depth), np.isnan(v.depth))
    with pytest.raises(ValueError):
        D.load_depth(tmp_path / "d.png", v.direction, pixel=0.5)                                # no scale: refused


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
