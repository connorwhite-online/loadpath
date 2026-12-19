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


def test_pixel_lands_where_the_sidecar_axes_say_for_any_view():
    import json
    import tempfile
    pytest.importorskip("PIL")
    from PIL import Image
    tmp = Path(tempfile.mkdtemp())
    W, H, px = 64, 48, 0.7
    near, far = 30.0, -10.0
    s3 = 1 / np.sqrt(3)
    toward = np.array([s3, -s3, s3])                              # a three-quarter view
    right = np.cross([0, 0, 1.0], toward); right /= np.linalg.norm(right)
    up = np.cross(toward, right)
    val = np.full((H, W), 40000, np.uint16)
    val[5, 7] = 1
    Image.fromarray(val).save(tmp / "q.png")
    side = {"near_mm": near, "far_mm": far, "width_px": W, "height_px": H, "pixel_mm": px, "right_axis": right.tolist(),
            "up_axis": up.tolist(), "toward_camera_axis": toward.tolist(), "scale": (near - far) / 65534, "offset": far - (near - far) / 65534}
    (tmp / "q.png.json").write_text(json.dumps(side))
    v = D.load_depth(tmp / "q.png")
    d, u, vv = v.axes()
    for (row, col, vv_) in ((5, 7, 1), (20, 50, 40000)):
        depth = far + (vv_ - 1) / 65534 * (near - far)
        want = right * ((col + 0.5) - W / 2) * px + up * (H / 2 - (row + 0.5)) * px + toward * depth
        got = np.asarray(v.origin) + (col * u + row * vv) * v.pixel + v.depth[row, col] * d
        assert np.abs(got - want).max() < 1e-9                    # mirrored or swapped axes would miss by mm
    side["scale"] = 0.5                                           # a scale/offset that disagrees with near/far is refused
    (tmp / "q.png.json").write_text(json.dumps(side))
    with pytest.raises(ValueError, match="decode"):
        D.load_depth(tmp / "q.png")


def test_a_hole_in_the_picture_fails_instead_of_fitting_across_it():
    ball = trimesh.creation.icosphere(4, 15.0)
    v = D.render(ball, (0, 0, -1), 0.5)
    v.depth[20:30, 20:30] = np.nan
    face, rep = D.skin_from_depth(v, np.array([[8, 8], [24, 8], [24, 24], [8, 24]]) * 1.0)
    assert face is None and "no depth" in rep["failed"]


def test_16_bit_depth_file_follows_the_sidecar_spec():
    import json
    import tempfile
    pytest.importorskip("PIL")
    from PIL import Image
    tmp = Path(tempfile.mkdtemp())
    W = H = 128
    px, R0 = 0.5, 20.0
    near, far = 25.0, -25.0                                    # depth range along toward_camera (here +z)
    right, up, toward = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    col, row = np.meshgrid(np.arange(W), np.arange(H))
    x = ((col + 0.5) - W / 2) * px
    y = (H / 2 - (row + 0.5)) * px
    r2 = R0**2 - x**2 - y**2
    z = np.sqrt(np.maximum(r2, 0))                              # a ball's top as seen from +z
    val = np.where(r2 > 0, np.round(1 + (z - far) / (near - far) * 65534), 0).astype(np.uint16)
    Image.fromarray(val).save(tmp / "top.png")
    (tmp / "top.png.json").write_text(json.dumps({"view": "top", "near_mm": near, "far_mm": far, "width_px": W, "height_px": H,
                                                   "pixel_mm": px, "right_axis": right, "up_axis": up, "toward_camera_axis": toward}))
    v = D.load_depth(tmp / "top.png")
    d, u, vv = v.axes()
    ii, jj = np.where(r2 > 0)
    P = np.asarray(v.origin) + (jj[:, None] * u + ii[:, None] * vv) * v.pixel + v.depth[ii, jj][:, None] * d
    want = np.c_[x[ii, jj], y[ii, jj], z[ii, jj]]
    assert np.abs(P - want).max() < 0.01                       # positions follow the documented formula to 0.01 mm
    assert np.array_equal(np.isnan(v.depth), r2 <= 0)
    (tmp / "top.png.json").write_text(json.dumps({"near_mm": near}))
    with pytest.raises(ValueError, match="lacks"):
        D.load_depth(tmp / "top.png")


def test_sections_from_a_depth_picture_and_a_floor_make_a_tube():
    from loadpath import tube as T
    ball = trimesh.creation.icosphere(5, 20.0)
    v = D.render(ball, (0, 0, -1), 0.25)
    xs = np.linspace(-14, 14, 9)
    grid = D.sections_from_depth(v, xs, 0.0, axis=0, n=48)
    assert grid.shape == (9, 48, 3)
    # a flat floor at z = 0 cuts the ball into its upper half: every point is on the sphere or on the floor
    r = np.linalg.norm(grid, axis=2)
    on_floor = np.abs(grid[:, :, 2]) < 0.3
    assert np.all((np.abs(r - 20.0) < 0.5) | on_floor)
    capped = T.dome(grid, rows=6)
    s = T.fit_tube(capped)
    assert s.fit["maxDeviation"] < 0.5


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)


def test_skin_from_views_makes_a_valid_step_of_a_ball(tmp_path):
    ball = trimesh.creation.icosphere(4, 15.0)
    views = [D.render(ball, d, 1.0) for d in ((0, 0, -1), (0, 0, 1), (1, 0, 0))]
    rep = D.skin_from_views(views, str(tmp_path / "ball.step"), pitch=1.0, tolerance=0.3)
    assert rep["carve"]["volume"] == pytest.approx(ball.volume, rel=0.05)
    assert (tmp_path / "ball.step").exists(), rep
