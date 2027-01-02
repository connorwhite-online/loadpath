"""loadpath.fastrender: the Embree ray-traced renders frame the part, light it
from above (AO + key shadow), draw a ground shadow, and honour per-mesh colour."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loadpath.fastrender import available, render  # noqa: E402


def _img(meshes, **kw):
    from PIL import Image

    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "o.png")
        render(meshes, p, size=(320, 180), ao_samples=4, shadow_samples=2, **kw)
        return np.asarray(Image.open(p).convert("RGB")).astype(float)


def test_box_is_framed_lit_and_grounded():
    import trimesh

    if not available():
        return
    im = _img(trimesh.creation.box((10, 10, 10)))
    assert im.shape == (180, 320, 3)
    dark = (im.sum(2) < 3 * 245)
    ys, xs = np.nonzero(dark)
    # the part sits inside the frame with margin and is not the whole frame
    assert 0 < ys.min() and ys.max() < 179 and 0 < xs.min() and xs.max() < 319
    # the top face is brighter than a side face (light from above)
    assert im[ys.min() + 8, im.shape[1] // 2].mean() > im[ys.max() - 25, im.shape[1] // 2 - 20].mean() - 1
    # the corners are background (the ground fades out)
    assert im[0, 0].min() > 250 and im[-1, -1].min() > 250


def test_mesh_colour_is_used():
    import trimesh

    if not available():
        return
    im = _img([(trimesh.creation.box((10, 10, 10)), (0.9, 0.1, 0.1))])
    r, g, b = im[90, 160]
    assert r > g + 40 and r > b + 40


def test_camera_override_background_and_repeatability():
    import trimesh

    if not available():
        return
    box = trimesh.creation.box((10, 10, 10))
    kw = dict(background=(0.1, 0.2, 0.4), camera=((40, -40, 30), (0, 0, 0), (0, 0, 1)))
    a, b = _img(box, **kw), _img(box, **kw)
    assert (a == b).all()                         # fixed seed: no frame-to-frame shimmer
    assert abs(a[0, 0] - np.array([25.5, 51, 102])).max() < 3   # the corner is the background colour
    assert a[90, 160].min() > 60                  # and the box is in the middle of the frame


def test_docpack_hero_is_rendered_in_process():
    import tempfile

    import trimesh
    from PIL import Image

    from loadpath import docpack as d

    if not available():
        return
    with tempfile.TemporaryDirectory() as tmp:
        for name, size, at in (("base", (60, 40, 10), (0, 0, 0)), ("servo", (20, 12, 25), (0, 0, 17.5))):
            b = trimesh.creation.box(size)
            b.apply_translation(at)
            b.export(os.path.join(tmp, name + ".stl"))
        m = d.load({"name": "Toy", "parts": [
            {"id": "base", "kind": "printed", "mesh": "base.stl"},
            {"id": "servo", "kind": "purchased", "mesh": "servo.stl"},
            {"id": "m3", "kind": "fastener"}]}, tmp)
        png = d.hero_render(m, os.path.join(tmp, "out"), stats=["9.0 g", "SF 2.95"], size=(480, 270), quality="preview")
        im = Image.open(png)
        assert im.size == (480, 270)
        a = np.asarray(im.convert("RGB")).astype(int)
        assert (a.sum(2) < 3 * 245).mean() > 0.05          # the parts are in the frame
        assert a[-30:, -80:].min() < 100                    # the stats plate sits lower right


if __name__ == "__main__":
    test_box_is_framed_lit_and_grounded()
    test_mesh_colour_is_used()
    test_camera_override_background_and_repeatability()
    test_docpack_hero_is_rendered_in_process()
    print("ok")


def test_a_square_edge_stays_square_where_a_round_joins_its_two_faces_elsewhere():
    """Grouped by any path of gentle steps, the top and the wall of a half-rounded block shared their normals at the square edge too."""
    import trimesh

    from loadpath.fastrender import _creased
    a = np.linspace(0, np.pi / 2, 10)
    round_ = np.c_[8 + 2 * np.sin(a), 8 + 2 * np.cos(a)]                        # its outline, seen from above: one corner round, three square
    from shapely.geometry import Polygon
    m = trimesh.creation.extrude_polygon(Polygon([(0, 0), *round_[::-1], (0, 10)]), 5.0)
    V, F, N = _creased(np.asarray(m.vertices), np.asarray(m.faces))
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    lean = np.degrees(np.arccos(np.clip((N[F] * fn[:, None]).sum(2), -1, 1)))
    assert lean.max() < 12 and lean.max() > 2                                   # smooth round the round, and no further


def test_a_rounded_edge_seen_from_above_has_no_dark_dots():
    """Where a smoothed normal leans over the edge of sight it was turned round, and a puck's round rib got a line of black dots (2027-01-02)."""
    import trimesh

    if not available():
        return
    ball = trimesh.creation.icosphere(subdivisions=2, radius=10)
    im = _img(ball, ground=False, background=(1, 1, 1), camera=((0, -60, 40), (0, 0, 0), (0, 0, 1))).mean(2)
    rim = [im[np.flatnonzero(im[:, x] < 250)[0], x] for x in range(130, 190)]       # the top pixel of the ball in each column: 44 at the dots, 228 and up without
    assert min(rim) > 200


def test_a_flat_side_that_runs_into_a_round_foot_is_drawn_flat():
    """A post's side met its fillet through two long triangles, which shaded it as two slopes: a straight post read as a wedge (2027-01-02)."""
    from loadpath.fastrender import _creased

    a = np.radians(30)
    V = np.array([[0, 0, 0], [0, 1, 0], [0, 1, 10], [0, 0, 10], [np.sin(a) * .3, 0, -np.cos(a) * .3], [np.sin(a) * .3, 1, -np.cos(a) * .3]], float)
    F = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 1], [4, 1, 0]])
    v, f, n = _creased(V, F)
    side = np.cross(V[1] - V[0], V[2] - V[0])
    assert (n[f[:2]] @ (side / np.linalg.norm(side))).min() > np.cos(np.radians(2))


def test_a_part_is_drawn_from_below_its_ground():
    import trimesh

    if not available():
        return
    im = _img(trimesh.creation.box((10, 10, 10)), camera=((0, -30, -40), (0, 0, 0), (0, 0, 1)))       # crashed: the ground has no face of the mesh to read
    assert np.isfinite(im).all() and im.std() >= 0
