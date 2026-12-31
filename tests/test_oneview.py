# ci-group: resurface
"""oneview: one shaded perspective picture of a known body to a measured, closed exterior."""
import numpy as np
import pytest

pytest.importorskip("OCP")
pytest.importorskip("embreex")

from loadpath import fastrender, oneview                  # noqa: E402

VIEW = (30, -55)


def _box(size, r, seg=48):
    """A box with ball corners: circular rims, which the family's own blends only come close to."""
    import trimesh
    c = np.array(size) / 2 - r
    pts = [trimesh.creation.uv_sphere(r, count=[seg, seg]).vertices + c * s for s in np.stack(np.meshgrid(*[[-1, 1]] * 3), -1).reshape(-1, 3)]
    return trimesh.convex.convex_hull(np.vstack(pts))


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    size = (84.0, 56.0, 24.0)
    f = tmp_path_factory.mktemp("oneview") / "p.png"
    fastrender.render([(_box(size, 9.0), (.8, .79, .76))], str(f), size=(800, 600), view=VIEW, threads=2)      # its shadow falls on the ground
    return size, oneview.fit_picture(str(f), scale={"size": size[0]}, view=VIEW)


def test_size_read_from_one_picture(fitted):
    size, fit = fitted
    np.testing.assert_allclose(fit.report()["sizeMm"], size, atol=0.8)
    assert fit.report()["outlinePx"]["p95"] < 2


def test_what_the_picture_does_not_show_is_said(fitted):
    rep = fitted[1].report()
    assert 0.3 < rep["seenShare"] < 0.7 and any("far side" in a for a in rep["assumed"])


def test_mark_becomes_a_rectangle_on_its_face(fitted):
    size, fit = fitted
    want = np.array([[-6, -28, 10], [6, -28, 10], [6, -28, 15], [-6, -28, 15.0]])
    fr = fit.scene.frame(fit.x)
    p = fit.patch(fit.scene.project(want / fit.slab.half, fr))
    assert p["face"] == "-y"
    np.testing.assert_allclose(p["size"], [12, 5], atol=0.3)
    # the same picture, told that the marked side is the back: the frame turns, the mark goes with it
    uv = fit.scene.project(want / fit.slab.half, fr)
    fit.face(uv, "+y")
    back = fit.patch(uv)
    fit.face(uv, "-y")
    assert back["face"] == "+y" and np.allclose(np.array(back["centre"])[:2], -np.array(p["centre"])[:2], atol=0.05)
    np.testing.assert_allclose(fit.patch(uv)["centre"], p["centre"], atol=1e-6)
    with pytest.raises(ValueError, match="long side"):
        fit.face(uv, "-x")


def test_a_line_round_the_product_is_where_it_parts(fitted):
    """Pixels along a line 10 mm up, on the two sides the picture shows: the level they lie on, and points all the way round it."""
    from loadpath.oneshot import seam_split
    size, fit = fitted
    want = np.array([[-30, -28, 10], [-10, -28, 10], [10, -28, 10], [30, -28, 10], [42, -10, 10], [42, 10, 10.0]])
    body = fit.slab.faired().mesh(16)
    ring, read = seam_split(fit, body, fit.scene.project(want / fit.slab.half, fit.scene.frame(fit.x)))
    P = np.array(ring["points"])
    assert read["axis"] == "z" and abs(read["at"] - 10) < 0.4 and np.ptp(P[:, 2]) < 1e-3
    np.testing.assert_allclose(np.ptp(P[:, :2], axis=0), size[:2], atol=1)


def test_step_is_closed_and_smooth(fitted, tmp_path):
    from loadpath import classa
    from loadpath.step import read_step
    q = classa.check(read_step(fitted[1].write_step(tmp_path / "x.step")))
    assert q["counts"]["openEdges"] == 0 and q["class"] in ("A", "A+")


def test_a_round_body_is_found_round_past_a_dark_lens(tmp_path):
    """A pendant with a dark lens on top: the lens must not bend the body, and the body must come out as a true circle."""
    import trimesh

    from loadpath import classa
    from loadpath.step import read_step
    a = np.linspace(0, np.pi / 2, 24)
    rim = np.column_stack([9 + 4 * np.cos(a), 8 + 4 * np.sin(a)])
    prof = np.vstack([[[0, 0]], np.column_stack([rim[::-1, 0], 12 - rim[::-1, 1]]), rim, [[0, 12]]])
    lens = trimesh.creation.cylinder(5, 0.4, sections=96)
    lens.apply_translation([0, 0, 12.1])
    f = tmp_path / "p.png"
    fastrender.render([(trimesh.creation.revolve(prof, sections=160), (.8, .79, .76)), (lens, (.08, .08, .09))], str(f), size=(800, 600), view=(35, 0), threads=2)
    fit = oneview.fit_picture(str(f), scale={"size": 26}, view=(35, 0))
    assert fit.slab.turned and fit.scene.colour.min() < 0.8
    got = fit.report()["sizeMm"]
    np.testing.assert_allclose(got[:2], 26, atol=0.1)
    # a round body's height trades with the camera's height and lens: it is read to about 7%, and `sigma` has to own up to that
    assert abs(got[2] - 12) < 3 * fit.sigma["h"] * fit.slab.half and abs(got[2] - 12) < 1
    q = classa.check(read_step(fit.write_step(tmp_path / "x.step")))
    assert q["counts"]["openEdges"] == 0 and q["class"] in ("A", "A+")


def test_warped_solid_closes():
    q = {k: oneview.RANGE[k][0] for k in oneview.FORM}
    q.update(crownx=.1, crowny=.05, bowx=.05, taper=.1, corner=.5)
    slab = oneview.Slab(q, 40).faired()
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(slab.solid(), g)
    m = slab.mesh(24)
    assert m.is_watertight and g.Mass() == pytest.approx(m.volume, rel=3e-3)


def test_corners_and_rims_differ_side_to_side(tmp_path):
    """Round front corners, a tight back and a foot chamfered on the long sides only, as on a speaker and a room sensor: the plan and the ends
    have those sizes, and the solid closes, is the mesh, and stays class A (a chamfer has a face for each of its two bends)."""
    import trimesh

    from loadpath import classa
    from loadpath.step import read_step

    q = {k: v[0] for k, v in oneview.RANGE.items() if k in oneview.FORM}
    q.update(b=.8, h=1.0, corner=.3, cornery=-.6, top=.3, bottom=1.0, rimease=.08, footx=-5.0)
    s = oneview.Slab(q, 40.0)
    corner, _, foot, cap = s._legs()
    assert corner[0] == corner[1] and np.isclose(corner[2] / corner[0], 1.6 / .4)
    lo = s.profile()[0][0]
    assert lo[0] < 0.05 * foot and np.isclose(lo[2], min(foot, cap))                       # upright ends, sides cut back
    solid = s.solid()
    f = tmp_path / "s.step"
    from loadpath.surfacing import write_step
    write_step(solid, str(f))
    got = classa.check(read_step(str(f)))
    assert got["class"] in ("A", "A+") and got["counts"]["openEdges"] == 0 and got["counts"]["faces"] == 42
    m = s.mesh(16)
    assert isinstance(m, trimesh.Trimesh) and m.is_watertight and np.allclose(m.extents, [80, 64, 40], atol=1e-6)
