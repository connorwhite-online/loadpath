# ci-group: resurface
"""Line drawings to a solid with edges (drawingview, drawnbody, viewmatch): hand-drawn views of forms whose
corners, radii and sizes are known, on a sheet laid askew."""
import numpy as np
import pytest

pytest.importorskip("OCP")

from loadpath import drawingview, viewfit, viewmatch      # noqa: E402
from loadpath.evals.surfaces import run, views            # noqa: E402


@pytest.fixture(scope="module")
def wedge():
    return views.drawing("wedge")


def test_corners_and_radii_are_read_off_the_ink(wedge):
    v = drawingview.read(wedge["side"], "side")
    assert abs(v.tilt + 1) < 0.2                                        # the sheet was turned by 1 degree
    got = sorted((j.at[0], j.radius / 8, j.turn) for j in v.joints if j.radius is not None)     # 8 px a mm
    assert len(got) == 5 and all(t > 0 for *_, t in got)
    sharp = [x for x, r, _ in got if r == 0]
    assert len(sharp) == 3 and abs((sharp[1] - sharp[0]) / 8 - 70) < 1  # the ridge, 70 mm from one end
    np.testing.assert_allclose([r for _, r, _ in got if r], [6, 6], atol=1)


def test_small_details_are_left_out_and_named():
    body = np.array([(-40, -10), (40, -10), (40, 10), (6, 10), (6, 12), (-6, 12), (-6, 10), (-40, 10)], float)
    v = drawingview.read(views.sketch(body), "side")
    assert sum(j.radius is not None for j in v.joints) == 4 and [d["kind"] for d in v.details] == ["raised"]
    assert abs(v.details[0]["widthPx"] / 8 - 12) < 1 and abs(v.details[0]["heightPx"] / 8 - 2) < 0.5
    # a tower of steps, each under the limit, is form
    tower = [(-40, -10), (40, -10), (40, 10)] + [q for k in range(4) for q in ((19 - 4 * k, 10 + 3 * k), (19 - 4 * k, 13 + 3 * k))]
    tower = np.array(tower + [(-x, y) for x, y in tower[:2:-1]] + [(-40, 10)], float)
    assert np.ptp(drawingview.read(views.sketch(tower), "side").outline[:, 1]) / 8 > 28


def test_wedge_keeps_its_ridge(wedge, tmp_path):
    rep = viewfit.body_from_views(wedge["side"], wedge["top"], tmp_path / "w.step", length=120, front=wedge["front"])
    assert rep["ok"] and rep["route"] == "edges" and not rep["leftSharp"]
    np.testing.assert_allclose(rep["sizeMm"], [60, 30, 120], atol=0.5)
    assert rep["edges"] == {"sharp": 9, "rounded": 6}
    assert rep["topView"]["verdict"] == "agree"
    assert rep["innerLines"]["top"]["drawn"] == 1                       # the ridge is drawn across the top view
    np.testing.assert_allclose(rep["linesRoundMm"], [5], atol=0.5)      # the seam, in both views that can show it


def test_one_radius_all_round_is_class_a(tmp_path):
    drawn = views.drawing("block")
    out = tmp_path / "b.step"
    rep = viewfit.body_from_views(drawn["side"], drawn["top"], out, length=120, front=drawn["front"])
    assert rep["ok"] and [b["how"] for b in rep["blends"]] == ["curvature continuous"]
    assert abs(rep["blends"][0]["radiusMm"] - 8) < 0.5
    assert run.grade(out)["class"] in {"A", "A+"}


def test_contradicting_views_are_refused(wedge, tmp_path):
    out, turned = tmp_path / "no.step", wedge["top"][::-1, ::-1]
    with pytest.raises(ValueError, match="other way round"):
        viewfit.body_from_views(wedge["side"], turned, out, length=120, front=wedge["front"])
    with pytest.raises(ValueError, match="disagree"):
        viewfit.body_from_views(wedge["side"], wedge["top"], out, length=120, front=wedge["side"])
    with pytest.raises(ValueError, match="front view"):
        viewfit.body_from_views(wedge["side"], wedge["top"], out, length=120)
    assert not out.exists()
    # and nothing is claimed where nothing crosses the length
    block = [drawingview.read(im, k) for k, im in views.drawing("block").items()]
    assert viewmatch.end_for_end(*block[:2])["verdict"] == "undetermined"


def test_an_arc_that_ends_in_a_corner_is_a_side():
    """The foot of a flask, px: walls curve in on a radius of 480 and meet the base at a corner of 40 degrees, no rounding of 90."""
    t = np.radians(np.linspace(0, -50, 80))
    foot = np.column_stack([-240 + 480 * np.cos(t), 480 * np.sin(t)])
    half = np.vstack([foot[::-1], [[240, 700]]])
    pieces, joints = drawingview.describe(np.vstack([half, half[::-1] * [-1, 1]]), 2.5)
    assert [p.radius for p in pieces if p.centre is not None] == pytest.approx([480, 480], abs=5)
    assert sorted(abs(j.turn) for j in joints if j.radius == 0) == pytest.approx([40, 40, 90, 90], abs=1)
