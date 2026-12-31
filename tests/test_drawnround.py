# ci-group: resurface
"""Round, scooped, pointed and domed forms from line drawings, against forms whose true shape is known."""
import numpy as np
import pytest

from loadpath import booleans, viewfit
from loadpath.evals.surfaces import views
from loadpath.step import read_step


def built(name, out, **change):
    drawn = views.drawing(name) | change
    rep = viewfit.body_from_views(drawn["side"], drawn["top"], out, length=120, front=drawn["front"])
    assert rep["ok"], rep["views"]
    return rep, booleans.volume(read_step(str(out)))


def test_round_body_keeps_its_scoops(tmp_path):
    rep, volume = built("scooped", tmp_path / "s.step")
    assert rep["route"] == "turned" and rep["quality"]["class"].startswith("A")
    (scoop,) = rep["scoops"]
    assert scoop["flat"] and abs(scoop["fromMm"] - 20) < 1 and abs(scoop["toMm"] - 80) < 1
    # rod and neck less two circular segments along the scoop
    z = np.linspace(-1, 1, 2001)
    a = np.arccos((12 + 8 * z ** 2) / 20)
    truth = np.pi * (400 * 100 + 64 * 20) - 2 * 60 * np.mean(400 * (a - np.sin(2 * a) / 2))
    assert volume == pytest.approx(truth, rel=0.03)


def test_scoop_without_its_line_is_refused(tmp_path):
    drawn = views.drawing("scooped")
    plain = np.array([[60, 8], [40, 8], [40, 20], [-60, 20], [-60, -20], [40, -20], [40, -8], [60, -8]], float)
    with pytest.raises(ValueError, match="no line in the other view"):
        viewfit.body_from_views(drawn["side"], views.sketch(plain, seed=1), tmp_path / "s.step", length=120, front=drawn["front"])


def test_plain_round_body_needs_no_top_view(tmp_path):
    side = np.array([[60, 8], [40, 8], [40, 20], [-60, 20], [-60, -20], [40, -20], [40, -8], [60, -8]], float)
    _, volume = built("scooped", tmp_path / "r.step", side=views.sketch(side), top=None)
    assert volume == pytest.approx(np.pi * (400 * 100 + 64 * 20), rel=0.03)


def test_outline_that_comes_to_a_point(tmp_path):
    rep, volume = built("chisel", tmp_path / "c.step")
    assert volume == pytest.approx(120 * 60 * 30 / 2, rel=0.03)


def test_dome_on_a_box(tmp_path):
    rep, volume = built("domed", tmp_path / "d.step")
    assert rep["raised"]["footMm"] == pytest.approx([40, 40], abs=1) and rep["raised"]["highMm"] == pytest.approx(10, abs=0.5)
    # what the pen leaves open: the limit of the drawing over the whole skin
    skin = 2 * (120 * 60 + 60 * 20 + 120 * 20)
    assert abs(volume - (120 * 60 * 20 + np.pi * 10 * (3 * 400 + 100) / 6)) < rep["limitMm"] * skin / 2


@pytest.mark.parametrize("name, truth", [("cup", np.pi * (400 * 120 - 256 * 116)), ("dish", 120 * 60 * 30 - 12 * (4000 - (4 - np.pi) * 64))])
def test_hollow_from_a_hatched_section(name, truth, tmp_path):
    drawn = views.drawing(name)
    out = tmp_path / "h.step"
    rep = viewfit.body_from_views(drawn["side"], drawn.get("top"), out, length=120, front=drawn["front"], section=drawn["section"])
    assert rep["ok"] and rep["quality"]["class"].startswith("A") and len(rep["hollow"]["hollows"]) == 1
    assert booleans.volume(read_step(str(out))) == pytest.approx(truth, rel=0.03)


def test_section_that_does_not_say_what_is_solid_is_refused():
    from loadpath import drawnhollow
    from loadpath.drawingview import read
    side = read(views.drawing("cup")["side"], "top", detail=0)
    wall = np.array([[-60, -20], [60, -20], [60, 20], [-60, 20]], float)
    hole = np.array([[-56, -16], [60, -16], [60, 16], [-56, 16], [-56, -16]], float)
    with pytest.raises(ValueError, match="no hatching"):
        drawnhollow.cavities(read(views.sketch(wall, [hole]), "top", detail=0), side, 0.05)
    with pytest.raises(ValueError, match="broken short"):
        drawnhollow.cavities(read(views.sketch(wall * [0.6, 1], [hole * [0.6, 1]]), "top", detail=0), side, 0.05)


def test_handle_and_spout(tmp_path):
    drawn = views.drawing("mug")
    out = tmp_path / "m.step"
    rep = viewfit.body_from_views(drawn["side"], None, out, length=120, front=drawn["front"])
    assert rep["ok"] and rep["quality"]["class"].startswith("A")
    handle, spout = (next(a for a in rep["arms"] if a["hole"] is h) for h in (True, False))
    assert [handle["reachMm"], spout["reachMm"], handle["wideMm"], spout["wideMm"]] == pytest.approx([40, 30, 12, 12], abs=2 * rep["limitMm"])
    under = 400 * np.arcsin(0.3) - 6 * np.sqrt(364)                     # between the straps' feet and the round body
    truth = np.pi * 400 * 120 + 12 * (1200 - 750) + 12 * 100 + under * (10 + 20)
    assert booleans.volume(read_step(str(out))) == pytest.approx(truth, rel=0.03)


def test_arms_the_side_view_cannot_show_are_refused(tmp_path):
    from shapely import box, union_all
    from shapely.geometry import Point
    round_the_corner = np.asarray(union_all([Point(0, 0).buffer(20), box(-6, 0, 6, 40), box(0, -6, 40, 6)]).exterior.coords)[:-1]
    with pytest.raises(ValueError, match="degrees apart"):
        viewfit.body_from_views(views.drawing("mug")["side"], None, tmp_path / "n.step", length=120, front=views.sketch(round_the_corner - 10))
