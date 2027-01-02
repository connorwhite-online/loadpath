# ci-group: resurface
"""Torn edges round openings are seen, drawn ones are not, and a known connector gives its opening its own outline."""
import numpy as np
import pytest

pytest.importorskip("embreex")

from loadpath import oneshot  # noqa: E402
from loadpath.rimcheck import rims  # noqa: E402


def _wall(back):
    """A 40 x 20 mm wall in the xz plane, its outside at y = 0, with a 12 x 6 mm hole; `back(x)` is its thickness."""
    import trimesh
    from shapely.geometry import Polygon

    x = np.linspace(-20, 20, 161)
    plan = Polygon([(-20, 0), (20, 0)] + [(q, back(q)) for q in x[::-1]])
    wall = trimesh.creation.extrude_polygon(plan, 20).apply_translation([0, 0, -10])
    hole = trimesh.creation.box((12, 30, 6))
    return wall.difference(hole, engine="manifold"), hole


@pytest.mark.parametrize("back, ok", [(lambda x: 1.6, True), (lambda x: 1.6 if x < 0 else 2.4, True), (lambda x: 1.8 + 0.6 * np.sin(1.3 * x), False)])
def test_a_step_is_clean_and_a_wandering_edge_is_not(back, ok):
    part, hole = _wall(back)
    r = rims(part, [{"id": "port", "tool": hole, "inward": "+y", "at": 0.0}], skin=1.6)
    assert r["ok"] is ok and bool(r["worst"]["ragged"] == 0) is ok


@pytest.mark.parametrize("lump", [False, True])
def test_a_pocket_with_material_left_low_in_its_side_is_torn(lump):
    import trimesh
    room = trimesh.creation.box((8, 4, 10)).apply_translation([0, 0, -5])
    wall = trimesh.creation.box((20, 12, 16)).apply_translation([0, 0, -8]).difference(room, engine="manifold")
    if lump:
        wall = wall.union(trimesh.creation.box((1, 4.1, 5)).apply_translation([3.6, 0, -6.5]), engine="manifold")
    r = rims(wall, [], [{"id": "snap", "tool": room, "inward": "-z", "at": 0.0}])
    assert r["ok"] is not lump


def test_a_usb_port_is_drawn_round_its_socket_even_where_the_picture_is_square(tmp_path):
    import trimesh
    trimesh.creation.box((8.94, 7.3, 3.16)).export(tmp_path / "usbc.stl")
    port = {"id": "port", "face": "-y", "centre": [0, -20, 0], "size": [11.8, 4.9], "sigma": 0.2}
    oneshot._plugs({"components": [{"id": "usbc", "shape": "usbc.stl", "alignTo": {"opening": "port", "face": "-y"}}]}, str(tmp_path), [port])
    gap = (4.9 - 3.16) / 2
    assert np.allclose(port["size"], [8.94 + 2 * gap, 4.9], atol=0.02) and "box" in port["follows"]["from"]
    tool = oneshot._prism(port, 1.6, None, 0.0)
    a, b = port["size"]
    assert abs(tool.volume / np.ptp(tool.bounds[:, 1]) - (a * b - (1 - np.pi / 4) * b * b)) < 0.1             # round ends, not corners


def test_a_window_is_its_glass(tmp_path):
    """An opening the picture gives smaller than the part standing in it takes that part's outline, corners and all, and the fit's gap;
    one with room to spare round its part stays as read."""
    import trimesh
    from shapely.geometry import box

    from loadpath.oneshot import _shown

    glass = trimesh.creation.extrude_polygon(box(-20, -15, 20, 15).difference(box(18, 13, 21, 16)), 1.8)
    glass.export(tmp_path / "glass.stl")
    brief = {"skin": 1.2, "material": "petg", "process": "fdm",
             "components": [{"id": "glass", "shape": "glass.stl", "mass": 0.01, "alignTo": {"opening": "window", "face": "+z", "recess": 0.0}}]}
    read = {"id": "window", "face": "+z", "centre": [0, 0, 12.0], "size": [39.6, 28.7], "sigma": 0.2}
    tight, loose = dict(read), {**read, "size": [44.0, 34.0]}
    _shown(brief, str(tmp_path), [tight])
    _shown(brief, str(tmp_path), [loose])
    gap = tight["follows"]["gapMm"]
    assert 0.1 <= gap <= 0.5 and np.allclose(tight["size"], [40 + 2 * gap, 30 + 2 * gap], atol=0.02)
    from shapely.geometry import Polygon
    assert not Polygon(tight["outline"]).contains(box(19, 14, 19.5, 14.5)), "the glass's cut corner is lost"
    assert "follows" not in loose and loose["size"] == [44.0, 34.0]


@pytest.mark.parametrize("round_", [1.0, 0.5])
def test_a_deep_holes_lining_has_to_go_all_the_way_round(round_):
    """A hole drawn 3 mm deep in a 1.2 mm wall. Half its lining gone ends in clean steps, and is still not the hole that was drawn."""
    import trimesh

    from loadpath.surfaceread import _depth, product
    box = lambda lo, hi: trimesh.creation.box(bounds=[lo, hi])
    hole = box([-2, -1, -1], [2, 1, 3])
    solid = box([-10, -10, 0], [10, 10, 12]).difference(hole, engine="manifold")
    lining = box([-3, -2, 0], [-3 + 6 * round_, 2, 3])
    wall = box([-10, -10, 0], [10, 10, 1.2]).union(lining, engine="manifold").difference(hole, engine="manifold")
    assert _depth(solid, hole, 2, 1.0, 0.0, 1.2) == pytest.approx(3.0, abs=1e-3)
    s = product({"base": ({}, wall)}, exterior=solid, openings=[{"id": "button", "tool": hole, "inward": "+z"}], skin=1.2)
    assert [f["where"] for f in s["findings"] if f["where"] == "button"] == ([] if round_ == 1 else ["button"])


def test_a_side_down_a_rounded_wall_is_a_slope_and_a_torn_one_is_not():
    """A puck's pockets run down its rounded floor: their edges fall evenly there, and read 5% ragged. Torn on the way down they are."""
    from loadpath.rimcheck import _wander
    fall = np.r_[np.zeros(40), np.linspace(0, 6, 30) ** 1.5, np.full(40, 15.0)]
    assert _wander(fall, True) == 0.0 and _wander(fall) > 1.0
    torn = fall.copy()
    torn[45:65:4] += 1.5
    assert _wander(torn, True) > 1.0


def test_a_bite_out_of_the_lips_end_is_seen():
    """A puck passed with a 0.5 mm notch between the lip's foot and the wall, half a millimetre past the pocket `rims` walks round."""
    import manifold3d as m3d

    from loadpath.rimcheck import lip_ends
    from loadpath.shapes import trimesh_from_manifold

    def box(lo, hi):
        return m3d.Manifold.cube([b - a for a, b in zip(lo, hi)]).translate(lo)
    half = box([-20, 0, -8], [20, 1.2, 0]) + box([4, -1.8, -1.5], [20, 0.3, 1.6])          # a wall, and a lip from x = 4 on with its foot in it
    end = {"id": "end", "at": [4, 0, 0], "along": [1, 0, 0], "inward": [0, -1, 0], "into": [0, 0, -1]}
    whole, bitten = (lip_ends(trimesh_from_manifold(m), [end])[0] for m in (half, half - box([3, -0.6, -2], [4.8, 0, 0.1])))
    assert whole["ok"] and whole["ragged"] == 0 and not bitten["ok"] and bitten["ragged"] > 0.2, (whole, bitten)
    assert not lip_ends(trimesh_from_manifold(half), [{**end, "at": [-10, 0, 0]}])              # no lip there
