"""Where the parts inside go when no rule says (placement.py, interiorlayout.py): closed cases with the answer
known by hand."""
# ci-group: fitting
import numpy as np
import pytest

m3d = pytest.importorskip("manifold3d")

from loadpath import placement
from loadpath.shapes import MeshShape, trimesh_from_manifold


def _solid(man):
    sh = MeshShape(trimesh_from_manifold(man))
    sh._GRID_CELLS = 240
    return sh


def _box(size, at=(0.0, 0.0, 0.0)):
    return m3d.Manifold.cube(tuple(size), True).translate(tuple(at))


def _place(ext, comps, **kw):
    kw.setdefault("pitch", 1.0)
    r = placement.place(_solid(ext), comps, skin=1.0, **kw)
    assert not r["blocked"], r["blocked"]
    return r["best"]


def test_a_pouch_cell_keeps_more_room_along_its_length_than_through_it():
    """Half the seat's play a side (interiorfits.side_gap). By RSS 0.52 mm along
    the cell and 0.21 through it: it fits a cavity 0.55 mm longer each end, and
    not one 0.45 longer. At the worst sizes, which is what a new layout asks
    for first, 0.65 and 0.30: it fits 0.70 longer each end, and not 0.55."""
    cell = {"id": "cell", "kind": "pouch-cell", "size": [40, 24, 6], "growth": 0.0, "mass": 0.02, "rotate": "none"}
    for seats, fits, tight, sides in (("rss", 43.1, 42.9, [0.52, 0.29, 0.21]), ("worst", 43.4, 43.1, [0.65, 0.40, 0.30])):
        kw = dict(skin=1.0, pitch=0.7, material="pa12", process="sls", seats=seats)
        r = placement.place(_solid(_box((fits, 32, 14))), [cell], **kw)
        assert not r["blocked"], r["blocked"]
        need = r["best"]["components"]["cell"]["clearance"]
        assert need["alongOwnAxes"] == pytest.approx(sides, abs=0.01) and need["need"] == min(need["alongOwnAxes"])
        assert "cell" in placement.place(_solid(_box((tight, 32, 14))), [cell], **kw)["blocked"]


def test_a_part_no_rule_holds_sits_on_a_wall_and_evenly_across():
    # 60 x 40 x 20 outside, so 58 x 38 x 18 inside; the cell is nearest its floor or roof
    lay = _place(_box((60, 40, 20)), [{"id": "slab", "size": [30, 20, 6], "mass": 0.03, "rotate": "none"}],
                 material="pa12", process="sls")
    c = lay["components"]["slab"]
    assert np.allclose(c["centre"][:2], 0.0, atol=0.1)
    seat = 9.0 - 3.0 - abs(c["centre"][2])
    assert 0.15 <= seat < 1.2          # the clearance, within a grid cell
    w = c["why"]["x"]
    assert w["-"]["gap"] == pytest.approx(14.0, abs=0.15) and w["+"]["gap"] == pytest.approx(14.0, abs=0.15)
    assert w["-"]["to"] == "skin" and "evenly" in w["set"]


def test_a_part_shares_its_room_with_what_was_placed_after_it():
    """The first part in is settled again once the others are there: the gap
    to its neighbour and to the wall come out the same."""
    given = {"id": "post", "shape": {"type": "box", "min": [-29, -19, -9], "max": [-9, 19, 9]}, "place": "given"}
    lay = _place(_box((60, 40, 20)), [given, {"id": "cell", "size": [18, 20, 6], "mass": 0.03, "rotate": "none",
                                              "against": "-z"}], margin=0.5)
    w = lay["components"]["cell"]["why"]
    assert w["x"]["-"]["to"] == "post"
    # its room is 38 long; the centre of mass pulls it toward the middle by less than the gap is uneven
    assert w["x"]["-"]["gap"] + w["x"]["+"]["gap"] == pytest.approx(20.0, abs=0.2)
    assert w["x"]["-"]["gap"] <= w["x"]["+"]["gap"] + 0.1 and w["x"]["-"]["gap"] > 5.0
    assert w["z"]["-"]["gap"] == pytest.approx(0.5, abs=0.06) and "as asked" in w["z"]["set"]


def test_a_pouch_cell_keeps_room_to_swell_away_from_where_it_is_held():
    """20 mm of room, a 10 mm cell on the floor, a board against the roof:
    the board keeps the cell's 1 mm of growth and its own clearance off it."""
    cell = {"id": "lipo", "size": [30, 20, 10], "mass": 0.03, "rotate": "none", "against": "-z"}
    board = {"id": "board", "size": [30, 20, 7.5], "mass": 0.01, "rotate": "none", "against": "-z"}
    lay = _place(_box((50, 40, 22)), [cell, board], margin=0.4, pitch=0.5)
    c = lay["components"]
    assert c["lipo"]["growth"] == pytest.approx(1.0) and c["lipo"]["growthShifts"] == [[0.0, 0.0, 1.0]]
    assert c["board"]["bounds"][0][2] - c["lipo"]["bounds"][1][2] >= 1.35
    cell["growth"] = 2.5
    r = placement.place(_solid(_box((50, 40, 22))), [cell, {**board, "size": [48, 38, 7.5]}], skin=1.0, margin=0.4, pitch=0.5)
    assert r["blocked"]                # 10 + 2.5 + 7.5 + clearances is more than 20


def test_a_push_does_not_take_a_part_off_its_opening():
    """A remote's board was asked `against: +z` as well as lined up with a
    window by its LED; the push slid the LED 1.1 mm off the window."""
    ext = _box((60, 40, 20))
    win = _box((3, 8, 6), (30.5, 0, 2))             # drawn just through the 1 mm skin
    comps = [{"id": "board", "size": [30, 20, 2], "mass": 0.01, "rotate": "none", "against": "+z"},
             {"id": "led", "size": [4, 4, 4], "center": [15, 0, 0], "installedOn": "board",
              "alignTo": {"opening": "win", "face": "+x", "recess": 0.4}}]
    lay = _place(ext - win, comps, margin=0.4, openings=[{"id": "win", "shape": _solid(win), "inward": "-x", "depth": 1.2}])
    p = lay["components"]["led"]["port"]
    assert abs(p["offset"]["y"]) < 0.02 and abs(p["offset"]["z"]) < 0.02
    assert p["gapEachSide"] == {"y": pytest.approx(2.0, abs=0.05), "z": pytest.approx(1.0, abs=0.05)}
    assert lay["components"]["led"]["recess"] == pytest.approx(0.4, abs=0.1)
    assert lay["spare"]["sidesCouldComeIn"]["+x"] == 0.0


def test_spare_room_is_what_no_part_needs():
    lay = _place(_box((60, 40, 20)), [{"id": "slab", "size": [30, 20, 17], "mass": 0.03, "rotate": "none"}], margin=0.5,
                 pitch=0.5)
    s = lay["spare"]
    assert s["used"] == pytest.approx(30 * 20 * 17 / (58 * 38 * 18), rel=0.02)
    assert s["sidesCouldComeIn"]["+x"] == pytest.approx(13.5, abs=0.6)
    assert s["sidesCouldComeIn"]["-y"] == pytest.approx(8.5, abs=0.6) and "stoppedByOpening" not in s


def test_spare_room_names_the_opening_a_side_would_cut_into():
    """A door 44 mm long in the floor of a 60 mm box: the ends could come in
    8 mm before they reach it, less than the slab leaves them."""
    door = _box((44, 24, 3), (0, 0, -10.3))
    lay = _place(_box((60, 40, 20)) - door, [{"id": "slab", "size": [30, 20, 15], "mass": 0.03, "rotate": "none"}],
                 margin=0.5, pitch=0.5, openings=[{"id": "door", "shape": _solid(door), "inward": "+z", "depth": 1.2}])
    assert lay["spare"]["sidesCouldComeIn"]["+x"] > 12
    assert lay["spare"]["stoppedByOpening"]["+x"] == {"opening": "door", "at": pytest.approx(8.0, abs=0.6)}


def test_a_beam_keeps_different_layouts():
    r = placement.place(_solid(_box((60, 40, 20))), [{"id": "slab", "size": [30, 20, 6], "mass": 0.03}], skin=1.0, margin=0.5,
                        pitch=1.0)
    a, b = (np.asarray(x["components"]["slab"]["matrix"]) for x in r["layouts"][:2])
    assert np.abs(a - b).max() > 0.4


def test_turns_that_put_the_same_solid_in_the_same_place_are_one():
    """A box a half turn round is the same box; one with a chamfer, a socket off its middle or a hole is not, however small,
    nor one that says something in its own frame (a cable's port, a board's screw holes)."""
    box = _box((30, 16, 6))
    notch = _box((0.3, 20, 0.3)).rotate((0, 45, 0)).translate((15, 0, 3))
    port = _box((2, 6, 2), (15, 0.02, 0))

    def turns(solid, **said):
        g = placement._Group("a", ["a"], {"a": _solid(solid).mesh}, {}, [("a", {"id": "a", "rotate": "any", **said})], [], 0.3)
        return len(g.once([(i, R, None) for i, R in enumerate(placement.rotations("any"))])), g
    n, g = turns(box, against="-z", mount={"side": "+x"})
    assert n == 6
    assert [turns(b)[0] for b in (box - notch, box + port, box - port)] == [24, 24, 24]
    assert turns(_box((8, 8, 8)))[0] == 1
    assert turns(box, ports=[{"id": "p", "at": [15, 0, 0], "direction": "+x"}])[0] == 24
    # what the table does not name, a field added later or a new key of a known one, keeps every turn
    for said in ({"mount": {"type": "holes"}}, {"mount": "holes"}, {"mount": {"side": "+x", "tab": "+y"}}, {"hotFace": "+z"}):
        assert turns(box, **said)[0] == 24
    # room to swell on the side away from its seat is the product's; on a line, the point that lies on it has to be the same
    I, half = np.eye(3), np.diag([-1.0, -1.0, 1.0])
    line = lambda y: {"member": "a", "kind": "under", "fp": np.array([0.0, y, 3.0])}          # noqa: E731
    g.swell = (2, 0.6, np.array([0.0, 0.0, -1.0]))
    assert g.same((I, line(0.0)), (half, line(0.0))) and not g.same((I, line(0.1)), (half, line(-0.1)))
    assert not g.same((I, None), (half, line(0.0)))


def test_a_beam_is_not_filled_with_one_layout_turned_round():
    """Both layouts kept for two slabs used to be the same solids in the same places, one of them the other way round."""
    comps = [{"id": k, "size": s, "mass": 0.03, "rotate": "any"} for k, s in (("a", [30, 16, 6]), ("b", [20, 12, 5]))]
    one, two = placement.place(_solid(_box((60, 40, 20))), comps, skin=1.0, pitch=1.0, margin=0.5)["layouts"][:2]
    assert max(np.abs(np.subtract(one["components"][k]["bounds"], two["components"][k]["bounds"])).max() for k in "ab") > 0.1


def test_a_beam_holds_a_place_in_each_pocket():
    """A wall leaves a wide room and a narrow one. The best few positions all lie in one of them, and settle to one place there:
    the other layout kept is the one in the other room."""
    wall = [("wall", _solid(_box((2, 38, 18), (8, 0, 0))))]
    r = placement.place(_solid(_box((80, 40, 20))), [{"id": "slab", "size": [20, 24, 6], "mass": 0.03, "rotate": "none"}],
                        fixed=wall, skin=1.0, margin=0.5, pitch=1.0)
    x = [np.mean(lay["components"]["slab"]["bounds"], axis=0)[0] for lay in r["layouts"]]
    assert len(x) == 2 and min(x) < 8 < max(x)


def test_a_part_with_less_play_than_a_cell_still_goes_in():
    """0.15 mm of play all round, 0.1 asked, on 0.7 mm cells: the grid cannot
    see it, the exact distances can."""
    lay = _place(_box((40, 30, 20)), [{"id": "slab", "size": [37.7, 27.7, 17.7], "mass": 0.03, "rotate": "none"}],
                 margin=0.1, pitch=0.7)
    lo, hi = (np.asarray(v) for v in lay["components"]["slab"]["bounds"])
    assert np.all(lo >= [-18.9, -13.9, -8.9]) and np.all(hi <= [18.9, 13.9, 8.9])


def test_a_refusal_names_the_part_what_it_meets_and_by_how_much():
    post = {"id": "post", "shape": {"type": "box", "min": [8, -14, -9], "max": [19, 14, 9]}, "place": "given"}
    slab = {"id": "slab", "size": [26.6, 20, 10], "mass": 0.03, "rotate": "none"}
    r = placement.place(_solid(_box((40, 30, 20))), [post, slab], skin=1.0, margin=0.3, pitch=0.7)
    short = r["blocked"]["slab"]["short"]             # 27 mm between the wall and the post, 27.2 needed
    assert {x["against"] for x in short} == {"post", "the skin"} and all(x["part"] == "slab" for x in short)
    assert sum(x["short"] for x in short) == pytest.approx(0.2, abs=0.06)
    assert "short of its 0.3 mm clearance to post" in r["blocked"]["slab"]["reason"]


def test_what_a_part_at_its_opening_carries_is_read_short_there_not_deep_inside():
    """A contact in the roof carries a magnet that a groove round the outside leaves no room for. 3 mm down it is only 0.2 mm short."""
    pad = _box((8.4, 8.4, 3), (0, 0, 9.5))
    ring = _box((40, 40, 1.5), (0, 0, 5.75)) - _box((20, 20, 1.5), (0, 0, 5.75))
    ext = _solid(_box((30, 30, 10.3), (0, 0, 4.85)) - ring - pad)
    comps = [{"id": "contact", "size": [8, 8, 2], "mass": 0.001, "rotate": "none", "alignTo": {"opening": "pad", "face": "+z", "recess": 0.0}},
             {"id": "magnet", "size": [2, 2, 3], "center": [11, 0, -3], "installedOn": "contact"}]
    r = placement.place(ext, comps, skin=1.0, margin=0.3, pitch=0.5, openings=[{"id": "pad", "shape": _solid(pad), "inward": "-z", "depth": 1.2}])
    miss = r["blocked"]["contact"]["short"][0]
    assert miss["part"] == "magnet" and miss["at"][2] > 5.0 and miss["short"] > 1.0


def test_a_light_pipe_goes_all_the_way_into_a_hole_that_just_takes_it():
    """0.02 mm a side, a hair less at the facets: it stopped where it first fitted, short of the outside."""
    import trimesh
    rod = lambda r, lo, hi, n: trimesh.creation.cylinder(r, segment=[[0, 0, lo], [0, 0, hi]], sections=n)
    eye = MeshShape(rod(0.8, -7.0, -4.8, 96))
    ext = MeshShape(trimesh.boolean.difference([trimesh.creation.box((24, 24, 12)), eye.mesh], engine="manifold"))
    light = MeshShape(trimesh.boolean.union([rod(0.78, 0.0, 2.0, 96), trimesh.creation.box((6, 6, 1), trimesh.transformations.translation_matrix([0, 0, 2.5]))],
                                            engine="manifold"))
    comps = [{"id": "light", "shape": light, "mass": 0.001, "rotate": "none", "margin": 0.02, "alignTo": {"opening": "eye", "face": "-z", "recess": 0.0}}]
    placement._faces_exact(eye)
    placement._faces_exact(ext, 2.0)
    r = placement.place(ext, comps, skin=1.0, pitch=0.3, openings=[{"id": "eye", "shape": eye, "inward": "+z", "depth": 1.2}])
    assert not r["blocked"] and r["best"]["components"]["light"]["bounds"][0][2] == pytest.approx(-6.0, abs=0.01)


def test_a_board_short_beside_its_port_is_said_to_be_short_by_what_it_is():
    """0.1 mm too wide for its room, with the corners a step would hit 1 mm on. The socket was read further out than it is asked to sit, and its board into the wall there."""
    port = _box((4, 9, 4), (15, 0, 5))
    notch = _box((3, 3, 20), (15, 15, 5)) + _box((3, 3, 20), (15, -15, 5))
    ext = _solid(_box((30, 30, 10), (0, 0, 5)) - port - notch)
    comps = [{"id": "board", "size": [20, 27.5, 1.5], "mass": 0.01, "rotate": "none"},
             {"id": "usbc", "size": [7, 8, 3], "center": [8.0, 0, 2.3], "installedOn": "board", "alignTo": {"opening": "port", "face": "+x", "recess": 2.0}}]
    r = placement.place(ext, comps, skin=1.0, margin=0.3, pitch=0.5, openings=[{"id": "port", "shape": _solid(port), "inward": "-x", "depth": 1.2}])
    assert max(s["short"] for s in r["blocked"]["board"]["short"]) < 0.12, r["blocked"]


def test_a_part_goes_no_further_out_than_it_is_asked_to_sit():
    """A socket asked 1.9 mm in from its wall went out as far as its hole let it, and its board into the next part's place."""
    hole = _box((9, 6, 4), (0, 15, 5))
    ext = _solid(_box((40, 30, 12), (0, 0, 5)) - hole)
    socket = {"id": "socket", "size": [8, 7, 3], "mass": 0.001, "rotate": "none", "margin": 0.1, "alignTo": {"opening": "port", "face": "+y", "recess": 1.9}}
    for pitch in (0.4, 0.7):
        r = placement.place(ext, [dict(socket)], skin=1.0, margin=0.3, pitch=pitch, openings=[{"id": "port", "shape": _solid(hole), "inward": "-y", "depth": 1.2}])
        assert not r["blocked"] and abs(r["best"]["components"]["socket"]["bounds"][1][1] - 13.1) < 0.03, r["best"]["components"]["socket"]["bounds"]


def test_a_board_looks_out_of_a_second_opening():
    """A USB-C in one wall and a lens 5 mm out through the roof.
    The connector leads the board by 3.5 mm: the port's pocket is 2 deep, and the
    skin behind it (1) and the clearance (0.3) keep the board that far back."""
    port, eye = _box((3, 10, 5), (-19.5, 0, 0)), _box((8, 8, 3), (5, 0, 9.5))
    ext = _solid(_box((40, 30, 20)) - port - eye)
    comps = [{"id": "board", "size": [30, 20, 2], "mass": 0.01, "rotate": "none"},
             {"id": "usbc", "size": [8, 9, 3], "center": [-14.5, 0, 0], "installedOn": "board",
              "alignTo": {"opening": "port", "face": "-x", "recess": 0.3}},
             {"id": "lens", "size": [7, 7, 14], "center": [6.2, 0, 8], "installedOn": "board"}]
    ops = [{"id": "port", "shape": _solid(port), "inward": "+x", "depth": 1.2},
           {"id": "eye", "shape": _solid(eye), "inward": "-z", "depth": 1.2}]
    r = placement.place(ext, comps, skin=1.0, margin=0.3, pitch=0.5, openings=[dict(o) for o in ops])
    assert '"through": ["eye"]' in r["blocked"]["board"]["reason"]
    comps[2]["through"] = ["eye"]
    r = placement.place(ext, comps, skin=1.0, margin=0.3, pitch=0.5, openings=ops)
    assert not r["blocked"], r["blocked"]
    lay = r["best"]
    c = lay["components"]
    assert c["lens"]["bounds"][1][2] == pytest.approx(15.0, abs=0.1) and c["lens"]["beyondExterior"] > 4.5
    assert max(abs(v) for v in c["usbc"]["port"]["offset"].values()) < 0.02
    assert c["usbc"]["recess"] == pytest.approx(0.3, abs=0.1)
    # the same layout given by the designer: what stands out through the opening is not in the wall there either
    M = np.asarray(c["board"]["matrix"])
    given = []
    for q in comps:
        t = M[:3, 3] + np.asarray(q.get("center", (0, 0, 0)), float)
        given.append({k: v for k, v in q.items() if k not in ("alignTo", "rotate", "center", "size")}
                     | {"shape": _solid(_box(q["size"], t)), "place": "given"})
    room = placement.place(ext, given, skin=1.0, margin=0.3, pitch=0.5, openings=ops)["best"]["components"]["lens"]["roomToSkin"]
    assert room == pytest.approx(c["lens"]["roomToSkin"], abs=0.05) and room > 0


def test_a_part_whose_sockets_look_out_is_not_placed_outside():
    """Its openings' outside is room for its sockets, not for the part: one too big for the
    room inside is said not to fit. A Raspberry Pi with seven openings was put beside its case, and nothing warned."""
    port = _box((3, 8, 4), (-19.5, 4, 0))
    ext = _solid(_box((40, 30, 20)) - port)
    board = [{"id": "board", "size": [30, 29, 6], "mass": 0.01, "rotate": "none", "through": ["port"]}]
    r = placement.place(ext, board, skin=1.0, margin=0.3, pitch=1.0,
                        openings=[{"id": "port", "shape": _solid(port), "inward": "+x", "depth": 1.2}])
    assert "board" in r["blocked"]


def test_a_part_goes_where_its_socket_meets_its_hole():
    """Asked only that the hole lie in the box round the part, a computer went 7 mm off the nine holes its sockets belong in."""
    port = _box((3, 8, 4), (-19.5, 8, 5))
    ext = _solid(_box((40, 30, 20)) - port)
    comps = [{"id": "board", "size": [30, 20, 2], "mass": 0.01, "rotate": "none", "through": ["port"]},
             {"id": "socket", "size": [6, 7, 3], "center": [-14, 6, 2.5], "installedOn": "board"}]
    r = placement.place(ext, comps, skin=1.0, margin=0.2, pitch=0.5,
                        openings=[{"id": "port", "shape": _solid(port), "inward": "+x", "depth": 2.0}])
    lo, hi = np.asarray(r["best"]["components"]["socket"]["bounds"])
    assert np.allclose(0.5 * (lo + hi)[1:], [8, 5], atol=0.35) and lo[0] < -18.0


def test_a_recessed_screen_does_not_pull_a_socket_off_its_hole():
    """A computer went 7 mm forward of its holes, its front board out past the case: that brought its screen 5 mm up the window."""
    port, window = _box((3, 8, 4), (-19.5, 0, 4)), _box((30, 22, 3), (0, 0, -9.5))
    ext = _solid(_box((40, 30, 20)) - port - window)
    comps = [{"id": "board", "size": [30, 20, 1], "mass": 0.01, "rotate": "none", "through": ["port", "window"]},
             {"id": "socket", "size": [6, 7, 3], "center": [-14, 0, 2], "installedOn": "board"},
             {"id": "screen", "size": [28, 18, 2], "center": [1, 0, -4], "installedOn": "board"}]
    r = placement.place(ext, comps, skin=1.0, margin=0.2, pitch=0.5,
                        openings=[{"id": "port", "shape": _solid(port), "inward": "+x", "depth": 2.0},
                                  {"id": "window", "shape": _solid(window), "inward": "+z", "depth": 2.0}])
    lo, hi = np.asarray(r["best"]["components"]["socket"]["bounds"])
    assert np.allclose(0.5 * (lo + hi)[1:], [0, 4], atol=0.35)


def test_a_part_stopped_just_short_of_its_room_gets_past_what_stops_it():
    """Uphill alone it stopped at 0.08 mm of the 0.1 it needs, 0.4 mm from where it has 0.26."""
    def room(p):
        return np.maximum(0.08 - np.abs(p[:, 0]), np.minimum(0.06 - 0.5 * (p[:, 0] + 0.1), 0.26)) - 0.1 * np.abs(p[:, 1:]).sum(axis=1)
    t, w = placement._ease(room, np.zeros((1, 3)), np.array([0.01, 0.0, 0.0]), 0.1, np.eye(3), 1.6)
    assert w >= 0.1 and abs(t[0]) < 1.0


def test_a_lens_with_little_room_in_its_round_hole_fits():
    """Read off a swept hole's grid its wall came up to 0.1 mm too near, and a lens with 0.2 mm a side was refused."""
    import trimesh

    from loadpath.shapes import MeshShape
    case = MeshShape(trimesh.creation.box((60, 50, 40)))
    hole = trimesh.creation.cylinder(10.4, 6, sections=256).apply_translation([3, 0, 20])
    o = {"shape": MeshShape(hole), "inward": "-z", "reach": 2.0}
    placement._faces_exact(o["shape"])
    placement._mouth(o, case, np.zeros(3))
    a = np.linspace(0, 2 * np.pi, 180)
    p = np.vstack([np.c_[3 + 10.2 * np.cos(a), 10.2 * np.sin(a), np.full(180, z)] for z in (16.5, 19.0, 19.9)])
    room = placement._through_room({"eye": o}, ["eye"], p, case.sdf(p))
    assert np.allclose(room, 0.2, atol=0.02)


def test_a_row_of_slots_given_as_one_opening_stays_a_row():
    """Read as one, the slot a micron off its hole was taken for the only drawn port, and the others came back closed.
    And the wall between two slots, its corners on both, is the exterior's own, not a cut wall."""
    import trimesh

    from loadpath.placement import _Rim
    from loadpath.shapes import MeshShape, sweep
    from loadpath.spec import drawn_aperture
    slot = lambda y, w: trimesh.creation.box(bounds=[[-1.0, y - w, 3.0 - w], [1.1, y + w, 9.0 + w]])
    case = trimesh.creation.box(bounds=[[0, 0, 0], [20, 41, 12]])
    ys = np.arange(4.0, 38.0, 3.0)
    holes = trimesh.util.concatenate([slot(y, 1.0) for y in ys])
    ext = MeshShape(trimesh.boolean.difference([case, holes], engine="manifold"))
    row = MeshShape(trimesh.util.concatenate([slot(ys[0], 1.004), *(slot(y, 1.0) for y in ys[1:])]))
    cut = drawn_aperture(ext, row, (1.0, 0, 0), 1.2)
    assert cut.mesh.body_count == len(ys)
    assert abs(cut.bounds()[1][0] - 2.3) < 0.01                       # through the skin, all of them
    vents = MeshShape(holes)
    rim = _Rim(ext, 1.0, {"vents": {"shape": vents, "region": sweep(vents, (1.0, 0, 0), 1.2)}})
    beside = np.array([[1.2, ys[3] + 1.5, 6.0]])                      # 1.2 mm behind the wall between two slots
    assert abs(rim.room(beside, ext.sdf(beside))[0] - 0.2) < 0.02
    # what comes off so that a part can slide past them: the beads behind the wall, and none of the wall
    bead, = rim.bead(ext)
    cuts = trimesh.boolean.intersection([bead, ext.mesh], engine="manifold")       # it runs on into the open slots
    assert bead.is_watertight and cuts.bounds[0][0] > 0.97 and bead.volume < 2.5 * cuts.volume
    assert bead.contains([[1.3, ys[3] + 1.2, 6.0]])[0] and not bead.contains([[0.9, ys[3] + 1.5, 6.0]])[0]


def test_a_deep_hole_keeps_its_lining_beside_a_socket_that_takes_its_own():
    import trimesh

    from loadpath.placement import _Rim
    from loadpath.shapes import MeshShape, sweep
    box = lambda lo, hi: trimesh.creation.box(bounds=[lo, hi])
    socket, hole = box([-1, 4, 4], [1.0, 9, 8]), box([-1, 10.5, 4], [3.0, 13, 8])
    ext = MeshShape(trimesh.boolean.difference([box([0, 0, 0], [20, 20, 12]), socket, hole], engine="manifold"))
    ops = {k: {"shape": MeshShape(m), "region": sweep(MeshShape(m), (1.0, 0, 0), 1.2)} for k, m in (("socket", socket), ("hole", hole))}
    rim = _Rim(ext, 1.0, ops)
    lining, own = [1.6, 10.0, 6.0], [1.4, 6.0, 6.0]                   # half a wall from the hole; behind the socket's edge
    bead, = rim.bead(ext)
    assert bead.is_watertight and not bead.contains([lining])[0] and bead.contains([own])[0]
    room = rim.room(np.array([lining, own]), ext.sdf(np.array([lining, own])))
    assert room[0] < -0.4 and room[1] > 0.3


def test_an_opening_over_an_edge_ends_where_it_is_drawn():
    """A vent in the roof that runs 3 mm down the side wall: the sweep through the roof made it 1.7 mm longer there."""
    from loadpath.spec import skin_openings
    import trimesh
    from loadpath.shapes import MeshShape
    from shapely.geometry import box as rect
    solid = trimesh.creation.extrude_polygon(rect(0, 0, 30, 12).buffer(-3).buffer(3), 20)      # long edges rounded, 3 mm
    solid.apply_transform([[1, 0, 0, 0], [0, 0, -1, 20], [0, 1, 0, 0], [0, 0, 0, 1]])
    block = MeshShape(solid)
    L = trimesh.boolean.union([trimesh.creation.box(bounds=[[10, 8, 10], [33, 11, 14]]),
                               trimesh.creation.box(bounds=[[28, 8, 9], [33, 11, 14]])], engine="manifold")
    cut, = skin_openings([{"shape": MeshShape(L), "inward": "-z", "depth": 1.7}], block)
    side, roof = [[29.9, 9.5, 8.0], [28.6, 9.5, 8.0]], [[15, 9.5, 9.0], [25, 9.5, 9.0]]
    assert (cut.exact_sdf(np.array(side)) > 0).all()            # the wall under the vent's end, 1.5 deep, is whole
    assert (cut.exact_sdf(np.array(roof)) < 0).all()            # and it still goes on through the roof
    wall = trimesh.boolean.difference([solid, trimesh.creation.box(bounds=[[1.5, 1.5, 1.5], [28.5, 18.5, 10.5]]), cut.mesh], engine="manifold")
    assert sum(abs(q.volume) > 1e-3 for q in wall.split(only_watertight=False)) == 1           # no slivers cut loose
    plain, = skin_openings([{"shape": {"type": "box", "min": [10, 8, 11], "max": [15, 11, 14]}, "inward": "-z", "depth": 1.7}], block)
    assert abs(plain.bounds()[0][2] - 9.3) < 1e-9


def test_an_opening_over_a_finely_meshed_edge_is_cut_from_few_triangles(monkeypatch):
    """The wall kept beside it was five sweeps of every triangle of the outside there, each trebling them: an Ubo's took over 12 GB."""
    import trimesh

    from loadpath import shapes
    from loadpath.spec import skin_openings
    most, swept = [0], shapes.Sweep._swept
    monkeypatch.setattr(shapes.Sweep, "_swept", lambda self: (lambda m: (most.append(m.num_tri()), m)[1])(swept(self)))
    dome = trimesh.creation.icosphere(subdivisions=5, radius=15.0)                      # 0.5 mm triangles
    vent = shapes.MeshShape(trimesh.creation.box(bounds=[[2, -4, 4], [20, 4, 20]]))
    cut, = skin_openings([{"shape": vent, "inward": "-z", "depth": 1.7}], shapes.MeshShape(dome))
    assert max(most) < 12000
    side = np.array([14.2, 0.0, 3.3])                                                   # the wall under the vent's end stays
    assert cut.exact_sdf(side[None])[0] > 0 and cut.exact_sdf(np.array([[5.0, 0, 3.0]]))[0] < 0


def test_openings_are_read_once_until_their_file_changes(tmp_path):
    import os

    import trimesh

    from loadpath.shapes import MeshShape
    from loadpath.spec import skin_openings
    ext = MeshShape(trimesh.creation.box((20, 20, 20)))
    f = tmp_path / "bead.stl"
    trimesh.creation.box((2, 2, 2)).export(f)
    ops = [{"shape": {"type": "mesh", "path": "bead.stl"}}]
    first, = skin_openings(ops, ext, str(tmp_path))
    assert skin_openings(ops, ext, str(tmp_path))[0] is first
    trimesh.creation.box((4, 2, 2)).export(f)
    os.utime(f, ns=(1, 1))
    assert abs(skin_openings(ops, ext, str(tmp_path))[0].bounds()[1][0] - 2.0) < 1e-6


def test_a_box_is_asked_in_its_six_turns_and_not_in_twenty_four(monkeypatch):
    """Turns with the same cells fit in the same places, and widening the search asks for more of the same positions:
    one search of the grid for each turn that differs."""
    import scipy.fft
    asked, real = [], scipy.fft.irfftn
    monkeypatch.setattr(scipy.fft, "irfftn", lambda *a, **k: asked.append(1) or real(*a, **k))
    tried = []

    def access(*a):
        tried.append(1)
        return len(tried) > 20
    lay = _place(_box((60, 40, 20)), [{"id": "slab", "size": [30, 16, 6], "mass": 0.03, "rotate": "any"}], margin=0.5,
                 access=access)
    # refused by its way in again and again, so asked for more positions twice
    assert len(tried) > 20 and len(asked) <= 6
    assert np.allclose(sorted(np.ptp(lay["components"]["slab"]["bounds"], axis=0)), [6, 16, 30])


def test_the_overlap_of_a_part_with_the_grid_is_counted_at_every_place_it_has():
    rng = np.random.default_rng(0)
    field, part = rng.random((23, 17, 11)) < 0.3, rng.random((5, 8, 11)) < 0.5
    got = placement._Overlap(field).of(part)
    assert got.shape == (19, 10, 1)
    for k in np.ndindex(got.shape):
        want = (field[tuple(slice(i, i + n) for i, n in zip(k, part.shape))] & part).sum()
        assert got[k] == pytest.approx(want, abs=1e-6)


def test_parts_that_split_each_others_room_are_put_in_again():
    """Two blocks 28 mm long in 58 mm of room: the first goes to the middle and leaves 15 mm each side of it, so the
    second had no place and was left out. Put in again each against what is there, both are in with their clearance;
    a third that no room is left for is still named, and the two stay."""
    a, b = ({"id": k, "size": [28, 34, 14], "mass": 0.03, "rotate": "none"} for k in "ab")
    lay = _place(_box((60, 40, 20)), [a, b], margin=0.3)["components"]
    assert abs(lay["a"]["centre"][0] - lay["b"]["centre"][0]) >= 28.3 - 0.03
    r = placement.place(_solid(_box((60, 40, 20))), [a, b, {**a, "id": "c"}], skin=1.0, margin=0.3, pitch=1.0)
    assert len(r["blocked"]) == 1 and len(r["best"]["components"]) == 2


def test_parts_already_in_move_up_for_one_that_is_short_of_room():
    """Three blocks in a row with 0.2 mm to spare in all, the middle one 0.5 mm off where it has to be: none can move
    to its clearance alone, all of them together can."""
    ext = _solid(_box((60, 40, 20)))
    parts, at = {}, {"a": -19.4, "b": 0.5, "c": 19.4}
    for k in at:
        m = trimesh_from_manifold(_box((18.8, 30, 12)))
        parts[k] = placement._Group(k, [k], {k: m}, {k: 0.01}, [(k, {})], [np.eye(3)], 0.35)
        placement._faces_exact(parts[k].shapes()[0])
    placement._faces_exact(ext, 2.0)
    G = placement._Grid(*ext.bounds(), 0.8)
    got = placement._ease_all({k: (np.eye(3), np.array([x, 0.0, 0.0])) for k, x in at.items()}, parts,
                              {k: np.eye(3) for k in at}, dict.fromkeys(at), G, ext, 1.0, {}, [], {})
    x = {k: float(t[0]) for k, (_, t) in got.items()}
    assert x["b"] - x["a"] >= 18.8 + 0.345 and x["c"] - x["b"] >= 18.8 + 0.345
    assert x["a"] - 9.4 >= -29 + 0.345 and x["c"] + 9.4 <= 29 - 0.345


def _through_the_roof(mouth, straight=True, early=0.0):
    """`access` of a box whose roof is open for |x|, |y| < mouth: straight up from under the opening, else sideways first.
    early: how far before the opening the grid says the slide may stop."""
    def access(gid, sdf, bounds, placed):
        lo, hi = bounds
        over = [max(hi[a] - mouth, 0.0) + min(lo[a] + mouth, 0.0) for a in (0, 1)]
        return [{"toward": ("-" if v > 0 else "+") + "xy"[a], "length": abs(v)} for a, v in enumerate(over) if abs(v) > 1e-6] + ["+z"]
    if straight:
        access.straight = lambda gid, pts, sdf, bounds, placed, d, need: bool(
            d[2] > 0.9 and np.abs(pts[:, :2]).max() <= mouth - early - need)
    return access


def test_a_part_under_the_openings_rim_has_to_earn_the_open_side():
    """A hot part at one end of a long box pushes the cell to the far end, under the roof's rim. It came in through
    the opening: there it goes straight in and can be stopped on every side (#196)."""
    hot = {"id": "amp", "size": [6, 16, 3], "mass": 0.01, "rotate": "none", "against": "-x", "watts": 1.0}
    cell = {"id": "cell", "size": [14, 20, 6], "mass": 0.04, "rotate": "none", "maxTemp": 35.0}
    ext = _box((80, 40, 20))
    was = _place(ext, [hot, cell], access=_through_the_roof(18.0, False))["components"]["cell"]["centre"]
    assert was[0] > 25.0
    now = _place(ext, [hot, cell], access=_through_the_roof(18.0))["components"]["cell"]["centre"]
    assert abs(now[0]) + 7.0 <= 18.0 and abs(now[2]) > 5.0       # in the clear of the opening, still on a wall
    # the grid may stop the slide the better part of a cell too soon: a change to how openings are cut moved it by 0.2 mm,
    # and the speaker's cell was back under the rim
    soon = _place(ext, [hot, cell], access=_through_the_roof(18.0, early=1.2))["components"]["cell"]["centre"]
    assert abs(soon[0]) + 7.0 <= 16.8
    # 1 W in the search's 0.1 W/mK is 13 K at the far end and 20 K here: a limit only the far end keeps is worth the slide
    cell = {**cell, "maxTemp": 41.0}
    kept = _place(ext, [hot, cell], access=_through_the_roof(18.0))["components"]["cell"]["centre"]
    assert kept[0] > 25.0


def _one_by_one_fails(monkeypatch):
    """The parts are not to be put in again one after another: the tries `_search_again` makes fail the test."""
    def again(*a, **k):
        raise AssertionError("put in again one after another")
    monkeypatch.setattr(placement, "_search_again", again)


def _pair(**kw):
    """Two blocks 28 mm long for 58 mm of room: one after another the first splits the room."""
    return [{"id": k, "size": [28, 34, 14], "mass": 0.03, "rotate": "none", **(kw.get(k) or {})} for k in "ab"]


def test_parts_that_split_each_others_room_are_fitted_at_once(monkeypatch):
    """The two blocks go in together, one of them against the side it is asked to be on and the other near it, with the
    clearance both keep; no try one after another is needed."""
    _one_by_one_fails(monkeypatch)
    lay = _place(_box((60, 40, 20)), _pair(a={"against": "+z"}, b={"near": ["a"]}), margin=0.3)["components"]
    assert abs(lay["a"]["centre"][0] - lay["b"]["centre"][0]) >= 28.3 - 2e-3
    assert lay["a"]["centre"][2] == pytest.approx(9.0 - 0.3 - 7.0, abs=0.03)
    for c in lay.values():
        assert np.all(np.abs(c["centre"]) + [14, 17, 7] <= np.array([29, 19, 9]) - 0.3 + 2e-3)


def test_what_stands_in_the_form_is_kept_off_when_all_are_fitted_at_once(monkeypatch):
    """The same two beside a bar along one wall of a deeper form: both keep their clearance off it too, with `near` asked."""
    _one_by_one_fails(monkeypatch)
    bar = _solid(_box((58, 5, 18), (0, 19.5, 0)))
    lay = _place(_box((60, 46, 20)), _pair(b={"near": ["a"]}), margin=0.3, fixed=[("bar", bar)])["components"]
    assert abs(lay["a"]["centre"][0] - lay["b"]["centre"][0]) >= 28.3 - 2e-3
    for c in lay.values():
        assert c["centre"][1] + 17.0 <= 17.0 - 0.3 + 2e-3 and c["centre"][1] - 17.0 >= -22.0 + 0.3 - 2e-3


def test_a_layout_found_at_once_still_has_to_be_reached(monkeypatch):
    """Where one of the blocks can get only to the right half, no layout with it on the left is taken, and where it can get
    nowhere the tries one after another have the last word."""
    seen = []
    monkeypatch.setattr(placement, "_search_again", lambda fill, order, states, blocked, *a, **k: seen.append(1) or (states, blocked))

    def right(gid, sdf, bounds, placed):
        return gid != "b" or bounds[0][0] > 0.0
    lay = _place(_box((60, 40, 20)), _pair(), margin=0.3, access=right)["components"]
    assert lay["b"]["centre"][0] > 14.0 and lay["a"]["centre"][0] < -14.0 and not seen
    r = placement.place(_solid(_box((60, 40, 20))), _pair(), skin=1.0, margin=0.3, pitch=1.0,
                        access=lambda gid, sdf, bounds, placed: not placed)
    assert list(r["blocked"]) and seen == [1]


def test_what_a_rule_holds_stays_where_it_is_when_the_rest_are_fitted_at_once():
    """`jointfit.layouts`: a block held in the middle leaves two their place each side of it and a third none, and three
    blocks end to end in room for two have no layout at all."""
    from loadpath import jointfit
    form = trimesh_from_manifold(_box((62, 40, 20)))
    ext = MeshShape(form)
    V = np.asarray(form.vertices)

    def ask(sizes, held):
        gs = []
        for i, s in enumerate(sizes):
            k = f"p{i}"
            gs.append(placement._Group(k, [k], {k: trimesh_from_manifold(_box(s))}, {k: 0.01}, [(k, {})], placement._R24, 0.3))
        got = []
        jointfit.layouts(gs, held, [], [], lambda p: -(ext.sdf(p) + 1.0), 1.0, [], V, np.zeros(3), 20.0, lambda: 20.0,
                         lambda poses: got.append(poses) or True)
        return got[0] if got else None
    at = {"p0": (np.eye(3), np.array([1.0, 0.0, 0.0]), np.zeros(3))}
    got = ask([(10, 34, 16), (20, 34, 16), (22, 34, 16)], at)
    assert np.allclose(got["p0"][1], [1.0, 0.0, 0.0])
    x = {k: float(t[0]) for k, (_, t) in got.items()}
    assert (x["p1"] - 1.0) * (x["p2"] - 1.0) < 0 and abs(x["p1"] - 1.0) >= 15.3 - 0.02 and abs(x["p2"] - 1.0) >= 16.3 - 0.02
    assert ask([(28, 34, 16)] * 3, {}) is None


def _cell_beside_motor(x, pitch):
    """A cell that asks for 1.8 mm and a motor that asks for 0.5 under one roof, 4 mm rounded: what the layout says of each."""
    comps = [{"id": "cell", "size": [22, 16, 4], "against": "+z", "margin": 1.8, "rotate": "none", "mass": 0.006},
             {"id": "motor", "size": [6, 6, 6], "against": "+z", "near": ["cell"], "margin": 0.5, "rotate": "none", "mass": 0.001}]
    return _place(m3d.Manifold.batch_hull([m3d.Manifold.sphere(4, 40).translate((a * x, 9 * b, 4 * c)) for a in (-1, 1)
                                           for b in (-1, 1) for c in (-1, 1)]), comps, pitch=pitch)["components"]


def test_each_part_keeps_the_clearance_it_asked_for_whichever_went_in_first():
    """The cell goes in first; the motor was put 0.99 mm from it, its own 0.5 kept."""
    lay = _cell_beside_motor(16, 0.7)
    assert lay["motor"]["roomToParts"]["cell"] >= 1.79, lay["motor"]["roomToParts"]


def test_a_part_is_moved_only_the_way_that_makes_room():
    t, w = placement._ease(lambda p: p[:, 2], np.zeros((1, 3)), np.zeros(3), 0.3, np.eye(3), 1.0)
    assert w >= 0.3 and np.abs(t[:2]).max() < 1e-6, t


def test_a_part_against_a_side_is_not_left_short_of_its_clearance_there():
    """Pushed up on distances read between a grid's nodes the cell came to 1.76 mm off the roof, and the way down was shut to it."""
    lay = _cell_beside_motor(15.5, 0.7)
    assert lay["cell"]["roomToSkin"] >= 1.79 and lay["motor"]["roomToSkin"] >= 0.49, lay["cell"]["roomToSkin"]


def test_a_part_keeps_out_of_the_way_of_a_boards_screws():
    """Two nuts under a board, screws from below: the cell under it goes between their posts, not over one, whether the board
    is placed or stands where it was drawn."""
    from loadpath.shells import screw_ways
    plate = _box((50, 20, 2), (0, 0, 7))
    for x in (-5.0, 21.0):
        plate -= m3d.Manifold.cylinder(4.0, 0.9, 0.9, 32).translate((x, 0.0, 5.0))
    ext, board = _solid(_box((60, 28, 18), (0, 0, 5))), trimesh_from_manifold(plate)
    parts = [{"id": "board", "shape": MeshShape(board), "rotate": "none", "margin": 0.2, "against": "+z"},
             {"id": "cell", "size": [18.0, 16.0, 4.0], "rotate": "none", "against": "-z", "margin": 0.2}]
    ways = screw_ways(board, {"from": "-z", "size": "M2"}, ext, 1.0)
    def gap(c):
        """mm from the cell to the nearest screw's post."""
        M, (lo, hi) = np.asarray(c["board"]["matrix"]), np.asarray(c["cell"]["bounds"])
        posts = [q for h in ways(M[:3, :3], M[:3, 3]) for q in h]
        assert len(posts) == 2
        return min(np.linalg.norm(np.maximum(np.maximum(lo - a, a - hi), 0.0)[:2]) - r for a, _b, r in posts)
    for place in ("auto", "given"):
        parts[0]["place"] = place
        found = [placement.place(ext, parts, skin=1.0, pitch=0.6, screws=s)["best"]["components"]
                 for s in (None, ({"board": ways}, 0.5))]
        if place == "given":
            for c in found:
                c["board"] = {"matrix": np.eye(4)}
        assert gap(found[0]) < 0.45 and gap(found[1]) > 0.479, place
