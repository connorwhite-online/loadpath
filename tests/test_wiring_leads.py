# ci-group: seats
"""Leads closer to what they pass than plugroom's grid can tell (loadpath/passage.py), on slots and bores of known width."""
import numpy as np
import pytest

from test_interior import box, tm

from loadpath import plugroom
from loadpath.interior import _Reading

pytest.importorskip("trimesh")
pytest.importorskip("igl")

MADE = 0.3          # PA12 by SLS: each wall of a slot may stand this much nearer, so a slot g wide is g - 0.6 at the worst


def two_rooms(hole, wires, **more):
    """A 24 x 16 x 10 box with a 2 mm wall across its middle (x 11 to 13) less `hole`; a 3 mm block in each half."""
    shell = box((24, 16, 10), (0, 0, 0)) - box((9, 12, 6), (2, 2, 2)) - box((9, 12, 6), (13, 2, 2)) - hole
    return {"exterior": tm(box((24, 16, 10), (0, 0, 0))),
            "parts": [{"id": "case", "shape": tm(shell), "process": "sls", "material": "pa12"}],
            "components": [{"id": "a", "shape": tm(box((3, 3, 3), (3.5, 6.5, 2))), "mass": 0.001},
                           {"id": "b", "shape": tm(box((3, 3, 3), (17.5, 6.5, 2))), "mass": 0.001}], "wires": wires, **more}


def lead(p, name="lead"):
    from loadpath.interiorstandard import _wires
    r = _Reading(p, None)
    return next(q for q in plugroom.rows(r, _wires(r)) if q["subject"] == name)


def wire(w, R=None, **more):
    return {"id": "lead", "from": "a", "to": "b", "diameter": w, "minBendRadius": R or 1.0, **more}


def slot(g, turn=0.0, at=0.07):
    """A slot g high and 4 wide through the wall, off the grid by `at` and turned about the way through."""
    return box((4, 4, g), (-2, -2, -g / 2)).rotate((turn, 0, 0)).translate((12, 8 + at, 5 + at))


@pytest.mark.parametrize("turn", [0, 17, 45])
@pytest.mark.parametrize("more, verdict", [(0.05, "pass"), (-0.05, "fail")])
def test_a_slot_a_quarter_of_a_cell_off_the_leads_width_is_settled(turn, more, verdict):
    q = lead(two_rooms(slot(0.4 + 2 * MADE + more, turn), [wire(0.4)]))
    assert q["verdict"] == verdict, q["why"]
    if verdict == "fail":
        assert 0.35 - 0.01 <= q["value"] <= 0.35 + 0.05, q["why"]           # never said to be less than it is
        assert "the widest that could at the worst sizes" in q["why"] and "as drawn" in q["why"]
    else:
        assert q["margin"] <= 0.05


def test_a_lead_thinner_than_the_grid_is_settled_both_ways():
    for more, verdict in ((0.06, "pass"), (-0.04, "fail")):
        q = lead(two_rooms(slot(0.12 + 2 * MADE + more), [wire(0.12)]))
        assert q["verdict"] == verdict and "0.12 mm of wire" in q["why"], q["why"]


@pytest.mark.parametrize("more, verdict", [(0.1, "pass"), (-0.05, "fail")])
def test_a_round_hole_is_read_as_wide_as_it_is(more, verdict):
    import manifold3d as m3
    d = 1.0 + 2 * MADE + more
    hole = m3.Manifold.cylinder(4, d / 2, d / 2, 96).rotate((0, 90, 0)).translate((10, 8.03, 5.09))
    q = lead(two_rooms(hole, [wire(1.0)]))
    assert q["verdict"] == verdict, q["why"]


def test_a_lead_with_room_all_the_way_is_not_looked_at_twice():
    q = lead(two_rooms(slot(3.0), [wire(0.4)]))
    assert q["verdict"] == "pass" and "margin" not in q


def test_behind_a_display_in_its_window_is_inside():
    """`exterior` has the window as a pocket 2 deep; the display fills 1 of it, and its flat starts in the rest."""
    case = box((30, 20, 10), (0, 0, 0)) - box((26, 16, 6), (2, 2, 2)) - box((20, 12, 4), (5, 4, 7))
    flat = {"id": "lead", "from": {"component": "screen", "at": [15, 5.5, 8.5], "direction": "-y"}, "diameter": 0.12, "minBendRadius": 0.7,
            "to": {"component": "board", "at": [15, 8, 3.6], "direction": "-y"}}
    p = {"exterior": tm(box((30, 20, 10), (0, 0, 0)) - box((20, 12, 2), (5, 4, 8))),
         "parts": [{"id": "case", "shape": tm(case), "process": "sls", "material": "pa12"}],
         "components": [{"id": "screen", "shape": tm(box((19.7, 11.7, 1), (5.15, 4.15, 9))), "mass": 0.003, "external": True},
                        {"id": "board", "shape": tm(box((20, 8, 1), (5, 8, 2))), "mass": 0.003}], "wires": [flat]}
    assert lead(p)["verdict"] == "pass"
    p["components"] = p["components"][1:]                   # with no display in it, the pocket is outside
    flat["from"] = {"component": "board", "at": [15, 5.5, 8.5], "direction": "-y"}
    r = _Reading(p, None)
    assert plugroom._Space(r, 0.4, []).behind is None


@pytest.mark.parametrize("gap, verdict", [(1.0, "fail"), (5.0, "pass")])
def test_a_flat_cable_thinner_than_two_cells_is_settled_where_it_leaves_its_socket(gap, verdict):
    """0.3 mm of flat cable that bends no tighter than 3 mm, out of a socket with a wall `gap` in front of it."""
    from test_plugroom import open_box, read
    q = read(open_box(wall=box((1.5, 46, 14), (40 + gap, 2, 2)), mates={"family": "ffc", "toward": "-x"}))["J1: its cable bends away"]
    assert q["verdict"] == verdict and q["value"] == pytest.approx(3.0), q["why"]


def test_a_tool_stopped_by_a_roof_does_not_matter_when_the_plug_rides_in():
    """A U.FL under a roof of the base: its tool comes from above, so it goes on before the board goes in."""
    from test_plugroom import OUT, read
    base = (box((80, 50, 20), (0, 0, 0)) - box((76, 46, 16), (2, 2, 2))) - box((4, 46, 16), (-1, 2, 2))      # open at -x only
    m = {"family": "u.fl", "toward": "-z", "leaves": "-x", "cable": 1.13}
    got = read({"exterior": tm(box((80, 50, 20), (0, 0, 0))), "parts": [{"id": "base", "shape": tm(base), "process": "sls", "material": "pa12"}],
                "components": [{"id": "board", "shape": tm(box((30, 20, 1.6), (30, 15, 2 + OUT + 0.3))), "mass": 0.005},
                               {"id": "J1", "shape": tm(box((3, 3, 1.25), (40, 24, 3.9 + OUT))), "installedOn": "board", "mates": m}]})
    q = got["J1: fingers on its plug"]
    assert q["verdict"] == "unmeasured" and "goes on before that" in q["why"], q       # how long its cable is was not said


def test_the_lever_opens_away_from_the_board_whatever_else_stands_on_it():
    """A tall part on the board puts the middle of the whole above a low socket: its lever still opens upward."""
    from test_plugroom import open_box, read
    p = open_box(mates={"family": "ffc", "toward": "-x"}, tall=30)
    p["components"][0]["shape"] = tm(box((30, 20, 1.6), (10, 15, 2)) + box((4, 4, 24), (11, 16, 3)))
    q = read(p)["J1: a finger on its lever"]
    assert q["verdict"] == "pass", q["why"]


def test_a_lead_between_two_bodies_of_one_stack_is_read_when_its_ends_are_given():
    """A board on a board moves as one with it; the flat between them still has to get round."""
    flat = {"id": "lead", "from": {"component": "b", "at": [14, 8, 6.6], "direction": "+x"}, "diameter": 0.3, "minBendRadius": 1.0,
            "to": {"component": "a", "at": [14, 8, 3.2], "direction": "+x"}}
    for wall, verdict in ((20.0, "pass"), (15.2, "fail")):
        case = box((24, 16, 10), (0, 0, 0)) - box((wall - 2, 12, 6), (2, 2, 2))
        p = {"exterior": tm(box((24, 16, 10), (0, 0, 0))), "parts": [{"id": "case", "shape": tm(case), "process": "sls", "material": "pa12"}],
             "components": [{"id": "a", "shape": tm(box((10, 8, 1), (4, 4, 2.6))), "mass": 0.001},
                            {"id": "b", "shape": tm(box((10, 8, 1), (4, 4, 6))), "mass": 0.001, "installedOn": "a"}], "wires": [flat]}
        assert lead(p)["verdict"] == verdict
        assert lead({**p, "wires": [{**flat, "from": "b"}]})["verdict"] == "info"


def test_a_lever_no_finger_reaches_between_two_boards_is_opened_while_they_are_apart():
    from test_plugroom import open_box, read
    p = open_box(mates={"family": "ffc", "toward": "-x"}, tall=30)
    p["components"][0] |= {"installedOn": "main", "joint": "plug"}
    p["components"].append({"id": "main", "shape": tm(box((60, 20, 1.6), (10, 15, 13))), "mass": 0.02})
    q = read(p)["J1: a finger on its lever"]
    assert q["verdict"] == "unmeasured" and "with board on main; off it, a large finger reaches it" in q["why"], q["why"]
    p["components"][0].pop("joint")                         # not said to come apart
    assert read(p)["J1: a finger on its lever"]["verdict"] == "fail"
