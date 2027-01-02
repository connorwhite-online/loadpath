# ci-group: seats
"""loadpath.plugroom on boxes whose gaps, shafts and bends are known in closed form."""
import math

import numpy as np
import pytest

from test_interior import box, tm

from loadpath import plugroom
from loadpath.interior import _Reading

pytest.importorskip("trimesh")

# PA12 by SLS is +-0.3 mm and a bought part +-0.2: a made face may stand 0.5 nearer than drawn
OUT = 0.5


def open_box(wall=None, tall=16, lid=None, comps=(), wires=(), mates=None, **more):
    """A 80 x 50 tray `tall` high with 2 mm walls. A 30 x 20 x 1.6 board on its floor at (10, 15, 2); on its +x edge
    a 6 x 8 x 5 socket whose mouth is at x = 40, at y 21 to 29 and z 3.6 to 8.6."""
    base = box((80, 50, tall), (0, 0, 0)) - box((76, 46, tall), (2, 2, 2))
    if wall is not None:
        base += wall
    parts = [{"id": "base", "shape": tm(base), "process": "sls", "material": "pa12"}]
    if lid is not None:
        parts.append({"id": "lid", "shape": tm(lid), "process": "sls", "material": "pa12", "held": "snap"})
    m = {"toward": "-x", "size": [6, 8, 5], "travel": 4, "cable": 2} if mates is None else mates
    return {"exterior": tm(box((80, 50, tall + 2), (0, 0, 0))), "parts": parts, "wires": list(wires),
            "components": [{"id": "board", "shape": tm(box((30, 20, 1.6), (10, 15, 2))), "mass": 0.005},
                           {"id": "J1", "shape": tm(box((6, 8, 5), (34, 21, 3.6))), "installedOn": "board", "mates": m},
                           *comps], **more}


def read(p):
    from loadpath.interiorstandard import _wires
    r = _Reading(p, None)
    return {q["subject"]: q for q in plugroom.rows(r, _wires(r))}


def test_a_plug_with_room_passes_every_question():
    got = read(open_box())
    assert {k: q["verdict"] for k, q in got.items()} == {
        "J1: its plug in place": "pass", "J1: its plug goes on and off": "pass", "J1: fingers on its plug": "warn",
        "J1: its cable bends away": "pass"}
    # 21 mm of tray on each side of an 8 mm plug: no large finger, but a small one
    assert got["J1: fingers on its plug"]["value"] == 16
    assert all(q["fit"] == "room" and q["part"] == "J1" and q["case"] == "worst" for q in got.values())


@pytest.mark.parametrize("gap, verdict", [(1.0, "fail"), (6 + OUT - 0.1, "fail"), (6 + OUT + 0.1, "pass")])
def test_a_rib_in_front_of_a_socket_is_read_at_the_worst_size(gap, verdict):
    q = read(open_box(wall=box((1.5, 20, 12), (40 + gap, 15, 2))))["J1: its plug in place"]
    assert q["verdict"] == verdict and (verdict == "pass" or "base" in q["why"])


def shut_in(gap):
    """A wall `gap` mm in front of the mouth, and a roof over the board and its plug that is part of the base."""
    return box((1.5, 46, 14), (40 + gap, 2, 2)) + box((38 + gap, 46, 1.5), (2, 2, 14))


@pytest.mark.parametrize("gap, verdict", [(8, "fail"), (10 + OUT + 0.1, "pass")])
def test_a_plug_that_fits_but_cannot_be_pulled(gap, verdict):
    p = open_box(wall=shut_in(gap))
    # the roofed bay is open toward -y, which is how the board gets in
    p["parts"][0]["shape"] = tm(box((80, 50, 16), (0, 0, 0)) - box((76, 46, 16), (2, 2, 2)) + shut_in(gap)
                                - box((38 + gap - 2, 4, 11.9), (2, -1, 2.05)))
    got = read(p)
    assert got["J1: its plug in place"]["verdict"] == "pass"
    q = got["J1: its plug goes on and off"]
    if gap < 10:
        # it goes on outside and rides in, if its cable reaches: nobody says how long that is
        assert q["verdict"] == "unmeasured" and "length" in q["why"]
    else:
        assert q["verdict"] == verdict


def test_a_plug_that_goes_on_outside_needs_a_way_in_with_it_on():
    # the board slides in along x through a slot in the wall too low for the plug
    base = box((80, 50, 16), (0, 0, 0)) - box((76, 46, 12), (2, 2, 2))
    base -= box((6, 24, 1.6 + 5.8), (-1, 13, 1.8))
    base += box((1.5, 46, 12), (48, 2, 2))
    p = open_box(mates={"toward": "-x", "size": [6, 8, 9], "at": [40, 25, 8.5], "travel": 4, "cable": 2})
    p["parts"][0]["shape"] = tm(base)
    got = read(p)
    assert got["J1: its plug in place"]["verdict"] == "pass"
    q = got["J1: its plug goes on and off"]
    assert q["verdict"] == "fail" and "with the plug already on" in q["why"]


def test_what_can_go_in_later_does_not_stop_a_plug():
    cell = {"id": "cell", "shape": tm(box((10, 20, 6), (48, 15, 2))), "kind": "can-cell"}
    got = read(open_box(comps=[cell]))
    assert got["J1: its plug goes on and off"]["verdict"] == "pass"
    fixed = read(open_box(wall=box((10, 20, 6), (48, 15, 2))))
    assert fixed["J1: its plug goes on and off"]["verdict"] == "unmeasured"


@pytest.mark.parametrize("room, value, verdict", [(24, 23, "pass"), (18, 16, "warn"), (6, 2, "warn"), (1, None, "unmeasured")])
def test_fingers_need_their_breadth_on_both_sides_of_a_plug(room, value, verdict):
    # a well round the plug, `room` mm from it on the four sides, deep enough to need reaching into
    base = box((120, 120, 40), (-20, -35, 0)) - box((30 + 60, 8 + 2 * room, 40), (10, 21 - room, 2))
    base -= box((31, 20.6, 40), (9.5, 14.7, 2))
    base += box((30, 8 + 2 * room, 38), (46 + max(room, 5) + 0.6, 21 - room, 2))
    p = open_box(mates={"toward": "-x", "size": [6, 8, 5], "travel": 4, "cable": 2})
    p["parts"][0]["shape"], p["exterior"] = tm(base), tm(box((120, 120, 42), (-20, -35, 0)))
    p["components"][1]["shape"] = tm(box((6, 8, 5), (34, 21, 3.6)))
    q = read(p)["J1: fingers on its plug"]
    assert (q["value"], q["verdict"]) == (value, verdict)
    if room == 1:                                           # it could go on outside, if its cable reaches
        assert "length" in q["why"]


def test_a_plug_boxed_in_on_its_own_board_has_no_room_for_fingers():
    fence = tm(box((18, 11.2, 7.2), (40.1, 19.4, 2.2)) - box((20, 9.2, 6.2), (39, 20.4, 3)))           # a sleeve, 0.6 mm round it
    q = read(open_box(tall=30, comps=[{"id": "can", "shape": fence, "installedOn": "board"}]))["J1: fingers on its plug"]
    assert q["verdict"] == "fail"


def test_a_plug_too_tight_for_fingers_goes_on_first_when_its_other_end_comes_later():
    base = box((120, 120, 40), (-20, -35, 0)) - box((90, 10, 40), (10, 20, 2)) - box((31, 20.6, 40), (9.5, 14.7, 2))
    p = open_box(comps=[{**CELL, "shape": tm(box((14, 8, 8), (60, 21, 2)))}], wires=[{**lead(2.0), "from": "J1", "to": "cell"}])
    p["parts"][0]["shape"], p["exterior"] = tm(base), tm(box((120, 120, 42), (-20, -35, 0)))
    r = _Reading(p, None)
    r.order = ["board", "cell"]
    q = {x["subject"]: x for x in plugroom.rows(r, [("lead", "J1", "cell", 2.0, None)])}["J1: fingers on its plug"]
    assert q["verdict"] != "fail" and "cell comes later" in q["why"]


@pytest.mark.parametrize("gap, verdict", [(3.0, "fail"), (14.0, "pass")])
def test_a_cable_needs_its_bend_behind_the_plug(gap, verdict):
    # 4 mm of cable bends at 12 mm: a wall right behind the plug leaves it nowhere to go
    p = open_box(wall=box((1.5, 46, 14), (46 + gap, 2, 2)), mates={"toward": "-x", "size": [6, 8, 5], "travel": 0.1, "cable": 4,
                                                                "minBendRadius": 10}, tall=30)
    p["components"][1]["mates"]["at"] = [40, 25, 6.1]
    assert read(p)["J1: its cable bends away"]["verdict"] == verdict


def lead(R, **more):
    return {"id": "lead", "from": "cell", "to": "board", "diameter": 2.0, "minBendRadius": R, **more}


CELL = {"id": "cell", "shape": tm(box((14, 20, 8), (60, 15, 2))), "kind": "can-cell"}


# round a square corner of a passage with f mm of play a centre line bends at f / (1 - cos 45) x cos 45 at most:
# 2 mm of wire in 4 mm of passage, 0.3 mm out each side, has 1.4 and so 3.4 (6.7 were the corner itself rounded)
def dogleg(w):
    """A wall between board and cell with a passage `w` wide that turns square twice."""
    return (box((w + 4, 46, 14), (47, 2, 2)) - box((w + 3, w, w), (46, 10, 4)) - box((w, 10 + w, w), (49, 10, 4))
            - box((w + 4, w, w), (49, 20, 4)))


@pytest.mark.parametrize("w, R, verdict", [(4.0, 1.0, "pass"), (4.0, 16.0, "fail"), (1.4, 1.0, "fail"), (2.6, 1.0, "pass or undecided")])
def test_a_lead_needs_a_passage_as_wide_as_itself_that_bends_no_tighter_than_it_may(w, R, verdict):
    q = read(open_box(wall=dogleg(w), lid=box((80, 50, 2), (0, 0, 16)), comps=[CELL], wires=[lead(R)]))["lead"]
    if w == 2.6:                                            # exactly its width once printed: never a fail
        assert q["verdict"] in ("pass", "unmeasured")
        return
    assert q["verdict"] == verdict
    if R == 16.0:
        assert "tighter" in q["why"]
    if w == 1.4:                                            # said as drawn, less the grid's cell or two
        assert 0.8 <= q["value"] <= 1.41 and "as drawn" in q["why"]


def test_a_lead_across_the_lip_is_caught():
    wall = box((2, 46, 14), (48, 2, 2)) - box((4, 6, 5), (47, 20, 11))       # a notch at the top of a partition
    comps, wires = [CELL], [lead(3.0)]
    flat, lip = box((80, 50, 2), (0, 0, 16)), box((2, 5.4, 4.6), (48, 20.3, 11.4))
    assert read(open_box(wall=wall, lid=flat, comps=comps, wires=wires))["lead"]["verdict"] == "pass"
    q = read(open_box(wall=wall, lid=flat + lip, comps=comps, wires=wires))["lead"]
    assert q["verdict"] == "fail"


def test_a_lead_through_a_hole_in_what_closes_last_is_caught():
    wall = box((2, 46, 14), (48, 2, 2)) - box((4, 6, 15), (47, 20, 6))
    fence = box((2, 5.4, 12), (48, 20.3, 6.2)) - box((4, 4, 4), (47, 21, 8))
    q = read(open_box(wall=wall, lid=box((80, 50, 2), (0, 0, 16)) + fence, comps=[CELL], wires=[lead(2.0)]))["lead"]
    assert q["verdict"] == "fail" and "caught" in q["why"]


def test_a_lead_too_short_for_its_way_fails():
    ask = lambda L: read(open_box(lid=box((80, 50, 2), (0, 0, 16)), comps=[CELL], wires=[lead(2.0, length=L)]))["lead"]  # noqa: E731
    assert ask(60)["verdict"] == "pass" and ask(8)["verdict"] == "fail"


def test_an_arc_on_the_grid_is_never_tighter_than_asked():
    for R in (1.0, 6.0):
        for a, b, end, length, cells in plugroom._moves(R, 0.5, 2):
            if a == b:
                continue
            t = math.acos(plugroom._UNIT[a] @ plugroom._UNIT[b])
            u, w = plugroom._UNIT[a], plugroom._UNIT[b]
            x = np.linalg.lstsq(np.array([u, w]).T, end * 0.25, rcond=None)[0]         # its two straight runs
            assert min(x) / math.tan(t / 2) >= R - 1e-6
            assert np.linalg.norm(end * 0.25) - 1e-6 <= length <= x.sum() + 1e-6
            assert (np.abs(cells - end).sum(axis=1) == 0).any()


def test_a_family_is_read_from_its_name_and_the_size_of_its_socket():
    # S2B-PH-K-S is 5.9 wide and takes PHR-2, 5.8 x 4.5
    p = open_box(mates={"toward": "-x"})
    p["components"][1].update(id="jst-ph-battery", shape=tm(box((7.6, 5.9, 4.8), (32.4, 22, 3.6))))
    r = _Reading(p, None)
    (q,), need = plugroom.plugs(r)
    assert not need and q.box[1] - q.box[0] == pytest.approx([2.0, 5.8, 4.5]) and q.travel == 4.85
    assert q.back()[0] == pytest.approx([42.0, 24.95, 6.0])


@pytest.mark.parametrize("name, mates", [("J1", None), ("jst-sh-imu", None), ("ufl", {"toward": "-z"}), ("connector-2", None)])
def test_a_plug_nobody_described_is_undecided_and_says_what_it_needs(name, mates):
    p = open_box()
    p["components"][1]["id"] = name
    if mates is None:
        del p["components"][1]["mates"]
    else:
        p["components"][1]["mates"] = mates
    got = read(p)
    if name == "J1":                                        # nothing says it is a connector at all
        assert got == {}
    else:
        (q,) = got.values()
        assert q["verdict"] == "unmeasured" and q["part"] == name and "`mates`" in q["why"]


def test_an_enclosures_leads_leave_from_the_port_where_the_part_was_placed(tmp_path):
    import json
    from loadpath.interior import product_from_enclosure
    tm(box((1, 1, 1), (0, 0, 0))).export(tmp_path / "half.stl")
    # the board is turned a quarter about z, then moved: its port at (10, 0, 1) facing +x goes to (5, 17, 4) facing +y
    turn = [[0, -1, 0, 5], [1, 0, 0, 7], [0, 0, 1, 3], [0, 0, 0, 1]]
    put = lambda n, d: (tmp_path / n).write_text(json.dumps(d))                          # noqa: E731
    put("p.study.json", {"name": "p", "keepOut": []})
    put("enclosure.json", {"placement": {"components": {"board": {"matrix": turn}}}})
    port = {"id": "J1", "at": [10, 0, 1], "direction": "+x"}
    put("brief.json", {"name": "p", "components": [{"id": "board", "ports": [port]}, {"id": "cell"}], "wires": [
        {"id": "a", "from": "board.J1", "to": "cell.lead"}, {"id": "b", "from": {"at": [1, 2, 3], "direction": "-z"}, "to": "board.J2"}]})
    a, b = product_from_enclosure(str(tmp_path), {"shell": str(tmp_path / "half.stl")})["wires"]
    assert a["from"]["component"] == "board" and a["from"]["at"] == pytest.approx([5, 17, 4])
    assert a["from"]["direction"] == pytest.approx([0, 1, 0])
    assert a["to"] == {"component": "cell"}                 # it has no such port: from anywhere on it
    assert b["from"] == {"at": [1, 2, 3], "direction": "-z"} and b["to"] == {"component": "board"}


def test_a_lead_that_leaves_into_a_wall_does_not_get_out():
    ask = lambda **port: read(open_box(lid=box((80, 50, 2), (0, 0, 16)), comps=[CELL], wires=[lead(  # noqa: E731
        4.0, **{"from": {"component": "cell", **port}})]))["lead"]["verdict"]
    assert ask() == "pass"                                  # from anywhere on the cell
    assert ask(at=[60, 25, 6], direction="-x") == "pass"
    assert ask(at=[74, 25, 6], direction="+x") == "fail"    # 4 mm to the wall, and it needs 4 of bend and 1 of itself
