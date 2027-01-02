"""Screws, tape, glue and press fits read off solids whose holes, depths and gaps are known (loadpath/fastened.py)."""
# ci-group: study
import math

import manifold3d
import numpy as np
import pytest

from loadpath.evals.fits import box, mesh, rod
from loadpath.fastened import driver_room, edges, fastenings
from loadpath.interior import _Reading, grade


def lid(hole=3.05, off=0.0, pilot=2.2, deep=12.0, more=None, comps=(), screws=None, on=None, turn=None):
    """A 40 x 30 lid 2 mm thick (z 20 to 22) on a post at (10, 15) whose `pilot` hole is `deep` mm, in a tray of PA12."""
    base = box((40, 30, 20), (0, 0, 0)) - box((36, 26, 19), (2, 2, 2)) + rod(7, 18, (10, 15, 2))
    base -= rod(pilot, deep, (10, 15, 20 - deep))
    top = box((40, 30, 2), (0, 0, 20))
    top = top - rod(hole, 4, (10 + off, 15, 19)) if hole else top
    if more:
        top += more
    solids = [base, top]
    coin = rod(5, 2, (28, 15, 2))
    if turn:
        base, top, coin = (q.rotate(turn) for q in (*solids, coin))
    held = {"by": "screw", "screws": screws} if screws else "screw"
    return {"name": "lid", "parts": [{"id": "base", "shape": mesh(base), "process": "sls", "material": "pa12"},
                                     {"id": "lid", "shape": mesh(top), "process": "sls", "material": "pa12", "held": held}],
            "components": [{"id": "coin", "shape": mesh(coin), **(on or {})}, *comps]}


def read(p, x="lid"):
    return fastenings(_Reading(p, None))[x]


SAID = {"size": "M2.5", "head": [10, 15, 22], "toward": "-z", "length": 8}


def foamed(room):
    """A 12 x 16 x 10 block of 36 g that stands in a hole of the floor, in a collar `room` mm off it all round, 3 mm tall."""
    shell = box((40, 30, 20), (0, 0, 0)) - box((36, 26, 19), (2, 2, 2))
    shell += box((12 + 2 * room + 2, 16 + 2 * room + 2, 3), (13 - room, 6 - room, 2)) - box((12 + 2 * room, 16 + 2 * room, 3), (14 - room, 7 - room, 2))
    shell -= box((12.4, 16.4, 4), (13.8, 6.8, -1))
    return {"name": "foamed", "parts": [{"id": "base", "shape": mesh(shell), "process": "sls", "material": "pa12"}],
            "components": [{"id": "sensor", "held": "foam", "mass": 0.036, "shape": mesh(box((12, 16, 10), (14, 7, -0.5)))}]}


@pytest.mark.parametrize("room, verdict", [(0.96, "pass"), (1.5, "fail"), (0.5, "warn")])
def test_a_foam_strip_holds_where_the_collar_squeezes_it(room, verdict):
    """1.57 mm of foam in 0.96 mm of room: squeezed by 39%, give or take 11% at the worst sizes. In 1.5 mm it may hang loose, in 0.5 it is crushed."""
    q = read(foamed(room), "sensor")
    assert q["verdict"] == verdict, q
    if verdict == "pass":
        area, least = 2 * (12 + 16) * 3, (1.57 - 0.96 - 0.5 * math.hypot(0.3, 0.2)) / 1.57
        assert q["holds"] == pytest.approx(0.2 * 0.076 * least / 0.25 * 0.9 * area, rel=0.05) and q["needs"] == pytest.approx(0.036 * 9.81 * 5, abs=0.01)


@pytest.mark.parametrize("said", [None, [SAID], [{"size": "M2.5"}]])
def test_a_screw_is_found_with_its_thread_and_seat(said):
    q = read(lid(screws=said))
    s, = q["screws"]
    assert q["verdict"] in ("pass", "warn") and s["size"] == "M2.5" and (s["from"], s["into"]) == ("lid", "base"), q
    assert s["seat"] == pytest.approx([10, 15, 22], abs=0.06)
    assert s["engaged"] == pytest.approx(s["length"] - 2, abs=0.06) and s["past"] == pytest.approx(14 - s["length"], abs=0.06)
    assert s["holes"]["lid"]["diameter"] == pytest.approx(3.05, abs=0.02)


def test_a_wide_enough_hole_has_room_at_its_worst_and_a_medium_one_does_not():
    assert read(lid(hole=3.4, screws=[SAID]))["verdict"] == "pass"
    q = read(lid(hole=2.9, screws=[SAID]))                       # ISO 273 medium, and nylon powder closes it by 0.18
    assert q["verdict"] == "warn" and "bind" in q["why"]


@pytest.mark.parametrize("said", [None, True])
@pytest.mark.parametrize("fault, say", [
    ({"hole": 0}, "hole"), ({"hole": 2.9, "off": 0.3}, "out of line"), ({"off": 1.0}, "out of line"), ({"deep": 1.5}, ""),
    ({"pilot": 3.3}, "holds nothing"), ({"hole": 2.2}, "does not pass")])
def test_what_is_no_screw_fails_whether_or_not_it_is_said_where(fault, say, said):
    q = read(lid(**fault, screws=[SAID] if said else None))
    assert q["verdict"] == "fail" and (not said or say in q["why"]), q


@pytest.mark.parametrize("length, verdict, say", [(4, "fail", "of thread"), (5, "warn", "of thread"), (8, "pass", "x 8"),
                                                  (13.9, "warn", "past its tip"), (14.5, "fail", "mm into base at the bottom")])
def test_too_short_and_too_long(length, verdict, say):
    q = read(lid(hole=3.4, screws=[{**SAID, "length": length}]))                    # the hole ends 14 mm under the head
    assert q["verdict"] == verdict and say in q["why"], q


def test_a_head_that_falls_through_and_one_with_no_face():
    assert "goes through" in read(lid(hole=4.7, screws=[SAID]))["why"]
    assert "no face under its head" in read(lid(screws=[{**SAID, "head": [10, 15, 27]}]))["why"]


def test_a_screw_on_a_slant_is_found():
    q = read(lid(turn=(0, 25, 0)))
    s, = q["screws"]
    a = math.radians(25)
    assert s["verdict"] != "fail" and s["seat"] == pytest.approx([10 * math.cos(a) + 22 * math.sin(a), 15, 22 * math.cos(a) - 10 * math.sin(a)], abs=0.1)


def test_a_nut_on_a_board_is_a_thread_and_a_bare_board_is_not_decided():
    def board(nut):
        b = box((20, 12, 1.6), (4, 9, 14)) + (rod(4.5, 3, (10, 15, 11)) if nut else rod(1, 0.1, (20, 15, 13.95)))
        p = lid(hole=2.6, comps=[{"id": "board", "shape": mesh(b - rod(2.05, 9, (10, 15, 9)))}])
        clear = mesh(box((40, 30, 20), (0, 0, 0)) - box((36, 26, 19), (2, 2, 2)))
        return {**p, "parts": [{**p["parts"][0], "shape": clear}, p["parts"][1]]}
    q = read(board(True))
    assert q["verdict"] in ("pass", "warn") and q["screws"][0]["nut"] and q["screws"][0]["size"] == "M2", q
    assert read(board(False))["verdict"] == "unmeasured"


def test_something_in_the_way_of_the_shank_fails():
    p = lid(hole=3.4, screws=[SAID])
    p["parts"][1]["shape"] = mesh(box((40, 30, 2), (0, 0, 20)) - rod(3.4, 4, (10, 15, 19)))
    p["parts"][0]["shape"] = mesh(box((40, 30, 20), (0, 0, 0)) - box((36, 26, 19), (2, 2, 2)) + rod(7, 15, (10, 15, 2)) - rod(2.2, 9, (10, 15, 8)))
    p["components"].append({"id": "cell", "shape": mesh(box((14, 14, 2), (4, 8, 17.5)))})
    q = read(p)
    assert q["verdict"] == "fail" and "cell is in its way" in q["why"], q


def test_the_driver_needs_a_clear_way_to_the_head():
    bridge = box((12, 8, 2), (3, 11, 28)) + box((2, 8, 7), (13.5, 11, 21.5))
    for more, verdict in ((None, "pass"), (bridge, "fail")):
        rep = grade(lid(more=more), fit_only=True)
        row = next(r for m in rep["measures"] for r in m["rows"] if r["subject"] == "lid: driver")
        assert row["verdict"] == verdict and row["fit"] == "room", row


def test_what_goes_in_later_is_not_in_the_drivers_way():
    r = _Reading(lid(comps=[{"id": "knob", "shape": mesh(rod(12, 6, (10, 15, 23)))}]), None)
    assert driver_room(r, "lid", {"knob": 0, "lid": 1})["verdict"] == "pass"
    assert driver_room(r, "lid", {"lid": 0, "knob": 1})["by"] == "knob"
    assert driver_room(r, "lid", {"lid": 0, "knob": 1}, lambda b, there: b == "knob")["verdict"] == "pass"


def test_glue_is_read_on_the_part_itself_not_on_what_it_travels_with():
    """A pendant's magnets, said to be on its contact, passed on the 166 mm^2 of the contact's own face, each of them."""
    coin = box((10, 10, 1), (22, 10, 18.9))                                  # 0.1 under the lid
    got = lambda at: read(lid(on={"id": "coin", "shape": mesh(coin)}, comps=[
        {"id": "magnet", "installedOn": "coin", "held": "glue", "shape": mesh(rod(3, 3, at))}]), "magnet")
    assert got((27, 15, 8))["verdict"] == "fail"
    assert 4 < got((27, 15, 15.8))["area"] < 7.1             # 0.1 under the coin it is on: its own 7.07 mm^2 end, less its rim's cells


@pytest.mark.parametrize("gap, verdict", [(0.1, "pass"), (1.0, "warn"), (1.4, "fail")])
def test_tape_needs_a_face_to_stick_to(gap, verdict):
    p = lid(comps=[{"id": "cell", "held": "tape", "shape": mesh(box((10, 10, 4), (22, 10, 20 - gap - 4)))}])
    q = read(p, "cell")
    assert q["verdict"] == verdict and (verdict == "fail" or q["area"] == pytest.approx(100, abs=12)), q


@pytest.mark.parametrize("over, verdict", [(1.0, "pass"), (0.0, "warn"), (-0.8, "fail")])
def test_a_press_fit_needs_interference(over, verdict):
    """`over`: mm the block is wider than its slot, across; nylon powder closes the slot by 0.18, and +-0.36 may be off."""
    p = lid()
    slot = box((40, 30, 20), (0, 0, 0)) - box((10, 26, 19), (20, 2, 2))
    p["parts"][0]["shape"] = mesh(slot)
    p["components"] = [{"id": "block", "held": "press-fit", "shape": mesh(box((10 + over, 10, 8), (20 - over / 2, 10, 2.1)))}]
    assert read(p, "block")["verdict"] == verdict, read(p, "block")


def test_a_fastening_geometry_cannot_show_is_not_a_pass_and_a_refuted_one_holds_nothing():
    p = lid(on={"held": "magnet"})
    assert read(p, "coin")["verdict"] == "unmeasured"
    rep = grade(lid(on={"held": "screw"}), fit_only=True)
    assert rep["fit"]["parts"]["coin"]["held"] == "fail"
    hold = next(m for m in rep["measures"] if m["id"] == "holding")["rows"][0]
    assert hold["verdict"] == "fail" and "declared" not in hold


def test_holes_read_the_same_either_way():
    from loadpath.fastened import _Read
    read_ = _Read(_Reading(lid(), None))
    up, down = (read_.holes("base", a) for a in (np.array([0, 0, 1.0]), np.array([0, 0, -1.0])))
    assert [h["lo"] for h in up] == [-h["hi"] for h in down] and up[0]["openHigh"] and down[0]["openLow"]


def test_the_screws_a_split_drew_are_the_ones_looked_for(tmp_path):
    import json

    from loadpath.interior import _joined, _joint
    one = {"id": "screw-1", "size": "M2", "base": {"seat": [1, 2, 3], "direction": "+z"}}
    (tmp_path / "enclosure.json").write_text(json.dumps({"split": {"screws": [
        {**one, "cover": {"insert": 3.2}}, {**one, "cover": None, "threadIn": "board"}]}}))
    assert _joint(str(tmp_path)) == {"by": "screw", "screws": [{"size": "M2", "head": [1, 2, 3], "toward": "+z", "insert": 3.2},
                                                              {"size": "M2", "head": [1, 2, 3], "toward": "+z", "into": "nut"}]}
    assert _joined(str(tmp_path)) == "-cover"
    # both on into the board's nuts: the cover has no hole, and it is the back they hold
    (tmp_path / "enclosure.json").write_text(json.dumps({"split": {"screws": [{**one, "cover": None, "threadIn": "board"}] * 2}}))
    assert _joined(str(tmp_path)) == "-base"


def nutted(wide=5.85, kind="behind", deep=3.2, nut=None, drawn=False, process="sls"):
    """The lid on a 12 mm post with a 3.6 mm hole and a pocket for an M3 nut, `wide` across flats, its seat 6 mm under the post's top."""
    def hexagon(s, h, z):
        return manifold3d.Manifold.cylinder(h, s / math.sqrt(3), circular_segments=6).translate((10, 15, z))
    base = box((40, 30, 20), (0, 0, 0)) - box((36, 26, 19), (2, 2, 2)) + rod(12, 20, (10, 15, 0)) - rod(3.6, 30, (10, 15, -5))
    base -= {"behind": lambda: hexagon(wide, 20, -6), "shut": lambda: hexagon(wide, deep, 14 - deep), "round": lambda: rod(wide, 20, (10, 15, -6)),
             "side": lambda: hexagon(wide, deep, 14 - deep) + box((20, wide, deep), (-10, 15 - wide / 2, 14 - deep)),
             "upward": lambda: hexagon(wide, 3.2, 17), "none": lambda: rod(1, 1, (0, 0, 40))}[kind]()
    p = lid(hole=3.4, screws=[{"size": "M3", "head": [10, 15, 22], "toward": "-z", "length": 12, **({"nut": nut} if nut else {})}])
    p["parts"][0]["shape"] = mesh(base)
    for q in p["parts"]:
        q["process"] = process
    if drawn:
        p["components"].append({"id": "nut", "shape": mesh(hexagon(5.5, 2.4, 11.6) - rod(3, 9, (10, 15, 9)))})
    return p


@pytest.mark.parametrize("nut, drawn", [(True, False), (None, False), (None, True)])
def test_a_nut_in_its_pocket_is_the_thread(nut, drawn):
    for kind in ("behind", "side"):
        s, = read(nutted(kind=kind, nut=nut, drawn=drawn))["screws"]
        assert s["verdict"] in ("pass", "warn") and s["nut"] and s["engaged"] == pytest.approx(2.15, abs=0.06), s
        assert s["trap"]["in"] == kind and s["trap"]["wide"] == pytest.approx(5.85, abs=0.03) and s["code"] == "line"         # only the lid's play warns


@pytest.mark.parametrize("fault, say", [
    ({"wide": 6.3}, "turns in its pocket"), ({"wide": 6.4, "kind": "round"}, "turns in its pocket"), ({"wide": 5.2}, "no M3 nut goes into"),
    ({"kind": "upward"}, "open toward the head"), ({"kind": "shut"}, "shut inside"), ({"kind": "side", "deep": 1.9}, "of height for its nut")])
@pytest.mark.parametrize("drawn", [False, True])
def test_a_nut_that_turns_or_does_not_go_in_or_has_no_seat_fails(fault, say, drawn):
    q = read(nutted(**fault, nut=None if drawn else True, drawn=drawn))
    assert q["verdict"] == "fail" and say in q["why"], q


def test_a_nut_is_not_decided_where_nothing_round_it_shows_what_holds_it():
    assert read(nutted(kind="none", nut=True))["verdict"] == "unmeasured"
    assert "stop for it" in read(nutted(kind="shut", nut=True, process="fdm"))["why"]                     # layers can be stopped, powder cannot
    q = read(nutted(wide=6.5, nut={"flats": [6.1, 6.3], "height": [2.3, 2.5]}))                              # a maker's own nut
    assert q["verdict"] in ("pass", "warn") and q["screws"][0]["engaged"] == pytest.approx(2.3, abs=0.06), q


def sunk(across=6.4, thick=3.0, angle=90, **said):
    """The lid, `thick` mm, held by an M3 through a 3.4 mm hole with a countersink `across` mm wide (0 for none)."""
    t = math.tan(math.radians(angle / 2))
    top = box((40, 30, thick), (0, 0, 20)) - rod(3.4, thick + 2, (10, 15, 19))
    if across:
        h = min((across - 3.4) / 2 / t, thick)
        top -= rod(across - 2 * h * t, h, (10, 15, 20 + thick - h), across)
    p = lid(pilot=2.5, screws=[{"size": "M3", "head": [10, 15, 20 + thick], "toward": "-z", "length": 10, **said}])
    p["parts"][1]["shape"] = mesh(top)
    return p


@pytest.mark.parametrize("kw", [{}, {"headShape": "countersunk"}, {"headShape": "countersunk socket", "across": 6.8}])
def test_a_countersunk_head_lies_in_its_countersink_flush(kw):
    r = _Reading(sunk(**kw), None)
    s, = fastenings(r)["lid"]["screws"]
    assert s["verdict"] == "warn" and s["code"] == "line" and s["countersink"]["angle"] == pytest.approx(90, abs=2), s              # only the lid's play warns
    assert s["seat"][2] == pytest.approx(23, abs=0.1) and s["engaged"] == pytest.approx(7, abs=0.1)        # ISO measures its length from its flat end
    assert driver_room(r, "lid", {"coin": 0, "lid": 1})["verdict"] == "pass"


@pytest.mark.parametrize("fault, say", [
    ({"across": 0, "headShape": "countersunk"}, "no countersink"), ({"across": 4.1, "headShape": "countersunk"}, "4.09 mm across at 90"),
    ({"angle": 118, "headShape": "countersunk"}, "at 118"), ({"angle": 60, "headShape": "countersunk"}, "at 60"),
    ({"thick": 1.2, "headShape": "countersunk"}, "into base before it bears"), ({"headShape": "pan"}, "edge alone"), ({"headShape": "socket"}, "edge alone")])
def test_a_head_that_does_not_lie_in_its_countersink_fails(fault, say):
    q = read(sunk(**fault))
    assert q["verdict"] == "fail" and say in q["why"], q


def test_a_broken_edge_is_no_countersink_and_a_shallow_one_leaves_the_head_proud():
    assert "countersink" not in read(sunk(across=4.0, headShape="socket"))["screws"][0]
    assert "countersink" not in read(sunk(across=4.0))["screws"][0]
    q = read(sunk(across=5.2, headShape="countersunk"))                                                   # the cone goes on to 6.3 mm
    assert q["verdict"] == "warn" and "0.5" in q["why"].split("proud")[0][-10:], q
    assert read(sunk(headShape="button", size="M2"))["verdict"] == "unmeasured"                              # no such head in ISO 7380


def spread(at, thick=2.0, tongue=False, pull=None, length=8, rubber=False):
    """A 40 x 30 lid held by an M2.5 at each of `at`, with or without a tongue of the tray over the middle of its far edge."""
    tray, top = box((40, 30, 20), (0, 0, 0)) - box((36, 26, 19), (2, 2, 2)), box((40, 30, thick), (0, 0, 20))
    for x, y in at:
        tray = tray + rod(7, 18, (x, y, 2)) - rod(2.2, 12, (x, y, 8))
        top -= rod(3.4, thick + 2, (x, y, 19))
    if tongue:
        tray += box((10, 2, 2 + thick), (15, 30, 19.5)) + box((10, 4, 2), (15, 28, 20.1 + thick))
    p = lid(screws=[{"size": "M2.5", "head": [x, y, 20 + thick], "toward": "-z", "length": length} for x, y in at])
    if rubber:
        p["parts"][0].update(material="agilus30", process="jetting", accuracy=0.3)
    for q, m in zip(p["parts"], (tray, top)):
        q["shape"] = mesh(m)
    if pull:
        p["parts"][1]["held"]["pull"] = pull
    return edges(_Reading(p, None), "lid")


ROW, CORNERS = ((5, 5), (35, 5)), ((5, 5), (35, 5), (5, 25), (35, 25))


def test_screws_along_one_edge_leave_the_other_to_lift():
    e = spread(ROW)
    # PA12 at 50 MPa in the 33.2 x 2 mm of lid left beside two 3.4 mm holes, 25 mm from the edge
    assert e["verdict"] == "fail" and e["oneLine"] and e["toward"] == pytest.approx([0, 1, 0], abs=0.01), e
    assert e["pull"] == pytest.approx(50 * 33.2 * 2 ** 2 / 6 / 25, rel=0.02)
    assert spread(((5, 5),))["verdict"] == "fail"
    assert spread(ROW, thick=4.0)["verdict"] == "pass" and spread(ROW, pull=20)["verdict"] == "pass"


def test_screws_spread_round_or_a_tongue_opposite_hold_the_edges():
    e = spread(CORNERS)
    assert e["verdict"] == "pass" and not e["oneLine"] and e["reach"] == pytest.approx(5, abs=0.1), e
    e = spread(ROW, tongue=True)
    assert e["verdict"] != "fail" and not e["oneLine"] and e["reach"] < 10, e


def test_a_little_thread_holds_in_nylon_and_not_in_rubber():
    short = {"at": ROW + ((20, 25),), "length": 4.6}                                                            # 2.6 mm of thread: just over one diameter
    e = spread(**short, rubber=True)
    assert e["verdict"] == "fail" and e["pull"] == pytest.approx(3 * 0.6 * 2.4 * 0.5 * math.pi * 2.5 * 2.6, rel=0.03), e
    assert spread(**short)["verdict"] != "fail" and spread(ROW + ((20, 25),), length=8, rubber=True)["verdict"] != "fail"


def test_the_edges_have_a_row_of_their_own():
    rep = grade(lid(), fit_only=True)
    row = next(r for m in rep["measures"] for r in m["rows"] if r["subject"] == "lid: edges")
    assert row["verdict"] == "fail" and row["fit"] == "closes" and rep["fit"]["parts"]["lid"]["closes"] == "fail"


def sized(size, hole, pilot, scale=1.0, head=None, **said):
    """The lid of `lid`, all but its holes `scale` times as large, held by one screw of `size`; `head`: a socket head's pocket, mm across."""
    k = scale
    tray = box((40 * k, 30 * k, 20 * k), (0, 0, 0)) - box((36 * k, 26 * k, 19 * k), (2 * k, 2 * k, 2 * k))
    tray += rod(max(7 * k, pilot + 4), 18 * k, (10 * k, 15 * k, 2 * k)) - rod(0.1, 1, (0, 0, -9))
    tray -= rod(pilot, 15 * k, (10 * k, 15 * k, 5 * k))
    top = box((40 * k, 30 * k, 2 * k), (0, 0, 20 * k)) - rod(hole, 4 * k, (10 * k, 15 * k, 19 * k))
    if head:
        top += box((40 * k, 30 * k, 2 * k), (0, 0, 22 * k)) - rod(head, 4 * k, (10 * k, 15 * k, 21 * k))
    p = lid(screws=[{"size": size, "head": [10 * k, 15 * k, 22 * k], "toward": "-z", **said}])
    p["parts"][0]["shape"], p["parts"][1]["shape"] = mesh(tray), mesh(top)
    return p


@pytest.mark.parametrize("size, d, hole, pilot, scale, length", [("#4-40", 2.84, 3.6, 2.4, 1, 9.525), ("10-32", 4.83, 5.6, 4.0, 1.5, 15.875),
                                                                ("1/4-20", 6.35, 7.2, 5.3, 2, 25.4), ("M12", 12, 13.6, 10.0, 3, 40), ("M20", 20, 22, 17, 4, 60)])
def test_inch_and_large_screws_are_read_by_their_names(size, d, hole, pilot, scale, length):
    s, = read(sized(size, hole, pilot, scale, length=length))["screws"]
    assert s["verdict"] in ("pass", "warn") and s["engaged"] == pytest.approx(length - 2 * scale, abs=0.1), s
    wrong = read(sized(size, d - 0.2, pilot, scale, length=length))
    assert wrong["verdict"] == "fail" and "does not pass" in wrong["why"], wrong
    loose = read(sized(size, hole, d + 0.6, scale, length=length))
    assert loose["verdict"] == "fail" and "holds nothing" in loose["why"], loose


def test_a_sizes_head_comes_from_its_own_table():
    from loadpath.fastened import NUTS, SUNK, _size
    assert read(sized("M12", 13.6, 10, 3, length=40))["screws"][0]["headRadius"] == 9 and read(sized("#4-40", 3.6, 2.4, length=9))["screws"][0]["headRadius"] == 2.325
    assert NUTS[2.84][:2] == (6.35, 6.121) and SUNK["countersunk"][2.84] == (6.48, 5.54)
    assert [_size({"size": q}) for q in ("M3x0.5", "4-40", "#6", "1/4-20 UNC", "2.5")] == [3, 2.84, 3.51, 6.35, 2.5]
    with pytest.raises(ValueError, match="threads to the inch"):
        _size({"size": "#4-32"})
    assert "give the `length`" in read(sized("#4-40", 3.6, 2.4))["why"]
    assert "no socket head of #12" in read(sized("#12", 6.2, 4.6, 2, length=20))["why"]                     # never a guessed head
