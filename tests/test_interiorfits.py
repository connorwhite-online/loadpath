# ci-group: fitting
"""loadpath.interiorfits: the gaps in a product as tolerance chains, on boxes whose chains are known in closed form."""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_interior import box, tm, tray

from loadpath.interior import _Reading
from loadpath.interiorfits import (ONE_SD, _contacts, product_fits, reach, seat_play, side_gap, tolerance_of, too_tight,
                                   wall_accuracy)

SEAT = math.hypot(0.3, 0.2)                          # PA12 by SLS +-0.3 mm against a board's +-0.2 mm
BIAS = 0.15                                          # what SLS closes of a drawn gap (fits.HOLES)
SHUT = math.sqrt(2 * 0.3 ** 2 + 0.16 ** 2)           # two halves, and a bare 1.6 mm board's +-10%


def _phi(z):
    return 0.5 * math.erfc(-z / math.sqrt(2))


def _at(rep, subject):
    return next(q for q in rep["rows"] if q["subject"] == subject)


def test_a_part_with_less_room_than_its_seat_needs_is_named_before_the_design():
    # the pendant's board: 0.1 mm across, which a printed wall and a routed board do not hold together
    def at(gap, to="skin", **more):
        return {"auto": True, "bounds": [[0, 0, 0], [21, 15, 1.6]], "roomToSkin": 0.05,
                "why": {"x": {"-": {"gap": gap, "to": to}, "+": {"gap": gap, "to": "skin"}},
                        "y": {"-": {"gap": 0.0, "to": "skin"}, "+": {"gap": 0.4, "to": "skin"}}}, **more}
    parts = [{"id": "board"}]
    x, = too_tight(parts, {"board": at(0.05)}, "pa12", "sls")          # y has its play, all of it on one side
    assert (x["axis"], x["between"]) == ("x", ["skin", "skin"])
    assert x["need"] == pytest.approx(SEAT, abs=1e-3) and x["short"] == pytest.approx(SEAT - 0.1, abs=2e-3)
    assert "bigger along x" in x["say"] and "+-0.3 mm, the part to +-0.2" in x["say"] and "use a process" not in x["say"]
    x, = too_tight(parts, {"board": at(0.15)}, "pa12", "sls")
    assert f"use a process that holds +-{math.sqrt(0.3 ** 2 - 0.2 ** 2):.2f} mm" in x["say"]
    assert too_tight(parts, {"board": at(0.2)}, "pa12", "sls") == []
    # a place the designer gave that lies in the wall
    x, = too_tight(parts, {"board": {"auto": False, "roomToSkin": -0.4}}, "pa12", "sls")
    assert x["axis"] is None and x["short"] == pytest.approx(0.4)


def test_play_to_draw_is_the_chain_by_hand():
    x, y, z = seat_play({"id": "board"}, (30, 20, 1.6), "pa12", "sls")
    assert x["least"] == y["least"] == pytest.approx(SEAT, abs=1e-3) and x["play"] == x["worst"] == pytest.approx(0.5)
    assert z["closing"] == pytest.approx(SHUT, abs=1e-3) and z["growth"] == 0
    assert x["side"] == pytest.approx(0.25)
    assert [q["varianceShare"] for q in x["contributors"]] == pytest.approx([9 / 13, 4 / 13], abs=1e-3)
    assert len(z["closingContributors"]) == 3
    # a pouch cell: +-0.5 across, +-1.0 along, +-0.3 through, and 10% of its thickness to swell
    x, y, z = seat_play({"id": "lipo"}, (30, 20, 4), "pa12", "sls")
    assert [x["play"], y["play"]] == pytest.approx([1.3, 0.8])          # it is taped, so it does not rattle
    assert z["growth"] == 0.4 and z["play"] == pytest.approx(0.4 + 0.6)


def test_play_stops_at_the_rattle_limit_and_at_the_room_there_is():
    size = (30, 20, 5)
    loose = {"id": "motor", "tolerance": 0.6}                       # 0.9 at the worst; the limit is 2 x hypot(0.3, 0.6)
    assert seat_play(loose, size, "pa12", "sls")[0]["play"] == pytest.approx(0.9)
    loose = {"id": "puck", "kind": "cylindrical-cell", "tolerance": 0.2}
    assert [q["play"] for q in seat_play(loose, size, "pa12", "sls", room=[0.6, 0.4, None])] == \
        pytest.approx([0.6 - BIAS, SEAT, 0.5], abs=1e-3)            # room is drawn; never under the root sum square
    oled = {"id": "m", "kind": "oled"}                              # +-0.3 by its kind, 0.2 in the limit
    x = seat_play(oled, size, "pa12", "sls")[0]
    assert x["worst"] == pytest.approx(0.6) and x["play"] == pytest.approx(2 * SEAT - BIAS, abs=1e-3)
    assert seat_play({**oled, "held": "tape"}, size, "pa12", "sls")[0]["play"] == pytest.approx(0.6)
    assert seat_play(oled, size, "pa12", "sls", goal="rss")[0]["play"] == pytest.approx(math.hypot(0.3, 0.3), abs=1e-3)


def test_one_side_is_half_the_seat_and_leaves_growth_out():
    gap, why = side_gap({"id": "lipo"}, (30, 20, 4), "pa12", "sls")
    assert gap == pytest.approx([0.65, 0.4, 0.3]) and why.startswith("half") and why.count("http") <= 1 and "+-1, 0.5, 0.3 mm" in why
    gap, _ = side_gap({"id": "lipo"}, (30, 20, 4), "pa12", "sls", goal="rss")
    assert gap == pytest.approx([math.hypot(0.3, 1.0) / 2, math.hypot(0.3, 0.5) / 2, math.hypot(0.3, 0.3) / 2], abs=6e-4)
    gap, why = side_gap({"id": "board"}, (30, 20, 1.6), "tpu88a", "sls")
    assert gap == pytest.approx([side_gap({"id": "board"}, (30, 20, 1.6), "pa12", "sls")[0][0]] * 2 + [gap[2]])
    assert "Sculpteo" in why                                       # +-0.3 mm, published for this powder
    assert "no published accuracy" in side_gap({"id": "board"}, (30, 20, 1.6), "vero", "jetting")[1]


def test_a_given_tolerance_replaces_the_kinds():
    assert tolerance_of({"id": "lipo", "tolerance": 0.05}, (30, 20, 4))[0] == [0.05] * 3
    assert tolerance_of({"id": "m", "kind": "oled"}, (30, 20, 4))[0] == [0.3] * 3
    assert tolerance_of({"id": "board"}, (30, 0.8, 20))[0] == [0.2, 0.1, 0.2]
    t, _, note = tolerance_of({"id": "buzzer"}, (12, 12, 5))
    assert t == [0.2] * 3 and "routed board" in note               # assumed, and said
    assert wall_accuracy(given=0.05)[0] == 0.05


@pytest.mark.parametrize("play, verdict", [(0.66, "holds"), (0.6, "tight"), (0.4, "tight"), (0.17, "fails")])
def test_a_seats_play_is_read_and_judged(play, verdict):
    rep = product_fits(tray(play=play))
    q = _at(rep, "board along y")
    assert q["kind"] == "seat" and q["drawn"] == pytest.approx(play, abs=1e-5) and q["verdict"] == verdict
    assert q["closes"] == BIAS
    p = _phi(-3 * (play - BIAS) / SEAT)
    assert abs(q["short"] - p) < 4 * math.sqrt(p * (1 - p) / 200_000) + 2e-5
    assert q["add"] == pytest.approx(max(0.3 + 0.2 + BIAS - play, 0), abs=1e-5)   # two sizes: both at their limits
    assert rep["passes"] is (verdict != "fails")


def test_a_board_clamped_by_two_halves_sees_both():
    q = _at(product_fits(tray(play=0.3)), "board along z")
    assert q["kind"] == "closure" and set(q["between"]) == {"shell", "lid"}
    assert q["rss"][1] - q["drawn"] == pytest.approx(math.sqrt(0.3 ** 2 * 2 + 0.2 ** 2) - BIAS, abs=1e-5)   # its port is on it: +-0.2
    # zero play: half the lids stand off the shell; a snap pulls one down, nothing pulls a loose one
    assert _at(product_fits(tray(play=0.0)), "board along z")["verdict"] == "tight"
    assert _at(product_fits(tray(play=0.0, held=None)), "board along z")["verdict"] == "fails"


def test_a_port_moves_with_its_seat_its_play_and_its_board():
    rep = product_fits(tray(play=0.5))
    q = _at(rep, "port in usb toward +y")
    # one part holds the board and has the opening: 0.3 wall, 0.2 on the board, all of the board's play; 1 mm of room.
    # As made the opening's edge and each stop are BIAS / 2 closer
    play = next(c["uses"] for c in q["contributors"] if c["id"] == "play of board")
    assert q["drawn"] == pytest.approx(1.0, abs=1e-3) and q["verdict"] == "holds" and q["case"] == "worst"
    assert 0.175 < play < 0.3                                       # its slide, and what turning adds
    assert q["left"] == q["worst"][0] == pytest.approx(q["drawn"] - 0.075 - 0.3 - 0.2 - play, abs=1e-4)
    off = product_fits(tray(play=0.5, offset=0.9))
    q = min((r for r in off["rows"] if r["kind"] == "port"), key=lambda r: r["drawn"])
    assert q["subject"].endswith("+y") and q["verdict"] == "fails"


def test_a_port_on_a_board_nothing_locates_fails_and_one_with_no_opening_is_not_measured():
    p = tray(ribs=False)
    q = _at(product_fits(p), "port in usb toward +y")
    # the shell's own walls are the stops: 8 mm away each side, uniform between, and 1 mm of room
    assert q["verdict"] == "fails" and 0.4 < q["short"] < 0.5
    p["parts"][0]["shape"] = tm(box((60, 40, 2), (0, 0, 0)) + box((30, 20, 4), (4, 10, 2)))
    assert _at(product_fits(p), "port in usb")["verdict"] == "unmeasured"


def test_what_a_process_closes_follows_the_part():
    def closes(**part):
        p = tray()
        for q in p["parts"]:
            q.update(part)
        rows = product_fits(p)["rows"]
        return [_at({"rows": rows}, f"board along {a}").get("closes", 0) for a in "yz"]

    # printed standing on -z: walls run up the build (0.20), a floor and a roof lie across it (0.35)
    assert closes(process="fdm", material="petg", build="+z") == [0.2, 0.35]
    assert closes(process="fdm", material="petg", build="+y") == [0.35, 0.2]
    assert closes(process={"type": "sls", "holeBias": -0.04}) == [0.04, 0.04]
    assert closes(process="milling", material="6061-t6", accuracy=0.1) == [0, 0]


def test_a_port_wider_than_its_opening_is_not_judged_by_its_outline():
    p = tray()
    p["components"][1]["shape"] = tm(box((2, 14, 3), (2, 13, 7.6)))     # 14 mm behind an 11 mm opening
    q = [r for r in product_fits(p)["rows"] if r["kind"] == "port"]
    assert len(q) == 1 and q[0]["verdict"] == "unmeasured" and "along y" in q[0]["why"]


def test_a_wall_with_no_published_accuracy_is_asked_for():
    p = tray()
    p["parts"][0].update(process="jetting", material="vero")
    with pytest.raises(ValueError, match="give `accuracy`"):
        product_fits(p)


def test_one_accuracy_for_a_soft_shell_everywhere():
    """#285: the bureau's 1.8 was asked of a seat as 1.8 mm by interior.py and called unreadable here. One sourced figure, and a
    hard plastic's own is untouched."""
    from loadpath.dfm_reference import FACES, MATERIALS
    from loadpath.interior import _Reading
    assert wall_accuracy("tpu88a", {"type": "sls"})[0] == 0.3 and wall_accuracy("tpu88a", "sls", size=200)[0] == pytest.approx(0.6)
    assert wall_accuracy("tpu88a", "mjf")[0] == 1.0 and wall_accuracy("tpu88a", "sls", 0.7)[0] == 0.7
    for m, by in MATERIALS.items():
        for k, e in by.items():
            if m not in FACES:
                assert wall_accuracy(m, k, size=500)[0] == e["accuracy"], (m, k)
    p = tray()
    p["parts"][0]["material"] = "tpu88a"
    r = _Reading(p, None)
    assert r.accuracy()[0] == wall_accuracy("tpu88a", "sls")[0]
    assert _at(product_fits(p), "board along x")["verdict"] != "unmeasured"
    # a part too big for its soft opening is still too big
    p = tray(play=-2.0)
    p["parts"][0]["material"] = "tpu88a"
    from loadpath.interior import grade
    m = {q["id"]: q for q in grade(p)["measures"]}["clearance"]
    assert any(q["verdict"] == "fail" and q["subject"].startswith("board") for q in m["rows"]), m["rows"]


def test_the_command_reads_a_product(tmp_path):
    p = tray(play=0.0)
    p.pop("exterior")
    for q in p["parts"] + p["components"]:
        q["shape"].export(tmp_path / f"{q['id']}.stl")
        q["shape"] = f"{q['id']}.stl"
    (tmp_path / "product.json").write_text(json.dumps(p))
    r = subprocess.run([sys.executable, "-m", "loadpath", "tolstack", str(tmp_path / "product.json")],
                       capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert r.returncode == 1, r.stderr
    rep = json.loads(r.stdout)
    assert rep["ok"] is False and rep["fails"] >= 2 and "add 0.65 mm" in rep["summary"]
    assert 0.158 < ONE_SD < 0.159


def _count(play, room, n=1000, seed=0):
    """(share that jam in y, share whose port misses its opening toward +y) of `n` trays drawn like test_interior's,
    every size normal with its tolerance at three sigma, the board put at its worst angle and place: plain geometry of
    a rectangle in a rectangle, none of interiorfits.py."""
    rng = np.random.default_rng(seed)

    def out(t):
        return rng.normal(0.0, t / 3, (n, 1)).clip(-t, t)

    across, along = 20 + play - BIAS + out(0.3), 30 + play - BIAS + out(0.3)
    w, l = 20 + out(0.2), 30 + out(0.2)
    a = np.linspace(-0.05, 0.05, 2001)[None]
    c, s = np.cos(a), np.abs(np.sin(a))
    up, side = 0.5 * (across - l * s - w * c), 0.5 * (along - l * c - w * s)
    goes = (up >= 0) & (side >= 0)
    # the port's front corner, 17 mm ahead of the board's middle and 4.5 mm up, moves with both
    top = np.where(goes, up + 17 * s + 4.5 * c, -np.inf).max(axis=1)[:, None]
    edge = 4.5 + room - BIAS / 2 + out(0.3)
    return float((w > across).mean()), float((top + out(0.2) > edge)[w <= across].mean())


def test_a_pass_is_never_a_product_the_count_fails():
    seen = set()
    for play, off in ((0.7, 0.0), (0.5, 0.0), (0.4, 0.3), (0.7, 0.4), (0.3, 0.6), (0.2, 0.0)):
        p = tray(play=play, offset=off)
        rep = product_fits(p)
        seat, port = _at(rep, "board along y"), _at(rep, "port in usb toward +y")
        jam, miss = _count(play, port["drawn"])
        for q, share in ((seat, jam), (port, miss)):
            seen.add(q["verdict"])
            assert q["verdict"] != "holds" or share == 0, (play, off, q["subject"], share)
            # and it does not cry wolf: what it fails runs out in one in twenty at least when all play is used up
            assert q["verdict"] != "fails" or share > 0.05, (play, off, q["subject"], share)
    assert seen == {"holds", "tight", "fails"}


def test_how_far_a_corner_goes_is_the_rectangles_own_geometry():
    r = _Reading(tray(play=0.5), None)
    got = reach(_contacts(r, lambda a: r.cols("board", a).inner(), r.solids(but=("board",)), (30, 20, 4.6)), (2.0, 24.5, 6.8), 1, 1)
    a = np.linspace(0, 0.05, 20001)
    up, side = 0.5 * (20.35 - 30 * np.sin(a) - 20 * np.cos(a)), 0.5 * (30.35 - 30 * np.cos(a) - 20 * np.sin(a))
    want = (up + 17 * np.sin(a) + 4.5 * (np.cos(a) - 1))[(up >= 0) & (side >= 0)].max()
    assert got == pytest.approx(want, abs=0.01)


@pytest.mark.parametrize("short", [0.05, 0.1, 0.2, 0.3, 0.5])
def test_a_seat_a_closure_and_a_port_that_little_short_never_hold(short):
    rep = product_fits(tray(play=0.3 + 0.2 + BIAS - short))
    assert _at(rep, "board along x")["verdict"] != "holds" and _at(rep, "board along y")["verdict"] != "holds"
    rep = product_fits(tray(play=math.sqrt(2 * 0.3 ** 2 + 0.2 ** 2) + BIAS - short))
    assert _at(rep, "board along z")["verdict"] != "holds"
    left = _at(product_fits(tray(play=0.3)), "port in usb toward +y")["left"]
    q = _at(product_fits(tray(play=0.3, offset=left + short)), "port in usb toward +y")
    assert q["left"] == pytest.approx(-short, abs=0.01) and q["verdict"] != "holds"
