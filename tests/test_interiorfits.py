# ci-group: study
"""loadpath.interiorfits: the gaps in a product as tolerance chains, on boxes whose chains are known in closed form."""
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_interior import box, tm, tray

from loadpath.interiorfits import ONE_SD, product_fits, seat_play, side_gap, tolerance_of, too_tight, wall_accuracy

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
    assert x["play"] == y["play"] == pytest.approx(SEAT, abs=1e-3) and x["worst"] == pytest.approx(0.5)
    assert z["closing"] == pytest.approx(SHUT, abs=1e-3) and z["growth"] == 0
    assert x["side"] == pytest.approx(SEAT / 2, abs=1e-3)
    assert [q["varianceShare"] for q in x["contributors"]] == pytest.approx([9 / 13, 4 / 13], abs=1e-3)
    assert len(z["closingContributors"]) == 3
    # a pouch cell: +-0.5 across, +-1.0 along, +-0.3 through, and 10% of its thickness to swell
    x, y, z = seat_play({"id": "lipo"}, (30, 20, 4), "pa12", "sls")
    assert [x["play"], y["play"]] == pytest.approx([math.hypot(0.3, 1.0), math.hypot(0.3, 0.5)], abs=1e-3)
    assert z["growth"] == 0.4 and z["play"] == pytest.approx(0.4 + math.hypot(0.3, 0.3), abs=1e-3)


def test_one_side_is_half_the_seat_and_leaves_growth_out():
    gap, why = side_gap({"id": "lipo"}, (30, 20, 4), "pa12", "sls")
    assert gap == pytest.approx([math.hypot(0.3, 1.0) / 2, math.hypot(0.3, 0.5) / 2, math.hypot(0.3, 0.3) / 2], abs=6e-4) and why.startswith("half") and why.count("http") <= 1 and "+-1, 0.5, 0.3 mm" in why
    gap, why = side_gap({"id": "board"}, (30, 20, 1.6), "tpu88a", "sls")
    assert gap == [0.5] * 3 and "soft" in why
    assert "no published accuracy" in side_gap({"id": "board"}, (30, 20, 1.6), "vero", "jetting")[1]


def test_a_given_tolerance_replaces_the_kinds():
    assert tolerance_of({"id": "lipo", "tolerance": 0.05}, (30, 20, 4))[0] == [0.05] * 3
    assert tolerance_of({"id": "m", "kind": "oled"}, (30, 20, 4))[0] == [0.3] * 3
    assert tolerance_of({"id": "board"}, (30, 0.8, 20))[0] == [0.2, 0.1, 0.2]
    t, _, note = tolerance_of({"id": "buzzer"}, (12, 12, 5))
    assert t == [0.2] * 3 and "routed board" in note               # assumed, and said
    assert wall_accuracy(given=0.05)[0] == 0.05


@pytest.mark.parametrize("play, verdict", [(0.6, "holds"), (0.4, "tight"), (0.17, "fails")])
def test_a_seats_play_is_read_and_judged(play, verdict):
    rep = product_fits(tray(play=play))
    q = _at(rep, "board along y")
    assert q["kind"] == "seat" and q["drawn"] == pytest.approx(play, abs=1e-5) and q["verdict"] == verdict
    assert q["closes"] == BIAS
    p = _phi(-3 * (play - BIAS) / SEAT)
    assert abs(q["short"] - p) < 4 * math.sqrt(p * (1 - p) / 200_000) + 2e-5
    assert q["add"] == pytest.approx(max(SEAT + BIAS - play, 0), abs=1e-5)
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
    # one part holds the board and has the opening: 0.3 wall, 0.25 play either way, 0.2 on the board; 1 mm of room
    # as made the opening's edge and each stop are BIAS / 2 closer
    assert q["drawn"] == pytest.approx(1.0, abs=0.2) and q["verdict"] == "holds"
    assert q["worst"][0] == pytest.approx(q["drawn"] - 0.075 - 0.3 - 0.175 - 0.2, abs=1e-4)
    assert q["rss"][0] == pytest.approx(q["drawn"] - 0.075 - math.sqrt(0.3 ** 2 + 0.175 ** 2 + 0.2 ** 2), abs=1e-4)
    off = product_fits(tray(play=0.5, offset=0.9))
    q = min((r for r in off["rows"] if r["kind"] == "port"), key=lambda r: r["drawn"])
    assert q["subject"].endswith("+y") and q["verdict"] == "fails"


def test_a_port_on_a_board_nothing_locates_fails_and_one_with_no_opening_is_not_measured():
    p = tray(ribs=False)
    q = _at(product_fits(p), "port in usb toward +y")
    # the shell's own walls are the stops: 8 mm away each side, uniform between, and 1 mm of room
    assert q["verdict"] == "fails" and q["short"] == pytest.approx((8 - q["drawn"]) / 16, abs=0.01)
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
    p["parts"][0]["material"] = "tpu88a"                           # its +-1.8 mm is a soft wall giving, not an error
    rep = product_fits(p)
    q = _at(rep, "board along x")
    assert q["verdict"] == "unmeasured" and "accuracy" in q["why"] and rep["passes"] is not True
    p["parts"][0].update(process="jetting", material="vero")
    with pytest.raises(ValueError, match="give `accuracy`"):
        product_fits(p)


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
    assert rep["ok"] is False and rep["fails"] >= 2 and "add 0.51 mm" in rep["summary"]
    assert 0.158 < ONE_SD < 0.159
