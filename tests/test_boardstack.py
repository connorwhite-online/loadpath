"""Boards that plug onto each other (loadpath/boardstack.py).
# ci-group: study

Measured 2026-12-31 on the Ubo Pod's three boards (the makers' STEP files; the Raspberry Pi 4 from its maker's drawing), mm, against the poses found by hand
from the maker's housing (loadpath/evals/interiors/ubo.py). The front board's 40-way socket: 0.06 from the hand pose. The side board's four plugs: 0.16 at
worst off the middles of the Pi's ports, and 14.1, 4.1, 4.4 and 4.4 in when its edge meets the Pi's USB shell; 0.05 and 0.34 from the hand pose along the
Pi's edge and in height, and 2.64 across the wall, where the hand pose leaves its plugs 2.6 off their ports: one pin. With the boards here all 16 pins of
the side board's own header are in the front board's 16-way socket, with the hand pose 14. Slid along the wall's normal, which no hole settles, the stack is
in the maker's aluminium frame with 2.4 mm^3 of overlap at best, the hand poses with 13.0. In the maker's housing the side board's USB-C, HDMI and audio
ports are then within 0.08 of the middles of their holes on both axes (0.43 by hand), the Pi's Ethernet and USB within 0.69: those are whole shells to us.
Not in it: a HAT somebody has bought and measured on its Pi, and any part that was printed.
"""
import dataclasses
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import trimesh  # noqa: E402

from loadpath import boardstack, devboards  # noqa: E402
from loadpath.partrecord import Figure, Mate, Mouth, Part  # noqa: E402

CAD = Figure(1, "cad", "drawn for this test")
PI = devboards.part_of("pi-4b")
HOLES = [[2.54 * i, 2.54 * j] for i in range(20) for j in range(2)]


def _box(lo, hi):
    m = trimesh.creation.box(np.subtract(hi, lo))
    m.apply_translation(np.add(lo, hi) / 2)
    return m


def hat(tall=8.5, pin1=None, name="Relay HAT", size=(65.0, 56.0), at=(8.37, 51.23), low=None):
    """A board with a 40-way socket under it: its corner at 0, 0, the socket's first hole at `at`, its open end `tall` under the board."""
    body = [_box([0, 0, 0], [*size, 1.6]), _box([at[0] - 1.27, at[1] - 1.27, -tall], [at[0] + 49.53, at[1] + 3.81, 0.0])]
    if low:
        body.append(_box(*low))
    pins = [[at[0] + x, at[1] + y, -tall] for x, y in HOLES]
    mid = [at[0] + 24.13, at[1] + 1.27, -tall]
    return Part("hat", name, "board", solid=trimesh.util.concatenate(body), figures={"size": CAD},
                mates=[Mate("J1", "header", "-z", mid, False, pins, None if pin1 is None else pins[pin1], CAD)])


def put(guest, text=None, host=PI, **kw):
    parts, rows = boardstack.stack([host, guest], {guest.id: guest.name if text is None else text}, **kw)
    return parts, rows[0]


@pytest.mark.parametrize("text, onto", [
    ("Side PCB, rev 9 (HDMI, audio), plugs onto the Pi's side ports", "the Pi's side ports"), ("Relay board, sits on the 40-pin header", "the 40-pin header"),
    ("Sense HAT", ""), ("Adafruit FeatherWing OLED", ""), ("Main board, battery plugs into J3", None), ("Main PCB", None), ("What a chat board", None),
    ("Board, mounts on the heatsink", None)])
def test_what_a_line_says_it_plugs_onto(text, onto):
    assert boardstack.plugs_on(text) == onto


def test_pin_1_on_pin_1_and_the_socket_on_the_insulator():
    # pin 1 of a HAT is over the Pi's: inner row, the end with the card. Holes are listed inner row first here
    (pi, q), row = put(hat(pin1=0))
    assert q.on == "pi-4b" and row["off"] < 0.01
    top = q.solid.bounds[1][2]
    assert top == pytest.approx(1.4 + 2.5 + 8.5 + 1.6, abs=0.01)                          # laminate, insulator, socket, the HAT's own laminate
    assert np.allclose(q.solid.bounds[:, :2], [[-42.5, -28.0], [22.5, 28.0]], atol=0.02)      # 65 x 56 over the Pi from the card's end, as the HAT drawing has it


def test_which_end_is_pin_1_is_asked_when_nothing_settles_it():
    asked = []
    (_, q), row = put(hat(name="Relay board"), "Relay board, plugs onto the 40-pin header", ask=lambda *a: asked.append(a))
    assert q.on is None and "pin 1" in row["open"] and asked[0][0] == "hat.onto" and asked[0][4] == "apart"
    ways = [put(hat(name="Relay board"), "Relay board, plugs onto the 40-pin header", ask=lambda *a, k=k: k)[0][1] for k in ("1", "2")]
    ends = sorted(w.solid.bounds[1][1] for w in ways)
    assert ends == pytest.approx([28.0, 28.0 - 3.5 + 52.5], abs=0.05)                        # over the Pi, or out past it on the header's side
    (_, q), row = put(hat(name="Relay board"), "Relay board, plugs onto the 40-pin header", ask=lambda *a: "apart")
    assert q.on is None and row["said"] == "apart"
    with pytest.raises(ValueError, match="hat.onto"):
        put(hat(name="Relay board"), "Relay board, plugs onto the 40-pin header", ask=lambda *a: "3")


def test_a_hat_lies_over_its_pi_and_a_form_settles_the_rest():
    (_, q), row = put(hat())                                                                   # the list calls it a HAT: the standard says over the Pi
    assert q.solid.bounds[1][1] == pytest.approx(28.0, abs=0.02) and "HAT board mechanical" in row["from"]
    (_, q), row = put(hat(name="Relay board"), "Relay board, plugs onto the 40-pin header", room=(95, 62, 30))
    assert q.solid.bounds[1][1] == pytest.approx(28.0, abs=0.02) and "the form" in row["not"][0]


def test_what_stands_in_the_way_lifts_it_or_leaves_it_out():
    # a chip under the HAT 1 mm too deep for the DSI socket (5.5 mm over the Pi): it rests there, its pins still 5 mm in
    deep = 8.5 + 2.5 - 5.5 + 1.0
    (_, q), row = put(hat(pin1=0, low=([2.0, 20.0, -deep], [5.0, 30.0, 0.0])))
    assert q.solid.bounds[1][2] == pytest.approx(14.0 + 1.0, abs=0.05) and "touch first" in row["height"]
    (_, q), row = put(hat(pin1=0, low=([2.0, 20.0, -deep - 3.0], [5.0, 30.0, 0.0])))              # 4 mm too deep: 2 mm of pin is no joint
    assert q.on is None and "runs into" in row["open"]


def side(gap=0.0):
    """A board beside the Pi with a USB-C and an audio plug, spaced as the Pi's ports, and one port of its own. gap: mm the audio plug is off."""
    au = -42.8 - gap
    body = [_box([-60, 0, -0.5], [10, 40, 0.5]), _box([-4.12, -8.0, -1.2], [4.12, 1.0, 1.2]), _box([au - 1.75, -14.0, -0.5], [au + 1.75, 1.0, 3.0]),
            _box([-6.0, -1.0, -3.0], [6.0, 3.0, 3.0]), _box([-62.0, 10.0, 0.0], [-55.0, 19.0, 3.2])]
    plug = lambda i, k, x, y, z: Mate(i, k, "-y", [x, y, z], True, source=CAD)
    slot = [[-4.4, -1.6], [4.4, -1.6], [4.4, 1.6], [-4.4, 1.6]]
    return Part("side", "Side board", "board", solid=trimesh.util.concatenate(body), mates=[plug("p1", "usb-c", 0, -8.0, 0), plug("p2", "audio-3.5", au, -14.0, 1.3)],
                mouths=[Mouth("out", "-x", [-62.0, 14.5, 1.6], slot, "usb-c", source=CAD)])


def test_plugs_go_into_their_ports_as_far_as_the_first_shoulder():
    (pi, q), row = put(side(), "Side board, plugs into the Pi's side ports")
    assert q.on == "pi-4b" and sorted(b[0] for b in row["by"]) == ["audio-3.5", "usb-c"]
    # the audio plug is 14 mm to the board it stands on, and is home first: the USB-C one, 6 mm shorter, in a socket 1.31 mm further back, is in 6.69 of its 7
    assert "shoulder" in row["height"] and "audio-3.5 14.0 mm" in row["height"] and "usb-c 6.7 mm" in row["height"]
    assert {m.id for m in pi.mouths} == {"hdmi-d", "hdmi-d-2", "rj45", "usb-a-stack", "usb-a-stack-2", "microsd"}           # those two are taken
    out, = q.mouths
    k = np.array(row["turn"]) @ [-1, 0, 0]
    assert out.face == ("+x" if k[0] > 0 else "-x") and np.allclose(out.centre, np.array(row["turn"]) @ [-62.0, 14.5, 1.6] + row["move"], atol=1e-3)


def test_plugs_that_do_not_line_up_are_a_question():
    (_, q), row = put(side(gap=2.0), "Side board, plugs into the Pi's side ports")
    assert q.on is None and row["open"]


def test_only_boards_whose_lines_say_so_are_moved():
    b = hat(name="Relay board")
    parts, rows = boardstack.stack([PI, b], {"hat": "Relay board"})
    assert rows == [] and parts[1] is b
    alone, rows = boardstack.stack([dataclasses.replace(b, name="Relay HAT")], {"hat": "Relay HAT"})
    assert alone[0].on is None and "no board on the list" in rows[0]["open"]


def test_a_kicad_board_says_which_is_pin_1():
    on, _ = devboards.on_board([], os.path.join(os.path.dirname(__file__), "data", "kicad", "sensor-board.kicad_pcb"))
    m, = on.part.mates
    assert m.male and m.face == "+z" and len(m.pins) == 4 and m.pin1 == m.pins[0]
    assert np.allclose(np.diff(np.array(m.pins), axis=0)[:, 1], -2.54, atol=1e-3)


def test_a_stack_in_a_brief_is_boards_installed_on_one_another(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from loadpath import product
    _box([-60, -40, -20], [60, 90, 20]).export(tmp_path / "form.stl")
    slot = [[-4.5, -1.6], [4.5, -1.6], [4.5, 1.6], [-4.5, 1.6]]
    mass = {"size": CAD, "mass": Figure(0.02, "given")}
    li = lambda n, name: SimpleNamespace(n=n, name=name, text=name, role="place", why="", quantity=1, refs=[], mpn=None, maker=None, size=None, mass=None, file=None, raw={})

    def go(guest, **k):
        guest = dataclasses.replace(guest, figures=mass, mouths=[Mouth("out", "+x", [65.0, 20.0, 2.0], slot, "usb-c", source=CAD)])
        pi, lines = devboards.find(li(1, "Raspberry Pi 4 Model B")), [li(1, "Raspberry Pi 4 Model B"), li(2, guest.name)]
        seen = {}

        def match(ps, form, openings=None):
            seen.update({p.id: p for p in ps})
            hole = lambda m, i: {"id": i, "face": m.face, "centre": m.centre, "outline": [[1.2 * a, 1.2 * b] for a, b in m.outline]}
            got = [(p.id, m) for p in ps for m in p.mouths if m.id in ("rj45", "out") and (p.on or p.id == "pi-4b")]
            return {"matched": [{"part": p, "mouth": m.id, "opening": hole(m, f"{m.face}{i + 1}")} for i, (p, m) in enumerate(got)], "proposed": [], "idle": []}
        reader = SimpleNamespace(read_bom=lambda src, base_dir=None: lines, resolve=lambda ls, **_: {"parts": [pi, guest], "missing": []})
        monkeypatch.setattr(product, "_piece", {"bom": reader, "portopenings": SimpleNamespace(match=match), "boardstack": boardstack}.get)
        return *product.make_brief(str(tmp_path / "form.stl"), [], str(tmp_path / "out"), use="table", material="pa12", process="mjf", **k), seen
    brief, rep, seen = go(hat(pin1=0))
    assert rep["ready"] and seen["hat"].on == "pi-4b" and rep["stacks"][0]["on"] == "pi-4b"
    by = {c["id"]: c for c in brief["components"]}
    assert by["hat"]["installedOn"] == "pi-4b" and by["pi-4b"]["place"] == "auto"
    # each hole on the board whose port is there, not all of them on the one at the bottom
    mine = {i: {i, *(k for k, c in by.items() if c.get("installedOn") == i and k not in ("hat", "pi-4b"))} for i in ("hat", "pi-4b")}
    holes = {i: {o for k in ks for o in [*by[k].get("through", []), (by[k].get("alignTo") or {}).get("opening")] if o} for i, ks in mine.items()}
    assert holes == {"pi-4b": {"xmax1"}, "hat": {"xmax2"}}
    assert "Plugged together: hat on pi-4b" in product.describe(rep)
    loose = hat(name="Relay board, plugs onto the 40-pin header")
    brief, rep, _ = go(loose)
    ask, = [m for m in rep["missing"] if m["id"] == "hat.onto"]
    assert not rep["ready"] and ask["blocks"] and ask["offer"] == "apart"
    brief, rep, _ = go(loose, accept=["hat.onto"])
    assert "installedOn" not in next(c for c in brief["components"] if c["id"] == "hat")
