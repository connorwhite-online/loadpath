"""What goes into a board's empty sockets (loadpath/sockets.py), on boards written here and on the sheets in data/parts.json.

Held against a maker's own assembly: the room multisensor's STEP has its radars on. In the frame of its board file, with the modules on J6, J3 and J4 off its
list alone: LD2450 x 11.29 to 26.29 (the maker's 11.3 to 26.3), y -22.0 to 22.0 (-22.0 to 22.0), its board's underside 7.35 mm out (7.35); SEN0609 x -13.56 to 12.44
(-13.58 to 12.42), y -0.84 to 29.16 (-0.84 to 29.16), 6.60 out (6.74); LD2410B x 11.27 to 18.27 (11.25 to 18.25), 7.10 out (7.23). Simulated: nothing here was fitted by hand."""
# ci-group: fitting
from types import SimpleNamespace

import numpy as np
import pytest

from loadpath import partlib, sockets
from loadpath.devboards import on_board


class Say:
    """product._Say, the part of it that sockets.py uses."""
    waiting = ()

    def __init__(self, **answers):
        self.answers, self.used, self.took, self.asked = {k.replace("__", "."): v for k, v in answers.items()}, set(), {}, []

    def take(self, id, what, value, basis):
        self.took[id] = value, basis
        return True

    def ask(self, id, what, why, ask, blocks, offer=None, basis=None):
        self.asked.append((id, ask, blocks))
        return None, None


def line(n, name, refs=(), mpn="", text="", file=None):
    return SimpleNamespace(n=n, name=name, text=f"{name} {text} {mpn}", refs=list(refs), mpn=mpn, maker="", size=None, mass=None, file=file, quantity=1)


def footprint(name, ref, value, at, pads, angle=0, layer="B.Cu", descr=""):
    return (f'(footprint "{name}" (layer "{layer}") (at {at[0]} {at[1]} {angle}) (property "Reference" "{ref}") (property "Value" "{value}") (property "Description" "{descr}") '
            + " ".join(f'(pad "{n}" smd rect (at {x} {y} {angle}) (size 1 1) (layers "{layer}") (net {k + 1} "{net}"))' for k, (n, x, y, net) in enumerate(pads)) + ")")


def socket24(ref, nets, at=(40, 20), value="LD2450", angle=0):
    """KiCad's 2 x 4 surface-mounted 2 mm socket: its pads 6.25 mm apart across, its contacts 2."""
    pads = [(str(2 * i + 1), -3.125, -3 + 2 * i, nets[2 * i]) for i in range(4)] + [(str(2 * i + 2), 3.125, -3 + 2 * i, nets[2 * i + 1]) for i in range(4)]
    return footprint("Connector_PinSocket_2.00mm:PinSocket_2x04_P2.00mm_Vertical_SMD", ref, value, at, pads, angle)


GOOD = ["", "GND", "", "", "/TX", "", "/RX", "+5V"]                 # DM GND, DP PA9, TX 3V3, RX 5V: as the LD2450's own rows run


def board(tmp_path, *feet, size=(80, 60)):
    f = tmp_path / "b.kicad_pcb"
    f.write_text(f'(kicad_pcb (general (thickness 1.6)) (gr_rect (start 0 0) (end {size[0]} {size[1]}) (layer "Edge.Cuts")) ' + " ".join(feet) + ")")
    return str(f)


def filled(f, lines=(), parts=(), **answers):
    opts = {"file": f, "heights": sockets.heights(lines)}
    b = on_board(lines, opts, known=sockets.soldered)[0].part
    b.id, b.name, say = "board", "main board", Say(**answers)
    got, ends = sockets.fill([b, *parts], {"board": opts}, lines, {}, say)
    return {p.id: p for p in got}, {e["ref"]: e for e in ends}, say


J6 = line(2, "LD2450", ["J6"], "79109-1003", "Socket, 8 position, 02x04")


def test_a_module_known_by_name_stands_on_its_socket_ground_on_ground(tmp_path):
    parts, ends, say = filled(board(tmp_path, socket24("J6", GOOD)), [J6])
    m, e = parts["ld2450"], ends["J6"]
    assert m.on == "board" and e["to"] == "ld2450" and not say.asked and "board.J6" in say.took
    assert e["move"][2] == pytest.approx(-7.35)                      # on the underside, the face at z = 0: Molex's 4.65 mm of socket and 2.70 of its header, which it gives as 7.35 mated
    assert m.solid.bounds[1][2] == pytest.approx(-3.65, abs=0.01)     # the module's own 3.7 mm socket stands back toward the board
    assert "GND on GND" in e["from"] and np.ptp(m.solid.bounds, axis=0)[:2].max() == pytest.approx(44, abs=0.01)


def test_the_way_round_follows_the_ground_and_not_the_pin_numbers(tmp_path):
    a = filled(board(tmp_path, socket24("J6", GOOD)), [J6])[1]["J6"]
    b = filled(board(tmp_path, socket24("J6", GOOD[::-1])), [J6])[1]["J6"]
    assert np.allclose(np.array(a["turn"])[:2, :2], -np.array(b["turn"])[:2, :2])


def test_a_module_whose_ground_lands_nowhere_is_a_question_that_waits(tmp_path):
    parts, ends, say = filled(board(tmp_path, socket24("J6", ["/A", "/B", "/C", "/D", "/E", "/F", "/G", "/H"])), [J6])
    assert "ld2450" not in parts and "ground" in ends["J6"]["open"]
    assert [(i, b) for i, _, b in say.asked] == [("board.plugs", True)]


def test_one_question_for_the_whole_board_and_none_for_what_is_for_programming(tmp_path):
    feet = [footprint("Connector_PinSocket_2.54mm:PinSocket_1x04_P2.54mm_Vertical", r, v, (x, 20), [(str(i + 1), 0, 2.54 * i, n) for i, n in enumerate(nets)], layer="F.Cu")
            for r, v, x, nets in (("J1", "Conn_01x04", 10, ["GND", "+3V3", "/SDA", "/SCL"]), ("J2", "Conn_01x04", 20, ["GND", "+5V", "/A", "/B"]), ("J3", "SWD", 30, ["GND", "+3V3", "/SWDIO", "/SWCLK"]),
                                  ("J4", "Conn_01x04", 40, ["GND", "+3V3", "/SWDIO", "/SWCLK"]))]
    f = board(tmp_path, *feet)
    _, ends, say = filled(f)
    assert len(say.asked) == 1 and "J1" in say.asked[0][1] and "J2" in say.asked[0][1] and "J3" not in say.asked[0][1]
    assert "program" in ends["J3"]["skip"] and "program" in ends["J4"]["skip"]
    parts, ends, say = filled(f, board__plugs="J1=20x12x4, 3")
    assert not say.asked and ends["J2"]["to"] == "none" and "board.plugs" in say.used
    m = parts[ends["J1"]["to"]]
    assert m.on == "board" and m.value("mass") == pytest.approx(0.003) and m.solid.bounds[0][2] == pytest.approx(1.6 + 8.5 + 2.5)
    assert filled(f, board__plugs="none")[1]["J1"]["to"] == "none"
    with pytest.raises(ValueError):
        filled(f, board__plugs="J9=20x12x4")
    with pytest.raises(ValueError):
        filled(f, board__plugs="J1=a thing nobody knows")


def test_what_the_list_has_is_at_the_end_of_a_lead(tmp_path):
    cell = partlib.find(line(5, "LiPo 503035 500 mAh"))
    f = board(tmp_path, footprint("Connector_JST:JST_PH_S2B-PH-SM4-TB_1x02-1MP_P2.00mm_Horizontal", "J1", "BATT", (10, 20), [("1", -1, 0, "+BATT"), ("2", 1, 0, "GND")], layer="F.Cu"))
    parts, ends, say = filled(f, parts=[cell])
    assert ends["J1"]["to"] == cell.id and ends["J1"]["how"] == "lead" and not say.asked and len(parts) == 2


def test_holes_for_wires_have_their_speaker_at_the_far_end_and_no_connector_on_the_board(tmp_path):
    f = board(tmp_path, footprint("Connector_PinHeader_2.00mm:PinHeader_1x02_P2.00mm_Vertical", "J5", "SPKR", (10, 20), [("1", 0, 0, "/SPK+"), ("2", 0, 2, "/SPK-")], layer="F.Cu"))
    parts, ends, say = filled(f, [line(3, "SPKR", ["J5"], "CMS-251437-24SP-X8", "Solder Holes for up to 24 ga wire")])
    s = parts[ends["J5"]["to"]]
    assert s.kind == "speaker" and s.on is None and ends["J5"]["how"] == "wires" and not say.asked
    assert parts["board"].solid.bounds[1][2] == pytest.approx(1.6 + sockets.JOINT)
    assert parts["board"].value("mass") < 0.02                       # the speaker is not weighed with the board


def test_two_sockets_on_one_set_of_signals_take_one_module_and_get_room_for_either(tmp_path):
    five = footprint("Connector_PinSocket_1.27mm:PinSocket_1x05_P1.27mm_Vertical_SMD_Pin1Right", "J4", "LD2410", (60, 20),
                     [(str(i + 1), 1.5 if i % 2 == 0 else -1.5, 1.27 * (i - 2), n) for i, n in enumerate(["/OUT", "/TX", "/RX", "GND", "+5V"])])
    _, ends, say = filled(board(tmp_path, socket24("J6", GOOD), five), [J6, line(3, "LD2410", ["J4"], "RSM-105-02-S-S", "Generic connector, 1.27mm spacing")])
    assert ends["J4"]["insteadOf"] == ["ld2450"] and "either" in say.took["board.J4"][1] and not say.asked


def test_a_soldered_sensor_is_as_wide_as_its_lens(tmp_path):
    f = board(tmp_path, footprint("EKMC:EKMC163111", "U15", "EKMC1603111", (40, 30), [("1", -2.5, 0, "A"), ("2", 0, 2.5, "B"), ("3", 2.5, 0, "C"), ("4", 0, -2.5, "")]))
    lines = [line(4, "EKMC1603111", ["U15"], "EKMC1603111")]
    opts = {"file": f, "heights": {}}
    b = sockets.stand(on_board(lines, opts, known=sockets.soldered)[0].part, opts, lines)
    assert b.solid.bounds[0][2] == pytest.approx(-20.2, abs=0.01)    # Panasonic's height
    lens = next(m for m in b.mouths if m.id == "U15")
    assert lens.face == "-z" and np.ptp(np.array(lens.outline), axis=0) == pytest.approx([20.7, 20.7], abs=0.02)
    cut = b.solid.section(plane_origin=[0, 0, -9], plane_normal=[0, 0, 1])
    assert np.ptp(cut.vertices, axis=0)[:2] == pytest.approx([22, 22], abs=0.05)


def test_a_sockets_own_number_goes_before_the_module_named_on_its_row():
    p = partlib.find(J6)
    assert p.kind == "socket" and p.value("size")[2] == 4.65 and partlib.find(line(1, "LD2450")).kind == "sensor"
    assert sockets.heights([line(1, "SEN0609", ["J3"], "CES-105-01-T-S", "Generic connector")]) == {"J3": 5.08}
