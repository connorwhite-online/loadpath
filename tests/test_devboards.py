"""Development boards by name, and a parts list beside its .kicad_pcb (loadpath/devboards.py).
# ci-group: study

Measured 2026-12-31, mm, `python tools/devboards_from_cad.py --steps DIR --check` on the makers' own STEP files, 21 boards (19 of Adafruit's, 2 of
Arduino's), worst of all: outline 0.010, mounting holes 0.000, pin holes 0.013, how far a connector's front is off 0.001, its section there 0.013,
anything of the model standing out of ours 0.053. The Nano ESP32's model draws no holes, and its record says so.
Second sources: Adafruit prints a measured size for 13 of them, which its own models miss by up to 0.8 mm along the USB and 0.9 mm through (leads not
drawn). Seeed's footprint for a XIAO on another board draws the USB 1.510 mm past the edge; the record, from the board's own file, has 1.508.
Raspberry Pi's and Espressif's boards are read off dimensioned drawings: what has a printed dimension is that, the rest within 0.05 to 0.15.
Masses: estimated from volume 0.80 to 1.11 of the published one on 14 of 15 boards, 1.46 on the QT Py ESP32-S3.

`on_board`, on six lists of five open projects (Bitaxe Gamma, Easyduino ESP32S3 and RP2040, LEVIA-H7, MLC4P's assembly list and its whole-product
list; CERN-OHL, not kept here): 198 of 213 lines are on their board with 339 references, none wrong (each line's value is its footprint's, but for
14 test points with none and one line in words, read by eye), none also left to place; the other 15 lines are the MLC4P product's own (a fan, screws, sockets on its panel). None of the six lists gives a height or a mass, so
none of theirs was settled by the list; the rules added to kicad.py for footprint names took the XIAO ESP32S3's own board from 71 assumed heights
of 71 to 23.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loadpath import devboards, kicad  # noqa: E402
from loadpath.connectors import CONNECTORS  # noqa: E402

BOARD = os.path.join(os.path.dirname(__file__), "data", "kicad", "sensor-board.kicad_pcb")


def line(name, n=1, **kw):
    base = {"n": n, "name": name, "text": name, "quantity": 1, "refs": [], "mpn": None, "maker": None, "size": None, "mass": None, "file": None, "raw": {}}
    return SimpleNamespace(**{**base, **kw})


@pytest.mark.parametrize("name, board", [
    ("XIAO ESP32S3", "xiao-esp32s3"), ("Seeed Studio XIAO ESP32-S3", "xiao-esp32s3"), ("XIAO nRF52840 (BLE)", "xiao-nrf52840"),
    ("Raspberry Pi Pico 2 W", "pico-2-w"), ("Pi Pico 2W", "pico-2-w"), ("ESP32-S3-DevKitC-1", "esp32-s3-devkitc-1"),
    ("ESP32-S3-DevKitC-1-N8R8", "esp32-s3-devkitc-1"), ("Raspberry Pi Zero 2 W", "pi-zero-2-w"), ("RPi Zero 2W with headers", "pi-zero-2-w"),
    ("Adafruit QT Py - SAMD21 Dev Board with STEMMA QT", "qt-py-samd21"), ("Adafruit ESP32-S3 TFT Feather - 4MB Flash, 2MB PSRAM, STEMMA QT", "feather-esp32-s3-tft"),
    ("Adafruit HUZZAH32 – ESP32 Feather Board", "huzzah32"), ("Adafruit ESP32 Feather V2", "feather-esp32-v2"), ("Arduino Nano ESP32", "nano-esp32"),
    ("Raspberry Pi Zero 2 W (main board)", "pi-zero-2-w"),
    # the Raspberry Pi family, from its maker's drawings
    ("Raspberry Pi 4 Model B", "pi-4b"), ("RPi 4B 4GB", "pi-4b"), ("Raspberry Pi 4", "pi-4b"), ("Raspberry Pi 4 Computer Model B, 8GB RAM", "pi-4b"),
    ("Raspberry Pi 5", "pi-5"), ("Raspberry Pi 5 (8 GB)", "pi-5"), ("Raspberry Pi 3B+", "pi-3b-plus"), ("Raspberry Pi 3 Model B Plus", "pi-3b-plus"),
    ("Raspberry Pi Pico", "pico"), ("Pico W", "pico-w"), ("Raspberry Pi Pico W", "pico-w"), ("Raspberry Pi Pico 2", "pico-2")])
def test_a_board_by_its_name(name, board):
    p = devboards.find(line(name))
    assert p.id == board and p.placeable and p.kind == "dev-board"
    assert p.solid.is_watertight and p.name == name


@pytest.mark.parametrize("name", [
    "XIAO", "XIAO ESP32S3 Sense", "Seeed XIAO ESP32S3 Plus", "XIAO ESP32C3", "XIAO RP2040", "QT Py", "Raspberry Pi Pico, 2 pcs", "Raspberry Pi Pico WH",
    "Raspberry Pi 3", "Raspberry Pi 3 Model B", "Raspberry Pi 3 Model A+", "Raspberry Pi 4 Model A", "Raspberry Pi 400", "Raspberry Pi Compute Module 4", "Orange Pi 5",
    "Raspberry Pi 4 or 5", "Raspberry Pi 4 / Raspberry Pi 5",
    "Raspberry Pi Pico 2 WH", "Raspberry Pi Zero W", "ESP32-S3-DevKitM-1", "ESP32-S3-DevKitC-1U", "ESP32-S3-DevKitC-1 v1.0", "Feather M4 CAN Express",
    "Adafruit Feather M4", "Arduino Nano", "Nano 33 BLE Sense", "ESP32 dev board", "ESP32-C3 SuperMini", "XIAO ESP32S3 / XIAO ESP32C3",
    "Adafruit ESP32-S3 Feather with 4MB Flash 2MB PSRAM"])
def test_nearly_a_name_is_a_question_and_never_the_nearest_board(name):
    p = devboards.find(line(name))
    assert not p.placeable and not p.mouths
    assert p.missing[0]["ask"].endswith("its size.") and p.missing[0]["why"]


@pytest.mark.parametrize("name", ["LiPo 503035", "M3x8 screw", "USB-C receptacle", "Raspberry Pi Zero case", "Header for Pico 2 W", "FeatherWing OLED", "Pico fuse 2A", "Raspberry Pi 4 case", "Raspberry Pi 5 Active Cooler",
                                  "ESP32-S3-WROOM-1", "Heatsink, Raspberry Pi", "Grove Base for XIAO", "", "0.96 inch OLED", "feather light foam"[8:]])
def test_what_is_no_board_is_left_to_others(name):
    assert devboards.find(line(name)) is None


def test_a_makers_number_and_a_name_have_to_agree():
    assert devboards.find(line("Adafruit board", mpn="5426")).id == "qt-py-esp32-s3"
    assert devboards.find(line("Microcontroller", mpn="ABX00083")).id == "nano-esp32"
    assert devboards.find(line("Pan head screw", mpn="3800")) is None                   # four digits are Adafruit's only where it is named
    p = devboards.find(line("Adafruit QT Py ESP32-S3", mpn="5405"))
    assert not p.placeable and "ESP32-C3" in p.missing[0]["ask"]
    assert not devboards.find(line("Adafruit QT Py ESP32-S3", mpn="5700")).placeable     # Adafruit's, and not one known here
    assert devboards.find(line("Adafruit QT Py ESP32-S3", mpn="C2913202")).placeable     # a distributor's number says nothing of it


def test_every_record_is_whole():
    for k, rec in devboards.boards().items():
        p = devboards.part_of(k)
        assert rec["source"].count("http") >= 1 and rec["from"] in ("cad", "datasheet")
        assert p.solid.is_watertight and p.solid.body_count == 1, k
        w, h, t = rec["size"]
        assert np.allclose(np.ptp(devboards._section(rec["outline"]), axis=0), (w, h), atol=0.01), k
        assert any(m.connector in CONNECTORS for m in p.mouths), k                       # every one of them has a USB socket
        for m in p.mouths:
            axis, out = "xyz".index(m.face[1]), 1 if m.face[0] == "+" else -1
            q = np.asarray(m.outline)
            assert np.allclose(q.max(0) + q.min(0), 0, atol=0.02), (k, m.id)             # about its centre
            if m.use != "look":                                                         # the mouth is where its own body ends that way
                body = next(q["body"] for q in rec["ports"] if q["id"] == m.id)
                ends = [out * e for a, lo, hi, _ in body if a == m.face[1] for e in (lo, hi)]
                assert abs(max(ends) - out * m.centre[axis]) < 0.01, (k, m.id)
            if m.use == "plug":
                edge = (w, h)[axis] / 2
                assert m.centre[axis] * out > edge - 0.1, (k, m.id)                      # a plug gets to it past the edge
        for hole in rec["holes"]:
            assert abs(hole[0]) < w / 2 and abs(hole[1]) < h / 2


def test_the_raspberry_pi_family_as_drawn():
    at = lambda p, i: next(m for m in p.mouths if m.id == i).centre
    p3, p4, p5 = (devboards.part_of(k) for k in ("pi-3b-plus", "pi-4b", "pi-5"))
    # along the 85 mm edge from the end with the card, and up the short one from the edge with the power socket: the printed dimensions
    assert [round(at(p4, i)[0] + 42.5, 2) for i in ("usb-c", "hdmi-d", "hdmi-d-2", "audio-3.5")] == [11.2, 26.0, 39.5, 54.0]
    assert [round(at(p4, i)[1] + 28, 2) for i in ("rj45", "usb-a-stack", "usb-a-stack-2")] == [45.75, 27.0, 9.0]
    assert [round(at(p5, i)[0] + 42.5, 2) for i in ("usb-c", "hdmi-d", "hdmi-d-2")] == [11.2, 25.8, 39.2]
    assert [round(at(p5, i)[1] + 28, 2) for i in ("usb-a-stack", "usb-a-stack-2", "rj45")] == [47.0, 29.1, 10.2]
    assert [round(at(p3, i)[0] + 42.5, 2) for i in ("usb-micro-b", "hdmi-a", "audio-3.5")] == [10.6, 32.0, 53.5]
    for p in (p3, p4, p5):
        m, = p.mates
        assert len(m.pins) == 40 and m.male and m.face == "+z" and m.at == pytest.approx([-42.5 + 32.5, 28 - 3.5, 1.4 + 2.5])
        assert m.pin1[:2] == pytest.approx([-42.5 + 32.5 - 9.5 * 2.54, 28 - 3.5 - 1.27])                    # the inner row, at the card's end
        assert p.solid.bounds[1][2] == pytest.approx(1.4 + 16.0) and p.figures["thickness"].kind == "assumed"


def test_a_pico_has_a_header_only_when_the_list_says_so():
    assert not devboards.find(line("Raspberry Pi Pico W")).mates
    m, = devboards.find(line("Raspberry Pi Pico W with headers")).mates
    assert m.face == "-z" and len(m.pins) == 40 and m.pin1[:2] == [-8.89, 24.13]


def test_a_usb_c_mouth_is_the_round_shell_and_not_its_box():
    for k in ("xiao-esp32s3", "qt-py-esp32-s3", "feather-esp32-s3", "nano-esp32"):
        m = next(m for m in devboards.part_of(k).mouths if m.connector == "usb-c")
        q = np.asarray(m.outline)
        w, h = np.ptp(q, axis=0)
        area = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1)))
        assert 8.9 < w < 9.05 and 3.1 < h < 3.3
        assert area < 0.96 * w * h and len(q) > 30


def test_drawn_dimensions_are_kept():
    pico, zero, kit = (devboards.part_of(k) for k in ("pico-2-w", "pi-zero-2-w", "esp32-s3-devkitc-1"))
    at = lambda p, i: next(m for m in p.mouths if m.id == i)
    assert pico.value("board") == [21.0, 51.0] and pico.value("thickness") == 1.0 and pico.figures["thickness"].kind == "datasheet"
    assert sorted(h["at"] for h in pico.value("holes")) == [[-5.7, -23.5], [-5.7, 23.5], [5.7, -23.5], [5.7, 23.5]]
    assert at(pico, "usb-micro-b").centre[1] == pytest.approx(25.5 + 1.3)
    # centres from the left edge: HDMI 12.4, USB 41.4 and 54
    assert [round(at(zero, i).centre[0] + 32.5, 3) for i in ("hdmi-c", "usb-micro-b", "usb-micro-b-2")] == [12.4, 41.4, 54.0]
    assert kit.value("board") == [25.4, 62.74]
    assert {h["screw"] for h in pico.component["mount"]["holes"]} == {"M2"} and {h["screw"] for h in zero.component["mount"]["holes"]} == {"M2.5"}


def test_what_the_maker_does_not_say_is_listed_as_assumed():
    said = {a["what"] for a in devboards.part_of("pi-zero-2-w").assumed}
    assert {"thickness", "holes", "above", "mass", "headers", "mouth hdmi-c"} <= said
    p = devboards.find(line("Adafruit QT Py RP2040", mass=0.0021))
    assert p.figures["mass"].kind == "given" and p.value("mass") == 0.0021
    assert devboards.part_of("qt-py-rp2040").figures["mass"].kind == "datasheet"
    assert any("0.8 mm" in m["what"] for m in devboards.part_of("kb2040").missing)       # the maker's own measure against its own model


def test_headers_go_under_the_board_when_the_line_says_so():
    bare, on = devboards.find(line("Raspberry Pi Pico 2 W")), devboards.find(line("Raspberry Pi Pico 2 W, pre-soldered headers"))
    assert bare.value("below") == 0.0 and on.value("below") == pytest.approx(8.5)
    assert bare.figures["headers"].kind == "assumed" and on.figures["headers"].kind == "given"
    assert devboards.find(line("ESP32-S3-DevKitC-1 (no headers)")).value("below") == 0.0
    assert devboards.find(line("Arduino Nano R4 without headers")).value("headers") == "none"
    assert on.value("mass") > bare.value("mass")


# ------------------------------------------------------------------ a list beside its board
LIST = [line("USB-C receptacle USB4085", 1, refs=["J1"]), line("100nF 0805", 2, refs="C1-C3, C5"), line("ESP32", 3, refs=["U1"]),
        line("LDO SOT-223", 4, refs=["U2"]), line("LiPo 503035", 5), line("M2.5 standoff", 6, refs=["H1", "H2"])]


def test_soldered_lines_are_on_the_board_and_nothing_is_placed_twice():
    on, off = devboards.on_board(LIST, BOARD, known=lambda _: None)
    assert [x.n for x in on] == [1, 2, 3, 4] and [x.n for x in off] == [5, 6]
    assert on.matched[1]["refs"] == ["C1", "C2", "C3", "C5"]
    assert set(on.board_only) == {"C4", "J2", "J3"} and not on.conflicts
    refs = [r for m in on.matched for r in m["refs"]]
    assert len(refs) == len(set(refs))
    assert on.part.kind == "pcb" and on.part.solid.is_watertight
    usb = next(m for m in on.part.mouths if m.connector == "usb-c")
    assert usb.face == "-y" and usb.id == "J1"


def test_a_line_and_a_footprint_that_cannot_be_one_part():
    lines = [line("10uF 0402", 1, refs=["C1"]), line("HDMI socket", 2, refs=["J1"]), line("Fan 30 mm", 3, refs=["U2"]), line("cap 0805", 4, refs=["C2"]),
             line("cap 0805", 5, refs=["C2"]), line("Widget", 6, refs=["Z9"]), line("DNP resistor", 7, refs=["C3"])]
    on, off = devboards.on_board(lines, BOARD, known=lambda _: None)
    assert {c["ref"] for c in on.conflicts} == {"C1", "J1", "U2", "C2"} and not on.settled
    assert [x.n for x in off] == [3, 6]                                                 # a fan is still to place, whatever U2 is
    assert on.list_only == {"Z9": "Widget"} and on.not_fitted == ["C3"] and "C3" not in on.board_only


def test_the_list_tells_what_the_board_does_not(tmp_path):
    text = open(BOARD).read()
    f = tmp_path / "b.kicad_pcb"
    f.write_text(text.replace("SOT-223-3_TabPin2", "REG_X").replace("USB_C_Receptacle_GCT_USB4085", "CONN16").replace("QFN-32-1EP_5x5mm_P0.5mm_EP3.45x3.45mm", "CHIP_Y"))
    lines = [line("USB4085-GF-A USB-C receptacle, 3.2 mm high", 1, refs=["J1"]), line("Regulator", 2, refs=["U2"], size=[6.5, 3.5, 1.6], mass=0.00012),
             line("MCU", 3, refs=["U1"])]
    on, _ = devboards.on_board(lines, f, known=lambda _: None)
    assert (on.before["heights assumed"], on.after["heights assumed"]) == (3, 1)
    assert on.before["masses estimated"] - on.after["masses estimated"] == 1
    assert {(s["ref"], s["what"], s["value"]) for s in on.settled} == {("J1", "height", 3.2), ("J1", "socket", "usb-c"), ("U2", "height", 1.6), ("U2", "mass", 0.00012)}
    assert any(m.connector == "usb-c" for m in on.part.mouths) and on.part.value("heights") == ["U1"]
    # the enclosure reads the same board from the part's own entry
    comps, _, _ = kicad.enclosure_components({"id": "b", **on.part.component}, None, str(tmp_path))
    assert {"b", "b-J1"} <= {c["id"] for c in comps}
    # what the board's own file says is not overruled by the list
    on, _ = devboards.on_board([line("0805 cap, 9 mm high", 1, refs=["C1"])], f, known=lambda _: None)
    assert not on.settled


def test_a_part_numbers_own_figures_are_asked_for(tmp_path):
    from loadpath.partrecord import Figure, Part
    f = tmp_path / "b.kicad_pcb"
    f.write_text(open(BOARD).read().replace("SOT-223-3_TabPin2", "REG_X"))
    known = lambda _: Part("r", "r", "ic", figures={"size": Figure([6.7, 7.0, 1.7], "datasheet", "DS1"), "mass": Figure(1.1e-4, "assumed", "guess")})
    on, _ = devboards.on_board([line("AMS1117", 1, refs=["U2"])], f, known=known)
    assert [(s["what"], s["value"], s["from"]) for s in on.settled] == [("height", 1.7, "DS1")]     # an assumed mass is no better than the board's own estimate


@pytest.mark.parametrize("name, kind", [
    ("Connector_USB:USB_C_Receptacle_GCT_USB4085", "usb-c"), ("USB2.0-TYPE-C", "usb-c"), ("TYPE-C-31-M-12", "usb-c"), ("USB_Micro-B_Molex-105017-0001", "usb-micro-b"),
    ("USB_A_Molex_67643_Horizontal", "usb-a"), ("Jack_3.5mm_CUI_SJ-3523-SMT_Horizontal", "audio-3.5"), ("BarrelJack_CUI_PJ-063AH_Horizontal", "barrel"),
    ("microSD_HC_Hirose_DM3AT-SF-PEJM5", "microsd"), ("HDMI_A_Amphenol_10029449-x01xLF_Horizontal", "hdmi-a"), ("HDMI_Mini-D_X", "hdmi-c"), ("TF-SMD_TF-021B-H265", "microsd"),
    ("JST_SH_SM04B-SRSS-TB_1x04-1MP_P1.00mm_Horizontal", None), ("USBLC6-2SC6 USB ESD", None), ("USB_C_Plug_X", None), ("U.FL-R-SMT-1", None), ("10uF X5R TYPE C", None)])
def test_sockets_that_show_outside(name, kind):
    assert kicad._connector_type(name) == kind


def test_heights_a_footprints_name_gives():
    h = lambda n: kicad._name_height(n)[0]
    assert h("U-FL3P-SMD-2.6X2.6X1.0MM") == 1.0 and h("CP_EIA-3216-10_Kemet-I") == 1.0 and h("C0201") == 0.33 and h("QFN56G-0.4-7X7MM") is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
