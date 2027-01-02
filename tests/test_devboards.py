"""Development boards by name, and a parts list beside its .kicad_pcb (loadpath/devboards.py).
# ci-group: fitting

The 21 boards of #271, 2026-12-31, worst distance from a second source of the same maker, mm. From files, against the maker's dimensioned drawing: UNO R4 Minima, UNO R4 WiFi,
Nano 33 BLE Rev2, Nano Matter 0.01 (outline, holes), UNO R3 0.01 (holes), 0.2 (USB-B's front) and 0.4 (the jack's, both read off the drawing); Nano 0.22 (the drawing
prints its 17.78 width as 18); Pro Micro RP2350 and ESP32-C3 0.08 (USB's front, printed to 0.05 in); Pro Micro RP2040 has no second source but its own panel file. From drawings:
ESP32-DevKitC V4 0.1, LOLIN S2 Mini 0.00 (outline; its USB and buttons are off a photograph alone), four XIAOs 0.06 between two footprints and 0.3 to the pin-out picture,
Pi Zero and Zero W 0.01, NanoPi NEO Air 0.00 (its page's 40 x 40), Teensy 4.0 and 4.1 0.12; the ESP32-C3-DevKitM-1's module reads 0.04 off its datasheet's size and has no other. Left out: the Nano 33 IoT, whose
board file is 44.00 long and whose drawing says 43.16. The UNO R4s' drawings print 1 mm for a laminate modelled 1.61 and 1.69.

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
    ("Raspberry Pi Pico", "pico"), ("Pico W", "pico-w"), ("Raspberry Pi Pico W", "pico-w"), ("Raspberry Pi Pico 2", "pico-2"),
    # one name, one board: the rest of each family is asked about below
    ("Arduino Nano", "nano"), ("Arduino Nano V3 (ATmega328P)", "nano"), ("Arduino Nano 33 BLE Rev2", "nano-33-ble-rev2"), ("Arduino Nano Matter", "nano-matter"),
    ("Arduino Uno R3", "uno-r3"), ("Arduino UNO Rev3", "uno-r3"), ("Arduino UNO R4 Minima", "uno-r4-minima"), ("Arduino UNO R4 Wi-Fi", "uno-r4-wifi"),
    ("Seeed XIAO RP2040", "xiao-rp2040"), ("XIAO RP2350", "xiao-rp2350"), ("Seeed Studio XIAO ESP32-C3", "xiao-esp32c3"), ("XIAO ESP32C6", "xiao-esp32c6"),
    ("Raspberry Pi Zero", "pi-zero"), ("Raspberry Pi Zero, 1 GHz ought to be enough for anybody.", "pi-zero"), ("Raspberry Pi Zero W", "pi-zero-w"), ("Raspberry Pi Zero WH", "pi-zero-w"),
    ("Raspberry Pi Zero 2 WH", "pi-zero-2-w"), ("Teensy 4.0", "teensy-4.0"), ("PJRC Teensy 4.1 with pins", "teensy-4.1"), ("Lolin/WeMos ESP32-S2 Mini", "lolin-s2-mini"), ("NanoPi Neo Air", "nanopi-neo-air"),
    ("ESP32-DevKitC-32E (ESP32-WROOM-32)", "esp32-devkitc-v4"), ("ESP32-C3-DevKitM-1", "esp32-c3-devkitm-1"),
    ("SparkFun Pro Micro - RP2040", "pro-micro-rp2040"), ("SparkFun Pro Micro RP2350", "pro-micro-rp2350"), ("SparkFun Pro Micro - ESP32-C3", "pro-micro-esp32-c3")])
def test_a_board_by_its_name(name, board):
    p = devboards.find(line(name))
    assert p.id == board and p.placeable and p.kind == "dev-board"
    assert p.solid.is_watertight and p.name == name


@pytest.mark.parametrize("name", [
    "XIAO", "XIAO ESP32S3 Sense", "Seeed XIAO ESP32S3 Plus", "XIAO RP2040 Plus", "XIAO SAMD21", "Teensy", "Teensy 3.2", "NanoPi NEO", "NanoPi R4S", "ESP32-DevKitC V4", "ESP32-DevKitC-VE", "ESP32-DevKitC-32UE", "ESP32-C3-DevKitC-02", "ESP32 S2 Mini",
    "Raspberry Pi Zero or Zero 2 W", "QT Py", "Raspberry Pi Pico, 2 pcs", "Raspberry Pi Pico WH",
    "Raspberry Pi 3", "Raspberry Pi 3 Model B", "Raspberry Pi 3 Model A+", "Raspberry Pi 4 Model A", "Raspberry Pi 400", "Raspberry Pi Compute Module 4", "Orange Pi 5",
    "Raspberry Pi 4 or 5", "Raspberry Pi 4 / Raspberry Pi 5",
    "Raspberry Pi Pico 2 WH", "ESP32-S3-DevKitM-1", "ESP32-S3-DevKitC-1U", "ESP32-S3-DevKitC-1 v1.0", "Feather M4 CAN Express",
    "Arduino Uno", "Arduino Uno R4", "Arduino Nano Every", "Arduino Nano USB-C", "Arduino Nano clone", "Arduino Nano 33 IoT", "Nano 33 BLE", "Arduino Nano 33 BLE Sense Rev2", "Arduino Pro Micro",
    "Pro Micro RP2040", "SparkFun Pro Micro", "SparkFun Qwiic Pro Micro USB-C", "SparkFun Pro Micro RP2040 or pin-compatible USB-C Pro Micro RP2040 controller", "Arduino Uno R3 USB-C",
    "Adafruit Feather M4", "Nano 33 BLE Sense", "ESP32 dev board", "ESP32-C3 SuperMini", "XIAO ESP32S3 / XIAO ESP32C3",
    "Adafruit ESP32-S3 Feather with 4MB Flash 2MB PSRAM"])
def test_nearly_a_name_is_a_question_and_never_the_nearest_board(name):
    p = devboards.find(line(name))
    assert not p.placeable and not p.mouths
    assert p.missing[0]["ask"].endswith("its size.") and p.missing[0]["why"]


@pytest.mark.parametrize("name", ["LiPo 503035", "M3x8 screw", "USB-C receptacle", "Raspberry Pi Zero case", "Header for Pico 2 W", "FeatherWing OLED", "Pico fuse 2A", "Raspberry Pi 4 case", "Raspberry Pi 5 Active Cooler",
                                  "ESP32-S3-WROOM-1", "Heatsink, Raspberry Pi", "Nano SIM holder", "Jetson Nano", "Uno cards", "Arduino Uno case", "Grove Base for XIAO", "", "0.96 inch OLED", "feather light foam"[8:]])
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
        assert any(m.connector in CONNECTORS or m.connector in ("usb-b", "usb-mini-b") for m in p.mouths), k      # a USB socket on every one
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


def _holes(k):
    """Every drilled place of a record from its outline's lower left corner: the mounting holes, then the rows' first pins."""
    r = devboards.boards()[k]
    w, h = np.array(r["size"][:2]) / 2
    return np.array([[x + w, y + h] for x, y, _ in r["holes"]]), np.array([[x + w, y + h] for x, y, *_ in r["rows"]]).reshape(-1, 2)


# what each maker prints on its own dimensioned drawing, beside the file the record was measured from: the size, the mounting holes from the lower left corner,
# their diameter, and how far off the record may be. Arduino's: datasheet/assets of docs-content; SparkFun's: docs/assets/board_files, in inches.
PRINTED = {
    "nano": ((43.2, 18.0), [(1.27, 1.27), (41.91, 1.27), (1.27, 16.51), (41.91, 16.51)], 1.8, 0.23),                # it prints 18 for 17.78 and 1.8 for 1.65
    "nano-33-ble-rev2": ((43.18, 17.78), [(1.27, 1.27), (41.91, 1.27), (1.27, 16.51), (41.91, 16.51)], 1.66, 0.01),
    "nano-matter": ((43.18, 17.78), [(1.27, 1.27), (41.91, 1.27), (1.27, 16.51), (41.91, 16.51)], 1.65, 0.01),
    "uno-r3": ((68.58, 53.34), [(15.24, 50.8), (13.97, 2.54), (66.04, 7.62), (66.04, 35.56)], 3.2, 0.01),
    "uno-r4-minima": ((68.58, 53.34), [(15.24, 50.8), (13.97, 2.54), (66.04, 7.62), (66.04, 35.56)], 3.2, 0.01),
    "uno-r4-wifi": ((68.58, 53.34), [(15.24, 50.8), (13.97, 2.54), (66.04, 7.62), (66.04, 35.56)], 3.2, 0.01),
    "pro-micro-rp2350": ((1.30 * 25.4, 0.70 * 25.4)[::-1], [], None, 0.01), "pro-micro-esp32-c3": ((0.70 * 25.4, 1.30 * 25.4), [], None, 0.01)}


@pytest.mark.parametrize("k", PRINTED)
def test_the_files_boards_against_their_makers_printed_dimensions(k):
    size, holes, dia, tol = PRINTED[k]
    r = devboards.boards()[k]
    assert np.allclose(r["size"][:2], size, atol=tol)
    ours, _ = _holes(k)
    assert len(ours) == len(holes)
    for q in holes:
        assert np.min(np.hypot(*(ours - q).T)) < 0.011
    assert dia is None or np.allclose([h[2] for h in r["holes"]], dia, atol=tol)


def test_ports_and_pins_against_the_printed_ones():
    at = lambda k, i: np.array(next(p["at"] for p in devboards.boards()[k]["ports"] if p["id"] == i)[:2]) + np.array(devboards.boards()[k]["size"][:2]) / 2
    # SparkFun, inches: the first pin 0.05 in from both edges, the last 1.15 along, the USB 0.05 past the edge; on the C3 0.35 and 0.80 on, its buttons 0.15 and 0.40 in
    for k, first, n in (("pro-micro-rp2350", 0.05, 12), ("pro-micro-esp32-c3", 0.35, 9)):
        _, pins = _holes(k)
        assert sorted(pins[:, 0]) == pytest.approx([1.27, 17.78 - 1.27], abs=0.01) and pins[:, 1] == pytest.approx([first * 25.4] * 2, abs=0.01)
        assert {q[4] for q in devboards.boards()[k]["rows"]} == {n}
        assert at(k, "usb-c") == pytest.approx([0.35 * 25.4, 1.35 * 25.4], abs=0.09)
    assert at("pro-micro-esp32-c3", "button-2") == pytest.approx([0.15 * 25.4, 0.90 * 25.4], abs=0.01)
    # Arduino: the USB-C's near side 0.73 + 6.4 + 3.88 from the top edge, 3 mm high; the sockets 8.5
    for k in ("uno-r4-minima", "uno-r4-wifi"):
        assert at(k, "usb-c")[1] + 4.47 == pytest.approx(53.34 - 0.73 - 6.4 - 3.88, abs=0.02)
        assert devboards.boards()[k]["sockets"]["height"] == 8.5 and sum(q[4] for q in devboards.boards()[k]["sockets"]["rows"]) == 32
    # read off the drawings, not printed: the fronts of the Nano's and the UNO R3's sockets, within 0.15 and the jack 0.4 off
    assert at("nano", "usb-mini-b")[0] == pytest.approx(-1.84, abs=0.02) and at("uno-r3", "usb-b")[0] == pytest.approx(-6.5, abs=0.2) and at("uno-r3", "barrel")[0] == pytest.approx(-1.56, abs=0.41)


def test_the_drawn_boards_against_a_second_source_of_their_makers():
    B = devboards.boards()
    size = lambda k: np.ptp(devboards.part_of(k).solid.bounds, axis=0)
    at = lambda k, i: np.array(next(p["at"] for p in B[k]["ports"] if p["id"] == i)[:2])
    # Espressif's photograph of the DevKitC V4 with sizes on it (esp-dev-kits, docs/_static/esp32-devkitc/esp32-devkitc-v4-dimensions-back.jpg): 48.2 x 27.9, 54.4 with the module
    k = "esp32-devkitc-v4"
    assert np.allclose(B[k]["size"][:2], (27.9, 48.2), atol=0.07) and devboards.part_of(k).solid.bounds[1][1] + 24.13 == pytest.approx(54.4, abs=0.11)
    # the LOLIN's page prints 34.3 x 25.4, the XIAOs' 21 x 17.8
    assert np.allclose(B["lolin-s2-mini"]["size"][:2], (25.4, 34.3), atol=0.01)
    # Seeed's other footprint of each XIAO (-DIP; the record is from -SMD and its page): the middle pins' rows 15.24 apart, the last pin and the USB's front from the board's far edge
    for k, front in (("xiao-rp2040", 1.40), ("xiao-rp2350", 2.05), ("xiao-esp32c3", 1.50), ("xiao-esp32c6", 1.50)):
        assert B[k]["size"][:2] == [17.8, 21.0] and np.allclose([20.975, 17.8], B[k]["size"][1::-1], atol=0.03)
        assert at(k, "usb-c") == pytest.approx([0.0, 10.5 + front], abs=0.04)
        assert {(r[0], r[1]) for r in B[k]["rows"] if abs(r[0]) < 8} == {(7.62, -7.68), (-7.62, -7.68)}
    # the two Zeros' drawings print the same holes and sockets as the Zero 2 W's
    for k in ("pi-zero", "pi-zero-w"):
        assert np.allclose(B[k]["holes"], B["pi-zero-2-w"]["holes"]) and all(at(k, i) == pytest.approx(at("pi-zero-2-w", i), abs=0.02) for i in ("hdmi-c", "usb-micro-b", "usb-micro-b-2"))
        assert at(k, "microsd")[1] + 15 == pytest.approx(16.9) and at("pi-zero-2-w", "microsd")[1] + 15 == pytest.approx(16.9, abs=0.02)
    # Teensy: everything printed on one drawing; the button's middle is 0.12 off in PJRC's picture of where the parts go
    for k, button, L in (("teensy-4.0", 29.21, 35.56), ("teensy-4.1", 41.66, 60.96)):
        x = at(k, "button")[0] + L / 2
        assert B[k]["size"] == [L, 17.78, 1.57] and x == pytest.approx(button + 1.27, abs=0.01) and at(k, "usb-micro-b")[0] == pytest.approx(-L / 2 - 0.7)


def test_headers_are_a_property_of_the_board():
    of = lambda name, **kw: devboards.find(line(name, **kw))
    nano, uno = of("Arduino Nano"), of("Arduino Uno R3")
    assert nano.value("headers") == "fitted" and nano.value("below") == pytest.approx(8.5) and np.ptp(nano.solid.bounds[:, 2]) == pytest.approx(18.6, abs=0.01)      # its drawing's height over all
    assert uno.value("headers") == "sockets" and uno.value("header height") == 8.5 and not uno.mates[0].male and len(uno.mates[0].pins) == 32
    # the same board is sold both ways under two numbers
    bare, on = of("Arduino Nano 33 BLE Rev2", mpn="ABX00071"), of("Arduino Nano 33 BLE Rev2", mpn="ABX00072")
    assert (bare.value("headers"), on.value("headers")) == ("none", "fitted") and bare.figures["headers"].kind == on.figures["headers"].kind == "given"
    assert bare.value("below") == 0.0 and on.value("below") == pytest.approx(8.5) and on.figures["header height"].kind == "assumed"
    # the list's own height wins
    tall = of("Raspberry Pi Pico with 10.5 mm headers")
    assert tall.value("below") == pytest.approx(10.5) and tall.figures["header height"].kind == "given"
    assert of("Raspberry Pi Pico with headers, 2.54 mm pitch").value("below") == pytest.approx(8.5)
    assert any(m["what"] == "headers" for m in of("Raspberry Pi Pico with female headers").missing)
    # a Zero's header is soldered on top, as a Pi 4's
    zero = of("Raspberry Pi Zero 2 W with headers")
    assert zero.value("below") < 2.0 and zero.mates[0].face == "+z" and len(zero.mates[0].pins) == 40 and not of("Raspberry Pi Zero 2 W").mates


def test_heat_is_the_makers_own_figure_or_none():
    assert devboards.part_of("pi-4b").value("watts") == pytest.approx(0.6 * 5.1) and devboards.part_of("pi-4b").figures["watts"].kind == "datasheet"
    assert devboards.part_of("uno-r4-minima").value("maxTemp") == 85 and devboards.part_of("xiao-esp32s3").value("watts") is None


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


def _holed(tmp_path, *more):
    """The test board with `more` footprints on it: (name, reference, x, y, drill) in KiCad's place."""
    f = tmp_path / "h.kicad_pcb"
    extra = "".join(f'(footprint "{n}" (layer "F.Cu") (at {x} {y}) (property "Reference" "{r}" (at 0 0) (layer "F.SilkS")) (pad "" np_thru_hole circle (at 0 0) (size {d} {d}) (drill {d}) (layers "*.Cu" "*.Mask")))\n'
                    for n, r, x, y, d in more)
    text = open(BOARD).read().rstrip()
    f.write_text(text[:-1] + extra + ")")
    return f


def test_a_kicad_boards_holes_heat_and_ports_come_with_it_and_a_hole_that_takes_no_screw_does_not(tmp_path):
    b = kicad.load_board({"kicad": {"file": BOARD, "power": {"U2": 0.4}}})
    chip, (x0, y0) = next(p for p in b["parts"] if p["ref"] == "U1"), b["origin"]
    over = [round(x0 + chip["at"][0], 2), round(y0 - chip["at"][1], 2)] if "at" in chip else [x0 + np.mean(chip["plan"], axis=0)[0], y0 - np.mean(chip["plan"], axis=0)[1]]
    f = _holed(tmp_path, ("lib:ToolingHole_3.2mm", "H8", x0, y0 + 9, 3.2), ("MountingHole:MountingHole_2.7mm_M2.5", "H9", *over, 2.7))
    on, _ = devboards.on_board([], {"file": str(f), "power": {"U2": 0.4}}, known=lambda _: None)
    p, own = on.part, [h for h in b["holes"] if h["screw"]]
    assert own and [h["at"] for h in p.component["mount"]["holes"]] == [h["at"] for h in own] and p.component["mount"]["thickness"] == b["thickness"]
    told = {h["ref"]: h.get("why") for h in p.value("holes")}
    assert "Tooling" in told["H8"] and "U1" in told["H9"] and len(told) == len(own) + 2 and p.figures["holes"].kind == "cad"
    assert p.value("conductivity") == b["conductivity"] and p.figures["conductivity"].kind == "assumed"
    assert p.value("watts") == pytest.approx(0.75) and p.figures["watts"].kind == "given" and not [m for m in p.missing if m["what"] == "watts"]      # U1's own field, 0.35
    assert {q["id"]: q["direction"] for q in p.component["ports"]}["J1"] == "-y"
    # what only the file says is its own, and the question names what else makes heat
    cold = devboards.on_board([], BOARD, known=lambda _: None)[0].part
    assert (cold.value("watts"), cold.figures["watts"].kind) == (0.35, "cad") and "U2" in next(m for m in cold.missing if m["what"] == "watts")["why"]


PI = "| Item | Qty | Notes |\n|---|---|---|\n| Raspberry Pi 4 Model B | 1 | |\n"


@pytest.mark.parametrize("rows, how, screwed, whose", [
    ("", None, False, None),
    ("| M2.5 Screws | 8 | PCB mounting |", "given", True, None),
    ("| M2x5mm Screws | 4 | Secure the board to the case |", "given", True, None),
    ("| M2.5x6 button head screws | 40 | |\n| Case button | 3 | 3D printed |", "assumed", True, None),
    ("| Speaker enclosure | 1 | 3D printed, mounts to the PCB |\n| Speaker enclosure screws | | M2.5x6mm button head screws |", "assumed", False, "Speaker enclosure"),
    ("| Servo | 1 | SG90 |\n| M2.5 x 5mm machine screws | 10 | Servo horn attachment only |", None, False, None),
    ("| M2.5x12mm bolt | 7 | 2 for the adjustable dovetail mount |", None, False, None),
    ("| M2.5x6 screws | 2 | for the Raspberry Pi |", None, False, None),                  # two for four holes
    ("| M2.5x3 screws | 4 | for the board |", None, False, None),                         # hardly through it
    ("| M3x8 screws | 4 | for the board |", None, False, None),                           # do not pass a 2.7 mm hole
    ("| M2.5 wood screw | 4 | |", None, False, None),
    ("| M2.5x20 screws | 4 | through the back and the board into the lid |", "assumed", False, "the screws that close the housing")])
def test_a_hole_gets_a_screw_only_from_the_list(rows, how, screwed, whose):
    from loadpath.bom import read_bom
    from loadpath.product import _closing_screws
    lines = read_bom(PI + rows)
    got = devboards.screws_for(devboards.find(lines[0]), lines, lines[0], (_closing_screws(lines)[0] or (None,) * 3)[2])
    assert (got["how"], bool(got["mount"]), got["whose"], got["of"]) == (how, screwed, whose, 4) and got["why"]
    if screwed:
        assert len(got["mount"]["holes"]) == 4 and {h["screw"] for h in got["mount"]["holes"]} == {got["size"]}
        long = lines[1].thread[1]
        assert got["mount"].get("threadLength") == (round(long - got["mount"]["thickness"], 2) if long else None)


def test_the_room_sensors_four_holes_are_its_speaker_boxs():
    """Its maker's list and board file (evals/bom): the speaker box's own four screw holes lie on them within 0.05 mm, in evals/interiors/multisensor.py's frame."""
    from loadpath.bom import read_bom
    lines = read_bom(os.path.join(os.path.dirname(devboards.__file__), "evals", "bom", "lists", "multisensor.csv"))
    at = [(-20.25, -8.3), (9.6, 21.4), (-10.25, 21.4), (14.25, -8.3)]
    p = devboards.Part("board", "b", "pcb", component={"mount": {"type": "holes", "thickness": 1.58, "holes": [{"at": list(q), "screw": "M2", "pad": 4.4, "drill": 2.2, "ref": f"MH{i}"} for i, q in enumerate(at)]}})
    got = devboards.screws_for(p, lines, next(k for k in lines if k.file))
    assert got["mount"] is None and got["whose"] == "Speaker enclosure" and "M2x6mm" in got["why"]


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
