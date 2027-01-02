"""
# ci-group: study
Standard parts by name (loadpath/partlib.py): the right part, its true shape, and a source for every figure.

`python3 tests/test_partlib.py --cad` measures the solids against the CAD of the same parts in the open products of
loadpath/evals/interiors (fetched by sha256). On 2026-12-31, mm, as part minus CAD:

    part here              CAD of it                         size, x y z            outline, worst point
    TYPE-C-31-M-12         TinyWATCH's HRO socket             0.00  0.00  0.09       0.03
    UJ20-C-H-G-SMT-3A...   multisensor's TYPE-C-31-M-12       0.00  0.44  0.00       0.01   (its shell alone; ours has its contacts past it, 0.45 mm)
    generic USB-C          multisensor's TYPE-C-31-M-12       0.00 -0.01  0.00       0.01   (its shell alone)
    B3U-1000P-B            multisensor's B3U-1000P-B          0.00  0.00  0.00       0.15   (that model's cap has a flat; Omron draws it round)
    TL3315NF160Q           Ubo Pod's TL3315NF160Q             0.00  0.00 -0.05       (the dome's size is taken from this CAD)
    CP1654                 the Omi's 1654 cell                0.01  0.00 -0.25       -
    3 x 3 mm magnet        the Omi's magnets                  0.00  0.00  0.00       -

TYPE-C-31-M-12 was itself measured on the multisensor's CAD, so that pair is not a test and is not listed.
The Omi's cell with its welded tabs and wires is 6.1 mm tall. The multisensor's speaker is a printed box round one, so it is no test
of a speaker, and TinyWATCH's cell is a box we assumed.
"""
import json
import math
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadpath import partlib  # noqa: E402
from loadpath.partlib import find  # noqa: E402


def line(name, **k):
    return SimpleNamespace(**{**dict(n=3, name=name, text="", mpn="", maker="", refs=[], size=None, mass=None, file=None, quantity=1), **k})


def size(name, **k):
    return find(line(name, **k)).value("size")


def sections(mesh, axis, at):
    n = np.eye(3)[axis]
    s = mesh.section(plane_origin=n * at, plane_normal=n)
    keep = [i for i in range(3) if i != axis]
    return sorted((d[:, keep] for d in s.discrete), key=lambda d: -np.ptp(d, axis=0).prod())


EVERY = [n for n, _, _ in partlib.known()]
BY_CODE = ["LiPo 503035", "CR1220", "LR44", "CP1654", "21700 cell", "USB-C receptacle", "6x6x5 tactile switch", "PTS645SM43SMTR92", "coin motor 1034 vibration",
           "disc magnet 6x2 mm", "S-05-02-N", '0.96" SSD1306 I2C OLED', "TP4056 USB-C charger module", "Cherry MX compatible key switches", "Kailh Choc v1 switch",
           "EC11 rotary encoder 15mm", "EC11 rotary encoder", "SS-12D00G4", "SK12D07VG3"]


@pytest.mark.parametrize("name", EVERY + BY_CODE)
def test_every_part_is_one_closed_solid_the_size_it_says(name):
    p = find(line(name + (" battery" if name in ("AA", "AAA") else ""), maker="LiPol" if name == "LP503035" else ""))
    assert p.solid.is_watertight and p.solid.volume > 0 and p.solid.body_count == 1
    assert np.allclose(p.solid.extents, p.value("size"), atol=2e-3)
    assert 0 < p.value("mass") < 0.1 * p.value("cells", 1)            # kg, not grams (a holder is weighed with its cells in)
    assert p.solid.volume / 1000 * 8 >= p.value("mass") * 1000        # nothing heavier than steel
    for f in p.figures.values():
        assert f.kind == "given" or len(f.ref) > 20, f
        assert f.kind in ("given", "assumed") or re.search(r"https://|manifest\.json", f.ref), f


@pytest.mark.parametrize("name", EVERY + BY_CODE)
def test_a_mouth_is_the_solids_own_section_there(name):
    p = find(line(name + (" battery" if name in ("AA", "AAA") else "")))
    for m in p.mouths:
        axis, sign = "xyz".index(m.face[1]), 1 if m.face[0] == "+" else -1
        c = np.asarray(m.centre)
        if len([q for q in p.mouths if q.face == m.face]) == 1:
            assert abs(p.solid.bounds[int(sign > 0)][axis] - c[axis]) < 1e-3             # it is on the face it looks out of
        else:                                                                            # two sockets need not stand out as far as each other, but nothing is in front of one
            ahead = np.insert(np.asarray(m.outline) * 0.98, axis, 0.0, axis=1) + c
            k = np.eye(3)[axis] * sign
            assert not any(p.solid.contains(ahead + d * k).any() for d in (0.05, 1.0, 5.0)) and p.solid.contains(ahead - 0.1 * k).any()
        loop = np.asarray(m.outline)
        if m.use in ("plug", "press") and name.startswith("TL") is False:
            mid = np.delete(c, axis)
            cut = min(sections(p.solid, axis, c[axis] - sign * 0.05), key=lambda q: (round(np.linalg.norm((q.max(0) + q.min(0)) / 2 - mid), 1), -np.ptp(q, axis=0).prod()))
            assert partlib.outline_gap(loop + mid, cut) < 0.002


def test_no_round_thing_is_drawn_square():
    assert len(EVERY) > 30
    for name in ("USB-C receptacle", "TYPE-C-31-M-12", "DX07S016JA1", "DX07S024JAA"):
        q = np.asarray(find(line(name)).mouths[0].outline)
        w, h = np.ptp(q, axis=0)
        assert abs(w - 8.94) < 1e-6 and 3.1 < h < 3.2
        flat = np.ptp(q[q[:, 0] > w / 2 - 1e-6][:, 1])
        assert flat <= 0.7 + 1e-6                                    # what the standard lets the ends be flat
        corner = [w / 2, h / 2]
        assert np.linalg.norm(q - corner, axis=1).min() > 0.45       # nothing near where a rectangle's corner would be
    for name, d in (("PTS645SM43SMTR92", 3.5), ("B3U-1000P", 1.5), ("CDM-20008", 20.0), ("DM-TFTR128-446", 32.4)):
        q = np.asarray(find(line(name)).mouths[0].outline)
        assert np.allclose(np.hypot(*q.T), d / 2, atol=1e-5)
    q = np.asarray(find(line("CMS-40208N")).mouths[0].outline)       # a racetrack
    assert np.allclose(np.ptp(q, axis=0), [38.9, 19.0]) and np.ptp(q[q[:, 0] > 19.45 - 1e-6][:, 1]) < 0.7


@pytest.mark.parametrize("r", [0.15, 0.93, 1.23, 1.75, 9.5, 16.2])
def test_arcs_are_smooth(r):
    q = np.asarray(partlib.circle(2 * r))
    mid = (q + np.roll(q, 1, axis=0)) / 2
    assert r - np.hypot(*mid.T).min() < 0.01


def test_pouch_codes_and_where_they_do_not_mean_tenths():
    assert size("LiPo 503035 500 mAh") == [35, 30, 5]
    assert size("LP103450 1850mAh") == [50, 34, 10] and size("1003450 LiPo 1800 mAh") == [50, 34, 10]
    assert size("094648 LiPo 85mAh") == [48, 46, 0.9]
    assert size("0850100 LiPo 5000 mAh") == [100, 50, 8]
    assert size("LP5026053") == [53, 26, 5]
    for unsure in ("LP103450", "061216 lipo", "LP503035 or LP603450", "LiPo 995005"):
        p = find(line(unsure))
        assert not p.placeable and p.missing[0]["ask"].endswith(("?", "it.")), unsure
    pack = find(line("LiPo 503035 with JST connector"))
    assert pack.value("size") == [36, 30, 5] and "size" in {q["what"] for q in pack.assumed}
    assert abs(pack.value("growth") - 0.5) < 1e-9


def test_a_number_that_is_no_size_code_is_not_read_as_one():
    for name in ("Resistor kit 503035", "SKU: 523450 lithium battery", "PCB rev 102030"):
        p = find(line(name))
        assert p is None or not p.placeable, name


def test_coin_codes_cut_the_diameter_and_lir_does_not_follow():
    assert size("CR2477") == [24.5, 24.5, 7.7] and size("CR1220") == [12.5, 12.5, 2.0] and size("LR44") == [11.6, 11.6, 5.4]
    assert size("LIR2477") == [24.5, 24.5, 8.4]
    assert not find(line("LIR1632")).placeable
    assert size("18650 battery")[0] >= 18.5                          # the code alone would leave it half a millimetre too little room
    assert find(line("protected 18650 cell")).missing


def test_half_a_name_is_a_question_never_a_part():
    for name in ("3.7V battery", "LiPo battery 500mAh", "Battery", "coin cell", "small speaker", "0.96 inch OLED", "tactile switch", "vibration motor", "magnets",
                 "1.28 round LCD", "USB-C vertical receptacle", "SKRPACE010"):
        p = find(line(name))
        assert p.solid is None and not p.placeable and p.missing[0]["ask"], name
    near = find(line("USB4085-GF-A USB-C receptacle"))
    assert near.missing and "USB4085" in near.missing[0]["ask"] and near.figures["size"].kind == "assumed"
    other = find(line("TYPE-C-31-M-12A"))                            # one letter from a part with a sheet
    assert other.missing and other.figures["size"].kind == "assumed"


def test_what_only_sounds_like_a_part_is_left_alone():
    for name in ("CR2032 battery holder", "2xAA battery holder", "USB-C cable 1 m", "USB-C breakout board", "LiPo charger TP4056", "DRV2605 haptic driver",
                 "MAX98357A speaker amplifier", "M3x8 screw", "JST PH connector", "ESP32-S3 dev board", "speaker mesh", "MAGNETIC SENSOR A3144", "Battery door"):
        assert find(line(name)) is None, name
    assert find(line("LiPo 503035", file="cell.step")) is None       # its own CAD is better than ours


def test_a_module_shows_what_lights_up_and_is_held_by_its_own_holes():
    for name, glass, lit in (("ADA326", (26.67, 19.304), (21.744, 10.864)), ("ADA938", (34.5, 23.0), (29.42, 14.7)), ("ADA4440", (30.0, 11.5), (22.384, 5.584)),
                             ("DFR0650", (27.6, 20.3), (21.744, 10.864))):
        p = find(line(name))
        m, = p.mouths
        assert m.use == "look" and np.allclose(np.ptp(m.outline, axis=0), lit)
        top = p.solid.bounds[1][2]
        pane = sections(p.solid, 2, top - 0.2)[0]
        assert np.allclose(np.ptp(pane, axis=0), glass, atol=1e-3)                    # the glass is not its lit part
        off = np.asarray(m.centre[:2]) + np.asarray(m.outline)
        assert (off.min(0) > pane.min(0)).all() and (off.max(0) < pane.max(0)).all()
        t, holes = p.value("thickness"), p.value("holes")
        assert len(holes) == 4
        assert name == "DFR0650" and "mount" not in p.component or len(p.component["mount"]["holes"]) == 4         # 2.0 mm holes take no screw kept here
        for h in holes:                                                               # open right through, with room for a washer over and under
            at = np.array([*h["at"], 0.0])
            ring = at + np.array([[r * math.cos(a), r * math.sin(a), z] for r in (0.0, 0.45 * h["drill"]) for a in np.linspace(0, 6, 9) for z in (-0.5, t / 2, t + 0.5)])
            assert not p.solid.contains(ring).any()


def test_adafruits_boards_go_by_number_or_by_the_one_chip_and_nobody_elses_do():
    for name, kind in (("Adafruit IMU Fusion Breakout - BNO055 4646", "board"), ("Adafruit I2S 3W Class D Amplifier Breakout - MAX98357A", "board"), ("Adafruit 326", "display"),
                       ("Adafruit HUSB238 USB-C PD Switchable Breakout 5991", "board")):
        assert find(line(name)).kind == kind and not find(line(name)).missing, name
    for name in ("MAX98357A breakout", "BNO055 module", "Adafruit STEREO MAX98357 breakout", "Adafruit product 13260"):
        assert find(line(name)) is None, name
    assert find(line("Raspberry Pi Camera Module 3 Wide")) is None                    # its lens is another
    c = find(line("Raspberry Pi Camera Module 3", kind="camera"))
    assert np.allclose(np.hypot(*np.asarray(c.mouths[0].outline).T), 5.75 / 2, atol=1e-5)


def test_common_boards_are_drawn_with_a_question_and_a_bare_diagonal_is_not_drawn():
    for name in ('0.96" SSD1306 I2C OLED', "TP4056 LiPo charger Type-C"):
        p = find(line(name))
        assert p.placeable and p.missing[0]["ask"].startswith("Whose") and {"size", "mass"} <= {q["what"] for q in p.assumed}
    for name in ('0.91" OLED', '0.96" OLED', "0.91 inch OLED display 128x32"):
        p = find(line(name))
        assert not p.placeable and p.missing, name
    assert "38" in find(line('0.91" OLED')).missing[0]["ask"]
    assert find(line("LiPo charger TP4056 micro USB")) is None


def test_a_modules_drawing_closes_on_figures_that_were_not_used_to_draw_it():
    """Each row: a distance printed on the drawing that the data file does not take in, against the part as it is built."""
    def part(name):
        p = find(line(name))
        b, m = p.solid.bounds, next(q for q in p.mouths if q.use == "look")
        pane = np.asarray(next(z for z in p.zones if z.id == "glass").outline) + next(z for z in p.zones if z.id == "glass").centre[:2]
        lit = np.asarray(m.outline) + m.centre[:2]
        return p, b, pane, lit, p.value("holes")
    p, b, pane, lit, _ = part("MSP1308")
    assert abs(lit[:, 1].min() - pane[:, 1].min() - 4.49) < 0.02 and abs(pane[:, 1].min() - b[0][1] - 5.0) < 0.02
    p, b, pane, lit, _ = part("MSP1541")
    assert abs(lit[:, 1].min() - pane[:, 1].min() - 5.24) < 0.02 and abs(pane[:, 0].max() - lit[:, 0].max() - 1.90) < 0.01
    p, b, pane, lit, _ = part("MSP2008")
    assert abs(b[1][1] - lit[:, 1].max() - 7.46) < 1e-3 and abs(pane[:, 0].max() - lit[:, 0].max() - 2.70) < 0.01 and abs(pane[:, 1].min() - b[0][1] - 4.66) < 0.01
    p, b, pane, lit, holes = part("MSP1281")
    assert abs(b[1][1] - lit[:, 1].max() - 2.82) < 0.01 and abs(b[1][1] - pane[:, 1].max() - 1.22) < 0.01 and abs(np.ptp(pane[:, 1]) - 38.10) < 0.01
    assert abs(holes[0]["at"][1] - b[0][1] - 5.82) < 1e-3
    for name, over, pitch in (("MSP2202", 4.45, 61.20), ("MSP2401", 4.30, 67.26), ("MSP2807", 5.60, 76.08), ("MSP3520", 5.80, 92.00), ("MSP1691", 3.46, 42.99)):
        p, b, pane, lit, holes = part(name)
        assert abs(b[1][2] - over) < 1e-3, name                      # its board and its screen, without what is behind
        ys = [h["at"][1] for h in holes]
        assert abs(max(ys) - min(ys) - pitch) < 1e-3, name
    p = find(line("LED091W"))                                        # a bare panel: its window is not in its middle, and its cable leaves one end
    w = next(z for z in p.zones if z.id == "window")
    assert np.allclose([5.75 - np.asarray(w.outline)[:, 0].max(), 15 - np.asarray(w.outline)[:, 1].max()], [1.1, 1.1], atol=0.01)
    assert p.value("glass") == [11.5, 30.0, 1.2] and p.value("window") == [5.584, 22.384] and p.value("cable") == {"width": 9.0, "out": 10.5, "thick": 0.1, "at": -1.15}


def _inside(loop, other) -> bool:
    from shapely.geometry import Polygon
    return Polygon(other).buffer(1e-6).contains(Polygon(loop))


def test_what_may_be_held_and_what_may_not():
    from loadpath.partrecord import MAY
    for name in EVERY:
        p = find(line(name + (" battery" if name in ("AA", "AAA") else ""), maker="LiPol" if name == "LP503035" else ""))
        ids = {z.id: z for z in p.zones}
        for z in p.zones:
            assert z.may in MAY and z.source is not None and all(_inside(q, z.outline) for q in z.inner), (name, z.id)
            axis = "xyz".index(z.face[1])
            assert z.id == "cable" or abs(p.solid.bounds[int(z.face[0] == "+")][axis] - z.centre[axis]) < 1e-3, (name, z.id)        # it is on the face it says
        if p.kind in ("display", "speaker", "fan") and "mouth" not in {m["what"] for m in p.missing}:
            shown, = [m for m in p.mouths if m.use in ("look", "sound", "air")]
            at = np.asarray(shown.centre[:2])
            assert any(z.may == "never" and _inside(np.asarray(shown.outline) * 0.999 + at, np.asarray(z.outline) + z.centre[:2]) for z in p.zones), name       # nothing may touch what is seen or heard
        if p.kind == "speaker" and "rim" in ids:
            assert ids["rim"].may == "hold" and ids["rim"].inner[0] == ids["cone"].outline and ids["cone"].clear > 0
    k = {z.id: z for z in find(line("CMS-2847-048SP")).zones}
    assert abs(np.ptp(np.asarray(k["cone"].outline)[:, 0]) - 25.1) < 1e-6 and k["cone"].clear == 0.6 and k["cone"].source.kind == "datasheet"
    with pytest.raises(ValueError):
        type(k["rim"])("x", "maybe", "+z", [0, 0, 0], [])


def test_a_name_that_covers_several_sizes_lists_them():
    for name, sizes in (('0.91" OLED', ([38, 12], [36, 12.5], [11.5, 30])), ("0.96 inch OLED", ([30, 30], [27.3, 27.8], [26.7, 19.3])), ('2.4" TFT 320x240', ([70.5, 43.3], [42.7, 77.2])),
                        ("Speaker 28 mm 8 ohm", ([28, 28, 4.7], [28, 28, 5.4])), ("30mm fan", ([30, 30, 7.5],))):
        p = find(line(name))
        m = p.missing[0]
        assert not p.placeable and "Sizes read here" in m["ask"], name
        got = [q["size"] for q in m["options"]]
        for s in sizes:
            assert any(np.allclose(s, g[:len(s)], atol=0.06) for g in got), (name, s, got)
    p = find(line('1.3" 240x240 ST7789 TFT'))                         # the chip and the size: drawn, all of it assumed, and still asked
    assert p.placeable and {"size", "mass", "glass", "window"} <= {q["what"] for q in p.assumed} and len(p.missing[0]["options"]) >= 3
    for name in ("fan screw M3", "fan controller", "Little Rubber Bumper Feet"):
        assert find(line(name)) is None or find(line(name)).kind != "fan", name


def test_a_fans_name_cuts_its_depth():
    for name, k in (("4010 fan 5V", {}), ("cooling fan 40x40x10 mm", {"size": [40.0, 40.0, 10.0]})):
        p = find(line(name, **k))
        assert p.value("size") == [40, 40, 11] and p.figures["size"].kind == "assumed" and "10.6" in p.missing[0]["ask"]
    p = find(line("CFM-2510B-150-300"))
    assert len(p.value("holes")) == 3 and p.component["mount"]["holes"][0]["screw"] == "M2.5"        # one corner is where its wires leave
    assert not p.solid.contains([[9.0, 0.0, 5.0]]).any() and p.solid.contains([[0.0, 0.0, 5.0]]).all()


def test_a_sellers_outside_is_a_block_without_holes_and_the_holes_are_asked_for():
    for name, size in (("L298N Dual H-Bridge Motor Driver", [44, 47, 28]), ("LM2596S Adjustable DC-DC Buck Converter", [43.6, 21, 13]), ("MPU6050 IMU", [20, 25, 7])):
        p = find(line(name))
        assert np.allclose(p.value("size"), size) and "mount" not in p.component and "holes" in p.missing[0]["ask"] and p.figures["size"].kind == "assumed", name
    for name in ("L298N IC TO-220", "LM2596S-5.0 TO-263", "Adafruit MPU-6050 3886"):
        p = find(line(name))
        assert p is None or not p.missing, name


def test_keys_knobs_and_slides():
    for name in ("MX brown switches", "Cherry MX compatible key switches", "Mechanical MX Switches"):
        assert find(line(name)).kind == "key-switch" and size(name)[:2] == [15.6, 15.6]
    for name in ("MX Low Profile keycaps", "SW_Gateron_LowProfile_HotSwap_PTH1", "Choc keycaps", "MX hot swap socket", "Kailh Choc v2 switch"):
        assert find(line(name)) is None, name
    q = np.asarray(find(line("MX switch")).mouths[0].outline)
    assert len(q) == 12                                              # a cross, not the square round it
    long, short = find(line("EC11 encoder 20mm")), find(line("EC11 encoder (15mm)", kind="knob"))
    assert abs(long.value("size")[2] - short.value("size")[2] - 5) < 1e-6 and not short.missing
    assert find(line("EC11 rotary encoder")).missing[0]["what"] == "shaft length"
    d = np.asarray(short.mouths[0].outline)                          # a D: round but for its flat
    assert abs(np.ptp(d[:, 0]) - 6.0) < 1e-3 and abs(np.ptp(d[:, 1]) - 4.5) < 1e-3
    assert find(line("knurled knob", kind="knob")) is None
    knob = np.asarray(find(line("SS-12D00G 5mm switch")).mouths[0].outline)
    assert np.allclose(np.ptp(knob, axis=0), [3.5, 1.5])             # 1.5 mm and the 2 mm it moves
    assert size("SS-12D00G 5mm switch")[2] - size("SS12D00G3")[2] == 2 and not find(line("SS-12D00 slide switch")).placeable


def test_a_magnet_however_its_size_is_written():
    assert size("N52 magnet;D3*H3mm") == [3, 3, 3] and size("4x 4x2mm neodymium disc magnets") == [4, 4, 2]
    assert size("disc magnet 3 x 3 mm") == [3, 3, 3] and size("disc magnet 6 x2 mm") == [6, 6, 2]
    b = find(line("12×3×1mm Neodymium Magnet", size=[12, 3, 1]))
    assert b.value("size") == [12, 3, 1] and abs(b.value("mass") - 0.2736e-3) < 1e-7 and not b.missing


def test_what_the_drawings_show_that_their_text_did_not_say():
    legs = find(line("DX07S024JAA"))
    assert abs(legs.solid.bounds[0][2] + 0.9) < 1e-6 and "legs" in {q["what"] for q in legs.assumed}
    assert abs(find(line("UJ20-C-H-G-SMT-3A-P16-TR")).value("size")[1] - 7.75) < 1e-6
    s = find(line("TL3315NF160Q")).solid
    assert not s.contains([[2.1, 2.1, 0.3]]).any() and s.contains([[2.1, 0.0, 0.3]]).all()
    assert "rim" not in {q["what"] for q in find(line("CDM-20008")).assumed}
    g = find(line("USB4105-GF-A"))
    assert not g.missing and g.figures["size"].kind == "datasheet" and abs(g.solid.bounds[1][2] - 3.31) < 1e-3 and g.mouths[0].centre[2] == 1.73


def test_what_the_list_says_counts():
    p = find(line("LiPo pouch 400 mAh", size=[35, 5.2, 30]))
    assert p.value("size") == [35, 30, 5.2] and p.figures["size"].kind == "given" and p.kind == "pouch-cell"
    assert find(line("CR2032", mass=0.0031)).value("mass") == 0.0031
    off = find(line("LiPo 503035", size=[35, 40, 5]))
    assert off.missing and "40" in off.missing[0]["ask"]


def test_longest_part_number_wins_and_hyphens_do_not_matter():
    assert size("B3U-1000P-B")[2] == 2.1 and size("B3U-1000P")[2] == 1.6 and size("B3U 1000P")[2] == 1.6
    assert size("type c 31 m 12") == size("TYPE-C-31-M-12") != size("USB-C receptacle")
    assert size("", mpn="DX07S016JA1R1500") == [8.94, 6.9, 3.16]


def test_the_data_file_says_where_everything_is_from():
    d = json.loads((ROOT / "loadpath" / "data" / "parts.json").read_text())
    for s in d["sources"].values():
        assert s["doc"] and (s["url"].startswith("https://") or "manifest.json" in s["url"])
    used = set()
    for e in d["parts"] + d["generics"] + d["sizes"]:
        assert e["src"] in d["sources"], e
        used |= {e["src"], e.get("also", e["src"])}
        for how in e.get("scaled", {}).values():
            assert "scale" in how
    said = (ROOT / "loadpath" / "partlib.py").read_text() + json.dumps(d["parts"])
    assert not [k for k in set(d["sources"]) - used if not re.search(rf"[\"']{k}[\"']", said) and k not in ("eemb-502030", "powerstream-lipol")]
    # (those two are read for weights only)
    p = find(line("CMS-15113-078S"))
    assert {"corner", "chamfer"} <= {q["what"] for q in p.assumed}    # read off a drawing's scale, so said to be assumed


def cad_table():
    from scipy.spatial import ConvexHull

    from loadpath.evals.interiors import _manifold, named, source
    named_as = lambda src, pat: next(m for n, m in named(source(src)) if re.search(pat, n))
    turn = lambda m, r: m.copy().apply_transform(np.block([[np.asarray(r, float), np.zeros((3, 1))], [np.zeros((1, 3)), 1]]))
    socket, tw = named_as("esphome-multisensor-board", "TYPE-C-31-M-12$"), named_as("tinywatch-pcb-step", "HRO.*USB-C")
    tw = turn(tw, [[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    top = lambda m: partlib._mesh(_manifold(m).trim_by_plane((0, 0, 1), m.bounds[1][2] - 3.16 + 1e-3))
    front = lambda m: partlib._mesh(_manifold(m).trim_by_plane((0, -1, 0), -(m.bounds[0][1] + 7.31)))
    cell = turn(named_as("omi-assembly-step", "1654BATTERY-WIRE_7_1"), [[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    magnet = turn(named_as("omi-assembly-step", "MAGNET-0330"), [[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    b3u = turn(named_as("esphome-multisensor-board", "B3U"), [[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    rows = [("TYPE-C-31-M-12", "TinyWATCH's HRO socket", tw, None), ("UJ20-C-H-G-SMT-3A-P16-TR", "multisensor's socket, its shell", front(top(socket)), 11.6 - 8.94),
            ("USB-C receptacle", "multisensor's socket, its shell", front(top(socket)), None), ("B3U-1000P-B", "multisensor's B3U-1000P-B", b3u, None),
            ("TL3315NF160Q", "Ubo Pod's TL3315NF160Q", named_as("ubo-top-pcb-step", "TL3315"), None), ("CP1654", "the Omi's cell", cell, None),
            ("disc magnet 3 x 3 mm", "the Omi's magnet", magnet, None)]
    for name, what, cad, less in rows:
        p = find(line(name))
        d = np.asarray(p.value("size")) - cad.extents - [less or 0, 0, 0]
        gap = "-"
        for m in p.mouths:
            if name.startswith("TL"):
                continue
            axis = "xyz".index(m.face[1])
            whole = socket if "shell" in what else cad             # a cut-off shell has no closed section
            at = whole.bounds[0][1] + 0.2 if m.face == "-y" else whole.bounds[1][2] - 0.25
            q = sections(whole, axis, at)[0]
            q = q[ConvexHull(q).vertices]                          # the shell's outside: its seam joins that to its inside
            q = q - ((q.max(0) + q.min(0)) / 2 if axis == 1 else cad.bounds.mean(0)[:2])
            gap = f"{partlib.outline_gap(q, m.outline):.3f}"
        print(f"{name:26s}{what:34s}" + "".join(f"{x:8.3f}" for x in d) + f"   {gap}")


if __name__ == "__main__":
    cad_table() if "--cad" in sys.argv else sys.exit(pytest.main([__file__, "-q"]))
