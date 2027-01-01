"""
# ci-group: study
Standard parts by name (loadpath/partlib.py): the right part, its true shape, and a source for every figure.

`python3 tests/test_partlib.py --cad` measures the solids against the CAD of the same parts in the open products of
loadpath/evals/interiors (fetched by sha256). On 2026-12-31, mm, as part minus CAD:

    part here              CAD of it                         size, x y z            outline, worst point
    TYPE-C-31-M-12         TinyWATCH's HRO socket             0.00  0.00  0.09       0.03
    UJ20-C-H-G-SMT-3A...   multisensor's TYPE-C-31-M-12       0.00 -0.01  0.00       0.01   (its shell alone)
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
           "disc magnet 6x2 mm", "S-05-02-N"]


@pytest.mark.parametrize("name", EVERY + BY_CODE)
def test_every_part_is_one_closed_solid_the_size_it_says(name):
    p = find(line(name + (" battery" if name in ("AA", "AAA") else ""), maker="LiPol" if name == "LP503035" else ""))
    assert p.solid.is_watertight and p.solid.volume > 0 and p.solid.body_count == 1
    assert np.allclose(p.solid.extents, p.value("size"), atol=2e-3)
    assert 0 < p.value("mass") < 0.1                                  # kg, not grams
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
        assert abs(p.solid.bounds[int(sign > 0)][axis] - c[axis]) < 1e-3                 # it is on the face it looks out of
        loop = np.asarray(m.outline)
        if m.use in ("plug", "press") and name.startswith("TL") is False:
            cut = sections(p.solid, axis, c[axis] - sign * 0.05)[0]
            mid = np.delete(c, axis)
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
    near = find(line("USB4105-GF-A USB-C receptacle"))
    assert near.missing and "USB4105" in near.missing[0]["ask"] and near.figures["size"].kind == "assumed"
    other = find(line("TYPE-C-31-M-12A"))                            # one letter from a part with a sheet
    assert other.missing and other.figures["size"].kind == "assumed"


def test_what_only_sounds_like_a_part_is_left_alone():
    for name in ("CR2032 battery holder", "2xAA battery holder", "USB-C cable 1 m", "USB-C breakout board", "LiPo charger TP4056", "DRV2605 haptic driver",
                 "MAX98357A speaker amplifier", "M3x8 screw", "JST PH connector", "ESP32-S3 dev board", "speaker mesh", "MAGNETIC SENSOR A3144", "Battery door"):
        assert find(line(name)) is None, name
    assert find(line("LiPo 503035", file="cell.step")) is None       # its own CAD is better than ours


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
    for e in d["parts"]:
        assert e["src"] in d["sources"], e["names"]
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
