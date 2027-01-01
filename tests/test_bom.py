# ci-group: study
"""A parts list read and sorted (loadpath/bom.py): published lists against rows sorted by hand (tests/data/bom), the formats
people keep lists in, units, quantities, and lines turned into parts.

Run: `python3 tests/test_bom.py` prints the score of every list.
"""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loadpath.bom import ROLES, read_bom, resolve
from loadpath.partrecord import Figure, Part

DATA = Path(__file__).parent / "data" / "bom"
LISTS = {"omi-bom": "omi-bom.csv", "marpy-bom": "marpy-bom.md", "open-book-a1": "open-book-a1.md", "starkpad-bom": "starkpad-bom.md"}


def _squeeze(s):
    return re.sub(r"\s+", " ", re.sub(r"[*`]", "", s)).strip().lower()


def _found(line):
    """A line's size or thread as the key writes it."""
    if line.role == "fastener":
        return "-" if not line.thread else f"M{line.thread[0]:g}" + (f"x{line.thread[1]:g}" if line.thread[1] else "")
    return "x".join(f"{v:g}" for v in line.size) if line.size else "-"


def score(name):
    """{"rows", "right", "asked", "wrong": [...], "dropped": [...], "fields": {field: [right, of]}, "misread": [...]} of a list against its key."""
    left = read_bom(DATA / LISTS[name])
    skipped, left = list(left.skipped), list(left)
    out = {"rows": 0, "right": 0, "asked": 0, "wrong": [], "dropped": [], "fields": {"quantity": [0, 0], "part number": [0, 0], "size": [0, 0]}, "misread": []}
    for row in (DATA / f"{name}.key.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        words, role, quantity, mpn, size = row.split("\t")
        out["rows"] += 1
        words = _squeeze(words)
        line = next((k for k in left if words in _squeeze(" ".join(map(str, k.raw.values())) + " " + k.text)), None)
        if line is None:
            gone = next((s for s in skipped if words in _squeeze(s[1])), None)
            if gone and "skip" in role.split("|"):
                out["right"] += 1
            else:
                out["dropped"].append(words)
            continue
        left.remove(line)
        if line.role in role.split("|"):
            out["right"] += 1
        elif line.role == "unknown":
            out["asked"] += 1
        else:
            out["wrong"].append((words, line.role, line.why))
        for field, want, have in (("quantity", quantity, str(line.quantity)), ("part number", mpn, line.mpn or "-"), ("size", size, _found(line))):
            if want != "?":
                out["fields"][field][1] += 1
                out["fields"][field][0] += have in want.split("|")
                if have not in want.split("|"):
                    out["misread"].append((words, field, have, want))
    out["extra"] = [k.name for k in left]
    return out


@pytest.mark.parametrize("name", LISTS)
def test_published_list_is_sorted_as_by_hand(name):
    s = score(name)
    assert not s["dropped"] and not s["wrong"] and not s["extra"], s
    assert s["right"] == s["rows"], s
    for field, (right, of) in s["fields"].items():
        assert right >= of - 1, (field, s["misread"])


@pytest.mark.parametrize("name", LISTS)
def test_every_row_of_the_source_is_a_line_or_skipped_with_a_reason(name):
    text = (DATA / LISTS[name]).read_text(encoding="utf-8")
    bom = read_bom(text)
    seen = {k.n for k in bom} | {n for n, _, _ in bom.skipped}
    goes_on = {i + 1 for i, s in enumerate(text.splitlines(), 1) if s.count('"') % 2}      # a cell that runs over the line
    assert not [i for i, s in enumerate(text.splitlines(), 1) if s.strip(" ,") and i not in seen | goes_on]
    assert all(why for _, _, why in bom.skipped)
    assert all(k.role in ROLES and k.why for k in bom)
    assert all(k.ask for k in bom if k.role == "unknown")


def _one(text):
    bom = read_bom(text)
    assert len(bom) == 1, [k.name for k in bom]
    return bom[0]


def test_plain_lines():
    bom = read_bom("2x M2x5 screw\nLiPo 503035\nUSB-C receptacle TYPE-C-31-M-12\nMagnet x4\ntwo tact switches\nSpeaker (2 pcs)\n1x flurbinator\nR1, R2: 5.1k\n")
    assert [(k.role, k.quantity) for k in bom] == [("fastener", 2), ("place", 1), ("place", 1), ("place", 4), ("place", 2), ("place", 2), ("unknown", 1), ("on-board", 2)]
    assert bom[0].thread == [2.0, 5.0] and bom[1].mpn == "503035" and bom[2].mpn == "TYPE-C-31-M-12" and bom[7].refs == ["R1", "R2"]
    assert "flurbinator" in bom[6].ask
    assert any(n["what"] == "quantity" for n in bom[1].notes), "a quantity nobody gave is said to be taken as 1"


@pytest.mark.parametrize("words, size, round_", [
    ("battery 45 x 30 x 6 mm", [45, 30, 6], False), ("battery 4.5 x 3 x 0.6 cm", [45, 30, 6], False), ('battery 2" x 1" x 0.25"', [50.8, 25.4, 6.35], False),
    ("battery 2 x 1 x 0.25 in", [50.8, 25.4, 6.35], False), ("magnet D6 x H2 mm", [6, 6, 2], True), ("magnet Ø6 × 2 mm", [6, 6, 2], True), ("magnet, 20×3mm, circular", [20, 20, 3], True),
    ("module, L3.16*W1.5*H0.6mm", [3.16, 1.5, 0.6], False), ("magnet 6x2mm", None, False), ("display 320x240", None, False), ('0.96" OLED display 128x64', None, False),
])
def test_sizes_are_read_in_their_unit(words, size, round_):
    line = _one(words)
    assert line.size == (None if size is None else pytest.approx(size)) and line.round is round_
    assert not any(n["what"] == "size" for n in line.notes)


def test_a_size_without_a_unit_says_so_and_a_mass_without_one_is_not_read():
    assert any("no unit" in n["from"] for n in _one("sensor 20x15x4").notes)
    line = read_bom([{"name": "battery", "size": [45, 30, 6], "mass": 32}])[0]
    assert line.size == [45, 30, 6] and line.mass is None
    r = resolve([line], providers=[])
    assert r["parts"][0].figures["size"].kind == "assumed"
    assert any(m["what"] == "mass" and "no unit" in m["why"] for m in r["missing"])


@pytest.mark.parametrize("words, kg", [("battery, 32 g", 0.032), ("battery 1.1 oz", 0.0311845), ("servo, 20 kg", None), ("accelerometer ±16g", None), ("switch 160gf", None)])
def test_masses(words, kg):
    assert _one(words).mass == (None if kg is None else pytest.approx(kg, rel=1e-4))


def test_columns_with_units_in_their_headers():
    bom = read_bom("Item,Qty,Length (in),Width (in),Height (in),Total weight (g)\nMagnet,4,1,0.5,0.1,8\n")
    assert bom[0].size == pytest.approx([25.4, 12.7, 2.54]) and bom[0].mass == pytest.approx(0.002)
    assert read_bom("part,qty,weight_g\nspeaker,1,3\n")[0].mass == pytest.approx(0.003)


@pytest.mark.parametrize("cell, q", [("~40", 40), ("8 (buy 10 for spares)", 8), ("20 (12 needed)", 12), ("2 to 4", 4), ("1 pack", 1), ("As needed", 1), ("", 1), ("2 pairs", 4)])
def test_quantities_that_are_not_plain_numbers_are_said(cell, q):
    line = read_bom(f"| Item | Qty |\n|---|---|\n| Magnet | {cell} |\n| Battery | 1 |\n")[0]
    assert line.quantity == q and any(n["what"] == "quantity" for n in line.notes)


def test_kicad_exports():
    grouped = ('"Source:","/b/board.kicad_sch"\n"Date:","2026-01-01"\n"Component Count:","6"\n\n"Item","Qty","Reference(s)","Value","LibPart","Footprint","DNP"\n'
               '"1","2","C1-C2","100n","Device:C","Capacitor_SMD:C_0402",""\n"2","1","J1","USB_C_Receptacle","Connector:USB_C","Connector_USB:USB_C_HRO_TYPE-C-31-M-12",""\n'
               '"3","1","LS1","Speaker","Device:Speaker","",""\n"4","1","J2","Conn_01x03","Conn","PinHeader_1x03","DNP"\n')
    bom = read_bom(grouped)
    assert [(k.role, k.refs, k.fitted) for k in bom] == [("on-board", ["C1", "C2"], True), ("on-board", ["J1"], True), ("place", ["LS1"], True), ("on-board", ["J2"], False)]
    assert bom[1].kind == "usb" and len([s for s in bom.skipped if "above" in s[2]]) == 3
    old = read_bom('"Id";"Designator";"Footprint";"Quantity";"Designation";"Supplier and ref";\n1;"R1,R2";"R_0402_1005Metric";2;"5.1k";;;\n')
    assert [(k.role, k.quantity, k.refs, k.name) for k in old] == [("on-board", 2, ["R1", "R2"], "5.1k")]


def test_json_tsv_and_lists_without_a_header(tmp_path):
    rows = [("battery", 1), ("screw", 4)]
    for text in (json.dumps({"parts": [{"name": "LiPo 503035", "qty": 1}, {"name": "M2x5 screws", "qty": 4}]}), json.dumps({"LiPo 503035": 1, "M2x5 screws": 4}),
                 json.dumps(["LiPo 503035", "4x M2x5 screws"]), "Part\tQty\nLiPo 503035\t1\nM2x5 screws\t4\n", "LiPo 503035\t1\nM2x5 screws\t4\n", "- LiPo 503035\n- 4x M2x5 screws\n"):
        assert [(k.kind, k.quantity) for k in read_bom(text)] == rows, text
    (tmp_path / "list.csv").write_bytes("Item;Qty\r\nLiPo 503035;1\r\nM2x5 screws;4\r\n".encode("utf-16"))
    assert [(k.kind, k.quantity) for k in read_bom("list.csv", base_dir=tmp_path)] == rows
    with pytest.raises(FileNotFoundError):
        read_bom("nowhere.csv")


@pytest.mark.parametrize("words, role", [
    ("18650 battery holder", "place"), ("Speaker wire", "cable"), ("USB-C to USB-C cable 30 cm", "cable"), ("Display connector", "on-board"), ("Camera mount, 3D printed", "printed"),
    ("Precision screwdriver set", "tool"), ("SMD tactile button", "on-board"), ("Screw terminal", "on-board"), ("ESP32 development board with screw terminals", "place"),
    ("Micro SD card", "on-board"), ("SD card module", "place"), ("Zip ties", "consumable"), ("100 W USB-C charger", "tool"), ("TP4056 charger", "place"),
    ("LiPo charger", "unknown"), ("Battery slider", "unknown"), ("lid.stl", "printed"),
])
def test_the_last_noun_names_the_thing(words, role):
    assert _one(words).role == role


def test_one_line_that_names_several_things_becomes_several():
    bom = read_bom("- battery holder\n- toggle switch, 5mm LED + resistors, push button (with a long cap, black), 10uF ceramic capacitor\n")
    assert [k.kind for k in bom] == ["battery-holder", "switch", "led", "passive", "button", "passive"] and {k.n for k in bom[1:]} == {2}


def test_a_document_around_the_list():
    text = ("# Lamp\n\nA small lamp you can build.\n\n## Features\n\n- Runs for a week on one battery\n\n## Bill of materials\n\n- Receiver\n  - 1 display\n  - 2 magnets\n- 1 speaker\n  - 8 ohm\n\n"
            "## Hardware\n\n| Qty | Item |\n|---|---|\n| 4 | M2x5 screws |\n\n## Assembly instructions\n\n1. Solder the battery to the board\n")
    bom = read_bom(text)
    assert [(k.kind, k.quantity) for k in bom] == [("display", 1), ("magnet", 2), ("speaker", 1), ("screw", 4)]
    assert "8 ohm" in bom[2].text
    left_out = next(a for a in resolve(bom, providers=[])["assumed"] if a["what"] == "left out")
    assert left_out["value"] == [7, 25], "rows that name a part and are not on the list are said"


def test_resolve_makes_one_part_for_each_piece_and_says_what_it_does_not_know():
    bom = read_bom("3x magnet D6 x H2 mm, 0.4 g\nspeaker 20 x 20 x 4 mm\n2x M2x5 screw\nSMD button\n1x flurbinator\nvibration motor\n")
    r = resolve(bom, providers=[])
    assert [p.id for p in r["parts"]] == ["magnet", "magnet-2", "magnet-3", "speaker", "motor"]
    assert r["parts"][0].solid.extents == pytest.approx([6, 6, 2], abs=0.01) and r["parts"][0].value("mass") == pytest.approx(0.0004)
    assert r["parts"][0].figures is not r["parts"][1].figures
    asked = {(m["line"], m["what"]) for m in r["missing"]}
    assert {(2, "mass"), (4, "board"), (5, "role"), (6, "size"), (6, "mass")} == asked
    assert all(m["ask"] for m in r["missing"]) and r["lines"] == list(bom)


def test_cells_in_a_holder_are_not_placed_twice():
    r = resolve(read_bom("2x 18650 cells\n18650 battery holder\n"), providers=[])
    assert [p.kind for p in r["parts"]] == ["battery-holder"] and any(a["line"] == 1 and "holder" in a["value"] for a in r["assumed"])


def test_ways_to_build_it_are_not_built_together():
    text = "## Option A\n| Item | Qty |\n|---|---|\n| Speaker | 1 |\n\n## Option B\n| Item | Qty |\n|---|---|\n| Buzzer module | 1 |\n\n## Power\n| Item | Qty |\n|---|---|\n| LiPo battery | 1 |\n"
    r = resolve(read_bom(text), providers=[])
    assert [p.name for p in r["parts"]] == ["Speaker", "LiPo battery"] and any(m["what"] == "way to build it" for m in r["missing"])
    r = resolve(read_bom(text), providers=[], choose="option b")
    assert [p.name for p in r["parts"]] == ["Buzzer module", "LiPo battery"] and not any(m["what"] == "way to build it" for m in r["missing"])


def test_providers_are_asked_in_order_and_a_difference_from_the_list_is_said():
    cell = lambda line: Part("cell", line.name, "pouch-cell", figures={"size": Figure([5, 30, 35], "code", "503035: 5.0 x 30 x 35 mm")}) if line.kind == "battery" else None
    never = lambda line: pytest.fail("asked after an answer") if line.kind == "battery" else None
    r = resolve(read_bom("LiPo 503035, 45 x 30 x 6 mm, 9 g\nspeaker 20 x 20 x 4 mm, 3 g\n"), providers=[lambda line: None, cell, never])
    assert r["parts"][0].value("size") == [5, 30, 35] and r["parts"][0].value("mass") == pytest.approx(0.009)
    assert any(a["what"] == "size" and "the list says" in a["from"] for a in r["assumed"]) and r["parts"][1].kind == "speaker"


def test_a_lines_own_file(tmp_path):
    import trimesh
    trimesh.creation.box([30, 20, 4]).export(tmp_path / "board.stl")
    r = resolve(read_bom("Item,Qty,File\nMain board,1,board.stl\nSpeaker,1,speaker.step\nLid,1,lid.stl\n"), base_dir=tmp_path, providers=[])
    board, speaker = r["parts"]
    assert board.solid.extents == pytest.approx([30, 20, 4]) and board.figures["size"].kind == "cad"
    assert any(m["what"] == "file" and "speaker.step" in m["ask"] for m in r["missing"]) and speaker.solid is None


def _apart(text):
    r = resolve(read_bom(text), providers=[])
    said = {a["value"]: a["from"] for a in r["assumed"] if a["what"] == "not placed"}
    assert not {m["line"] for m in r["missing"]} & {k.n for k in r["lines"] if k.apart} and not {p.name for p in r["parts"]} & set(said)
    return said


def test_a_second_product_needs_a_board_and_an_outside_of_its_own():
    assert set(_apart("Lamp board\nLamp Charger\nLamp Charger board\nLamp Charger feet\n")) == {"Lamp Charger", "Lamp Charger board", "Lamp Charger feet"}
    assert _apart("Lamp board\nLamp Charger\nLamp Charger board\n") == {} == _apart("Lamp Charger\nspeaker\n"), "a charger may be a board inside"


def test_headings_with_a_row_number_are_no_parts():
    text = "ID,Description,Qty\n0,Lamp,\n1,Lamp2 main board,1\n2,Lamp2 mechanical parts,1\n3,Lamp2 cover,1\n4,N52 magnet;D3*H3mm,4\n5,battery 45x30x6 mm,1\n"
    assert set(_apart(text)) == {"Lamp", "Lamp2 mechanical parts"}
    assert _apart("Item,Qty\nGizmo,\nbattery,1\nspeaker,1\n") == {}, "a row with no quantity that names nothing else is still asked about"
    assert _apart("Item,Qty\nbattery,1\nspare parts,1\n") == {}, "nothing stands under it"


def test_what_goes_outside_or_folds_away_is_said_and_not_placed():
    said = _apart("Things for the lamp\nwatch band\n4 rubber feet\nO-ring\nflexible PCB\noak veneer\nspeaker\n")
    assert set(said) == {"Things for the lamp", "watch band", "rubber feet", "O-ring", "flexible PCB", "oak veneer"} and all(said.values())
    assert _apart("display with FPC connector\nrigid-flex PCB\nO-ring 20 x 20 x 2 mm\nflexible PCB 40 x 10 x 1 mm\n") == {}


def test_a_disc_written_the_drawings_way_is_known_like_any_other():
    (magnet,) = resolve(read_bom("N52 magnet;D3*H3mm\n"))["parts"]
    assert magnet.name == "N52 magnet;D3*H3mm" and magnet.value("mass") == pytest.approx(0.000161, rel=0.01) and magnet.component.get("held", magnet.value("held")) == "glue"


def test_a_gasket_for_the_speaker_is_no_speaker():
    from loadpath import partlib
    gasket, speaker = read_bom("TPU gasket for the speaker\nspeaker\n")
    assert partlib.find(gasket) is None and partlib.find(speaker).missing


def test_a_lines_own_step_file(tmp_path):
    pytest.importorskip("OCP")
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    w = STEPControl_Writer()
    w.Transfer(BRepPrimAPI_MakeBox(30.0, 20.0, 4.0).Shape(), STEPControl_AsIs)
    w.Write(str(tmp_path / "board.step"))
    (board,) = resolve(read_bom("Item,Qty,File\nMain board,1,board.step\n"), base_dir=tmp_path, providers=[])["parts"]
    assert board.solid.extents == pytest.approx([30, 20, 4])


if __name__ == "__main__":
    for name in LISTS:
        s = score(name)
        print(f"{name:14s} {s['rows']:3d} rows: role {s['right']}/{s['rows']}, asked {s['asked']}, wrong {len(s['wrong'])}, dropped {len(s['dropped'])}, "
              + ", ".join(f"{k} {a}/{b}" for k, (a, b) in s["fields"].items()))
        for row in [*s["wrong"], *s["misread"], *s["dropped"]]:
            print("  ", row)
