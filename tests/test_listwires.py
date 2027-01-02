# ci-group: study
"""A parts list's leads in the brief (loadpath/listwires.py): what the board's sockets and the list say, and a question for the rest, never a made-up figure."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from loadpath import listwires, wires
from loadpath.partrecord import Part
from loadpath.product import Figure, _Say
from loadpath.schema import lint
from loadpath.wiringneeds import described, needs, plain


def part(pid, name, kind, size):
    return Part(pid, name, kind, figures={"size": Figure(size, "given")})


def row(n, name, role="place", became=(), says=None):
    return {"n": n, "name": name, "role": role, "says": says or name, "became": list(became)}


GH = {"board": "board", "ref": "J1", "how": "lead", "at": [10.0, 0.0, 4.0], "direction": "+z", "contacts": 6, "footprint": "JST_GH_BM06B-GHS-TBT_1x06-1MP_P1.25mm_Vertical",
      "text": "SEN66", "to": "sensor", "from": "J1 is called SEN66"}
HOLES = {"board": "board", "ref": "J5", "how": "wires", "at": [-3.0, 8.0, -1.0], "direction": "-z", "contacts": 2, "footprint": "holes", "text": "Solder Holes for up to 24 ga wire",
         "to": "speaker", "from": "row 11 has it at J5"}
FLAT = {"board": "board", "ref": "503480-1800", "how": "lead", "footprint": "503480-1800", "to": "display", "from": "it takes a flat cable"}


def made(parts, ends, rows, **answers):
    say = _Say({k.replace("__", "."): v for k, v in answers.items()}, ())
    comp = {p.id: {"id": p.id, "size": p.value("size"), "place": "auto", "kind": p.kind} for p in parts}
    got = listwires.lay(say, comp, ends, parts, rows)
    return got, comp, say


BOARD = part("board", "Main board", "board", [60, 50, 2])


def test_a_named_socket_and_the_lists_cable_are_one_lead_described_as_far_as_anybody_says():
    parts = [BOARD, part("sensor", "Sensirion SEN66 air sensor", "sensor", [55, 25, 21]), part("speaker", "CMS-2514", "speaker", [25, 14, 4])]
    rows = [row(1, "Main board", became=["board"]), row(2, "SEN66 sensor", became=["sensor"]), row(3, "SEN66 cable", "cable"), row(4, "Ribbon", "cable"), row(5, "CMS-2514", became=["speaker"])]
    (air, talk), comp, say = made(parts, [GH, HOLES], rows)
    assert air["to"] == "board.J1" and comp["board"]["ports"][0] == {"id": "J1", "at": [10.0, 0.0, 4.0], "direction": "+z", "joint": "plug", "plug": "jst-gh-6"}
    assert air["cable"]["wires"] == 6 and air["cable"]["awg"] == 26 and air["sources"]["cable"].startswith("assumed")
    assert talk["cable"]["awg"] == 24 and talk["cable"]["wires"] == 2 and talk["to"] == "board.J5"                                 # the most its holes take
    assert rows[2]["wire"] == air["id"] and "wire" not in rows[3]
    assert "length" not in air and "joint" not in air["from"] and {m["id"]: m["blocks"] for m in say.missing} == {"sensor.lead": False, "speaker.lead": False}
    n = needs(list(comp.values()), plain([air, talk], comp))
    assert not n["missing"] and len(n["joined"]) == 2
    (air, _), comp, say = made(parts, [GH, HOLES], rows, sensor__lead="40, jst-gh-6, -x@0,3.2")
    assert air["from"] == "sensor.lead" and comp["sensor"]["ports"] == [{"id": "lead", "at": [-27.5, 0.0, 3.2], "direction": "-x", "joint": "plug", "plug": "jst-gh-6"}]
    d = described(plain([{**air, "from": {"component": "sensor", **comp["sensor"]["ports"][0]}, "to": {"component": "board", **comp["board"]["ports"][0]}}], comp)[0], comp)
    assert not d["missing"] and not d["wrong"]


def test_a_cell_has_a_pair_to_the_board_and_a_display_its_own_flat():
    """The Omi list's own words for its cell's lead; a board known from a STEP says that a flat plugs in there and not where."""
    parts = [BOARD, part("cell", "Lithium battery", "pouch-cell", [16, 16, 6]), part("display", "Display", "display", [33, 39, 2])]
    rows = [row(1, "Main board", became=["board"]), row(2, "Lithium battery", became=["cell"], says="Lithium battery 150mAh;线长6mm-D16*H6.1mm-32AWG"), row(3, "Display", became=["display"])]
    (w,), comp, say = made(parts, [FLAT], rows)
    assert w["length"] == 6 and w["cable"]["awg"] == 32 and w["from"] == {"component": "cell", "joint": "solder"} and w["to"] == {"component": "board"}
    assert comp["display"]["joint"]["by"] == "plug" and comp["display"]["joint"]["to"] == "board" and "lead" not in comp["display"]["joint"]
    (w,), comp, _ = made(parts, [FLAT], rows, cell__lead="solder", display__lead="18")
    assert w["to"] == {"component": "board", "joint": "solder"} and comp["display"]["joint"]["lead"] == 18
    assert made(parts[1:], [], rows[1:])[0] == []                                      # no board in the product: nothing to join it to, and nothing made up
    with pytest.raises(ValueError, match="cell.lead"):
        made(parts, [], rows, cell__lead="yes")


def test_a_lead_nobody_says_the_place_of_passes_the_brief_and_is_not_laid(tmp_path):
    parts = [BOARD, part("sensor", "SEN66", "sensor", [55, 25, 21])]
    (w,), comp, _ = made(parts, [GH], [row(1, "Main board", became=["board"]), row(2, "SEN66", became=["sensor"])])
    brief = {"name": "x", "exterior": {"type": "box", "min": [0, 0, 0], "max": [90, 90, 60]}, "components": list(comp.values()), "wires": [json.loads(json.dumps(w))]}
    assert not [x for x in lint(brief, "enclosure") if x["level"] == "error" and "wires" in str(x.get("path"))]
    at = {k: (np.eye(3), np.zeros(3)) for k in comp}
    assert wires._port_world(w["from"], comp, at) is None and wires._port_world(w["to"], comp, at)["component"] == "board"
    judge = wires.placement_judge([w], list(comp.values()))
    info = SimpleNamespace(transforms=at, new=["board"])
    assert judge(vars(info)) == 0.0 and (judge.quick(["board"], np.eye(3), np.zeros((4, 3)), at) == 0).all()
