# ci-group: fitting
"""loadpath.wiringneeds: which connections a product lacks, held to lists written by hand from the makers' documents before the
module was; and, on boxes, what a lead or a joint has to say."""
import os

import pytest

from test_interior import box, tm

from loadpath import interiorstandard as std
from loadpath import wiringneeds as W
from loadpath.interior import _Reading


def c(i, on=None, kind=None, **more):
    return {"id": i, **({"installedOn": on} if on else {}), **({"kind": kind} if kind else {}), **more}


# Each product as loadpath/evals had it on 2026-12-31, with no wires, and the connections its maker makes, (part, board). The list was
# written first. Sources: each module of loadpath/evals/interiors; the last seven are generic (evals/products.py).
BY_HAND = {
    "tinywatch": ([c("board"), c("usbc", "board"), c("battery", kind="pouch-cell"), c("button-right"), c("button-left"), c("button-low"),
                   c("display", external=True)], ["battery", "display"]),
    "multisensor": ([c("board"), c("usbc", "board"), c("speaker", "board"), c("air-sensor")], ["air-sensor", "speaker"]),
    "omi": ([c("board"), c("light"), c("contact", "upper"), c("battery", kind="coin-cell"), c("motor"), *(c(f"magnet-{i}") for i in range(4))],
            ["battery", "motor", "contact"]),
    "ubo": ([c("pi"), c("side", "pi"), c("face", "pi")], ["side", "face"]),
    "neardap": ([c("board"), c("usbc", "board")], []),
    "pi3case": ([c("pi")], []),
    "remote": ([c("board"), c("led", "board"), c("batteries"), c("door", external=True)], ["batteries"]),
    "band-pod": ([c("board"), c("cell", kind="pouch-cell"), c("motor"), c("back", external=True)], ["cell", "motor"]),
    "speaker": ([c("driver", watts=0.5), c("cell"), c("amp", watts=1.0), c("usbc", "amp"), c("cover", external=True)], ["driver", "cell"]),
    "tool-grip": ([c("motor"), c("cell"), c("trigger"), c("board")], ["motor", "cell", "trigger"]),
    "smart-button": ([c("back", role="seat", external=True), c("switch", "back", role="switch"), c("board", "back"), c("cell")], ["switch", "cell"]),
    "desk-hub": ([c("board", watts=0.4), c("connector", "board")], []),
    "hub-door": ([c("board", watts=0.4), c("connector", "board"), c("foot", external=True)], []),
}


def test_the_connections_each_product_lacks_against_the_hand_written_list():
    found, missed, asked, invented = [], [], [], []
    for name, (parts, want) in BY_HAND.items():
        n = W.needs(parts)
        got = [i for m in n["missing"] for i in m["parts"]]
        alone = len(n["ask"]) + len(set(n["parts"]) - set(n["on"])) < 2
        ask = [] if alone else n["ask"]
        found += [(name, i) for i in want if i in got]
        asked += [(name, i) for i in ask]
        missed += [(name, i) for i in want if i not in got and i not in ask]
        invented += [(name, i) for i in got if i not in want]
    assert len(found) == 16 and not [q for q in invented if q != ("speaker", "amp")]
    # "driver" is a driver board in the parts-list reader's words, so the amp is joined to it and not it to the amp: the same lead
    assert missed == [("speaker", "driver")]
    assert sorted(asked) == [("omi", "light"), ("tinywatch", "button-left"), ("tinywatch", "button-low"), ("tinywatch", "button-right"),
                             ("ubo", "face"), ("ubo", "side")]


# ---------------------------------------------------------------- boxes

SHELL = box((60, 40, 20), (0, 0, 0)) - box((56, 36, 18), (2, 2, 2))
BOARD = {"id": "board", "shape": tm(box((30, 20, 1.6), (5, 10, 5)))}
CELL = {"id": "cell", "shape": tm(box((15, 20, 5), (41, 10, 5)))}                   # 6 mm beside the board
LEAD = {"id": "lead", "from": {"component": "cell", "at": [41, 20, 7.5], "direction": "-x", "joint": "solder", "pad": 1.5},
        "to": {"component": "board", "at": [30, 20, 9], "direction": "+z", "joint": "solder", "pad": 1.5},
        "cable": {"type": "wire", "awg": 28, "insulation": "silicone"}, "length": 34, "sources": {"length": "assumed"}}


def read(comps, **more):
    r = _Reading({"exterior": tm(box((60, 40, 20), (0, 0, 0))), "components": comps, **more,
                  "parts": [{"id": "shell", "shape": tm(SHELL), "process": "sls", "material": "pa12"}]}, None)
    return std.wiring(r)


def said(m, subject):
    return next(q for q in m["rows"] if q["subject"] == subject)


def test_a_product_with_its_wiring_left_out_does_not_pass():
    m = read([BOARD, CELL])
    q = said(m, "cell: connected")
    assert m["verdict"] == q["verdict"] == "unmeasured" and "joins it to board" in q["why"] and "wires" in q["why"]


def test_a_lead_said_in_full_joins_them_and_what_is_assumed_is_told():
    m = read([BOARD, CELL], wires=[LEAD])
    assert m["verdict"] == "pass" and said(m, "cell: connected")["verdict"] == "pass"
    assert "length" in said(m, "lead: described")["assumed"]


@pytest.mark.parametrize("gone, word", [("length", "length"), ("cable", "thickness"), ("joint", "how it is joined"), ("plug", "which plug")])
def test_what_a_lead_does_not_say_is_named(gone, word):
    w = {**LEAD, "from": dict(LEAD["from"])}
    if gone == "plug":
        w["from"]["joint"] = "plug"
    elif gone == "joint":
        del w["from"]["joint"]
    else:
        del w[gone]
    m = read([BOARD, CELL], wires=[w])
    q = said(m, "lead: described")
    assert m["verdict"] == q["verdict"] == "unmeasured" and word in q["why"]


@pytest.mark.parametrize("more, word", [
    ({"plug": "jst-sh-4", "cable": {"type": "bundle", "wires": 6, "awg": 28, "insulation": "pvc"}}, "6 wires"),
    ({"plug": "jst-gh-6", "cable": {"type": "bundle", "wires": 6, "awg": 22, "insulation": "pvc"}}, "AWG 22")])
def test_a_plug_that_cannot_take_its_wires_fails(more, word):
    w = {**LEAD, "cable": more["cable"], "from": {**LEAD["from"], "joint": "plug", "plug": more["plug"]}}
    d = W.described(w, {"cell": CELL, "board": BOARD})
    assert any(word in q for q in d["wrong"]) and not d["missing"]
    assert W.described(w, {"cell": {**CELL, "connector": "x"}, "board": BOARD}, {"cell": "JST_PH_B2B"})["wrong"][0].startswith("a jst-")


def test_a_joint_is_one_word_and_is_looked_for_in_the_shapes():
    def joined(j, at=(41, 10, 5)):
        m = read([BOARD, {**CELL, "shape": tm(box((15, 20, 5), at)), "joint": j}])
        return said(m, "cell: connected")
    assert joined("spring", (35.5, 10, 5))["verdict"] == "pass"                      # 0.5 mm from it
    assert joined("spring")["verdict"] == "unmeasured"                              # 6 mm, and nothing said to bridge it
    assert joined({"by": "solder", "lead": 8})["verdict"] == "pass"
    assert joined({"by": "solder", "lead": 5})["verdict"] == "fail"                 # a 5 mm tail over at least 6
    with pytest.raises(ValueError, match="glue"):
        joined("glue")
    assert said(read([BOARD, {**CELL, "joint": "none"}]), "cell: connected")["verdict"] == "unmeasured"     # a cell takes part whatever is said


def test_nothing_to_wire_passes_with_one_row():
    m = read([BOARD])
    assert m["verdict"] == "pass" and len(m["rows"]) == 1
    assert m["rows"][0]["noLead"] == "no lead is needed: board takes current, and nothing else does"
    assert not any(q.get("noLead") for q in read([BOARD, CELL])["rows"])
    m = read([BOARD, {**CELL, "id": "thing"}])
    assert not any(q.get("noLead") for q in m["rows"])
    assert m["verdict"] == "unmeasured" and "kind" in said(m, "thing: connected")["why"]
    assert read([BOARD, {**CELL, "id": "thing", "joint": "none"}])["verdict"] == "pass"


@pytest.mark.parametrize("slot, verdict", [(0.45, "fail"), (0.85, "pass")])
def test_a_lead_thinner_than_the_grid_is_not_failed_for_what_the_grid_cannot_see(slot, verdict):
    """Each side of the slot may stand 0.3 mm nearer: 0.45 is shut at the worst sizes and 0.85 has 0.25 left, both under two cells of the
    grid. passage.py shows which; until 2027-01-01 the first was `unmeasured`."""
    wall = box((2, 36, 18), (36, 2, 2)) - box((2, 20, slot), (36, 10, 7.3))
    flat = {**LEAD, "cable": {"type": "fpc", "width": 6, "thickness": 0.1}, "from": {**LEAD["from"], "at": [41, 20, 7.3 + slot / 2]}}
    r = _Reading({"exterior": tm(box((60, 40, 20), (0, 0, 0))), "components": [BOARD, CELL], "wires": [flat],
                  "parts": [{"id": "shell", "shape": tm(SHELL + wall), "process": "sls", "material": "pa12"}]}, None)
    assert said(std.wiring(r), "lead")["verdict"] == verdict


def test_what_a_boards_own_designator_names_is_soldered_and_a_chain_is_one_net():
    n = W.needs([c("board"), c("board-J2", "board"), c("cell"), c("switch")],
                [{"id": "a", "from": "cell", "to": "switch"}, {"id": "b", "from": "switch", "to": "board-J2"}])
    assert n["missing"] == [] and n["on"] == {"board-J2": "board"}


def test_a_motor_on_the_parts_list_and_not_in_the_product_is_named(tmp_path):
    f = os.path.join(tmp_path, "parts.csv")
    with open(f, "w") as fh:
        fh.write("name,quantity\n3V vibration motor 10mm,1\n")
    m = read([BOARD], partsList=f)
    assert m["verdict"] == "unmeasured" and any("motor" in q["subject"] for q in m["rows"])


def test_a_port_on_a_board_is_its_socket_and_asks_nothing():
    n = W.needs([{"id": "board", "mass": 0.005}, {"id": "port", "installedOn": "board", "alignTo": {"opening": "usb"}}])
    assert n["on"] == {"port": "board"} and not n["ask"] and not n["missing"]


def test_the_evals_own_products_lack_nothing(tmp_path):
    pytest.importorskip("manifold3d")
    from loadpath.evals import products
    for name in products.PRODUCTS:
        b = products.PRODUCTS[name](str(tmp_path))
        ids = {k["id"]: k for k in b["components"]}
        wires = W.plain(b.get("wires"), ids)
        n = W.needs(b["components"], wires)
        assert not n["missing"] and (len(n["ask"]) + len(n["parts"]) < 2 or not n["ask"]), name
