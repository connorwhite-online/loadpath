# ci-group: resurface
"""The table of finished bodies reads what it says: an opening's outline in mm, and nothing unread ever passes."""
import json

import numpy as np
import pytest

pytest.importorskip("embreex")

from loadpath.evals import bodies  # noqa: E402


def _slot(w, h, long=30.0):
    """A slot with round ends through y, w x h mm."""
    import trimesh
    from shapely.geometry import LineString
    p = LineString([(-(w - h) / 2, 0), ((w - h) / 2, 0)]).buffer(h / 2, quad_segs=24)
    m = trimesh.creation.extrude_polygon(p, long).apply_translation([0, 0, -long / 2])
    return m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))


def _box(*size):
    import trimesh
    return trimesh.creation.box(size)


def _cut(m, *tools):
    for t in tools:
        m = m.difference(t, engine="manifold")
    return m


@pytest.mark.parametrize("hole, want", [
    (_slot(9, 3.2), 0.0),                                            # as meant
    (_box(9, 30, 3.2), 1.6 * (np.sqrt(2) - 1)),                      # square where round was meant: its corners
    (_slot(9.6, 3.8), 0.3),                                          # wide all round
])
def test_an_outline_is_read_in_mm(hole, want):
    wall = _box(40, 2, 20)
    r = bodies.outline(_cut(wall, hole), _slot(9, 3.2), wall, "+y", 2.0)
    assert abs(r["worst"] - want) < 0.03 and r["into"] < 0.03


def test_a_lump_in_an_opening_is_read_as_standing_in_it_and_a_seam_is_not_read():
    wall, slot = _box(40, 2, 20), _slot(9, 3.2)
    lump = _box(2, 2, 0.8).apply_translation([1, 0, 1.4])
    r = bodies.outline(_cut(wall, slot).union(lump, engine="manifold"), slot, wall, "+y", 2.0)
    assert r["into"] == pytest.approx(0.6, abs=0.05) and r["wide"] < 0.03
    split = _cut(wall, slot, _box(50, 5, 0.2))                       # two halves 0.2 mm apart, meeting at the port's middle
    assert bodies.outline(split, slot, wall, "+y", 2.0)["worst"] < 0.03


def test_only_the_skin_is_read_where_the_exterior_has_a_pocket_drawn_deeper_than_it():
    block, slot = _box(40, 20, 20), _slot(9, 3.2, 14.0).apply_translation([0, -10, 0])       # 7 mm into a solid exterior
    shell = _cut(block, _box(36, 16, 16), slot)                                              # delivered 2 mm thick
    assert bodies.outline(shell, slot, _cut(block, slot), "+y", 2.0)["worst"] < 0.03


def test_a_snap_pocket_is_found_beside_its_report_from_any_folder(tmp_path):
    (tmp_path / "cad").mkdir()
    _box(8, 4, 3).export(tmp_path / "cad" / "room.stl")
    enc = {"split": {"cut": {"normal": "+z"}, "snaps": {"sites": [{"id": "snap-1", "hookOn": "cover", "at": [0, 0, 5]}]},
                     "snapsGeometry": [{"id": "snap-1", "room": {"type": "mesh", "path": "cad/room.stl"}}]}}
    (home, p), = bodies._pockets(enc, {"base": None, "cover": None}, str(tmp_path))
    assert (home, p["inward"], p["at"]) == ("base", "-z", 5) and p["tool"].volume == pytest.approx(96)


def test_corners_say_how_square_a_port_is():
    assert bodies.corners(_slot(9, 3.2), "+y") < 0.02
    assert bodies.corners(_box(12, 5, 5), "+y") == pytest.approx(2.5 * (np.sqrt(2) - 1), abs=0.02)


def test_unread_is_never_a_pass():
    assert bodies._gate([])["verdict"] == "unmeasured"
    assert bodies._gate([(True, "")], ["no STEP"])["verdict"] == "unmeasured"
    assert bodies._gate([(False, "torn")], ["no STEP"])["verdict"] == "fail"
    assert bodies._gate([(True, "")])["verdict"] == "pass"


def test_a_product_that_lists_no_wires_is_not_finished_whatever_was_assumed_for_it():
    cell, wire = [{"id": "cell"}], {"id": "lead", "from": "cell", "to": "board"}
    fits = {"rows": [{"verdict": "pass", "subject": "cell leads", "why": "room for AWG 28"}]}
    assert bodies._wiring({"components": cell}, {"rows": [{"verdict": "info", "subject": "wires", "why": "none said"}]})["verdict"] == "unmeasured"
    assert bodies._wiring({"components": cell}, fits)["unmeasured"] == ["no wires listed (`wires`, docs/WIRES.md)"]
    assert bodies._wiring({"components": cell, "wires": [wire]}, fits)["verdict"] == "pass"
    near = {"rows": [*fits["rows"], {"verdict": "unmeasured", "subject": "lead", "why": "too close for the grid"}]}
    assert bodies._wiring({"components": cell, "wires": [wire]}, near)["verdict"] == "unmeasured"
    assert bodies._wiring({"components": cell}, {"rows": [{"verdict": "fail", "subject": "lead", "why": "no way"}]})["verdict"] == "fail"


def test_a_product_whose_every_part_is_read_and_joined_already_needs_no_lead():
    from loadpath import wiringneeds as W

    def read(comps, **more):
        said = W.no_lead(comps, W.needs(comps))
        return bodies._wiring({"components": comps}, {"rows": [{"verdict": "pass", "subject": "wires", "why": "", "noLead": said}]})
    board = {"id": "board", "watts": 0.4}
    usb = {"id": "connector", "installedOn": "board", "connector": "usb-c"}
    hub = read([board, usb])
    assert hub["verdict"] == "pass" and hub["says"] == "no lead is needed: board takes current, with connector soldered to board"
    assert read([board, usb, {"id": "cell", "kind": "battery"}])["verdict"] == "unmeasured"                       # a cell nobody joined
    assert read([{"id": "cell", "kind": "battery"}])["verdict"] == "unmeasured"                                   # and one that feeds nothing
    assert read([board, usb, {"id": "cell", "kind": "battery", "joint": "spring"}])["verdict"] == "pass"
    assert read([board, usb, {"id": "thing"}])["verdict"] == "unmeasured"                                         # nobody can tell what it is
    assert read([board, usb, {"id": "thing", "external": True}])["verdict"] == "unmeasured"                       # nor whether it is fed from outside
    assert read([board, usb, {"id": "thing", "joint": "none"}])["verdict"] == "pass"


def test_the_six_answers_of_a_fit_show_the_worst_part_and_how_many():
    part = dict.fromkeys(("in", "seats", "held", "linesUp", "room", "closes"), "n/a")
    fit = {"verdict": "fail", "parts": {"board": {**part, "in": "pass", "held": "fail"}, "cell": {**part, "in": "undecided", "held": "pass"}}}
    last = bodies._fits([{"product": "lamp", "fit": fit}, {"product": "pod"}])[-2:]
    assert last == ["| lamp | undecided 1 of 2 | - | FAIL 1 of 2 | - | - | - | FAIL |", "| pod | - | - | - | - | - | - | unmeasured |"]


def test_a_product_with_nothing_delivered_is_a_row_that_says_so(tmp_path, capsys):
    d = tmp_path / "enc"
    d.mkdir()
    (d / "brief.json").write_text(json.dumps({"name": "lamp"}))
    (d / "lamp.study.json").write_text(json.dumps({"name": "lamp", "keepOut": []}))
    (tmp_path / "enc.err").write_text("\tElapsed (wall clock) time (h:mm:ss or m:ss): 7:06.10\n\tMaximum resident set size (kbytes): 3145728\n")
    assert bodies.main([str(tmp_path)]) == 1
    said = capsys.readouterr().out
    assert "0 of 1 products finished" in said and "| lamp | no: nothing delivered |" in said and "| 426 | 3.0 |" in said
    assert json.loads((d / "bodies" / "body.json").read_text())["finished"] is False
    assert bodies.main([str(tmp_path / "enc" / "bodies")]) == 2


def test_a_drawn_region_that_cannot_be_read_is_unread_and_the_row_goes_on(monkeypatch):
    from shapely.errors import GEOSException

    from loadpath import drawncheck
    monkeypatch.setattr(drawncheck, "drawn_check", lambda *_: (_ for _ in ()).throw(GEOSException("TopologyException: free hole")))
    assert bodies._regions(None, None, "base") == [{"id": "drawn regions", "error": "TopologyException: free hole"}]


def test_the_worst_load_is_named_with_its_place_and_layers():
    from loadpath.enclosure import worst_case
    rows = [{"name": "drop", "safetyFactor": 2.0, "peakAt": [1.04, 2, 3]}, {"name": "pull", "safetyFactor": 3.0, "interlayerSafetyFactor": 1.33, "interlayerAt": [4, 5, 6], "peakAt": [0, 0, 0]}]
    assert worst_case(rows) == {"name": "pull", "safetyFactor": 1.33, "peakAt": [4.0, 5.0, 6.0], "acrossLayers": True}
    assert worst_case(rows[:1])["peakAt"] == [1.0, 2.0, 3.0] and worst_case([]) is None and worst_case(None) is None
