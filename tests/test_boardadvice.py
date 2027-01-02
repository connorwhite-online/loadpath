# ci-group: fitting
"""
What a change of the board would gain its case, and the other way round (loadpath/boardadvice.py), on a board of KiCad library footprints in a
snug box: as it is, and with one flaw of a known size. Each answer was placed again to be given, so the moves here are checked against what was planted.
"""
import hashlib
import json
import math
import os
import re
import sys

import numpy as np
import pytest

from loadpath import boardadvice as A

m3d = pytest.importorskip("manifold3d")
trimesh = pytest.importorskip("trimesh")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOARD = os.path.join(ROOT, "tests", "data", "kicad", "sensor-board.kicad_pcb")


def _stl(path, m):
    m = m.to_mesh()
    trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts)).export(str(path))
    return str(path)


def _changed(path, ref, by=(0.0, 0.0), turn=0.0, lock=False):
    """The fixture's text with one footprint moved (mm on KiCad's page, y down) or locked, in a file of its own."""
    t = open(BOARD).read()
    j = max(t.rfind("(footprint", 0, t.index(f'"Reference" "{ref}"')), 0)
    m = re.compile(r"\(at ([-\d.]+) ([-\d.]+)(?: ([-\d.]+))?\)").search(t, j)
    at = f"(at {float(m[1]) + by[0]:g} {float(m[2]) + by[1]:g} {float(m[3] or 0) + turn:g})"
    path.write_text(t[:m.start()] + ("(locked yes) " if lock else "") + at + t[m.end():])
    return str(path)


def _brief(tmp, board=BOARD, size=(44.0, 36.0, 16.0), low=None, port=0.0, lift=0.0, extra=(), wires=()):
    """A box round the board, 1.2 mm of skin, its USB-C opening in the -y wall. low: (x0, x1, mm) the roof comes down over that stretch.
    lift: mm the opening stands higher."""
    W, L, H = size
    box = m3d.Manifold.cube(size).translate((-W / 2, -L / 2, -H / 2))
    if low:
        x0, x1, mm = low
        box = box - m3d.Manifold.cube((x1 - x0, L + 2, mm + 1)).translate((x0, -L / 2 - 1, H / 2 - mm))
    usb = m3d.Manifold.cube((10.4, 2.2, 4.6)).translate((port - 5.2, -L / 2 - 1.0, lift - 3.3))
    return {"name": "box", "exterior": _stl(tmp / "ext.stl", box - usb), "skin": 1.2,
            "openings": [{"id": "usb", "shape": _stl(tmp / "port.stl", usb), "inward": "+y"}],
            "components": [{"id": "board", "kicad": {"file": board, "connectors": {"J1": {"opening": "usb"}}}, "rotate": "none", "margin": 0.3}, *extra],
            **({"wires": list(wires)} if wires else {}), "split": {"normal": "z"}, "loads": {"use": {"place": "table"}}, "material": "pa12", "process": "sls"}


def test_a_board_that_suits_its_case_gets_no_advice_and_is_not_written(tmp_path):
    sha = hashlib.sha256(open(BOARD, "rb").read()).hexdigest()
    (tmp_path / "b.json").write_text(json.dumps(_brief(tmp_path)))
    r = A.run(str(tmp_path / "b.json"), str(tmp_path / "out"))
    assert r["fits"] and not r["suggestions"] and not r["notMoved"] and not r["case"], r["say"]
    assert "Nothing to suggest" in r["say"]
    assert sorted(os.listdir(tmp_path / "out")) == ["board-advice.json", "board-advice.png"]         # no board, not even a copy
    assert hashlib.sha256(open(BOARD, "rb").read()).hexdigest() == sha


def test_a_socket_beside_its_opening_goes_back_to_it(tmp_path):
    r = A.advise(_brief(tmp_path, _changed(tmp_path / "s.kicad_pcb", "J1", (6.0, 0.0))))
    f = r["suggestions"][0]
    assert not r["fits"] and f["ref"] == "J1" and f["kind"] == "socket"
    assert np.allclose(f["move"]["by"], [-6.0, 0.0], atol=0.1) and f["gain"]["fits"]["after"]
    assert f["gain"]["port"]["offBefore"]["predicted"] == pytest.approx(f["gain"]["port"]["offBefore"]["measured"], abs=0.1)
    # the other way round, tried too: the opening comes to the socket
    c, = [c for c in r["case"] if c["kind"] == "opening"]
    assert c["fits"] and np.allclose(c["by"], [6.0, 0.0, 0.0], atol=0.1)
    # and what stood at the old place on the board stands there now
    assert f["board"]["parts"] == A._in_the_way(A._Scene(_brief(tmp_path), None, None, (), str(tmp_path)), "J1", np.eye(4))["parts"]


def test_a_socket_on_the_wrong_edge_is_turned_to_its_opening(tmp_path):
    r = A.advise(_brief(tmp_path, _changed(tmp_path / "t.kicad_pcb", "J1", (14.0, -10.0), 90.0)))
    f = r["suggestions"][0]
    assert f["ref"] == "J1" and f["move"]["turn"] == 270.0 and "faces +x" in f["why"]
    assert abs(f["gain"]["port"]["offset"]["x"]) < 0.06


def test_a_part_under_a_low_roof_comes_first_with_what_the_form_would_need(tmp_path):
    r = A.advise(_brief(tmp_path, low=(4.0, 30.0, 3.5)))
    f = r["suggestions"][0]
    assert f["ref"] == "J3" and f["kind"] == "part" and not f["board"]["parts"] and not f["board"]["holes"]      # the 8.5 mm header, to free board
    g = f["gain"]["form"]
    # 8.5 mm of header, 0.3 of clearance, 1.2 of skin under a roof 4.5 mm over the middle
    assert g["along"] == "+z" and abs(g["measured"] - g["predicted"]) <= 0.35
    c, = [c for c in r["case"] if c["kind"] == "form"]
    assert c["mm"] == g["measured"] and c["notAt"] < c["mm"]
    # one that is locked stays, and the case is what is left to change
    r = A.advise(_brief(tmp_path, _changed(tmp_path / "l.kicad_pcb", "J3", lock=True), low=(4.0, 30.0, 3.5)))
    assert not r["suggestions"] and r["notMoved"][0]["fixed"] == "locked in KiCad" and r["case"]


def test_one_tall_part_that_sets_the_size_of_the_form(tmp_path):
    # the header 11 mm tall: it alone is at the roof, the next part 3.3 mm under it, and there is room for it below the board
    b = _brief(tmp_path, size=(44.0, 36.0, 30.0), lift=4.3)
    b["components"][0]["kicad"]["heights"] = {"J3": 11.0}
    r = A.advise(b)
    f, = r["suggestions"]
    g = f["gain"]["form"]
    assert r["fits"] and f["ref"] == "J3" and g["along"] == "+z" and not f["board"]["parts"]
    assert g["predicted"] == pytest.approx(3.3, abs=0.3) and 0.75 * g["predicted"] < g["measured"] <= g["predicted"] + 0.05
    assert "bottom face" in f["move"]["over"]


def test_a_part_of_a_size_nobody_gave_is_asked_about(tmp_path):
    b = _brief(tmp_path, low=(4.0, 30.0, 3.5))
    t = open(BOARD).read().replace("PinHeader_1x04_P2.54mm_Vertical", "Own_Part")
    (tmp_path / "q.kicad_pcb").write_text(t)
    b["components"][0]["kicad"]["file"] = str(tmp_path / "q.kicad_pcb")
    r = A.advise(b)
    assert not r["suggestions"] and [q["ref"] for q in r["questions"]] == ["J3"], r["say"]
    assert re.search(r"no more than [\d.]+ mm", r["questions"][0]["ask"])


def test_a_lead_that_crosses_the_board_gets_its_socket_on_its_own_side(tmp_path):
    cell = {"id": "cell", "shape": {"type": "box", "min": [-43.8, -12, -5], "max": [-19.8, 12, 0]}, "mass": 0.01, "place": "given",
            "ports": [{"id": "lead", "at": [-19.8, -9.0, -2.5], "direction": "+x", "joint": "solder"}]}
    wire = {"id": "lead", "cable": {"type": "bundle", "wires": 2, "awg": 28, "insulation": "silicone"}, "from": "cell.lead", "to": "board-J2.mate"}
    r = A.advise(_brief(tmp_path, size=(92.0, 40.0, 16.0), port=22.0, extra=[cell], wires=[wire]))
    f, = r["suggestions"]
    c = f["gain"]["cable"]
    assert r["fits"] and f["ref"] == "J2" and not f["board"]["parts"] and not f["board"]["holes"]
    assert c["measured"] > A.HAND and abs(c["measured"] - c["predicted"]) < 8.0
    assert c["tightestBend"]["after"] >= c["tightestBend"]["allowed"]
    # to the edge that looks at the cell
    assert f["move"]["to"][0] < -14.0 and f["move"]["turn"] == 90.0


def test_a_socket_set_back_from_its_edge_comes_out_to_its_opening(tmp_path):
    # 3 mm further in on the board: the laminate meets the wall 1.3 mm on, the other 1.7 a plug would not reach
    r = A.advise(_brief(tmp_path, _changed(tmp_path / "b.kicad_pcb", "J1", (0.0, -3.0))))
    f, = r["suggestions"]
    g = f["gain"]["port"]
    assert r["fits"] and f["ref"] == "J1" and np.allclose(f["move"]["by"], [0.0, -1.7], atol=0.1)
    assert g["recess"]["after"] == pytest.approx(0.3, abs=0.05) and g["measured"] == pytest.approx(g["predicted"], abs=0.1)


def test_a_screw_hole_with_a_part_in_its_sleeve_moves_clear_of_it(tmp_path):
    # C2 set down 2.3 mm from H2's middle: an M2.5 sleeve is 2.75 mm round its middle, whichever face it is on
    r = A.advise(_brief(tmp_path, _changed(tmp_path / "h.kicad_pcb", "C2", (13.2, -4.5))))
    f, = r["suggestions"]
    assert r["fits"] and f["kind"] == "hole" and f["ref"] == "H2" and "C2" in f["why"]
    assert 0.4 <= f["move"]["mm"] <= 1.0 and f["move"]["by"][0] > 0.0


def test_what_the_brief_puts_on_the_board_has_the_board_under_it(tmp_path):
    # an open box bearing on the board: no part goes inside it, and its side is read from the laminate
    b = _brief(tmp_path, size=(44.0, 36.0, 30.0))
    hood = m3d.Manifold.cube((20.0, 8.0, 5.0)).translate((-8.0, 0.0, 1.6)) - m3d.Manifold.cube((18.0, 6.0, 4.5)).translate((-7.0, 1.0, 1.0))
    b["components"].append({"id": "hood", "shape": _stl(tmp_path / "hood.stl", hood), "installedOn": "board", "mass": 0.001})
    sc = A._Scene(b, None, None, (), str(tmp_path))
    at = sc.items["C5"]["part"]["at"]
    way = A._in_the_way(sc, "C1", A._rigid(sc.items["C1"]["part"]["at"], [1.0, 4.0]))
    assert sc.items["hood"]["part"]["side"] == "top" and way["bodies"] == ["hood"] and not A._free(way)
    assert "bodies" not in A._in_the_way(sc, "C5", A._rigid(at, [1.0, 4.0]))                    # the other face is free


def test_moves_are_rigid_and_turn_a_part_over_without_mirroring_it():
    M = A._rigid([1.0, 2.0], [5.0, -1.0], 90.0, 1.6)
    assert np.linalg.det(M[:3, :3]) == pytest.approx(1.0)
    assert np.allclose(A._flat(M, [[1.0, 2.0]]), [[5.0, -1.0]])
    assert math.isclose(A._tf(M, [[1.0, 2.0, 1.6]])[0][2], 0.0, abs_tol=1e-9)                   # what sat on the top face sits on the bottom


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
