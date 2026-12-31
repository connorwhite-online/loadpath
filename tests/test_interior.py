# ci-group: study
"""loadpath.interior on boxes whose play, offset, wall and way out are known in closed form."""
import copy
import json
import math

import numpy as np
import pytest

from loadpath.interior import FORMAT, grade

trimesh = pytest.importorskip("trimesh")
m3d = pytest.importorskip("manifold3d")

FLOOR = math.hypot(0.3, 0.2)                 # PA12 by SLS +-0.3 mm, component +-0.2 mm


def box(size, lo):
    return m3d.Manifold.cube(size).translate(tuple(lo))


def tm(man):
    m = man.to_mesh()
    return trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=False)


def tray(play=0.5, offset=0.0, lid=True, held="snap", ribs=True):
    """A 60 x 40 x 20 box, 2 mm walls, open at the top; a 30 x 20 x 1.6 board on a floor pad, `play` mm across
    each pair of ribs, its port `offset` mm off the opening's middle in y."""
    shell = box((60, 40, 20), (0, 0, 0)) - box((56, 36, 20), (2, 2, 2))
    b = np.array([4.0, 10.0, 6.0])           # the board's low corner
    shell += box((30, 20, 4), (b[0], b[1], 2))                          # the pad under it
    if ribs:
        h = play / 2
        shell += box((2, 20, 8), (b[0] + 30 + h, b[1], 2))              # behind it in x
        shell += box((2, 20, 8), (b[0] - h - 2 + 0.0, b[1], 2))
        shell += box((30, 2, 8), (b[0], b[1] - h - 2, 2)) + box((30, 2, 8), (b[0], b[1] + 20 + h, 2))
    port = box((2, 9, 3), (b[0] - 2, b[1] + 5.5 + offset, b[2] + 1.6))
    shell -= box((5, 11, 5), (-1, b[1] + 4.5, b[2] + 0.6))
    out = {"name": "tray", "exterior": tm(box((60, 40, 22), (0, 0, 0))),
           "parts": [{"id": "shell", "shape": tm(shell), "process": "sls", "material": "pa12"}],
           "components": [{"id": "board", "shape": tm(box((30, 20, 1.6), b)), "mass": 0.005},
                          {"id": "port", "shape": tm(port), "installedOn": "board", "mass": 0.001,
                           "alignTo": {"opening": "usb"}}],
           "openings": [{"id": "usb", "inward": "+x"}]}
    if lid:
        top = box((60, 40, 2), (0, 0, 20)) + box((30, 20, 20 - b[2] - 1.6 - 3 - play), (b[0], b[1], b[2] + 4.6 + play))
        top += box((10, 20, 3.5), (b[0] + 18, b[1], b[2] + 1.6 + play))  # a post down to the board itself
        out["parts"].append({"id": "lid", "shape": tm(top), "process": "sls", "material": "pa12",
                             **({"held": held} if held else {})})
    return out


def m(rep, mid):
    return next(x for x in rep["measures"] if x["id"] == mid)


def row(rep, mid, subject):
    return next(r for r in m(rep, mid)["rows"] if r["subject"].endswith(subject))


@pytest.fixture(scope="module")
def good():
    return grade(tray())


def test_a_located_board_passes_and_its_play_is_read_exactly(good):
    assert good["format"] == FORMAT
    fails = [r for x in good["measures"] for r in x["rows"] if r["verdict"] == "fail"]
    assert good["ok"], fails
    d = row(good, "holding", "board")["directions"]
    assert {k: v["state"] for k, v in d.items()} == dict.fromkeys(d, "held")
    for ax in "xy":
        assert row(good, "clearance", f"board along {ax}")["value"] == pytest.approx(0.5, abs=1e-3)
    json.dumps(good, default=float)


def test_a_seat_past_twice_the_tolerance_is_loose_and_one_under_it_will_not_go_in():
    loose = grade(tray(play=4 * FLOOR + 0.2))
    assert row(loose, "holding", "board")["verdict"] == "fail"
    tight = grade(tray(play=0.1))
    assert row(tight, "clearance", "board along y")["verdict"] == "fail"
    assert row(tight, "clearance", "board along y")["limit"]["min"] == pytest.approx(FLOOR, abs=1e-3)


def test_nothing_above_the_board_is_open_not_held():
    r = row(grade(tray(lid=False)), "holding", "board")
    assert r["verdict"] == "fail" and r["directions"]["+z"]["state"] == "open"


def test_a_lid_nothing_fastens_does_not_stay_shut():
    r = row(grade(tray(held=None)), "assembly", "lid: stays shut")
    assert r["verdict"] == "fail" and "+z" in r["why"]


def test_a_port_off_its_opening_fails_by_the_offset():
    r = grade(tray(offset=0.9))
    c = row(r, "openings", "centring")
    assert c["verdict"] == "fail" and c["value"] == pytest.approx(0.9, abs=0.11)
    assert row(r, "openings", "room round the port")["verdict"] == "fail"


def test_a_component_in_the_plastic_is_said_by_depth():
    p = tray()
    p["components"][0] = dict(p["components"][0], shape=tm(box((30, 20, 1.6), (4, 10, 5.7))))
    r = next(x for x in m(grade(p), "clearance")["rows"] if x["value"] is not None and x["value"] < 0)
    assert r["value"] == pytest.approx(-0.3, abs=0.02)


def test_a_part_boxed_in_has_no_way_out():
    p = tray(lid=False)
    p["parts"][0] = dict(p["parts"][0], shape=tm(box((60, 40, 30), (0, 0, 0)) - box((56, 36, 26), (2, 2, 2))))
    assert row(grade(p), "assembly", "board")["verdict"] == "fail"


def test_a_pouch_cell_is_never_a_stop():
    p = tray(lid=False)
    cell = {"id": "cell", "kind": "pouch-cell", "held": "tape", "shape": tm(box((30, 20, 4), (4, 10, 8.0)))}
    p["components"].append(cell)
    d = row(grade(p), "holding", "board")["directions"]["+z"]
    assert d["state"] == "on-cell"
    q = copy.copy(p)
    q["components"] = p["components"][:-1] + [dict(cell, kind="speaker")]
    assert row(grade(q), "holding", "board")["directions"]["+z"]["state"] == "on-loose"


def test_an_unknown_accuracy_is_asked_for_not_guessed():
    p = tray()
    p["parts"][0]["material"] = "unobtainium"
    with pytest.raises(ValueError, match="accuracy"):
        grade(p)


def test_a_picture_per_component(tmp_path):
    rep = grade(tray(), pictures=str(tmp_path))
    assert [x["subject"] for x in rep["pictures"]] == ["board"]
    assert (tmp_path / "board.png").stat().st_size > 10_000
    installed = rep["pictures"][0]["installed"]
    assert [x["subject"] for x in installed] == ["port"]
    assert (tmp_path / "port.png").stat().st_size > 10_000
    assert installed[0]["planes"]["z"] == pytest.approx(9.1)


def test_support_volume_requires_a_design_limit_to_fail(good):
    from loadpath.interior import _Reading, _making

    assert row(good, "making", "shell")["value"] == 0
    product = tray(lid=False)
    shell = product["parts"][0]
    shell.update(process="fdm", material="pla", build="-z")
    result = _making(_Reading(product, None))["rows"][0]
    assert result["value"] > 0 and result["verdict"] == "info"
    shell["supportFree"] = True
    required = _making(_Reading(product, None))["rows"][0]
    assert required["verdict"] == "fail" and required["limit"] == {"max": 0}


def test_no_material_credit_until_both_designs_meet_strength(tmp_path, monkeypatch):
    from loadpath import verify
    from loadpath.interior import _Reading, _material

    product = tray(lid=False)
    shape = {"type": "box", "min": [0, 0, 0], "max": [60, 40, 20]}
    study = dict(designSpace=shape, material="pa12", goal={"safetyFactor": 2},
                 supports=[dict(shape=dict(shape, max=[1, 40, 20]))],
                 loadCases=[dict(name="push", loads=[dict(shape=dict(shape, min=[59, 0, 0]), force=[0, 0, -10])])])
    (tmp_path / "study.json").write_text(json.dumps(study))
    product["conventional"] = dict(shape=tm(box((60, 40, 20), (0, 0, 0))), study="study.json")
    reading = _Reading(product, str(tmp_path))
    factors = iter([3, 1, 3, 2])
    monkeypatch.setattr(verify, "verify_part", lambda *a, **kw: {"safetyFactor": next(factors)})
    low = _material(reading)["rows"][0]
    assert low["verdict"] == "fail" and low["ratio"] is None
    high = _material(reading)["rows"][0]
    assert high["verdict"] == "pass" and 0 < high["ratio"] < 1
