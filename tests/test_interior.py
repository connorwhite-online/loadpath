# ci-group: seats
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


def tray(play=0.5, offset=0.0, lid=True, held="snap", ribs=True, solid=False):
    """A 60 x 40 x 20 box, 1.5 mm walls, open at the top; a 30 x 20 x 1.6 board on a floor pad, `play` mm across
    each pair of ribs, its port `offset` mm off the opening's middle in y."""
    shell = box((60, 40, 20), (0, 0, 0)) - box((57, 37, 20), (1.5, 1.5, 1.5))
    b = np.array([4.0, 10.0, 6.0])           # the board's low corner
    h = play / 2 if ribs else 0.0
    shell += box((30 + 2 * h, 20 + 2 * h, 4.5), (b[0] - h, b[1] - h, 1.5))  # the pad under it, up to the ribs: no slot
    if not solid:
        shell -= box((26, 16, 4), (b[0] + 2, b[1] + 2, 0))              # hollow from below
    if ribs:
        shell += box((1.5, 20, 8.5), (b[0] + 30 + h, b[1], 1.5))              # behind it in x
        shell += box((b[0] - h - 1.5, 20, 8.5), (1.5, b[1], 1.5))             # and before it, out to the wall
        shell += box((30, 1.5, 8.5), (b[0], b[1] - h - 1.5, 1.5)) + box((30, 1.5, 8.5), (b[0], b[1] + 20 + h, 1.5))
    port = box((2, 9, 3), (b[0] - 2, b[1] + 5.5 + offset, b[2] + 1.6))
    shell -= box((5, 11, 5), (-1, b[1] + 4.5, b[2] + 0.6))
    out = {"name": "tray", "exterior": tm(box((60, 40, 22), (0, 0, 0))),
           "parts": [{"id": "shell", "shape": tm(shell), "process": "sls", "material": "pa12"}],
           "components": [{"id": "board", "shape": tm(box((30, 20, 1.6), b)), "mass": 0.005},
                          {"id": "port", "shape": tm(port), "installedOn": "board", "mass": 0.001,
                           "alignTo": {"opening": "usb"}}],
           "openings": [{"id": "usb", "inward": "+x"}]}
    if lid:
        top = box((60, 40, 1.5), (0, 0, 20)) + box((29, 20, 20 - b[2] - 1.6 - 3 - play), (b[0] + 1, b[1], b[2] + 4.6 + play))
        top += box((29, 20, 3.5), (b[0] + 1, b[1], b[2] + 1.6 + play))  # a post down to the board, clear of its port
        # a lip into the tray, 0.4 mm clear of its walls
        top += box((56.2, 36.2, 1.5), (1.9, 1.9, 18.5)) - box((53.2, 33.2, 1.5), (3.4, 3.4, 18.5))
        if held == "snap":                                             # a bead on each long side of it, 0.4 mm under the wall it snaps into
            for y0, y1, g in ((1.1, 2.0, 0.9), (38.0, 38.9, 38.0)):
                top += box((10, y1 - y0, 0.8), (25, y0, 18.5))
                shell -= box((12, 1.1, 1.0), (24, g, 18.4))
            out["parts"][0]["shape"] = tm(shell)
        if not solid:
            top -= box((25, 16, 30), (b[0] + 3, b[1] + 2, b[2] + 3.6 + play))      # hollow, open at the top
        out["parts"].append({"id": "lid", "shape": tm(top), "process": "sls", "material": "pa12",
                             **({"held": held} if held else {})})
    return out


def m(rep, mid):
    return next(x for x in rep["measures"] if x["id"] == mid)


def row(rep, mid, subject):
    return next(r for r in m(rep, mid)["rows"] if r["subject"].endswith(subject))


@pytest.fixture(scope="module", autouse=True)
def no_push():
    """How hard a snap pushes, going in and once home, is tests/test_closingforce.py's: solved here, the tray's took 50 s in every test."""
    from loadpath import closing
    from loadpath.interior import _row
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(closing, "_push_rows", lambda *a: [])
        mp.setattr(closing, "_left_bent", lambda r, x, *a: _row(f"{x.id}: left bent", None, "info", "not asked in this file"))
        yield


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


def test_a_fit_that_is_not_decided_is_not_ok(monkeypatch):
    from loadpath import fitreport
    real = fitreport.block
    monkeypatch.setattr(fitreport, "block", lambda *a, **k: {**real(*a, **k), "verdict": "undecided", "needs": ["board: in: not read"]})
    rep = grade(tray())
    assert not rep["ok"] and rep["mustPass"]["ok"] and "fit not decided: board: in: not read" in rep["summary"]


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
    for by, state in ((None, "on-loose"), ("clamp", "held")):               # a stop is worth what holds it
        q["components"] = p["components"][:-1] + [dict(cell, kind="speaker", held=by)]
        assert row(grade(q), "holding", "board")["directions"]["+z"]["state"] == state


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
    low = _material(reading)["rows"][-1]
    assert low["verdict"] == "fail" and low["ratio"] is None
    high = _material(reading)["rows"][-1]
    assert high["verdict"] == "pass" and 0 < high["ratio"] < 1




def slot(grip, length=40.0, play=0.4):
    """A 40 x 20 x 2 board pushed `grip` mm into a slot in a block, `play` mm over it, its sides and end the same."""
    p = play / 2
    b = box((length, 20, 2), (0, 0, 0))
    block = box((grip + 6, 30, 12), (-6, -5, -5)) - box((grip + 1 + p, 20 + play, 2 + play), (-p, -p, -p))
    stop = box((2, 30, 12), (length + p, -5, -5)) + box((length + 8, 30, 2), (-6, -5, -7))
    return {"name": "slot", "parts": [{"id": "block", "shape": tm(block + stop), "process": "sls", "material": "pa12"}],
            "components": [{"id": "board", "shape": tm(b)}]}


def test_a_short_grip_stops_every_slide_and_still_lets_the_far_end_swing():
    # play p in a grip s lets the far end, R from the grip's middle, move about p R / s
    r = row(grade(slot(6.0)), "holding", "board")
    assert r["verdict"] == "warn" and r["turns"]["+y"] > 1.0 and r["turns"]["-y"] > 1.0, r
    r = row(grade(slot(38.0)), "holding", "board")
    assert r["verdict"] == "pass", r["why"]
    assert all(t < 2 * FLOOR for t in r["turns"].values()), r["turns"]


def test_a_round_part_may_spin_about_its_own_axis():
    p = tray(lid=False)
    coin = m3d.Manifold.cylinder(3, 5, circular_segments=48).translate((50, 20, 2))
    p["components"].append({"id": "coin", "shape": tm(coin)})
    turns = row(grade(p), "holding", "coin")["turns"]
    assert turns["+z"] == "round" and turns["+x"] != "round"


def test_a_part_that_stands_out_of_its_opening_is_read_where_the_wall_closes_round_it():
    """A watch's buttons, its display and a pendant's charging contact had nothing ahead of them, so their openings were left
    unmeasured and the fit undecided."""
    from loadpath.interior import _openings, _Reading
    p = tray()
    read = lambda: {"measures": [_openings(_Reading(p, None, 0.2))]}
    cap = lambda y: box((4, 10.2, 4.2), (-2, 14.9 + y, 7.0))
    p["components"][1]["shape"] = tm(cap(0.0))
    onboard = read()                                # on its board: the board's play moves it
    assert row(onboard, "openings", "centring")["verdict"] == "pass"
    assert row(onboard, "openings", "room round the port")["margins"]["-y"] == pytest.approx(0.4, abs=1e-3)
    p["components"][1] = {"id": "button", "shape": tm(cap(0.0)), "mass": 0.0002, "alignTo": {"opening": "usb"}}
    alone = row(read(), "openings", "stands out of it")          # by itself: the hole is its seat
    assert alone["verdict"] == "pass" and alone["value"] == pytest.approx(2.0, abs=0.01)
    from loadpath.fitreport import block
    told = lambda *v: block([{"rows": [{**alone, "part": "button"}, *({"subject": f"button along {a}", "part": "button", "fit": "seats", "case": "worst",
                                                                      "verdict": q, "why": ""} for a, q in zip("yz", v))]}],
                            [], {"button": ["button"]}, {"button": p["components"][1]})["parts"]["button"]["linesUp"]
    assert [told(*v) for v in (("pass", "pass"), ("pass", "warn"), ("fail", "pass"), ("pass",))] == ["pass", "marginal", "fail", "undecided"]
    p["components"][1]["shape"] = tm(cap(1.5))                       # 1.1 mm into the wall
    assert any(q["verdict"] == "fail" for q in m(read(), "openings")["rows"])


def test_a_port_too_deep_for_a_small_opening_stops_the_plug_at_the_wall():
    p = tray()
    p["components"][1]["connector"] = "usb-c"            # its face 2 mm inside, an 11 x 5 mm opening
    r = row(grade(p), "openings", "plug reach")
    assert r["verdict"] == "fail" and r["value"] == pytest.approx(2.0, abs=0.01)


@pytest.mark.parametrize("more, verdict", [(0.8, "pass"), (0.2, "warn"), (-0.3, "fail")])
def test_a_deep_port_takes_its_plug_where_the_overmould_has_room(more, verdict):
    """`more` mm a side round the largest overmould, in a hole in front of a port 2 mm inside."""
    p = tray()
    p["components"][1]["connector"] = "usb-c"
    wall = p["parts"][0]["shape"]
    hole = box((3.0, 12.35 + 2 * more, 6.5 + 2 * more), (-1, 20 - 6.175 - more, 9.1 - 3.25 - more))
    p["parts"][0]["shape"] = tm(m3d.Manifold(m3d.Mesh(np.asarray(wall.vertices, np.float32), np.asarray(wall.faces, np.uint32))) - hole)
    assert row(grade(p), "openings", "plug reach")["verdict"] == verdict


def hooked(tongue=2.0, held="screw", thick=1.2):
    """A lid over a box, its tongue `tongue` mm under a ledge along one edge: it tips up at the other edge, slides back."""
    base = box((40, 30, 20), (0, 0, 0)) - box((36, 26, 19), (2, 2, 2)) + box((6, 30, 3), (0, 0, 22)) + \
        box((2, 30, 4), (0, 0, 20)) + (box((42, 34, 21), (0, -2, 0)) - box((40.4, 30.4, 30), (-0.2, -0.2, 1)))
    lid = box((34 + tongue, 30, thick), (6 - tongue, 0, 20.1))             # a 1 mm lip round the other three edges
    coin = m3d.Manifold.cylinder(3, 5, circular_segments=24).translate((20, 15, 2))
    return {"name": "hooked", "parts": [
        {"id": "base", "shape": tm(base), "process": "sls", "material": "pa12"},
        {"id": "lid", "shape": tm(lid), "process": "sls", "material": "pa12", "held": held}],
        "components": [{"id": "coin", "shape": tm(coin)}]}


def test_a_lid_hooked_under_a_ledge_comes_off():
    p = hooked()
    for q in p["parts"]:
        q["accuracy"] = 0.1
    r = row(grade(p), "assembly", "lid")
    assert r["verdict"] == "pass" and "turn about" in r["why"], r
    # 1.6 mm thick it has 0.4 mm under the ledge: it comes out as drawn, and not when both are at their worst
    r = row(grade(hooked(thick=1.6)), "assembly", "lid")
    assert r["verdict"] == "unmeasured" and "turn about" in r["why"], r


def ridged(by, depth):
    """A 12 mm deep cap round a plug, a bead `depth` mm deep all round behind a groove, held `by`."""
    plug = box((40, 30, 20), (0, 0, 0)) - box((30, 20, 24), (5, 5, 2)) - \
        (box((42, 32, 2), (-1, -1, 10)) - box((40 - 2 * depth, 30 - 2 * depth, 2), (depth, depth, 10)))
    cap = box((44, 34, 13), (-2, -2, 9)) - box((40.4, 30.4, 12), (-0.2, -0.2, 8.2)) + \
        (box((41, 31, 1.4), (-0.5, -0.5, 10.3)) - box((40.4 - 2 * depth, 30.4 - 2 * depth, 3), (depth - .2, depth - .2, 9)))
    coin = m3d.Manifold.cylinder(3, 5, circular_segments=24).translate((20, 15, 2))
    return {"name": "ridged", "parts": [
        {"id": "plug", "shape": tm(plug), "process": "fdm", "material": "petg"},
        {"id": "cap", "shape": tm(cap), "process": "fdm", "material": "petg", "held": by}],
        "components": [{"id": "coin", "shape": tm(coin)}]}


@pytest.fixture
def as_said(monkeypatch):
    """The way out past a snap that closing.py could not read: by the beam the part could be, or what `held` says."""
    from loadpath import closing

    def unread(r):
        """No snap found; the solids are left on `r` as the real one leaves them, for madeclearance."""
        r._solids, r._catches = {b.id: closing._solid(b.mesh) for b in r.parts}, {}
        return []
    monkeypatch.setattr(closing, "closing_rows", unread)


def test_a_declared_snap_flexes_past_its_undercut_and_a_screwed_part_does_not(as_said):
    pytest.importorskip("igl")                            # what shows a part shut in (waysin._no_play); without it the row says so
    r = row(grade(ridged("snap", 1.0)), "assembly", "cap")
    assert r["verdict"] == "pass" and "past its snaps" in r["why"], r
    assert row(grade(ridged("screw", 1.0)), "assembly", "cap")["verdict"] == "fail"
    # 13 mm of PETG 1 mm thin bends 3.5 mm at 60% of its yield strain, never 4.4
    assert row(grade(ridged("snap", 4.4)), "assembly", "cap")["verdict"] == "fail"


def test_a_taped_cell_comes_away_with_the_lid_it_lies_on():
    p = tray()
    p["components"].append({"id": "cell", "kind": "pouch-cell", "held": "tape", "installedOn": "lid",
                            "shape": tm(box((20, 14, 3), (20, 13, 12)))})
    r = grade(p)
    assert row(r, "assembly", "lid with cell")["verdict"] == "pass"
    assert row(r, "assembly", "cell off lid")["verdict"] == "pass"


def test_a_board_drawn_a_hair_into_its_pad_is_not_pinched_sideways():
    p = tray()
    p["components"][0] = dict(p["components"][0], shape=tm(box((30, 20, 1.61), (4, 10, 5.99)) +
                                                           box((4, 4, 2.5), (20, 18, 3.49))))
    p["parts"][0] = dict(p["parts"][0], shape=tm(box((60, 40, 20), (0, 0, 0)) - box((56, 36, 20), (2, 2, 2)) +
                                                 (box((34, 24, 4), (2, 8, 2)) - box((8, 8, 5), (18, 16, 2)))))
    from loadpath.interior import _Reading
    t = _Reading(p, None).travel("board")
    assert t["-z"]["gap"] == 0.0 and t["+y"]["gap"] > 1.0 and t["-y"]["gap"] > 1.0, t


@pytest.mark.parametrize("bar, verdict", [(1.0, "pass"), (0.9, "fail")])
def test_bars_drawn_at_the_minimum_wall_form_and_thinner_ones_do_not(bar, verdict):
    from loadpath.interior import _Reading, _walls
    p = tray(lid=False)
    grille = box((40, 1.0, 20), (0, 0, 0))
    for i in range(8):
        grille -= box((3, 3, 14), (3.13 + i * (3 + bar), -1, 3))
    p["parts"] = [{"id": "case", "shape": tm(grille), "process": "fdm", "material": "petg"}]
    r = next(x for x in _walls(_Reading(p, None))["rows"] if x["subject"].endswith("thinnest wall"))
    assert r["verdict"] == verdict, r


def test_a_frame_behind_a_lid_is_shut_in_by_it():
    p = tray()
    ring = box((56, 36, 2), (2, 2, 16)) - box((50, 30, 4), (5, 5, 15))             # under the lid's lip
    p["parts"].append({"id": "frame", "shape": tm(ring - box((32, 22, 4), (3, 9, 15))), "process": "sls",
                       "material": "pa12"})
    got = grade(p)
    subjects = [x["subject"] for x in m(got, "assembly")["rows"]]
    assert "frame" in subjects and "frame: stays shut" not in subjects
    assert row(got, "seams", "lid: catch")["verdict"] != "fail"               # what keeps the lid shut is found, not taken as said


def test_either_side_of_a_snap_may_be_the_one_that_flexes(as_said):
    p = ridged("snap", 1.0)
    p["parts"][1].update(process="milling", material="6061-t6", accuracy=0.05)
    r = row(grade(p), "assembly", "cap")
    assert r["verdict"] == "pass" and "past its snaps" in r["why"], r


@pytest.mark.parametrize("what, mass, state", [("cell", 0.002, "on-part"), ("cap", 0.030, "on-part"), ("cap", 0.002, "held")])
def test_only_a_light_part_may_lean_on_a_board_and_a_cell_never(what, mass, state):
    # it stands 0.1 mm over the board, a post of the lid 0.1 mm over it: the board alone stops it falling
    p = tray(lid=False)
    z = 7.6 + 0.1
    p["components"] = [dict(p["components"][0], held="screw"),
                       {"id": what, "kind": "coin-cell" if what == "cell" else None, "mass": mass, "shape": tm(box((20, 14, 4), (8, 13, z)))}]
    d = row(grade(p), "holding", what)["directions"]["-z"]
    assert d["state"] == state and ("may not stand on" in d.get("lean", "")) == (what == "cell")


@pytest.mark.parametrize("room, verdict", [(0.0, "fail"), (0.4, "fail"), (0.95, "warn"), (1.1, "warn"), (1.2, "pass")])
def test_a_cell_needs_room_to_swell_even_when_it_is_taped(room, verdict, tmp_path):
    # 5 mm thick, `growth` not said: 10% (0.5 mm) over its life, and the seat's own 0.36; 1.1 drawn is under
    # that at the worst of two printed halves and the cell (0.52 by root sum square), less what printing closes (0.15)
    p = tray(lid=False)
    lid = box((60, 40, 1.5), (0, 0, 20)) + box((20, 14, 20 - 11 - room), (8, 13, 11 + room))
    p["parts"].append({"id": "lid", "shape": tm(lid), "process": "sls", "material": "pa12", "held": "screw"})
    p["components"] = [{"id": "cell", "kind": "pouch-cell", "held": "tape", "mass": 0.01, "shape": tm(box((30, 20, 5), (4, 10, 6)))}]
    r = grade(p, pictures=str(tmp_path))
    q = row(r, "clearance", "cell along z")
    assert q["value"] == pytest.approx(room, abs=0.01) and q["verdict"] == verdict
    from loadpath.interiorsections import _state
    good, word = _state("cell", "z", "+", m(r, "holding"), m(r, "clearance"))         # what the picture draws
    assert good == (verdict != "fail") and (word == " no room") == (verdict == "fail")


def test_a_split_enclosures_own_hooks_are_known_and_read_as_drawn(tmp_path, as_said):
    pytest.importorskip("igl")
    # the sensor puck's lid, six 6.82 x 1.2 mm hooks: it was failed for "no way out with nothing bent"
    from loadpath.interior import _joint
    said = lambda split: (tmp_path / "enclosure.json").write_text(json.dumps({"split": split})) and _joint(str(tmp_path))  # noqa: E731
    assert said({"snaps": {"count": 6, "length": 6.82, "thickness": 1.2}}) == {"by": "snap", "length": 6.82, "thickness": 1.2}
    # square backs, or ones that friction may lock, are no way out again; the older reports above say neither
    hook = {"count": 4, "length": 6.9, "thickness": 1.2}
    assert said({"snaps": {**hook, "returnAngle": 90.0}})["stuck"] and said({"snaps": {**hook, "returnAngle": 60.0, "opening": {"ok": False}}})["stuck"]
    assert "stuck" not in said({"snaps": {**hook, "returnAngle": 45.0, "opening": {"ok": True}}})
    assert said({"screws": [{"id": "screw-1"}], "snaps": None}) == {"by": "screw"}
    # a snap in the lip has no cantilever: what was solved, at the strain allowed (a board box: 0.93% of 1.84% across layers)
    lip = {"count": 2, "form": "lip", "length": 0.3, "thickness": 0.8, "deflection": 0.75, "strain": 0.0123, "allowable": 0.0306}
    assert said({"snaps": lip}) == {"by": "snap", "gives": 1.87}
    assert said({"snaps": {**lip, "gives": {"strainAcross": 0.0093, "allowableAcross": 0.0184}}}) == {"by": "snap", "gives": 1.48}
    # the same ridge at the worst sizes is 0.5 mm deeper
    for far, verdict in ((1.7, "pass"), (1.48, "warn"), (0.4, "fail")):
        assert row(grade(ridged({"by": "snap", "gives": far}, 1.0)), "assembly", "cap")["verdict"] == verdict
    assert said({"snaps": None, "screws": []}) is None and said(None) is None
    # 1 mm past the ridge: 0.67 e L^2 / t is 3.3 mm for a hook 11 mm long, 0.4 mm for one of 4 mm
    for long, verdict in ((11.0, "pass"), (4.0, "fail")):
        p = ridged({"by": "snap", "length": long, "thickness": 1.2}, 1.0)
        assert row(grade(p), "assembly", "cap")["verdict"] == verdict


def test_what_printing_closes_in_a_seat_warns_and_never_fails(good):
    r = row(good, "clearance", "board along x")              # 0.5 mm drawn, 0.36 needed, SLS walls grow into it
    assert r["closes"] > 0 and r["verdict"] == ("warn" if 0.5 - r["closes"] < FLOOR - 0.005 else "pass") and "printed" in r["why"]
    assert good["ok"]


@pytest.mark.parametrize("turn, clear", [(15.0, True), (3.0, False)])
def test_the_way_in_a_design_gives_is_walked_with_its_turns(turn, clear):
    # a 30 x 20 x 2 board under a lip at one end, a 2 mm wall 1 mm off the other: 15 degrees lifts it over, 3 does not
    from loadpath.interior import _Reading
    from loadpath.waysin import _written_way
    tray = box((37.5, 24, 2), (-5, -12, -2.1)) + box((3, 24, 8.1), (-5, -12, -2.1)) + box((7, 24, 2), (-5, -12, 4)) \
        + box((1.5, 24, 4.1), (31, -12, -2.1))
    a = np.radians(turn)
    p = {"parts": [{"id": "tray", "shape": tm(tray), "process": "sls", "material": "pa12"}],
         "components": [{"id": "board", "mass": 0.003, "shape": tm(box((30, 20, 2), (0, -10, 0))),
                         "insertFrom": [{"turn": turn, "about": "-y", "at": [0, 0, 0]}, {"toward": [np.cos(a), 0, np.sin(a)]}]}]}
    way = _written_way(_Reading(p, None), "board", ["tray"])
    assert (way is not None) == clear and (not clear or way[0]["turn"] == 15.0)


@pytest.mark.parametrize("gives, ledge, past", [(1.5, False, True), (0.3, False, False), (1.5, True, False)])
def test_a_component_comes_out_past_the_clips_planned_for_it(gives, ledge, past):
    # a 30 x 20 x 2 board in a tray, a 5 mm wide barb 0.8 mm over its edge: out when the clip gives that and nothing else is over it
    from loadpath.interior import _Reading
    from loadpath.waysin import _snap_way
    solid = box((34, 24, 2), (-2, -12, -2.1)) + box((1.6, 5, 5), (-2, -2.5, -2)) + box((2.4, 5, 1), (-1.6, -2.5, 2.3))
    if ledge:
        solid += box((1.6, 5, 5), (30.4, -2.5, -2)) + box((2.4, 5, 1), (29.2, -2.5, 2.3))
    p = {"parts": [{"id": "tray", "shape": tm(solid), "process": "sls", "material": "pa12"}],
         "components": [{"id": "board", "mass": 0.003, "shape": tm(box((30, 20, 2), (0, -10, 0))),
                         "clips": [{"in": "base", "at": [0.0, 0.0, 2.3], "faces": [-1.0, 0.0, 0.0], "width": 5.0, "gives": gives}]}]}
    way = _snap_way(_Reading(p, None), "board", ["tray"])
    assert (way is not None) == past and (not past or (way[0]["toward"] == "+z" and 0.5 < way[0]["past"] < 1.3))


@pytest.mark.parametrize("kind, free, verdict", [("coin-cell", 0.7, "warn"), ("coin-cell", 0.4, "fail"), ("coin-cell", 2.0, "fail"),
                                                 ("pouch-cell", 0.7, "fail"), ("coin-cell", None, "fail")])
def test_a_planned_foam_pad_stops_a_hard_cell_and_is_a_warning(kind, free, verdict):
    # a cell 0.5 mm over the board, held every other way: 0.7 mm foam is squeezed there, 0.4 never touches, 2.0 is crushed
    p = tray(lid=False)
    z = 7.6 + 0.5
    seat = box((23, 17, 8), (6.5, 11.5, z + 0.5)) - box((20.3, 14.3, 4), (7.85, 12.85, z - 0.1))
    p["parts"].append({"id": "lid", "shape": tm(seat + box((60, 40, 1.5), (0, 0, 20)) + box((8, 8, 5), (14, 16, 15.5))),
                       "process": "sls", "material": "pa12", "held": "screw"})
    cell = {"id": "cell", "kind": kind, "growth": 0.0, "mass": 0.003, "shape": tm(box((20, 14, 3.8), (8, 13, z)))}
    if free:
        cell["pads"] = {"-z": {"on": "board", "free": free, "area": 256, "kPa": 40.0}}
    p["components"] = [dict(p["components"][0], held="screw"), cell]
    r = row(grade(p), "holding", "cell")
    assert r["verdict"] == verdict, r["why"]
    assert ("part to buy" in r["why"] and "40 kPa" in r["why"]) == (verdict == "warn")


@pytest.mark.parametrize("t, verdict", [(0.8, "pass"), (0.7, "fail")])
def test_a_flat_wall_is_held_to_the_minimum_as_drawn(t, verdict):
    # the ball on the grid gives a wall the benefit of a cell, so at this y 0.7 mm passed a 0.8 mm minimum
    from loadpath.interior import _Reading, _walls
    part = box((30, 30, 2), (0, 0, 0)) + box((30, t, 10), (0, 14.8, 2))
    p = {"parts": [{"id": "part", "shape": tm(part), "process": "sls", "material": "pa12"}],
         "components": [{"id": "block", "shape": tm(box((5, 5, 5), (2, 2, 2.5)))}]}
    r = next(q for q in _walls(_Reading(p, None))["rows"] if q["subject"].endswith("thinnest wall"))
    assert r["verdict"] == verdict and (verdict == "pass" or r["value"] == pytest.approx(0.7, abs=0.01))


@pytest.mark.parametrize("mass, said", [(0.012, True), (0.001, False)])
def test_a_part_heavier_than_the_board_it_is_joined_to_hangs_on_the_joint(mass, said):
    p = tray()
    p["components"].append({"id": "cell", "shape": tm(box((6, 6, 1.5), (20, 12, 7.6 - 0.05))), "installedOn": "board", "mass": mass})
    from loadpath.interior import _hung, _Reading
    rows = _hung(_Reading(p, None))
    assert [q["subject"] for q in rows] == (["cell"] if said else [])
    assert not said or rows[0]["verdict"] == "warn" and "only the joint" in rows[0]["why"]


@pytest.mark.parametrize("from_z, proud, verdict", [(12.1, 1.0, "fail"), (12.1, 0.2, "warn"), (12.6, 3.0, "pass"), (30.0, 0.0, "pass")])
def test_what_stands_proud_beside_a_port_stops_the_overmould(from_z, proud, verdict):
    """A ledge `proud` mm out from the wall, over a port 0.15 mm inside it: the largest overmould reaches up to z = 9.1 + 3.25, past the hole's
    edge at 11.6, and was read against that edge alone."""
    from loadpath.interior import _openings, _Reading
    p = tray()
    port, wall = p["components"][1], p["parts"][0]["shape"]
    port |= {"connector": "usb-c", "shape": tm(box((2, 9, 3), (0.15, 15.5, 7.6)))}
    if proud:
        wall = m3d.Manifold(m3d.Mesh(np.asarray(wall.vertices, np.float32), np.asarray(wall.faces, np.uint32)))
        p["parts"][0]["shape"] = tm(wall + box((proud + 0.01, 40, 4), (-proud, 0, from_z)))
    r = row({"measures": [_openings(_Reading(p, None, 0.2))]}, "openings", "plug reach")
    assert r["verdict"] == verdict and r["value"] == pytest.approx(0.15 + (proud if from_z < 12.35 else 0), abs=0.01)
    assert ("under the overmould" in r["why"]) is (verdict in ("fail", "warn"))


def test_a_boards_second_port_is_read_at_the_opening_it_stands_behind():
    """A parts list lines a board up by one port; the others come as parts on it with the load of their plug and no `alignTo`."""
    from loadpath.interior import _stand_in
    at = lambda x, y: {"type": "box", "min": [x, y, 0], "max": [x + 9, y + 7, 3]}
    hole = lambda y: {"type": "box", "min": [-6, y, -1.5], "max": [6, y + 4, 4.5]}
    comps = [{"id": "board", "shape": at(0, 0)}, {"id": "board-usb", "shape": at(-4.5, -18)}, {"id": "inside", "shape": at(-4.5, -18)}]
    ops = [{"id": "front", "shape": hole(-21), "inward": "+y"}, {"id": "back", "shape": hole(17), "inward": "-y"}, {"id": "bead", "shape": hole(-21)}]
    _stand_in(comps, ops, {"board-usb": "usb-c"}, None)
    assert [c.get("alignTo") for c in comps] == [None, {"opening": "front"}, None]
    far = [{"id": "board-usb", "shape": at(20, -18)}]
    _stand_in(far, ops, {"board-usb": "usb-c"}, None)
    assert "alignTo" not in far[0]


def test_a_product_whose_parts_all_ride_on_its_back_is_still_read():
    """A button's core: everything inside comes with the back, and what fills the inside is that, without the back itself."""
    from loadpath import interior as I
    cap = box((40, 40, 20), (0, 0, 0)) - box((37, 37, 18.5), (1.5, 1.5, 0))
    back = {"id": "back", "shape": tm(box((37, 37, 1.5), (1.5, 1.5, 0))), "external": True}
    board = {"id": "board", "shape": tm(box((20, 20, 2), (10, 10, 1.5))), "installedOn": "back", "mass": 0.003}
    p = {"name": "button", "exterior": tm(box((40, 40, 20), (0, 0, 0))), "parts": [{"id": "shell", "shape": tm(cap)}], "components": [back, board]}
    row, = [r for r in I._space(I._Reading(p, None))["rows"] if r["subject"] == "cavity filled by components"]
    assert row["value"] == pytest.approx(0.8 / (32.0 - I._Reading(p, None).cols("shell", 2).volume() / 1000), rel=0.05)
    assert "nothing is drawn" in I._space(I._Reading({**p, "components": [back]}, None))["rows"][0]["why"]
