"""
A product from its outside in (loadpath/enclosure.py, loadpath/placement.py):
the components placed inside a fixed exterior by their rules, each with a
checked way in, mounts clear of every path, and a study that keeps the
exterior as its skin. A small synthetic box; a minute or two.

Run: `python3 tests/test_enclosure.py`
"""
import json
import os
import sys
import tempfile
import types
import traceback
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadpath.enclosure import _localize, enclosure, exterior_check, paths_into_skin  # noqa: E402
from loadpath.placement import insertion_path, place, rotations  # noqa: E402
from loadpath.schema import lint  # noqa: E402

_DIR = tempfile.mkdtemp()


def _stl(name, man):
    import trimesh
    m = man.to_mesh()
    tm = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts))
    path = os.path.join(_DIR, name)
    tm.export(path)
    return path


def product(mount="cradle"):
    """A 50 x 34 x 20 mm box, a port slot through its -y end and a door
    through its floor (each just through the 1 mm skin), a board with a
    connector, a battery and a door that closes the floor. On cradles; what
    holds a part by default is mounts.py's (tests/test_mounts.py)."""
    import manifold3d as m3d
    box = m3d.Manifold.cube((50, 34, 20)).translate((-25, -17, -10))
    port = m3d.Manifold.cube((10, 3.0, 4)).translate((-5, -19, -1))
    door = m3d.Manifold.cube((40, 26, 2.0)).translate((-20, -13, -11))
    board = m3d.Manifold.cube((30, 20, 1.6)).translate((-15, -10, -0.8))
    conn = m3d.Manifold.cube((8, 6, 3)).translate((-4, -10 - 2.0, 0.8))
    return {
        "name": "box-product",
        "exterior": _stl("exterior.stl", box - port - door), "skin": 1.0,
        "openings": [{"id": "port", "shape": _stl("port.stl", port), "inward": "+y"},
                     {"id": "door", "shape": _stl("door.stl", door), "inward": "+z"}],
        "components": [
            {"id": "board", "shape": _stl("board.stl", board), "mass": 0.006, "rotate": "z", "watts": 0.2,
             "mount": mount},
            {"id": "conn", "shape": _stl("conn.stl", conn), "installedOn": "board",
             "alignTo": {"opening": "port", "face": "-y", "recess": 0.3}},
            {"id": "battery", "size": [30, 18, 5], "mass": 0.02, "against": "-z", "rotate": "z", "mount": mount},
            {"id": "lid", "shape": _stl("lid.stl", m3d.Manifold.cube((39.6, 25.6, 1.0)).translate(
                (-19.8, -12.8, -10))), "place": "given", "external": True, "mount": False}],
        "assembly": ["board", "battery", "lid"],
        "rest": "+z",
        "loads": {"drop": {"g": 100, "faces": ["-z", "+y"]}, "squeeze": {"axis": "x", "force": 50}},
        "material": "pa12", "minMember": 1.0, "thermal": {"convection": 8},
    }


def test_rotations():
    assert len(rotations("any")) == 24 and len(rotations("z")) == 4 and len(rotations("none")) == 1
    for R in rotations("any"):
        assert abs(np.linalg.det(R) - 1) < 1e-9 and np.allclose(R @ R.T, np.eye(3))


def test_insertion_path_through_an_opening():
    """A block under a slot in a lid comes out straight up through it; with
    the slot shut it has no way out."""
    from loadpath.shapes import Box, Union
    part = Box([-2, -2, 0], [2, 2, 3])
    lid = Union([Box([-10, -10, 5], [-2.6, 10, 6]), Box([2.6, -10, 5], [10, 10, 6])])
    r = insertion_path(part.sdf, part.bounds(), lid.sdf, ([-10, -10, -1], [10, 10, 6]))
    assert r is not None and len(r["legs"]) <= 2, r
    shut = Box([-10, -10, 4.5], [10, 10, 6])
    walls = Union([shut, Box([-10, -10, -2], [10, 10, -0.5]), Box([-10, -10, -2], [-8.5, 10, 6]),
                   Box([8.5, -10, -2], [10, 10, 6]), Box([-10, -10, -2], [10, -8.5, 6]),
                   Box([-10, 8.5, -2], [10, 10, 6])])
    assert insertion_path(part.sdf, part.bounds(), walls.sdf, ([-10, -10, -2], [10, 10, 6])) is None


def test_turn_legs():
    """A path's legs are slides and turns: the pose after them, the one
    move between two poses (a turn about the line that stays put), their
    JSON, and the points walked along them against a wall."""
    from loadpath.motion import Turn, _between, end_pose, legs_from_spec, legs_to_spec, path_check, rotation
    legs = [Turn(np.array([0.0, 1.0, 0.0]), np.array([10.0, 0.0, 2.0]), 20.0), (np.array([1.0, 0.0, 0.0]), 5.0)]
    R, t = end_pose(legs)
    assert np.allclose(R, rotation([0, 1, 0], 20.0))
    # the pivot stays where it is through the turn, then slides with the part
    assert np.allclose(R @ np.array([10.0, 0.0, 2.0]) + t, [15.0, 0.0, 2.0])
    back = _between((np.eye(3), np.zeros(3)), end_pose(legs[:1]))
    assert isinstance(back, Turn) and abs(back.angle - 20.0) < 1e-9 and abs(back.along) < 1e-9
    assert np.allclose(back.at[[0, 2]], [10.0, 2.0]) and np.allclose(back.axis, [0, 1, 0])
    spec = legs_to_spec(legs + [(np.array([0.0, 0.0, -1.0]), None)])
    assert spec == [{"turn": 20.0, "about": "+y", "at": [10.0, 0.0, 2.0]}, {"toward": "+x", "length": 5.0}, "-z"]
    again = legs_from_spec(spec)
    assert isinstance(again[0], Turn) and again[1][1] == 5.0 and again[2][1] is None
    assert legs_to_spec([(np.array([0.0, 0.0, -1.0]), None)]) == "-z"
    # a bar's end swings up into a ceiling 3 mm over it: 20 degrees about its other end lifts it 6.8 mm
    pts = np.array([[x, 0.0, 0.0] for x in np.linspace(0, 20, 41)])

    def ceiling(q):
        return q[:, 2] - 3.0, np.zeros(len(q), int)
    up = [Turn(np.array([0.0, 1.0, 0.0]), np.zeros(3), -20.0)]
    ok, worst, _, where, _ = path_check(pts, ceiling, up, [-1, -1, -1], [21, 1, 4], 0.1)
    assert not ok and where[2] > 3.0, (ok, worst, where)
    ok, worst, *_ = path_check(pts, ceiling, [Turn(np.array([0.0, 1.0, 0.0]), np.zeros(3), -8.0)],
                               [-1, -1, -1], [21, 1, 4], 0.1)
    assert ok and worst == 0.0, (ok, worst)
    # a cable followed out along the same legs (wires.py) ends in the same pose
    from loadpath.wires import _path_leg, rigid
    Rw, tw = rigid({"type": "path", "legs": [_path_leg(leg) for leg in legs]}, 1.0)
    assert np.allclose(Rw, R) and np.allclose(tw, t)


def _tray():
    """A board 40 mm long on the floor of a tray whose top is roofed over
    its +x end: the opening is 30 mm long."""
    from loadpath.shapes import Box, Union
    part = Box([-20, -10, 0], [20, 10, 2])
    walls = Union([Box([-24, -13, -3], [24, 13, -1.0]), Box([-24, -13, -3], [-22, 13, 14]),
                   Box([22, -13, -3], [24, 13, 14]), Box([-24, -13, -3], [24, -11.5, 14]),
                   Box([-24, 11.5, -3], [24, 13, 14]), Box([8, -13, 6], [24, 13, 14])])
    return part, walls, ([-24, -13, -3], [24, 13, 14])


def test_a_board_longer_than_its_opening_tilts_in():
    """No straight slides take the board out from under the roof; turned,
    it comes out, and the legs found are walked exactly. With tilting off
    it has no way in."""
    from loadpath.enclosure import _legs_of, _way_in
    from loadpath.motion import Turn
    from loadpath.placement import insertion_motion
    part, walls, box = _tray()
    assert insertion_path(part.sdf, part.bounds(), walls.sdf, box) is None
    r = insertion_motion(part.sdf, part.bounds(), walls.sdf, box)
    assert r is not None and 5.0 < r["tilt"] <= 45.0 and np.allclose(np.abs(r["axis"]), [0, 1, 0]), r and r["tilt"]
    assert insertion_motion(part.sdf, part.bounds(), walls.sdf, box, max_tilt=4.0) is None
    rec = _way_in(part.sdf, part.bounds(), None, walls.sdf, box, 0.25, None, {"max": 45.0})
    assert rec["insertFrom"] is not None and rec["how"] == "tilt" and rec["tilt"] > 5.0, rec
    legs = _legs_of(rec["insertFrom"])
    assert any(isinstance(leg, Turn) for leg in legs) and len(legs) <= 6, rec
    assert rec["worstPenetration"] <= 0.25
    assert _way_in(part.sdf, part.bounds(), None, walls.sdf, box, 0.25, None, None)["insertFrom"] is None
    # sealed, it has no way in however it turns
    from loadpath.shapes import Box, Union
    shut = Union([walls, Box([-24, -13, 12], [24, 13, 14])])
    assert insertion_motion(part.sdf, part.bounds(), shut.sdf, box) is None


def test_a_turn_sweeps_the_keep_out():
    """A keep-out whose way in turns keeps clear the space it turns
    through: the study lints, and the keep-out reaches where the part's
    far end swings and no further."""
    from loadpath.spec import study_from_dict
    study = {
        "designSpace": {"type": "box", "min": [-5, -6, -2], "max": [45, 6, 30]},
        "supports": [{"shape": {"type": "box", "min": [-6, -7, -3], "max": [46, 7, -1.99]}}],
        "loadCases": [{"name": "press", "loads": [
            {"shape": {"type": "box", "min": [-6, -7, 29.99], "max": [46, 7, 31]}, "force": [0, 0, -1]}]}],
        "material": {"E": 2000, "nu": 0.3, "strength": 50, "density": 1.2},
        "goal": {"volumeFraction": 0.3},
        "keepOut": [{"id": "board", "bore": False, "shape": {"type": "box", "min": [0, -4, 0], "max": [40, 4, 2]},
                     "insertFrom": [{"turn": -30, "about": "y", "at": [0, 0, 1]},
                                    {"toward": [0.866025, 0, 0.5], "length": 6.0}, "+z"]}],
    }
    assert not [x for x in lint(study, "study") if x["level"] == "error"], lint(study, "study")
    ko = study_from_dict(study).keep_out[0].shape
    # the far end at 15 degrees: (38.6, 0, 11.4); at 30, slid 3 mm: (37.2, 0, 22.5); then on up
    inside = np.array([[20.0, 0, 1.0], [38.6, 0, 11.4], [37.2, 0, 22.5], [36.0, 0, 28.0]])
    outside = np.array([[38.0, 0, -1.0], [44.0, 0, 8.0], [20.0, 0, -1.5], [10.0, 5.5, 3.0]])
    assert (ko.sdf(inside) < 0).all(), ko.sdf(inside)
    assert (ko.sdf(outside) > 0).all(), ko.sdf(outside)
    man = ko.to_manifold()
    assert man.volume() > 40 * 8 * 2 * 3, man.volume()
    bad = dict(study, keepOut=[dict(study["keepOut"][0], insertFrom=[{"turn": 30, "about": "y"}, "+z"])])
    assert [x for x in lint(bad, "study") if x["level"] == "error"]


def test_assembly_steps_read_in_order():
    """The steps a person follows are the legs the part leaves by, turned
    round: held tilted outside, brought in, slid, laid flat."""
    from loadpath.motion import legs_from_spec, steps
    ins = [{"turn": 10.0, "about": "+y", "at": [-30.0, 0.0, 0.0]}, {"toward": "+x", "length": 8.0}, "-z"]
    out = steps(["board", "lid"], {"board": {"insertFrom": ins, "travelsWith": ["conn"]}},
                {"board": ([-27.0, -11.0, 0.0], [27.0, 11.0, 1.6])}, external=["lid"])
    assert [s["n"] for s in out] == [1, 2, 3, 4, 5] and [s["component"] for s in out] == ["board"] * 4 + ["lid"]
    text = [s["text"] for s in out]
    assert text[0].startswith("Hold board (with conn on it) tilted 10° about +y") and "-z side" in text[0], text
    assert text[1] == "Bring it in toward +z.", text
    assert text[2] == "Slide it 8 mm toward -x.", text
    assert text[3].startswith("Turn it 10° about a line along y through x = -30, z = 0") \
        and text[3].endswith("until it sits square: it is home."), text
    assert text[4] == "Fit lid from outside."
    assert len(legs_from_spec(ins)) == 3
    one = steps(["cell"], {"cell": {"insertFrom": "-z"}}, {"cell": ([0, 0, 0], [1, 1, 1])})
    assert [s["text"] for s in one] == ["Hold cell as it will sit, outside the -z side.",
                                        "Bring it in toward +z: it is home."], one


def test_a_product_that_only_goes_together_with_a_tilt():
    """The hub with a door drawn by hand (evals/products.py): its board is longer than the door
    under it and its connector reaches out through a port, so no straight
    slides put it in. It is placed with a tilted way in that cuts nothing
    from the skin, and enclosure.json says how in numbered steps; with
    tilting off the board cannot be placed."""
    from loadpath.evals.products import write
    from loadpath.motion import Turn, legs_from_spec
    d = tempfile.mkdtemp()
    brief = json.load(open(write("hub-door", d)))
    out = tempfile.mkdtemp()
    r = enclosure(brief, d, out)
    st, rep = r["study"], r["report"]
    assert not rep["lint"] and not rep["warnings"], (rep["lint"], rep["warnings"])
    way = rep["assembly"]["components"]["board"]
    assert way["how"] == "tilt" and 5.0 <= way["tilt"] <= 45.0, way
    legs = legs_from_spec(way["insertFrom"])
    assert any(isinstance(leg, Turn) for leg in legs) and len(legs) <= 6, way
    keep = {k["id"]: k for k in st["keepOut"]}
    assert keep["board"]["insertFrom"] == way["insertFrom"] == keep["connector"]["insertFrom"]
    steps = rep["assembly"]["steps"]
    assert [s["n"] for s in steps] == list(range(1, len(steps) + 1)) and steps[-1]["component"] == "foot", steps
    assert "tilted" in steps[0]["text"] and steps[len(legs)]["text"].endswith("it is home."), steps
    notch = paths_into_skin(st, out)
    assert notch and all(v <= 0.05 for v in notch.values()), notch
    # the study as written (paths relative to its folder) reads the same,
    # whatever the working directory
    from loadpath.enclosure import _localize
    st2 = json.loads(json.dumps(st))
    _localize(st2, out)
    assert paths_into_skin(st2, out) == notch
    json.dumps(rep, default=float)
    flat = enclosure(dict(brief, tilt=0), d, tempfile.mkdtemp())["report"]
    assert "board" not in flat["placement"]["components"] or \
        flat["assembly"]["components"]["board"]["insertFrom"] is None, flat["assembly"]
    assert any("board" in w for w in flat["warnings"]), flat["warnings"]


def test_placement_rules():
    """The connector ends up out through its port, short of the exterior by
    the recess, and the battery on the floor; every part keeps its margin."""
    from loadpath.handoff import _fine_mesh_shape
    from loadpath.shapes import shape_from_spec
    b = product()
    ext = _fine_mesh_shape({"type": "mesh", "path": b["exterior"]}, None)
    ops = [{"id": o["id"], "shape": shape_from_spec({"type": "mesh", "path": o["shape"]}), "inward": o["inward"],
            "depth": 1.2} for o in b["openings"]]
    comps = [dict(c, shape={"type": "mesh", "path": c["shape"]}) if isinstance(c.get("shape"), str) else c
             for c in b["components"]]
    r = place(ext, comps, skin=1.0, openings=ops)
    assert not r["blocked"], r["blocked"]
    c = r["best"]["components"]
    # the connector's face out in the port, past the inner wall (y = -16),
    # short of the exterior (y = -17) by at least the recess (the board's
    # edge stops it before the rim round the mouth)
    face = c["conn"]["bounds"][0][1]
    assert -17.0 + 0.3 - 1e-3 <= face <= -16.0, c["conn"]
    # the recess is the face's own (0.3 asked, not 0.3 plus the 0.5 margin);
    # here the skin lining the port's inner edge stops the board first
    assert 0.3 - 1e-3 <= c["conn"]["recess"] < 0.75, c["conn"]
    # the battery on the floor: the skin is 1 mm, the margin 0.5 mm
    assert c["battery"]["bounds"][0][2] < -10 + 1.0 + 0.5 + 0.6, c["battery"]
    for k in ("board", "battery"):
        assert c[k]["roomToSkin"] >= 0.5 - 0.02, (k, c[k])
        assert all(v >= 0.5 - 0.02 for v in c[k]["roomToParts"].values()), (k, c[k])


def test_loads_follow_from_where_a_product_is_used():
    """`loads.use`: on a table it stands and is lifted, against its plug where it has one, and never falls; carried, it
    falls the metre its place says. What the brief gives itself stays."""
    from loadpath.useloads import grip, loads_of_use

    out, why, pull = loads_of_use({"place": "table"}, {}, 0.1, (60, 40, 20), 2)
    assert "drop" not in out and out["squeeze"] == [{"name": "lift", "axis": "y", "force": round(grip(0.981), 2)}]
    assert pull == pytest.approx(0.981) and {w["case"] for w in why} == {"lift", "drop"}
    out, _, pull = loads_of_use({"place": "hand"}, {"connector": {"component": "usb"}}, 0.1, (60, 40, 20), 2)
    assert pull == 20.0 and out["drop"]["height"] == 1.0 and 100 < out["drop"]["g"] < 1000
    assert out["squeeze"] == [{"name": "hold", "axis": "y", "force": grip(20.0)}]
    # no finger over the port while its plug comes out: a watch was squeezed by 50 N across the thin strip beside its own
    out, _, _ = loads_of_use({"place": "hand"}, {"connector": {"component": "usb"}}, 0.1, (60, 40, 20), 2, ports=[1])
    assert [(q["name"], q["axis"]) for q in out["squeeze"]] == [("lift", "y"), ("hold", "x")]
    # on a wall its mount, not a grip, holds it while the plug comes out; a hand still takes it by its cover (#208)
    out, _, pull = loads_of_use({"place": "wall"}, {"connector": {"component": "usb"}}, 0.1, (60, 40, 20), 2)
    assert out["squeeze"][0]["force"] == round(grip(0.981), 2) and pull == 20.0
    given = {"g": 80}
    assert loads_of_use({"place": "worn"}, {"drop": given}, 0.1, (60, 40, 20), 2)[0]["drop"] is given

    b = product()
    b["loads"] = {"use": {"place": "table"}}
    assert not [x for x in lint(b, "enclosure") if x["level"] == "error"], lint(b, "enclosure")
    r = enclosure(b, _DIR, tempfile.mkdtemp())
    assert [c["name"] for c in r["study"]["loadCases"]] == ["rest", "lift"] and not r["report"]["lint"]
    assert all(c["falls"]["shell"] > 0 for c in r["study"]["loadCases"])          # both weigh the shell, so both go up with it
    assert [w["case"] for w in r["report"]["use"]] == ["lift", "drop"]
    floor = next(ld for ld in r["study"]["loadCases"][0]["loads"] if ld.get("distribution") == "flat")
    assert 9.81 * 0.026 < abs(floor["force"][2]) < 9.81 * 0.1               # the parts and the shell, at 1 g
    # all of it, wherever its middle stands: 0.98 of 1 g was refused by the schema, and with it the whole run
    assert {ld["dynamic"] for ld in r["study"]["loadCases"][0]["loads"] if "dynamic" in ld} == {1.0}
    assert not [x for x in r["report"]["lint"] if x["level"] == "error"]


def test_a_plan_with_a_part_left_out_is_not_designed(tmp_path):
    from loadpath.enclosure import design_and_check
    r = {"studyPath": "none.json", "split": {"base": "b.json", "cover": "c.json"},
         "report": {"placement": {"blocked": {"pi": {"reason": "0.69 mm short of its clearance"}}}}}
    out = design_and_check(r, str(tmp_path))                      # neither study is even there to read
    assert not out["ok"] and not out["finished"] and "pi: 0.69 mm short" in out["summary"]
    assert set(out["parts"]) == {"base", "cover"} and json.load(open(tmp_path / "checks.json"))["ok"] is False


def test_the_plans_grids_are_let_go_before_a_design_starts(monkeypatch, tmp_path):
    """Kept, a Raspberry Pi computer's plan held 3.5 GB beside the 9.4 GB check of its cover, which was killed."""
    from loadpath import enclosure as E
    (tmp_path / "s.json").write_text('{"name": "s", "feel": [{}]}')
    r = {"studyPath": str(tmp_path / "s.json"), "report": {}, "study": {}, "layout": [0], "mounting": {"items": [0]}}

    class Started(Exception):
        pass

    def fresh(*_a, **_k):
        raise Started
    monkeypatch.setattr(E, "_fresh", fresh)
    with pytest.raises(Started):
        E.design_and_check(r, str(tmp_path))
    assert set(r) == {"studyPath", "report", "study"}

def test_enclosure_study():
    """The study: the exterior as skin, every placed part a keep-out with a
    checked way in, a mount for each massed part clear of the other paths,
    one drop case per face asked and the squeeze, heat from the board."""
    b = product()
    assert not [x for x in lint(b, "enclosure") if x["level"] == "error"], lint(b, "enclosure")
    out = tempfile.mkdtemp()
    r = enclosure(b, _DIR, out)
    st, rep = r["study"], r["report"]
    assert not rep["lint"], rep["lint"]
    assert not rep["warnings"], rep["warnings"]
    keep = {k["id"]: k for k in st["keepOut"]}
    assert keep["board"]["insertFrom"] is not None and keep["battery"]["insertFrom"] is not None
    assert keep["conn"]["insertFrom"] == keep["board"]["insertFrom"]          # it travels with the board
    assert "insertFrom" not in keep["lid"]
    assert {"mount-board", "mount-battery"} <= {p["id"] for p in st["preserve"]}
    assert [c["name"] for c in st["loadCases"]] == ["drop-z", "drop+y", "squeeze-x"]
    drop = st["loadCases"][0]["loads"]
    # the floor holds back exactly what the parts and the shell's own
    # slices push on it
    parts = sum(9.81 * ld["dynamic"] * ld["mass"] for ld in drop if "mass" in ld)
    fi = max((i for i, ld in enumerate(drop) if "shape" in ld), key=lambda i: drop[i]["force"][2])
    shell = [ld for ld in drop[:fi] if "shape" in ld]       # the skin's slices, before the floor
    assert shell, drop
    # their mass is the skin's: each loads the skin inside its slice, not
    # every node of the slice's box (on the box the domain pinned the open
    # interior solid and the desk hub had nothing left to design)
    assert all(ld.get("region") == "skin" for ld in shell), shell
    from loadpath.domain import build_domain
    from loadpath.enclosure import _localize
    from loadpath.spec import study_from_dict

    loc = json.loads(json.dumps(st))
    _localize(loc, out)
    dom = build_domain(study_from_dict(loc, out))
    assert (~dom.preserve).sum() > 0.3 * dom.mesh.n_elem, ((~dom.preserve).sum(), dom.mesh.n_elem)
    total = parts - sum(ld["force"][2] for ld in shell)
    assert abs(drop[fi]["force"][2] - total) < 1e-3 * total, drop
    # and the landing's spin balances the moment: the support carries nothing
    from loadpath.shells import _load_force
    F = sum((_load_force(ld) for ld in drop), np.zeros(3))
    assert np.linalg.norm(F) < 1e-3 * total, F
    spin = [ld for ld in drop if "force" in ld and "region" in ld and "shape" not in ld]
    assert spin and all("at" in ld for ld in spin), drop
    assert st["thermal"]["heat"] == [{"region": "board", "watts": 0.2}]
    # the exterior's two openings, and what the board takes off the bead inside
    # the port so its connector gets as far out as asked: that much, no more
    ops = [os.path.basename(o["shape"]["path"]) for o in st["skin"]["openings"]]
    assert st["skin"]["thickness"] == 1.0 and ops[2:] == ["board-relief.stl"], ops
    where = rep["placement"]["components"]
    assert 0 < where["board"]["intoRim"]["mm"] < 0.5 and abs(where["conn"]["recess"] - 0.3) < 0.02, where
    assert os.path.exists(os.path.join(out, "cad", "battery.stl"))
    # no way in notches the skin: the keep-outs are cut from everything
    notch = paths_into_skin(st, out)
    assert notch and all(v <= 0.05 for v in notch.values()), notch
    json.dumps(rep, default=float)


def test_exterior_check():
    """The exterior read against itself is untouched; a part cut back from
    it is not."""
    import trimesh

    from loadpath.shapes import MeshShape
    b = product()
    m = trimesh.load(b["exterior"], force="mesh")
    ex = MeshShape(m)
    ok = exterior_check(m, ex, samples=8000)
    assert ok["untouched"] and ok["maxProud"] < 0.01, ok
    cut = m.copy()
    cut.apply_scale(0.97)
    bad = exterior_check(cut, ex, samples=8000)
    assert not bad["untouched"] and bad["coverage"] < 0.5, bad


def test_cooling_block_takes_the_parts_heat():
    """A cooling block in the brief gets each part's watts and maxTemp on
    its own keep-out, unless the block names that part already."""
    b = product()
    b["components"][2]["maxTemp"] = 45.0
    b["cooling"] = {"ambient": 30.0, "skin": {"contact": "held"},
                    "components": [{"region": "conn", "watts": 0.05}]}
    r = enclosure(b, _DIR, tempfile.mkdtemp())
    co = r["study"]["cooling"]
    by = {c["region"]: c for c in co["components"]}
    assert by["board"] == {"region": "board", "watts": 0.2}, by
    assert by["battery"] == {"region": "battery", "maxTemp": 45.0}, by
    assert by["conn"] == {"region": "conn", "watts": 0.05} and "lid" not in by, by
    assert co["ambient"] == 30.0


def test_rattle_holds_every_mounted_part_still():
    """loads.rattle: an isolate (upTo) feel target per massed, mounted
    part, from the hand on the skin to its mount; the study lints and the
    targets resolve on its grid."""
    from loadpath.domain import build_domain
    from loadpath.feel import feel_from_study
    from loadpath.spec import study_from_dict
    b = product()
    b["loads"]["rattle"] = {"band": 120, "g": 4}
    assert not [x for x in lint(b, "enclosure") if x["level"] == "error"], lint(b, "enclosure")
    out = tempfile.mkdtemp()
    r = enclosure(b, _DIR, out)
    st = r["study"]
    ts = {t["name"]: t for t in st["feel"]["targets"]}
    assert set(ts) == {"rattle-board", "rattle-battery"}, ts
    t = ts["rattle-battery"]
    assert t["kind"] == "isolate" and t["upTo"] == 120 and t["shockG"] == 4 and t["kg"] == 0.02, t
    assert t["mount"] == {"region": "mount-battery"} and t["hold"] == {"region": "skin"}
    assert not [x for x in lint(st, "study") if x["level"] == "error"], lint(st, "study")
    from loadpath.enclosure import _localize
    st = json.loads(json.dumps(st))
    _localize(st, out)
    s = study_from_dict(st, base_dir=out)
    got = feel_from_study(s, build_domain(s, 2.0))
    assert [g.kmin > 0 and g.kmax is None for g in got] == [True, True], got


def test_exterior_check_on_a_half():
    """A split shell's half is checked against the exterior inside its own
    region only: the other half's skin is not missing."""
    import trimesh

    from loadpath.shapes import Box, MeshShape
    b = product()
    m = trimesh.load(b["exterior"], force="mesh")
    half = trimesh.intersections.slice_mesh_plane(m, [0, 0, -1], [0, 0, 0], cap=True)
    ex = MeshShape(m)
    whole = exterior_check(half, ex, samples=8000)
    assert not whole["untouched"], whole
    mine = exterior_check(half, ex, samples=8000, region=Box([-40, -40, -20], [40, 40, 0]))
    assert mine["untouched"] and mine["maxProud"] < 0.01, mine


def test_eval_products_lint():
    """The enclosure eval products (loadpath/evals/products.py) write briefs
    that lint clean."""
    from loadpath.evals.products import PRODUCTS, write
    for name in PRODUCTS:
        path = write(name, os.path.join(tempfile.mkdtemp(), name))
        brief = json.load(open(path))
        errs = [x for x in lint(brief, "enclosure") if x["level"] == "error"]
        assert not errs, (name, errs)


def _rail_study(bore):
    from loadpath.spec import study_from_dict
    return study_from_dict({
        "designSpace": {"type": "box", "min": [0, 0, 0], "max": [20, 10, 10]},
        "supports": [{"shape": {"type": "box", "min": [-1, -1, -1], "max": [21, 11, 0.01]}}],
        "loadCases": [{"name": "press", "loads": [
            {"shape": {"type": "box", "min": [-1, -1, 9.99], "max": [21, 11, 11]}, "force": [0, 0, -1]}]}],
        "material": {"E": 2000, "nu": 0.3, "strength": 50, "density": 1.2},
        "goal": {"safetyFactor": 2, "volumeFraction": 0.3},
        # a rail the designer drew, and a board's clear zone drawn over it
        "preserve": [{"id": "rail", "shape": {"type": "box", "min": [2, 2, 2], "max": [18, 4, 5]}}],
        "keepOut": [{"id": "board", "bore": bore, "shape": {"type": "box", "min": [1, 1, 3], "max": [19, 9, 8]}}],
    })


def test_a_clear_zone_does_not_cut_what_the_designer_drew():
    """A clearance keep-out ("bore": false) keeps the optimizer out; it
    does not delete the preserved rail under it, the way the touch
    microphone's board clear zone took 88% of its rails. A bore still cuts."""
    from loadpath.domain import build_domain
    clear, bore = _rail_study(False), _rail_study(True)
    assert not clear.keep_out[0].cuts and bore.keep_out[0].cuts
    kept = int(build_domain(clear, 1.0).preserve.sum())
    cut = int(build_domain(bore, 1.0).preserve.sum())
    # the bore takes the rail's top two thirds (16 x 2 x 2 cells); the
    # clear zone takes none of it (the rest are the load and support faces)
    assert kept - cut >= 60, (cut, kept)


def test_ribs_stopped_by_the_machine_are_tried_again_not_replaced(monkeypatch):
    """A killed ribs process says nothing about ribs, and the general optimizer that stood in for it tore a puck's snap pockets."""
    from loadpath import enclosure as enc
    from loadpath import skinribs
    monkeypatch.setattr(skinribs, "covers", lambda raw: None)
    calls = []

    def run(ends):
        def fresh(*a, **k):
            calls.append(1)
            if ends[len(calls) - 1]:
                raise ends[len(calls) - 1]
        calls.clear()
        monkeypatch.setattr(enc, "_fresh", fresh)
        return enc._ribs("s.json", {"name": "p"}, "o", "d", "base", True, None)
    assert run([enc._Killed("-9"), None]) is None and len(calls) == 2
    with pytest.raises(enc._Killed):
        run([enc._Killed("-9"), enc._Killed("-9")])
    assert run([ValueError("ribs do not hold it")]) == "ribs do not hold it"


def test_a_wall_its_snaps_bend_open_is_kept_as_thin_as_they_were_sized_on(monkeypatch):
    """A pocket case's base, 1.0 mm for the snaps its lid rides over, was made 1.9 mm to carry the board, and took 82 N a
    tooth to open in place of 12. It grows only where ribs alone do not hold."""
    from loadpath import enclosure as enc
    from loadpath import skinribs
    asked = []

    def fresh(what, *a, even=False, **k):
        asked.append(even)
        if even and hard:
            raise ValueError("safety factor 1.2 of 2")
    monkeypatch.setattr(enc, "_fresh", fresh)
    monkeypatch.setattr(skinribs, "covers", lambda raw: None)
    for hard, gives, want in ((False, True, [True]), (True, True, [True, False]), (False, False, [False])):
        asked.clear()
        assert enc._ribs("s.json", {"name": "p"}, "o", "d", "base", False, None, gives=gives) is None and asked == want

    # and the rib design has no other wall to choose then
    class Seen(Exception):
        pass

    def interior(study, wall, width, **k):
        raise Seen
    made = {"wall": 1.0, "wallMax": 2.0, "width": 1.0, "pull": None, "side": 1, "draft": 0.0, "apart": 2.0, "exit": 0.0, "cutter": None}
    monkeypatch.setattr(skinribs, "making", lambda study: made)
    monkeypatch.setattr(skinribs, "Interior", interior)
    with pytest.raises(Seen):
        skinribs.structure(types.SimpleNamespace(preserve=[]), even=True)
    assert made["wallMax"] == 1.0


def test_drawn_check_flags_a_missing_mount():
    """drawncheck reads each preserved region on the delivered mesh: the
    rail whole passes, the rail with its top cut away fails."""
    import trimesh

    from loadpath.drawncheck import drawn_check
    from loadpath.shapes import Box
    from loadpath.shapes import trimesh_from_manifold
    s = _rail_study(False)
    base = Box([0, 0, 0], [20, 10, 1.5]).to_manifold()
    whole = trimesh_from_manifold(base + Box([2, 2, 1], [18, 4, 5]).to_manifold())
    ok = drawn_check(s, whole)
    assert ok["ok"] and ok["regions"][0]["missingShare"] < 0.02, ok
    short = trimesh_from_manifold(base + Box([2, 2, 1], [18, 4, 3]).to_manifold())
    bad = drawn_check(s, short)
    assert not bad["ok"] and bad["regions"][0]["missingShare"] > 0.5, bad
    assert isinstance(short, trimesh.Trimesh)


def test_plug_loads_go_through_the_boards_mount():
    """loads.connector: a USB-C plug pushed in, pulled out and levered across
    both sides at 15 mm, into the board's mount with the moment of its lever,
    the hand on the face across from the port, and the board's travel
    capped in those cases."""
    from loadpath.connectors import connector_cases
    b = product()
    b["loads"] = {"connector": {"component": "conn"}}
    assert not [x for x in lint(b, "enclosure") if x["level"] == "error"], lint(b, "enclosure")
    out = tempfile.mkdtemp()
    st = enclosure(b, _DIR, out)["study"]
    cs = {c["name"]: c for c in st["loadCases"]}
    assert list(cs) == ["conn-insert", "conn-withdraw", "conn-side-thin", "conn-side-wide"], list(cs)
    ins = cs["conn-insert"]["loads"]
    assert ins[0]["region"] == "mount-board" and ins[0]["force"] == [0.0, 20.0, 0.0], ins
    assert ins[1]["force"] == [0.0, -20.0, 0.0] and ins[1]["shape"]["max"][1] > 16, ins   # the far (+y) face
    assert cs["conn-withdraw"]["loads"][0]["force"] == [0.0, -20.0, 0.0]
    # the plug's tip: 15 mm out of the socket's front edge (-y); wide is x (8 mm), thin z (3 mm)
    th, wd = cs["conn-side-thin"]["loads"][0], cs["conn-side-wide"]["loads"][0]
    mouth_y = ins[0]["at"][1]
    assert abs(th["at"][1] - (mouth_y - 15.0)) < 1e-6, (th, mouth_y)
    assert abs(abs(th["force"][2]) - 8.0) < 1e-6 and abs(abs(wd["force"][0]) - 20.0) < 1e-6, (th, wd)
    cl = st["goal"]["clearances"]
    # counted against the skin round the port, not the hand's face 34 mm away
    rel = cl[0].pop("relativeTo")
    assert rel["region"] == "skin" and rel["shape"]["type"] == "box", rel
    # the board takes its socket along, so what binds is the plug in the port: 2.4 mm in 4 mm
    assert cl == [{"name": "conn-shift", "region": "mount-board", "maxTravel": 0.8, "cases": list(cs)}], cl
    # and its legs feel it move against its board, not the board in the case: the faces and crush ribs that hold it keep 0.1 mm
    assert next(k for k in st["keepOut"] if k["id"] == "conn")["connector"]["maxShift"] == 0.1
    assert not [x for x in lint(st, "study") if x["level"] == "error"], lint(st, "study")
    # abuse: the wrenching moments as a force at the lever
    cc, _ = connector_cases("usb-c", region="r", mouth=[0, 0, 0], out=[0, -1, 0], wide=[1, 0, 0], abuse=True)
    w = {c["name"]: c["loads"][0]["force"] for c in cc}
    assert abs(np.linalg.norm(w["usb-c-wrench-wide"]) - 3500 / 15) < 1e-2, w
    assert [c.get("safetyFactor") for c in cc][-2:] == [1.0, 1.0], cc


def test_only_a_button_is_left_to_its_opening_to_hold():
    """A dev board whose two pin rows stand out through its lid counted as a button its hole stops: nothing was drawn to hold
    it, and the cap on its shift under the plug named a mount that was not there. Nor does a hole hold what a plug pushes on."""
    import trimesh

    from loadpath.enclosure import _mounting_items
    comps = [{"id": i, "mass": 0.001, "through": ["hole"]} for i in ("board", "button", "jack")] + [{"id": "lens", "mass": 0.001}]
    byid = {c["id"]: c for c in comps}
    lay = {"meshes": {i: trimesh.creation.box((5, 5, 2)) for i in byid}, "components": {i: {"centre": [0, 0, 0]} for i in byid}}
    items, others = _mounting_items(list(byid), comps, byid, lambda i: i, lay, {}, {}, "petg", "fdm", {"jack"})
    assert not others and {it["id"]: it["through"] for it in items} == {"board": False, "button": True, "jack": False, "lens": False}


def test_keep_out_insert_from_a_vector_is_one_straight_way_out():
    # shells.apply_split writes a tilted parting line's way out as a vector;
    # it once read as a path of three legs with no lengths and failed lint
    from loadpath.enclosure import _legs_of
    from loadpath.spec import _assembly_path
    from loadpath.shapes import Box
    import numpy as np

    lo, hi = np.array([-10.0, -10, -10]), np.array([10.0, 10, 10])
    sw = _assembly_path(Box((-1, -1, -1), (1, 1, 1)), [-0.258819, 0.0, 0.965926], (lo, hi), "k")
    a, b = sw.bounds()
    assert b[2] > 9.0 and a[0] < -2.0
    legs = _legs_of([-0.258819, 0.0, 0.965926])
    assert len(legs) == 1 and legs[0][1] is None


def _stadium_port_exterior(flare=False, pocket=True):
    """A 40 x 30 x 12 mm block with a 9.4 x 3.8 mm stadium port 4 mm into its
    +y face (a USB-C mouth), optionally with a 0.5 mm deep 10.4 x 4.8 mm
    lead-in at its mouth."""
    import manifold3d as m3d
    import trimesh

    from loadpath.shapes import MeshShape

    def stadium(w, h, depth):
        r = h / 2
        cs = (m3d.CrossSection.square([w - 2 * r, h]).translate([-(w - 2 * r) / 2, -r])
              + m3d.CrossSection.circle(r, 96).translate([-(w - 2 * r) / 2, 0])
              + m3d.CrossSection.circle(r, 96).translate([(w - 2 * r) / 2, 0]))
        # extruded on +z, turned so it runs in from the +y face along -y
        return m3d.Manifold.extrude(cs, depth).rotate([90, 0, 0]).translate([0, 15.001, 0])
    ext = m3d.Manifold.cube([40, 30, 12], center=True)
    if pocket:
        ext = ext - stadium(9.4, 3.8, 4.0)
        if flare:
            ext = ext - stadium(10.4, 4.8, 0.5)
    m = ext.to_mesh()
    return MeshShape(trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts)))


def test_a_box_opening_keeps_the_drawn_ports_rounded_wall():
    """An opening drawn as a box round a drawn USB-C stadium opens the
    stadium only: the skin keeps the port's rounded wall (it used to be cut
    back to the box, a 12 x 6 mm square hole), the membrane across the
    port's inner end goes, and a lead-in flare at the mouth does not widen
    the cut through the walls below it."""
    from loadpath.shapes import trimesh_from_manifold
    from loadpath.sharp import exact_manifold
    from loadpath.spec import _skin
    box = {"type": "box", "min": [-6, 8, -3], "max": [6, 16, 3]}
    stadium_area = 9.4 * 3.8 - (4 - np.pi) * 1.9 ** 2
    for flare in (False, True):
        ds = _stadium_port_exterior(flare=flare)
        _, skin = _skin({"thickness": 1.0, "openings": [{"shape": box, "inward": "-y", "depth": 1.2}]}, [ds])
        m = trimesh_from_manifold(exact_manifold(skin))
        # the drawn wall just outside the stadium, at the mouth and deeper
        wall = np.array([[0, 13.0, 2.3], [5.1, 13.0, 0.0], [4.4, 13.0, 1.65], [0, 14.2, 2.3]])
        assert m.contains(wall).all(), (flare, m.contains(wall))
        # the membrane across the port's floor (y 11 to 10) is cut, in the stadium
        assert not m.contains(np.array([[0, 10.5, 0], [4.0, 10.5, 0.0]])).any()
        # and only in the stadium: beside it, at the floor, the skin stays
        assert m.contains(np.array([[0, 10.5, 2.4], [5.2, 10.5, 0.0]])).all()
        sec = m.section(plane_origin=[0, 12.0, 0], plane_normal=[0, 1, 0]).to_2D()[0]
        from shapely.geometry import Polygon
        # (the section also has the skin's inner cavity, 380 mm^2)
        holes = [h for p in sec.polygons_full for h in p.interiors if Polygon(h).area < 100]
        assert len(holes) == 1 and abs(Polygon(holes[0]).area - stadium_area) < 0.1, \
            [Polygon(h).area for h in holes]
    # nothing drawn there: the opening's own shape is the cut, as before
    ds = _stadium_port_exterior(pocket=False)
    _, skin = _skin({"thickness": 1.0, "openings": [{"shape": box, "inward": "-y", "depth": 1.2}]}, [ds])
    m = trimesh_from_manifold(exact_manifold(skin))
    assert not m.contains(np.array([[5.5, 14.5, 2.5]])).any()


def test_a_connector_is_centred_on_its_port_by_its_mating_face():
    """A socket aligned to a port is centred by its front (the stadium
    shell), not by its bounding box: a solder tab out to one side behind
    the front used to pull the shell 1.3 mm off the port's centre."""
    from loadpath.placement import _face_point
    shell = np.array([[x, y, z] for x in (-4.47, 4.47) for y in (0.0, 7.35) for z in (0.0, 3.26)])
    tab = np.array([[x, y, z] for x in (4.9, 7.1) for y in (5.0, 7.0) for z in (0.0, 1.0)])
    fp = _face_point(np.vstack([shell, tab]), np.array([0.0, -1.0, 0.0]))
    assert np.allclose(fp, [0.0, 0.0, 1.63]), fp


def test_a_cradle_follows_a_round_cell():
    """A cylinder cell lying on its side is cradled by a saddle that meets
    it along its curve, a layer of the cradle's thickness under its own
    underside and inside its own footprint; the bounding box's slab only
    touched it along its lowest line."""
    import trimesh

    from loadpath.enclosure import _conforming_cradle
    from loadpath.sharp import exact_manifold
    from loadpath.shapes import shape_from_spec, trimesh_from_manifold
    cell = trimesh.creation.cylinder(radius=9.0, height=65.0, sections=96)
    cell.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    ext = {"type": "box", "min": [-50, -30, -30], "max": [50, 30, 30]}
    spec = _conforming_cradle([cell], cell.bounds, np.array([0.0, 0.0, -1.0]), 1.2, ext,
                              os.path.join(_DIR, "cradle-cell.stl"))
    assert spec is not None
    m = trimesh_from_manifold(exact_manifold(shape_from_spec(spec)))
    zc = lambda y: -np.sqrt(81.0 - y * y)              # the cell's underside at y
    # under the cell's lowest line and up its curve, 0.6 mm under its skin
    assert m.contains([[0, 0, zc(0) - 0.6], [10, 6.0, zc(6.0) - 0.6], [-20, -7.0, zc(7.0) - 0.6]]).all()
    # not the flat slab: under the curve at the slab's depth, nothing
    assert not m.contains([[0, 6.0, -9.0 - 0.6], [0, -7.0, -9.0 - 0.6]]).any()
    # nothing past the footprint, nor in the cell
    assert not m.contains([[0, 9.6, -8.0], [0, 0, -8.5], [40.0, 0, -9.6]]).any()


def test_a_cradle_under_a_stepped_part_is_whole_plates_not_chips():
    """A coin cell in its holder, a 0.25 mm tab standing out over its top: followed by heights every 0.5 mm, its seat was 1 plate with
    a stair for an edge and 13 chips, and was delivered torn. A driver hangs by its flange: both of its faces get their plate."""
    import trimesh

    from loadpath.enclosure import _conforming_cradle
    from loadpath.shapes import shape_from_spec, trimesh_from_manifold
    ext = {"type": "box", "min": [-50, -50, -30], "max": [50, 50, 30]}

    def drawn(*rings):
        part = trimesh.boolean.union([trimesh.creation.cylinder(radius=r, segment=[[0.0, 0.0, a], [0.0, 0.0, b]], sections=128) if np.isscalar(r)
                                      else trimesh.creation.box(bounds=[[r[0], r[1], a], [r[2], r[3], b]]) for r, a, b in rings], engine="manifold")
        spec = _conforming_cradle([part], part.bounds, np.array([0.0, 0.0, -1.0]), 1.0, ext, os.path.join(_DIR, "cradle-steps.stl"))
        return trimesh_from_manifold(shape_from_spec(spec).to_manifold()).split()
    # the tab alone over the step: one round plate, its edge the cell's own
    only, = drawn((10.0, 0.0, 3.2), ((-13.0, -6.3, 11.0, 7.1), 3.1, 3.35))
    assert np.allclose(only.bounds, [[-10, -10, -1], [10, 10, 0]], atol=0.02) and abs(only.volume - 100 * np.pi) < 2.0
    # a flange 3 mm thick is stood on, right up to the magnet under it
    low, high = sorted(drawn((10.0, 0.0, 8.05), (16.0, 8.0, 11.0)), key=lambda m: m.bounds[0][2])
    assert abs(low.volume - 100 * np.pi) < 2.0 and np.allclose(high.bounds[:, 2], [7.0, 8.0]) and abs(high.volume - 156 * np.pi) < 3.0
    # one flat face, and a curve, are followed as they were
    box = trimesh.creation.box(extents=[20.0, 10.0, 2.0])
    spec = _conforming_cradle([box], box.bounds, np.array([0.0, 0.0, -1.0]), 1.0, ext, os.path.join(_DIR, "cradle-flat.stl"))
    assert [q["type"] for q in spec["shapes"]] == ["mesh", "heightfield", "heightfield", "box"]


def test_design_steps_run_in_a_fresh_process_and_pass_back_results():
    # design_and_check runs a designed study and its delivered check each in
    # a process of its own (the speaker's check was killed beside its
    # design's leftovers): results, progress and ValueErrors come back
    import json
    import tempfile

    from loadpath.enclosure import _fresh

    with tempfile.TemporaryDirectory() as tmp:
        sp = os.path.join(tmp, "s.json")
        with open(sp, "w") as fh:
            json.dump({"name": "s"}, fh)
        seen = []
        with pytest.raises(RuntimeError, match="KeyError"):        # one that raised is not called out of memory
            _fresh("no such job", sp)
        out = _fresh("check", sp, os.path.join(tmp, "design"), quick=True, on_progress=lambda e, _x: seen.append(e))
        assert out["ok"] is False and "no delivered part" in out["error"], out
        try:
            _fresh("design", sp, os.path.join(tmp, "design"))
        except ValueError:
            pass
        else:
            raise AssertionError("a study the design cannot read raises here too")


def _body_study(cradle_top, board=None):
    """A board (body) resting on a drawn cradle whose top is at `cradle_top`
    (the board's underside is z = 0)."""
    from loadpath.spec import study_from_dict
    return study_from_dict({
        "name": "bodies", "material": "pa12",
        "designSpace": {"type": "box", "min": [-20, -20, -10], "max": [20, 20, 10]},
        "preserve": [{"id": "cradle", "shape": {"type": "box", "min": [-12, -8, -3], "max": [12, 8, cradle_top]}}],
        "keepOut": [{"id": "board", "bore": False, "body": True, "insertFrom": "+z",
                     "shape": board or {"type": "box", "min": [-10, -6, 0], "max": [10, 6, 1.6]}}],
        "supports": [{"shape": {"type": "box", "min": [-20, -20, -10], "max": [20, 20, -9]}}],
        "loads": [{"shape": {"type": "box", "min": [-20, -20, 9], "max": [20, 20, 10]}, "force": [0, 0, -1]}]})


def test_a_part_s_body_cuts_what_is_drawn_and_is_checked_by_depth():
    """Two solids cannot share space. A cradle drawn 0.4 mm into its board
    (as the enclosure's ray-sampled cradles and shell lips were, up to 1.5
    mm into a motor) is cut to the board's own surface when the study is
    read, and said so; any of the delivered part inside a body is measured
    by how deep, not by volume: a film 0.6 mm into a board edge is under
    1 mm^3 and was passed."""
    import manifold3d as m3d
    from loadpath.sharp import exact_manifold
    from loadpath.verify import body_intrusion
    st = _body_study(0.4)
    cradle, board = st.preserve[0], st.keep_out[0]
    assert board.body is not None and cradle.uncut is not None
    # the cradle as read no longer reaches into the board: it seats on it
    assert (exact_manifold(cradle.shape) ^ exact_manifold(board.body)).volume() < 1e-6
    # the cut is reported, with its depth
    rep = body_intrusion(st, exact_manifold(cradle.shape))
    assert rep["ok"] and rep["maxDepth"] <= 0.05, rep
    assert rep["drawnCut"] and abs(rep["drawnCut"][0]["depth"] - 0.4) < 0.02, rep["drawnCut"]
    # a cradle that only touches the board is left as drawn
    assert _body_study(0.0).preserve[0].uncut is None
    # a delivered part with a thin film 0.6 mm into the board's edge: 0.5
    # mm^3, under the old volume bar, fails on depth
    film = m3d.Manifold.cube((0.6, 4.0, 0.2)).translate((9.4, -2.0, 0.7))
    part = exact_manifold(cradle.shape) + film
    rep = body_intrusion(st, part)
    assert rep["volume"] < 1.0 and not rep["ok"], rep
    assert abs(rep["bodies"][0]["depth"] - 0.6) < 0.03 and rep["bodies"][0]["id"] == "board", rep


def _folded_box():
    """The board of _body_study with two corners of its underside drawn past each other."""
    import trimesh
    m = trimesh.creation.box(bounds=[[-10, -6, 0], [10, 6, 1.6]])
    for _ in range(4):
        m = m.subdivide()
    v, k = m.vertices.copy(), int(np.argmin(np.linalg.norm(m.vertices - [2.5, 0, 0], axis=1)))
    beside = next(n for n in m.vertex_neighbors[k] if v[n][0] > v[k][0])
    v[k] += [2.0, 0.2, 0.03]
    v[beside] += [-1.0, 0.3, 0.04]
    return trimesh.Trimesh(v, m.faces, process=False)


def test_a_part_s_body_that_folds_through_itself_cuts_cleanly(tmp_path):
    """A STEP solid can fold: one part on the TinyWATCH board has 98 crossing faces, and the watch's back half, cut by it,
    was no sound solid at any fraction (#189). The fold is closed where the study is read, and nothing else moves."""
    from loadpath.buildcheck import sound_check
    from loadpath.reconstruct import drawn_fault
    from loadpath.shapes import trimesh_from_manifold, unfolded
    from loadpath.sharp import exact_manifold
    m = _folded_box()
    assert not sound_check(m)["ok"]
    m.export(tmp_path / "board.stl")
    st = _body_study(0.4, board={"type": "mesh", "path": str(tmp_path / "board.stl")})
    board, cradle = st.keep_out[0].body, st.preserve[0]
    assert cradle.uncut is not None and sound_check(board.mesh)["ok"]
    assert abs(board.mesh.volume - m.volume) < 0.1 and np.abs(board.mesh.bounds - m.bounds).max() <= 0.05
    r = sound_check(trimesh_from_manifold(exact_manifold(cradle.shape)))
    assert r["ok"], r["detail"]
    # a drawn shape is left as it is drawn: one that folds stops the run at its first part, by name
    assert drawn_fault(st) is None
    st.preserve[0].shape, st.preserve[0].uncut = type(board)(m), None
    st.keep_out.clear()
    assert drawn_fault(st).startswith("drawn 'cradle' at (")


def test_the_enclosure_marks_every_component_a_body():
    """Every placed component's keep-out is its body, so its cradle is cut
    to it and the delivered part is checked against it."""
    out = tempfile.mkdtemp()
    r = enclosure(product(), _DIR, out)
    comps = {c["id"] for c in product()["components"]}
    keep = {k["id"]: k for k in r["study"]["keepOut"] if k["id"] in comps}
    assert keep and all(k.get("body") for k in keep.values()), keep


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name, flush=True)
            except Exception:
                fails += 1
                print("FAIL", name, flush=True)
                traceback.print_exc()
    sys.exit(1 if fails else 0)


def test_brief_keepout_mesh_paths_resolve_against_the_brief():
    # a keepOut drawn as a mesh beside the brief: the study is written into
    # the out folder, so its path must not be read against that folder
    import os
    from loadpath.enclosure import _abs_paths

    k = [{"id": "light", "shape": {"type": "union", "shapes": [{"type": "mesh", "path": "light.stl"}]}, "bore": False}]
    got = _abs_paths(k, "/briefs/scanner")
    assert got[0]["shape"]["shapes"][0]["path"] == os.path.abspath("/briefs/scanner/light.stl")
    assert k[0]["shape"]["shapes"][0]["path"] == "light.stl"   # the brief is not changed


def test_a_socket_seats_in_its_tight_slot_through_a_thick_wall():
    """A USB-C socket (8.94 x 3.26 stadium) aligned to a 9.2 x 3.6 stadium
    slot through a 3 mm wall comes out in the slot, its face the recess
    short of the exterior: the slot is drawn for it, so the margin parts
    keep off everything else does not hold it out (a scanner's socket sat
    11.75 mm behind its port)."""
    import manifold3d as m3d

    from loadpath.handoff import _fine_mesh_shape
    from loadpath.shapes import shape_from_spec

    def stadium(w, h, length, x0):
        r = h / 2
        return m3d.Manifold.batch_hull([m3d.Manifold.cylinder(length, r, r, 64).rotate((0, 90, 0))
                                        .translate((x0, y, 0)) for y in (-(w / 2 - r), w / 2 - r)])

    box = m3d.Manifold.cube((60, 30, 20)).translate((-30, -15, -10))
    slot = stadium(9.2, 3.6, 5.0, -31.0)            # through the -x wall
    sock = stadium(8.94, 3.26, 7.35, 0.0)
    ext = _fine_mesh_shape({"type": "mesh", "path": _stl("thick-ext.stl", box - slot)}, None)
    ops = [{"id": "port", "shape": shape_from_spec({"type": "mesh", "path": _stl("thick-slot.stl", slot)}),
            "inward": "+x", "depth": 3.2}]
    comps = [{"id": "usbc", "shape": {"type": "mesh", "path": _stl("thick-sock.stl", sock)}, "rotate": "none",
              "alignTo": {"opening": "port", "face": "-x", "recess": 0.3}}]
    r = place(ext, comps, skin=3.0, openings=ops, pitch=1.0)
    c = r["best"]["components"]["usbc"]
    assert abs(c["recess"] - 0.3) <= 0.35, c
    assert abs(c["centre"][1]) < 0.15 and abs(c["centre"][2]) < 0.15, c


def test_an_off_centre_landing_pushes_with_the_effective_mass():
    """A dumbbell (two 1 kg ends 2 m apart) hit square under its centre of
    mass takes the whole deceleration; hit at one end, the effective mass
    there is 1/(1/M + r^2/I) = 1/(1/2 + 1/2) = 1 kg, half of M."""
    from loadpath.enclosure import _landing_share
    pts = [("a", 1.0, np.array([-1.0, 0, 0])), ("b", 1.0, np.array([1.0, 0, 0]))]
    d = np.array([0, 0, -1.0])
    assert abs(_landing_share(pts, [0, 0, -0.1], d) - 1.0) < 1e-9
    assert abs(_landing_share(pts, [1.0, 0, -0.0], d) - 0.5) < 1e-9


def test_a_socket_on_its_own_may_shift_as_far_as_its_plug_clears_the_port():
    """Soldered to a board, a socket's legs allow 0.1 mm; held by the shell
    alone, the plug's shell (USB-C 8.25 x 2.40) may move to the edge of a
    9.2 x 3.6 port: 0.475 mm."""
    from loadpath.enclosure import _socket_shift_limit
    from loadpath.shapes import shape_from_spec
    op = {"id": "p", "shape": shape_from_spec({"type": "box", "min": [-3, -4.6, -1.8], "max": [0, 4.6, 1.8]})}
    byid = {"usbc": {"alignTo": {"opening": "p"}}, "s2": {"installedOn": "board"}, "board": {}}
    root = lambda c: "board" if c == "s2" else c
    out, wide = np.array([-1.0, 0, 0]), np.array([0, 1.0, 0])
    cn = {"type": "usb-c"}
    assert abs(_socket_shift_limit(cn, "usbc", root, byid, {"p": op}, out, wide) - 0.475) < 1e-6
    assert _socket_shift_limit(cn, "s2", root, byid, {"p": op}, out, wide) == 0.1
    # on a board put in place by hand nothing names the opening: it is the one the mouth looks out of, whatever else there is
    ops = {"pins": {"inward": "-z", "shape": shape_from_spec({"type": "box", "min": [-9, -4, 1], "max": [9, 4, 3]})}, "p": {**op, "inward": "+x"}}
    assert abs(_socket_shift_limit(cn, "s2", root, byid, ops, out, wide, np.array([-0.5, 0.2, 0])) - 0.475) < 1e-6
    assert _socket_shift_limit(cn, "s2", root, byid, ops, out, wide, np.array([-0.5, 6.0, 0])) == 0.1


def test_a_brief_keep_out_needs_its_shape_and_fails_up_front():
    """A keep-out written as a bare box (no "shape") used to reach placement
    and stop there on a KeyError; the schema now says what is missing, and
    enclosure() refuses the brief before any work."""
    b = {"exterior": "e.stl", "components": [{"id": "a", "size": [1, 1, 1]}],
         "keepOut": [{"type": "box", "min": [0, 0, 0], "max": [1, 1, 1], "partsOut": True}]}
    errs = [x for x in lint(b, "enclosure") if x["level"] == "error"]
    assert errs and "shape" in errs[0]["message"], errs
    from loadpath.enclosure import enclosure
    try:
        enclosure(b, None, tempfile.mkdtemp())
    except ValueError as e:
        assert "shape" in str(e)
    else:
        raise AssertionError("a brief that fails its schema was run")
    b["keepOut"] = [{"shape": {"type": "box", "min": [0, 0, 0], "max": [1, 1, 1]}, "partsOut": True}]
    assert not [x for x in lint(b, "enclosure") if x["level"] == "error"]


def test_screws_on_the_covers_side_fail_up_front():
    """Screws through the half the brief says comes off used to stop the run once every part was placed."""
    from loadpath.enclosure import enclosure
    for frm, said in (("+z", "screws.from"), ("-z", "e.stl")):
        b = {"exterior": "e.stl", "components": [{"id": "a", "size": [1, 1, 1]}], "split": {"normal": "z", "screws": {"from": frm}}}
        with pytest.raises(Exception, match=said):
            enclosure(b, None, tempfile.mkdtemp())


def test_a_connector_load_without_a_way_out_fails_up_front():
    """loads.connector on a part given in place (no alignTo) and without `out`
    used to fail after placement and assembly; it fails before any work."""
    from loadpath.enclosure import enclosure
    b = {"exterior": "e.stl", "components": [{"id": "usbc", "size": [9, 7, 3]}],
         "loads": {"connector": {"component": "usbc", "type": "usb-c"}}}
    try:
        enclosure(b, None, tempfile.mkdtemp())
    except ValueError as e:
        assert "out" in str(e), e
    else:
        raise AssertionError("ran a connector load with no way out")


def test_a_socket_rule_locates_its_board_unless_explicitly_given():
    from loadpath.shapes import Box

    b = product()
    board, socket = b["components"][:2]
    del board["rotate"]
    outer = Box([-25, -17, -10], [25, 17, 10])
    port = {"id": "port", "shape": Box([-5, -19, -1], [5, -16, 3]), "inward": "+y"}

    def layout():
        return place(outer, [board, socket], openings=[port], pitch=1.0)["best"]["components"]

    placed = layout()
    assert placed["board"]["auto"] and placed["conn"]["matrix"] == placed["board"]["matrix"]
    assert placed["conn"]["bounds"][0][1] <= -16
    board["place"] = "given"
    given = layout()
    assert not given["board"]["auto"] and given["conn"]["translation"] == [0., 0., 0.]


def test_impossible_socket_orientation_reports_the_rule_before_assembly(tmp_path):
    import pytest

    b = product()
    b["exterior"] = {"type": "box", "min": [-25, -17, -10], "max": [25, 17, 10]}
    b["components"] = b["components"][:2]
    b["assembly"] = ["board"]
    b["components"][1]["alignTo"]["face"] = "+z"
    b["loads"]["connector"] = {"component": "conn", "type": "usb-c"}
    events = []
    with pytest.raises(ValueError, match=r"conn\.alignTo.*board.*\+z.*port"):
        enclosure(b, None, str(tmp_path), on_progress=lambda e, *_: events.append(e))
    assert not any(e["stage"] == "assembly" for e in events)


def test_milling_approaches_each_cup_through_its_open_face(tmp_path):
    from loadpath.enclosure import run_enclosure
    from loadpath.spec import study_from_dict

    b = {"name": "cups", "placement": {"pitch": 1}, "material": "6061-t6",
         "process": {"type": "milling", "toolDiameter": 2},
         "exterior": {"type": "box", "min": [-16, -12, -10], "max": [16, 12, 10]},
         "components": [{"id": "board", "shape": {"type": "box", "min": [-7, 2, -1], "max": [7, 8, 1]},
                         "place": "given", "mass": 0.003}],
         "loads": {"drop": {"g": 100, "faces": ["-z"]}}, "split": {"normal": "-y", "at": 0, "lip": False}}
    path = tmp_path / "brief.json"
    path.write_text(json.dumps(b))
    result = run_enclosure(str(path), str(tmp_path / "out"))
    for half, sign in (("base", -1), ("cover", 1)):
        p = Path(result["split"][half])
        study = study_from_dict(json.loads(p.read_text()), base_dir=str(p.parent))
        assert study.process is None and study.access.kind == "milling"
        assert study.access.directions == [(1, sign)] and study.access.tool_radius == 1


def test_milled_cups_have_a_cutter_where_the_brief_names_none():
    """Without one a study reads the cutter's centreline: inside corners come out sharp and nothing says so."""
    from loadpath.enclosure import _cup_milling
    from loadpath.interiormill import PLAIN
    from loadpath.manufacture import parse_milling
    split = {"normal": "z"}
    assert parse_milling(_cup_milling({"process": "milling", "split": split})).tool_radius == PLAIN / 2
    assert parse_milling(_cup_milling({"process": {"type": "milling", "toolDiameter": 2}, "split": split})).tool_radius == 1


def test_unsupported_process_fails_before_reading_cad(tmp_path):
    import pytest

    brief = {"exterior": "missing.stl", "components": [{"id": "a", "size": [1, 1, 1]}]}
    for process, split, why in [("unknown", {}, "process.type"), ("milling", {}, "flat split"),
                                ("milling", {"normal": [1, 1, 0]}, "split.normal"),
                                ({"type": "milling", "toolDiameter": -1}, {"normal": "z"}, "toolDiameter")]:
        with pytest.raises(ValueError, match=why):
            enclosure(dict(brief, process=process, split=split), None, str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()


def test_a_solid_that_touches_itself_is_written_so_it_reads_back_closed(tmp_path):
    """Two boxes sharing an edge, the shape a part's relief can take: an STL joins them there and opens the solid."""
    import trimesh

    from loadpath.enclosure import _write_mesh
    from loadpath.shapes import _shape
    a, b = trimesh.creation.box((1, 1, 1)), trimesh.creation.box((1, 1, 1))
    b.apply_translation([1, 1, 0])
    p = _write_mesh(trimesh.util.concatenate([a, b]), str(tmp_path / "cad" / "x.stl"))
    s = _shape({"type": "mesh", "path": p}, str(tmp_path))
    assert abs(s.mesh.volume - 2) < 1e-6


def test_what_a_load_leaves_over_is_carried_by_the_whole_skin(tmp_path):
    """A cable pulled sideways twisted a watch about the one 6 mm spot that keeps its study still, and its back read
    0.75 of 1.5 there at any wall thickness (2.7 with the twist on the whole outside, as in a hand)."""
    import pytest

    from loadpath.enclosure import _held_by_hand
    box = {"type": "box", "min": [0, 0, 0], "max": [40, 20, 10]}
    end = lambda x: {"region": "skin", "shape": {"type": "box", "min": [x, 0, 0], "max": [x + 2, 20, 10]}}
    study = {"name": "b", "material": "pa12", "process": "mjf", "minMember": 1.0, "designSpace": box,
             "skin": {"thickness": 1.0, "of": box}, "resolution": {"pitch": 1.0}, "goal": {"safetyFactor": 1.5},
             "supports": [{"shape": {"type": "sphere", "center": [20, 10, 0], "r": 3}}],
             "loadCases": [{"name": "squeeze", "loads": [{**end(0), "force": [9, 0, 0]}, {**end(38), "force": [-9, 0, 0]}]},
                           {"name": "cable", "loads": [{**end(0), "force": [0, 0, 8]}, {**end(38), "force": [0, 0, -8]}]},
                           {"name": "push", "loads": [{**end(0), "force": [5, 0, 0]}]}]}
    left = _held_by_hand(study, str(tmp_path))
    assert set(left) == {"cable", "push"}
    assert left["cable"][1] == pytest.approx(8 * 38, rel=0.03)
    hand = study["loadCases"][1]["loads"][-1]
    assert hand["region"] == "skin" and hand["moment"][1] == pytest.approx(-8 * 38, rel=0.03)       # y: x cross z is -y
    assert study["loadCases"][2]["loads"][-1]["force"] == pytest.approx([-5, 0, 0])
    assert _held_by_hand(study, str(tmp_path)) == {}                                      # and now nothing is left over


def test_a_load_whose_stop_was_cut_back_is_still_held(tmp_path):
    """A watch's board stop lost its top to another part's room, and the load drawn for it met nothing by 0.35 mm: every case
    with that load was skipped, and its back twisted about the one support (0.91 of 1.5)."""
    import pytest

    from loadpath.enclosure import _held_by_hand
    box = {"type": "box", "min": [0, 0, 0], "max": [40, 20, 10]}
    study = {"name": "b", "material": "pa12", "process": "mjf", "minMember": 1.0, "designSpace": box,
             "skin": {"thickness": 1.0, "of": box}, "resolution": {"pitch": 1.0}, "goal": {"safetyFactor": 1.5},
             "supports": [{"shape": {"type": "sphere", "center": [20, 10, 0], "r": 3}}],
             "preserve": [{"id": "stop", "shape": {"type": "union", "shapes": [
                 {"type": "box", "min": [30, 8, 0], "max": [32, 12, 6]}, {"type": "box", "min": [30, 2, 0], "max": [32, 3, 2]}]}}],
             "loadCases": [{"name": "push", "loads": [{"region": "stop", "force": [0, 0, -2],
                                                       "shape": {"type": "box", "min": [30, 4, 4], "max": [32, 7.7, 7]}}]}]}
    assert _held_by_hand(study, str(tmp_path))["push"][0] == pytest.approx(2.0)
    assert "supports" not in study and study["loadCases"][0]["loads"][-1]["region"] == "skin"


def test_a_changed_outside_is_read_again_in_the_same_folder(tmp_path):
    """The copy of an earlier run stayed, so a design run again on a corrected outside was drawn on the old one."""
    src, out = tmp_path / "exterior.stl", tmp_path / "out"
    study = lambda: {"skin": {"exterior": {"type": "mesh", "path": str(src)}}}
    for text in ("one", "two", "two"):
        src.write_text(text)
        _localize(s := study(), str(out))
        assert (out / s["skin"]["exterior"]["path"]).read_text() == text
    assert len(list((out / "cad").iterdir())) == 2


def test_a_hand_closing_a_case_presses_over_the_hook_on_wall_that_faces_it():
    """Spread over the whole outside, 51 N bent a computer's open frame 3.7 mm into its board: fingers press where it resists,
    on a face they do not slide off and that is there."""
    from loadpath.shapes import Boolean, Box, Sphere
    from loadpath.shells import _pressed_at
    box = Box([0, 0, 0], [60, 40, 20])
    shell = Boolean("subtract", [box, Box([1.5, 1.5, 1.5], [58.5, 38.5, 18.5])])
    p = _pressed_at(box, shell, [0.5, 20, 8], [0, 0, 1.0])
    assert p[2] == pytest.approx(20, abs=0.3) and p[0] < 2.5 and abs(p[1] - 20) < 2
    # a window over the joint: the nearest wall beside it
    q = _pressed_at(box, Boolean("subtract", [shell, Box([-1, 10, 15], [30, 30, 25])]), [0.5, 20, 8], [0, 0, 1.0])
    assert q[2] == pytest.approx(20, abs=0.3) and (abs(q[1] - 20) > 9.4 and q[0] < 3)
    # a ball's side slopes away: no lower than where a fingertip holds, 21.8 degrees off the push (friction 0.4)
    ball = Sphere([0, 0, 0], 30)
    r = _pressed_at(ball, ball, [29.5, 0, 0], [0, 0, 1.0])
    assert np.degrees(np.arccos(r[2] / np.linalg.norm(r))) == pytest.approx(21.8, abs=2.5) and r[0] > 9


def test_a_part_that_only_keeps_its_place_beside_another_gets_a_holder_of_its_own():
    """A pendant's four magnets were placed with its charging contact, 1.5 mm off it: nothing was drawn to hold them."""
    import trimesh
    from loadpath.enclosure import _apart
    block = lambda x: trimesh.creation.box((4, 4, 4)).apply_translation((x, 0, 0))
    by = {"board": {}, "chip": {"installedOn": "board"}, "near": {"installedOn": "board"}, "far": {"installedOn": "board"},
          "wired": {"installedOn": "board", "joint": {"by": "solder"}}}
    at = {"board": 0, "chip": 4, "near": 5, "far": 5.5, "wired": 9}
    assert _apart(by, {k: block(x) for k, x in at.items()}) == {"far": "board"}
