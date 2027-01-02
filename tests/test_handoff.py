"""
The designer's handoff (loadpath/handoff.py): exterior and component CAD
in, a push-pad study out. A small synthetic product; about a minute.

Run: `python3 tests/test_handoff.py`
"""
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadpath.handoff import handoff, run_handoff  # noqa: E402
from loadpath.schema import lint  # noqa: E402

_DIR = None


def _stl(name, man):
    import trimesh
    m = man.to_mesh()
    tm = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts))
    path = os.path.join(_DIR, name)
    tm.export(path)
    return path


def product():
    """A 30 x 30 x 10 mm pad. Its underside opens 16 x 16 mm for a flap
    that carries the switch; a board's far end rests on the floor past the
    opening's +x edge, so it cannot drop straight out."""
    global _DIR
    import manifold3d as m3d
    if _DIR is None:
        _DIR = tempfile.mkdtemp()
    box = m3d.Manifold.cube((30, 30, 10)).translate((-15, -15, 0))
    hole = m3d.Manifold.cube((16, 16, 3)).translate((-8, -8, -1))
    ext = _stl("exterior.stl", box - hole)
    mouth = _stl("opening.stl", hole)
    flap = _stl("flap.stl", m3d.Manifold.cube((15.6, 15.6, 2.0)).translate((-7.8, -7.8, 0)))
    sw = m3d.Manifold.cube((4, 4, 2)).translate((-2, -2, 2)) + \
        m3d.Manifold.cylinder(1.0, 1.0, 1.0, 32).translate((0, 0, 4))
    switch = _stl("switch.stl", sw)
    board = _stl("board.stl", m3d.Manifold.cube((14, 4, 1)).translate((-4, 3, 2.5)))
    return {
        "name": "pad-handoff",
        "exterior": ext, "skin": 1.0, "openings": [mouth], "material": "tpu88a", "minMember": 1.0,
        "components": [
            {"id": "board", "shape": board},
            {"id": "flap", "shape": flap, "role": "seat"},
            {"id": "switch", "shape": switch, "role": "switch", "installedOn": "flap"}],
        "assembly": ["board", "flap"],
        "switch": {"unit": "gf", "trigger": 65, "travel": 0.25, "gap": 0.4,
                   "presses": [{"at": [0, 0], "max": 300, "min": 100}, {"at": [6, -6], "max": 400, "min": 100}]},
    }


def test_handoff_reads_the_cad():
    b = product()
    assert not lint(b, "handoff"), lint(b, "handoff")
    r = handoff(b)
    st, rep = r["study"], r["report"]
    assert not rep["lint"], rep["lint"]
    paths = rep["assembly"]["components"]
    # the board's far end sits on the floor past the opening: it slides
    # back off it (-x, 2 mm and a little) and then drops out
    ins = paths["board"]["insertFrom"]
    assert isinstance(ins, list) and ins[0]["toward"] == "-x" and 2.0 <= ins[0]["length"] <= 3.5 and ins[1] == "-z", ins
    # the flap, with the switch on it, closes from below
    assert paths["flap"]["insertFrom"] == "-z", paths["flap"]
    assert paths["flap"]["travelsWith"] == ["switch"]
    keep = {k["id"]: k for k in st["keepOut"]}
    assert keep["switch"]["insertFrom"] == "-z"
    # the plunger: 0.4 mm over the actuator's top (z 5), up into the skin
    pl = rep["plunger"]
    assert abs(pl["tip"][2] - 5.4) < 0.02 and abs(pl["actuatorRadius"] - 1.0) < 0.05, pl
    assert abs(pl["tip"][0]) < 0.05 and abs(pl["tip"][1]) < 0.05, pl
    plunger = [p for p in st["preserve"] if p["id"] == "plunger"][0]["shape"]
    assert plunger["p1"][2] > 9.0, plunger
    # it stands on its underside; the switch bears on the flap
    sup = st["supports"][0]["shape"]
    assert sup["max"][2] < 0.5 and sup["min"][2] < 0, sup
    assert st["switch"]["output"]["bearsOn"]["part"]["seat"]["min"][2] < 2.0 < \
        st["switch"]["output"]["bearsOn"]["part"]["seat"]["max"][2]
    assert [c["component"] for c in st["switch"]["clearance"]] == ["board"]
    assert st["skin"]["openings"][0]["inward"] == "+z"


def test_a_switch_on_a_board_bears_on_the_part_under_the_board():
    """The seat is the bearing part's own face under the switch, not the switch's foot: a board soldered under it left
    the seat of a smart button 1.2 mm over its back plate, touching nothing."""
    import manifold3d as m3d
    from loadpath.domain import build_domain
    from loadpath.spec import study_from_dict
    from loadpath.switch import _thin_skin, switch_from_study
    b = product()
    sw = m3d.Manifold.cube((4, 4, 2)).translate((-2, -2, 3.2)) + m3d.Manifold.cylinder(1.0, 1.0, 1.0, 32).translate((0, 0, 5.2))
    b["components"] = [c for c in b["components"] if c["id"] == "flap"] + [
        {"id": "pcb", "shape": _stl("pcb.stl", m3d.Manifold.cube((10, 10, 1.2)).translate((-5, -5, 2.0))), "installedOn": "flap"},
        {"id": "switch", "shape": _stl("switch-up.stl", sw), "role": "switch", "installedOn": "flap"}]
    b["assembly"] = ["flap"]
    r = handoff(b)
    part = r["study"]["switch"]["output"]["bearsOn"]["part"]
    assert part["seat"]["min"][2] < 2.0 < part["seat"]["max"][2] < 2.3, part["seat"]
    assert r["report"]["bearsThrough"] == ["pcb"]
    assert not any("of air between" in w for w in r["report"]["warnings"]), r["report"]["warnings"]
    st = study_from_dict(r["study"], _DIR)
    spec = switch_from_study(st, _thin_skin(st, build_domain(st, 1.0))[0])
    assert 0 < spec.base_compliance < 0.1, spec.base_info
    # lifted off the board, it says so
    b["components"][-1]["shape"] = _stl("switch-high.stl", sw.translate((0, 0, 0.8)))
    assert any("0.80 mm of air between it and flap" in w for w in handoff(b)["report"]["warnings"])


def test_a_board_on_posts_takes_the_push_to_the_posts():
    """A board on two posts with 1 mm of air under its middle: the seat is the posts' tops. On one post it hangs, and the air is said."""
    import manifold3d as m3d
    import trimesh
    flap = next(c for c in product()["components"] if c["id"] == "flap")
    lo, hi = trimesh.load(flap["shape"]).bounds
    for xs, air in (((-5, 4), False), ((4,), True)):
        plate = m3d.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))
        for x in xs:
            plate += m3d.Manifold.cube((1, 10, 1.1)).translate((x, -5, float(hi[2]) - 0.1))
        z = float(hi[2]) + 1.0
        sw = m3d.Manifold.cube((4, 4, 2)).translate((-2, -2, z + 1.2)) + m3d.Manifold.cylinder(1.0, 1.0, 1.0, 32).translate((0, 0, z + 3.2))
        b = product()
        b["components"] = [dict(flap, shape=_stl("posts.stl", plate)),
                           {"id": "pcb", "shape": _stl("pcb-up.stl", m3d.Manifold.cube((10, 10, 1.2)).translate((-5, -5, z))), "installedOn": "flap"},
                           {"id": "switch", "shape": _stl("switch-posts.stl", sw), "role": "switch", "installedOn": "flap"}]
        b["assembly"] = ["flap"]
        r = handoff(b)
        assert any("of air between" in w for w in r["report"]["warnings"]) == air, r["report"]["warnings"]
        seat = r["study"]["switch"]["output"]["bearsOn"]["part"]["seat"]
        assert (seat["min"][2] < z < seat["max"][2] and seat["max"][0] - seat["min"][0] > 9) != air, seat


def test_handoff_study_runs():
    """The study it writes is self-contained (meshes copied beside it) and
    builds: plunger, seat compliance and the clearance per component."""
    from loadpath.domain import build_domain
    from loadpath.spec import study_from_dict
    from loadpath.switch import _thin_skin, fire_forces, switch_from_study
    b = product()
    out = tempfile.mkdtemp()
    bp = os.path.join(_DIR, "brief.json")
    json.dump(b, open(bp, "w"))
    r = run_handoff(bp, out)
    doc = json.load(open(r["studyPath"]))
    assert all(k["shape"]["path"].startswith("cad/") for k in doc["keepOut"] if k["shape"]["type"] == "mesh")
    st = study_from_dict(doc, out)
    dom, floor = _thin_skin(st, build_domain(st, 1.0))
    spec = switch_from_study(st, dom)
    assert spec.base_compliance > 0 and spec.clearance_entries[0]["id"] == "board"
    x = np.maximum(np.maximum(dom.preserve.astype(float), floor), 1e-9)
    f = fire_forces(dom, st.elastic(design=True), spec, x, float(st.material.E))
    assert np.isfinite(f["forces"]).all() and (f["forces"] > 0).all()
    # no skin across the opening's inner end: cells over the flap at
    # z 2-3 are design space, not skin
    c = dom.mesh.elem_centers()
    over = (np.abs(c[:, 0]) < 6) & (np.abs(c[:, 1]) < 6) & (c[:, 2] > 2) & (c[:, 2] < 3)
    assert not (floor[over] > 0).any() and not dom.preserve[over].any()


def test_blocked_component_is_reported():
    """A part with no way in, even with two legs, is reported with what it
    hits, not given a path."""
    import manifold3d as m3d
    b = product()
    b["components"].append({"id": "trapped", "shape": _stl(
        "trapped.stl", m3d.Manifold.cube((6, 6, 1.5)).translate((6, -13, 6)))})
    b["assembly"] = ["board", "flap", "trapped"]
    b["maxSlide"] = 3.0
    r = handoff(b)
    t = r["report"]["assembly"]["components"]["trapped"]
    assert t["insertFrom"] is None and t["blocked"]["hits"], t
    assert any("trapped" in w for w in r["report"]["warnings"])


def test_a_board_leaves_its_port_the_way_that_touches_nothing(tmp_path):
    """A socket 0.5 mm into its port: 0.3 mm further out, then down through the 0.8 mm wall, passed on the tolerance (#250)."""
    import manifold3d as m3d
    import trimesh

    from loadpath.handoff import assembly_paths
    from loadpath.shapes import shape_from_spec
    cube = m3d.Manifold.cube
    wall = cube((40, 0.8, 16)).translate((-20, -0.8, -9)) - cube((10, 4, 4)).translate((-5, -2, -1))
    wall += cube((40, 0.8, 16)).translate((-20, 16, -9)) + cube((40, 17.6, 1)).translate((-20, -0.8, 6))      # closed behind and above
    for x in (-20, 19):
        wall += cube((1, 17.6, 16)).translate((x, -0.8, -9))
    board = cube((9, 3, 3)).translate((-4.5, -0.497, -0.5)) + cube((20, 12, 1.6)).translate((-10, 1.2, -1.5))
    for n, m in (("wall.stl", wall), ("board.stl", board)):
        trimesh.Trimesh(np.asarray(m.to_mesh().vert_properties)[:, :3], np.asarray(m.to_mesh().tri_verts)).export(tmp_path / n)
    w, b = (shape_from_spec({"type": "mesh", "path": n}, str(tmp_path)) for n in ("wall.stl", "board.stl"))
    got = assembly_paths([{"id": "board", "shape": b, "insertFrom": "-z"}], ["board"], [("skin", w)],
                         (np.array([-20.0, -0.8, -9.0]), np.array([20.0, 16.8, 7.0])), hint_exit=True)["board"]
    assert got["insertFrom"][0]["toward"] == "+y" and got["insertFrom"][1] == "-z", got
    assert got["insertFrom"][0]["length"] <= 1.3 and got["worstPenetration"] <= 0.05, got


def test_a_board_slides_as_far_as_its_opening_needs(tmp_path):
    """A watch's board caught its window's frame by 0.42 mm with 0.4 mm free beside it: 0.3 mm aside passed on the tolerance,
    0.5 mm is too far, and the frame was cut back for what was left."""
    import manifold3d as m3d
    import trimesh

    from loadpath.handoff import assembly_paths
    from loadpath.shapes import shape_from_spec
    cube = m3d.Manifold.cube
    case = cube((30, 20, 0.6)).translate((-15, -10, 0)) - cube((20, 14, 4)).translate((-10, -7, -1))      # the window's frame
    case += cube((30, 20, 0.6)).translate((-15, -10, -8)) + cube((3, 20, 7.8)).translate((9.4, -10, -7.8)).trim_by_plane((0, 0, -1), 1.0)
    for at, size in (((-15, -10, -8), (1, 20, 8)), ((-15, -10, -8), (30, 1, 8)), ((-15, 9, -8), (30, 1, 8))):
        case += cube(size).translate(at)
    board = cube((19.42, 12, 1.6)).translate((-10.42, -6, -4))
    for n, m in (("case.stl", case), ("board.stl", board)):
        trimesh.Trimesh(np.asarray(m.to_mesh().vert_properties)[:, :3], np.asarray(m.to_mesh().tri_verts)).export(tmp_path / n)
    w, b = (shape_from_spec({"type": "mesh", "path": n}, str(tmp_path)) for n in ("case.stl", "board.stl"))
    got = assembly_paths([{"id": "board", "shape": b, "insertFrom": "+z"}], ["board"], [("skin", w)],
                         (np.array([-15.0, -10.0, -8.0]), np.array([15.0, 10.0, 0.6])), hint_exit=True)["board"]
    assert got["insertFrom"][0]["toward"] == "+x" and got["insertFrom"][1] == "+z", got
    assert 0.35 < got["insertFrom"][0]["length"] < 0.5 and got["worstPenetration"] <= 0.06, got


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


def test_a_shape_of_several_bodies_keeps_them_all(tmp_path):
    """A side's air slots given as one opening came through the intake as its largest slot; two that overlap are joined,
    so the parity reading of inside does not turn their overlap into a hole."""
    import trimesh

    from loadpath.handoff import _shape_spec
    box = lambda x, s: trimesh.creation.box((s, s, s)).apply_translation([x, 0, 0])
    apart, joined = (trimesh.util.concatenate([box(0, 2.0), box(x, 1.0)]) for x in (5, 1))
    apart.export(tmp_path / "apart.stl")
    joined.export(tmp_path / "joined.stl")
    assert abs(trimesh.load(_shape_spec("apart.stl", str(tmp_path))["path"]).volume - 9.0) < 1e-6
    assert abs(trimesh.load(_shape_spec("joined.stl", str(tmp_path))["path"]).volume - 8.5) < 1e-6


def test_a_small_part_is_read_no_finer_than_matters(tmp_path):
    """A pendant's 3 mm magnet was read in cells of 0.009 mm, 0.28 GB of them, and the way in swept from it peaked at 1.7 GB."""
    import trimesh

    from loadpath import handoff
    from loadpath.shapes import Sweep

    def ball(r):
        trimesh.creation.icosphere(subdivisions=4, radius=r).export(tmp_path / f"{r}.stl")
        return handoff._fine_mesh_shape({"type": "mesh", "path": str(tmp_path / f"{r}.stl")}, None)
    assert [ball(r)._GRID_CELLS for r in (1.5, 20.0)] == [160, 320] and 239 <= ball(6.0)._GRID_CELLS <= 241
    small = ball(1.5)
    P = np.random.default_rng(0).uniform(-1.5, 1.5, (4000, 3))                         # the grid's own box; past it a distance is a bound
    assert np.abs(small.sdf(P) - (np.linalg.norm(P, axis=1) - 1.5)).max() < 0.5 * handoff._FINEST
    away = Sweep(small, [0, 0, 1], 30.0)
    away.sdf(P)
    assert small._grid[0].nbytes < 4e7 and away._grid[0].nbytes < 1.5e8
