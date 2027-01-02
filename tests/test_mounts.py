"""
# ci-group: fitting
What holds each part and closes the halves (loadpath/mounts.py, the seam and
the lip in loadpath/shells.py): beam formulas worked by hand, and a small
split box whose board and battery cannot move once the halves are on.

Run: `python3 -m pytest tests/test_mounts.py`
"""
import functools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadpath import mounts, shells  # noqa: E402
from loadpath.fits import HOLES  # noqa: E402


def _box(lo, hi):
    import manifold3d as m3d

    from loadpath.shapes import trimesh_from_manifold
    return trimesh_from_manifold(m3d.Manifold.cube([float(b - a) for a, b in zip(lo, hi)]).translate([float(v) for v in lo]))


def test_two_stations_bend_a_board_as_little_as_two_can():
    a, b = mounts.stations(100.0, 2)
    # w a^2 / 2 over the end = w (s^2 / 8 - a^2 / 2) between them
    s = b - a
    assert a + b == pytest.approx(100.0)
    assert a ** 2 / 2 == pytest.approx(s ** 2 / 8 - a ** 2 / 2, rel=1e-3)


def test_reactions_are_a_beams_and_only_push():
    up = [{"p": [0, 0, 0], "d": [0, 0, -1]}, {"p": [10, 0, 0], "d": [0, 0, -1]}]
    r = mounts.reactions(up, [0, 0, -8.0], [2.5, 0, 0])
    assert r["f"] == pytest.approx([6.0, 2.0], rel=1e-2) and r["left"] < 0.01
    # past the end of both supports nothing balances it
    assert mounts.reactions(up, [0, 0, -8.0], [15.0, 0, 0])["left"] > 0.05


def test_a_round_boards_ribs_do_not_wedge_it():
    """Four stops round a disc, two 1 degree off its middle: a small turn is a few newtons with friction, not hundreds."""
    way = [math.radians(a) for a in (0.0, 90.0, 180.0, 270.0)]
    ribs = [{"p": [10 * math.cos(a), 10 * math.sin(a), 0], "d": [math.cos(a + e), math.sin(a + e), 0]}
            for a, e in zip(way, (0.0175, 0.0, 0.0175, 0.0))]
    turn = [0, 0, 4.0]
    assert max(mounts.reactions(ribs, [0, 0, 0], [0, 0, 0], turn)["f"]) > 10
    r = mounts.reactions(ribs, [0, 0, 0], [0, 0, 0], turn, mu=0.2)
    assert max(r["f"]) < 1.0 and r["left"] < 0.02
    X = np.array([c["p"] for c in ribs], float)
    assert np.cross(X, r["push"]).sum(axis=0) == pytest.approx(turn, abs=0.1)
    assert np.abs(r["push"].sum(axis=0)).max() < 0.05


def test_play_is_the_chain_between_the_two_stops_shared():
    h = HOLES["sls"]
    dim = h["tol"] + h.get("tolPerMm", 0.0) * 40
    side = mounts.play(h, None, 0.2, 40.0)
    assert side["built"] == pytest.approx(math.hypot(dim, 0.2) / 2, abs=1e-3)
    # between two halves both halves' errors come in, all on one side
    over = mounts.play(h, None, 0.2, 40.0, halves=2, sides=1)
    assert over["built"] == pytest.approx(math.sqrt(2 * dim ** 2 + 0.04), abs=1e-3)
    # what the process adds to each face comes off the play too: half at each of two stops, all of it at the only one
    bias = shells.joint_tolerance(h, None, np.array([0, 0, 1.0]), 40.0)["bias"]
    assert bias > 0 and side["drawn"] - side["built"] == pytest.approx(bias / 2, abs=1e-3)
    assert over["drawn"] - over["built"] == pytest.approx(bias, abs=1e-3)


def test_a_parts_room_stands_as_far_off_as_its_stops(tmp_path):
    """The room is what a fillet beside a stop runs up to: drawn without the print's bias it came 0.09 mm nearer
    the puck's board than the stops, and took the play they were drawn with."""
    from loadpath.interiorfits import seat_play
    board = _box([-20, -14, 0], [20, 14, 1.6])
    fit = seat_play({"id": "board", "kind": "board"}, [40, 28, 1.6], "pa12", "sls")
    (tmp_path / "cad").mkdir()
    room = mounts.rooms([{"id": "board", "members": ["board"], "meshes": [board], "fit": fit}], "pa12", "sls", None, str(tmp_path))[0]
    stop = mounts.play(HOLES["sls"], None, 0.2, 40.0)
    assert stop["drawn"] > stop["built"]
    assert room["gap"] >= max(r["side"] for r in fit) + stop["drawn"] - stop["built"] - 2e-3
    assert fit[0]["worst"] is not None


def test_a_stop_that_crushes_passes_its_load_to_the_next():
    d = [0, 0, -1]
    three = [{"p": [x, 0, 0], "d": d} for x in (-10, 0, 10)]
    even = mounts.reactions(three, [0, 0, -9.0], [0, 0, 0])["f"]
    r = mounts.reactions(three, [0, 0, -9.0], [0, 0, 0], shy=[1, 10, 1])
    assert even == pytest.approx([3, 3, 3], rel=0.01)
    assert r["f"][1] < 0.1 and r["f"].sum() == pytest.approx(9.0, rel=0.01) and r["left"] < 0.01


def test_a_short_stop_backed_by_the_wall_is_checked_at_its_foot():
    """It does not bend, so only its bearing was checked: a dev board's 1 x 1 mm stop under 15 N passed at 5.6 and read 1.33
    on the delivered half, at its foot, where the layers part."""
    from types import SimpleNamespace as NS
    job = NS(sf=1.5, st={"inPlane": 47.0}, allow=lambda d: 18.0 / 1.5, mat=NS(E=2000.0))
    f = {"t": 1.0, "w": 1.0, "engage": 1.8, "H": 0.0, "D": 1.5, "e": 1.5, "seat": True, "n": np.array([0.0, -1.0])}
    at = {c["id"]: c for c in mounts._rib_checks(job, NS(up=np.array([0.0, 0, 1])), f, 0.0, 15.2)}
    assert at["stop-bearing"]["sf"] > 5 and at["stop-foot"]["sf"] == pytest.approx(1.33, abs=0.08) and not at["stop-foot"]["pass"]


def test_a_check_just_short_of_its_goal_is_not_met():
    """A watch's board stop at 1.498 read as 1.50: the sizing stopped there and the plan was refused for it."""
    from loadpath.joints import _row
    short, good = (_row("stop-bearing", 47.0 / sf, 47.0, target=1.5) for sf in (1.498, 1.5))
    assert short["sf"] == 1.5 and mounts._met(short) < 1.0 <= mounts._met(good)


def _held(lost=None, ports=(), top=-3.4, floor=-7.4, cuts=(), hole=None, bends=()):
    """A 50 x 34 x 18 mm box cut at mid height, 1.2 mm walls: a battery on
    the floor under a board, both into the base. `lost`: the height below
    which the seam takes the cover's features off. `ports`: its openings.
    `floor`, `top`: the battery's faces, over the box's floor at -7.8 and under the board's 0.
    `hole`: a box the exterior itself draws as open. `bends`: where a tooth bends the base."""
    from loadpath.shapes import MeshShape, manifold_from_trimesh, trimesh_from_manifold
    ext = _box([-25, -17, -9], [25, 17, 9])
    ext = MeshShape(ext if hole is None else trimesh_from_manifold(manifold_from_trimesh(ext) - manifold_from_trimesh(hole)))

    class Wall:
        def __init__(self, sg):
            self.sg = sg

        def sdf(self, p):
            d = ext.sdf(p)
            return np.maximum.reduce([d, -1.2 - d, self.sg * np.asarray(p, float).reshape(-1, 3)[:, 2]])
    up = [(np.array([0.0, 0.0, 1.0]), None)]
    parts = [mounts.Part("battery", _box([-10, -12, floor], [10, 12, top]), mass=0.02, legs=up, kind="battery"),
             mounts.Part("board", _box([-16, -11, 0], [16, 11, 1.6]), mass=0.01, legs=up, order=1, kind="board")]
    for p in parts:
        p.com = p.mesh.bounds.mean(axis=0)
    sh = [mounts.Shell("base", np.array([0, 0, 1.0]), Wall(1.0).sdf, home={"battery", "board"}, ports=list(ports), cuts=list(cuts), bends=list(bends)),
          mounts.Shell("cover", np.array([0, 0, -1.0]), Wall(-1.0).sdf, ports=list(ports), cuts=list(cuts),
                       keep=None if lost is None else lambda p: lost - np.asarray(p, float).reshape(-1, 3)[:, 2])]
    drop = {f: 300.0 for f in ("-x", "+x", "-y", "+y", "-z", "+z")}
    return parts, mounts.hold(ext, parts, sh, 1.2, "pa12", "sls", None, 1.0, 1.5, drop)


@pytest.fixture(scope="module")
def box():
    return _held()


def test_every_part_is_stopped_every_way_with_its_margin(box):
    _parts, r = box
    for pid, row in r["parts"].items():
        assert not row["open"], (pid, r["warnings"])
        assert not row["unbalanced"] and row["minSafety"] >= 1.5 - 1e-6, (pid, row)


def test_a_cell_close_under_a_board_is_taped_down_not_left_to_its_chips():
    _parts, r = _held(top=-0.6)
    up = r["parts"]["battery"]["stops"]["+z"]
    assert [q["by"] for q in up] == ["held:tape"], up
    # 0.02 kg at 300 g over the tape's own face
    tape = r["parts"]["battery"]["tape"]
    assert tape["on"] == "-z" and abs(tape["kPaPulled"] - 1000 * 0.02 * 9.81 * 300 / up[0]["area"]) < 1, tape


def test_a_cell_just_over_the_floor_stands_on_it_and_not_on_steps(box, tmp_path):
    import manifold3d as m3d
    under = m3d.Manifold.cube([19, 23, 0.5]).translate([-9.5, -11.5, -7.8])
    assert [q["by"] for q in box[1]["parts"]["battery"]["stops"]["-z"]] == ["seat", "held:tape"]
    r = _held(floor=-7.7)[1]
    stop = r["parts"]["battery"]["stops"]["-z"]
    assert [q["by"] for q in stop] == ["wall", "held:tape"] and abs(stop[0]["gap"] - 0.1) < 0.08, stop
    low = m3d.Manifold.batch_boolean(list(r["meshes"].values()), m3d.OpType.Add) ^ under
    assert low.volume() < 0.01 and not r["parts"]["battery"]["open"]
    # and its weight goes to that floor: on the step left out it met no material, and a watch's back was never sized
    study = {"loadCases": [{"name": "rest", "loads": [{"region": "mount-battery", "force": [0, 0, -0.2]}]}]}
    mounts.into_study(study, r, str(tmp_path), {"battery": "base", "board": "base"})
    rows = [q for q in study["loadCases"][0]["loads"] if q["force"][2] < -0.01]
    assert rows and all(q["region"] == "skin" and q["shape"]["min"][2] < -7.8 for q in rows), rows


def test_a_motor_over_a_board_with_no_room_for_a_hook_goes_on_tape():
    import trimesh
    from loadpath.shapes import MeshShape
    ext = MeshShape(_box([-25, -17, -9], [25, 17, 9]))
    top, down = 7.6, [(np.array([0.0, 0.0, -1.0]), None)]
    motor = trimesh.creation.cylinder(5.0, 2.7, transform=trimesh.transformations.translation_matrix([0, 0, top - 1.35]))
    parts = [mounts.Part("board", _box([-16, -11, 0], [16, 11, 1.6]), mass=0.01, legs=[(-down[0][0], None)], kind="board"),
             mounts.Part("motor", motor, mass=0.002, legs=down, order=1, kind="motor")]
    for p in parts:
        p.com = p.mesh.bounds.mean(axis=0)

    def wall(sg):
        return lambda p: np.maximum.reduce([(d := ext.sdf(p)), -1.2 - d, sg * np.asarray(p, float).reshape(-1, 3)[:, 2]])
    sh = [mounts.Shell("base", np.array([0, 0, 1.0]), wall(1.0), home={"board"}),
          mounts.Shell("cover", np.array([0, 0, -1.0]), wall(-1.0), home={"motor"})]
    r = mounts.hold(ext, parts, sh, 1.2, "pa12", "sls", None, 1.0, 1.5, {f: 300.0 for f in ("-x", "+x", "-y", "+y", "-z", "+z")})
    m = r["parts"]["motor"]
    assert not m["open"] and [q["by"] for q in m["stops"]["-z"]] == ["held:tape"], (m, r["warnings"])
    # 2 g at 300 g on a 10 mm disc
    assert m["tape"]["on"] == "+z" and abs(m["tape"]["kPaPulled"] - 1000 * 5.886 / 78.5) < 8, m["tape"]


def test_a_disc_with_a_cell_beside_it_is_taped_not_left_to_tip():
    """Its ribs stand on one side of its middle, the cell on the other: stopped every way, and it still tips (a pendant's
    motor swung 2.9 mm into its battery)."""
    import trimesh
    from loadpath.shapes import MeshShape
    ext = MeshShape(_box([-25, -17, -9], [25, 17, 9]))
    up, down = np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])
    turn = trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0])
    motor = trimesh.creation.cylinder(4.0, 2.7, transform=trimesh.transformations.translation_matrix([22.3, 0, 3.0]) @ turn)
    parts = [mounts.Part("cell", _box([-12, -10, -4], [20.6, 10, 4]), mass=0.02, legs=[(-down, None)], kind="battery"),
             mounts.Part("motor", motor, mass=0.001, legs=[(down, None)], order=1, kind="motor")]
    for p in parts:
        p.com = p.mesh.bounds.mean(axis=0)

    def wall(sg):
        return lambda p: np.maximum.reduce([(d := ext.sdf(p)), -1.2 - d, sg * np.asarray(p, float).reshape(-1, 3)[:, 2]])
    sh = [mounts.Shell("base", up, wall(1.0), home={"cell"}), mounts.Shell("cover", down, wall(-1.0), home={"motor"})]
    r = mounts.hold(ext, parts, sh, 1.2, "pa12", "sls", None, 0.8, 1.5, {f: 300.0 for f in ("-x", "+x", "-y", "+y", "-z", "+z")})
    m = r["parts"]["motor"]
    assert not m["open"] and not m["unbalanced"] and m["tape"]["on"] == "+x", (m, r["warnings"])
    assert not any("motor" in w and "break off" in w for w in r["warnings"]), r["warnings"]


def test_a_motor_leaning_on_a_rib_that_would_snap_off_is_taped_instead(monkeypatch):
    """A pendant's 0.4 g disc leaned on a 0.8 mm post that broke at 0.09 of the sideways knock, with no room for a stouter
    one: its tape holds it, and the post is not drawn."""
    import trimesh
    from loadpath.shapes import MeshShape
    ext = MeshShape(_box([-10, -10, -6], [10, 10, 6]))
    turn = trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0])
    disc = trimesh.creation.cylinder(4.0, 2.7, transform=trimesh.transformations.translation_matrix([7.3, 0, 0]) @ turn)
    motor = mounts.Part("motor", disc, mass=0.0004, legs=[(np.array([0.0, 0.0, -1.0]), None)], kind="motor")
    motor.com = disc.bounds.mean(axis=0)
    weak, brace = [], mounts._brace

    def snaps(job, view, part, f, others):
        row = brace(job, view, part, f, others)
        if f["kind"] == "rib" and (not weak or f is weak[0]):
            weak[:] = [f]
            return {**(row or {}), "sf": 0.09, "pass": False}
        return row
    monkeypatch.setattr(mounts, "_brace", snaps)
    sh = [mounts.Shell("base", np.array([0.0, 0.0, 1.0]), lambda p: np.maximum(d := ext.sdf(p), -1.2 - d), home={"motor"})]
    r = mounts.hold(ext, [motor], sh, 1.2, "pa12", "sls", None, 0.8, 1.5, {f: 300.0 for f in ("-x", "+x", "-y", "+y", "-z", "+z")})
    m = r["parts"]["motor"]
    assert weak and not any(f is weak[0] for f in r["features"])
    assert m["tape"]["on"] == "+x" and not m["open"] and not m["unbalanced"], (m, r["warnings"])
    assert not any("break off" in w for w in r["warnings"]), r["warnings"]


def test_the_drawn_ribs_let_nothing_out_and_touch_only_their_seats(box):
    from loadpath.retention import body_from_mesh, nudge_check
    from loadpath.shapes import manifold_from_trimesh, trimesh_from_manifold
    import manifold3d as m3d
    parts, r = box
    solid = m3d.Manifold.batch_boolean(list(r["meshes"].values()), m3d.OpType.Add)
    wall = manifold_from_trimesh(_box([-25, -17, -9], [25, 17, 9])) - manifold_from_trimesh(
        _box([-23.8, -15.8, -7.8], [23.8, 15.8, 7.8])) - manifold_from_trimesh(
            _box([-2, -2, 7], [2, 2, 10]))                  # (a hole, so the shell is one surface)
    for p in parts:
        assert (solid ^ manifold_from_trimesh(p.mesh)).volume() < 0.05, p.id
    shell = body_from_mesh("shell", trimesh_from_manifold(wall + solid))
    got = nudge_check([shell] + [body_from_mesh(p.id, p.mesh) for p in parts], {"shell": "screw"}, directions=26, axes=6)
    assert got["bodies"]["board"]["ok"], got["bodies"]["board"]
    # the battery's only way is up, where the report asks for tape under it
    assert r["parts"]["battery"]["stops"]["+z"][0]["by"] == "held:tape"
    assert not got["bodies"]["battery"]["freeRotationAxes"]
    assert all(d[2] > 0.9 for d in got["bodies"]["battery"]["freeDirections"])


def test_joints_at_one_end_open_like_a_lid():
    study = {"goal": {"safetyFactor": 1.5}}
    rim = np.array([[x, y, 0.0] for x in (-40, 0, 40) for y in (-20, 20)])
    seam = {"force": 100.0, "at": [0, 0, 5.0], "basis": ""}
    n = np.array([0, 0, 1.0])
    two = shells._seam_row(seam, [[-40, 0, 0], [40, 0, 0]], [100.0, 100.0], n, rim, study)
    assert two["ok"] and two["most"] == pytest.approx(50.0, rel=0.02) and two["safetyFactor"] == pytest.approx(2.0, rel=0.02)
    # one joint pulls at 40 mm against the rim behind it only
    assert not shells._seam_row(seam, [[-40, 0, 0]], [100.0], n, rim, study)["ok"]


def test_a_lip_over_a_flat_back_stays_a_wall(tmp_path):
    """A 12 mm thick watch cut 3 mm above its back: the lip is `w` thick,
    not a shelf along the back (#174); and an open mesh stops by name."""
    from loadpath.shapes import MeshShape
    ext = MeshShape(_box([-18, -24, -6], [18, 24, 6]))
    C = shells._Cut([0, 0, 1.0], -3.0, axis=(2, 1), at=-3.0)
    study = {"material": "pa12", "goal": {"safetyFactor": 1.5}}
    grid = functools.lru_cache(maxsize=None)(lambda h: shells._lip_grid(ext, C, 1.0, 0.4, h))

    def sized(force):
        def drawn(w, h, room=False):
            m = shells._lip_mesh(ext, C, 1.0, 0.4, w, h, 1.5, [], room, grid=grid(h))
            return m, 0, float(m.volume)
        by = dict(C=C, t=1.0, c=0.4, grid=grid, seam={"force": force, "at": [0, 0, -4.5]}, study=study, pkind="sls", bars=[], goal=1.5)
        s, m, room, _n, _full = shells._lip_size({}, drawn, 1.0, 0.4, by)
        return s, shells._lip_read(m, room, s["width"], s["height"], **by)[1]["safetyFactor"]
    s, sf = sized(45.0)
    assert s["width"] == 1.0 and sf >= 1.5
    # twenty times the load bends that, so it is thicker
    thick, sf = sized(900.0)
    assert thick["width"] > 1.2 and sf == pytest.approx(1.5, rel=0.1)
    m = shells._lip_mesh(ext, C, 1.0, 0.4, s["width"], s["height"], 1.5, [], room=False, step=0.25)
    ring = (2 * (36 - 2.8) + 2 * (48 - 2.8) - 4 * 1.0) * 1.0
    area = m.section(plane_origin=[0, 0, -2.5], plane_normal=[0, 0, 1]).to_2D()[0].area
    assert area == pytest.approx(ring, rel=0.05)
    torn = m.copy()
    torn.update_faces(np.arange(len(m.faces)) > 0)
    with pytest.raises(ValueError, match="the lip"):
        shells._write_closed(torn, str(tmp_path / "lip.stl"), "the lip")


def test_a_lip_that_touches_itself_at_an_edge_reads_back_closed(tmp_path):
    """Two blocks of one solid meet along an edge: sound in double precision, four faces on an edge once a file rounds them."""
    a, b = _box([0, 0, 0], [2, 2, 2]), _box([2 + 1e-7, 2 + 1e-7, 0], [4, 4, 2])
    foot = _box([0, 0, -1], [4, 4, 0.5])
    import trimesh
    m = trimesh.boolean.union([a, b, foot], engine="manifold")
    assert not trimesh.Trimesh(np.asarray(m.vertices, np.float32), m.faces, process=True).is_watertight
    shells._write_closed(m, str(tmp_path / "lip.stl"), "the lip")
    back = trimesh.load(tmp_path / "lip.stl")
    assert back.is_watertight and back.volume == pytest.approx(m.volume, abs=0.05)


@pytest.mark.parametrize("size", [(1.2, 6.0), (1.2, 1.4)])
def test_a_rib_thinner_than_a_cell_is_still_there_on_the_grid(size):
    """Its middle on a cell boundary, a rib fills two cells by under a half
    each (a post, four): the grid dropped it, and its load had nowhere to go."""
    from types import SimpleNamespace

    from loadpath.domain import _thin_drawn
    from loadpath.shapes import shape_from_spec
    h, dims = 2.0, np.array([10, 10, 8])
    c = (np.stack(np.meshgrid(*[np.arange(d) for d in dims], indexing="ij"), -1).reshape(-1, 3) + 0.5) * h
    w, d = size
    rib = SimpleNamespace(id="mount-x", shape=shape_from_spec(
        {"type": "box", "min": [10 - w / 2, 10 - d / 2, 0], "max": [10 + w / 2, 10 + d / 2, 16]}))
    got = _thin_drawn([rib], np.zeros(len(c), bool), np.zeros(len(c)), c, dims, h).reshape(dims)
    assert got.any(axis=(0, 1)).all()                      # at every height
    assert got.sum() <= 0.5 * (4 if d > h else 2) * 2 * 8 + 1  # and no more than half the cells it touches


def test_a_press_rib_stops_short_of_what_the_seam_takes_off(box):
    """A watch's board under its display: the seam cut 0.3 mm off the tip of
    each rib pressing on it, and nothing the report counted on was there."""
    def tip(r):
        return min(m.bounding_box()[2] for k, m in r["meshes"].items() if set(k) == {"board", "cover"})
    free = tip(box[1])
    parts, r = _held(free + 0.1)
    assert [x["by"] for x in r["parts"]["board"]["stops"]["+z"]] == ["press"], r["warnings"]
    assert free + 0.1 <= tip(r) + 0.05 and r["parts"]["board"]["minSafety"] >= 1.5 - 1e-6
    # past twice the gap it would only rattle: clips in the base hold it instead
    r = _held(free + 5.0)[1]
    assert [x["by"] for x in r["parts"]["board"]["stops"]["+z"]] == ["clip"], r["warnings"]


def test_ribs_stand_clear_of_the_ports_and_the_board_still_sits():
    """Air slots along both long walls of a room sensor: the only seats are beside them."""
    from loadpath.shapes import MeshShape, manifold_from_trimesh
    slots = [_box([-11, s * 16.5 - 2.2, -6], [11, s * 16.5 + 2.2, 6]) for s in (-1, 1)]
    _parts, r = _held(ports=[MeshShape(m) for m in slots])
    assert not r["parts"]["board"]["open"] and r["parts"]["board"]["minSafety"] >= 1.5 - 1e-6, r["warnings"]
    for k, m in r["meshes"].items():
        assert all((m ^ manifold_from_trimesh(q)).volume() < 0.05 for q in slots), k


def test_nothing_is_drawn_where_a_plugs_slot_is_cut():
    """A dev board's posts stood in its USB slot, which a part fills and so is no port, and were cut off their roof."""
    from loadpath.shapes import MeshShape, manifold_from_trimesh
    slot = _box([-16, -18, -2], [-6, -9.2, 7])
    free, (_parts, r) = _held()[1], _held(cuts=[MeshShape(slot)])
    assert any((m ^ manifold_from_trimesh(slot)).volume() > 1.0 for m in free["meshes"].values())
    assert all((m ^ manifold_from_trimesh(slot)).volume() < 0.05 for m in r["meshes"].values())
    assert not r["parts"]["board"]["open"] and not r["parts"]["board"]["unbalanced"], r["warnings"]


def test_no_stop_stands_behind_a_hole_the_exterior_draws():
    """Three stops of a Raspberry Pi stood behind its network and USB holes, less than a wall from its edge: there the room
    read as wall, and the cut took them away."""
    from loadpath.shapes import MeshShape, manifold_from_trimesh
    drawn, cut = _box([-16, -18, -2], [16, -12.3, 7]), _box([-16, -18, -2], [16, -11.05, 7])
    _parts, r = _held(hole=drawn, ports=[MeshShape(cut)])
    gone = manifold_from_trimesh(cut)
    stops = [c for f in r["features"] if f["part"] == "board" for c in f["contacts"] if c["what"] != "press"]
    assert stops and not any((gone ^ manifold_from_trimesh(_box(c["p"] - 0.3, c["p"] + 0.3))).volume() > 1e-3 for c in stops)


def test_a_stop_stands_beside_the_air_slots_not_on_the_bar_between_two():
    """2 mm bars between slots: a room sensor's plug pushed its board's stops through them."""
    from types import SimpleNamespace as N

    from loadpath.shapes import MeshShape
    slots = [MeshShape(_box([x, 9, -4], [x + 2, 13, 4])) for x in (0, 4, 8)]
    ext, wall = (lambda p: p[:, 1] - 12.0), (lambda p: np.maximum(p[:, 1] - 12.0, 10.8 - p[:, 1]))
    view = N(job=N(skin=1.2, space=N(ext=ext)), solid=wall, read=lambda fn, p: fn(p), world=lambda p: p, shell=N(ports=slots, bends=[]))
    stop = {"p": np.array([3.0, 10.0]), "n": np.array([0.0, 1.0]), "gap": {"drawn": 0.2}, "H": 0.0, "sa": 0.0, "stop": 1.0, "t": 1.0}
    assert not mounts._firm(view, stop)
    assert mounts._firm(view, {**stop, "p": np.array([12.0, 10.0])}) and not mounts._firm(view, {**stop, "p": np.array([11.0, 10.0])})
    assert mounts._firm(view, {**stop, "H": 5.0})      # it stands on the floor
    assert mounts._firm(view, {**stop, "engage": 0.0})  # a step alone pushes no wall: a desk hub's port had one on one side only


def test_a_stop_stands_off_the_wall_a_tooth_bends_where_another_place_will_do(box):
    """A pocket case's base strained 2.0% of 1.8 across its layers at the foot of a board stop 6.5 mm from one of its snaps' teeth,
    and 1.4% with the stop 10.6 mm off."""
    tooth, reach = np.array([-23.8, 7.0, -1.0]), 9.0

    def near(got):
        return [f for f in got["features"] if f["shell"] == "base" and np.linalg.norm(f["p"] - tooth[:2]) < reach]
    assert [f["part"] for f in near(box[1])] == ["board"]
    got = _held(bends=[(tooth, reach)])[1]
    assert not near(got) and len(got["features"]) == len(box[1]["features"])
    for p in ("board", "battery"):
        assert got["parts"][p]["open"] == box[1]["parts"][p]["open"] and not got["parts"][p]["unbalanced"]
        assert got["parts"][p]["minSafety"] >= 1.5
    # all the wall bends: as it was
    same = _held(bends=[(np.array([x, y, -1.0]), 40.0) for x in (-24, 24) for y in (-16, 16)])[1]
    assert [f["id"] for f in same["features"]] == [f["id"] for f in box[1]["features"]]
    assert all(np.allclose(f["p"], g["p"]) for f, g in zip(same["features"], box[1]["features"]))


def test_a_post_under_a_shoulder_of_the_wall_leaves_no_slot_behind_it():
    """The product 1 mm narrower just under the seam: a post's outer edge met the wall there and its inner edge the floor
    9 mm below, so it was taken to stand free, with a slot behind it."""
    import manifold3d as m3d

    from loadpath.shapes import MeshShape, trimesh_from_manifold

    def block(r, a, b):
        return m3d.Manifold.cube([2 * r, 2 * r, b - a]).translate([-r, -r, a])
    ext = MeshShape(trimesh_from_manifold(block(20, -12, -2.5) + block(19, -3, 0) + block(20, -0.5, 12)))
    halves = [mounts.Shell(k, np.array([0, 0, s]), lambda p, s=s: np.maximum.reduce(
        [ext.sdf(p), -1.2 - ext.sdf(p), s * np.asarray(p, float).reshape(-1, 3)[:, 2]]), home=h)
        for k, s, h in (("base", 1.0, set()), ("cover", -1.0, {"board"}))]
    board = mounts.Part("board", _box([-18.4, -18.4, 0], [18.4, 18.4, 1.6]), mass=0.01, kind="board")
    r = mounts.hold(ext, [board], halves, 1.2, "pa12", "mjf", None, 1.0, 1.5)
    posts = [f for f in r["features"] if f["kind"] == "press"]
    assert posts and all(f["tie"] and f["tie"]["from"] < -10 and f["tie"]["to"] > -1 for f in posts), [f["tie"] for f in posts]


def test_a_press_rib_held_by_the_wall_outlasts_one_standing_free():
    job = type("J", (), {"st": {"inPlane": 48.0}, "sf": 1.5, "mat": type("M", (), {"E": 1700.0, "nu": 0.39})()})()
    f = {"t": 1.0, "w": 3.0, "H": 25.0, "s": 25.5, "gap": {"drawn": 0.5}, "tie": None}
    free = mounts._press_checks(job, None, f, 10.0)[1]
    assert free["sf"] == pytest.approx(math.pi ** 2 * 1700 * 3 / 12 / (4 * 25 ** 2) / 10, abs=0.006)
    held = mounts._press_checks(job, None, {**f, "tie": {"from": 0.0, "to": 24.0, "wall": 1.0}}, 10.0)[1]
    # a flange held along one side, k = 0.425, 4 mm wide and 1 mm thick
    assert held["sf"] == pytest.approx(0.425 * math.pi ** 2 * 1700 / 12 / (1 - 0.39 ** 2) / 16 * 3 / 10, rel=1e-2)


def test_a_loaded_rib_tip_the_grid_lost_is_joined_back():
    from types import SimpleNamespace

    from loadpath.domain import _reach_tips
    from loadpath.shapes import shape_from_spec
    h, dims = 2.0, np.array([8, 8, 8])
    c = (np.stack(np.meshgrid(*[np.arange(d) for d in dims], indexing="ij"), -1).reshape(-1, 3) + 0.5) * h
    box = lambda lo, hi: shape_from_spec({"type": "box", "min": lo, "max": hi})  # noqa: E731
    kept = ((c[:, 0] < 4) & (c[:, 1] > 6) & (c[:, 1] < 8) & (c[:, 2] > 6) & (c[:, 2] < 8))
    rib = box([0, 6.8, 6.2], [11, 8.4, 7.6])
    ld = SimpleNamespace(region="mount-x", shape=box([10.5, 6.8, 6.2], [11.1, 8.4, 7.6]))
    got = _reach_tips([ld], {"mount-x": rib}, kept, np.zeros(len(c)), c, dims, h).reshape(dims)
    assert got[:6, 3, 3].all() and got.sum() == 6
    # a keep-out across the rib leaves the tip loose, and the study says so instead
    cut = ((c[:, 0] > 6) & (c[:, 0] < 8)).astype(float)
    assert _reach_tips([ld], {"mount-x": rib}, kept, cut, c, dims, h).sum() == kept.sum()


def test_a_glued_part_hangs_from_its_whole_patch(tmp_path):
    """A light pad glued under a roof: its load goes into the wall over the patch, not as a couple on two ribs' tips."""
    from loadpath.shapes import MeshShape
    ext = MeshShape(_box([-15, -15, -8], [15, 15, 8]))
    halves = [mounts.Shell(k, np.array([0, 0, s]), lambda p, s=s: np.maximum.reduce(
        [ext.sdf(p), -1.0 - ext.sdf(p), s * np.asarray(p, float).reshape(-1, 3)[:, 2]]), home=h)
        for k, s, h in (("base", 1.0, set()), ("cover", -1.0, {"pad"}))]
    pad = mounts.Part("pad", _box([-7, -7, 5.5], [7, 7, 6.9]), mass=0.0003, held="glue", com=np.array([0, 0, 6.2]),
                      legs=[(np.array([0.0, 0.0, -1.0]), None)], order=0, kind="board")
    job = mounts._Job(ext, [pad], halves, 1.0, "pa12", "mjf", None, 0.8, 1.5)
    got = mounts._bond(job, pad, halves[1])
    assert got["d"].tolist() == [0, 0, 1] and got["gap"] <= 0.2 and got["area"] == pytest.approx(196, rel=0.1)
    r = mounts.hold(ext, [pad], halves, 1.0, "pa12", "mjf", None, 0.8, 1.5, {f: 500.0 for f in ("-x", "+x", "-z", "+z")})
    pushes = mounts.reactions([c for _, c in pad.contacts], [0, 0, -1.5], pad.com)
    assert not r["parts"]["pad"]["open"] and pushes["left"] < 0.05 and max(pushes["f"]) < 1.5
    # and a push that rounds to nothing (0.3 g, a drop's spin) is no load: a study refuses one of no force
    for f in ([1.5, 0, 0], [0.0011, 0, 0]):
        study = {"loadCases": [{"name": "drop", "loads": [{"region": "mount-pad", "force": f}]}]}
        mounts.into_study(study, r, str(tmp_path), {"pad": "cover"})
        rows = study["loadCases"][0]["loads"]
        assert all(np.any(x["force"]) for x in rows) and (f[0] < 1 or rows), rows


def _posted(parts, half=20.0, tall=12.0):
    from loadpath.shapes import MeshShape
    ext = MeshShape(_box([-half, -half, -tall], [half, half, tall]))
    halves = [mounts.Shell(k, np.array([0, 0, s]), lambda p, s=s: np.maximum.reduce(
        [ext.sdf(p), -1.2 - ext.sdf(p), s * np.asarray(p, float).reshape(-1, 3)[:, 2]]), home=h)
        for k, s, h in (("base", 1.0, {p.id for p in parts}), ("cover", -1.0, set()))]
    return ext, mounts.hold(ext, parts, halves, 1.2, "pa12", "mjf", None, 1.2, 1.5)


def test_what_stands_free_takes_a_sideways_push():
    """A board 10 mm over the floor: its ribs and the pegs that hold it down are posts, and none may snap at 10 N."""
    board = mounts.Part("board", _box([-14, -14, -1], [14, 14, 0.6]), mass=0.004, kind="board")
    _ext, r = _posted([board], half=22.0)          # (past the reach of a tie to the side wall)
    side = [f for f in r["features"] if f.get("side")]
    assert {f["kind"] for f in side} == {"rib", "press"} and all(f["side"]["pass"] for f in side)
    f = next(f for f in r["features"] if f["kind"] == "press")
    f = {k: v for k, v in f.items() if k not in ("round", "arms", "wall")}            # (as it was before it was made a round boss)
    a, b, foot, tip = mounts._side_section(f)
    strong = r["job"].allow(np.array([0, 0, 1.0])) * 1.5
    worst = 10 * (tip - foot) * (6 / (f["t"] ** 2 * (b - a)) ** 1) * math.hypot(1, f["t"] / (b - a)) / strong
    assert mounts._side_use(r["job"], r["job"].views["cover"], f, {}) == pytest.approx(worst, rel=0.02)
    assert all(len(f["solid"].decompose()) == 1 for f in side)


def test_two_posts_far_from_the_wall_are_one_stop_and_a_press_there_is_a_round_boss():
    """A board's end 17 mm short of the wall: two stepped posts stood free there, and pegs with arms like a cross over them."""
    board = mounts.Part("board", _box([-14, -9, -1], [3, 9, 0.6]), mass=0.004, kind="board")
    _ext, r = _posted([board])
    end = [f for f in r["features"] if f["contacts"][0]["p"][0] > 2]
    ribs, pegs = ([f for f in end if f["kind"] == k] for k in ("rib", "press"))
    assert len(ribs) == 2 and all(f["joined"] and f["side"]["pass"] and not f.get("arms") and len(f["solid"].decompose()) == 1 for f in ribs)
    both = ribs[0]["solid"] + ribs[1]["solid"]
    lo, hi = np.array(both.bounding_box()).reshape(2, 3)
    top = both.trim_by_plane([0, 0, 1], float(hi[2]) - 0.3)                # its stop runs on from one to the other
    assert len(both.decompose()) == 1 and len(top.decompose()) == 1 and np.ptp(np.array(top.bounding_box()).reshape(2, 3)[:, 1]) > 9
    assert pegs and all(f["round"] and f["side"]["pass"] and not f.get("arms") for f in pegs)
    for f in pegs:
        d, lo, hi = f["round"], *np.array(f["solid"].bounding_box()).reshape(2, 3)
        assert np.allclose((hi - lo)[:2], d, atol=0.02) and f["solid"].volume() == pytest.approx(math.pi * d * d / 4 * (hi - lo)[2], rel=0.01)
        assert min(abs(lo[0] - 1.5), abs(hi[0] - 1.5)) < 0.02              # no further under the board than a press reaches


def test_a_weak_stop_is_made_broad_before_its_edge_gets_another():
    """In soft plastic a 24 mm board stood in a comb: five ribs a wall thick on each long side."""
    from loadpath.shapes import MeshShape
    ext = MeshShape(_box([-15, -15, -5], [15, 15, 5]))
    halves = [mounts.Shell(k, np.array([0, 0, s]), lambda p, s=s: np.maximum.reduce(
        [ext.sdf(p), -1.5 - ext.sdf(p), s * np.asarray(p, float).reshape(-1, 3)[:, 2] - 1.0]), home=h)
        for k, s, h in (("base", 1.0, {"board"}), ("cover", -1.0, set()))]
    board = mounts.Part("board", _box([-12, -12, -2], [12, 12, -0.4]), mass=0.016, kind="board")
    r = mounts.hold(ext, [board], halves, 1.5, "tpu", "sls", None, 1.0, 1.5, {f: 400.0 for f in ("-x", "+x", "-y", "+y", "-z", "+z")})
    ribs = [f for f in r["features"] if f["kind"] == "rib"]
    assert len(ribs) == 8 and max(f["t"] for f in ribs) > 1.2 and all(c["pass"] for f in ribs for c in f["checks"])


def test_a_stop_gets_no_thicker_than_a_sintered_wall_but_as_long_as_its_edge():
    job = type("J", (), {"process": "sls", "t": 1.0})()
    edge = {"kind": "edge", "L": 24.0}
    assert mounts._broadest(job, {"w": 2.0, "ed": edge}) == 24.0                          # a stop 2 mm deep: a wall along the board
    assert mounts._broadest(job, {"w": 6.0, "ed": edge}) == mounts.THICK == 3.0           # a rib 6 mm deep: no thicker than 3
    assert mounts._broadest(job, {"w": 2.0, "ed": {"kind": "round", "L": 60.0}}) == 3.0   # a straight stop meets a ring in one place
    f = {"p": None, "n": None, "w": 2.9, "t": 8.0, "seat": False, "low": False}
    assert mounts._resized(job, None, None, f, 3.3, 8.0) is None
    job.process = "moulding"
    assert mounts._broadest(job, {"w": 2.0, "ed": edge}) == 3.0


def test_a_stop_past_the_seam_steps_back_exactly_where_the_seam_ends_it():
    """Looked for 0.1 mm apart its back stood 0.04 mm under the parting face, and a crumb 0.1 mm high was left over it."""
    keep = lambda p: np.minimum(p[:, 2] - 0.72, p[:, 0] - 1.33)              # past the cut and under the other half's wall
    shell = type("S", (), {"keep": staticmethod(keep)})()
    job = type("J", (), {"skin": 1.2, "space": type("E", (), {"ext": None})()})()
    view = type("V", (), {"shell": shell, "job": job, "s0": -9.0, "solid": None, "world": staticmethod(lambda q: q),
                          "read": staticmethod(lambda vol, q: np.full(len(q), 5.0 if vol == "parts" else -5.0))})()
    view.solid = "parts"                                                     # (no wall, and no part, near it)
    r = np.array([0.0, 0.3, 0.55, 0.8, 1.05, 1.3, 1.55, 1.8])
    xy = np.column_stack([r, np.zeros(8)])
    rs, at, hi = mounts._stepped_back(view, xy, np.full(8, 1.08), np.array([0.0, 1.2]), "parts", r > 0.1, r)
    assert len(rs) == len(at) == len(hi) == 10 and np.allclose(at[:, 0], rs)
    assert np.allclose(hi[rs < 1.32], 1.08) and np.allclose(hi[rs > 1.34], 0.72, atol=1e-5)
    step = np.nonzero(np.diff(hi) < -0.01)[0]
    assert len(step) == 1 and rs[step[0]] == rs[step[0] + 1] == pytest.approx(1.33, abs=1e-5)
    assert (keep(np.column_stack([at, hi])) <= 1e-5).all()                   # nothing left for the cut to shave off


def test_a_press_runs_to_the_wall_under_one_top():
    """Over the other half's stop the wall could hold a press only lower down: a notch in its end. Beside that stop it is one line."""
    _ext, r = _posted([mounts.Part("board", _box([-15.6, -15.6, 0], [15.6, 15.6, 1.6]), mass=0.01, kind="board")])
    tied = [f for f in r["features"] if f["kind"] == "press" and f["tie"]]
    assert tied and all(f["tie"]["to"] == pytest.approx(f["s"] - f["gap"]["drawn"], abs=0.01) for f in tied)


def test_a_cells_ribs_stand_in_line_with_its_boards():
    """At a puck's corners the cell's stops and its board's stood in two planes, 1.6 and 6 mm apart; in one, a plate does both."""
    _parts, r = _held()
    ribs = [f for f in r["features"] if f["kind"] == "rib" and f["shell"] == "base"]
    board, cell = ([f for f in ribs if f["part"] == q] for q in ("board", "battery"))
    assert len(board) >= 4 and len(cell) >= 4
    tan = lambda f: float(f["p"] @ [-f["n"][1], f["n"][0]])   # noqa: E731
    beside = [(b, c) for b in board for c in cell if b["n"] @ c["n"] > 0.99 and abs(tan(b) - tan(c)) < 1.5 * (b["t"] + c["t"])]
    assert beside and all(abs(tan(b) - tan(c)) < 0.05 for b, c in beside), [(tan(b), tan(c)) for b, c in beside]


def test_a_stop_ends_under_what_rides_on_the_part_past_its_edge():
    """Two plates of a desk computer's cover ended flush on the board that rides on its Raspberry Pi, read on too coarse a grid."""
    import manifold3d as m3
    board = mounts.Part("board", _box([-14, -10, -1], [14, 10, 0.6]), mass=0.004, kind="board", riders=[_box([-10, 9.5, 0.9], [10, 16, 2.5])])
    _ext, r = _posted([board], half=26.0)
    over = m3.Manifold.cube((20, 6.5, 1.6)).translate((-10, 9.5, 0.9))
    past = [f for f in r["features"] if f["kind"] == "rib" and f["solid"].bounding_box()[4] > 10.3 and abs(f["p"][0]) < 10]
    room = r["job"].gap(r["job"].parts["board"], np.array([0, 0, 1.0]), 1.6, halves=2, sides=1)["drawn"]
    assert past and all(f["solid"].min_gap(over, 2.0) > room - 0.05 for f in past if f["shell"] == "base"), [f["solid"].min_gap(over, 2.0) for f in past]


def test_a_post_close_to_the_wall_runs_into_it_with_no_slot_behind():
    """Four ribs beside a Raspberry Pi had side arms 1.4 mm in front of the wall, and the fillets half filled the slot. The wall
    is the plate across them; without it these stood free, thicker and at 1.07."""
    _ext, r = _posted([mounts.Part("board", _box([-15.6, -15.6, 0], [15.6, 15.6, 1.6]), mass=0.01, kind="board")])
    ribs = [f for f in r["features"] if f["kind"] == "rib"]
    assert ribs and all(set(f["arms"]) == {"out"} and f["arms"]["out"] >= f["wall"]["gap"] and f["side"]["sf"] > 2 for f in ribs)
    # met below its tip, the wall helps from there down: a push read above that sees the post alone
    f, job = ribs[0], r["job"]
    held, free = (mounts._side_use(job, job.views["base"], {**f, "wall": w}, {"out": f["arms"]["out"]}) for w in (f["wall"], None))
    assert held < 0.5 * free


def test_a_part_near_one_wall_has_its_play_at_the_other_side():
    """0.1 mm off the far wall, as a Raspberry Pi in its maker's case: the stop across from it leaves what that side does not."""
    free, near = (_posted([mounts.Part("board", _box([-14, -14 + d, 0], [14, 14 + d, 1.6]), mass=0.01, kind="board")])[1]
                  for d in (0.0, 4.7))                                        # the wall is at 18.8
    gap = lambda r, s: [f["gap"]["drawn"] for f in r["features"] if f["kind"] == "rib" and f["n"] @ [0, s] > 0.9]   # noqa: E731
    each = gap(free, 1)[0]
    assert gap(near, -1) == pytest.approx([2 * each - 0.1] * len(gap(near, -1)), abs=0.06) and gap(near, -1)


def test_a_board_has_its_play_beside_its_solder_pins():
    """A ledge ran right up to a row of pins under the board: a Raspberry Pi had no play from side to side."""
    from loadpath.shapes import manifold_from_trimesh, trimesh_from_manifold
    import manifold3d as m3d
    pins = manifold_from_trimesh(_box([-13, -10, -2.5], [13, 10, 0]))        # 1 mm in from two edges
    mesh = trimesh_from_manifold(manifold_from_trimesh(_box([-14, -14, -1], [14, 14, 0.6])) + pins)
    _ext, r = _posted([mounts.Part("board", mesh, mass=0.004, kind="board")])
    solid = m3d.Manifold.batch_boolean(list(r["meshes"].values()), m3d.OpType.Add)
    ribs = [f for f in r["features"] if f["kind"] == "rib"]
    assert not r["parts"]["board"]["open"] and all(not (f.get("arms") or {}).get("in") for f in ribs)
    move = 0.9 * min(f["gap"]["drawn"] for f in ribs)
    for d in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]):
        there = manifold_from_trimesh(mesh).translate([move * v for v in d])
        assert (solid ^ there).volume() < 0.01, d


@pytest.mark.parametrize("broken, dropped", [(1, True), (9, False)])
def test_a_peg_that_would_snap_off_is_left_out_where_the_others_hold(monkeypatch, broken, dropped):
    """A Raspberry Pi's fifth peg broke at 0.06 of the knock, and four that take it held the board. With no other to do its
    work a weak one stays, and the plan says so."""
    board = mounts.Part("board", _box([-14, -14, -1], [14, 14, 0.6]), mass=0.004, kind="board")
    brace, weak = mounts._brace, []

    def snaps(job, view, part, f, *a, **k):
        row = brace(job, view, part, f, *a, **k)
        if row and f["kind"] == "press" and len(weak) < broken:
            weak.append(f["at_s"] if "at_s" in f else 0)
            return {**row, "sf": 0.06, "pass": False}
        return row
    monkeypatch.setattr(mounts, "_brace", snaps)
    monkeypatch.setattr(mounts, "_stands", lambda *_a: True)             # (count the pegs drawn, not the places tried)
    monkeypatch.setattr(mounts, "_boss", lambda *a, **k: None)           # (no room for a round one)
    _ext, r = _posted([board], half=22.0)
    m = r["parts"]["board"]
    left = [f for f in r["features"] if f["kind"] == "press"]
    assert len(weak) >= 1 and all(f["side"]["pass"] for f in left if f.get("side")) == dropped
    assert left and not m["open"] and not m["unbalanced"] and any("break off" in w for w in r["warnings"]) != dropped
    assert m["stops"]["+z"][0]["count"] == len(left)


@pytest.mark.parametrize("kind, dropped", [("module", True), ("battery", False)])
def test_weak_posts_go_where_a_neighbour_keeps_the_board_in(monkeypatch, kind, dropped):
    """A room sensor's 46 mm posts at its vents took 0.04 of a knock and were kept, with its air sensor 0.4 mm behind the board all
    along. A cell is not leaned on."""
    board = mounts.Part("board", _box([-14, -14, -1], [14, 14, 0.6]), mass=0.004, kind="board")
    near = mounts.Part("near", _box([-9, -9, 1.0], [9, 9, 5]), mass=0.01, kind=kind)
    near.held = "clamp"
    brace = mounts._brace
    monkeypatch.setattr(mounts, "_brace", lambda job, view, part, f, *a, **k: {**(brace(job, view, part, f, *a, **k) or {"id": "side-push"}), "sf": 0.04,
                                                                             "pass": False} if f["kind"] == "press" and part.id == "board" and f["p"][0] < 0 else None)
    _ext, r = _posted([board, near])
    left = [f for f in r["features"] if f["kind"] == "press" and f["part"] == "board"]
    m = r["parts"]["board"]
    assert left and all(f["p"][0] > 0 for f in left) == dropped and not m["open"] and not m["unbalanced"], (left, m)


def _buttoned(through, slack=0.25, ring=13.2):
    """A 40 x 30 mm box split at z 0, a 0.2 g button through its +y wall on the seam, and a 7 g board 0.3 mm behind it."""
    from loadpath.shapes import MeshShape, manifold_from_trimesh, trimesh_from_manifold
    ext = MeshShape(_box([-20, -15, -8], [20, 15, 8]))
    a = 2.0 + slack

    def wall(p):
        p = np.asarray(p, float)
        d = ext.sdf(p)
        hole = np.max(np.column_stack([np.abs(p[:, 0]) - a, np.abs(p[:, 2]) - a, 10.0 - p[:, 1]]), axis=1)
        return np.maximum.reduce([d, -d - 1.5, -hole])
    lower = mounts.Shell("base", np.array([0, 0, 1.0]), lambda p: np.maximum(wall(p), np.asarray(p)[:, 2]), [], {"button", "board"})
    upper = mounts.Shell("cover", np.array([0, 0, -1.0]), lambda p: np.maximum(wall(p), -np.asarray(p)[:, 2]), [])
    up = [(np.array([0.0, 0.0, 1.0]), None)]
    body = trimesh_from_manifold(manifold_from_trimesh(_box([-2, 12, -2], [2, 16, 2])) + manifold_from_trimesh(_box([-3, 12, -3], [3, ring, 3])))
    parts = [mounts.Part("button", body, mass=2e-4, kind="part", legs=up, through=through),
             mounts.Part("board", _box([-15, -12, -3], [15, 11.7, -1.4]), mass=0.007, kind="board", legs=up)]
    for p in parts:
        p.com = p.mesh.bounds.mean(axis=0)
    return mounts.hold(ext, parts, [lower, upper], 1.5, "petg", "fdm", None, 1.0, 1.5, {k: 1000.0 for k in ("-x", "+x", "-y", "+y", "-z", "+z")})


def test_a_stop_made_deeper_is_not_traded_for_a_free_standing_one(monkeypatch):
    """A dev board's sound stop, tried deeper where there was no room, came back 1.2 mm deep and 3.5 mm free, at 0.08 of its load:
    the stop under what covers a part is for a way nothing else closes."""
    from types import SimpleNamespace
    monkeypatch.setattr(mounts, "_rib_at", lambda *a, low=False, **k: ({"low": "under", "seat": False}, None) if low == "under" else (None, mounts._SEAM))
    part, f = SimpleNamespace(kind="board"), {"p": None, "n": None, "seat": False, "low": False}
    assert mounts._resized(None, None, part, f, 4.0, 1.0) is None
    assert mounts._rib(None, None, part, None, None, 4.0, seat=False, under=True)[0]["low"] == "under"
    assert mounts._resized(None, None, part, {**f, "low": "under"}, 4.0, 1.0)["low"] == "under"


def test_a_button_its_hole_holds_gets_no_posts_and_carries_no_board(tmp_path):
    """A watch's three buttons stood on ten posts 0.67 mm off, in holes 0.14 to 0.5 mm off; and its board was left to lean on
    two of them through foam."""
    r = _buttoned(True)
    assert not [f for f in r["features"] if f["part"] == "button"]
    b = r["parts"]["button"]
    assert b["caught"] and not b["open"] and not b["unbalanced"]
    assert all(b["stops"][w][0]["by"] == "wall" for w in ("-x", "+x", "-z", "+z", "+y")) and b["stops"]["-y"][0]["by"] == "part:board"
    assert "button" not in str(r["parts"]["board"]["stops"])
    # a drop's push on it goes into the wall round it: with no mount to name, the watch's study was refused
    study = {"loadCases": [{"name": "drop", "loads": [{"region": "mount-button", "mass": 2e-4, "dynamic": 350.0, "gravity": "-x", "at": [0, 14, 0]}]}]}
    mounts.into_study(study, r, str(tmp_path), {"button": "base", "board": "base"})
    (row,) = study["loadCases"][0]["loads"]
    assert row["region"] == "skin" and row["force"] == pytest.approx([-2e-4 * 350 * 9.81, 0, 0], abs=1e-3) and row["shape"]["max"][1] > 15
    # its flange 1 mm behind the wall would slide that far out: each half's wall comes up to it there, round the stem, and no
    # further than the seam (a watch's three slid 0.9 mm, 0.2 on the maker's own)
    r = _buttoned(True, ring=12.5)
    b, pads = r["parts"]["button"], [f for f in r["features"] if f["part"] == "button"]
    assert b["caught"] and not b["open"] and b["stops"]["+y"][0]["by"] == "pad" and b["stops"]["+y"][0]["gap"] < 0.3
    assert {f["shell"] for f in pads} == {"base", "cover"} and all(f["kind"] == "pad" for f in pads)
    assert (pads[0]["solid"] ^ pads[1]["solid"]).is_empty() and pads[0]["solid"].min_gap(pads[1]["solid"], 1.0) < 0.5
    import manifold3d as m3d
    stem = m3d.Manifold.cube([4.4, 4.0, 4.4]).translate([-2.2, 12.5, -2.2])
    assert all((f["solid"] ^ stem).volume() < 1e-3 for f in pads)


def test_a_cell_under_a_board_is_taped_down_with_no_peg_or_foam_on_it():
    cell = mounts.Part("cell", _box([-10, -10, -10.5], [10, 10, -6.5]), mass=0.02, kind="battery")
    board = mounts.Part("board", _box([-14, -14, -2], [14, 14, -0.4]), mass=0.004, kind="board", order=1)
    _ext, r = _posted([cell, board])
    assert [x["by"] for x in r["parts"]["cell"]["stops"]["+z"]] == ["held:tape"] and not r["parts"]["cell"]["open"]
    assert not [f for f in r["features"] if f["part"] == "cell" and f["kind"] == "press"]


def test_a_cell_well_over_the_floor_is_taped_to_a_raised_one(tmp_path):
    """1.8 mm over it: a land as large as the tape needs, in place of posts that press on the cell's edge."""
    cell = mounts.Part("cell", _box([-10, -10, -9], [10, 10, -5]), mass=0.02, kind="battery")
    board = mounts.Part("board", _box([-14, -14, -2], [14, 14, -0.4]), mass=0.004, kind="board", order=1)
    _ext, r = _posted([cell, board])
    mine = [f for f in r["features"] if f["part"] == "cell"]
    land, = [f for f in mine if f["kind"] == "land"]
    need = 0.02 * 9.81 * mounts._KNOCK_G * 1.5 / mounts.TAPE
    assert land["bond"]["area"] == pytest.approx(need, rel=0.01) and not [f for f in mine if f["kind"] == "press"]
    assert not r["parts"]["cell"]["open"] and not r["parts"]["cell"]["unbalanced"] and r["parts"]["cell"]["tape"]["on"] == "-z"
    # what the tape carries goes into the raised floor it is stuck to: put on the skin, 1.6 mm under it, a fitness band's
    # cell and motor had loads that touched no material, and nothing was designed
    study = {"loadCases": [{"name": "drop", "loads": [{"region": "mount-cell", "mass": 0.02, "dynamic": 350.0, "gravity": "+z", "at": [0, 0, -7]}]}]}
    mounts.into_study(study, r, str(tmp_path), {"cell": "base", "board": "base"})
    from loadpath.shapes import shape_from_spec
    drawn = shape_from_spec(next(p["shape"] for p in study["preserve"] if p["id"] == "mount-cell"), str(tmp_path))
    rows = study["loadCases"][0]["loads"]
    assert rows and {q["region"] for q in rows} == {"mount-cell"}
    for q in rows:
        lo, hi = np.array(q["shape"]["min"]), np.array(q["shape"]["max"])
        assert drawn.contains(lo + (hi - lo) * np.random.default_rng(0).random((400, 3))).mean() > 0.05, q      # (a corner of it, and 0.3 mm into the floor)


def test_no_land_is_drawn_round_the_foam_a_cell_hangs_from():
    """A cell taped up on a 2.5 mm pad of its own: a rim stands round it, and nothing in the room over it but the pad. It was
    filled in 0.2 mm off the cell, which landed on that and not on the foam."""
    import manifold3d as m3d

    from loadpath.feel import foam_room
    from loadpath.shapes import MeshShape, manifold_from_trimesh
    ext = MeshShape(_box([-20, -15, -8], [20, 15, 8]))
    for pad in ([_box([-7, -3, 4.5], [7, 3, 7])], []):
        shell = mounts.Shell("whole", np.array([0, 0, -1.0]), lambda p: np.maximum(ext.sdf(p), -1.0 - ext.sdf(p)), home={"cell"})
        cell = mounts.Part("cell", _box([-11, -7, 1], [11, 7, 4.5]), pad, mass=0.003, kind="battery", held="tape")
        r = mounts.hold(ext, [cell], [shell], 1.0, "tpu88a", "sls", None, 0.8, 2.0, {f: 150.0 for f in ("-x", "+x", "-y", "+y", "-z", "+z")})
        drawn = m3d.Manifold.batch_boolean([f["solid"] for f in r["features"]], m3d.OpType.Add)
        assert [f["kind"] for f in r["features"]] == ["pocket"] and not r["parts"]["cell"]["open"]
        assert foam_room(manifold_from_trimesh(cell.mesh), drawn, "+z", 2.5)["ok"] == bool(pad)


def test_the_slot_between_a_rim_and_the_wall_beside_it_is_filled():
    """A 0.8 mm rim 0.6 mm off the side wall: powder stays in a slot narrower than the rim, so the two are one. 3.3 mm off, it stands free."""
    import manifold3d as m3d

    from loadpath.shapes import MeshShape
    for half, filled in ((7.6, True), (10.3, False)):
        ext = MeshShape(_box([-20, -half, -8], [20, half, 8]))
        shell = mounts.Shell("whole", np.array([0, 0, -1.0]), lambda p, e=ext: np.maximum(e.sdf(p), -1.0 - e.sdf(p)), home={"cell"})
        cell = mounts.Part("cell", _box([-11, -5, 1], [11, 5, 4.5]), [_box([-7, -3, 4.5], [7, 3, 7])], mass=0.003, kind="battery", held="tape")
        r = mounts.hold(ext, [cell], [shell], 1.0, "tpu88a", "sls", None, 0.8, 2.0, {f: 150.0 for f in ("-x", "+x", "-y", "+y", "-z", "+z")})
        f, = r["features"]
        rim = f["solid"].bounding_box()[2]
        slot = m3d.Manifold.cube((16.0, 0.3, 1.0)).translate((-8.0, half - 1.3, rim + 1.0))
        assert ((slot ^ f["solid"]).volume() > 0.99 * slot.volume()) == filled, half


def test_what_lies_on_foam_keeps_its_way_into_it_clear(tmp_path):
    """Its room runs on over the pad's depth, as wide as the room round it, and stops short of the wall the pad is on."""
    import trimesh
    (tmp_path / "cad").mkdir()
    items = [{"id": "cell", "members": ["cell"], "meshes": [_box([-11, -5, 1], [11, 5, 4.5])]}]
    got, = mounts.rooms(items, "tpu88a", "sls", None, str(tmp_path), None, {"cell": ("+z", 2.5)})
    lo, hi = trimesh.load(got["shape"]["path"]).bounds
    assert hi[2] == pytest.approx(7.0 - 0.05, abs=0.01) and lo[2] == pytest.approx(1.0 - got["gap"], abs=0.02)
    assert hi[1] == pytest.approx(5.0 + got["gap"], abs=0.02)


def test_a_part_in_a_hole_of_the_wall_gets_a_collar_for_its_foam():
    """An air sensor that looks out of the back: nothing printed can stop it there, so a foam strip squeezed all round it does."""
    import trimesh

    from loadpath.shapes import MeshShape
    ext = MeshShape(_box([-20, -15, 0], [20, 15, 20]))
    skin = lambda p: np.maximum(ext.sdf(p), np.maximum(-1.2 - ext.sdf(p), -_inside(p, [-8.2, -6.2, -1], [8.2, 6.2, 3])))
    _inside = lambda p, lo, hi: np.max(np.maximum(np.subtract(lo, p), np.subtract(p, hi)), axis=-1)
    body = trimesh.boolean.union([_box([-8, -5, -0.5], [8, 5, 12]), _box([-7, -6, -0.5], [7, 6, 12])])    # notched corners, over a hole that is not
    part = mounts.Part("sensor", body, mass=0.036, held="foam", held_as={"by": "foam"}, com=np.array([0, 0, 5.75]))
    got = mounts.hold(ext, [part], [mounts.Shell("whole", np.array([0, 0, 1.0]), skin, [], {"sensor"})], 1.2, "pa12", "sls")
    f, = got["features"]
    strip = f["foam"]
    assert strip["holdsN"] >= strip["needsN"] and strip["width"] >= 2 * strip["thickness"] and 0 < strip["least"] < strip["most"] == 0.5
    lo, hi = np.reshape(f["solid"].bounding_box(), (2, 3))
    assert hi[2] == pytest.approx(1.2 + strip["width"], abs=0.1) and hi[0] == pytest.approx(8 + strip["gap"] + f["t"], abs=0.05)
    assert f["solid"].trim_by_plane((0, 0, 1), 1.3).genus() == 1                              # whole all the way round
    assert got["parts"]["sensor"]["foam"] == strip and not got["parts"]["sensor"]["open"]
    assert got["parts"]["sensor"]["minSafety"] > 1.5                                           # the squeezed strip's push bends it


def test_a_glued_part_over_a_slope_sits_in_one_cup():
    """A magnet that meets the round of the wall at one corner only: one rim, filled under it up to the glue."""
    import manifold3d as m3d

    from loadpath.shapes import MeshShape, trimesh_from_manifold
    ext = MeshShape(trimesh_from_manifold(m3d.Manifold.sphere(16.0, 96)))
    base = mounts.Shell("base", np.array([0, 0, 1.0]), lambda p: np.maximum.reduce(
        [ext.sdf(p), -1.0 - ext.sdf(p), np.asarray(p, float).reshape(-1, 3)[:, 2]]), home={"magnet"})
    cover = mounts.Shell("cover", np.array([0, 0, -1.0]), lambda p: np.maximum.reduce(
        [ext.sdf(p), -1.0 - ext.sdf(p), -np.asarray(p, float).reshape(-1, 3)[:, 2]]), home=set())
    magnet = mounts.Part("magnet", _box([6, -1.5, -11.2], [9, 1.5, -8.2]), mass=0.0002, held="glue")
    r = mounts.hold(ext, [magnet], [base, cover], 1.0, "pa12", "mjf", None, 0.8, 1.5)
    f, = r["features"]
    assert f["kind"] == "pocket" and len(f["solid"].decompose()) == 1 and f["bond"]["area"] == pytest.approx(9, rel=0.05)
    under = m3d.Manifold.cube([2.8, 2.8, 0.1]).translate([6.1, -1.4, -11.2 - 0.2 - 0.12])
    assert (under - f["solid"]).volume() < 1e-3
    assert (f["solid"] ^ m3d.Manifold.cube([3, 3, 3.0]).translate([6, -1.5, -11.2])).volume() < 1e-3
    assert not r["parts"]["magnet"]["open"]
    # a board whose way in crosses a corner of that face: the cup gives way there and is a cup still (two of a pendant's four
    # magnets had 2 of 45 places in the board's way, and stood among five loose ribs instead)
    board = mounts.Part("board", _box([-6, -4, -5], [6.7, -0.8, -4]), mass=0.004, held="snug", legs=[(np.array([0, 0, -1.0]), None)])
    r = mounts.hold(ext, [magnet, board], [mounts.Shell(base.id, base.up, base.solid, home={"magnet", "board"}), cover], 1.0,
                    "pa12", "mjf", None, 0.8, 1.5)
    assert [f["kind"] for f in r["features"] if f["part"] == "magnet"] == ["pocket"]
    # a cell half a millimetre beside it and just as deep: the cup gives way to it (a pendant's cups stood in its cell)
    cell = mounts.Part("cell", _box([-3, -4, -12], [5.5, 4, -6]), mass=0.002, held="snug")
    r = mounts.hold(ext, [magnet, cell], [mounts.Shell(base.id, base.up, base.solid, home={"magnet", "cell"}), cover], 1.0,
                    "pa12", "mjf", None, 0.8, 1.5)
    f, = [f for f in r["features"] if f["part"] == "magnet"]
    assert f["kind"] == "pocket"
    assert (f["solid"] ^ m3d.Manifold.cube([8.75, 8.5, 6.5]).translate([-3, -4.25, -12.25])).volume() < 1e-3
    # and to one that rides on another part (the pendant's cell on its board: only the board's own body was looked at)
    board = mounts.Part("board", _box([-6, -4, -5], [4, 4, -4]), mass=0.004, riders=[cell.mesh], held="snug")
    r = mounts.hold(ext, [magnet, board], [mounts.Shell(base.id, base.up, base.solid, home={"magnet", "board"}), cover], 1.0,
                    "pa12", "mjf", None, 0.8, 1.5)
    f, = [f for f in r["features"] if f["part"] == "magnet"]
    assert (f["solid"] ^ m3d.Manifold.cube([8.75, 8.5, 6.5]).translate([-3, -4.25, -12.25])).volume() < 1e-3


def test_a_front_boards_ledge_stands_on_the_side_wall_not_the_floor_over_it():
    """A watch: the board goes into the front, under the floor its display lies on. Its stops hung from that floor, short
    of the side wall (#203)."""
    import manifold3d as m3d

    from loadpath.shapes import MeshShape, trimesh_from_manifold
    ext = MeshShape(trimesh_from_manifold(m3d.Manifold.cube([40, 30, 10], True) - m3d.Manifold.cube([34, 24, 6], True).translate([0, 0, 5])))
    front = mounts.Shell("cover^", np.array([0, 0, 1.0]), lambda p: np.maximum.reduce(
        [ext.sdf(p), -1.2 - ext.sdf(p), -4.0 - np.asarray(p, float).reshape(-1, 3)[:, 2]]), home={"board"}, front=True)
    board = mounts.Part("board", _box([-12, -9, -1.4], [12, 9, 0.3]), mass=0.004, kind="board")
    job = mounts._Job(ext, [board], [front], 1.2, "pa12", "mjf", None, 0.8, 1.5)
    view = job.views["cover^"]
    f, why = mounts._rib_at(job, view, board, np.array([0.0, -9.0]), np.array([0.0, -1.0]), 1.0)
    assert f, why
    r = f["poly"][:, 0]
    assert 9 + r.max() > 15 - 1.2 + 0.4 and np.ptp(f["poly"][np.isclose(r, r.max()), 1]) > 4.0


def _watch_front(part, **shell):
    import manifold3d as m3d

    from loadpath.shapes import MeshShape, trimesh_from_manifold
    ext = MeshShape(trimesh_from_manifold(m3d.Manifold.cube([40, 30, 10], True) - m3d.Manifold.cube([34, 24, 6], True).translate([0, 0, 5])))
    front = mounts.Shell("cover^", np.array([0, 0, 1.0]), lambda p: np.maximum.reduce(
        [ext.sdf(p), -1.2 - ext.sdf(p), -4.0 - np.asarray(p, float).reshape(-1, 3)[:, 2]]), home={"board"}, front=True, **shell)
    return mounts.hold(ext, [part], [front], 1.2, "pa12", "mjf", None, 0.8, 1.5)


def test_a_front_boards_ledges_stand_in_the_window_it_came_in_by():
    """A watch's display fills its window, whose cut runs down past the board: kept out of it, the board had no ledge."""
    from loadpath.shapes import MeshShape
    board = mounts.Part("board", _box([-12, -9, -1.4], [12, 9, 0.3]), mass=0.004, kind="board")
    r = _watch_front(board, cuts=[MeshShape(_box([-13.5, -10.5, -2.0], [13.5, 10.5, 6]))])
    assert sum(q.get("count", 0) for q in r["parts"]["board"]["stops"]["-z"] if q["by"] == "seat") >= 4, r["warnings"]


def test_a_front_board_has_its_play_beside_its_solder_pins():
    """A watch's ledges fitted round its board's solder joints with no play: the board could not be put in."""
    import manifold3d as m3d

    from loadpath.shapes import MeshShape, manifold_from_trimesh, trimesh_from_manifold
    ext = MeshShape(trimesh_from_manifold(m3d.Manifold.cube([40, 30, 10], True) - m3d.Manifold.cube([34, 24, 6], True).translate([0, 0, 5])))
    front = mounts.Shell("cover^", np.array([0, 0, 1.0]), lambda p: np.maximum.reduce(
        [ext.sdf(p), -1.2 - ext.sdf(p), -4.0 - np.asarray(p, float).reshape(-1, 3)[:, 2]]), home={"board"}, front=True)
    pins = manifold_from_trimesh(_box([-11, -8, -1.6], [11, 8, 0]))           # 1 mm in from every edge, 0.2 mm down
    board = mounts.Part("board", trimesh_from_manifold(manifold_from_trimesh(_box([-12, -9, -1.4], [12, 9, 0.3])) + pins), mass=0.004, kind="board")
    job = mounts._Job(ext, [board], [front], 1.2, "pa12", "mjf", None, 0.8, 1.5)
    f, why = mounts._rib_at(job, job.views["cover^"], board, np.array([0.0, -9.0]), np.array([0.0, -1.0]), 1.0)
    assert f and f["seat"], why
    assert f["poly"][:, 0].min() > -1.0 + 0.9 * f["gap"]["drawn"]


def test_a_front_boards_ledges_reach_the_outer_wall():
    """Under a display's floor the first wall a ledge meets is that floor's own edge: a watch's ended there, 0.9 mm of it."""
    import manifold3d as m3d

    from loadpath.shapes import MeshShape, trimesh_from_manifold
    ext = MeshShape(trimesh_from_manifold(m3d.Manifold.cube([36, 30, 14], True) - m3d.Manifold.cube([30, 23, 10], True).translate([0, 0, 3.9])))
    front = mounts.Shell("cover^", np.array([0, 0, 1.0]), lambda p: np.maximum.reduce(
        [ext.sdf(p), -1.2 - ext.sdf(p), -6.0 - np.asarray(p, float).reshape(-1, 3)[:, 2]]), home={"board"}, front=True,
        cuts=[MeshShape(_box([-15, -11.5, -2.5], [15, 11.5, 8]))])
    board = mounts.Part("board", _box([-12, -9, -1.4], [12, 9, 0.3]), mass=0.004, kind="board")
    r = mounts.hold(ext, [board], [front], 1.2, "pa12", "mjf", None, 0.8, 1.5)
    ends = [np.abs(f["pts"][:, :2]).max(0) for f in r["features"] if "pts" in f]
    assert len(ends) >= 4 and all(x > 16.8 or y > 13.8 for x, y in ends)      # the wall is 1.2 mm of 18 and 15


def test_a_parts_own_loads_reach_its_stops(monkeypatch, tmp_path):
    """A plug pulls a board by its socket: for a day its 20 N went into another field of the part, and its stops were
    sized for the board's weight (a room sensor's: 0.02 N)."""
    given = {}
    monkeypatch.setattr(mounts, "hold", lambda ext, parts, *a: given.update({p.id: p for p in parts}) or 1 / 0)
    board = {"id": "board", "meshes": [_box([-12, -9, -1.4], [12, 9, 0.3])], "mass": 0.004, "com": [0, 0, 0], "kind": "board"}
    study = {"skin": 1.2, "process": "mjf", "loadCases": [
        {"name": "usbc-withdraw", "loads": [{"region": "mount-board", "force": [0, -20.0, 0], "at": [0, -9, 0]}]}]}
    with pytest.raises(ZeroDivisionError):
        mounts.draw(study, [board], None, [], str(tmp_path))
    p = given["board"]
    assert not p.taped and [ld["name"] for ld in p.loads] == ["usbc-withdraw"] and p.loads[0]["force"][1] == -20.0


def test_a_screw_into_the_other_half_does_not_hold_a_board_in_this_one():
    from loadpath.shapes import MeshShape
    board = mounts.Part("board", _box([-12, -9, -1.4], [12, 9, 0.3]), mass=0.004, kind="board", held="screws",
                        pulls=[np.array([-9.0, 0, -1.4]), np.array([9.0, 0, -1.4])])
    r = _watch_front(board, avoid=[MeshShape(_box([-25, -20, -9], [25, 20, 9]))])
    assert r["parts"]["board"]["open"] == ["-z"] and any("-z" in w for w in r["warnings"])


def _drilled(nut):
    """A 44 x 30 x 1.6 mm board with four M2 holes, or four nuts on its underside."""
    import manifold3d as m3d

    from loadpath.shapes import trimesh_from_manifold
    r = 1.0 if nut else 1.2
    b = m3d.Manifold.cube([44, 30, 1.6]).translate([-22, -15, -1])
    for x in (-19, 19):
        for y in (-12, 12):
            if nut:
                b = b + m3d.Manifold.cylinder(2.5, 1.75, 1.75, 48).translate([x, y, -3.5])
                b = b - m3d.Manifold.cylinder(3.5, r, r, 48).translate([x, y, -4.0])
            else:
                b = b - m3d.Manifold.cylinder(6, r, r, 48).translate([x, y, -3])
    return trimesh_from_manifold(b)


@pytest.mark.parametrize("nut", [False, True])
def test_a_boards_holes_are_read_off_its_shape(nut):
    from loadpath.boardscrews import round_holes, uses
    got = round_holes(_drilled(nut), [0, 0, 1.0])
    assert sorted((round(h["at"][0]), round(h["at"][1])) for h in got) == [(-19, -12), (-19, 12), (19, -12), (19, 12)]
    for h in got:
        assert h["r"] == pytest.approx(1.0 if nut else 1.2, abs=0.02)
        assert uses(h, 2.0, 3.8) == ("nut" if nut else "through")
        assert uses(h, 3.0, 5.5) is None                    # too small for an M3
    # from the other side a blind nut takes nothing
    assert all(uses(h, 2.0, 3.8) == (None if nut else "through") for h in round_holes(_drilled(nut), [0, 0, -1.0]))


def test_screws_through_the_board_close_a_box_whose_wall_takes_none(tmp_path):
    import json

    from loadpath.enclosure import run_enclosure
    _drilled(False).export(tmp_path / "board.stl")
    brief = {"name": "slab", "exterior": {"type": "box", "min": [-27, -20, -9], "max": [27, 20, 9]}, "skin": 1.6,
             "components": [{"id": "board", "shape": "board.stl", "mass": 0.012, "place": "given"}],
             "split": {"normal": "z", "at": 0.0, "screws": {"from": "-z", "size": "M2"}}, "rest": "-z",
             "loads": {"drop": {"g": 300}}, "material": "pa12", "process": "sls", "goal": {"safetyFactor": 1.5},
             "resolution": {"pitch": 1.0}}
    (tmp_path / "slab.json").write_text(json.dumps(brief))
    run_enclosure(str(tmp_path / "slab.json"), str(tmp_path / "out"))
    s = json.loads((tmp_path / "out" / "enclosure.json").read_text())["split"]
    assert [q["through"] for q in s["screws"]] == ["board"] * 4 and s["seam"]["ok"], s["warnings"]
    assert not s["holding"]["parts"]["board"]["open"]


@pytest.mark.parametrize("under", [0.8, 1.2])
def test_a_rib_with_no_height_left_is_refused_not_a_crash(monkeypatch, under):
    """A Raspberry Pi's ribs, cut down to the case's own floor by the way in: columns of no height ended the run."""
    init = mounts._View.__init__

    def raised(self, job, shell):
        init(self, job, shell)
        if shell.id == "base":
            self.s0 = under
    monkeypatch.setattr(mounts._View, "__init__", raised)
    assert _held()[1]["warnings"]


def test_a_plan_says_which_part_or_rib_does_not_hold():
    from loadpath.enclosure import _holds
    rib = {"id": "cell-rib-1", "part": "cell", "checks": [{"id": "stop-bending", "sf": 0.67, "pass": False}]}
    got = _holds({"split": {"seam": {"ok": True}, "holding": {"parts": {"cell": {"open": []}, "coil": {"open": ["+z"]}}, "features": [rib]}}})
    assert not got["ok"] and len(got["why"]) == 2
    assert "coil" in got["why"][0] and "cell-rib-1" in got["why"][1] and "0.67" in got["why"][1]
    assert _holds({"split": {"seam": {"ok": False}}})["why"] == ["the halves come apart in a drop"]
    got = _holds({"split": {"holding": {"parts": {"pi": {"open": [], "unbalanced": {"drop -z": 0.8, "drop +x": 0.1}}}}}})
    assert not got["ok"] and got["why"][0].startswith("pi: what holds it stands on one side") and "drop -z (80%" in got["why"][0]
    # a Raspberry Pi with no way into its half, or left out, was reported as holding
    got = _holds({"placement": {"blocked": {"pi": {"reason": "pi does not fit"}}},
                  "split": {"cut": {"ok": False, "why": "no way in for ['pi'] with the other half off"}}})
    assert not got["ok"] and "does not fit" in got["why"][0] and "no way in" in got["why"][1]
    assert _holds({}) == {"ok": True, "why": []}


def test_the_steps_put_the_tape_down_before_the_cell_goes_in():
    from loadpath.enclosure import _halves_order
    box = {"type": "box", "min": [-5, -5, 0], "max": [5, 5, 3]}
    r = {"assembly": {"order": ["cell"]}, "split": {
        "assembly": {"componentsIn": {"cell": "base"}, "paths": {"cell": {"insertFrom": [{"toward": "+z", "length": 20}]}}},
        "cut": {"normal": "+z"}, "holding": {"parts": {"cell": {"tape": {"on": "-z", "area": 80.0, "thickness": 0.2}}}}}}
    _halves_order(r, {"components": [{"id": "cell"}]}, {"keepOut": [{"id": "cell", "shape": box}]}, ".")
    text = [s["text"] for s in r["assembly"]["steps"]]
    assert "tape" in text[0] and "80 mm²" in text[0] and any("cell" in t and "Hold" in t for t in text[1:])


def test_a_part_nothing_can_stop_is_tried_in_the_other_half(tmp_path):
    # a board in the half its bulk lies in, its components facing the lid: the lid has no bare spot to press, the other half's roof seats it
    from loadpath.enclosure import _split_that_holds
    calls = []

    def split_as(holds_in):
        def apply(study, split, parts, out_dir, base_dir, mounting):
            where = split.get("componentsIn") or {"board": "base", "usb": "base", "cell": "base"}
            calls.append((where, split.get("at")))
            (tmp_path / "cad" / "lip.txt").write_text(where["board"])
            return {"report": {"cut": {"kind": "plane", "normal": "+z", "at": 6.0, "ok": True}, "seam": {"ok": True},
                               "assembly": {"componentsIn": where}, "warnings": [],
                               "holding": {"parts": {"board": {"open": [] if where["board"] == holds_in else ["+z"]}, "cell": {"open": []}}}}}
        return apply
    (tmp_path / "cad").mkdir()
    parts = [{"id": "board"}, {"id": "usb", "installedOn": "board"}, {"id": "cell"}]
    r = _split_that_holds(split_as("cover"), {}, {}, parts, str(tmp_path), None)["report"]
    assert r["assembly"]["componentsIn"] == {"board": "cover", "usb": "cover", "cell": "base"} and calls[-1][1] == 6.0
    # where neither half holds it, the first stands, its files with it
    r = _split_that_holds(split_as("neither"), {}, {}, parts, str(tmp_path), None)["report"]
    assert r["assembly"]["componentsIn"]["board"] == "base" and "tried in the other half" in r["warnings"][-1]
    assert (tmp_path / "cad" / "lip.txt").read_text() == "base" and not (tmp_path / "cad.first").exists()
    # and a brief that says which half is held to
    calls.clear()
    _split_that_holds(split_as("cover"), {}, {"componentsIn": {"board": "base", "usb": "base", "cell": "base"}}, parts, str(tmp_path), None)
    assert len(calls) == 1


@pytest.mark.parametrize("sf_there, half", [(2.1, "cover"), (1.9, "base")])
def test_a_part_whose_stop_is_weak_is_tried_in_the_other_half(tmp_path, sf_there, half):
    """A puck's board lay half over its cell in the base: side ribs 6 mm apart, 56 N on one from a plug pulled sideways, 1.56 of the
    2 asked. In the cover they span the board. Only where every stop is sound there."""
    from loadpath.enclosure import _split_that_holds

    def apply(study, split, parts, out_dir, base_dir, mounting):
        where = split.get("componentsIn") or {"board": "base", "cell": "base"}
        sf = sf_there if where["board"] == "cover" else 1.56
        return {"report": {"cut": {"kind": "plane", "normal": "+z", "at": 6.0, "ok": True}, "seam": {"ok": True}, "warnings": [],
                           "assembly": {"componentsIn": where},
                           "holding": {"parts": {"board": {"open": []}, "cell": {"open": []}},
                                       "features": [{"part": "board", "checks": [{"id": "stop-bearing", "sf": sf, "target": 2.0, "pass": sf >= 2.0}]}]}}}
    (tmp_path / "cad").mkdir()
    r = _split_that_holds(apply, {}, {}, [{"id": "board"}, {"id": "cell"}], str(tmp_path), None)["report"]
    assert r["assembly"]["componentsIn"] == {"board": half, "cell": "base"} and "under its margin" in r["warnings"][-1]


def test_a_board_whose_edges_are_taken_is_held_by_posts_on_its_bare_middle(monkeypatch):
    """A development board: header strips along both long edges, its radio hanging over the far end. Each half reached it at one
    end only, so it could tip between them."""
    from loadpath.shapes import MeshShape, manifold_from_trimesh, trimesh_from_manifold
    ext = MeshShape(_box([-25, -17, -9], [25, 17, 9]))

    def wall(sg):
        return lambda p: np.maximum.reduce([ext.sdf(p), -1.2 - ext.sdf(p), sg * np.asarray(p, float).reshape(-1, 3)[:, 2]])
    solid = manifold_from_trimesh(_box([-20, -13, 0], [16, 13, 1.6]))
    for q in (_box([-20, 10.5, 1.5], [16, 13, 6]), _box([-20, -13, 1.5], [16, -10.5, 6]), _box([-2, -9, 1.5], [21, 9, 2.4])):
        solid = solid + manifold_from_trimesh(q)

    def held():
        b = mounts.Part("board", trimesh_from_manifold(solid), mass=0.01, legs=[(np.array([0.0, 0.0, 1.0]), None)], kind="board")
        b.com = b.mesh.bounds.mean(axis=0)
        sh = [mounts.Shell("base", np.array([0, 0, 1.0]), wall(1.0), home={"board"}), mounts.Shell("cover", np.array([0, 0, -1.0]), wall(-1.0))]
        return b, mounts.hold(ext, [b], sh, 1.2, "pa12", "sls", None, 1.0, 1.5, {f: 300.0 for f in ("-x", "+x", "-y", "+y", "-z", "+z")})
    b, r = held()
    row = r["parts"]["board"]
    assert not row["open"] and not row["unbalanced"] and row["minSafety"] >= 1.5 - 1e-6, (row, r["warnings"])
    # each presses on the board itself, not on a strip or the radio, and touches neither
    for f in (f for f in r["features"] if f["kind"] == "press" and f["shell"] == "cover"):
        assert f["s"] == pytest.approx(-1.6, abs=0.06)
    assert all((m ^ solid).volume() < 0.01 for m in r["meshes"].values())
    monkeypatch.setattr(mounts, "_under", lambda *a: False)
    was = held()[1]["parts"]["board"]
    assert was["open"] or was["unbalanced"]


def test_a_motor_on_edge_by_a_round_wall_gets_a_flat_to_lean_on():
    """A pendant's motor, its flat 0.7 to 0.9 mm off the round of the side wall and a step in that flat: only ribs at one end
    stopped it, and it swung. The pad is flat, the fit's play off it, and takes it every way it was free."""
    import trimesh
    from loadpath.shapes import MeshShape, manifold_from_trimesh, trimesh_from_manifold
    ext = MeshShape(trimesh.creation.cylinder(13.0, 18.0, sections=128))
    up, down = np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])
    # its flat out at x 10.5, a thinner end 1 mm behind it; the cell's corner of the board fills the other side
    solid = manifold_from_trimesh(_box([8.4, -2.5, -1.5], [10.5, 2.5, 5.0])) - manifold_from_trimesh(_box([9.5, -3, -2], [11, 3, -0.4]))
    parts = [mounts.Part("board", _box([-8.1, -7, -7], [8.1, 7, 5.0]), mass=0.005, legs=[(up, None)], kind="part"),
             mounts.Part("motor", trimesh_from_manifold(solid), mass=0.0004, legs=[(down, None)], order=1, kind="motor")]
    for p in parts:
        p.com = p.mesh.bounds.mean(axis=0)

    def wall(sg):
        return lambda p: np.maximum.reduce([(d := ext.sdf(p)), -0.8 - d, sg * np.asarray(p, float).reshape(-1, 3)[:, 2]])
    sh = [mounts.Shell("base", up, wall(1.0), home={"board"}), mounts.Shell("cover", down, wall(-1.0), home={"motor"})]
    job = mounts._Job(ext, parts, sh, 0.8, "pa12", "mjf", None, 0.8, 1.5)
    pad = mounts._side_pad(job, job.views["cover"], parts[1])
    assert pad and pad["solid"].min_gap(solid, 3.0) == pytest.approx(pad["gap"]["drawn"], abs=0.02)
    assert all(c["d"] @ [1, 0, 0] > 0.99 for c in pad["contacts"]) and pad["solid"].volume() > 1.0
    moulded = mounts._Job(ext, parts, sh, 0.8, "abs", "moulding", None, 0.8, 1.5)
    assert mounts._side_pad(moulded, moulded.views["cover"], parts[1]) is None
    # and it is stuck there, by what carries its worst drop alone: this strip of 5 mm2 peels, at 1.3 MPa in 150 G. Thin tape
    # takes 0.69, epoxy on nylon 3.8 with the 1.5 kept; none is published for TPU
    def stuck(mass, g, on=job):
        parts[1].mass, parts[1].g = mass, {f: g for f in ("-x", "+x", "-y", "+y", "-z", "+z")}
        return mounts._stuck_on(on, parts[1], pad)
    got = stuck(0.0004, 150.0)
    assert got["by"] == "glue" and got["stress"] > 2 * 0.0004 * 9.81 * 150 / got["area"]
    assert stuck(0.0004, 40.0)["by"] == "tape" and stuck(0.004, 150.0) is None
    assert stuck(0.0004, 150.0, mounts._Job(ext, parts, sh, 0.8, "tpu", "mjf", None, 0.8, 1.5)) is None


def test_a_motor_on_one_step_and_under_one_press_rocks():
    """A pendant's motor, stopped up at its one end and down at the other, counted as held 6 of 6 ways and could turn until its far
    edge was 2.9 mm off. Two stops with its middle between them hold it; a part nothing stops that way is `open`, not this."""
    up = np.array([0.0, 0.0, 1.0])
    p = mounts.Part("motor", _box([-2.7, -1.8, -3], [2.7, 1.8, 3]), mass=0.0004, kind="motor")
    p.com = np.zeros(3)

    def on(x, d):
        return ("rib", {"p": np.array([x, 0.0, 3.0 * d[2]]), "d": d, "half": (0.4,) * 3})
    p.contacts = [on(1.5, up), on(-1.3, -up)]
    assert mounts._swings(p, up)
    p.contacts = [on(x, d) for x in (-1.5, 1.5) for d in (up, -up)]
    assert not mounts._swings(p, up)
    p.contacts = []
    assert not mounts._swings(p, up)


def test_a_wall_the_board_lies_by_takes_its_share_of_a_cables_pull():
    """A room sensor's board 0.1 mm off two walls of its case: a cable pulled sideways at its port was sized for as if only the
    ribs on the other two sides held it, and broke the bars between their air slots. The wall is the nearer stop."""
    from loadpath.shapes import MeshShape
    ext = MeshShape(_box([-32, -20, 0], [32, 20, 20]))
    up = np.array([0.0, 0.0, 1.0])

    def wall(sg):
        return lambda p: np.maximum.reduce([(d := ext.sdf(p)), -1.2 - d, sg * (np.asarray(p, float).reshape(-1, 3)[:, 2] - 10.0)])

    def held(y):
        b = mounts.Part("board", _box([-29.5, -y, 4], [29.5, y, 5.6]), mass=0.03, legs=[(up, None)], kind="board")
        b.com = b.mesh.bounds.mean(axis=0)
        b.loads = [{"name": "side", "force": [0.0, 20.0, 0.0], "at": [44.0, 0.0, 4.8]}]
        sh = [mounts.Shell("base", up, wall(1.0), home={"board"}), mounts.Shell("cover", -up, wall(-1.0))]
        r = mounts.hold(ext, [b], sh, 1.2, "petg", "fdm", None, 1.0, 1.5)
        return r, b
    r, b = held(18.7)
    job, view = r["job"], r["job"].views["base"]
    on = mounts._walled(job, view, b)
    assert {tuple(c["d"]) for c in on} == {(0.0, 1.0, 0.0), (0.0, -1.0, 0.0)}
    assert max(c["p"][0] for c in on) > 28.5                        # as far as the edge goes, not as far as a sample fell
    cs = [c for f in r["features"] for c in f["contacts"] if abs(c["d"][1]) < 0.5]      # the ribs of the other two sides
    F, at = np.array([0.0, 20.0, 0.0]), np.array([44.0, 0.0, 4.8])
    alone, both = (mounts.reactions(cs + more, F, at, mu=mounts.FRICTION) for more in ([], on))
    assert both["left"] < 0.05 and max(both["f"][: len(cs)]) < 0.6 * max(alone["f"])
    # it turns through its play, and leans on a length of that wall: its end alone had all of it
    lean = sorted((f for c, f in zip(on, mounts.reactions(on, F, at, mu=mounts.FRICTION)["f"]) if c["d"][1] > 0), reverse=True)
    assert lean[0] < 0.65 * sum(lean) and lean[2] > 0.05 * sum(lean)
    r, b = held(17.0)
    assert not mounts._walled(r["job"], r["job"].views["base"], b)   # 1.8 mm off: its ribs are what it has


def test_a_post_goes_where_it_can_be_braced(monkeypatch):
    """A room sensor's 27 mm post stood where no arm had room and broke at 0.5 N, with a place for it 3 mm along."""
    board = mounts.Part("board", _box([-14, -14, -1], [14, 14, 0.6]), mass=0.004, kind="board")
    brace = mounts._brace

    def no_room(job, view, part, f, *a, **k):
        row = brace(job, view, part, f, *a, **k) or {"id": "side-push", "sf": 9.0, "pass": True}
        return {**row, "sf": 0.05, "pass": False} if f["kind"] == "press" and f["p"][0] > 0 and f["p"][1] > 5.0 else row
    at = [[f["p"] for f in _posted([board])[1]["features"] if f["kind"] == "press"]]
    monkeypatch.setattr(mounts, "_brace", no_room)
    r = _posted([board])[1]
    at.append([f["p"] for f in r["features"] if f["kind"] == "press"])
    assert any(p[0] > 0 and p[1] > 5.0 for p in at[0]) and at[1] and not any(p[0] > 0 and p[1] > 5.0 for p in at[1]), at
    assert not r["warnings"] and not r["parts"]["board"]["unbalanced"]


def test_a_cut_out_corner_takes_a_stop_in_it():
    """A room sensor's board has a round cut-out at each corner, for the posts of its maker's case. The line across the cut-out's
    two tips has no board on it; the stop goes to the bottom, and holds both sides."""
    a = np.radians(np.arange(90, -1, -15))
    bite = np.array([30.0, 26.0]) + 5 * np.column_stack([-np.sin(a), -np.cos(a)])[::-1]        # from (30, 21) round to (25, 26)
    P = bite if bite[0][1] < bite[-1][1] else bite[::-1]
    ring = np.vstack([P, P[::-1] * [-1, 1], P * [-1, -1], P[::-1] * [1, -1]])
    got = mounts._corners(ring, mounts._edges(ring), 1.0)
    assert len(got) == 4
    for c in got:
        p, _n = mounts._on(c, 0.5 * c["L"])
        assert np.abs(p) == pytest.approx(np.array([30.0, 26.0]) - 5 / math.sqrt(2), abs=0.1), p


def test_a_post_by_its_own_halfs_lip_runs_into_it():
    """A pendant's post left a slot 0.16 mm wide and 1 mm deep beside the lip of its own half, which nothing cleans out."""
    from types import SimpleNamespace

    import manifold3d as m3d
    b = mounts.Part("board", _box([-20, -10, 3], [20, 10, 4.6]), kind="board")
    p, n = np.array([0.0, 10.0]), np.array([0.0, 1.0])
    for gap, met in ((0.16, True), (0.0, True), (0.9, False)):
        view = SimpleNamespace(R=np.eye(3), local=np.asarray, shell=SimpleNamespace(
            lip=m3d.Manifold.cube([40, 1.2, 2.0]).translate([-20.0, 12.0 + gap, 4.0])))
        f = {"kind": "rib", "p": p, "n": n, "width": 1.0, "poly": np.array([[0.4, 0.0], [2.0, 0.0], [2.0, 5.0], [0.4, 5.0]])}
        f["solid"] = was = mounts._prism(view, p, n, f["poly"], 1.0)
        mounts._to_lip(SimpleNamespace(min_slot=0.6, t=1.0), view, b, f)
        assert ((f["solid"] ^ view.shell.lip).volume() > 0.1) == met, gap
        more = f["solid"] - was
        # only over the heights it shares with the lip
        assert more.is_empty() or more.bounding_box()[2] >= 4.0 - 1e-6


def test_a_wall_gives_with_the_stop_that_stands_on_it():
    """A room sensor's board pressed on its stop, and 19 N more were put on the wall 1 and 2 mm beside it, 0.2 mm further off: that wall
    goes with the stop, and the front half came out a third short of what it has to hold."""
    x = np.array([1.0, 0.0, 0.0])
    at = lambda y, gap, what="stop": {"p": np.array([30.0 + gap, y, 0.0]), "d": x, "what": what, "gap": gap}
    ribs = [at(-20.0, 0.1), at(20.0, 0.1)]
    gone = lambda y, gap=0.3, ribs=ribs: mounts._behind(at(y, gap, "wall"), ribs, 4.0)
    assert gone(18.0) and gone(0.0) and gone(23.0)
    assert not gone(28.0)                                       # past them the part can tip onto it
    assert not gone(18.0, gap=0.1) and not gone(18.0, ribs=[])   # no further off than the stop; no stop that way
    assert not gone(18.0, ribs=[{**r, "d": -x} for r in ribs])


def test_places_near_each_other_on_a_wall_are_one():
    """Three places within 3 mm at one end of a board's side, one at its other side's other end, a stop across each end: a push
    off centre goes to the three as to one."""
    x, y = np.eye(3)[0], np.eye(3)[1]
    far = [{"p": np.array([-25.0, 50, 0]), "d": -x, "what": "stop"}, {"p": np.array([18.0, 60, 0]), "d": y, "what": "stop"},
           {"p": np.array([-18.0, 0, 0]), "d": -y, "what": "stop"}]
    at = lambda q, **k: {"p": np.array([25.0, q, 0]), "d": x, **k}
    took = lambda cs: float(mounts.reactions(cs + far, 10 * x, [0, 0, 0])["f"][:len(cs)].sum())
    one = took([at(10.0, what="stop")])
    assert took([at(9.0, what="stop"), at(10.0, what="wall", near=4.0), at(11.0, what="wall", near=4.0)]) == pytest.approx(one, rel=0.02)
    assert took([at(9.0, what="stop"), at(10.0, what="wall"), at(11.0, what="wall")]) > 1.05 * one


def test_what_stands_nearer_takes_the_push():
    """A room sensor's board, 0.2 mm off both side walls, pushed sideways at one end and turned a little: it cannot lean on the middle
    of one wall and the far end of the other at once. A stop twice as far off gives nothing until the nearer has gone that much."""
    x = np.eye(3)[0]
    c = lambda q, side=1, gap=0.2: {"p": np.array([25.0 * side, q, 0]), "d": side * x, "gap": gap}
    f = mounts.reactions([c(10.0), c(41.6), c(51.7, -1)], 19.0 * x, [0, 10.0, 0], [0, 0, 36.0])["f"]
    assert f[1] == pytest.approx(0.0, abs=1e-3) and f[2] == pytest.approx(36.0 / 41.7, rel=0.02) and f[0] == pytest.approx(19.0 + f[2], rel=0.01)
    half = lambda gap, F: float(mounts.reactions([c(10.0), c(10.0, gap=gap)], F * x, [0, 10.0, 0])["f"][1])
    assert half(0.2, 10.0) == pytest.approx(5.0, rel=0.01) and half(0.4, 10.0) == pytest.approx(0.0, abs=1e-3)
    assert half(0.4, 50.0) == pytest.approx(0.5 * (50.0 - 0.2 * mounts._STIFF), rel=0.01)
    # posts under it and ribs on it are not squeezed against each other for their friction: the wall is there to take it
    z = np.eye(3)[2]
    seats = [{"p": np.array([20.0 * i, q, 0]), "d": j * z} for i in (-1, 1) for q in (0.0, 60.0) for j in (1, -1)]
    f = mounts.reactions([c(10.0), c(51.7, -1)] + seats, 19.0 * x, [0, 10.0, 0], mu=0.2)["f"]
    assert f[0] > 2 * f[2:].max()
    # and a push down on them is shared as it is without the walls: one of a watch's posts took 29 N, where five had shared it
    down = [q for q in seats if q["d"][2] < 0]
    f = mounts.reactions([c(10.0), c(51.7, -1)] + down, -20.0 * z, [0, 25.0, 0], mu=0.2)["f"]
    assert f[2:].max() < 0.4 * 20.0 and f[:2].max() < 0.1


def test_two_holders_closer_than_a_wall_become_one():
    """Round a pendant's board, posts and magnets' cups each drawn alone stood 0 to 0.4 mm apart."""
    from types import SimpleNamespace

    import manifold3d as m3d

    def joined(gap, beside=None, tall=5.0, arm=0.0):
        cube = lambda w, h, x: m3d.Manifold.cube([w, 3.0, h]).translate([x, 0.0, 0.0])  # noqa: E731
        feats = [{"part": "a", "kind": "rib", "shell": "base", "solid": cube(2.0, 6.0, 0.0)},
                 {"part": "b", "kind": "press", "shell": "base", "solid": cube(2.0, tall, 2.0 + gap) + cube(2.0 + gap, arm, 1.0)}]
        part = mounts.Part("c", _box(*(beside or ([20, 20, 20], [21, 21, 21]))))
        view = SimpleNamespace(R=np.eye(3), s0=0.0, local=np.asarray, shell=SimpleNamespace(lip=None),
                               way=lambda q: None, read=lambda v, p: np.full(len(p), 1.0))
        mounts._joined(SimpleNamespace(min_slot=2.0, t=0.8, skin=1.0, views={"base": view}, parts={"c": part}, space=SimpleNamespace(ext=None),
                                       solid_ext=m3d.Manifold.cube([60, 60, 60], True)), feats)
        return feats[0]
    f = joined(0.3)
    assert f["joins"] == 0.3 and len(f["solid"].decompose()) == 1
    # as tall as the lower of the two and no wider than they are
    more = f["solid"] - m3d.Manifold.cube([2.0, 3.0, 6.0])
    lo, hi = np.reshape(more.bounding_box(), (2, 3))
    assert hi[2] == pytest.approx(5.0) and lo[1] > -1e-3 and hi[1] < 3.001 and more.volume() == pytest.approx(0.3 * 3 * 5, rel=0.1)
    # two that meet low down leave no slot over that either (a pendant's post and its half's lip, 0.16 mm wide and 1 mm deep)
    f = joined(0.3, arm=1.0)
    assert (m3d.Manifold.cube([0.2, 2.5, 3.5]).translate([2.05, 0.25, 1.2]) - f["solid"]).volume() < 1e-3
    # a gap a wall wide clears, and a part that stands in it keeps its room
    assert "joins" not in joined(0.9)
    assert "joins" not in joined(0.7, ([2.3, 1.0, 1.0], [2.4, 2.0, 9.0]))


def test_a_holder_is_not_joined_to_an_end_of_the_lip_that_is_not_delivered():
    """A desk hub's post ran on to the raw end of the lip; squared off, the lip ended 0.5 mm further on and the post kept a hooked stub."""
    from types import SimpleNamespace

    import manifold3d as m3d

    def joined(raw, made, cover=()):
        bar = lambda y: m3d.Manifold.cube([1.2, 10.0, 3.0]).translate([0.0, y, 4.0])  # noqa: E731
        view = SimpleNamespace(R=np.eye(3), s0=0.0, local=np.asarray, way=lambda q: None, read=lambda v, p: np.full(len(p), 1.0),
                               shell=SimpleNamespace(lip=bar(raw), lip_ends=None if made is None else bar(made)))
        f = {"part": "a", "kind": "rib", "shell": "base", "solid": m3d.Manifold.cube([1.2, 1.2, 7.0])}
        job = SimpleNamespace(min_slot=2.0, t=1.2, skin=1.0, parts={"c": mounts.Part("c", _box([20, 20, 20], [21, 21, 21]))},
                              views={"base": view, "cover": SimpleNamespace(**{**vars(view), "shell": SimpleNamespace(lip=None)})},
                              space=SimpleNamespace(ext=None), solid_ext=m3d.Manifold.cube([60, 60, 60], True))
        mounts._joined(job, [f, *cover])
        return f.get("joins")
    assert joined(1.7, None) == joined(1.7, 1.7) == 0.5
    assert joined(1.7, 3.3) is None
    # nor where a holder of the other half comes down through the lip, which breaks there
    through = {"part": "a", "kind": "rib", "shell": "cover", "solid": m3d.Manifold.cube([1.0, 1.0, 2.0]).translate([0.1, 3.0, 9.0]),
               "p": np.array([0.0, 3.5]), "n": np.array([1.0, 0.0]), "width": 1.0, "poly": np.array([[0.0, 0.0], [1.2, 9.0]])}
    assert joined(1.7, 1.7, [through]) is None


def test_a_stop_stands_off_as_far_as_a_neighbour_leaves():
    """A watch's display, square, reaches 0.27 mm past its board's round corner: the display goes in first, past where the
    stop would stand, so it stands that much further out."""
    from loadpath.shapes import MeshShape
    ext = MeshShape(_box([-24, -24, 0], [24, 24, 12]))
    up = np.array([0.0, 0.0, 1.0])
    b = mounts.Part("board", _box([-20, -20, 3], [20, 20, 4.6]), mass=0.01, legs=[(up, None)], kind="board")
    over = mounts.Part("display", _box([-20.1, -20.1, 1.3], [20.1, 20.1, 2.7]), mass=0.01, legs=[(up, None)], kind="display")
    for q in (b, over):
        q.com = q.mesh.bounds.mean(axis=0)
    sh = mounts.Shell("base", up, lambda p: np.maximum(d := ext.sdf(p), -1.2 - d), home={"board", "display"})
    r = mounts.hold(ext, [b, over], [sh], 1.2, "petg", "fdm", None, 1.0, 1.5)
    job, view = r["job"], r["job"].views["base"]
    near, far = (mounts._rib(job, view, b, np.array([20.0, 0.0]), np.array([1.0, 0.0]), 3.0, seat=False, under=u)[0] for u in (False, True))
    assert near is None and far is not None
    assert far["gap"]["drawn"] <= 2 * job.gap(b, np.array([1.0, 0.0, 0.0]), 40.0)["drawn"] + 1e-9


def test_two_ribs_leave_the_slit_between_them_open():
    """A watch's two ledges 2.7 mm apart: what filled the slit left closed pockets in the front."""
    from types import SimpleNamespace
    job, n = SimpleNamespace(t=1.0, min_slot=2.0), np.array([0.0, 1.0])
    near = [{"p": np.zeros(2), "n": n, "t": 1.0}]
    assert mounts._crowds(job, np.array([2.7, 0.0]), n, near) and not mounts._crowds(job, np.array([3.1, 0.0]), n, near)
    assert mounts._crowds(job, np.array([3.1, 0.0]), n, near, 1.5) and not mounts._crowds(job, np.array([2.0, 0.0]), np.array([1.0, 0.0]), near)


def test_the_two_ends_of_a_ring_are_one_place():
    ring, side = {"kind": "round", "L": 17.0}, {"kind": "edge", "L": 17.0}
    assert mounts._apart(ring, 0.2, 16.9) == pytest.approx(0.3) and mounts._apart(side, 0.2, 16.9) == pytest.approx(16.7)


def test_a_part_level_with_the_seam_gets_seats_under_its_far_end():
    """A dev board's headers put its middle 4 mm up, and its radio end stands 0.9 mm under the seam: stops as high as its middle
    were lost past the seam or bent at 1.13 of 1.5, and with them went the seats under that end. Low stops, and a bare step where
    the seam takes those too."""
    from loadpath.shapes import MeshShape, manifold_from_trimesh, trimesh_from_manifold
    ext = MeshShape(_box([-15, -23, 0], [15, 23, 16]))
    up, down = np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])
    solid = manifold_from_trimesh(_box([-12.5, -21, 4.0], [12.5, 21.4, 5.6]))
    solid = solid - manifold_from_trimesh(_box([-20, 15, 3], [20, 30, 5.3]))                # its far end, 0.3 mm under the seam
    for x in (-12.5, 10.0):
        solid = solid + manifold_from_trimesh(_box([x, -20, 5.5], [x + 2.5, 14, 14.0]))
    parts = [mounts.Part("board", trimesh_from_manifold(solid), mass=0.008, legs=[(up, None)], kind="board")]
    parts[0].com = np.array([0.0, 0.0, 8.0])

    def wall(sg):
        return lambda p: np.maximum.reduce([(d := ext.sdf(p)), -1.2 - d, sg * (np.asarray(p, float).reshape(-1, 3)[:, 2] - 5.6)])
    lost = [lambda p: np.asarray(p, float).reshape(-1, 3)[:, 2] - 5.7, None]
    sh = [mounts.Shell("base", up, wall(1.0), home={"board"}, keep=lost[0]), mounts.Shell("cover", down, wall(-1.0))]
    r = mounts.hold(ext, parts, sh, 1.2, "pla", "fdm", None, 1.0, 1.5)
    ribs = [f for f in r["features"] if f["kind"] == "rib"]
    assert any(f["pts"][:, 1].max() > 19 and f["seat"] for f in ribs), [(f["seat"], f["pts"].mean(axis=0)) for f in ribs]
    b = r["parts"]["board"]
    assert not b["open"] and not b["unbalanced"], (b, r["warnings"])
    assert all(c["pass"] for f in r["features"] for c in f["checks"]), r["warnings"]
    assert all(f["pts"][:, 2].max() < 7.0 for f in ribs)


def test_a_side_chopped_up_by_sockets_still_has_edges():
    """A Raspberry Pi's side of sockets: five straights of 4 to 16 mm, none long enough to count, so nothing was ever tried there
    and the computer was free to slide out through its ports (#166)."""
    P = np.array([[-43, -28], [42, -28], [42, -23], [45, -23], [45, -10], [42, -10], [42, -5], [45, -5], [45, 8], [42, 8], [42, 12],
                  [45, 12], [45, 28], [-43, 28.0]])
    got = mounts._edges(P)
    assert all(e["kind"] == "edge" for e in got)
    right = [e for e in got if e["n"][0] > 0.9]
    assert sorted(round(e["L"]) for e in right) == [4, 5, 5, 13, 13, 16] and sum(e["n"][0] < -0.9 for e in got) == 1
    # a side with a long edge keeps to it
    assert len(mounts._edges(np.array([[0, 0], [40, 0], [40, 4], [44, 4], [44, 30], [0, 30.0]]))) == 4


def test_a_side_cut_by_an_antenna_notch_is_tried_on_both_pieces():
    """A room sensor's board has 7.6 mm of its side at the solid corner, past the notch: the long piece alone put its stops
    on the bar between two rows of slots, which a pull on the cable broke (0.68 of the 1.5 asked)."""
    P = np.array([[-20, 0], [-12.4, 0], [-12.4, 5], [-7, 5], [-7, 0], [20, 0], [26, 8], [26, 60], [-26, 60], [-26, 8.0]])
    low = [e for e in mounts._edges(P) if e["n"][1] < -0.9]
    assert sorted(round(e["L"], 1) for e in low) == [7.6, 27.0]
    assert all(abs(mounts._on(e, 0.0)[0][1]) < 1e-9 for e in low)
    # wherever the outline starts
    assert len(mounts._edges(np.roll(P, 1, axis=0))) == len(mounts._edges(np.roll(P, 4, axis=0))) == len(mounts._edges(P))


def test_a_motor_gets_no_low_stop_where_the_seam_takes_the_tall_one(monkeypatch):
    """A pendant's motor stood on four stops 1 mm up its rim instead of its glued pad, and could still turn about its middle."""
    asked = []

    def at(job, view, part, p, n, w, seat=True, t=None, low=False):
        asked.append(low)
        return ({"seat": seat}, None) if low else (None, mounts._SEAM)
    monkeypatch.setattr(mounts, "_rib_at", at)
    for kind, got in (("motor", None), ("board", {"seat": True})):
        asked.clear()
        assert mounts._rib(None, None, mounts.Part("x", None, kind=kind), None, None, 1.0)[0] == got
        assert asked == ([False] if got is None else [False, True])


def _slid(drop=150.0, plug=0.0):
    """A board dropped into an open FDM box 10 mm over its floor and slid 11 mm into a port, with another part close
    behind it. plug: what a plug pushes it back with, going in."""
    from loadpath.shapes import MeshShape
    ext = MeshShape(_box([-26, -24, -14], [26, 24, 30]))
    cavity = MeshShape(_box([-24.4, -22.4, -12.4], [24.4, 22.4, 40]))
    up = np.array([0.0, 0.0, 1.0])
    back = np.array([0.0, 1.0, 0.0])
    board = mounts.Part("board", _box([-16, -21, -2], [16, 3, -0.4]), mass=0.011, legs=[(back, 11.0), (up, None)], kind="board")
    board.loads = [{"name": "plug", "force": plug * back, "at": [0.0, -21.0, 1.3]}] if plug else []
    cell = mounts.Part("cell", _box([-20, 15, -12], [20, 21, 20]), mass=0.03, legs=[(up, None)], order=1)
    shell = mounts.Shell("whole", up, lambda p: np.maximum(ext.sdf(p), -cavity.sdf(p)), home={"board", "cell"})
    g = {f: drop for f in ("-x", "+x", "-y", "+y", "-z")}
    return board, mounts.hold(ext, [board, cell], [shell], 1.6, "petg", "fdm", up, 1.2, 1.5, g)


def test_a_board_slid_into_its_port_cannot_slide_back():
    """A speaker's amp went in at the top, slid 11.4 mm into its port, and nothing stopped it going back: there was no room
    for a finger laid out behind it (#196). One stands beside each trailing corner and springs in behind it."""
    import trimesh
    board, r = _slid()
    row = r["parts"]["board"]
    assert not row["open"] and not row["unbalanced"], r["warnings"]
    got = [f for f in r["features"] if f["kind"] == "latch"]
    assert len(got) == 2 and all(c["pass"] for f in got for c in f["checks"])
    from loadpath.shapes import trimesh_from_manifold
    for f in got:
        m = trimesh_from_manifold(f["solid"])
        # behind the corner as the board sits, by its catch; out of the way once bent aside by what it was sized to bend
        assert f["solid"].decompose().__len__() == 1
        sx = np.sign(f["p"][0])
        over = (16 - sx * m.vertices[:, 0]).max()
        assert over == pytest.approx(f["catch"], abs=1e-6) and m.vertices[:, 1].min() > 3.0
        assert f["y"] >= over + f["side_gap"]["drawn"] - 1e-6
        # by hand: a cantilever 11 mm tall, half the drop each, across its own width
        N = 0.5 * 0.011 * 9.81 * 150
        sigma = 6 * N * f["arm"] / (f["t"] * f["width"] ** 2)
        push = next(c for c in f["checks"] if c["id"] == "push")
        assert f["load"] == pytest.approx(N, rel=0.15) and 0.8 * sigma < push["stress"] and push["sf"] >= 1.5


def test_a_board_is_stopped_beside_its_socket_not_through_the_wall_between_air_slots():
    """A cable pushed a room sensor's socket sideways. The board's side stops stood 12 mm from it and more, so the push turned
    the board against stops on the 2 mm of wall between two slots (#290). One stands level with the socket."""
    from loadpath.shapes import Box, MeshShape
    ext, cavity = MeshShape(_box([-33, -25, -8], [33, 25, 20])), MeshShape(_box([-31.5, -23.5, -6.5], [31.5, 23.5, 30]))
    slots = [Box([x - 2, y, -3], [x + 2, y + 2, 14]) for x in (-32.3, 32.3) for y in np.arange(-20, 20, 4.0)]
    taken = [Box([-31, min(16 * s, 24 * s), -8], [-2, max(16 * s, 24 * s), 15]) for s in (1, -1)]
    up = np.array([0.0, 0.0, 1.0])
    board = mounts.Part("board", _box([-30, -21, 0], [30, 21, 1.6]), mass=0.012, legs=[(up, None)], kind="board")
    board.loads = [{"name": f"plug{s:+d}", "force": [0, 20.0 * s, 0], "at": [30, 0, 3.0]} for s in (1, -1)]
    shell = mounts.Shell("whole", up, lambda p: np.maximum(np.maximum(ext.sdf(p), -cavity.sdf(p)), -np.min([b.sdf(p) for b in slots], axis=0)),
                         home={"board"}, ports=slots, avoid=taken)
    drop = {f: 40.0 for f in ("-x", "+x", "-y", "+y", "-z")}
    r = mounts.hold(ext, [board], [shell], 1.5, "petg", "fdm", up, 1.2, 1.5, drop)
    job = r["job"]
    ribs = [f for f in r["features"] if f["kind"] == "rib"]
    for side in (1, -1):
        assert max(f["p"][0] for f in ribs if f["n"][1] * side > 0.7) > 28.0
    apart, *_ = mounts._rounds(job, job.views["whole"], board, drop)[2:]
    was, now = (mounts._on_walls(job, job.views["whole"], board, fs, drop) for fs in (apart, ribs))
    assert now < 0.6 * was and now < 6.0


def test_a_finger_in_the_boards_way_in_is_in_the_finished_part(tmp_path):
    """The finger's tooth stands in the board's own way in, to be pushed aside by it. That way in was cut from the part, tooth
    and all: a speaker's finished amplifier slid 9 mm back out of its port (#196)."""
    import manifold3d as m3d
    from loadpath.enclosure import paths_into_skin
    from loadpath.reconstruct import _take_out
    from loadpath.sharp import exact_manifold
    from loadpath.spec import study_from_dict
    board, r = _slid()
    study = {"name": "slid", "material": "petg", "designSpace": {"type": "box", "min": [-26, -24, -14], "max": [26, 24, 42]},
             "supports": [{"shape": {"type": "box", "min": [-26, -24, -14], "max": [26, 24, -13]}}],
             "keepOut": [{"id": "board", "body": True, "shape": {"type": "box", "min": [-16, -21, -2], "max": [16, 3, -0.4]},
                          "insertFrom": [{"toward": "+y", "length": 11.0}, "+z"]}],
             "loadCases": [{"name": "drop", "loads": [{"region": "mount-board", "force": [0, 10, 0]}]}]}
    mounts.into_study(study, r, str(tmp_path), {"board": "whole", "cell": "whole"})
    assert paths_into_skin(study, str(tmp_path), mounts=True)["mount-board"] < 0.05
    st = study_from_dict(study, base_dir=str(tmp_path))
    part = _take_out(m3d.Manifold.batch_boolean([exact_manifold(p.shape) for p in st.preserve], m3d.OpType.Add), st, st.keep_out)
    teeth = [f for f in r["features"] if f["kind"] == "latch"]
    assert len(teeth) == 2 and all((f["solid"] - part).volume() < 0.05 for f in teeth)
    # what the board does not push aside is still cut: the way in itself is as open as it was
    way = study["keepOut"][0].pop("springs")
    assert way["path"].endswith("springs-board.stl")
    assert paths_into_skin(study, str(tmp_path), mounts=True)["mount-board"] > 2.0


def test_an_upright_cell_is_kept_by_curved_arms_that_carry_its_drops():
    """A speaker's 18650 stood in a board's way in, stopped only 1 mm up its front, and two flat hooks of 5 x 2.4 mm over its
    top took 77 N: 0.50 of the 1.5 asked (#196). Curved arms stand on the front of its back ribs, each as wide and thick as
    its load, its lip's lever and a push at its tip ask."""
    import trimesh
    from loadpath.shapes import MeshShape, trimesh_from_manifold
    ext = MeshShape(_box([-26, -24, -50], [26, 24, 60]))
    cavity = MeshShape(_box([-24.4, -22.4, -48.4], [24.4, 22.4, 70]))
    up = np.array([0.0, 0.0, 1.0])
    cell = mounts.Part("cell", trimesh.creation.cylinder(9.2, 65.0, sections=96, transform=trimesh.transformations.translation_matrix(
        [0, 9.0, -14.4])), mass=0.046, legs=[(up, None)], kind="can", order=1)
    amp = mounts.Part("amp", _box([-16, -22, -37], [16, 2, -35.4]), mass=0.01, legs=[(up, None)], kind="board")
    shell = mounts.Shell("whole", up, lambda p: np.maximum(ext.sdf(p), -cavity.sdf(p)), home={"cell", "amp"})
    r = mounts.hold(ext, [amp, cell], [shell], 1.6, "petg", "fdm", up, 1.2, 1.5, {f: 150.0 for f in ("-x", "+x", "-y", "+y", "-z")})
    assert not r["parts"]["cell"]["open"] and not r["parts"]["cell"]["unbalanced"], r["warnings"]
    arms = [f for f in r["features"] if f["kind"] == "clip" and f["part"] == "cell"]
    assert 2 <= len(arms) <= 3 and max(f["load"] for f in arms) > 20.0
    for f in arms:
        assert all(c["pass"] for c in f["checks"]), f["checks"]
        m = trimesh_from_manifold(f["solid"])
        d = np.linalg.norm(m.vertices[:, :2] - [0, 9.0], axis=1)
        side = m.vertices[:, 2] < 18.0
        # the same gap all round the can, and a lip over its rim by the catch
        assert d[side].min() == pytest.approx(9.2 + f["gap"]["drawn"], abs=0.03)
        assert d.min() == pytest.approx(9.2 - f["catch"], abs=0.03)


def test_a_curved_arms_section_is_a_ring_sectors():
    """By hand: a half ring of radii 9 and 10 has area 9.5 pi and its centroid 4 (r2^3 - r1^3) / (3 pi (r2^2 - r1^2)) out."""
    A, c, I, inner, outer = mounts._sector(9.0, 1.0, np.pi / 2)
    assert A == pytest.approx(9.5 * np.pi) and c == pytest.approx(4 * 271 / (3 * np.pi * 19))
    assert I == pytest.approx(np.pi / 8 * (10 ** 4 - 9 ** 4) - A * c ** 2) and inner == pytest.approx(c) and outer == pytest.approx(10 - c)


def _in_its_port(*behind):
    """What `mounts.hold` takes for a 17.8 x 21 mm dev board, its four corners round, 11 mm up in a box, its socket 1.5 mm past
    its edge and 0.5 mm into a port, the plug's 20 N in and out. The wall round the port is the cover's. behind: boxes past its far edge."""
    import manifold3d as m3d

    from loadpath.shapes import MeshShape, trimesh_from_manifold

    def cube(lo, hi):
        return m3d.Manifold.cube([b - a for a, b in zip(lo, hi)]).translate(lo)
    up = np.array([0.0, 0.0, 1.0])
    flat = m3d.CrossSection.square([13.8, 17.0], True).offset(2.0, m3d.JoinType.Round, circular_segments=32).extrude(1.6)
    board = mounts.Part("board", trimesh_from_manifold(flat.translate([0, 0, 10]) + cube([-4.5, -12, 11.6], [4.5, -4.6, 14.8])),
                        mass=0.004, legs=[(up, None)], kind="board", com=np.array([0.0, -1.0, 11.5]))
    board.loads = [{"name": n, "force": [0.0, N, 0.0], "at": [0.0, -12.0, 13.2]} for n, N in (("insert", 20.0), ("withdraw", -20.0))]
    parts = [board, *(mounts.Part(f"motor-{i}", _box(lo, hi), mass=0.002, holds=False) for i, (lo, hi) in enumerate(behind))]
    ext, port = MeshShape(_box([-20, -12.3, 0], [20, 30, 20])), MeshShape(_box([-5, -15, 11], [5, -8, 15.4]))

    def wall(s):
        return lambda p: np.maximum.reduce([ext.sdf(p), -1.0 - ext.sdf(p), s * (np.asarray(p, float).reshape(-1, 3)[:, 2] - 8.0), -port.sdf(p)])
    return ext, parts, [mounts.Shell("base", up, wall(1.0), home={"board"}), mounts.Shell("cover", -up, wall(-1.0))], 1.0, "pa12", "mjf", None, 1.0, 2.0


def test_a_dev_board_is_stopped_by_its_shoulders_beside_its_socket():
    """Its socket's nose, the only long straight of that side, stands in the port with no wall behind it; the board's own edge
    each side of it is 2.5 mm long and 1.5 mm further back. A puck's XIAO had nothing there (#250), this one two fingers 10 mm
    tall at its corners that broke at 0.17 of their margin."""
    r = mounts.hold(*_in_its_port())
    got = [f for f in r["features"] if f["n"] @ [0, 1] > 0.9 and f["shell"] == "cover"]                 # (the cover looks at it from above)
    assert sorted(np.sign(f["p"][0]) for f in got) == [-1, 1] and all(5.0 < abs(f["p"][0]) < 7.0 for f in got)
    assert not r["warnings"] and not r["parts"]["board"]["unbalanced"] and all(c["pass"] for f in r["features"] for c in f["checks"])


def test_two_corners_share_a_push_that_one_rib_cannot_carry(monkeypatch):
    """A motor left a puck's board 4 mm of its far edge, and one rib there, 11 mm tall, took the plug's 20 N at a third of its
    margin. Its two round corners were free (#250)."""
    ext, parts, shells, *rest = _in_its_port(([-3, 10.7, 0], [9.5, 18, 10.8]), ([-7, 13, 0], [-3, 18, 10.8]))
    drop = {f: mounts._KNOCK_G for f in ("-x", "+x", "-y", "+y", "-z", "+z")}
    for p in parts:
        p.levels, p.pads, p.g = {}, {}, drop
    job = mounts._Job(ext, parts, shells, *rest)
    tried, rounds = [], mounts._rounds
    monkeypatch.setattr(mounts, "_rounds", lambda *a, **k: tried.append(rounds(*a, **k)) or tried[-1])
    ribs, _why = mounts._home_ribs(job, job.views["base"], parts[0], drop)
    assert tried[0][0] == 0 and tried[0][1] < 1.0                        # (without its corners; 0.33 with a rib a wall thick, 0.98 at its broadest)
    assert min(mounts._met(c) for f in ribs for c in f["checks"]) >= 1.0
    assert any(f["n"] @ [0, 1] > 0.6 and abs(f["n"][0]) > 0.6 for f in ribs)


def test_a_round_board_with_notches_gets_a_stop_facing_each_side():
    """A pendant's board: with notches in its rim the four places an even way round fell so that two stops askew were all it had
    toward -y, 1 mm of sliding between them."""
    import manifold3d as m3d
    import trimesh

    from loadpath.shapes import MeshShape, trimesh_from_manifold
    ext = MeshShape(trimesh.creation.cylinder(12.6, 10.0, sections=128))
    disc = m3d.Manifold.cylinder(1.0, 10.8, 10.8, 96).rotate((0, 0, 33.0))
    for deg in (200.0, 222.0):
        disc -= m3d.Manifold.cylinder(3.0, 1.6, 1.6, 32).translate((9.6, 0, -1.0)).rotate((0, 0, deg))
    up = np.array([0.0, 0.0, 1.0])
    board = mounts.Part("board", trimesh_from_manifold(disc), mass=0.004, legs=[(up, None)], kind="board")
    board.com = board.mesh.bounds.mean(axis=0)
    shell = mounts.Shell("whole", up, lambda p: np.maximum(d := ext.sdf(p), -0.8 - d), home={"board"})
    board.levels, board.pads, board.g = {}, {}, {w: 150.0 for w in ("-x", "+x", "-y", "+y", "-z", "+z")}
    job = mounts._Job(ext, [board], [shell], 0.8, "pa12", "mjf", None, 0.8, 1.5)
    ribs = mounts._rounds(job, job.views["whole"], board, board.g)[2]
    for d in np.vstack([np.eye(2), -np.eye(2)]):
        assert max(float(f["n"] @ d) for f in ribs) > 0.6, [f["n"] for f in ribs]


def test_round_corners_take_a_stop_and_sharp_ones_do_not():
    a = np.radians(np.arange(0, 91, 15))
    arc = 4 * np.column_stack([np.cos(a), np.sin(a)])
    turn = [np.array([[c, -s], [s, c]]) for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1))]
    ring = np.vstack([arc @ m.T + np.array(o) for m, o in zip(turn, ([16, 11], [-16, 11], [-16, -11], [16, -11]))])
    got = mounts._corners(ring, mounts._edges(ring), 1.0)
    assert len(got) == 4
    for c in got:
        p, n = mounts._on(c, 0.5 * c["L"])
        assert abs(n[0]) == pytest.approx(abs(n[1])) and np.abs(p) == pytest.approx(np.array([16, 11]) + 4 / math.sqrt(2), abs=0.05)
    sharp = np.array([[20.0, -15], [20, 15], [-20, 15], [-20, -15]])
    assert not mounts._corners(sharp, mounts._edges(sharp), 1.0)


def test_a_board_over_a_window_its_display_closes_is_stopped_from_the_other_half():
    """A watch's board, 1 mm thick with its display 0.28 mm behind it in a window wider than the board: the display goes in
    past its edge, so its own half can have no stop there, and the other half's ran into the window's phantom floor."""
    from loadpath.shapes import MeshShape
    ext = MeshShape(_box([-24, -19, -8], [24, 19, 6]))
    window = MeshShape(_box([-20, -16.5, 2.9], [20, 16.5, 9]))

    def half(sg):
        def sdf(p):
            p = np.asarray(p, float).reshape(-1, 3)
            d = ext.sdf(p)
            return np.maximum.reduce([d, -1.2 - d, sg * p[:, 2], -window.sdf(p)])
        return sdf

    def kept(sg):
        def sdf(p):
            p = np.asarray(p, float).reshape(-1, 3)
            d = ext.sdf(p)
            return np.maximum(d, np.minimum.reduce([sg * p[:, 2], d + 1.4, window.sdf(p)]))
        return sdf
    # (the base holds the display, its opening way down; the cover is under it)
    sh = [mounts.Shell(k, np.array([0, 0, -s]), half(-s), home=h, keep=kept(-s), shut=[window])
          for k, s, h in (("base", 1.0, {"board", "display"}), ("cover", -1.0, set()))]
    down = [(np.array([0.0, 0.0, -1.0]), None)]
    parts = [mounts.Part("display", _box([-19.7, -16.2, 4.2], [19.7, 16.2, 6]), mass=0.007, legs=down, holds=False),
             mounts.Part("board", _box([-18, -15, 2.92], [18, 15, 3.92]), mass=0.007, legs=down, order=1, kind="board")]
    for p in parts:
        p.com = p.mesh.bounds.mean(axis=0)
    r = mounts.hold(ext, parts, sh, 1.2, "petg", "fdm", None, 0.8, 1.5, {f: 300.0 for f in ("-x", "+x", "-y", "+y", "-z", "+z")})
    b = r["parts"]["board"]
    side = [f for f in r["features"] if f["kind"] == "rib" and f["shell"] == "cover"]
    assert side and not {"-x", "+x"} & set(b["open"])
    for f in side:
        top = f["poly"][: len(f["poly"]) // 2, 1]
        assert top[0] == max(top) and top[-1] < top[0] - 0.5 and all(c["pass"] for c in f["checks"])
        assert f["peak"]["stop"] > 0                   # the push it was sized for: two of them joined into one are sized by it again


def test_a_window_its_part_closes_is_neither_a_hole_nor_a_wall():
    """A display flush in its window closes it, a socket 5 mm behind its port does not, and an empty slot is a port."""
    from loadpath.shapes import MeshShape
    ext = MeshShape(_box([-24, -19, -8], [24, 19, 8]))

    def hole(lo, hi):
        return {"shape": {"type": "box", "min": lo, "max": hi}, "inward": "-z", "depth": 1.4}
    skin = {"thickness": 1.2, "openings": [hole([x - 5, -5, 6.8], [x + 5, 5, 9]) for x in (-14, 0, 14)]}
    solids = [_box([-18.8, -4.8, 6], [-9.2, 4.8, 8]), _box([-4.8, -4.8, 0], [4.8, 4.8, 6])]
    got = shells._open_ports({"skin": skin}, solids, ext, 1.2, None)
    at = [[round(float(np.mean([b[0] for b in c.bounds()]))) for c in row] for row in got]
    assert at == [[14], [0], [-14]]


@pytest.mark.parametrize("gap, by", [(0.4, "pad:display"), (0.1, None)])
def test_a_display_stops_nothing_hard(gap, by):
    """Its glass takes no point load: a watch's board leaned on it. Foam on its back, which spreads the load, or nothing."""
    from loadpath.shapes import MeshShape
    part = mounts.Part("lamp", _box([-6, -6, -2], [6, 6, 2]), mass=0.01, kind="part")
    screen = mounts.Part("display", _box([-12, -12, 2 + gap], [12, 12, 4 + gap]), mass=0.01, kind=mounts.part_kind({"id": "display"}), holds=False)
    job = mounts._Job(MeshShape(_box([-20, -20, -12], [20, 20, 12])), [part, screen],
                      [mounts.Shell("base", np.array([0, 0, 1.0]), lambda p: np.full(len(p), 1.0), home={"lamp"})], 1.2, "pa12", "mjf", None, 1.2, 1.5)
    part.pads = {}
    got = mounts._report(job, part, [], {"+z": 300.0}, {}, job.views["base"].shell, [])
    assert [q["by"] for q in got["stops"]["+z"]] == ([by] if by else []) and ("+z" in got["open"]) == (by is None)


def test_a_side_rib_further_off_than_the_wall_is_not_drawn():
    """A music player's pin strips stand in slots 0.16 mm off, and six ribs beside its board stood at 0.43 to 0.64: nothing ever
    reached them. Not one it rests on, nor one nearer than the wall."""
    from loadpath.shapes import MeshShape
    board = mounts.Part("board", _box([-18.7, -12, -1], [10, 12, 0.6]), mass=0.006, kind="board")
    ext = MeshShape(_box([-20, -20, -12], [20, 20, 12]))
    job = mounts._Job(ext, [board], [mounts.Shell("base", np.array([0, 0, 1.0]), lambda p: np.maximum(ext.sdf(p), -1.2 - ext.sdf(p)))], 1.2, "pa12", "mjf", None, 1.0, 1.5)

    def rib(gap, *what):
        return {"kind": "rib", "gap": {"drawn": gap}, "contacts": [{"what": w, "d": mounts._vec(q)} for w, q in what]}
    idle, close, seated, other = (rib(0.45, ("stop", "-x")), rib(0.15, ("stop", "-x")), rib(0.45, ("stop", "-x"), ("seat", "-z")), rib(0.45, ("stop", "+x")))
    assert [f is idle for f in mounts._never_reached(job, board, [idle, close, seated, other])] == [True]
