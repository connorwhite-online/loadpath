# ci-group: enclosure
"""An opening given as a box is cut as the shape of the part that shows in it (portshape.py)."""
import json
import os

import numpy as np
import pytest

pytest.importorskip("manifold3d")
pytest.importorskip("shapely")

import manifold3d as m3d  # noqa: E402
import trimesh  # noqa: E402

from loadpath.placement import _axis_vec  # noqa: E402
from loadpath.portshape import corners, drawn, follow_parts, grip_gap, let_parts_in, let_plugs_in, port_gap  # noqa: E402
from loadpath.shapes import Box, MeshShape, Slot, shape_from_spec, sweep, trimesh_from_manifold  # noqa: E402
from loadpath.sharp import exact_manifold  # noqa: E402
from loadpath.spec import skin_openings  # noqa: E402

SKIN, SIZE = 1.2, (8.94, 3.16)
PORT = {"type": "box", "min": [-6.0, -21.0, -2.0], "max": [6.0, -17.0, 4.0]}


def _slot(size, y0, y1, z=0.0):
    return Slot([0, (y0 + y1) / 2, z], "y", size, y1 - y0).to_manifold()


def _case(tmp_path, socket=None, cut=None, port=PORT, split=True, rotate="none", recess=0.2, connector="usb-c", **more):
    """A plain 60 x 40 x 20 mm block with a socket on a board behind its -y wall: (rows, warnings, opening, exterior)."""
    ext = m3d.Manifold.cube((60, 40, 20), True)
    ext = MeshShape(trimesh_from_manifold(ext if cut is None else ext - cut))
    socket = socket if socket is not None else _slot(SIZE, 0.0, 7.3, 1.58) - _slot((8.34, 2.56), -1.0, 6.2, 1.58)
    for name, m in (("usbc", socket), ("board", m3d.Manifold.cube((30, 20, 1.6)).translate((-15, 1, -1.6)))):
        trimesh_from_manifold(m).export(tmp_path / f"{name}.stl")
    shape = lambda n: {"type": "mesh", "path": str(tmp_path / f"{n}.stl")}
    comps = [{"id": "board", "shape": shape("board"), "rotate": rotate},
             {"id": "usbc", "shape": shape("usbc"), "installedOn": "board", **({"connector": connector} if connector else {}),
              "alignTo": {"opening": "port", "face": "-y", "recess": recess}, **more}]
    ops = [{"id": "port", "shape": dict(port), "inward": "+y", "depth": SKIN + 0.2}]
    rows, warn = follow_parts(ops, comps, ext, SKIN, str(tmp_path / "cad"), split=split, material="pa12", process="sls")
    return rows[0], warn, ops[0], ext


def _off(part, want, y):
    """Worst distance, mm, between the hole through `part` at y and the outline `want` ([long, short] about [0, 1])."""
    from shapely.geometry import Polygon

    cut = part.section([0, 1, 0], [0, y, 0])
    hole = min((Polygon(q[:, [0, 2]]) for q in cut.discrete), key=lambda p: p.area)
    s = Slot([0, 0, 0], "y", want, 1.0).outline() + [0, 1.0]
    return hole.exterior.hausdorff_distance(Polygon(s).exterior)


@pytest.mark.parametrize("block", [False, True])
def test_a_port_given_as_a_box_is_cut_round_its_socket(tmp_path, block):
    socket = m3d.Manifold.cube((8.94, 7.3, 3.16)).translate((-4.47, 0, 0)) if block else None
    row, warn, o, ext = _case(tmp_path, socket)
    gap = port_gap({"id": "usbc"}, (8.94, 7.3, 3.16), {"id": "board"}, (30, 20, 1.6), "pa12", "sls", [0, 1, 0])[0]
    assert 0.3 < gap < 0.6 and not warn
    want = [SIZE[0] + 2 * gap, SIZE[1] + 2 * gap]
    assert row["shape"] == "part" and row["follows"]["part"] == "usbc" and o["shape"]["type"] == "slot"
    assert ("box" in row["follows"]["from"]) is block
    assert np.allclose(o["shape"]["size"], want, atol=0.01) and row["asked"] == {"x": 12.0, "z": 6.0}
    half = exact_manifold(ext) - exact_manifold(Box([-28.8, -18.8, -8.8], [28.8, 18.8, 8.8]))
    before = trimesh_from_manifold(half - exact_manifold(skin_openings([{**o, "shape": PORT}], ext)[0]))
    after = trimesh_from_manifold(half - exact_manifold(skin_openings([o], ext)[0]))
    for y in (-19.9, -19.4, -18.9):
        assert _off(before, want, y) > 1.0 and _off(after, want, y) < 0.01


def test_a_drawn_port_is_the_designers(tmp_path):
    """Round or square, drawn inside the opening or right at its edge, let in part of the way or cut through."""
    lo, hi = np.array(PORT["min"]), np.array(PORT["max"])
    square = m3d.Manifold.cube(tuple(hi - lo)).translate(tuple(lo))
    let_in = m3d.Manifold.cube((12.0, 2.0, 6.0)).translate((-6.0, -21.0, -2.0))
    for cut, odd in ((_slot((10, 4.2), -21, -17, 1.0), False), (square, True), (let_in, True)):
        row, warn, o, _ = _case(tmp_path, cut=cut)
        assert row["shape"] == "drawn" and o["shape"] == PORT
        assert bool(warn) is odd, warn
        assert not odd or "square port" in warn[0]


def test_a_curved_wall_with_nothing_drawn_is_not_a_port():
    ball = trimesh_from_manifold(m3d.Manifold.sphere(20.0, 96))
    port = shape_from_spec(PORT)
    assert drawn(MeshShape(ball), port, 1) is None
    assert drawn(MeshShape(trimesh_from_manifold(m3d.Manifold.sphere(20.0, 96) - port.to_manifold())), port, 1) == "edge"


def test_openings_that_are_left_as_asked(tmp_path):
    slot = {"type": "slot", "center": [0, -19, 1], "axis": "y", "size": [11, 5], "length": 4}
    assert "its own shape" in _case(tmp_path, port=slot)[0]["why"]
    assert "way in" in _case(tmp_path, split=False)[0]["why"]
    square = m3d.Manifold.cube((8.94, 7.3, 3.16)).translate((-4.47, 0, 0))
    assert "square there" in _case(tmp_path, square, connector="usb-a", id="plug")[0]["why"]
    big = m3d.Manifold.cylinder(7.3, 8.0, 8.0, 64).rotate((-90, 0, 0)).translate((0, 0, 1))
    assert "bigger" in _case(tmp_path, big, connector=None, id="lens")[0]["why"]
    assert "behind the wall" in _case(tmp_path, big, connector=None, id="lens", recess=1.5)[0]["why"]


def test_a_round_button_gets_a_round_hole(tmp_path):
    cap = m3d.Manifold.cylinder(5.0, 2.0, 2.0, 128).rotate((-90, 0, 0)).translate((0, 0, 1))
    row, _, o, _ = _case(tmp_path, cap, connector=None, id="button", recess=-0.5)
    s = shape_from_spec(o["shape"])
    assert row["shape"] == "part" and np.allclose(s.size, s.size[0]) and 4.2 < s.size[0] < 5.2


def test_what_was_asked_is_said_when_it_is_too_small(tmp_path):
    small = {"type": "box", "min": [-4.6, -21, -0.7], "max": [4.6, -17, 2.7]}
    row, warn, _, _ = _case(tmp_path, port=small)
    assert row["cut"]["x"] > 9.2 and "9.2 x 3.4 mm was asked" in warn[0] and "fits, but not with" in warn[0]
    small["max"][0] = 4.0
    assert "does not fit" in _case(tmp_path, port=small)[1][0]


def test_a_deep_socket_lets_its_plug_in(tmp_path):
    row, warn, o, _ = _case(tmp_path, recess=1.0)
    grip = grip_gap({}, (12.35, 6.5), "pa12", "sls", [0, 1, 0])[0]
    assert grip == pytest.approx(0.3 + 0.2 + 0.075, abs=0.01)                     # the wall, the socket on its board, a printed hole's closing
    assert "overmould" in row["follows"]["from"] and np.allclose(o["shape"]["size"], [12.35 + 2 * grip, 6.5 + 2 * grip], atol=0.01) and "was asked" in warn[0]
    row, warn, o, _ = _case(tmp_path, recess=0.4)
    assert o["shape"]["size"][0] < 11 and "0.4 mm in" in warn[0]


def test_a_drawn_port_is_opened_for_its_plug_where_asked(tmp_path):
    """A port with air slots beside and above it: the slots keep a bar of wall round the new hole, and nothing else changes."""
    cut = _slot((9.6, 3.6), -21, -18.8, 1.58)
    for x in (-15, -8, 8, 15):
        cut += Slot([x, -19.9, 1.58], "y", (3.6, 2.0), 2.2, long="z").to_manifold()
    for x in (-3, 0, 3):
        cut += Slot([x, -19.9, 7.0], "y", (4.0, 2.0), 2.2, long="z").to_manifold()
    row, warn, o, ext = _case(tmp_path, cut=cut, recess=1.0)
    assert row["shape"] == "drawn" and "enters" in warn[0]
    comps = [{"id": "usbc", "alignTo": {"opening": "port", "face": "-y", "recess": 1.0}}]
    ops = [{"id": "port", "shape": dict(PORT), "inward": "+y", "depth": SKIN + 0.2, "plug": "enters"},
           {"id": "slots", "shape": {"type": "box", "min": [-20, -21, 4.5], "max": [20, -18.8, 9.5]}, "inward": "+y", "depth": SKIN + 0.2}]
    new, rows = let_plugs_in(ops, comps, ext, SKIN, 1.2, str(tmp_path), material="pa12", process="sls")
    size = shape_from_spec(ops[0]["shape"]).size
    assert "plug" not in ops[0] and rows["port"]["closed"] == 2 and rows["port"]["cutBack"] == 3
    assert new.mesh.is_watertight and np.allclose(size, [13.5, 7.65], atol=0.02)
    was, now = (exact_manifold(e) for e in (ext, new))
    # the slots' own opening gives up what was closed
    assert (exact_manifold(shape_from_spec(ops[1]["shape"])) ^ (now - was)).volume() < 0.01                # of 25 mm^3
    near = Slot([0, -19.9, 1.58], "y", [v + 2.4 for v in size], 2.0, long="x").to_manifold() - exact_manifold(shape_from_spec(ops[0]["shape"]))
    assert (near - now).trim_by_plane((0, 1, 0), -20.0).volume() < 0.02                 # a bar of wall all round
    far = ((was - now) + (now - was)) - Slot([0, -19.9, 1.58], "y", (22.0, 16.0), 4.0, long="x").to_manifold()
    assert far.volume() < 0.02                                                          # the corners the mesh gave up
    assert let_plugs_in([{"id": "port", "shape": dict(PORT), "inward": "+y", "depth": 1.4}], comps, ext, SKIN, 1.2, str(tmp_path)) == (None, {})


def test_a_turned_board_turns_its_port(tmp_path):
    """The socket faces -y in its board's own frame, and the port is in the +x wall."""
    row, _, o, _ = _case(tmp_path, rotate="z")
    ops = [{"id": "port", "shape": {"type": "box", "min": [28, -6, -3], "max": [31, 6, 3]}, "inward": "-x", "depth": 1.4}]
    comps = [{"id": i, "shape": {"type": "mesh", "path": str(tmp_path / f"{i}.stl")}, **more} for i, more in (
        ("board", {"rotate": "z"}), ("usbc", {"installedOn": "board", "alignTo": {"opening": "port", "face": "-y"}}))]
    ext = MeshShape(trimesh.creation.box((60, 40, 20)))
    rows, _ = follow_parts(ops, comps, ext, SKIN, str(tmp_path), split=True, material="pa12", process="sls")
    s = shape_from_spec(ops[0]["shape"])
    assert rows[0]["shape"] == "part" and abs(s.long[1]) == 1 and np.allclose(s.size, shape_from_spec(o["shape"]).size, atol=0.01)


def test_a_part_that_looks_out_of_a_second_opening_is_cut_round_where_it_will_be(tmp_path):
    row, _, _, _ = _case(tmp_path)
    lens = trimesh.creation.cylinder(1.5, 12.0, sections=128).apply_translation([4.0, 10.0, 6.0])
    lens.export(tmp_path / "lens.stl")
    ops = [{"id": "port", "shape": dict(PORT), "inward": "+y", "depth": 1.4},
           {"id": "window", "shape": {"type": "box", "min": [0.5, -13.5, 8.0], "max": [7.5, -6.5, 11.0]}, "inward": "-z", "depth": 1.4}]
    path = lambda i: {"type": "mesh", "path": str(tmp_path / f"{i}.stl")}
    comps = [{"id": "board", "shape": path("board"), "rotate": "none"},
             {"id": "usbc", "shape": path("usbc"), "installedOn": "board", "alignTo": {"opening": "port", "face": "-y", "recess": 0.2}},
             {"id": "lens", "shape": path("lens"), "installedOn": "board", "through": ["window"]}]
    ext = MeshShape(trimesh.creation.box((60, 40, 20)))
    rows, _ = follow_parts(ops, comps, ext, SKIN, str(tmp_path), split=True, material="pa12", process="sls")
    s = shape_from_spec(ops[1]["shape"])
    assert rows[1]["shape"] == "part" and np.allclose(s.center[:2], [4.0, -9.8], atol=0.05) and 3.4 < s.size[0] < 4.4


def test_a_part_that_carries_its_mouth(tmp_path):
    """partrecord.Mouth, as a brief carries it: a D-shaped socket keeps its D, in a mesh."""
    from shapely.geometry import Polygon, box
    d = Polygon(np.array([[-4, -1.5], [4, -1.5], [4, 0.5], [3, 1.5], [-3, 1.5], [-4, 0.5]]))
    mouth = {"face": "-y", "centre": [0, 0, 1.58], "outline": np.asarray(d.exterior.coords).tolist(), "connector": "hdmi"}
    row, _, o, _ = _case(tmp_path, m3d.Manifold.cube((8, 7, 3)).translate((-4, 0, 0.08)), connector="hdmi", id="hdmi", mouth=mouth)
    assert row["shape"] == "part" and o["shape"]["type"] == "mesh" and os.path.exists(o["shape"]["path"])
    m = trimesh.load(o["shape"]["path"])
    assert m.is_watertight and not m.contains([[4.3, -19, 2.7]])[0] and m.contains([[-4.2, -19, -0.5]])[0]


def test_slot_is_exact():
    s = shape_from_spec(json.loads(json.dumps({"type": "slot", "center": [1, 2, 3], "axis": "y", "size": [9, 3.2], "length": 4})))
    m = trimesh_from_manifold(exact_manifold(s))
    a = (9 - 3.2) * 3.2 + np.pi * 1.6 ** 2
    assert m.is_watertight and abs(m.volume - 4 * a) < 2e-3 * 4 * a and np.allclose(m.bounds, np.array(s.bounds()), atol=2e-3)
    assert shape_from_spec(s.to_spec()).to_spec() == s.to_spec()
    # no facet shows: neighbours round an end turn by 3 degrees at most
    side = np.degrees(m.face_adjacency_angles)
    assert side[(side > 1e-3) & (side < 60)].max() <= 3.01
    P = np.random.default_rng(0).uniform([-6, -2, -1], [8, 6, 7], (2000, 3))
    d = trimesh.proximity.signed_distance(m, P)
    assert np.abs(s.sdf(P) + d).max() < 3e-3
    long = sweep(s, _axis_vec("+y"), 2.0)
    assert isinstance(long, Slot) and np.allclose(long.bounds()[1], np.array(s.bounds()[1]) + [0, 2, 0])
    with pytest.raises(ValueError, match="long, short"):
        shape_from_spec({"type": "slot", "center": [0, 0, 0], "size": [3, 9], "length": 1})


def test_a_block_that_is_a_connector_gets_its_standards_shell(tmp_path):
    """An HDMI socket drawn as a block: its D, slanted below, the way up its board says."""
    from loadpath.portopenings import outline
    block = m3d.Manifold.cube((15, 7, 5.5)).translate((-7.5, 0, 0.0))
    port = {"type": "box", "min": [-9.0, -21.0, -3.0], "max": [9.0, -17.0, 5.0]}
    row, _, o, _ = _case(tmp_path, block, port=port, connector="HDMI", id="tv")
    m = trimesh.load(o["shape"]["path"])
    v = np.array(outline("hdmi-a", nominal=True)[0])
    foot = np.ptp(v[np.abs(v[:, 1] - v[:, 1].min()) < 0.05][:, 0]), np.ptp(v[np.abs(v[:, 1] - v[:, 1].max()) < 0.05][:, 0])
    at = lambda z: np.ptp(m.section([0, 0, 1], [0, 0, z]).vertices[:, 0])
    assert row["follows"]["connector"] == "hdmi-a" and "standard" in row["follows"]["from"]
    assert (foot[0] < foot[1]) == (at(m.bounds[0][2] + 0.3) < at(m.bounds[1][2] - 0.3))


def test_corners():
    from shapely.geometry import Point, box
    assert abs(corners(box(0, 0, 9, 3))) < 1e-9 and abs(corners(Point(0, 0).buffer(2, quad_segs=64)) - 1) < 0.01


def test_a_part_given_its_place_is_found_in_the_wall(tmp_path):
    """No rule says what shows in the opening: the socket stands in the wall there, its board only behind it."""
    socket = _slot(SIZE, -19.8, -12.5, 1.0)
    trimesh_from_manifold(socket).export(tmp_path / "s.stl")
    trimesh_from_manifold(m3d.Manifold.cube((30, 20, 1.6)).translate((-15, -18.6, -1.2))).export(tmp_path / "b.stl")
    comps = [{"id": i, "shape": {"type": "mesh", "path": str(tmp_path / f"{i}.stl")}, "place": "given", **m}
             for i, m in (("b", {}), ("s", {"installedOn": "b", "connector": "usb-c"}))]
    ops = [{"id": "port", "shape": dict(PORT), "inward": "+y", "depth": 1.4}]
    rows, warn = follow_parts(ops, comps, MeshShape(trimesh.creation.box((60, 40, 20))), SKIN, str(tmp_path), split=True)
    assert rows[0]["shape"] == "part" and rows[0]["follows"]["part"] == "s" and np.allclose(ops[0]["shape"]["center"], [0, -19, 1], atol=1e-3)


def _alone(tmp_path, size, **more):
    """A box opening `size` (x, z) in the block's -y wall with nothing behind it but a battery: (row, warnings, opening, exterior)."""
    ext = MeshShape(trimesh_from_manifold(m3d.Manifold.cube((60, 40, 20), True)))
    w, h = np.array(size) / 2
    ops = [{"id": "port", "shape": {"type": "box", "min": [-w, -21, 1 - h], "max": [w, -17, 1 + h]}, "inward": "+y", "depth": SKIN + 0.2, **more}]
    rows, warn = follow_parts(ops, [{"id": "cell", "size": [30, 20, 5]}], ext, SKIN, str(tmp_path / "cad"), split=True, material="pa12", process="sls")
    return rows[0], warn, ops[0], ext


def test_a_port_named_with_no_part_in_it_comes_out_as_its_shell_and_an_unnamed_one_is_asked_about(tmp_path):
    row, warn, o, ext = _alone(tmp_path, (9.4, 3.8), connector="USB-C")
    assert row["shape"] == "named" and not warn and row["cut"] == {"x": pytest.approx(9.4, abs=0.01), "z": pytest.approx(3.62, abs=0.01)}
    half = exact_manifold(ext) - exact_manifold(Box([-28.8, -18.8, -8.8], [28.8, 18.8, 8.8]))
    after = trimesh_from_manifold(half - exact_manifold(skin_openings([o], ext)[0]))
    assert _off(after, [9.4, 3.62], -19.4) < 0.01
    turned = _alone(tmp_path, (3.8, 9.4), connector="usb-c")[0]
    assert turned["cut"] == {"x": pytest.approx(3.62, abs=0.01), "z": pytest.approx(9.4, abs=0.01)}
    row, warn, o, _ = _alone(tmp_path, (9.4, 3.8))                                # nothing says it is one: left square, and asked
    assert row["shape"] == "given" and o["shape"]["type"] == "box" and "`connector`: 'usb-c'" in warn[0]
    assert not _alone(tmp_path, (9.4, 3.8), connector="none")[1] and not _alone(tmp_path, (20, 6))[1]
    for size, kind, why in (((8.0, 3.0), "usb-c", "smaller"), ((16, 7), "hdmi-a", "which way up"), ((9, 4), "lemo", "not known")):
        row, warn, o, _ = _alone(tmp_path, size, connector=kind)
        assert row["shape"] == "given" and o["shape"]["type"] == "box" and why in warn[0]


def test_a_socket_is_known_by_its_own_outline():
    from shapely.geometry import Polygon, box

    from loadpath.portopenings import outline
    from loadpath.portshape import sized_as, socket_of
    of = lambda kind, gap: Polygon(outline(kind, gap, nominal=True)[0])
    assert [socket_of(of(k, 0.4)) for k in ("usb-c", "usb-micro-b", "hdmi-a", "hdmi-c")] == ["usb-c", "usb-micro-b", "hdmi-a", "hdmi-c"]
    assert socket_of(Polygon(Slot([0, 0, 0], "y", (9.4, 3.8), 1.0).outline())) == "usb-c"
    assert socket_of(box(0, 0, 9.4, 3.8)) is None and sized_as(box(0, 0, 9.4, 3.8)) == "usb-c"
    assert [socket_of(of(k, 0.4)) for k in ("usb-a", "audio-3.5", "barrel")] == [None] * 3          # anything may be a rectangle or a circle
    assert socket_of(Polygon(Slot([0, 0, 0], "y", (12.0, 3.8), 1.0).outline())) is None
    assert socket_of(of("usb-c", 1.9)) is None                                     # its overmould goes in too: no port's own outline


def test_a_hole_too_tight_for_its_part_is_widened_where_asked(tmp_path):
    """A room sensor's air sensor has notched corners, and the hole drawn 0.2 mm wide of it had round ones: they met."""
    part = m3d.Manifold.cube((20, 30, 8), True) - m3d.Manifold.cube((3, 3, 9), True).translate((10, 15, 0))
    hole = m3d.Manifold.extrude(m3d.CrossSection.square((16.2, 26.2), True).offset(2.1, m3d.JoinType.Round, circular_segments=64), 12).translate((0, 0, -6))
    ext = MeshShape(trimesh_from_manifold(m3d.Manifold.cube((60, 50, 2), True) - hole))
    for name, m in (("s", part), ("hole", hole)):
        trimesh_from_manifold(m).export(tmp_path / f"{name}.stl")
    shape = lambda n: {"type": "mesh", "path": str(tmp_path / f"{n}.stl")}
    comps = [{"id": "s", "shape": shape("s"), "place": "given"}]
    ops = [{"id": "rear", "shape": shape("hole"), "inward": "+z", "depth": 1.4, "part": "clears"}]
    new, rows = let_parts_in(ops, comps, ext, str(tmp_path), material="pa12", process="sls")
    gap, now = rows["rear"]["follows"]["gapMm"], exact_manifold(new)
    level = part.trim_by_plane((0, 0, 1), -1.0).trim_by_plane((0, 0, -1), -1.0)
    assert gap > 0.1 and level.min_gap(now, 3.0) == pytest.approx(gap, abs=0.02) and "part" not in ops[0]
    assert (now - exact_manifold(ext)).volume() < 0.01 and (exact_manifold(shape_from_spec(ops[0]["shape"])) ^ now).volume() < 0.01
    assert let_parts_in([{"id": "rear", "shape": shape("hole"), "inward": "+z", "depth": 1.4}], comps, ext, str(tmp_path)) == (None, {})
