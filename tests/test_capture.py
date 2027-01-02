"""
Capture (loadpath/capture.py): what holds a USB-C socket against the
plug's forces, decided by how the product goes together. A socket slid in
along its own axis has nothing behind it in the part it slid into; dropped
in across its axis and closed over, it is clamped. split (shells.py) uses
that to choose the cut and preserves the faces that bear on the socket.
About a minute.

Run: `python3 tests/test_capture.py`
"""
import math
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadpath.capture import bearing_pad, choose_way_in, measure, plan, service_loads  # noqa: E402
from loadpath.schema import lint  # noqa: E402
from loadpath.shapes import Box  # noqa: E402

LOADS = service_loads("usb-c", out="+y", wide="+x")


def _row(p, name):
    return next(r for r in p["loads"] if r["name"] == name)


def test_loads():
    names = {r["name"]: r for r in LOADS}
    assert names["insert"]["force"] == 20.0 and np.allclose(names["insert"]["d"], [0, -1, 0])
    assert np.allclose(names["withdraw"]["d"], [0, 1, 0])
    # both ways across each side
    assert {"side-thin+", "side-thin-", "side-wide+", "side-wide-"} <= set(names)
    assert names["side-wide+"]["force"] == 20.0 and names["side-thin+"]["force"] == 8.0


def test_slide_in_has_nothing_behind():
    # the socket slid forward into its port (it leaves backward, -y): the
    # body it slid into cannot stand behind it, and nothing else is there
    p = plan(LOADS, "-y", [{"id": "body"}], "body")
    ins = _row(p, "insert")
    assert ins["ok"] is False and ins["by"] == "legs", ins
    assert "block the socket's way in" in ins["why"]
    # pulling out pushes it into the end of its slide: a seated face
    assert _row(p, "withdraw")["face"] == "seated"
    assert p["ok"] is False


def test_clamshell_holds_everything():
    # dropped into the body from below and a lid closed under it on screws
    parts = [{"id": "body"}, {"id": "lid", "after": True, "leave": "-z", "joints": "screws"}]
    p = plan(LOADS, "-z", parts, "body")
    assert p["ok"] is True, p
    assert _row(p, "insert")["by"] == "body" and _row(p, "insert")["face"] == "press"
    assert _row(p, "side-thin+")["by"] == "lid" and _row(p, "side-thin+")["face"] == "seated"
    assert _row(p, "side-thin-")["by"] == "body" and _row(p, "side-thin-")["face"] == "seated"
    assert p["style"].startswith("clamped between")
    # a lid held on by snaps keeps their play: the push into it goes to the legs
    parts[1].update(joints="snaps", clearance=0.2)
    p2 = plan(LOADS, "-z", parts, "body")
    assert _row(p2, "side-thin+")["ok"] is False and "0.20 mm of play" in _row(p2, "side-thin+")["why"]


def test_no_room_is_the_datasheet():
    # the socket's whole front is the plug's way: no face can take the
    # pull in any assembly; the legs' rating decides
    p = plan(LOADS, "-z", [{"id": "body", "room": {"withdraw": 0.0}}], "body")
    w = _row(p, "withdraw")
    assert w["ok"] is None and "retention" in w["why"]
    p2 = plan(LOADS, "-z", [{"id": "body", "room": {"withdraw": 0.0}}], "body", retention={"withdraw": 30})
    assert _row(p2, "withdraw")["ok"] is True


def test_choose_way_in():
    parts = [{"id": "body"}, {"id": "lid", "after": True, "leave": "-z", "joints": "screws"}]
    best = choose_way_in(LOADS, parts, "body", candidates=["+y", "+z"])
    # arriving along its own axis (+y) leaves the push-in on a press-fit lid
    # at best; dropped in (+z) the body itself stands behind it
    assert best[0]["socketIn"] == "+z", [(b["socketIn"], b["fits"]) for b in best]


def test_measure_and_pad():
    sock = Box([-4.5, 12.0, 7.6], [4.5, 19.6, 10.9])
    wall = Box([-10, 0.0, 0.0], [10, 11.95, 20.0])        # 0.05 mm behind the socket
    lid = Box([-10, 8.0, 11.2], [10, 22.0, 13.0])          # 0.3 mm over it
    r = measure(sock, {"body": wall, "lid": lid}, LOADS, "body", step=0.3)
    ins = next(x for x in r["loads"] if x["name"] == "insert")
    assert ins["by"] == "body" and abs(ins["gap"] - 0.05) < 0.03 and ins["ok"], ins
    up = next(x for x in r["loads"] if x["d"] == "+z")
    assert up["by"] == "lid" and abs(up["parts"]["lid"]["gap"] - 0.3) < 0.03 and not up["ok"], up
    pad = bearing_pad(sock, [0, -1, 0], 0.0, 1.0, step=0.1)
    assert pad is not None and abs(abs(pad.volume) - 9.0 * 3.3 * 1.0) < 3.0, abs(pad.volume)
    # closed as an STL reader sees it: the socket's faces sit on grid nodes,
    # and zero-area triangles there were dropped on load, opening holes
    import io
    import trimesh
    buf = io.BytesIO(pad.export(file_type="stl"))
    assert trimesh.load(buf, file_type="stl").is_watertight


def _product():
    """A 60 x 40 x 20 box with a USB-C socket on a board, its front in a
    port through the +y wall."""
    port = {"type": "box", "min": [-4.8, 18.2, 7.3], "max": [4.8, 21, 11.1]}
    return {"name": "porty",
            "designSpace": {"type": "subtract", "shapes": [{"type": "box", "min": [-30, -20, 0], "max": [30, 20, 20]},
                                                           port]},
            "skin": {"thickness": 1.5, "openings": [{"shape": port, "inward": "-y", "depth": 2.0}]},
            "material": "pa12", "process": {"type": "sls"}, "minMember": 1.0,
            "keepOut": [{"id": "board", "shape": {"type": "box", "min": [-20, -15, 6.0], "max": [20, 18.0, 7.6]},
                         "insertFrom": "+z", "bore": False},
                        {"id": "usb", "shape": {"type": "box", "min": [-4.47, 12.0, 7.6], "max": [4.47, 19.6, 10.86]},
                         "installedOn": "board", "bore": False,
                         "connector": {"type": "usb-c", "out": "+y", "wide": "+x"}}],
            "supports": [{"shape": {"type": "box", "min": [-31, -21, -1], "max": [31, 21, 0.3]}}],
            "loadCases": [{"name": "press", "loads": [{"shape": {"type": "box", "min": [-5, -5, 19.5],
                                                                   "max": [5, 5, 20.5]}, "force": [0, 0, -40]}]}],
            "goal": {"safetyFactor": 1.5}}


def test_a_ring_round_the_port_joins_the_faces_beside_it():
    from loadpath.capture import port_collar
    from loadpath.shapes import MeshShape
    port, part = Box((-4, -5, -2), (4, 3, 2)), Box((-20, 2, -1), (20, 9, 1))
    m = port_collar(port, [(1, 0, 0), (-1, 0, 0)], (0, 1, 0), 1.0, within=Box((-30, 0, -10), (30, 20, 10)), avoid=[part])
    assert m.is_watertight and len(m.split()) == 1
    # from the wall's outside (y 0) to where the faces stand (3); a width round the hole, two where it is pushed
    assert np.allclose(m.bounds, [[-6, 0, -3], [6, 3, 3]], atol=0.03)
    s = MeshShape(m)
    assert (s.exact_sdf(np.array([[5.8, 1.0, 0.0], [0.0, 1.0, 2.8]])) < 0).all()
    assert (s.exact_sdf(np.array([[3.9, 1.0, 0.0], [5.0, 2.5, 0.0]])) > 0).all()        # not in the port, nor the part


def test_a_face_past_the_board_is_none():
    """A socket under its board: what the board's room leaves of the face above it meets nothing."""
    from loadpath.shapes import Box
    from loadpath.shells import _touching

    sock, up = Box([-4, 0, 0], [4, 7, 3]), np.array([0, 0, 1.0])
    over = bearing_pad(sock, up, 0.0, 2.0, avoid=[Box([-9, -2, 3.05], [9, 20, 3.8])])
    assert _touching(over, sock, 0.02) is None
    beside = bearing_pad(sock, up, 0.0, 2.0, avoid=[Box([2, -2, 3.05], [9, 20, 6])])
    assert abs(_touching(beside, sock, 0.1).bounds[1][0] - 2.0) < 0.2


def test_a_flat_face_under_a_round_socket_meets_it():
    """A watch's socket bore on the back, 0.04 mm off it. The face's mesh has corners alone, out where the socket is round, so it read 0.11 mm
    off, past the 0.1 the legs may move, and was left out."""
    import trimesh

    from loadpath.shapes import Cylinder
    from loadpath.shells import _stands_off, _touching

    sock = Cylinder([0, 0, 0], [0, 7, 0], 2.0)
    under = trimesh.creation.box(bounds=[[-1.0, 1, -4], [1.0, 6, -2.04]])
    assert abs(_stands_off(under, sock) - 0.04) < 0.01 and _touching(under, sock, 0.1) is not None
    assert _touching(under, sock, 0.1, [0, 0, -1.0]) is not None
    under.apply_translation([0, 0, -0.1])
    assert _touching(under, sock, 0.1) is None and _touching(under, sock, 0.1, [0, 0, -1.0]) is None
    # one that only meets the round of its corner does not stop it sideways: the watch's front had such a face, 0.35 mm off its flank
    beside = trimesh.creation.box(bounds=[[0.9, 1, -4], [1.5, 6, -1.75]])
    assert _touching(beside, sock, 0.1) is not None and _touching(beside, sock, 0.1, [1.0, 0, 0]) is None


def test_the_play_of_a_sockets_room_is_read_off_it():
    """The enclosure's keep-outs carry no `gap`: read from there it was 0, and no face could come nearer a socket than its room."""
    from loadpath.shapes import Box
    from loadpath.shells import _play_drawn
    sock = Box([-4, 0, 0], [4, 7, 3])
    assert abs(_play_drawn(Box([-4.35, -0.35, -0.35], [4.35, 7.35, 3.35]), sock) - 0.35) < 1e-9
    assert _play_drawn(sock, sock) == 0.0


def test_a_socket_goes_in_with_its_board():
    """A watch's board goes into the front from the display's side; its socket, swept from the other, took the faces beside it."""
    from loadpath.shells import _ways_in
    comps = [{"id": "board"}, {"id": "usbc", "installedOn": "board"}, {"id": "cell"}]
    paths = {"board": {"insertFrom": "+z"}, "cell": {"insertFrom": "-z"}}
    where = {"board": "cover", "usbc": "cover", "cell": "base"}
    assert _ways_in(paths, comps, where) == {"board": "+z", "usbc": "+z", "cell": "-z"}
    assert _ways_in(paths, comps, {**where, "usbc": "base"})["usbc"] is None                 # parted from it, it goes in by itself


def _round_socket(w=8.94, h=3.16, long=7.3):
    """A USB-C receptacle's shell: round sided, its mouth toward -y, its middle at z 0."""
    import manifold3d as m3d

    from loadpath.shapes import MeshShape, trimesh_from_manifold
    ends = [m3d.Manifold.cylinder(long, h / 2, h / 2, 96).translate((x, 0, 0)) for x in (h / 2 - w / 2, w / 2 - h / 2)]
    return MeshShape(trimesh_from_manifold((ends[0] + ends[1]).hull().rotate((-90, 0, 0))))


def test_crush_ribs_take_up_the_play_a_socket_goes_in_with():
    """Its sides slide past the half, so a face there stands 0.35 mm off (#203). A rib's crest is drawn past the socket's side, as far as the sizes
    ask: worst way off it still has the 20 N when the board meets its stop, and worst way in a thumb still pushes the board home."""
    import trimesh

    from loadpath.capture import RIB_MU, THUMB, crush_ribs
    from loadpath.shapes import manifold_from_trimesh

    sock = _round_socket()
    face = trimesh.creation.box(bounds=[[4.82, 2, -3], [6.0, 6, 1.5]])
    sls = {"strength": 50.0, "width": 0.3, "float_": 0.33, "band": 0.26, "worst": 0.37, "bias": 0.15}
    go = lambda f=face, **k: crush_ribs(sock, [1, 0, 0], [0, 0, -1], f, 20.0, **{**sls, "pair": True, **k})
    r = go()
    m, rib = r["mesh"], r["_ribs"]
    assert m.is_watertight and m.body_count == 1, r
    assert abs(r["ribs"] * r["length"] * 0.3 * 50.0 / 20.0 - 1.0) < 0.05, r                             # as long as carries it at yield
    assert abs(r["crush"] - (1.58 - math.sqrt(1.58 ** 2 - (0.5 * r["length"]) ** 2))) < 0.02, r         # the chord of the socket's round side
    assert abs(r["crest"] - (r["crush"] + 0.26 - 0.33)) < 2e-3, r                                       # (at 0.37 a thumb could not push it home)
    into = manifold_from_trimesh(rib) ^ sock.to_manifold()
    assert abs(4.47 - into.bounding_box()[0] - r["crest"]) < 0.03 and into.volume() > 0, (into.bounding_box(), r)
    assert r["legsShare"]["drawn"] == 0.0 and abs(r["push"] - 2 * RIB_MU * r["squeeze"]) < 0.1 and 20.0 < r["squeeze"] and r["push"] <= THUMB, r
    # with room to be pressed, or only one of them, it holds with every size at its limit
    alone = go(pair=False)
    assert alone["legsShare"]["worst"] == 0.0 and abs(alone["crest"] - (alone["crush"] + 0.37 - 0.33)) < 2e-3, alone
    # nothing by the widest line of its side to stand on, or an opening in the way, is said
    low = trimesh.creation.box(bounds=[[4.82, 2, -3], [6.0, 6, -0.6]])
    assert "widest" in go(low)["why"]
    assert "opening" in go(avoid=[Box([4, 0, -4], [8, 7, 4])])["why"]
    # the play is there to be taken up only as far as the face stands off
    assert "stands" in go(band=0.7)["why"]


def test_a_sockets_ribs_are_sized_by_its_process_and_its_boards_play():
    from loadpath.shells import _rib_sizes
    box = lambda lo, hi: {"type": "box", "min": lo, "max": hi}
    study, sock = {"material": "pa12", "process": "sls"}, Box([-4, 0, 0], [4, 7, 3])
    comps = [{"id": "board", "shape": Box([-9, -20, -2], [9, 6, 0])}, {"id": "usb", "shape": sock, "installedOn": "board"}]
    rooms = {"room-board": box([-9.33, -20.33, -2.33], [9.33, 6.33, 0.33])}
    got = _rib_sizes(study, sock, rooms, comps, "usb", None, None)
    assert abs(got["float_"] - 0.33) < 1e-9 and got["width"] == 0.3 and got["strength"] == 50.0, got
    assert abs(got["worst"] - (0.15 + 0.002 * 8 + 0.2)) < 1e-9 and abs(got["band"] - math.hypot(0.166, 0.2)) < 1e-9, got
    # taped down, its board gives nothing
    assert _rib_sizes(study, sock, rooms, comps, "usb", {"items": [{"id": "board", "members": ["board", "usb"], "held": "tape"}]}, None)["float_"] == 0.0


def test_a_seat_is_read_behind_its_crush_ribs():
    import trimesh

    from loadpath.interior import _off_ribs
    wall = trimesh.creation.box(bounds=[[5, 0, 0], [7, 8, 3]])
    rib = Box([4.4, 3, 0], [5, 4, 2])
    both = trimesh.boolean.union([wall, trimesh.creation.box(bounds=[[4.4, 3, 0], [5, 4, 2]])], engine="manifold")
    left, there = _off_ribs(both, rib)
    assert abs(there - 1.0) < 1e-6 and abs(left.bounds[0][0] - 5.0) < 1e-6 and abs(left.volume - wall.volume) < 0.1
    assert _off_ribs(wall, rib)[1] == 0.0


def test_what_a_part_crushes_is_cut_by_neither_its_body_nor_its_way_in():
    from loadpath.spec import _cut_by_bodies, _regions
    box = lambda lo, hi: {"type": "box", "min": lo, "max": hi}
    rib, bounds = box([1.9, 0, -1], [3, 1, 1]), np.array([[-5, -5, -5], [5, 5, 5.0]])
    for more, left in (({}, 2.0), ({"crushes": rib}, 2.2)):
        keep = _regions([{"id": "socket", "shape": box([-2, -2, -1], [2, 2, 1]), "bore": False, "body": True, "insertFrom": "+z", **more}], "keepOut", None, bounds)
        held = _regions([{"id": "face", "shape": rib}], "preserve", None)
        _cut_by_bodies(held, keep)
        assert abs(held[0].shape.to_manifold().volume() - left) < 1e-6, more
        assert abs(float((keep[0].shape.to_manifold() ^ held[0].shape.to_manifold()).volume())) < 1e-6


def test_split_chooses_a_cut_that_captures():
    from loadpath.shells import apply_split
    out = tempfile.mkdtemp()
    sp = {"normal": "+z", "screws": {"from": "-z", "size": "M2"}, "lip": False}
    # under the board: the board and socket go into the cover, sliding
    # forward into the port, so nothing can stand behind the socket
    flat = apply_split(_product(), {**sp, "at": 4.0}, out_dir=out, base_dir=out)["report"]
    cap = flat["capture"]["usb"]
    assert cap["ok"] is False and _row(cap, "insert")["by"] == "legs", cap
    assert any("solder joints" in w for w in flat["warnings"])
    # searched: a cut that clamps the socket wins over the shorter-seam one
    from loadpath.shapes import shape_from_spec
    prod = _product()
    room = {"type": "box", "min": [-20.3, -15.3, 5.7], "max": [20.3, 18.3, 7.9]}
    prod["keepOut"].append({"id": "room-board", "shape": room, "bore": False, "cutsPreserve": False})
    r = apply_split(prod, sp, out_dir=out, base_dir=out)
    rep = r["report"]
    assert rep["cut"]["captureOk"] is True, rep["cut"]
    cap = rep["capture"]["usb"]
    assert _row(cap, "insert")["ok"] is True and _row(cap, "insert")["by"] in ("base", "cover")
    assert any(c.get("clamshell") == "usb" for c in rep["candidates"])
    # each face is preserved in its half with the plug's force on it and
    # its travel held
    faces = cap["faces"]
    assert any(f["load"] == "insert" for f in faces), faces
    for f in faces:
        h = r["studies"][f["half"]]
        assert f["id"] in {p["id"] for p in h["preserve"]}
        assert any(ld.get("region") == f["id"] for lc in h["loadCases"] for ld in lc["loads"])
        assert any(c["region"] == f["id"] and c["maxTravel"] == 0.1 for c in h["goal"]["clearances"])
        # it holds the socket and leaves the board its play: drawn against the board, it took all of it on that side
        pad = shape_from_spec(next(p["shape"] for p in h["preserve"] if p["id"] == f["id"]), out)
        assert shape_from_spec(room).sdf(np.asarray(pad.mesh.vertices)).min() > -0.05, f["id"]
        # nor in the way of anything that goes in: a face that hooked over a socket's widest part left it no play
        up = 1.0 if f["half"] == "base" else -1.0
        for s_ in np.arange(0.0, 12.0, 0.5):
            assert shape_from_spec(room).sdf(np.asarray(pad.mesh.vertices) - [0, 0, up * s_]).min() > -0.05, (f["id"], s_)
        if f["load"].startswith("side-wide"):
            # a whole pad past the port's edge (4.8), and none in the port's way just past its end (y 18)
            assert np.abs(np.array(pad.bounds())[:, 0]).max() > 4.8 + 0.9, pad.bounds()
            assert (pad.sdf(np.array([[x, 17.5, 9.0] for x in (-4.65, 4.65)])) > 0).all()
            # and the ring round the port ties it to the wall, clear of the board's way in
            ring = next(shape_from_spec(p["shape"], out) for p in h["preserve"] if p["id"] == "capture-usb-collar")
            assert (pad.to_manifold() ^ ring.to_manifold()).volume() > 1.0
            assert shape_from_spec(room).sdf(np.asarray(ring.mesh.vertices)).min() > -0.05
    for h in r["studies"].values():
        errs = [x for x in lint(h, "study") if x["level"] == "error"]
        assert not errs, errs



def test_the_lip_breaks_for_a_sockets_faces():
    """A face the cover holds a socket with, across the lip's line: the lip and the room the cover keeps for it stop
    either side of it, by the clearance."""
    import os

    import manifold3d as m3d

    from loadpath.shapes import manifold_from_trimesh, trimesh_from_manifold
    from loadpath.shells import _break_lip, _pad_breaks
    out = tempfile.mkdtemp()
    os.makedirs(os.path.join(out, "cad"))
    for name, w in (("lip", 1.0), ("lip-room", 1.5)):
        trimesh_from_manifold(m3d.Manifold.cube((40, w, 3)).translate((-20, 0, 0))).export(os.path.join(out, "cad", f"{name}.stl"))
    pad = m3d.Manifold.cube((1.2, 8, 4)).translate((3, -2, 1))
    assert _break_lip(out, _pad_breaks([pad], [0, 0, 1], 0.25), "a socket's faces") == 1
    import trimesh
    for name in ("lip", "lip-room"):
        left = manifold_from_trimesh(trimesh.load(os.path.join(out, "cad", f"{name}.stl")))
        a, b = sorted((np.array(q.bounding_box())[[0, 3]] for q in left.decompose()), key=lambda v: v[0])
        assert abs(a[1] - 2.75) < 0.05 and abs(b[0] - 4.45) < 0.05, (a, b)


def test_plug_way_across_a_long_product_stays_small():
    """A socket's plug way is the socket swept out across the whole exterior
    (shells._capture_prep: reach = the exterior's diagonal). On the socket's
    own fine mesh grid a 9 mm part swept 180 mm was billions of cells and
    ran a 160 mm handheld out of memory; the sweep's grid is now held to a
    few times the part's own cells along it, and still reads the sweep."""
    import resource
    import trimesh
    from loadpath.shapes import MeshShape, sweep
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    w = sweep(MeshShape(trimesh.creation.box((7.5, 9.0, 3.3))), [-1, 0, 0], 180.0)
    P = np.array([[-50, 0, 0], [-50, 6.0, 0], [0, 0, 0], [10, 0, 0], [-185, 0, 0]])
    d = w.sdf(P)
    grew = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024   # MB on Linux
    assert grew < 1500, grew
    assert d[0] < -1.2 and d[2] < -1.2                   # inside the swept plug
    assert abs(d[1] - 1.5) < 0.4 and abs(d[3] - 6.25) < 0.4 and abs(d[4] - 1.25) < 0.4

if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception:  # noqa: BLE001
                fails += 1
                print("FAIL", name)
                traceback.print_exc()
    sys.exit(1 if fails else 0)


def test_a_face_past_the_port_ends_where_it_carries_the_push():
    """Its root reads the strength over the goal, 3 F L / (h t^2), its end moves F L^3 / (8 E I), and a push along the port
    ends nothing."""
    import trimesh

    from loadpath.joints import _material, _strengths
    from loadpath.shells import _free_end
    study = {"material": "PA12", "process": {"type": "SLS"}, "goal": {"safetyFactor": 1.5}}
    port, o = Box([-4.5, -1, -0.5], [4.5, 3, 3.5]), [{"inward": "-y"}]
    face = trimesh.creation.box(bounds=[[4, -8, 0], [5, 0, 3]])
    x, mat = np.array([1.0, 0, 0]), _material("PA12")
    s = _strengths(mat, "SLS")
    L = _free_end(face, x, o, [port], 60.0, 9.0, study).end - 1.0                    # past the port's inner edge, 1 along -y
    assert abs(3 * 60.0 * L / (3.0 * 1.0) - min(s["inPlane"], s["across"]) / 1.5) < 1e-6 and 0 < L < 7
    # two such legs share the push
    legs = trimesh.util.concatenate([face, face.copy().apply_translation([0, 0, 5])])
    assert abs(_free_end(legs, x, o, [port], 60.0, 9.0, study).end - 1.0 - 2 * L) < 1e-6
    L = _free_end(face, x, o, [port], 5.0, 0.02, study).end - 1.0
    assert abs(5.0 * L ** 3 / (8 * mat.E * 3.0 / 12.0) - 0.02) < 1e-6
    assert _free_end(face, np.array([0, -1.0, 0]), o, [port], 60.0, 9.0, study) is None


def test_the_wall_opens_where_the_hole_closes_over_the_socket():
    """A seam over the middle of a round hole: what goes in past it needs the hole as wide as it is, and no deeper than the wall."""
    from loadpath.shapes import Cylinder
    from loadpath.shells import _through_wall
    ext, half = Box([-20, -10, -10], [20, 10, 10]), Box([-30, -30, -30], [30, 30, 3])
    hole = Cylinder([0, -11, 0], [0, -7, 0], 4.0)                   # y -11 to -7, 5.3 wide at the seam
    inward = np.array([0, 1.0, 0])
    way = Box([-3.5, -12, -1], [3.5, 5, 40])
    gate = _through_wall(way, half, ext, [(inward, hole)], 3.0)
    assert gate is not None and gate.is_watertight
    assert np.allclose(gate.bounds, [[-3.5, -12, -1], [3.5, -7, 3]])
    assert _through_wall(Box([-2, -12, -1], [2, 5, 40]), half, ext, [(inward, hole)], 3.0) is None
    assert _through_wall(way, half, ext, [], 3.0) is None
    # behind the wall it takes nothing off
    assert _through_wall(Box([-3.5, -6.9, -1], [3.5, 5, 40]), half, ext, [(inward, Cylinder([0, -11, 0], [0, -5, 0], 4.0))], 3.0) is None


def test_a_push_into_the_board_is_the_boards():
    """The socket stands on it already: a face of the shell past the board meets nothing until the board has bent."""
    parts = [{"id": "cover", "room": {"up": 9.0}},
             {"id": "board", "carrier": True, "leave": "-z", "joints": "none", "room": {"up": 9.0}}]
    push = [{"name": "up", "force": 8.0, "d": [0, 0, 1.0]}]
    assert plan(push, [0, 0, -1.0], parts, "cover")["loads"][0]["by"] == "board"
    parts[1]["room"]["up"] = 0.0
    assert plan(push, [0, 0, -1.0], parts, "cover")["loads"][0]["by"] == "cover"


def test_the_port_is_the_opening_the_plug_goes_through():
    """Air slots over a port reach down beside the socket (a room sensor's); no ring is drawn round them."""
    from loadpath.shells import _meets
    sock, a = Box([-4.5, 1, 43.5], [4.5, 8, 47]), np.array([0, 1.0, 0])
    assert _meets(sock, Box([-6, -1, 42], [6, 3.3, 48]), a)
    assert not _meets(sock, Box([-19, -1, 46], [19, 3.3, 58]), a)


def test_the_plugs_lever_arm_is_left_for_the_whole_outside():
    """The hand's face pushes back evenly; the couple goes on the whole skin (test_enclosure, _held_by_hand)."""
    from loadpath.connectors import connector_cases

    hold = {"shape": {"type": "box", "min": [-10, -10, -1], "max": [10, 10, 0]}}
    cases, _ = connector_cases("usb-c", region="mount", mouth=[0, 0, 20], out=[0, 0, 1], hold=hold)
    for c in cases:
        plug, hand = c["loads"]
        assert "at" not in hand and np.allclose(np.add(plug["force"], hand["force"]), 0.0)


def test_faces_on_two_sides_go_round_the_corner():
    """A round-ended socket held under and beside: each face goes on round to the other as thick as it is, and none is a shell of specks
    (the sensor puck's port had a slit between the two)."""
    import trimesh
    from shapely.geometry import LineString

    from loadpath.shapes import MeshShape

    slot = lambda r: LineString([(-2.9, 0), (2.9, 0)]).buffer(r)                                          # noqa: E731
    sock = MeshShape(trimesh.creation.extrude_polygon(slot(1.6).difference(slot(1.3)), 6.0))              # hollow, its mouth along z
    down, left = np.array([0, -1.0, 0]), np.array([-1.0, 0, 0])
    pad = bearing_pad(sock, down, 0.0, 1.5, corners=[left])
    assert pad.is_watertight and pad.body_count == 1
    out = [np.array([-2.9, 0]) + (1.6 + 0.8) * np.array([-np.sin(a), -np.cos(a)]) for a in np.radians([0, 30, 45, 60, 90])]
    assert pad.contains([[*q, 3.0] for q in out]).all()
    assert not pad.contains([[4.5 + 0.8, 0, 3.0], [0, 0, 3.0]]).any()                                    # not where no face was asked, nor inside
