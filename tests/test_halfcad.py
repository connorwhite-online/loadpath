# ci-group: step
"""A half built as a CAD solid from its construction (halfcad.py)."""
import numpy as np
import pytest

pytest.importorskip("OCP")
from loadpath import halfcad


def _rounded(size, r, seg=40):
    import manifold3d as m3d

    from loadpath.shapes import trimesh_from_manifold
    x, y, z = (s / 2 - r for s in size)
    return trimesh_from_manifold(m3d.Manifold.batch_hull([m3d.Manifold.sphere(r, seg).translate((a, b, c))
                                                          for a in (-x, x) for b in (-y, y) for c in (-z, z)]))


def _box_volume(size, r):
    a, b, c = (s - 2 * r for s in size)
    return a * b * c + 2 * r * (a * b + b * c + a * c) + np.pi * r * r * (a + b + c) + 4 / 3 * np.pi * r ** 3


def test_a_rounded_box_and_its_offset_are_exact():
    p = halfcad.convex(_rounded((70, 34, 18), 3.0))
    assert len(p.N) == 6 and set(p.rounds.values()) == {3.0} and len(p.rounds) == 12
    for t in (0.0, 1.2):
        s = p.moved(t).solid()
        assert halfcad.volume(s) == pytest.approx(_box_volume([q - 2 * t for q in (70, 34, 18)], 3.0 - t), rel=1e-6)
        assert len(halfcad._all(s, "face")) == 26


def test_crossing_ribs_are_one_valid_room():
    from loadpath.step import shape_valid

    p = halfcad.convex(_rounded((70, 34, 18), 3.0)).moved(1.2)
    room = p.solid()
    solids = halfcad.rib(p, 0, 2.0, 0.78, 1.2, 0.3) + halfcad.rib(p, 1, 0.0, 0.78, 1.2, 0.3)
    left = halfcad._bool("cut", room, solids)
    assert shape_valid(left) and len(halfcad._all(left, "solid")) == 1
    (foot, top) = halfcad.rib_profile(1.2, 0.78, 0.3)
    assert foot[0][1] == 0 and top[-1][1] == pytest.approx(0.78) and np.allclose(foot[-1], top[0], atol=0.02)
    for Q in (foot, top):                                     # no curvature at either end: its first and last three points are on a line
        for a, b, c in (Q[:3], Q[3:]):
            assert abs(np.linalg.det([b - a, c - a])) < 1e-9


def test_a_room_of_square_flats_has_corners_with_no_jump_in_curvature():
    """The exact offset of a plain round is a plain round: its stripes broke at 48 edges. The room's own corners break nowhere, and the wall
    is no thinner for it."""
    from loadpath.classa import check
    from loadpath.surfacing import mesh
    plain = halfcad.convex(_rounded((70, 34, 18), 3.0)).moved(1.2)
    room = halfcad.Room.of(plain)
    s = room.solid()
    assert check(plain.solid(), faces=False)["counts"]["fail"]["kink"] == 48
    got = check(s)
    assert got["pass"] and got["counts"]["graded"] == 48
    out = np.array([plain.out(p)[0] for p in mesh(s, 0.02, 0.2).vertices])
    assert out.max() < 1e-4 and out.min() > -0.05                       # within the offset everywhere, and close to it
    assert room.on(np.array([0.0, 15.8, 0.0])) and not room.on(np.array([0.0, 15.8 - 0.01, 0.0]))
    d = room.leg * 0.25                                                 # (the curve's middle)
    assert room.on(np.array([0.0, 15.8 - d, 7.8 - d])) and not room.on(np.array([0.0, 15.8 - d, 7.8 - 0.9 * d]))
    # one with a slanted side, or rounds of two sizes, keeps the offset it had
    assert halfcad.Room.of(halfcad.Poly(room.N, room.D, {k: 1.0 + (k == (0, 1)) for k in plain.rounds})) is None


def test_a_rib_from_floor_to_side_wall_has_one_smooth_foot_round_the_rooms_corner():
    """Its foot runs along the floor, round the corner and up the wall: three blends that meet with no break, on both its sides."""
    from loadpath.classa import check
    plain = halfcad.convex(_rounded((70, 34, 18), 3.0)).moved(1.2)
    room = halfcad.Room.of(plain)
    wall = halfcad._bool("cut", halfcad.convex(_rounded((70, 34, 18), 3.0)).solid(), [room.solid()])
    s = halfcad._bool("fuse", halfcad._bool("common", wall, [halfcad._box((-10, 5, -9), (10, 17, 0))]), [halfcad._box((-0.6, 10, -8.4), (0.6, 16.4, -2))])
    feet = halfcad.read_feet(s, lambda p: 2 if room.on(p) else 0, 0.6, room)
    assert sum(f.bend is not None for f in feet) == 2
    add, left = halfcad.blends(feet)
    assert not left
    whole = halfcad._added(s, add, left)
    assert not left
    got = check(whole, limit=100)
    off = [f for f in got["failures"] if f["metric"] in ("G0", "G1", "kink") and min(17 - abs(f["point"][1]), 9 - abs(f["point"][2])) > 1.1]
    assert not off


def _stood(post, clip):
    """A wall with the room's own corners, cut to the box `clip`, and a post on it, with its feet: (the solid, its findings within the box)."""
    from loadpath.classa import check
    ext = _rounded((70, 34, 18), 3.0)
    room = halfcad.room_of(ext, 1.2)
    wall, box = halfcad._bool("cut", halfcad.convex(ext).solid(), [room.solid()]), halfcad._box(*clip)
    s = halfcad._bool("fuse", halfcad._bool("common", wall, [box]), [halfcad._bool("common", halfcad._box(*post), [box])])
    s = halfcad._all(halfcad._unify(s), "solid")[0]
    feet = halfcad.read_feet(s, lambda p: 2 if room.on(p) else 0, 0.6, room)
    add, left = halfcad.blends(feet)
    whole = halfcad._added(s, add, left)
    assert not left
    lo, hi = np.array(clip, float)
    inside = [f for f in check(whole, limit=200, faces=False)["failures"] if f["metric"] in ("G0", "G1", "kink")
              and np.abs(np.r_[f["point"] - lo, hi - f["point"]]).min() > 0.01 and room.inside(np.array([f["point"]]))[0] > -0.3]
    return feet, inside


def test_a_mount_that_ends_within_the_rooms_corner_keeps_every_foot():
    """A post whose end face stands in the curve from floor to wall, a lip that begins 0.25 mm within the one between two walls: the feet
    along the curve, as far as they go, and the one across it meet in a mitre, with no notch and no break beside it."""
    for post, clip, over in ((((-34.3, 5, -8.4), (-32.21, 6.2, 1)), ((-36, 2, -10), (-28, 9, 0)), (0.165, 1.0)),
                             (((-34.3, 9.9, -0.78), (-32.9, 13.91, 2)), ((-36, 7, -4), (-29, 18, 1)), (0.923, 1.0))):
        feet, off = _stood(post, clip)
        assert not off, off
        bends = [f for f in feet if f.bend]
        assert bends and all(np.allclose(f.bend[4:], over, atol=2e-3) for f in bends)
        assert sum(f.ends[0] is not None for f in feet) == 1 and min(min(f.legs) for f in feet) > 0.5


def test_the_stl_and_the_step_have_one_inner_wall():
    """What `skinribs.solid` reads the inner wall by is zero on every face of the CAD room, and the wall is nowhere thinner than the offset."""
    from loadpath.surfacing import mesh
    ext = _rounded((70, 34, 18), 3.0)
    room, plain = halfcad.room_of(ext, 1.2), halfcad.convex(ext).moved(1.2)
    P = np.asarray(mesh(room.solid(), 0.02, 0.15).vertices)
    assert np.abs(room.inside(P)).max() < 2e-4
    Q = np.array([[33.8, 15.8, 0.0], [33.3, 15.3, 0.0], [0.0, 0.0, 7.0], [33.2, 15.2, 7.2]])      # a corner's line, in it, the open, by three
    assert room.inside(Q)[0] < -0.5 and room.inside(Q)[1] < 0.05 and room.inside(Q)[2] == pytest.approx(0.8)
    assert all(room.inside(Q[3:]) < -plain.out(Q[3])[0] + 1e-6)
    assert halfcad.room_of(ext, 1.2, ribs=True) is None


def test_a_plain_round_in_a_mounts_corner_becomes_a_curve_with_no_jump():
    from loadpath.classa import check
    L = halfcad._bool("cut", halfcad._box((0, 0, 0), (10, 2, 10)), [halfcad._box((4, -1, -1), (11, 3, 6))])
    c = np.array([4 + 1.8, 0, 6 - 1.8])                       # the window's corner: a round of 1.8 mm between its side and its top
    fill = halfcad._bool("cut", halfcad._box((4, 0, 4.2), (5.8, 2, 6)), [halfcad._revolved(halfcad._flat4(c, np.array([1.8, 0, 0]), np.array([0, 2.0, 0])), c, [0, 1, 0], 2 * np.pi)])
    s = halfcad._all(halfcad._unify(halfcad._bool("fuse", L, [fill])), "solid")[0]
    got = halfcad._eased(s)
    assert check(s, faces=False)["counts"]["fail"]["kink"] == 2 and check(got, faces=False)["pass"]
    assert 0 < halfcad.volume(got) - halfcad.volume(s) < 0.05 * 1.8 ** 2 * 2
    sharp = halfcad._box((0, 0, 0), (1, 1, 1))
    assert halfcad._eased(sharp) is sharp


def test_the_wedge_behind_a_back_that_leans_off_the_wall_is_filled():
    room = halfcad._box((-10, 0, -10), (10, 20, 10))         # its wall at y = 0
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    w = BRepBuilderAPI_MakePolygon(*(halfcad._p(q) for q in ((-0.6, 0, 0), (-0.6, 4, 0), (-0.6, 4, 8), (-0.6, 0.45, 8))), True).Wire()
    post = halfcad._slab(BRepBuilderAPI_MakeFace(w, True).Face(), np.array([1.2, 0, 0]))
    (got,) = halfcad._bridges([post], room, 1.2, 0.3, 1.2)
    assert halfcad._inside(got)(np.array([0.0, 0.2, 7.5]))
    far = halfcad._slab(halfcad._moved(halfcad._flat4(np.array([-0.6, 2.0, 0]), np.array([0, 3.0, 0]), np.array([0, 0, 8.0])), np.zeros(3)), np.array([1.2, 0, 0]))
    assert not halfcad._bridges([far], room, 1.2, 0.3, 1.2)   # (2 mm off it: powder leaves that)


def test_a_foot_stays_out_of_the_room_of_the_part_beside_it():
    import trimesh
    f = halfcad.Foot()
    f.a, f.b, f.tw, f.tm = np.zeros(3), np.array([0, 0, 5.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    f.circle, f.ends, f.legs = None, (None, None), [0.6, 0.6]
    far, near = (trimesh.creation.box(bounds=[[x, 0, 1], [3, 3, 2]]) for x in (0.7, 0.3))
    halfcad._clear([f], [far])
    assert f.legs == [0.6, 0.6]
    halfcad._clear([f], [near])
    assert 0.3 < f.legs[0] == f.legs[1] < 0.55


def test_an_outline_of_facets_has_its_arcs_tangent_to_its_lines():
    t = np.linspace(0, np.pi, 25)
    ends = [np.c_[3 + 2 * np.sin(t), -2 * np.cos(t)], np.c_[-3 - 2 * np.sin(t), 2 * np.cos(t)]]
    P = np.round(np.concatenate(ends) + 1e-3 * np.sin(np.arange(50) * 7.0)[:, None] * [0, 1], 3)
    got = halfcad._arcs(np.roll(P, 10, 0), tol=5e-3)
    assert [q[0] for q in got] in (["line", "arc"] * 2, ["arc", "line"] * 2), got
    for a, b in zip(got, got[1:] + got[:1]):
        assert np.linalg.norm(a[-1] - b[1]) < 1e-9
        arc, line = (a, b) if a[0] == "arc" else (b, a)
        M = 2 * np.array([arc[2] - arc[1], arc[3] - arc[1]])
        c = np.linalg.solve(M, [arc[2] @ arc[2] - arc[1] @ arc[1], arc[3] @ arc[3] - arc[1] @ arc[1]])
        way, at = (line[2] - line[1]) / np.linalg.norm(line[2] - line[1]), arc[3] if arc is a else arc[1]
        assert abs((at - c) @ way) < 1e-6 and np.linalg.norm(at - c) == pytest.approx(2.0, abs=3e-3)


def test_a_blend_follows_the_wall_round_its_corner_with_its_curvature():
    room = halfcad.convex(_rounded((70, 34, 18), 3.0)).moved(1.2)
    p = np.array([33.8, 13.9, 0.0])                          # (the round begins at 14)
    got, end = room.walk(p, np.array([0.0, 1, 0]), 0.6)
    at, way, up, k = end
    assert got == pytest.approx(0.6) and k == pytest.approx(1 / 1.8) and abs(room.out(at)[0]) < 1e-9
    assert np.linalg.norm(at[:2] - [32, 14]) == pytest.approx(1.8, abs=1e-6) and way @ up == pytest.approx(0, abs=1e-9)
    f = halfcad.Foot()
    f.a, f.b, f.tw, f.tm, f.legs, f.circle, f.ends, f.room = p, p + [0, 0, 2.0], np.array([0.0, 1, 0]), np.array([-1.0, 0, 0]), [0.6, 0.6], None, (end, None), room
    from loadpath.step import shape_valid
    (s,) = halfcad._run(f)
    assert shape_valid(s) and 0.05 < halfcad.volume(s) < 0.25


def test_an_outer_corners_blend_meets_its_runs_with_no_curvature_across():
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepLProp import BRepLProp_SLProps

    from loadpath.step import shape_valid
    I, p = np.eye(3), np.array([1.0, 2, 3])
    for two in (I[1], np.array([np.cos(1.9), np.sin(1.9), 0])):
        s = halfcad._corner(p, I[0], two, I[2], [0.6, 0.5])
        assert shape_valid(s) and len(halfcad._all(s, "face")) == 4
        f = max(halfcad._all(s, "face"), key=lambda f: "Bezier" in halfcad._type(f) or "BSpline" in halfcad._type(f))
        c = BRepAdaptor_Surface(f)
        for u in (0.0, 1.0):                                  # along the run's own section: flat across, its own bend along
            for v in (0.2, 0.5, 0.8):
                q = BRepLProp_SLProps(c, u, v, 2, 1e-9)
                assert min(abs(q.MinCurvature()), abs(q.MaxCurvature())) < 1e-6 < 0.5 < max(abs(q.MinCurvature()), abs(q.MaxCurvature()))


def test_a_valley_is_filled_as_deep_as_its_blend_at_any_angle():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffset
    from OCP.GeomAbs import GeomAbs_Arc
    from OCP.TopAbs import TopAbs_WIRE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    def wider(f, t):
        mk = BRepOffsetAPI_MakeOffset(f, GeomAbs_Arc)
        mk.Perform(float(t))
        return BRepBuilderAPI_MakeFace(TopoDS.Wire(TopExp_Explorer(mk.Shape(), TopAbs_WIRE).Current()), True).Face()
    for lean in (-1.5, 0.0, 2.5):                             # the corner that looks in, at the origin: sharper than square, square, wider
        mk = BRepBuilderAPI_MakePolygon()
        for q in ((0, 0), (4, lean), (4, -4), (-4, -4), (-4, 4), (0, 4)):
            mk.Add(halfcad._p((*q, 0.0)))
        mk.Close()
        face = BRepBuilderAPI_MakeFace(mk.Wire(), True).Face()
        got = halfcad._valleys(face, wider, 0.15)
        arcs = [e for e in halfcad._all(got, "edge") if halfcad._curve(e) == "GeomAbs_Circle"]
        assert len(arcs) == 1
        x, y, _ = halfcad._middle(arcs[0])
        t = np.array([4.0, lean]) / np.hypot(4, lean)
        assert x == pytest.approx(0.15, abs=0.01) and y * t[0] - x * t[1] == pytest.approx(0.15, abs=0.01)


def test_joins_are_compared_from_the_worst_down():
    old = {"G0": 2, "G1": 10, "kink": 5}
    assert halfcad._no_worse({"G0": 0, "G1": 3, "kink": 14}, old)          # what creased is now only uneven
    assert not halfcad._no_worse({"G0": 3, "G1": 0, "kink": 0}, old)
    assert not halfcad._no_worse({"G0": 0, "G1": 0, "kink": 18}, old)


@pytest.fixture(scope="module")
def half():
    pytest.importorskip("numba")
    from test_halfstep import _half

    from loadpath.skinribs import Interior, Ribs, solid
    raw, study, _, report = _half()
    it, ((_, at, high),) = Interior(study, 1.2, 1.2, cell=2.4), report["ribPlanes"]
    it.prepare([(0, at)])
    return raw, study, solid(it, Ribs(1.2, 1.2, [(0, at)], [high]))[0], report        # (on the grid a product has)


def test_a_half_with_a_lip_a_boss_and_a_rib(tmp_path, half):
    _, study, mesh, report = half
    r = halfcad.write(study, mesh, report, str(tmp_path / "half.step"))
    assert r["ok"], r
    assert r["volume"] == pytest.approx(mesh.volume, rel=5e-3) and sum(r["faces"].values()) < 120 and r["cornersOver"] < 0.05, r
    assert r["farthest"] <= r["offLimit"] and r["drawnOff"] <= 0.03 and r["intrudes"] < 0.03, r
    assert r["joins"]["G0"] == 0 and "facet" not in r["faces"], r


def test_what_is_delivered_is_the_construction_or_else_the_stls_own(tmp_path, half):
    import json

    from loadpath import halfstep
    raw, _, mesh, report = half
    (tmp_path / "half.study.json").write_text(json.dumps(raw))
    design = tmp_path / "design"
    design.mkdir()
    mesh.export(design / "half.stl")
    (design / "report.json").write_text(json.dumps(report))
    r = halfstep.deliver(str(tmp_path / "half.study.json"), str(design))
    assert r["ok"] and r["from"] == "construction" and r["path"].endswith("half.step"), r
    assert sorted(q.name for q in design.iterdir()) == ["half.step", "half.stl", "report.json"]
    # and its STL is that solid's own faces, closed, with no blend left in facets of the grid
    import trimesh

    from loadpath.sharp import mesh_distance
    from loadpath.step import read_step, shape_to_trimesh
    stl, solid = trimesh.load(design / "half.stl"), shape_to_trimesh(read_step(r["path"]), deflection=0.002, angle=0.1)
    assert stl.is_watertight and r["stl"]["triangles"] == len(stl.faces) and np.abs(mesh_distance(solid, stl.triangles_center, cap=1.0)).max() < 0.02
    def steps(m):                                                            # where its facets turn as they should only at an edge
        turn = np.degrees(m.face_adjacency_angles)
        return ((turn > 15) & (turn < 40)).sum()
    assert steps(stl) < 0.1 * steps(mesh), (steps(stl), steps(mesh))
    # a mesh the construction does not match (here a wall cut thinner than it says) has the file read off it
    (design / "report.json").write_text(json.dumps({**report, "wall": 1.8}))
    r = halfstep.deliver(str(tmp_path / "half.study.json"), str(design))
    assert r.get("from") != "construction" and not r["construction"]["ok"] and r["construction"]["why"], r
    (design / "report.json").write_text(json.dumps({"wall": 1.2}))          # (the optimizer's report)
    r = halfstep.deliver(str(tmp_path / "half.study.json"), str(design))
    assert "drawn construction" in r["construction"]["why"] and r["path"], r
    assert sorted(q.name for q in design.iterdir()) == ["half.step", "half.stl", "report.json"]


def test_a_blend_that_comes_to_a_point_is_read_by_more_than_its_last_digits():
    """Two faces of a desk hub's base as its STEP read back: the blend round a post's corner and the run beside it. 3 um off the blend's tip,
    where it is 1e-8 mm wide, points right to the last digit read as 300 stripes, at 5 of the base's 12 corners and at none of the others.
    A true break along the same edge still counts."""
    import os

    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape

    from loadpath.classa import check
    tip = TopoDS_Shape()
    assert BRepTools.Read_s(tip, os.path.join(os.path.dirname(__file__), "data", "blend-tip.brep"), BRep_Builder())
    got = check(tip, faces=False)["counts"]
    assert got["graded"] == 1 and got["fail"]["kink"] == 0, got
    I, legs = np.eye(3), [0.6, 0.6]
    p, two, tm = np.array([6.729, 15.8, -0.78]), -I[2], -I[1]
    bent = [halfcad._revolved(halfcad._blade(p, two, tm, legs), p - 3.0 * I[2], I[1], 0.5)]
    s = halfcad._all(halfcad._bool("fuse", halfcad._corner(p, -I[0], two, tm, legs), bent), "solid")[0]
    assert check(s, faces=False)["counts"]["fail"]["kink"] >= 1


def test_a_groove_between_a_slope_and_the_wall_is_solid():
    """A desk hub's post had an arm to its wall whose underside rose to it at 50 degrees: 0.9 mm open at the parting face, nothing at its top."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    room = halfcad.Poly([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], [10, 10, 5, 15, 10, 10], {})
    def post(y):                                             # its back at y, an arm from there to the wall at 5, half a mm into it
        w = BRepBuilderAPI_MakePolygon()
        for q in ((0, 0), (y, 0), (5.5, (5.5 - y) * 0.84), (5.5, 8), (0, 8)):
            w.Add(halfcad._p(np.array([0.0, *q])))
        w.Close()
        return halfcad._slab(BRepBuilderAPI_MakeFace(w.Wire(), True).Face(), np.array([1.2, 0, 0]))
    box = np.array([-20, -20, 0.4]), np.array([20, 20, 20.0])
    (got,) = halfcad._bridges([post(3.7)], room.solid(), 1.2, 0.3, 1.2, room, box)
    inside = halfcad._inside(got)
    assert inside(np.array([0.6, 4.9, 0.5])) and inside(np.array([0.6, 4.3, 0.45]))
    assert not halfcad._bridges([post(3.0)], room.solid(), 1.2, 0.3, 1.2, room, box)      # 1.5 mm open: powder leaves that
