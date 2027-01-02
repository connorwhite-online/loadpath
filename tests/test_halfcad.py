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
    # a mesh the construction does not match (here a wall cut thinner than it says) has the file read off it
    (design / "report.json").write_text(json.dumps({**report, "wall": 1.8}))
    r = halfstep.deliver(str(tmp_path / "half.study.json"), str(design))
    assert r.get("from") != "construction" and not r["construction"]["ok"] and r["construction"]["why"], r
    (design / "report.json").write_text(json.dumps({"wall": 1.2}))          # (the optimizer's report)
    r = halfstep.deliver(str(tmp_path / "half.study.json"), str(design))
    assert "drawn construction" in r["construction"]["why"] and r["path"], r
    assert sorted(q.name for q in design.iterdir()) == ["half.step", "half.stl", "report.json"]
