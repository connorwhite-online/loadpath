# ci-group: step
"""A half of ribs on an even wall as a STEP solid, from the surfaces it was made of (halfstep.py)."""
import numpy as np
import pytest

pytest.importorskip("OCP")
pytest.importorskip("numba")
from loadpath import halfstep
from loadpath.skinribs import Interior, Ribs, solid
from loadpath.spec import study_from_dict

WHOLE = {"type": "box", "min": [-20, -15, 0], "max": [20, 15, 20]}
HEIGHT, AT = 3.0, 4.0


def _half():
    """The lower half of a closed box: a lip past the cut, a screw boss with its bore, one rib across."""
    ring = {"type": "subtract", "shapes": [{"type": "box", "min": [-18.8, -13.8, 7], "max": [18.8, 13.8, 12]},
                                             {"type": "box", "min": [-17.6, -12.6, 6], "max": [17.6, 12.6, 13]}]}
    raw = {
        "name": "half", "material": "pa12", "process": "sls", "minMember": 1.2, "goal": {"safetyFactor": 1.5},
        "designSpace": {"type": "intersect", "shapes": [WHOLE, {"type": "box", "min": [-25, -20, -5], "max": [25, 20, 10]}]},
        "skin": {"thickness": 1.2, "of": WHOLE},
        "preserve": [{"id": "lip", "shape": ring},
                     {"id": "boss", "shape": {"type": "cylinder", "p0": [-10, 0, 0.5], "p1": [-10, 0, 9], "r": 3, "rInner": 1.25}}],
        "keepOut": [{"id": "screw", "bore": True, "shape": {"type": "cylinder", "p0": [-10, 0, 1.2], "p1": [-10, 0, 9.5], "r": 1.25}}],
        "supports": [{"shape": {"type": "box", "min": [-20, -15, -1], "max": [20, 15, 0.3]}}],
        "loadCases": [{"name": "press", "loads": [{"region": "lip", "force": [0, 0, -20]}]}], "resolution": {"pitch": 0.6}}
    study = study_from_dict(raw)
    it = Interior(study, 1.2, 1.2, cell=2.4)
    it.prepare([(0, AT)])
    mesh, _ = solid(it, Ribs(1.2, 1.2, [(0, AT)], [HEIGHT]), pitch=0.36)
    return raw, study, mesh, {"format": "loadpath.structure/1", "wall": 1.2, "ribWidth": 1.2, "ribPlanes": [[0, AT, HEIGHT]]}


@pytest.fixture(scope="module")
def half():
    return _half()


def _faces(path):
    """(planes as unit normal and offset, radii of the cylinders) of a STEP file."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from loadpath.step import read_step

    planes, round_ = [], []
    ex = TopExp_Explorer(read_step(path), TopAbs_FACE)
    while ex.More():
        s = BRepAdaptor_Surface(TopoDS.Face(ex.Current()))
        if s.GetType() == GeomAbs_Plane:
            d, o = s.Plane().Axis().Direction(), s.Plane().Location()
            d = np.array([d.X(), d.Y(), d.Z()])
            planes.append((d, d @ [o.X(), o.Y(), o.Z()]))
        elif s.GetType() == GeomAbs_Cylinder:
            round_.append(s.Cylinder().Radius())
        ex.Next()
    return planes, round_


def test_walls_ribs_and_bores_are_planes_and_cylinders_in_the_file(half, tmp_path):
    _, study, mesh, report = half
    path = str(tmp_path / "half.step")
    r = halfstep.write(study, mesh, report, path)
    assert r["ok"], r
    assert r["volume"] == pytest.approx(mesh.volume, rel=1e-3) and r["cornersOff"] <= 2 * halfstep.TOL
    assert r["farthest"] <= max(2 * halfstep.TOL, r["ownFacets"] + halfstep.TOL) and "curvedRefused" not in r
    planes, radii = _faces(path)
    at = lambda a, x: sum(abs(abs(d[a]) - 1) < 1e-9 and abs(c * d[a] - x) < 1e-6 for d, c in planes)     # noqa: E731
    for a, x in ((0, 20.0), (0, 18.8), (1, 13.8), (2, 0.0), (2, 1.2),             # the outside, and the wall's own inside
                 (0, AT - 0.6), (0, AT + 0.6), (2, 12.0)):                           # the rib's two sides, the lip's end
        assert 1 <= at(a, x) <= 4, (a, x, at(a, x))
    bore = study.keep_out[0].shape.r                                                # (opened by what the process leaves small)
    assert {round(q, 3) for q in radii} == {round(bore, 3), 3.0}                   # the bore and the boss
    assert r["faces"]["free"] >= 4                                                  # the rib's top and feet, one smooth face a stretch
    assert r["area"]["facet"] < 0.06 * sum(r["area"].values())                      # where they end on something
    assert "notes" not in r, r["notes"]                                             # (no stretch of them refused and left in facets)


def test_a_solid_that_is_not_the_half_is_not_written(half, tmp_path, monkeypatch):
    _, study, mesh, report = half
    real = halfstep.solid
    monkeypatch.setattr(halfstep, "solid", lambda m, s, n, curved, ribs: real(m.copy().apply_translation([0, 0, 1.0]), [], n, curved))
    r = halfstep.write(study, mesh, report, str(tmp_path / "off.step"))
    assert not r["ok"] and "from the STL" in r["why"] and not (tmp_path / "off.step").exists()


def test_the_run_writes_it_beside_the_stl_and_says_what_is_facets(half, tmp_path):
    import json

    from loadpath.enclosure import _fresh
    from loadpath.surfaceread import facets

    raw, _, mesh, report = half
    design = tmp_path / "design-base"
    design.mkdir()
    mesh.export(str(design / "half.stl"))
    for path, what in ((tmp_path / "half.study.json", raw), (design / "report.json", report)):
        path.write_text(json.dumps(what))
    r = _fresh("step", str(tmp_path / "half.study.json"), str(design))
    assert r["ok"] and (design / "half.step").exists(), r
    said = facets(r)
    assert f"{r['faces']['plane']} planes, 2 cylinders" in said and f"{r['faces']['facet']} facets" in said
    # a half the optimizer grew has no rib to name: its outside, its wall and what is drawn still have their faces
    (design / "half.step").unlink()
    (design / "report.json").write_text(json.dumps({"passes": True}))
    r = _fresh("step", str(tmp_path / "half.study.json"), str(design))
    assert r["ok"] and r["faces"]["cylinder"] == 2, r
    (design / "half.stl").unlink()
    assert "no delivered part" in facets(_fresh("step", str(tmp_path / "half.study.json"), str(design)))


def test_where_curved_faces_make_no_right_solid_the_flats_and_bores_are_written(half, tmp_path, monkeypatch):
    _, study, mesh, report = half
    real = halfstep._try
    monkeypatch.setattr(halfstep, "_try", lambda m, s, curved, ribs: {"why": "folded"} if curved else real(m, s, curved))
    r = halfstep.write(study, mesh, report, str(tmp_path / "half.step"))
    assert r["ok"] and r["curvedRefused"] == "folded" and set(r["faces"]) == {"plane", "cylinder", "facet"}, r
    assert r["farthest"] <= 2 * halfstep.TOL


def test_a_turned_outside_is_one_surface_and_so_is_its_wall():
    """A lathe's profile, a quarter ellipse 20 by 9 mm, in 96 facets round: no sphere, no cylinder."""
    import trimesh

    a = np.linspace(0, np.pi / 2, 40)[:-1]
    mesh = trimesh.creation.revolve([[0, 0], *np.c_[20 * np.cos(a), 9 * np.sin(a)].tolist(), [0, 9]], sections=96)
    got = halfstep.turned(mesh, wall=1.2)
    assert [w for _, w in got] == ["outside", "wall"]
    (out, _), (inside, _) = got
    u = np.linspace(0.1, 1.4, 30)
    P = np.c_[20 * np.cos(u) * np.cos(3 * u), 20 * np.cos(u) * np.sin(3 * u), 9 * np.sin(u)]
    assert np.abs(np.abs(out.axis) - [0, 0, 1]).max() < 1e-9 and out.dist(P).max() < 2e-3
    n = np.c_[np.cos(u) * np.cos(3 * u) / 20, np.cos(u) * np.sin(3 * u) / 20, np.sin(u) / 9]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    assert inside.dist(P - 1.2 * n).max() < 4e-3
    assert out.bow <= halfstep.COARSE and inside.bow == out.bow


def test_a_corner_of_three_rounds_is_a_sphere_of_their_radius():
    from manifold3d import Manifold

    from loadpath.shapes import trimesh_from_manifold
    b = Manifold.batch_hull([Manifold.sphere(4.0, 64).translate((x, y, z)) for x in (-10, 10) for y in (-8, 8) for z in (-6, 6)])
    got = halfstep.turned(trimesh_from_manifold(b), wall=1.0)
    balls = [s for s, w in got if w == "outside"]
    assert len(got) == 16 and len(balls) == 8
    assert {round(s.r, 2) for s in balls} == {4.0} and {round(s.r, 2) for s, w in got if w == "wall"} == {3.0}
    assert sorted(tuple(np.round(s.c, 1)) for s in balls) == [(x, y, z) for x in (-10, 10) for y in (-8, 8) for z in (-6, 6)]


def test_a_rib_is_at_the_profile_it_was_drawn_at(half):
    """Its top and feet, against the field the mesh was cut from, where the mesh's own facets stand up to 0.08 mm inside it."""
    from loadpath.skinribs import _blend

    _, study, mesh, report = half
    m = mesh.copy()
    m.merge_vertices()
    made = halfstep.surfaces(study, report)
    at, lab, _ = halfstep.put(m, [s for s, _ in made])
    _, got = halfstep.sweeps(at, lab, halfstep.ridges(made, report))
    got = [c for c in got if abs(c.axis[1]) > 0.9 and abs(c.normal(np.array([[AT, 5.0, 1.2 + HEIGHT]]))[0, 2]) > 0.9
           and c.dist(np.array([[AT, 5.0, 1.2 + HEIGHT]]))[0] < 2e-3]
    assert got
    for c in got:
        P = c.h(c._u)
        P = P[:, :1] * c.t + P[:, 1:] * c.n
        s, z = np.abs(P[:, 0] - AT), P[:, 2] - 1.2
        assert np.abs(_blend(z, -_blend(0.6 - s, HEIGHT - z, 0.42), 0.6)).max() < 4e-3


def test_a_calm_curve_keeps_every_corner_and_a_shared_one_stays_put(half):
    _, study, mesh, report = half
    m = mesh.copy()
    m.merge_vertices()
    at, lab, _ = halfstep.put(m, [s for s, _ in halfstep.surfaces(study, report)])
    swept, curves = halfstep.sweeps(at, lab)
    V, W = np.asarray(at.vertices), np.asarray(swept.vertices)
    assert curves and np.linalg.norm(W - V, axis=1).max() <= halfstep.TOL + 1e-9
    held = np.unique(at.faces[lab > 0])
    assert np.array_equal(V[held], W[held])
    for c in curves:
        k = c.h.derivative(2)(c._u)                                                 # (curvature continuous: no jump at a knot)
        assert np.linalg.norm(np.diff(k, axis=0), axis=1).max() < 0.05 * max(np.linalg.norm(k, axis=1).max(), 1e-9) + 1e-6


def test_a_curved_surface_and_opencascade_agree_on_which_side_is_out():
    """step._cylinder_region runs a face's edges by `normal`: turned over, OpenCascade refuses every face made on the surface."""
    from OCP.gp import gp_Pnt, gp_Vec

    x = np.linspace(0, 2, 12)
    h = halfstep._curve(np.c_[x + 1.0, np.sin(x)], np.ones(12), 1e-4)
    up, t = np.eye(3)[2], np.eye(3)[0]
    n = np.cross(up, t)
    made = [halfstep.Carried(up, t, n, h, c=np.zeros(3)), halfstep.Ball(up, t, n, np.zeros(3), 2.0), halfstep.Carried(up, t, -n, h, span=(0, 3)),
            halfstep.Carried(-up, t, n, h, span=(-3, 0))]
    with pytest.raises(ValueError, match="left-handed"):
        halfstep.Carried(up, t, n, h, span=(0, 3))
    for s in made:
        P = s.onto(np.array([[2.0, 1.0, 0.8], [1.5, 0.7, 0.5]]))
        for p, (u, v), m in zip(P, s.uv(P), s.normal(P)):
            at, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
            s.geom().D1(float(u), float(v), at, du, dv)
            w = np.array(du.Crossed(dv).Coord())
            assert np.linalg.norm(np.array(at.Coord()) - p) < 1e-6 and w @ m > 0.9999 * np.linalg.norm(w)


def test_a_turned_outside_goes_all_the_way_round_in_the_solid():
    """Its faces meet where the angle starts again, and near the axis a facet's side is no straight line in (angle, length)."""
    import trimesh

    from loadpath.step import shape_valid

    a = np.linspace(0, np.pi / 2, 40)[:-1]
    mesh = trimesh.creation.revolve([[0, 0], *np.c_[20 * np.cos(a), 9 * np.sin(a)].tolist(), [0, 9]], sections=96)
    (out, _), *_ = halfstep.turned(mesh)
    shape, _, _, used = halfstep.solid(mesh, [out], notes := [])
    assert shape_valid(shape) and used and not notes, notes
    area = [a for k, a in halfstep.kinds(shape, []) if k == "free"]
    assert len(area) <= 3 and sum(area) > 0.99 * (mesh.area - np.pi * 400)        # (in thirds at most, but for the cap on the axis)


def test_no_face_has_two_loops_that_touch_at_a_corner(tmp_path):
    """Valid as made; but read from the file of a pendant's cover, such a face's loops crossed and the whole solid was refused."""
    import trimesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_FORWARD, TopAbs_VERTEX, TopAbs_WIRE
    from OCP.TopExp import TopExp_Explorer

    from loadpath.step import shape_valid, write_step

    def each(shape, kind):
        ex, got = TopExp_Explorer(shape, kind), []
        while ex.More():
            got.append(ex.Current())
            ex.Next()
        return got
    a = np.linspace(0, np.pi / 2, 40)[:-1]
    mesh = trimesh.creation.revolve([[0, 0], *np.c_[20 * np.cos(a), 9 * np.sin(a)].tolist(), [0, 9]], sections=96)
    (out, _), *_ = halfstep.turned(mesh)
    V, F = np.array(mesh.vertices), np.asarray(mesh.faces)
    # two corners, away from where the thirds meet, whose rings of triangles have one corner in common, out of the round
    turn = np.abs(np.arctan2(*V[:, :2].T))
    p = int(np.argmin(np.abs(turn - 0.5) + np.abs(V[:, 2] - 5.0)))
    near = lambda v: set(F[(F == v).any(axis=1)].ravel().tolist())      # noqa: E731
    q = next(v for w in near(p) for v in near(w) - near(p) if near(v) & near(p) == {w})
    V[[p, q]] *= 1.03
    shape, _, _, used = halfstep.solid(trimesh.Trimesh(V, F, process=False), [out])
    assert shape_valid(shape) and used
    holed = [w for f in each(shape, TopAbs_FACE) if len(w := each(f, TopAbs_WIRE)) > 1]
    for loops in holed:
        at = [v for w in loops for v in {v.__hash__() for v in (q.Oriented(TopAbs_FORWARD) for q in each(w, TopAbs_VERTEX))}]
        assert len(at) == len(set(at))
    assert holed and write_step(shape, str(tmp_path / "touch.step"), verify=True)["readBackValid"]
    area = [a for k, a in halfstep.kinds(shape, []) if k == "free"]
    assert sum(area) > 0.95 * (mesh.area - np.pi * 400)


def test_a_curved_face_and_the_face_beside_it_share_their_edge(half):
    """The edge was the chord of the STL's facets, and the curved face bowed out from under it: a gap along it in the file."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS

    from loadpath.surfacing import _edge_face_map

    def gaps(shape):
        m, out = _edge_face_map(), []
        TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, m)
        for i in range(1, m.Extent() + 1):
            e, two = TopoDS.Edge(m.FindKey(i)), [TopoDS.Face(f) for f in m.FindFromIndex(i)]
            t0, t1 = BRep_Tool.Range_s(e)
            on = []
            for f in two:
                c, s = BRep_Tool.CurveOnSurface_s(e, f, t0, t1), BRepAdaptor_Surface(f)
                on.append([s.Value(*c.Value(float(t)).Coord()).Coord() for t in np.linspace(t0, t1, 9)])
            out.append(np.linalg.norm(np.subtract(*on), axis=1).max())
        return np.array(out)

    _, study, mesh, report = half
    made, notes, real = halfstep.surfaces(study, report), [], halfstep.seams
    before = []
    try:
        halfstep.seams = lambda shape: (before.append(gaps(shape)), real(shape))[1]
        shape, *_ = halfstep.solid(mesh, [s for s, _ in made], notes, True, halfstep.ridges(made, report))
    finally:
        halfstep.seams = real
    met, after = next(n["seams"] for n in notes if "seams" in n), gaps(shape)
    assert BRepCheck_Analyzer(shape).IsValid()
    assert (before[0] > 2e-4).sum() > 4 * (after > 2e-4).sum() and after.max() <= before[0].max()
    assert met["edges"] > 4 * met["left"]
