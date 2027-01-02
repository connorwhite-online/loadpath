# ci-group: analysis
"""An even wall with sized ribs (skinribs.py) on a small shell with a mount standing off its floor."""
import json
import os

import numpy as np
import pytest
import trimesh

pytest.importorskip("numba")
from loadpath import skinribs
from loadpath.skinribs import (
    Interior,
    Ribs,
    baseline,
    covers,
    design,
    making,
    mirrored,
    size,
    _corner,
    solid,
    tallest_rib,
)
from loadpath.spec import study_from_dict


def _tray(push=60.0, **extra):
    """A 60 x 36 x 14 mm shell open at the top; a pad 4 mm off its floor is pushed down."""
    return {"name": "tray", "material": "pa12", "process": "sls", "minMember": 1.2, "goal": {"safetyFactor": 1.5},
            "designSpace": {"type": "box", "min": [-30, -18, 0], "max": [30, 18, 14]},
            "skin": {"thickness": 1.2, "openings": [
                {"shape": {"type": "box", "min": [-28.8, -16.8, 12.8], "max": [28.8, 16.8, 14.5]}, "inward": "-z",
                 "depth": 0.1}]},
            "preserve": [{"id": "mount-part", "shape": {"type": "box", "min": [-6, -6, 5.2], "max": [6, 6, 6.4]}}],
            "keepOut": [{"id": "part", "body": True, "bore": False, "insertFrom": "+z",
                         "shape": {"type": "box", "min": [-6, -6, 6.4], "max": [6, 6, 10]}}],
            "supports": [{"shape": {"type": "box", "min": [-31, -19, 8], "max": [-28.7, 19, 12]}},
                         {"shape": {"type": "box", "min": [28.7, -19, 8], "max": [31, 19, 12]}}],
            "loadCases": [{"name": "push", "loads": [{"region": "mount-part", "force": [0, 0, -push]}]}],
            "resolution": {"pitch": 0.6}, **extra}


@pytest.fixture(scope="module")
def tray():
    it = Interior(study_from_dict(_tray()), 1.2, 1.2, cell=2.4)
    return it.prepare(it.crossed(it.layout(pitch=9.0)))


def test_the_free_edge_of_a_rib_is_held_to_its_buckling_height():
    # 0.43 pi^2 E / (12 (1 - nu^2)) (t / h)^2 at the returned height is the stress asked for
    h = tallest_rib(1.2, 29.0, 1900.0, 0.39)
    assert 0.43 * np.pi ** 2 * 1900.0 / (12 * (1 - 0.39 ** 2)) * (1.2 / h) ** 2 == pytest.approx(29.0)


def test_an_edge_leans_where_the_wall_is_stiff():
    """A board's straight edge on the side wall of a tray, its push's middle off the edge's: what the tiles of wall take adds up to that
    push through that point, none of them pulls, and the free rim takes less than the wall down by the floor."""
    d = _tray()
    d["loadCases"][0]["loads"] = [{"region": "skin", "force": [0, 20, 0], "at": [3.0, 17.4, 6.0], "distribution": "flat",
                                   "shape": {"type": "box", "min": [-12, 16, 1.5], "max": [12, 18.5, 12]}}]
    it = Interior(study_from_dict(d), 1.2, 1.2, cell=2.4)
    it.prepare([])
    push = it.read(1.2, [], it.bases, grads=False)["floor"][0][0]
    at = np.array([0.5 * (np.asarray(b.lo) + b.hi) for b in it.flats[0][0]["boxes"]])
    assert push.min() >= 0 and push.sum() == pytest.approx(20.0)
    assert (push @ at / 20.0)[[0, 2]] == pytest.approx([3.0, 6.0], abs=0.15)
    assert sum(float(ld.force[1]) for ld in it.landed([[push]]).load_cases[0].loads) == pytest.approx(20.0)
    assert push[at[:, 2] < 4].sum() > 1.3 * push[at[:, 2] > 9.5].sum()


def test_a_half_that_holds_nothing_is_read_too():
    """A flat lid has no mount in it (a debug box's cover): its wall is still pushed and read."""
    d = _tray(preserve=[], keepOut=[])
    d["loadCases"] = [{"name": "push", "loads": [{"shape": {"type": "box", "min": [-6, -6, 0], "max": [6, 6, 1.2]}, "force": [0, 0, -20]}]}]
    it = Interior(study_from_dict(d), 1.2, 1.2, cell=2.4)
    it.prepare(it.crossed(it.layout(pitch=18.0)))
    r = it.read(1.2, [0.0] * len(it.planes), it.bases, grads=False)
    assert 0 < r["stress"][0] < 9 and r["gap"] == [0.0]


def test_a_cut_that_ends_behind_the_wall_thins_nothing(tmp_path):
    """What comes off beside a Raspberry Pi computer's window ends 0.02 mm behind the wall. Its distance was off by 0.2 mm, and the
    wall stepped back by 0.15 all along it."""
    import manifold3d as m3d

    from loadpath.shapes import trimesh_from_manifold
    ring = m3d.Manifold.cube((98.36, 126.9, 8), True) - m3d.Manifold.cube((91.8, 121, 9), True)
    trimesh_from_manifold(ring.translate((0, 0, 10))).export(tmp_path / "ring.stl")
    d = _tray(preserve=[], keepOut=[], loadCases=[{"name": "push", "loads": [{"shape": {"type": "box", "min": [-6, -6, 0], "max": [6, 6, 1.2]},
                                                                              "force": [0, 0, -20]}]}],
              supports=[{"shape": {"type": "box", "min": [-51, -66, 4], "max": [51, -63.7, 8]}}],
              designSpace={"type": "box", "min": [-50.4, -65, 0], "max": [50.4, 65, 24]})
    d["skin"]["openings"] = [{"shape": {"type": "box", "min": [-48.8, -63.8, 22.8], "max": [48.8, 63.8, 24.5]}, "inward": "-z", "depth": 0.1}]
    lifts = []
    for more in ([], [{"shape": {"type": "mesh", "path": str(tmp_path / "ring.stl")}, "rim": True}]):
        q = {**d, "skin": {**d["skin"], "openings": d["skin"]["openings"] + more}}
        lifts.append(Interior(study_from_dict(q), 1.2, 1.2, cell=2.4).lift)
    assert np.abs(lifts[1] - lifts[0]).max() < 0.01


def test_a_round_wall_is_even_where_a_room_just_behind_it_comes_off(tmp_path):
    """A ring of room 0.02 mm behind a cup's wall, as the plan takes off beside a port: read off the ring's own grid the wall was
    fluted all round."""
    import manifold3d as m3d

    from loadpath.shapes import trimesh_from_manifold
    ring = m3d.Manifold.cylinder(8, 38.78, 38.78, 256) - m3d.Manifold.cylinder(8, 36, 36, 256)
    trimesh_from_manifold(ring.translate((0, 0, 3))).export(tmp_path / "ring.stl")
    d = _tray(preserve=[], keepOut=[], supports=[{"shape": {"type": "cylinder", "p0": [0, 0, 0], "p1": [0, 0, 1.2], "r": 40.1}}],
              designSpace={"type": "cylinder", "p0": [0, 0, 0], "p1": [0, 0, 14], "r": 40})
    d["skin"]["openings"] = [{"shape": {"type": "mesh", "path": "ring.stl"}, "rim": True},
                             {"shape": {"type": "cylinder", "p0": [0, 0, 12.8], "p1": [0, 0, 14.5], "r": 20}, "inward": "-z", "depth": 0.1}]
    d["loadCases"] = [{"name": "push", "loads": [{"shape": {"type": "box", "min": [-6, -6, 0], "max": [6, 6, 1.2]}, "force": [0, 0, -20]}]}]
    it = Interior(study_from_dict(d, base_dir=str(tmp_path)), 1.2, 1.2, cell=2.4)
    it.prepare([])
    cut = solid(it, Ribs(1.2, 1.2, []), pitch=0.5)[0].section([0, 0, 1], [0, 0, 7]).vertices
    r = np.hypot(cut[:, 0], cut[:, 1])
    assert np.ptp(r[r < 39.5]) < 0.05


def test_no_needle_tilts_out_of_the_outside(tmp_path):
    """A long side joined to a short edge at its far corner by one triangle: 0.05 mm high on a puck, 48 long, it stood 40 degrees to the
    face it lies in and was seen as a dotted line in every picture."""
    V = np.array([[-30, -18, 0], [30, -18, 0], [30, 18, 0], [-30, 18, 0], [-30, -18, 14], [30, -18, 14], [30, 18, 14], [-30, 18, 14], [29.8, -17.95, 14.0]])
    F = [[0, 2, 1], [0, 3, 2], [0, 1, 5], [0, 5, 8], [0, 8, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7], [4, 8, 7], [8, 6, 7], [8, 5, 6]]
    trimesh.Trimesh(V, F, process=False).export(tmp_path / "body.stl")
    it = Interior(study_from_dict(_tray(designSpace={"type": "mesh", "path": "body.stl"}), base_dir=str(tmp_path)), 1.2, 1.2, cell=2.4)
    it.prepare([])
    m = solid(it, Ribs(1.2, 1.2, []), pitch=0.5)[0]
    c, n = m.triangles_center, m.face_normals
    long = m.edges_unique_length[m.faces_unique_edges].max(1) > 20
    side = long & (c[:, 1] < -17.9) & (c[:, 2] < 13.9) & (m.area_faces > 1e-3)
    assert side.any() and np.degrees(np.arccos(np.clip(-n[side, 1], -1, 1))).max() < 5


def test_a_post_on_the_wall_gets_no_web_unless_a_load_asks(tray):
    """A pad in the air has to have webs; one that stands on the floor is tried without."""
    tray.crossed(tray.layout(pitch=9.0), None)
    assert set().union(*tray.holding.values()) == {"mount-part"}
    tray.crossed(tray.layout(pitch=9.0))
    d = _tray()
    for into in (0.2, 1.0):                              # 1 mm into the wall, and 0.2: less than a cell
        d["preserve"][0]["shape"]["min"][2] = into
        it = Interior(study_from_dict(d), 1.2, 1.2, cell=2.4)
        it.crossed(it.layout(pitch=9.0), None)
        assert not it.holding
    it.crossed(it.layout(pitch=9.0))
    assert it.holding


def test_two_walls_closer_than_a_rib_is_wide_are_one():
    """Powder stays in a slot a rib could not stand in (#214): 0.6 mm between two stops is filled, 2 mm is left."""
    from loadpath.shapes import manifold_from_trimesh
    d = _tray(keepOut=[])
    slab = lambda x, w: {"id": f"mount-{x}", "shape": {"type": "box", "min": [x, -5, 0.2], "max": [x + w, 5, 8]}}   # noqa: E731
    d["preserve"] = [slab(-10, 1.2), slab(-8.2, 1.2), slab(8, 1.2), slab(11.2, 1.2)]
    d["loadCases"][0]["loads"][0]["region"] = "mount--10"
    it = Interior(study_from_dict(d), 1.2, 1.2, cell=2.4)
    it.prepare(it.crossed(it.layout(pitch=18.0), None))
    m = manifold_from_trimesh(solid(it, Ribs(1.2, 1.2, it.planes, [0.0] * len(it.planes)), pitch=0.36)[0])
    import manifold3d as mf
    share = lambda x, w: (m ^ mf.Manifold.cube((w, 8, 3)).translate((x, -4, 3.5))).volume() / (w * 24)   # noqa: E731
    assert share(-8.8, 0.6) > 0.95 and share(9.2, 2.0) < 0.05


def test_a_rib_flush_with_a_boss_runs_on_into_it():
    """Two faces in one plane have no corner to fillet: blended all the same, a rib as tall as the boss it meets stood 0.15 mm
    proud of both in a lump (a case's corner bosses, the inner face of a puck's lip)."""
    d = _tray(keepOut=[])
    d["preserve"] = [{"id": "boss", "shape": {"type": "box", "min": [-5, -5, 0.2], "max": [5, 5, 8]}}]
    d["loadCases"][0]["loads"][0]["region"] = "boss"
    it = Interior(study_from_dict(d), 1.2, 1.2, cell=2.4)
    it.prepare([(0, 0.0), (1, 3.0)])
    for H in (6.8, 0.0):                            # the rib's own height, and the web's that follows the boss
        V = solid(it, Ribs(1.2, 1.2, it.planes, [H, H]), pitch=0.36)[0].vertices
        assert V[np.abs(V[:, :2]).max(1) < 7, 2].max() < 8.09
    # one that meets a wall square keeps its fillet
    assert _corner(np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))[0] == pytest.approx(1.0)
    assert _corner(np.array([[0, 0, 1.0]]), np.array([[0, 0, 1.0]]))[0] == pytest.approx(0.0)


def test_a_posts_foot_is_as_round_as_it_asks_on_the_floor_and_on_another():
    """A puck's board posts met the floor on 0.5 mm and the cell's rib beside them square, whatever they carried."""
    from loadpath.shapes import manifold_from_trimesh
    from loadpath.snaproot import radius
    d = _tray(keepOut=[])
    post = lambda i, lo, hi, **k: {"id": i, "shape": {"type": "box", "min": lo, "max": hi}, **k}   # noqa: E731
    d["preserve"] = [post("plain", [-15, -4, 0.2], [-13, 4, 10]), post("round", [-1, -4, 0.2], [1, 4, 10], blend=1.2),
                     post("step", [10, -4, 0.2], [20, 4, 4]), post("on", [14, -4, 3.9], [16, 4, 10], blend=1.2)]
    d["loadCases"][0]["loads"][0]["region"] = "plain"
    it = Interior(study_from_dict(d), 1.2, 1.2, cell=2.4)
    it.prepare([(1, 15.0)])
    m = manifold_from_trimesh(solid(it, Ribs(1.2, 1.2, it.planes, [0.0]), pitch=0.36)[0])
    r = [radius(m, (x, 0.3, 7.0), (1, 0, 0), (0, 0, -1), 2.0, 0.0)[0] for x in (-14, 0, 15)]
    assert r[0] < 0.7 and r[1] == pytest.approx(1.2, abs=0.25) and r[2] == pytest.approx(1.2, abs=0.25), r


def test_a_slot_at_the_parting_face_is_filled_up_to_it():
    """Of a slot 0.6 mm wide that opens at the parting face (#214) the first 0.6 mm stayed open, reached from beyond the face."""
    from loadpath.shapes import manifold_from_trimesh
    d = _tray(keepOut=[])
    d["designSpace"] = {"type": "intersect", "shapes": [d["designSpace"], {"type": "box", "min": [-31, -19, -1], "max": [31, 19, 8]}]}
    d["skin"]["openings"] = []
    d["skin"]["of"] = {"type": "box", "min": [-30, -18, 0], "max": [30, 18, 14]}
    d["preserve"] = [{"id": f"mount-{i}", "shape": {"type": "box", "min": [x, -5, 0.2], "max": [x + 1.2, 5, 8]}} for i, x in enumerate((-10, -8.2))]
    d["loadCases"][0]["loads"][0]["region"] = "mount-0"
    it = Interior(study_from_dict(d), 1.2, 1.2, cell=2.4)
    it.prepare(it.crossed(it.layout(pitch=18.0), None))
    m = manifold_from_trimesh(solid(it, Ribs(1.2, 1.2, it.planes, [0.0] * len(it.planes)), pitch=0.36)[0])
    import manifold3d as mf
    assert (m ^ mf.Manifold.cube((0.6, 8, 0.6)).translate((-8.8, -4, 7.4))).volume() > 0.95 * 0.6 * 8 * 0.6


def test_the_solid_is_what_the_model_weighed(tray):
    z = [np.full(b["n"], 0.6) for b in tray.bases]
    phi = tray.fill(1.2, z, tray.bases)[0]
    ribs = Ribs(1.2, 1.2, tray.planes, tray.high(np.ravel(z), tray.bases))
    mesh, shut = solid(tray, ribs, pitch=0.36)
    assert mesh.is_watertight and shut < 1.0                       # no pocket closed in behind a rib
    assert mesh.volume == pytest.approx(phi.sum() * tray.model.dv, rel=0.05)
    assert np.allclose(mesh.bounds, [[-30, -18, 0], [30, 18, 14]], atol=1e-6)


def test_gradients_match_a_step(tray):
    rng = np.random.default_rng(0)
    cuts = np.cumsum([b["n"] for b in tray.bases])[:-1]
    x = rng.uniform(0.5, 0.8, sum(b["n"] for b in tray.bases))

    def norm(x):
        r = tray.read(1.2, np.split(x, cuts), tray.bases)
        return r["pnorm"][0][0], r
    _, r = norm(x)
    g = r["jac"][0][1:] / r["pnorm"][0][1]                         # the jacobian is of the norm scaled to the peak
    d = -g / np.linalg.norm(g)
    up, down = norm(x + 2e-3 * d)[0], norm(x - 2e-3 * d)[0]
    assert (up - down) / 4e-3 == pytest.approx(float(g @ d), rel=0.15)
    dv = (norm(x + 2e-3 * d)[1]["volume"] - norm(x - 2e-3 * d)[1]["volume"]) / 4e-3
    assert dv == pytest.approx(float(r["dvolume"][1:] @ d), rel=0.05)


def _held_to(travel, **extra):
    """The tray, its pad let sink by `travel` mm against the ends of its skin, away from which it is pushed."""
    d = _tray(150.0)
    d["goal"]["clearances"] = [{"name": "sink", "region": "mount-part", "maxTravel": travel, **extra, "relativeTo": {
        "region": "skin", "shape": {"type": "box", "min": [-31, -19, 6], "max": [31, 19, 13]}}}]
    return Interior(study_from_dict(d), 1.2, 1.2, cell=2.4)


@pytest.mark.parametrize("extra", [{"direction": "-z"}, {}])
def test_how_far_a_mount_may_move_is_read_and_answers_to_the_ribs(extra):
    it = _held_to(0.1, **extra)
    it.prepare(it.crossed(it.layout(pitch=9.0)))
    rng, cuts = np.random.default_rng(0), np.cumsum([b["n"] for b in it.bases])[:-1]
    x = rng.uniform(0.5, 0.8, sum(b["n"] for b in it.bases))
    r = it.read(1.2, np.split(x, cuts), it.bases)
    # the pad's own nodes, and the skin's ends, between the supports, go a little way with them
    w = it._carried()[it.carriers.index("mount-part")] @ r["u"][:, 0].reshape(-1, 3)
    assert 0.8 * -w[2] / 0.1 < r["travel"][0] < -w[2] / 0.1
    g = r["jacTravel"][0][1:]
    d = -g / np.linalg.norm(g)

    def smooth(x):                                           # (the peak itself hops from point to point)
        q = it.read(1.2, np.split(x, cuts), it.bases, grads=False)
        return q["travel"][0]
    assert (smooth(x + 5e-3 * d) - smooth(x - 5e-3 * d)) / 1e-2 == pytest.approx(float(g @ d), rel=0.15)


def test_ribs_are_sized_for_how_far_a_mount_may_move():
    got = {}
    for travel in (10.0, None):
        it = _held_to(travel or got[10.0][0] * 10.0 / 2)            # half as far as strength alone lets it go
        it.prepare(it.crossed(it.layout(pitch=9.0)))
        r = size(it, symmetry=mirrored(it), iterations=9)
        got[travel] = (max(r["travel"]), r["mass"], r["worst"])
    assert got[None][0] <= 1.02 and got[None][2] < 1.02 and got[None][1] > got[10.0][1]


def test_sized_ribs_are_lighter_than_a_grid_of_equal_ones():
    # 150 N: more than the bare wall carries (at 60 N it is enough, and there is nothing for a rib to win)
    it = Interior(study_from_dict(_tray(150.0)), 1.2, 1.2, cell=2.4)
    plain = baseline(it, pitches=(9.0,), walls=(1.0,), steps=3)
    it.prepare(it.crossed(it.layout(pitch=9.0)))
    axes = mirrored(it)
    assert {0, 1} <= set(axes)
    best = size(it, symmetry=axes, iterations=14)
    assert best["worst"] < 1.02 and max(plain["stress"]) <= 1.0
    assert best["mass"] < plain["mass"]
    # each rib is level, and there is none lower than it is wide
    assert all(h == 0 or h >= it.width for h in best["ribs"].heights) and max(best["ribs"].heights) > it.width


def test_making_follows_the_process():
    from loadpath.dfm_process import LIMITS, RESIN_WALLS

    m = making(study_from_dict(_tray()))
    assert (m["wall"], m["width"], m["draft"]) == (1.2, 1.2, 0.0)
    d = _tray(material="abs", casting={"draw": "+z", "sides": 1, "draft": 1.0})
    d.pop("process")
    m = making(study_from_dict(d))
    assert m["width"] == pytest.approx(LIMITS["moulding"]["rib"][2] * m["wall"]) and m["draft"] == 1.0
    assert RESIN_WALLS["abs"][0] <= m["wall"] <= m["wallMax"] <= RESIN_WALLS["abs"][1]
    assert (m["pull"], m["side"]) == (2, 1)


def test_ribs_stand_apart_and_off_the_side_walls():
    from loadpath.processcheck import RULES

    # a small ledge between two grid planes: the puck's webs stood 1.7 mm from grid ribs that were there already
    raw = _tray()
    raw["preserve"].append({"id": "ledge", "shape": {"type": "box", "min": [11, 16, 5], "max": [19, 17.5, 6.5]}})
    st = study_from_dict(raw)
    m = making(st)
    assert m["apart"] == 2 * m["wall"] and m["exit"] == RULES["sls"]["escapeHole"]
    it = Interior(st, 1.2, 1.2, cell=2.4, apart=m["apart"])
    for pitch in (4.0, 8.0, 12.0):
        planes = it.crossed(it.layout(pitch=pitch))
        for a, half in ((0, 30.0), (1, 18.0)):
            at = np.sort([c for b, c in planes if b == a])
            assert np.all(np.diff(at) - 1.2 >= m["apart"] - 1e-6), (pitch, a, at)
        assert max(abs(c) for b, c in it.layout(pitch=pitch) if b == 1) + 0.6 + m["apart"] <= 18 - 1.2 + 1e-6
        held = {m for ids in it.holding.values() for m in ids}
        assert {"mount-part", "ledge"} <= held and {k for k in it.holding} <= {(b, round(c, 3)) for b, c in planes}


def test_a_rib_steps_off_the_face_that_would_shave_it():
    # the part's side is at x = 6: a rib at 6.2 would be 1.2 mm wide under it and 0.5 beside it
    it = Interior(study_from_dict(_tray()), 1.2, 1.2, cell=2.4)
    c = it.beside(0, 6.2)
    assert abs(c - 6.0 - it.clearance) >= 0.6 - 0.15 and abs(c - 6.2) <= 1.5        # all beside it or all under it
    assert it.beside(0, 15.0) == 15.0 and it.beside(0, 0.0) == 0.0           # clear of it, or square across it


def test_ribs_shut_no_pocket():
    # a rim 4 mm in over the corner: with a rib each way the corner's cell is 7.2 mm wide below and 3.2 at its mouth
    raw = _tray()
    raw["preserve"].append({"id": "rim", "shape": {"type": "subtract", "shapes": [
        {"type": "box", "min": [-28.8, -16.8, 11], "max": [28.8, 16.8, 12.8]},
        {"type": "box", "min": [-24.8, -12.8, 10], "max": [24.8, 12.8, 14]}]}})
    planes = [(0, 0.0), (0, 21.0), (1, 9.0)]

    def opened(raw, planes, most):
        it = Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4, exit=4.0)
        it.holding, it.most = {}, most
        left = it.opened(planes)
        return left, [round(it.cap(p), 2) for p in left]
    # up to the rim they shut it, low ones leave room over them; the plane in the middle alone shuts nothing
    assert opened(raw, planes[:1], 9.8) == (planes[:1], [9.8])
    assert opened(raw, planes, 2.0) == (planes, [2.0] * 3)
    left, high = opened(raw, planes, 9.8)
    assert left and (len(left) < 3 or min(high) < 9.8)
    assert opened(raw, left, max(min(high), 0.1))[0] == left
    # a tray that is shut before there is a rib in it loses none to that
    raw["preserve"].append({"id": "lid", "shape": {"type": "box", "min": [-28.8, -16.8, 11], "max": [28.8, 16.8, 12.8]}})
    assert opened(raw, planes, 9.8) == (planes, [9.8] * 3)


def test_loads_the_wall_model_cannot_read_are_left_to_the_search():
    assert covers(_tray()) is None
    assert covers(_tray(structure="search"))
    # a screw is read from its boss, bore and preload, which the study draws as plain regions and loads
    assert covers(_tray(fasteners=[{"id": "screw-1", "size": "M2"}])) is None
    push = _tray()["loadCases"][0]["loads"][0]
    for odd in ({"loads": [dict(push, pressure=0.1)]}, {"loads": [dict(push, direction="any")]},
                {"loads": [push], "safetyFactor": 1.1}):
        assert "push" in covers(_tray(loadCases=[dict(name="push", **odd)]))
    assert "thermal" in covers(_tray(thermal={"heat": []}))
    assert covers(_tray(goal={"maxDeflection": 0.5}))


def test_a_warm_products_wall_is_ribbed_and_its_heat_read_on_what_comes_out(tmp_path, monkeypatch):
    """A `cooling` block alone sent a product to the search, which filled a speaker to 263 g of PETG (#291). Its wall is ribbed
    as any other's; its temperatures are then read on the finished mesh, and only one too hot goes to the search."""
    import json

    from loadpath import enclosure as E
    from loadpath.sharp import exact_manifold
    from loadpath.shapes import trimesh_from_manifold
    warm = lambda limit: {"ambient": 25.0, "components": [{"region": "part", "watts": 0.3, "maxTemp": limit}]}
    assert covers(_tray(cooling=warm(85.0))) is None and "feel" in covers(_tray(cooling=warm(85.0), feel=[{}]))
    design = tmp_path / "design"
    design.mkdir()

    def route(limit):
        raw, ran = _tray(cooling=warm(limit)), []
        (tmp_path / "tray.study.json").write_text(json.dumps(raw))

        def fresh(what, *args, **kw):
            ran.append(what)
            if what == "ribs":
                st = study_from_dict(raw)
                m = exact_manifold(st.preserve[0].shape)
                for p in st.preserve[1:]:
                    m = m + exact_manifold(p.shape)
                trimesh_from_manifold(m).export(design / "tray.stl")
                (design / "report.json").write_text("{}")
            return E.heat_read(*args, pitches=[2.0]) if what == "heat" else {"ok": True}
        monkeypatch.setattr(E, "_fresh", fresh)
        why = E._ribs(str(tmp_path / "tray.study.json"), raw, str(tmp_path), str(design), "whole", False, None)
        return why, ran, json.loads((design / "report.json").read_text())

    why, ran, rep = route(1000.0)
    t = rep["cooling"]["delivered"][-1]["components"][0]["temperature"]
    assert why is None and ran == ["ribs", "heat"] and rep["passes"] and t > 30.0
    why, _, rep = route(t - 5.0)
    assert why.startswith("the ribbed wall runs too hot: part") and not rep["passes"]

    def stopped(what, *args, **kw):
        raise E._Killed("ribs process ended with code -9 and no result (out of memory?)")
    monkeypatch.setattr(E, "_fresh", stopped)
    raw = _tray(cooling=warm(85.0))
    assert "out of memory" in E._ribs(str(tmp_path / "tray.study.json"), raw, str(tmp_path), str(design), "whole", False, None)
    with pytest.raises(E._Killed):
        E._ribs(str(tmp_path / "tray.study.json"), _tray(), str(tmp_path), str(design), "whole", False, None)


def test_shells_that_take_turns_are_each_read_once(monkeypatch):
    """A watch's back swung between two shells, and each was solved on tetrahedra again every time it came up."""
    from types import SimpleNamespace

    import trimesh
    turns, solved, now = iter([8.0, 12.0] * 3), [], {}

    def baseline(it, **_):
        now.update(pitch=next(turns), n=len(it.names))
        return {"ribs": SimpleNamespace(wall=1.2), "height": 0.3, "pitch": now["pitch"], "holding": [], "floor": None, "mass": 5.0,
                "stress": np.full(now["n"], 0.9), "travel": np.zeros(now["n"]), "gap": [0.1], "worst": 0.9}

    def confirm(study, mesh, size):
        solved.append(now["pitch"])
        moved = 1.3 if now["pitch"] < 10.0 else 0.4          # the lighter one moves too far
        return {"safetyFactor": 5.0, "moved": moved, "use": np.full(now["n"], 0.6), "travel": np.full(now["n"], moved), "cases": [{"peakAt": [0, 0, 0]}] * now["n"]}
    for name, put in {"baseline": baseline, "_confirm": confirm, "hanging": lambda *a: [], "thinner": lambda *a, **k: None,
                      "thinner_said": lambda *a: None, "reasons": lambda *a: {},
                      "solid": lambda *a, **k: (trimesh.creation.box([40.0, 40.0, 1.2]), 0.0)}.items():
        monkeypatch.setattr(skinribs, name, put)
    monkeypatch.setattr(skinribs.Interior, "landed", lambda self, floor: self.study)
    r = skinribs.structure(study_from_dict(_tray()), "baseline")
    assert solved == [8.0, 12.0] and r["ok"] and r["moved"] == 0.4 and [q["moved"] for q in r["rounds"]] == [1.3, 0.4, 1.3, 0.4, 1.3]


def test_a_solid_too_big_for_the_machine_is_said_so_before_it_is_sized(monkeypatch):
    """A 105 g speaker's check was stopped for memory after 25 minutes of sizing, with nothing delivered, and coarser elements
    read it wrongly (#291). Whether its tetrahedra fit is asked first, of what is drawn, and again of each solid."""
    import trimesh

    from loadpath import crosscheck, skinribs
    monkeypatch.setattr(crosscheck, "crosscheck", lambda study, mesh, size: {"cases": [{"name": "push", "safetyFactor": 2.0}], "elements": size})
    plate, study = trimesh.creation.box((40.0, 40.0, 1.2)), study_from_dict(_tray())
    monkeypatch.setenv("LOADPATH_TET_MEMORY", "0.5")
    assert skinribs._confirm(study, plate, 0.9)["elements"] == 0.9
    monkeypatch.setenv("LOADPATH_TET_MEMORY", "0.2")                 # 1,920 mm3 on 0.9 mm: 37,000 elements, 0.37 GB
    with pytest.raises(skinribs.TooBig, match="memory|room"):
        skinribs._confirm(study, plate, 0.9)
    monkeypatch.setattr(skinribs, "Interior", lambda *a, **k: pytest.fail("sized before it was asked"))
    with pytest.raises(skinribs.TooBig):
        skinribs.structure(study)


def test_the_lighter_that_holds_is_delivered_and_neither_is_said(tmp_path, monkeypatch):
    out, made, high = {}, [], 3.0

    def write(study, folder, kind, **_):
        ok, mass = out[kind]
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "x.stl"), "w") as fh:
            fh.write(kind)
        made.append(kind)
        return {"ok": ok, "mass": mass, "ribHeight": high, "atLeastWall": True, "stl": "x.stl", "study": "tray", "wall": 1.2, "ribWidth": 1.2,
                "safetyFactor": 1.6 if ok else 1.2, "goal": 1.5, "cases": [{"name": "rest", "safetyFactor": 9.0, "peakAt": [0, 0, 0]},
                                                                           {"name": "pull", "safetyFactor": 1.2, "peakAt": [1, 2, 3]}]}
    monkeypatch.setattr(skinribs, "write", write)
    for sized, kind in ((9.0, "sized"), (11.0, "baseline")):
        out.update(baseline=(True, 10.0), sized=(True, sized))
        assert design("s.json", str(tmp_path / "design"), str(tmp_path / "conventional"))["design"] == kind
        assert (tmp_path / "design" / "tray.stl").read_text() == kind
    out.update(baseline=(False, 10.0), sized=(False, 9.0))
    with pytest.raises(ValueError, match=r"baseline: safety factor 1.20 of 1.5 .*pull, at \[1.0, 2.0, 3.0\]"):
        design("s.json", str(tmp_path / "none"), str(tmp_path / "conventional"))
    assert not (tmp_path / "none" / "tray.stl").exists()
    # a wall at the process's least that holds with no rib leaves nothing to size
    out.update(baseline=(True, 10.0))
    made.clear()
    high = 0.0
    assert design("s.json", str(tmp_path / "design"), str(tmp_path / "conventional"))["mass"] == 10.0
    assert made == ["baseline"]


def test_a_quick_look_goes_on_while_nothing_holds_yet(monkeypatch):
    """A room sensor's cover was given up at 1.49 of 1.5 after a quick run's two rounds; what stops getting stronger is not gone on with."""
    sized, once = skinribs.size, []
    monkeypatch.setattr(skinribs, "size", lambda *a, **k: once[0] if once else once.append(sized(*a, **k)) or once[0])
    monkeypatch.setattr(skinribs, "solid", lambda *_a, **_k: (trimesh.creation.box((60, 36, 2)), 0.0))
    monkeypatch.setattr(skinribs, "hanging", lambda *_: [])
    monkeypatch.setattr(skinribs.Interior, "landed", lambda self, _: None)
    monkeypatch.setattr(skinribs, "reasons", lambda *_: [])

    def go(reads):
        left = iter(reads)

        def confirm(study, mesh, size=None):
            sf = next(left)
            return {"safetyFactor": sf, "use": np.array([1.5 / sf]), "travel": np.array([0.1]), "moved": 0.1, "cases": [{"name": "push", "safetyFactor": sf, "peakAt": [0, 0, 0]}]}
        monkeypatch.setattr(skinribs, "_confirm", confirm)
        r = skinribs.structure(study_from_dict(_tray(150.0)), "sized", rounds=2, cell=4.8, iterations=1)
        return r["ok"], len(r["rounds"])

    assert go([1.2, 1.45, 1.49, 1.6]) == (True, 4)
    assert go([1.2, 1.45, 1.44]) == (False, 3)


def test_the_strongest_that_does_not_hold_is_there_to_look_at(tmp_path):
    for folder, stem, sf in (("design", "structure", 0.85), ("plain", "conventional", 1.09)):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / f"{stem}.stl").write_text(stem)
        (tmp_path / folder / f"{stem}.json").write_text(json.dumps({"study": "s", "safetyFactor": sf, "goal": 1.5, "mass": 9.0, "ok": False}))
    part = skinribs.strongest(str(tmp_path / "design"), str(tmp_path / "plain"))
    with open(part) as fh, open(tmp_path / "design" / "report.json") as rep:
        assert fh.read() == "conventional" and json.load(rep)["passes"] is False
    assert skinribs.strongest(str(tmp_path / "none"), str(tmp_path / "none")) is None


def test_a_half_is_open_at_the_parting_face_and_keeps_its_lip():
    # the lower half of a closed box: its wall follows the whole box, and the lip stands past the cut
    whole = {"type": "box", "min": [-20, -15, 0], "max": [20, 15, 20]}
    ring = {"type": "subtract", "shapes": [{"type": "box", "min": [-18.8, -13.8, 7], "max": [18.8, 13.8, 12]},
                                             {"type": "box", "min": [-17.6, -12.6, 6], "max": [17.6, 12.6, 13]}]}
    d = {"name": "half", "material": "pa12", "process": "sls", "minMember": 1.2, "goal": {"safetyFactor": 1.5},
         "designSpace": {"type": "intersect", "shapes": [whole, {"type": "box", "min": [-25, -20, -5], "max": [25, 20, 10]}]},
         "skin": {"thickness": 1.2, "of": whole}, "preserve": [{"id": "lip", "shape": ring}],
         "keepOut": [{"id": "part", "body": True, "bore": False, "insertFrom": "+z",
                      "shape": {"type": "box", "min": [-8, -8, 1.2], "max": [8, 8, 5]}}],
         "supports": [{"shape": {"type": "box", "min": [-20, -15, -1], "max": [20, 15, 0.3]}}],
         "loadCases": [{"name": "press", "loads": [{"region": "lip", "force": [0, 0, -20]}]}], "resolution": {"pitch": 0.6}}
    it = Interior(study_from_dict(d), 1.2, 1.2, cell=2.4)
    it.prepare([])
    phi = it.fill(1.2, [], it.bases)[0]
    mesh, _ = solid(it, Ribs(1.2, 1.2, [], []), pitch=0.36)
    assert mesh.is_watertight and mesh.bounds[1][2] == pytest.approx(12.0, abs=1e-6)
    assert mesh.contains([[0, 14.4, 5], [18.2, 0, 11], [0, 0, 0.6]]).all()          # wall, lip, floor
    assert not mesh.contains([[0, 0, 9.5], [12, 0, 9.5], [0, 14.4, 10.5]]).any()       # open, and no wall past the cut
    walls = 40 * 30 * 1.2 + 2 * (40 + 27.6) * 8.8 * 1.2
    lip = 2 * (37.6 + 25.2) * 1.2 * 5
    assert mesh.volume == pytest.approx(walls + lip, rel=0.02)                     # plus the fillets
    assert phi.sum() * it.model.dv == pytest.approx(mesh.volume, rel=0.05)


def test_a_pocket_in_a_thickened_wall_is_cut_as_drawn():
    # behind the study's 1.2 mm skin, in a wall sized to 2.4: read off the cells, a puck's six snap pockets came out torn
    raw = _tray()
    lo, hi = np.array([-28.77, -5.0, 4.0]), np.array([-20.0, 5.0, 9.0])
    raw["keepOut"].append({"id": "snap-room", "bore": False, "shape": {"type": "box", "min": lo.tolist(), "max": hi.tolist()}})
    it = Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4)
    # a rib that the pocket would take 0.9 mm of the width of leaves no fin beside it
    plane = (1, 5.3)
    it.prepare([plane])
    mesh, _ = solid(it, Ribs(2.4, 1.2, [plane], [6.0]), pitch=0.36)
    assert mesh.is_watertight
    y, z = (q.ravel() for q in np.meshgrid([lo[1], hi[1]], [4.5, 6.5, 8.5]))
    wall = np.full(len(y), -28.0)
    off = 0.05 * np.sign(y)
    assert mesh.contains(np.c_[wall, y + off, z]).all() and not mesh.contains(np.c_[wall, y - off, z]).any()
    y = np.linspace(-4.5, 4.5, 7)
    for edge, side in ((lo[2], -1), (hi[2], 1)):
        assert mesh.contains(np.c_[np.full(7, -28.0), y, np.full(7, edge + 0.05 * side)]).all()
        assert not mesh.contains(np.c_[np.full(7, -28.0), y, np.full(7, edge - 0.05 * side)]).any()
    assert not mesh.contains([[-24.0, 5.6, 6.5], [-24.0, 5.3, 6.5]]).any()


def test_the_wall_is_level_right_up_to_an_opening():
    # traced on the grid, the wall drooped over its last cell before a pendant's round opening, more here and less there
    raw = _tray()
    raw["skin"]["openings"].append({"shape": {"type": "cylinder", "p0": [18, 0, -1], "p1": [18, 0, 4], "r": 5.0},
                                    "inward": "+z", "depth": 1.2})
    it = Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4)
    it.prepare([])
    for wall in (1.2, 2.0):                              # as drawn, and thicker than the opening is deep
        mesh, _ = solid(it, Ribs(wall, 1.2, [], []), pitch=0.36)
        a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        near, gone = (np.c_[18 + r * np.cos(a), r * np.sin(a), np.full(40, wall - 0.04)] for r in (5.05, 4.95))
        assert mesh.is_watertight and mesh.contains(near).all() and not mesh.contains(gone).any()


def test_an_opening_that_runs_on_leaves_the_skin_it_does_not_name():
    # a socket's notch through the end wall and the floor behind it: past its drawn depth it goes through a thicker
    # wall, and the floor further in stays whole
    raw = _tray()
    raw["skin"]["openings"].append({"shape": {"type": "box", "min": [24, -5, -1], "max": [31, 5, 8]}, "inward": "-x", "depth": 1.4})
    it = Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4)
    it.prepare([])
    mesh, _ = solid(it, Ribs(1.2, 1.2, [], []), pitch=0.36)
    assert mesh.is_watertight
    assert mesh.contains([[22.4, 0.0, z] for z in (0.1, 0.6, 1.1)]).all()
    assert not mesh.contains([[22.8, 0.0, 0.6], [26.0, 0.0, 0.6], [29.5, 0.0, 4.0]]).any()


def test_a_floor_with_no_rib_on_it_is_one_plane():
    # ribs of no height still pulled the wall up by 0.03 mm under them, in stripes across a Raspberry Pi case's floor
    it = Interior(study_from_dict(_tray()), 1.5, 1.2, cell=2.4)
    it.prepare(it.layout(pitch=18.0))
    mesh, _ = solid(it, Ribs(1.5, 1.2, it.planes, [0.0] * len(it.planes)), pitch=0.36)
    c, n = mesh.triangles_center, mesh.face_normals
    floor = (n[:, 2] > 0.99) & (np.abs(c[:, 2] - 1.5) < 0.2) & (np.abs(c[:, 0]) < 25) & (np.abs(c[:, 1]) < 13)
    near = floor & (np.hypot(c[:, 0], c[:, 1]) > 10)             # clear of the mount's fillet
    assert near.any() and np.ptp(c[near][:, 2]) < 0.01


def test_a_wall_under_ribs_of_no_height_is_one_plane_to_the_finger():
    """Held off by the fillet's reach and no more, they bent the field at the wall's own face, and a desk hub's four walls came
    out in stripes 0.015 mm apart (#221)."""
    from loadpath.flatfaces import flat_faces
    it = Interior(study_from_dict(_tray(preserve=[], keepOut=[], loadCases=[{"name": "push", "loads": [
        {"shape": {"type": "box", "min": [-6, -6, 0], "max": [6, 6, 1.2]}, "force": [0, 0, -20]}]}])), 1.2, 1.2, cell=2.4)
    it.prepare(it.crossed(it.layout(pitch=18.0)))
    mesh, _ = solid(it, Ribs(1.2, 1.2, it.planes, [0.0] * len(it.planes)), pitch=0.36)
    floor = [f for f in flat_faces(mesh)["flats"] if f["normal"][2] > 0.99 and abs(f["at"][2] - 1.2) < 0.1]
    assert len(floor) == 1 and floor[0]["pieces"] == 1 and floor[0]["step"] < 0.002


def test_where_no_plain_shell_holds_the_strongest_is_read_in_the_solid():
    it = Interior(study_from_dict(_tray(1e4)), 1.2, 1.2, cell=2.4)
    r = baseline(it, pitches=(18.0,), walls=(1.0, 2.0), steps=1)
    assert r["short"] > 1 and r["short"] == min(t["worst"] for t in r["tried"])
    assert r["ribs"].wall == 2.4


def test_what_comes_off_the_skin_leaves_a_drawn_rib_whole():
    """An opening with no depth takes the bead off the skin, not a slice out of the mount that stands through it."""
    raw = _tray()
    raw["preserve"].append({"id": "mount-rib", "shape": {"type": "box", "min": [-12, 12, 1.0], "max": [-9, 17.5, 10]}})
    raw["skin"]["openings"].append({"shape": {"type": "box", "min": [-16, 11, 3.0], "max": [-4, 18.5, 8.0]}})
    it = Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4)
    it.prepare(it.crossed(it.layout(pitch=9.0)))
    phi = it.fill(1.2, [0.0] * len(it.bases), it.bases)[0]
    P = it.model.points()
    slab = (P[..., 0] > -12) & (P[..., 0] < -9) & (P[..., 1] > 12) & (P[..., 1] < 16) & (P[..., 2] > 3) & (P[..., 2] < 8)
    assert (phi * slab).sum() * it.model.dv == pytest.approx(3 * 4 * 5, rel=0.15)
    mesh, _ = solid(it, Ribs(1.2, 1.2, [], []), pitch=0.36)
    assert mesh.contains([[-10.5, 14.5, 5.5]])[0] and not mesh.contains([[-6.0, 17.5, 5.5]])[0]


def test_no_fin_is_left_between_what_is_drawn_and_a_pocket_beside_it():
    """A lip ended 0.3 mm short of a snap's pocket; the pocket cut through the fillet at its end and left a torn fin there."""
    raw = _tray()
    raw["preserve"].append({"id": "lip", "shape": {"type": "box", "min": [-20, 16.0, 6.0], "max": [0, 17.5, 13.0]}})
    raw["keepOut"].append({"id": "snap-1-room", "bore": False, "shape": {"type": "box", "min": [0.3, 12.0, 4.0], "max": [8, 16.77, 15.0]}})
    it = Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4)
    it.prepare([])
    mesh, _ = solid(it, Ribs(1.2, 1.2, [], []), pitch=0.3)
    P = np.array(np.meshgrid([0.08, 0.15, 0.22], [16.55, 16.65, 16.72], np.arange(7.0, 11.5, 0.25))).reshape(3, -1).T
    assert mesh.contains([[-5.0, 16.4, 9.0]])[0] and not mesh.contains(P).any()


@pytest.mark.parametrize("x", [-5.0, -4.93, -4.86, -4.79])
def test_what_is_drawn_in_a_room_meets_the_wall_in_a_clean_corner(tmp_path, x):
    """A snap's ledge, with the hook's room all round it, takes no fillet. Read off the grid, the sharp corner came out as torn
    facets down its sides, a different strip for each place the grid fell (a desk hub's cover, #223)."""
    import manifold3d as m3d

    from loadpath.shapes import trimesh_from_manifold
    lo, hi = np.array([x, 15.5, 5.0]), np.array([x + 2.4, 17.1, 7.0])
    ledge = m3d.Manifold.cube((hi - lo).tolist()).translate(lo.tolist())
    trimesh_from_manifold(ledge).export(tmp_path / "ledge.stl")
    trimesh_from_manifold(m3d.Manifold.cube((20, 4, 6)).translate((x - 9, 12.78, 3)) - ledge).export(tmp_path / "room.stl")
    raw = _tray()
    raw["preserve"].append({"id": "ledge", "shape": {"type": "mesh", "path": "ledge.stl"}})
    raw["keepOut"].append({"id": "snap-room", "bore": False, "shape": {"type": "mesh", "path": "room.stl"}})
    it = Interior(study_from_dict(raw, base_dir=str(tmp_path)), 1.2, 1.2, cell=2.4)
    it.prepare([])
    mesh, _ = solid(it, Ribs(1.2, 1.2, [], []), pitch=0.36)
    c, n = mesh.triangles_center, np.abs(mesh.face_normals)
    near = (c > lo - 1).all(1) & (c < hi + [1, -0.32, 1]).all(1) & (mesh.area_faces > 1e-3)
    assert near.any() and n[near].max(1).min() > 0.999                        # the ledge's faces and the wall's, and none across their corner
    assert mesh.is_watertight and mesh.contains([(lo + hi) / 2, [x + 1.2, 16.9, 6]]).all()


def test_the_bead_round_an_opening_comes_off_flat(tmp_path):
    """The skin follows an opening's own walls too; where a part needs that room it is taken off. A ridge 0.2 mm high
    stood along its foot inside a pendant's cover: the grid the room was traced on stopped at the skin, short of the cut."""
    import trimesh
    body = trimesh.creation.box(bounds=[[-30, -18, 0], [30, 18, 14]])
    hole = trimesh.creation.cylinder(radius=5.0, segment=[[18, 0, -1], [18, 0, 1.2]], sections=128)
    inner = trimesh.creation.cylinder(radius=5.0, segment=[[18, 0, 1.19], [18, 0, 15]], sections=128)
    bead = trimesh.creation.annulus(r_min=4.5, r_max=7.0, height=1.8, sections=128)
    bead.apply_translation([18, 0, 1.2 + 0.9])
    trimesh.boolean.difference([body, hole, inner], engine="manifold").export(tmp_path / "ext.stl")
    bead.export(tmp_path / "bead.stl")
    raw = _tray()
    raw["designSpace"] = {"type": "mesh", "path": str(tmp_path / "ext.stl")}
    raw["skin"]["openings"].append({"shape": {"type": "mesh", "path": str(tmp_path / "bead.stl")}})
    it = Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4)
    it.prepare([])
    mesh, _ = solid(it, Ribs(1.2, 1.2, [], []), pitch=0.36)
    a, r = (q.ravel() for q in np.meshgrid(np.linspace(0, 2 * np.pi, 60), np.arange(5.1, 6.9, 0.1)))
    P = np.c_[18 + r * np.cos(a), r * np.sin(a), np.full(len(a), 2.8)]
    z = mesh.ray.intersects_location(P, np.tile([0, 0, -1.0], (len(P), 1)), multiple_hits=False)[0][:, 2]
    assert len(z) == len(P) and np.abs(z - 1.2).max() < 0.04


def test_a_web_reaches_the_wall_behind_slots():
    """The webs that tie a room sensor's hood to its slotted wall: what comes off the skin there (an opening with no
    depth) was cut 5 mm into the room behind it and took them, and one stood half behind a slot."""
    raw = _tray()
    raw["skin"]["openings"] += [{"shape": {"type": "box", "min": [-9, -9, 1.2], "max": [9, 9, 4.6]}},
                                {"shape": {"type": "box", "min": [-5.2, -5, -1], "max": [-3.4, 5, 1]}, "inward": "+z", "depth": 1.4}]
    it = Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4)
    webs = [c for a, c in it.crossed(it.layout(pitch=9.0), None) if (a, round(c, 3)) in it.holding and a == 0]
    assert min(webs) - 0.6 > -3.7, webs                               # beside the slot, not across it
    part, _ = solid(it, Ribs(1.2, 1.2, [(0, c) for c in webs], [0.0] * len(webs)), pitch=0.4)
    assert part.contains([[c, 0.0, z] for c in webs for z in (2.0, 3.0, 4.0)]).all()


def test_a_slat_between_drawn_slots_is_as_deep_as_the_wall():
    """Slots the exterior is already drawn with are no outside: 0.6 mm from one at every depth, a slat came out two
    walls thick."""
    raw = _tray()
    slots = [{"type": "box", "min": [c - 0.9, -5, -1], "max": [c + 0.9, 5, 1.3]} for c in (-3.0, 0.0, 3.0)]
    raw["designSpace"] = {"type": "subtract", "shapes": [raw["designSpace"], *slots]}
    raw["skin"]["openings"] += [{"shape": {"type": "union", "shapes": slots}, "inward": "+z", "depth": 1.4}]
    it = Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4)
    z = np.array([0.3, 0.9, 1.5, 2.5])
    assert np.allclose(it.under(np.c_[np.full(4, 1.5), np.zeros(4), z]), z, atol=0.03)
    part, _ = solid(it, Ribs(1.2, 1.2, [], []), pitch=0.4)
    assert part.contains([[1.5, 3.0, 1.0], [1.5, 3.0, 1.5]]).tolist() == [True, False]


def test_a_pocket_a_part_stands_in_keeps_its_side_walls():
    """A watch's display fills the recess the exterior is drawn with: its sides are outside too. (Deeper than the skin and half a
    millimetre they are so with nothing in it, below.)"""
    raw = _tray()
    pocket = {"type": "box", "min": [-9, -8, -1], "max": [9, 8, 1.6]}
    raw["designSpace"] = {"type": "subtract", "shapes": [raw["designSpace"], pocket]}
    raw["skin"]["openings"] += [{"shape": pocket, "inward": "+z", "depth": 1.4}]
    at = [[9.6, 0.0, 1.5]]
    assert Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4).under(np.array(at))[0] == pytest.approx(1.5, abs=0.03)
    # a board behind it, in the room, does not stand in it: a dev board's port got a wall of its own 0.65 mm into the board. Nor
    # does a socket that only passes it on its way in
    nose = {"id": "nose", "bore": False, "body": True, "insertFrom": "-x", "shape": {"type": "box", "min": [-8, -2, 0.5], "max": [-2, 2, 3]}}
    behind = {"id": "board", "bore": False, "body": True, "insertFrom": "+z", "shape": {"type": "box", "min": [-12, -9, 1.8], "max": [12, 9, 3.4]}}
    it = Interior(study_from_dict(dict(raw, keepOut=[nose, behind])), 1.2, 1.2, cell=2.4)
    assert it.under(np.array(at))[0] == pytest.approx(1.5, abs=0.03)
    raw["keepOut"] = (raw.get("keepOut") or []) + [{"id": "display", "bore": False, "shape": {"type": "box", "min": [-8.8, -7.8, 0], "max": [8.8, 7.8, 1.8]}}]
    it = Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4)
    assert it.under(np.array(at))[0] == pytest.approx(0.6, abs=0.03)
    assert solid(it, Ribs(1.2, 1.2, [], []), pitch=0.4)[0].contains(at)[0]


def test_a_wall_a_load_makes_thicker_is_thick_round_a_hole_too():
    """What lines a hole's sides is taken off a split's halves (placement._Rim), and was cut at the thickness the plan started from: a
    media player's lid, its wall taken from 1.0 mm to 1.2, stayed 1.0 within 2 mm of its eight holes, and read 0.99 of 1.5 there."""
    from loadpath.placement import _Rim
    from loadpath.shapes import MeshShape, shape_from_spec, trimesh_from_manifold
    raw = _tray(preserve=[], keepOut=[{"id": "display", "bore": False, "shape": {"type": "box", "min": [-8.8, -7.8, 0], "max": [8.8, 7.8, 1.2]}}])
    hole = {"type": "box", "min": [-9, -8, -1], "max": [9, 8, 1.6]}
    raw["designSpace"] = {"type": "subtract", "shapes": [raw["designSpace"], hole]}
    whole = MeshShape(trimesh_from_manifold(shape_from_spec(raw["designSpace"]).to_manifold()))
    sh = shape_from_spec(hole)
    bead, = _Rim(whole, 1.2, {"hole": {"shape": sh, "region": sh}}).bead(whole)
    lo, hi = bead.bounds
    raw["skin"]["openings"] += [{"shape": hole, "inward": "+z", "depth": 1.4},
                                {"shape": {"type": "box", "min": lo.tolist(), "max": hi.tolist()}, "rim": "wall"}]
    assert lo[0] < -10 and hi[0] > 10 and lo[2] > 1.0
    raw["loadCases"] = [{"name": "push", "loads": [{"shape": {"type": "box", "min": [14, -6, 0], "max": [20, 6, 1.2]}, "force": [0, 0, -20]}]}]
    beside = [[9.4, 0.0, 1.6], [10.5, 0.0, 1.6], [0.0, 9.4, 1.6], [14.0, 0.0, 1.6]]
    it = Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4)
    it.prepare([])
    thick = solid(it, Ribs(1.7, 1.2, [], []), pitch=0.4)[0]
    assert thick.contains(beside).all() and not thick.contains([[9.4, 0.0, 1.8], [0.0, 0.0, 1.6]]).any()
    bare = solid(it, Ribs(1.2, 1.2, [], []), pitch=0.4)[0]
    assert not bare.contains(np.array(beside) - [0, 0, 0.3]).any()          # at the skin's own thickness it is off as before
    assert bare.contains(np.array(beside) - [0, 0, 0.5]).all()


def test_a_port_drawn_deeper_than_the_wall_keeps_its_lining(tmp_path):
    """A desk hub's exterior is drawn with its port 2 mm deep in a 1.2 mm wall. Filled like an air slot, the port lost the last
    0.8 mm of its sides all the way round: every millimetre of its rim read as not drawn (#221)."""
    from loadpath.shapes import shape_from_spec, trimesh_from_manifold
    raw = _tray(preserve=[], keepOut=[])
    port = {"type": "box", "min": [-4, -3, -1], "max": [4, 3, 2.0]}
    ext = trimesh_from_manifold(shape_from_spec(raw["designSpace"]).to_manifold() - shape_from_spec(port).to_manifold())
    ext.export(tmp_path / "ext.stl")
    raw["designSpace"] = {"type": "mesh", "path": "ext.stl"}
    raw["skin"]["openings"] += [{"shape": port, "inward": "+z", "depth": 1.4}]
    raw["loadCases"] = [{"name": "push", "loads": [{"shape": {"type": "box", "min": [8, -6, 0], "max": [16, 6, 1.2]}, "force": [0, 0, -20]}]}]
    it = Interior(study_from_dict(raw, base_dir=str(tmp_path)), 1.2, 1.2, cell=2.4)
    it.prepare([])
    part, _ = solid(it, Ribs(1.2, 1.2, [], []), pitch=0.36)
    assert part.contains([[4.6, 0.0, 1.9], [-4.6, 0.0, 1.9], [0.0, 3.6, 1.9]]).all() and not part.contains([[0.0, 0.0, 1.5]]).any()
    # and it ends there, flat, as the wall it stands on: it ran on by a wall's thickness with a rolled edge
    rim = part.vertices[np.all((np.abs(part.vertices[:, :2]) < [6.5, 5.5]) & (np.abs(part.vertices[:, :2]) > [0, 0]), 1)]
    assert rim[:, 2].max() == pytest.approx(2.0, abs=0.01)
    assert not part.contains([[4.6, 0.0, 2.1], [0.0, 3.6, 2.1], [4.6, 3.6, 2.1]]).any()
    assert it.under(np.array([[0.0, 9.0, 1.9]]))[0] == pytest.approx(1.9, abs=0.03)
    with_part = dict(raw, keepOut=[{"id": "socket", "bore": False, "shape": {"type": "box", "min": [-3.6, -2.6, 0.5], "max": [3.6, 2.6, 8]}}])
    assert Interior(study_from_dict(with_part, base_dir=str(tmp_path)), 1.2, 1.2, cell=2.4).lined       # a socket in its mouth is no reason


def test_a_port_drawn_just_through_the_wall_gets_no_collar(tmp_path):
    """Drawn as deep as the wall, with its plug's socket in its mouth, a desk hub's port was taken for a pocket that needs a wall of its own:
    a collar 1.2 mm high stood round it on the inside, and took the foot of the post beside it."""
    from loadpath.shapes import shape_from_spec, trimesh_from_manifold
    raw = _tray(preserve=[], keepOut=[])
    port = {"type": "box", "min": [-4, -3, -1], "max": [4, 3, 1.2]}
    ext = trimesh_from_manifold(shape_from_spec(raw["designSpace"]).to_manifold() - shape_from_spec(port).to_manifold())
    ext.export(tmp_path / "ext.stl")
    raw["designSpace"] = {"type": "mesh", "path": "ext.stl"}
    raw["skin"]["openings"] += [{"shape": port, "inward": "+z", "depth": 1.4}]
    raw["keepOut"] = [{"id": "socket", "bore": False, "shape": {"type": "box", "min": [-3.8, -2.8, 0.1], "max": [3.8, 2.8, 8]}}]
    raw["loadCases"] = [{"name": "push", "loads": [{"shape": {"type": "box", "min": [8, -6, 0], "max": [16, 6, 1.2]}, "force": [0, 0, -20]}]}]
    it = Interior(study_from_dict(raw, base_dir=str(tmp_path)), 1.2, 1.2, cell=2.4)
    it.prepare([])
    part, _ = solid(it, Ribs(1.2, 1.2, [], []), pitch=0.36)
    assert part.contains([[4.6, 0.0, 1.0], [0.0, 3.6, 1.0]]).all()
    assert not part.contains([[4.6, 0.0, 1.5], [-4.6, 0.0, 1.5], [0.0, 3.6, 1.5], [0.0, 0.0, 1.0]]).any()


def test_a_port_that_ends_a_hair_short_of_a_pocket_leaves_no_film():
    """A watch's port reaches below the floor of its display's window, and stopped 0.02 mm from the window's side."""
    raw = _tray()
    pocket = {"type": "box", "min": [-29.0, -8, 4], "max": [29.0, 8, 15]}
    raw["designSpace"] = {"type": "subtract", "shapes": [raw["designSpace"], dict(pocket, min=[-28.6, -8, 4], max=[28.6, 8, 15])]}
    raw["skin"]["openings"] = [{"shape": dict(pocket, min=[-28.6, -8, 4], max=[28.6, 8, 15]), "inward": "-z", "depth": 1.4},
                               {"shape": {"type": "box", "min": [30.02, -3, 0.5], "max": [32, 3, 6]}, "inward": "-x", "depth": 1.4}]
    it = Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4)
    at, port = np.array([[28.61, 0.37, 3.5], [28.61, 0.37, 5.0], [29.5, 0.0, 9.0], [27.0, 0.0, 2.0]]), it.openings[1]
    film = it._films(port, [], raw["skin"]["openings"][1], 1.2)
    assert [any(f.mesh.contains(at[k:k + 1])[0] for f in film) for k in range(4)] == [True, True, False, False]


def test_a_hard_floor_pushes_where_the_shell_is_stiff():
    raw = _tray()
    raw["loadCases"][0]["loads"].append({"shape": {"type": "box", "min": [-31, -19, -0.5], "max": [31, 19, 1.0]},
                                         "force": [0, 0, 60.0]})
    even = Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4)
    raw["loadCases"][0]["loads"][1]["distribution"] = "flat"
    flat = Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4)
    z = None
    for it in (even, flat):
        it.prepare(it.crossed(it.layout(pitch=9.0)))
        z = [np.full(b["n"], 0.4) for b in it.bases]
    a, b = even.read(1.2, z, even.bases, grads=False), flat.read(1.2, z, flat.bases)
    assert b["stress"][0] < a["stress"][0]
    f, p, u = flat.flats[0][0], b["floor"][0][0], b["u"][:, 0]
    assert p.min() >= 0 and np.allclose(f["fit"] @ p, f["sum"]) and p.sum() == pytest.approx(60.0)
    # the face lies on one plane where it is pushed, and is off the floor elsewhere
    w = f["unit"].T @ u
    on = p > 0
    mu = np.linalg.lstsq(f["fit"][:, on].T, w[on], rcond=None)[0]
    off = w - f["fit"].T @ mu
    span = np.ptp(w)
    assert np.abs(off[on]).max() < 1e-6 * span and off.min() > -1e-6 * span
    # the push follows the design, and the slopes know it
    k = int(np.argmax(np.abs(b["jac"][0, 1:])))
    vals = []
    for s in (1e-3, -1e-3):
        x = np.concatenate(z)
        x[k] += s
        r = flat.read(1.2, np.split(x, np.cumsum([q["n"] for q in flat.bases])[:-1]), flat.bases)
        vals.append(r["pnorm"][0][0])
    slope = b["jac"][0, 1 + k] / b["pnorm"][0][1]
    assert (vals[0] - vals[1]) / 2e-3 == pytest.approx(slope, rel=0.03)


def test_a_push_on_a_slice_thinner_than_the_grid_is_not_lost():
    raw = _tray()
    raw["loadCases"][0]["loads"].append({"region": "skin", "force": [3.0, 0, 20.0],
                                         "shape": {"type": "box", "min": [-31, -19, 9.01], "max": [31, 19, 9.02]}})
    it = Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4)
    it.prepare(it.crossed(it.layout(pitch=18.0)))
    assert np.allclose(it.F[:, 0].reshape(-1, 3).sum(0), [3.0, 0, 20.0 - 60.0])


def test_a_moulded_wall_beside_the_pull_lets_go_of_the_core():
    d = _tray(material="abs", casting={"draw": "+z", "sides": 1, "draft": 1.0})
    d.pop("process")
    st = study_from_dict(d)
    m = making(st)
    it = Interior(st, m["wall"], m["width"], cell=2 * m["wall"], pull=m["pull"], side=m["side"], draft=m["draft"])
    it.prepare(it.crossed(it.layout(pitch=9.0)))
    mesh = solid(it, Ribs(m["wall"], m["width"], it.planes, [0.6] * len(it.planes)), fillet=m["fillet"], pitch=0.25)[0]
    c, n, area = mesh.triangles_center, mesh.face_normals, mesh.area_faces
    beside = (c[:, 2] > 3) & (c[:, 2] < 12) & (np.abs(n[:, 2]) < 0.3) & (np.abs(c[:, 0]) < 29.9) & (np.abs(c[:, 1]) < 17.9)
    lean = np.degrees(np.arcsin(n[beside, 2]))
    assert np.average(lean, weights=area[beside]) > 0.9
    assert area[beside][lean < 0.5].sum() < 0.1 * area[beside].sum()


def test_a_milled_tray_leaves_nothing_the_cutter_cannot_reach():
    """Nothing overhangs, under the pad or along the open top, and no corner is tighter than the cutter."""
    import manifold3d as mf
    from shapely.geometry import Polygon, box
    d = _tray(150.0, material="6061-t6", milling={"directions": ["+z"], "toolDiameter": 3.0})
    d.pop("process")
    st = study_from_dict(d)
    m = making(st)
    it = Interior(st, m["wall"], m["width"], cell=2 * m["wall"], pull=m["pull"], side=m["side"], apart=m["apart"],
                  cutter=m["cutter"])
    it.prepare(it.crossed(it.layout(pitch=8 * m["width"])))
    mesh = solid(it, Ribs(m["wall"], m["width"], it.planes, [0.7 * it.most] * len(it.planes)), fillet=m["fillet"], pitch=0.36)[0]
    c, n, area = mesh.triangles_center, mesh.face_normals, mesh.area_faces
    inside = (np.abs(c[:, 0]) < 29.9) & (np.abs(c[:, 1]) < 17.9) & (c[:, 2] > 0.1)
    assert area[inside & (n[:, 2] < -0.02)].sum() < 1e-3 * area[inside].sum()
    body = mf.Manifold(mf.Mesh(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.uint32)))
    for z in (4.5, 8.5):
        room = box(-30, -18, 30, 18)
        for loop in sorted((Polygon(q).buffer(0) for q in body.slice(z).to_polygons()), key=lambda q: -q.area):
            room = room.symmetric_difference(loop)
        left = room.difference(room.buffer(-1.45).buffer(1.45))
        assert left.area < 0.005 * room.area


def test_each_zone_says_what_sets_its_thickness(tray):
    """The least wall with a light push is the process's doing; a thicker one is the case's that needs it."""
    from loadpath.skinribs import reasons

    m = making(tray.study)
    for wall, by in ((1.2, m["wallFrom"]), (1.8, "push")):
        r = tray.read(wall, [np.full(b["n"], 0.3) for b in tray.bases], tray.bases, grads=False)
        rows = reasons(tray, m, r | {"ribs": Ribs(wall, 1.2, [], [])}, np.array(r["stress"]))
        walls = [q for q in rows if q["zone"].startswith("wall")]
        assert len(walls) >= 5 and any(q["setBy"] == by for q in walls) and all(by in q["setBy"] for q in walls)
        assert all(len(at) == 3 and room > 0 and g == pytest.approx(moves / room, abs=0.01)
                   for (at, moves, room), g in zip(r["gapAt"], r["gap"]))
        # the worst zone reads what the case reads
        assert max(q["used"] for q in rows) == pytest.approx(r["stress"][0], abs=2e-3)


def test_a_brief_s_wall_no_load_needs_is_weighed_at_the_least_the_process_makes():
    """The brief's 1.2 mm is built; that 0.8 would hold, and what it would weigh, is said, and only where it holds."""
    from loadpath.skinribs import thinner, thinner_said

    st = study_from_dict(_tray(8.0))
    m = making(st)
    assert (m["wall"], m["thin"], m["wallFrom"]) == (1.2, 0.8, "the brief's skin")
    it = Interior(st, 1.2, 1.2, cell=2.4, apart=m["apart"])
    one = np.ones(1)
    r = baseline(it, pitches=(8.0,), walls=(1.0,), apart=m["apart"] + m["width"])
    assert not r["height"] and r["stress"][0] < 1.0
    t = thinner(it, m, r, one)
    # what the box's five sides weigh less, and nothing of the pad and its feet
    sides = lambda w: (60 * 36 * 14 - (60 - 2 * w) * (36 - 2 * w) * (14 - w)) * st.material.density * 1e-3      # noqa: E731
    asked = solid(it, r["ribs"], fillet=m["fillet"], pitch=0.36)[0].volume * st.material.density * 1e-3
    assert asked - t["mass"] == pytest.approx(sides(1.2) - sides(0.8), rel=0.1)
    said = thinner_said(t, m, 6.0, r["stress"], r["stress"])
    assert said["mass"] == t["mass"] and "at 0.8 mm, the thinnest sls makes" in said["says"]
    assert said["used"] == pytest.approx(t["stress"][0])
    # the solid read much worse than the model: the thin one is no longer known to hold, and nothing is said
    assert thinner_said(t, m, 6.0, 1.1 * np.array(r["stress"]) / np.array(t["stress"]), r["stress"]) is None
    # nor where a socket already moved a third as far as it may: 1.2 mm bends 3.4 times less than 0.8
    assert thinner_said(t, m, 6.0, r["stress"], r["stress"], moved=0.29) and not thinner_said(t, m, 6.0, r["stress"], r["stress"], moved=0.3)
    # a wall at the process's least already, a wall with ribs, and one a load made thicker have nothing to say
    assert thinner(it, m | {"thin": 1.2}, r, one) is None
    assert thinner(it, m, r | {"height": 1.0}, one) is None
    assert thinner(it, m, r | {"ribs": Ribs(1.7, 1.2, [], [])}, one) is None


def test_no_rib_hangs_across_an_open_top(tray):
    """A rib stands off the skin that is there, not off the skin the opening took away."""
    mesh = solid(tray, Ribs(1.2, 1.2, tray.planes, [3.0] * len(tray.planes)), pitch=0.36)[0]
    P = mesh.triangles_center
    assert not ((np.abs(P[:, 0]) < 24) & (np.abs(P[:, 1]) > 7) & (np.abs(P[:, 1]) < 12) & (P[:, 2] > 8)).any()


def test_no_rib_runs_on_past_where_it_leaves_the_wall():
    """A room along the wall's upper half cuts the ribs' feet off there: they end a rib's height on, and no blade runs
    on beside the room to the rim, free of the wall."""
    raw = _tray()
    raw["keepOut"].append({"id": "slot", "bore": False, "shape": {"type": "box", "min": [-28.8, -16.8, 3.0], "max": [28.8, -15.0, 13.0]}})
    it = Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4)
    it.prepare(it.crossed([(0, -18.0), (0, 18.0)]))
    P = solid(it, Ribs(1.2, 1.2, it.planes, [4.0] * len(it.planes)), pitch=0.36)[0].triangles_center
    near = (np.abs(np.abs(P[:, 0]) - 18.0) < 1.0) & (P[:, 1] > -14.6) & (P[:, 1] < -12.0)
    assert (near & (P[:, 2] > 3) & (P[:, 2] < 5.4)).any()                    # the floor's own rib
    assert not (near & (P[:, 2] > 9.0) & (P[:, 2] < 12.0)).any()


def test_a_mount_on_a_thread_is_found_before_the_solve():
    """A block that hangs from its wall by half the thinnest wall is named; by a whole one it is not."""
    from types import SimpleNamespace

    import manifold3d as m3d

    from loadpath.shapes import shape_from_spec, trimesh_from_manifold
    block = {"type": "box", "min": [8, 0, 2], "max": [12, 4, 6]}
    study = SimpleNamespace(preserve=[SimpleNamespace(id="stop", shape=shape_from_spec(block, None))])
    wall = m3d.Manifold.cube((20, 20, 1)) + m3d.Manifold.cube((4, 4, 4)).translate((8, 0, 2))
    for neck, found in ((0.5, ["stop"]), (1.0, [])):
        part = wall + m3d.Manifold.cube((neck, 4, 1.2)).translate((10 - neck / 2, 0, 0.9))
        assert [q["id"] for q in skinribs.hanging(study, trimesh_from_manifold(part), 1.0)] == found, neck


def test_a_mount_that_hangs_gets_a_web_of_its_own():
    """Two stops of one mount beside two walls, each on a 0.6 mm thread: it touches the wall, so it is tried without webs;
    `hanging` finds both, and `tie` runs a web from each to the wall it stands by. Webs for the whole mount reach both too."""
    raw = _tray()
    raw["keepOut"] = []
    raw["preserve"] = [{"id": "mount-part", "shape": {"type": "union", "shapes": [
        {"type": "box", "min": [-25.8, -2, 7], "max": [-23.6, 2, 10]}, {"type": "box", "min": [-29, -0.3, 8], "max": [-25, 0.3, 9]},
        {"type": "box", "min": [8, 11.6, 7], "max": [12, 13.8, 10]}, {"type": "box", "min": [9.7, 13, 8], "max": [10.3, 17, 9]}]}}]
    study = study_from_dict(raw)
    it = Interior(study, 1.2, 1.2, cell=2.4)

    def left(every=None):
        it.prepare(it.crossed([], every))
        return skinribs.hanging(study, solid(it, Ribs(1.2, 1.2, it.planes, [0.0] * len(it.planes)), pitch=0.36)[0], 1.2)
    assert not left(every=False)
    loose = left()
    assert len(loose) == 2
    it.tie(loose)
    assert len(it.tied) == len(loose) and not left()


def test_a_half_has_no_wall_of_the_other_halfs_groove():
    """A groove in the lower half 0.4 mm under the joint: its wall reached 0.8 mm into the upper half and stood there
    as a wafer all along the joint. The upper half's own wall stays."""
    upper = {"type": "box", "min": [-21, -16, 8], "max": [21, 16, 21]}
    whole = {"type": "subtract", "shapes": [{"type": "box", "min": [-20, -15, 0], "max": [20, 15, 20]},
                                            {"type": "box", "min": [-21, -16, 4], "max": [-14, 16, 7.6]}]}
    raw = {"name": "top", "material": "pa12", "process": "sls", "minMember": 1.2, "goal": {"safetyFactor": 1.5},
           "designSpace": {"type": "intersect", "shapes": [whole, upper]}, "skin": {"thickness": 1.2, "of": whole},
           "supports": [{"shape": {"type": "box", "min": [15, -16, 7], "max": [21, 16, 9]}}],
           "loadCases": [{"name": "push", "loads": [{"shape": {"type": "box", "min": [-3, -3, 19], "max": [3, 3, 21]}, "force": [0, 0, -5]}]}]}
    it = Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4)
    x, _, z = np.meshgrid(*it.ax, indexing="ij", sparse=True)
    part = (it.depth < 1.2) & (it.depth > 0) & (it.region > 0)
    assert not part[np.broadcast_to((x > -18) & (x < -14.5) & (z < 8.5), part.shape)
                    & (np.abs(it.ax[1])[None, :, None] < 12)].any()
    assert part[np.broadcast_to((x > -20) & (x < -19.2) & (z > 8.2) & (z < 19), part.shape) & (np.abs(it.ax[1])[None, :, None] < 14)].all()


def test_a_crumb_that_hung_by_a_film_goes_with_the_film():
    """0.005 mm of film between a block and a crumb beside it: simplifying took the film and left the crumb a body of its own."""
    import manifold3d as m3d

    from loadpath.shapes import _thinned, trimesh_from_manifold

    def box(lo, hi):
        return m3d.Manifold.cube(tuple(np.subtract(hi, lo))).translate(tuple(lo))
    part = box((0, 0, 0), (10, 10, 10)) + box((10.06, 4, 4), (10.2, 6, 4.2)) + box((9, 4, 4.1), (10.1, 6, 4.105))
    assert trimesh_from_manifold(part.simplify(0.01)).body_count == 2
    out = _thinned(trimesh_from_manifold(part), 0.01)
    assert out.body_count == 1 and out.volume == pytest.approx(1000.0, abs=0.01)
    two = trimesh_from_manifold(part + box((20, 0, 0), (21, 1, 1)))              # two pieces stay two
    assert _thinned(two, 0.01).volume > 1000.9


def test_the_largest_piece_comes_back_solid():
    """As `decompose` splits it: flakes left behind and counted, a pocket shut inside filled."""
    import manifold3d as m3d

    from loadpath.shapes import main_piece
    cube = lambda s, x: m3d.Manifold.cube((s, s, s), True).translate((x, 0, 0))                          # noqa: E731
    mesh, lost = main_piece(cube(10.0, 0) - cube(2.0, 0) + cube(1.0, 20) + cube(1.0, 30))
    assert mesh.is_watertight and mesh.body_count == 1 and abs(mesh.volume - 1000) < 1e-6 and abs(lost - 10) < 1e-6


def test_a_wall_strong_enough_still_keeps_out_of_the_part_beside_it():
    """Strength alone lets a thin floor press on a battery; a plug's metal socket is made to be leaned on."""
    raw = _tray()
    raw["preserve"][0]["shape"] = {"type": "box", "min": [-29, -6, 5.2], "max": [-20, 6, 6.4]}
    raw["keepOut"] = [{"id": "cell", "body": True, "bore": False, "insertFrom": "+z",
                       "shape": {"type": "box", "min": [-14, -12, 1.5], "max": [20, 12, 6]}}]
    raw["loadCases"] = [{"name": "thumb", "loads": [{"shape": {"type": "box", "min": [-4, -4, -0.5], "max": [4, 4, 1.0]}, "force": [0, 0, 32.0]}]}]
    it = Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4)
    free, kept = (baseline(it, pitches=(9.0,), walls=(1.0, 2.0), steps=2, gap_share=g) for g in (np.inf, 1.0))
    assert max(free["gap"]) > 1.1 and max(kept["gap"]) <= 1.0 and kept["mass"] > free["mass"]
    raw["keepOut"][0]["connector"] = {"type": "usb-c"}
    assert baseline(Interior(study_from_dict(raw), 1.2, 1.2, cell=2.4), pitches=(9.0,), walls=(1.0, 2.0), steps=2)["mass"] == pytest.approx(free["mass"])


def test_a_web_is_as_tall_as_its_own_piece_with_straight_edges():
    """Two posts of one mount, 8 and 4 mm tall, and a snap's arm up past the parting line: a web took the tallest
    piece's height everywhere, so a puck's ribs stood over their short stops, stepped and swooped; and one bound a
    room sensor's snaps to the floor."""
    d = _tray()
    d["preserve"][0]["shape"] = {"type": "union", "shapes": [
        {"type": "box", "min": [-16, -6, 0.2], "max": [-14, 6, 8]}, {"type": "box", "min": [14, -6, 0.2], "max": [16, 6, 4]}]}
    d["keepOut"] = []
    d["preserve"].append({"id": "snap-1-hook", "shape": {"type": "box", "min": [-29, -6, 11.4], "max": [-27, 6, 20]}})
    it = Interior(study_from_dict(d), 1.2, 1.2, cell=2.4)
    (b, sign, u, x, t), = it.lines((1, 0.0), ["mount-part"])
    assert (b, sign, u) == (2, -1, 0)                                    # down to the floor, along x
    for at, high in ((-15, 8), (15, 4), (-11, 5), (18, 2)):              # 45 degrees from each post's edge
        assert np.interp(at, x, t) == pytest.approx(high, abs=it.w)
    slope = np.diff(t) / np.diff(x)
    assert set(np.round(slope[np.abs(slope - np.round(slope)) < 1e-3]).astype(int)) == {-1, 0, 1}
    assert (np.abs(slope - np.round(slope)) > 1e-3).sum() <= 8           # the corners between them, a cell each
    (b, sign, *_), = it.lines((1, 0.0), ["snap-1-hook"])
    assert (b, sign) == (0, -1)                                          # into the wall beside it
    it.crossed([(0, 13.5)])                                              # and its whole width stands in the post it holds
    held = [c for (a, c), ids in it.holding.items() if "mount-part" in ids]
    assert len(held) == 2 and all(abs(abs(c) - 15) <= 0.4 + it.w for c in held)


def test_a_sloping_edge_read_off_a_grid_is_drawn_as_a_line():
    """A puck's web ends at 45 degrees: every point of its edge lay on it, and the faces between them went in steps."""
    import trimesh

    from loadpath.interiorstandard import _teeth
    from loadpath.narrowband import narrowband_mc, straightened

    def web(P):
        rib = -skinribs._blend(0.6 - np.abs(P[:, 0] - 0.18), 4 - P[:, 2] - 0.6 * P[:, 1], 0.42)
        return np.maximum(rib, np.maximum(np.abs(P[:, 1]) - 4.03, np.abs(P[:, 2] - 1) - 6.07))
    V, F, _ = narrowband_mc(web, np.array([-2, -6, -7.0]), np.array([12, 34, 45]), 0.36, lipschitz=2.5)
    V = np.asarray(V, float)
    G = straightened(V, F)
    before, after = trimesh.Trimesh(V, F), trimesh.Trimesh(V, G)
    assert _teeth(before) and not _teeth(after)
    assert after.is_watertight and after.volume == pytest.approx(before.volume, rel=2e-3)



def test_turning_a_finished_solids_edges_leaves_its_faces_where_they_are():
    """A slanted face 60 mm long stays drawn: turned without a limit, a room sensor's side lost a wedge 1.5 mm deep and 40 long."""
    from loadpath.narrowband import straightened
    V = np.array([[-30, -18, 0], [30, -18, 0], [30, 18, 0], [-30, 18, 0], [-30, -18, 14], [30, -18, 14], [30, 18, 14], [-30, 18, 14], [29.8, -17, 14.0]])
    F = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 5], [0, 5, 8], [0, 8, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7], [4, 8, 7], [8, 6, 7], [8, 5, 6]])
    volume = lambda F: float(np.einsum("ij,ij->", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])) / 6)
    assert volume(straightened(V, F)) > volume(F) + 100
    assert volume(straightened(V, F, move=0.05)) == pytest.approx(volume(F), abs=1e-6)


def test_a_flake_too_small_to_print_is_left_out_and_a_loose_piece_is_not():
    """A Raspberry Pi case's half was refused as several bodies for flakes of 0.0003 mm^3 its cuts had left."""
    import trimesh
    from loadpath.skinribs import _undusted
    block = lambda size, x: trimesh.creation.box((size,) * 3).apply_translation((x, 0, 0))
    got = _undusted(trimesh.util.concatenate([block(20, 0), block(0.05, 11), block(0.5, 13)]))
    assert len(got.split()) == 2 and got.volume == pytest.approx(8000.125, abs=1e-6)


def test_a_wall_swells_round_the_mount_that_asks_for_it_and_nowhere_else():
    """A room sensor's front wall was 2 mm all over for one board stop: 12.1 g, and 8.8 with the wall thicker round that stop alone."""
    d = _tray(1.0)
    block = {"type": "box", "min": [-29.0, -3, 5], "max": [-25, 3, 8]}
    d["preserve"] = [{"id": "stop", "shape": block}, {"id": "far", "shape": {"type": "box", "min": [25, -3, 5], "max": [29.0, 3, 8]}}]
    d["keepOut"], d["supports"] = [], [{"shape": {"type": "box", "min": [-31, -19, -1], "max": [31, 19, 0.6]}}]
    d["loadCases"] = [{"name": "push", "loads": [{"region": "stop", "force": [-90, 0, 0]}]}]
    it = Interior(study_from_dict(d), 1.2, 1.2, cell=2.4)
    it.prepare([])
    near = [i for i, q in enumerate(it.swell) if np.average(it.ax[0][np.nonzero(q > 0.5)[0]]) < 0]
    assert len(it.swell) == 4 and len(near) == 2                     # two lengths at each stop
    # the weight's slope is the step's
    x, step = np.full(4, 0.4), np.zeros(4)
    step[near[1]] = 2e-3
    r, up, down = (it.read(1.2, [], it.bases, swells=x + q) for q in (0 * step, step, -step))
    assert (up["volume"] - down["volume"]) / 4e-3 == pytest.approx(r["dvolume"][1 + near[1]], rel=0.05)
    bare = it.read(1.2, [], it.bases, grads=False)["stress"][0]
    thick = it.read(2.4, [], it.bases, grads=False)
    got = size(it, wall_max=2.4, factor=[1.0 / (0.3 * bare + 0.7 * thick["stress"][0])], iterations=20)
    swells = np.array(got["ribs"].swells)
    assert it.swollen(swells).max() + got["ribs"].wall < 1.03 * 2.4   # two that overlap are no thicker than a wall may be
    assert got["worst"] < 1.03 and got["ribs"].wall < 1.25 and swells[near].max() > 0.2
    assert swells[[i for i in range(4) if i not in near]].max() == 0
    mesh, _ = solid(it, got["ribs"], pitch=0.36)
    assert mesh.volume == pytest.approx(got["volume"], rel=0.05)
    # what comes off an opening's bead just behind the wall beside that stop takes nothing of it
    d["skin"]["openings"] = (d["skin"].get("openings") or []) + [{"shape": {"type": "box", "min": [-28.78, 3.2, 3], "max": [-24, 9, 10]}, "rim": True}]
    it = Interior(study_from_dict(d), 1.2, 1.2, cell=2.4)
    it.prepare([])
    assert solid(it, got["ribs"], pitch=0.36)[0].volume == pytest.approx(mesh.volume, rel=2e-3)


def test_a_slot_between_two_drawn_shapes_is_filled_flush_where_a_ribs_width_does_not_fit():
    """Read off the grid the fill under a desk hub's snap hook ended 0.07 mm short of the hook's own edge (#270)."""
    from loadpath.shapes import Box
    from loadpath.skinribs import between
    one, near, far = Box([0, 0, 0], [3, 2, 1]), Box([1, 0, 1.6], [5, 2, 2]), Box([0, 0, 3.0], [3, 2, 4])
    got = sorted(between([one, near, far], [], 1.2), key=lambda q: q.volume)
    assert [q.volume for q in got] == pytest.approx([2 * 2 * 0.6, 2 * 2 * 1.0], abs=1e-5)
    np.testing.assert_allclose(got[0].bounds, [[1, 0, 1], [3, 2, 1.6]], atol=1e-5)       # its sides are theirs
    assert not between([one, near], [Box([1.5, 0.5, 1.2], [2, 1, 1.4])], 1.2)               # a part's room between
