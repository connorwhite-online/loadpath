"""MeshShape._side: the pseudo-normal sign agrees with the exact winding number (speed push). Not with trimesh's
`contains`: Embree casts in single precision and misjudged points up to 3e-6 mm from the surface, in 1 run in 50."""
import os
import sys

import numpy as np
import pytest
import trimesh
from trimesh.proximity import closest_point

from loadpath.shapes import MeshShape, shape_from_spec


def _inside(m, pts):
    """The solid angles the faces subtend add up to 4 pi inside and 0 outside (van Oosterom and Strackee 1983)."""
    a, b, c = (np.asarray(m.triangles, float)[:, k] - pts[:, None] for k in range(3))
    la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
    turn = np.arctan2(np.einsum("ijk,ijk->ij", a, np.cross(b, c)),
                      la * lb * lc + (a * b).sum(2) * lc + (b * c).sum(2) * la + (c * a).sum(2) * lb)
    return turn.sum(1) > np.pi


def test_pseudo_normal_sign_matches_the_winding_number():
    rng = np.random.default_rng(0)
    for m in (trimesh.creation.box((30, 20, 10)), trimesh.creation.icosphere(2, radius=20),
              trimesh.creation.torus(20, 6)):
        s = MeshShape(m)
        b = m.bounds
        pts = np.vstack([rng.uniform(b[0] - 3, b[1] + 3, (1500, 3)),
                         m.sample(1500) + rng.normal(0, 0.05, (1500, 3))])
        c, _, tid = closest_point(m, pts)
        assert np.array_equal(s._side(pts, c, tid), np.where(_inside(m, pts), -1.0, 1.0))


def test_a_shell_keeps_its_answer_for_a_read_only_grid_only():
    """The Flipper One mesh stage asked one skin shell for the same 4.4M-point
    grid 96 times a pass; a read-only grid is answered once, the values the
    same, and a writable one is never remembered."""
    from loadpath.shapes import Shell, shape_from_spec
    outer = shape_from_spec({"type": "box", "min": [0, 0, 0], "max": [10, 10, 10]}, None)
    inner = shape_from_spec({"type": "box", "min": [1, 1, 1], "max": [9, 9, 9]}, None)
    sh = Shell(outer, inner)
    g = np.stack(np.meshgrid(*[np.linspace(-1, 11, 70)] * 3, indexing="ij"), -1).reshape(-1, 3)
    assert g.shape[0] >= 300_000
    ref = sh._sdf(g)
    g.setflags(write=False)
    a = sh.sdf(g)
    calls = []
    sh._sdf = lambda p: calls.append(1) or np.zeros(len(p))
    b = sh.sdf(g)
    assert not calls and np.array_equal(a, ref) and np.array_equal(b, ref)
    b[:] = 5.0                                  # a caller editing its copy leaves the memory alone
    assert np.array_equal(sh.sdf(g), ref)
    h = g.copy()                                # writable: asked again every time
    sh.sdf(h)
    sh.sdf(h)
    assert len(calls) == 2


def test_an_inside_out_mesh_is_still_the_solid_it_encloses():
    """A closed mesh with its faces flipped (volume < 0) is read as its solid: its exact manifold has the positive
    volume, so a cut with it removes the solid (the Dream Recorder's grille cutters were inside-out)."""
    import trimesh

    from loadpath.shapes import MeshShape

    box = trimesh.creation.box((4.0, 3.0, 2.0))
    flipped = box.copy()
    flipped.invert()
    assert flipped.volume < 0
    assert abs(MeshShape(flipped).to_manifold().volume() - 24.0) < 1e-9


def test_shapes_that_share_an_operand_read_it_once():
    """An enclosure's load slices are its skin cut to a box, case after case (reconstruct's flush faces)."""
    from loadpath.shapes import Boolean, Box, Sphere, Union, sdf_each

    g = np.random.default_rng(0).uniform(-3, 3, (500, 3))
    skin = Boolean("subtract", [Sphere([0, 0, 0], 2.0), Sphere([0, 0, 0], 1.5)])
    slices = [Boolean("intersect", [skin, Box([x, -3, -3], [x + 1, 3, 3])]) for x in (-2, -1, 0, -2, -1, 0)]
    shapes = slices + [skin, Union([skin, slices[0]]), Box([0, 0, 0], [1, 1, 1])]
    calls, ball = [], skin.parts[0]
    read = ball.sdf
    ball.sdf = lambda p: calls.append(1) or read(p)
    got = {id(s): d.copy() for s, d in sdf_each(shapes, g)}
    assert len(calls) == 1 and len(got) == 6          # the second three slices are the first three
    for s in shapes:
        if id(s) in got:
            assert np.array_equal(got[id(s)], s.sdf(g))


def test_the_same_mesh_read_twice_builds_one_grid():
    """A study's skin is read from its file once per region cut from it (reconstruct's flush faces)."""
    import trimesh

    from loadpath.shapes import MeshShape, sdf_each

    p = np.random.default_rng(0).uniform(-6, 6, (300, 3))
    ball = trimesh.creation.icosphere(2, 4.9)
    a, b, wide, other = MeshShape(ball), MeshShape(ball.copy()), MeshShape(ball.copy()), MeshShape(ball.copy())
    wide.exact_band(1.0)
    other.mesh.vertices[0] *= 1.1
    alone = b.sdf(p)
    b._grid = None
    first = a.sdf(p)
    assert np.array_equal(b.sdf(p), first) and np.array_equal(first, alone) and b._grid is a._grid
    for s in (wide, other):                            # another distance, another mesh: a grid of its own
        assert not np.array_equal(s.sdf(p), first)
    assert len(list(sdf_each([a, b, wide, other], p))) == 3


def test_the_compiled_reads_give_the_numpy_ones_bit_for_bit(monkeypatch):
    import trimesh

    from loadpath import trilerp
    from loadpath.enclosure import _GridShape
    from loadpath.shapes import Box, GridSDF, HeightField, MeshShape, sweep

    if not trilerp.available():
        return
    r = np.random.default_rng(1)
    p = r.uniform(-9, 9, (trilerp.MANY, 3))            # in and past every grid
    p[:9] = [[-4 + k, 3, -5] for k in range(9)]        # on faces and samples
    for s in (Box([-3, -4, -5], [1, 3, 3.3]), MeshShape(trimesh.creation.icosphere(2, 5.0)),
              GridSDF(r.normal(0, 1, (10, 11, 12)), [-4, -4, -5], 0.7),
              HeightField([.2, .1, 1], [[1, 0, 0], [0, 1, 0]], [-4, -4], 0.5, r.normal(0, 1, (17, 15)), side="above",
                          offset=0.3, depth=5)):
        monkeypatch.setattr(trilerp, "MANY", len(p))
        fast = s.sdf(p)
        monkeypatch.setattr(trilerp, "MANY", len(p) + 1)
        assert np.array_equal(fast, s.sdf(p)), type(s).__name__
    # a few points at a time too, on the caller's own thread
    few = p[:trilerp.MANY // 8]
    ball = MeshShape(trimesh.creation.icosphere(2, 5.0))
    for s in (ball, sweep(ball, (0, 0, 1.0), 2.0), _GridShape(ball, 0.4)):
        fast = s.sdf(few)
        with monkeypatch.context() as m:
            m.setenv("LOADPATH_TRILERP", "scipy")
            assert np.array_equal(fast, s.sdf(few)), type(s).__name__


@pytest.mark.parametrize("swept", [False, True])
def test_two_threads_asking_a_mesh_shape_at_once_build_its_grid_once(monkeypatch, swept):
    """trimesh's rtree crashes the process when two threads cast rays at one mesh: a verify died so half the time."""
    import threading
    import time

    import trimesh

    from loadpath import verify
    from loadpath.shapes import MeshShape, Sweep

    real, inside, seen = verify.voxelize, [], []

    def slow(mesh, pitch, *a, **k):
        inside.append(1)
        seen.append(len(inside))
        time.sleep(0.2)
        out = real(mesh, pitch, *a, **k)
        inside.pop()
        return out
    monkeypatch.setattr(verify, "voxelize", slow)
    shape, got, start = MeshShape(trimesh.creation.box((7.3, 5.1, 3.71 if swept else 3.7))), [], threading.Barrier(3)
    if swept:                                   # a part's way in: it asked the mesh for its grid past the lock
        shape = Sweep(shape, (1, 0, 0), 20.0)

    def ask():
        start.wait()
        got.append(shape.sdf([[0.0, 0.0, 0.0]])[0])
    threads = [threading.Thread(target=ask) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen == [1] and len(got) == 3 and got[0] == got[1] == got[2] and abs(got[0] + 1.85) < 0.1


if __name__ == "__main__":
    test_pseudo_normal_sign_matches_the_winding_number()
    test_a_shell_keeps_its_answer_for_a_read_only_grid_only()
    test_an_inside_out_mesh_is_still_the_solid_it_encloses()
    test_shapes_that_share_an_operand_read_it_once()
    test_the_same_mesh_read_twice_builds_one_grid()
    print("all 5 passed")


def test_a_grown_part_with_a_pin_gets_no_plate_level_with_the_pins_tip():
    """A light with a 6 mm flange and a 0.8 mm pin, grown 0.2 mm: past the grid the sdf was only the distance to the
    box, so the grown shape had a plate all over the box's end, and the skin the pin passes was cut to a film."""
    import trimesh

    from loadpath.shapes import MeshShape, Offset
    flange, pin = (trimesh.creation.cylinder(r, segment=[[0, 0, a], [0, 0, b]], sections=48) for r, a, b in
                   ((3.0, 0.0, 0.6), (0.8, -0.9, 0.3)))
    grown = Offset(MeshShape(trimesh.boolean.union([flange, pin], engine="manifold")), 0.2)
    level = np.array([[2.0, 0.0, z] for z in (-1.09, -1.0, -0.9, -0.5)])
    assert (grown.sdf(level) > 0).all()
    disc, stem, turn = np.pi * 3.2 ** 2 * 1.0, np.pi * 1.0 ** 2 * 0.9, 0.05
    assert abs(grown.to_manifold().volume() / (disc + stem) - 1.0) < turn


def test_exact_distance_knows_the_inside_of_a_wall_thinner_than_the_grid():
    """The Dream Recorder's 1.0 mm shells: the grid read points inside such a wall as well outside, and that sign was
    kept, so sound walls read 0.7 mm. libigl's trees are built once for the shape, not at every call."""
    igl = pytest.importorskip("igl")
    outer, inner = trimesh.creation.icosphere(3, radius=100), trimesh.creation.icosphere(3, radius=99)
    inner.invert()
    s = MeshShape(trimesh.util.concatenate([outer, inner]))
    mid = outer.vertices * 0.995
    far = np.full(len(mid), 5.0)                                 # what a grid that missed the wall says
    assert (s.exact_sdf(mid, grid_sign=far, cell=1.0) < -0.3).all()
    assert (s.exact_sdf(outer.vertices * 1.005) > 0.3).all() and (s.exact_sdf(outer.vertices * 0.985) > 0.3).all()
    assert s._trees(igl)[2] is s._trees(igl)[2]


def test_a_band_of_exact_distances_needs_no_libigl(monkeypatch):
    """Without libigl the band was left out, and a hole's wall read 0.035 mm off with nothing said."""
    import trimesh

    from loadpath import trilerp
    from loadpath.shapes import MeshShape
    if trilerp.nb is None:
        pytest.skip("numba not installed")
    box = trimesh.creation.box((20, 14, 8))
    hole = trimesh.creation.cylinder(3.2, 10, sections=96).apply_translation([2, 1, 0])
    s = MeshShape(trimesh.boolean.difference([box, hole], engine="manifold"))
    dist, origin, pitch = s._ready_grid()
    band = np.abs(dist) <= 1.0
    pts = origin + (np.argwhere(band) + 0.5) * pitch
    monkeypatch.setitem(sys.modules, "igl", None)
    got = s._band_by_faces(band, pts, dist[band], origin, pitch, 1.0)
    pick = np.linspace(0, len(pts) - 1, 1500).astype(int)
    q = pts[pick]
    r = 3.2 - np.hypot(q[:, 0] - 2, q[:, 1] - 1)                          # in the hole: positive
    b = np.abs(q) - [10, 7, 4]
    out = np.linalg.norm(np.maximum(b, 0), axis=1) + np.minimum(b.max(1), 0)
    true = np.where(b.max(1) < 0, np.maximum(out, r), out)
    clear = (b.max(1) < 0) | (r < -0.2)        # over the hole's mouth neither formula is the distance
    assert clear.sum() > 1000 and np.abs(got[pick] - true)[clear].max() < 0.005


def test_a_part_is_read_the_same_past_its_grid_a_few_points_at_a_time(monkeypatch):
    """placement._body: the compiled read of a few points is the plain one, bit for bit, inside, near and far."""
    import trimesh

    from loadpath import trilerp
    from loadpath.placement import _body
    b = _body(trimesh.creation.box((3.0, 2.0, 1.0)))
    p = np.random.default_rng(3).uniform(-3, 3, (4000, 3))
    got = b.sdf(p)
    monkeypatch.setattr(trilerp, "MANY", 1)
    assert np.array_equal(got, b.sdf(p))
    # and it is close to the box's own distance out to where the grid's box alone gave 0.07 for 0.26
    q = np.abs(p) - [1.5, 1.0, 0.5]
    true = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)
    near = true < 0.8
    assert np.abs(got - true)[near].max() < 0.1


def test_a_dense_mesh_is_swept_once_and_true_to_its_volume():
    """A Raspberry Pi's sockets in 410,000 triangles took 15 minutes a sweep, again for every shell drawn round them."""
    import trimesh

    from loadpath.shapes import MeshShape, Sweep
    ball = trimesh.creation.icosphere(5, 2.0)
    s = Sweep(MeshShape(trimesh.util.concatenate([ball, ball.copy().apply_translation([0, 6, 0])])), [1, 0, 0.3], 5.0)
    got = s.to_manifold()
    assert abs(got.volume() / (2 * np.pi * (4 * 5 + 32 / 3)) - 1) < 0.005 and s.to_manifold() is got


def test_streams_body_follows_its_centrelines_and_ends_flat():
    """Two crossing streams: inside on each centreline, the section swells to rMid in the middle, the ends are cut
    flat, the spec survives a round trip, and the join of the two is smooth (no jump in the signed distance)."""
    spec = {"type": "streams", "blend": 5.0, "streams": [
        {"path": [[0, 0, 0], [0, 0, 40], [0, 0, 80]], "rEnd": 6, "rMid": 12},
        {"path": [[-40, 0, 40], [0, 0, 40], [40, 0, 40]], "rEnd": 6, "rMid": 12}]}
    s = shape_from_spec(spec)
    assert s.sdf(np.array([[0.0, 0.0, 20.0], [0.0, 0.0, 60.0], [20.0, 0.0, 40.0]])).max() < 0
    assert s.sdf(np.array([[0.0, 0.0, 40.0]]))[0] < -10                      # a swollen middle, not a pipe
    assert s.sdf(np.array([[0.0, 0.0, 81.0]]))[0] > 0.5                       # past the flat end
    assert s.sdf(np.array([[0.0, 0.0, 79.0]]))[0] < 0                         # on it
    lo, hi = s.bounds()
    assert lo[2] <= 0 and hi[2] >= 80
    assert shape_from_spec(s.to_spec()).sdf(np.array([[3.0, 1.0, 30.0]]))[0] == s.sdf(np.array([[3.0, 1.0, 30.0]]))[0]
    t = np.linspace(-15, 15, 301)
    d = s.sdf(np.stack([t, np.zeros_like(t), np.full_like(t, 55.0)], 1))
    assert np.abs(np.diff(d)).max() < 0.15                                    # 0.1 mm steps: distance changes at most ~steps

def test_kept_distance_grids_stay_within_their_limit(tmp_path, monkeypatch):
    """The newest grid is read back, and the ones not read for longest go: they once filled a disk (48 GB) and ended a design."""
    monkeypatch.setenv("LOADPATH_SDF_CACHE", str(tmp_path))
    old = tmp_path / "old.npy"
    old.write_bytes(bytes(1000))
    os.utime(old, (1, 1))
    grid = np.full((4, 4, 4), 0.3)
    shape = MeshShape(trimesh.creation.box((4.0, 4.0, 4.0)))
    kept = lambda: sorted(p.name for p in tmp_path.iterdir())
    first = shape._exact_band(grid, np.zeros(3), 1.0, 1.0)
    assert len(kept()) == 2                                       # room for both
    os.utime(next(p for p in tmp_path.iterdir() if p != old), (2, 2))
    assert (shape._exact_band(grid, np.zeros(3), 1.0, 1.0) == first).all()
    mine = next(p for p in tmp_path.iterdir() if p != old)
    assert mine.stat().st_mtime > 2                               # read again is kept longest
    mine.write_bytes(b"")                                         # what a full disk leaves
    assert (shape._exact_band(grid, np.zeros(3), 1.0, 1.0) == first).all() and mine.stat().st_size
    monkeypatch.setenv("LOADPATH_SDF_CACHE_MB", "0.001")
    shape._exact_band(grid, np.ones(3), 1.0, 1.0)
    assert len(kept()) == 1 and "old.npy" not in kept()
