"""The compiled mesh kernels (meshops.py, selfx.py, struts' strut kernel)
against the numpy paths they replace."""
import numpy as np
import pytest

from loadpath import crease, meshops, selfx, struts
from loadpath.fields import FieldGraph, field_mesh
from loadpath.narrowband import _face_cross_np, _triple_np

pytestmark = pytest.mark.skipif(not meshops.available(), reason="numba not installed")


def _mesh(pitch=0.6):
    doc = {"nodes": {
        "box": {"op": "shape", "shape": {"type": "box", "min": [0, 0, 0], "max": [12, 12, 8]}},
        "px": {"op": "coordinate", "axis": "x"},
        "wall": {"op": "remap", "input": "px", "from": [0, 12], "to": [0.4, 1.0]},
        "g": {"op": "lattice", "type": "gyroid", "cell": 4, "thickness": "wall"},
        "part": {"op": "intersect", "inputs": ["g", "box"]}}, "output": "part"}
    g = FieldGraph(doc)
    return g, field_mesh(g.field(), *g.bounds(), pitch=pitch, project=0)


def _numpy(monkeypatch):
    monkeypatch.setenv("LOADPATH_MESHOPS", "numpy")
    monkeypatch.setenv("LOADPATH_SELFX", "numpy")


def test_bookkeeping_matches_numpy(monkeypatch):
    _, m = _mesh()
    V, F = np.asarray(m.vertices), np.asarray(m.faces, np.int64)
    n = len(V)
    seam = np.zeros(n, bool)
    seam[::9] = True
    X = np.random.default_rng(0).normal(size=(len(F), 3))
    verts = np.arange(0, n, 13)

    def run():
        vf = meshops.vertex_faces(F, n)
        N = meshops.vertex_sum(*vf, X)
        return (meshops.face_cross(V, F), meshops.triple(V, F), vf, meshops.neighbors(F, n, vf=vf),
                meshops.neighbors(F, n, seam=seam, vf=vf), N, meshops.min_cos(vf, X, N),
                meshops.faces_of(vf, verts, len(F)), meshops.edge_pairs(F, vf),
                meshops.row_dots(V, V, F[:, 0], F[:, 1]))

    fast = run()
    _numpy(monkeypatch)
    slow = run()
    np.testing.assert_allclose(fast[0], _face_cross_np(V, F), rtol=0, atol=1e-12)
    np.testing.assert_allclose(fast[1], _triple_np(V, F), rtol=1e-12, atol=1e-9)
    for a, b in zip(fast, slow):
        a, b = (a, b) if isinstance(a, tuple) else ((a,), (b,))
        for x, y in zip(a, b):
            if x.dtype.kind == "f":
                np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-12)
            else:
                np.testing.assert_array_equal(x, y)


def test_unique_rows_is_numpys_answer():
    r = np.random.default_rng(0)
    wide = r.integers(-2 ** 40, 2 ** 40, (50, 3))      # past one int64: numpy's own path
    for a in (r.integers(-4, 5, (400, 3)), r.integers(0, 9, (400, 2)).astype(np.int32), np.r_[wide, wide],
              r.integers(0, 3, (90, 3)) / 7.0, np.zeros((0, 3), int)):
        for kw in ({}, {"return_inverse": True}, {"return_index": True, "return_counts": True}):
            got, want = meshops.unique_rows(a, **kw), np.unique(a, axis=0, **kw)
            if not kw:
                got, want = (got,), (want,)
            assert len(got) == len(want)
            for g, w in zip(got, want):
                assert g.dtype == w.dtype and np.array_equal(g, w.reshape(g.shape))


def test_crossing_faces_matches_numpy(monkeypatch):
    """A relaxed mesh with folds unchecked: the compiled search finds the
    same crossing faces as the k-d tree one."""
    import loadpath.fields as LF

    g, _ = _mesh()
    monkeypatch.setattr(LF, "_UNFOLD", False)
    m = field_mesh(g.field(), *g.bounds(), pitch=0.6)
    V, F = np.asarray(m.vertices), np.asarray(m.faces, np.int64)
    every = np.arange(len(F))
    some = every[::5]
    fast = [selfx.crossing_faces(V, F, every), selfx.crossing_faces(V, F, some)]
    assert len(fast[0]) > 0
    _numpy(monkeypatch)
    slow = [crease.crossing_faces(V, F, every), crease.crossing_faces(V, F, some)]
    for a, b in zip(fast, slow):
        np.testing.assert_array_equal(a, b)


def test_two_crossing_triangles():
    V = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0.5, 0.5, -1], [0.5, 0.5, 1], [1.5, 1.5, 0.5],
                  [5, 5, 5], [6, 5, 5], [5, 6, 5]], float)
    F = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    np.testing.assert_array_equal(selfx.crossing_faces(V, F, np.array([0])), [0, 1])
    np.testing.assert_array_equal(selfx.crossing_faces(V, F, np.array([2])), [])


def test_strut_kernel_matches_numpy(monkeypatch):
    U = np.random.default_rng(1).uniform(-3, 3, (20_000, 3))
    blend = np.where(np.arange(len(U)) % 2, 0.06, 0.0)
    for kind in ("octet", "bcc", "kelvin", "diamond-strut"):
        fast = struts.unit_cell_distance(kind, U, blend)
        monkeypatch.setattr(struts, "_nb", None)
        slow = struts.unit_cell_distance(kind, U, blend)
        monkeypatch.undo()
        np.testing.assert_allclose(fast, slow, rtol=0, atol=1e-12)


def test_field_mesh_same_with_numpy_paths(monkeypatch):
    """The whole field mesh (relax, unfold) is the same mesh either way."""
    g, _ = _mesh()
    a = field_mesh(g.field(), *g.bounds(), pitch=0.6)
    _numpy(monkeypatch)
    b = field_mesh(g.field(), *g.bounds(), pitch=0.6)
    assert len(a.faces) == len(b.faces)
    assert abs(a.volume / b.volume - 1) < 1e-6
    np.testing.assert_allclose(np.sort(np.asarray(a.vertices), axis=0), np.sort(np.asarray(b.vertices), axis=0),
                               atol=1e-6)


def test_field_kernels_match_numpy(monkeypatch):
    """fieldops: compiled TPMS (double) and graded-cell warp give numpy's values."""
    import loadpath.fields as LF
    from loadpath import lattice

    P = np.random.default_rng(2).uniform(-20, 40, (50_000, 3))
    warp = LF._CellWarp(lambda G: 4 + 0.05 * G[:, 0], np.zeros(3), np.array([30.0, 20, 10]))
    cell = 4 + 0.05 * P[:, 0]
    fast = [lattice.tpms(k, P, 5.0) for k in ("gyroid", "diamond", "schwarz-p")] + [warp(P, cell), warp(P, 4.5)]
    monkeypatch.setenv("LOADPATH_FIELDOPS", "numpy")
    slow = [lattice.tpms(k, P, 5.0) for k in ("gyroid", "diamond", "schwarz-p")] + [warp(P, cell), warp(P, 4.5)]
    for a, b in zip(fast, slow):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def test_nearest_on_triangles_matches_numpy():
    """The compiled closest-triangle search gives the numpy routine's
    distances and sides (MeshField, sharp.mesh_distance)."""
    from scipy.spatial import cKDTree

    from loadpath.fields import _closest_on_triangles

    _, m = _mesh(0.8)
    V, F = np.asarray(m.vertices), np.asarray(m.faces, np.int64)
    T = V[F]
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    rng = np.random.default_rng(3)
    # near the surface (both sides), on vertices and edges, and far off
    P = np.concatenate([V[rng.integers(0, len(V), 3000)] + rng.normal(scale=0.3, size=(3000, 3)),
                        V[:500], 0.5 * (V[F[:500, 0]] + V[F[:500, 1]]), rng.uniform(-5, 20, (1000, 3))])
    k = 12
    _, cand = cKDTree(T.mean(axis=1)).query(P, k=k)
    Q = np.repeat(P[:, None, :], k, axis=1).reshape(-1, 3)
    Tc = T[cand]
    C = _closest_on_triangles(Q, Tc[:, :, 0].reshape(-1, 3), Tc[:, :, 1].reshape(-1, 3),
                              Tc[:, :, 2].reshape(-1, 3)).reshape(len(P), k, 3)
    d2 = np.sum((C - P[:, None, :]) ** 2, axis=2)
    best = d2.min(axis=1)
    tie = d2 <= best[:, None] * (1 + 1e-6) + 1e-18
    cb = C[np.arange(len(P)), np.argmin(d2, axis=1)]
    side = np.where(np.einsum("ij,ij->i", P - cb, (nrm[cand] * tie[:, :, None]).sum(axis=1)) < 0, -1.0, 1.0)
    for parallel in (False, True):
        b2, s = meshops.nearest_on_triangles(P, cand, T, nrm, 1e-18, parallel=parallel)
        np.testing.assert_allclose(b2, best, rtol=1e-12, atol=1e-14)
        assert (s != side).mean() < 1e-3


def test_closest_is_exact_on_slivers_and_files_them_along_their_length():
    # a CAD flat's long slivers fanned from a corner (and a few tiny
    # triangles beside them): the closest point and its normal exact (an
    # AABB tree's), and the grid holds a sliver in the cells along it, not
    # its length squared; a point far off the part searched out to it
    import trimesh

    from loadpath import closestjit
    from loadpath.brep import _closest

    rng = np.random.default_rng(3)
    box = trimesh.creation.box([70.0, 50.0, 1.6])
    hole = trimesh.creation.cylinder(radius=0.4, height=3.0, sections=200)
    m = box.difference(hole.apply_translation([20.0, 10.0, 0.0]))
    assert float(m.edges_unique_length.max()) > 40
    P = np.vstack([m.sample(4000) + rng.normal(0, 0.3, (4000, 3)), [[300.0, -200.0, 90.0]]])   # and one far off
    q, n = _closest(m, P, edge=0.29)
    tri = np.asarray(m.vertices, float)[np.asarray(m.faces)]
    cp, fi = closestjit.closest_k(P, tri, np.broadcast_to(np.arange(len(tri)), (len(P), len(tri))))    # every triangle
    assert np.abs(np.linalg.norm(P - q, axis=1) - np.linalg.norm(P - cp, axis=1)).max() < 1e-9
    assert (np.abs((n * m.face_normals[fi]).sum(1)) > 0.999).mean() > 0.99      # ties at edges aside
    grid = m._loadpath_closest[3]
    assert len(grid.items) < 3 * m.area / grid.cell ** 2          # about one filing per cell of surface


def test_closest_files_a_fine_meshes_triangles_by_four_points_and_stays_exact():
    # a limit mesh's triangles are about a grid cell across: each is filed
    # through the centroids of its four halves (every point of it within
    # half a cell of one), and the closest points are the brute-force ones
    import trimesh

    from loadpath import closestjit
    from loadpath.brep import _closest, _reps

    m = trimesh.creation.icosphere(subdivisions=4, radius=5.0)      # edges about 0.38 mm
    tri = np.asarray(m.vertices, float)[np.asarray(m.faces)]
    s = 0.15
    far = np.linalg.norm(tri - tri.mean(1)[:, None], axis=2).max(1)
    assert (far > s).all() and (far <= 2 * s).all()
    R, owner = _reps(tri, s)
    assert len(R) == 4 * len(tri) and (np.bincount(owner) == 4).all()
    # the guarantee: random points of each triangle are within s of one of its four
    rng = np.random.default_rng(0)
    w = rng.dirichlet([1, 1, 1], (len(tri), 8))
    X = np.einsum("tkc,tcd->tkd", w, tri)
    d = np.linalg.norm(X[:, :, None] - R.reshape(len(tri), 1, 4, 3), axis=3).min(2)
    assert d.max() <= s
    P = m.sample(3000) + rng.normal(0, 0.3, (3000, 3))
    q, _ = _closest(m, P, edge=2 * s)
    cp, _ = closestjit.closest_k(P, tri, np.broadcast_to(np.arange(len(tri)), (len(P), len(tri))))
    assert np.abs(np.linalg.norm(P - q, axis=1) - np.linalg.norm(P - cp, axis=1)).max() < 1e-9


def test_closest_projects_repeated_corners_onto_the_remaining_segment():
    from loadpath import closestjit

    # Repeat either endpoint in every corner order, plus a point.
    # Space the copies apart so the closest face is unique at every site.
    a, b = np.array([-1., 1., 0.]), np.array([1., 2., 0.])
    tri = np.array([[a, a, b], [a, b, a], [b, a, a],
                    [b, b, a], [b, a, b], [a, b, b], [a, a, a]])
    faces = np.arange(len(tri))
    tri[:, :, 2] = 4 * faces[:, None]
    # The displacement is perpendicular to b-a. Clamp the known line
    # parameter to get the foot, including sites beyond both endpoints.
    u = np.array([-.25, 0., .25, .75, 1., 1.25])
    ids = np.repeat(faces, len(u))
    t = np.tile(u, len(tri))[:, None]
    origin = np.tile(a, (len(ids), 1))
    origin[:, 2] = 4 * ids
    P = origin + t * (b - a) + [-.25, .5, .25]
    expected = origin + np.clip(t, 0., 1.) * (b - a)
    expected[-len(u):] = origin[-len(u):]

    q, picked, done = closestjit.Grid(tri, 1.).closest(P)
    assert done.all()
    np.testing.assert_array_equal(picked, ids)
    np.testing.assert_array_equal(q, expected)
    q, picked = closestjit.closest_k(P, tri, np.broadcast_to(faces, (len(P), len(tri))))
    np.testing.assert_array_equal(picked, ids)
    np.testing.assert_array_equal(q, expected)


def test_closest_keeps_the_span_and_the_width_of_thin_facets():
    from itertools import permutations
    from loadpath import closestjit

    # The projection onto the line is (.44, 0, 0). On the sliver
    # the first site has weights (.4, .3, .3). The others project
    # onto AB, AC, BC, and the obtuse apex respectively.
    for height, sites, expected in [
        (0., [[.44, .2, .3]], [[.44, 0., 0.]]),
        (1e-8, [[.39, 3e-9, .25], [.39, -1e-8, .25], [.15 - 1e-9, .03 + 5e-9, .25],
                [.65 + 1e-9, .07 + 5e-9, .25], [.3, .1, .25]],
               [[.39, 3e-9, 0.], [.39, 0., 0.], [.15, 5e-9, 0.],
                [.65, 5e-9, 0.], [.3, 1e-8, 0.]]),
    ]:
        v = np.array([[0., 0., 0.], [1., 0., 0.], [.3 if height else .1, height, 0.]])
        for order in permutations(range(3)):
            tri = v[list(order)][None]
            X = np.array(sites)
            q, ids = closestjit.closest_k(X, tri, np.zeros((len(X), 1), np.int64))
            np.testing.assert_array_equal(ids, 0)
            np.testing.assert_allclose(q, expected, rtol=0., atol=1e-15)
            foot, picked, done = closestjit.Grid(tri, 1.).closest(X)
            assert done.all()
            np.testing.assert_array_equal(picked, ids)
            np.testing.assert_array_equal(foot, q)


def test_closest_grid_classifies_rounded_radii_at_both_sampling_thresholds():
    from loadpath import brep, closestjit

    # sqrt(3) rounds down, so comparing squared distances with s*s
    # would move both equality cases into the next sampling group.
    face = np.array([[1., 1., 1.], [-1., -1., 0.], [0., 0., -1.]])
    larger = face * np.nextafter(1., np.inf)
    tri = np.array([face, larger, 2*face, 2*larger, face + 2.**35])
    centers = tri.mean(axis=1)
    radii = np.linalg.norm(tri - centers[:, None], axis=2).max(axis=1)
    got, dist = closestjit.centroid_radii(tri)
    np.testing.assert_array_equal(got, centers)
    np.testing.assert_array_equal(dist, radii)
    points, owner = brep._reps(tri, np.sqrt(3.))
    np.testing.assert_array_equal(owner[:10], [0, 4, 1, 1, 1, 1, 2, 2, 2, 2])
    assert len(owner) > 14 and np.all(owner[10:] == 3)
    np.testing.assert_array_equal(points[:2], centers[[0, 4]])


def test_closest_grid_preserves_numpy_errors_in_corner_distances():
    from loadpath.brep import _reps

    with np.errstate(over="raise", under="raise"), pytest.raises(FloatingPointError):
        _reps(np.eye(3)[None] * 1e-200, 1.)
    with np.errstate(over="raise", under="ignore"), pytest.raises(FloatingPointError):
        _reps(np.eye(3)[None] * 1e200, 1.)


def test_closest_grid_emits_mixed_samples_in_order():
    from loadpath.brep import _reps

    # The long triangle has 5, 3 and 1 sites in successive lattice
    # rows. The repeated corner leaves one row and a one-point side.
    tri = np.array([[[0., 0., 1.], [4., 0., 1.], [2., 2., 1.]],
                    [[0., 0., 2.], [2., 0., 2.], [0., 2., 2.]],
                    [[4., 0., 3.], [4., 0., 3.], [0., 0., 3.]],
                    [[0., 0., 4.], [1., 0., 4.], [0., 1., 4.]]])
    points, owner = _reps(tri, 1.)
    expected = [(1/3, 1/3, 4.), (1/3, 1/3, 2.), (4/3, 1/3, 2.),
                (1/3, 4/3, 2.), (2/3, 2/3, 2.)]
    expected.extend((x, y, 1.) for y in range(3) for x in range(y, 5-y))
    expected.extend((x, 0., 3.) for x in range(4, -1, -1))
    for face, intervals in [(0, [4, 3, 3]), (2, [0, 4, 4])]:
        for k, n in enumerate(intervals):
            a, b = tri[face, k], tri[face, (k+1) % 3]
            expected.extend(a + (i / max(n, 1)) * (b-a) for i in range(n+1))
    np.testing.assert_array_equal(points, expected)
    np.testing.assert_array_equal(owner, np.repeat([3, 1, 0, 2, 0, 2], [1, 4, 9, 5, 13, 11]))


def test_closest_grid_uses_first_longest_side_after_rounding():
    from loadpath.brep import _lattice_frame

    # BC has a larger squared length than AB but both lengths round
    # to 4. The first side must still set the origin and row order.
    tri = np.array([[[0., 0., 0.], [4., 0., 0.], [0., 2.**-24, 0.]],
                    [[3., 2., 1.], [3., 2., 1.], [0., 1., 2.]],
                    [[0., 0., 0.], [1., 2., 3.], [5., -1., 2.]]])
    capacity, frame = _lattice_frame(tri, 1.)
    np.testing.assert_array_equal(frame[2][0], tri[0, 0])
    with np.errstate(under="raise"):  # NumPy path
        expected, reference = _lattice_frame(tri, 1.)
    assert capacity == expected
    for actual, want in zip(frame, reference, strict=True):
        np.testing.assert_array_equal(actual, want)


def test_closest_grid_preserves_numpy_errors_in_lattice_axes():
    from loadpath.brep import _lattice_frame

    tri = np.array([[[-1e154, 0., 0.], [1e154, 0., 0.], [0., 0., 0.]]])
    with np.errstate(over="raise", under="ignore"), pytest.raises(FloatingPointError):
        _lattice_frame(tri, 1e153)


def test_closest_grid_rejects_lattice_capacity_wraparound():
    from loadpath.brep import _lattice_frame

    # The product or the sum of the rectangle sizes is exactly 2**64.
    # Check the frame only, without trying to allocate the samples.
    s = 2.**-30
    for width, height, n in [(8., 2., 1), (4., 1., 4)]:
        tri = np.array([[[0., 0., 0.], [width-s, 0., 0.], [width/2, height-s, 0.]]] * n)
        with pytest.raises(ValueError, match="lattice"):
            _lattice_frame(tri, s)


def test_closest_grid_counts_disparate_lattices_separately():
    from loadpath.brep import _lattice_frame

    # Multiplying the longest base by the tallest height would reject
    # these two addressable lattices. Only compute the storage bound.
    h = 2.**(20 if np.intp(0).itemsize == 8 else 10)
    tri = np.array([[[0., 0., 0.], [h*h, 0., 0.], [0., 0., 0.]],
                    [[0., 0., 0.], [2*h, 0., 0.], [h, h, 0.]]])
    capacity, frame = _lattice_frame(tri, 1.)
    assert capacity == (h*h + 1) + (2*h + 1)*(h + 1) + frame[-1].sum()


def test_closest_grid_rejects_unrepresentable_sample_counts():
    from loadpath.brep import _reps

    # Casting the counts for both facets to int64 can wrap their
    # combined capacity to a small positive size with no sites written.
    tri = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]] * 2)
    with np.errstate(invalid="ignore"), pytest.raises(ValueError, match="lattice"):
        _reps(tri, 1e-20)


def test_closest_grid_batches_preserve_cell_membership_and_ties(monkeypatch):
    from unittest.mock import patch

    from loadpath import brep, closestjit, surfacing

    # Centroid, four halves, lattice, sliver. Repeat the first facet in
    # another batch and leave a lone tail. The repeated facet must lose.
    tri = np.array([[[0, 0, 0], [.2, 0, 0], [0, .2, 0]],
                    [[1, 1, 1], [2, 1, 1], [1, 2, 1]],
                    [[-3, 0, 2], [6, 0, 2], [0, 5, 2]],
                    [[-4, 3, 0], [8, 3, 0], [1, 3.001, 0]]])
    tri = tri[[0, 1, 2, 0, 3]]
    R, owner = brep._reps(tri, .5)
    whole = closestjit.Grid(tri, 1., (R, owner))
    monkeypatch.setattr(surfacing, "_probe_block_size", lambda size: 2)
    with patch.object(brep, "_reps", wraps=brep._reps) as sample:
        grid = closestjit.Grid(tri, 1.)
    assert max(len(call.args[0]) for call in sample.call_args_list) == 3
    ijk = np.minimum(np.floor(R - grid.lo).astype(int), grid.dims - 1)
    cell = np.ravel_multi_index(ijk.T, grid.dims)
    keys = np.unique(cell * len(tri) + owner)
    np.testing.assert_array_equal(grid.items, keys % len(tri))
    np.testing.assert_array_equal(np.diff(grid.start), np.bincount(keys // len(tri), minlength=grid.start.size - 1))
    P = np.array([[.05, .05, .1], [1.1, 1.2, .8], [0, 2, 2.1], [7, 3, .1], [16, 5, -4]])
    for rings in (1, 64):
        q, ids, done = grid.closest(P, max_ring=rings)
        ref, expected, exact = whole.closest(P, max_ring=rings)
        np.testing.assert_array_equal(done, exact)
        np.testing.assert_array_equal(ids, expected)
        np.testing.assert_array_equal(q[done], ref[done])
        assert done[0] and ids[0] == 0
        assert done[-1] == (rings == 64)


def test_closest_grid_sizes_from_unpadded_corner_extents():
    from loadpath import closestjit

    # The box has exactly 4 million cubic mm. Adding the origin
    # margin before sizing would enlarge the cells and change filings.
    tri = np.array([[[.125, 0., 0.], [0., .25, 0.], [0., 0., 0.]],
                    [[100., 200., 200.], [99.75, 200., 200.], [100., 199.75, 200.]]])
    grid = closestjit.Grid(tri, .25, adapt_cell=True)
    assert grid.cell == 1.
    np.testing.assert_array_equal(grid.dims, [101, 201, 201])
    np.testing.assert_array_equal(grid.items, [0, 1])


def test_closest_grid_preserves_requested_spacing_on_a_flat_mesh():
    from loadpath import closestjit

    tri = np.array([[[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]]], np.float32)
    grid = closestjit.Grid(tri, .25, adapt_cell=True)
    assert grid.cell == .25
    np.testing.assert_array_equal(grid.lo, tri.min(axis=(0, 1)) - 1e-9)
    np.testing.assert_array_equal(grid.dims, [4, 4, 1])
    assert np.all(grid.bounds[:, :3] <= tri.min(axis=1))
    assert np.all(grid.bounds[:, 3:] >= tri.max(axis=1))


def test_closest_grid_clamps_a_centroid_rounded_below_the_first_cell():
    from loadpath import closestjit

    # The three identical x coordinates average to one spacing below x.
    # At this translation subtracting 1e-9 leaves the grid origin at x.
    base = 1.5 * 2.**30
    x = base + 6 * np.spacing(base)
    tri = np.array([[[x, 0., 0.], [x, .25, 0.], [x, 0., .25]]])
    grid = closestjit.Grid(tri, 1.)
    np.testing.assert_array_equal(grid.start, [0, 1])
    q, ids, done = grid.closest(np.array([[x + .125, .0625, .0625]]))
    assert done[0] and ids[0] == 0
    np.testing.assert_array_equal(q[0], [x, .0625, .0625])


def test_closest_grid_compacts_only_after_splitting_wide_keys():
    from loadpath import closestjit

    # A sparse set of representatives can have a large face ID but
    # only three entries. Both encodings exceed 32 bits in cell 2.
    limit = np.iinfo(np.int32).max
    for last, dtype in [(limit, np.int32), (limit + 1, np.int64)]:
        faces = last + 1
        keys = np.array([last, 2*faces, 2*faces + last], np.int64)
        start, items = closestjit._cell_index(keys, 4, faces)
        assert start.dtype == items.dtype == dtype
        np.testing.assert_array_equal(start, [0, 1, 1, 3, 3])
        np.testing.assert_array_equal(items, [last, 0, last])


def test_closest_grid_compacts_adjacent_keys_before_sorting():
    from loadpath import closestjit

    # The first key is zero. The two cells for face zero differ
    # by 2**32 in the packed key, and a run can recur after a gap.
    faces = 2**32
    points = np.zeros((8, 3))
    points[2:5, 2] = 1.
    owner = np.array([0, 0, 0, 0, faces - 1, 0, 0, 0], np.int64)
    for size, expected in [(0, []), (1, [0]), (8, [0, faces, 2*faces - 1, 0])]:
        keys = closestjit._cell_key_runs(points[:size], owner[:size], 0, np.zeros(3),
                                         1., np.array([1, 1, 2]), faces)
        np.testing.assert_array_equal(keys, expected)
        keys.sort(kind="stable")
        compact = closestjit._unique_runs(keys)
        np.testing.assert_array_equal(compact, sorted(set(expected)))
        assert not np.shares_memory(keys, compact)


def test_closest_grid_keeps_sorted_unique_faces_with_shuffled_representatives():
    from loadpath import closestjit

    # Two occupied cells with a gap. Repeated owners in a cell need
    # not be adjacent, and a single face can occur in both cells.
    tri = np.tile([[0., 0., 0.], [2.5, 0., 0.], [0., .25, 0.]], (4, 1, 1))
    points = np.array([[x, 0., 0.] for x in [2., 2., 0., 0., 2., 0., 2., 0., 2.]])
    owner = np.array([3, 3, 2, 0, 1, 2, 3, 0, 0])
    grid = closestjit.Grid(tri, 1., (points, owner))
    assert grid.start.dtype == grid.items.dtype == np.int32
    np.testing.assert_array_equal(grid.start, [0, 2, 2, 5])
    np.testing.assert_array_equal(grid.items, [0, 2, 0, 1, 3])


def test_closest_grid_keeps_roundoff_at_the_next_ring_in_play():
    from loadpath import closestjit

    # The anchor puts the grid origin at -16. The query falls just
    # below cell 16, but the thin face's centroid rounds into cell 17.
    # Even a strict comparison with half a cell can stop too early.
    eps = np.finfo(float).eps
    p, tip, h = -5*eps, .5 - 8*eps, 2.**-20
    P = np.array([[p, 0., 0.]])
    for k, winner in [(0, 0), (2, 1), (4, 1)]:
        # The point is closer, tied, then farther. Only on an exact
        # distance tie should the usable normal break the tie.
        x = -.5 - k*eps
        tri = np.array([[[x, 0., 0.]] * 3,
                        [[tip, 0., 0.], [tip + .75, -h, 0.], [tip + .75, h, 0.]],
                        [[-16. + 1e-9, 0., 0.]] * 3])
        grid = closestjit.Grid(tri, 1.)
        q, ids, done = grid.closest(P, max_ring=1)
        if done[0]:
            assert ids[0] == winner
        q, ids, done = grid.closest(P)
        assert done[0] and ids[0] == winner
        np.testing.assert_array_equal(q[0], tri[winner, 0])


def test_closest_grid_certifies_a_clipped_search_above_a_plane():
    from loadpath import closestjit

    # Along the normal every triangle is 16 cells away. The unseen
    # cells must *also* move sideways. The central foot is unique.
    wall = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    tri = np.stack([wall, wall - [20., 0., 0.], wall + [20., 0., 0.]])
    P = np.array([[.25, .25, -16.], [.25, .25, 16.]])
    for origin in (0., 2.**36):
        grid = closestjit.Grid(tri + origin, 1.)
        q, ids, done = grid.closest(P + origin, max_ring=1)
        assert done.all()
        np.testing.assert_array_equal(ids, 0)
        np.testing.assert_array_equal(q - origin, [[.25, .25, 0.]] * 2)


def test_closest_bounds_keep_rounded_edge_points_and_first_cell_ties():
    from loadpath import closestjit

    # The second edge reconstructs x as 1 + (b - 1) = 0. Its computed
    # foot wins, though x lies just outside the triangle's exact box.
    b = 2.**-55
    P = np.array([[0., -.75*b, 0.]])
    tri = np.array([[[0., -.75*b, .875*b], [1., -.75*b, .875*b], [0., 1., .875*b]],
                    [[1., -2., 0.], [b, 0., 0.], [1., 0., 0.]]])
    grid = closestjit.Grid(tri, 4.)
    q, ids, done = grid.closest(P)
    ref, expected = closestjit.closest_k(P, tri, np.array([[0, 1]]))
    assert done[0] and ids[0] == expected[0] == 1
    np.testing.assert_array_equal(q, ref)

    # The long triangle's first filing is far from the query. Its later
    # filing shares a cell with face 1, which would win if we skipped it.
    def small(x):
        return [[x, 1.9375, 0.], [x, 1.96875, 0.], [x, 1.9375, .03125]]

    tri = np.array([small(1.8125), small(2.), [[2., 0., 0.], [2., 2., 0.], [2., 2., .125]],
                    [[0., 0., 0.], [.1, 0., 0.], [0., .1, 0.]]])
    grid = closestjit.Grid(tri, 1.)
    P = np.array([[1.9375, 1.9375, 0.]])
    for radius, face in [(0, 0), (1, 2)]:
        q, ids, done = grid.closest(P, max_ring=radius)
        assert done[0] == (radius == 1) and ids[0] == face
        np.testing.assert_array_equal(q[0], tri[face, 0] if radius == 0 else [2., 1.9375, 0.])


def test_closest_bounds_round_outward_on_either_side_of_a_float32_value():
    from loadpath import closestjit

    # Rounding both planes to x=1 would reject the second, exact hit.
    wall = np.array([[0., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    for x, delta in [(1. - 2.**-26, [2.**-28, 0., 0.]),
                     (1. + 2.**-26, [2.**-28, 0., 0.]),
                     (2.**130, [0., .125, 0.])]:  # beyond the stored bounds' range
        P = np.array([[x, 0., 0.]])
        tri = np.stack([wall + P + delta, wall + P])
        with np.errstate(over="raise"):
            grid = closestjit.Grid(tri, 4.)
            q, ids, done = grid.closest(P)
        assert grid.bounds.dtype == np.float32
        assert np.all(grid.bounds[:, :3] <= tri.min(axis=1))
        assert np.all(grid.bounds[:, 3:] >= tri.max(axis=1))
        assert done[0] and ids[0] == 1
        np.testing.assert_array_equal(q, P)


def test_heights_between_a_rays_hits(monkeypatch):
    """The compiled pairing of a ray's hits is the plain one: hits a hair apart are one, an odd last one is dropped."""
    rng = np.random.default_rng(0)
    n = rng.integers(0, 7, 200)
    ends = np.cumsum(n)
    zs = np.concatenate([np.sort(np.round(rng.random(k), 1) + 1e-8 * rng.integers(0, 2, k)) for k in n])
    zc = (np.arange(21) + 0.5) / 20 - 0.025
    got = meshops.between_hits(zs, ends - n, ends, zc, 1e-7)
    assert got.any() and not got.all()
    monkeypatch.setenv("LOADPATH_MESHOPS", "numpy")
    assert np.array_equal(got, meshops.between_hits(zs, ends - n, ends, zc, 1e-7))
