# ci-group: study
"""One drawn plane comes out as one plane (issue #221): the reading, on surfaces whose answer is known."""
import numpy as np
import pytest
import trimesh

from loadpath.flatfaces import flat_faces


def _slab(z, size=(40.0, 30.0), n=(161, 121)):
    """A closed block 5 mm thick whose top is the height z(x, y)."""
    x, y = np.meshgrid(np.linspace(0, size[0], n[0]), np.linspace(0, size[1], n[1]), indexing="ij")
    k = np.arange(x.size).reshape(x.shape)
    a, b, c, d = k[:-1, :-1].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel(), k[:-1, 1:].ravel()
    top = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    ring = np.r_[k[:, 0], k[-1, 1:], k[-2::-1, -1], k[0, -2:0:-1]]
    nxt, m = np.roll(ring, -1), x.size
    side = np.r_[np.c_[ring, ring + m, nxt], np.c_[nxt, ring + m, nxt + m]]
    V = np.r_[np.c_[x.ravel(), y.ravel(), z(x, y).ravel()], np.c_[x.ravel(), y.ravel(), np.full(m, -5.0)]]
    mesh = trimesh.Trimesh(V, np.r_[top, top[:, ::-1] + m, side], process=False)
    assert mesh.is_watertight and mesh.volume > 0
    return mesh


def _top(mesh):
    return [f for f in flat_faces(mesh)["flats"] if f["normal"][2] > 0.9]


def test_plane_seeds_rescore_a_partly_claimed_bin_in_facet_order():
    from loadpath.flatfaces import _seeds

    # Removing the large facet at height 1 leaves two 50s, tied with
    # height 2. Subtracting from the rounded bin weight would leave 96.
    area = np.array([100., 2.**54, 50., 110., 2.**55, 50., 99.])
    centres = np.zeros((len(area), 3))
    centres[:, 2] = [2, 1, 1, 3, 0, 1, 4]
    free = np.ones(len(area), bool)
    seeds = _seeds(np.tile([0., 0., 1.], (len(area), 1)), area, centres, free, 5.)
    assert next(seeds).tolist() == [4]
    free[[4, 1]] = False
    rest = []
    for k in seeds:
        rest.append(k.tolist())
        free[k] = False
    assert rest == [[3], [2, 5], [0], [6]]


def test_plane_seeds_recheck_claimed_blocks_and_sum_small_facets_at_the_limit():
    from loadpath.flatfaces import LEAST, _seeds

    # Each of the first two planes supplies four quarter shares. The
    # last plane needs the exact sum even when its bin is still queued.
    normals = np.tile([0., 0., 1.], (32, 1))
    centres = np.zeros_like(normals)
    centres[:, 2] = np.arange(32) // 8
    for shortfall in (0., np.spacing(LEAST)):
        area = np.zeros(32)
        area[:4] = area[8:12] = LEAST / 4
        area[16:24] = LEAST / 8
        area[16] -= shortfall
        free = area > 0
        found = []
        for group in _seeds(normals, area, centres, free, 4.):
            found.append(group.tolist())
            free[group] = False
        expected = [list(range(4)), list(range(8, 12))]
        if not shortfall:
            expected.append(list(range(16, 24)))
        assert found == expected


def test_indexed_flat_candidates_keep_strict_angle_and_band_tests():
    from loadpath.flatfaces import BAND, TILT, _plane_index

    # Interleave both sides of each threshold across several tree levels.
    cos = np.cos(np.radians(TILT))
    near = lambda v: [np.nextafter(v, -np.inf), v, np.nextafter(v, np.inf)]
    distance, dot, x = np.meshgrid(near(BAND) + near(-BAND), near(cos), np.arange(24.))
    n = np.array([0., 0., 1.])
    normals = np.c_[np.sqrt(1 - dot.ravel()**2), np.zeros(x.size), dot.ravel()]
    points = np.c_[x.ravel(), np.zeros(x.size), distance.ravel()]
    triangles = np.repeat(points[:, None, :], 3, axis=1)
    candidates = _plane_index(triangles, normals, points, 25.)
    free = np.arange(x.size) % 5 != 0
    ids = candidates(free, np.zeros(3), n, cos)
    got = ids[np.abs(triangles[ids] @ n).max(1) < BAND]
    expected = np.flatnonzero(free & (normals @ n > cos) & (np.abs(points[:, 2]) < BAND))
    assert len(expected) and np.array_equal(got, expected)


def test_deep_plane_index_culls_mixed_leaves_without_losing_band_neighbours():
    from loadpath.flatfaces import BAND, TILT, _plane_index, _plane_kernel

    # An incomplete final block at every depth. Consecutive vertices
    # alternate between the plane, its band limits and beyond the band.
    i = np.arange(16**4 + 1)
    c = np.array([1.2e6, -1.6e6, 0.])
    n = np.array([0.6, -0.8, 0.])
    heights = np.resize([0., -BAND, 2*BAND, BAND, -2*BAND], len(i))
    p = c + heights[:, None]*n
    p[:, 2] = i
    triangles = np.repeat(p[:, None, :], 3, axis=1)
    triangles[::7, 2] += 2*BAND*n  # The last vertex still decides.
    normals = np.tile(n, (len(i), 1))
    free = i % 3 != 0
    cos = np.cos(np.radians(TILT))
    select = _plane_index(triangles, normals, p, np.abs(triangles).max() + 1.)
    ids = select(free, c, n, cos)
    if _plane_kernel() is not None:
        assert np.all(np.abs(heights[ids]) <= BAND)
    inside = np.abs((triangles - c) @ n).max(1) < BAND
    assert np.array_equal(ids[inside[ids]], np.flatnonzero(free & (normals @ n > cos) & inside))


def test_plane_components_keep_area_ties_and_forget_the_previous_bridge():
    from loadpath.flatfaces import _component_kernel, _sparse_labels

    # Two interleaved strips joined only through facet 4, plus an island.
    # The rows include the same self padding as a mesh with open edges.
    beside = np.array([[2, 0], [3, 1], [0, 4], [1, 4], [2, 3], [5, 5]])
    at = np.full(len(beside), -1)
    all_ids = np.arange(len(beside))
    split = np.array([0, 1, 2, 3, 5])
    for label in (_sparse_labels, _component_kernel()):
        if label is None:
            continue
        assert label(all_ids, beside, at).tolist() == [0, 0, 0, 0, 0, 1]
        lab = label(split, beside, at)
        assert lab.tolist() == [0, 1, 0, 1, 2]
        areas = np.bincount(lab, [2., 3., 4., 3., 5.])
        assert split[lab == areas.argmax()].tolist() == [0, 2]
        assert (at == -1).all()


def test_a_step_face_must_have_strictly_more_than_nine_tenths_in_the_area():
    # Two separated patches of one STEP face split its area 90/10.
    # Only the independent 100 mm² face contributes a reading.
    verts = [[x, y, z] for z, width in enumerate([9., 1., 10.])
             for x, y in [(0., 0.), (width, 0.), (width, 10.), (0., 10.)]]
    faces = np.vstack([np.array([[0, 1, 2], [0, 2, 3]]) + i for i in (0, 4, 8)])
    mesh = trimesh.Trimesh(verts, faces, process=False)
    mesh.metadata["brepFace"] = np.array([0, 0, 0, 0, 1, 1])
    row, = flat_faces(mesh)["flats"]
    assert row["at"][2] == 2. and row["area"] == 100. and row["pieces"] == 1


def test_local_steps_match_direct_plane_fits_with_full_and_sparse_neighbourhoods():
    from loadpath.flatfaces import NEAR, PITCH, _local

    # One dense cluster reaches the neighbour cap. A separate sparse
    # cluster leaves missing neighbours even in the last partial batch.
    rng = np.random.default_rng(221)
    limit = int(5 * (NEAR / PITCH) ** 2)
    uv = np.vstack([rng.uniform(0, NEAR / 2, (limit + 8, 2)),
                    rng.uniform(3 * NEAR, 4 * NEAR, (13, 2))])
    readings = np.column_stack((uv, 0.01 * np.sin(uv[:, 0] * 4) + 0.2 * uv[:, 1]))
    expected = []
    for point in readings:
        delta = readings - point
        distance = np.linalg.norm(delta[:, :2], axis=1)
        order = np.argsort(distance)[:limit]
        near = delta[order[distance[order] < NEAR]]
        X = np.column_stack((np.ones(len(near)), near[:, :2]))
        fit = np.linalg.solve(X.T @ X + 1e-9 * np.eye(3), X.T @ near[:, 2])
        expected.append(np.ptp(near[:, 2] - X @ fit))
    np.testing.assert_allclose(_local(readings, chunk=17), expected, rtol=1e-11, atol=1e-14)


def test_a_flat_top_is_one_plane():
    rep = flat_faces(_slab(lambda x, y: 0 * x))
    assert rep["ok"] and rep["flatArea"] == pytest.approx(2 * 40 * 30 + 2 * 5 * (40 + 30), rel=1e-3)
    assert all(f["pieces"] == 1 and f["flatness"] < 1e-6 for f in rep["flats"])


def test_two_levels_joined_by_a_ramp_are_a_patchwork():
    # the face of issue #221: 0.2 mm low away from the held end, a 2 mm ramp between
    rep = flat_faces(_slab(lambda x, y: -0.2 * np.clip((x - 18.0) / 2.0, 0, 1)))
    assert not rep["ok"]
    w = rep["worst"]
    assert w["normal"][2] > 0.99 and w["area"] == pytest.approx(1200, rel=0.01)
    assert w["flatness"] == pytest.approx(0.2, abs=0.02) and w["step"] > 0.05 and abs(w["stepAt"][0] - 19.0) < 3.0


def test_ripples_of_two_hundredths_are_found():
    top, = _top(_slab(lambda x, y: 0.01 * np.sin(1.5 * x)))
    assert not top["ok"] and top["step"] == pytest.approx(0.02, abs=0.006) and top["flatness"] == pytest.approx(0.02, abs=0.002)


def test_a_crown_is_not_a_patchwork_nor_is_a_shallow_taper():
    crown = _top(_slab(lambda x, y: -((x - 20) ** 2 + (y - 15) ** 2) / 6000.0))
    assert crown and crown[0]["ok"] and crown[0]["flatness"] > 0.05
    taper = _top(_slab(lambda x, y: -np.tan(np.radians(1.5)) * np.maximum(x - 30.0, 0)))
    assert taper and all(f["ok"] for f in taper)


def test_a_drawn_recess_and_a_rounded_rim_are_left_alone():
    recess = _slab(lambda x, y: np.where((np.abs(x - 20) < 8) & (np.abs(y - 15) < 6), -0.3, 0.0), n=(401, 61))
    assert all(f["ok"] for f in _top(recess))

    def rim(x, y, r=6.0):
        d = np.minimum(np.minimum(x, 40 - x), np.minimum(y, 30 - y))
        t = np.clip(r - d - 4.0, 0, None)                # the last 2 mm fall away on a 6 mm radius
        return np.sqrt(r * r - t * t) - r
    top, = _top(_slab(rim))
    assert top["ok"] and top["flatness"] < 0.01


def test_a_flat_face_stays_one_plane_through_decimation():
    """STEP export's decimation left a sixth of a flat face's vertices a micron off it, and one face became 183 (issue #221)."""
    from loadpath.step import _decimate, _on_float32, _on_its_planes

    def z(x, y):
        return 3.0 * np.exp(-((x - 30) ** 2 + (y - 15) ** 2) / 20.0) * ((x - 30) ** 2 + (y - 15) ** 2 < 64)
    full = _on_float32(_slab(z))
    coarse = _decimate(full, 4000)
    out = _on_its_planes(full, coarse)
    assert len(out.faces) == len(coarse.faces) < len(full.faces) and out.is_watertight
    near = np.abs(np.asarray(coarse.vertices)[:, 2]) < 1e-3
    assert np.abs(np.asarray(out.vertices)[near, 2]).max() < 1e-9
    assert np.abs(np.asarray(out.vertices) - np.asarray(coarse.vertices)).max() < 2e-3


def test_free_edges_say_where_a_merge_tore_the_shell():
    """What `step._unify` keeps as built before it merges the rest: a bore's sliver used to leave every flat of the part in facets."""
    pytest.importorskip("OCP")
    from OCP.BRep import BRep_Builder
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS_Compound

    from loadpath.step import _free_edges

    box = BRepPrimAPI_MakeBox(4.0, 5.0, 6.0).Shape()
    assert _free_edges(box) == [] and _free_edges(BRepPrimAPI_MakeCylinder(2.0, 5.0).Shape()) == []
    b, torn = BRep_Builder(), TopoDS_Compound()
    b.MakeCompound(torn)
    ex = TopExp_Explorer(box, TopAbs_FACE)
    ex.Next()                                        # all but one face
    while ex.More():
        b.Add(torn, ex.Current())
        ex.Next()
    assert len(_free_edges(torn)) == 4


def test_a_folded_needle_in_a_flat_is_laid_flat_again():
    """One needle turned over in a face, its tip a micron past its own far side, kept OpenCascade from joining any of the face."""
    pytest.importorskip("OCP")
    from loadpath.step import _unfolded_flats

    box = trimesh.creation.box([10.0, 10.0, 2.0])
    top = np.flatnonzero(box.face_normals[:, 2] > 0.5)
    a, b = np.intersect1d(*box.faces[top])                   # the top's diagonal
    c, d = (int(np.setdiff1d(box.faces[t], [a, b])[0]) for t in top)
    A, B, C = (np.asarray(box.vertices[i]) for i in (a, b, c))
    past = 0.5 * (A + B) - 1e-6 * (C - 0.5 * (A + B))        # a rim's vertex, moved over the diagonal
    e, F = len(box.vertices), np.array(box.faces).tolist()
    out = []
    for t in top:
        f = F[t]
        if c in f:
            i = f.index(c)
            p, q = f[(i + 1) % 3], f[(i + 2) % 3]
            out += [[c, p, e], [c, e, q], [p, q, e]]         # the last one is folded
        else:
            out.append(f)
    keep = [f for i, f in enumerate(F) if i not in set(top.tolist())]
    m = trimesh.Trimesh(np.vstack([box.vertices, past]), keep + out, process=False)
    assert m.is_watertight and (m.face_normals[len(keep):, 2] < -0.5).sum() == 1
    got = _unfolded_flats(m)
    assert got.is_watertight and (got.face_normals[len(keep):, 2] > 0.5).all()
    assert np.array_equal(got.vertices, m.vertices) and _unfolded_flats(box) is box
