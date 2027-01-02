# ci-group: resurface
"""Smooth STEP patches meet in one tangent plane, and the layout stays on its own side of a wall."""
import numpy as np
import trimesh

from loadpath import gpatch


def _joints(solid):
    from loadpath.surfacequality import edge_continuity

    return np.array([r["G1"] for r in edge_continuity(solid, 8)[0]])


def test_patches_meet_in_one_tangent_plane():
    from loadpath.brep import smooth_brep

    m = trimesh.creation.icosphere(subdivisions=4, radius=10.0)
    m.vertices *= [1.6, 1.0, 0.6]
    solid, rep = smooth_brep(m, None, 150)
    g = _joints(solid)
    # classa's limit for a tangent joint is 0.1 degrees; patches that only
    # share their sides (order 3) meet at up to several
    assert np.percentile(g, 95) < 0.1, np.percentile(g, [50, 95, 100])
    old = _joints(smooth_brep(m, None, 150, order=3)[0])
    assert np.median(g) < 0.05 * np.median(old)


def test_a_corner_gets_one_curvature():
    # curves over a paraboloid: the form at the node is its own
    a, b, c = 0.3, 0.1, -0.2
    z = lambda p: 0.5 * (a * p[..., 0] ** 2 + 2 * b * p[..., 0] * p[..., 1] + c * p[..., 1] ** 2)
    n = lambda p: gpatch.unit(np.stack([-(a * p[..., 0] + b * p[..., 1]), -(b * p[..., 0] + c * p[..., 1]),
                                        np.ones(p.shape[:-1])], axis=-1))
    th = np.radians([10, 100, 200, 310])
    xy = np.linspace(0, 1, 17)[None, :, None] * np.stack([np.cos(th), np.sin(th)], axis=1)[:, None]
    P = np.concatenate([xy, z(xy)[..., None]], axis=2)
    N = n(xy)
    C = gpatch.net_curves(P, N[:, 0], N[:, -1])
    W = gpatch.corner_shape(np.array([[0, -1]] * 4), np.array([[0.0, 0, 1]]), C, N)
    # W maps a direction to how the normal turns against it: the surface's
    # second derivatives, where the normal points up
    assert np.allclose(W[0][:2, :2], [[a, b], [b, c]], atol=0.01)


def test_a_short_curve_does_not_snake_after_the_meshs_noise(monkeypatch):
    # a 1 mm side on a 30 mm round, its points 5 um off: fitted to them alone
    # its tangent turned a right angle and back, where the round turns 2 degrees
    t = np.linspace(0, 1, 17)
    P = np.stack([t, np.zeros(17), -t ** 2 / 60], axis=1)[None].repeat(20, axis=0)
    P[:, 1:-1] += np.random.default_rng(0).normal(0, 0.005, (20, 15, 3))
    n = gpatch.unit(np.array([[0, 0, 1.0], [1 / 30, 0, 1.0]]))

    def turn():
        T = gpatch.unit(np.diff(gpatch.net_curves(P, np.tile(n[0], (20, 1)), np.tile(n[1], (20, 1))), axis=1))
        return np.median(np.degrees(np.arccos(np.clip((T[:, 1:] * T[:, :-1]).sum(axis=2), -1, 1))).sum(axis=1))

    calm = turn()
    monkeypatch.setattr(gpatch, "STRAIGHT", 0.0)
    assert calm < turn() / 3


def test_normals_read_off_the_vertices_are_the_surfaces_own():
    # uneven triangles on a torus: the facets round a vertex lean to their longer side
    rng = np.random.default_rng(0)
    m = trimesh.creation.torus(10, 3, major_sections=60, minor_sections=30)
    V, F = np.asarray(m.vertices), np.asarray(m.faces)
    u = np.arctan2(V[:, 1], V[:, 0]) + rng.normal(0, 0.02, len(V))
    v = np.arctan2(V[:, 2], np.hypot(V[:, 0], V[:, 1]) - 10) + rng.normal(0, 0.04, len(V))
    n = np.stack([np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)], axis=1)
    V = 3 * n + 10 * np.stack([np.cos(u), np.sin(u), 0 * u], axis=1)
    off = [np.percentile(np.degrees(np.arccos(np.clip((f(V, F, np.zeros(len(F), int)) * n[F]).sum(axis=2), -1, 1))), 90)
           for f in (gpatch.corner_normals, gpatch.surface_normals)]
    assert off[1] < off[0] / 4, off


def test_bending_a_curves_ends_keeps_its_middle_on_the_surface():
    # curves from a node of a paraboloid whose normals, sampled along them, are a degree or so off: the one curvature
    # all of them take at the node is read off their points too
    rng = np.random.default_rng(0)
    z = lambda p: -0.5 * (0.15 * p[..., 0] ** 2 - 0.05 * p[..., 1] ** 2)
    th = np.radians(np.arange(0, 360, 60))
    xy = np.linspace(0, 2, 17)[None, :, None] * np.stack([np.cos(th), np.sin(th)], axis=1)[:, None]
    P = np.concatenate([xy, z(xy)[..., None]], axis=2)
    N = gpatch.unit(np.stack([0.15 * xy[..., 0], -0.05 * xy[..., 1], np.ones(xy.shape[:-1])], axis=-1))
    C = gpatch.net_curves(P, N[:, 0], N[:, -1])
    node, n = np.stack([np.zeros(6, int), np.arange(1, 7)], axis=1), np.concatenate([N[:1, 0], N[:, -1]])
    noisy = gpatch.unit(N + rng.normal(0, 0.02, N.shape))
    noisy[:, 0], noisy[:, -1] = N[:, 0], N[:, -1]
    off = []
    for points in (None, P):
        S, _ = gpatch.settle(C, node, n, gpatch.corner_shape(node, n, C, noisy, points=points))
        off.append(np.abs(np.einsum("ni,mik->mnk", gpatch.bern(np.linspace(0, 1, 17)), S) - P).max())
    assert off[1] < 0.002 and off[1] < off[0] / 2, off


def test_every_triangle_that_can_have_a_partner_gets_one():
    # taking the best pair that is left strands 0 and 5 at the ends of a strip, and a search that forgets a ring of
    # five can be turned round misses the last pair of the second
    from loadpath.brep import _matched

    strip = [(1, 2), (3, 4), (0, 1), (2, 3), (4, 5)]
    assert sorted(_matched(strip)) == [(0, 1), (2, 3), (4, 5)]
    ring = [(1, 2), (3, 4), (0, 1), (0, 4), (2, 3), (2, 5), (0, 6), (6, 7)]
    assert len(_matched(ring)) == 4
    sphere = trimesh.creation.icosphere(3)
    got = _matched([tuple(e) for e in sphere.face_adjacency.tolist()])
    assert len(got) == len(sphere.faces) / 2 == len({x for p in got for x in p}) / 2


def test_a_triangles_sheet_takes_after_its_sides_not_the_facets():
    # a triangle 1 mm across on a round of 5 mm, its inside read off by 0.005 mm as facets are
    rng = np.random.default_rng(0)
    ball = lambda p: 5 * gpatch.unit(p)
    c = ball(np.array([[0.5, 0, 5], [-0.4, 0.5, 5], [-0.3, -0.5, 5.0]]))
    t = np.linspace(0, 1, 13)[:, None]
    P = np.stack([ball(c[i] * (1 - t) + c[i - 1] * t) for i in range(3)])
    inside = ball(rng.dirichlet(np.ones(3), 39) @ c)
    sheet = gpatch.Sheet(P, gpatch.unit(P[:, ::3]), inside * (1 + 0.001 * rng.uniform(-1, 1, (39, 1))), np.array([0, 0, 1.0]), 0.03)
    assert sheet.ok
    q = sheet.onto(inside)
    assert np.abs(np.linalg.norm(q, axis=1) - 5).max() < 0.001
    assert np.degrees(np.arccos((sheet.normal(q) * gpatch.unit(q)).sum(axis=1))).max() < 0.3
    P[0, 6] *= 1.02                                     # a side with a 0.1 mm spike in it is on no such sheet
    assert not gpatch.Sheet(P, gpatch.unit(P[:, ::3]), inside, np.array([0, 0, 1.0]), 0.03).ok


def test_short_edges_that_may_not_go_do_not_hold_up_the_rest():
    # a disc's rounded-off rim: a 0.2 mm strip beside each flat, whose edges are the shortest and mostly stay
    from loadpath import brep

    prof = [(0, 2), (2, 2), (5, 2), (8, 2), (11, 2), (11.8, 2), *[(12, z) for z in np.arange(2, -2.01, -0.25)], (11.8, -2), (11, -2), (8, -2), (5, -2), (2, -2), (0, -2)]
    m = trimesh.creation.revolve(np.array(prof[::-1], float), sections=400)
    c = m.triangles_center
    lab = np.where((abs(c[:, 2]) > 1.999) & (np.hypot(c[:, 0], c[:, 1]) < 11.8), np.where(c[:, 2] > 0, 0, 1), 2)
    *_, lb = brep.coarsen(m, lab, 100, O=2)
    assert (lb == 2).sum() < 1500                       # 2,130 while they did


def test_a_triangle_reaching_over_the_next_region_is_counted():
    from loadpath import brep

    m = trimesh.creation.box((10, 10, 2)).subdivide_to_size(0.5)
    c = m.triangles_center
    lab = np.where((c[:, 2] > 0.99) & (c[:, 1] < 4), 0, 1)           # the last mm along one side is the strip
    T = np.array([[[-4, 4.1, 1], [4, 4.1, 1], [0, 4.9, 1]], [[-4, 4.1, 1], [4, 4.1, 1], [0, 2, 1.0]]])
    assert brep._beside(m, lab, T, np.ones(2, int)).tolist() == [0, 4]


def test_the_layout_does_not_cut_through_a_thin_plate():
    from loadpath.brep import _across, coarsen

    # a 2 mm plate with round edges: a triangle from face to face is as good
    # as flat on the rim, and as far off it as the plate is half thick
    x, y, z = np.meshgrid(*(np.arange(-w, w + 0.4, 0.4) for w in (14, 9, 2.4)), indexing="ij")
    r = np.sqrt(np.maximum(np.abs(x) - 11, 0) ** 2 + np.maximum(np.abs(y) - 6, 0) ** 2 + z ** 2)
    from skimage.measure import marching_cubes

    v, f, _, _ = marching_cubes(r, 1.25)
    m = trimesh.Trimesh(v * 0.4 - [14, 9, 2.4], f)
    if m.volume < 0:
        m.invert()
    CV, _, F, _ = coarsen(m, np.zeros(len(m.faces), int), 200)
    assert len(F) < 0.2 * len(m.faces)
    assert (_across(m, CV[F]) > 1.05).sum() == 0


def test_a_part_exact_all_over_is_not_sent_back_to_facets(tmp_path):
    """A box round a sealed sphere has no edge between two free patches. The net of them was empty, the smooth export
    stopped on that, and facets were written."""
    from loadpath.fields import FieldGraph
    from loadpath.step import export_step

    g = FieldGraph({"nodes": {
        "box": {"op": "shape", "shape": {"type": "box", "min": [-4, -4, -4], "max": [4, 4, 4]}},
        "hole": {"op": "shape", "shape": {"type": "sphere", "center": [0, 0, 0], "r": 1.6}},
        "part": {"op": "subtract", "inputs": ["box", "hole"]}}, "output": "part", "mesh": {"pitch": 0.6}})
    rep = export_step(g.mesh(), str(tmp_path / "part.step"), surface="smooth", patches=200)
    assert rep["valid"] and not [n for n in rep["decimated"] if "warning" in n], rep["decimated"]
    assert abs(rep["volume"] - (512.0 - 4.0 / 3.0 * np.pi * 1.6**3)) < 0.1


def test_a_seam_between_a_flat_and_a_round_gets_as_coarse_as_the_round():
    from loadpath import brep

    # a dome on its flat: held to the nearest face of any region, the sides along the rim leaned 90 degrees off "the
    # surface" and stayed as short as the mesh's own
    m = trimesh.creation.icosphere(subdivisions=4, radius=10.0).slice_plane([0, 0, 0], [0, 0, 1], cap=True)
    flat = m.triangles_center[:, 2] < 1e-9
    W, _, F, lb = brep.coarsen(m, np.where(flat, 0, 1), 60, O=1)
    E, _, f0, f1 = brep._edge_faces(F)
    seam = E[lb[f0] != lb[f1]]
    assert len(seam) < 25 and (lb == 1).sum() < 80, (len(seam), (lb == 1).sum())     # 13 and 59; 69 and 281 when they did
