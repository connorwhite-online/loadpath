"""
Organic surfacing (loadpath/subd.py): a quad cage's Catmull-Clark surface
fitted to a mesh and written as smooth patches in one closed STEP solid.
Needs the `surface` extra. About a minute.

Run: `python3 tests/test_subd.py`.
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import trimesh  # noqa: E402

from loadpath import subd  # noqa: E402


def _torus_cage(R=30.0, r=10.0, nu=24, nv=12):
    U, V = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    u, v = 2 * np.pi * U / nu, 2 * np.pi * V / nv
    P = np.stack([(R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v)], -1).reshape(-1, 3)
    idx = lambda i, j: (i % nu) * nv + (j % nv)  # noqa: E731
    Q = np.array([[idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)] for i in range(nu) for j in range(nv)])
    return subd.Cage(P, Q)


def test_regular_cage_gives_exact_c2_patches():
    """All-regular cage: every patch is the limit surface itself (bicubic),
    and neighbours meet with the same normal; the exact limit normals
    agree with the patches'."""
    cage = _torus_cage()
    H = subd.Hierarchy(cage, 3)
    bs, lay = subd.patches(H, cage.V)
    q = subd.patch_quality(H, cage.V, bs, lay)
    assert q["patchToLimit"]["max"] < 1e-9, q
    assert q["edgeAngle"]["max"] < 1e-4, q
    N = subd.grid_normals(H, cage.V)
    t = np.arange(9) / 8
    n0 = subd._patch_normals(bs[0], np.repeat(t, 9), np.tile(t, 9)).reshape(9, 9, 3)
    assert np.abs(np.einsum("ijk,ijk->ij", n0, N[0]) - 1).max() < 1e-9


def test_bending_goes_where_there_is_tolerance_to_spare():
    """A noisy torus with one ridge about as narrow as a cage edge. One weight
    for the whole part stops at the ridge and leaves the control points
    alternating everywhere else; placed point by point they lie down, and the
    fit at the ridge is the one the single weight left."""
    cage = _torus_cage(nu=48, nv=16)
    fine = _torus_cage(nu=480, nv=160)
    u, v = np.arctan2(fine.V[:, 1], fine.V[:, 0]), np.arctan2(fine.V[:, 2], np.hypot(*fine.V[:, :2].T) - 30)
    out = np.stack([np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)], 1)
    lift = 1.0 * np.exp(-(30 * u / 1.5) ** 2) + np.random.default_rng(0).normal(0, 0.03, len(u))
    mesh = trimesh.Trimesh(fine.V + lift[:, None] * out, np.concatenate([fine.Q[:, [0, 1, 2]], fine.Q[:, [0, 2, 3]]]))
    if mesh.volume < 0:
        mesh.invert()
    H, data, check = subd.Hierarchy(cage, 2), subd._samples(mesh, 30000), subd._samples(mesh, 30000, seed=1)

    def wave(V):
        """The control points' fourth differences a quarter turn or more from the ridge, mm."""
        L = subd.cage_laplacian(cage)
        return float(np.sqrt((((L @ L @ V)[cage.V[:, 0] < 0]) ** 2).sum(1).mean()))

    def p99(V):
        return subd.deviation(H, V, mesh, data=check)[0]["p99"]
    V, _ = subd.fit_cage(subd.Cage(cage.V.copy(), cage.Q), mesh, level=2, data=data, H=H)
    V, fair, f, tol = V.V, 0.0, 4e-3, 1.02 * p99(V.V)
    while True:                                                     # one weight, as `surface_mesh` raises it
        more, _ = subd.fit_cage(subd.Cage(V.copy(), cage.Q), mesh, level=2, data=data, H=H, fair=f, iterations=6)
        if p99(more.V) > tol:
            break
        V, fair, f = more.V, f, 8 * f
    assert fair < 1                                                 # the ridge ended it early
    left, clean = p99(V), wave(cage.V)
    placed, weight, dev, rounds = subd._place_bending(subd.Cage(V.copy(), cage.Q), H, mesh, fair, data, check, tol, 2,
                                                      lambda V, dx: True)
    assert dev["p99"] <= left + 0.01 * tol                          # no looser than the one weight left it
    assert weight.min() >= fair                                     # and no softer anywhere
    assert np.median(weight) > 8 * fair
    print(wave(V), wave(placed), clean)
    assert wave(placed) - clean < 0.5 * (wave(V) - clean)


def _blob():
    m = trimesh.creation.icosphere(5, radius=20.0)
    V = m.vertices.copy()
    V[:, 2] *= 0.6
    V[:, 0] += 3 * np.sin(V[:, 1] / 5)
    return trimesh.Trimesh(V, m.faces)


def test_blob_to_step():
    """A curved body with extraordinary vertices: fitted within the
    tolerance, the patches G1 to a fraction of a degree, one valid closed
    solid holding the mesh's volume, and the cage written beside it."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    from loadpath.step import read_step

    m = _blob()
    with tempfile.TemporaryDirectory() as td:
        rep = subd.export_surface(m, os.path.join(td, "blob.step"), cage_path=os.path.join(td, "blob.cage.obj"))
        assert os.path.getsize(rep["cage"]) > 0
        # every face of the file as read back meshes (rounded poles did not)
        back = read_step(rep["path"])
        BRepMesh_IncrementalMesh(back, 0.005, False, 0.1, True)
        ex = TopExp_Explorer(back, TopAbs_FACE)
        while ex.More():
            assert BRep_Tool.Triangulation_s(TopoDS.Face(ex.Current()), TopLoc_Location()) is not None
            ex.Next()
    rep.pop("shape")
    assert rep["valid"] and rep["freeEdges"] == 0, rep
    assert rep["within"], rep["deviation"]
    assert rep["folds"] == 0
    assert rep["irregularVertices"] > 0
    assert rep["patches"]["edgeAngle"]["max"] < 1.0, rep["patches"]
    # rectangles along the cage's lines: the faces away from star points
    # share poles with the corner faces fitted round them, so they are
    # within a micron or so of the limit, not to rounding
    assert rep["patches"]["patchToLimit"]["max"] < rep["tolerance"] / 3, rep["patches"]
    assert rep["patches"]["patchToLimit"]["regularMax"] < rep["tolerance"] / 30, rep["patches"]
    assert abs(rep["volume"] / rep["meshVolume"] - 1) < 2e-3, rep
    # regular quad regions packed into single B-spline faces
    assert rep["patches"]["packedSurfaces"] > 0
    assert rep["stepFaces"] < 0.5 * rep["cageFaces"], rep
    assert rep["patches"]["layout"] == "lines", rep["patches"]
    # the rectangles, and one cap face per face round each star point
    # beside them (subdg2: what curvature continuity there costs)
    caps = rep["patches"]["caps"]
    assert rep["patches"]["rectangles"] < 0.25 * rep["cageFaces"], rep      # 24 of 142 (52 face by face)
    assert rep["stepFaces"] == rep["patches"]["rectangles"] + caps["faces"], rep["patches"]
    assert caps["starPoints"] == rep["irregularVertices"] and not caps["fitted"], caps
    assert caps["offLimit"] < rep["tolerance"] / 3, caps
    # the worst point, not just the 99th percentile: every place within the
    # process accuracy, patches included, and no hole closed over
    w = rep["worst"]
    assert w["within"] and w["patchesMax"] <= w["bound"] and not w["holesClosed"], w
    assert w["eulerNumber"]["mesh"] == w["eulerNumber"]["cage"] == 2, w


def test_a_step_that_misses_its_tolerance_says_so(tmp_path, capsys):
    """Valid and closed is not enough: a sphere given four times too few
    faces for its tolerance is written, but the report is not ok, says what
    was missed, and the command line warns and fails."""
    import json

    from loadpath.__main__ import main
    trimesh.creation.icosphere(subdivisions=4, radius=10).export(tmp_path / "ball.stl")
    out = str(tmp_path / "ball.step")
    r = subd.surface_file(str(tmp_path / "ball.stl"), out, tolerance=0.1)
    assert r["ok"] and r["missed"] is None, r["missed"]
    code = main(["surface", str(tmp_path / "ball.stl"), "--out", out, "--tolerance", "0.0005", "--faces", "96"])
    got = capsys.readouterr()
    assert code == 1 and "does not hold its tolerance" in got.err
    rep = json.loads(open(tmp_path / "ball.json").read())
    assert rep["valid"] and not rep["ok"] and "tolerance 0.0005" in rep["missed"]


def test_closed_holes_told_from_surface_misses():
    """A surface that spans a through-hole is a closed hole, sized from
    its miss, printable or not by the process's smallest hole; elsewhere
    it is within."""
    import manifold3d as mf
    import trimesh

    def body(hole):
        b = mf.Manifold.cube([20.0, 20.0, 4.0], True)
        if hole:
            b = b - mf.Manifold.cylinder(10.0, hole / 2, hole / 2, 64, True)
        o = b.to_mesh()
        return trimesh.Trimesh(o.vert_properties[:, :3], o.tri_verts, process=False)
    # a plain plate's surface against the same plate drilled through
    plate = body(0)
    cage = subd.quad_cage(plate, 600)
    cage, H = subd.fit_cage(cage, plate)
    for d, printable in ((1.2, False), (3.0, True)):
        drilled = body(d)
        dev, (d1, d2, X) = subd.deviation(H, cage.V, drilled)
        places, kind = subd.misses(H, cage.V, drilled, d1, d2, X, 0.3, subd.MIN_HOLE)
        holes = [p for p in places if p["kind"] == "hole"]
        assert holes and all(p["printable"] == printable for p in holes), places
        assert abs(max(p["diameter"] for p in holes) - d) < 0.35 * d, places
        assert all(np.hypot(*p["at"][:2]) < d for p in holes), places


def test_regular_rectangles_pack_into_one_face():
    """A torus cage with no star points: four faces (a rectangle may not
    close round the tube), the same limit surface, one valid solid."""
    from OCP.BRepCheck import BRepCheck_Analyzer

    cage = _torus_cage()
    H = subd.Hierarchy(cage, 3)
    bs, lay = subd.patches(H, cage.V)
    pk = subd.pack(H, cage.V, bs, lay)
    assert len(pk) <= 4 and sum(x[0] == "bspline" for x in pk) >= 3, [x[0] for x in pk]
    shape, free = subd.to_brep(pk)
    assert free == 0 and BRepCheck_Analyzer(shape).IsValid()


def test_tolerance_from_process_and_noise():
    tol, why = subd.pick_tolerance()
    assert abs(tol - 0.1) < 1e-12 and "accuracy" in why
    tol, why = subd.pick_tolerance(accuracy=0.2, noise=0.2)
    assert abs(tol - 0.4) < 1e-12 and "noise" in why
    # a clean mesh reads as nearly noiseless; jitter reads as about itself
    m = _blob()
    assert subd.noise(m) < 0.01
    j = m.copy()
    j.vertices += np.random.default_rng(0).normal(0, 0.05, j.vertices.shape)
    assert 0.03 < subd.noise(j) < 0.08


def test_batched_noise_matches_individual_quadric_residuals():
    rng = np.random.default_rng(5)
    patches = rng.normal(size=(17, 19, 3))
    patches[0, :, 2] = 0.0
    patches[1, :, 1:] = 0.0
    patches[2, 4:] = patches[2, :1]
    expected = []
    for patch in patches:
        p = patch - patch.mean(axis=0)
        _, _, vt = np.linalg.svd(p, full_matrices=False)
        x, y, z = p @ vt[0], p @ vt[1], p @ vt[2]
        a = np.column_stack([x*x, x*y, y*y, x, y, np.ones_like(x)])
        c = np.linalg.lstsq(a, z, rcond=None)[0]
        expected.append(np.linalg.norm(z - a @ c) / np.sqrt(len(z) - 6))
    np.testing.assert_allclose(subd._quadric_scatter(patches), expected, atol=1e-12, rtol=1e-12)


def test_cage_repairs():
    """The remesher's leftovers: a 4-sided hole closes with one quad, a
    6-sided one round a centre; a doublet's two quads become one."""
    cage = _torus_cage(nu=8, nv=6)
    V, Q = cage.V, cage.Q
    v, f = subd._close_holes(V, Q[1:])
    assert len(f) == len(Q) and len(v) == len(V)
    subd.Cage(v, f)
    # a doublet: split one quad (a, b, c, d) with a vertex on its diagonal
    a, b, c, d = Q[0]
    w = len(V)
    v2 = np.vstack([V, V[[a, c]].mean(0)])
    f2 = np.vstack([Q[1:], [[w, a, b, c], [w, c, d, a]]])
    v3, f3 = subd._dissolve_doublets(v2, f2)
    assert len(f3) == len(Q) and len(v3) == len(V)
    subd.Cage(v3, f3)


def test_cage_over_slivers():
    """A plate with an exact bore and boss (manifold booleans: long thin
    triangles across the flats, as an optimized part's bores and mount
    faces are) gives Instant Meshes nothing to extract; the cage is laid
    over an even resampling of the same shape instead and keeps its hole."""
    import manifold3d as m3d

    from loadpath.shapes import trimesh_from_manifold
    b = (m3d.Manifold.cube([40, 20, 8], True) - m3d.Manifold.cylinder(20, 5, 5, 256, True)
         + m3d.Manifold.cylinder(8, 10, 10, 256, True).translate([20, 0, 0]))
    m = trimesh_from_manifold(b)
    v, f = subd._instant_quads(m, dict(target_face_count=300, pure_quad=True, deterministic=True,
                                       smooth_iterations=2, crease_angle=-1.0))
    assert not len(f)            # the raw mesh: nothing (so this test still tests the fallback)
    cage = subd.quad_cage(m, 1200)
    tri = np.concatenate([cage.Q[:, [0, 1, 2]], cage.Q[:, [0, 2, 3]]])
    assert trimesh.Trimesh(cage.V, tri, process=False).euler_number == m.euler_number == 0
    assert len(cage.Q) > 400


def test_cage_finer_only_where_asked():
    """A spot asked k times finer gets edges about k times shorter there,
    the rest at the density asked, and the cage still lies on the mesh
    (Instant Meshes laid over space blown up round the spot, mapped back)."""
    import trimesh

    m = trimesh.creation.icosphere(5, radius=10.0)
    c0 = np.array([0.0, 0.0, 10.0])
    c = subd.quad_cage(m, 800, finer=[(c0, 3.0, 6.0)])
    L = np.linalg.norm(c.V[c.E[:, 0]] - c.V[c.E[:, 1]], axis=1)
    mid = c.V[c.E].mean(axis=1)
    near = np.median(L[np.linalg.norm(mid - c0, axis=1) < 2.0])
    far = np.median(L[np.linalg.norm(mid + c0, axis=1) < 8.0])
    assert far / near > 2.0, (near, far)
    assert len(c.Q) < 1.5 * 800, len(c.Q)
    assert np.abs(np.linalg.norm(c.V, axis=1) - 10.0).max() < 0.05
    P = np.random.default_rng(0).normal(size=(500, 3)) * 5
    spots = [(np.zeros(3), 3.0, 2.0), (np.array([1.0, 1.0, 0.0]), 2.5, 4.0)]
    assert np.abs(subd._warp(subd._warp(P, spots), spots, inverse=True) - P).max() < 1e-9


def test_star_points_cancelled_in_pairs():
    """Edge rotations and diagonal collapses take paired star points away
    and keep the cage a closed manifold of the same genus."""
    import trimesh

    from loadpath import subdcoarse

    m = trimesh.creation.icosphere(5, radius=10.0)
    c = subd.quad_cage(m, 1500)
    V, Q, touched, taken = subdcoarse.cancel(c.V, c.Q)
    c2 = subd.Cage(V, Q)                      # raises on a cage that is not closed and manifold
    lines = lambda v: int(v[v != 4].sum())
    assert taken > 0 and lines(c2.valence) < lines(c.valence), (taken, lines(c.valence), lines(c2.valence))
    assert c2.n - len(c2.E) + len(c2.Q) == 2
    assert c2.valence.min() >= 3 and len(touched) > 0


def test_star_point_moves_can_be_undone_one_group_at_a_time():
    """subdcoarse.moves splits a simplification into groups of changed
    quads: all undone gives the cage back, any subset undone is still a
    closed manifold of the same genus with more star points."""
    import trimesh

    from loadpath import subdcoarse

    m = trimesh.creation.icosphere(5, radius=10.0)
    c = subd.quad_cage(m, 3000)
    V, Q, _, taken, who = subdcoarse.simplify(c.V, c.Q, ids=True)
    assert len(who) == len(V)
    groups = subdcoarse.moves(c.V, c.Q, Q, who)
    assert len(groups) > 1
    key = lambda q: tuple(np.roll(q, -int(np.argmin(q))))  # noqa: E731
    stars = lambda k: int((k.valence != 4).sum())  # noqa: E731
    seen = []
    for undo in (np.ones(len(groups), bool), np.arange(len(groups)) % 2 == 0):
        drop = np.zeros(len(Q), bool)
        add = []
        for g, (a, b, vs) in enumerate(groups):
            if undo[g]:
                drop[b] = True
                add.append(c.Q[a])
        quads = np.concatenate([who[Q][~drop]] + add)
        used = np.unique(quads)
        remap = np.full(len(c.V), -1)
        remap[used] = np.arange(len(used))
        k = subd.Cage(c.V[used], remap[quads])            # raises unless closed and manifold
        assert k.n - len(k.E) + len(k.Q) == 2
        seen.append((k, quads))
    assert {key(q) for q in seen[0][1]} == {key(q) for q in c.Q}
    assert stars(subd.Cage(V, Q)) < stars(seen[1][0]) < stars(c)


def test_fewer_stars_keeps_the_fit_and_undoes_only_what_misses():
    """_fewer_stars on a fitted sphere cage: fewer star points, the 99th
    percentile within the tolerance, the cage closed, and the deviation it
    hands back is the one of the cage it returns."""
    import trimesh

    m = trimesh.creation.icosphere(4, radius=10.0)
    c = subd.quad_cage(m, 1500)
    data, check = subd._samples(m, 20_000), subd._samples(m, 10_000, seed=1)
    c, H = subd.fit_cage(c, m, iterations=6, data=data)
    dev, devx = subd.deviation(H, c.V, m, data=check)
    tol = max(0.1, 1.5 * dev["p99"])
    c2, H2, d2, rep, (e1, e2, X) = subd._fewer_stars(c, H, m, data, check, tol, 3.0 * tol, 1.0, subd.LEVEL, dev,
                                                     devx=devx)
    assert d2["p99"] <= tol and c2.n - len(c2.E) + len(c2.Q) == 2
    assert int((c2.valence != 4).sum()) <= int((c.valence != 4).sum()) and rep["starPoints"][1] <= rep["starPoints"][0]
    assert np.isclose(np.percentile(e1, 99), subd.deviation(H2, c2.V, m, data=check)[0]["surfaceToMesh"]["p99"], atol=1e-4)


def test_rectangles_side_by_side_merge():
    """Two rectangles of the lines layout that together make one rectangle
    become one B-spline: fewer faces, still on the limit surface, every
    star point still a corner."""
    import trimesh

    from loadpath import subdlines

    m = trimesh.creation.icosphere(5, radius=10.0)
    c = subd.quad_cage(m, 1500)
    c, _ = subd.fit_cage(c, m, iterations=4)
    H = subd.Hierarchy(subd.Cage(c.V, c.Q), subd.LEVEL + 1)      # as export_surface lays it out
    plain, r0 = subdlines.lay_out(H, c.V, 0.1, merge=False)
    out, r1 = subdlines.lay_out(H, c.V, 0.1)
    assert plain is not None and out is not None, (r0, r1)
    assert r1["merged"] > 0 and r1["rectangles"] == r0["rectangles"] - r1["merged"], (r0, r1)
    assert r1["patchToLimit"]["max"] < 0.1 / 3 and r1["edgeAngle"]["max"] < 1.0, r1


def test_star_point_pairs_slide_together():
    """3-5 pairs no single move takes away are slid whole (edge rotations)
    until they meet star points they cancel with: fewer star points than
    cancelling alone, the cage still closed, manifold, same genus."""
    import trimesh

    from loadpath import subdcoarse

    m = trimesh.creation.icosphere(5, radius=10.0)
    c = subd.quad_cage(m, 3000)
    V, Q, _, _ = subdcoarse.cancel(c.V, c.Q)
    V2, Q2, touched, taken = subdcoarse.simplify(c.V, c.Q)
    a, b = subd.Cage(V, Q), subd.Cage(V2, Q2)
    stars = lambda k: int((k.valence != 4).sum())  # noqa: E731
    assert stars(b) < stars(a), (stars(a), stars(b))
    assert b.n - len(b.E) + len(b.Q) == 2 and b.valence.min() >= 3 and len(touched) > 0


def test_two_quads_closed_on_each_other_are_dropped():
    # Instant Meshes can leave two quads sharing all four corners (a shell
    # of no volume where a thin member pinches off): not a doublet to merge
    v = np.random.default_rng(0).random((8, 3))
    f = np.array([[0, 1, 2, 3], [0, 3, 2, 1]])
    v2, f2 = subd._dissolve_doublets(v, f)
    assert len(f2) == 0 and len(v2) == 0


def test_long_triangles_laid_out_on_even_resampling():
    # a flat face exported as a few long triangles: Instant Meshes cannot
    # resolve its field there, so the layout runs on an even resampling
    seen = []
    orig = subd._instant_quads

    def spy(mesh, kw, seed=0):
        seen.append(float(mesh.edges_unique_length.max()))
        return orig(mesh, kw, seed)
    subd._instant_quads = spy
    try:
        m = trimesh.creation.box([40.0, 30.0, 4.0])
        c = subd.quad_cage(m, 600)
    finally:
        subd._instant_quads = orig
    step = float(np.sqrt(m.area / 600))
    assert seen[0] <= step and len(c.Q) > 300


def test_crease_stencils_keep_darts_smooth_and_pin_only_junctions():
    # One junction (0), three two-edge vertices (1, 4, 7) and three
    # darts. Both neighbours of 7 precede it in the vertex numbering.
    c = _torus_cage(nu=5, nv=4)
    sharp = [[0, 1], [0, 3], [0, 4], [1, 2], [4, 7], [6, 7]]
    creased = subd.Cage(c.V, c.Q, sharp=sharp)
    basis = np.eye(c.n)
    S = subd.subdivision_matrix(c)[0].toarray()
    L = subd.limit_matrix(c).toarray()
    S[0] = L[0] = basis[0]
    for a, v, b in [(0, 1, 2), (0, 4, 7), (4, 7, 6)]:
        S[v] = (basis[a] + 6 * basis[v] + basis[b]) / 8
        L[v] = (basis[a] + 4 * basis[v] + basis[b]) / 6
    for e in np.flatnonzero(creased.crease):
        S[c.n + e] = basis[c.E[e]].mean(axis=0)
    for matrix, expected in [(subd.subdivision_matrix(creased)[0], S), (subd.limit_matrix(creased), L)]:
        assert matrix.has_canonical_format
        np.testing.assert_array_equal(matrix.toarray(), expected)


def test_creased_cube_cage_is_the_cube():
    # every edge of a cube cage a crease: the limit surface is the cube
    V = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    Q = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    c = subd.Cage(V, Q)
    P = subd.Hierarchy(subd.Cage(V, Q, sharp=c.E), 3).limit()
    assert np.minimum(np.abs(P), np.abs(P - 1)).min(axis=1).max() < 1e-12
    P0 = subd.Hierarchy(c, 3).limit()
    assert np.minimum(np.abs(P0), np.abs(P0 - 1)).min(axis=1).max() > 0.1      # smooth: rounded


def test_fragmented_rim_laid_as_one_ring():
    from loadpath import subdcrease

    cage = _torus_cage()
    rim = cage.V[::12]
    # Each seam is smaller than half a cage edge. Reverse one arc.
    mid = (rim + 3 * np.roll(rim, -1, axis=0)) / 4
    first = np.vstack([rim[:12], mid[11]])
    second = np.vstack([mid[11], rim[12:], mid[-1]])[::-1]
    h = np.linalg.norm(rim[1] - rim[0])
    for arcs in ([np.vstack([rim, mid[-1]])], [first, second]):
        lines, nodes = subdcrease.network([(a, False) for a in arcs], h / 2)
        assert len(lines) == 1 and lines[0][1] and not len(nodes)
        laid, rep = subdcrease.lay_creases(cage, None, 0.1, h=h, lines=(lines, nodes))
        assert rep["taken"] == 1
        assert np.array_equal(np.unique(laid.sharp, return_counts=True)[1], np.full(len(rim), 2))


def test_crease_network_preserves_branches_and_open_ends():
    from loadpath import subdcrease

    arms = [(np.array([[0., 0., 0.], end]), False) for end in np.eye(3)]
    lines, nodes = subdcrease.network(arms, 0.1)
    assert len(nodes) == 4 and len(lines) == 3
    for (points, closed, (a, b)), (arm, _) in zip(lines, arms):
        assert not closed and np.array_equal(nodes[[a, b]], arm)


def test_box_edges_laid_as_creases():
    from loadpath import subdcrease

    m = trimesh.creation.box([40.0, 30.0, 6.0])
    tol, n = 0.1, 736
    h = float(np.sqrt(m.area / n))
    lines, _ = subdcrease.feature_lines(m, tol, h)
    assert len(lines) == 12                     # the 6 mm sides too: corner to corner
    c = subd.quad_cage(m, n, crease=np.degrees(8 * tol / h))
    c, rep = subdcrease.lay_creases(c, m, tol, h=h)
    assert rep["taken"] == 12
    c, H = subd.fit_cage(c, m, settle=tol / 50)
    dev, _ = subd.deviation(H, c.V, m)
    assert dev["max"] < tol                    # sharp edges, not rounded (smooth: 0.3 mm and more)


def test_ragged_rims_are_not_feature_lines():
    # a hole cut on a voxel grid: its rim turns sharply but zigzags at the
    # grid, branching at every step; no crease is laid on it
    from loadpath import subdcrease

    box = trimesh.creation.box([30.0, 30.0, 4.0])
    hole = trimesh.creation.cylinder(radius=5.0, height=10.0, sections=48)
    vox = box.difference(hole).voxelized(0.5).fill()
    m = vox.marching_cubes
    m.apply_transform(vox.transform)
    lines, _ = subdcrease.feature_lines(m, 0.1, 2.0)
    for P, closed, _ in lines:
        assert subdcrease._jag(P, closed, 2.0) <= 0.1
    rim = [P for P, c, _ in lines if np.linalg.norm(P[:, :2], axis=1).max() < 7.0]
    assert not rim


def test_first_cage_edge_from_curvature():
    # a sphere bends 1/r everywhere: the edge at which a cubic is off by
    # 0.9 tol between knots, h^4 / (384 r^3); a tighter sphere, a finer cage
    for r in (10.0, 4.0):
        m = trimesh.creation.icosphere(subdivisions=4, radius=r)
        h = subd._curvature_edge(m, 0.1)
        assert abs(h / (384 * 0.09 * r ** 3) ** 0.25 - 1) < 0.03, (r, h)


def test_cage_edge_for_the_bicubics_own_curvature_ripple():
    # control points on a circle: the cubic B-spline's curvature swings by theta^2 / 8 of the circle's
    # over a span turning theta, a turning of theta^3 / 16, to leading order
    sw, turn = subd.span_ripple(0.2)
    assert abs(sw / (0.2 ** 2 / 8) - 1) < 0.02 and abs(turn / (0.2 ** 3 / 16) - 1) < 0.02, (sw, turn)
    th = subd.span_angle(1.0)
    assert abs(np.degrees(subd.span_ripple(th)[1]) - 1.0) < 1e-6 and 0.6 < th < 0.66, th
    # on a sphere the edge asked for turns through that angle, where the distance rule alone allows more
    m = trimesh.creation.icosphere(subdivisions=4, radius=4.0)
    h = subd._curvature_edge(m, 0.1, ripple=1.0)
    assert abs(h / (th * 4.0) - 1) < 0.03 and h < subd._curvature_edge(m, 0.1), h



def test_a_mirrored_quad_cage_is_exactly_symmetric_and_closed():
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
    m.apply_scale([30.0, 18.0, 12.0])
    plain, _ = subd.mirrored_quad_cage(m, 300, [0, 0, 0], [0, 1, 0])
    cage, mirror = subd.mirrored_quad_cage(m, 300, [0, 0, 0], [0, 1, 0], cancel=True)
    assert (cage.valence != 4).sum() <= (plain.valence != 4).sum()             # star points cancelled, both sides alike
    R = cage.V * [1, -1, 1]
    assert np.abs(cage.V[mirror] - R).max() < 1e-9 and (mirror[mirror] == np.arange(cage.n)).all()
    on = mirror == np.arange(cage.n)
    assert on.sum() >= 8 and np.abs(cage.V[on, 1]).max() < 1e-12             # a ring of vertices on the plane
    assert cage.n - len(cage.E) + len(cage.Q) == 2                             # one closed genus-0 cage
    side = np.sign(cage.V[np.asarray(cage.Q)][:, :, 1].round(9))
    assert not ((side.max(axis=1) > 0) & (side.min(axis=1) < 0)).any()          # no face straddles the plane

def test_turned_meridian_and_rejection_of_a_false_axis():
    """A true axis gives exact circular parallels. An oval cannot be
    turned around that axis within the same section tolerance."""
    from loadpath.symmetry import Symmetry
    from loadpath.turned import turned_surface
    from loadpath.classa import check_file
    from loadpath.step import write_step

    axis = np.array([1., 2., 3.]) / np.sqrt(14)
    origin = np.array([30., 50., -100.])
    sym = Symmetry("axis", origin, axis, 0., 0., 1., 1.)
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=25.)
    sphere.apply_translation(origin)
    from loadpath.axisfit import direct_candidate
    direct = direct_candidate(sphere, sym, 0., 0.1, "A")
    assert direct is not None and direct[2]["direct"]
    result = turned_surface(sphere, sym, 0.1, "A")
    assert result is not None
    shape, faces, report = result
    assert report["maxSectionRms"] <= 0.1 and report["layout"] == "revolution"
    assert faces == 4 * (report["rings"] + 1)
    with tempfile.TemporaryDirectory() as root:
        path = os.path.join(root, "round.step")
        assert write_step(shape, path, verify=True, decimals=None)["readBackValid"]
        assert check_file(path, grid=36)["pass"]
    sphere.vertices[:, 0] = origin[0] + (sphere.vertices[:, 0] - origin[0]) * 1.4
    assert turned_surface(sphere, sym, 0.1, "A") is None
    assert direct_candidate(sphere, sym, 0., 0.1, "A") is None


def test_flat_meridian_refit_leaves_the_adjacent_blends_free():
    from scipy.interpolate import BSpline
    from loadpath.axisfit import _straighten

    # The radius is constant on the middle spans. Noisy observations of
    # the cylinder should tie the poles there and retain the rounded ends.
    r = [0., 4., 8., 10., 10., 10., 10., 10., 10., 10., 8., 4., 0.]
    h = [0., 0., 1., 3., 6., 9., 12., 15., 18., 21., 23., 24., 24.]
    curve = BSpline([0.] * 3 + list(np.linspace(0, 1, 11)) + [1.] * 3, np.c_[r, h], 3)
    u = np.linspace(0, 1, 501)
    mean = curve(u)
    mean[:, 0] += 0.02 * np.sin(10 * np.pi * u)
    fit = _straighten(curve, u, mean, 0.05, by_pole=True)
    assert np.ptp(fit.c[4:9, 0]) == 0
    assert np.max(np.linalg.norm(curve(u) - fit(u), axis=1)) < 0.05
    assert np.allclose(fit([0, 1], 1)[:, 1], 0.)


def test_outline_step_reports_supplied_depth_and_reopened_projection():
    from loadpath.outlinefit import outline_step
    from loadpath.stepedit import Model

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "outline.step")
        a = np.linspace(0, 2 * np.pi, 256, endpoint=False)
        contour = np.column_stack([110 + 45 * np.cos(a), 210 + 180 * np.sin(a)])
        rep = outline_step(None, path, length=120, depth=18, outline=contour)
        assert rep["valid"] and not rep["freeEdges"] and rep["faces"] == 4
        assert rep["outline"]["pass"] and abs(rep["widthMm"] - 30) < 0.1, rep
        assert rep["depthMm"] == 18 and rep["quality"]["counts"]["openEdges"] == 0
        # Both pole coordinates must land on the original outline.
        x, y = np.array(rep["projection"]) @ [[0, 0], [0, 120], [1, 1]]
        assert np.allclose(x, 110, atol=0.1) and np.allclose(sorted(y), [30, 390], atol=0.1)
        assert Model.read(path).solids == 1
        y, x = np.mgrid[:160, :220]
        mask = ((x - 110)/90) ** 2 + ((y - 80)/40) ** 2 <= 1
        auto = outline_step(mask, path, length=100, depth=20)
        assert auto["valid"] and auto["outline"]["pass"]
        for invalid in (dict(depth=0), dict(depth=10, outline=[[1, 1], [12, 13], [1, 13], [12, 1]])):
            try:
                outline_step(mask, path, length=100, **invalid)
            except ValueError:
                continue
            raise AssertionError("invalid assumptions or a crossed contour must not reach STEP")


def test_outline_step_bowed_body_keeps_depth_and_falls_back_on_grade_failure():
    from unittest.mock import patch
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from loadpath.outlinefit import _read_outline, outline_step
    from loadpath.stepedit import Model

    # The two ends are displaced 12 px relative to the middle. No straight
    # centreline fits this projection within the marking uncertainty.
    t = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    x = 110 + 45 * np.sin(t) + 6 * np.cos(2 * t)
    contour = np.column_stack([x, 210 + 180 * np.cos(t)])
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "bowed.step")
        rep = outline_step(None, path, length=120, depth=18, outline=contour)
        assert rep["valid"] and rep["quality"]["pass"] and rep["shiftedCenterline"], rep
        assert rep["outline"]["pass"] and not rep["freeEdges"], rep
        model = Model.read(path)
        # Collapsed pole triangles must not be counted as openings.
        from tools.consumer_product_bench import _features, _mesh
        topology = _features(_mesh(model, 0.1))
        assert topology["watertight"] and topology["genus"] == 0 and topology["components"] == 1
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(model.shape, box, False, False)
        extent = np.array(box.CornerMax().Coord()) - box.CornerMin().Coord()
        assert np.allclose(extent, [rep["widthMm"], 18, 120], atol=0.01)
        assert abs(rep["widthMm"] - 30) < 0.1
        # A closer projection cannot override a failed dense surface check.
        with patch("loadpath.turned.grade", return_value={"pass": False}):
            fallback = outline_step(None, path, length=120, depth=18, outline=contour[::-1])
        assert fallback["valid"] and not fallback["shiftedCenterline"] and not fallback["outline"]["pass"]
        right, left = np.split(_read_outline(Model.read(path), 33), 2)
        assert np.allclose(right[:, 0], -left[::-1, 0])


def test_reject_self_crossing_meridian_with_positive_radii():
    from scipy.interpolate import BSpline
    from loadpath.turnedstep import simple

    curve = BSpline([0] * 4 + [1/3, 2/3] + [1] * 4,
                    [[0, -1], [10, -1], [10, 10], [10, -10], [10, 1], [0, 1]], 3)
    assert not simple(curve)


def test_section_loop_keeps_distinct_edges_close_to_a_vertex():
    from loadpath.turned import _section_loop

    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.)
    v, f = np.asarray(sphere.vertices), np.asarray(sphere.faces)
    # Each of the six edges at the north pole crosses the plane, at
    # positions much closer together than a geometric weld tolerance.
    d = v[:, 2] - (1. - 1e-10)
    loop = _section_loop(v, f, d)
    assert len(loop) == len(np.unique(loop, axis=0)) == np.count_nonzero((d[f] >= 0).any(axis=1))
    assert np.max(np.abs(loop[:, 2] - (1. - 1e-10))) < 1e-14
    # A missing triangle leaves the same section open.
    try:
        _section_loop(v, np.delete(f, np.argmax(d[f].max(axis=1)), axis=0), d)
    except ValueError:
        return
    raise AssertionError("a broken section must not be closed across the gap")


def test_turned_meridian_requires_a_single_closed_section():
    from loadpath.turned import _sections

    pair = trimesh.util.concatenate([trimesh.creation.icosphere(radius=1),
                                     trimesh.creation.icosphere(radius=2)])
    try:
        list(_sections(pair, np.zeros(3), np.array([0., 0., 1.])))
    except ValueError as e:
        assert "one closed section" in str(e)
    else:
        raise AssertionError("a second section must be rejected")


def test_a_quad_lay_is_set_by_the_geometry_and_seed_not_the_mesh_order():
    """Instant Meshes follows the order of its input: the same mesh
    shuffled used to give another cage. Now the order is the geometry's,
    the seed draws another lay, and lays in parallel threads leave stdout
    where it was (it is sent to /dev/null while Instant Meshes logs)."""
    from concurrent.futures import ThreadPoolExecutor

    m = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    m.apply_scale([40.0, 22.0, 14.0])
    rng = np.random.default_rng(3)
    pv = rng.permutation(len(m.vertices))
    inv = np.argsort(pv)
    shuffled = trimesh.Trimesh(m.vertices[pv], np.roll(inv[m.faces], 1, axis=1)[rng.permutation(len(m.faces))],
                               process=False)
    a, b = subd.quad_cage(m, 300), subd.quad_cage(shuffled, 300)
    assert a.n == b.n and (a.Q == b.Q).all() and np.abs(a.V - b.V).max() < 1e-9
    fd = os.fstat(1)
    with ThreadPoolExecutor(3) as ex:
        cages = list(ex.map(lambda s: subd.quad_cage(m, 300, seed=s), range(3)))
    after = os.fstat(1)
    assert (after.st_dev, after.st_ino) == (fd.st_dev, fd.st_ino)
    assert cages[0].n == a.n and (cages[0].Q == a.Q).all()
    assert any(c.n != a.n or (c.Q.shape == a.Q.shape and (c.Q != a.Q).any()) for c in cages[1:])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)


def _pocket_plate():
    # a 40 x 30 x 6 slab, a 4 mm hole through it and a 2 mm deep pocket
    # in its top: CAD-like (a few long triangles per face)
    slab = trimesh.creation.box([40.0, 30.0, 6.0])
    hole = trimesh.creation.cylinder(radius=2.0, height=10.0, sections=64)
    hole.apply_translation([-13.0, -8.0, 0.0])
    pocket = trimesh.creation.box([16.0, 10.0, 4.0])
    pocket.apply_translation([4.0, 2.0, 3.0])
    return slab.difference(hole).difference(pocket)


def test_feature_remesh_keeps_the_lines_and_evens_the_triangles():
    from loadpath import subdcrease

    m = _pocket_plate()
    assert float(m.edges_unique_length.max()) > 30          # long CAD triangles
    lines, _ = subdcrease.feature_lines(m, 0.1, 1.5)
    r = subdcrease.feature_remesh(m, 0.5, 8 * 0.1 / 1.5, lines)
    assert r.is_watertight and r.euler_number == m.euler_number
    assert float(r.edges_unique_length.max()) < 1.5         # even, about the step
    # every feature line is still a chain of the remesh's own sharp edges
    # (a hole's 64-gon rim to within the sagitta of a remesh edge on it,
    # about 0.8^2 / (8 * 2) mm)
    E = r.face_adjacency_edges[r.face_adjacency_angles > 8 * 0.1 / 1.5]
    t = np.linspace(0, 1, 9)[:, None, None]
    S = (r.vertices[E[:, 0]][None] * (1 - t) + r.vertices[E[:, 1]][None] * t).reshape(-1, 3)
    from scipy.spatial import cKDTree
    D = np.vstack([subdcrease._dense(P, c, 0.05) for P, c, _ in lines])
    assert cKDTree(S).query(D)[0].max() < 0.05


def test_feature_remesh_presplit_grows_with_area_not_sliver_length_squared(monkeypatch):
    # the split ahead of the remesh is the run's memory: a CAD flat's long
    # slivers split to the remesh step go as (length / step)^2 each; split
    # to four steps the remesh still comes out even, from 1/16 the triangles
    import trimesh as tm

    from loadpath import subdcrease

    m = _pocket_plate()
    seen = []
    real = tm.remesh.subdivide_to_size

    def spy(v, f, max_edge, **kw):
        out = real(v, f, max_edge=max_edge, **kw)
        seen.append((max_edge, len(out[1])))
        return out
    monkeypatch.setattr(tm.remesh, "subdivide_to_size", spy)
    lines, _ = subdcrease.feature_lines(m, 0.1, 1.5)
    r = subdcrease.feature_remesh(m, 0.25, 8 * 0.1 / 1.5, lines)
    assert seen and abs(seen[0][0] - subdcrease.PRESPLIT * 0.25) < 1e-9
    assert seen[0][1] < 2.0 * len(r.faces)                  # the split is not the peak
    assert r.is_watertight and r.euler_number == m.euler_number
    assert float(r.edges_unique_length.max()) < 0.75


def test_lines_layout_opens_a_crease_ring_with_no_star_point():
    # a hole's rim creased right round with every vertex regular (a square
    # frame: a torus of quads, its four section corners creases) used to
    # fail the whole layout ("a line closes on itself") and send a
    # many-hole part to thousands of face-by-face patches; each ring is now
    # opened at a seam with a line drawn out from it
    from OCP.BRepCheck import BRepCheck_Analyzer

    from loadpath.subdlines import lay_out

    corners = np.array([[-2, -1], [2, -1], [2, 1], [-2, 1]], float)
    sec = np.array([corners[i] + (corners[(i + 1) % 4] - corners[i]) * j / 3 for i in range(4) for j in range(3)])
    ns, nv = len(sec), 24
    t = 2 * np.pi * np.arange(nv) / nv
    V = np.array([[(10 + x) * np.cos(a), (10 + x) * np.sin(a), z] for a in t for x, z in sec])
    Q = np.array([[j * ns + i, ((j + 1) % nv) * ns + i, ((j + 1) % nv) * ns + (i + 1) % ns, j * ns + (i + 1) % ns]
                  for j in range(nv) for i in range(ns)])
    S = np.array([[j * ns + i, ((j + 1) % nv) * ns + i] for i in range(0, ns, 3) for j in range(nv)])
    cage = subd.Cage(V, Q, sharp=S)
    H = subd.Hierarchy(cage, subd.LEVEL + 1)
    b, rep = lay_out(H, cage.V, 0.1)
    assert b is not None, rep
    assert len(b) <= 16                                     # a few rectangles, not one a face
    shape, free = subd.to_brep(b)
    assert free == 0 and BRepCheck_Analyzer(shape).IsValid()
    assert rep["patchToLimit"]["max"] < 1e-3 and rep["edgeAngle"]["max"] < 0.1


def test_feature_gap_is_the_narrowest_flat_between_creases():
    from loadpath import subdcrease

    box = trimesh.creation.box([40.0, 30.0, 6.0])
    lines, _ = subdcrease.feature_lines(box, 0.1, 2.0)
    assert abs(subdcrease.feature_gap(box, lines, 0.2, 9.0) - 6.0) < 1e-6    # the sides
    m = _pocket_plate()
    lines, _ = subdcrease.feature_lines(m, 0.1, 1.5)
    assert abs(subdcrease.feature_gap(m, lines, 0.15, 9.0) - 2.0) < 1e-6      # the pocket wall
    # a skin's two faces through its thickness are not a flat between them
    shell = trimesh.creation.box([40.0, 30.0, 10.0]).difference(
        trimesh.creation.box([36.0, 26.0, 10.0]).apply_translation([0, 0, -2.0]))
    lines, _ = subdcrease.feature_lines(shell, 0.1, 1.5)
    assert subdcrease.feature_gap(shell, lines, 0.15, 3.0) >= 2.0 - 1e-6       # the rim band, 2 mm


def test_creases_laid_on_a_cad_part_with_a_hole_and_a_pocket():
    # the long-triangle CAD mesh remeshed evenly along its lines, the hole's
    # rims traced as rings: every network laid whole
    from loadpath import subdcrease

    m = _pocket_plate()
    tol = 0.1
    lines, _ = subdcrease.feature_lines(m, tol, 2.0)
    h = (2.0 / 3.0) * subdcrease.feature_gap(m, lines, 0.2, 3.0)
    n = int(m.area / h ** 2)
    c = subd.quad_cage(m, n, crease=np.degrees(8 * tol / h))
    c, rep = subdcrease.lay_creases(c, m, tol, h=h)
    assert rep["takenLength"] >= 0.95 * rep["length"], rep["refusedAt"]
    closed = [P for P, cl, _ in subdcrease.feature_lines(m, tol, h)[0] if cl]
    assert len(closed) == 2 and not any(r["closed"] for r in rep["refusedAt"])   # both rims of the hole


def test_a_crease_corner_is_not_a_fold_and_a_flipped_face_is():
    # quads beside a crease are compared with their neighbours on their own
    # side: a creased square frame has no folds, the same frame with a
    # top control point dragged past its neighbours (its faces turned over) has
    corners = np.array([[-2, -1], [2, -1], [2, 1], [-2, 1]], float)
    sec = np.array([corners[i] + (corners[(i + 1) % 4] - corners[i]) * j / 3 for i in range(4) for j in range(3)])
    ns, nv = len(sec), 24
    t = 2 * np.pi * np.arange(nv) / nv
    V = np.array([[(10 + x) * np.cos(a), (10 + x) * np.sin(a), z] for a in t for x, z in sec])
    Q = np.array([[j * ns + i, ((j + 1) % nv) * ns + i, ((j + 1) % nv) * ns + (i + 1) % ns, j * ns + (i + 1) % ns]
                  for j in range(nv) for i in range(ns)])
    S = np.array([[j * ns + i, ((j + 1) % nv) * ns + i] for i in range(0, ns, 3) for j in range(nv)])
    cage = subd.Cage(V, Q, sharp=S)
    H = subd.Hierarchy(cage, subd.LEVEL)
    assert len(subd._folds(H, cage.V)) == 0
    C = cage.V.copy()
    C[ns * 5 + 7] += [0.0, 6.0, 0.0]
    assert len(subd._folds(H, C)) > 0


def test_a_crevice_narrower_than_the_process_prints_is_a_gap_not_a_miss():
    # a 0.1 mm slot 3 mm deep: no cage follows it and no printer opens it,
    # so the surface's miss there is reported as a closed gap
    box = trimesh.creation.box([20.0, 20.0, 10.0])
    slot = trimesh.creation.box([0.1, 30.0, 3.0]).apply_translation([0.0, 0.0, 3.6])
    m = box.difference(slot)
    cage = subd.quad_cage(m, 600)
    data = subd._samples(m, 60_000)
    check = subd._samples(m, 40_000, seed=1)
    cage, H = subd.fit_cage(cage, m, data=data)
    dev, (d1, d2, X) = subd.deviation(H, cage.V, m, data=check)
    places, kind = subd.misses(H, cage.V, m, d1, d2, X, 0.3, 2.0)
    deep = [p for p in places if p["miss"] > 1.0]
    assert deep and all(p["kind"] == "gap" and p["width"] < 0.2 for p in deep), places[:4]


def test_lines_layout_fits_round_a_crease_that_turns_at_a_regular_vertex():
    # a crease that turns a corner at a valence-4 vertex (a boss seat's rim
    # on an optimized lid): the limit round it is no bicubic, and its faces
    # were fitted as if it were (0.03-0.07 mm off, the whole lid went to
    # face-by-face patches). It is a stop: the rectangles beside it each
    # get a corner there (lines drawn out from it), knots halved toward it
    from OCP.BRepCheck import BRepCheck_Analyzer

    from loadpath.subdlines import lay_out

    corners = np.array([[-2, -1], [2, -1], [2, 1], [-2, 1]], float)
    sec = np.array([corners[i] + (corners[(i + 1) % 4] - corners[i]) * j / 3 for i in range(4) for j in range(3)])
    ns, nv = len(sec), 24
    t = 2 * np.pi * np.arange(nv) / nv
    V = np.array([[(10 + x) * np.cos(a), (10 + x) * np.sin(a), z] for a in t for x, z in sec])
    Q = np.array([[j * ns + i, ((j + 1) % nv) * ns + i, ((j + 1) % nv) * ns + (i + 1) % ns, j * ns + (i + 1) % ns]
                  for j in range(nv) for i in range(ns)])
    # a closed crease loop, a rectangle on one side of the frame turning
    # at four regular vertices (no dart: a free crease end is irregular too)
    S = [[j * ns + i, (j + 1) * ns + i] for j in range(6) for i in (0, 3)] + \
        [[j * ns + i, j * ns + i + 1] for j in (0, 6) for i in range(3)]
    cage = subd.Cage(V, Q, sharp=np.array(S))
    H = subd.Hierarchy(cage, subd.LEVEL + 1)
    b, rep = lay_out(H, cage.V, 0.1)
    assert b is not None, rep
    assert rep["patchToLimit"]["max"] < 0.1 / 3 and rep["edgeAngle"]["max"] < 0.5, rep
    shape, free = subd.to_brep(b)
    assert free == 0 and BRepCheck_Analyzer(shape).IsValid()


def test_lines_layout_fits_round_a_crease_that_ends():
    # a crease's free end (a dart, one crease edge at a regular vertex):
    # the limit round it is no bicubic, and the line used to run on
    # through it (0.076 mm a face off here; a wrist link's 0.11 sent the whole
    # part to face-by-face patches). It is a stop and a rectangle corner now
    from OCP.BRepCheck import BRepCheck_Analyzer

    from loadpath.subdlines import lay_out

    corners = np.array([[-2, -1], [2, -1], [2, 1], [-2, 1]], float)
    sec = np.array([corners[i] + (corners[(i + 1) % 4] - corners[i]) * j / 3 for i in range(4) for j in range(3)])
    ns, nv = len(sec), 24
    t = 2 * np.pi * np.arange(nv) / nv
    V = np.array([[(10 + x) * np.cos(a), (10 + x) * np.sin(a), z] for a in t for x, z in sec])
    Q = np.array([[j * ns + i, ((j + 1) % nv) * ns + i, ((j + 1) % nv) * ns + (i + 1) % ns, j * ns + (i + 1) % ns]
                  for j in range(nv) for i in range(ns)])
    S = np.array([[j * ns, (j + 1) * ns] for j in range(6)])       # along a section corner, ends both ways
    cage = subd.Cage(V, Q, sharp=S)
    H = subd.Hierarchy(cage, subd.LEVEL + 1)
    b, rep = lay_out(H, cage.V, 0.1)
    assert b is not None, rep
    assert rep["patchToLimit"]["max"] < 0.1 / 3 and rep["edgeAngle"]["max"] < 0.5, rep
    shape, free = subd.to_brep(b)
    assert free == 0 and BRepCheck_Analyzer(shape).IsValid()


def test_topology_fills_holes_the_printer_closes_and_says_so():
    # a 1 mm hole through a slab is under FDM's 2 mm: a cage that spans it
    # (genus 1 in, 0 out) has filled it, as the printer would, and says so;
    # a printable hole closed, a handle lost unaccounted, or a handle the
    # mesh has not are never kept
    slab = trimesh.creation.box([20.0, 20.0, 4.0])
    m = slab.difference(trimesh.creation.cylinder(radius=0.5, height=10.0, sections=16))
    plain = subd.quad_cage(slab, 300)
    small = [{"at": [0, 0, 0], "miss": 0.5, "kind": "hole", "diameter": 1.0, "printable": False}]
    t = subd.topology(m, plain, small, 2.0)
    assert (t["meshGenus"], t["cageGenus"], t["filledCount"], t["kept"]) == (1, 0, 1, True), t
    assert "printer closes it" in t["holesFilled"][0]["decision"]
    big = [dict(small[0], diameter=3.0, printable=True)]
    assert not subd.topology(m, plain, big, 2.0)["kept"]
    assert not subd.topology(m, plain, [], 2.0)["kept"]                # lost, none found, no bound
    t = subd.topology(m, plain, [], 2.0, bound=0.27)                    # no place misses by 0.27: under 0.54
    assert t["kept"] and t["filledUnseen"] == 1 and t["filledUnseenUnder"] == 0.54, t
    assert not subd.topology(m, plain, [], 2.0, bound=1.0)["kept"]
    t = subd.topology(slab, _frame_cage(), [], 2.0)                     # a handle made up
    assert t["cageGenus"] == 1 and not t["kept"] and "handle" in t["why"]


def _frame_cage():
    corners = np.array([[-2, -1], [2, -1], [2, 1], [-2, 1]], float)
    sec = np.array([corners[i] + (corners[(i + 1) % 4] - corners[i]) * j / 3 for i in range(4) for j in range(3)])
    ns, nv = len(sec), 24
    t = 2 * np.pi * np.arange(nv) / nv
    V = np.array([[(10 + x) * np.cos(a), (10 + x) * np.sin(a), z] for a in t for x, z in sec])
    Q = np.array([[j * ns + i, ((j + 1) % nv) * ns + i, ((j + 1) % nv) * ns + (i + 1) % ns, j * ns + (i + 1) % ns]
                  for j in range(nv) for i in range(ns)])
    return subd.Cage(V, Q)


def test_finer_grids_are_the_limit_one_level_finer():
    # a cube's cage (star points of valence 3) with a crease that turns at
    # a corner and a dart, subdivided so each face's open patch has a rim:
    # every face's grid one level finer, from its own patch, is the whole
    # cage's next level exactly
    from loadpath import subdlines

    V = np.array([[x, y, z] for x in (0, 10) for y in (0, 10) for z in (0, 10)], float)
    Q = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    c0 = subd.Cage(V, Q, sharp=np.array([[0, 1], [1, 3], [4, 6]]))
    h = subd.Hierarchy(c0, 2)
    c = subd.Cage(h.Pm @ c0.V, h.fine.Q, sharp=h.fine.E[h.fine.crease])
    H, H2 = subd.Hierarchy(c, 2), subd.Hierarchy(c, 3)
    fine = subdlines.finer_grids(H, c.V, np.arange(len(c.Q)), batch=16)
    X2 = (H2.M @ c.V)[H2.G]
    N2 = subdlines._one_sided(H2, X2, subd.grid_normals(H2, c.V))
    assert len(fine) == len(c.Q)
    for q, (X, N) in fine.items():
        assert np.abs(X - X2[q]).max() < 1e-9
        assert np.degrees(np.arccos(np.clip((N * N2[q]).sum(-1), -1, 1))).max() < 0.5
    # a face with four regular corners is one bicubic: its finer grid from H's samples alone
    XG = (H.M @ c.V)[H.G]
    val = np.bincount(c.Q.ravel(), minlength=c.n)
    reg = [q for q in range(len(c.Q)) if (val[c.Q[q]] == 4).all() and not c.crease[c.QE[q]].any()
           and not (c.sharpness[c.Q[q]] > 0).any()]
    got = [subdlines._bicubic_finer(XG[q]) for q in reg]
    assert sum(g is not None for g in got) > len(reg) // 2
    for q, g in zip(reg, got):
        if g is not None:
            assert np.abs(g[0] - X2[q]).max() < 1e-9
