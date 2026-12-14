"""sparse_cage: a valid, exactly symmetric, sparse all-quad cage whose
fitted limit surface is nearer the clean form than the lumpy mesh it was
laid on (benchmarks.generated, pitch 1.0; the distance to truth is
generated.to_truth's, both ways, against the truth marched at 0.5 mm)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import trimesh

from loadpath import sparsecage as sc
from loadpath import subd
from loadpath.benchmarks import generated as g


def _syms(info):
    s = [dict(kind="mirror", point=p, normal=n) for p, n in info["mirrors"]]
    if info["axis"]:
        s.append(dict(kind="axis", point=info["axis"][0], normal=info["axis"][1]))
    return s


def _limit(cage):
    H = subd.Hierarchy(cage)
    Q = H.fine.Q
    return trimesh.Trimesh(H.M @ cage.V, np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]), process=False)


_TRUTH = {}


def _to_truth(m, name, n=15000):
    """RMS distance to the clean form, both ways (generated.to_truth with the truth kept between tests)."""
    if name not in _TRUTH:
        _TRUTH[name] = g.truth(name, 0.5)
    t = _TRUTH[name]
    a = trimesh.sample.sample_surface(m, n, seed=0)[0]
    b = trimesh.sample.sample_surface(t, n, seed=0)[0]
    d = np.concatenate([np.linalg.norm(a - subd._closest(t, a, subd._edge_for(t))[0], axis=1),
                        np.linalg.norm(b - subd._closest(m, b, subd._edge_for(m))[0], axis=1)])
    return float(np.sqrt((d ** 2).mean()))


def _closed(cage):
    """A closed, oriented, manifold all-quad cage of genus 0 and its limit surface too."""
    tri = np.concatenate([cage.Q[:, [0, 1, 2]], cage.Q[:, [0, 2, 3]]])
    c = trimesh.Trimesh(cage.V, tri, process=False)
    lim = _limit(cage)
    return cage.Q.shape[1] == 4 and c.is_watertight and c.euler_number == 2 and lim.is_watertight and lim.volume > 0


def _mirror_error(cage):
    worst = 0.0
    for p in cage.mirrors:
        n, V = np.asarray(p["normal"]), cage.V
        R = V - 2 * ((V - p["point"]) @ n)[:, None] * n
        worst = max(worst, float(np.abs(R - V[p["index"]]).max()))
        assert (p["index"][p["index"]] == np.arange(len(V))).all()      # an involution
    return worst


def test_group_and_lattice():
    flip = lambda a: ((0, 1, 2), tuple(-1 if k == a else 1 for k in range(3)))      # noqa: E731
    assert len(sc._closure([])) == 1
    assert len(sc._closure([flip(1)])) == 2
    assert len(sc._closure([flip(0), flip(1)])) == 4
    G = sc._closure([flip(0), flip(1), ((1, 0, 2), (1, 1, 1))])
    assert len(G) == 8
    knots = sc._sym_knots([[0, 0.2, 0.5, 1], [0, 1], [0, 0.3, 1]], G)
    assert np.allclose(knots[0], [0, 0.2, 0.5, 0.8, 1]) and np.allclose(knots[0], knots[1])
    box = sc._Box(knots)
    # a closed, oriented all-quad cage with the cube's eight star points
    rng = np.random.default_rng(0)
    t = [k - 0.5 for k in box.t]
    V = np.stack([t[a][box.ijk[:, a]] for a in range(3)], 1)
    cage = subd.Cage(V, box.Q)
    assert int((cage.valence != 4).sum()) == 8 and (cage.valence[cage.valence != 4] == 3).all()
    tri = np.concatenate([box.Q[:, [0, 1, 2]], box.Q[:, [0, 2, 3]]])
    assert trimesh.Trimesh(V, tri, process=False).volume > 0            # outward
    # the group's average is exactly symmetric, and leaves a symmetric cage alone
    S = sc._symmetrize(V + 0.01 * rng.standard_normal(V.shape), box, G)
    for gg in G:
        assert np.abs(S[box.image(gg)] - S @ sc._matrix(gg).T).max() < 1e-14
    assert np.abs(sc._symmetrize(V, box, G) - V).max() < 1e-14


def test_form_error_takes_the_lumps_out():
    # mean^2 - scatter^2 / g: zero for pure noise, the offset^2 for an offset
    rng = np.random.default_rng(1)
    R = 0.3 * rng.standard_normal((2, 200000))
    est = (R.mean(0) ** 2 - R.var(0, ddof=1) / 2).mean()
    assert abs(est) < 3 * 0.3 ** 2 / np.sqrt(200000)
    R += 0.2
    est = (R.mean(0) ** 2 - R.var(0, ddof=1) / 2).mean()
    assert abs(est - 0.04) < 0.004


def test_scoring_grid_follows_new_controls_and_respects_creases_and_face_order():
    box = sc._Box([[0, 0.3, 1], [0, 1], [0, 1]])
    V = box.ijk.astype(float)
    moved = V.copy()
    moved[moved[:, 0] == 1, 0] = 1.4
    base = sc._score_grid(subd.Hierarchy(subd.Cage(V, box.Q), sc.LEVEL_S))
    for Q, sharp, reuse in ((box.Q, None, True), (box.Q, box.loop_sharp(0, [1]), False),
                            (box.Q[::-1], None, False)):
        H = subd.Hierarchy(subd.Cage(moved, Q, sharp=sharp), sc.LEVEL_S)
        grid = sc._score_grid(H, base)
        assert (grid is base) == reuse
        fresh = subd.Hierarchy(H.cage, grid[0].level)
        expected = fresh.M @ moved
        points = grid[0].M @ moved
        assert np.array_equal(points, expected)
        assert np.array_equal(subd._limit_normals(grid[0], points), subd._limit_normals(fresh, expected))
        face = np.zeros(len(points), int)
        face[fresh.G.reshape(len(Q), -1)] = np.arange(len(Q))[:, None]
        assert np.array_equal(grid[1], face)


def test_cage_projections_match_all_triangles_on_flats_slivers_and_clipped_rings():
    from loadpath import brep, closestjit
    if not closestjit.available():
        return
    rng = np.random.default_rng(72)
    # More overlapping triangles than the projection cache holds.
    tri = rng.uniform(-3, 3, (35, 3, 3))
    tri[0] = [[-5, -5, 0], [5, -5, 0], [0, 5, 0]]
    tri[16] = [[-4, 0, 1], [4, 0, 1], [0, 0.002, 1]]
    cell = 0.5
    grid = closestjit.Grid(tri, cell, brep._reps(tri, cell / 2))
    P = np.vstack([rng.uniform(-8, 8, (256, 3)), [0, 0.001, 1], [0, 0, 0]])
    cand = np.tile(np.arange(len(tri)), (len(P), 1))
    expected, ids = closestjit.closest_k(P, tri, cand)
    for radius in (1, int(grid.dims.max()) + 1):
        q, picked, done = grid.closest(P, max_ring=radius)
        assert done.any() and (not done.all() if radius == 1 else done.all())
        assert np.array_equal(picked[done], ids[done])
        assert np.array_equal(q[done], expected[done])
    # On a tie the first cell reached wins, even if its triangle number is higher.
    wall = np.array([[0., 0, 0], [0., 2, 0], [0., 0, 2]])
    tri = np.stack([wall + [4, 0, 0], wall])
    grid = closestjit.Grid(tri, 1., brep._reps(tri, 0.5))
    q, picked, done = grid.closest(np.array([[2., 0.5, 0.25]]))
    assert done[0] and picked[0] == 1 and np.array_equal(q[0], [0., 0.5, 0.25])


def test_mouse_sparse_symmetric_nearer_truth():
    mesh, info = g.generate("mouse", "typical", 0, 1.0)
    cage = sc.sparse_cage(mesh, info["lumps"], symmetry=_syms(info))
    r = cage.report
    assert r["route"] == "box" and _closed(cage), r
    assert r["stars"] == 8
    assert r["converged"] == (r["facesOver"] == 0)
    # today's pipeline lays 2317 quads on this mesh (subd.surface_mesh, measured 2026-12-12)
    assert r["quads"] * 10 <= 2317, r["quads"]
    assert _mirror_error(cage) < 1e-9
    assert (cage.mirror == cage.mirrors[0]["index"]).all()
    assert abs(abs(cage.mirrors[0]["normal"] @ np.array([0, 1.0, 0])) - 1) < 1e-9
    on = cage.mirror == np.arange(cage.n)
    assert on.any() and np.abs(cage.V[on, 1]).max() < 1e-9             # an edge loop on the plane
    # the lumps measured from the two sides' scatter, within a fifth of what was put in
    assert abs(r["sigma"] - info["lumps"]) < 0.2 * info["lumps"], r["sigma"]
    # nearer the clean form than the mesh it was laid on
    got, raw = _to_truth(_limit(cage), "mouse"), _to_truth(mesh, "mouse")
    assert got < 0.75 * raw, (got, raw)
    # the cage is the one the held-out half scores least, or a sparser one within the error of the difference;
    # a score is the squared distance to the form plus the lumps' own, so none is far under the lumps alone
    seen = [v for v in r["visited"] if "cv" in v]
    best = min(seen, key=lambda v: v["cv"])
    chosen, = [v for v in seen if v["chosen"]]
    assert len(seen) >= 3 and chosen["quads"] == r["quads"] and r["cv"] == chosen["cv"]
    assert chosen is best or (chosen["quads"] < best["quads"] and chosen["cvOver"] <= chosen["cvOverError"])
    assert all(v["cv"] > 0.5 * info["lumps"] ** 2 for v in seen)


def test_bottle_parallels_and_crease():
    mesh, info = g.generate("bottle", "mild", 0, 1.0)
    t = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    lip = dict(points=np.stack([12 * np.cos(t), 12 * np.sin(t), 150 + 0 * t], 1), closed=True, kind="crease")
    cage = sc.sparse_cage(mesh, info["lumps"], symmetry=_syms(info), lines=[lip])
    r = cage.report
    assert r["route"] == "box" and r["stars"] == 8 and not r["unaligned"] and _closed(cage), r
    assert len(cage.mirrors) == 4 and _mirror_error(cage) < 1e-9
    # the lip is a crease loop, a parallel: on the lip's circle
    sh = cage.V[np.unique(cage.sharp)]
    assert len(sh) >= 8
    assert np.abs(sh[:, 2] - 150).max() < 1.5 and np.abs(np.hypot(sh[:, 0], sh[:, 1]) - 12).max() < 1.5
    # every loop round the axis lies in one plane square to it, and on the
    # wall (off the two flat ends, where the loops turn from the caps'
    # squares into circles) it is a parallel: one radius
    z, rad = cage.V[:, 2], np.hypot(cage.V[:, 0], cage.V[:, 1])
    knots = r["knots"][2]
    levels = [rad[np.abs(z - k) < 1e-9] for k in np.unique(np.round(z, 9))]
    loops = [rr for rr in levels if len(rr) >= 8]
    assert len(loops) == len(knots) - 2, (len(loops), len(knots))
    wall = [rr for rr, k in zip(levels, np.unique(np.round(z, 9))) if len(rr) >= 8 and 5.0 < k < 145.0]
    assert len(wall) >= 4 and all(np.ptp(rr) < 0.02 * rr.mean() for rr in wall), [np.ptp(rr) / rr.mean() for rr in wall]
    got, raw = _to_truth(_limit(cage), "bottle"), _to_truth(mesh, "bottle")
    assert got < raw, (got, raw)


def test_remote_two_mirrors_and_debris_named():
    mesh, info = g.generate("remote", "typical", 0, 1.0)
    # a generator's floater beside the form: named in the report, not the form
    bit = trimesh.creation.icosphere(1, 1.0)
    bit.apply_translation([0, 0, 40])
    both = trimesh.util.concatenate([mesh, bit])
    cage = sc.sparse_cage(both, info["lumps"], symmetry=_syms(info))
    r = cage.report
    assert r["route"] == "box" and r["stars"] == 8 and _closed(cage), r
    assert len(r["dropped"]) == 1 and r["dropped"][0]["faces"] == len(bit.faces)
    assert len(cage.mirrors) == 2 and _mirror_error(cage) < 1e-9
    got, raw = _to_truth(_limit(cage), "remote"), _to_truth(mesh, "remote")
    assert got < 0.75 * raw, (got, raw)


def test_span_ripple_is_the_splines_own_and_sets_ten_spans_round_a_circle():
    from loadpath.classa import KINK_DEG

    # leading order theta^3 / 16; measured on the curve itself: a closed uniform cubic spline on a regular polygon
    assert abs(sc.span_ripple(0.05) / (0.05 ** 3 / 16) - 1) < 1e-3
    for n in (8, 10):
        th = 2 * np.pi / n
        c = np.exp(1j * th * np.arange(n))
        t = np.linspace(0, 1, 201)
        b1 = np.stack([-(1 - t) ** 2, 3 * t ** 2 - 4 * t, -3 * t ** 2 + 2 * t + 1, t ** 2]) / 2.0
        b2 = np.stack([1 - t, 3 * t - 2, -3 * t + 1, t])
        w = c[[n - 1, 0, 1, 2]]
        d1, d2 = w @ b1, w @ b2
        k = (d1.real * d2.imag - d1.imag * d2.real) / np.abs(d1) ** 3
        arc = np.abs(d1).mean()
        assert abs((k.max() - k.min()) * arc / 2 - sc.span_ripple(th)) < 1e-6
        assert (sc.span_ripple(th) < np.radians(KINK_DEG)) == (n == 10)
    lim = sc.span_turn_limit()
    assert 2 * np.pi / 10 < lim < 2 * np.pi / 9


def test_empty_draw_after_quad_cleanup_retries_instead_of_aborting_the_fit():
    source = trimesh.creation.box()
    valid = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1],
                      [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])

    def lay(n):
        f = np.array([[0, 1, 1, 2]]) if n < 6 else valid
        return subd._cage_from_quads(source, source.vertices, f), None

    report = {}
    cage, _, asked = sc._recover_layout(source, lay, 2, 6, report, None)
    assert asked == len(cage.Q) == 6
    assert [r["requested"] for r in report["layoutRetries"]] == [2]


def test_torn_layout_retry_preserves_handles_and_respects_face_budget():
    from unittest.mock import patch

    # A 74-sided extraction tear is already too large to repair.
    # Splitting the same quads would only make a 148-sided tear.
    i = np.arange(74)
    v = np.c_[np.cos(i * 2*np.pi / 74), np.sin(i * 2*np.pi / 74), np.zeros(74)]
    vertices = np.vstack([v, v + [0, 0, 1]])
    j = np.roll(i, -1)
    side = np.c_[i, j, j+74, i+74]
    source = trimesh.creation.torus(20., 6., major_sections=74, minor_sections=4)
    with patch.object(subd, "_split_quads", side_effect=AssertionError("tear doubles")):
        try:
            subd._cage_from_quads(source, vertices, side)
        except subd.CageHole as exc:
            assert exc.sides == 74
        else:
            raise AssertionError("an open cylinder cannot be a cage")

    # The first closed replacement has lost the handle. The next
    # density at the budget keeps it.
    cube = subd.Cage(trimesh.creation.box().vertices, np.array([
        [0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]))
    rings = np.arange(74*4).reshape(74, 4)
    a, b = rings, np.roll(rings, -1, axis=0)
    quads = np.stack([a, b, np.roll(b, -1, axis=1), np.roll(a, -1, axis=1)], axis=2)
    torus = subd.Cage(source.vertices, quads.reshape(-1, 4))

    # An unbroken layout can still invent or lose a handle.
    assert sc._layout_rank(cube, (0, 1), 0.2) < sc._layout_rank(torus, (0, 1), 0.1)
    assert sc._layout_rank(torus, (1, 1), 0.2) < sc._layout_rank(cube, (1, 1), 0.1)
    assert sc._layout_rank(torus, (1, 1), 0.1) < sc._layout_rank(torus, (1, 1), 0.2)

    def lay(n):
        if n == 24:
            raise subd.CageHole(74)
        return (torus if n >= 296 else cube), None

    def pinched(n):
        if n < 296:
            # Duplicating a face puts three quads on each of its edges.
            return subd.Cage(cube.V, np.vstack([cube.Q, cube.Q[0]])), None
        return torus, None

    assert sc._recover_layout(source, pinched, 74, 296, {}, None)[0] is torus
    report = {}
    cage, _, asked = sc._recover_layout(source, lay, 24, 296, report, None)
    assert cage is torus and asked == 296
    assert [r["requested"] for r in report["layoutRetries"]] == [24, 96]
    try:
        sc._recover_layout(source, lay, 24, 128, {}, None)
    except sc.LayoutRejected as exc:
        assert "handle" in str(exc)
    else:
        raise AssertionError("a closed cage with a filled hole is not a recovery")


def test_falls_back_and_says_so():
    torus = trimesh.creation.torus(20.0, 6.0, major_sections=48, minor_sections=24)
    cage = sc.sparse_cage(torus, 0.5)
    r = cage.report
    assert r["route"] == "quad_cage" and "genus" in r["fallback"], r
    assert cage.mirror is None and cage.mirrors == []
    assert cage.Q.shape[1] == 4 and len(cage.Q) == r["quads"]
    tri = np.concatenate([cage.Q[:, [0, 1, 2]], cage.Q[:, [0, 2, 3]]])
    assert trimesh.Trimesh(cage.V, tri, process=False).is_watertight


def test_the_quad_route_when_asked_and_why():
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=20.0)           # a form the box route would take
    cage = sc.sparse_cage(sphere, 0.5, route="quad_cage", fallback="the box cage's result lost the shape")
    r = cage.report
    assert r["route"] == "quad_cage" and r["fallback"] == "the box cage's result lost the shape", r
    assert cage.mirror is None and "visited" not in r
    try:
        sc.sparse_cage(sphere, 0.5, route="box")
        raise AssertionError("an unknown route is an error")
    except ValueError:
        pass


def _scored(quads, held, blocks):
    return dict(quads=quads, cv=float(held.mean()), _e=held, _blocks=blocks)


def test_the_held_out_half_picks_the_cage_and_a_denser_one_that_follows_lumps_loses():
    """The selection on scores built from known parts (no cage laid, so no
    machine's layout in it): 60 lumps of 300 samples, independent on the
    two halves; a fit's held-out score is (other half's lump - what the fit
    kept of its own half's lump - the form it missed)^2."""
    rng = np.random.default_rng(0)
    blocks = np.repeat(np.arange(60), 300)
    own, other = rng.normal(0, 0.35, 60)[blocks], rng.normal(0, 0.35, 60)[blocks]

    def held(follows, missed):
        return (other - follows * own - missed) ** 2
    sparse, dense = _scored(32, held(0.1, 0.0), blocks), _scored(112, held(0.7, 0.0), blocks)
    # the denser cage is the worse one (it keeps 0.7 of its half's lumps): the sparse one stands
    assert dense["cv"] > sparse["cv"]
    assert sc._select([dense, sparse]) is sparse
    # a sparse cage that misses the form by more than the lumps hide: the denser one, whatever the count
    blunt, fine = _scored(24, held(0.05, 0.5), blocks), _scored(64, held(0.2, 0.0), blocks)
    assert sc._select([blunt, fine]) is fine and blunt["cvOver"] > blunt["cvOverError"] > 0
    # two the held-out half cannot tell apart (the denser better by less than the standard error of
    # the difference): the sparser, the smallest model not distinguishable from the best
    b = _scored(80, held(0.2, 0.0), blocks)
    a = _scored(40, b["_e"] + 0.001 + 0.02 * np.where(blocks % 2, 1.0, -1.0), blocks)    # 0.001 +- 0.02 / sqrt(60)
    assert b["cv"] < a["cv"] and sc._select([a, b]) is a and 0 < a["cvOver"] <= a["cvOverError"]
    assert sc._select([]) is None


def _domes(pitch=1.0):
    """A plate with two domes standing on it, marched from its distance
    field: between the domes the form is under any plane through both (a
    car's body between its wheels)."""
    lo = np.array([-46.37, -26.37, -9.37])                 # (off the lattice: no face of the plate on a grid plane)
    X = np.stack(np.meshgrid(*[np.arange(lo[k], -lo[k] + 20.0 * (k == 2) + pitch, pitch) for k in range(3)], indexing="ij"), -1)
    q = np.abs(X) - np.array([36.0, 16.0, 1.0])
    plate = np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(-1), 0.0) - 4.0
    F = plate
    for cx in (-20.0, 20.0):
        F = np.minimum(F, np.linalg.norm(X - np.array([cx, 0.0, 6.0]), axis=-1) - 12.0)
    return g._march(F, lo, pitch)


def test_a_section_in_pieces_is_joined_along_the_mesh():
    """Two points on the two domes: the plane through them above the plate
    cuts the form in two rings. The edge between them is then the path on
    the mesh that leaves the plane least (down one dome, over the plate, up
    the other), not a refusal."""
    m = _domes()
    edge = subd._edge_for(m)
    c0, c1 = subd._closest(m, np.array([[-36.0, 0.0, 10.0], [36.0, 0.0, 10.0]]), edge)[0]
    c1[2] = c0[2]
    assert c0[2] > 8 and abs(c0[0]) > 30                                   # on the outer flanks, above the plate
    C = sc._section_path(m, c0, c1, np.array([0.0, 1.0, 0.0]))            # the horizontal plane through both
    assert len(C) == sc.CURVE and np.allclose(C[0], c0) and np.allclose(C[-1], c1)
    d = np.linalg.norm(subd._closest(m, C, edge)[0] - C, axis=1)
    step = float(np.median(m.edges_unique_length))
    assert d.max() < step                                                  # on the mesh all the way
    assert 5.0 - step < C[:, 2].min() < 5.0 + step                         # by way of the plate's top (z = 5), no lower
    assert C[:, 2].max() < c0[2] + step                                    # and not over the domes


def test_charts_lay_every_face_without_a_fold_where_sections_cannot():
    """The six faces' maps on the form with domes: each a disc on the unit
    square with no triangle turned over (Tutte), and a lattice read off
    them lies on the mesh, its quads all facing out."""
    m = _domes()
    A, o, gens = sc._frame(m, [dict(kind="mirror", point=[0, 0, 0], normal=[1.0, 0, 0]),
                               dict(kind="mirror", point=[0, 0, 0], normal=[0, 1.0, 0])])
    G = sc._closure(gens)
    mf = trimesh.Trimesh((m.vertices - o) @ A.T, m.faces, process=False)
    step = float(np.median(mf.edges_unique_length))
    lay = sc._layout(mf, G, 0.3, [], 2 * step)
    faces, paths = sc._charts(mf, lay)
    assert len(faces) == 6 and len(paths) == 12
    area = 0.0
    for uv, X, F in faces.values():
        assert uv.min() > -1e-9 and uv.max() < 1 + 1e-9
        e1, e2 = uv[F[:, 1]] - uv[F[:, 0]], uv[F[:, 2]] - uv[F[:, 0]]
        a = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        assert (a > 0).all() or (a < 0).all()                              # no triangle of the map turned over
        area += abs(a.sum()) / 2
    assert abs(area - 6.0) < 1e-6                                          # the six squares, covered once
    assert sum(len(F) for _, _, F in faces.values()) == len(mf.faces)
    box = sc._Box([np.linspace(0, 1, n + 1) for n in (6, 4, 4)])
    V0 = box.positions(mf, lay["curves"], lay["axis"], {}, {}, (faces, paths))
    q, nq = subd._closest(mf, V0, subd._edge_for(mf))
    assert np.linalg.norm(V0 - q, axis=1).max() < 1e-6
    H = subd.Hierarchy(subd.Cage(V0, box.Q), sc.LEVEL_S)
    assert len(subd._folds(H, V0)) == 0
    # the domes are in the lattice: vertices up on them, not only round their feet
    assert (V0 @ A + o)[:, 2].max() > 12


def test_the_search_stops_at_max_quads_and_says_so():
    m = _domes()
    syms = [dict(kind="mirror", point=[0, 0, 0], normal=[1.0, 0, 0]), dict(kind="mirror", point=[0, 0, 0], normal=[0, 1.0, 0])]
    cage = sc.sparse_cage(m, 0.02, symmetry=syms, max_quads=64)
    r = cage.report
    assert r["route"] == "box" and r["quads"] <= 64 and r["stars"] == 8
    assert r["stopped"] == "64 quads" and not r["converged"] and r["facesOver"] > 0
    assert all(v["quads"] <= 64 for v in r["visited"])



def test_the_search_stops_when_its_own_error_curve_cannot_reach_the_tolerance_in_the_quads_allowed():
    """The accepted rounds' (quads, form error) as measured 2026-12-13: a sealed car body's box search (error
    falls as quads^-0.66: some 14000 quads for the 0.10 mm it was laid to, 400 allowed) and the bench's
    bottles, whose search converges (steeply: 1.5 mm at 40 quads, 0.2 at 128). The car stops after its fourth
    round; no prefix of a bench search stops."""
    car = [(24, 6.015), (40, 5.342), (72, 3.135), (112, 2.296)]
    assert sc._out_of_reach(car[:3], 0.10, 400) is None            # three rounds: the bound is too wide to say
    why = sc._out_of_reach(car, 0.10, 400)
    assert why and "out of reach" in why and "quads^-0.6" in why
    assert sc._out_of_reach(car, 0.17, 240)
    assert sc._out_of_reach([(24, 6.0)], 0.1, 400) is None and sc._out_of_reach(car, 0.1, None) is None
    for tol, run in ((0.14, [(40, 1.478), (72, 0.865), (128, 0.203), (192, 0.111)]),
                     (0.14, [(40, 1.371), (72, 0.915), (120, 0.234), (256, 0.16), (352, 0.124)]),
                     (0.10, [(56, 0.34), (88, 0.135), (120, 0.073)])):
        for k in range(1, len(run) + 1):
            assert sc._out_of_reach(run[:k], tol, 400) is None, (tol, run[:k])

def test_the_quad_cage_route_is_exactly_symmetric_in_a_mirror_plane_given():
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
    m.apply_scale([40.0, 22.0, 14.0])
    m.vertices[:, 2] += 0.004 * m.vertices[:, 0] ** 2                      # bent: only y = 0 is a mirror plane
    c = sc.sparse_cage(m, 0.1, symmetry=[{"kind": "mirror", "point": [0, 0, 0], "normal": [0, 1, 0]}],
                               route="quad_cage")
    assert c.report["route"] == "quad_cage" and c.report["mirrored"] and c.mirror is not None
    assert np.abs(c.V[c.mirror] - c.V * [1, -1, 1]).max() < 1e-9
    assert np.abs(c.V[c.mirror == np.arange(len(c.V)), 1]).max() < 1e-12

def test_a_split_adds_no_star_point_and_keeps_the_mirror():
    import trimesh
    from loadpath import subd
    m = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
    m.apply_scale([40.0, 22.0, 14.0])
    p, n = np.zeros(3), np.array([0.0, 1.0, 0.0])
    c, mir = subd.mirrored_quad_cage(m, 120, p, n, cancel=True)
    c2, mir2 = sc._split(c, mir, p, n)
    assert len(c2.Q) == 4 * len(c.Q) and (c2.valence != 4).sum() == (c.valence != 4).sum()
    assert np.abs(c2.V[mir2] - c2.V * [1, -1, 1]).max() < 1e-9 and (mir2[mir2] == np.arange(len(mir2))).all()

def _cut_box(pitch=1.0, depth=3.0):
    """A crisp form whose edges end on it: a 100 x 60 x 30 box rounded by 8 mm, each long top edge cut by a
    flat 3 mm deep. A cut has two sharp 45 degree edges (one on the side at z = 6.07, one on the top at
    |y| = 21.07) that run 84 mm and end on the rounded corners. Returns the mesh and the four edges."""
    from loadpath.benchmarks.generated import _march

    lo = np.array([-54.0, -34.0, -19.0]) + np.array([0.123, 0.217, 0.331]) * pitch       # no grid node on a face
    X, Y, Z = np.meshgrid(*[np.arange(lo[i], -lo[i] + 2 * pitch, pitch) for i in range(3)], indexing="ij")
    q = np.stack([np.abs(X) - 42.0, np.abs(Y) - 22.0, np.abs(Z) - 7.0], -1)
    box = np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - 8.0
    d = (22.0 + 7.0) / np.sqrt(2.0) + 8.0 - depth
    m = _march(np.maximum(box, (np.abs(Y) + Z) / np.sqrt(2.0) - d), lo, pitch)
    x = np.linspace(-40.0, 40.0, 81)
    lines = [np.stack([x, np.full(81, sy * yy), np.full(81, zz)], 1)
             for sy in (-1, 1) for yy, zz in ((30.0, d * np.sqrt(2.0) - 30.0), (d * np.sqrt(2.0) - 15.0, 15.0))]
    return m, lines


def test_an_edge_that_ends_on_the_form_is_a_crease_that_ends_at_a_lattice_vertex():
    from scipy.spatial import cKDTree

    m, lines = _cut_box()
    syms = [dict(kind="mirror", point=(0, 0, 0), normal=n) for n in ((1, 0, 0), (0, 1, 0))]
    got = {}
    for kind in ("crease", "ridge"):
        got[kind] = sc.sparse_cage(m, 0.1, symmetry=syms, lines=[dict(points=P, closed=False, kind=kind) for P in lines],
                                   max_quads=200)
    cage, rep = got["crease"], got["crease"].report
    # the faces' maps are laid for the lines' sake, and every line has a loop on it
    assert rep["route"] == "box" and rep["charts"] == "crease lines to carry", rep.get("charts")
    assert rep["carried"] == [0, 1, 2, 3] and rep["unaligned"] == [], (rep["carried"], rep["unaligned"])
    # creases along the lines only, each ending inside a face at a vertex (a dart), none met by another
    sh = cage.sharpness
    assert cage.crease.sum() >= 4 and (sh == 1).sum() >= 4 and not (sh > 2).any(), (int(cage.crease.sum()), np.bincount(sh))
    on = np.unique(cage.sharp)
    off = cKDTree(np.concatenate(lines)).query(cage.V[on])[0]
    assert off.max() < 2.0 * float(np.median(m.edges_unique_length)), off.max()         # on the edge, to the mesh's own edges
    assert np.abs(cage.V[on, 0]).max() < 40.0 + 1e-6                                   # and never past its end
    # as symmetric as the cage's points
    pairs = {tuple(sorted(e)) for e in cage.sharp.tolist()}
    for pl in cage.mirrors:
        assert {tuple(sorted(e)) for e in pl["index"][cage.sharp].tolist()} == pairs
    # the same search with the lines taken smooth misses the form by more
    assert got["ridge"].report.get("charts") is None and not got["ridge"].crease.any()
    assert rep["formError"] < got["ridge"].report["formError"], (rep["formError"], got["ridge"].report["formError"])


def test_housing_perforated_plate_recovers_the_same_bore_in_a_rotated_frame():
    import tempfile
    from loadpath import classa, housingfit, step
    from loadpath.stepedit import Model

    m = trimesh.creation.annulus(2., 6., 1., sections=64)
    m.apply_transform(trimesh.transformations.rotation_matrix(.3, [.8, .3, .2]))
    m.apply_translation([32., 21., 6.])
    shape, report = housingfit.recover(m, .1)
    assert report["seats"] == 2 and report["walls"] == 8 and report["openings"] == 1
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ring.step")
        step.write_step(shape, path, decimals=None, verify=True)
        back = Model.read(path)
    assert back.solids == 1 and not back.open and len(back.faces) == 10
    assert classa.check(back.shape, samples=36, grid=36)["pass"]


def test_housing_declines_a_faceted_torus_without_a_flat_seat():
    from loadpath import housingfit

    m = trimesh.creation.torus(major_radius=15., minor_radius=4., major_sections=20, minor_sections=12)
    assert m.is_volume and m.euler_number == 0
    assert housingfit.recover(m, .1) is None


def test_housing_layout_respects_an_opening_through_tapered_walls():
    from unittest.mock import patch
    from loadpath import housingfit, productfit, resurface, selfx
    from loadpath.stepedit import Model

    m = trimesh.creation.annulus(2., 6., 2., sections=64)
    m.vertices[:, :2] *= 1. + m.vertices[:, 2:] * .08
    assert m.is_volume and m.euler_number == 0
    with patch.object(sc, "QUADS_DENSE", 96):
        shape, report = housingfit.recover(m, .1)
    assert report["paired"] and report["corners"] and report["openings"] == 1
    model = Model(shape)
    assert model.solids == 1 and not model.open and len(model.faces) < len(m.faces)
    result = productfit._skin(model, .01)
    assert result.is_volume and result.euler_number == m.euler_number
    assert not len(selfx.crossing_faces(result.vertices, result.faces, np.arange(len(result.faces))))
    for a, b in ((m, result), (result, m)):
        assert resurface.deviation(a, b)["rms"] < .1


def test_housing_rechecks_a_local_refit_and_never_publishes_crossed_walls():
    import tempfile
    from pathlib import Path
    from unittest.mock import patch
    from loadpath import productfit, selfx

    m = trimesh.creation.annulus(2., 6., 2., sections=64)
    m.vertices[:, :2] *= 1. + m.vertices[:, 2:] * .08
    skin, crossings = productfit._skin, selfx.crossing_faces
    reads = []

    def read(*args):
        surface = skin(*args)
        reads.append(surface)
        return surface

    def check(v, f, ids):
        # Simulate an alternate diagonal on STEP readback only. The
        # panel layout and the second readback still use the real test.
        if reads and v is reads[-1].vertices and (persistent or len(reads) == 1):
            return np.array([0, 1])
        return crossings(v, f, ids)

    with tempfile.TemporaryDirectory() as tmp, patch.object(sc, "QUADS_DENSE", 96), \
            patch.object(productfit, "_skin", read), patch.object(selfx, "crossing_faces", check):
        out = Path(tmp) / "part.step"
        persistent = False
        result = productfit.recover(m, out, .1, "A", True, None)
        assert len(reads) == 2 and result["patches"]["crossingTrianglesRefitted"] == 2
        assert result["shapeGate"]["pass"] and result["inspection"]["basis"] == "step"
        previous = out.read_bytes()
        reads.clear()
        persistent = True
        assert productfit.recover(m, out, .1, "A", True, None) is None
        assert len(reads) == 2 and out.read_bytes() == previous



_WORKQUEUE_DRAWS = """
import numpy as np, numba as nb, trimesh
from loadpath import pools, sparsecage as sc

@nb.njit(parallel=True)
def _warm(x):
    out = np.empty(len(x))
    for i in nb.prange(len(x)):
        out[i] = x[i]
    return out

_warm(np.ones(8))
assert pools.threading_layer() == "workqueue", pools.threading_layer()
sphere = trimesh.creation.icosphere(subdivisions=4, radius=20.0)
cage = sc.sparse_cage(sphere, 0.5, route="quad_cage", fallback="the box cage's result lost the shape")
assert cage.report["route"] == "quad_cage"
print("ok")
"""


def test_quad_route_draws_under_workqueue_do_not_abort():
    """The quad_cage route's seeded draws run on Python threads, and under
    numba's workqueue layer (pip numba on macOS without libomp) two draws in
    parallel kernels at once aborted the process: an Edit-ready pod died
    there with no traceback. The draws take pools.pool, serial under it."""
    import importlib.util
    import subprocess

    if importlib.util.find_spec("numba") is None:
        return
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    env = dict(os.environ, NUMBA_THREADING_LAYER="workqueue", PYTHONPATH=root)
    env.pop("LOADPATH_THREADS", None)
    r = subprocess.run([sys.executable, "-c", _WORKQUEUE_DRAWS], env=env, capture_output=True, text=True,
                       timeout=600, check=False)
    assert r.returncode == 0, (r.returncode, r.stdout[-2000:], r.stderr[-4000:])
    assert "ok" in r.stdout


def test_local_prior_learns_the_nonplanar_net_and_keeps_the_plane():
    from loadpath.benchmarks import local_prior as prior

    rng = np.random.default_rng(18)
    z = rng.normal(size=(36, len(prior.GRID), len(prior.GRID)))
    # A known map halves only deviations from the best fitting plane.
    u, v = np.meshgrid(prior.GRID, prior.GRID, indexing="ij")
    design = np.column_stack([np.ones(u.size), u.ravel(), v.ravel()])
    plane = design @ np.linalg.lstsq(design, z.reshape(len(z), -1).T, rcond=None)[0]
    clean = (z + plane.T.reshape(z.shape)) / 2
    weights = prior.train(z, clean)
    assert weights.shape == (13, 16)
    B = prior._basis(3, prior.GRID)
    poles = rng.normal(size=(4, 4))
    noise = B @ poles @ B.T
    noise -= (design @ np.linalg.lstsq(design, noise.ravel(), rcond=None)[0]).reshape(u.shape)
    tilted = 4. + u - 2.*v
    result = prior.predict(tilted + noise, weights)
    assert result.shape == (4, 4, 3)
    for k, target in enumerate(((u-.5)*prior.WIDTH, (v-.5)*prior.WIDTH, tilted+.5*noise)):
        np.testing.assert_allclose(B @ result[..., k] @ B.T, target, atol=1e-11)


def test_local_prior_scores_staggered_rays_and_returns_world_poles():
    from loadpath.benchmarks import local_prior as prior

    mesh = trimesh.creation.box(extents=[80., 80., 80.])
    batch = prior._patches(mesh, mesh, 5, test=True)
    assert batch.truth.shape == (len(batch.scan), len(prior.CHECK), len(prior.CHECK))
    assert set(prior.GRID).isdisjoint(prior.CHECK)
    assert set(prior.TRAIN).isdisjoint(prior.TEST)
    weights = np.zeros((13, 16))
    errors, poles, _ = prior._score(batch, weights)
    np.testing.assert_allclose(prior.predict_mesh(mesh, weights, seed=5), poles, atol=1e-10)
    for residual in errors.values():
        np.testing.assert_allclose(residual, 0., atol=1e-10)
    np.testing.assert_allclose(poles.mean((1, 2)), batch.sites, atol=1e-10)
    np.testing.assert_allclose(poles[:, -1, 0] - poles[:, 0, 0], prior.WIDTH * batch.frames[:, 0], atol=1e-10)


if __name__ == "__main__":
    import time

    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t0 = time.time()
            fn()
            print(f"{name} ok {time.time() - t0:.1f}s")
