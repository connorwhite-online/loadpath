"""fair_fit against the generated-mesh bench's truth: closer than the mesh
and than a least-squares fit, fairer, the lumps read from the data, and
the structure held (exact symmetry, creases on their lines, a plane flat)."""
import numpy as np

from loadpath import fairfit as ff
from loadpath import subd
from loadpath.benchmarks import generated as g


def test_curvature_frame_on_packed_grids_and_active_sites():
    import warnings

    rng = np.random.default_rng(24)
    # A skew tangent frame with both normal and tangential higher derivatives.
    rows = rng.normal(size=(37, 9, 3))
    rows[:, 0] += [5., 0., 1.]
    rows[:, 1] += [2., 4., 0.]
    grid = np.ascontiguousarray(rows.transpose(1, 2, 0)).transpose(2, 0, 1)
    assert grid[:, 0].flags.f_contiguous
    grid.setflags(write=False)
    # Local peak windows gather just the new sites, with XYZ contiguous.
    # Include a lone survivor and an uneven batch after masking.
    active = grid[np.arange(len(grid)) % 3 != 0]
    active.setflags(write=False)
    for jets in (grid, grid[::-2], rows[:2], active[:1], active, rows + 1.e-30j*grid):
        su, sv = jets[:, 0], jets[:, 1]
        normal = np.cross(su, sv)
        area = np.sqrt(np.einsum("ij,ij->i", normal, normal))
        t, da, (n, e, f, form) = ff._Exact.tensor(jets, frame=True)
        # C3 peak searches use just the tensor. The packed loop must
        # agree with the full NumPy frame down to the reduction order.
        tensor, weight = ff._Exact.tensor(jets)
        np.testing.assert_array_equal(tensor, t)
        np.testing.assert_array_equal(weight, da)
        # The ray projections depend on layout as well as the frame values.
        tensor, weight, basis = ff._Exact.tensor(jets, frame=True, packed_frame=True)
        for got, want in zip((tensor, weight, *basis), (t, da, n, e, f, form)):
            assert got.strides == want.strides
            np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(da, area)
        np.testing.assert_array_equal(n, normal / area[:, None])
        np.testing.assert_allclose(np.cross(e, f), n, atol=1.e-14, rtol=1.e-14)
        # The graph reports the same form and curvature rates in a local
        # orthonormal basis. Feed it point-major jets as in a peak search.
        graph, _ = ff._Exact.tensor(np.ascontiguousarray(jets), graph=True)
        np.testing.assert_allclose(form, graph[:, 2:5], atol=1.e-14, rtol=1.e-13)
        np.testing.assert_allclose(t, graph[:, 5:], atol=1.e-14, rtol=1.e-13)

    singular = grid.copy(order="K")
    singular[3, 1] = singular[3, 0]
    with np.errstate(invalid="raise"), np.testing.assert_raises(FloatingPointError):
        ff._Exact.tensor(singular)
    with np.errstate(invalid="warn"), warnings.catch_warnings(record=True) as reports:
        warnings.simplefilter("always", RuntimeWarning)
        bad, _ = ff._Exact.tensor(singular)
    assert any(r.category == RuntimeWarning for r in reports)
    assert np.isnan(bad[3]).all()

    # The connection term can underflow even when every result is finite.
    tiny = np.zeros_like(grid)
    tiny[:, 0, 0] = tiny[:, 1, 1] = 1.
    tiny[:, 2, 0] = tiny[:, 2, 2] = 1.e-240
    with np.errstate(under="warn"), warnings.catch_warnings(record=True) as reports:
        warnings.simplefilter("always", RuntimeWarning)
        flat, _ = ff._Exact.tensor(tiny)
    assert any("underflow" in str(r.message) for r in reports)
    assert np.isfinite(flat).all()


def test_cage_highlight_gradient_and_skew_frame():
    import trimesh

    cage, _ = box_cage(trimesh.creation.icosphere(radius=10), (2, 2, 2))
    H = subd.Hierarchy(cage, 1)
    X = ff._Exact(H)
    # z = x² + xy + 2y² in the skew parameters x=2u+v, y=3v.
    D = np.zeros((1, 9, 3))
    D[0, :2, :2] = [[2, 0], [1, 3]]
    D[0, 2:5, 2] = [8, 10, 44]
    jets, area = X.tensor(D, graph=True)
    np.testing.assert_allclose(jets, [[0, 0, 2, 1, 4, 0, 0, 0, 0]])
    np.testing.assert_allclose(area, [6])
    rng = np.random.default_rng(42)
    P = cage.V + .05 * rng.standard_normal(cage.V.shape)
    step = rng.standard_normal(P.shape)
    r, J = X.linearise(P, "highlight")
    h = 1e-6
    diff = (X.energy(P+h*step, "highlight") - X.energy(P-h*step, "highlight")) / (2*h)
    np.testing.assert_allclose(2*r @ (J @ ff._v(step)), diff, rtol=1e-5)
    assert np.isfinite(r).all() and np.linalg.norm(r) > 0


def box_cage(mesh, k):
    """A box of k[0] x k[1] x k[2] quads round the mesh, its points dropped
    onto it: a cage that is mirror-symmetric in its layout about the
    box's three mid-planes. Returns (cage, integer grid coordinates)."""
    idx, V, Q = {}, [], []

    def vid(p):
        if p not in idx:
            idx[p] = len(V)
            V.append(p)
        return idx[p]
    for ax in range(3):
        u, v = (ax + 1) % 3, (ax + 2) % 3
        for side in (0, k[ax]):
            for a in range(k[u]):
                for b in range(k[v]):
                    c = []
                    for da, db in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = [0, 0, 0]
                        p[ax], p[u], p[v] = side, a + da, b + db
                        c.append(vid(tuple(p)))
                    Q.append(c if side else c[::-1])
    G = np.array(V)
    lo, hi = mesh.bounds
    P = lo + (hi - lo) * G / np.array(k)
    return subd.Cage(subd._closest(mesh, P, subd._edge_for(mesh))[0], np.array(Q)), G


def mirror_pairs(G, k, axis):
    """Each grid point's image in the box's mid-plane across `axis`."""
    key = {tuple(p): i for i, p in enumerate(G.tolist())}
    R = G.copy()
    R[:, axis] = k[axis] - R[:, axis]
    return np.array([key[tuple(p)] for p in R.tolist()])


def truth_rms(H, name):
    return g.to_truth(ff.limit_mesh(H), name, pitch=1.0, n=6000)["rms"]


MOUSE = {}


def mouse():
    if not MOUSE:
        mesh, info = g.generate("mouse", "typical", 0, pitch=1.0)
        MOUSE.update(mesh=mesh, info=info, off=g.to_truth(mesh, "mouse", pitch=1.0, n=6000)["rms"])
    return MOUSE


def test_closer_to_truth_and_fairer_than_the_mesh_and_than_least_squares():
    import trimesh

    m = mouse()
    k = (12, 8, 4)
    cage, _ = box_cage(m["mesh"], k)
    V0 = cage.V.copy()
    cell = float(np.linalg.norm(V0[cage.E[:, 0]] - V0[cage.E[:, 1]], axis=1).mean())
    _, H0 = subd.fit_cage(subd.Cage(V0, cage.Q), m["mesh"], level=2)
    _, H1, r1 = ff.fair_fit(subd.Cage(V0, cage.Q), m["mesh"], sigma=m["info"]["lumps"])
    d0, d1 = truth_rms(H0, "mouse"), truth_rms(H1, "mouse")
    assert d1 < d0 < m["off"], (m["off"], d0, d1)
    # the skin: limit points more than a cage edge above the base. Below that this cage, which has no
    # loop along the base's 2 mm edge, rounds the edge off the more the fairer it is (measured: 0.23 mm
    # there by least squares on the mesh without lumps, 0.41 at the weight the lumps ask for), and that
    # is the cage's error to mend (sparse_cage lays a loop there), not the weight's
    truth = g.truth("mouse", 1.0)

    def skin(H):
        P = H.M @ H.cage.V
        return float(np.sqrt((trimesh.proximity.closest_point(truth, P[P[:, 2] > cell])[1] ** 2).mean()))
    s0, s1 = skin(H0), skin(H1)
    assert s1 < 0.8 * s0, (s0, s1)
    v0, v1 = ff.curvature_variation(H0)["variation"], r1["curvatureVariation"]["after"]["variation"]
    assert v1 < 0.7 * v0, (v0, v1)
    # the residual it leaves is the residual lumps of that size would leave of themselves
    assert 0.7 < r1["residual"] / r1["expectedResidual"] < 1.4, r1
    print("  truth: mesh %.3f, fit_cage %.3f, fair_fit %.3f; skin %.3f -> %.3f; variation %.3f -> %.3f"
          % (m["off"], d0, d1, s0, s1, v0, v1))


def test_lumps_are_read_from_the_data_and_from_the_mirror():
    m = mouse()
    cage, _ = box_cage(m["mesh"], (12, 8, 4))
    V0 = cage.V.copy()
    _, H, r = ff.fair_fit(subd.Cage(V0, cage.Q), m["mesh"])
    # 0.4 mm in the field; on the surface the mesh is `off` from the truth, lumps and lean together
    assert 0.6 * m["off"] < r["sigma"] < 1.5 * m["off"], (r["sigma"], m["off"])
    assert 0.5 * 12.0 < r["wavelength"] < 2.0 * 12.0, r["wavelength"]
    assert truth_rms(H, "mouse") < 0.9 * m["off"]
    sym = [dict(kind="mirror", point=p, normal=n) for p, n in m["info"]["mirrors"]]
    _, H, r = ff.fair_fit(subd.Cage(V0, cage.Q), m["mesh"], symmetry=sym)
    assert r["noise"] == "image mismatch" and r["symmetric"] == "images" and "note" in r
    assert 0.75 * 0.4 < r["sigma"] < 1.25 * 0.4, r["sigma"]
    assert 0.7 * 12.0 < r["wavelength"] < 1.4 * 12.0, r["wavelength"]
    # two independent sides: closer than one side's fit can be
    assert truth_rms(H, "mouse") < 0.75 * m["off"]


def test_a_cage_that_declares_its_mirror_comes_out_exactly_symmetric():
    m = mouse()
    k = (12, 8, 4)
    cage, G = box_cage(m["mesh"], k)
    (p, n), = m["info"]["mirrors"]
    sym = [dict(kind="mirror", point=p, normal=n)]
    # as sparsecage.sparse_cage declares it: every plane with its point, normal and image index
    cage.mirrors = [dict(point=np.array(p, float), normal=np.array(n, float), index=mirror_pairs(G, k, 1))]
    cage.mirror = cage.mirrors[0]["index"]
    cage, H, r = ff.fair_fit(cage, m["mesh"], sigma=m["info"]["lumps"], symmetry=sym)
    V = cage.V
    image = V - 2.0 * np.outer((V - np.array(p)) @ np.array(n), n)
    assert np.abs(V[cage.mirror] - image).max() < 1e-9
    assert r["symmetric"] == "exact" and r["unknowns"] < 3 * cage.n * 0.6
    P = H.M @ V
    assert abs(P[:, 1].max() + P[:, 1].min()) < 1e-9
    assert truth_rms(H, "mouse") < 0.75 * m["off"]


def test_with_a_mirror_the_held_out_half_sets_the_weight_and_scores_an_over_faired_fit_worse():
    m = mouse()
    k = (8, 6, 3)
    (p, n), = m["info"]["mirrors"]
    sym = [dict(kind="mirror", point=p, normal=n)]
    out = {}
    for weight in (None, 2.0):
        cage, G = box_cage(m["mesh"], k)
        cage.mirrors = [dict(point=np.array(p, float), normal=np.array(n, float), index=mirror_pairs(G, k, 1))]
        cage.mirror = cage.mirrors[0]["index"]
        cage, H, r = ff.fair_fit(cage, m["mesh"], sigma=m["info"]["lumps"], symmetry=sym, weight=weight, rule="cv")
        out[weight] = (r, truth_rms(H, "mouse"))
    (r, off), (r2, off2) = out[None], out[2.0]
    print("  weight, cv, truth:", [(round(x["weight"], 2), round(x["cv"], 4), round(t, 3)) for x, t in out.values()])
    assert r["rule"] == "cv" and r["weight"] < 2.0
    # the score ranks the two fits as the truth does, and is the lumps' own square plus what the fit is off by
    assert r["cv"] < r2["cv"] and off < off2
    assert r2["lumpsLeft"] > 0 and r2["lumpsPassed"] > 0
    assert 0.5 * m["info"]["lumps"] ** 2 < r["cv"] < r["cvRaw"]
    # no symmetry, no held-out half: the risk rule stands
    cage, G = box_cage(m["mesh"], k)
    assert ff.fair_fit(cage, m["mesh"], sigma=m["info"]["lumps"], rounds=1)[2]["rule"] == "risk"


def test_mirror_cv_only_guards_a_spike_with_a_safe_fit_in_the_paired_error_band():
    # Four independent face blocks. Each fit has one scalar standing
    # for its third derivative, so the variation energy is its square.
    w = np.full(4, 0.25)
    blocks = np.arange(4)

    def fit(s, derivative, scores):
        field = np.array(scores)
        return dict(s=s, C=derivative, field=field, J=float(w @ field))

    best = fit(-8.0, 5, [1, 1, 1, 1])
    fair = fit(-1.0, 2, [0.75, 1.5, 0.75, 1.5])
    folded = fit(0.0, 1, [0.75, 1.5, 0.75, 1.5])
    # A smaller mean score increase than the fair fit's, but every
    # face agrees the fit is worse, so the paired error is zero.
    biased = fit(1.0, 0, [1.0625] * 4)

    def choose(current, *others):
        return ff._cv_choice([*others, best], w, blocks, current, np.square, lambda e: e is not folded)

    # A later round can see only data-dominated fits in its local search.
    # Probe until the first score outside the band, rejecting a folded tie.
    trials = {e["s"]: e for e in (fair, folded, biased)}
    trials.update({s: dict(best, s=s) for s in range(-4, -1)})
    assert ff._cv_choice([best], w, blocks, 3, np.square, lambda e: e is not folded, trials.pop) is fair
    assert not trials
    assert choose(3, biased, fair, folded) is fair
    assert choose(3, folded, biased) is best
    assert choose(6, fair) is best                     # the data fit already reduces variation
    assert ff._cv_choice([fair, best], w, blocks, 3, None, None) is best   # no curvature energy


def test_unevenly_sampled_creases_project_to_the_nearest_segment():
    from unittest.mock import patch

    # Four midpoints on the shorter line are closer than the first
    # midpoint of the long line, pulling the crease onto the wrong edge.
    lines = [dict(points=[[10.0 * i, 0, 0] for i in range(6)]),
             dict(points=[[0.7, 0.1 * i, 0] for i in range(5)])]
    pts = np.array([[0.2, 0.1, 0.1], [-0.1, 0, 0], [0.71, 0.2, 0]])
    q, d = ff._on_lines(pts, lines)
    assert np.allclose(q, [[0.2, 0, 0], [0, 0, 0], [0.7, 0.2, 0]])
    assert np.allclose(d, [np.sqrt(0.02), 0.1, 0.01])
    with patch.dict("sys.modules", igl=None):
        fallback, distances = ff._on_lines(pts, lines)
    assert np.allclose(fallback, q) and np.allclose(distances, d)


class Line:
    kind, closed = "crease", True

    def __init__(self, points, radius):
        self.points, self.radius = points, radius


class TopPlane:
    """The remote's top as a families object would hand it over."""

    class Region:
        kind, params = "plane", dict(point=(0, 0, 16.0), normal=(0, 0, 1.0))

    def __init__(self, mesh):
        top = (mesh.triangles_center[:, 2] > 15.0) & (mesh.face_normals[:, 2] > 0.9)
        self.labels = np.where(top, 0, -1)
        self.regions = [self.Region()]

    def project(self, points, region):
        out = np.array(points, float)
        out[:, 2] = 16.0
        return out


def test_creases_stay_on_their_line_and_a_plane_region_comes_out_flat():
    mesh, info = g.generate("remote", "typical", 0, pitch=1.0)
    k = (14, 5, 2)
    cage, G = box_cage(mesh, k)
    rim = (G[:, 2] == k[2]) & ((G[:, 0] % k[0] == 0) | (G[:, 1] % k[1] == 0))
    E = cage.E
    top = E[rim[E].all(1) & ((G[E[:, 0], 0] == G[E[:, 1], 0]) & (G[E[:, 0], 0] % k[0] == 0)
                             | (G[E[:, 0], 1] == G[E[:, 1], 1]) & (G[E[:, 0], 1] % k[1] == 0))]
    cage = subd.Cage(cage.V, cage.Q, sharp=top)
    assert cage.crease.sum() == 2 * (k[0] + k[1])
    # the design's top edge: the rounded rectangle at z = 16 (generated.remote_sdf)
    t = np.linspace(0, 0.5 * np.pi, 9)
    pts = []
    for sx, sy, a0 in ((1, 1, 0.0), (-1, 1, 0.5 * np.pi), (-1, -1, np.pi), (1, -1, 1.5 * np.pi)):
        pts.append(np.stack([sx * 62.0 + 8.0 * np.cos(a0 + t), sy * 14.0 + 8.0 * np.sin(a0 + t), np.full(9, 16.0)], 1))
    line = Line(np.concatenate(pts), info["melt"])
    V0, sharp = cage.V.copy(), cage.sharp.copy()
    out = {}
    for key, kw in (("bare", {}), ("held", dict(lines=[line], families=TopPlane(mesh)))):
        c, H, r = ff.fair_fit(subd.Cage(V0, cage.Q, sharp=sharp), mesh, sigma=info["lumps"], **kw)
        assert c.crease.sum() == len(sharp) and r["creases"] == len(sharp)
        P = H.M @ c.V
        F = H.fine
        on = F.sharpness >= 2
        inside = (np.abs(P[:, 0]) < 55.0) & (np.abs(P[:, 1]) < 12.0) & (P[:, 2] > 12.0)
        out[key] = (float(np.sqrt((ff._on_lines(P[on], [line])[1] ** 2).mean())), float(np.abs(P[inside, 2] - 16.0).max()),
                    truth_rms(H, "remote"))
        if key == "held":
            # held hard, not drawn to: the middle of the top (its faces' control points all inside the
            # region) is one plane to rounding, where a target leaves the ripple the weight passes
            deep = (np.abs(P[:, 0]) < 40.0) & (np.abs(P[:, 1]) < 5.0) & (P[:, 2] > 12.0)
            print("  plane points held:", r["planePoints"], "middle of the top off one plane:", float(np.ptp(P[deep, 2])))
            assert r["planePoints"] > 0 and deep.sum() > 50 and np.ptp(P[deep, 2]) < 1e-9, (r["planePoints"], np.ptp(P[deep, 2]))
    # the lumps (0.4 mm) and the warp move the bare fit's edge and top; held, both are the design's
    print("  crease off its line, top off flat, truth:", {k: tuple(round(x, 3) for x in v) for k, v in out.items()})
    assert out["held"][0] < 0.5 * out["bare"][0] and out["held"][0] < 0.25, out
    assert out["held"][1] < 0.25 * out["bare"][1] and out["held"][1] < 0.1, out
    assert out["held"][2] < out["bare"][2], out


def test_two_declared_planes_reduce_the_unknowns_to_a_quarter_and_every_solution_is_symmetric():
    import trimesh

    k = (6, 4, 2)
    cage, G = box_cage(trimesh.creation.box((60.0, 40.0, 20.0)), k)
    planes = [dict(point=np.zeros(3), normal=np.eye(3)[a], index=mirror_pairs(G, k, a)) for a in (0, 1)]
    cage.mirrors, cage.mirror = planes, planes[0]["index"]
    # the given mirror is the cage's second plane: matched by its normal, not by its place in the list
    Z, c0, held = ff._symmetry_basis(cage, [dict(kind="mirror", point=(0, 0, 0), normal=(0, 1, 0))])
    assert held == (0,)
    assert Z.shape[1] < 3 * cage.n * 0.4
    C = (Z @ np.random.default_rng(0).normal(size=Z.shape[1]) + c0).reshape(3, -1).T
    for pl in planes:
        image = C - 2.0 * np.outer(C @ pl["normal"], pl["normal"])
        assert np.abs(C[pl["index"]] - image).max() < 1e-12
    # `cage.mirror` alone stands for the first mirror given
    del cage.mirrors
    Z1, _, held = ff._symmetry_basis(cage, [dict(kind="mirror", point=(0, 0, 0), normal=(1, 0, 0))])
    assert held == (0,) and Z.shape[1] < Z1.shape[1] < 3 * cage.n * 0.7


def test_curvature_variation_reads_a_sphere_as_its_analytic_value_and_grows_with_lumps():
    import trimesh

    radius = 20.0
    s = trimesh.creation.icosphere(subdivisions=4, radius=radius)
    cage, _ = box_cage(s, (6, 6, 6))
    cage, H = subd.fit_cage(cage, s, level=2, iterations=4)
    clean = ff.curvature_variation(H)
    assert abs(clean["bending"] - 1 / radius) < 0.01 / radius       # mean curvature of the sphere
    # the second fundamental form of a sphere is its metric over R: no variation, where the old measure
    # (the Dirichlet integral of Y = 2 H n on the fine mesh, which turns with the normal) read
    # 2 sqrt(2) / R^2 on it. What this cage leaves is its own departure from the sphere
    turning = 2.0 * np.sqrt(2.0) / radius ** 2
    assert clean["variation"] < turning and clean["meanCurvatureVariation"] < 0.5 * turning, (clean, turning)
    # the tensor itself, on derivatives written out by hand (order of ff._DERIVS: u, v, uu, uv, vv, uuu, uuv, uvv, vvv)
    X = ff._Exact.__new__(ff._Exact)
    u, v = 0.7, 0.4
    cu, su, cv, sv = np.cos(u), np.sin(u), np.cos(v), np.sin(v)
    sphere = radius * np.array([[-su * cv, cu * cv, 0], [-cu * sv, -su * sv, cv], [-cu * cv, -su * cv, 0],
                                [su * sv, -cu * sv, 0], [-cu * cv, -su * cv, -sv], [su * cv, -cu * cv, 0],
                                [cu * sv, su * sv, 0], [su * cv, -cu * cv, 0], [cu * sv, su * sv, -cv]])
    cylinder = np.array([[-radius * su, radius * cu, 0], [0, 0, 1], [-radius * cu, -radius * su, 0], [0, 0, 0],
                         [0, 0, 0], [radius * su, -radius * cu, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
    t, _ = X.tensor(np.stack([sphere, cylinder]))
    assert np.abs(t).max() < 1e-12 / radius ** 2, t
    # z = (a x^3 + 3 b x^2 y + 3 c x y^2 + d y^3) / 6 at the origin: grad A is (a, b, c, d) there; and the
    # same surface read through skewed parameters x = u + 0.3 v, y = 0.5 u + 2 v has the same |grad A|^2
    a_, b_, c_, d_ = 0.3, -0.2, 0.5, 0.1
    z = lambda *k: [0, 0, k[0]]                 # noqa: E731
    flat = np.array([[1, 0, 0], [0, 1, 0], z(0), z(0), z(0), z(a_), z(b_), z(c_), z(d_)], float)
    t, da = X.tensor(flat[None])
    assert np.allclose(t[0], (a_, b_, c_, d_), atol=1e-14) and abs(da[0] - 1) < 1e-14
    xu, xv, yu, yv = 1.0, 0.3, 0.5, 2.0
    third = lambda p, q, r: (a_ * p[0] * q[0] * r[0] + b_ * (p[0] * q[0] * r[1] + p[0] * q[1] * r[0] + p[1] * q[0] * r[0])   # noqa: E731
                             + c_ * (p[0] * q[1] * r[1] + p[1] * q[0] * r[1] + p[1] * q[1] * r[0]) + d_ * p[1] * q[1] * r[1])
    U, V = (xu, yu), (xv, yv)
    skew = np.array([[xu, yu, 0], [xv, yv, 0], z(0), z(0), z(0), z(third(U, U, U)), z(third(U, U, V)),
                     z(third(U, V, V)), z(third(V, V, V))], float)
    ts, das = X.tensor(skew[None])
    w = np.array([1.0, 3.0, 3.0, 1.0])
    assert abs((ts[0] ** 2 * w).sum() / (t[0] ** 2 * w).sum() - 1) < 1e-12 and abs(das[0] - (xu * yv - xv * yu)) < 1e-12
    # z = y^2/2 + y^3/6, x = u + v + u^2/2, y = e v + u^2/2.
    # Near-parallel tangents must not create a spike in the highlight.
    # The uuv derivative e cancels against the connection exactly.
    for e in (1e-4, 2.0 ** -27):
        skew = np.array([[1, 0, 0], [1, e, 0], [1, 1, 0], z(0), z(e**2),
                         z(0), z(e), z(0), z(e**3)], float)
        ts, das = X.tensor(skew[None])
        np.testing.assert_allclose(ts[0], [0, 0, 0, 1], atol=1e-12)
        np.testing.assert_allclose(das, [e])
    rng = np.random.default_rng(0)
    B = cage.V + rng.normal(0, 0.5, cage.V.shape)
    bumpy = ff.curvature_variation(H, B)
    assert bumpy["variation"] > 3 * clean["variation"]
    assert bumpy["meanCurvatureVariation"] > 5 * clean["meanCurvatureVariation"]
    # the model a round solves is the energy and its exact first variation about C: c^T R c - 2 f^T c + const
    X = ff._Exact(H)
    R, coupled, f = ff.fairness_matrix(H, B, X=X)
    r0, J = X.linearise(B, "variation")
    assert coupled and abs(r0 @ r0 / bumpy["energy"] - 1) < 1e-12
    d = rng.normal(0, 1.0, B.shape)
    h = 1e-4
    slope = (X.energy(B + h * d) - X.energy(B - h * d)) / (2 * h)
    model = 2.0 * ff._v(d) @ (R @ ff._v(B) - f)
    assert abs(model / slope - 1) < 1e-5, (model, slope)
    # and the rigid motions cost nothing
    c, s_ = np.cos(0.3), np.sin(0.3)
    turn = B @ np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]]) + [3.0, -2.0, 5.0]
    assert abs(X.energy(turn) / X.energy(B) - 1) < 1e-9


def test_the_surface_gets_fairer_as_the_weight_rises_and_every_round_lowers_the_energy():
    """What the fine-mesh energy failed (measured on main: mouse, weight
    1e2: truth 0.12 -> 1.7 mm and MORE curvature variation than at 1e0)."""
    m = mouse()
    cage, _ = box_cage(m["mesh"], (12, 8, 4))
    V0 = cage.V.copy()
    out = []
    for w in (0.0, 2.0, 4.0):
        _, H, r = ff.fair_fit(subd.Cage(V0, cage.Q), m["mesh"], sigma=m["info"]["lumps"], weight=w, robust=False, rounds=3)
        out.append((r["curvatureVariation"]["after"]["variation"], r["trail"]))
    v = [o[0] for o in out]
    assert all(b < 0.7 * a for a, b in zip(v, v[1:])), v
    # where the energy leads (the two heaviest) every Gauss-Newton round is a full step that lowers it
    for _, trail in out[1:]:
        e = [t["energy"] for t in trail]
        assert all(t["step"] == 1.0 for t in trail) and all(b < a for a, b in zip(e, e[1:])), trail
    print("  variation by weight 1, 1e2, 1e4:", np.round(v, 4))


def test_shortened_step_reports_the_residual_and_noise_of_the_kept_surface():
    import trimesh

    mesh = trimesh.creation.icosphere(subdivisions=2)
    mesh.apply_scale([2, 1, 0.4])
    cage, _ = box_cage(mesh, (3, 3, 2))
    C = cage.V + np.random.default_rng(23).normal(size=cage.V.shape) * 0.09
    cage, H, report = ff.fair_fit(subd.Cage(C.copy(), cage.Q), mesh, sigma=0.01, wavelength=2,
                                  weight=0, level=1, rounds=1)
    entry, = report["trail"]
    assert 0 < entry["step"] < 1
    # Reconstruct the round's closest pairs and score the cage we got back.
    A = ff._fine_operators(H, H.M @ C)[2]
    data = ff._Data(mesh, ff._isometries(None), None, [], 4 * H.M.shape[0])
    rd = ff._Round(H, C, data, A)
    rms = np.sqrt(rd.mean_square(*rd.left(rd.g1, rd.g2, cage.V - C)))
    assert np.isclose(rms, report["residual"]) and entry["residual"] == report["residual"]
    # Changing the accepted fraction scales the power passed quadratically.
    z1, z2 = rd.probes(2, np.random.default_rng(0), ff.PROBES)
    solver = ff._Solver(rd.Kd, *ff.fairness_matrix(H, C)[:2])
    solver.factor(0)
    power = []
    for a, b in zip(z1.T, z2.T):
        move = ff._m(solver.solve(ff._v(rd.load(a[:, None] * rd.NP, b[:, None] * rd.Nj))))
        left1, left2 = rd.left(a, b, move)
        power.append(rd.mean_square(a - left1, b - left2))
    assert np.isclose(report["lumpsPassed"], np.mean(power) * entry["step"] ** 2)


def test_crease_bounded_panels_retain_their_interior_spans():
    import trimesh

    mesh = trimesh.creation.box(extents=[10, 6, 2])
    box, _ = box_cage(mesh, (1, 1, 1))
    # Twist the panels so an incorrect stencil cannot hide on a plane.
    box.V[0, 2] += 1
    cage = subd.Cage(box.V, box.Q, sharp=box.E)
    H = subd.Hierarchy(cage, 2)
    f, S = ff._stencils(H.fine)
    # Each 4 x 4 panel has four interior spans, previously none.
    assert np.array_equal(np.bincount(H.root[f]), np.full(len(box.Q), 4))
    # Sample every span at quarter intervals against two more rounds
    # of Catmull-Clark subdivision with the same sharp borders.
    fine = subd.Hierarchy(H.fine, 2)
    B = ff._cubic(np.linspace(0, 1, 5), 0)
    predicted = np.einsum("ui,vj,fijx->fuvx", B, B, H.fine.V[S].reshape(-1, 4, 4, 3))
    np.testing.assert_allclose(predicted, fine.limit()[fine.G[f]], atol=1e-12, rtol=0)
    # A coarser data grid has no interior span. Only the curvature
    # measurement needs refining, so it agrees with level 2.
    coarse = subd.Hierarchy(cage, 1)
    assert ff.curvature_variation(coarse) == ff.curvature_variation(H)
    _, _, report = ff.fair_fit(cage, mesh, sigma=0.01, wavelength=1, rounds=1, weight=0)
    assert np.isfinite(report["curvatureVariation"]["after"]["variation"])


def test_zebra_rates_match_reflected_light_differences_and_a_cylinder():
    from loadpath import classa, highlightfit

    # Differentiate an actual mirror reflection on a cubic graph. This
    # checks the mixed terms as well as both rates and their signs.
    jets = np.array([[.1, -.2, .3, -.15, .2, .05, .07, -.03, .08]])
    p, q, a, b, c, d, e, f, g = jets[0]
    angle = .37
    light = np.array([np.cos(angle), np.sin(angle), 0.])

    def phase(x, y):
        sx = p + a*x + b*y + d*x*x/2 + e*x*y + f*y*y/2
        sy = q + b*x + c*y + e*x*x/2 + f*x*y + g*y*y/2
        n = np.array([-sx, -sy, 1.])
        ray = 2*n / (n @ n) - [0., 0., 1.]
        return np.arctan2(ray @ light, ray[2])

    h = 1e-4
    axes = h*np.eye(2)

    def gradient(x):
        return np.array([(phase(*(x+t))-phase(*(x-t)))/(2*h) for t in axes])

    gradient0 = gradient(np.zeros(2))
    Hessian = np.array([(gradient(t)-gradient(-t))/(2*h) for t in axes])
    pitch = classa.STRIPE_PITCH
    expected = np.stack([Hessian @ [-gradient0[1], gradient0[0]], -Hessian @ gradient0])
    actual = highlightfit.zebra_field(jets, 1., [angle])[0, 0]
    np.testing.assert_allclose(actual, expected/(gradient0 @ gradient0 + pitch**2), atol=1e-7)

    # z = k x²/2: phase = -2 atan(kx), all stripes parallel to y.
    k, slope = .2, .3
    field = highlightfit.zebra_field([[slope, 0, k, 0, 0, 0, 0, 0, 0]], 1., [0.])[0, 0]
    gx = -2*k/(1+slope**2)
    np.testing.assert_allclose(field, [[0, 0], [-gx**3*slope/(gx**2 + pitch**2), 0]])
    with np.testing.assert_raises_regex(ValueError, "singular reflection phase"):
        highlightfit.zebra_field([[0, 1, 0, 0, 0, 0, 0, 0, 0]], 1., [0.])


def test_zebra_field_matches_numpy_and_checks_the_last_light():
    from loadpath import highlightfit as hf

    jets = np.random.default_rng(61).normal(0., .2, (17, 9))[::2]
    jets[0, :2] = 0.
    jets[-1, :2] = [0., 1. - 1e-12]
    normal = jets.copy()
    normal[:, :2] = 0.
    angles = np.array([0., .37, np.pi/2, .37])[::-1]
    for rows in (normal, jets, jets[-1:], jets + 1e-30j):
        expected = hf._field_values(rows, 350., angles)
        np.testing.assert_array_equal(hf.zebra_field(rows, 350., angles), expected)

    # Only the final site at the last light has a ray along the strip.
    jets[-1, 1] = 1.
    np.testing.assert_array_equal(hf.zebra_field(jets, 350., angles[:-1]),
                                  hf._field_values(jets, 350., angles[:-1]))
    with np.testing.assert_raises_regex(ValueError, "singular reflection phase"):
        hf.zebra_field(jets, 350., angles)


def test_refined_lights_resolve_an_oblique_stripe_maximum():
    from loadpath import classa, highlightfit as hf

    # At the origin of z = k*x²/2 + t*y³/6 only the y rate of direction
    # survives. It peaks at cos²(angle) = f²/(4k² + 2f²), near 76 degrees.
    f = classa.STRIPE_PITCH
    k, t = 2*f, 1.
    angles = hf._REFINED_ANGLES
    np.testing.assert_array_equal(angles[::3], hf._ANGLES)
    np.testing.assert_allclose(np.min(abs(angles[:, None] - (hf._ANGLES + np.pi/8)), axis=0), np.pi/24)
    field = hf.zebra_field([[0, 0, k, 0, 0, 0, 0, 0, t]], 1., angles)
    turn = field[0, :, 0, 1]
    c = np.cos(angles)
    np.testing.assert_allclose(turn, 4*k*t*c*np.sin(angles) / (4*k*k*c*c + f*f))
    assert abs(turn).max() > 2*abs(turn[::3]).max()


def test_zebra_peaks_bound_distinct_oblique_maxima():
    from loadpath import classa, highlightfit as hf

    f = classa.STRIPE_PITCH
    k, rtol = 2*f, 1e-7
    jets = np.zeros((3, 9))
    jets[1:, 2] = k
    jets[1, 8] = jets[2, 6] = 1.
    # Add y³/6 or x²y/2 to k*x²/2 at the origin. For c=cos(angle),
    # the largest direction and spacing numerators are 4k|c sin(angle)|
    # and 4k|c| respectively, both over 4k²c² + f².
    peaks = hf.zebra_peaks(jets, 1., rtol)
    for i, (name, exact) in enumerate([("direction", 2*k/(f*np.sqrt(4*k*k + f*f))),
                                        ("logSpacing", 1/f)]):
        r = peaks[name]
        assert r["index"] == i+1 and 0 <= r["angle"] < np.pi
        assert r["lower"] <= exact <= r["upper"] <= r["lower"]*(1+rtol)
        rate = hf.zebra_field(jets, 1., [r["angle"]])[i+1, 0, i]
        np.testing.assert_allclose(np.linalg.norm(rate), r["lower"])
    for r in hf.zebra_peaks(jets[:1], 1., rtol).values():
        assert r["lower"] == r["upper"] == 0.

    # Isotropic bowl plus (x³-3xy²)/6. Both rate vectors rotate at
    # constant magnitude, even when many probes tie for the maximum.
    tied = np.tile([0., 0, k, 0, k, 1, 0, -1, 0], (1024, 1))
    for r in hf.zebra_peaks(tied, 1., rtol).values():
        np.testing.assert_allclose([r["lower"], r["upper"]], 4*k/(4*k*k + f*f), rtol=rtol)


def test_zebra_peaks_in_tilted_frames():
    from math import comb
    from loadpath import highlightfit as hf

    jets = np.random.default_rng(23).normal(size=(7, 9))
    jets[0, :2] = [.6, .8]
    with np.testing.assert_raises_regex(ValueError, "singular reflection phase"):
        hf.zebra_peaks(jets, 2., 1e-6)
    jets[0, :2] *= .9999
    for bad in (0, -1., 1., np.nan, np.inf):
        with np.testing.assert_raises_regex(ValueError, "rtol"):
            hf.zebra_peaks(jets, 2., bad)
    # The same representable tolerance across scalar types, including
    # precisions unsupported by the compiled control-hull scan.
    rtol = 2.**-10
    reference = hf.zebra_peaks(jets, 2., rtol)
    for scalar in (np.float16, np.float32, np.longdouble):
        assert hf.zebra_peaks(jets, 2., scalar(rtol)) == reference

    # Evaluate both signs of the rational Bezier polynomial directly
    # and compare with the original mirror law in the fixed frame.
    net = hf._zebra_controls(jets, 2.)
    for angle in (.17, 1.1, 2.7):
        a = angle - np.arctan2(jets[:, 1], jets[:, 0])
        u, v = np.cos(a), np.sin(a)
        weights = np.array([comb(12, i)*u**(12-i)*v**i for i in range(13)])
        values = np.einsum("ij,jik->jk", weights, net)
        field = hf.zebra_field(jets, 2., [angle])[:, 0]
        np.testing.assert_allclose(values[:, :2]/values[:, 2:], (field**2).sum(-1), rtol=1e-10)

    for probes in (jets, jets[1:]):
        peaks = hf.zebra_peaks(probes, 2., 1e-6)
        sweep = hf.zebra_field(probes, 2., np.linspace(0, np.pi, 4097))
        for k, name in enumerate(("direction", "logSpacing")):
            r = peaks[name]
            assert np.linalg.norm(sweep[:, :, k], axis=-1).max() <= r["upper"] <= r["lower"]*(1+1e-6)


def test_zebra_products_and_paired_lights_match_individual_peaks():
    from unittest.mock import patch
    from loadpath import highlightfit as hf

    jets = np.random.default_rng(52).normal(0., .17, (34, 9))[::-2]
    jets[0, :2] = 0.
    jets[1, :2] = [.6, .7999]
    jets[-1] = jets[2]  # One site can win under two different lights.
    for common in (False, True):
        with patch.object(hf.config, "DISABLE_JIT", True):
            expected = hf._zebra_controls(jets, 350., common_frame=common)
        np.testing.assert_array_equal(hf._zebra_controls(jets, 350., common_frame=common), expected)

    angles = np.linspace(.03, 3., len(jets))[:, None]
    fields = hf._field_values(jets, 350., angles)
    jac = hf._zebra_jacobian(jets, 350., angles)
    for i, angle in enumerate(angles):
        point = jets[i:i+1]
        np.testing.assert_allclose(fields[i:i+1], hf.zebra_field(point, 350., angle), rtol=1e-12)
        np.testing.assert_allclose(jac[i:i+1], hf._zebra_jacobian(point, 350., angle), rtol=1e-12)


def test_zebra_slope_controls_match_array_products_across_scales():
    from unittest.mock import patch
    from loadpath import highlightfit as hf

    rng = np.random.default_rng(917)
    jets = rng.normal(size=(9, 38)).T[::-2]
    jets[:, 2:] *= np.exp2(rng.integers(-30, 31, size=jets[:, 2:].shape))
    jets[0, :2] = [-0., 0.]
    jets[1, :2] = [.6, .8 - 1.e-12]
    jets[2, :2] = [-.6, .8 + 1.e-12]
    jets[-1] = np.copysign(0., jets[-1])
    jets.setflags(write=False)
    for size in (.125, 350.):
        with patch.object(hf.config, "DISABLE_JIT", True):
            expected = hf._zebra_controls(jets, size)
        got = hf._zebra_controls(jets, size)
        np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))


def test_zebra_squared_controls_keep_product_order_and_signed_zeros():
    from math import comb
    from loadpath import highlightfit as hf

    rng = np.random.default_rng(415)
    terms = rng.normal(size=(5, 7, 17))
    terms *= np.exp2(rng.integers(-30, 31, size=terms.shape))
    terms[:, ::2, -1] = -0.
    # Accumulate the full five products before reducing either vector.
    products = np.zeros((5, 13, 17))
    for i in range(7):
        products[:, i:i+7] += terms[:, i:i+1] * terms
    dx, dy, sx, sy, den = products
    expected = np.stack((dx+dy, sx+sy, den), axis=-1).swapaxes(0, 1)
    expected /= np.array([comb(12, i) for i in range(13)])[None, :, None]
    got = np.empty((17, 13, 3))
    hf._squared_zebra_controls(*terms, got)
    np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))


def test_patch_peak_gradients_use_each_winning_site_and_light():
    from loadpath import highlight as h, highlightfit as hf

    axes = np.linspace(0., 1., 7), np.linspace(0., 1., 9)
    cuts = axes[0][[0, 2, 6]], axes[1][[0, 5, 8]]
    basis = h._TensorBasis((6, 7), (4., 3.), axes, None)
    rng = np.random.default_rng(77)
    c, change = rng.normal(0., .02, (2, 42))
    reference, gradients = h._patch_peaks(basis, c, axes, cuts, 5.)
    assert len(gradients) == 2*len(reference) == 8
    # Differentiate half the squared rate at the fixed witness. A new
    # search under perturbation could select a different tied maximum.
    jets = basis @ c + 1e-30j * (basis @ change)
    for r, (sites, peaks) in enumerate(reference):
        for k, key in enumerate(("direction", "logSpacing")):
            winner = peaks[key]
            j = sites[winner["index"]]
            field = hf.zebra_field(jets[j:j+1], 5., [winner["angle"]])[0, 0, k]
            expected = (field @ field).imag * 5e29
            np.testing.assert_allclose(gradients[2*r+k] @ change, expected, rtol=1e-10, atol=1e-12)


def test_zebra_control_blocks_keep_ties_and_check_the_last_probe():
    from math import comb
    from unittest.mock import patch
    from loadpath import highlightfit as hf
    from loadpath.zebradelta import zebra_change

    jets = np.random.default_rng(911).normal(0., .01, (14, 9))[::-2]
    # A constant-rate bowl ties the first probe with the singleton tail.
    jets[0] = jets[-1] = [0., 0., 1., 0., 1., 1., 0., -1., 0.]
    base = np.zeros((2, 9))
    nets = [hf._zebra_controls(jets, 2., common_frame=c) for c in (False, True)]
    peaks = hf.zebra_peaks(jets, 2., 1e-6)
    changes = zebra_change(base, jets, 2., 1e-9)
    assert all(r["index"] == 0 for r in peaks.values())
    assert all(r["candidateIndex"] == 0 for r in changes.values())

    with patch.object(hf.S, "_BASIS_CACHE_MAX_ENTRY", 3*nets[1][0].nbytes):
        for common, expected in zip((False, True), nets):
            with patch.object(hf, "_write_zebra_controls", wraps=hf._write_zebra_controls) as write:
                got = hf._zebra_controls(jets, 2., common_frame=common)
            assert [len(call.args[0]) for call in write.call_args_list] == [3, 3, 1]
            np.testing.assert_array_equal(got, expected)
        assert hf.zebra_peaks(jets, 2., 1e-6) == peaks
        assert zebra_change(base, jets, 2., 1e-9) == changes

        # Evaluate the signed degree-six vectors in both quadrants
        # independently of the common-frame subdivision.
        net = nets[1]
        np.testing.assert_array_equal(net[:, :, 5], abs(net[:, :, 4]))
        for angle in (.17, 1.1, 2.7):
            u, v = np.cos(angle), np.sin(angle)
            weights = np.array([comb(6, i)*u**(6-i)*v**i for i in range(7)])
            values = weights @ net
            field = hf.zebra_field(jets, 2., [angle]).reshape(-1, 4)
            np.testing.assert_allclose(values[:, :4]/values[:, 4:5], field, atol=1e-14)

        jets[-1, :2] = [.6, .8]
        for common in (False, True):
            with np.testing.assert_raises_regex(ValueError, "singular reflection phase"):
                hf._zebra_controls(jets, 2., common_frame=common)


def _cosine_panel():
    x, y = np.meshgrid(np.linspace(-10, 10, 9), np.linspace(-5, 5, 8))
    points = np.column_stack((x.ravel(), y.ravel(), (.8*np.cos(x*.3) + y*y/20).ravel()))
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    faces = (i[:, None, None] + [[0, 1, 9], [9, 1, 10]]).reshape(-1, 3)
    return points, faces


def test_zebra_peak_hulls_reflect_both_rates_independently():
    from loadpath import highlightfit as hf

    # The two maxima occur at different probes. Reflecting y reverses
    # the light angle and switches which quadrant needs subdivision
    # before its rational control values can bound the rates.
    jets = np.array([[.1, .2, .7, .4, .8, .3, .4, -.9, .2],
                     [.3, -.2, .5, .1, -.7, .6, -.8, .6, .1]])
    mirror = jets * [1, -1, 1, -1, 1, 1, -1, 1, -1]
    assert (hf._zebra_controls(jets, 2.)[:, :, 2].min(axis=1) < 0).all()
    assert (hf._zebra_controls(mirror, 2.)[:, :, 2] > 0).all()
    peaks = hf.zebra_peaks(jets, 2., 1e-7)
    reflected = hf.zebra_peaks(mirror, 2., 1e-7)
    for key, index in (("direction", 1), ("logSpacing", 0)):
        a, b = peaks[key], reflected[key]
        assert a["index"] == b["index"] == index
        np.testing.assert_allclose([a["lower"], a["upper"], np.pi - a["angle"]],
                                   [b["lower"], b["upper"], b["angle"]], rtol=1e-12)


def test_zebra_peaks_keep_the_winning_probe_and_dyadic_light():
    from unittest.mock import patch
    from loadpath import highlightfit as hf

    # A rank-one cubic on an isotropic bowl peaks in spacing at t=13/16.
    # When the last two copies are mirrored, the reflected batch is
    # visited first, and its first probe wins the tie across quadrants.
    jets = np.zeros((7, 9))
    c, s = np.array([3., 13.])/np.hypot(3., 13.)
    for sign, index in ((1, 1), (-1, 3)):
        jets[[1, 3, 6]] = [0., 0., 1., 0., 1., c**3, c*c*s, c*s*s, s**3]
        jets[3:, [6, 8]] *= sign
        peaks = hf.zebra_peaks(jets, 1., 1e-9)
        assert peaks["logSpacing"]["index"] == index
        assert peaks["logSpacing"]["angle"] == np.arctan2(sign*13., 3.) % np.pi
        with patch.object(hf.S, "_BASIS_CACHE_MAX_ENTRY", 2*13*3*jets.itemsize):
            assert hf.zebra_peaks(jets, 1., 1e-9) == peaks


def test_zebra_arcs_match_explicit_quadrants_and_keep_witness_order():
    from unittest.mock import patch
    from loadpath import classa, surfacing as S
    from loadpath.highlightfit import _zebra_arcs, _zebra_children

    # Rows 0 and 1 can retire in opposite quadrants. An interior zero
    # forces both signs to split, as does a large hull in either rate.
    net = np.ones((5, 13, 3))
    net[0, 12, 0] = net[1, 0, 0] = 4.
    net[1, 12, 1] = 9.
    net[1, 1::2] *= -1
    net[2, 5, 2] = 0.
    net[3, 7, 0] = 5.
    net[4, 6, 1] = 10.
    explicit = np.concatenate((net, net))
    explicit[len(net):, 1::2] *= -1
    for controls, both in ((net, True), (explicit, False)):
        best, upper = np.full(2, -1.), np.zeros(2)
        ends, active = _zebra_arcs(controls, both, best, upper, 1+1e-6)
        np.testing.assert_array_equal(ends, [1, 3])
        np.testing.assert_array_equal(best, [4., 9.])
        np.testing.assert_array_equal(upper, best)
        np.testing.assert_array_equal(active, [1, 2, 3, 4, 5, 7, 8, 9])
        # The middle block straddles the quadrant seam. The last one
        # contains reflected rows only. Neither may reorder the children.
        halves = classa._halves(12)
        expected = (halves @ explicit[active]).reshape(-1, 13, 3)
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 3*net[0].nbytes):
            children = _zebra_children(controls, active, halves, both)
        np.testing.assert_array_equal(children, expected)
        np.testing.assert_array_equal(net, explicit[:len(net)])
        # A tie in a later batch must not replace the existing witness.
        ends, _ = _zebra_arcs(controls, both, best, upper, 1+1e-6)
        np.testing.assert_array_equal(ends, [-1, -1])

    # Check even the controls after a forced split for nonfinite values.
    for j, k, bad in ((0, 2, 0.), (12, 2, -1.), (8, 1, np.nan)):
        broken = net.copy()
        broken[2, j, k] = bad
        with np.testing.assert_raises_regex(ValueError, "unresolved stripe denominator"):
            _zebra_arcs(broken, True, best, upper, 1+1e-6)


def test_zebra_split_guards_the_underflow_range():
    from loadpath import highlightfit as hf

    # Zero itself is safe. The smallest potentially rounded product
    # can also come from a normal input just below the cutoff.
    cutoff = np.finfo(float).tiny * 2**12
    net = np.zeros((2, 13, 3))
    net[0, 1] = [cutoff, -cutoff, -0.]
    net[1, 1] = [0., 0., -np.nextafter(cutoff, 0.)]
    halves = hf._STRIPE_HALVES
    for rows in (np.array([0, 2]), np.array([1, 3])):
        children = hf._split_controls(net, rows, halves, True)
        if rows[0] == 0:
            assert children is not None
        else:
            assert children is None
        parents = net[rows % len(net)]
        parents[1, 1::2] *= -1.
        with np.errstate(under="ignore"):
            expected = (halves @ parents).reshape(-1, 13, 3)
            actual = hf._zebra_children(net, rows, halves, True)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def test_zebra_children_match_dense_halves_at_cancelling_weights():
    from unittest.mock import patch
    from loadpath import highlightfit as hf

    # The cubic row has weights (1, 3, 3, 1)/8. Contraction can change
    # whether this denominator is positive, forcing a different split.
    net = np.random.default_rng(801).normal(size=(5, 13, 3))
    net[1, :4, 2] = [1., -1./3, 0., 0.]
    net[3, :4, 2] = [1., 1./3, 0., 0.]
    net[4, :, 0] = 0.
    net[4, 1, 0] = -np.nextafter(0., 1.)
    net[4, :, 1] = -0.
    net[4, 1, 1] = -np.nextafter(0., 1.)
    net.setflags(write=False)
    halves = hf._STRIPE_HALVES
    explicit = np.concatenate((net, net))
    explicit[len(net):, 1::2] *= -1.
    rows = np.array([0, 1, 4, 6, 8, 9])
    expected = (halves @ explicit[rows]).reshape(-1, 13, 3)
    for controls, both in ((net, True), (explicit, False)):
        got = hf._zebra_children(controls, rows, halves, both)
        np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))
        with patch.object(hf, "_split_matches_matmul", return_value=False):
            fallback = hf._zebra_children(controls, rows, halves, both)
        np.testing.assert_array_equal(fallback.view(np.uint64), expected.view(np.uint64))


def test_zebra_change_finds_switches_missed_by_540_lights():
    from loadpath import classa, highlightfit as hf
    from loadpath.zebradelta import zebra_change

    base = np.zeros((2, 9))
    base[:, 2] = base[:, 4] = 1.
    trial = base[:1].copy()
    factor = 4/(4 + classa.STRIPE_PITCH**2)
    # In units of factor the reference direction peak is the larger
    # of |cos(2a)| and |sin(2a)|. Spacing is hypot(1, direction).
    # Both candidate rates are constant, even as the vectors rotate.
    base[:, 5:] = [[1, 0, 1, 0], [np.sqrt(2), 0, 0, np.sqrt(2)]]
    trial[:, 5:] = .71*np.array([1, 0, -1, 0])
    assert (hf._light_maxima(trial, 1., hf._THIRDS)[0] < hf._light_maxima(base, 1., hf._THIRDS)[0]).all()
    atol = 1e-9
    peaks = zebra_change(base, trial, 1., atol)
    for key, value in (("direction", .5), ("logSpacing", 1.5)):
        r = peaks[key]
        exact = factor*(.71 - np.sqrt(value))
        assert r["lower"] <= exact + 1e-14 and r["upper"] >= exact - 1e-14
        assert 0 <= r["upper"] - r["lower"] <= atol
        np.testing.assert_allclose(np.rad2deg(r["angle"]) % 45, 22.5, atol=1e-6)

    # Orthogonal rank-one tensors give spacing cos² and sin². The
    # direction rates both vanish 45° from the spacing switch. This
    # exposes cancellation from subdividing pre-squared controls.
    trial[:, 5:] = .502*np.array([1, 0, -1, 0])
    for switch in (52., 179 + 5/6):
        phi = np.deg2rad(switch) + np.array([-1, 1])*np.pi/4
        c, s = np.cos(phi), np.sin(phi)
        base[:, 5:] = np.column_stack([c**3, c*c*s, c*s*s, s**3])
        peaks = zebra_change(base, trial, 1., atol)
        for key, value in (("direction", .502), ("logSpacing", .002)):
            r = peaks[key]
            assert r["lower"] <= value*factor + 1e-14 and r["upper"] >= value*factor - 1e-14
            assert 0 <= r["upper"] - r["lower"] <= atol
    # The last switch is halfway across the final gap before the wrap.
    assert (hf._light_maxima(trial, 1., hf._THIRDS)[0][:, 1] < hf._light_maxima(base, 1., hf._THIRDS)[0][:, 1]).all()
    np.testing.assert_allclose(np.rad2deg(peaks["logSpacing"]["angle"]) % 90, 89 + 5/6, atol=1e-6)


def test_zebra_change_matches_tilted_fields_and_checks_singularities():
    from loadpath import highlightfit as hf
    from loadpath.zebradelta import zebra_change

    rng = np.random.default_rng(911)
    pair = [rng.normal(size=(n, 9))*.08 for n in (7, 11)]
    for x in pair:
        x[:, :2] *= 3
    peaks = zebra_change(*pair, 45., 1e-8)
    lights = np.r_[np.linspace(0., np.pi, 7201), [r["angle"] for r in peaks.values()]]
    a, b = [np.linalg.norm(hf.zebra_field(x, 45., lights), axis=-1) for x in pair]
    for k, key in enumerate(("direction", "logSpacing")):
        r = peaks[key]
        assert (b[:, :, k].max(0) - a[:, :, k].max(0)).max() <= r["upper"] + 1e-13
        assert 0 <= r["upper"] - r["lower"] <= 1e-8
        for name, field in (("reference", a), ("candidate", b)):
            rates = field[:, k-2, k]
            assert rates.argmax() == r[name+"Index"]
            np.testing.assert_allclose(rates.max(), r[name], rtol=1e-12)
        assert r["lower"] == r["candidate"] - r["reference"]
    for r in zebra_change(pair[0], pair[0], 45., 1e-8).values():
        assert r["lower"] == r["upper"] == 0.
    for bad in (0., -1., np.inf, np.nan):
        with np.testing.assert_raises_regex(ValueError, "tolerance"):
            zebra_change(*pair, 45., bad)
    # A near-unit diagonal slope loses significant digits at 135° in
    # the common frame. Do not silently certify this arc.
    jets = np.array([[.99/np.sqrt(2)]*2 + [.03, 0, .03, .03, 0, 0, .03]])
    with np.testing.assert_raises_regex(ValueError, "denominator"):
        zebra_change(jets, jets*.5, 1000., 1e-9)


def test_zebra_change_checks_equal_fields_once_and_keeps_the_winners():
    from unittest.mock import patch
    from loadpath import highlightfit as hf, zebradelta as zd

    jets = np.random.default_rng(911).normal(size=(10, 9))*.04
    jets[5:] = jets[:5]
    field = np.linalg.norm(hf.zebra_field(jets, 45., [0.])[:, 0], axis=-1)
    with patch.object(hf, "_zebra_controls", wraps=hf._zebra_controls) as controls, \
            patch.object(hf, "_light_maxima", wraps=hf._light_maxima) as scan:
        changes = zd.zebra_change(jets, np.asfortranarray(jets), 45., 1e-9)
    assert controls.call_count == scan.call_count == 1
    for k, name in enumerate(("direction", "logSpacing")):
        r = changes[name]
        assert r["referenceIndex"] == r["candidateIndex"] == field[:, k].argmax()
        assert r["reference"] == r["candidate"] == field[:, k].max()
        assert r["lower"] == r["upper"] == r["angle"] == 0.
    # Identical probes must still resolve the phase at every angle.
    jets[-1, :2] = [1., 0.]
    with np.testing.assert_raises_regex(ValueError, "singular reflection phase"):
        zd.zebra_change(jets, jets, 45., 1e-9)


def test_zebra_change_keeps_the_first_site_and_winning_light():
    from loadpath import classa
    from loadpath.zebradelta import zebra_change

    # Different probe counts bypass the identical-input shortcut. With
    # both envelopes zero even the first arc has a zero denominator B+A.
    base = np.zeros((4, 9))
    trial = np.zeros((3, 9))
    for r in zebra_change(base, trial, 1., 1e-9).values():
        assert r["lower"] == r["upper"] == r["angle"] == 0.
        assert r["referenceIndex"] == r["candidateIndex"] == 0

    # Duplicated rank-one tensors have a cos² spacing peak at the
    # dyadic split t = 7/16. Check the reflected quadrant as well.
    for sign in (1, -1):
        theta = np.arctan2(sign*7., 9.) % np.pi
        c, s = np.cos(theta), np.sin(theta)
        trial[1:] = [0., 0., 1., 0., 1., c**3, c*c*s, c*s*s, s**3]
        r = zebra_change(base, trial, 1., 1e-9)["logSpacing"]
        assert r["angle"] == theta
        assert r["referenceIndex"] == 0 and r["candidateIndex"] == 1
        np.testing.assert_allclose(r["candidate"], 4/(4 + classa.STRIPE_PITCH**2), rtol=1e-14)


def test_zebra_change_deferred_children_keep_both_quadrants_and_probe_order():
    from unittest.mock import patch
    from loadpath import classa, surfacing as S, zebradelta as zd

    # A sparse gather from a strided parent, with a singleton last block.
    rng = np.random.default_rng(911)
    net = rng.integers(-20, 20, (12, 14, 6)).astype(float)[:, ::2]
    sites = np.array([0, 1, 4, 7, 11])
    halves = classa._halves(6)
    both = halves @ net[sites]
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 2*net[0].nbytes):
        for start in (0, 7):
            child = zd._child(halves[start:start+7], net, sites)
            np.testing.assert_array_equal(child, both[:, start:start+7])

    # The maximum at t=13/16 needs nested right children. Tied winners
    # on unequal probe sets must agree with the eager traversal.
    base = np.zeros((5, 9))
    trial = np.zeros((7, 9))
    for sign in (1, -1):
        theta = np.arctan2(sign*13., 3.) % np.pi
        c, s = np.cos(theta), np.sin(theta)
        trial[[1, 6]] = [0., 0., 1., 0., 1., c**3, c*c*s, c*s*s, s**3]
        expected = zd.zebra_change(base, trial, 1., 1e-9)
        assert expected["logSpacing"]["angle"] == theta
        assert expected["logSpacing"]["candidateIndex"] == 1
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 2*net[0].nbytes):
            assert zd.zebra_change(base, trial, 1., 1e-9) == expected


def test_zebra_change_reuses_only_fixed_reference_hulls():
    from unittest.mock import patch
    from loadpath import surfacing as S, zebradelta as zd

    # Tied reference probes survive both quadrants. Changing just the
    # candidate count switches the same arc between eager and deferred
    # subdivision under the small matrix budget. An identity Hessian
    # and a diagonal rank-one cubic give a spacing peak at 45 degrees.
    trial = np.array([[0., 0., 1., 0., 1., 1., 1., 1., 1.]])
    base = np.tile(trial, (24, 1))
    base[:, 5:] *= .1
    cache = zd._ReferenceCache()

    def check(candidate, size=45.):
        expected = zd.zebra_change(base, candidate, size, 1e-7)
        assert zd.zebra_change(base, candidate, size, 1e-7, _cache=cache) == expected

    budget = 32*7*6*base.itemsize
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", budget):
        check(trial)
        saved = cache.arcs.copy()
        assert len(saved) > 2
        check(np.tile(trial, (24, 1)))
        check(trial*.9)
        assert all(cache.arcs[k] is v for k, v in saved.items())
        assert base.nbytes + sum(a.nbytes for v in cache.arcs.values() for a in v) <= budget
        # In-place edits and a change in physical scale must invalidate
        # the old hulls even if the number and order of probes agree.
        base[-1, 5:] *= 2
        check(trial)
        check(trial, 10.)


def test_zebra_change_shared_weights_match_separate_control_bounds():
    from loadpath import zebradelta as zd

    # The first and last probes each win a different rate. The middle
    # probe cannot win either, even where its own controls peak.
    net = np.random.default_rng(911).uniform(.5, 1., (3, 13, 4))
    net[0, :, 0] += 2.
    net[2, :, 1] += 3.
    low, high, ends, keep = zd._envelope(net)
    np.testing.assert_array_equal(keep, [0, 2])

    def elevate(left, right):
        return (np.pad(left*np.arange(13, 0, -1), ((0, 0), (0, 1))) +
                np.pad(right*np.arange(1, 14), ((0, 0), (1, 0))))

    w = net[keep, :, 2]
    for k in range(2):
        values = net[:, :, k]/net[:, :, 2]
        assert low[k] == np.sqrt(values.min(1).max())
        assert high[k] == np.sqrt(values.max())
        np.testing.assert_array_equal(ends[:, k], values[:, [0, -1]].max(0))

        # Elevate each rate separately by padding the two shifted terms.
        p = net[keep, :, k]
        ratio = elevate(p - ends[0, k]*w, p - ends[1, k]*w)/elevate(w, w)
        assert zd._residual_bound(net, keep, ends, True)[k] == ratio.min(1).max()
        assert zd._residual_bound(net, keep, ends, False)[k] == ratio.max()

    # A late overflow in the second rate must invalidate the whole bound.
    net[-1, -1, 1] = np.finfo(float).max
    with np.errstate(over="ignore"):
        assert zd._residual_bound(net, keep, ends, True) is None


def test_zebra_change_checks_residuals_only_on_resolved_arcs():
    from loadpath.zebradelta import _visit

    # The squared weights fit, but their degree-13 elevation overflows.
    a = np.zeros((1, 7, 6))
    a[:, :, 4:] = np.sqrt(np.finfo(float).max/10)
    b = np.zeros_like(a)
    b[:, :, 4:] = 1.
    best = np.full(2, -np.inf)
    upper = best.copy()
    args = a, b, 0., 1., 1, 1e-9, best, upper, np.empty((2, 2))
    with np.errstate(over="ignore"):
        with np.testing.assert_raises_regex(ValueError, "nonfinite stripe residual"):
            _visit(*args)
        # An unresolved interior weight needs subdivision before the
        # residual can be used. An unresolved endpoint must still fail.
        b[0, 1, 4] = 0.
        ai, bi = _visit(*args)
        np.testing.assert_array_equal(ai, [0])
        np.testing.assert_array_equal(bi, [0])
        assert np.isneginf(upper).all()
        b[0, 0, 4] = 0.
        with np.testing.assert_raises_regex(ValueError, "unresolved common-frame"):
            _visit(*args)


def test_zebra_change_skips_only_dominated_rate_chords():
    from loadpath.zebradelta import _visit

    # Unit weights and a constant spacing rate. Even though the
    # direction rates rise in parallel, bounding their squared difference
    # and the sum separately gives 5/3 for a constant change of one.
    i = np.arange(7)
    t = i/6
    a = np.zeros((1, 7, 6))
    a[0, :, 0] = 1+t
    a[0, :, 2] = a[0, :, 4] = a[0, :, 5] = 1.
    b = a.copy()
    b[0, :, 0] = 2+t
    best = np.array([1.25, .25])
    upper = best.copy()
    lights = np.zeros((2, 2))

    def visit():
        return _visit(a, b, 0., 1., 1, 1e-9, best, upper, lights)

    assert visit() is None
    np.testing.assert_array_equal(upper, [1.25, .25])
    np.testing.assert_array_equal(lights, 0.)

    # The degree-six coefficients of t(1-t) are i(6-i)/30. The
    # candidate stays below the chord of its square, yet rises above
    # the chord of its rate. The change at the centre is -7.9625.
    a[0, :, 0] = 10+t
    b[0, :, 0] = 2+t+.15*i*(6-i)/30
    best[0] = -7.97
    assert visit() is not None

    # The reference can also dip below its rate chord. Its norm is
    # sqrt(1+(t-.5)²), so a change below .9 at both ends reaches one.
    a[0, :, 0] = 1.
    a[0, :, 1] = t-.5
    b[0, :, 0] = 2.
    best[0] = .95
    assert visit() is not None


def test_zebra_change_only_counts_bounds_on_final_arcs():
    from loadpath.zebradelta import _visit

    # Unit weights, constant direction, spacing with an interior peak.
    # Direction can settle immediately but spacing requires subdivision.
    a = np.zeros((1, 7, 6))
    a[:, :, 4:] = 1.
    b = a.copy()
    b[:, :, 0] = 1.
    b[:, 3, 2] = 1.
    best = np.full(2, -np.inf)
    upper = best.copy()
    lights = np.empty((2, 2))
    active = _visit(a, b, 0., 1., 1, 1e-9, best, upper, lights)
    assert active is not None
    np.testing.assert_array_equal(best, [1., 0.])
    np.testing.assert_array_equal(lights, [[0., 1.], [0., 1.]])
    assert np.isneginf(upper).all()


def test_zebra_peak_report_locates_the_step_probe():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import trimesh
    from loadpath import surfacing as S
    from loadpath.benchmarks.highlightfit import _measure

    points, faces = _cosine_panel()
    panel = trimesh.Trimesh(points, faces, process=False)
    surface = S.fit_scattered_panel(points, .08, (7, 7))
    with TemporaryDirectory() as folder:
        report = _measure(panel, surface, Path(folder)/"panel.step", zebra_rtol=1e-6)
    axes = np.linalg.svd(points - points.mean(0), full_matrices=False)[2][:2]
    for name in ("directionRadPerM", "logSpacingPerM"):
        r = report["zebraPeaks"][name]
        assert report[name] <= r["fourLightMax"] <= r["upper"] <= (1+1e-6)*r["lower"]
        tri = surface.sample_uv[faces[r["triangle"]]]
        uv = (tri.mean(0) + tri[r["probe"]])/2
        np.testing.assert_allclose(r["uv"], uv)
        np.testing.assert_allclose(r["pointMm"], surface(*uv, grid=False)[0], atol=1e-10)
        angle = np.deg2rad(r["angleDeg"])
        np.testing.assert_allclose(r["acrossStrips"], [np.cos(angle), np.sin(angle)] @ axes, atol=1e-12)
        np.testing.assert_allclose(r["viewNormal"], np.cross(*axes), atol=1e-12)
    assert "trimLoops" not in report and "trimZebraPeaks" not in report
    assert "trimLoopPeaks" not in report


def test_interior_peak_changes_replay_both_step_sites_at_one_light():
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import trimesh
    from loadpath import surfacing as S
    from loadpath.benchmarks.highlightfit import _InteriorChanges, _measure

    points, faces = _cosine_panel()
    x, y = points[:, :2].T
    points[:, 2] = np.exp(-((x+.8)/4)**2 - (y/3)**2)
    faces = np.delete(faces, [54, 55], axis=0)
    panel = trimesh.Trimesh(points, faces, process=False)
    base = S.fit_scattered_panel(points, .03, (7, 7))
    fine = S.fit_scattered_panel(points, .001, (9, 9))
    atol = .1
    sweep = _InteriorChanges(("jerk", "variation", "highlight"), atol)
    with TemporaryDirectory() as folder:
        def measure(method, surface):
            return _measure(panel, surface, Path(folder)/f"{method}.step", interior=sweep, method=method)

        assert "interiorPeakChange" not in measure("jerk", base)
        # An unchanged net still has a comparison. No trim or absolute
        # peak settings should be required to inspect interior changes.
        same = measure("variation", base)
        assert same["interiorChangeReference"] == "jerk"
        for peak in same["interiorPeakChange"].values():
            assert peak["lower"] == peak["upper"] == 0
        result = measure("highlight", fine)
    json.dumps(result, allow_nan=False)
    assert result["interiorChangeReference"] == "variation"
    assert "trimLoops" not in result and "zebraPeaks" not in result
    assert "interiorProbeChanges" not in result and "worstInteriorPeakChange" not in result
    assert "interiorRegionChanges" not in result and "worstInteriorRegionChange" not in result
    assert not sweep.saved

    tri = base.sample_uv[faces]
    probes = ((tri.mean(1, keepdims=True) + tri)/2).reshape(-1, 2)
    for k, key in enumerate(("directionRadPerM", "logSpacingPerM")):
        change = result["interiorPeakChange"][key]
        assert 0 <= change["upper"] - change["lower"] <= atol
        assert change["reference"]["triangle"] != change["candidate"]["triangle"]
        np.testing.assert_allclose(change["candidate"]["rate"] - change["reference"]["rate"], change["lower"])
        angle = np.deg2rad(change["angleDeg"])
        for name, fit in (("reference", base), ("candidate", fine)):
            site = change[name]
            uv = probes[3*site["triangle"] + site["probe"]]
            np.testing.assert_allclose(site["uv"], uv)
            np.testing.assert_allclose(site["pointMm"], fit(*uv, grid=False)[0], atol=1e-10)
            for sites in (uv[None], probes):
                peak = _zebra_scores(points, faces, fit, sites, by_light=True, lights=[angle])
                np.testing.assert_allclose(site["rate"], 1000*peak[0, k], rtol=1e-9)


def test_dense_interior_changes_replay_separate_step_peaks():
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import trimesh
    from loadpath import surfacing as S
    from loadpath.benchmarks.highlightfit import _InteriorChanges, _measure

    points, faces = _cosine_panel()
    faces = np.delete(faces, [54, 55], axis=0)
    panel = trimesh.Trimesh(points, faces, process=False)
    base = S.fit_scattered_panel(points, .03, (7, 7))
    fine = S.fit_scattered_panel(points, .001, (9, 9))
    sweep = _InteriorChanges(("jerk", "variation", "highlight"), .1, dense=True)
    with TemporaryDirectory() as folder:
        def measure(name, fit):
            return _measure(panel, fit, Path(folder)/f"{name}.step", interior=sweep, method=name)

        assert "interiorProbeChanges" not in measure("jerk", base)
        same = measure("variation", base)
        for group in same["interiorProbeChanges"].values():
            assert all(p["lower"] == p["upper"] == 0 for p in group.values())
        changed = measure("highlight", fine)
    assert not sweep.saved
    json.dumps(changed, allow_nan=False)
    # Rebuild both orbits from their distinct barycentric coordinates.
    # For the edge group probe j is opposite vertex j.
    tri = base.sample_uv[faces]
    for group, weight in (("nearEdge", .108103018168070), ("nearVertex", .816847572980458)):
        other = (np.roll(tri, 1, axis=1) + np.roll(tri, -1, axis=1))/2
        uv = (weight*tri + (1-weight)*other).reshape(-1, 2)
        peaks = changed["interiorProbeChanges"][group]
        for k, key in enumerate(("directionRadPerM", "logSpacingPerM")):
            p = peaks[key]
            assert 0 <= p["upper"] - p["lower"] <= sweep.atol
            assert p["reference"]["triangle"] != p["candidate"]["triangle"]
            np.testing.assert_allclose(p["candidate"]["rate"] - p["reference"]["rate"], p["lower"])
            lights = [np.deg2rad(p["angleDeg"])]
            for name, fit in (("reference", base), ("candidate", fine)):
                site = p[name]
                q = uv[3*site["triangle"] + site["probe"]]
                np.testing.assert_allclose(site["uv"], q, atol=1e-14, rtol=0)
                np.testing.assert_allclose(site["pointMm"], fit(*q, grid=False)[0], atol=1e-10)
                for probes in (q[None], uv):
                    rate = _zebra_scores(points, faces, fit, probes, by_light=True, lights=lights)
                    np.testing.assert_allclose(site["rate"], 1000*rate[0, k], rtol=1e-9)
    worst = changed["worstInteriorPeakChange"]
    assert worst["directionRadPerM"]["probeSet"] == "nearVertex"
    assert worst["logSpacingPerM"]["probeSet"] == "standard"


def test_interior_region_changes_keep_source_indices_around_a_hole():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import trimesh
    from loadpath import surfacing as S
    from loadpath.benchmarks.highlightfit import _InteriorChanges, _interior_regions, _measure

    points, faces = _cosine_panel()
    # The two deleted triangles share a diagonal. All four vertices
    # around the new hole belong to the boundary, including corner contacts.
    hole = faces[[54, 55]]
    faces = np.delete(faces, [54, 55], axis=0)
    panel = trimesh.Trimesh(points, faces, process=False)
    regions = _interior_regions(panel)
    outer = np.flatnonzero((abs(points[:, 0]) == 10) | (abs(points[:, 1]) == 5))
    adjacent = np.isin(faces, np.union1d(outer, hole)).any(axis=1)
    np.testing.assert_array_equal(regions["trimAdjacent"], np.flatnonzero(adjacent.repeat(3)))
    np.testing.assert_array_equal(regions["core"], np.flatnonzero(~adjacent.repeat(3)))
    # A panel made entirely of boundary triangles has no core to search.
    assert set(_interior_regions(trimesh.Trimesh(points, hole, process=False))) == {"trimAdjacent"}

    fine = S.fit_scattered_panel(points, .001, (9, 9))
    coarse = S.fit_scattered_panel(points, .03, (7, 7))
    sweep = _InteriorChanges(("jerk", "variation"), .1, dense=True, regions=regions)
    with TemporaryDirectory() as folder:
        _measure(panel, fine, Path(folder)/"a.step", interior=sweep, method="jerk")
        row = _measure(panel, coarse, Path(folder)/"b.step", interior=sweep, method="variation")
    assert not sweep.saved
    groups = row["interiorRegionChanges"]
    # The panel-wide direction peak drops at every angle on this orbit,
    # even as the peak next to the trims rises.
    assert row["interiorProbeChanges"]["nearEdge"]["directionRadPerM"]["upper"] < 0
    assert groups["trimAdjacent"]["nearEdge"]["directionRadPerM"]["lower"] > 0
    tri = fine.sample_uv[faces]
    opposite = (np.roll(tri, 1, axis=1) + np.roll(tri, -1, axis=1))/2
    probes = (.108103018168070*tri + .891896981831930*opposite).reshape(-1, 2)
    for k, key in enumerate(("directionRadPerM", "logSpacingPerM")):
        for region, indices in regions.items():
            assert set(groups[region]) == {"standard", "nearEdge", "nearVertex"}
            peak = groups[region]["nearEdge"][key]
            for role, fit in (("reference", fine), ("candidate", coarse)):
                site = peak[role]
                i = 3*site["triangle"] + site["probe"]
                assert i in indices
                np.testing.assert_allclose(site["uv"], probes[i])
                scores = _zebra_scores(points, faces, fit, probes[indices], by_light=True,
                                       lights=[np.deg2rad(peak["angleDeg"])])
                np.testing.assert_allclose(site["rate"], 1000*scores[0, k], rtol=1e-9)
        worst = row["worstInteriorRegionChange"][key]
        all_peaks = [group[key] for sets in groups.values() for group in sets.values()]
        assert worst["lower"] == max(p["lower"] for p in all_peaks)
        assert worst["upper"] == max(p["upper"] for p in all_peaks)
        assert worst["lower"] == groups[worst["region"]][worst["probeSet"]][key]["lower"]


def test_dense_interior_keeps_a_rise_hidden_by_a_larger_decreasing_peak():
    from loadpath.benchmarks.highlightfit import _worst_interior_change

    # Pooling the sites at a single light would give 9 - 10 and hide
    # the increase from 3 to 3.2. The upper bound can come from a third set.
    def rates(old, new, upper, face):
        peak = dict(lower=new-old, upper=upper, reference=dict(rate=old), candidate=dict(rate=new), face=face)
        return dict(directionRadPerM=peak, logSpacingPerM=peak)

    row = dict(interiorPeakChange=rates(10., 9., -.99, 1),
               interiorProbeChanges=dict(nearEdge=rates(3., 3.2, .21, 2), nearVertex=rates(4., 4.19, .22, 3)))
    for peak in _worst_interior_change(row).values():
        assert peak["probeSet"] == "nearEdge" and peak["face"] == 2
        assert peak["lower"] == 3.2-3. and peak["upper"] == .22
    assert "probeSet" not in row["interiorProbeChanges"]["nearEdge"]["directionRadPerM"]


def test_interior_peak_change_references_and_signed_face_bounds():
    from loadpath.benchmarks.highlightfit import _combine_peaks, _interior_reference, _trim_mode, benchmark

    for flag in ("dense_interior", "split_interior", "combined_guards"):
        for value in (True, 1, "yes"):
            with np.testing.assert_raises_regex(ValueError, flag):
                benchmark(None, None, **{flag: value})
    assert _trim_mode("combined", 2) == (2, True, "continuous", True)
    assert _trim_mode("continuous", 2) == (2, True, "continuous", False)

    for atol in (0., -1., np.inf, np.nan, True):
        with np.testing.assert_raises_regex(ValueError, "interior change"):
            benchmark(None, None, interior_change_atol=atol)
    for suffix in ("", "-cubic"):
        assert _interior_reference("variation" + suffix) == "jerk"
        for name in ("highlight", "balanced", "guarded", "peak"):
            assert _interior_reference(name + suffix) == "variation" + suffix
        for name, parent in (("refined", "peak"), ("zebra", "refined"), ("span", "zebra")):
            assert _interior_reference(name + suffix) == parent + suffix
        for name in ("trim", "matched", "interior", "swept", "thirds", "continuous", "combined"):
            assert _interior_reference(name + suffix) == "span" + suffix

    # Preserve negative changes and keep the largest attained change's
    # location even when a different face supplies the upper bound.
    a = dict(lower=-.3, upper=-.1, angleDeg=12.)
    b = dict(lower=-.2, upper=-.15, angleDeg=25.)
    groups = [dict(directionRadPerM=a, logSpacingPerM=b), dict(directionRadPerM=b, logSpacingPerM=a)]
    result = _combine_peaks(groups, faces=[1, 2])
    assert result["directionRadPerM"] == dict(b, upper=-.1, face=2)
    assert result["logSpacingPerM"] == dict(b, upper=-.1, face=1)


def test_step_trim_error_bounds_are_independent_per_loop():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import trimesh
    from loadpath import surfacing as S
    from loadpath.benchmarks.highlightfit import _measure, _worst_trim

    points, faces = _cosine_panel()
    hole = np.unique(faces[[54, 55]])
    panel = trimesh.Trimesh(points, np.delete(faces, [54, 55], axis=0), process=False)
    surface = S.fit_scattered_panel(points, .08, (7, 7))
    boundary = panel.edges_unique[np.bincount(panel.edges_unique_inverse) == 1]
    lengths = np.linalg.norm(points[boundary[:, 1]] - points[boundary[:, 0]], axis=1)
    with TemporaryDirectory() as folder:
        report = _measure(panel, surface, Path(folder)/"panel.step", (boundary, lengths), triangle_precision=1e-6)
    assert "trimLoops" not in report and len(report["trimLoopPeaks"]) == 2
    for number, peak in enumerate(report["trimLoopPeaks"]):
        edges = boundary[np.isin(boundary, hole).all(axis=1) == bool(number)]
        a, b = edges.T
        q = surface.sample_uv
        t = np.linspace(0., 1., 257)[:, None, None]
        probes = q[a] + t*(q[b]-q[a])
        source = points[a] + t*(points[b]-points[a])
        xyz = surface(*probes.reshape(-1, 2).T, grid=False).reshape(source.shape)
        assert np.linalg.norm(xyz-source, axis=2).max() <= peak["upper"] + 1e-10
        assert peak["lower"] <= peak["upper"] <= peak["lower"] + 1e-6
        i, j = peak["edge"]
        assert peak["loop"] == number and ((edges == sorted((i, j))).all(axis=1)).any()
        t = peak["fraction"]
        assert 0 <= t < 1
        np.testing.assert_allclose(peak["sourceMm"], points[i] + t*(points[j]-points[i]), atol=1e-10)
        np.testing.assert_allclose(peak["uv"], q[i] + t*(q[j]-q[i]), atol=1e-12)
        actual = surface(*peak["uv"], grid=False)[0]
        np.testing.assert_allclose(peak["pointMm"], actual, atol=1e-10)
        np.testing.assert_allclose(peak["lower"], np.linalg.norm(actual-peak["sourceMm"]), atol=1e-10)

    # Keep the strongest witness and the largest upper bound across faces.
    rows = [dict(face=1, fit=dict(trimLoopPeaks=[dict(lower=.8, upper=.81)])),
            dict(face=2, fit=dict(trimLoopPeaks=[dict(lower=.799, upper=.812)]))]
    assert _worst_trim(rows, "fit") == dict(face=1, lower=.8, upper=.812)


def test_step_trim_rejects_unrepresentable_world_space_witness():
    import trimesh
    from loadpath import classa, surfacing as S
    from loadpath.benchmarks.highlightfit import _trim_peaks

    # z = u(1-u) - v/10. Local errors remain resolvable after a large
    # translation, but publishing both XYZ positions loses the peak.
    u, v = np.meshgrid([0., .5, 1.], [0., .5, 1.], indexing="ij")
    uv = np.array([[1., .625], [.5, 1.], [0., .125]])
    z = 1e13 + u - (u == 1) - .1*v
    surface = S.Surface(np.stack((u, v, z), axis=-1), 2, 2)
    panel = trimesh.Trimesh(np.column_stack((uv, np.full(3, 1e13))), [[0, 1, 2]], process=False)
    with np.testing.assert_raises_regex(ValueError, "reproduce trim peak"):
        _trim_peaks(classa._BSplineFace.from_surface(surface), [uv], panel, uv, 1e-6)


def test_trim_zebra_peaks_cover_hole_corners_and_outer_edge_interiors():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import trimesh
    from loadpath import classa, surfacing as S
    from loadpath.benchmarks.highlightfit import _measure

    points, faces = _cosine_panel()
    x, y, _ = points.T
    points[:, 2] = np.exp(-(x/4)**2 - (y/3)**2)
    # Remove one cell near the crest. Both trim peaks occur at a
    # hole corner while the outer peaks lie between mesh vertices.
    hole = np.unique(faces[[54, 55]])
    panel = trimesh.Trimesh(points, np.delete(faces, [54, 55], axis=0), process=False)
    surface = S.fit_scattered_panel(points, .001, (9, 9))
    base = S.fit_scattered_panel(points, .03, (7, 7))
    reference = classa._face_eval(base.face())
    spacing = .16
    with TemporaryDirectory() as folder:
        path = Path(folder)/"panel.step"
        report = _measure(panel, surface, path, zebra_rtol=1e-6, trim_spacing=spacing)
        # Split within edges, including the short hole loop.
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 37*len(ff._DERIVS)*points.itemsize):
            blocked = _measure(panel, surface, path, zebra_rtol=1e-6, trim_spacing=spacing, match_lights=True,
                               reference=reference, change_atol=1e-5)
        swept = _measure(panel, surface, path, zebra_rtol=1e-6, trim_spacing=spacing,
                         match_lights=True, sweep_lights=True)
        thirds = _measure(panel, surface, path, zebra_rtol=1e-6, trim_spacing=spacing,
                          match_lights=True, sweep_lights="thirds")

    boundary = panel.edges_unique[np.bincount(panel.edges_unique_inverse) == 1]
    assert len(report["trimLoops"]) == 2
    for number, loop in enumerate(report["trimLoops"]):
        edges = boundary[np.isin(boundary, hole).all(axis=1) == bool(number)]
        assert loop["edges"] == len(edges)
        # Independently sample undirected edges and include each corner once.
        q = surface.sample_uv
        probes = [q[np.unique(edges)]]
        for i, j in edges:
            count = int(np.ceil(np.linalg.norm(points[i] - points[j])/spacing))
            probes.append(np.linspace(q[i], q[j], count+1)[1:-1])
        probes = np.vstack(probes)
        assert loop["probes"] == len(probes)
        assert "lightPeaks" not in loop and "peakChange" not in loop
        lights = blocked["trimLoops"][number]["lightPeaks"]
        angles = _zebra_scores(points, panel.faces, surface, probes, by_light=True)
        np.testing.assert_allclose(lights["directionRadPerM"], 1000*angles[:, 0], rtol=1e-9)
        np.testing.assert_allclose(lights["logSpacingPerM"], 1000*angles[:, 1], rtol=1e-9)
        dense = swept["trimLoops"][number]["lightPeaks"]
        expected = _zebra_scores(points, panel.faces, surface, probes, by_light=True, sweep=True)
        np.testing.assert_allclose(dense["directionRadPerM"], 1000*expected[:, 0], rtol=1e-9)
        np.testing.assert_allclose(dense["logSpacingPerM"], 1000*expected[:, 1], rtol=1e-9)
        for key, values in thirds["trimLoops"][number]["lightPeaks"].items():
            assert len(values) == 540
            np.testing.assert_array_equal(values[::3], dense[key])
        expected = _zebra_scores(points, panel.faces, surface, probes)
        for key, units in (("direction", "directionRadPerM"), ("logSpacing", "logSpacingPerM")):
            change = blocked["trimLoops"][number]["peakChange"][units]
            assert 0 <= change["upper"] - change["lower"] <= 1e-5
            np.testing.assert_allclose(change["candidate"]["rate"] - change["reference"]["rate"], change["lower"])
            angle = np.deg2rad(change["angleDeg"])
            for name, fit in (("reference", base), ("candidate", surface)):
                site = change[name]
                assert site["loop"] == number
                i, j = site["edge"]
                uv = q[i] + site["fraction"]*(q[j] - q[i])
                np.testing.assert_allclose(site["uv"], uv)
                np.testing.assert_allclose(site["pointMm"], fit(*uv, grid=False)[0], atol=1e-10)
                rates = _zebra_scores(points, panel.faces, fit, probes, by_light=True, lights=[angle])
                np.testing.assert_allclose(site["rate"], 1000*rates[0, int(key == "logSpacing")], rtol=1e-9)
            r = loop["zebraPeaks"][units]
            other = blocked["trimLoops"][number]["zebraPeaks"][units]
            assert r["loop"] == number and report["trimZebraPeaks"][units]["loop"] == 1
            i, j = r["edge"]
            assert ((edges == sorted((i, j))).all(axis=1)).any()
            t = r["fraction"]
            assert (t == 0) if number else (0 < t < 1)
            uv = (1-t)*q[i] + t*q[j]
            np.testing.assert_allclose(r["uv"], uv)
            np.testing.assert_allclose(r["pointMm"], surface(*uv, grid=False)[0], atol=1e-10)
            witness = _zebra_scores(points, panel.faces, surface, uv[None, :])
            np.testing.assert_allclose(r["lower"], 1000*witness[key]["lower"], rtol=1e-6)
            for rate in (r, other):
                assert rate["fourLightMax"] <= rate["upper"] <= rate["lower"]*(1+1e-6)
                np.testing.assert_allclose(rate["lower"], 1000*expected[key]["lower"], rtol=1e-6)
            np.testing.assert_allclose(other["fourLightMax"], r["fourLightMax"], rtol=1e-10)


def test_split_trim_probes_replay_separate_vertex_and_midpoint_peaks():
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import trimesh
    from loadpath import classa, surfacing as S
    from loadpath.benchmarks.highlightfit import _measure

    points, faces = _cosine_panel()
    x, y = points[:, :2].T
    points[:, 2] = np.cos(x*.4)*np.cos(y*.6)
    hole = np.unique(faces[[54, 55]])
    panel = trimesh.Trimesh(points, np.delete(faces, [54, 55], axis=0), process=False)
    base = S.fit_scattered_panel(points, .5, (7, 7))
    fine = S.fit_scattered_panel(points, .5, (9, 9))
    # A single interval per edge omits all midpoints. Two intervals
    # include all of them but still obscure the outer loop's spacing rise.
    cache = 17*len(ff._DERIVS)*points.itemsize
    with TemporaryDirectory() as folder, patch.object(S, "_BASIS_CACHE_MAX_ENTRY", cache):
        def measure(spacing, split):
            return _measure(panel, fine, Path(folder)/"panel.step", zebra_rtol=1e-6, trim_spacing=spacing,
                            reference=classa._face_eval(base.face()), change_atol=1e-5, split_trim_probes=split)

        plain = measure(1.3, False)
        result = measure(1.3, True)
        coarse = measure(3., True)

    assert "worstTrimPeakChange" not in plain
    boundary = panel.edges_unique[np.bincount(panel.edges_unique_inverse) == 1]
    q = fine.sample_uv
    for i, loop in enumerate(result["trimLoops"]):
        assert {k: v for k, v in loop.items() if k != "probeChanges"} == plain["trimLoops"][i]
        edges = boundary[np.isin(boundary, hole).all(axis=1) == bool(i)]
        for group, t, probes in (("vertices", 0., q[np.unique(edges)]), ("midpoints", .5, q[edges].mean(1))):
            for k, units in enumerate(("directionRadPerM", "logSpacingPerM")):
                peak = loop["probeChanges"][group][units]
                assert 0 <= peak["upper"] - peak["lower"] <= 1e-5
                other = coarse["trimLoops"][i]["probeChanges"][group][units]
                assert abs(peak["lower"] - other["lower"]) <= 1e-5
                angle = np.deg2rad(peak["angleDeg"])
                for role, fit in (("reference", base), ("candidate", fine)):
                    site = peak[role]
                    assert site["loop"] == i and site["fraction"] == t
                    a, b = site["edge"]
                    np.testing.assert_allclose(site["uv"], (1-t)*q[a] + t*q[b])
                    for sites in (probes, np.array([site["uv"]])):
                        rates = _zebra_scores(points, panel.faces, fit, sites, by_light=True, lights=[angle])
                        np.testing.assert_allclose(site["rate"], 1000*rates[0, k], rtol=1e-9)
                np.testing.assert_allclose(peak["lower"], peak["candidate"]["rate"] - peak["reference"]["rate"])
    for key, group in (("directionRadPerM", "vertices"), ("logSpacingPerM", "midpoints")):
        outer = result["trimLoops"][0]
        peak = outer["probeChanges"][group][key]
        assert peak["lower"] > outer["peakChange"][key]["upper"]
        assert result["worstTrimPeakChange"][key] == dict(peak, probeSet=group)


def test_trim_zebra_spacing_requires_a_light_search_and_positive_distance():
    from loadpath.benchmarks.highlightfit import benchmark

    for split, atol in ((True, None), (1, 1e-5)):
        with np.testing.assert_raises_regex(ValueError, "split_trim_probes"):
            benchmark(None, None, split_trim_probes=split, trim_change_atol=atol)
    for spacing, rtol in ((1., None), (0., 1e-6), (-1., 1e-6), (np.inf, 1e-6), (np.nan, 1e-6)):
        with np.testing.assert_raises_regex(ValueError, "trim spacing"):
            benchmark(None, None, zebra_rtol=rtol, trim_spacing=spacing)
    for spacing, rounds, atol in ((1., 0, 1e-6), (None, 1, 1e-6), (1., 1, 0.), (1., 1, np.nan)):
        with np.testing.assert_raises_regex(ValueError, "trim change"):
            benchmark(None, None, triangle_precision=.001, light_rounds=1, zebra_refine=True, span_refine=True,
                      zebra_rtol=1e-6, trim_spacing=spacing, trim_rounds=rounds, trim_change_atol=atol)


def test_trimmed_highlight_cell_assembly_matches_dense_spline():
    from loadpath import highlightfit as hf
    from loadpath import surfacing as S

    # Unequal spans, exact knots, repeated stations and a hole in the
    # interior. A single quintic span has no interior knot at all.
    rng = np.random.default_rng(911)
    for poles in ((6, 6), (8, 11)):
        edges = [np.unique(S._flat_knots(n, 5, False)) for n in poles]
        knots = np.stack(np.meshgrid(*edges), -1).reshape(-1, 2)
        uv = np.vstack((knots, knots[:3], rng.random((87, 2))))
        uv = uv[(uv[:, 0] < .4) | (uv[:, 1] > .8) | (uv[:, 0] == 1)]
        rng.shuffle(uv)
        span = (20., 40.)
        W = hf._jets(uv, poles, span)
        cells = hf._JetBasis(uv, poles, span)
        h = rng.normal(size=np.prod(poles))
        np.testing.assert_allclose(cells @ h, W @ h, rtol=1e-12, atol=1e-13)
        # Use arbitrary local slopes to check the chain rule independently
        # of the particular reflection formula and the data weighting.
        dr = rng.normal(size=(len(uv), 16, 9))
        r = rng.normal(size=(len(uv), 16))
        J = (dr @ W).reshape(r.size, len(h))
        H, g = cells.normal_equations(dr, r)
        np.testing.assert_allclose(H, J.T @ J, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(g, J.T @ r.ravel(), rtol=1e-12, atol=1e-12)
        # The guarded pass takes one rate across the lights without
        # flattening the full derivative array before gathering each cell.
        for k in (0, 1):
            slopes = dr.reshape(len(uv), 4, 2, 2, 9)[:, :, k]
            values = r.reshape(len(uv), 4, 2, 2)[:, :, k]
            expected = cells.normal_equations(slopes.reshape(len(uv), 8, 9), values)
            actual = cells.normal_equations(slopes, values)
            for a, b in zip(actual, expected):
                np.testing.assert_array_equal(a, b)


def test_guarded_light_blocks_match_one_pass():
    from unittest.mock import patch
    from loadpath import highlightfit as hf, surfacing as S

    points, faces = _cosine_panel()
    options = dict(energy="guarded", triangle_precision=1e-5, light_rounds=1)
    args = points, faces, .08, (7, 7)
    whole = hf.fit_panel(*args, **options)
    # Fit 112 centroids in uneven groups for both four and twelve lights.
    block = 17
    budget = block * len(hf._REFINED_ANGLES) * 4 * 9 * np.dtype(float).itemsize
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", budget), \
            patch.object(hf, "_zebra_jacobian", wraps=hf._zebra_jacobian) as jac:
        blocked = hf.fit_panel(*args, **options)
    sizes = [len(call.args[0]) for call in jac.call_args_list if len(call.args[2]) == 12]
    assert sizes == [block]*(len(faces)//block) + [len(faces) % block]
    np.testing.assert_array_equal(blocked.poles, whole.poles)
    assert blocked.fit == whole.fit


def test_zebra_jacobian_matches_complex_steps_for_all_nine_derivatives():
    from loadpath import highlightfit as hf

    jets = np.random.default_rng(8).normal(0., .2, (19, 9))
    jets[0, 2:5] = 0.  # Stationary phase even with nonzero third derivatives.
    jets[1, :2] = 0.   # Normal incidence.
    angles = np.array([0., .3, 1.7])
    # The normal-incidence shortcut must agree with the general path
    # taken when the same point is evaluated among tilted neighbours.
    np.testing.assert_allclose(hf.zebra_field(jets[1:2], 1., angles),
                               hf.zebra_field(jets, 1., angles)[1:2])
    for size in (1., 1000.):
        ref = np.stack([hf.zebra_field(jets + 1e-30j*d, size, angles).imag.reshape(len(jets), -1)
                        for d in np.eye(9)], axis=-1) * 1e30
        np.testing.assert_allclose(hf._zebra_jacobian(jets, size, angles), ref, rtol=1e-11, atol=1e-11)


def test_grid_loss_freezes_light_weights_and_matches_complex_steps():
    from unittest.mock import patch
    from loadpath import highlight as h, highlightfit as hf, surfacing as S

    rng = np.random.default_rng(39)
    jets = rng.normal(0., .2, (29, 9))
    jets[0] = 0.  # Flat, stationary site among curved neighbours.
    jets[1, :2] = [-12., 8.]
    weights = rng.random((len(jets), 1))
    size, angles = 340., hf._REFINED_ANGLES
    flat = np.zeros_like(jets)
    with np.testing.assert_raises_regex(ValueError, "degenerate stripe"):
        h._GridLoss(weights, size, angles)(flat)
    flat[0, 1] = 1.  # The reflected ray points along the first strip.
    with np.testing.assert_raises_regex(ValueError, "singular reflection phase"):
        h._GridLoss(weights, size, angles)(flat)

    loss = h._GridLoss(weights, size, angles)
    curvature = ff.graph_variation(jets) * weights
    rates = hf.zebra_field(jets, size, angles) * weights[:, :, None, None]
    scale = np.sqrt(np.sum(rates**2, axis=(0, 1, 3)))
    factor = np.linalg.norm(curvature) / (np.sqrt(2.) * scale)
    expected = np.column_stack((curvature, (rates * factor[:, None]).reshape(len(jets), -1)))
    with patch.object(hf, "zebra_field", wraps=hf.zebra_field) as field:
        np.testing.assert_array_equal(loss(jets), expected)
        actual = h._partials(loss, jets)
        assert field.call_count == 1
    reference = loss.reference.copy()
    np.testing.assert_allclose(reference, np.sum(curvature**2) * np.array([1., .5, .5]))
    loss(jets * .7)
    np.testing.assert_array_equal(loss.reference, reference)
    np.testing.assert_array_equal(loss.factor, factor)
    ref = np.stack([loss(jets + 1e-30j*d).imag for d in np.eye(9)], axis=-1) * 1e30
    np.testing.assert_allclose(actual, ref, rtol=1e-11, atol=1e-11)
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 3 * 2 * actual[0, 4:].nbytes), \
            patch.object(hf, "_zebra_jacobian", wraps=hf._zebra_jacobian) as jac:
        np.testing.assert_array_equal(h._partials(loss, jets), actual)
    assert [len(call.args[0]) for call in jac.call_args_list] == [3]*9 + [2]


def test_grid_loss_packs_the_same_weighted_columns_as_numpy():
    from unittest.mock import patch
    from loadpath import highlight as h, highlightfit as hf, surfacing as S

    rng = np.random.default_rng(23)
    jets = rng.normal(size=(17, 9))*.2
    jets[0] = 0.
    jets[1, :2] = [1. - 1e-6, 0.]  # Near the singular light at pi/2.
    jets[-1, :2] = [-12., 8.]
    weights = np.geomspace(.001, 1., len(jets))[:, None]
    loss = h._GridLoss(weights, 350., hf._REFINED_ANGLES)
    loss(jets)
    # Put the steep site alone in the tail. Reversed walks must read
    # each derivative and its quadrature weight in the given order.
    block_bytes = 8 * 2 * 4 * len(loss.angles) * 9 * jets.itemsize
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", block_bytes):
        for sites in (jets, jets[::-1]):
            with patch.object(hf.config, "DISABLE_JIT", True):
                expected = loss.partials(sites)
            np.testing.assert_array_equal(loss.partials(sites), expected)


def test_grid_loss_component_gradients_in_solve_coordinates():
    from loadpath import highlight as h, highlightfit as hf

    rng = np.random.default_rng(39)
    axes = np.linspace(0, 1, 11), np.linspace(0, 1, 8)
    transforms = [rng.normal(size=(n, n)) for n in (7, 6)]
    basis = h._TensorBasis((7, 6), (4., 6.), axes, transforms)
    jet = basis @ rng.normal(0., .01, 42)
    loss = h._GridLoss(rng.random((len(jet), 1)), np.hypot(4., 6.), hf._REFINED_ANGLES)
    r = loss(jet).ravel()
    _, rhs = h._normal_equations(basis, loss, jet, np.zeros(42), r)
    np.testing.assert_allclose(loss.gradients.sum(axis=0), -rhs, rtol=1e-11)
    for d in rng.normal(size=(4, 42)):
        rates = loss.energies(loss(jet + 1e-30j*(basis @ d))).imag * 1e30
        np.testing.assert_allclose(2 * loss.gradients @ d, rates, rtol=1e-11)


def test_grid_loss_side_gradients_and_trials_match_full_loss():
    from unittest.mock import patch
    from loadpath import highlight as h, surfacing as S

    rng = np.random.default_rng(619)
    knots = (np.r_[np.zeros(6), .25, .25, .65, np.ones(6)],
             np.r_[np.zeros(6), .55, .55, np.ones(6)])
    poles = tuple(len(k)-6 for k in knots)
    span = (6., -4.)
    inverse = [rng.normal(size=(n, n)) for n in poles]
    sites = [-.1, 0., np.nextafter(.25, 0.), .25, .55, .65, 1., 1.1]
    axes = h._axes(poles, span, (sites, sites), inverse, knots)
    for axis, k, length, transform in zip(axes, knots, span, inverse):
        for order, actual in enumerate(axis):
            expected = S._axis_basis(k, 5, False, sites, order) / length**order
            np.testing.assert_array_equal(actual, expected @ transform)

    nodes, weights = zip(*(S._quadrature(np.unique(k), 6) for k in knots))
    c = rng.normal(0., .01, np.prod(poles))
    with patch.object(h, "_partials", side_effect=AssertionError):
        edges = h._edge_losses(poles, span, nodes, weights, inverse, knots, c)
    assert len(edges) == 4
    for edge, model, gradients in edges:
        full = h._GridLoss(model.curvature.weights, model.size, model.angles)
        jet = edge @ c
        full.linearize(edge, jet, full(jet))
        np.testing.assert_array_equal(model.reference, full.reference)
        np.testing.assert_array_equal(model.factor, full.factor)
        np.testing.assert_array_equal(gradients, full.gradients[1:])
        trial = edge @ (c + rng.normal(0., .001, len(c)))
        np.testing.assert_array_equal(model.edge_energies(trial), full.energies(full(trial))[1:])


def test_grid_loss_preserves_component_gradient_order():
    from loadpath import highlightfit as hf

    rng = np.random.default_rng(270)
    for sites, lights in ((1, 1), (9, 5), (31, 12)):
        values = rng.normal(size=(sites, 4 + 4*lights))
        values *= np.exp2(rng.integers(-20, 21, size=values.shape))
        p = rng.normal(size=(*values.shape, 9))
        rows = np.full((3, sites, 9), np.nan)
        hf._grid_gradient_rows(p, values, rows)
        expected = np.empty_like(rows)
        np.einsum("ni,nij->nj", values[:, :4], p[:, :4], out=expected[0])
        np.einsum("nlka,nlkaj->knj", values[:, 4:].reshape(sites, lights, 2, 2),
                  p[:, 4:].reshape(sites, lights, 2, 2, 9), out=expected[1:])
        np.testing.assert_array_equal(rows, expected)


def test_slope_mix_checks_crossings_and_endpoints():
    from loadpath.highlight import _slope_mix

    a = np.array([-2., -1., 1.])
    b = np.array([1., -.5, -2.])
    assert _slope_mix(a, b) == .5
    assert _slope_mix(a, a+1) == 0.
    assert _slope_mix(a, a-1) == 1.
    assert _slope_mix(a, a) == 0.


def test_grid_loss_preserves_pairwise_stripe_energy_order():
    from unittest.mock import patch
    from loadpath import highlight as h, highlightfit as hf

    rng = np.random.default_rng(127)
    for sites, lights in ((1, 1), (9, 5), (36**2, 12)):
        packed = rng.standard_normal((sites, 4 + 4*lights))
        packed *= np.exp2(rng.integers(-20, 21, size=packed.shape))
        for values in (packed, packed[::-1], packed.astype(np.float32), packed + 1e-30j):
            stripes = values[:, 4:].reshape(sites, lights, 2, 2)
            expected = np.r_[np.sum(values[:, :4]**2), np.einsum("ijkl,ijkl->k", stripes, stripes)]
            np.testing.assert_array_equal(h._GridLoss.energies(values), expected)
            with patch.object(hf.config, "DISABLE_JIT", True):
                np.testing.assert_array_equal(h._GridLoss.energies(values), expected)


def test_grid_loss_trials_match_full_rates_and_check_every_phase():
    from unittest.mock import patch
    from loadpath import highlight as h, highlightfit as hf

    rng = np.random.default_rng(42)
    jets = rng.normal(size=(47, 9))*.2
    weights = rng.random((len(jets), 1))
    loss = h._GridLoss(weights, 340., hf._REFINED_ANGLES)
    loss(jets)
    jets[0, :2] = [-12., 8.]
    jets[-1, :2] = [0., 1. - 1e-12]
    flat = jets.copy()
    flat[:, :2] = 0.
    for rows in (jets[::-1], np.asfortranarray(jets), flat):
        rates = hf.zebra_field(rows, loss.size, loss.angles) * weights[:, :, None, None]
        rates *= loss.factor[:, None]
        curvature = ff.graph_variation(rows) * weights
        expected = np.column_stack((curvature, rates.reshape(len(rows), -1)))
        actual = loss(rows)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(loss.energies(actual)[1:], np.sum(rates**2, axis=(0, 1, 3)))
        np.testing.assert_array_equal(loss.edge_energies(rows), loss.energies(actual)[1:])
        with patch.object(hf.config, "DISABLE_JIT", True):
            np.testing.assert_array_equal(loss(rows), expected)
            np.testing.assert_array_equal(loss.edge_energies(rows), loss.energies(actual)[1:])

    # One quadrature weight for the whole scan must still broadcast.
    uniform = h._GridLoss(weights[:1], 340., list(loss.angles))
    first = uniform(jets)
    np.testing.assert_array_equal(uniform(jets), first)

    # The first evaluation had valid phases. A later trial can still
    # line up with a strip at just one site.
    jets[-1, 1] = 1.
    with np.testing.assert_raises_regex(ValueError, "singular reflection phase"):
        loss(jets)
    with np.testing.assert_raises_regex(ValueError, "singular reflection phase"):
        loss.edge_energies(jets)


def test_highlight_fit_fairs_inside_the_trim_at_matched_distance():
    from loadpath import highlightfit

    x, y = np.meshgrid(np.linspace(-30., 30., 19), np.linspace(-20., 20., 13))
    z = x*x/300 + y*y/500 + .2*np.cos(x/5 + y/10)
    points = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    ids = np.arange(x.size).reshape(x.shape)
    i = ids[:-1, :-1].ravel()
    j = i + x.shape[1]
    faces = np.vstack([np.column_stack([i, i+1, j]), np.column_stack([i+1, j+1, j])])
    for rounds in (0, -1, 1.5, True):
        with np.testing.assert_raises_regex(ValueError, "rounds"):
            highlightfit.fit_panel(points, faces, rounds=rounds)
    for mode in ("variation", "highlight"):
        surface = highlightfit.fit_panel(points, faces, .08, poles=(8, 7), energy=mode)
        trail = surface.fit["trail"]
        assert len(trail) >= 2 and (np.diff(trail) < 0).all()
        assert .07999 < surface.fit["rmsDeviation"] <= .08
        error = surface(*surface.sample_uv.T, grid=False) - points
        np.testing.assert_allclose(np.sqrt(np.mean(np.sum(error**2, axis=1))), surface.fit["rmsDeviation"])

    with np.testing.assert_raises_regex(ValueError, "loss"):
        highlightfit.fit_panel(points, faces, loss="unknown")
    cubic = highlightfit.fit_panel(points, faces, .08, poles=(8, 7), loss="cubic")
    distances = np.linalg.norm(cubic(*cubic.sample_uv.T, grid=False) - points, axis=1)
    np.testing.assert_allclose(np.sqrt(np.mean(distances**2)), .08)
    np.testing.assert_allclose(distances.max(), cubic.fit["maxDeviation"])
    assert distances.max() < surface.fit["maxDeviation"]
    assert cubic.fit["trail"] and np.all(np.diff(cubic.fit["trail"]) < 0)

    # An angular update starts at the curvature fit. Its data budget
    # includes the worst vertex, with the same input triangles.
    for loss in ("quadratic", "cubic"):
        base = highlightfit.fit_panel(points, faces, .08, poles=(8, 7), energy="variation", loss=loss)
        edited = highlightfit.fit_panel(points, faces, .08, poles=(8, 7), energy="balanced", loss=loss)
        for metric in ("rmsDeviation", "maxDeviation"):
            assert edited.fit[metric] <= base.fit[metric] + 1e-12
        assert edited.fit["trail"] and edited.fit["trail"][-1] < 2.


def test_guarded_trim_integrates_across_knots_in_both_directions():
    from loadpath import highlightfit

    # A diagonal crosses both knot lines at once. The last two
    # segments are parallel to a knot line, one exactly on it.
    a = np.array([[0., 0.], [1., 1.], [1., 0.], [.5, 1.]])
    b = np.array([[1., 1.], [0., 0.], [1., 1.], [.5, 0.]])
    edge, t, w = highlightfit._edge_rule(a, b, (7, 7))
    u, v = (a[edge] + t[:, None]*(b[edge] - a[edge])).T
    height = (np.maximum(2*u-1, 0)*np.maximum(2*v-1, 0))**5
    np.testing.assert_allclose(np.bincount(edge, w), 1., rtol=1e-13)
    np.testing.assert_allclose(np.bincount(edge, w*height**2), [1/42, 1/42, 1/22, 0.], rtol=1e-13)


def test_guarded_highlights_preserve_vertices_centres_and_trim_with_a_hole():
    import trimesh
    from loadpath import highlightfit, panelerror

    # Unequal areas and edge lengths. Remove one cell for an inner rim.
    x, y = np.meshgrid(60*np.linspace(0., 1., 19)**2 - 30, np.linspace(-20., 20., 13))
    z = x*x/300 + y*y/500 + .2*np.cos(x/6 + y/10)
    points = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    ids = np.arange(x.size).reshape(x.shape)
    i = ids[:-1, :-1].ravel()
    i = i[i != ids[5, 11]]
    j = i + x.shape[1]
    faces = np.vstack([np.column_stack([i, i+1, j]), np.column_stack([i+1, j+1, j])])
    panel = trimesh.Trimesh(points, faces, process=False)
    rim = np.bincount(panel.edges_unique_inverse) == 1
    edges = panel.edges_unique[rim]
    lengths = panel.edges_unique_length[rim]

    def errors(surface):
        def at(indices, weights):
            uv = surface.sample_uv[indices].mean(axis=1)
            d = np.linalg.norm(surface(*uv.T, grid=False) - points[indices].mean(axis=1), axis=1)
            return np.average(d*d, weights=weights), d.max()

        # Independently integrate the short rim segments with a higher order rule.
        t, w = np.polynomial.legendre.leggauss(24)
        B = np.column_stack([1-t, 1+t])/2
        uv = (B @ surface.sample_uv[edges]).reshape(-1, 2)
        delta = surface(*uv.T, grid=False) - (B @ points[edges]).reshape(-1, 3)
        integral = lengths @ np.sum(delta**2, axis=1).reshape(len(edges), -1) @ w
        return np.array([*at(np.arange(len(points))[:, None], None),
                         *at(faces, panel.area_faces), *at(edges, lengths), integral])

    def stripes(surface, angles):
        # Evaluate the physical spline derivatives independently of the
        # local Jacobian, using the training centroids and projected areas.
        axes = np.linalg.svd(points - points.mean(0), full_matrices=False)[2][:2]
        span = np.ptp(points @ axes.T, axis=0)
        uv = surface.sample_uv[faces]
        a, b, c = uv.transpose(1, 0, 2)
        areas = abs((b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) - (b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0]))
        W = highlightfit._jets(uv.mean(1), surface.poles.shape[:2], span)
        h = (surface.poles - surface.poles[0, 0]) @ np.cross(*axes)
        field = highlightfit.zebra_field(W @ h.ravel(), np.linalg.norm(span), angles)
        return np.average(np.sum(field**2, axis=(1, 3)), axis=0, weights=areas)

    for loss in ("quadratic", "cubic"):
        base = highlightfit.fit_panel(points, faces, .08, (8, 7), energy="variation", loss=loss)
        edit = highlightfit.fit_panel(points, faces, .08, (8, 7), energy="guarded", loss=loss)
        assert (errors(edit) <= errors(base) + 1e-12).all()
        assert edit.fit["trail"] and (np.diff([2., *edit.fit["trail"]]) < 0).all()
        bounded = highlightfit.fit_panel(points, faces, .08, (8, 7), energy="guarded", loss=loss,
                                         triangle_precision=1e-5)
        assert (errors(bounded) <= errors(base) + 1e-12).all()
        reference = panelerror.triangle_peak(base.face(), points, faces, base.sample_uv, 1e-5)
        assert bounded.fit["trianglePeak"]["upper"] <= reference["lower"]
        assert bounded.fit["trail"] and (np.diff([3., *bounded.fit["trail"]]) < 0).all()
        refined = highlightfit.fit_panel(points, faces, .08, (8, 7), energy="guarded", loss=loss,
                                         triangle_precision=1e-5, light_rounds=2)
        assert refined.fit["trail"] == bounded.fit["trail"]
        assert refined.fit["lightTrail"] and (np.diff([3., *refined.fit["lightTrail"]]) < 0).all()
        assert (errors(refined) <= errors(bounded) + 1e-12).all()
        assert refined.fit["trianglePeak"]["upper"] <= bounded.fit["trianglePeak"]["lower"]
        for source, angles in ((base, highlightfit._ANGLES), (bounded, highlightfit._REFINED_ANGLES)):
            assert (stripes(refined, angles) <= stripes(source, angles) + 1e-12).all()


def test_zebra_correction_rechecks_both_peaks_after_they_move():
    from loadpath import highlightfit as hf

    # Both original contacts improve, but a new one can be worse.
    uv = np.array([[.2, .2], [.5, .5], [.8, .8]])
    jets = np.zeros((3, 9))
    jets[:, 2] = 1.
    jets[0, 8] = jets[1, 6] = 1.
    objective = hf._ZebraObjective(jets, uv, (6, 6), np.ones(2))
    trial = jets.copy()
    trial[:, 5:] *= .5
    assert objective.accepts(trial)
    for k in (6, 8):
        moved = trial.copy()
        moved[2, k] = 2.
        assert not objective.accepts(moved)
    trial[2, :2] = [.6, .8]
    assert not objective.accepts(trial)
    assert not hf._ZebraObjective(np.zeros_like(jets), uv, (6, 6), np.ones(2)).forms


def test_trim_light_limits_follow_moving_peaks_at_intermediate_lights():
    from loadpath import highlightfit as hf

    uv = np.linspace(.15, .85, 6).reshape(-1, 2)
    jets = np.zeros((3, 9))
    jets[:, 2] = jets[:, 4] = 1.
    jets[0, 5] = 1.
    jets[1, 5], jets[1, 7] = .25, -.25
    args = jets, uv, (6, 6), np.array([.6, .8])
    overall = hf._ZebraObjective(*args)
    matched = hf._ZebraObjective(*args, match_lights=True)
    trial = jets.copy()
    trial[:, 5:] *= .5
    assert matched.accepts(trial)
    # Both all-angle maxima and all four original lights improve. The
    # third site spoils spacing at 120° or direction at 15° and 105°.
    for moved in ([0, -1, 4, 0], [-5, 4, 2, 0]):
        trial[2, 5:] = np.array(moved)/20
        assert overall.accepts(trial)
        assert not matched.accepts(trial)
    # A zero rate at one light has no relative slope.
    assert not hf._ZebraObjective(jets[:1], uv[:1], *args[2:], match_lights=True).forms


def test_trim_light_slopes_predict_relative_changes_on_the_net():
    from loadpath import highlightfit as hf

    uv = np.linspace(.15, .85, 6).reshape(-1, 2)
    poles, span = (6, 6), np.array([.6, .8])
    W = hf._jets(uv, poles, span)
    h, change = np.random.default_rng(12).normal(size=(2, 36))*.01
    objective = hf._ZebraObjective(W @ h, uv, poles, span, match_lights=True)

    def peaks(t):
        field = hf.zebra_field(W @ (h + t*change), np.linalg.norm(span), hf._REFINED_ANGLES)
        return np.linalg.norm(field, axis=-1).max(axis=0).ravel()

    dt = 1e-6
    slope = (np.log(peaks(dt)) - np.log(peaks(-dt)))/(2*dt)
    np.testing.assert_allclose(objective.light_slopes @ change, slope, atol=1e-8, rtol=1e-8)


def test_trim_sweep_finds_a_new_site_between_improving_lights():
    from loadpath import highlightfit as hf

    np.testing.assert_array_equal(hf._SWEEP[::15], hf._REFINED_ANGLES)
    np.testing.assert_allclose(np.rad2deg(hf._SWEEP), np.arange(180))
    uv = np.linspace(.15, .85, 6).reshape(-1, 2)
    jets = np.zeros((3, 9))
    jets[:, 2] = jets[:, 4] = 1.
    # The third site's original stripe rates are one tenth of the first.
    # Moving its third derivatives spoils direction or spacing between
    # the twelve lights even as the global peaks and all twelve improve.
    for base, moved, kind in (([[0, -3, -1, 4], [0, -4, 0, -3]], [-2, 3, 1, 0], 0),
                              ([[2, 4, 4, 1], [3, -1, -3, 0]], [-3, -3, 0, 0], 1)):
        jets[:2, 5:] = base
        jets[2, 5:] = jets[0, 5:]/10
        trial = jets.copy()
        trial[:, 5:] *= .5
        args = jets, uv, (6, 6), np.array([.6, .8])
        obj = hf._ZebraObjective(*args, match_lights=True, sweep_lights=True)
        assert obj.accepts(trial)
        trial[2, 5:] = moved
        assert hf._ZebraObjective(*args, match_lights=True).accepts(trial)
        assert not obj.accepts(trial)
        Q = np.eye(36, 37)
        extra = obj.separate_lights(trial, Q)
        assert any(i == 2 and k == kind and j % 15 for i, j, k in obj.active)
        # Both sites get rows. Only the incumbent starts at the limit.
        slack = extra["fun"](np.r_[np.zeros(36), 1.])
        current, new = np.split(slack, 2)
        np.testing.assert_allclose(current, 0., atol=1e-14)
        np.testing.assert_allclose(new, .9, atol=1e-14)
        assert obj.separate_lights(trial, Q) is None


def test_trim_thirds_catch_a_peak_switch_across_the_last_degree():
    from unittest.mock import patch
    from loadpath import highlightfit as hf

    np.testing.assert_array_equal(hf._THIRDS[::3], hf._SWEEP)
    np.testing.assert_allclose(np.rad2deg(hf._THIRDS), np.arange(540)/3)
    # At normal incidence with identity Hessian, a rank-one cubic
    # gives a spacing rate proportional to cos² of the angle offset.
    # Two such peaks cross at 179.25°, each at half height. The third
    # site supplies a direction floor, then overtakes both spacing peaks.
    angles = np.deg2rad([134.25, 224.25, 179.25])
    c, s = np.cos(angles), np.sin(angles)
    cubic = np.column_stack([c**3, c*c*s, c*s*s, s**3])
    jets = np.zeros((3, 9))
    jets[:, 2] = jets[:, 4] = 1.
    jets[:2, 5:] = cubic[:2]
    jets[2, 5:] = [.4, 0, -.4, 0]
    args = jets, np.linspace(.1, .9, 6).reshape(3, 2), (6, 6), np.array([.6, .8])
    trial = jets.copy()
    trial[:, 5:] = .503*cubic
    assert hf._ZebraObjective(*args, match_lights=True, sweep_lights=True).accepts(trial)
    obj = hf._ZebraObjective(*args, match_lights=True, sweep_lights="thirds")
    assert not obj.accepts(trial)
    Q = np.eye(36, 37)
    assert obj.separate_lights(trial, Q) is not None
    light = 3*179 + 1
    assert (1, light, 1) in obj.active and (2, light, 1) in obj.active
    assert obj.separate_lights(trial, Q) is None
    # Widen the rise. The worst light already has both rows, but the
    # next violation in the same interval must still get its own rows.
    trial[:, 5:] = .512*cubic
    with patch.object(hf, "_light_maxima", wraps=hf._light_maxima) as scan:
        assert obj.separate_lights(trial, Q) is not None
        assert (0, light-1, 1) in obj.active and (2, light-1, 1) in obj.active
        # Repeating the same step should find the next light without
        # another scan, even when the solver returns a fresh array.
        assert obj.separate_lights(trial.copy(), Q) is not None
        assert (1, light+1, 1) in obj.active and (2, light+1, 1) in obj.active
        assert scan.call_count == 1
        # In-place changes must invalidate the scan. The winner at an
        # already active light moved, so this site needs its own row.
        trial[[0, 2]] = trial[[2, 0]]
        assert obj.separate_lights(trial, Q) is not None
        assert (0, light, 1) in obj.active
        assert scan.call_count == 2
    assert not obj.accepts(trial)


def test_continuous_trim_guard_separates_a_shortened_step_between_lights():
    from unittest.mock import patch
    from loadpath import highlightfit as hf, zebradelta

    # Orthogonal rank-one tensors have a spacing switch midway through
    # the last third of a degree. A third site overtakes the two at
    # .502, above .5 at the crossing but below both adjacent grid peaks.
    angles = np.deg2rad(179 + 5/6 + np.array([-45., 45., 0.]))
    c, s = np.cos(angles), np.sin(angles)
    cubic = np.column_stack([c**3, c*c*s, c*s*s, s**3])
    base = np.zeros((3, 9))
    base[:, 2] = base[:, 4] = 1.
    base[:2, 5:] = cubic[:2]
    base[2, 5:] = [.4, 0, -.4, 0]
    args = base, np.linspace(.1, .9, 6).reshape(3, 2), (6, 6), np.array([.6, .8])
    trial = base.copy()
    trial[:, 5:] = .502*cubic
    grid = hf._ZebraObjective(*args, match_lights=True, sweep_lights="thirds")
    obj = hf._ZebraObjective(*args, match_lights=True, sweep_lights="continuous")
    np.testing.assert_array_equal(grid.angles, obj.angles)
    Q = np.eye(36, 37)
    assert grid.accepts(trial) and obj.separate_lights(trial, Q) is None
    assert not obj.accepts(trial)
    # At full length a much larger violation obscures the crossing.
    # The half step passes the grid and needs two new constraints.
    full = 2*trial - base
    assert not grid.accepts(full)
    expected = hf._light_maxima(full, obj.size, obj.angles)
    with patch.object(obj, "_scan_trial", wraps=obj._scan_trial) as scan, \
            patch.object(obj, "_changes", wraps=obj._changes) as search:
        extra = obj.separate_changes(full, Q)
        assert scan.call_count == 2 and search.call_count == 1
        # The grid cache belongs to the full step even after halving.
        # Repeating it can issue no further continuous contacts.
        assert obj.separate_changes(full.copy(), Q) is None
        for old, new in zip(expected, obj._trial_lights(full)):
            np.testing.assert_array_equal(old, new)
        assert scan.call_count == 2 and search.call_count == 1
    assert len(obj.crossings) == 2 and any(i == 2 for i, _, _ in obj.crossings)
    for _, angle, kind in obj.crossings:
        assert kind == 1
        np.testing.assert_allclose(angle, angles[2], atol=1e-7)
    np.testing.assert_allclose(extra["fun"](np.r_[np.zeros(36), 1.]), [0., .2], atol=1e-7)
    # An in-place update changes the grid and the continuous search.
    full[:] = trial
    with patch.object(obj, "_changes", wraps=obj._changes) as search:
        assert obj.separate_changes(full, Q) is None
        assert search.call_count == 1
        # Acceptance must evaluate the actual field independently.
        assert not obj.accepts(full)
        assert search.call_count == 2
    trial[:, 5:] = .49*cubic
    assert obj.accepts(trial)
    # A negative witness alone cannot rule out an increase.
    uncertain = obj._changes(trial)
    uncertain["logSpacing"].update(lower=-1e-12, upper=1e-12)
    with patch.object(obj, "_changes", return_value=uncertain):
        assert not obj.accepts(trial)
    with patch.object(zebradelta, "zebra_change", side_effect=ValueError("unresolved")):
        assert not obj.accepts(trial)
        assert obj.separate_changes(trial, Q) is None


def test_light_exchange_keeps_slack_rows_and_resolves_on_contact():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from loadpath import highlightfit as hf

    # A rising nonlinear peak can still have a strictly slack tangent.
    # The next exchange can discover a binding row at another light.
    fit = SimpleNamespace(x=np.array([0., 1.]), success=True)
    slack = hf._peak_inequalities(np.eye(2), np.array([1., 2.]))
    for margin in (0., -1., np.nan, np.inf):
        contact = hf._peak_inequalities(np.eye(2), np.array([1., 1.+margin]))
        guard = SimpleNamespace(_light_rows=Mock(side_effect=[[slack], [contact]]))
        bounds = []
        assert hf._Guard._exchange_lights(guard, None, None, None, fit, bounds, 2) == (0, True)
        assert bounds == [slack, contact]

    # Keep the same exchange budget even if all rows are inactive.
    for budget, left, calls in ((1, 0, 1), (3, 2, 2)):
        guard = SimpleNamespace(_light_rows=Mock(side_effect=[[slack], []]))
        bounds = []
        assert hf._Guard._exchange_lights(guard, None, None, None, fit, bounds, budget) == (left, False)
        assert bounds == [slack] and guard._light_rows.call_count == calls

    fit.success = False
    guard = SimpleNamespace(_light_rows=Mock(return_value=[slack]))
    assert hf._Guard._exchange_lights(guard, None, None, None, fit, [], 2) == (1, True)


def test_continuous_trim_guard_catches_direction_with_improving_spacing():
    from loadpath import highlightfit as hf

    base = np.zeros((3, 9))
    base[:, 2] = base[:, 4] = 1.
    base[:2, 5:] = [[1, 0, 1, 0], [np.sqrt(2), 0, 0, np.sqrt(2)]]
    base[2, 5:] = base[0, 5:]/10
    trial = base.copy()
    trial[:2, 5:] *= .5
    trial[2, 5:] = .71*np.array([1., 0, -1., 0])
    args = base, np.linspace(.1, .9, 6).reshape(3, 2), (6, 6), np.array([.6, .8])
    assert hf._ZebraObjective(*args, match_lights=True, sweep_lights="thirds").accepts(trial)
    obj = hf._ZebraObjective(*args, match_lights=True, sweep_lights="continuous")
    assert not obj.accepts(trial)
    extra = obj.separate_changes(trial, np.eye(36, 37))
    np.testing.assert_allclose(extra["fun"](np.r_[np.zeros(36), 1.]), [0., .9], atol=1e-7)
    assert all(kind == 0 for _, _, kind in obj.crossings)


def test_trim_sweep_keeps_first_maximum_across_site_blocks():
    from unittest.mock import patch
    from loadpath import highlightfit as hf, surfacing as S

    jets = np.random.default_rng(18).normal(size=(7, 9))*.01
    jets = np.vstack((jets, jets))
    field = hf.zebra_field(jets, 1., np.deg2rad(np.arange(180)))
    peaks = (field*field).sum(axis=-1)
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 3*180*4*jets.itemsize), \
            patch.object(hf.config, "DISABLE_JIT", True):
        values, sites = hf._light_maxima(jets, 1., hf._SWEEP)
    np.testing.assert_allclose(values, peaks.max(axis=0), rtol=1e-12)
    np.testing.assert_array_equal(sites, peaks.argmax(axis=0))


def test_light_scan_matches_full_fields_and_first_sites_exactly():
    from loadpath import highlightfit as hf

    rng = np.random.default_rng(82)
    jets = rng.normal(size=(41, 9))*.03
    jets[::3, :2] = 0.
    flat = jets.copy()
    flat[:, :2] = 0.
    for rows in (jets, flat, jets.astype(np.float32)):
        # Duplicate every winning site in a reversed, non-contiguous view.
        rows = np.tile(rows, (2, 1))[::-1]
        for angles in (hf._THIRDS, hf._SWEEP, hf._REFINED_ANGLES, np.array([.17, .93, .17])):
            field = hf.zebra_field(rows, 713., angles)
            squared = (field*field).sum(axis=-1)
            values, sites = hf._light_maxima(rows, 713., angles)
            np.testing.assert_array_equal(values, squared.max(axis=0))
            np.testing.assert_array_equal(sites, squared.argmax(axis=0))


def test_light_scan_checks_singularities_even_at_nonwinning_sites():
    from loadpath import highlightfit as hf

    jets = np.zeros((2, 9))
    jets[1, 1] = 1.
    eps = np.finfo(float).eps
    # L = 4 sin²(angle) at the second site. Equality at the singular
    # cutoff must fail, even though the first site already attains zero.
    with np.testing.assert_raises_regex(ValueError, "singular reflection"):
        hf._light_maxima(jets, 1., np.array([.3, eps]))
    values, sites = hf._light_maxima(jets, 1., np.array([.3, np.nextafter(eps, np.inf)]))
    assert not values.any() and not sites.any()
    # A nonzero b can still be inside the phase cutoff. Check both
    # sides of unit slope, with the critical light last in a long scan.
    for q in (np.nextafter(1., 0.), np.nextafter(1., 2.)):
        jets[1, 1] = q
        with np.testing.assert_raises_regex(ValueError, "singular reflection"):
            hf._light_maxima(jets, 1., hf._THIRDS[::-1])
        values, sites = hf._light_maxima(jets, 1., hf._THIRDS[1:])
        assert not values.any() and not sites.any()
    with np.testing.assert_raises_regex(ValueError, "height derivatives"):
        hf._light_maxima(jets[:, :-1], 1., hf._SWEEP)
    with np.testing.assert_raises_regex(ValueError, "strip orientations"):
        hf._light_maxima(jets, 1., np.array([0., np.nan]))


def test_light_scan_does_not_hide_overflow_behind_a_finite_maximum():
    from loadpath import highlightfit as hf

    jets = np.zeros((3, 9))
    jets[:, 2] = jets[:, 4] = 1.
    jets[1, 5] = np.finfo(float).max
    # A strict greater-than reduction alone would ignore the NaN.
    with np.errstate(over="ignore", invalid="ignore"):
        values, _ = hf._light_maxima(jets, 1., np.array([0.]))
    assert np.isnan(values[0, 0]) and np.isinf(values[0, 1])


def test_trim_sweep_rows_use_each_sites_own_angle_and_rate():
    from loadpath import highlightfit as hf

    uv = np.array([[0., .2], [.25, .5], [.6, .9], [1., .7]])
    poles, span = (8, 7), np.array([.6, .8])
    W = hf._jets(uv, poles, span)
    h, step = np.random.default_rng(15).normal(size=(2, 56))*.01
    angles = np.deg2rad([1, 89, 97, 179])
    kind = np.array([1, 0, 0, 1])

    def rates(t):
        field = hf.zebra_field(W @ (h + t*step), 1., angles)
        return field[np.arange(len(uv)), np.arange(len(uv)), kind]

    r = rates(0)
    weights = r/np.linalg.norm(r, axis=1, keepdims=True)
    rows = hf._light_slopes(W @ h, uv, poles, span, 1., angles, kind, weights)
    dt = 1e-6
    diff = (np.linalg.norm(rates(dt), axis=1) - np.linalg.norm(rates(-dt), axis=1))/(2*dt)
    np.testing.assert_allclose(rows @ step, diff, atol=1e-8, rtol=1e-8)


def _zebra_scores(points, faces, surface, rim=None, *, by_light=False, sweep=False, lights=None):
    """Independently differentiate the returned face in physical units."""
    from loadpath import classa, highlightfit as hf

    axes = np.linalg.svd(points - points.mean(0), full_matrices=False)[2][:2]
    sx, sy = np.ptp(points @ axes.T, axis=0)
    uv = surface.sample_uv[faces]
    a, b, c = uv.transpose(1, 0, 2)
    area = abs((b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) - (b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0]))

    D = classa._face_eval(surface.face()).derivs(uv.mean(1) if rim is None else rim)
    jets = np.column_stack([(D[i, j] @ np.cross(*axes))/(sx**i * sy**j) for i, j in ff._DERIVS])
    if by_light:
        angles = np.deg2rad(np.arange(180)) if sweep else hf._REFINED_ANGLES
        field = hf.zebra_field(jets, np.hypot(sx, sy), angles if lights is None else lights)
        return np.linalg.norm(field, axis=-1).max(axis=0)
    if rim is not None:
        return hf.zebra_peaks(jets, np.hypot(sx, sy), 1e-6)
    field = hf.zebra_field(jets, np.hypot(sx, sy), hf._REFINED_ANGLES)
    energy = [np.average((v*v).sum(axis=(1, 3)), axis=0, weights=area) for v in (field, field[:, ::3])]
    return np.array(energy), hf.zebra_peaks(jets, np.hypot(sx, sy), 1e-6)


def test_zebra_correction_preserves_refined_fit_limits():
    from unittest.mock import patch
    from loadpath import highlightfit as hf

    x, y = np.meshgrid(np.linspace(-30, 30, 19), np.linspace(-20, 20, 13))
    z = x*x/300 + y**3/40000 + .1*np.cos((x+y)/8)
    points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    j = i + x.shape[1]
    faces = np.vstack([np.column_stack([i, i+1, j]), np.column_stack([i+1, j+1, j])])
    args = points, faces, .08, (8, 7)
    options = dict(energy="guarded", triangle_precision=1e-5, light_rounds=1)
    base = hf.fit_panel(*args, **options)
    assert "zebraAccepted" not in base.fit
    edited = hf.fit_panel(*args, zebra_refine=True, **options)
    assert edited.fit["zebraAccepted"]
    assert edited.fit["trianglePeak"]["upper"] <= base.fit["trianglePeak"]["lower"]
    for key in ("rmsDeviation", "maxDeviation"):
        assert edited.fit[key] <= base.fit[key]
    for key in ("trail", "lightTrail"):
        assert edited.fit[key] == base.fit[key]
    np.testing.assert_array_equal(edited.sample_uv, base.sample_uv)

    original, before = _zebra_scores(points, faces, base)
    corrected, after = _zebra_scores(points, faces, edited)
    assert (corrected <= original).all()
    for key in before:
        assert after[key]["upper"] < before[key]["lower"]
    with patch.object(hf._ZebraObjective, "accepts", return_value=False) as check:
        rejected = hf.fit_panel(*args, zebra_refine=True, **options)
    assert check.called and not rejected.fit["zebraAccepted"]
    np.testing.assert_array_equal(rejected.poles, base.poles)


def test_span_refinement_keeps_the_incumbent_limits_and_falls_back():
    from unittest.mock import patch
    from loadpath import highlightfit as hf

    points, faces = _cosine_panel()
    args = points, faces, .08, (7, 7)
    options = dict(energy="guarded", triangle_precision=1e-5, light_rounds=1, zebra_refine=True)
    base = hf.fit_panel(*args, **options)
    fine = hf.fit_panel(*args, span_refine=True, **options)
    assert "spanAccepted" not in base.fit and fine.fit["spanAccepted"]
    assert fine.fit["poles"] == list(fine.poles.shape[:2]) == [9, 9]
    assert fine.fit["trianglePeak"]["upper"] < base.fit["trianglePeak"]["lower"]
    for key in ("maxDeviation", "rmsDeviation"):
        assert fine.fit[key] <= base.fit[key]
    np.testing.assert_array_equal(fine.sample_uv, base.sample_uv)

    original, before = _zebra_scores(points, faces, base)
    improved, after = _zebra_scores(points, faces, fine)
    assert (improved <= original).all()
    for key in before:
        assert after[key]["upper"] < before[key]["lower"]

    # The old and new knot cells use different trim quadrature stations.
    # Check the original stations as well as the new integral.
    edges = np.stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()), axis=1)
    pairs, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    i, j = pairs[counts == 1].T
    for shape in (base.poles.shape[:2], fine.poles.shape[:2]):
        edge, t, w = hf._edge_rule(base.sample_uv[i], base.sample_uv[j], shape)
        a, b = i[edge], j[edge]
        uv = (1-t[:, None])*base.sample_uv[a] + t[:, None]*base.sample_uv[b]
        xyz = (1-t[:, None])*points[a] + t[:, None]*points[b]
        old, new = [np.linalg.norm(s(*uv.T, grid=False) - xyz, axis=1) for s in (base, fine)]
        assert new.max() <= old.max()
        if shape == fine.poles.shape[:2]:
            length = w * np.linalg.norm(points[a] - points[b], axis=1)
            assert length @ (new**2) <= length @ (old**2)

    rim = np.vstack((fine.sample_uv[np.unique(pairs[counts == 1])], uv))
    before, after = [_zebra_scores(points, faces, s, rim) for s in (base, fine)]
    for key in before:
        assert after[key]["upper"] < before[key]["lower"]

    # Reject only the rim check. A good interior is insufficient, and
    # a failed fine solve must leave even the old control count intact.
    accepts = hf._ZebraObjective.accepts

    def reject_rim(objective, jets):
        if len(jets) == len(rim):
            return False
        return accepts(objective, jets)

    with patch.object(hf._ZebraObjective, "accepts", reject_rim):
        rejected = hf.fit_panel(*args, span_refine=True, **options)
    assert rejected.fit == dict(base.fit, spanAccepted=False)
    np.testing.assert_array_equal(rejected.poles, base.poles)


def test_trim_variants_restart_from_the_same_span_and_contacts():
    from loadpath import highlightfit as hf

    points, faces = _cosine_panel()
    faces = np.delete(faces, [54, 55], axis=0)
    args = points, faces, .08, (7, 7)
    opts = dict(energy="guarded", rounds=1, loss="quadratic", triangle_precision=1e-5, light_rounds=1,
                zebra_refine=True, span_refine=True, protect_trims=True)
    # Start with a correction so a leaked contact or tightened budget
    # can change the next solve. Request the unchanged span last.
    modes = [(1, False, False), (1, True, False), (0, False, False)]
    fits = hf._panel_fits(*args, **opts, trim_modes=iter(modes))
    assert fits[0].fit["trimPeakTrailMm"]
    assert "trimPeakTrailMm" not in fits[-1].fit
    for key in ("trail", "lightTrail", "trimLimitsMm", "poles", "trianglePeak"):
        assert len({id(f.fit[key]) for f in fits}) == len(modes)
    for fit, (rounds, match, sweep) in zip(fits, modes):
        single = hf.fit_panel(*args, **opts, trim_rounds=rounds, match_lights=match, sweep_lights=sweep)
        np.testing.assert_array_equal(fit.poles, single.poles)
        np.testing.assert_array_equal(fit.sample_uv, single.sample_uv)
        assert fit.fit == single.fit


def test_matching_trim_modes_share_solves_only_until_the_rim_sweep():
    from unittest.mock import patch
    from scipy import optimize
    from loadpath import highlightfit as hf

    points, faces = _cosine_panel()
    x, y = points[:, :2].T
    points[:, 2] = np.exp(-(x/4)**2 - (y/3)**2)
    faces = np.delete(faces, [54, 55], axis=0)
    args = points, faces, .08, (7, 7)
    opts = dict(energy="guarded", loss="quadratic", triangle_precision=1e-5, light_rounds=1,
                zebra_refine=True, span_refine=True, protect_trims=False)
    calls = []
    step = hf._Guard.step

    def count(guard, *args):
        if guard.rim_groups is None:
            return step(guard, *args)
        with patch.object(optimize, "minimize", wraps=optimize.minimize) as solve:
            result = step(guard, *args)
        calls.append(solve.call_count)
        return result

    # Both sweeps start at the twelve matched lights, then add different
    # rows. The unswept mode needs only their common initial solves.
    modes = [(1, True, sweep) for sweep in (True, False, "continuous")]
    with patch.object(hf._Guard, "step", count):
        singles = [hf.fit_panel(*args, **opts, trim_rounds=n, match_lights=match, sweep_lights=sweep)
                   for n, match, sweep in modes]
        whole, common, continuous = calls
        assert common > 0
        assert not np.array_equal(singles[0].poles, singles[-1].poles)
        for order in (1, -1):
            calls.clear()
            fits = hf._panel_fits(*args, **opts, trim_modes=modes[::order])
            for fit, single in zip(fits, singles[::order]):
                np.testing.assert_array_equal(fit.poles, single.poles)
                np.testing.assert_array_equal(fit.sample_uv, single.sample_uv)
                assert fit.fit == single.fit
            first, last = (whole, continuous)[::order]
            assert calls == [first, 0, last - common]


def test_export_fits_share_only_within_a_loss_and_keep_failed_span_metadata():
    from types import SimpleNamespace
    from unittest.mock import patch
    from loadpath import highlightfit as hf
    from loadpath.benchmarks.highlightfit import _export_fits

    points, faces = _cosine_panel()
    panel = SimpleNamespace(vertices=points, faces=faces)
    methods = ("span", "trim", "span-cubic", "matched-cubic", "interior", "continuous", "combined-cubic")
    # Reject the initial fine step for both losses. No trim correction
    # should run, and no reference should acquire a failed trim's trail.
    def unchanged(h, *args, **kwargs):
        return h, []

    with patch.object(hf, "_iterate", unchanged), patch.object(hf._Guard, "guard_rim", return_value=False) as check:
        fits = dict(_export_fits(panel, iter(methods), .08, 1e-5, 1, 2, protect_trims=False))
    assert check.call_count == 2
    assert tuple(fits) == methods
    for method, fit in fits.items():
        suffix = "-cubic" if method.endswith("-cubic") else ""
        base = fits["span" + suffix]
        assert fit.fit["loss"] == ("cubic" if suffix else "quadratic")
        assert not fit.fit["spanAccepted"]
        assert "trimPeakTrailMm" not in base.fit
        if not method.startswith("span"):
            np.testing.assert_array_equal(fit.poles, base.poles)
            assert fit.fit == dict(base.fit, trimPeakTrailMm=[])


def test_interior_guard_protects_both_triangle_groups_between_lights():
    from unittest.mock import patch
    from loadpath import highlightfit as hf
    from loadpath.benchmarks.highlightfit import benchmark

    for value in (1, "yes", True):
        with np.testing.assert_raises_regex(ValueError, "protect_interior"):
            benchmark(None, None, protect_interior=value)
        with np.testing.assert_raises_regex(ValueError, "protect_interior"):
            hf.fit_panel(None, None, protect_interior=value)

    points, faces = _cosine_panel()
    x, y = points[:, :2].T
    points[:, 2] = np.exp(-(x/4)**2 - (y/3)**2)
    faces = np.delete(faces, [52, 53], axis=0)
    args = points, faces, .08, (7, 7)
    options = dict(energy="guarded", rounds=1, triangle_precision=1e-5, light_rounds=1,
                   zebra_refine=True, span_refine=True)
    base = hf.fit_panel(*args, **options)
    options.update(trim_rounds=1, match_lights=True)
    matched = hf.fit_panel(*args, **options)
    guarded = hf.fit_panel(*args, **options, protect_interior=True)
    assert guarded.fit["trimPeakTrailMm"] == [guarded.fit["trianglePeak"]["upper"]]
    assert guarded.fit["trianglePeak"]["upper"] < base.fit["trianglePeak"]["lower"]

    # Half-degree offsets fall between the lights spaced a third of a degree apart.
    # A trim-only correction raises both rates on each group here.
    lights = np.deg2rad(np.arange(180)+.5)
    tri = base.sample_uv[faces]
    centres = tri.mean(1)
    other = .6*centres[:, None] + .4*tri
    for sites in (centres, other.reshape(-1, 2)):
        before, trim, after = [_zebra_scores(points, faces, s, sites, by_light=True, lights=lights)
                               for s in (base, matched, guarded)]
        assert (trim > before).any(axis=0).all()
        assert (after < before).all()

    # A failed recheck of the world-space poles must keep the span.
    with patch.object(hf._Guard, "preserves_interior", return_value=False) as check:
        kept = hf.fit_panel(*args, **options, protect_interior=True)
    check.assert_called_once()
    assert kept.fit == dict(base.fit, trimPeakTrailMm=[])
    np.testing.assert_array_equal(kept.poles, base.poles)


def test_interior_retry_protects_vertices_midpoints_and_the_middle_triplet():
    from unittest.mock import patch
    from loadpath import highlightfit as hf

    points, faces = _cosine_panel()
    x, y = points[:, :2].T
    points[:, 2] = np.exp(-(x/4)**2 - (y/3)**2)
    faces = np.delete(faces, [52, 53], axis=0)
    args = points, faces, .08, (7, 7)
    options = dict(energy="guarded", rounds=1, triangle_precision=1e-5, light_rounds=1,
                   zebra_refine=True, span_refine=True)
    span = hf.fit_panel(*args, **options)
    options.update(trim_rounds=1, match_lights=True, protect_interior=True)
    tri = span.sample_uv[faces]
    pairs = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.unique(np.sort(pairs, axis=1), axis=0)
    midpoint = span.sample_uv[edges].mean(1)
    opposite = (np.roll(tri, 1, axis=1) + np.roll(tri, -1, axis=1))/2
    middle = (.658861384496480*tri + .341138615503520*opposite).reshape(-1, 2)
    sites = (span.sample_uv[np.unique(faces)], midpoint, middle)

    # The first solve improves the centroid and degree-three groups but
    # raises a peak at mesh vertices. Only the retry may enter the trail.
    trials = []
    original = hf._preserves_sites

    def record(before, after, normal, span, groups):
        trials.append(after)
        return original(before, after, normal, span, groups)

    with patch.object(hf, "_preserves_sites", record):
        fit = hf.fit_panel(*args, **options)
    first, = trials
    assert fit.fit["trimPeakTrailMm"] == [fit.fit["trianglePeak"]["upper"]]
    assert fit.fit["trianglePeak"]["upper"] < span.fit["trianglePeak"]["lower"]
    lights = np.deg2rad(np.arange(180)+.5)
    for j, uv in enumerate(sites):
        before, trial, after = [_zebra_scores(points, faces, f, uv, by_light=True, lights=lights)
                                for f in (span, first, fit)]
        if j == 0:
            assert (trial[:, 0] > before[:, 0]).any()
        assert (after <= before).all()

    # Losing the final group's world-space certificate must reject the
    # retry as well as the original step, leaving the span untouched.
    checked = []
    changes = hf._ZebraObjective._changes

    def unresolved(obj, trial, *, reference=None):
        if reference is not None and obj.base[1].shape == middle.shape and np.allclose(obj.base[1], middle):
            checked.append(True)
            return None
        return changes(obj, trial, reference=reference)

    with patch.object(hf._ZebraObjective, "_changes", unresolved):
        kept = hf.fit_panel(*args, **options)
    assert checked == [True]
    assert kept.fit == dict(span.fit, trimPeakTrailMm=[])
    np.testing.assert_array_equal(kept.poles, span.poles)


def test_combined_guard_separates_trim_vertices_and_midpoints_on_each_loop():
    from unittest.mock import patch
    from loadpath import highlightfit as hf, surfacing as S

    points, faces = _cosine_panel()
    x, y = points[:, :2].T
    points[:, 2] = np.exp(-(x/4)**2 - (y/3)**2)
    faces = np.delete(faces, [52, 53], axis=0)
    options = dict(energy="guarded", rounds=1, loss="quadratic", triangle_precision=1e-5,
                   light_rounds=1, zebra_refine=True, span_refine=True, protect_trims=False)
    with patch.object(hf, "_preserves_sites", wraps=hf._preserves_sites) as check:
        span, fitted = hf._panel_fits(points, faces, .08, (7, 7), **options,
                                     trim_modes=[(0, False, False), (1, True, "continuous", True)])
    first = check.call_args_list[0].args[1]
    assert fitted.fit["trimPeakTrailMm"] == [fitted.fit["trianglePeak"]["upper"]]
    assert fitted.fit["trianglePeak"]["upper"] < span.fit["trianglePeak"]["lower"]

    # At these intermediate lights pooling sites hides a rise in
    # each subset, both on the outlines and at triangle centroids.
    lights = np.deg2rad(np.arange(180) + .5)
    loops, _ = S._panel_loops(span.sample_uv, faces)
    assert len(loops) == 2
    boundary = set(map(tuple, np.vstack(loops)))
    on_rim = np.array([tuple(q) in boundary for q in span.sample_uv])
    adjacent = on_rim[faces].any(axis=1)
    centres = span.sample_uv[faces].mean(axis=1)
    pairs = [(loop, (loop + np.roll(loop, -1, axis=0))/2) for loop in loops]
    pairs.append((centres[adjacent], centres[~adjacent]))
    for pair in pairs:
        scores = []
        for sites in pair:
            before, trial, after = [_zebra_scores(points, faces, fit, sites, by_light=True, lights=lights)
                                    for fit in (span, first, fitted)]
            assert (trial > before).any()
            assert (after < before).all()
            scores.append((before, trial))
        pooled_before, pooled_trial = np.maximum(*scores)
        assert (pooled_trial < pooled_before).all()

    # Leave the hole midpoints out of the first retry, then stall it.
    # Adding that last group must recover the fully checked correction.
    hole = loops[1]
    deferred = hole + .5*(np.roll(hole, -1, axis=0) - hole)
    preserves, step = hf._preserves_sites, hf._Guard.step
    attempts = []

    def defer(before, after, normal, span, groups):
        return np.array_equal(groups[0], deferred) or preserves(before, after, normal, span, groups)

    def stall_partial(guard, h, *args):
        if len(guard.interior) > 1:
            attempts.append(any(np.array_equal(q, deferred) for q, _ in guard.interior_bases))
            if not attempts[-1]:
                return np.zeros_like(h)
        return step(guard, h, *args)

    with patch.object(hf, "_preserves_sites", defer), patch.object(hf._Guard, "step", stall_partial):
        recovered = hf.fit_panel(points, faces, .08, (7, 7), **options, trim_rounds=1, match_lights=True,
                                 sweep_lights="continuous", protect_interior=True)
    assert attempts == [False, True]
    np.testing.assert_array_equal(recovered.poles, fitted.poles)
    assert recovered.fit["trimPeakTrailMm"] == fitted.fit["trimPeakTrailMm"]

    # Propose the checked correction directly. It passes every pending
    # group but still raises a peak off the trims and near interior corners.
    # A stalled corner retry must not discard this valid step.
    axes = np.linalg.svd(points - points.mean(0), full_matrices=False)[2][:2]
    move = ((fitted.poles - span.poles) @ np.cross(*axes)).ravel()
    vertices = span.sample_uv[~on_rim]
    tri = span.sample_uv[faces[~adjacent]]
    near = (.7*tri + .1*tri.sum(axis=1, keepdims=True)).reshape(-1, 2)
    retries = []

    def stall_corners(guard, h, *args):
        if not guard.interior:
            return step(guard, h, *args)
        if len(guard.interior) == 1:
            return move
        retries.append([q for q, _ in guard.interior_bases[1:]])
        return np.zeros_like(h)

    with patch.object(hf._Guard, "step", stall_corners), patch.object(hf, "_preserves_sites", wraps=preserves) as check:
        kept = hf.fit_panel(points, faces, .08, (7, 7), **options, trim_rounds=1, match_lights=True,
                            sweep_lights="continuous", protect_interior=True)
    (inside, nearby), = retries
    np.testing.assert_array_equal(inside, vertices)
    np.testing.assert_allclose(nearby, near, rtol=0, atol=1e-15)
    before, trial, normal, extent, _ = check.call_args.args
    for sites in (inside, nearby):
        assert not preserves(before, trial, normal, extent, [sites])
    np.testing.assert_array_equal(kept.poles, trial.poles)
    assert kept.fit["trimPeakTrailMm"] == [trial.fit["trianglePeak"]["upper"]]


def test_trim_sweep_reduces_the_peak_without_trading_an_edge_for_a_hole():
    from loadpath import highlightfit as hf, surfacing as S

    points, faces = _cosine_panel()
    x, y = points[:, :2].T
    points[:, 2] = np.exp(-(x/4)**2 - (y/3)**2)
    faces = np.delete(faces, [54, 55], axis=0)
    options = dict(energy="guarded", triangle_precision=1e-5, light_rounds=1,
                   zebra_refine=True, span_refine=True)
    base = hf.fit_panel(points, faces, .08, (7, 7), **options)
    swept = hf.fit_panel(points, faces, .08, (7, 7), **options,
                         trim_rounds=1, match_lights=True, sweep_lights=True)
    assert swept.fit["trimPeakTrailMm"] == [swept.fit["trianglePeak"]["upper"]]
    assert swept.fit["trianglePeak"]["upper"] < base.fit["trianglePeak"]["lower"]
    continuous = hf.fit_panel(points, faces, .08, (7, 7), **options,
                              trim_rounds=1, match_lights=True, sweep_lights="continuous")
    assert continuous.fit["trimPeakTrailMm"] == [continuous.fit["trianglePeak"]["upper"]]
    assert continuous.fit["trianglePeak"]["upper"] < base.fit["trianglePeak"]["lower"]
    np.testing.assert_array_equal(continuous.sample_uv, base.sample_uv)
    loops, _ = S._panel_loops(base.sample_uv, faces)
    assert len(loops) == 2
    for loop in loops:
        other = np.roll(loop, -1, axis=0)
        i, t, _ = hf._edge_rule(loop, other, base.poles.shape[:2])
        q = np.vstack((loop, loop[i] + t[:, None]*(other[i] - loop[i])))
        before, after = [_zebra_scores(points, faces, s, q, by_light=True, sweep=True) for s in (base, swept)]
        assert (after <= before).all()
        lights = np.deg2rad(np.arange(180)+.5)
        before, after = [_zebra_scores(points, faces, s, q, by_light=True, lights=lights)
                         for s in (base, continuous)]
        assert (after <= before).all()


def test_extra_trim_steps_protect_the_hole_and_keep_the_last_accepted_net():
    from unittest.mock import patch
    from loadpath import highlightfit as hf, panelerror, surfacing as S

    points, faces = _cosine_panel()
    faces = np.delete(faces, [54, 55], axis=0)
    args = points, faces, .08, (7, 7)
    options = dict(energy="guarded", triangle_precision=1e-5, light_rounds=1,
                   zebra_refine=True, span_refine=True)
    base = hf.fit_panel(*args, **options)
    assert base.fit["spanAccepted"] and "trimPeakTrailMm" not in base.fit
    one = hf.fit_panel(*args, **options, trim_rounds=1)
    assert one.fit["trimPeakTrailMm"] == [one.fit["trianglePeak"]["upper"]]
    assert one.fit["trianglePeak"]["upper"] < base.fit["trianglePeak"]["lower"]
    assert one.poles.shape == base.poles.shape
    np.testing.assert_array_equal(one.sample_uv, base.sample_uv)
    for key in ("maxDeviation", "rmsDeviation"):
        assert one.fit[key] <= base.fit[key]

    def check_peaks(before, after):
        for key in before:
            assert after[key]["upper"] < before[key]["lower"]

    (old, before), (new, after) = [_zebra_scores(points, faces, s) for s in (base, one)]
    assert (new <= old).all()
    check_peaks(before, after)
    loops, _ = S._panel_loops(base.sample_uv, faces)
    assert len(loops) == 2
    matched = hf.fit_panel(*args, **options, trim_rounds=1, match_lights=True)
    assert matched.fit["trimPeakTrailMm"] == [matched.fit["trianglePeak"]["upper"]]
    assert matched.fit["trianglePeak"]["upper"] < base.fit["trianglePeak"]["lower"]
    swept = hf.fit_panel(*args, **options, trim_rounds=1, match_lights=True, sweep_lights=True)
    if not swept.fit["trimPeakTrailMm"]:
        np.testing.assert_array_equal(swept.poles, base.poles)
    for loop in loops:
        other = np.roll(loop, -1, axis=0)
        i, t, _ = hf._edge_rule(loop, other, base.poles.shape[:2])
        q = np.vstack((loop, loop[i] + t[:, None]*(other[i] - loop[i])))
        check_peaks(*[_zebra_scores(points, faces, s, q) for s in (base, one)])
        before, after = [_zebra_scores(points, faces, s, q, by_light=True) for s in (base, matched)]
        assert (after <= before).all()
        before, after = [_zebra_scores(points, faces, s, q, by_light=True, sweep=True) for s in (base, swept)]
        assert (after <= before).all()

    # The next step still beats the initial span fit. Make its final 3D
    # interval touch the latest incumbent so it cannot replace that net.
    measure = panelerror.triangle_peak
    tied = []

    def touch(*args, **kwargs):
        peak = measure(*args, **kwargs)
        if peak["upper"] < one.fit["trianglePeak"]["lower"]:
            tied.append(peak)
            return dict(peak, upper=one.fit["trianglePeak"]["lower"])
        return peak

    with patch.object(panelerror, "triangle_peak", touch):
        stopped = hf.fit_panel(*args, **options, trim_rounds=3)
    assert len(tied) == 1 and stopped.fit == one.fit
    np.testing.assert_array_equal(stopped.poles, one.poles)


def test_light_refinement_still_checks_the_four_original_lights():
    from loadpath import highlightfit as hf, surfacing as S

    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    z = np.zeros(3)
    h = np.ones(36)
    R = S._rowbasis(6, 6, 5, *uv.T).toarray()
    guard = hf._Guard(h, R, z, np.column_stack((uv, z)), uv, np.array([[0, 1, 2]]), (6, 6), 1e-5)
    guard.tighten(h, np.array([2., 3.]))
    # Equal twelve-light costs can hide a violation concentrated at 45°.
    # Only the original directions get the extra component-wise check.
    for k, value in enumerate((.6, .4)):
        field = np.zeros((1, 12, 2, 2))
        field[0, 3, k, 0] = value
        assert not guard.accepts(h, field.reshape(1, -1))
        assert guard.accepts(h, np.roll(field, 1, axis=1).reshape(1, -1))


def test_peak_seeds_use_only_the_worst_mesh_vertex_per_knot_cell():
    from loadpath import highlightfit as hf, surfacing as S

    # Four occupied cells, one extra vertex near the origin and one
    # unreferenced outlier. The knot line belongs to the right span.
    uv = np.array([[0., 0.], [1., 0.], [.5, 1.], [0., 1.], [.1, .1], [.8, .8]])
    tri = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    z = np.array([1., 2., 3., 4., -5., 50.])
    h = np.zeros(49)
    peak = hf._PeakObjective(h, z, uv, tri, (7, 7), 1e-5)
    peak.seed_vertices(h, S._rowbasis(7, 7, 5, *uv.T).toarray())
    assert set(peak.contacts) == {(*uv[k], z[k]) for k in (1, 2, 3, 4)}


def test_peak_contacts_survive_knot_insertion_without_copying_rows_or_limits():
    from loadpath.highlightfit import _PeakObjective

    uv = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    tri = np.array([[0, 1, 2], [1, 3, 2]])
    z = np.full(4, 2.)
    parent = _PeakObjective(np.full(36, 3.), z, uv, tri, (6, 6), 1e-5)
    # The maximum of 16u(1-u)v(1-v) is interior to the shared edge.
    i = np.arange(6)
    b = i*(5-i)/20
    coarse = 2 + 16*np.outer(b, b).ravel()
    assert parent.separate(coarse, .75)
    point = (.5, .5, 2.)
    assert point in parent.contacts

    initial = np.full(49, 2.5)
    child = _PeakObjective(initial, z, uv, tri, (7, 7), 1e-5)
    limits = child.limit, child.upper
    child.seed_contacts(tuple(parent.contacts))
    assert (child.limit, child.upper) == limits and child.limit < parent.limit
    # Inserting 1/2 in a single Bezier span averages adjacent controls.
    fine = np.r_[b[0], (b[1:]+b[:-1])/2, b[-1]]
    crown = 16*np.outer(fine, fine).ravel()
    for pt, row in parent.contacts.items():
        np.testing.assert_allclose(child.contacts[pt] @ (2+crown), row @ coarse)
    margins = child.constraints(initial, np.eye(49, 50))["fun"]
    for sign in (-1, 1):
        move = 2 + sign*crown - initial
        np.testing.assert_allclose(-margins(np.r_[move, 1.]).min(), 1., atol=1e-12)

    # The inherited set is only a starting point. Find a new maximum.
    trial = np.full(49, 2.)
    trial[-1] += 1.
    assert child.separate(trial, 1.)
    assert (1., 1., 2.) in child.contacts and (1., 1., 2.) not in parent.contacts


def test_peak_constraints_find_both_signs_of_an_unsampled_crown():
    from unittest.mock import patch
    from loadpath.highlightfit import _PeakObjective

    # In degree five, i(5-i)/20 are the Bernstein coefficients of u(1-u).
    # The crest at (.5, .5) is on the shared diagonal, zero at all vertices.
    uv = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    tri = np.array([[0, 1, 2], [1, 3, 2]])
    reference = np.ones(36)
    peak = _PeakObjective(reference, np.zeros(4), uv, tri, (6, 6), 1e-5)
    i = np.arange(6)
    b = i*(5-i)/20
    crown = 16*np.outer(b, b).ravel()
    assert peak.separate(crown, .75)
    assert not peak.separate(crown, 1.)
    # The full step has just been bounded. Backtracking must check the
    # shortened net even when the original trial is modified in place.
    with patch.object(peak.mesh, "bound", wraps=peak.mesh.bound) as bound:
        np.testing.assert_allclose(peak.upper_bound(crown.copy()), 1., atol=1e-5)
        bound.assert_not_called()
        crown *= .5
        np.testing.assert_allclose(peak.upper_bound(crown), .5, atol=1e-5)
        bound.assert_called_once()
        crown *= 2
    margins = peak.constraints(reference, np.eye(36, 37))["fun"]
    for sign in (-1, 1):
        step = sign*crown - reference
        np.testing.assert_allclose(-margins(np.r_[step, .75]).min(), .25, atol=1e-12)
        np.testing.assert_allclose(-margins(np.r_[step, 1.]).min(), 0., atol=1e-12)


def test_trim_limit_separates_both_signs_between_edge_samples():
    from loadpath import highlightfit as hf

    # 1 - (u-.37)^2 - v². Every corner and midpoint is below .99 in
    # magnitude. The closing segment v=0 has a unit peak at u=.37.
    loop = np.array([[1., 0.], [1., 1.], [0., 1.], [0., 0.]])
    i = np.arange(6)
    square = i*(i-1)/20
    crown = (1-.37**2 + (.74*i/5-square)[:, None] - square).ravel()
    h, Q = np.zeros(36), np.eye(36, 37)
    limit = hf._TrimLimit(loop, np.zeros(4), (6, 6), 1e-6, .99)
    active = set()
    row = limit.separate(crown, h, Q, active)
    assert row is not None and len(active) == 1
    u, v, _ = next(iter(active))
    assert abs(u-.37) < .001 and v == 0
    assert limit.separate(crown, h, Q, active) is None
    for sign in (-1, 1):
        assert not limit.accepts(sign*crown, 1.)
        assert limit.accepts(sign*crown/2, 1.)
        # Changing the whole-triangle epigraph cannot pay for a loop rise.
        for t in (.5, 2.):
            assert row["fun"](np.r_[sign*crown, t]).min() < 0
            assert row["fun"](np.r_[sign*crown/2, t]).min() > 0


def test_trim_limit_rechecks_shortened_steps_before_reflections():
    from unittest.mock import patch
    from loadpath import highlightfit as hf, surfacing as S

    # The centre is below the rim. The full step lowers the global
    # error from 2 to 1.25 but exceeds the rim's own starting peak of 1.
    uv = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.], [.5, .5]])
    tri = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    z = np.array([0., 0., 0., 0., -1.])
    h = np.ones(36)
    R = S._rowbasis(6, 6, 5, *uv.T).toarray()
    guard = hf._Guard(h, R, z, np.column_stack((uv, z)), uv, tri, (6, 6), 1e-5)
    guard.trims = [hf._TrimLimit(uv[:4], z[:4], (6, 6), 1e-5, 1.)]
    seen = []

    def residual(net):
        seen.append(net)
        return np.array([[(net[0]+1)/2, 0., 0., 0.]])

    with patch.object(guard, "step", return_value=-2.25*h):
        result, _ = hf._iterate(h, np.eye(len(h)), R, z, 2., residual, 1, peak=2.,
                                 jacobian=lambda net: None, guard=guard)
    np.testing.assert_array_equal(result, -.125*h)
    np.testing.assert_array_equal(seen, [h, result])


def test_protect_trims_keeps_separate_variation_limits_after_knot_insertion():
    from loadpath import classa, highlightfit as hf, panelerror, surfacing as S
    from loadpath.benchmarks.highlightfit import benchmark

    points, faces = _cosine_panel()
    faces = np.delete(faces, [52, 53], axis=0)
    args = points, faces, .08, (8, 8)
    opts = dict(energy="guarded", triangle_precision=1e-5)
    for invalid in (dict(protect_trims=True), dict(protect_trims=1, **opts)):
        with np.testing.assert_raises_regex(ValueError, "protect_trims"):
            hf.fit_panel(*args, **invalid)
    with np.testing.assert_raises_regex(ValueError, "protect_trims"):
        benchmark(None, None, protect_trims=True)

    ref = hf.fit_panel(*args, energy="variation")
    uv = ref.sample_uv
    loops, _ = S._panel_loops(uv, faces)
    ids = {tuple(q): i for i, q in enumerate(uv)}

    def peaks(fit, key):
        ev = classa._face_eval(fit.face())
        return [panelerror._loop_peak(ev, points[[ids[tuple(q)] for q in loop]], loop, 1e-5)[key]
                for loop in loops]

    limits = peaks(ref, "lower")
    original = hf.fit_panel(*args, **opts)
    assert "trimLimitsMm" not in original.fit
    assert peaks(original, "lower")[1] > peaks(ref, "upper")[1]
    bounded = hf.fit_panel(*args, **opts, protect_trims=True)
    refined = hf.fit_panel(*args, **opts, protect_trims=True, light_rounds=1, zebra_refine=True,
                           span_refine=True, trim_rounds=1)
    assert refined.fit["spanAccepted"]
    ceiling = panelerror.triangle_peak(ref.face(), points, faces, uv, 1e-5)["lower"]
    for fit in (bounded, refined):
        np.testing.assert_array_equal(fit.sample_uv, uv)
        assert not fit.fit["trimReferenceKept"]
        np.testing.assert_allclose(fit.fit["trimLimitsMm"], limits, atol=1e-12, rtol=0)
        assert np.all(np.array(peaks(fit, "upper")) <= limits)
        assert np.all(np.array(fit.fit["trimUpperMm"]) <= limits)
        assert fit.fit["trianglePeak"]["upper"] <= ceiling

    # If the precision consumes a loop's budget, keep the reference.
    kept = hf.fit_panel(*args, energy="guarded", triangle_precision=limits[1], protect_trims=True)
    assert kept.fit["trimReferenceKept"]
    np.testing.assert_array_equal(kept.poles, ref.poles)


def test_protect_stripes_keeps_variation_peaks_per_loop_through_refinement():
    from loadpath import highlightfit as hf, surfacing as S
    from loadpath.benchmarks.highlightfit import benchmark

    points, faces = _cosine_panel()
    faces = np.delete(faces, [52, 53], axis=0)
    args = points, faces, .08, (7, 7)
    opts = dict(energy="guarded", triangle_precision=1e-5, protect_trims=True)
    for invalid in (dict(protect_stripes=True), dict(protect_stripes=1, **opts)):
        with np.testing.assert_raises_regex(ValueError, "protect_stripes"):
            hf.fit_panel(*args, **invalid)
    with np.testing.assert_raises_regex(ValueError, "protect_stripes"):
        benchmark(None, None, protect_stripes=True)

    ref = hf.fit_panel(*args, energy="variation")
    probes = []
    for loop in S._panel_loops(ref.sample_uv, faces)[0]:
        end = np.roll(loop, -1, axis=0)
        edge, t, _ = hf._edge_rule(loop, end, (7, 7))
        probes.append(np.vstack((loop, loop[edge] + t[:, None]*(end[edge] - loop[edge]))))
    assert len(probes) == 2

    def peaks(surface, side):
        # Read the returned face on the original sites even after insertion.
        result = []
        for uv in probes:
            rates = _zebra_scores(points, faces, surface, uv)
            result.append([rates[key][side] for key in ("direction", "logSpacing")])
        return np.array(result)

    # The ordinary peak solve improves position but hurts the outer reflection.
    ordinary = hf.fit_panel(*args, **opts)
    assert peaks(ordinary, "lower")[0, 0] > peaks(ref, "upper")[0, 0]
    bounded = hf.fit_panel(*args, **opts, protect_stripes=True)
    refined = hf.fit_panel(*args, **opts, protect_stripes=True, light_rounds=1,
                           zebra_refine=True, span_refine=True, trim_rounds=1)
    assert refined.fit["spanAccepted"]
    for surface in (bounded, refined):
        assert (peaks(surface, "upper") < peaks(ref, "lower")).all()
        assert np.all(np.array(surface.fit["trimUpperMm"]) <= surface.fit["trimLimitsMm"])
        assert surface.fit["rmsDeviation"] <= ref.fit["rmsDeviation"]


def test_protect_stripes_rechecks_shorter_steps_and_rejects_a_worsening_hole():
    from unittest.mock import patch
    from loadpath import highlightfit as hf

    points, faces = _cosine_panel()
    args = points, np.delete(faces, [52, 53], axis=0), .08, (7, 7)
    ref = hf.fit_panel(*args, energy="variation", rounds=1)
    attempts = []

    def allow_only_outer(loop, h):
        attempts.append((loop, h))
        return loop is attempts[0][0]

    with patch.object(hf._TrimStripes, "accepts", allow_only_outer):
        fit = hf.fit_panel(*args, energy="guarded", triangle_precision=1e-5, rounds=1, protect_stripes=True)
    assert len(attempts) >= 4
    assert attempts[0][0] is not attempts[1][0]
    assert not np.array_equal(attempts[0][1], attempts[2][1])
    np.testing.assert_array_equal(fit.poles, ref.poles)


def test_protect_stripes_verifies_world_space_poles_after_solving():
    from unittest.mock import patch
    from loadpath import highlightfit as hf

    points, faces = _cosine_panel()
    original = hf._TrimStripes.measure

    def rounded(loop, face, normal):
        # Simulate a change small enough to round back to the original
        # rates on the assembled surface. Strict improvement is unproven.
        if hasattr(loop, "limits"):
            return loop.limits
        return original(loop, face, normal)

    with patch.object(hf._TrimStripes, "measure", rounded):
        with np.testing.assert_raises_regex(ValueError, "verify trim stripe limits"):
            hf.fit_panel(points, np.delete(faces, [52, 53], axis=0), .08, (7, 7), rounds=1,
                         energy="guarded", triangle_precision=1e-5, protect_stripes=True)


def test_backtracking_checks_the_triangle_peak_before_the_stripes():
    from unittest.mock import patch
    from loadpath import highlightfit as hf, surfacing as S

    uv = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    tri = np.array([[0, 1, 2], [1, 3, 2]])
    R = S._rowbasis(6, 6, 5, *uv.T).toarray()
    z, h = np.zeros(4), np.ones(36)
    guard = hf._Guard(h, R, z, np.column_stack((uv, z)), uv, tri, (6, 6), 1e-5)
    # The full trial -32u(1-u)v(1-v) misses by two at the centre
    # despite matching every vertex. Half the move lies inside the limit.
    i = np.arange(6)
    b = i*(5-i)/20
    full = -32*np.outer(b, b).ravel()
    np.testing.assert_array_equal(R @ full, z)
    for target, expected in ((full, (h + full)/2), (-h, -h)):
        seen = []

        def residual(net):
            seen.append(net)
            return np.array([[(net[0] + 1)/2, 0., 0., 0.]])

        # Prescribe the model step and exercise the actual distance
        # guards. The second move lands exactly on the original bound.
        guard.peak.reset(h)
        with patch.object(guard, "step", return_value=target-h):
            result, trail = hf._iterate(h, np.eye(len(h)), R, z, 1., residual, 1, peak=1.,
                                        jacobian=lambda net: None, guard=guard)
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(seen, [h, expected])
        upper = guard.peak.mesh.bound(expected)[1]
        assert guard.peak.upper == upper
        assert trail == [((expected[0] + 1)/2)**2 + upper**2]


def test_backtracking_retries_the_blocking_reflection_check_first():
    from types import SimpleNamespace
    from loadpath import highlightfit as hf

    # The second interior group blocks the full and half steps. The first
    # group then blocks the quarter step despite passing on the full one.
    seen = {}

    def probe(name, scale=1, rejects=()):
        def accepts(values):
            height = values[0] / scale
            seen.setdefault(height, []).append(name)
            return height not in rejects
        return SimpleNamespace(accepts=accepts)

    h, R = np.ones(1), np.eye(1)
    interior = [(probe("a", 3, (.75,)), 3*R), (probe("b", 4, (0., .5)), 4*R)]
    peak = SimpleNamespace(upper=1., limit=1., upper_bound=lambda t: t[0])
    guard = SimpleNamespace(step=lambda *_: -h, peak=peak, trims=(), accepts=lambda *_: True,
                            zebra=probe("centre", 2), refining=True, accepts_rim=probe("rim").accepts,
                            interior=interior, stripes=[probe("outer"), probe("hole")])

    def residual(jets):
        return np.array([[jets[0]/2, 0., 0., 0.]])

    result, trail = hf._iterate(h, 2*R, R, np.zeros(1), 1., residual, 1, peak=1.,
                                jacobian=lambda jets: None, guard=guard)
    assert seen[0.] == ["centre", "rim", "a", "b"]
    assert seen[.5] == ["b"]
    assert seen[.75][0] == "b" and seen[.75][-1] == "a"
    assert seen[.875][0] == "a"
    assert sorted(seen[.875]) == ["a", "b", "centre", "hole", "outer", "rim"]
    np.testing.assert_array_equal(result, [.875])
    assert peak.upper == .875 and trail == [2*.875**2]


def test_quadratic_callbacks_share_only_the_current_solver_product():
    from loadpath.highlightfit import _quadratic_callbacks

    H = np.array([[[3., -1.], [-1., 2.]], [[1., 2.], [2., 5.]]])
    g = np.array([[1., -2.], [-3., 1.]])
    slack = np.array([.4, .1])

    class Products:
        calls = 0

        def __matmul__(self, x):
            self.calls += 1
            return H @ x

    matrices = Products()
    value, gradient = _quadratic_callbacks(matrices, g, slack)
    objective, slope = _quadratic_callbacks(H[0], g[0])
    x = np.array([1., 2.])
    np.testing.assert_array_equal(gradient(x), -2*(H @ x + g))
    np.testing.assert_array_equal(value(x.copy()), slack - (H @ x + 2*g) @ x)
    assert matrices.calls == 1
    # A rejected line-search trial needs only its value. SLSQP can
    # mutate the same vector again before requesting the gradient.
    x[0] = -1.
    np.testing.assert_array_equal(value(x), slack - (H @ x + 2*g) @ x)
    x[1] = .5
    np.testing.assert_array_equal(gradient(x), -2*(H @ x + g))
    assert matrices.calls == 3
    assert objective(x) == (H[0] @ x + 2*g[0]) @ x
    np.testing.assert_array_equal(slope(x), 2*(H[0] @ x + g[0]))
    np.testing.assert_array_equal(value(x), slack - (H @ x + 2*g) @ x)
    assert matrices.calls == 3


def test_peak_inequalities_preserve_row_order_and_signs():
    from loadpath.highlightfit import _peak_inequalities

    A = np.array([[1., -2.], [-3., 1.]])
    lo, hi = np.array([-2., -1.]), np.array([4., 3.])
    x = np.array([1., 2.])
    for lower in (None, lo):
        rows = _peak_inequalities(A, hi, lower)
        np.testing.assert_array_equal(rows["fun"](x), [7., 4.] if lower is None else [-1., 0., 7., 4.])
        np.testing.assert_array_equal(rows["jac"](x), -A if lower is None else np.vstack((A, -A)))
        np.testing.assert_array_equal(rows["fun"](-x) - rows["fun"](x), rows["jac"](x) @ (-2*x))


def test_packed_peak_constraints_keep_dynamic_rows_and_refresh_exchanged_contacts():
    from loadpath.highlightfit import _peak_inequalities, _quadratic_callbacks, _solver_constraints

    rng = np.random.default_rng(911)
    x = rng.normal(size=23)
    H = np.eye(len(x))[None]
    value, gradient = _quadratic_callbacks(H, np.ones((1, len(x))), np.ones(1))
    bounds = [dict(type="ineq", fun=value, jac=gradient)]
    assert _solver_constraints(bounds, x) is bounds
    bounds.append(_peak_inequalities(rng.normal(size=(5, len(x))), np.arange(5.)))
    assert _solver_constraints(bounds, x) is bounds
    bounds.append(_peak_inequalities(x[None], 1.))
    bounds.append(_peak_inequalities(rng.normal(size=(3, len(x))), np.ones(3), -np.ones(3)))

    def check():
        quadratic, packed = _solver_constraints(bounds, x)
        assert quadratic is bounds[0]
        J = packed["jac"](x)
        assert J.flags.f_contiguous
        for _ in range(2):
            x[:] = rng.normal(size=len(x))
            assert packed["jac"](x) is J
            np.testing.assert_array_equal(packed["fun"](x), np.concatenate([b["fun"](x) for b in bounds[1:]]))
            np.testing.assert_array_equal(J, np.vstack([b["jac"](x) for b in bounds[1:]]))

    check()
    # Triangle separation replaces the first linear block. New trim
    # contacts follow the existing blocks in the next solver call.
    bounds[1] = _peak_inequalities(rng.normal(size=(7, len(x))), np.arange(7.))
    bounds.append(_peak_inequalities(rng.normal(size=(2, len(x))), -1.))
    check()


def test_guarded_peak_fit_reduces_whole_triangle_error():
    from loadpath import highlightfit, panelerror

    points, faces = _cosine_panel()
    args = points, faces, .08, (7, 7)
    for bad in (0, -1., np.inf, np.nan, True):
        with np.testing.assert_raises_regex(ValueError, "triangle_precision"):
            highlightfit.fit_panel(*args, energy="guarded", triangle_precision=bad)
    with np.testing.assert_raises_regex(ValueError, "guarded"):
        highlightfit.fit_panel(*args, energy="balanced", triangle_precision=1e-5)
    for bad in (-1, .5, True):
        with np.testing.assert_raises_regex(ValueError, "light_rounds"):
            highlightfit.fit_panel(*args, energy="guarded", triangle_precision=1e-5, light_rounds=bad)
    with np.testing.assert_raises_regex(ValueError, "triangle_precision"):
        highlightfit.fit_panel(*args, energy="guarded", light_rounds=1)
    with np.testing.assert_raises_regex(ValueError, "zebra_refine"):
        highlightfit.fit_panel(*args, energy="guarded", triangle_precision=1e-5, zebra_refine=True)
    with np.testing.assert_raises_regex(ValueError, "zebra_refine"):
        highlightfit.fit_panel(*args, energy="guarded", triangle_precision=1e-5, light_rounds=1, zebra_refine=1)
    for bad, zebra in ((True, False), (1, True), ("yes", True)):
        with np.testing.assert_raises_regex(ValueError, "span_refine"):
            highlightfit.fit_panel(*args, energy="guarded", triangle_precision=1e-5,
                                   light_rounds=1, span_refine=bad, zebra_refine=zebra)
    for bad, span in ((1, False), (-1, True), (True, True), (.5, True)):
        with np.testing.assert_raises_regex(ValueError, "trim_rounds"):
            highlightfit.fit_panel(*args, energy="guarded", triangle_precision=1e-5,
                                   light_rounds=1, zebra_refine=True, span_refine=span, trim_rounds=bad)
    for trim, match in ((0, True), (1, 1)):
        with np.testing.assert_raises_regex(ValueError, "match_lights"):
            highlightfit.fit_panel(*args, energy="guarded", triangle_precision=1e-5, light_rounds=1,
                                   zebra_refine=True, span_refine=True, trim_rounds=trim, match_lights=match)
    for match, sweep in ((False, True), (True, 1), (False, "thirds"), (False, "continuous"), (True, "unknown")):
        with np.testing.assert_raises_regex(ValueError, "sweep_lights"):
            highlightfit.fit_panel(*args, energy="guarded", triangle_precision=1e-5, light_rounds=1,
                                   zebra_refine=True, span_refine=True, trim_rounds=1,
                                   match_lights=match, sweep_lights=sweep)
    sampled = highlightfit.fit_panel(*args, energy="guarded")
    bounded = highlightfit.fit_panel(*args, energy="guarded", triangle_precision=1e-5)
    np.testing.assert_array_equal(sampled.sample_uv, bounded.sample_uv)
    before = panelerror.triangle_peak(sampled.face(), points, faces, sampled.sample_uv, 1e-6)
    assert before["lower"] > sampled.fit["maxDeviation"]
    after = bounded.fit["trianglePeak"]
    assert after["upper"] < before["lower"]
    assert after["upper"] - after["lower"] <= 1e-5
    witness = bounded(*after["uv"], grid=False)
    np.testing.assert_allclose(np.linalg.norm(witness - after["point"]), after["lower"])


def test_energy_points_cover_the_surface_but_a_crease_takes_a_band_of_it():
    """Where the exact curvature-variation energy has Gauss points, measured (2026-12-13, mouse / bottle /
    remote cages from resurface: 97.6 / 99.9 / 99.5 % of the limit surface's area, no crease): the faces
    at a star point are the only ones missing, and the energy density there is 1.2 x the rest's
    (mouse, after fairing), so the minimiser is not hiding variation in the gap. A crease takes the
    faces touching it (here the top rim of a remote's box cage)."""
    mesh, _ = g.generate("remote", "typical", 0, pitch=1.0)
    k = (14, 5, 2)
    cage, G = box_cage(mesh, k)

    def share(c, level):
        H = subd.Hierarchy(c, level)
        X = ff._Exact(H)
        F, P = H.fine, H.limit(c.V)
        A = np.linalg.norm(np.cross(P[F.Q[:, 1]] - P[F.Q[:, 0]], P[F.Q[:, 3]] - P[F.Q[:, 0]]), axis=1) + \
            np.linalg.norm(np.cross(P[F.Q[:, 2]] - P[F.Q[:, 1]], P[F.Q[:, 2]] - P[F.Q[:, 3]]), axis=1)
        cov = np.zeros(len(F.Q), bool)
        cov[X.faces] = True
        return float(A[cov].sum() / A.sum())
    assert share(cage, 2) > 0.99
    E = cage.E
    rim = (G[:, 2] == k[2])
    top = E[rim[E].all(1) & ((G[E[:, 0], 0] == G[E[:, 1], 0]) & (G[E[:, 0], 0] % k[0] == 0)
                             | (G[E[:, 0], 1] == G[E[:, 1], 1]) & (G[E[:, 0], 1] % k[1] == 0))]
    creased = share(subd.Cage(cage.V, cage.Q, sharp=top), 2)
    assert 0.5 < creased < 0.99


def test_height_graph_variation_and_jacobian_match_fairfit():
    from loadpath import highlight

    rng = np.random.default_rng(7613)
    jet = rng.normal(size=(32, 9))
    jet[0, :2] = 0.  # stationary point
    jet[1, :2] = [8., -5.]
    basis = rng.normal(size=(32, 9, 11))

    def full(z):
        D = np.zeros((*z.shape, 3), dtype=z.dtype)
        D[:, 0, 0] = D[:, 1, 1] = 1.
        D[:, :, 2] = z
        return ff.variation_residual(D)

    weights = rng.uniform(size=len(jet))
    np.testing.assert_allclose(ff.graph_variation(jet, weights), full(jet)*np.sqrt(weights[:, None]),
                               rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(highlight._linearise(ff.graph_variation, jet, basis),
                               highlight._linearise(full, jet, basis), rtol=1e-11, atol=1e-12)


def test_highlight_rectangular_basis_and_quartic_derivatives():
    from loadpath import highlight, stripefield, surfacing

    # Use different sample and pole counts in each direction. The solver
    # works in transformed coordinates, with the v index changing fastest.
    rng = np.random.default_rng(362)
    poles, lengths = (7, 9), (70., 110.)
    axes = [np.linspace(0., 1., n) for n in (8, 13)]
    transforms = [np.linalg.qr(rng.normal(size=(n, n)))[0] for n in poles]
    basis = highlight._matrix(poles, lengths, axes, transforms)
    for k, (i, j) in enumerate(ff._DERIVS):
        u, v = [(surfacing.basis(n, 5, False, t, d) / length**d) @ transform
                for n, length, t, d, transform in zip(poles, lengths, axes, (i, j), transforms)]
        np.testing.assert_array_equal(basis[:, k], np.kron(u, v))

    field = stripefield.Field(angles=[11., 52., 121.])
    def residual(jet):
        return highlight._quartic(jet, field)

    jet = basis @ rng.normal(size=basis.shape[-1])
    direction = rng.normal(size=basis.shape[-1])
    expected = residual(jet + 1e-30j * (basis @ direction)).imag.ravel() * 1e30
    J = highlight._linearise(residual, jet, basis)
    np.testing.assert_allclose(J @ direction, expected, rtol=1e-11, atol=1e-12)


def test_balanced_rim_matches_dense_sixth_power_model():
    from loadpath import highlight as h, stripefield

    poles, lengths = (6, 7), (9., 15.)
    nodes, weights = h._quadrature(poles, 3, boundary=True)
    rim = h._rim_rule(poles, 3)
    basis = h._TensorBasis(poles, lengths, nodes, None)
    dense = h._matrix(poles, lengths, nodes)
    c, delta = np.random.default_rng(903).normal(size=(2, np.prod(poles)))
    jet = basis @ c
    light = stripefield.Field(angles=[18., 61., 119.], view=[1., -2., 3.])
    loss = h._GraphLoss(light, weights, 6, rim)

    def terms(z):
        area = np.sqrt(1 + np.sum(z[:, :2]**2, axis=1, keepdims=True))
        raw = ff.graph_variation(z, highlights=light)
        # Differentiate the underlying vector x whose sixth power
        # includes the quadrature and line or surface measure.
        w = h._rim_weights(z, weights, rim)
        return raw * (w / area)**(1./3), raw * weights

    x, y = terms(jet)
    dx, dy = [np.stack(cols, axis=-1).imag / 1e-30 for cols in zip(*(
        terms(jet + 1e-30j*d) for d in dense.transpose(2, 0, 1)))]
    size = np.sum(x*x, axis=1)
    along = np.einsum('ij,ijk->ik', x, dx)
    area = np.sum(weights.ravel()**2 * np.sqrt(1 + np.sum(jet[:, :2]**2, axis=1)))
    scale = (np.sum(y*y) / area)**2
    expected = (3*np.einsum('i,ijk,ijl->kl', size**2, dx, dx)
                + 12*along.T @ (size[:, None]*along)
                + scale*np.einsum('ijk,ijl->kl', dy, dy))
    gradient = 3*along.T @ (size**2) + scale*np.einsum('ij,ijk->k', y, dy)
    H, g = h._balanced_rim_equations(basis, loss, jet, delta, loss(jet).ravel())
    for value, target in [(H, expected), (g, expected @ delta - gradient)]:
        np.testing.assert_allclose(value, target, rtol=0, atol=1e-13*np.max(abs(target)))
    flat = jet*0
    for value in h._balanced_rim_equations(basis, loss, flat, delta, loss(flat).ravel()):
        np.testing.assert_array_equal(value, 0.)


def test_balanced_rim_shares_only_builtin_slope_steps():
    from unittest.mock import patch
    from loadpath import highlight as h, stripefield

    class CustomField(stripefield.Field):
        def residual(self, t, frame):
            return t[:, :2]**2

    poles = (7, 6)
    nodes, weights = h._quadrature(poles, 3, boundary=True)
    rows, tangent, w = h._rim_rule(poles, 3)
    rim = rows, tangent, w * np.linspace(0., 1., len(w))**3
    basis = h._TensorBasis(poles, (9., 15.), nodes, None)
    rng = np.random.default_rng(5873)
    jet = rng.normal(size=(len(weights), 9))
    flat, tilted, steep = np.flatnonzero(weights[:, 0])[:3]
    jet[flat] = 0.
    jet[tilted, 2:] = 0.
    jet[steep, :2] = [-12., 8.]
    jet.flags.writeable = False
    delta = rng.normal(size=np.prod(poles))
    for field in (None, stripefield.Field(angles=[0., 90.]), CustomField()):
        face = h._GraphLoss(field, weights)
        loss = h._GraphLoss(field, weights, 6, rim)
        r = loss(jet).ravel()
        r.flags.writeable = False
        with patch.object(ff, "graph_variation", wraps=ff.graph_variation) as graph, \
                patch.object(basis, "normal_equations", wraps=basis.normal_equations) as solve:
            h._balanced_rim_equations(basis, loss, jet, delta, r)
        steps = sum(np.iscomplexobj(call.args[0]) for call in graph.call_args_list)
        assert steps == (18 if isinstance(field, CustomField) else 2)
        # Even where the sixth power has zero derivative, the area
        # loss retains its own fixed-slope columns and face weights.
        actual, _, value = solve.call_args.args
        np.testing.assert_array_equal(actual, h._partials(face, jet))
        np.testing.assert_array_equal(value, face(jet).ravel())


def test_highlight_tensor_refinement_matches_dense_normal_equations():
    from loadpath import highlight, stripefield

    # Different counts on each axis catch swapped pole or sample indices.
    rng = np.random.default_rng(451)
    poles, lengths = (7, 9), (60., 140.)
    transforms = [np.linalg.qr(rng.normal(size=(n, n)))[0] for n in poles]
    c, delta = rng.normal(size=(2, np.prod(poles)))
    lights = stripefield.Field(angles=[18., 58., 129.], view=[1., -2., 3.])
    for order, loss, field in [(6, highlight._quartic, None), (9, highlight._sextic, lights)]:
        nodes, weights = highlight._quadrature(poles, order, boundary=order == 9)
        tensor = highlight._TensorBasis(poles, lengths, nodes, transforms)
        dense = highlight._matrix(poles, lengths, nodes, transforms)
        jet = dense @ c
        columns = tensor @ c
        assert columns.flags.f_contiguous
        np.testing.assert_allclose(columns, jet, rtol=1e-12, atol=1e-15)
        # Stacking whole derivative grids must preserve the sample order
        # and all nine loss derivatives, including the two slope steps.
        graph = highlight._GraphLoss(field, weights, 4 if order == 6 else 6)
        rows = highlight._TensorBasis(poles, lengths, nodes, transforms, columns=False) @ c
        assert rows.flags.c_contiguous
        np.testing.assert_array_equal(columns, rows)
        np.testing.assert_array_equal(graph(columns), graph(rows))
        np.testing.assert_array_equal(highlight._partials(graph, columns), highlight._partials(graph, rows))
        np.testing.assert_allclose(tensor @ delta, dense @ delta, rtol=1e-12, atol=1e-15)

        def residual(values):
            return loss(values, field) * weights

        r = residual(jet).ravel()
        J = highlight._linearise(residual, jet, dense)
        partials = highlight._partials(residual, jet)
        r.flags.writeable = partials.flags.writeable = False
        for step in (delta, np.zeros_like(delta)):
            H, g = tensor.normal_equations(partials, step, r)
            np.testing.assert_array_equal(H, H.T)
            # Compare at the scale of each system. The new reductions
            # sum the sample and derivative axes in a different order.
            for result, reference in [(H, J.T @ J), (g, J.T @ (J @ step - r))]:
                np.testing.assert_allclose(result, reference, rtol=0, atol=1e-13*np.max(abs(reference)))

    # The size guard must run before building a grid even when the
    # supplied pole counts would overflow in an 8-bit product.
    with np.testing.assert_raises_regex(ValueError, "modest dense net"):
        highlight.fit(np.zeros((24, 24, 3)), 2, poles=np.array([24, 24], np.int8))


def test_highlight_packs_wide_graph_derivatives_without_splitting_light_sums():
    from unittest.mock import patch
    from loadpath import highlight as h, stripefield, surfacing as S

    rng = np.random.default_rng(183)
    poles = (8, 7)
    nodes, weights = h._quadrature(poles, 3, boundary=True)
    tensor = h._TensorBasis(poles, (51., 83.), nodes, None)
    jet = tensor @ rng.normal(size=np.prod(poles))
    delta = rng.normal(size=np.prod(poles))
    rim = h._rim_rule(poles, 3)
    # 88 sites leave a single sample at the end of three-site blocks.
    # The two-light case would cost more to block than to pack in one go.
    for lights in (2, 17):
        field = stripefield.Field(angles=np.linspace(9., 171., lights), view=[1., -2., 3.])
        loss = h._GraphLoss(field, weights, 6, rim, quadratic_weight=.1)
        r = loss(jet).ravel()
        columns = h._partials(loss, jet)
        columns.flags.writeable = r.flags.writeable = False
        whole = np.ascontiguousarray(columns)
        expected = tensor.normal_equations(whole, delta, r)

        packed = []
        contiguous = np.ascontiguousarray

        def record(a, *args, **kwargs):
            if a.ndim == 3 and a.shape[1:] == columns.shape[1:]:
                packed.append(len(a))
            return contiguous(a, *args, **kwargs)

        budget = 3 * (columns.shape[2] + 2) * columns.shape[1] * columns.itemsize
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", budget), patch.object(np, "ascontiguousarray", record):
            actual = tensor.normal_equations(columns, delta, r)
        assert packed == ([len(jet)] if lights == 2 else [3] * 29 + [1])
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)


def test_highlight_local_gram_keeps_cross_terms_between_derivative_orders():
    from unittest.mock import patch
    from loadpath import highlight

    rng = np.random.default_rng(401)
    poles = (7, 8)
    nodes, _ = highlight._quadrature(poles, 3)
    tensor = highlight._TensorBasis(poles, (85., 50.), nodes, None)
    count = np.prod(tensor.grid)
    delta = rng.normal(size=np.prod(poles))
    for components in (1, 4, 10, 16):
        # Check all local entries before the symmetric sum and spline
        # contractions can hide an error in one of the off-diagonal blocks.
        partials = rng.normal(size=(count, components, 9))
        partials.flags.writeable = False
        with patch.object(tensor, "_gram", wraps=tensor._gram) as gram:
            tensor.normal_equations(partials, delta, np.zeros(count*components))
        local = gram.call_args.args[-1].reshape(count, 9, 9)
        expected = np.einsum("nri,nrj->nij", partials, partials)
        np.testing.assert_allclose(local, expected, rtol=1e-13, atol=1e-14)


def test_highlight_accumulates_gram_in_two_contiguous_buffers():
    from unittest.mock import patch
    from scipy.linalg import blas
    from loadpath import fairfit, highlight

    poles = (7, 9)
    nodes, _ = highlight._quadrature(poles, 3, boundary=True)
    basis = highlight._TensorBasis(poles, (34., 89.), nodes, None)
    # Compare before the symmetric sum, using distinct cross terms.
    local = np.random.default_rng(302).normal(size=(*basis.grid, 9, 9))
    local.flags.writeable = False
    args = basis.u, basis.v, fairfit._DERIVS, local
    with np.errstate(under="raise"), patch.object(blas, "dgemm", side_effect=AssertionError):
        expected = basis._gram(*args)

    multiply = blas.dgemm
    buffers = {}

    def record(*args, **kw):
        out = kw["c"]
        assert out.flags.f_contiguous and kw["overwrite_c"] and kw["beta"] == 1.
        assert np.shares_memory(buffers.setdefault(out.shape, out), out)
        return multiply(*args, **kw)

    with np.errstate(all="ignore"), patch.object(blas, "dgemm", record):
        actual = basis._gram(*args)
    assert set(buffers) == {(basis.grid[1], 7**2), (9**2, 7**2)}
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13*np.max(abs(expected)))


def test_highlight_blocked_products_match_both_rectangular_orientations():
    from unittest.mock import patch
    from loadpath import highlight, surfacing as S

    rng = np.random.default_rng(705)
    for poles in [(7, 11), (11, 7)]:
        nodes, _ = highlight._quadrature(poles, 6)
        tensor = highlight._TensorBasis(poles, (50., 90.), nodes, None)
        basis = highlight._matrix(poles, (50., 90.), nodes)
        partials = rng.normal(size=(len(basis), 4, 9))
        J = (partials @ basis).reshape(-1, np.prod(poles))
        delta = rng.normal(size=J.shape[1])
        r = rng.normal(size=J.shape[0])
        # Block the longer axis in pairs, leaving a one-pole tail.
        budget = 2 * max(tensor.u[0].nbytes, tensor.v[0].nbytes)
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", budget):
            H, g = tensor.normal_equations(partials, delta, r)
        assert sum(p.nbytes for p in tensor._products.values()) <= budget
        np.testing.assert_array_equal(H, H.T)
        for result, reference in [(H, J.T @ J), (g, J.T @ (J @ delta - r))]:
            np.testing.assert_allclose(result, reference, rtol=0, atol=1e-13*np.max(abs(reference)))


def test_highlight_reuses_only_fixed_basis_products():
    from loadpath import fairfit, highlight

    rng = np.random.default_rng(752)
    for poles in [(7, 9), (9, 7)]:
        nodes, _ = highlight._quadrature(poles, 6)
        args = poles, (50., 90.), nodes, None
        tensor = highlight._TensorBasis(*args)
        samples = np.prod(tensor.grid)
        for iteration in range(2):
            delta = rng.normal(size=np.prod(poles))
            partials = rng.normal(size=(samples, 4, 9))
            r = rng.normal(size=4*samples)
            jets = [tensor.u[i] @ delta.reshape(poles) @ tensor.v[j].T for i, j in fairfit._DERIVS]
            np.testing.assert_array_equal(tensor @ delta, np.stack(jets, axis=-1).reshape(-1, 9))
            H, g = tensor.normal_equations(partials, delta, r)
            if iteration == 0:
                saved = tensor._products.copy()
                assert saved
            else:
                assert all(tensor._products[key] is p for key, p in saved.items())
                fresh = highlight._TensorBasis(*args)
                expected = fresh.normal_equations(partials, delta, r)
                np.testing.assert_array_equal(H, expected[0])
                np.testing.assert_array_equal(g, expected[1])


def test_highlight_soft_and_refined_tensor_solves_match_dense_scan():
    from unittest.mock import patch
    from loadpath import highlight, surfacing as S

    u, v = np.mgrid[0.:1.:19j, 0.:1.:21j]
    points = np.stack((60*u, np.sin(6*u)*np.cos(4*v), 80*v), axis=-1)
    probes = np.dstack((u, v, points)).reshape(-1, 5)
    poles = (8, 9)
    options = dict(axis=1, poles=poles, peak_samples=probes, refine=2)
    for energy in ("angular", "isotropic"):
        reference = highlight.fit(points, energy=energy, **options)
        # Allow the normal matrix but no full sample-by-jet basis. This
        # exercises both the soft rounds and the quadratic refinement.
        budget = np.prod(poles)**2 * points.itemsize
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", budget), \
                patch.object(highlight, "_matrix", side_effect=AssertionError):
            result = highlight.fit(points, energy=energy, **options)
        np.testing.assert_allclose(result.poles, reference.poles, rtol=0, atol=1e-9)
        assert result.fit["maxProbeDeviation"] <= .5


def test_height_graph_lighting_matches_full_surface_and_control_derivatives():
    from loadpath import highlight, stripefield

    rng = np.random.default_rng(873)
    jet = rng.normal(size=(17, 9))
    jet[0] = 0.
    jet[1, :2] = [0., 0.]
    jet[2, :2] = [-12., 8.]
    basis = rng.normal(size=(len(jet), 9, 5))
    weights = rng.random(len(jet))
    field = stripefield.Field(.7, angles=[13., 49., 155.], view=[1., -2., 3.], right=[2., 1., 1.])

    def graph(z):
        return ff.graph_variation(z, weights, highlights=field)

    # Perturb each control in all nine derivatives at once, independently
    # of the solver's chain rule through the local graph.
    def reference(z):
        D = np.zeros((*z.shape, 3), dtype=z.dtype)
        D[:, 0, 0] = D[:, 1, 1] = 1.
        D[:, :, 2] = z
        return ff.variation_residual(D, weights=weights, highlights=field)

    np.testing.assert_allclose(graph(jet), reference(jet), rtol=1e-12, atol=1e-13)
    columns = [reference(jet + 1e-30j * v).imag.ravel() * 1e30 for v in basis.transpose(2, 0, 1)]
    np.testing.assert_allclose(highlight._linearise(graph, jet, basis), np.column_stack(columns),
                               rtol=1e-11, atol=1e-12)

    # The quartic integrand gets one factor of area even on the steep
    # third jet. The zero jet must have a well-defined zero Jacobian.
    area = np.sqrt(1 + np.sum(jet[:, :2]**2, axis=1))
    expected = np.sum(reference(jet)**2, axis=1)**2 / (weights**2 * area)
    np.testing.assert_allclose(np.sum(highlight._quartic(jet, field)**2, axis=1), expected, rtol=1e-12)
    jac = highlight._linearise(lambda z: highlight._quartic(z, field), jet[:1], basis[:1])
    assert np.all(jac == 0.)

    # Sixth powers still integrate with a single factor of area. Check
    # the Jacobian independently via the full third-order surface jets.
    def sixth(z):
        r = reference(z) / np.sqrt(weights[:, None])
        da = np.sqrt(1 + np.sum(z[:, :2]**2, axis=1, keepdims=True))
        return r * (np.sum(r*r, axis=1, keepdims=True) / da)

    expected = np.sum(reference(jet)**2, axis=1)**3 / (weights**3 * area**2)
    np.testing.assert_allclose(np.sum(highlight._sextic(jet, field)**2, axis=1), expected, rtol=1e-12)
    jac = highlight._linearise(lambda z: highlight._sextic(z, field), jet, basis)
    columns = [sixth(jet + 1e-30j * v).imag.ravel() * 1e30 for v in basis.transpose(2, 0, 1)]
    np.testing.assert_allclose(jac, np.column_stack(columns), rtol=1e-11, atol=1e-12)


def test_graph_lighting_supplies_contiguous_components_to_builtin_fields():
    from unittest.mock import patch
    from loadpath.stripefield import Field

    class CustomField(Field):
        def residual(self, t, frame):
            assert t.flags.c_contiguous and frame[3].flags.c_contiguous
            return super().residual(t, frame)

    jet = np.random.default_rng(225).normal(size=(41, 9))
    field = Field(view=[1., 0., 2.])
    custom = CustomField(view=[1., 0., 2.])
    for z in (jet, jet + 1e-30j*np.eye(9)[0]):
        with patch.object(field, "residual", wraps=field.residual) as evaluate:
            result = ff.graph_variation(z, highlights=field)
        t, frame = evaluate.call_args.args
        assert t.flags.f_contiguous and frame[3].flags.f_contiguous
        np.testing.assert_array_equal(result, ff.graph_variation(z, highlights=custom))


def test_packed_stripe_residual_matches_numpy_at_singular_and_oblique_lights():
    from unittest.mock import patch
    from loadpath import stripefield

    jet = np.random.default_rng(483).normal(size=(37, 9))
    jet[0] = 0.
    jet[1, :2] = [1., 0.]  # Parallel to the first strip in the top view.
    jet[2, :2] = [-12., 8.]
    for field in (stripefield.Field(.7, [0., 117., 41.]),
                  stripefield.Field(1.2, [97.], [1., -2., 3.], [2., 1., 1.])):
        with np.errstate(all="ignore"), patch.object(stripefield, "_residual_kernel", return_value=None) as kernel:
            expected = ff.graph_variation(jet, highlights=field)
            kernel.assert_called_once()
        actual = ff.graph_variation(jet, highlights=field)
        np.testing.assert_array_equal(actual, expected)
        assert np.isfinite(actual).all()

        # Complex-step differentiation and strict diagnostics stay in NumPy.
        with patch.object(stripefield, "_residual_kernel", side_effect=AssertionError):
            step = ff.graph_variation(jet + 1e-30j*np.eye(9)[0], highlights=field)
            assert np.any(step[:, 4:].imag)
            with np.errstate(under="raise"):
                np.testing.assert_array_equal(ff.graph_variation(jet, highlights=field), expected)

            frame = (np.zeros((len(jet), 3), order="F"),)*4
            with np.testing.assert_raises(ValueError):
                field.residual(np.zeros((len(jet), 5), order="F"), frame)


def test_compressed_lights_preserve_local_normal_equations():
    from loadpath import highlight as h
    from loadpath.stripefield import Field

    jet = np.random.default_rng(612).normal(scale=.3, size=(31, 9))
    jet[0] = 0.
    jet[1] = [1., 0., 0., 0., 0., 4., 0., 0., 0.]  # Singular at zero degrees.
    jet[2, :2] = [-12., 8.]
    weights = np.linspace(.5, 1.5, len(jet))[:, None]
    for field in (Field(angles=np.arange(16)*180/16),
                  Field(angles=[0., 0., 180., 360., 0.]),
                  Field(.75, [-41., 0., 0., 11., 35., 211., 303.], [1., -2., 3.], [2., 1., 0.])):
        basis = field._compressed()
        assert len(basis.across) == 4 < len(field.across)
        for power in (2, 4, 6):
            def products(lights):
                loss = h._GraphLoss(lights, weights, power, quadratic_weight=.75)
                # Joint norm, gradient and Gram matrix for all nine jet
                # entries. Include complex slope and analytic columns.
                columns = np.concatenate((loss(jet)[:, :, None], h._partials(loss, jet)), axis=2)
                return columns.transpose(0, 2, 1) @ columns

            np.testing.assert_allclose(products(basis), products(field), rtol=2e-12, atol=2e-12)
    # z = x + 2x³/3 at x=0. The only nonzero light entry before
    # weighting is 2 sin³(theta), so the mean energy is 2 * 5/16.
    uniform = Field(angles=17. + np.arange(9)*180/9)._compressed()
    r = ff.graph_variation(jet[1:2], highlights=uniform)
    np.testing.assert_allclose(np.sum(r[:, 4:]**2)/np.sqrt(2), 5/8, rtol=1e-13)


def test_compressed_light_fit_uses_four_directions_through_refinement():
    from unittest.mock import patch
    from loadpath.highlight import fit
    from loadpath.stripefield import Field

    u, v = np.mgrid[0.:1.:19j, 0.:1.:21j]
    points = np.stack((60*u, np.sin(6*u)*np.cos(4*v), 80*v), axis=-1)
    probes = np.dstack((u, v, points)).reshape(-1, 5)
    field = Field(angles=[13., 30., 30., 77., 91., 125.])
    options = dict(axis=1, poles=(8, 9), energy="angular", highlights=field, peak_samples=probes, refine=2)
    full = fit(points, **options)
    with patch.object(field, "residual", side_effect=AssertionError):
        compact = fit(points, **options, compress_lights=True)
    np.testing.assert_allclose(compact.poles, full.poles, rtol=0., atol=1e-9)
    assert compact.fit["maxProbeDeviation"] <= .5
    assert compact.fit["lightsCompressed"] and "lightsCompressed" not in full.fit


def test_compressed_light_fit_preserves_user_lights_and_custom_fields():
    from unittest.mock import patch
    from loadpath.highlight import fit
    from loadpath.stripefield import Field

    u, v = np.mgrid[-1.:1.:13j, -1.:1.:13j]
    points = np.stack([80*u, 50*v, 2*u**2 - v**2 + .12*np.sin(6*u)*np.cos(4*v)], axis=-1)
    options = dict(axis=2, poles=(7, 7), energy="angular")
    field = Field(angles=[13., 30., 30., 77., 91., 125.])
    axes = field.across.copy()
    full = fit(points, **options, highlights=field)
    compact = fit(points, **options, highlights=field, compress_lights=True)
    # The weakly constrained quadratic modes require a full replay.
    assert not compact.fit["lightsCompressed"]
    np.testing.assert_array_equal(compact.poles, full.poles)
    np.testing.assert_array_equal(field.across, axes)
    assert field._mix is None

    class Custom(Field):
        def residual(self, t, frame):
            return 2 * super().residual(t, frame)

    custom = Custom(angles=range(6))
    with patch.object(custom, "_compressed", side_effect=AssertionError):
        fit(points, **options, highlights=custom, compress_lights=True)
    short = Field()
    assert short._compressed() is short
    skew = Field(angles=range(6), view=[1., 2., 3.], right=[1. + 1e-14, 2., 3.])
    assert skew._compressed() is skew
    with np.testing.assert_raises_regex(ValueError, "compress_lights"):
        fit(points, axis=2, compress_lights=True)
    with np.testing.assert_raises_regex(ValueError, "compress_lights"):
        fit(points, **options, compress_lights=1)


def test_complex_stripe_residual_matches_stacked_phase_columns_across_slope_steps():
    from unittest.mock import patch
    from loadpath import stripefield as sf

    jet = np.random.default_rng(617).normal(size=(89, 9))
    jet[0] = 0.
    jet[1, :2] = [1., 0.]  # Singular at the first light in the top view.
    jet[2, :2] = [-12., 8.]
    for field in (sf.Field(.7, [0., 117., 0.]), sf.Field(1.2, [73.], [1., -2., 3.])):
        for direction in np.eye(9)[:2]:
            z = jet + 1e-30j * direction
            _, (t, n, e, f, b, _) = ff._graph_terms(z, 1., frame=True)
            frame = n, e, f, b
            # Reference each phase separately, including the off-diagonal weight.
            view = sf._normal_projection(t, frame, field.view)
            expected = np.hstack([sf._phase(view, sf._normal_projection(t, frame, axis))[1]
                                  * field._weights() for axis in field.across])
            with np.errstate(all="ignore"), patch.object(sf, "_phase", side_effect=AssertionError):
                actual = field.residual(t, frame)
            assert actual.flags.f_contiguous
            assert actual.tobytes() == expected.tobytes()
            # Strict diagnostics and changed light precision use the ordinary path.
            with patch.object(field, "_complex_residual", side_effect=AssertionError):
                with np.errstate(under="raise"):
                    np.testing.assert_array_equal(field.residual(t, frame), expected)
                with patch.object(field, "across", field.across.astype(np.complex128)):
                    np.testing.assert_array_equal(field.residual(t, frame), expected)
                if np.dtype(np.longdouble) != np.float64:
                    with patch.object(field, "strength", np.longdouble(".718281828459045235")):
                        extended = field.residual(t, frame)
                        assert extended.dtype == np.clongdouble


def test_stripe_partial_kernel_matches_numpy_and_replays_incomplete_rows():
    from unittest.mock import patch
    from loadpath import stripefield

    jet = np.random.default_rng(187).normal(size=(53, 9))
    jet[0] = 0.
    jet[1, :2] = [1., 0.]  # First strip parallel to the reflection.
    jet[2, :2] = [-12., 8.]
    for field in (stripefield.Field(angles=[0., 117., 0.]),
                  stripefield.Field(.7, angles=[37.], view=[1., -2., 3.])):
        def derivatives():
            # The seven columns share storage with the two slope steps.
            rows = np.full((4 + 3*len(field.across), 9, len(jet)), np.nan)
            ff._graph_partials(jet, field, rows[:, 2:].transpose(2, 0, 1))
            assert np.isnan(rows[:, :2]).all() and np.isfinite(rows[:, 2:]).all()
            return rows[:, 2:]

        with np.errstate(under="raise"), patch.object(stripefield, "_partial_kernel", side_effect=AssertionError):
            expected = derivatives()
        with np.errstate(all="ignore"), patch.object(stripefield, "_partial_kernel",
                                                    wraps=stripefield._partial_kernel) as kernel:
            np.testing.assert_array_equal(derivatives(), expected)
            kernel.assert_called_once()

        def incomplete(*args):
            args[-1][0] = np.inf
            return False

        with np.errstate(all="ignore"), patch.object(stripefield, "_partial_kernel", return_value=incomplete):
            np.testing.assert_array_equal(derivatives(), expected)


def test_stripe_partial_kernel_rejects_one_nonfinite_derivative():
    from loadpath import stripefield

    evaluate = stripefield._partial_kernel()
    if evaluate is None:
        return
    n = 35
    eye = np.ones(n), np.zeros(n), np.zeros(n)
    strip = eye[1], eye[0], eye[2]
    dt = np.zeros((4, 7, n))
    rows = np.empty((3, 7, n))
    args = eye, strip, np.zeros((3, n)), np.zeros((3, 3, n)), dt, np.ones(3), rows
    assert evaluate(*args)
    # A bad lane in an earlier column must survive later finite blocks.
    dt[0, 2, 5] = np.inf
    assert not evaluate(*args)


def test_graph_loss_partials_match_nine_independent_complex_steps():
    from loadpath import highlight, stripefield

    poles, order = (6, 7), 3
    _, weights = highlight._quadrature(poles, order, boundary=True)
    rim = highlight._rim_rule(poles, order)
    jet = np.random.default_rng(723).normal(size=(len(weights), 9))
    # Keep these special cases off the zero-weight boundary.
    flat, tilted, stationary, steep, singular = np.flatnonzero(weights[:, 0])[:5]
    jet[flat] = 0.
    jet[tilted, 2:] = 0.
    jet[stationary, :2] = 0.
    jet[steep, :2] = [-12., 8.]
    jet[singular, :2] = [1., 0.]  # A 0° strip parallel to the reflection.

    class CustomField(stripefield.Field):
        def residual(self, t, frame):
            return t[:, :2]**2  # Different formula and number of components.

    fields = [None, stripefield.Field(angles=[0., 90.]), stripefield.Field(0.),
              stripefield.Field(.7, [13., 49., 155.], [1., -2., 3.], [2., 1., 1.]), CustomField()]
    for field in fields:
        for power, edges in [(2, None), (4, None), (6, None), (6, rim)]:
            loss = highlight._GraphLoss(field, weights, power, edges)
            expected = np.stack([loss(jet + 1e-30j*d).imag * 1e30 for d in np.eye(9)], axis=2)
            actual = highlight._partials(loss, jet)
            np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
            if power > 2 and not isinstance(field, CustomField):
                np.testing.assert_array_equal(actual[[flat, tilted]], 0.)


def test_mixed_graph_loss_matches_both_moments_and_complex_steps():
    from loadpath import highlight, stripefield

    _, weights = highlight._quadrature((6, 7), 3)
    field = stripefield.Field(angles=[17., 92.])
    jet = np.random.default_rng(723).normal(size=(len(weights), 9))
    jet[0] = 0.
    jet[1, 2:] = 0.
    quadratic = highlight._GraphLoss(field, weights)
    quartic = highlight._GraphLoss(field, weights, 4)
    # Freeze the scale from a different iterate, including at flat sites.
    k = highlight._variation(jet[2:3], field)[1].item()
    loss = highlight._GraphLoss(field, weights, 4, quadratic_weight=k)
    np.testing.assert_allclose(loss(jet)**2, quartic(jet)**2 + k*quadratic(jet)**2)
    expected = np.stack([loss(jet + 1e-30j*d).imag * 1e30 for d in np.eye(9)], axis=2)
    assert np.all(np.any(expected[:2] != 0, axis=(1, 2)))
    np.testing.assert_allclose(highlight._partials(loss, jet), expected, rtol=1e-11, atol=1e-12)


def test_fixed_slope_partials_overwrite_reused_rows_without_touching_slopes():
    from loadpath import highlight, stripefield

    poles, order = (7, 8), 9
    _, weights = highlight._quadrature(poles, order, boundary=True)
    lights = stripefield.Field(angles=[0., 35., 122.], view=[1., -2., 3.])
    loss = highlight._GraphLoss(lights, weights, 6, highlight._rim_rule(poles, order))
    jet = np.random.default_rng(471).normal(size=(len(weights), 9))
    jet.flags.writeable = False
    # The solver supplies a strided slice between populated slope columns.
    # Start with poisoned rows and reuse the same storage for a flat graph.
    storage = np.full((loss(jet).shape[1], 9, len(jet)), np.nan)
    storage[:, :2] = -1.
    out = storage.transpose(2, 0, 1)[:, :, 2:]
    loss.fixed_slope_partials(jet, out)
    expected = np.stack([loss(jet + 1e-30j*d).imag * 1e30 for d in np.eye(9)[2:]], axis=2)
    np.testing.assert_allclose(out, expected, rtol=1e-11, atol=1e-12)
    loss.fixed_slope_partials(np.zeros_like(jet), out)
    np.testing.assert_array_equal(out, 0.)
    np.testing.assert_array_equal(storage[:, :2], -1.)


def test_higher_graph_powers_recover_residual_without_revisiting_lights():
    from unittest.mock import patch
    from loadpath import highlight, stripefield

    jet = np.random.default_rng(901).normal(size=(29, 9))
    jet[0] = 0.
    jet[1, 2:5] = 0.    # Purely linear third derivative contribution.
    jet[2, 5:] = 0.     # Purely quadratic second derivative contribution.
    jet.flags.writeable = False
    field = stripefield.Field(angles=[12., 81., 132.], view=[1., 0., 2.])
    for power in (4, 6):
        loss = highlight._GraphLoss(field, np.ones((len(jet), 1)), power)
        direction = np.random.default_rng(84).normal(size=jet.shape)
        expected = loss(jet + 1.e-30j*direction).imag * 1.e30
        with patch.object(field, "residual", wraps=field.residual) as evaluate:
            partials = highlight._partials(loss, jet)
        assert evaluate.call_count == 2  # Only the two complex slope steps.
        actual = np.einsum("ijk,ik->ij", partials, direction)
        np.testing.assert_allclose(actual, expected, rtol=1.e-11, atol=1.e-12)


def test_reflection_phase_derivatives_match_the_mirror_law():
    from loadpath.highlight import field
    # z=x^3/6+x*y^2/2+y^2/2. Independent ray reflection on z's unit normals.
    def ray(x, y):
        n = np.array([-(x*x + y*y)/2, -x*y-y, 1.])
        n /= np.linalg.norm(n)
        return (2 * n[2] * n - [0, 0, 1])[:2]

    x, y, h = .23, -.31, 1e-4
    phase, grad, hess = field(np.array([[(x*x+y*y)/2, x*y+y, x, y, x+1, 1, 0, 1, 0]]), pitch=1.)
    np.testing.assert_allclose(phase[0], ray(x, y))
    for i, (dx, dy) in enumerate(np.eye(2)*h):
        a, b = ray(x+dx, y+dy), ray(x-dx, y-dy)
        np.testing.assert_allclose(grad[0, :, i], (a-b)/(2*h), atol=1e-7)
        np.testing.assert_allclose(hess[0, :, i, i], (a+b-2*ray(x, y))/h**2, atol=1e-7)
    mixed = (ray(x+h, y+h) + ray(x-h, y-h) - ray(x+h, y-h) - ray(x-h, y+h))/(4*h*h)
    np.testing.assert_allclose(hess[0, :, 0, 1], mixed, atol=1e-7)
    np.testing.assert_allclose(hess[0, :, 1, 0], mixed, atol=1e-7)


def test_isotropic_light_integral_and_derivative():
    from loadpath import highlight as H

    # Include a stationary point, a cylinder and a tilted cubic graph.
    d = np.array([[0., 0., 0., 0., 0., .2, .1, .2, .4],
                  [0., 0., .01, 0., 0., .2, .1, .2, .4],
                  [.23, -.41, .01, -.012, .003, .1, .2, 0., .1]])
    _, g, h = H.field(d)
    angles = np.pi * np.arange(4096)/4096
    light = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    numer = ((light @ h.reshape(-1, 2, 4))**2).sum(axis=2)
    denom = ((light @ g)**2).sum(axis=2) + 50.**-2
    exact = H._isotropic(d, 50.)
    np.testing.assert_allclose((exact**2).sum(axis=1), 2*(numer/denom).mean(axis=1), rtol=1e-12)
    # The residual must be analytic through a repeated eigenvalue.
    direction = np.random.default_rng(12).normal(size=d.shape)
    diff = (H._isotropic(d + 1.e-8*direction, 50.) - H._isotropic(d - 1.e-8*direction, 50.))/2.e-8
    step = H._isotropic(d + 1.e-30j*direction, 50.).imag * 1.e30
    np.testing.assert_allclose(step, diff, rtol=1e-7, atol=1e-5)


def test_extra_light_banks_use_their_own_frequencies():
    from loadpath import highlight

    # z=x³/6+x*y²/2+y²/2, same reflected ray as the axial test above.
    # Difference its diagonal component directly, before the frequency floor.
    x, y, h = .23, -.31, 1e-4
    jet = np.array([[(x*x+y*y)/2, x*y+y, x, y, x+1, 1, 0, 1, 0]])
    diagonal = 20.
    banks = highlight._residual(jet, diagonal, crossed=True).reshape(4, 2, 2)
    np.testing.assert_array_equal(banks[:2].reshape(1, -1), highlight._residual(jet, diagonal))
    for bank, sign in zip(banks[2:], (1., -1.)):
        def phase(dx, dy):
            u, v = x+dx, y+dy
            p, q = (u*u+v*v)/2, u*v+v
            return -np.sqrt(2)*(sign*p + q) / ((1+p*p+q*q)*np.sin(np.deg2rad(5.)))

        dx = (phase(h, 0) - phase(-h, 0))/(2*h)
        dy = (phase(0, h) - phase(0, -h))/(2*h)
        xx = (phase(h, 0) - 2*phase(0, 0) + phase(-h, 0))/h**2
        xy = (phase(h, h) - phase(-h, h) - phase(h, -h) + phase(-h, -h))/(4*h**2)
        yy = (phase(0, h) - 2*phase(0, 0) + phase(0, -h))/h**2
        expected = np.array([[xx, xy], [xy, yy]]) / np.sqrt(dx*dx + dy*dy + diagonal**-2)
        np.testing.assert_allclose(bank, expected, atol=1e-7)


def test_screen_partials_match_independent_steps_and_bound_the_batch():
    from unittest.mock import patch
    from loadpath import highlight as h

    rng = np.random.default_rng(27)
    jet = rng.normal(size=(45, 9))
    jet[0] = 0.
    jet[1, :5] = 0.  # Stationary phase with nonzero third derivatives.
    jet[2, [1, 3, 4]] = 0.  # One nonzero principal curvature.
    jet.flags.writeable = False
    _, weights = h._quadrature((6, 10), 3)
    for energy in ("highlight", "highlight4", "isotropic"):
        loss = h._ScreenLoss(jet, energy, 53., weights)
        expected = []
        for i in range(9):
            moved = jet.astype(complex)
            moved[:, i] += 1e-30j
            expected.append(loss(moved).imag * 1e30)
        with patch.object(loss, "_stripes", wraps=loss._stripes) as stripes:
            actual = h._partials(loss, jet)
            assert [len(call.args[0]) for call in stripes.call_args_list] == [6 * len(jet)]
        np.testing.assert_array_equal(actual, np.stack(expected, axis=-1))
        with patch.object(h.S, "_BASIS_CACHE_MAX_ENTRY", 1), patch.object(loss, "partials", side_effect=AssertionError):
            np.testing.assert_array_equal(h._partials(loss, jet), actual)


def test_reflection_fit_keeps_plane_and_grid_and_checks_axes():
    from loadpath import highlight
    x, y = np.mgrid[0:100:17j, 0:60:15j]
    points = np.stack([x, 10 + .1*x - .2*y, y], axis=-1)
    for energy in ("fairfit", "highlight", "highlight4", "isotropic"):
        f = highlight.fit(points, axis=1, energy=energy, poles=(7, 7))
        np.testing.assert_allclose(f.grid(*x.shape)[2], points, atol=1e-9)
    with np.testing.assert_raises_regex(ValueError, "projection"):
        highlight.fit(points, axis=0)
    points[:, :, 1] += np.sin(x/7 + y/3)
    f = highlight.fit(points, axis=1, poles=(7, 7))
    measured = np.linalg.norm(f.grid(*x.shape)[2] - points, axis=2)
    np.testing.assert_allclose(f.fit["maxDeviation"], measured.max())
    assert f.fit["maxDeviation"] > f.fit["band"]
    # Check the squared out-of-band loss independently in sample space.
    from loadpath import surfacing as S
    R = np.kron(*[S.basis(7, 5, False, np.linspace(0, 1, n)) for n in x.shape])
    z = points[:, :, 1].ravel()
    ls = np.abs(R @ np.linalg.lstsq(R, z, rcond=None)[0] - z)

    def cost(d):
        return np.sum(d**2 + np.maximum(d - .5, 0.)**2)

    assert cost(measured) - cost(ls) <= S._peak_allowance(len(z), .5)


def test_scan_projection_avoids_a_dense_sample_by_pole_matrix():
    from unittest.mock import patch
    from loadpath import highlight

    # Different lengths in both the scan and the net catch swapped axes.
    x, y = np.mgrid[0:54:67j, 0:160:131j]
    points = np.stack((x, y, .02*x - .1*y + 7.), axis=-1)
    poles = (7, 9)
    kron = np.kron

    def product(a, b):
        assert a.size*b.size < x.size*np.prod(poles)
        return kron(a, b)

    with patch.object(np, "kron", product):
        fit = highlight.fit(points, 2, poles=poles, energy="fairfit")
    np.testing.assert_allclose(fit.grid(*x.shape)[2], points, atol=1e-9, rtol=0)


def test_reflection_field_matches_a_cylinder_and_its_oblique_stripes():
    from loadpath import stripefield as h

    # Parameter u is an angle. A cylinder unrolls isometrically to
    # (R u, v), so its phase Hessian has just one possible nonzero term.
    u, R = .41, 16.
    s, c = np.sin(u), np.cos(u)
    z = [0., 0., 0.]
    D = np.array([[R*c, 0., -R*s], [0., 1., 0.], [-R*s, 0., -R*c], z, z,
                  [-R*c, 0., R*s], z, z, z])
    t, _, frame = ff._Exact.tensor(D[None], frame=True)
    for deg in (90., 35.):
        f = h.Field(angles=[deg])
        _, H, m = h._phase(h._normal_projection(t, frame, f.view),
                           h._normal_projection(t, frame, f.across[0]))
        a = np.sin(np.deg2rad(deg))
        def phase(q):
            return np.arctan2(-a*np.sin(2*q), np.cos(2*q))
        du = 1e-4
        second = (phase(u-du) + phase(u+du) - 2*phase(u)) / (du*R)**2
        np.testing.assert_allclose(H[0]/m[0]**2, [second, 0., 0.], atol=3e-10)


def test_stripe_field_matches_separate_lights():
    from loadpath.stripefield import Field

    rng = np.random.default_rng(421)
    d = np.zeros((7, 9, 3))
    d[:, 0, 0] = d[:, 1, 1] = 1.
    d[:, :, 2] = rng.normal(size=d.shape[:2])
    d[0, :2, 2] = 0.
    d[1, :2, 2] = [1., 0.]  # reflected ray along the first strip in top view
    angles = [0., 117., 41.]
    for view in ([0., 0., 1.], [1., -2., 3.]):
        group = Field(.75, angles=angles, view=view)
        singles = [Field(.25, angles=[a], view=view) for a in angles]
        for jet in (d, d + 1e-30j*rng.normal(size=d.shape)):
            t, _, frame = ff._Exact.tensor(jet, frame=True)
            expected = np.hstack([light.residual(t, frame) for light in singles])
            np.testing.assert_array_equal(group.residual(t, frame), expected)


def test_stripe_metrics_match_numpy_for_oblique_and_masked_lights():
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    # Unequal mixed derivatives exercise both spacing and direction.
    x, y = np.mgrid[0.:1.:4j, 0.:1.:4j]
    z = np.random.default_rng(637).normal(size=x.shape)
    s = surfacing.Surface(np.stack((x, y, z), axis=2), 3, 3)
    field = stripefield.Field(angles=[35., 125., 35.], view=[-1., 2., 3.])
    with np.errstate(all="ignore"):
        with patch.object(ff, "_packed_tensor_kernel", return_value=None), \
                patch.object(stripefield, "_residual_kernel", return_value=None) as kernel:
            expected = field.metrics(s, n=9, boundary=True)
            assert kernel.call_count == 2
        with patch.object(field, "_per_light", wraps=field._per_light) as fallback:
            assert field.metrics(s, n=9, boundary=True) == expected
            if stripefield._residual_kernel() is not None:
                fallback.assert_not_called()

    # A single light should not trigger compilation.
    with patch.object(ff, "_packed_tensor_kernel", side_effect=AssertionError), \
            patch.object(stripefield, "_residual_kernel", side_effect=AssertionError):
        single = stripefield.Field(angles=[35.], view=[-1., 2., 3.])
        assert single.metrics(s, n=9, boundary=True) == expected[:1]

    # Only the second light is singular along the first line of centres.
    # After replay, tied peaks must still map to the first valid site.
    x, y = np.mgrid[0.:1.:3j, 0.:1.:3j]
    s = surfacing.Surface(np.stack((x, y, .75*x + (x == 1.)), axis=2), 2, 2)
    field = stripefield.Field(angles=[31., 0., 90., 31.])
    with np.errstate(under="raise"), patch.object(stripefield, "_residual_kernel", side_effect=AssertionError):
        expected = field.metrics(s, n=4, boundary=True)
    assert field.metrics(s, n=4, boundary=True) == expected
    assert expected[1]["fieldPeakUV"] == [.375, .125]
    assert expected[1]["boundarySamples"] == 18 and expected[1]["boundaryPeakUV"] == [0., 0.]


def test_stripe_metrics_pack_span_tiles():
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    x, y = np.mgrid[:1:4j, :1:4j]
    surface = surfacing.Surface(np.stack((x, y, x*x*y), axis=2), 3, 3, weights=1.+x*y)
    field = stripefield.Field(angles=[35., 125., 35.])
    options = dict(n=5, span_samples=7)
    with np.errstate(all="ignore"):
        with patch.object(ff, "_packed_tensor_kernel", return_value=None) as packed:
            expected = field.metrics(surface, **options)
            # One centre grid and three span tiles (3 + 3 + 1 rows).
            assert packed.call_count == 4
        assert field.metrics(surface, **options) == expected
        with patch.object(ff, "_packed_tensor_kernel", side_effect=AssertionError):
            assert stripefield.Field(angles=[35.]).metrics(surface, **options) == expected[:1]


def test_stripe_metrics_match_separate_lights_through_both_refinements():
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    # Vary the area weights across a non-power-of-two grid. Repeating
    # the first ray also exercises shared local probes on the same chart.
    x, y = np.mgrid[:1:5j, :1:4j]
    z = np.random.default_rng(248).normal(size=x.shape)
    s = surfacing.Surface(np.stack((x, y, z), axis=2), 3, 3, weights=1.+x*y)
    angles, view = [37., 102., 37., 69.], [1., -1., 3.]
    field = stripefield.Field(angles=angles, view=view)
    opts = dict(n=17, boundary=True, peak_factor=4, boundary_factor=4)
    with np.errstate(all="ignore"):
        expected = [stripefield.Field(angles=[a], view=view).metrics(s, **opts)[0] for a in angles]
        with patch.object(field, "_per_light", wraps=field._per_light) as fallback:
            assert field.metrics(s, **opts) == expected
            if stripefield._residual_kernel() is not None:
                fallback.assert_not_called()

    # The first maximum can be exactly zero, including on the perimeter.
    plane = surfacing.Surface(np.stack((x, y, 0*x), axis=2), 3, 3)
    for row in field.metrics(plane, **opts):
        assert row["boundaryPeak"] == row["fieldPeak"] == 0.
        assert row["boundaryPeakUV"] == [0., 0.]
        assert row["fieldPeakUV"] == [.5/17, .5/17]


def _tied_stripe_samples():
    d = np.zeros((35, 9, 3))
    d[:, 0, 0] = d[:, 1, 1] = d[:, 6, 2] = 1.
    d[[8, -1], 6, 2] = 4.  # Tied maxima, including the final sample.
    d[17, 0, 2] = 1.  # Mask one intervening site only at zero degrees.
    t, area, frame = ff._Exact.tensor(d, frame=True)
    uv = np.column_stack((np.linspace(0., 1., len(d)), np.zeros(len(d))))
    return t, area, frame, uv


def test_stripe_metrics_keep_first_unweighted_peak_across_sample_blocks():
    from loadpath import stripefield

    t, area, frame, uv = _tied_stripe_samples()
    area[9] = 100.  # The largest area product is not the peak.
    field = stripefield.Field(angles=[90., 0., 90.])
    rows = field._inspect(t, frame, area=area, centres=uv)
    peaks = field._inspect(t, frame, uv=uv)
    for row, (peak, point, count) in zip(rows, peaks):
        assert row["fieldPeakUV"] == point == uv[8].tolist()
        assert row["fieldPeak"] == peak
        assert count == len(uv) - int(row["excludedArea"] > 0.)
    assert rows[0] == rows[2] and rows[0]["excludedArea"] == 0. < rows[1]["excludedArea"]


def test_stripe_metrics_batch_area_reports_with_masks_and_competing_peaks():
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    # A missing centre and light-specific phase masks must leave the
    # unweighted winners and their neighbours in the original grid.
    t, _, frame, _ = _tied_stripe_samples()
    u = (np.arange(6) + .5) / 6
    uv = np.delete(stripefield._grid_uv(u, u), 7, axis=0)
    area = np.geomspace(1.e-4, 1.e4, 2*len(t))[::2]
    field = stripefield.Field(angles=[90., 0., 37., 65.])
    lights = [2, 0, 1, 3, 1, 0, 3, 2, 1]
    select = stripefield._interior_selector(u, uv, 2)
    opts = dict(area=area, centres=uv, lights=lights, select=select)
    with patch.object(stripefield, "_residual_kernel", return_value=None):
        expected = field._inspect(t, frame, **opts)
    with patch.object(surfacing, "_probe_block_size", return_value=4):
        actual = field._inspect(t, frame, **opts)
    assert actual == expected
    for light, (row, points) in zip(lights, actual):
        assert row["fieldPeakUV"] == list(points[0]) == uv[8].tolist()
        assert (row["excludedArea"] > 0.) == (light == 1)
        assert len(points) == 2


def test_stripe_metrics_reduce_area_blocks_with_strided_weights_and_masked_ties():
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    t, _, frame, uv = _tied_stripe_samples()
    # Two blocks of four and a final five. Repeat a masked light on
    # either side of a block boundary and at the very end of the sweep.
    field = stripefield.Field(angles=[90., 0., 37., 65.])
    lights = [0, 2, 3, 1, 1, 0, 2, 0, 3, 0, 2, 3, 1]
    weights = np.geomspace(1.e-5, 1.e5, 2*len(t))[::2]
    opts = dict(area=weights, centres=uv, lights=lights)
    with patch.object(stripefield, "_residual_kernel", return_value=None):
        expected = field._inspect(t, frame, **opts)
    with (patch.object(surfacing, "_probe_block_size", return_value=4),
          patch.object(stripefield, "_peak_kernel", wraps=stripefield._peak_kernel) as kernel,
          patch.object(field, "_per_light", wraps=field._per_light) as replay):
        rows = field._inspect(t, frame, **opts)
        if stripefield._residual_kernel() is not None:
            kernel.assert_called_once()
            replay.assert_called_once()
            np.testing.assert_array_equal(replay.call_args.kwargs["lights"], [1, 1, 1])
    assert rows == expected
    for light, row in zip(lights, rows):
        assert (row["excludedArea"] > 0.) == (light == 1)
        assert row["fieldPeakUV"] == uv[8].tolist()


def test_stripe_metrics_keep_finite_peaks_when_weighted_sums_overflow():
    import warnings
    from loadpath import stripefield

    # The individual squared norms fit in a double. Summing five of
    # them or multiplying by four exceeds the range for two components.
    d = np.zeros((5, 9, 3))
    d[:, 0, 0] = d[:, 1, 1] = 1.
    d[:, 6, 2] = -4.e153
    t, area, frame = ff._Exact.tensor(d, frame=True)
    field = stripefield.Field(angles=[0., 0.])
    uv = np.column_stack((np.arange(5)/5, np.zeros(5)))
    for weights in (area, 4*area):
        with np.errstate(over="warn"), warnings.catch_warnings(record=True) as reports:
            warnings.simplefilter("always", RuntimeWarning)
            assert field._inspect(t, frame, uv=uv) == [(8.e153, [0., 0.], 5)]*2
            assert not reports
            rows = field._inspect(t, frame, area=weights, centres=uv)
        assert sum("overflow" in str(w.message) for w in reports) == 4
        for row in rows:
            assert row["fieldRms"] == row["spacingRms"] == np.inf
            assert row["directionRms"] == 0. and row["fieldPeak"] == 8.e153
            assert row["fieldPeakUV"] == [0., 0.]

    # A pure vvv derivative gives a zero Hessian along the exact
    # orthogonal direction. Only the two 0° lights should overflow,
    # each with its own diagnostics after the block reduction.
    d[:, 6, 2], d[:, 8, 2] = 0., -4.e153
    t, area, frame = ff._Exact.tensor(d, frame=True)
    sweep = stripefield.Field(angles=[0., 90., 0., 90.])
    sweep.across[1::2] = [-1., 0., 0.]  # Avoid cos(pi/2) roundoff.
    with np.errstate(over="warn"), warnings.catch_warnings(record=True) as reports:
        warnings.simplefilter("always", RuntimeWarning)
        rows = sweep._inspect(t, frame, area=area, centres=uv)
    assert sum("overflow" in str(w.message) for w in reports) == 4
    assert rows[0]["fieldRms"] == rows[2]["fieldRms"] == np.inf
    assert rows[1]["fieldRms"] == rows[3]["fieldRms"] == 0.


def test_stripe_metrics_pack_rational_frames_and_replay_invalid_sites():
    import warnings
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    # Off-axis lights on a weighted chart exercise all three entries of
    # the second form. The coordinate planes have gaps for weight data.
    x, y = np.mgrid[0.:1.:5j, 0.:1.:4j]
    z = x*y + y**3 - x*x
    s = surfacing.Surface(np.stack((x+y, y, z), axis=2), 3, 3, weights=1.+x*y)
    field = stripefield.Field(angles=[17., 93., 125.], view=[1., -1., 3.])
    with patch.object(ff, "_packed_tensor_kernel", return_value=None):
        expected = field.metrics(s, n=13, boundary=True)
    with patch.object(ff, "_packed_tensor_kernel", wraps=ff._packed_tensor_kernel) as kernel:
        assert field.metrics(s, n=13, boundary=True) == expected
        kernel.assert_called_once()

    # A collapsed chart must retain the NumPy diagnostics, including
    # when the packed loop has already produced nonfinite values.
    singular = s.with_poles(np.zeros_like(s.poles))
    with np.errstate(invalid="raise"), np.testing.assert_raises(FloatingPointError):
        field.metrics(singular, n=5)
    with np.errstate(invalid="warn", divide="ignore"), warnings.catch_warnings(record=True) as reports:
        warnings.simplefilter("always", RuntimeWarning)
        with np.testing.assert_raises_regex(ValueError, "degenerate"):
            field.metrics(singular, n=5)
    assert any(r.category == RuntimeWarning for r in reports)


def test_stripe_metrics_share_samples_but_exclude_singularities_per_light():
    from unittest.mock import patch
    from loadpath import stripefield as h, surfacing as S

    # On z = x² the middle column has unit slope. Its reflected ray is
    # parallel to the 0° strips, so only that light loses this area.
    x, y = np.mgrid[0.:1.:3j, 0.:1.:3j]
    surface = S.Surface(np.stack((x, y, x == 1.), axis=2), 2, 2)
    angles = [90., 0., 31., 90.]
    with patch.object(surface, "derivative", wraps=surface.derivative) as sample:
        rows = h.Field(strength=0., angles=angles).metrics(surface, n=5)
        assert sample.call_count == len(ff._DERIVS)
    assert rows == [h.metrics(surface, n=5, angle=a) for a in angles]
    assert rows[0]["excludedArea"] == rows[2]["excludedArea"] == 0.
    assert all(row["fieldPeak"] >= row["fieldRms"] > 0. for row in rows)
    u = (np.arange(5) + .5)/5
    np.testing.assert_allclose(rows[1]["excludedArea"], np.sqrt(2)/np.sqrt(1 + 4*u*u).sum())


def test_stripe_metrics_reuse_fixed_frames_across_views_and_surface_edits():
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    x, y = np.mgrid[:1:5j, :1:4j]
    s = surfacing.Surface(np.stack((x, y, x*y + y**3), axis=2), 3, 3, weights=1.+x*y)
    fields = [stripefield.Field(angles=[31.]),
              stripefield.Field(angles=[90., 35., 90., 17.], view=[1., -1., 3.])]
    opts = dict(n=9, boundary=True, boundary_factor=3, boundary_span_samples=4)
    expected = [field.metrics(s, **opts) for field in fields]
    grid = stripefield.InspectionGrid(s, **opts)
    centre = stripefield.InspectionGrid(s, n=9)
    interior = fields[0].metrics(s, n=9)
    s.poles[2, 1, 2] += .4
    assert fields[0].metrics(s, n=9) != interior
    with patch.object(ff._Exact, "tensor", side_effect=AssertionError):
        assert centre.metrics(fields[0]) == interior
        assert [grid.metrics(field) for field in fields] == expected
        # Reports, including their UV lists, belong to the caller.
        row = grid.metrics(fields[1])[0]
        row["boundaryPeakUV"][0] = row["fieldPeakUV"][0] = -1.
        assert grid.metrics(fields[1]) == expected[1]


def test_stripe_metrics_cache_fixed_interior_tiles_without_resampling():
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    # The span grid is larger than a tile in both directions. Include
    # shared inset and perimeter lines on a periodic rational patch.
    rng = np.random.default_rng(87)
    s = surfacing.Surface(rng.normal(size=(5, 6, 3)), 3, 2, vperiodic=True,
                          weights=rng.uniform(.5, 2., (5, 6)))
    fields = [stripefield.Field(angles=[27., 123., 27.]),
              stripefield.Field(angles=[17.], view=[1., -1., 3.])]
    options = [dict(n=3, span_samples=5), dict(n=4, inset_factor=np.int64(4)),
               dict(n=4, inset_factor=4, span_samples=3, boundary=True, boundary_factor=4,
                    boundary_span_samples=2)]
    for opts in options:
        expected = [field.metrics(s, **opts) for field in fields]
        grid = stripefield.InspectionGrid(s, **opts)
        with patch.object(ff._Exact, "tensor", side_effect=AssertionError):
            assert [grid.metrics(field) for field in fields] == expected
            assert grid.sweep(iter(fields)) == expected
            # The two identical lights and subsequent calls own their UV lists.
            first, _, last = grid.metrics(fields[0])
            first["fieldPeakUV"][0] = -1.
            assert last == expected[0][0]
            assert grid.metrics(fields[0]) == expected[0]
    s.poles[:] = 0.
    assert grid.metrics(fields[1]) == expected[1]
    assert grid.sweep(fields) == expected
    for key in ("inset_factor", "span_samples"):
        for bad in (0, -1, 1.5, True, np.bool_(True)):
            with np.testing.assert_raises_regex(ValueError, key):
                stripefield.InspectionGrid(s, **{key: bad})


def test_stripe_metrics_reuse_grid_with_folded_sites_and_per_light_masks():
    from loadpath import stripefield, surfacing

    # Remove the diagonal fold before measuring the light-dependent masks.
    u, v = np.mgrid[0.:1.:3j, 0.:1.:3j]
    x = 1.*(u == 1.) - 2*u*v + (v == 1.)
    s = surfacing.Surface(np.stack((x, u+v, x+4*u*v), axis=2), 2, 2)
    opts = dict(n=4, boundary=True, boundary_factor=2)
    grid = stripefield.InspectionGrid(s, **opts)
    field = stripefield.Field(angles=[0., 90., 0., 90.])
    rows = grid.metrics(field)
    assert rows == [stripefield.metrics(s, angle=a, **opts) for a in (0., 90., 0., 90.)]
    assert rows[0]["excludedArea"] != rows[1]["excludedArea"]
    assert grid.metrics(stripefield.Field(angles=[90.])) == [rows[1]]
    assert grid.sweep([stripefield.Field(angles=[a]) for a in (0., 90.)]) == [[rows[0]], [rows[1]]]
    for bad in (dict(n=1), dict(boundary_factor=2), dict(boundary_span_samples=1),
                dict(boundary=True, boundary_factor=True), dict(boundary=True, boundary_span_samples=0)):
        with np.testing.assert_raises(ValueError):
            stripefield.InspectionGrid(s, **bad)


def test_stripe_metrics_sweep_replays_only_singular_lights_in_their_own_views():
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    # The two 0° strips lose the central U line on the parabola. The
    # oblique view has no mask. Reusing a Field must still give fresh UVs.
    x, y = np.mgrid[0.:1.:3j, 0.:1.:3j]
    s = surfacing.Surface(np.stack((x, y, x == 1.), axis=2), 2, 2)
    grid = stripefield.InspectionGrid(s, n=5, boundary=True, boundary_factor=2)
    tilted = stripefield.Field(angles=[35.], view=[1., -1., 3.])
    top = stripefield.Field(angles=[0., 90., 0.])
    fields = [tilted, top, tilted]
    expected = [grid.metrics(f) for f in fields]
    assert expected[1][0]["excludedArea"] > 0.
    assert expected[1][1]["excludedArea"] == 0.
    with (patch.object(tilted, "_per_light", wraps=tilted._per_light) as plain,
          patch.object(top, "_per_light", wraps=top._per_light) as replay):
        results = grid.sweep(fields)
        assert results == expected
        if stripefield._residual_kernel() is not None:
            plain.assert_not_called()
            # Both the centre and perimeter contain u = 1/2.
            assert [c.kwargs["lights"] for c in replay.call_args_list] == [[0], [2]]*2
    results[0][0]["boundaryPeakUV"][0] = -1.
    results[1][0]["fieldPeakUV"][0] = -1.
    assert results[2] == expected[0] and results[1][2] == expected[1][0]
    with patch.object(stripefield, "_residual_kernel", side_effect=AssertionError):
        assert grid.sweep([]) == []
        assert grid.sweep([tilted]) == expected[:1]
        with np.errstate(under="raise"):
            assert grid.sweep(fields) == expected


def test_stripe_metrics_project_light_blocks_like_separate_rays():
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    # Include the column-major normals and row-major binormals used in
    # a packed frame. Nine lights leave a lone tail after two blocks.
    rng = np.random.default_rng(436)
    rays = stripefield.Field(angles=[35., 80., 125., 0., 90., 0., 35., 5., 88.],
                             view=[1., 2., -3.]).across
    n, e = rng.normal(size=(2, 3, 37))
    frame = n.T, e.T, np.cross(n.T, e.T)
    for axes in (rays, rays[::-1], rays[::2], rays[:3]):
        expected = [tuple(a @ ray for a in frame) for ray in axes]
        for block in (2, 4):
            with patch.object(surfacing, "_probe_block_size", return_value=block) as size:
                actual = list(stripefield._strip_projections(*frame, axes))
            if len(axes) == 3:
                size.assert_not_called()
            np.testing.assert_array_equal(actual, expected)


def test_stripe_metrics_batch_one_site_across_lights():
    import warnings
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    # Bisecting a gap next to a corner leaves a single new site.
    # At unit slope the 0° strips have no phase there.
    t, _, frame, uv = _tied_stripe_samples()
    field = stripefield.Field(angles=[90., 0., 37., 65.])
    lights = [3, 1, 0, 3, 1, 2, 0, 2, 1]
    site = slice(17, 18)
    args = t[site], tuple(a[site] for a in frame)
    expected = [field._inspect(*args, uv=uv[site], lights=[i])[0] for i in lights]
    with (patch.object(surfacing, "_probe_block_size", return_value=4),
          patch.object(stripefield, "_phase_components", wraps=stripefield._phase_components) as phase):
        actual = field._inspect(*args, uv=uv[site], lights=lights)
        assert phase.call_count == 2  # Four lights, then five including the tail.
    assert actual == expected
    for i, (peak, point, count) in zip(lights, actual):
        if i == 1:
            assert (peak, point, count) == (None, None, 0)
        else:
            assert (point, count) == (uv[17].tolist(), 1)
    assert field._inspect(*args, uv=uv[site], lights=[1]*4) == [(None, None, 0)]*4

    # A batched overflow must still warn for each affected light.
    d = np.zeros((1, 9, 3))
    d[:, 0, 0] = d[:, 1, 1] = 1.
    d[:, 6, 2] = 1.e155
    t, _, frame = ff._Exact.tensor(d, frame=True)
    with np.errstate(over="warn"), warnings.catch_warnings(record=True) as reports:
        warnings.simplefilter("always", RuntimeWarning)
        peaks = field._inspect(t, frame, uv=uv[:1], lights=[0]*4)
    assert peaks == [(np.inf, uv[0].tolist(), 1)]*4
    assert sum("overflow" in str(w.message) for w in reports) == 4


def test_stripe_metrics_keep_ties_and_masks_across_light_blocks():
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    t, _, frame, uv = _tied_stripe_samples()
    field = stripefield.Field(angles=[90., 0., 37., 0., 65.])
    # Two blocks of four and one of five. Repeat lights across blocks,
    # with a singular reflection at the last position of the sweep.
    lights = [3, 2, 4, 0, 1, 0, 3, 4, 0, 2, 4, 0, 1]
    with patch.object(stripefield, "_residual_kernel", return_value=None):
        expected = field._inspect(t, frame, uv=uv, lights=lights)
    with (patch.object(surfacing, "_probe_block_size", return_value=4),
          patch.object(stripefield, "_peak_kernel", wraps=stripefield._peak_kernel) as kernel,
          patch.object(field, "_per_light", wraps=field._per_light) as replay):
        peaks = field._inspect(t, frame, uv=uv, lights=lights)
        if stripefield._residual_kernel() is not None:
            kernel.assert_called_once()
            replay.assert_called_once()
            np.testing.assert_array_equal(replay.call_args.kwargs["lights"], [3, 1, 3, 1])
    assert peaks == expected
    for light, (_, point, count) in zip(lights, peaks):
        assert count == len(uv) - (light in (1, 3))
        if light == 0:
            assert point == uv[8].tolist()


def test_stripe_metrics_replay_only_masked_lights_in_their_original_positions():
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    # On z = u² only the 0° light is singular at u = 1/2. Its two
    # copies share the same mask but have different output positions.
    x, y = np.mgrid[0.:1.:3j, 0.:1.:3j]
    surface = surfacing.Surface(np.stack((x, y, x == 1.), axis=2), 2, 2)
    angles = [31., 0., 90., 0., 67.]
    field = stripefield.Field(angles=angles)
    options = dict(n=5, boundary=True, peak_factor=3, span_samples=3)
    expected = [stripefield.metrics(surface, angle=a, **options) for a in angles]
    assert field.metrics(surface, **options) == expected

    # A local window need not include every light or preserve global
    # indices. Check both its first regular maximum and its sample count.
    u = (np.arange(5) + .5) / 5
    uv = stripefield._grid_uv(u, u)
    d = np.stack([surface.derivative(u, u, a, b).reshape(-1, 3) for a, b in ff._DERIVS], 1)
    t, area, frame = ff._Exact.tensor(d, frame=True)
    lights = [4, 3, 2, 1]
    with np.errstate(all="ignore"), patch.object(field, "_per_light", wraps=field._per_light) as replay:
        rows = field._inspect(t, frame, area=area, centres=u)
        peaks = field._inspect(t, frame, uv=uv, lights=lights)
        if stripefield._residual_kernel() is not None:
            assert replay.call_count == 2
            np.testing.assert_array_equal(replay.call_args_list[0].kwargs["lights"], [1, 3])
            np.testing.assert_array_equal(replay.call_args_list[1].kwargs["lights"], [3, 1])
    with patch.object(stripefield, "_residual_kernel", return_value=None):
        assert rows == field._inspect(t, frame, area=area, centres=u)
        assert peaks == field._inspect(t, frame, uv=uv, lights=lights)
    assert [count for _, _, count in peaks] == [25, 20, 25, 20]


def test_stripe_metrics_locate_a_corner_without_changing_area_statistics():
    from types import SimpleNamespace
    from loadpath import stripefield, surfacing

    # z = t²/8 with t = (1-u+v)/sqrt(2), extruded along the strips.
    # Two arc length derivatives of 2 atan(t/4) give a magnitude of
    # 3t / (32 (1+t²/16)³), increasing up to the corner t = sqrt(2).
    x, y = np.mgrid[0.:1.:3j, 0.:1.:3j]
    z = ((x == 0) + 2*(1-x)*y + (y == 1)) / 16
    surface = surfacing.Surface(np.stack((x, y, z), axis=2), 2, 2)
    centre = stripefield.metrics(surface, n=4, angle=45.)
    for s in (surface, SimpleNamespace(derivative=surface.derivative)):
        row = stripefield.metrics(s, n=4, angle=45., boundary=True)
        np.testing.assert_allclose([row[k] for k in centre], list(centre.values()))
        assert row["boundarySamples"] == 20 and row["boundaryPeakUV"] == [0., 1.]
        assert row["fieldPeakUV"] == [.125, .875] and row["fieldPeak"] < row["boundaryPeak"]
        np.testing.assert_allclose(row["boundaryPeak"], 16*np.sqrt(2)/243)

        # Refine the half-gaps to the corner, keeping the rim separate.
        fine = stripefield.metrics(s, n=4, angle=45., boundary=True, peak_factor=2)
        assert fine["fieldPeakUV"] == [.0625, .9375]
        assert row["fieldPeak"] < fine["fieldPeak"] < row["boundaryPeak"] == fine["boundaryPeak"]

        # The second pass stops short of both edges even if it shares
        # the fine perimeter axis. The corner belongs to the rim alone.
        opts = dict(n=4, angle=45., interior_peaks="all", boundary=True, boundary_factor=8)
        local = stripefield.metrics(s, peak_factor=2, local_peak_factor=4, **opts)
        assert local["fieldPeakUV"] == [1/64, 63/64]
        assert local == stripefield.metrics(s, peak_factor=8, **opts)
        assert local == stripefield.metrics(s, n=4, angle=45., inset_factor=8,
                                            boundary=True, boundary_factor=8)
        assert fine["fieldPeak"] < local["fieldPeak"] < local["boundaryPeak"]


def test_stripe_metrics_refine_only_the_perimeter():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from loadpath import stripefield, surfacing

    # On z = (u - 1/2)^3 the phase Hessian at u=1/2 has magnitude 12.
    # The two centre lines miss the peak. Bisecting their gap finds it.
    x, y = np.mgrid[0.:1.:4j, 0.:1.:2j]
    z = np.broadcast_to(np.array([-1., 1., -1., 1.])[:, None] / 8, x.shape)
    surface = surfacing.Surface(np.stack((x, y, z), axis=2), 3, 1)
    adapter = SimpleNamespace(derivative=Mock(wraps=surface.derivative))
    for s in (surface, adapter):
        coarse = stripefield.metrics(s, n=2, angle=90., boundary=True)
        fine = stripefield.metrics(s, n=2, angle=90., boundary=True, boundary_factor=np.int64(2))
        assert coarse["boundarySamples"] == 12 and fine["boundarySamples"] == 24
        assert coarse["boundaryPeak"] < fine["boundaryPeak"]
        assert fine["boundaryPeakUV"] == [.5, 0.]
        np.testing.assert_allclose(fine["boundaryPeak"], 12.)
        for key in coarse:
            if not key.startswith("boundary"):
                assert fine[key] == coarse[key]
    # Original sites and half-width end gaps on the last edge grid.
    np.testing.assert_array_equal(adapter.derivative.call_args.args[0], [.125, .25, .5, .75, .875])
    for bad in (0, -1, 1.5, True, np.bool_(True)):
        with np.testing.assert_raises_regex(ValueError, "boundary_factor"):
            stripefield.metrics(surface, boundary=True, boundary_factor=bad)
    with np.testing.assert_raises_regex(ValueError, "boundary=True"):
        stripefield.metrics(surface, boundary_factor=2)


def test_stripe_metrics_follow_both_gaps_at_a_perimeter_peak():
    from types import SimpleNamespace
    from loadpath import stripefield, surfacing

    # On z = (x-a)^3 the phase Hessian has magnitude 12 at x=a.
    # Start at a winning corner, then at an ordinary edge sample.
    x, y = np.mgrid[0.:1.:4j, 0.:1.:2j]
    for a in (.0625, .5):
        z = np.array([-a**3, a*a*(1-a), -a*(1-a)**2, (1-a)**3])
        p = np.stack((x, y, np.broadcast_to(z[:, None], x.shape)), axis=2)
        for axis, degrees in enumerate(((3, 1), (1, 3))):
            surface = surfacing.Surface(p.swapaxes(0, axis), *degrees)
            for s in (surface, SimpleNamespace(derivative=surface.derivative)):
                opts = dict(n=2, angle=90., boundary=True)
                coarse = stripefield.metrics(s, **opts)
                full = stripefield.metrics(s, boundary_factor=4, **opts)
                local = stripefield.metrics(s, boundary_peak_factor=np.int64(4), **opts)
                both = stripefield.metrics(s, boundary_factor=2, boundary_peak_factor=2, **opts)
                assert local["boundarySamples"] == 18 and full["boundarySamples"] == 48
                assert both["boundarySamples"] == 26
                assert both["boundaryPeakUV"] == local["boundaryPeakUV"] == full["boundaryPeakUV"]
                assert local["boundaryPeakUV"] == ([a, 0.] if axis == 0 else [0., a])
                assert coarse["boundaryPeak"] < local["boundaryPeak"]
                np.testing.assert_allclose(local["boundaryPeak"], 12.)
                assert all(local[k] == v for k, v in coarse.items() if not k.startswith("boundary"))

    for bad in (0, -1, 1.5, True, np.bool_(True)):
        with np.testing.assert_raises_regex(ValueError, "boundary_peak_factor"):
            stripefield.metrics(surface, boundary=True, boundary_peak_factor=bad)
    with np.testing.assert_raises_regex(ValueError, "boundary=True"):
        stripefield.metrics(surface, boundary_peak_factor=2)


def test_stripe_metrics_refine_competing_perimeter_maxima():
    from loadpath import stripefield, surfacing

    # For z = 5x²/4 - 13x/16, the two copies of the peak near x=1/8
    # outrank both samples at x=5/8. Only refining that third candidate
    # reveals the stronger sampled peak at x=1/2 on the quartered grid.
    x, y = np.mgrid[0.:1.:3j, 0.:1.:3j]
    poles = np.stack((x, y, 1.25*(x == 1.) - 13*x/16), axis=2)
    opts = dict(n=4, boundary=True, boundary_peak_factor=4)
    for axis in (0, 1):
        s = surfacing.Surface(poles.swapaxes(0, axis), 2, 2)
        full = stripefield.metrics(s, 4, 90., boundary=True, boundary_factor=4)
        pair = stripefield.metrics(s, angle=90., boundary_peaks=2, **opts)
        row = stripefield.metrics(s, angle=90., boundary_peaks=np.int64(3), **opts)
        assert pair["boundarySamples"] == 32 and row["boundarySamples"] == 38
        assert pair["boundaryPeakUV"][axis] == .125 and pair["boundaryPeak"] < row["boundaryPeak"]
        assert row["boundaryPeakUV"] == full["boundaryPeakUV"]
        assert row["boundaryPeakUV"][axis] == .5
        # Two arc length derivatives of 2 atan(z') at slope 7/16.
        slope = 7./16
        np.testing.assert_allclose(row["boundaryPeak"], 6*slope*2.5**2/(1+slope**2)**3)
        assert all(row[k] == v for k, v in pair.items() if not k.startswith("boundary"))

        angles = [90., 0., 10., 90.]
        field = stripefield.Field(angles=angles)
        many = field.metrics(s, boundary_peaks=8, **opts)
        assert many == [stripefield.metrics(s, angle=a, boundary_peaks=8, **opts) for a in angles]
        # Four distinct maxima for 90°. A constant phase has only the
        # original winner, so the corner adds two half-gaps just once.
        assert many[0]["boundarySamples"] == 44 and many[1]["boundarySamples"] == 26

    for bad in (0, -1, 1.5, True, np.bool_(True)):
        with np.testing.assert_raises_regex(ValueError, "boundary_peaks"):
            stripefield.metrics(s, boundary_peaks=bad, **opts)
    with np.testing.assert_raises_regex(ValueError, "boundary_peak_factor"):
        stripefield.metrics(s, boundary=True, boundary_peaks=2)


def test_stripe_metrics_rank_tied_perimeter_peaks_across_masked_lights():
    from loadpath import stripefield

    axis = np.linspace(0., 1., 5)
    uv = np.vstack((stripefield._grid_uv([0., 1.], axis),
                    stripefield._grid_uv(axis[1:-1], [0., 1.])))
    # Explicit walk around the two thin grids. Alternate highs and lows,
    # with ties that must follow sample order, independent of the walk.
    ring = [0, 1, 2, 3, 4, 11, 13, 15, 9, 8, 7, 6, 5, 14, 12, 10]
    power = np.zeros(16)
    power[ring[::2]] = [1., 3., 3., 4., 4., 3., 5., 4.]
    regular = np.arange(16) != 1
    ok = ~np.isin(np.arange(16)[regular], [5, 12])
    plateau = power.copy()
    plateau[[0, 10]] = 6.  # The first winner ties its wraparound neighbour.
    plateau[15] = 4.  # Sites 9 and 13 both lose their strict maxima.
    for limit in (2, 3, 4, 16):
        select = stripefield._boundary_selector(5, uv, regular, limit, multi_light=True)
        for values, mask in ((power, slice(None)), (np.zeros(16), slice(None)),
                             (power, ok), (plateau, slice(None))):
            total = values[regular][mask]
            scores = dict(zip(np.flatnonzero(regular)[mask], total))
            best = max(scores, key=scores.get)
            strict = [i for j, i in enumerate(ring) if i in scores and i != best
                      and scores[i] > scores.get(ring[j-1], -np.inf)
                      and scores[i] > scores.get(ring[(j+1) % len(ring)], -np.inf)]
            order = [best] + sorted(strict, key=lambda i: (-scores[i], i))
            peak, points, count = select(total, mask)
            assert peak == np.sqrt(total.max()) and count == len(total)
            assert points == uv[order[:limit]].tolist()


def test_stripe_metrics_batch_perimeter_gaps_without_repeating_rounded_sites():
    from unittest.mock import patch
    from loadpath import stripefield, surfaceedit

    # Adjacent winners share a gap. Leave two gaps untouched and include
    # both corners. Only two floats lie strictly inside the gap at .5.
    grid = np.array([0., .0625, .4, .5, .5 + 3*np.spacing(.5), .6, .8, .9, 1.])
    winners = [0, 1, 3, 4, 8]
    gaps = np.array([0, 1, 2, 3, 4, 7])
    for factor in (2, 3, 11):
        with patch.object(surfaceedit, "_span_rows", wraps=surfaceedit._span_rows) as sample:
            sites, bounds = stripefield._boundary_windows(grid, grid[winners], factor)
        sample.assert_called_once()
        np.testing.assert_array_equal(sample.call_args.args[0], grid[gaps])
        np.testing.assert_array_equal(sample.call_args.args[1], grid[gaps+1])
        # Each light still sees just its own two gaps or one at a corner.
        expected = []
        for i, (lo, hi) in zip(winners, bounds):
            window = grid[max(0, i-1):i+2]
            own = np.setdiff1d(surfaceedit._span_grid(window, factor), grid)
            np.testing.assert_array_equal(sites[(sites > lo) & (sites < hi)], own)
            expected.extend(own)
        np.testing.assert_array_equal(sites, np.unique(expected))


def test_stripe_metrics_share_local_edge_sites_with_per_light_masks():
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    # On z=4u² the 0° lights win at the corner, the others at (.25, 0).
    # They share (.125, 0), where unit slope masks just the 0° phase.
    u, v = np.mgrid[0.:1.:3j, 0.:1.:3j]
    s = surfacing.Surface(np.stack((u, v, 4*(u == 1.)), axis=2), 2, 2)
    angles = [90., 0., 10., 0.]
    opts = dict(n=2, boundary=True, boundary_peak_factor=2)
    with patch.object(ff._Exact, "tensor", wraps=ff._Exact.tensor) as frames:
        rows = stripefield.Field(angles=angles).metrics(s, **opts)
    assert sum(len(call.args[0]) for call in frames.call_args_list) == 4 + 12 + 3
    # The two edge batches after the centre and perimeter share frames.
    assert all(call.kwargs["packed_frame"] for call in frames.call_args_list[2:])
    assert [r["boundarySamples"] for r in rows] == [14, 13, 14, 13]
    assert rows == [stripefield.metrics(s, angle=a, **opts) for a in angles]
    # At n=4 the masked column lies on the initial perimeter. Keep the
    # original indices of regular sites for each light after filtering.
    sweep = dict(opts, n=4, boundary_peaks=4)
    rows = stripefield.Field(angles=angles).metrics(s, **sweep)
    assert rows == [stripefield.metrics(s, angle=a, **sweep) for a in angles]
    assert [r["boundarySamples"] for r in rows] == [24, 20, 24, 20]
    assert rows[2]["boundaryPeakUV"] == [.125, 0.]

    # A fold removes that same site for every light. The remaining
    # samples all tie, including the original corner.
    x = (u == 1.) - .25*u + .125**2
    folded = surfacing.Surface(np.stack((x, v, 0*u), axis=2), 2, 2)
    with np.errstate(divide="raise", invalid="raise"):
        row = stripefield.metrics(folded, **opts)
    assert row["boundarySamples"] == 13 and row["boundaryPeakUV"] == [0., 0.]
    assert stripefield.metrics(folded, **sweep)["boundarySamples"] == 20


def test_stripe_metrics_refine_a_local_peak_without_reweighting_the_field():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from loadpath import stripefield, surfacing

    # z = (u-1/2)^3 (1-(v-1/2)^2). At the centre the slopes and
    # second derivatives vanish. Only z_uuu=6 contributes to the peak.
    x, y = np.mgrid[0.:1.:4j, 0.:1.:3j]
    z = np.outer([-1., 1., -1., 1.], [3., 5., 3.])/32
    surface = surfacing.Surface(np.stack((x, y, z), axis=2), 3, 2)
    adapter = SimpleNamespace(derivative=Mock(wraps=surface.derivative))
    for s in (surface, adapter):
        coarse = stripefield.metrics(s, n=4, angle=90., boundary=True, boundary_factor=2)
        fine = stripefield.metrics(s, n=4, angle=90., boundary=True, boundary_factor=2,
                                   peak_factor=np.int64(2))
        assert coarse["boundaryPeak"] < coarse["fieldPeak"] < fine["fieldPeak"]
        assert fine["fieldPeakUV"] == [.5, .5]
        np.testing.assert_allclose(fine["fieldPeak"], 12.)
        for key in coarse:
            if key not in ("fieldPeak", "fieldPeakUV"):
                assert fine[key] == coarse[key]
    for bad in (0, -1, 1.5, True, np.bool_(True)):
        with np.testing.assert_raises_regex(ValueError, "peak_factor"):
            stripefield.metrics(surface, peak_factor=bad)

    # Refine each distinct winning centre once, even for repeated lights.
    angles = [90., 0., 90.]
    field = stripefield.Field(angles=angles)
    base = field.metrics(surface, n=4, boundary=True)
    centres = {tuple(r["fieldPeakUV"]) for r in base}
    adapter.derivative.reset_mock()
    rows = field.metrics(adapter, n=4, peak_factor=3)
    assert adapter.derivative.call_count == len(ff._DERIVS)*(1 + len(centres))
    assert rows == [stripefield.metrics(adapter, n=4, angle=a, peak_factor=3) for a in angles]


def test_stripe_metrics_refine_competing_interior_maxima():
    from loadpath import stripefield, surfacing

    # The paraboloid z = 5x²/4 - 13x/16 + y²/8 has a second lobe
    # at x=5/8. Its quartered neighbourhood overtakes the first one.
    x, y = np.mgrid[0.:1.:3j, 0.:1.:3j]
    poles = np.stack((x, y, 1.25*(x == 1.) - 13*x/16 + (y == 1.)/8), axis=2)
    opts = dict(n=4, boundary=True, boundary_factor=4, peak_factor=4)
    angles = [90., 0., 10., 90.]
    for axis in (0, 1):
        s = surfacing.Surface(poles.swapaxes(0, axis), 2, 2)
        one = stripefield.metrics(s, angle=90., **opts)
        assert one == stripefield.metrics(s, angle=90., interior_peaks=1, **opts)
        rows = stripefield.Field(angles=angles).metrics(s, interior_peaks=np.int64(2), **opts)
        assert rows == [stripefield.metrics(s, angle=a, interior_peaks=2, **opts) for a in angles]
        two = rows[0]
        assert one["fieldPeakUV"][axis] == .1875 and one["fieldPeak"] < two["fieldPeak"]
        assert all(two[k] == v for k, v in one.items() if k not in ("fieldPeak", "fieldPeakUV"))

        # Exhaust all 19 × 19 probes, including the two shorter end gaps.
        grid = np.r_[1:4, 4:29:2, 29:32]/32
        d = np.stack([s.derivative(grid, grid, a, b).reshape(-1, 3) for a, b in ff._DERIVS], 1)
        t, _, frame = ff._Exact.tensor(d, frame=True)
        uv = stripefield._grid_uv(grid, grid)
        (peak, point, _), = stripefield.Field(angles=[90.])._inspect(t, frame, uv=uv)
        assert two["fieldPeakUV"] == point and point[axis] == .5
        np.testing.assert_allclose(two["fieldPeak"], peak)

    for bad in (0, -1, 1.5, True, np.bool_(True), "other"):
        with np.testing.assert_raises_regex(ValueError, "interior_peaks"):
            stripefield.metrics(s, interior_peaks=bad, **opts)
    for limit in (2, "all"):
        with np.testing.assert_raises_regex(ValueError, "peak_factor"):
            stripefield.metrics(s, interior_peaks=limit)


def test_stripe_metrics_rank_interior_peaks_on_the_original_grid():
    from loadpath import stripefield

    # The top plateau keeps its first site only. Discard the diagonal
    # neighbour and break a tie between the two strict peaks in UV order.
    u = (np.arange(5) + .5)/5
    power = np.zeros((5, 5))
    power[0, :2], power[1, 2] = 9., 8.
    power[0, 4] = power[4, 0] = 7.
    points = [(u[0], u[0]), (u[0], u[4]), (u[4], u[0])]
    assert stripefield._interior_selector(u, u, 2)(power.ravel()) == points[:2]

    # Lose a row to a collapsed frame and one column to a singular
    # phase. The third row must not become adjacent to the top row.
    power[2, 0] = 6.
    uv = stripefield._grid_uv(u, u)
    keep = uv[:, 0] != u[1]
    ok = uv[keep, 1] != u[3]
    for sweep in (False, True):
        select = stripefield._interior_selector(u, uv[keep], 5, multi_light=sweep)
        assert select(power.ravel()[keep][ok], ok) == points + [(u[2], u[0])]


def test_stripe_metrics_match_direct_neighbours_at_edges_and_masked_sites():
    from loadpath import stripefield

    # Repeated powers exercise strict comparisons and the first-site
    # tie rule. Missing neighbours do not move the remaining samples.
    rng = np.random.default_rng(91)
    for n in (2, 3, 8, 17):
        u = (np.arange(n) + .5)/n
        for masked in (False, True):
            grid = rng.integers(0, 8, (n, n)).astype(float)
            if masked:
                grid[1::3, ::2] = -np.inf
            best = np.unravel_index(grid.argmax(), grid.shape)
            other = []
            for i, j in np.ndindex(grid.shape):
                if (i, j) == best or not np.isfinite(grid[i, j]):
                    continue
                neighbours = grid[max(0, i-1):i+2, max(0, j-1):j+2]
                if grid[i, j] == neighbours.max() and np.count_nonzero(neighbours == grid[i, j]) == 1:
                    other.append((i, j))
            ranked = [best] + sorted(other, key=lambda ij: -grid[ij])
            valid = np.isfinite(grid).ravel()
            power = grid.ravel()[valid]
            power.setflags(write=False)
            for sweep in (False, True):
                select = stripefield._interior_selector(u, u, n*n, multi_light=sweep)
                assert select(power, valid) == [(u[i], u[j]) for i, j in ranked]


def test_stripe_metrics_reuse_competing_peak_indices_across_lights():
    from loadpath import stripefield

    # Pack every other row and column with tied peaks, including the
    # partial edge blocks on an odd grid. A flat light keeps only site 0.
    for n in (6, 7):
        u = (np.arange(n) + .5)/n
        grid = np.zeros((n, n))
        grid[::2, ::2] = 4.
        points = [(i, j) for i in u[::2] for j in u[::2]]
        for limit in (3, n*n):
            select = stripefield._interior_selector(u, u, limit, multi_light=True)
            assert select(grid.ravel()) == points[:limit]
            assert select(np.zeros(n*n)) == points[:1]
            assert select(grid.ravel()) == points[:limit]


def test_stripe_metrics_find_a_ridge_between_centres_without_reweighting():
    from types import SimpleNamespace
    from loadpath import stripefield, surfacing

    # One cardinal cubic has support [22h, 26h]. All four centre lines
    # miss it and local refinement explores the flat first cell.
    h = 1./32
    knots = np.r_[np.zeros(4), np.arange(22, 27)*h, np.ones(4)]
    x, y = np.meshgrid(np.convolve(knots[1:-1], np.ones(3)/3, "valid"), [0., 1.], indexing="ij")
    z = np.zeros_like(x)
    z[4] = h**3
    surface = surfacing.Surface(np.stack((x, y, z), axis=2), 3, 1, uknots=knots)
    options = dict(n=4, angle=90., boundary=True, peak_factor=4)
    coarse = stripefield.metrics(surface, **options)
    assert coarse["fieldPeak"] == 0.
    # No strict local maximum identifies the ridge. At u=3/4 the
    # slope vanishes and the one-sided |z'''| is 3 on either side.
    assert stripefield.metrics(surface, interior_peaks=4, **options) == coarse
    full = stripefield.metrics(surface, interior_peaks="all", **options)
    np.testing.assert_allclose(full["fieldPeak"], 6., rtol=1.e-12)
    assert full["fieldPeakUV"][0] == .75
    assert all(full[k] == v for k, v in coarse.items() if k not in ("fieldPeak", "fieldPeakUV"))
    # The gap midpoint at 3/4 sees the ridge even with an odd factor
    # whose subdivisions alone would miss the strongest point.
    for factor in (3, 4):
        gap = stripefield.metrics(surface, gap_factor=factor, **options)
        assert gap["fieldPeakUV"][0] == .75
        np.testing.assert_allclose(gap["fieldPeak"], 6., rtol=1.e-12)
        assert gap == {**coarse, "fieldPeak": gap["fieldPeak"], "fieldPeakUV": gap["fieldPeakUV"]}
    measured = stripefield.metrics(surface, span_samples=np.int64(1), **options)
    grid = stripefield.InspectionGrid(surface, n=4, boundary=True, span_samples=1)
    assert grid.metrics(stripefield.Field(angles=[90.])) == [measured]
    assert abs(measured["fieldPeakUV"][0] - .75) == h/2
    # At either inner midpoint |z'|=5h²/8, z''=-h/2 and |z'''|=3.
    p = 5*h*h/8
    expected = 6/(1+p*p)**2 + 6*p*(h/2)**2/(1+p*p)**3
    np.testing.assert_allclose(measured["fieldPeak"], expected, rtol=1.e-12)
    for key in coarse.keys() - {"fieldPeak", "fieldPeakUV"}:
        assert measured[key] == coarse[key]
    # The same ridge ends on two edges. Sample the six spans in one
    # direction and the single span in the other, leaving the area alone.
    rim = stripefield.metrics(surface, boundary_span_samples=np.int64(1), **options)
    assert coarse["boundaryPeak"] == 0. and rim["boundarySamples"] == 20 + 2*(6+1)
    assert abs(rim["boundaryPeakUV"][0] - .75) == h/2 and rim["boundaryPeakUV"][1] in (0., 1.)
    np.testing.assert_allclose(rim["boundaryPeak"], expected, rtol=1.e-12)
    assert all(rim[k] == v for k, v in coarse.items() if not k.startswith("boundary"))
    # Refine between the new span probes along either parameter axis.
    swapped = surfacing.Surface(surface.poles.swapaxes(0, 1), 1, 3, vknots=knots)
    angles = [90., 0., 35., 90.]
    field = stripefield.Field(angles=angles)
    opts = dict(n=4, boundary=True, boundary_span_samples=1, boundary_peak_factor=2, boundary_peaks=3)
    for axis, patch in enumerate((surface, swapped)):
        rows = field.metrics(patch, **opts)
        assert rows == [stripefield.metrics(patch, angle=a, **opts) for a in angles]
        assert rows[0]["boundaryPeakUV"][axis] == .75
        np.testing.assert_allclose(rows[0]["boundaryPeak"], 6., rtol=1.e-12)

    for bad in (0, -1, 1.5, True, np.bool_(True)):
        with np.testing.assert_raises_regex(ValueError, "span_samples"):
            stripefield.metrics(surface, span_samples=bad)
    with np.testing.assert_raises_regex(ValueError, "native spline"):
        stripefield.metrics(SimpleNamespace(derivative=surface.derivative), span_samples=2)


def test_stripe_metrics_combine_boundary_spans_with_local_peaks_and_phase_masks():
    from types import SimpleNamespace
    from loadpath import stripefield, surfacing

    u, v = np.mgrid[0.:1.:3j, 0.:1.:3j]
    s = surfacing.Surface(np.stack((u, v, 4*(u == 1.)), axis=2), 2, 2)
    angles = [0., 90., 10., 90.]
    field = stripefield.Field(angles=angles)
    opts = dict(n=2, boundary=True, boundary_peak_factor=2, boundary_span_samples=1)
    rows = field.metrics(s, **opts)
    assert rows == [stripefield.metrics(s, angle=a, **opts) for a in angles]
    # Four new edge midpoints. At 0° one local probe is singular.
    # Other lights refine around (.25, 0), now probing .125 and .375.
    assert [r["boundarySamples"] for r in rows] == [17, 18, 18, 18]
    assert rows[2]["boundaryPeakUV"] == [.125, 0.]
    for n, factor in ((3, 1), (2, 2)):
        # Every span midpoint is already on this perimeter.
        base = dict(n=n, boundary=True, boundary_factor=factor, boundary_peak_factor=2, boundary_peaks=3)
        assert field.metrics(s, boundary_span_samples=1, **base) == field.metrics(s, **base)

    for bad in (0, -1, 1.5, True, np.bool_(True)):
        with np.testing.assert_raises_regex(ValueError, "boundary_span_samples"):
            field.metrics(s, boundary=True, boundary_span_samples=bad)
    with np.testing.assert_raises_regex(ValueError, "boundary=True"):
        field.metrics(s, boundary_span_samples=2)
    with np.testing.assert_raises_regex(ValueError, "native spline"):
        field.metrics(SimpleNamespace(derivative=s.derivative), **opts)


def test_stripe_metrics_scan_each_interior_site_once_across_lights():
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    # Quarter gaps on a 4 × 4 grid. Even one 19-site line exceeds the
    # 16-frame budget, so the scan must split in both directions.
    grid = np.r_[1:4, 4:29:2, 29:32]/32
    rng = np.random.default_rng(81)
    s = surfacing.Surface(rng.normal(size=(5, 6, 3)), 3, 2, vperiodic=True,
                          weights=rng.uniform(.5, 2., (5, 6)))
    angles = [27., 123., 27.]
    field = stripefield.Field(angles=angles)
    d = np.stack([s.derivative(grid, grid, a, b).reshape(-1, 3) for a, b in ff._DERIVS], 1)
    t, _, frame = ff._Exact.tensor(d, frame=True)
    uv = stripefield._grid_uv(grid, grid)
    direct = field._inspect(t, frame, uv=uv)
    opts = dict(n=4, peak_factor=4, interior_peaks="all")
    with patch.object(field, "_probe_frames", wraps=field._probe_frames) as probes:
        rows = field.metrics(s, **opts)
    batches = [call.args[1] for call in probes.call_args_list]
    assert max(map(len, batches)) <= 16
    centres = stripefield._grid_uv(grid[3::4], grid[3::4])
    assert sorted(map(tuple, np.vstack([centres, *batches]))) == sorted(map(tuple, uv))
    assert rows[0] == rows[2]
    for row, (peak, point, _) in zip(rows, direct):
        assert row["fieldPeakUV"] == point
        np.testing.assert_allclose(row["fieldPeak"], peak)
    # Search each light's own pair of gaps on the twice finer grid.
    # Shared windows must not introduce another light's peak.
    fine = np.r_[1:8, 8:57:2, 57:64]/64
    refined = field.metrics(s, local_peak_factor=2, **opts)
    for angle, row, result in zip(angles, rows, refined):
        i, j = grid.searchsorted(row["fieldPeakUV"])*2 + 1
        x, y = fine[max(i-2, 0):i+3], fine[max(j-2, 0):j+3]
        d = np.stack([s.derivative(x, y, a, b).reshape(-1, 3) for a, b in ff._DERIVS], 1)
        t, _, frame = ff._Exact.tensor(d, frame=True)
        light = stripefield.Field(angles=[angle])
        (peak, point, _), = light._inspect(t, frame, uv=stripefield._grid_uv(x, y))
        assert result["fieldPeakUV"] == point
        np.testing.assert_allclose(result["fieldPeak"], peak, rtol=1.e-12)

    for factor in (2, 4):
        base = field.metrics(s, 4, boundary=True, boundary_factor=factor)
        result = field.metrics(s, boundary=True, boundary_factor=factor, **opts)
        for old, new, row in zip(base, result, rows):
            assert new == dict(old, fieldPeak=row["fieldPeak"], fieldPeakUV=row["fieldPeakUV"])


def test_stripe_metrics_refine_each_full_grid_winner_once():
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    # z = (u-1/2)^3 (1-(v-1/2)^2) has a peak of 12 at the centre.
    # Bisecting rounded thirds would place this site just below 1/2.
    x, y = np.mgrid[0.:1.:4j, 0.:1.:3j]
    z = np.outer([-1., 1., -1., 1.], [3., 5., 3.])/32
    s = surfacing.Surface(np.stack((x, y, z), axis=2), 3, 2)
    field = stripefield.Field(angles=[90.]*4)
    opts = dict(n=2, peak_factor=3, interior_peaks="all")
    base = field.metrics(s, **opts)
    with patch.object(field, "_probe_frames", wraps=field._probe_frames) as probes:
        rows = field.metrics(s, local_peak_factor=np.int64(2), **opts)
    # 8 × 8 minus the original centres, then one shared 5 × 5 window
    # minus its nine previously inspected sites.
    uv = np.vstack([call.args[1] for call in probes.call_args_list])
    assert len(uv) == len(np.unique(uv, axis=0)) == 8**2 - 4 + 5**2 - 9
    assert rows == [stripefield.metrics(s, angle=90., local_peak_factor=2, **opts)]*4
    assert rows[0]["fieldPeakUV"] == [.5, .5]
    np.testing.assert_allclose(rows[0]["fieldPeak"], 12.)
    assert rows[0]["fieldPeak"] > base[0]["fieldPeak"]
    assert rows[0] == dict(base[0], fieldPeak=rows[0]["fieldPeak"], fieldPeakUV=[.5, .5])

    for bad in (0, -1, 1.5, True, np.bool_(True)):
        with np.testing.assert_raises_regex(ValueError, "local_peak_factor"):
            field.metrics(s, local_peak_factor=bad, **opts)
    with np.testing.assert_raises_regex(ValueError, "interior_peaks"):
        field.metrics(s, peak_factor=3, local_peak_factor=2)


def test_stripe_metrics_batch_span_probes_and_preserve_the_winner():
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    # More sites along v than a whole centre grid. Compare with one
    # unsplit tensor grid and check that lights share the same batches.
    rng = np.random.default_rng(81)
    s = surfacing.Surface(rng.normal(size=(5, 6, 3)), 3, 2, vperiodic=True,
                          weights=rng.uniform(.5, 2., (5, 6)))
    field = stripefield.Field(angles=[27., 123., 27.])
    x, y = [(s.breaks(a)[:-1, None] + np.diff(s.breaks(a))[:, None] *
             (.5 + .5*np.array([-1., 1.])/np.sqrt(2))).ravel() for a in "uv"]
    d = np.stack([s.derivative(x, y, a, b).reshape(-1, 3) for a, b in ff._DERIVS], 1)
    t, _, frame = ff._Exact.tensor(d, frame=True)
    direct = field._inspect(t, frame, uv=stripefield._grid_uv(x, y))
    coarse = field.metrics(s, n=3, boundary=True)
    with patch.object(ff._Exact, "tensor", wraps=ff._Exact.tensor) as frames:
        rows = field.metrics(s, n=3, span_samples=2)
    assert sum(len(call.args[0]) for call in frames.call_args_list) == 9 + len(x)*len(y)
    assert max(len(call.args[0]) for call in frames.call_args_list) == 9
    assert rows[0] == rows[2]
    assert direct[0][0] > coarse[0]["fieldPeak"]
    assert direct[1][0] < coarse[1]["fieldPeak"]
    for row, centre, (peak, uv, _) in zip(rows, coarse, direct):
        if peak <= centre["fieldPeak"]:
            peak, uv = centre["fieldPeak"], centre["fieldPeakUV"]
        np.testing.assert_allclose(row["fieldPeak"], peak, rtol=1.e-10)
        np.testing.assert_allclose(row["fieldPeakUV"], uv)
        assert row["fieldRms"] == centre["fieldRms"]


def test_stripe_metrics_sample_each_inset_site_once_across_lights():
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    rng = np.random.default_rng(87)
    s = surfacing.Surface(rng.normal(size=(5, 6, 3)), 3, 2, vperiodic=True,
                          weights=rng.uniform(.5, 2., (5, 6)))
    field = stripefield.Field(angles=[27., 123., 27.])
    for bad in (0, -1, 1.5, True, np.bool_(True)):
        with np.testing.assert_raises_regex(ValueError, "inset_factor"):
            field.metrics(s, n=4, inset_factor=bad)

    # Subdivide the four-centre axis by four, including the half-gaps.
    # Take the outermost rows and columns of the open grid directly.
    g = np.r_[1:4, 4:29:2, 29:32] / 32
    i, j = np.indices((len(g), len(g)))
    mask = ((i == 0) | (j == 0) | (i == len(g)-1) | (j == len(g)-1)).ravel()
    uv = stripefield._grid_uv(g, g)[mask]
    d = np.stack([s.derivative(g, g, a, b).reshape(-1, 3) for a, b in ff._DERIVS], 1)
    t, _, frame = ff._Exact.tensor(d[mask], frame=True)
    direct = field._inspect(t, frame, uv=uv)
    coarse = field.metrics(s, n=4)
    with patch.object(field, "_probe_frames", wraps=field._probe_frames) as probes:
        rows = field.metrics(s, n=4, inset_factor=np.int64(4))
    batches = [call.args[1] for call in probes.call_args_list]
    assert max(map(len, batches)) <= 4**2
    assert sorted(map(tuple, np.vstack(batches))) == sorted(map(tuple, uv))
    assert rows[0] == rows[2]
    for row, centre, (peak, point, _) in zip(rows, coarse, direct):
        assert peak > centre["fieldPeak"]
        np.testing.assert_allclose(row["fieldPeak"], peak, rtol=1.e-10)
        assert row == {**centre, "fieldPeak": row["fieldPeak"], "fieldPeakUV": point}

    # A complete search on the same grid already includes these sites.
    opts = dict(n=4, peak_factor=4, interior_peaks="all")
    with patch.object(field, "_grid_peaks", wraps=field._grid_peaks) as search:
        full = field.metrics(s, **opts)
        count = search.call_count
        assert full == field.metrics(s, inset_factor=4, **opts)
        assert search.call_count == 2*count

    # Only the second light has a stronger peak outside its local window.
    opts = dict(n=4, peak_factor=2, interior_peaks="all", local_peak_factor=2)
    local = field.metrics(s, **opts)
    combined = field.metrics(s, inset_factor=4, **opts)
    assert combined[0] == local[0] == combined[2]
    assert combined[1]["fieldPeak"] > local[1]["fieldPeak"]
    for row, dense in zip(combined, full):
        assert row["fieldPeakUV"] == dense["fieldPeakUV"]
        np.testing.assert_allclose(row["fieldPeak"], dense["fieldPeak"], rtol=1.e-10)


def test_stripe_metrics_gap_ranking_keeps_uv_order():
    from loadpath.stripefield import _gap_indices

    # A mask can leave fewer sites than requested. Exercise both sides
    # of the scan/sort crossover with ties at and above the cutoff.
    rng = np.random.default_rng(29)
    grids = [np.zeros(32), np.array([3., np.nan, 5., np.inf, 2., 3., 5., 1.])]
    grids.extend(rng.integers(0, 4, n).astype(float) for n in (1, 3, 4, 15, 16, 65))
    for power in grids:
        power.flags.writeable = False
        expected = np.argsort(-power, kind="stable")
        for limit in (2, 3, 4, 5, len(power)+1):
            np.testing.assert_array_equal(_gap_indices(power, limit), expected[:limit])


def test_stripe_metrics_refine_each_lights_strongest_gap_cells():
    from loadpath import stripefield, surfacing

    rng = np.random.default_rng(87)
    s = surfacing.Surface(rng.normal(size=(5, 6, 3)), 3, 2, vperiodic=True,
                          weights=rng.uniform(.5, 2., (5, 6)))
    angles = [27., 123., 27., 90., 147.]
    field = stripefield.Field(angles=angles)
    for key in ("gap_factor", "gap_cells"):
        for bad in (0, -1, 1.5, True, np.bool_(True)):
            with np.testing.assert_raises_regex(ValueError, key):
                field.metrics(s, n=4, **{key: bad})
    with np.testing.assert_raises_regex(ValueError, "gap_factor"):
        field.metrics(s, n=4, gap_cells=2)

    # Directly mask the open 19 × 19 grid. Each of the first two
    # lights has its stronger peak in the other's first rectangle.
    g = np.r_[1:4, 4:29:2, 29:32] / 32
    d = np.stack([s.derivative(g, g, a, b).reshape(-1, 3) for a, b in ff._DERIVS], 1)
    t, _, frame = ff._Exact.tensor(d, frame=True)
    norms = field._inspect(t, frame, uv=stripefield._grid_uv(g, g), select=lambda p, ok=None: p.copy())
    one = field.metrics(s, n=4, gap_factor=4, boundary=True)
    opts = dict(n=4, gap_factor=np.int64(4), gap_cells=np.int64(2), boundary=True)
    two = field.metrics(s, **opts)
    assert two == [stripefield.metrics(s, angle=a, **opts) for a in angles]
    assert two[0]["fieldPeak"] > one[0]["fieldPeak"] and two[1]["fieldPeak"] > one[1]["fieldPeak"]
    for power, old, row in zip(norms, one, two):
        grid = power.reshape(len(g), len(g))
        mid = grid[1::4, 1::4]
        mask = np.zeros_like(grid, dtype=bool)
        mask[1::4, 1::4] = mask[3::4, 3::4] = True
        for i, j in sorted(np.ndindex(mid.shape), key=lambda ij: -mid[ij])[:2]:
            mask[max(0, 4*i-1):4*i+4, max(0, 4*j-1):4*j+4] = True
        i, j = np.unravel_index(np.where(mask, grid, -np.inf).argmax(), grid.shape)
        np.testing.assert_allclose(row["fieldPeak"], np.sqrt(grid[i, j]), rtol=1.e-10)
        assert row == {**old, "fieldPeak": row["fieldPeak"], "fieldPeakUV": [g[i], g[j]]}


def test_stripe_metrics_share_refined_axes_without_changing_either_search():
    from types import SimpleNamespace
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    # A nonuniform rational patch with a collapsed last side. Its
    # perimeter and interior derivatives use different translations.
    x, y = np.mgrid[0.:1.:5j, 0.:1.:4j]
    poles = np.stack((x, (1-x)*y, x*x + (1-x)*y**3), axis=2)
    surface = surfacing.Surface(poles, weights=1+x*y,
                                uknots=[0.]*4 + [.3] + [1.]*4)
    field = stripefield.Field(angles=[35., 125., 80., 35.])
    calls = []
    basis = surfacing.Surface._basis

    def record(self, axis, t, d):
        calls.append((axis, d, len(t)))
        return basis(self, axis, t, d)

    for limit in (1, "all"):
        opts = dict(n=5, peak_factor=3, interior_peaks=limit)
        calls.clear()
        with patch.object(surfacing.Surface, "_basis", record):
            shared = field.metrics(surface, boundary=True, boundary_factor=3, **opts)
        # No additional basis construction per window, tile or endpoint.
        assert sorted(calls) == sorted((axis, d, n) for axis in "uv" for d in range(4) for n in (5, 19))
        for s in (surface, SimpleNamespace(derivative=surface.derivative)):
            local = field.metrics(s, **opts)
            rim = field.metrics(s, n=5, boundary=True, boundary_factor=3)
            both = shared if s is surface else field.metrics(s, boundary=True, boundary_factor=3, **opts)
            for row, centre, edge in zip(both, local, rim):
                assert row == {**edge, **centre}

    # The local windows, inset lines and rim all use the same fine axis.
    opts = dict(n=5, peak_factor=3, interior_peaks="all", local_peak_factor=2, inset_factor=6)
    calls.clear()
    with patch.object(surfacing.Surface, "_basis", record):
        shared = field.metrics(surface, boundary=True, boundary_factor=6, **opts)
    assert sorted(calls) == sorted((axis, d, n) for axis in "uv" for d in range(4) for n in (5, 19, 37))
    local = field.metrics(surface, **opts)
    rim = field.metrics(surface, n=5, boundary=True, boundary_factor=6)
    for row, centre, edge in zip(shared, local, rim):
        assert row == {**edge, **centre}


def test_stripe_metrics_batch_local_frames_without_mixing_peaks():
    from unittest.mock import patch
    from loadpath import stripefield, surfaceedit, surfacing

    # On (x, v, xv) with x=(u-1/2)^2 only some windows cross the
    # collapsed line u=1/2. Their filtered lengths differ within a batch.
    u, v = np.mgrid[0.:1.:3j, 0.:1.:3j]
    x = (u == 1.) - u + .25
    s = surfacing.Surface(np.stack((x, v, x*v), axis=2), 2, 2)
    angles = [0., 35., 90., 125., 0., 149., 70., 20.]
    field = stripefield.Field(angles=angles)
    centres = {tuple(r["fieldPeakUV"]) for r in field.metrics(s, n=16, boundary=True)}
    opts = dict(n=16, boundary=True, boundary_factor=2, peak_factor=2)
    with np.errstate(divide="raise", invalid="raise"):
        expected = [stripefield.metrics(s, angle=a, **opts) for a in angles]
        with patch.object(ff._Exact, "tensor", wraps=ff._Exact.tensor) as frames, \
                patch.object(surfaceedit, "_span_grid", wraps=surfaceedit._span_grid) as grid:
            assert field.metrics(s, **opts) == expected
    grid.assert_called_once()  # One set of stations for all windows and the rim.
    assert 1 < frames.call_count - 2 < len(centres)  # Exclude the centre grid and rim.
    # Use the grouped projections for the filtered window batches too.
    assert all(call.kwargs["packed_frame"] for call in frames.call_args_list[1:-1])
    assert expected[0]["fieldPeakUV"] == [.46875, .984375]


def test_stripe_metrics_refine_only_regular_sites_for_each_light():
    from loadpath import stripefield, surfacing

    # At u=1/2 the slope of u+(u-1/2)^3 is one. Only the first light
    # is singular there. The second sees a peak of 2 z'''/(1+z'²)².
    x, y = np.mgrid[0.:1.:4j, 0.:1.:2j]
    z = x + np.array([-1., 1., -1., 1.])[:, None]/8
    surface = surfacing.Surface(np.stack((x, y, z), axis=2), 3, 1)
    field = stripefield.Field(angles=[0., 90.])
    coarse = field.metrics(surface, n=2, boundary=True)
    with np.errstate(divide="raise", invalid="raise"):
        along, across = field.metrics(surface, n=2, peak_factor=2)
        sampled = field.metrics(surface, n=2, span_samples=1)
        assert stripefield.InspectionGrid(surface, n=2, span_samples=1).metrics(field) == sampled
        gap = field.metrics(surface, n=2, gap_factor=2, gap_cells=2)
    assert gap[0] == along
    assert gap[1]["fieldPeakUV"][0] == .5
    np.testing.assert_allclose(gap[1]["fieldPeak"], 3.)
    assert sampled[0] == along
    assert sampled[1]["fieldPeakUV"] == [.5, .5]
    np.testing.assert_allclose(sampled[1]["fieldPeak"], 3.)
    assert along["excludedArea"] == across["excludedArea"] == 0.
    assert along["fieldPeakUV"] == coarse[0]["fieldPeakUV"]
    assert along["fieldPeak"] == 0.
    assert across["fieldPeakUV"][0] == .5
    np.testing.assert_allclose(across["fieldPeak"], 3.)

    # On ((u-1/2)^2, v, 0) a new grid line collapses. The flat field
    # must retain its first centre, even when the frame would divide by zero.
    x, y = np.mgrid[0.:1.:3j, 0.:1.:2j]
    folded = surfacing.Surface(np.stack(((x == 1.) - x + .25, y, 0*x), axis=2), 2, 1)
    with np.errstate(divide="raise", invalid="raise"):
        rows = field.metrics(folded, n=2, peak_factor=2)
        assert field.metrics(folded, n=2, span_samples=1) == rows
        grid = stripefield.InspectionGrid(folded, n=2, span_samples=1, inset_factor=2)
        assert grid.metrics(field) == rows
        assert field.metrics(folded, n=2, gap_factor=3, gap_cells=9) == rows
    assert all(r["fieldPeak"] == 0. and r["fieldPeakUV"] == [.25, .25] for r in rows)


def test_stripe_metrics_skip_roundoff_at_a_fold_in_each_sampling_grid():
    from loadpath import stripefield, surfacing

    # At u=1/2 the symmetric cubic doubles back in the plane z=0.4x.
    # Evaluated tangents can retain an orthogonal roundoff residual.
    u, v = np.mgrid[0.:1.:4j, 0.:1.:2j]
    mid = (u > 0) & (u < 1)
    poles = np.stack((.25*mid, v, .1*mid), axis=2)
    for axis, degrees in enumerate(((3, 1), (1, 3))):
        for weights in (None, 1.+mid+v):
            w = None if weights is None else weights.swapaxes(0, axis)
            s = surfacing.Surface(poles.swapaxes(0, axis), *degrees, weights=w)
            for n in (2, 3):  # Fold in the local probes or in the centre grid.
                row = stripefield.metrics(s, n, boundary=True, peak_factor=2, boundary_factor=2)
                assert row["boundarySamples"] == 8*(n+1)-2
                assert row["fieldPeakUV"][axis] != .5 and row["boundaryPeakUV"][axis] != .5
                assert max(row["fieldPeak"], row["boundaryPeak"]) < 1.e-8

    # A short third component restores rank on the entire centre line.
    poles[:, :, 2] = 2.**-70*u
    s = surfacing.Surface(poles, 3, 1)
    assert stripefield.metrics(s, 2, boundary=True, boundary_factor=2)["boundarySamples"] == 24

    # Cancellation can also hide a nonzero tangent, here z'=3*2**-62.
    poles[:, :, 2] = np.array([0., 1., 2.**-60, 1.])[:, None]
    s = surfacing.Surface(poles, 3, 1)
    for n in (2, 3):
        row = stripefield.metrics(s, n, boundary=True, boundary_factor=2, peak_factor=2)
        assert row["boundarySamples"] == 8*(n+1)
        assert row["boundaryPeakUV"][0] == row["fieldPeakUV"][0] == .5


def test_stripe_metrics_recover_rational_derivatives_at_a_knot_and_seam():
    from loadpath import fairfit, stripefield, surfacing

    rng = np.random.default_rng(17)
    s = surfacing.Surface(rng.normal(size=(6, 5, 3)), 3, 2, vperiodic=True,
                          uknots=[0.]*4+[.375]*2+[1.]*4, weights=rng.uniform(.5, 2., (6, 5)))
    # Right derivatives at the double knot and the wrapped seam.
    uv = np.array([[.375, 1.], [1., .3], [.28, .75]])
    jets = np.array(list(stripefield._exact_jets(s, uv)), float)
    expected = np.stack([s.derivative(*uv.T, a, b, grid=False) for a, b in fairfit._DERIVS], axis=1)
    np.testing.assert_allclose(jets, expected, rtol=1.e-11, atol=1.e-11)


def test_stripe_metrics_preserve_phase_masks_and_area_across_a_diagonal_fold():
    from loadpath import stripefield, surfacing

    # X=(u-v)², Y=u+v. On the diagonal the two tangents coincide.
    # For z=Y² the 0° phase Hessian norm is 48Y/(1+4Y²)³.
    u, v = np.mgrid[0.:1.:3j, 0.:1.:3j]
    x = 1.*(u == 1.) - 2*u*v + (v == 1.)
    poles = np.stack((x, u+v, x+4*u*v), axis=2)
    s = surfacing.Surface(poles, 2, 2)
    with np.errstate(divide="raise", invalid="raise"):
        a, b = stripefield.Field(angles=[0., 90.]).metrics(s, 4, boundary=True, boundary_factor=2)
    u, v = np.mgrid[.125:.875:4j, .125:.875:4j]
    y = u+v
    area = 4*abs(u-v)*np.sqrt(1+4*y*y)
    rms = np.sqrt(np.average((48*y/(1+4*y*y)**3)**2, weights=area))
    np.testing.assert_allclose([a["fieldRms"], a["fieldPeak"]], [rms, 3.])
    assert sum(a["fieldPeakUV"]) == .5 and a["fieldPeakUV"][0] != a["fieldPeakUV"][1]
    assert a["boundarySamples"] == 38 and b["boundarySamples"] == 36
    np.testing.assert_allclose(b["excludedArea"], area[y == .5].sum()/area.sum())

    angles = [90., 0., 90.]
    for limit in (3, "all"):
        opts = dict(n=4, peak_factor=2, interior_peaks=limit)
        with np.errstate(divide="raise", invalid="raise"):
            many = stripefield.Field(angles=angles).metrics(s, **opts)
            assert many == [stripefield.metrics(s, angle=t, **opts) for t in angles]
        assert many[0]["excludedArea"] == b["excludedArea"]

    # Rational reparameterization of an oblique plane. The diagonal
    # remains singular. Keep the first regular centre on a true tie.
    u, v = np.mgrid[0.:1.:3j, 0.:1.:3j]
    w = np.outer([1., 2., 4.], [1., 2., 4.])
    p = np.stack((u*v, u+v, (u*v-2*(u+v))/8), axis=2)
    plane = surfacing.Surface(p, 2, 2, weights=w)
    row = stripefield.metrics(plane, 8, peak_factor=2)
    assert row["fieldPeak"] == 0. and row["fieldPeakUV"] == [.0625, .1875]
    assert stripefield.metrics(plane, 8, peak_factor=2, interior_peaks="all") == row


def test_stripe_metrics_filter_singular_boundary_sites_per_light():
    from loadpath import stripefield, surfacing

    # The unit slope on u=1 of z=u²/2 makes only the first light singular.
    x, y = np.mgrid[0.:1.:3j, 0.:1.:3j]
    surface = surfacing.Surface(np.stack((x, y, (x == 1.)/2), axis=2), 2, 2)
    along, across = stripefield.Field(angles=[0., 90.]).metrics(surface, n=4, boundary=True)
    assert along["excludedArea"] == across["excludedArea"] == 0.
    assert along["boundarySamples"] == 14 and along["boundaryPeakUV"][0] != 1.
    assert across["boundarySamples"] == 20 and across["boundaryPeakUV"][1] in (0., 1.)

    # Only the new sites at (.5, 0) and (.5, 1) have unit slope on z=u².
    parabola = surfacing.Surface(np.stack((x, y, x == 1.), axis=2), 2, 2)
    along, across = stripefield.Field(angles=[0., 90.]).metrics(
        parabola, n=2, boundary=True, boundary_factor=2)
    assert along["excludedArea"] == across["excludedArea"] == 0.
    assert along["boundarySamples"] == 22 and across["boundarySamples"] == 24

    # Shift the singular column to the first line of centres. All
    # remaining phases are constant, so the first valid sample wins.
    z = .75*x + (x == 1.)
    shifted = surfacing.Surface(np.stack((x, y, z), axis=2), 2, 2)
    row = stripefield.metrics(shifted, n=4, angle=0., boundary=True)
    assert row["excludedArea"] > 0. and row["fieldPeakUV"] == [.375, .125]

    # A quartic bump in the middle of z=u leaves the entire rim
    # singular for the first light, with regular interior samples.
    x, y = np.mgrid[0.:1.:5j, 0.:1.:5j]
    z = x.copy()
    z[2, 2] += .125
    bump = surfacing.Surface(np.stack((x, y, z), axis=2), 4, 4)
    along, across = stripefield.Field(angles=[0., 90.]).metrics(bump, n=4, boundary=True)
    assert along["boundarySamples"] == 0 and along["fieldPeak"] > 0.
    assert along["boundaryPeak"] is None and along["boundaryPeakUV"] is None
    assert across["boundarySamples"] == 20
    assert stripefield.metrics(bump, 4, 0., boundary=True, boundary_peak_factor=3) == along
    assert stripefield.metrics(bump, 4, 0., boundary=True, boundary_peak_factor=3, boundary_peaks=2) == along


def test_stripe_metrics_skip_collapsed_edges_before_constructing_a_frame():
    from loadpath import stripefield, surfacing

    x, y = np.mgrid[0.:1.:3j, 0.:1.:3j]
    # The u=0 edge of (u²,v,0) has no tangent frame.
    collapsed = surfacing.Surface(np.stack((x == 1., y, 0*x), axis=2), 2, 2)
    with np.errstate(divide="raise", invalid="raise"):
        row = stripefield.metrics(collapsed, n=4, boundary=True)
    assert row["boundarySamples"] == 14 and row["boundaryPeak"] == 0.
    assert row["boundaryPeakUV"][0] != 0.


def test_stripe_metrics_skip_a_triangular_apex_even_with_roundoff():
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    # The plane z=x/10 has no phase variation. At u=1 the entire
    # boundary maps to a point, but its computed tangent can be nonzero.
    x, y = np.mgrid[0.:1.:4j, 0.:1.:4j]
    poles = np.stack((x, (1-x)*y, .1*x), axis=2)
    field = stripefield.Field(angles=[31., 125.])
    for axis, weights in enumerate((None, 1+x*y)):
        s = surfacing.Surface(poles.swapaxes(0, axis), weights=weights)
        centre = field.metrics(s, n=4)
        rows = field.metrics(s, n=4, boundary=True, boundary_factor=8)
        for row, interior in zip(rows, centre):
            assert row["boundarySamples"] == 160 - 41
            assert row["boundaryPeakUV"][axis] != 1.
            assert row["boundaryPeak"] < 1.e-8
            assert all(row[k] == v for k, v in interior.items())

    # Keep even a very short regular side. An overridden derivative
    # also defines its own frame independently of the stored poles.
    thin = surfacing.Surface(np.stack((x, (1-x+2.**-40*x)*y, 0*x), axis=2))
    assert stripefield.metrics(thin, n=4, boundary=True)["boundarySamples"] == 20
    with patch.object(s, "derivative", wraps=thin.derivative):
        assert stripefield.metrics(s, n=4, boundary=True)["boundarySamples"] == 20

    # The periodic U seam blends several rows, including a constant one.
    p = np.stack((np.cos(1.5*np.pi*x), np.sin(1.5*np.pi*x), y), axis=2)
    p[-1, :, 2] = 0.
    ring = surfacing.Surface(p, uperiodic=True)
    assert stripefield.metrics(ring, n=4, boundary=True)["boundarySamples"] == 20


def test_stripe_metrics_distinguish_repeated_nurbs_rows_and_singular_corners():
    from loadpath import stripefield, surfacing

    x, y = np.mgrid[0.:1.:4j, 0.:1.:4j]

    def samples(poles, weights):
        s = surfacing.Surface(poles, weights=weights)
        return stripefield.metrics(s, n=4, angle=31., boundary=True, boundary_factor=8)["boundarySamples"]

    # Identical curved rows with proportional weights have zero cross
    # derivative. Moving one weight can restore it except at the corners.
    p = np.stack((x-.1*y*y, y, 0*x), axis=2)
    p[-2] = p[-1]
    w = 1+x*y
    w[-2] = 2*w[-1]
    assert samples(p, w) == 119
    w = np.ones_like(x)
    w[-2, -1] = 2.
    assert samples(p, w) == 158
    # On a line, both tangents remain parallel for any weights.
    p[-2:, :, 0] = 1.
    assert samples(p, w) == 119

    # Neither incident edge collapses, but the corner legs are parallel.
    p = np.stack((x, y, .1*y), axis=2)
    p[-1, -2], p[-2, -1] = [.875, 1., .1], [.75, 1., .1]
    assert samples(p, 1+x*y) == 159
    p[-1, -2, 1] -= 2.**-40
    assert samples(p, 1+x*y) == 160


def test_stripe_metrics_keep_a_distant_parabola_and_its_singular_column():
    from unittest.mock import patch
    from loadpath import stripefield, surfacing

    # Translating (u, v, u²) leaves all pole differences exactly representable.
    # At 0° the phase is constant on each side of the singular column.
    # At 90° differentiate 2 atan(2u) twice with respect to arc length.
    x, y = np.mgrid[0.:1.:3j, 0.:1.:3j]
    poles = np.stack((x, y, x == 1.), axis=2) + [2.**34, -2.**33, 2.**32]
    s = surfacing.Surface(poles.copy(), 2, 2)
    with patch.object(s, "_partials", wraps=s._partials) as sample:
        along, across = stripefield.Field(angles=[0., 90.]).metrics(s, n=5)
    u = (np.arange(5) + .5)/5
    length = np.sqrt(1 + 4*u*u)
    np.testing.assert_allclose(along["excludedArea"], length[2]/length.sum())
    assert along["fieldPeak"] < 1.e-12
    curvature = 48*u/length**6
    np.testing.assert_allclose(across["fieldPeak"], curvature.max())
    np.testing.assert_allclose(across["fieldRms"], np.sqrt(np.average(curvature**2, weights=length)))
    assert sample.call_count == 1
    np.testing.assert_array_equal(s.poles, poles)


def test_stripe_metrics_translate_before_weighting_a_periodic_spline():
    from types import SimpleNamespace
    from loadpath import stripefield, surfacing

    xy = [(0, 0), (2, -1), (4, 0), (5, 2), (4, 4), (2, 5), (0, 4), (-1, 2)]
    poles = np.array([[[x, y, z] for z in (0., 1.)] for x, y in xy])
    weights = np.tile([[1., 1.], [1.5, 1.5]], (4, 1))
    s = surfacing.Surface(poles, 3, 1, uperiodic=True, weights=weights)
    far = s.with_poles(poles + [2.**34, -2.**33, 2.**32])
    light = stripefield.Field(angles=[25., 57.], view=[1., 0., 2.])
    # Independent derivative calls on a local copy also exercise adapters
    # that supply only the derivative interface.
    expected = light.metrics(SimpleNamespace(derivative=s.derivative), n=13)
    for row, ref in zip(light.metrics(far, n=13), expected):
        np.testing.assert_allclose(list(row.values()), list(ref.values()), rtol=1.e-11, atol=1.e-12)


def test_stripe_metrics_keep_stationary_peaks_and_filter_singular_rows():
    from loadpath import stripefield, surfacing

    # Extrude z = (u - 1/2)^3. The phase 2 atan(3 (u - 1/2)^2)
    # is stationary at the centre, where its arclength Hessian peaks.
    x, y = np.mgrid[0.:1.:4j, 0.:1.:2j]
    z = np.broadcast_to(np.array([-1., 1., -1., 1.])[:, None] / 8, x.shape)
    surface = surfacing.Surface(np.stack((x, y, z), axis=2), 3, 1)
    row = stripefield.metrics(surface, n=5, angle=90.)
    r = 9*((np.arange(5) + .5)/5 - .5)**4
    curvature = 12*(1 - 5*r)/(1 + r)**3
    rms = np.sqrt(np.average(curvature**2, weights=np.sqrt(1 + r)))
    np.testing.assert_allclose([row["fieldPeak"], row["fieldRms"], row["spacingRms"]], [12., rms, rms])
    assert row["directionRms"] < 1e-12 and row["excludedArea"] == 0.

    # The middle row is exactly at the singular cutoff. The two valid
    # rows have perpendicular gradients and different area weights.
    eps = np.finfo(float).eps
    area = np.array([1., 2., 3.])
    g = np.array([[1., 0.], [1., 1.], [0., 1.]])
    m = np.array([1., eps, 2*eps])[:, None]
    h = m**2 * [[3., 0., 4.], [100., 0., 100.], [6., 0., 8.]]
    row = stripefield._metrics(area, g, h, m)
    np.testing.assert_allclose([row["fieldRms"], row["spacingRms"], row["directionRms"]],
                               np.sqrt([(25 + 3*100)/4, (9 + 3*64)/4, (16 + 3*36)/4]))
    assert row["fieldPeak"] == 10. and row["excludedArea"] == 1/3
    with np.testing.assert_raises_regex(ValueError, "singular"):
        stripefield._metrics(area, g, h, np.zeros_like(m))


def test_highlight_cage_linearisation_and_fit():
    import trimesh
    from loadpath import stripefield as h

    sphere = trimesh.creation.icosphere(subdivisions=2, radius=10.)
    cage, _ = box_cage(sphere, (2, 2, 2))
    field = h.Field(.75, angles=[17., 83.])
    X = ff._Exact(subd.Hierarchy(cage, 1), highlights=field)
    rng = np.random.default_rng(132)
    P = cage.V + rng.normal(0, .05, cage.V.shape)
    d = rng.normal(size=P.shape)
    r, J = X.linearise(P, "variation")
    step = 1e-5
    slope = (X.energy(P + step*d) - X.energy(P - step*d))/(2*step)
    np.testing.assert_allclose(slope, 2*r @ (J @ ff._v(d)), rtol=1e-6)
    _, _, report = ff.fair_fit(cage, sphere, sigma=.1, wavelength=3., level=1, rounds=1,
                               highlights=field, weight=0.)
    assert report["highlightStrength"] == .75 and np.isfinite(report["residual"])


def test_highlight_fit_reduces_phase_variation_on_a_rippled_scan():
    from loadpath import stripefield as h

    u, v = np.mgrid[-1.:1.:17j, -1.:1.:17j]
    P = np.stack([80*u, 50*v, 2*u**2 - v**2 + .12*np.sin(6*u)*np.cos(4*v)], axis=-1)
    from loadpath.highlight import fit
    a, b = [fit(P, axis=2, poles=(8, 8), energy=kind) for kind in ("fairfit", "angular")]
    m = h.metrics(b)
    assert m["fieldRms"] < h.metrics(a)["fieldRms"]
    np.testing.assert_allclose(m["fieldRms"], np.hypot(m["directionRms"], m["spacingRms"]))
    np.testing.assert_allclose(b.grid(17, 17)[2][:, :, :2], P[:, :, :2], atol=1e-10)
    assert b.fit["maxDeviation"] < b.fit["band"]
    for kw in (dict(strength=-1), dict(angles=[]), dict(right=[0, 0, 1])):
        with np.testing.assert_raises(ValueError):
            h.Field(**kw)
    with np.testing.assert_raises_regex(ValueError, "angular"):
        fit(P, axis=2, highlights=h.Field())


def test_highlight_extra_measurements_limit_grid_and_probe_on_a_side_panel():
    from loadpath.highlight import fit

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    P = np.stack((x, 0.*x, y), -1)
    probe = [.375, .45, 22.5, .65, 36.]
    options = dict(axis=1, poles=(7, 8), energy="angular")
    s = fit(P, peak_samples=[probe], **options)
    assert s.fit["maxDeviation"] <= .5 and s.fit["maxProbeDeviation"] <= .5
    assert np.linalg.norm(s(*probe[:2]) - probe[2:]) <= .5
    with np.testing.assert_raises_regex(ValueError, "peak_samples"):
        fit(P, peak_samples=[probe, probe[:3] + [-.65, 36.]], **options)
    with np.testing.assert_raises_regex(ValueError, "peak_samples"):
        fit(P, peak_samples=[probe[:4] + [37.]], **options)


def test_highlight_refine_preserves_point_and_rms_limits():
    from loadpath import highlight, fairfit
    from loadpath.stripefield import Field

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    points = np.stack((x, 0.*x, y), -1)
    probe = [.375, .45, 22.5, .65, 36.]
    options = dict(axis=1, poles=(7, 8), energy="angular")
    with np.testing.assert_raises_regex(ValueError, "peak_samples"):
        highlight.fit(points, refine=1, **options)
    with np.testing.assert_raises_regex(ValueError, "refine"):
        highlight.fit(points, refine=-1, peak_samples=[probe], **options)
    flat = highlight.fit(points, refine=1, peak_samples=[[0.5, 0.5, 30., 0., 40.]], **options)
    assert np.all(flat.poles[:, :, 1] == 0.)

    # An off-grid measurement displaces the fit on a curved panel.
    points[:, :, 1] = np.sin(x/10.) * np.cos(y/12.)
    probe[3] += np.sin(probe[2]/10.) * np.cos(probe[4]/12.)
    # Integrate the actual nonlinear loss.
    q, weights = np.polynomial.legendre.leggauss(3)
    nodes = [(np.arange(n)[:, None] + (1+q)/2).ravel()/n for n in (2, 3)]
    basis = highlight._matrix(options["poles"], (60., 80.), nodes)
    def loss(s):
        jet = basis @ s.poles[:, :, 1].ravel()
        r = fairfit.graph_variation(jet, highlights=Field())
        return np.kron(np.tile(weights, 2), np.tile(weights, 3)) @ np.sum(r*r, axis=1)

    initial = highlight.fit(points, peak_samples=[probe], **options)
    refined = highlight.fit(points, peak_samples=[probe], refine=2, **options)
    assert refined.fit["maxDeviation"] <= .5
    assert np.linalg.norm(refined(*probe[:2]) - probe[2:]) <= .5
    assert refined.fit["rmsDeviation"] <= initial.fit["rmsDeviation"]
    assert loss(refined) < loss(initial)


def test_comb_repair_removes_a_turn_added_by_an_off_grid_probe():
    from loadpath import classa, highlight

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    points = np.stack((x, np.sin(x/10)*np.cos(y/12), y), -1)
    probe = [.375, .45, 22.5, np.sin(2.25)*np.cos(3.) - .65, 36.]
    options = dict(axis=1, poles=(7, 8), energy="isotropic")
    soft = highlight.fit(points, **options)
    options["peak_samples"] = [probe]
    guarded = highlight.fit(points, **options)
    with np.testing.assert_raises_regex(ValueError, "positive refine"):
        highlight.fit(points, refine_loss="repair", **options)
    anchor = highlight.fit(points, refine=1, refine_loss="repair", **options)
    repaired = highlight.fit(points, refine=2, refine_loss="repair", **options)

    # Separate stations and quadrature from the internal comb and fit.
    def wiggle(s):
        check = classa.check(s.face(), target="A+", grid=65, samples=65, detail=True)
        return check["faceMetrics"][0]["wiggle"]

    assert not wiggle(soft) and wiggle(guarded)
    nodes, weights = highlight._quadrature(options["poles"], 6)
    basis = highlight._matrix(options["poles"], (60., 80.), nodes)
    def losses(s):
        jet = basis @ s.poles[:, :, 1].ravel()
        return (np.sum((weights * ff.graph_variation(jet))**2),
                np.sum((weights * highlight._isotropic(jet, 100.))**2))

    for s in (anchor, repaired):
        assert s.fit["repairStatus"] == "accepted" and not wiggle(s)
        assert s.fit["rmsDeviation"] <= guarded.fit["rmsDeviation"]
        assert s.fit["maxDeviation"] <= .5 and np.linalg.norm(s(*probe[:2]) - probe[2:]) <= .5
        assert losses(s)[0] < losses(guarded)[0]
    assert losses(repaired)[1] < losses(anchor)[1]


def test_comb_repair_polish_does_not_restore_a_turn_between_fixed_stations():
    from loadpath import classa, highlight

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    points = np.stack((x, np.sin(x/10)*np.cos(y/9), y), -1)
    probe = [.375, .45, 22.5, .65 + np.sin(2.25)*np.cos(4.), 36.]
    opts = dict(axis=1, poles=(7, 8), peak_samples=[probe], refine_loss="repair")
    initial = highlight.fit(points, refine=1, **opts)
    polished = highlight.fit(points, refine=2, **opts)
    # The combined loss used to restore a third turn on the default
    # comb even though the 12, 36, 72 and 143 station checks all passed.
    for s in (initial, polished):
        assert s.fit["repairStatus"] == "accepted"
        metrics, = classa.face_metrics(s.face())
        assert not metrics["wiggle"]
        assert np.linalg.norm(s(*probe[:2]) - probe[2:]) <= .5


def test_comb_repair_polish_checks_visible_bumps_even_with_one_turn():
    from unittest.mock import patch
    from loadpath import classa, highlight, surfacing

    # Scale the near-edge bump from test_classa. At the smaller scales
    # only the nested grid sees the return lobe clearly.
    z = np.array([-5.47, -4.312, -4.085, -3.642, -3.793, -5.566,
                  -9.532, -15.27, -20.864, -27.52, -35.578, -43.606])
    x, y = np.mgrid[0.:800.:12j, 0.:60.:6j]

    def face(scale):
        height = np.broadcast_to(scale*z[:, None], x.shape)
        return surfacing.Surface(np.stack((x, y, height), -1), 5, 5).face()

    small, sublimit, visible, larger = map(face, (.3, .6, .9, 1.))
    coarse, = classa.face_metrics(visible)
    fine, = classa.face_metrics(visible, grid=143)
    assert coarse["extrema"] == fine["extrema"] == 1
    assert coarse["bump"]["deg"] < classa.KINK_DEG <= fine["bump"]["deg"]
    screen = highlight._repair_screen(sublimit)
    assert highlight._repair_screen(small)(sublimit, 143)
    assert screen(visible) and not screen(visible, 143)
    assert not highlight._repair_screen(visible)(larger, 143)
    assert highlight._repair_screen(larger)(visible, 143)
    # After a successful retry, polishing may keep or reduce the
    # nested peak. Both bumps here are below the visibility limit.
    protected = highlight._repair_screen(small, protect_retry=True)
    assert protected(sublimit) and not protected(sublimit, 143)
    assert protected(small, 143)
    assert highlight._repair_screen(sublimit, protect_retry=True)(small, 143)

    # Seed both readings of an accepted retry. Each new trial still
    # needs a full reading, including a tie on the protected grid.
    peaks = {None: classa.face_metrics(small)[0]["bump"]["deg"]}
    assert screen(small, 143, record=peaks)
    assert peaks[143] == classa.face_metrics(small, grid=143)[0]["bump"]["deg"]
    seeded = highlight._repair_screen(small, protect_retry=True, peaks=peaks)
    with patch.object(classa, "face_metrics", wraps=classa.face_metrics) as read:
        assert seeded(sublimit) and not seeded(sublimit, 143)
        assert seeded(small, 143)
        assert read.call_count == 3


def test_comb_repair_stops_on_a_repeated_visible_bump_only():
    from unittest.mock import patch
    from loadpath import classa, highlight, surfacing

    x, y = np.meshgrid(800*surfacing._greville(12, 5), 60*surfacing._greville(6, 5), indexing="ij")

    def face(height, transpose=False):
        z = np.zeros_like(x)
        z[6] = height
        net = np.stack((x, y, z), -1)
        return surfacing.Surface(net.swapaxes(0, 1) if transpose else net, 5, 5).face()

    clean, visible = face(2.2), face(2.3)
    # The extra lobe crosses the limit only on the second refinement.
    report, = classa.face_metrics(visible)
    assert report["grid"] == 113 and report["bump"]["deg"] >= classa.KINK_DEG
    screen = highlight._repair_screen(clean)
    assert not screen(visible) and screen(clean)
    assert highlight._repair_screen(visible)(visible)
    if not hasattr(classa._regular_comb_grid, "py_func"):
        return
    with patch.object(classa, "face_metrics", wraps=classa.face_metrics) as full:
        assert not screen(visible) and not screen(face(2.3, transpose=True))
        full.assert_not_called()
        assert screen(clean)
        full.assert_called_once()

    # A visible fine grid does not license skipping the adaptive
    # trigger on the preceding grid. An unresolved strip also defers.
    original = classa._worst_bump

    def missing_lobe(k, *args):
        return (0., 0, 0) if len(k) == 57 else original(k, *args)

    with patch.object(classa, "_worst_bump", missing_lobe):
        assert not classa._visible_panel_bump(visible)
        assert screen(visible)
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 1):
        assert not classa._visible_panel_bump(visible)


def _comb_repair_scan():
    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    points = np.stack((x, .4*np.sin(x/6)*np.cos(y/9), y), -1)
    samples = np.array([[0., 0., 0., 0., 0.], [0., 1., 0., 0., 80.],
                        [1., 0., 60., 0., 0.], [1., 1., 60., 0., 80.],
                        [.375, .45, 22.5, .65 + .4*np.sin(3.75)*np.cos(4.), 36.]])
    triangles = [[0, 1, 2], [1, 2, 3]]
    opts = dict(axis=1, poles=(7, 8), peak_samples=samples, peak_triangles=triangles, triangle_precision=.0001)
    return points, samples, triangles, opts


def test_comb_repair_smooths_only_the_affected_directions():
    from loadpath import highlight

    # Assemble the two physical third derivatives directly on an unequal grid.
    poles, lengths = (7, 8), (60., 80.)
    nodes, weights = highlight._quadrature(poles, 3)
    dense = highlight._matrix(poles, lengths, nodes)
    tensor = highlight._TensorBasis(poles, lengths, nodes, None)
    c, delta = np.random.default_rng(162).normal(size=(2, np.prod(poles)))
    for coverage in ([0., .5], [.25, 1.]):
        J = np.vstack([np.sqrt(w) * weights * dense[:, i] for w, i in zip(coverage, (5, 8))])
        expected = J.T @ J
        for basis in (dense, tensor):
            H, g = highlight._smooth_sections(basis, basis @ c, delta, weights, coverage)
            np.testing.assert_allclose(H, expected, rtol=0, atol=1e-13 * abs(expected).max())
            rhs = expected @ (delta - c)
            np.testing.assert_allclose(g, rhs, rtol=0, atol=1e-13 * abs(rhs).max())


def test_comb_repair_two_derivatives_match_full_jet_on_both_axis_orders():
    from loadpath import highlight

    rng = np.random.default_rng(811)
    for poles in ((7, 9), (9, 7)):
        nodes, weights = highlight._quadrature(poles, 6)
        transforms = [np.linalg.qr(rng.normal(size=(n, n)))[0] for n in poles]
        basis = highlight._TensorBasis(poles, (58., 83.), nodes, transforms)
        c, delta = rng.normal(size=(2, np.prod(poles)))
        jet = basis @ c
        weights *= np.sqrt(1 + np.sum(jet[:, :2]**2, axis=1, keepdims=True))
        for coverage in ([1., 0.], [.25, .75]):
            def directional(values):
                return values[:, [5, 8]] * (weights * np.sqrt(coverage))

            expected = highlight._normal_equations(basis, directional, jet, delta, directional(jet).ravel())
            actual = highlight._smooth_sections(basis, jet, delta, weights, coverage)
            for reduced, full in zip(actual, expected):
                np.testing.assert_array_equal(reduced, full)


def test_comb_repair_integrates_bending_across_quintic_sections():
    from loadpath import highlight

    # The last Bernstein pole gives u^5 v^5. Its third u derivative
    # is 60 u^2 v^5. Integrate its square on the unit square.
    c = np.zeros(36)
    c[-1] = 1.
    nodes, weights = highlight._quadrature((6, 6), 6)
    basis = highlight._TensorBasis((6, 6), (1., 1.), nodes, None)
    H, _ = highlight._smooth_sections(basis, basis @ c, c, weights, [1., 0.])
    np.testing.assert_allclose(c @ H @ c / np.sum(weights**2), 60**2 / (5*11), rtol=1e-13)


def test_comb_repair_resolves_new_sections_and_keeps_original_descent_check():
    from unittest.mock import patch
    from loadpath import classa, highlight, paneltrim

    points, _, _, opts = _comb_repair_scan()
    metrics, penalty = classa.face_metrics, highlight._bracket_penalty
    grids = []

    def visible(face, grid=None):
        m, = metrics(face, grid=grid)
        if not grids:
            m["bump"]["deg"] = classa.KINK_DEG
        grids.append(grid)
        return [m]

    def additional(*args, augment=False, **kwargs):
        rows, angles = penalty(*args, **kwargs)
        if augment:
            # Simulate agreement on one extra transverse section.
            kwargs["coverage"][0] += 2 / len(args[2][1])
            return np.vstack((rows, rows)), np.tile(angles, 2)
        return rows, angles

    with patch.object(classa, "face_metrics", visible), \
            patch.object(highlight, "_bracket_penalty", additional), \
            patch.object(highlight, "_smooth_sections", wraps=highlight._smooth_sections) as smooth, \
            patch.object(paneltrim, "_regular_trim", wraps=paneltrim._regular_trim) as regular, \
            patch.object(highlight, "_refine", wraps=highlight._refine) as solve:
        highlight.fit(points, refine_loss="repair", refine=3, **opts)
        first, ordinary, extra = solve.call_args_list
        spans = np.prod(np.subtract(opts["poles"], 5))
        assert [len(call.args[3].weights) for call in (first, ordinary, extra)] == [9*spans, 9*spans, 36*spans]
        # Recover the surface area of a unit projected cell from the
        # starting tangents. Only the new sections use it before squaring.
        for solve_call, terms, order in zip((ordinary, extra), smooth.call_args_list, (3, 6), strict=True):
            net = solve_call.args[0]
            nodes, weights = highlight._quadrature(net.shape, order)
            dx, dz = (highlight._matrix(net.shape, (60., 80.), nodes) @ net.ravel())[:, :2].T
            one, zero = np.ones_like(dx), np.zeros_like(dx)
            normal = np.cross(np.c_[one, dx, zero], np.c_[zero, dz, one])
            area = np.linalg.norm(normal, axis=1, keepdims=True)
            factor = area if solve_call is extra else np.sqrt(area)
            np.testing.assert_allclose(terms.args[3], weights * factor, rtol=1e-13, atol=0)
            coverage = solve_call.kwargs["turn_penalty"][1]
            if solve_call is ordinary:
                np.testing.assert_array_equal(terms.args[4], coverage)
            else:
                # Remove the component of the other tangent parallel to
                # the walk. Its remaining length is the physical width.
                u, v = np.c_[one, dx, zero], np.c_[zero, dz, one]
                widths = []
                for walk, cross in ((u, v), (v, u)):
                    along = (walk * cross).sum(axis=1) / (walk * walk).sum(axis=1)
                    widths.append(np.linalg.norm(cross - along[:, None] * walk, axis=1))
                expected = np.column_stack(widths)**2 * coverage
                np.testing.assert_allclose(terms.args[4], expected, rtol=1e-13, atol=0)
        # Even a passing comb cannot admit a rise on the original rule.
        regular.return_value = True
        start = extra.args[0]
        assert extra.kwargs["screen"](np.zeros_like(start))
        assert not extra.kwargs["screen"](2*start)


def test_comb_repair_retries_a_visible_bump_within_the_step_budget():
    from unittest.mock import patch
    from loadpath import classa, highlight, panelerror

    # Exercise a non-Z height axis. Force just the first bump reading
    # to the limit, keeping the actual turn walks, solve and certificate.
    points, samples, triangles, opts = _comb_repair_scan()
    first = highlight.fit(points, refine_loss="repair", refine=1, **opts)
    metrics = classa.face_metrics

    def trial(reject=(), budget=2):
        calls = []

        def read(face, grid=None):
            m, = metrics(face, grid=grid)
            if not calls:
                m["bump"]["deg"] = classa.KINK_DEG
            elif grid in reject:
                m["wiggle"] = True
                m["extrema"] = m["extremaLimit"] + 1
            calls.append(grid)
            return [m]

        with patch.object(classa, "face_metrics", read), \
                patch.object(highlight, "_smooth_sections", wraps=highlight._smooth_sections) as smooth, \
                patch.object(highlight, "_refine", wraps=highlight._refine) as solve:
            s = highlight.fit(points, refine_loss="repair", refine=budget, **opts)
        assert solve.call_count == budget and solve.call_args.kwargs["turn_penalty"] is not None
        if budget == 3:
            # The bracketed retry compares against the ordinary retry's
            # measured peak without grading that same face a second time.
            assert calls == [None, None, 143, None, 143]
        # Recover the actual area per unit of XZ projection from the
        # two tangents of the starting graph, before the retry moves it.
        start = solve.call_args.args[0]
        nodes, weights = highlight._quadrature(start.shape, 3)
        dx, dz = (highlight._matrix(start.shape, (60., 80.), nodes) @ start.ravel())[:, :2].T
        ones, zeros = np.ones_like(dx), np.zeros_like(dx)
        normal = np.cross(np.c_[ones, dx, zeros], np.c_[zeros, dz, ones])
        area = np.linalg.norm(normal, axis=1, keepdims=True)
        assert smooth.call_count == budget - 1
        for call in smooth.call_args_list:
            np.testing.assert_allclose(call.args[3]**2, weights**2 * area, rtol=1e-13, atol=0)
        return s

    retried = trial()
    assert not np.array_equal(retried.poles, first.poles)
    assert not metrics(retried.face())[0]["wiggle"]
    peak = panelerror.triangle_peak(retried.face(), samples[:4, 2:], triangles, samples[:4, :2], .00005)
    assert retried.fit["trianglePeak"] == peak and peak["upper"] <= .5
    for grid in (None, 143):
        kept = trial([grid])
        np.testing.assert_array_equal(kept.poles, first.poles)
        assert kept.fit["trianglePeak"] == first.fit["trianglePeak"]

    # Supply a second set of legs to exercise the third solve. On this
    # scan it raises the nested peak while still staying below one degree.
    # Roll back to the ordinary retry, including its triangle certificate.
    penalty = highlight._bracket_penalty

    def repeated(*args, augment=False, **kwargs):
        rows, angles = penalty(*args, **kwargs)
        if augment:
            return np.vstack((rows, rows)), np.tile(angles, 2)
        return rows, angles

    with patch.object(highlight, "_bracket_penalty", repeated):
        kept = trial(budget=3)
    np.testing.assert_array_equal(kept.poles, retried.poles)
    assert kept.fit["trianglePeak"] == peak


def test_comb_repair_keeps_the_certificate_of_the_last_accepted_net():
    from unittest.mock import patch
    from loadpath import highlight, panelerror

    points, samples, triangles, opts = _comb_repair_scan()
    original = highlight.fit(points, **opts)
    opts.update(refine_loss="repair", refine=2)
    result = highlight.fit(points, **opts)
    assert result.fit["repairStatus"] == "accepted"
    peak = panelerror.triangle_peak(result.face(), samples[:4, 2:], triangles, samples[:4, :2], .00005)
    assert result.fit["trianglePeak"] == peak and peak["upper"] <= .5
    assert peak != original.fit["trianglePeak"]
    for regular, status in [(True, "skipped"), (False, "fallback")]:
        with patch("loadpath.paneltrim._regular_trim", return_value=regular):
            kept = highlight.fit(points, **opts)
        assert kept.fit["repairStatus"] == status
        np.testing.assert_array_equal(kept.poles, original.poles)
        assert kept.fit["trianglePeak"] == original.fit["trianglePeak"]

    # Exhausting the triangle check on the combined loss keeps the
    # first step and its certificate.
    first = highlight.fit(points, **dict(opts, refine=1))
    evaluate = panelerror._triangle_peak
    last = None

    def limited(*args):
        nonlocal last
        if last == first.fit["trianglePeak"]:
            raise ValueError("triangle peak refinement exceeded the working set")
        last = evaluate(*args)
        return last

    assert result.fit["trianglePeak"] != first.fit["trianglePeak"]
    # Reject only the final dense check, after certification.
    def accept_default_only(face, grid=None):
        return grid is None

    with patch.object(highlight, "_repair_screen", return_value=accept_default_only):
        kept = highlight.fit(points, **opts)
    np.testing.assert_array_equal(kept.poles, first.poles)
    assert kept.fit["trianglePeak"] == first.fit["trianglePeak"]

    # Two later steps clear the default screen but fail the dense one.
    # The earlier polish still has its own valid triangle certificate.
    rejected = []

    def accept_earlier(face, grid=None):
        if grid is None:
            return True
        trial = panelerror.triangle_peak(face, samples[:4, 2:], triangles, samples[:4, :2], .00005)
        if trial == peak:
            return True
        rejected.append(trial)
        return False

    with patch.object(highlight, "_repair_screen", return_value=accept_earlier):
        kept = highlight.fit(points, **dict(opts, refine=4))
    assert len(rejected) == 2 and rejected[0] != rejected[1]
    np.testing.assert_array_equal(kept.poles, result.poles)
    assert kept.fit["trianglePeak"] == peak

    with patch.object(panelerror, "_triangle_peak", limited):
        kept = highlight.fit(points, **opts)
    assert kept.fit["repairStatus"] == "accepted"
    np.testing.assert_array_equal(kept.poles, first.poles)
    assert kept.fit["trianglePeak"] == first.fit["trianglePeak"]


def test_quartic_refinement_limits_local_variation_and_screens_turns():
    from unittest.mock import patch
    from loadpath import highlight, stripefield

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    points = np.stack((x, np.sin(x/10)*np.cos(y/12), y), -1)
    probe = [.375, .45, 22.5, .65 + np.sin(2.25)*np.cos(3.), 36.]
    options = dict(axis=1, poles=(7, 8), peak_samples=[probe])
    with np.testing.assert_raises_regex(ValueError, "refine_loss"):
        highlight.fit(points, energy="angular", refine_loss="quartic", **options)
    with np.testing.assert_raises_regex(ValueError, "refine_loss"):
        highlight.fit(points, refine=1, refine_loss="quartic", **options)

    # A separate midpoint grid and the full surface tensor, in the
    # panel's local frame. Integrate the fourth power with area once.
    u = (np.arange(57) + .5)/57
    def measure(s, field):
        d = np.stack([s.derivative(u, u, a, b).reshape(-1, 3)[:, [0, 2, 1]]
                      for a, b in ff._DERIVS], axis=1)
        area = np.linalg.norm(np.cross(d[:, 0], d[:, 1]), axis=1)
        r = ff.variation_residual(d, highlights=field)
        square = np.sum(r*r, axis=1) / area
        return np.array([np.mean(square**2 * area), square.max()])

    for energy, field in (("fairfit", None), ("angular", stripefield.Field())):
        start = highlight.fit(points, energy=energy, **options)
        result = highlight.fit(points, energy=energy, refine=2, refine_loss="quartic", **options)
        assert result.fit["maxDeviation"] <= .5 and result.fit["maxProbeDeviation"] <= .5
        assert result.fit["rmsDeviation"] <= start.fit["rmsDeviation"]
        assert np.all(measure(result, field) < measure(start, field))
    # Failed comb checks must leave the last guarded net intact.
    with patch("loadpath.paneltrim._regular_trim", return_value=False) as screen:
        kept = highlight.fit(points, energy="angular", refine=1, refine_loss="quartic", **options)
    assert screen.call_count > 1
    np.testing.assert_array_equal(kept.poles, start.poles)


def test_sixth_sampler_keys_real_coordinates_and_respects_the_byte_limit():
    from unittest.mock import patch
    from loadpath import highlight, stripefield, surfacing

    class CustomField(stripefield.Field):
        pass

    rng = np.random.default_rng(703)
    basis = rng.normal(size=(12, 9, 3))
    field = stripefield.Field()
    for lights, limit, hits in ((None, 4096, 1), (field, 4096, 1),
                                (CustomField(), 4096, 0), (field, 1, 0)):
        c = rng.normal(size=3)
        sample = highlight._sixth_sampler(basis, lights)
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", limit), \
                patch.object(highlight, "_variation", wraps=highlight._variation) as evaluate:
            sample(c)
            sample(c.copy())
            assert evaluate.call_count == 2 - hits
            c[0] = np.nextafter(c[0], np.inf)
            jet, powered, square = sample(c)
            assert evaluate.call_count == 3 - hits
        r, expected = highlight._variation(basis @ c, lights)
        np.testing.assert_array_equal(jet, basis @ c)
        np.testing.assert_array_equal(square, expected)
        np.testing.assert_array_equal(powered, r * expected)


def test_sextic_peak_check_includes_edges_without_changing_quadrature():
    from loadpath import highlight

    nodes, weights = highlight._quadrature((7, 8), 9)
    closed, padded = highlight._quadrature((7, 8), 9, boundary=True)
    for t, full in zip(nodes, closed):
        np.testing.assert_array_equal(full, np.r_[0., t, 1.])
    expected = np.pad(weights.reshape(len(nodes[0]), len(nodes[1])), 1)
    np.testing.assert_array_equal(padded.reshape(expected.shape), expected)


def test_sextic_refinement_reduces_concentration_or_keeps_quartic_bound():
    from loadpath import highlight, panelerror, stripefield

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    points = np.stack((x, np.sin(x/10)*np.cos(y/12), y), -1)
    probe = [.375, .45, 22.5, .65 + np.sin(2.25)*np.cos(3.), 36.]
    samples = np.vstack((np.dstack((x/60, y/80, points)).reshape(-1, 5), probe))
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1, None, None]
    triangles = (i + [[0, 15, 16], [16, 1, 0]]).reshape(-1, 3)
    options = dict(axis=1, poles=(7, 8), peak_samples=samples,
                   peak_triangles=triangles, triangle_precision=.0001)
    with np.testing.assert_raises_regex(ValueError, "at least two"):
        highlight.fit(points, energy="angular", refine_loss="sextic", refine=1, **options)
    with np.testing.assert_raises_regex(ValueError, "angular or fairfit"):
        highlight.fit(points, refine_loss="sextic", refine=2, **options)

    # Evaluate the combined norm at independent cell centres in the
    # local viewing frame, including the actual surface area element.
    def measure(s, field):
        t = (np.arange(88) + .5)/88
        d = np.stack([s.derivative(t, t, a, b).reshape(-1, 3)[:, [0, 2, 1]]
                      for a, b in ff._DERIVS], axis=1)
        area = np.linalg.norm(np.cross(d[:, 0], d[:, 1]), axis=1)
        r = ff.variation_residual(d, highlights=field)
        square = np.sum(r*r, axis=1) / area
        return np.array([np.mean(square**3 * area), square.max()])

    for energy, field in (("fairfit", None), ("angular", stripefield.Field())):
        first = highlight.fit(points, energy=energy, refine_loss="quartic", refine=1, **options)
        result = highlight.fit(points, energy=energy, refine_loss="sextic", refine=2, **options)
        assert result.fit["refineLoss"] == "sextic"
        assert np.all(measure(result, field) < measure(first, field))
        assert result.fit["rmsDeviation"] <= first.fit["rmsDeviation"]
        assert result.fit["maxDeviation"] <= .5 and result.fit["maxProbeDeviation"] <= .5
        peak = panelerror.triangle_peak(result.face(), samples[:-1, 2:], triangles, samples[:-1, :2], .00005)
        assert result.fit["trianglePeak"] == peak and peak["upper"] <= .5

    # Starting from two quartic rounds instead, the sixth-power trial
    # sharpens the sampled peak. Its triangle bound must be discarded too.
    start = highlight.fit(points, energy="angular", refine_loss="quartic", refine=2, **options)
    kept = highlight.fit(points, energy="angular", refine_loss="sextic", refine=4, **options)
    np.testing.assert_array_equal(kept.poles, start.poles)
    assert kept.fit["trianglePeak"] == start.fit["trianglePeak"]


def test_rim_quadrature_integrates_tilted_edges_and_preserves_area_rows():
    from loadpath import highlight, stripefield

    poles, order = (7, 9), 9
    axes, weights = highlight._quadrature(poles, order, boundary=True)
    u, v = np.meshgrid(*axes, indexing="ij")
    rim = highlight._rim_rule(poles, order)
    field = stripefield.Field(angles=[13., 56.], view=[1., -2., 3.])

    # Prescribe local jets with a common tilt and zero second derivatives.
    # Scaling the third derivatives by (1 + u) scales the energy by (1 + u)^6.
    unit = np.array([[3., -4., 0., 0., 0., 1., -.5, .3, .8]])
    jet = np.repeat(unit, u.size, axis=0)
    jet[:, 5:] *= 1 + u.reshape(-1, 1)
    norm = highlight._variation(unit, field)[1].item()
    result = highlight._weighted_sixth(jet, field, weights, rim)
    density = (np.sum(result**2, axis=1) / norm**3).reshape(u.shape)
    integral = (2**7 - 1) / 7
    # There are two spans along u and four along v. A clamped quintic
    # end blends across 1/6 of a span in the transverse direction.
    for side in (0, -1):
        np.testing.assert_allclose(density[1:-1, side].sum(), 4*integral*np.sqrt(10)/3, rtol=1e-12)
        value = (1 + axes[0][side])**6
        np.testing.assert_allclose(density[side, 1:-1].sum(), 8*value*np.sqrt(17)/3, rtol=1e-12)
    np.testing.assert_array_equal(density[np.ix_([0, -1], [0, -1])], 0.)
    interior = weights[:, 0] > 0
    area = highlight._sextic(jet, field) * weights
    np.testing.assert_array_equal(result[interior], area[interior])

    # Independently differentiate arc length and the unweighted residual
    # together by perturbing both slopes on every side.
    direction = np.zeros_like(jet)
    direction[:, :2] = [.4, .7]

    def loss(z):
        return highlight._weighted_sixth(z, field, weights, rim)

    step = 1.e-5
    reference = (loss(jet + step*direction) - loss(jet - step*direction)) / (2*step)
    np.testing.assert_allclose(loss(jet + 1.e-30j*direction).imag*1.e30, reference, rtol=1.e-7, atol=1.e-12)


def test_rim_refinement_selects_edges_and_keeps_interior_and_triangle_guards():
    from loadpath import highlight, panelerror, stripefield

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1, None, None]
    triangles = (i + [[0, 15, 16], [16, 1, 0]]).reshape(-1, 3)

    def compare(z):
        points = np.stack((x, z, y), -1)
        samples = np.dstack((x/60, y/80, points)).reshape(-1, 5)
        opts = dict(axis=1, poles=(7, 8), peak_samples=samples, energy="angular",
                    peak_triangles=triangles, triangle_precision=.0001)
        start = highlight.fit(points, refine_loss="quartic", refine=2, **opts)
        staged = highlight.fit(points, refine_loss="sextic", refine=4, **opts)
        result = highlight.fit(points, refine_loss="rim", refine=4, **opts)
        assert result.fit["rmsDeviation"] <= start.fit["rmsDeviation"]
        assert result.fit["maxDeviation"] <= .5 and result.fit["maxProbeDeviation"] <= .5
        check = panelerror.triangle_peak(result.face(), samples[:, 2:], triangles, samples[:, :2], .00005)
        assert result.fit["trianglePeak"] == check and check["upper"] <= .5
        return start, staged, result

    start, staged, result = compare(1.5*np.exp(-y/17)*np.sin(x/13))
    assert result.fit["rimStatus"] == "accepted"

    # Use separate midpoint samples and the full tensor in local XYZ.
    def measure(s):
        def sample(u, v):
            d = np.stack([s.derivative(u, v, a, b).reshape(-1, 3)[:, [0, 2, 1]]
                          for a, b in ff._DERIVS], axis=1)
            area = np.linalg.norm(np.cross(d[:, 0], d[:, 1]), axis=1)
            r = ff.variation_residual(d, highlights=stripefield.Field())
            return np.sum(r*r, axis=1)/area, area

        t = (np.arange(88) + .5)/88
        square, area = sample(t, t)
        edge = max(sample(u, v)[0].max() for k in ([0.], [1.]) for u, v in [(k, t), (t, k)])
        return np.mean(square**3 * area), max(square.max(), edge), edge

    energy, peak, edge = measure(result)
    old_energy, old_peak, _ = measure(start)
    assert energy < old_energy and peak < old_peak
    assert edge < measure(staged)[2]
    # A maximum inside the scan takes the regular sextic path.
    _, staged, result = compare(3*np.sin(x/25)*np.exp(-y/19))
    assert result.fit["rimStatus"] == "interior"
    np.testing.assert_array_equal(result.poles, staged.poles)
    # If the edge trial fails a guard, keep the matching quartic certificate.
    start, _, result = compare(np.sin(x/10)*np.cos(y/12))
    assert result.fit["rimStatus"] == "fallback"
    np.testing.assert_array_equal(result.poles, start.poles)
    assert result.fit["trianglePeak"] == start.fit["trianglePeak"]


def _focus_window(x, y, z):
    points = np.stack((x, z, y), -1)
    samples = np.dstack((x/60, y/80, points)).reshape(-1, 5)
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1, None, None]
    triangles = (i + [[0, 15, 16], [16, 1, 0]]).reshape(-1, 3)
    return dict(points=points, axis=1, poles=(8, 9), energy="angular", peak_samples=samples,
                peak_triangles=triangles, triangle_precision=.0001)


def _focus_measures(s, *, bottom_edge=False):
    from loadpath import stripefield

    # Independent area midpoints plus a closed peak scan through
    # corners and knot lines. Evaluate the full tensor in local XYZ.
    def field(u, v):
        d = np.stack([s.derivative(u, v, a, b).reshape(-1, 3)[:, [0, 2, 1]]
                      for a, b in ff._DERIVS], axis=1)
        area = np.linalg.norm(np.cross(d[:, 0], d[:, 1]), axis=1)
        r = ff.variation_residual(d, highlights=stripefield.Field())
        return np.sum(r*r, axis=1)/area, area

    t = (np.arange(88) + .5)/88
    square, area = field(t, t)
    if bottom_edge:
        closed, _ = field(np.linspace(0., 1., 4001), [0.])
    else:
        closed, _ = field(np.unique(np.r_[t, s.uknots]), np.unique(np.r_[t, s.vknots]))
    return np.mean(square**3 * area), closed.max()


def test_bracketing_catches_a_crown_ripple_before_midpoint_subdivision():
    from unittest.mock import patch
    from loadpath import classa, paneltrim, surfacing

    # A shallow two-cycle ripple across a 100 mm parabolic crown.
    # The ordinary walk misses the dip until the next subdivision.
    t = surfacing._greville(12, 5)
    h = 10*(t-.5)**2 + .0217*np.cos(4.16*np.pi*(t-.5))
    z = np.linalg.solve(surfacing.basis(12, 5, False, t), h)
    x, y = np.meshgrid(100*t, 100*t, indexing="ij")
    poles = np.stack((x, y, np.broadcast_to(z[:, None], x.shape)), axis=-1)
    face = surfacing.Surface(poles, 5, 5).face()
    assert paneltrim._regular_trim(face, nested_comb=True)
    assert not paneltrim._regular_trim(face, nested_comb=True, bracket_turns=True)
    assert classa.face_metrics(face, 143)[0]["extrema"] == 1
    assert classa.face_metrics(face, 285)[0]["extrema"] == 3

    # Repeat the rejected trial, then flatten it. Only the density is
    # reused. Bracketing stays on the finest grid even when it runs first.
    evaluator = classa._face_eval(face)
    def screen(trial, expected):
        with patch.object(classa, "_comb_metrics", wraps=classa._comb_metrics) as check:
            ok = paneltrim._regular_trim(trial, nested_comb=True, evaluator=evaluator, bracket_turns=True)
        assert [(c.args[1], c.kwargs["bracket_turns"]) for c in check.call_args_list] == [
            (n, n == 143) for n in expected]
        return ok

    assert not screen(face, [12, 36, 72, 143])
    assert not screen(face, [143])
    poles[:, :, 2] = 0.
    flat = surfacing.Surface(poles, 5, 5).face()
    evaluator.origin[2] = 0.
    evaluator.A[:, :, 2] = 0.
    assert screen(flat, [143, 12, 36, 72])
    assert screen(flat, [12, 36, 72, 143])


def test_comb_screen_accepts_a_native_plane_evaluator():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Pln
    from loadpath import classa, paneltrim

    plane = BRepBuilderAPI_MakeFace(gp_Pln(), 0., 5., 0., 4.).Face()
    assert paneltrim._regular_trim(plane, evaluator=classa._face_eval(plane))


def test_focus_comb_trials_match_fresh_faces_as_the_height_net_changes():
    from unittest.mock import patch
    from loadpath import classa, highlight, paneltrim

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    opts = _focus_window(x, y, 1.5*np.exp(-y/17)*np.sin(x/13))
    regular = paneltrim._regular_trim
    trials = []

    def compare(face, *, nested_comb, evaluator, bracket_turns):
        assert bracket_turns
        fresh = classa._face_eval(face)
        np.testing.assert_array_equal(evaluator.origin, fresh.origin)
        np.testing.assert_array_equal(evaluator.A, fresh.A)
        trials.append((evaluator, fresh.A))
        accepted = regular(face, nested_comb=nested_comb, evaluator=evaluator, bracket_turns=bracket_turns)
        assert accepted == regular(face, nested_comb=nested_comb, bracket_turns=bracket_turns)
        return accepted

    with patch.object(paneltrim, "_regular_trim", compare):
        highlight.fit(**opts, refine_loss="focus", refine=6, focus_steps=2, focus_interior=True)
    assert len({id(e) for e, _ in trials}) == 1
    assert any(not np.array_equal(net, trials[0][1]) for _, net in trials[1:])


def test_focus_step_requires_a_second_improvement_and_preserves_rim_fallback():
    from loadpath import highlight, panelerror

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]

    def compare(z, status):
        opts = _focus_window(x, y, z)
        samples, triangles = opts["peak_samples"], opts["peak_triangles"]
        rim = highlight.fit(refine_loss="rim", refine=4, **opts)
        result = highlight.fit(refine_loss="focus", refine=5, **opts)
        assert result.fit["focusStatus"] == status
        assert result.fit["focusAttempts"] == int(status != "skipped")
        assert result.fit["focusAccepted"] == int(status == "accepted")
        assert result.fit["rimStatus"] == rim.fit["rimStatus"] == "accepted"
        if status != "accepted":
            np.testing.assert_array_equal(result.poles, rim.poles)
            assert result.fit["trianglePeak"] == rim.fit["trianglePeak"]
        assert result.fit["rmsDeviation"] <= rim.fit["rmsDeviation"]
        assert result.fit["maxDeviation"] <= .5 and result.fit["maxProbeDeviation"] <= .5
        check = panelerror.triangle_peak(result.face(), samples[:, 2:], triangles, samples[:, :2], .00005)
        assert result.fit["trianglePeak"] == check and check["upper"] <= .5
        return rim, result

    with np.testing.assert_raises_regex(ValueError, "at least three"):
        highlight.fit(np.stack((x, y, x), -1), 2, energy="angular", refine=2,
                      refine_loss="focus", peak_samples=np.zeros((1, 5)))
    rim, result = compare(3*np.exp(-((x-30)/15)**2-y/27), "accepted")
    assert not np.array_equal(rim.poles, result.poles)
    corners = [0., 1.]
    np.testing.assert_array_equal(result(corners, corners), rim(corners, corners))
    for a, b in ff._DERIVS:
        np.testing.assert_array_equal(result.derivative(corners, corners, a, b),
                                      rim.derivative(corners, corners, a, b))
    energy, peak = _focus_measures(result)
    old_energy, old_peak = _focus_measures(rim)
    assert energy < old_energy and peak < old_peak
    compare(3*(y/80)**4, "fallback")
    # The rim stage already moved the maximum into the interior.
    compare(1.5*np.exp(-y/17)*np.sin(x/13), "skipped")


def test_edge_energy_focus_concentrates_a_step_and_keeps_the_last_certificate():
    from loadpath import highlight, panelerror

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    opts = _focus_window(x, y, 3*np.exp(-((x-30)/15)**2-y/27))
    for loss, flag in (("rim", True), ("focus", 1)):
        with np.testing.assert_raises_regex(ValueError, "focus_edge_energy"):
            highlight.fit(**opts, refine=5, refine_loss=loss, focus_edge_energy=flag)

    rim = highlight.fit(**opts, refine=4, refine_loss="rim")
    ordinary = highlight.fit(**opts, refine=5, refine_loss="focus")
    opts.update(refine_loss="focus", focus_edge_energy=True)
    result = highlight.fit(**opts, refine=5)
    assert result.fit["focusAccepted"] == 1
    assert result.fit["rmsDeviation"] <= rim.fit["rmsDeviation"]
    assert result.fit["maxDeviation"] <= .5 and result.fit["maxProbeDeviation"] <= .5
    energy, peak = _focus_measures(result)
    for other in (rim, ordinary):
        old_energy, old_peak = _focus_measures(other)
        assert energy < old_energy and peak < old_peak
    for a, b in ((0, 0), *ff._DERIVS):
        np.testing.assert_array_equal(result.derivative([0., 1.], [0., 1.], a, b),
                                      rim.derivative([0., 1.], [0., 1.], a, b))

    # A second concentration does not improve this edge. Roll back both
    # the control net and the bound measured over the source triangles.
    second = highlight.fit(**opts, refine=6, focus_steps=2)
    assert (second.fit["focusAttempts"], second.fit["focusAccepted"]) == (2, 1)
    np.testing.assert_array_equal(second.poles, result.poles)
    samples = opts["peak_samples"]
    check = panelerror.triangle_peak(result.face(), samples[:, 2:], opts["peak_triangles"], samples[:, :2], .00005)
    assert second.fit["trianglePeak"] == result.fit["trianglePeak"] == check and check["upper"] <= .5


def test_mixed_start_reuses_only_the_first_matching_projection():
    from unittest.mock import patch
    from loadpath import fairfit, highlight, stripefield, surfacing

    class CustomField(stripefield.Field):
        pass

    rng = np.random.default_rng(381)
    c = rng.normal(size=3)
    other = c.copy()
    other[0] = np.nextafter(c[0], np.inf)
    for order, balanced in ((6, False), (9, False), (9, True)):
        _, weights = highlight._quadrature((6, 7), order, boundary=order == 9)
        rim = highlight._rim_rule((6, 7), order) if order == 9 else None
        basis = rng.normal(size=(len(weights), 9, len(c)))
        for field in (None, stripefield.Field(angles=[0., 39., 90.])):
            loss, evaluate = highlight._mixed_start(basis, c, field, weights, rim=rim, balance_rim=balanced)
            expected = loss(basis @ c)
            with patch.object(fairfit, "graph_variation", wraps=fairfit.graph_variation) as graph:
                jet, values = evaluate(c.copy())
                assert graph.call_count == 0
                np.testing.assert_array_equal(jet, basis @ c)
                assert values.tobytes() == expected.tobytes()
                evaluate(c)
                assert graph.call_count == 1

            # A different first point discards the seed, even if a later
            # line search returns to the projected net.
            loss, evaluate = highlight._mixed_start(basis, c, field, weights, rim=rim, balance_rim=balanced)
            with patch.object(fairfit, "graph_variation", wraps=fairfit.graph_variation) as graph:
                changed, _ = evaluate(other)
                evaluate(c)
                assert graph.call_count == 2
                np.testing.assert_array_equal(changed, basis @ other)

    assert highlight._mixed_start(basis, c, CustomField(), weights, rim=rim)[1] is None
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 1):
        assert highlight._mixed_start(basis, c, None, weights, rim=rim)[1] is None
    assert highlight._mixed_start(basis, np.zeros_like(c), None, weights, rim=rim) == (None, None)


def test_mixed_refinement_freezes_the_projected_peak_across_rounds():
    from unittest.mock import patch
    from loadpath import highlight

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    opts = _focus_window(x, y, 3*np.exp(-((x-30)/18)**2-y/27))
    equations = highlight._normal_equations
    peaks, weights = [], []

    def record(basis, loss, jet, delta, r):
        if loss.power == 4:
            if not peaks:
                # The peak and initial residual share this projection.
                assert sum(np.array_equal(call.args[0], jet) for call in graph.call_args_list) == 1
            peaks.append(highlight._variation(jet, loss.field)[1].max())
            weights.append(loss.quadratic_weight)
        return equations(basis, loss, jet, delta, r)

    with patch.object(highlight, "_normal_equations", record), \
            patch.object(highlight.fairfit, "graph_variation", wraps=highlight.fairfit.graph_variation) as graph:
        highlight.fit(**opts, refine=2, refine_loss="mixed")
    assert len(peaks) == 2 and peaks[0] != peaks[1]
    assert weights == [peaks[0], peaks[0]]


def test_mixed_refinement_balances_peak_and_rms_on_a_crowned_scan():
    from loadpath import highlight, panelerror, stripefield, surfacing

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    crown = .5*(1-((x-30)/30)**2)*(1-((y-40)/40)**2)
    opts = _focus_window(x, y, crown + 3*np.exp(-((x-30)/18)**2-y/27))
    with np.testing.assert_raises_regex(ValueError, "mixed"):
        highlight.fit(**opts, refine_loss="mixed")
    field = stripefield.Field(angles=(np.arange(32)+.5)*180/32)

    def stripes(s):
        panel = surfacing.Surface(s.poles[:, :, [0, 2, 1]], 5, 5)
        lights = field.metrics(panel, n=88, boundary=True)
        return (sum(m["fieldRms"]**2 for m in lights),
                max(max(m["fieldPeak"], m["boundaryPeak"]) for m in lights))

    for energy in ("angular", "fairfit"):
        opts["energy"] = energy
        guarded = highlight.fit(**opts)
        quadratic, mixed, quartic = [highlight.fit(**opts, refine=1, refine_loss=loss)
                                     for loss in ("quadratic", "mixed", "quartic")]
        rms, peak = stripes(mixed)
        assert peak < stripes(quadratic)[1] and rms < stripes(quartic)[0]
        assert mixed.fit["refineLoss"] == "mixed"
        assert mixed.fit["rmsDeviation"] <= guarded.fit["rmsDeviation"]
        assert max(mixed.fit["maxProbeDeviation"], mixed.fit["maxDeviation"]) <= .5
        samples = opts["peak_samples"]
        check = panelerror.triangle_peak(mixed.face(), samples[:, 2:], opts["peak_triangles"],
                                         samples[:, :2], .00005)
        assert mixed.fit["trianglePeak"] == check and check["upper"] <= .5


def test_mixed_rim_matches_separate_face_and_line_integrals_and_complex_steps():
    from loadpath import highlight as h, stripefield

    poles, order = (6, 7), 3
    axes, weights = h._quadrature(poles, order, boundary=True)
    rim = h._rim_rule(poles, order)
    grid = np.arange(len(weights)).reshape(tuple(map(len, axes)))
    q = np.polynomial.legendre.leggauss(order)[1]
    u, v = [np.tile(q, n-5) for n in poles]
    jet = np.random.default_rng(817).normal(scale=.4, size=(grid.size, 9))
    jet[grid[1:3, 1]] = 0.
    jet[grid[2, 1], :2] = [2., -3.]  # Tilted plane, nonzero face derivative.
    jet[grid[1, 0]] = 0.             # Zero rim derivative.
    jet[grid[0, 2], :2] = [1., 0.]   # Singular reflection for a 0° strip.
    jet[grid[2, -1], :2] = [-5., 7.]
    scale = 1.7  # Frozen before evaluating any trial jets.

    def reference(z, field):
        # Use the general surface tensor, removing its area factor first.
        D = np.zeros((*z.shape, 3), dtype=z.dtype)
        D[:, 0, 0] = D[:, 1, 1] = 1.
        D[:, :, 2] = z
        area = np.sqrt(1 + np.sum(z[:, :2]**2, axis=1))
        local = ff.variation_residual(D, weights=1/area, highlights=field)
        square = np.sum(local*local, axis=1)
        factor = np.zeros(grid.size, dtype=z.dtype)
        face = grid[1:-1, 1:-1]
        factor[face] = scale * np.sqrt(np.outer(u, v) * area[face])
        # Each clamped quintic end spans 1/6 of a transverse span of width 2.
        for side in (0, -1):
            for axis, rows, rule in [(0, grid[1:-1, side], u), (1, grid[side, 1:-1], v)]:
                speed = np.sqrt(1 + z[rows, axis]**2)
                factor[rows] = square[rows] * np.sqrt(rule * speed / 3)
        return local * factor[:, None]

    for field in (None, stripefield.Field(angles=[0., 90.]),
                  stripefield.Field(.7, [13., 49., 155.], [1., -2., 3.], [2., 1., 1.])):
        loss = h._GraphLoss(field, weights, 6, rim, area_scale=scale)
        np.testing.assert_allclose(loss(jet), reference(jet, field), rtol=1e-12, atol=1e-13)
        expected = np.stack([reference(jet + 1e-30j*d, field).imag * 1e30 for d in np.eye(9)], axis=2)
        actual = h._partials(loss, jet)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
        assert np.all(np.any(actual[grid[1:3, 1]] != 0, axis=(1, 2)))
        np.testing.assert_array_equal(actual[grid[1, 0]], 0.)

    # With only z_xxx = 2, s = 4 everywhere. The 2 × 4 face has
    # area 8 and perimeter 12 with transverse width 1/3.
    jet[:] = 0.
    jet[:, 5] = 2.
    loss = h._GraphLoss(None, weights, 6, rim, area_scale=scale)
    np.testing.assert_allclose(np.sum(loss(jet)**2), 8*scale**2*4 + 12*4**3/3, rtol=1e-13)


def test_mixed_rim_applies_the_power_correction_only_on_padded_rows():
    from unittest.mock import patch
    from loadpath import highlight as h, stripefield

    poles, order = (7, 9), 9
    axes, weights = h._quadrature(poles, order, boundary=True)
    rim = h._rim_rule(poles, order)
    boundary = np.zeros(tuple(map(len, axes)), dtype=bool)
    boundary[[0, -1], :] = boundary[:, [0, -1]] = True
    rows = np.flatnonzero(boundary)
    field = stripefield.Field(angles=[7., 41., 117.], view=[1., -2., 3.])
    scale = 1.7
    mixed = h._GraphLoss(field, weights, 6, rim, area_scale=scale)
    # Reference both powers on the full grid before selecting by site.
    face = h._GraphLoss(field, np.full_like(weights, scale))
    sixth = h._GraphLoss(field, weights, 6, rim)
    jet = np.random.default_rng(647).normal(size=(len(weights), 9))
    jet[rows[1]] = 0.
    jet[rows[-2], :2] = [-4., 8.]
    jet.flags.writeable = False
    slopes = []
    perturbations = [np.asfortranarray(jet + 1e-30j*d) for d in np.eye(9)[:2]]
    for z in [jet, *perturbations]:
        expected = face(z) * weights
        expected[rows] = sixth(z)[rows]
        if np.iscomplexobj(z):
            slopes.append(expected.imag * 1e30)  # Apply weights before undoing the step.
        with patch.object(h, "_local_square", wraps=h._local_square) as square:
            np.testing.assert_array_equal(mixed(z), expected)
        square.assert_called_once()
        np.testing.assert_array_equal(square.call_args.args[0], z[rows])

    # The two slope columns and seven fixed-slope columns use different
    # paths. Changing the layout of the edge slice can alter the latter.
    expected = h._partials(face, jet) * weights[:, :, None]
    expected[rows] = h._partials(sixth, jet)[rows]
    expected[:, :, :2] = np.stack(slopes, axis=-1)
    with patch.object(mixed, "_power_partials", wraps=mixed._power_partials) as correction:
        actual = h._partials(mixed, jet)
    np.testing.assert_array_equal(actual, expected)
    # All four corner weights vanish. Check signed zeros there too.
    corners = np.setdiff1d(rows, rim[0])
    np.testing.assert_array_equal(np.signbit(actual[corners]), np.signbit(expected[corners]))
    correction.assert_called_once()
    np.testing.assert_array_equal(correction.call_args.args[0], jet[rows])


def test_mixed_rim_freezes_the_projected_peak_and_preserves_the_band():
    from unittest.mock import patch
    from loadpath import highlight, panelerror, stripefield, surfacing

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    crown = .5*(1-((x-30)/30)**2)*(1-((y-40)/40)**2)
    opts = _focus_window(x, y, crown + 3*np.exp(-((x-30)/18)**2-y/27))
    with np.testing.assert_raises_regex(ValueError, "mixed_rim"):
        highlight.fit(**opts, refine_loss="mixed_rim")
    field = stripefield.Field(angles=(np.arange(16)+.5)*180/16)

    def peak(s):
        panel = surfacing.Surface(s.poles[:, :, [0, 2, 1]], 5, 5)
        return max(m["fieldPeak"] for m in field.metrics(panel, n=88))

    equations = highlight._normal_equations

    def record(basis, loss, jet, delta, r):
        if loss.power == 6:
            if not peaks:
                assert sum(np.array_equal(call.args[0], jet) for call in graph.call_args_list) == 1
            peaks.append(highlight._variation(jet, loss.field)[1].max())
            scales.append(loss.area_scale)
        return equations(basis, loss, jet, delta, r)

    for energy in ("angular", "fairfit"):
        opts["energy"] = energy
        guarded = highlight.fit(**opts)
        peaks, scales = [], []
        with patch.object(highlight, "_normal_equations", record), \
                patch.object(highlight.fairfit, "graph_variation", wraps=highlight.fairfit.graph_variation) as graph:
            result = highlight.fit(**opts, refine=2, refine_loss="mixed_rim")
        assert len(peaks) == 2 and peaks[0] != peaks[1]
        assert scales == [peaks[0], peaks[0]]
        assert peak(result) < peak(guarded)
        assert result.fit["refineLoss"] == "mixed_rim"
        assert result.fit["rmsDeviation"] <= guarded.fit["rmsDeviation"]
        assert max(result.fit["maxProbeDeviation"], result.fit["maxDeviation"]) <= .5
        samples = opts["peak_samples"]
        check = panelerror.triangle_peak(result.face(), samples[:, 2:], opts["peak_triangles"],
                                         samples[:, :2], .00005)
        assert result.fit["trianglePeak"] == check and check["upper"] <= .5


def test_balanced_mixed_rim_adds_the_face_sixth_power_with_fixed_scale():
    from loadpath import highlight as h, stripefield

    poles = (6, 7)
    _, weights = h._quadrature(poles, 9, boundary=True)
    rim = h._rim_rule(poles, 9)
    jet = np.random.default_rng(819).normal(scale=.4, size=(len(weights), 9))
    face = np.flatnonzero(weights[:, 0] > 0)[0]
    edge = rim[0][0]
    jet[face, 2:] = jet[edge, 2:] = 0.
    jet[rim[0][1], :2] = [1., 0.]  # Singular reflection for the 0° strip.
    k = 1.7
    for field in (None, stripefield.Field(angles=[0., 37., 90.])):
        loss = h._GraphLoss(field, weights, 6, rim, quadratic_weight=k)
        ordinary = h._GraphLoss(field, weights, 6, rim, area_scale=np.sqrt(k))
        face_only = h._GraphLoss(field, weights, 6)
        np.testing.assert_allclose(loss(jet)**2, ordinary(jet)**2 + face_only(jet)**2, rtol=1e-12)
        expected = np.stack([loss(jet + 1e-30j*d).imag * 1e30 for d in np.eye(9)], axis=2)
        actual = h._partials(loss, jet)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
        assert np.any(actual[face] != 0)
        np.testing.assert_array_equal(actual[edge], 0.)


def test_mixed_rim_screen_keeps_arc_weights_and_replays_close_calls():
    from unittest.mock import patch
    from loadpath import highlight as h, stripefield

    class CustomField(stripefield.Field):
        pass

    rng = np.random.default_rng(327)
    poles = (6, 8)
    lights = stripefield.Field(angles=[0., 17., 17., 54., 129., 154.], view=[1., -2., 3.])
    for power, order in ((4, 6), (6, 9)):
        _, weights = h._quadrature(poles, order, boundary=True)
        rim = h._rim_rule(poles, order)
        rows = weights[:, 0] == 0
        jet = np.asfortranarray(rng.normal(size=(len(rows), 9)))
        jet[rows, 0] *= 8.
        for field in (None, lights, lights._compressed()):
            loss = h._GraphLoss(field, weights, power, rim, quadratic_weight=1.7)
            trial = loss(jet)
            # Bracket the replay threshold with the same full-grid integral.
            previous = trial.ravel() * (1 - np.sqrt(np.finfo(float).eps))
            assert loss._rim_screen(previous, trial * .25) is None
            for invalid in (np.nan, np.inf):
                assert loss._rim_screen(previous, np.full_like(trial, invalid)) is None
            with np.errstate(under="raise"):
                assert loss._rim_screen(previous, trial) is None
            screen = loss._rim_screen(previous, trial)
            with patch.object(ff, "graph_variation", wraps=ff.graph_variation) as graph:
                assert screen(jet)
                np.testing.assert_array_equal(graph.call_args.args[0], jet[rows])
            assert not screen(np.zeros_like(jet))
            # Even a small positive change must go to the full comparison.
            close = trial.ravel() * (1 - 1.e-10)
            assert not loss._rim_screen(close, trial)(jet)
            assert not loss.decreases_on_face_and_rim(trial, close.reshape(trial.shape))

        custom = h._GraphLoss(CustomField(), weights, power, rim, quadratic_weight=1.7)
        assert custom._rim_screen(previous, trial) is None


def test_mixed_rim_screen_skips_full_trials_on_a_stalled_crown():
    from unittest.mock import patch
    from loadpath import highlight as h

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    crown = .5*(1-((x-30)/30)**2)*(1-((y-40)/40)**2)
    opts = _focus_window(x, y, crown + 3*np.exp(-((x-30)/18)**2-y/27))
    opts.update(refine_loss="mixed_rim", balance_rim=True, refine=2)
    _, weights = h._quadrature(opts["poles"], 9, boundary=True)

    def run():
        with patch.object(ff, "graph_variation", wraps=ff.graph_variation) as graph:
            surface = h.fit(**opts)
        calls = [len(c.args[0]) for c in graph.call_args_list if np.isrealobj(c.args[0])]
        return surface, calls

    with patch.object(h._GraphLoss, "_rim_screen", return_value=None):
        full, baseline = run()
    screened, calls = run()
    assert calls.count(np.count_nonzero(weights == 0)) > 0
    assert calls.count(len(weights)) < baseline.count(len(weights))
    np.testing.assert_array_equal(screened.poles, full.poles)
    assert screened.fit == full.fit


def test_balanced_mixed_face_and_rim_gradients_in_solve_coordinates():
    from loadpath import highlight as h, stripefield

    rng = np.random.default_rng(101)
    poles = (6, 7)
    transforms = [rng.normal(size=(n, n)) for n in poles]
    for power, order in ((4, 6), (6, 9)):
        nodes, weights = h._quadrature(poles, order, boundary=True)
        basis = h._TensorBasis(poles, (4., 7.), nodes, transforms)
        jet = basis @ rng.normal(0., .01, 42)
        rim = h._rim_rule(poles, order)
        loss = h._GraphLoss(stripefield.Field(), weights, power, rim, quadratic_weight=1.7)
        energies, gradients = loss.face_and_rim_gradients(basis, jet, loss(jet).ravel())

        def integrals(values):
            return np.array([np.sum(values[rows]**2) for rows in (weights[:, 0] > 0, rim[0])])

        np.testing.assert_allclose(energies, integrals(loss(jet)), rtol=1e-13)
        for direction in rng.normal(size=(3, 42)):
            trial = loss(jet + 1e-30j*(basis @ direction))
            np.testing.assert_allclose(2*gradients @ direction, integrals(trial).imag*1e30, rtol=1e-11)


def test_balanced_mixed_rim_recovers_a_stalled_round_and_preserves_the_incumbent():
    from unittest.mock import patch
    from loadpath import highlight as h, stripefield

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    crown = .5*(1-((x-30)/30)**2)*(1-((y-40)/40)**2)
    opts = _focus_window(x, y, crown + 3*np.exp(-((x-30)/18)**2-y/27))
    start = h.fit(**opts)
    opts.update(refine_loss="mixed_rim", balance_rim=True)
    first = h.fit(**opts, refine=1)
    # Every halving of the second proposal raises the rim integral.
    with patch.object(h, "_slope_mix", return_value=0.) as mix:
        stalled = h.fit(**opts, refine=2)
    assert mix.called and mix.call_args.args[0][1] > 0
    np.testing.assert_array_equal(stalled.poles, first.poles)
    assert stalled.fit["trianglePeak"] == first.fit["trianglePeak"]

    second = h.fit(**opts, refine=2)
    nodes, weights = h._quadrature(opts["poles"], 9, boundary=True)
    basis = h._TensorBasis(opts["poles"], (60., 80.), nodes, None)
    rim = h._rim_rule(opts["poles"], 9)
    loss, _ = h._mixed_start(basis, start.poles[:, :, 1].ravel(), stripefield.Field(),
                             weights, rim=rim, balance_rim=True)

    def integrals(surface):
        values = loss(basis @ surface.poles[:, :, 1].ravel())
        return np.array([np.sum(values[rows]**2) for rows in (weights[:, 0] > 0, rim[0])])

    assert np.all(integrals(second) < integrals(first))
    assert second.fit["rmsDeviation"] <= start.fit["rmsDeviation"]
    assert second.fit["trianglePeak"]["upper"] <= .5


def test_balanced_mixed_rim_targets_both_peaks_and_keeps_the_certificate_on_rejection():
    from unittest.mock import patch
    from loadpath import highlight, panelerror, stripefield, surfacing

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    crown = .5*(1-((x-30)/30)**2)*(1-((y-40)/40)**2)
    opts = _focus_window(x, y, crown + 3*np.exp(-((x-30)/18)**2-y/27))
    field = stripefield.Field(angles=(np.arange(16)+.5)*180/16)

    def peaks(s):
        panel = surfacing.Surface(s.poles[:, :, [0, 2, 1]], 5, 5)
        lights = field.metrics(panel, n=88, boundary=True)
        return np.array([max(m[key] for m in lights) for key in ("fieldPeak", "boundaryPeak")])

    for energy in ("angular", "fairfit"):
        opts["energy"] = energy
        projected = highlight.fit(**opts)
        ordinary = highlight.fit(**opts, refine_loss="mixed_rim", refine=2)
        balanced = highlight.fit(**opts, refine_loss="mixed_rim", refine=2, balance_rim=True)
        assert "rimStatus" not in ordinary.fit and balanced.fit["rimStatus"] == "accepted"
        assert np.all(peaks(balanced) < peaks(ordinary))
        assert balanced.fit["rmsDeviation"] <= projected.fit["rmsDeviation"]
        assert max(balanced.fit["maxProbeDeviation"], balanced.fit["maxDeviation"]) <= .5
        samples = opts["peak_samples"]
        check = panelerror.triangle_peak(balanced.face(), samples[:, 2:], opts["peak_triangles"],
                                         samples[:, :2], .00005)
        assert balanced.fit["trianglePeak"] == check and check["upper"] <= .5

    with patch.object(highlight._GraphLoss, "decreases_on_face_and_rim", return_value=False):
        kept = highlight.fit(**opts, refine_loss="mixed_rim", refine=1, balance_rim=True)
    assert kept.fit["rimStatus"] == "fallback"
    np.testing.assert_array_equal(kept.poles, projected.poles)
    assert kept.fit["trianglePeak"] == projected.fit["trianglePeak"]


def test_mixed_adaptive_rim_weights_follow_arc_length_and_both_integrals_must_fall():
    from loadpath import highlight, stripefield

    poles = (6, 7)
    _, weights = highlight._quadrature(poles, 6, boundary=True)
    rim = highlight._rim_rule(poles, 6)
    rows, tangent, w = rim
    field = stripefield.Field(angles=[17., 92.])
    jet = np.random.default_rng(372).normal(size=(len(weights), 9))
    _, square = highlight._variation(jet, field)
    k = square[weights > 0].max()
    loss = highlight._GraphLoss(field, weights, 4, rim, quadratic_weight=k)
    result = loss(jet)
    speed = np.hypot(1., jet[rows, tangent])
    density = (square**2 + k*square)[rows, 0]
    np.testing.assert_allclose(np.sum(result[rows]**2, axis=1), w**2 * speed * density)
    expected = np.stack([loss(jet + 1e-30j*d).imag * 1e30 for d in np.eye(9)], axis=2)
    np.testing.assert_allclose(highlight._partials(loss, jet), expected, rtol=1e-11, atol=1e-12)

    assert loss.decreases_on_face_and_rim(.5*result, result)
    for part in (rows, weights[:, 0] > 0):
        # The total falls, but one integral stays unchanged.
        trial = .5*result
        trial[part] = result[part]
        assert np.sum(trial**2) < np.sum(result**2)
        assert not loss.decreases_on_face_and_rim(trial, result)


def test_mixed_adaptive_rim_selects_edge_peaks_and_keeps_the_triangle_bound():
    from unittest.mock import patch
    from loadpath import highlight, panelerror, stripefield, surfacing

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    field = stripefield.Field(angles=(np.arange(32)+.5)*180/32)

    def peak(s):
        panel = surfacing.Surface(s.poles[:, :, [0, 2, 1]], 5, 5)
        lights = field.metrics(panel, n=88, boundary=True)
        return max(max(m["fieldPeak"], m["boundaryPeak"]) for m in lights)

    opts = _focus_window(x, y, 1.5*np.exp(-y/17)*np.sin(x/13))
    for energy in ("angular", "fairfit"):
        opts["energy"] = energy
        projected = highlight.fit(**opts)
        mixed = highlight.fit(**opts, refine_loss="mixed", refine=2)
        balanced = highlight.fit(**opts, refine_loss="mixed", refine=2, balance_rim=True)
        assert "rimStatus" not in mixed.fit and balanced.fit["rimStatus"] == "accepted"
        assert peak(balanced) < peak(mixed)
        assert balanced.fit["rmsDeviation"] <= projected.fit["rmsDeviation"]
        assert max(balanced.fit["maxProbeDeviation"], balanced.fit["maxDeviation"]) <= .5
        samples = opts["peak_samples"]
        check = panelerror.triangle_peak(balanced.face(), samples[:, 2:], opts["peak_triangles"],
                                         samples[:, :2], .00005)
        assert balanced.fit["trianglePeak"] == check and check["upper"] <= .5

    # No joint descent leaves the projected net and its certificate intact.
    with patch.object(highlight._GraphLoss, "decreases_on_face_and_rim", return_value=False):
        kept = highlight.fit(**opts, refine_loss="mixed", refine=1, balance_rim=True)
    assert kept.fit["rimStatus"] == "fallback"
    np.testing.assert_array_equal(kept.poles, projected.poles)
    assert kept.fit["trianglePeak"] == projected.fit["trianglePeak"]

    opts = _focus_window(x, y, np.sin(x/10)*np.cos(y/12))
    mixed = highlight.fit(**opts, refine_loss="mixed", refine=2)
    interior = highlight.fit(**opts, refine_loss="mixed", refine=2, balance_rim=True)
    assert interior.fit["rimStatus"] == "interior"
    np.testing.assert_array_equal(interior.poles, mixed.poles)
    assert interior.fit["trianglePeak"] == mixed.fit["trianglePeak"]


def test_balanced_rim_reduces_stripe_variation_on_a_crowned_scan():
    from loadpath import highlight, panelerror, stripefield, surfacing

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    crown = .5*(1-((x-30)/30)**2)*(1-((y-40)/40)**2)
    opts = _focus_window(x, y, crown + 3*np.exp(-((x-30)/18)**2-y/27))
    for loss, flag in [("sextic", True), ("focus", 1)]:
        with np.testing.assert_raises_regex(ValueError, "balance_rim"):
            highlight.fit(**opts, refine=4, refine_loss=loss, balance_rim=flag)
    rim = highlight.fit(**opts, refine=4, refine_loss="rim", balance_rim=True)
    opts.update(refine=7, refine_loss="focus", focus_steps=3, focus_interior=True, focus_edge_energy=True)
    original = highlight.fit(**opts)
    balanced = highlight.fit(**opts, balance_rim=True)
    assert balanced.fit["rmsDeviation"] <= rim.fit["rmsDeviation"]
    for a, b in ((0, 0), *ff._DERIVS):
        np.testing.assert_array_equal(balanced.derivative([0., 1.], [0., 1.], a, b),
                                      rim.derivative([0., 1.], [0., 1.], a, b))

    def stripes(s):
        # Rotate the height axis to Z for an independent lighting sweep.
        panel = surfacing.Surface(s.poles[:, :, [0, 2, 1]], 5, 5)
        field = stripefield.Field(angles=(np.arange(32)+.5)*180/32)
        lights = field.metrics(panel, n=88)
        return sum(m["fieldRms"]**2 for m in lights), max(m["fieldPeak"] for m in lights)

    assert all(a < b for a, b in zip(stripes(balanced), stripes(original)))
    samples = opts["peak_samples"]
    check = panelerror.triangle_peak(balanced.face(), samples[:, 2:], opts["peak_triangles"],
                                     samples[:, :2], .00005)
    assert balanced.fit["trianglePeak"] == check and check["upper"] <= .5


def test_focus_shortens_a_repeated_edge_step_on_a_crowned_scan():
    from unittest.mock import patch
    from loadpath import highlight, panelerror, surfacing

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    crown = .5*(1-((x-30)/30)**2)*(1-((y-40)/40)**2)
    opts = _focus_window(x, y, crown + 3*np.exp(-((x-25)/12)**2-y/18))
    opts.update(refine_loss="focus", focus_edge_energy=True)
    prior = highlight.fit(**opts, refine=6, focus_steps=2)
    refine = highlight._refine
    steps = []

    def record(*args, **kwargs):
        heights = refine(*args, **kwargs)
        if kwargs.get("hold_corners"):
            steps.append(heights)
        return heights

    with patch.object(highlight, "_refine", record):
        result = highlight.fit(**opts, refine=7, focus_steps=3)
    assert len(steps) == result.fit["focusAttempts"] == result.fit["focusAccepted"] == 3
    # The third full step lowers the peak but costs area. The shorter
    # step must improve both on an independent scan of the full tensor.
    full = prior.poles.copy()
    full[:, :, 1] = steps[-1]
    high, low = _focus_measures(surfacing.Surface(full, 5, 5), bottom_edge=True)
    old_energy, old_peak = _focus_measures(prior, bottom_edge=True)
    energy, peak = _focus_measures(result, bottom_edge=True)
    assert energy < old_energy < high and low < peak < old_peak
    assert result.fit["rmsDeviation"] <= prior.fit["rmsDeviation"]
    assert result.fit["maxDeviation"] <= .5 and result.fit["maxProbeDeviation"] <= .5
    for a, b in ((0, 0), *ff._DERIVS):
        np.testing.assert_array_equal(result.derivative([0., 1.], [0., 1.], a, b),
                                      prior.derivative([0., 1.], [0., 1.], a, b))
    samples = opts["peak_samples"]
    check = panelerror.triangle_peak(result.face(), samples[:, 2:], opts["peak_triangles"], samples[:, :2], .00005)
    assert result.fit["trianglePeak"] == check and check["upper"] <= .5

    # After both measures clear, a failed certificate on the shorter
    # step must stop even when there is budget for a penalty retry.
    original = panelerror._triangle_peak
    heights = result.poles[:, :, 1]

    def fail_short_step(ev, *args):
        if np.array_equal(ev.A[:, :, 1], heights - heights[0, 0]):
            raise ValueError("subdivision limit")
        return original(ev, *args)

    with patch.object(panelerror, "_triangle_peak", fail_short_step):
        kept = highlight.fit(**opts, refine=8, focus_steps=4)
    assert (kept.fit["focusAttempts"], kept.fit["focusAccepted"]) == (3, 2)
    np.testing.assert_array_equal(kept.poles, prior.poles)
    assert kept.fit["trianglePeak"] == prior.fit["trianglePeak"]


def test_focus_keeps_the_edge_retry_when_shortening_spreads_variation():
    from loadpath import highlight

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    opts = _focus_window(x, y, 2*np.exp(-((x-30)/12)**2-y/27))
    opts.update(refine_loss="focus", focus_edge_energy=True)
    # Here the shorter step lowers the peak and sixth moment but
    # increases the quadratic integral. Leave the penalty retry available.
    prior, kept, retry = [highlight.fit(**opts, refine=4+n, focus_steps=n) for n in (2, 3, 4)]
    assert (kept.fit["focusAttempts"], kept.fit["focusAccepted"]) == (3, 2)
    np.testing.assert_array_equal(kept.poles, prior.poles)
    assert kept.fit["trianglePeak"] == prior.fit["trianglePeak"]
    assert (retry.fit["focusAttempts"], retry.fit["focusAccepted"]) == (4, 3)


def test_focus_balances_opposing_edge_trials_and_rechecks_the_bound():
    from unittest.mock import patch
    from loadpath import highlight, panelerror

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    opts = _focus_window(x, y, 3*np.exp(-((x-30)/18)**2-y/27))
    opts.update(refine_loss="focus", focus_edge_energy=True)
    # The first step costs area. Its retry improves both measures,
    # then the next step costs peak. Only a blend passes both checks.
    prior = highlight.fit(**opts, refine=6, focus_steps=2)
    result = highlight.fit(**opts, refine=7, focus_steps=3)
    assert prior.fit["focusAccepted"] == 1
    assert (result.fit["focusAttempts"], result.fit["focusAccepted"]) == (3, 2)
    old_energy, old_peak = _focus_measures(prior)
    energy, peak = _focus_measures(result)
    assert energy < old_energy and peak < old_peak
    assert result.fit["rmsDeviation"] <= prior.fit["rmsDeviation"]
    assert result.fit["maxDeviation"] <= .5 and result.fit["maxProbeDeviation"] <= .5
    for a, b in ((0, 0), *ff._DERIVS):
        np.testing.assert_array_equal(result.derivative([0., 1.], [0., 1.], a, b),
                                      prior.derivative([0., 1.], [0., 1.], a, b))
    samples = opts["peak_samples"]
    check = panelerror.triangle_peak(result.face(), samples[:, 2:], opts["peak_triangles"], samples[:, :2], .00005)
    assert result.fit["trianglePeak"] == check and check["upper"] <= .5

    # Exhaust subdivision on the interpolated net alone. The certificate
    # of the rejected endpoint must not replace the prior one.
    original = panelerror._triangle_peak
    heights = result.poles[:, :, 1]

    def fail_blend(ev, *args):
        if np.array_equal(ev.A[:, :, 1], heights - heights[0, 0]):
            raise ValueError("subdivision limit")
        return original(ev, *args)

    with patch.object(panelerror, "_triangle_peak", fail_blend):
        kept = highlight.fit(**opts, refine=7, focus_steps=3)
    np.testing.assert_array_equal(kept.poles, prior.poles)
    assert kept.fit["trianglePeak"] == prior.fit["trianglePeak"]


def test_focus_peak_probes_compare_both_nets_on_the_same_local_grids():
    from unittest.mock import patch
    from loadpath import highlight as h

    class CustomField(h.Field):
        pass

    rng = np.random.default_rng(782)
    lengths = (37., 91.)
    for poles in ((7, 7), (6, 8)):
        nodes, _ = h._quadrature(poles, 9, boundary=True)
        x, y = np.meshgrid(*nodes, indexing="ij")
        # Opposite corner maxima. Convex profiles leave the proposed
        # vertex at the middle station of each three-point stencil.
        square = 1e-12*((1-x)**2 + (1-y)**2)
        trial = 1e-12*(x*x + y*y)
        grids = []
        for end in (0, -1):
            axes = []
            for t in nodes:
                a, b, c = t[:3] if end == 0 else t[-3:]
                axes.append([t[end], b, (a+b)/2, (b+c)/2])
            grids.append(h._matrix(poles, lengths, axes))
        rows = np.vstack(grids)
        nets = rng.normal(size=(2, *poles))
        expected = [rows @ (z-z[0, 0]).ravel() for z in nets]
        for field in (None, h.Field(view=[1., -2., 3.]), CustomField()):
            peaks = [h._variation(j, field)[1].max() for j in expected]
            with patch.object(h, "_variation", wraps=h._variation) as calls:
                fell = h._refined_peak_falls(nodes, lengths, field, nets[0], square, nets[1], trial)
            assert fell == (peaks[1] < peaks[0])
            jets = [call.args[0] for call in calls.call_args_list]
            assert list(map(len, jets)) == ([32, 32] if isinstance(field, CustomField) else [64])
            np.testing.assert_allclose(np.vstack(jets), np.vstack(expected), rtol=1e-12, atol=1e-15)

    # Even if every site is a peak, keep the original batch limit and
    # reject a strict tie. No local grid can be silently dropped.
    flat = np.zeros_like(square)
    with patch.object(h, "_variation", wraps=h._variation) as calls:
        assert not h._refined_peak_falls(nodes, lengths, None, nets[0], flat, nets[0], flat)
    sizes = [len(call.args[0]) for call in calls.call_args_list]
    assert max(sizes) <= flat.size and sum(sizes) == 2*2*16*flat.size


def test_focus_backtracks_when_a_moving_peak_rises_between_samples():
    from loadpath import highlight, panelerror

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    # The full step lowers the quadrature peak in each case but raises
    # it between nodes on the edge, in the interior, or crossing to the rim.
    for z, edge in ((3*np.exp(-((x-25)/15)**2-y/36), True),
                    (1.5*np.exp(-y/20)*np.sin(x/15), False),
                    (1.5*np.exp(-y/16)*np.sin(x/13), False)):
        opts = _focus_window(x, y, z)
        rim = highlight.fit(**opts, refine_loss="rim", refine=4)
        result = highlight.fit(**opts, refine_loss="focus", refine=5,
                               focus_interior=not edge, focus_edge_energy=True)
        assert result.fit["focusAccepted"] == 1
        energy, peak = _focus_measures(result, bottom_edge=edge)
        old_energy, old_peak = _focus_measures(rim, bottom_edge=edge)
        assert energy < old_energy and peak < old_peak
        assert result.fit["rmsDeviation"] <= rim.fit["rmsDeviation"]
        samples = opts["peak_samples"]
        check = panelerror.triangle_peak(result.face(), samples[:, 2:], opts["peak_triangles"], samples[:, :2], .00005)
        assert result.fit["trianglePeak"] == check and check["upper"] <= .5


def test_interior_focus_follows_a_peak_off_the_rim_and_keeps_corner_jets():
    from loadpath import highlight, panelerror

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    opts = _focus_window(x, y, 1.5*np.exp(-y/17)*np.sin(x/13))
    opts.update(refine_loss="focus", refine=5)
    # This rim step moved the maximum inside. One remaining round
    # is enough to improve both measures on separate midpoint samples.
    start = highlight.fit(**opts)
    result = highlight.fit(**opts, focus_interior=True)
    assert start.fit["rimStatus"] == "accepted" and start.fit["focusStatus"] == "skipped"
    assert result.fit["focusAttempts"] == result.fit["focusAccepted"] == 1
    assert result.fit["rmsDeviation"] <= start.fit["rmsDeviation"]
    energy, peak = _focus_measures(result)
    old_energy, old_peak = _focus_measures(start)
    assert energy < old_energy and peak < old_peak
    for a, b in ((0, 0), *ff._DERIVS):
        np.testing.assert_array_equal(result.derivative([0., 1.], [0., 1.], a, b),
                                      start.derivative([0., 1.], [0., 1.], a, b))
    samples = opts["peak_samples"]
    check = panelerror.triangle_peak(result.face(), samples[:, 2:], opts["peak_triangles"], samples[:, :2], .00005)
    assert result.fit["trianglePeak"] == check and check["upper"] <= .5


def test_interior_focus_returns_to_the_edge_within_the_same_budget():
    from unittest.mock import patch
    from loadpath import highlight, panelerror

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    opts = _focus_window(x, y, 1.5*np.exp(-y/17)*np.sin(x/13))
    opts.update(refine_loss="focus", focus_interior=True, focus_edge_energy=True)
    # The first interior step puts the maximum back on the rim. The
    # second step improves it there, and the third fails a guard.
    first, second, rejected = [highlight.fit(**opts, refine=4+n, focus_steps=n) for n in (1, 2, 3)]
    for s, n, accepted in ((first, 1, 1), (second, 2, 2), (rejected, 3, 2)):
        assert (s.fit["focusAttempts"], s.fit["focusAccepted"]) == (n, accepted)
    energy, peak = _focus_measures(second)
    old_energy, old_peak = _focus_measures(first)
    assert energy < old_energy and peak < old_peak
    assert second.fit["rmsDeviation"] <= first.fit["rmsDeviation"]
    for a, b in ((0, 0), *ff._DERIVS):
        np.testing.assert_array_equal(second.derivative([0., 1.], [0., 1.], a, b),
                                      first.derivative([0., 1.], [0., 1.], a, b))
    np.testing.assert_array_equal(rejected.poles, second.poles)
    samples = opts["peak_samples"]
    check = panelerror.triangle_peak(second.face(), samples[:, 2:], opts["peak_triangles"], samples[:, :2], .00005)
    assert rejected.fit["trianglePeak"] == second.fit["trianglePeak"] == check and check["upper"] <= .5

    # The third attempt lowers the edge peak but raises the original
    # area integral. Retry from the same net with half the edge cost.
    with patch.object(highlight, "_refine", wraps=highlight._refine) as solve:
        retried = highlight.fit(**opts, refine=8, focus_steps=4)
    assert (retried.fit["focusAttempts"], retried.fit["focusAccepted"]) == (4, 3)
    failed, retry = solve.call_args_list[-2:]
    np.testing.assert_array_equal(failed.args[0], retry.args[0])
    previous, current = failed.args[3], retry.args[3]
    np.testing.assert_array_equal(current.weights, previous.weights)
    np.testing.assert_array_equal(current.rim[2], previous.rim[2] * np.sqrt(.5))
    new_energy, new_peak = _focus_measures(retried)
    assert new_energy < energy and new_peak < peak
    assert retried.fit["rmsDeviation"] <= second.fit["rmsDeviation"]
    for a, b in ((0, 0), *ff._DERIVS):
        np.testing.assert_array_equal(retried.derivative([0., 1.], [0., 1.], a, b),
                                      second.derivative([0., 1.], [0., 1.], a, b))
    check = panelerror.triangle_peak(retried.face(), samples[:, 2:], opts["peak_triangles"], samples[:, :2], .00005)
    assert retried.fit["trianglePeak"] == check and check["upper"] <= .5


def test_edge_retry_stops_if_backtracking_reaches_the_triangle_check():
    from unittest.mock import patch
    from loadpath import highlight, panelerror

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    opts = _focus_window(x, y, 1.5*np.exp(-y/17)*np.sin(x/13))
    opts.update(refine_loss="focus", focus_interior=True, focus_edge_energy=True)
    first = highlight.fit(**opts, refine=5)
    refine = highlight._refine

    def limited(*args, **kwargs):
        if kwargs.get("hold_corners") and args[3].rim is not None:
            # The first edge step initially fails the area test, then
            # backtracks to a smaller step that clears both measures.
            with patch.object(panelerror, "_triangle_peak", side_effect=ValueError) as bound:
                result = refine(*args, **kwargs)
                bound.assert_called_once()
                return result
        return refine(*args, **kwargs)

    with patch.object(highlight, "_refine", limited):
        stopped = highlight.fit(**opts, refine=7, focus_steps=3)
    assert (stopped.fit["focusAttempts"], stopped.fit["focusAccepted"]) == (2, 1)
    np.testing.assert_array_equal(stopped.poles, first.poles)
    assert stopped.fit["trianglePeak"] == first.fit["trianglePeak"]


def test_interior_focus_rejection_keeps_the_last_bound_and_stops():
    from loadpath import highlight

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    crown = 3*np.exp(-2*(((x-30)/30)**2 + ((y-40)/40)**2))
    opts = _focus_window(x, y, crown)
    for loss, flag in (("rim", True), ("focus", 1)):
        with np.testing.assert_raises_regex(ValueError, "focus_interior"):
            highlight.fit(**opts, refine=5, refine_loss=loss, focus_interior=flag)
    start = highlight.fit(**opts, refine=4, refine_loss="rim")
    result = highlight.fit(**opts, refine=7, refine_loss="focus", focus_steps=3, focus_interior=True)
    assert result.fit["rimStatus"] == "interior"
    assert result.fit["focusStatus"] == "fallback"
    assert (result.fit["focusAttempts"], result.fit["focusAccepted"]) == (1, 0)
    np.testing.assert_array_equal(result.poles, start.poles)
    assert result.fit["trianglePeak"] == start.fit["trianglePeak"]


def test_focus_retry_counts_against_budget_and_keeps_last_certified_net():
    from unittest.mock import patch
    from loadpath import highlight, panelerror

    x, y = np.mgrid[0.:60.:13j, 0.:80.:15j]
    opts = _focus_window(x, y, 3*np.exp(-((x-30)/15)**2-y/27))
    samples, triangles = opts["peak_samples"], opts["peak_triangles"]
    for loss, n in (("rim", 2), ("focus", 0), ("focus", True), ("focus", 1.5), ("focus", 4)):
        with np.testing.assert_raises_regex(ValueError, "focus_steps"):
            highlight.fit(refine=5, refine_loss=loss, focus_steps=n, **opts)

    # After two improvements, the third trial lowers the peak but
    # increases the integral. A smaller edge penalty improves both.
    second, rejected, retried = [
        highlight.fit(refine=4+n, refine_loss="focus", focus_steps=n, **opts)
        for n in (2, 3, 4)]
    for s, attempts, accepted in ((second, 2, 2), (rejected, 3, 2), (retried, 4, 3)):
        assert s.fit["focusStatus"] == "accepted"
        assert (s.fit["focusAttempts"], s.fit["focusAccepted"]) == (attempts, accepted)
        check = panelerror.triangle_peak(s.face(), samples[:, 2:], triangles, samples[:, :2], .00005)
        assert s.fit["trianglePeak"] == check and check["upper"] <= .5
    np.testing.assert_array_equal(rejected.poles, second.poles)
    assert rejected.fit["trianglePeak"] == second.fit["trianglePeak"]
    # Recompute at every real trial, including the rejected one and
    # the retry at the previous coordinates with new perimeter weights.
    def fresh(basis, field):
        def evaluate(c):
            jet = basis @ c
            r, square = highlight._variation(jet, field)
            return jet, r * square, square
        return evaluate

    with patch.object(highlight, "_sixth_sampler", fresh):
        reference = highlight.fit(refine=8, refine_loss="focus", focus_steps=4, **opts)
    np.testing.assert_array_equal(retried.poles, reference.poles)
    assert retried.fit == reference.fit
    assert not np.array_equal(retried.poles, second.poles)
    assert retried.fit["rmsDeviation"] <= second.fit["rmsDeviation"]
    energy, peak = _focus_measures(retried)
    old_energy, old_peak = _focus_measures(second)
    assert energy < old_energy and peak < old_peak
    corners = [0., 1.]
    for a, b in ((0, 0), *ff._DERIVS):
        np.testing.assert_array_equal(retried.derivative(corners, corners, a, b),
                                      second.derivative(corners, corners, a, b))


def test_highlight_refine_reuses_bracket_projections():
    from loadpath.highlight import _refine

    # Fit a scalar target of 4 inside the unit RMS ball. Multipliers
    # 2 and 4 bracket the solution with trial heights 4/3 and 4/5.
    for singular in (False, True):
        seen = []
        def project(trial, modes, keep):
            h = trial.item()
            seen.append((h, keep.item()))
            if singular and 4/5 < h < 4/3:
                return None
            return trial

        unit = np.eye(1)
        result = _refine(-unit, project, unit[None], lambda h: h - 4, np.zeros(1),
                         (unit, unit), unit, count=1, multiplier=1., certify=None)
        # An unsuccessful interior projection keeps the feasible endpoint.
        np.testing.assert_allclose(result, [[4/5 if singular else 1.]])
        assert len(seen) == len(set(seen))


def test_highlight_backtrack_projects_the_anchor_after_a_new_constraint():
    from loadpath.highlight import _refine

    # Fit 4 inside the unit RMS ball, starting at -1. A curvature
    # screen requires h <= .6. The first midpoint h=0 fails the
    # triangle check, which adds the tighter bound h >= .25.
    unit = np.eye(1)
    for fail in (False, True):
        checked, anchors = [], []

        def certify(net):
            checked.append(net.item())
            return net.item() >= .25

        def project(trial, modes, keep):
            if not checked:
                return trial
            if trial.item() == -1.:
                np.testing.assert_array_equal(keep, [1.])
                anchors.append(trial.item())
                if fail:
                    return None
            return np.maximum(trial, .25)

        result = _refine(-unit, project, unit[None], lambda h: h - 4, np.zeros(1),
                         (unit, unit), unit, count=1, multiplier=3., certify=certify,
                         screen=lambda h: h.item() <= .6)
        assert anchors == [-1.]
        # The .625 midpoint still fails the screen. Only the next
        # halving to .4375 can pass all checks.
        np.testing.assert_allclose(checked, [0.] if fail else [0., .4375], atol=1e-12)
        np.testing.assert_allclose(result, [[-1. if fail else .4375]])


def test_highlight_repeated_triangle_constraint_keeps_the_certified_net():
    from unittest.mock import patch
    from loadpath import highlight, panelerror

    x, y = np.mgrid[-40.:40.:19j, -30.:30.:15j]
    scan = np.stack((x, .4*(2 - (x/40)**2 - (y/30)**2)*(1 + x/80), y), axis=-1)
    samples = np.array([[0., 0., -40., 0., -30.], [1., 0., 40., 0., -30.],
                        [0., 1., -40., 0., 30.], [1., 1., 40., 0., 30.]])
    opts = dict(axis=1, energy="angular", poles=(7, 8), peak_samples=samples,
                peak_triangles=[[0, 1, 2], [1, 2, 3]], triangle_precision=.0001)
    initial = highlight.fit(scan, **opts)
    evaluate = panelerror._triangle_peak
    reached = False
    targets = iter((.1, .2, .1))

    def overlapping(*args):
        nonlocal reached
        if not reached:
            peak = evaluate(*args)
            reached = peak == initial.fit["trianglePeak"]
            return peak
        # Model overlapping sheets at the same UV. Install both heights
        # once. Repeating the first must terminate the retry loop.
        return dict(upper=.501, uv=[.5, .5], point=[0., next(targets), 0.])

    with patch.object(panelerror, "_triangle_peak", overlapping):
        result = highlight.fit(scan, **opts, refine=2)
    assert next(targets, None) is None
    assert result.fit["triangleWitnessUV"] == initial.fit["triangleWitnessUV"] + [[.5, .5]]*2
    np.testing.assert_array_equal(result.poles, initial.poles)
    assert result.fit["trianglePeak"] == initial.fit["trianglePeak"]


def test_triangle_guard_catches_a_bow_between_side_panel_probes():
    from loadpath.highlight import fit

    x, y = np.mgrid[-40.:40.:19j, -30.:30.:15j]
    scan = np.stack((x, .4*(2 - (x/40)**2 - (y/30)**2), y), axis=-1)
    # The four plane corners agree with the scan. The middle of the
    # diagonal is well outside the band without an interior constraint.
    samples = np.array([[0., 0., -40., 0., -30.], [1., 0., 40., 0., -30.],
                        [0., 1., -40., 0., 30.], [1., 1., 40., 0., 30.]])
    options = dict(axis=1, energy="fairfit", poles=(7, 8), peak_samples=samples)
    corners = fit(scan, **options)
    assert corners.fit["maxProbeDeviation"] < .5 < corners(.5, .5)[0, 0, 1]
    triangles = [[0, 1, 2], [1, 2, 3]]
    bounded = fit(scan, **options, peak_triangles=triangles, triangle_precision=.0001)
    assert bounded.fit["triangleWitnessUV"] and bounded.fit["maxDeviation"] <= .5
    peak = bounded.fit["trianglePeak"]
    assert peak["lower"] <= peak["upper"] <= .5
    t = (np.arange(96) + .5)/96
    assert np.abs(bounded(t, t)[:, :, 1]).max() <= peak["upper"]
    from loadpath.panelerror import triangle_peak
    refined = fit(scan, **options, peak_triangles=triangles, triangle_precision=.0001, refine=1)
    check = triangle_peak(refined.face(), samples[:, 2:], triangles, samples[:, :2], .00005)
    assert check["upper"] == refined.fit["trianglePeak"]["upper"] <= .5
    assert refined.fit["rmsDeviation"] <= bounded.fit["rmsDeviation"]
    assert refined.fit["maxDeviation"] <= .5 and refined.fit["maxProbeDeviation"] <= .5
    with np.testing.assert_raises_regex(ValueError, "triangle_precision"):
        fit(scan, **options, peak_triangles=triangles)
    with np.testing.assert_raises_regex(ValueError, "indexing"):
        fit(scan, **options, peak_triangles=[[0, 1, 4]], triangle_precision=.0001)
    # The fast trial evaluator must restore world XYZ even with a
    # translated origin and an extra probe outside the triangle index set.
    offset = [2.**20, 512., -2.**22]
    extra = np.vstack((samples, [.5, .5, 0., .8, 0.]))
    extra[:, 2:] += offset
    moved = fit(scan + offset, **dict(options, peak_samples=extra),
                peak_triangles=triangles, triangle_precision=.0001, refine=1)
    assert moved.fit["triangleWitnessUV"]
    assert moved.fit["trianglePeak"] == triangle_peak(
        moved.face(), extra[:4, 2:], triangles, extra[:4, :2], .00005)
    samples[0, 3] = -2.  # incompatible with the training station
    with np.testing.assert_raises_regex(ValueError, "cannot satisfy"):
        fit(scan, **options, peak_triangles=triangles, triangle_precision=.0001)


def test_triangle_refinement_follows_a_moving_peak():
    from unittest.mock import patch
    from loadpath import fairfit, highlight, panelerror
    from loadpath.stripefield import Field

    # The skew moves the crest away from the first active constraints.
    # Simply discarding the trial here would leave the initial loss.
    x, y = np.mgrid[-40.:40.:19j, -30.:30.:15j]
    z = .4*(2 - (x/40)**2 - (y/30)**2)*(1 + x/80)
    scan = np.stack((x, z, y), axis=-1)
    samples = np.array([[0., 0., -40., 0., -30.], [1., 0., 40., 0., -30.],
                        [0., 1., -40., 0., 30.], [1., 1., 40., 0., 30.]])
    triangles = [[0, 1, 2], [1, 2, 3]]
    options = dict(axis=1, energy="angular", poles=(7, 8), peak_samples=samples,
                   peak_triangles=triangles, triangle_precision=.0001)
    initial = highlight.fit(scan, **options)
    refined = highlight.fit(scan, **options, refine=2)
    assert len(refined.fit["triangleWitnessUV"]) > len(initial.fit["triangleWitnessUV"])
    assert refined.fit["rmsDeviation"] <= initial.fit["rmsDeviation"]
    assert refined.fit["maxDeviation"] <= .5 and refined.fit["maxProbeDeviation"] <= .5
    gap = options["triangle_precision"]/2
    peak = panelerror.triangle_peak(refined.face(), samples[:, 2:], triangles, samples[:, :2], gap)
    assert refined.fit["trianglePeak"] == peak and peak["upper"] <= .5 - gap
    check = panelerror.triangle_peak(refined.face(), samples[:, 2:], triangles, samples[:, :2], 1e-6)
    assert check["upper"] <= .5

    # Interleave a nonbinding probe with the mesh vertices. Every trial
    # must use the compacted vertex order even as new witnesses arrive.
    extra = np.insert(samples, 1, [.5, .5, 0., .8, 0.], axis=0)
    faces = np.array([0, 2, 3, 4], dtype=np.uint8)[triangles]
    interleaved = dict(options, peak_samples=extra, peak_triangles=faces)
    with patch.object(panelerror, "_triangle_boxes", wraps=panelerror._triangle_boxes) as boxes:
        repeated = highlight.fit(scan, **interleaved, refine=2)
    boxes.assert_called_once()
    np.testing.assert_array_equal(repeated.poles, refined.poles)
    assert repeated.fit["triangleWitnessUV"] == refined.fit["triangleWitnessUV"]
    assert repeated.fit["trianglePeak"] == peak

    # Integrate on different Gauss nodes from the three-point fit.
    q, w = np.polynomial.legendre.leggauss(6)
    nodes = [(np.arange(n)[:, None] + (1+q)/2).ravel()/n for n in (2, 3)]
    basis = highlight._matrix(options["poles"], (80., 60.), nodes)
    def loss(s):
        r = fairfit.graph_variation(basis @ s.poles[:, :, 1].ravel(), highlights=Field())
        return np.kron(np.tile(w, 2), np.tile(w, 3)) @ np.sum(r*r, axis=1)

    assert loss(refined) < loss(initial)

    # If subdivision runs out of room on a later trial, preserve the
    # previous successful step and its certificate.
    first = highlight.fit(scan, **options, refine=1)
    evaluate = panelerror._triangle_peak
    last = None
    def limited(*args):
        nonlocal last
        if last == first.fit["trianglePeak"]:
            raise ValueError("triangle peak refinement exceeded the working set")
        last = evaluate(*args)
        return last

    with patch.object(panelerror, "_triangle_peak", limited):
        fallback = highlight.fit(scan, **options, refine=2)
    np.testing.assert_array_equal(fallback.poles, first.poles)
    assert fallback.fit["trianglePeak"] == first.fit["trianglePeak"]


def test_control_prior_interpolates_taper_and_tracks_mesh_scale():
    from types import SimpleNamespace
    from loadpath.benchmarks.control_prior import _features, _ridge, predict

    def shape(x, taper):
        xyz = np.stack(np.meshgrid(x, [-1., 1.], [-1., 1.], indexing="ij"), -1).reshape(-1, 3)
        xyz[:, 1] *= 1 + taper * xyz[:, 0]
        return xyz

    quads = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1],
                      [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    X, Y = [], []
    x = np.linspace(-1., 1., 41)
    for taper in (-.3, -.2, -.1, .1, .2, .3):
        descriptor, lo, span = _features(shape(x, taper), 0)
        X.append(descriptor)
        Y.append((shape([-1., 1.], taper) - lo) / span)
    model = dict(_ridge(np.array(X), np.array(Y)), axis=0, quads=quads)
    mesh = SimpleNamespace(vertices=shape(x, .15))
    target = shape([-1., 1.], .15)
    learned = predict(mesh, model).V
    mean = predict(mesh, model, mean_only=True).V
    assert np.linalg.norm(learned - target) < np.linalg.norm(mean - target)
    mesh.vertices = mesh.vertices * [5., 2., 3.] + 7
    np.testing.assert_allclose(predict(mesh, model).V, learned * [5., 2., 3.] + 7)


def test_averaging_control_keeps_geometry_without_vertex_pairing():
    import trimesh
    from loadpath.benchmarks import fusion_trials as ms

    # Unequal tessellations and a plane exactly on an integer grid line.
    boxes = [trimesh.creation.box([10., 8., h]) for h in (4., 6.)]
    boxes[1] = boxes[1].subdivide()
    means = dict(ms.averages(boxes, 1., (1, 2)))
    for k, h in ((1, 4.), (2, 5.)):
        assert means[k].is_volume
        np.testing.assert_allclose(means[k].extents, [10., 8., h], atol=1e-6)


def test_ripple_band_separates_a_wave_from_a_constant_offset_and_fine_jitter():
    from loadpath.benchmarks import fusion_trials as ms

    x = np.arange(301.)
    band = ms._band(np.column_stack((x, x*0, x*0)), 12.)
    np.testing.assert_allclose(band @ np.ones_like(x), 0., atol=1e-12)
    wave = band @ np.sin(x * (2*np.pi/12))
    jitter = band @ np.cos(x * np.pi)
    assert ms._rms(wave) > ms._rms(jitter)


def _layout_panel():
    from loadpath import surfacing as S
    u, v = np.meshgrid(np.linspace(0, 1, 8), np.linspace(0, 1, 7), indexing="ij")
    z = 1.5*(u*u + v*v) + .6*np.cos(5*np.pi*u)*np.sin(4*np.pi*v)
    return S.Surface(np.stack([80*u, 60*v, z], axis=-1), 3, 5,
                     uknots=np.repeat([0., .12, .3, .5, .81, 1.], [4, 1, 1, 1, 1, 4]),
                     weights=1 + .1*u*v)


def test_highlight_layout_on_plane_and_rational_cylinder():
    from loadpath import layoutfair as L, surfacing as S
    p = np.array([[[1, 0, j] for j in range(2)], [[1, 1, j] for j in range(2)],
                  [[0, 1, j] for j in range(2)]], float)
    flat = p.copy()
    flat[..., 1] = np.arange(3)[:, None]
    flat[..., 0] = 0.
    assert L.measure(S.Surface(flat, 2, 1))['combined'] == 0.
    # On the unit cylinder the turn rate is zero. A horizontal view and
    # lights along x,y give (cos 2s, sin 2s), with s the circular arc length.
    s = S.Surface(p, 2, 1, weights=np.repeat([[1.], [np.sqrt(.5)], [1.]], 2, axis=1))
    field = L._Field(s, 48, 0.)
    field.views = np.eye(3)[:, [0, 0]]
    field.lights = np.eye(3)[:, :2]
    m = field.evaluate(s.poles.reshape(-1, 3))
    assert m['direction'] < 1e-8
    np.testing.assert_allclose(m['spacing'], np.sqrt(8.), rtol=.002)


def test_highlight_layout_adjoint_and_preserved_jets():
    from loadpath import layoutfair as L
    s = _layout_panel()
    field = L._Field(s, 3, .35)
    p = s.poles.reshape(-1, 3)
    d = np.random.default_rng(20).normal(size=p.shape)
    delta = field.evaluate(p)['mean']
    loss, grad = field.evaluate(p, delta)
    h = 1.e-6
    diff = (field.evaluate(p+h*d, delta)[0]-field.evaluate(p-h*d, delta)[0])/(2*h)
    np.testing.assert_allclose(diff, (grad*d).sum(), rtol=2.e-6)
    uv = np.stack(np.meshgrid(*([np.linspace(0., 1., 15)]*2)), axis=-1).reshape(-1, 2)
    pts = s(*uv.T, grid=False)
    after, r = L.fair(s, pts, uv, density=3)
    assert r['maxPoleMove'] > 0
    inverted = s.with_poles(s.poles[::-1].copy())
    restored, pinned = L._preserve_frames(s, inverted)
    assert pinned
    np.testing.assert_array_equal(restored.poles, s.poles)
    edge = np.ones(p.shape[0], bool).reshape(s.poles.shape[:2])
    edge[3:-3, 3:-3] = False
    np.testing.assert_array_equal(after.poles[edge], s.poles[edge])
    assert L.measure(after, reference=s, rotation=.35)['mean'] < field.evaluate(p)['mean']


def test_a_folded_spot_is_relaxed_alone():
    """One control point of a sphere's cage pulled across its neighbour folds the skin: the spot is laid
    flat, held planes or not, points three rings away stay, and the skin follows its data through the spot:
    a plate alone cuts the dome's cap off."""
    import scipy.sparse as sp

    from loadpath import subd
    from loadpath.fairfit import _unfold

    k = np.linspace(-1, 1, 9)
    P, Q = [], []
    for a in range(3):
        for sgn in (-1, 1):
            u, v = np.meshgrid(k, k, indexing="ij")
            X = np.empty((81, 3))
            X[:, a], X[:, (a + 1) % 3], X[:, (a + 2) % 3] = sgn, u.ravel() * sgn, v.ravel()
            i = (np.arange(8)[:, None] * 9 + np.arange(8)).ravel() + 81 * len(P)
            P.append(X)
            Q.append(np.stack([i, i + 9, i + 10, i + 1], 1))
    P, inv = np.unique(np.concatenate(P).round(9), axis=0, return_inverse=True)
    V = 20 * P / np.linalg.norm(P, axis=1, keepdims=True)
    cage = subd.Cage(V, inv.ravel()[np.concatenate(Q)])
    H = subd.Hierarchy(cage, 2)
    assert not len(subd._folds(H, V))
    top = int(np.argmax(V[:, 2]))
    near = np.argsort(np.linalg.norm(V - V[top], axis=1))
    bad = V.copy()
    bad[top] += 2.5 * (V[near[1]] - V[top])
    assert len(subd._folds(H, bad))
    K = (H.M.T @ H.M).tocsr()
    for Z in (None, sp.identity(3 * len(V), format="csr")):
        C, count = _unfold(H, bad, K, K @ V, Z)
        assert count and not len(subd._folds(H, C))
        assert np.abs(C - V)[near[60:]].max() < 1e-3 and np.linalg.norm(C[top] - V[top]) < 1.5
        assert np.abs(H.M @ (C - V)).max() < 0.1


if __name__ == "__main__":
    import time
    for f in (test_isotropic_light_integral_and_derivative,
              test_height_graph_variation_and_jacobian_match_fairfit,
              test_highlight_rectangular_basis_and_quartic_derivatives,
              test_balanced_rim_matches_dense_sixth_power_model,
              test_balanced_rim_shares_only_builtin_slope_steps,
              test_highlight_tensor_refinement_matches_dense_normal_equations,
              test_highlight_packs_wide_graph_derivatives_without_splitting_light_sums,
              test_highlight_local_gram_keeps_cross_terms_between_derivative_orders,
              test_highlight_accumulates_gram_in_two_contiguous_buffers,
              test_highlight_blocked_products_match_both_rectangular_orientations,
              test_highlight_reuses_only_fixed_basis_products,
              test_highlight_soft_and_refined_tensor_solves_match_dense_scan,
              test_height_graph_lighting_matches_full_surface_and_control_derivatives,
              test_graph_lighting_supplies_contiguous_components_to_builtin_fields,
              test_packed_stripe_residual_matches_numpy_at_singular_and_oblique_lights,
              test_compressed_lights_preserve_local_normal_equations,
              test_compressed_light_fit_uses_four_directions_through_refinement,
              test_compressed_light_fit_preserves_user_lights_and_custom_fields,
              test_complex_stripe_residual_matches_stacked_phase_columns_across_slope_steps,
              test_stripe_partial_kernel_matches_numpy_and_replays_incomplete_rows,
              test_stripe_partial_kernel_rejects_one_nonfinite_derivative,
              test_graph_loss_partials_match_nine_independent_complex_steps,
              test_mixed_graph_loss_matches_both_moments_and_complex_steps,
              test_fixed_slope_partials_overwrite_reused_rows_without_touching_slopes,
              test_higher_graph_powers_recover_residual_without_revisiting_lights,
              test_reflection_phase_derivatives_match_the_mirror_law,
              test_extra_light_banks_use_their_own_frequencies,
              test_screen_partials_match_independent_steps_and_bound_the_batch,
              test_reflection_fit_keeps_plane_and_grid_and_checks_axes,
              test_scan_projection_avoids_a_dense_sample_by_pole_matrix,
              test_curvature_frame_on_packed_grids_and_active_sites,
              test_cage_highlight_gradient_and_skew_frame,
              test_closer_to_truth_and_fairer_than_the_mesh_and_than_least_squares,
              test_lumps_are_read_from_the_data_and_from_the_mirror,
              test_a_cage_that_declares_its_mirror_comes_out_exactly_symmetric,
              test_with_a_mirror_the_held_out_half_sets_the_weight_and_scores_an_over_faired_fit_worse,
              test_mirror_cv_only_guards_a_spike_with_a_safe_fit_in_the_paired_error_band,
              test_unevenly_sampled_creases_project_to_the_nearest_segment,
              test_creases_stay_on_their_line_and_a_plane_region_comes_out_flat,
              test_two_declared_planes_reduce_the_unknowns_to_a_quarter_and_every_solution_is_symmetric,
              test_curvature_variation_reads_a_sphere_as_its_analytic_value_and_grows_with_lumps,
              test_the_surface_gets_fairer_as_the_weight_rises_and_every_round_lowers_the_energy,
              test_shortened_step_reports_the_residual_and_noise_of_the_kept_surface,
              test_crease_bounded_panels_retain_their_interior_spans,
              test_zebra_rates_match_reflected_light_differences_and_a_cylinder,
              test_zebra_field_matches_numpy_and_checks_the_last_light,
              test_refined_lights_resolve_an_oblique_stripe_maximum,
              test_zebra_peaks_bound_distinct_oblique_maxima,
              test_zebra_peaks_in_tilted_frames,
              test_zebra_products_and_paired_lights_match_individual_peaks,
              test_zebra_slope_controls_match_array_products_across_scales,
              test_zebra_squared_controls_keep_product_order_and_signed_zeros,
              test_patch_peak_gradients_use_each_winning_site_and_light,
              test_zebra_control_blocks_keep_ties_and_check_the_last_probe,
              test_zebra_peak_hulls_reflect_both_rates_independently,
              test_zebra_peaks_keep_the_winning_probe_and_dyadic_light,
              test_zebra_arcs_match_explicit_quadrants_and_keep_witness_order,
              test_zebra_split_guards_the_underflow_range,
              test_zebra_children_match_dense_halves_at_cancelling_weights,
              test_zebra_peak_report_locates_the_step_probe,
              test_zebra_change_finds_switches_missed_by_540_lights,
              test_zebra_change_matches_tilted_fields_and_checks_singularities,
              test_zebra_change_checks_equal_fields_once_and_keeps_the_winners,
              test_zebra_change_keeps_the_first_site_and_winning_light,
              test_zebra_change_deferred_children_keep_both_quadrants_and_probe_order,
              test_zebra_change_reuses_only_fixed_reference_hulls,
              test_zebra_change_shared_weights_match_separate_control_bounds,
              test_zebra_change_checks_residuals_only_on_resolved_arcs,
              test_zebra_change_only_counts_bounds_on_final_arcs,
              test_interior_peak_changes_replay_both_step_sites_at_one_light,
              test_dense_interior_changes_replay_separate_step_peaks,
              test_interior_region_changes_keep_source_indices_around_a_hole,
              test_dense_interior_keeps_a_rise_hidden_by_a_larger_decreasing_peak,
              test_interior_peak_change_references_and_signed_face_bounds,
              test_step_trim_error_bounds_are_independent_per_loop,
              test_step_trim_rejects_unrepresentable_world_space_witness,
              test_trim_zebra_peaks_cover_hole_corners_and_outer_edge_interiors,
              test_split_trim_probes_replay_separate_vertex_and_midpoint_peaks,
              test_trim_zebra_spacing_requires_a_light_search_and_positive_distance,
              test_highlight_layout_on_plane_and_rational_cylinder,
              test_highlight_layout_adjoint_and_preserved_jets,
              test_zebra_jacobian_matches_complex_steps_for_all_nine_derivatives,
              test_grid_loss_freezes_light_weights_and_matches_complex_steps,
              test_grid_loss_packs_the_same_weighted_columns_as_numpy,
              test_grid_loss_component_gradients_in_solve_coordinates,
              test_grid_loss_side_gradients_and_trials_match_full_loss,
              test_slope_mix_checks_crossings_and_endpoints,
              test_grid_loss_preserves_pairwise_stripe_energy_order,
              test_grid_loss_trials_match_full_rates_and_check_every_phase,
              test_trimmed_highlight_cell_assembly_matches_dense_spline,
              test_guarded_light_blocks_match_one_pass,
              test_highlight_fit_fairs_inside_the_trim_at_matched_distance,
              test_guarded_trim_integrates_across_knots_in_both_directions,
              test_guarded_highlights_preserve_vertices_centres_and_trim_with_a_hole,
              test_zebra_correction_rechecks_both_peaks_after_they_move,
              test_trim_light_limits_follow_moving_peaks_at_intermediate_lights,
              test_trim_light_slopes_predict_relative_changes_on_the_net,
              test_trim_sweep_finds_a_new_site_between_improving_lights,
              test_trim_thirds_catch_a_peak_switch_across_the_last_degree,
              test_continuous_trim_guard_separates_a_shortened_step_between_lights,
              test_light_exchange_keeps_slack_rows_and_resolves_on_contact,
              test_continuous_trim_guard_catches_direction_with_improving_spacing,
              test_trim_sweep_keeps_first_maximum_across_site_blocks,
              test_light_scan_matches_full_fields_and_first_sites_exactly,
              test_light_scan_checks_singularities_even_at_nonwinning_sites,
              test_light_scan_does_not_hide_overflow_behind_a_finite_maximum,
              test_trim_sweep_rows_use_each_sites_own_angle_and_rate,
              test_trim_variants_restart_from_the_same_span_and_contacts,
              test_matching_trim_modes_share_solves_only_until_the_rim_sweep,
              test_export_fits_share_only_within_a_loss_and_keep_failed_span_metadata,
              test_interior_guard_protects_both_triangle_groups_between_lights,
              test_interior_retry_protects_vertices_midpoints_and_the_middle_triplet,
              test_combined_guard_separates_trim_vertices_and_midpoints_on_each_loop,
              test_trim_sweep_reduces_the_peak_without_trading_an_edge_for_a_hole,
              test_zebra_correction_preserves_refined_fit_limits,
              test_span_refinement_keeps_the_incumbent_limits_and_falls_back,
              test_extra_trim_steps_protect_the_hole_and_keep_the_last_accepted_net,
              test_light_refinement_still_checks_the_four_original_lights,
              test_peak_seeds_use_only_the_worst_mesh_vertex_per_knot_cell,
              test_peak_contacts_survive_knot_insertion_without_copying_rows_or_limits,
              test_peak_constraints_find_both_signs_of_an_unsampled_crown,
              test_trim_limit_separates_both_signs_between_edge_samples,
              test_trim_limit_rechecks_shortened_steps_before_reflections,
              test_protect_trims_keeps_separate_variation_limits_after_knot_insertion,
              test_protect_stripes_keeps_variation_peaks_per_loop_through_refinement,
              test_protect_stripes_rechecks_shorter_steps_and_rejects_a_worsening_hole,
              test_protect_stripes_verifies_world_space_poles_after_solving,
              test_backtracking_checks_the_triangle_peak_before_the_stripes,
              test_backtracking_retries_the_blocking_reflection_check_first,
              test_quadratic_callbacks_share_only_the_current_solver_product,
              test_peak_inequalities_preserve_row_order_and_signs,
              test_packed_peak_constraints_keep_dynamic_rows_and_refresh_exchanged_contacts,
              test_guarded_peak_fit_reduces_whole_triangle_error,
              test_energy_points_cover_the_surface_but_a_crease_takes_a_band_of_it,
              test_reflection_field_matches_a_cylinder_and_its_oblique_stripes,
              test_stripe_field_matches_separate_lights,
              test_stripe_metrics_match_numpy_for_oblique_and_masked_lights,
              test_stripe_metrics_pack_span_tiles,
              test_stripe_metrics_match_separate_lights_through_both_refinements,
              test_stripe_metrics_keep_first_unweighted_peak_across_sample_blocks,
              test_stripe_metrics_batch_area_reports_with_masks_and_competing_peaks,
              test_stripe_metrics_reduce_area_blocks_with_strided_weights_and_masked_ties,
              test_stripe_metrics_keep_finite_peaks_when_weighted_sums_overflow,
              test_stripe_metrics_pack_rational_frames_and_replay_invalid_sites,
              test_stripe_metrics_share_samples_but_exclude_singularities_per_light,
              test_stripe_metrics_reuse_fixed_frames_across_views_and_surface_edits,
              test_stripe_metrics_reuse_grid_with_folded_sites_and_per_light_masks,
              test_stripe_metrics_sweep_replays_only_singular_lights_in_their_own_views,
              test_stripe_metrics_project_light_blocks_like_separate_rays,
              test_stripe_metrics_batch_one_site_across_lights,
              test_stripe_metrics_keep_ties_and_masks_across_light_blocks,
              test_stripe_metrics_replay_only_masked_lights_in_their_original_positions,
              test_stripe_metrics_locate_a_corner_without_changing_area_statistics,
              test_stripe_metrics_refine_only_the_perimeter,
              test_stripe_metrics_follow_both_gaps_at_a_perimeter_peak,
              test_stripe_metrics_refine_competing_perimeter_maxima,
              test_stripe_metrics_rank_tied_perimeter_peaks_across_masked_lights,
              test_stripe_metrics_batch_perimeter_gaps_without_repeating_rounded_sites,
              test_stripe_metrics_share_local_edge_sites_with_per_light_masks,
              test_stripe_metrics_refine_a_local_peak_without_reweighting_the_field,
              test_stripe_metrics_refine_competing_interior_maxima,
              test_stripe_metrics_rank_interior_peaks_on_the_original_grid,
              test_stripe_metrics_match_direct_neighbours_at_edges_and_masked_sites,
              test_stripe_metrics_reuse_competing_peak_indices_across_lights,
              test_stripe_metrics_find_a_ridge_between_centres_without_reweighting,
              test_stripe_metrics_combine_boundary_spans_with_local_peaks_and_phase_masks,
              test_stripe_metrics_scan_each_interior_site_once_across_lights,
              test_stripe_metrics_refine_each_full_grid_winner_once,
              test_stripe_metrics_batch_span_probes_and_preserve_the_winner,
              test_stripe_metrics_sample_each_inset_site_once_across_lights,
              test_stripe_metrics_gap_ranking_keeps_uv_order,
              test_stripe_metrics_refine_each_lights_strongest_gap_cells,
              test_stripe_metrics_share_refined_axes_without_changing_either_search,
              test_stripe_metrics_batch_local_frames_without_mixing_peaks,
              test_stripe_metrics_refine_only_regular_sites_for_each_light,
              test_stripe_metrics_skip_roundoff_at_a_fold_in_each_sampling_grid,
              test_stripe_metrics_recover_rational_derivatives_at_a_knot_and_seam,
              test_stripe_metrics_preserve_phase_masks_and_area_across_a_diagonal_fold,
              test_stripe_metrics_filter_singular_boundary_sites_per_light,
              test_stripe_metrics_skip_collapsed_edges_before_constructing_a_frame,
              test_stripe_metrics_skip_a_triangular_apex_even_with_roundoff,
              test_stripe_metrics_distinguish_repeated_nurbs_rows_and_singular_corners,
              test_stripe_metrics_keep_stationary_peaks_and_filter_singular_rows,
              test_highlight_cage_linearisation_and_fit,
              test_highlight_fit_reduces_phase_variation_on_a_rippled_scan,
              test_highlight_extra_measurements_limit_grid_and_probe_on_a_side_panel,
              test_highlight_refine_preserves_point_and_rms_limits,
              test_comb_repair_removes_a_turn_added_by_an_off_grid_probe,
              test_comb_repair_polish_does_not_restore_a_turn_between_fixed_stations,
              test_comb_repair_polish_checks_visible_bumps_even_with_one_turn,
              test_comb_repair_smooths_only_the_affected_directions,
              test_comb_repair_stops_on_a_repeated_visible_bump_only,
              test_comb_repair_retries_a_visible_bump_within_the_step_budget,
              test_comb_repair_keeps_the_certificate_of_the_last_accepted_net,
              test_quartic_refinement_limits_local_variation_and_screens_turns,
              test_sixth_sampler_keys_real_coordinates_and_respects_the_byte_limit,
              test_sextic_peak_check_includes_edges_without_changing_quadrature,
              test_sextic_refinement_reduces_concentration_or_keeps_quartic_bound,
              test_rim_quadrature_integrates_tilted_edges_and_preserves_area_rows,
              test_rim_refinement_selects_edges_and_keeps_interior_and_triangle_guards,
              test_bracketing_catches_a_crown_ripple_before_midpoint_subdivision,
              test_comb_screen_accepts_a_native_plane_evaluator,
              test_focus_comb_trials_match_fresh_faces_as_the_height_net_changes,
              test_focus_step_requires_a_second_improvement_and_preserves_rim_fallback,
              test_edge_energy_focus_concentrates_a_step_and_keeps_the_last_certificate,
              test_mixed_start_reuses_only_the_first_matching_projection,
              test_mixed_refinement_freezes_the_projected_peak_across_rounds,
              test_mixed_refinement_balances_peak_and_rms_on_a_crowned_scan,
              test_mixed_rim_matches_separate_face_and_line_integrals_and_complex_steps,
              test_mixed_rim_applies_the_power_correction_only_on_padded_rows,
              test_mixed_rim_freezes_the_projected_peak_and_preserves_the_band,
              test_balanced_mixed_rim_adds_the_face_sixth_power_with_fixed_scale,
              test_mixed_rim_screen_keeps_arc_weights_and_replays_close_calls,
              test_mixed_rim_screen_skips_full_trials_on_a_stalled_crown,
              test_balanced_mixed_face_and_rim_gradients_in_solve_coordinates,
              test_balanced_mixed_rim_recovers_a_stalled_round_and_preserves_the_incumbent,
              test_balanced_mixed_rim_targets_both_peaks_and_keeps_the_certificate_on_rejection,
              test_mixed_adaptive_rim_weights_follow_arc_length_and_both_integrals_must_fall,
              test_mixed_adaptive_rim_selects_edge_peaks_and_keeps_the_triangle_bound,
              test_balanced_rim_reduces_stripe_variation_on_a_crowned_scan,
              test_focus_shortens_a_repeated_edge_step_on_a_crowned_scan,
              test_focus_keeps_the_edge_retry_when_shortening_spreads_variation,
              test_focus_balances_opposing_edge_trials_and_rechecks_the_bound,
              test_focus_peak_probes_compare_both_nets_on_the_same_local_grids,
              test_focus_backtracks_when_a_moving_peak_rises_between_samples,
              test_interior_focus_follows_a_peak_off_the_rim_and_keeps_corner_jets,
              test_interior_focus_returns_to_the_edge_within_the_same_budget,
              test_edge_retry_stops_if_backtracking_reaches_the_triangle_check,
              test_interior_focus_rejection_keeps_the_last_bound_and_stops,
              test_focus_retry_counts_against_budget_and_keeps_last_certified_net,
              test_highlight_refine_reuses_bracket_projections,
              test_highlight_backtrack_projects_the_anchor_after_a_new_constraint,
              test_highlight_repeated_triangle_constraint_keeps_the_certified_net,
              test_triangle_guard_catches_a_bow_between_side_panel_probes,
              test_triangle_refinement_follows_a_moving_peak,
              test_control_prior_interpolates_taper_and_tracks_mesh_scale,
              test_averaging_control_keeps_geometry_without_vertex_pairing,
              test_ripple_band_separates_a_wave_from_a_constant_offset_and_fine_jitter):
        t = time.time()
        f()
        print(f.__name__, round(time.time() - t, 1), "s")
    print("ok")
