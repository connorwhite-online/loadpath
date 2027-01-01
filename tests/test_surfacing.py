"""Freeform surfacing (surfacing.py), its quality checks (surfacequality.py)
and sketch matching (sketchmatch.py)."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loadpath import sketchmatch as SM            # noqa: E402
from loadpath import surfacequality as Q          # noqa: E402
from loadpath import surfacing as S               # noqa: E402


def _tube(top_bulge=0.6):
    """An open elliptical tube along z (periodic in u), bulging a little."""
    u = np.linspace(0, 1, 60, endpoint=False)
    v = np.linspace(0, 1, 30)
    th = 2 * np.pi * u
    R = 20 + 5 * np.sin(np.pi * v * top_bulge)
    X = np.stack([np.c_[R[j] * np.cos(th), 0.7 * R[j] * np.sin(th), np.full(60, 100 * v[j])] for j in range(30)], 1)
    return S.fit_surface(X, (20, 10), uperiodic=True, fair=1e-6)


def _ends(face):
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    def mid(e):
        c = BRepAdaptor_Curve(e)
        return c.Value(0.5 * (c.FirstParameter() + c.LastParameter())).Z()
    be = S.boundary_edges(face)
    return [e for e in be if mid(e) > 50], [e for e in be if mid(e) < 50]


def test_exact_arcs_and_rational_curve_derivatives():
    c = S.arc([1, 2, 3], 7)
    assert c.geom.IsClosed() and c.geom.IsRational()
    assert np.max(np.abs(c.curvature(101) - 1 / 7)) < 1e-13
    t = np.linspace(0, 1, 25)
    for k in (1, 2, 3):
        ref = [c.geom.DN(float(u), k).Coord() for u in t]
        np.testing.assert_allclose(c.derivative(t, k), ref, atol=1e-11, rtol=1e-12)
    a = S.arc([1, 0, 0], [5, 3], x=[0, 2, 0], y=[0, 4, -3], start=np.pi / 2, angle=-np.pi / 2)
    p = a(t)
    np.testing.assert_allclose(p[[0, -1]], [[1, 0, -3], [1, 5, 0]], atol=1e-14)
    assert np.max(np.abs((p[:, 1] / 5) ** 2 + (p[:, 2] / 3) ** 2 - 1)) < 1e-14
    with np.testing.assert_raises(ValueError):
        S.arc([0, 0, 0], 2, y=[-2, 0, 0])


def test_curve_jets_wrap_clip_and_keep_curvature_after_translation():
    P = np.array([[0, 0, 0], [1, 1, 1], [2, 1, 0], [3, 0, 1], [4, -1, 0], [5, 0, 0]])
    t = np.array([-.12, 0, .13, .2, .37, .79, 1, 1.24])
    for periodic in (False, True):
        knots = None if periodic else [0]*4 + [.2, .2] + [1]*4
        u = t % 1 if periodic else np.clip(t, 0, 1)
        for w in (None, [1, .7, 2, 1.2, .8, 1]):
            c = S.Curve(P, periodic=periodic, knots=knots, weights=w)
            for k in range(4):
                ref = [(c.geom.DN(x, k) if k else c.geom.Value(x)).Coord() for x in u]
                np.testing.assert_allclose(c.derivative(t, k), ref, atol=1e-10, rtol=1e-12)
            far = S.Curve(P + 2**32, periodic=periodic, knots=knots, weights=w)
            np.testing.assert_array_equal(c.curvature(), far.curvature())
    assert not np.any(S.Curve(P).derivative(t, 4))


def test_exact_revolution_keeps_rational_profile_and_closed_seams():
    from OCP.BRepCheck import BRepCheck_Analyzer
    from scipy.spatial.transform import Rotation

    profile = S.Curve([[4, 0, 0], [5, 0, 1], [5, 0, 4], [3, 0, 5]], 2,
                      knots=[0, 0, 0, 0.2, 1, 1, 1], weights=[1, 0.8, 1.4, 1])
    origin, axis, angle = np.array([0, 1, 1]), np.array([1, -2, 3]), -5 * np.pi / 6
    s = S.revolve(profile, origin, axis, angle)
    v = np.linspace(0, 1, 21)
    q = np.array([profile.geom.Value(float(t)).Coord() for t in v])
    for u, theta in ((0, 0), (0.5, angle / 2), (1, angle)):
        rot = Rotation.from_rotvec(axis * theta / np.linalg.norm(axis))
        np.testing.assert_allclose(s(u, v)[0], origin + rot.apply(q - origin), atol=1e-13)

    # A torus needs both seams to close, with exact circles in both directions.
    torus = S.revolve(S.arc([6, 0, 0], 2, y=[0, 0, 1]))
    x, y, z = torus(v, v).T
    assert np.abs((np.hypot(x, y) - 6) ** 2 + z ** 2 - 4).max() < 1e-13
    assert torus.geom.IsUClosed() and torus.geom.IsVClosed()
    assert BRepCheck_Analyzer(torus.face()).IsValid()
    with np.testing.assert_raises(ValueError):
        S.revolve(S.arc([0, 0, 0], 2))  # every point sweeps the same circle
    with np.testing.assert_raises(ValueError):
        S.revolve(S.Curve([origin, origin + axis], 1), origin, axis)
    annulus = S.revolve(S.Curve([[1, 0, 0], [3, 0, 0]], 1))
    assert np.max(np.abs(np.linalg.norm(annulus(v, v), axis=2) - (1 + 2 * v))) < 1e-13


def test_nurbs_jets_and_knot_insertion_match_opencascade():
    """Mixed derivatives with coupled weights, including above the v degree."""
    rng = np.random.default_rng(13)
    s = S.Surface(rng.normal(size=(7, 4, 3)), 3, 2, weights=rng.uniform(.5, 1.5, (7, 4)),
                  uknots=[0]*4 + [.12, .12, .76] + [1]*4, vknots=[0]*3 + [.35] + [1]*3)
    r = s.insert_knots(u=[.12, .7], v=[.1, .55])
    assert r.poles.shape == (9, 6, 3)
    u, v = np.array([0, .04, .35, .92, 1]), np.array([.52, .1, .45, 0, 1])
    for a, b in [(0, 0), (1, 0), (0, 1), (0, 2), (2, 1), (1, 2), (0, 3)]:
        ref = np.array([(s.geom.DN(x, y, a, b) if a+b else s.geom.Value(x, y)).Coord()
                        for x, y in zip(u, v)])
        for q in (s, r):
            op = q.rows(u, v, a, b)
            paired = q.derivative(u, v, a, b, grid=False)
            grid = q.derivative(u, v, a, b)
            for val in (paired, grid[np.arange(len(u)), np.arange(len(v))], op @ q.poles.reshape(-1, 3)):
                np.testing.assert_allclose(val, ref, atol=1e-9, rtol=1e-10)
    assert np.allclose(s.rows(.12, v).sum(axis=1), 1)
    assert np.allclose(s.rows(u, .35, 1, 1).sum(axis=1), 0)
    assert np.isclose(s.gram(0, 0).sum(), 1)


def test_sparse_rational_rows_coalesce_repeated_entries():
    from scipy import sparse

    rng = np.random.default_rng(27)
    s = S.Surface(rng.normal(size=(4, 4, 3)), weights=rng.uniform(.5, 1.5, (4, 4)))
    t = np.array([0., .25, .5, 1.])
    # Split each U coefficient across two entries. The derivative rows
    # have different numbers of nonzeros, particularly at the endpoints.
    U, V = {}, {}
    for d in range(4):
        a = sparse.csr_matrix(s._basis("u", t, d))
        U[d] = sparse.csr_matrix((np.repeat(a.data/2, 2), np.repeat(a.indices, 2),
                                  2*a.indptr), shape=a.shape)
        V[d] = s._basis("v", t[::-1], d)
    rows = s._partials(U, V, grid=False, rows=True, order=3, include_lower=True)
    for (du, dv), op in rows.items():
        assert op.has_canonical_format
        paired = s.derivative(t, t[::-1], du, dv, grid=False)
        np.testing.assert_allclose(op @ s.poles.reshape(-1, 3), paired, atol=1.e-9, rtol=1.e-10)
    # Uniform support takes the direct CSR path in _rowkron, which can
    # leave repeated column indices in its result.
    single = s._partials({0: U[0][1:2]}, {0: V[0][1:2]}, grid=False, rows=True)[0, 0]
    assert single.has_canonical_format
    np.testing.assert_array_equal(single.toarray(), rows[0, 0][1:2].toarray())


def test_grid_partials_through_order_three_match_paired_rows():
    # The peak search contracts both the starting poles and a change field.
    rng = np.random.default_rng(13)
    poles = rng.normal(size=(7, 4, 3))
    fields = np.dstack((poles, rng.normal(size=poles.shape)))
    fields.setflags(write=False)
    x, y = np.insert(np.linspace(0, 1, 7), 1, .12), np.linspace(0, 1, 5)
    uv = np.repeat(x, len(y)), np.tile(y, len(x))
    for weights in (None, rng.uniform(.5, 1.5, (7, 4))):
        s = S.Surface(poles, 3, 2, weights=weights, uknots=[0]*4 + [.12, .12, .76] + [1]*4)
        U = {d: s._basis("u", x, d) for d in range(4)}
        V = {d: s._basis("v", y, d) for d in range(4)}
        jets = s._partials(U, V, values=fields, order=3, include_lower=True)
        top = s._partials(U, V, values=fields, order=3)
        # Supply only some of the destinations. Lower orders still
        # participate in the quotient even when the caller omits them.
        buffers = {k: np.empty((6 + int(weights is not None), len(x), len(y))) for k in top}
        packed = s._partials(U, V, values=fields, order=3, planes_out=buffers)
        for k, dest in buffers.items():
            assert np.shares_memory(packed[k], dest)
            np.testing.assert_array_equal(np.moveaxis(dest[:6], 0, -1), top[k])
        assert set(jets) == {(i, j) for i in U for j in V if i+j <= 3}
        assert set(top) == {(i, j) for i, j in jets if i+j == 3}
        # Include fourth-order mixed partials to exercise the general quotient rule.
        general = s._partials(U, V, values=fields, order=4, include_lower=True)
        for (i, j), block in jets.items():
            np.testing.assert_array_equal(block, general[i, j])
            ref = s.rows(*uv, i, j) @ fields.reshape(-1, 6)
            np.testing.assert_allclose(block.reshape(-1, 6), ref, atol=1e-9, rtol=1e-10)
            if i+j == 3:
                np.testing.assert_array_equal(block, top[i, j])


def test_grid_partials_keep_singleton_axes_in_channel_last_views():
    # Perimeter probes can be a single row or column. Keep both grid
    # axes and expose the supplied derivative planes without a copy.
    rng = np.random.default_rng(17)
    poles = rng.normal(size=(5, 4, 3))
    row, column = np.array([.25]), np.linspace(0., 1., 7)
    for weights in (None, rng.uniform(.5, 1.5, (5, 4))):
        s = S.Surface(poles, 3, 3, weights=weights)
        for u, v in ((row, column), (column, row)):
            U = {d: s._basis("u", u, d) for d in range(4)}
            V = {d: s._basis("v", v, d) for d in range(4)}
            dest = np.empty((3 + int(weights is not None), len(u), len(v)))
            block = s._partials(U, V, order=3, planes_out={(2, 1): dest})[2, 1]
            assert block.shape == (len(u), len(v), 3) and np.shares_memory(block, dest)
            np.testing.assert_array_equal(block, np.moveaxis(dest[:3], 0, -1))
            np.testing.assert_array_equal(block, s._partials(U, V, order=3)[2, 1])


def test_from_geom_normalizes_a_private_copy_with_repeated_knots():
    rng = np.random.default_rng(19)
    g = S.Surface(rng.normal(size=(7, 4, 3)), 3, 2, weights=rng.uniform(.5, 1.5, (7, 4)),
                  uknots=[0]*4 + [.25, .25, .5] + [1]*4).geom
    g.Segment(.125, .625, .25, .875)
    s = S.Surface.from_geom(g)
    assert g.Bounds() == (.125, .625, .25, .875)
    assert s.geom.Bounds() == (0., 1., 0., 1.)
    np.testing.assert_array_equal(s.uknots, [0]*4 + [.25, .25, .75] + [1]*4)

    def jet(surface, a, b, i, j):
        p = surface.DN(a, b, i, j) if i+j else surface.Value(a, b)
        return np.array(p.Coord())

    for u, v in [(0., 0.), (.25, .4), (.65, .8), (1., 1.)]:
        x, y = .125 + .5*u, .25 + .625*v
        for i, j in [(0, 0), (1, 0), (0, 1), (1, 1)]:
            ref = jet(g, x, y, i, j) * .5**i * .625**j
            np.testing.assert_allclose(jet(s.geom, u, v, i, j), ref, atol=1e-11, rtol=1e-12)
            np.testing.assert_allclose(s.derivative(u, v, i, j)[0, 0], ref, atol=1e-11, rtol=1e-12)
    other = S.Surface.from_geom(s.geom)
    other.geom.SetUKnot(2, .3)
    assert s.geom.UKnot(2) == .25


def test_from_geom_rebuilds_when_normalization_merges_knots():
    g = S.Surface(np.random.default_rng(7).normal(size=(6, 4, 3))).geom
    # The distinct interior knots 0 and 1 both round to 0.5 in the unit domain.
    g.SetUKnots(S._arr1([-2.**54, 0., 1., 2.**54]))
    s = S.Surface.from_geom(g)
    assert s.geom.Bounds() == (0., 1., 0., 1.)
    assert s.geom.NbUKnots() == 3 and s.geom.UMultiplicity(2) == 2
    np.testing.assert_array_equal(s.uknots, [0]*4 + [.5]*2 + [1]*4)
    np.testing.assert_allclose(s.geom.Value(.75, .25).Coord(), s(.75, .25)[0, 0], atol=1e-12)


def test_nurbs_input_errors_are_caught_before_occ():
    P = np.ones((6, 3, 3))
    for bad in ({"weights": np.zeros((6, 3))}, {"weights": np.ones(6)},
                {"weights": np.full((6, 3), np.nan)}, {"weights": np.full((6, 3), 1e-320)},
                {"udeg": 2.5},
                {"uknots": [0]*3 + [.4]*3 + [1]*3}, {"uknots": [0]*3 + [.5, .2, .6] + [1]*3},
                {"vknots": [0, 0, .1, 1, 1, 1]}):
        with np.testing.assert_raises(ValueError):
            S.Surface(P, vdeg=2, **{"udeg": 2, **bad})
    s = S.Surface(P, 2, 2)
    with np.testing.assert_raises(ValueError):
        s.insert_knots(v=[.5]*3)
    with np.testing.assert_raises(ValueError):
        s.insert_knots(u=0)


def test_surface_layout_cache_does_not_share_mutable_knots():
    poles = np.zeros((7, 6, 3))
    a = S.Surface(poles, 5, 5)
    a.geom.SetUKnot(2, .4)
    a.uknots[6] = .3
    b = S.Surface(poles, 5, 5)
    assert b.uknots[6] == b.geom.UKnot(2) == .5


def test_polynomial_energy_matches_sparse_terms_on_changing_support():
    # Unequal axes, repeated knots, wraparound and vanishing derivatives.
    surfaces = [
        S.Surface(np.zeros((7, 8, 3)), 5, 5, vknots=[0]*6 + [.28, .28] + [1]*6),
        S.Surface(np.zeros((8, 5, 3)), 3, 2, uperiodic=True),
        S.Surface(np.zeros((2, 3, 3)), 1, 1),
    ]
    for s in surfaces:
        n = s.poles.size // 3
        for kind in ("jerk", "bending", (.4, -.2), (0., 0.)):
            expected = S._fairness_matrix(s.gram, n, kind, 31., 9.)
            actual = s.energy(kind, 31., 9.)
            for field in ("indptr", "indices", "data"):
                np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
            actual.data.fill(0.)  # solvers may rescale their result in place
            np.testing.assert_array_equal(s.energy(kind, 31., 9.).data, expected.data)


def test_polynomial_energy_respects_budget_and_coefficient_precision():
    from unittest.mock import patch

    s = S.Surface(np.zeros((6, 7, 3)), 5, 5)
    limit = (6 * 7)**2 * s.poles.itemsize
    with patch.object(s, "_polynomial_energy", wraps=s._polynomial_energy) as packed:
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", limit - 1):
            expected = s.energy("jerk")
        packed.assert_not_called()
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", limit):
            np.testing.assert_array_equal(s.energy("jerk").data, expected.data)
        packed.assert_called_once()

    su = np.longdouble(31)
    expected = S._fairness_matrix(s.gram, 42, "jerk", su, 9.)
    actual = s.energy("jerk", su, 9.)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual.data, expected.data)


def test_panel_rms_and_fairness():
    # A quadratic crown costs no third derivative. A measured ripple does.
    u, v = np.meshgrid(np.linspace(-1, 1, 31), np.linspace(-1, 1, 23), indexing="ij")
    X = np.stack([90*u, 30*v, 4*u**2 + u*v - v**2], axis=-1)
    fit = lambda A, tol: S.fit_panel(A, tol, poles=(9, 8), degree=5)
    assert fit(X, 0.01).fit["maxDeviation"] < 1e-7
    X[:, :, 2] += 0.4 * np.sin(2*np.pi*u)
    tight, loose = fit(X, 0.04), fit(X, 0.15)
    E = S._energy(9, 8, 5, 5, False, False, "jerk", 180, 60)

    def energy(s):
        P = s.poles.reshape(-1, 3)
        return np.sum(P * (E @ P))

    assert energy(loose) < energy(tight)
    assert abs(np.sqrt(np.mean(np.sum((loose.grid(*u.shape)[2] - X)**2, axis=2))) - 0.15) < 1e-9
    assert np.allclose(fit(X * 10 + 900, 1.5).poles, loose.poles * 10 + 900)
    with np.testing.assert_raises_regex(ValueError, "minimum RMS"):
        fit(X, 1e-8)
    with np.testing.assert_raises_regex(ValueError, "poles"):
        fit(X[:4], 0.1)


def test_quintic_panel_keeps_the_crown_between_stations():
    # Interpolating quintic bases magnify roundoff between sample rows.
    # A quadratic is in the nullspace even with double network knots.
    u, v = np.mgrid[-1:1:39j, -1:1:31j]
    X = np.stack([90*u, 30*v, 4*u**2 + u*v - v**2], axis=-1)
    points = X[::2, ::2]
    single = S.fit_panel(points, 0.01, poles=points.shape[:2], degree=5)
    whole, _ = S.fit_panel_grid(points, 0.01, poles=(8, 7), u_seams=[8], v_seams=[7])
    for s in (single, whole):
        np.testing.assert_allclose(s.grid(*u.shape)[2], X, atol=1e-10, rtol=0)


def test_quintic_panel_modes_match_regularized_normal_equations():
    # Same knot layout, different sample counts. Construct the target
    # RMS by solving at a known positive weight, then recover that net.
    for mu, mv in ((13, 17), (31, 24)):
        u, v = np.meshgrid(np.linspace(-1, 1, mu), np.linspace(-1, 1, mv), indexing="ij")
        X = np.stack([60*u, 40*v, u**2 + np.sin(4*u + v + .25)], axis=-1)
        lengths = [np.linalg.norm(np.diff(X, axis=i), axis=-1).sum(axis=i).mean() for i in (0, 1)]
        U = S.basis(9, 5, False, np.linspace(0, 1, mu))
        V = S.basis(8, 5, False, np.linspace(0, 1, mv))
        R = np.kron(U, V)
        E = S._energy(9, 8, 5, 5, False, False, "jerk", *lengths).toarray()
        pts = X.reshape(-1, 3)
        P = np.linalg.solve(R.T @ R + E, R.T @ pts)
        rms = np.linalg.norm(R @ P - pts) / np.sqrt(len(pts))
        s = S.fit_panel(X, rms, (9, 8), degree=5)
        np.testing.assert_allclose(s.poles.reshape(-1, 3), P, atol=1e-7, rtol=0)
        assert s.fit["rmsDeviation"] <= rms


def test_fair_panel_recovers_joint_rms_and_peak_optimum():
    """Construct the solution independently by prescribing its multipliers."""
    from loadpath import freeform
    from loadpath.schema import lint

    u, v = np.mgrid[-1:1:15j, -1:1:13j]
    X = np.stack((80*u + .4*v**4, 50*v + .3*u*v**3, 5*u**4 + 3*v**3 + u*v + u*v**2), axis=-1)
    lengths = [np.linalg.norm(np.diff(X, axis=i), axis=-1).sum(axis=i).mean() for i in (0, 1)]
    R = np.kron(S.basis(8, 5, False, np.linspace(0, 1, 15)), S.basis(7, 5, False, np.linspace(0, 1, 13)))
    E = S._energy(8, 7, 5, 5, False, False, "jerk", *lengths).toarray()
    # Positive RMS weight and an extra multiplier only at the last point.
    # Choosing the limits at equality makes this the unique optimum.
    M = R.T.copy()
    M[:, -1] *= 1.2
    P = np.linalg.solve(M @ R + 1e6 * E, M @ X.reshape(-1, 3))
    d = np.linalg.norm(R @ P - X.reshape(-1, 3), axis=1)
    assert d.argmax() == len(d) - 1
    rms, peak = float(np.sqrt(np.mean(d**2))), float(d[-1])
    spec = dict(points=X.tolist(), poles=[8, 7], degree=5, rmsTolerance=rms, maxDeviation=peak, peakMethod="fair")
    assert not lint({"surfaces": {"panel": spec}}, "freeform")
    fit = freeform._surface(spec)
    assert fit.fit["peakMethod"] == "fair"
    measured = np.linalg.norm(fit.grid(15, 13)[2] - X, axis=2)
    assert measured.max() <= peak and np.mean(measured**2) <= rms**2
    np.testing.assert_allclose(fit.poles.reshape(-1, 3), P, atol=1e-7, rtol=0)

    with np.testing.assert_raises_regex(ValueError, "degree=5"):
        freeform._surface(dict(spec, degree=3))
    with np.testing.assert_raises_regex(ValueError, "peakMethod"):
        freeform._surface(dict(points=X.tolist(), peakMethod="fair"))


def test_fair_panel_with_only_point_constraints_active():
    # The jerk gradient of Z on quintics is proportional to the third
    # difference at u = 0, 1/3, 2/3, 1 integrated along v. All six closed
    # Newton-Cotes weights are positive, so the signed offsets below
    # supply exactly the opposing gradient with nonnegative multipliers.
    u, v = np.mgrid[0:1:13j, 0:1:6j]
    Z = u * (u - 1) * (2*u - 1) * (3*u**2 - 3*u - 4)
    X = np.stack([100*u, 60*v, Z], axis=-1)
    X[::4, :, 2] += .1 * np.array([1, -1, 1, -1])[:, None]
    f = S.fit_panel(X, 1., (6, 6), degree=5, max_deviation=.1, peak_method="fair")
    assert f.fit["maxDeviation"] <= .1 and f.fit["rmsDeviation"] < .1
    np.testing.assert_allclose(f.grid(13, 6)[2][:, :, 2], Z, atol=1e-8, rtol=0)


def test_fair_network_keeps_join_and_rotates_with_samples():
    from scipy.spatial.transform import Rotation
    from unittest.mock import patch

    u, v = np.mgrid[-1:1:25j, -1:1:21j]
    X = np.stack((80*u + .4*v**4, 50*v + .3*u*v**3, 5*u**4 + 3*v**3 + u*v + u*v**2), axis=-1)
    opts = dict(poles=(8, 8), u_seams=[12], v_seams=[11], max_deviation=.5, peak_method="fair")
    whole, faces = S.fit_panel_grid(X, .25, **opts)
    d = np.linalg.norm(whole.grid(25, 21)[2] - X, axis=2)
    assert d.max() <= .5 and np.sqrt(np.mean(d**2)) <= .25
    np.testing.assert_array_equal(faces[0][0].poles[:, -1], faces[0][1].poles[:, 0])
    R = Rotation.from_rotvec([.3, -.2, .1]).as_matrix()
    moved, _ = S.fit_panel_grid(X @ R + 700, .25, **opts)
    np.testing.assert_allclose(moved.poles, whole.poles @ R + 700, atol=1e-7, rtol=0)
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 0):
        with np.testing.assert_raises_regex(ValueError, "dense panel basis"):
            S.fit_panel_grid(X, .25, **opts)
    # The quartic itself fits exactly. Add a spike outside the spline
    # space so the minimum RMS alone proves the peak bound impossible.
    X[6, 7, 2] += 1.
    with np.testing.assert_raises_regex(ValueError, "maximum error"):
        S.fit_panel_grid(X, .25, **dict(opts, max_deviation=1e-12))


def test_extra_peak_samples_on_a_quadratic_and_unequal_grid():
    # The grid alone is a perfect quadratic. A measurement between
    # stations needs a correction even when the RMS multiplier is zero.
    u, v = np.mgrid[0:1:21j, 0:1:23j]

    def crown(a, b):
        return np.stack((60*a, 120*b, 4*a*a - 2*a*b + 5*b), axis=-1)

    X = crown(u, v)
    a, b = .333, .678
    observation = np.r_[a, b, crown(a, b) + [0., 0., .16]]
    samples = np.stack([observation, observation, [1., 0., *X[-1, 0]]])
    opts = dict(max_deviation=.1, peak_method="fair", peak_samples=samples)
    for rms in (.1, .01):
        whole, parts = S.fit_panel_grid(X, rms, poles=(7, 7), u_seams=[10], v_seams=[9], **opts)
        err = np.linalg.norm(whole.grid(21, 23)[2] - X, axis=-1)
        point = parts[0][1](2*a, (22*b - 9)/13)[0, 0]
        miss = np.linalg.norm(point - observation[2:])
        assert .09999 < miss <= .1 and err.max() < miss
        assert np.sqrt(np.mean(err**2)) <= rms
        assert whole.fit["peakSampleCount"] == len(samples)
        assert whole.fit["peakSampleMax"] == whole.fit["maxDeviation"]
        np.testing.assert_allclose([whole.fit["peakSampleMax"], whole.fit["gridMaxDeviation"],
                                    whole.fit["meanDeviation"]], [miss, err.max(), err.mean()], atol=1e-10)
    from loadpath import freeform
    from loadpath.schema import lint
    spec = dict(points=X.tolist(), degree=5, rmsTolerance=.1, maxDeviation=.1, peakMethod="fair",
                peakSamples=samples.tolist())
    assert not lint({"surfaces": {"panel": spec}}, "freeform")
    p = freeform._surface(spec)
    assert np.linalg.norm(p(a, b)[0, 0] - observation[2:]) <= .1
    with np.testing.assert_raises_regex(ValueError, "peakSamples"):
        freeform._surface(dict(spec, peakMethod="backoff"))
    with np.testing.assert_raises_regex(ValueError, "peak_method"):
        S.fit_panel(X, .1, degree=5, max_deviation=.1, peak_samples=samples)
    for bad in ([], [[0., 0., 0.]], [[1., 2., 0., 0., 0.]], [[.3, .3, 0., np.inf, 0.]]):
        with np.testing.assert_raises_regex(ValueError, "peak_samples"):
            S.fit_panel(X, .1, degree=5, **dict(opts, peak_samples=bad))


def test_panel_energy_reuses_only_small_uniform_terms_before_scaling():
    from unittest.mock import patch
    S._uniform_energy_term.cache_clear()
    net = (7, 8, 5, 5, False, False, "jerk")
    first = S._energy(*net, 10., 20., dense=True)
    first *= 0  # Fitters rescale the energy in place.
    other = S._energy(*net, 30., 10., dense=True)
    np.testing.assert_allclose(other, S._energy(*net, 30., 10.).toarray())
    info = S._uniform_energy_term.cache_info()
    assert info.hits == info.misses == 4
    custom = S._flat_knots(7, 5, False)
    custom[6] = .25
    skew = dict(knots=(custom, None))
    np.testing.assert_allclose(S._energy(*net, dense=True, **skew), S._energy(*net, **skew).toarray())
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", other.nbytes - 1):
        np.testing.assert_array_equal(S._energy(*net, 30., 10., dense=True), other)
    assert S._uniform_energy_term.cache_info() == info


def test_panel_energy_reuses_strip_and_square_grids_within_one_byte_budget():
    from unittest.mock import patch

    cache = S._uniform_energy_term
    cache.cache_clear()
    # Dense retries alternate strip directions and trade a row for a
    # column. Larger grids should still fit beside those twenty terms.
    layouts = [(16, 6), (6, 16), (11, 9), (9, 11), (10, 10), (14, 14), (14, 15), (15, 14)]
    for nu, nv in layouts:
        S._energy(nu, nv, 5, 5, False, False, "jerk", dense=True)
    for nu, nv in layouts:
        args = (nu, nv, 5, 5, False, False, "jerk", 140., 25.)
        actual = S._energy(*args, dense=True)
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 0):
            np.testing.assert_array_equal(actual, S._energy(*args, dense=True))
    info = cache.cache_info()
    assert info.hits == info.misses == 4 * len(layouts)

    # At full size only sixteen products fit. Touch the first grid
    # again so the second, least recently used grid must go.
    cache.cache_clear()
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 60**2 * np.dtype(float).itemsize):
        def energy(nu):
            S._energy(nu, 60 // nu, 3, 3, False, False, "jerk", dense=True)

        for nu in (4, 5, 6, 10, 4, 12, 4):
            energy(nu)
        assert cache.cache_info().currsize == 16
        assert cache.cache_info().hits == 8
        energy(5)
        assert cache.cache_info().misses == 24
    cache.cache_clear()


def test_dense_panel_rows_preserve_scaled_products_at_knots():
    from unittest.mock import patch

    # Mixed spans and both sides of an interior knot. A zero outside
    # one support can multiply a negative derivative on the other axis.
    t = np.array([0., .125, np.nextafter(.5, 0.), .5, np.nextafter(.5, 1.), .9, 1.])
    for du, dv in ((0, 0), (1, 0), (0, 3), (2, 1)):
        U = S.basis(9, 5, False, t, du)
        V = S.basis(11, 5, False, t[::-1], dv)
        scale = 37.3**du * 8.7**dv
        expected = (U[:, :, None] * V[:, None, :]).reshape(len(t), -1) / scale
        actual = S._panel_rows(U, V, scale)
        assert actual.shape == expected.shape and actual.flags.c_contiguous
        assert actual.tobytes() == expected.tobytes()
        with patch.object(S, "_panel_row_kernel", return_value=None):
            assert S._panel_rows(U, V, scale).tobytes() == expected.tobytes()

    # A failed compiled product must still honour NumPy's error mode.
    with np.errstate(over="raise"), np.testing.assert_raises(FloatingPointError):
        S._panel_rows(np.array([[np.finfo(float).max]]), np.array([[2.]]))


def test_trim_jerk_uses_physical_areas_and_mixed_derivatives():
    from unittest.mock import patch

    # Quintic Bernstein coefficients for z = x^4 + x^2 y, on a 2 by 3
    # rectangle. The squared jerk at each corner is (24x)^2 + 3(2)^2.
    i, j = np.mgrid[:6, :6]
    h = 2**4 * i*(i-1)*(i-2)*(i-3)/120 + 2**2 * i*(i-1)/20 * (3*j/5)
    u = np.array([0., 1., .5, 0., 1.])
    v = np.array([0., 0., 1., 1., 1.])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    values = (24*2*u)**2 + 12
    expected = values[faces].mean(axis=1) @ [3., 1.5]
    E = S._trim_jerk(6, 6, u, v, 2., 3., faces)
    np.testing.assert_allclose(h.ravel() @ E @ h.ravel(), expected)
    # Reverse the winding and split into two full blocks and a partial one.
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 2 * 36 * u.itemsize):
        blocked = S._trim_jerk(6, 6, u, v, 2., 3., faces[:, ::-1])
    np.testing.assert_allclose(blocked, E, atol=1e-11)


def test_scattered_panel_fairing_spends_only_the_requested_error():
    # A tilted paraboloid lies in the null space of the jerk energy.
    x, y = np.meshgrid(np.linspace(-20, 20, 17), np.linspace(-10, 10, 13))
    z = x*x/200 + y*y/100
    frame = np.array([[1, 0, 0], [0, .8, .6], [0, -.6, .8]])
    P = np.column_stack((x.ravel(), y.ravel(), z.ravel())) @ frame + [100, -20, 300]
    exact = S.fit_scattered_panel(P, rms_tolerance=0.1)
    assert exact.fit["maxDeviation"] < 1e-8
    u = np.linspace(0, 1, 11)
    a, b, h = ((exact(u, u).reshape(-1, 3) - [100, -20, 300]) @ frame.T).T
    assert np.max(np.abs(h - a*a/200 - b*b/100)) < 1e-8

    P += (.3 * np.cos(x.ravel() / 4))[:, None] * frame[2]
    smooth = S.fit_scattered_panel(P, rms_tolerance=.05)
    assert .05 - 1e-8 < smooth.fit["rmsDeviation"] <= .05
    scaled = S.fit_scattered_panel(1000 * P, rms_tolerance=50)
    assert np.allclose(scaled.poles / 1000, smooth.poles)
    # Fewer samples than poles: the energy must make the same choice
    # for the unconstrained modes in both dense and sparse assembly.
    from unittest.mock import patch
    small = S.fit_scattered_panel(P[::3], .05)
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 0):
        sparse = S.fit_scattered_panel(P[::3], .05)
    assert small.fit["rmsDeviation"] <= .05 and sparse.fit["rmsDeviation"] <= .05
    np.testing.assert_allclose(small.poles, sparse.poles, atol=1e-8, rtol=0)
    # Force a partial final block, preserving the full set of samples.
    many = np.tile(P, (3, 1))
    full = S.fit_scattered_panel(many, .05)
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 400 * 100 * P.itemsize):
        blocked = S.fit_scattered_panel(many, .05)
    assert .05 - 1e-8 < blocked.fit["rmsDeviation"] <= .05
    np.testing.assert_allclose(blocked.poles, full.poles, atol=1e-8, rtol=0)
    with np.testing.assert_raises_regex(ValueError, "unreachable"):
        S.fit_scattered_panel(P, rms_tolerance=1e-6, poles=(6, 6))
    with np.testing.assert_raises(ValueError):
        S.fit_scattered_panel(np.arange(30).reshape(10, 3), rms_tolerance=.05)


def test_scattered_tilt_bound_covers_a_ridge_between_flat_samples():
    # z = u²(1-u)². Endpoints and midpoint all have zero slope.
    i, j = np.mgrid[:6, :6]
    h = i*(i-1)*(5-i)*(4-i)/120
    s = S.Surface(np.stack((i/5, j/5, h), axis=2), 5, 5)
    t = np.array([0., .5, 1.])
    np.testing.assert_allclose(s.derivative(t, t, 1, 0)[..., 2], 0., atol=1e-15)
    # The maximum slope occurs at u = (3 ± sqrt(3))/6.
    peak = np.degrees(np.arctan(np.sqrt(3)/9))
    assert peak <= S._panel_tilt_bound(s, np.eye(3)) < 90.


def test_scattered_tilt_includes_cross_axis_drift_in_world_poles():
    # Shear changes the normal even though the two height differences
    # are unchanged. The gradient in physical XY is (.3, -.15).
    i, j = np.mgrid[:6, :6] / 5.
    poles = np.stack((i + .5*j, j, .3*i), axis=2)
    s = S.Surface(poles, 5, 5)
    expected = np.degrees(np.arctan(np.hypot(.3, .15)))
    np.testing.assert_allclose(S._panel_tilt_bound(s, np.eye(3)), expected, atol=1e-12, rtol=0)
    with np.testing.assert_raises_regex(ValueError, "tangent"):
        S._panel_tilt_bound(S.Surface(poles[::-1], 5, 5), np.eye(3))


def test_scattered_tilt_uses_physical_axes_and_rejects_bad_limits():
    x, y = np.meshgrid(np.linspace(-20, 20, 17), np.linspace(-10, 10, 13))
    frame = np.array([[1, 0, 0], [0, .8, .6], [0, -.6, .8]])
    p = np.column_stack((x.ravel(), y.ravel(), (x*x/200 + y*y/100).ravel())) @ frame
    # Both partial derivatives reach magnitude .2 at a corner.
    angle = np.degrees(np.arctan(np.hypot(.2, .2)))
    for scale in (1., 1000.):
        points = scale * (p + [100, -20, 300])
        s = S.fit_scattered_panel(points, scale*.1, (8, 7), max_tilt_deg=angle+1)
        np.testing.assert_allclose(s.fit["tiltBoundDeg"], angle, rtol=0, atol=1e-8)
        with np.testing.assert_raises_regex(ValueError, "max_tilt_deg"):
            S.fit_scattered_panel(points, scale*.1, (8, 7), max_tilt_deg=angle-1)
    for limit in (0, 90, -1, np.nan, np.inf):
        with np.testing.assert_raises_regex(ValueError, "max_tilt_deg"):
            S.fit_scattered_panel(p, .1, max_tilt_deg=limit)
    for cap in ((9, 10), (10, 9), (10, 10.5), (12,)):
        with np.testing.assert_raises_regex(ValueError, "max_poles"):
            S.fit_scattered_panel(p, .1, max_tilt_deg=20., max_poles=cap)
    with np.testing.assert_raises_regex(ValueError, "max_tilt_deg"):
        S.fit_scattered_panel(p, .1, max_poles=(12, 12))


def test_scattered_tilt_retries_a_larger_net_and_rechecks_refinement():
    x, y = np.meshgrid(np.linspace(-20, 20, 17), np.linspace(-10, 10, 13))
    p = np.column_stack((x.ravel(), y.ravel(), .3*np.cos(x.ravel()/5)))
    with np.testing.assert_raises_regex(ValueError, "max_tilt_deg"):
        S.fit_scattered_panel(p, .05, (6, 6), max_tilt_deg=3.)
    s = S.fit_scattered_panel(p, .05, (6, 6), max_tilt_deg=3., max_poles=(9, 6))
    plain = S.fit_scattered_panel(p, .05, (7, 6))
    np.testing.assert_array_equal(s.poles, plain.poles)
    assert s.fit["tiltBoundDeg"] <= s.fit["maxTiltDeg"] == 3.
    assert s.fit["rmsDeviation"] <= .05
    # The unguarded refinement sharpens the crest past the tilt limit.
    axes = s._scattered[1]
    full = next(S.scattered_refinements(p, plain))
    assert S._panel_tilt_bound(full, axes) > 3.
    trial = next(S.scattered_refinements(p, s))
    assert trial.fit["tiltBoundDeg"] == S._panel_tilt_bound(trial, axes) <= 3.
    assert trial.fit["maxDeviation"] < s.fit["maxDeviation"]


def test_scattered_tilt_retries_a_tighter_rectangle_without_changing_the_plane():
    from scipy.spatial import Delaunay
    from loadpath.panelerror import triangle_peak

    # Extra points on the diagonal skew the principal axes. On z = y²/80
    # the true rectangle only reaches |y| = 8, but the PCA corners go past 10.
    x, y = np.meshgrid(np.arange(-10., 11., 2.), np.arange(-8., 9., 2.))
    d = np.arange(-7., 8., 2.)
    x, y = np.r_[x.ravel(), d], np.r_[y.ravel(), d]
    triangles = Delaunay(np.column_stack((x, y))).simplices
    frame = np.array([[1, 0, 0], [0, .8, .6], [0, -.6, .8]])
    p = np.column_stack((x, y, y*y/80)) @ frame + [100, -20, 300]
    with np.testing.assert_raises_regex(ValueError, "max_tilt_deg"):
        S.fit_scattered_panel(p, .01, (6, 6), max_tilt_deg=13.)
    s = S.fit_scattered_panel(p, .01, (6, 6), max_tilt_deg=13., max_poles=(7, 6),
                              triangles=triangles, max_deviation=.02, triangle_precision=.0001)
    assert s.fit["reoriented"] and s.fit["poles"] == [6, 6]
    np.testing.assert_allclose(s._scattered[4:6], [20., 16.], rtol=0, atol=1e-12)
    np.testing.assert_allclose(abs(s._scattered[1] @ frame.T), np.eye(3), atol=1e-12)
    np.testing.assert_allclose(s.fit["tiltBoundDeg"], np.degrees(np.arctan(.2)), atol=1e-9, rtol=0)
    np.testing.assert_allclose(s(*s.sample_uv.T, grid=False), p, rtol=0, atol=1e-10)
    peak = triangle_peak(s.face(), p, triangles, s.sample_uv, .00001)
    assert peak["upper"] <= .02
    with np.testing.assert_raises_regex(ValueError, "max_tilt_deg"):
        S.fit_scattered_panel(p, .01, (6, 6), max_tilt_deg=11., max_poles=(7, 6))


def test_scattered_tilt_keeps_a_passing_principal_frame_without_a_box_search():
    from unittest.mock import patch

    x, y = np.meshgrid(np.arange(7.), np.arange(5.))
    p = np.column_stack(((x + y).ravel(), y.ravel(), (.01*x*y).ravel()))
    base = S.fit_scattered_panel(p, .01, (6, 6), max_tilt_deg=20.)
    with patch.object(S, "_tight_panel_axes", side_effect=AssertionError):
        trial = S.fit_scattered_panel(p, .01, (6, 6), max_tilt_deg=20., max_poles=(8, 8))
    np.testing.assert_array_equal(trial.sample_uv, base.sample_uv)
    np.testing.assert_array_equal(trial.poles, base.poles)
    assert trial.fit == base.fit


def test_scattered_ripple_energy_counts_mixed_fourth_derivatives_in_physical_units():
    # Quintic Bernstein coefficients of x^2 y^2 on a 2 by 3 rectangle.
    # The squared jerk is 48(x^2 + y^2). All six permutations of xxyy
    # contribute 4^2 to the fourth-order term, weighted by (pi/2pi)^2.
    i, j = np.mgrid[:6, :6]
    h = (2**2 * i*(i-1)/20 * 3**2 * j*(j-1)/20).ravel()
    E = S._scattered_energy(6, 6, 2., 3., np.pi)
    expected = 2 * 3 * (16 * (2**2 + 3**2) + 6 * 4**2 / 4)
    np.testing.assert_allclose(h @ E @ h, expected, rtol=1e-12)


def test_scattered_ripple_wavelength_reduces_short_waves_at_fixed_rms():
    from unittest.mock import patch
    from loadpath import classa, panelerror

    x, y = np.meshgrid(np.linspace(-20, 20, 21), np.linspace(-10, 10, 13))
    z = .3*np.cos(x/4) + .04*np.cos(2*np.pi*x/8) + y*y/500
    p = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    base = S.fit_scattered_panel(p, .05)
    smooth = S.fit_scattered_panel(p, .05, ripple_wavelength=8.)
    assert "rippleWavelength" not in base.fit and smooth.fit["rippleWavelength"] == 8.
    assert .05 - 1e-8 < smooth.fit["rmsDeviation"] <= .05
    centre, axes, _, _, sx, sy, _ = base._scattered
    E = S._scattered_energy(10, 10, sx, sy, 8.) - S._scattered_energy(10, 10, sx, sy, None)

    def fourth(s):
        h = ((s.poles - centre) @ axes[2]).ravel()
        return h @ E @ h

    assert fourth(smooth) < fourth(base)
    # Either principal axis can reverse on scaling. Compare at the
    # original sample sites, including the reweighted refinement.
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 0):
        scaled = S.fit_scattered_panel(1000*p, 50., ripple_wavelength=8000.)

    def sites(s):
        return classa._face_eval(s.face()).derivs(s.sample_uv, order=0)[0, 0]

    np.testing.assert_allclose(sites(scaled)/1000, sites(smooth), atol=1e-8, rtol=0)
    trial = next(S.scattered_refinements(p, smooth))
    large = next(S.scattered_refinements(1000*p, scaled))
    np.testing.assert_allclose(sites(large)/1000, sites(trial), atol=1e-8, rtol=0)

    # The unconstrained peak exceeds the RMS budget. Project both fits
    # onto the same whole-triangle bound, keeping the wavelength penalty.
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    faces = (i[:, None, None] + [[0, 1, 21], [21, 1, 22]]).reshape(-1, 3)
    limits = dict(max_deviation=.05, peak_method="project", triangles=faces, triangle_precision=.0001)
    capped = S.fit_scattered_panel(p, .05, ripple_wavelength=8., **limits)
    assert fourth(capped) < fourth(S.fit_scattered_panel(p, .05, **limits))
    assert panelerror.triangle_peak(capped.face(), p, faces, capped.sample_uv, .00005)["upper"] <= .05

    for invalid in (0., -1., np.nan, np.inf):
        with np.testing.assert_raises_regex(ValueError, "ripple_wavelength"):
            S.fit_scattered_panel(p, .05, ripple_wavelength=invalid)


def test_scattered_edge_jerk_integrates_normal_derivatives_along_each_side():
    # Quintic Bernstein coefficients of h = x^4 y + 2 x y^3.
    # hxxx = 24xy contributes only at x = sx. hyyy = 12x contributes
    # at both y ends. Neither tangential nor mixed terms belong here.
    sx, sy, width = 2., 3., .7
    i, j = np.mgrid[:6, :6]
    x4 = sx**4 * i*(i-1)*(i-2)*(i-3)/120
    y3 = sy**3 * j*(j-1)*(j-2)/60
    h = (x4 * sy*j/5 + 2 * sx*i/5 * y3).ravel()
    expected = width * ((24*sx)**2 * sy**3/3 + 2 * 12**2 * sx**3/3)
    args = 6, 6, sx, sy, np.pi
    base = S._scattered_energy(*args)
    for dense in (True, False):
        E = S._scattered_energy(*args, edge_jerk_width=width, dense=dense)
        diff = (E if dense else E.toarray()) - base
        np.testing.assert_allclose(h @ diff @ h, expected, rtol=1e-11)


def test_scattered_edge_jerk_preserves_physical_scale_through_refinement():
    from unittest.mock import patch
    from loadpath import classa

    x, y = np.meshgrid(np.linspace(-20, 20, 21), np.linspace(-10, 10, 13))
    z = .3*np.cos(x/4) + .04*np.cos(2*np.pi*x/8) + y*y/500
    p = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    base = S.fit_scattered_panel(p, .05, ripple_wavelength=8.)
    fair = S.fit_scattered_panel(p, .05, ripple_wavelength=8., edge_jerk_width=2.)
    assert "edgeJerkWidth" not in base.fit and fair.fit["edgeJerkWidth"] == 2.
    assert fair.fit["rmsDeviation"] <= .05
    centre, axes, _, _, sx, sy, _ = fair._scattered
    args = 10, 10, sx, sy, None
    rim = S._scattered_energy(*args, edge_jerk_width=1.) - S._scattered_energy(*args)

    def edge(s):
        h = ((s.poles - centre) @ axes[2]).ravel()
        return h @ rim @ h

    assert edge(fair) < edge(base)
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 0):
        scaled = S.fit_scattered_panel(1000*p, 50., ripple_wavelength=8000., edge_jerk_width=2000.)

    def sites(s):
        return classa._face_eval(s.face()).derivs(s.sample_uv, order=0)[0, 0]

    np.testing.assert_allclose(sites(scaled)/1000, sites(fair), atol=1e-8, rtol=0)
    trial = next(S.scattered_refinements(p, fair))
    large = next(S.scattered_refinements(1000*p, scaled))
    np.testing.assert_allclose(sites(large)/1000, sites(trial), atol=1e-8, rtol=0)
    for invalid in (0., -1., np.nan, np.inf):
        with np.testing.assert_raises_regex(ValueError, "edge_jerk_width"):
            S.fit_scattered_panel(p, .05, edge_jerk_width=invalid)


def test_scattered_panel_peak_cap_checks_every_sample():
    from loadpath import classa

    x, y = np.meshgrid(np.linspace(-20, 20, 17), np.linspace(-10, 10, 13))
    P = np.column_stack((x.ravel(), y.ravel(), .3*np.cos(x.ravel()/4)))
    original = S.fit_scattered_panel(P, .05)
    peak = .5*original.fit["maxDeviation"]
    capped = S.fit_scattered_panel(P, .05, max_deviation=peak)
    assert capped.fit["maxDeviation"] <= peak == capped.fit["maxDeviationLimit"]
    assert capped.fit["rmsDeviation"] <= .05
    xyz = classa._face_eval(S.face(capped)).derivs(capped.sample_uv, order=0)[0, 0]
    errors = np.linalg.norm(xyz - P, axis=1)
    np.testing.assert_allclose(errors.max(), peak, atol=1e-10)
    np.testing.assert_allclose(np.sqrt(np.mean(errors**2)), capped.fit["rmsDeviation"], atol=1e-10)
    # Also exercise the endpoint where the RMS constraint alone accepts a quadratic.
    loose = S.fit_scattered_panel(P, 1., max_deviation=peak)
    assert loose.fit["maxDeviation"] <= peak
    with np.testing.assert_raises_regex(ValueError, "least-squares peak"):
        S.fit_scattered_panel(P, 1., poles=(6, 6), max_deviation=1e-8)
    for invalid in (0, np.inf, np.nan):
        with np.testing.assert_raises_regex(ValueError, "max_deviation"):
            S.fit_scattered_panel(P, .05, max_deviation=invalid)


def test_scattered_refinements_hold_actual_error_and_preserve_the_parameter_plane():
    from unittest.mock import patch
    from loadpath import classa

    x, y = np.meshgrid(np.linspace(-20, 20, 17), np.linspace(-10, 10, 13))
    P = np.column_stack((x.ravel(), y.ravel(), .3*np.cos(x.ravel()/4)))
    frame = np.array([[1, 0, 0], [0, .8, .6], [0, -.6, .8]])
    P = P @ frame + [100, -20, 300]
    # Loose RMS accepts the minimum-jerk quadratic. A peak cap forces
    # a finite weight even though the RMS constraint stays inactive.
    assert not list(S.scattered_refinements(P, S.fit_scattered_panel(P, 1.)))
    base = S.fit_scattered_panel(P, 1., max_deviation=.05)
    poles = base.poles.copy()
    trials = S.scattered_refinements(P, base)
    first, second = next(trials), next(trials)
    np.testing.assert_allclose(second.poles, (poles + first.poles)/2)
    np.testing.assert_array_equal(base.poles, poles)
    for s in (first, second):
        np.testing.assert_array_equal(s.sample_uv, base.sample_uv)
        xyz = classa._face_eval(S.face(s)).derivs(s.sample_uv, order=0)[0, 0]
        delta = (xyz - P) @ frame.T
        np.testing.assert_allclose(delta[:, :2], 0, atol=1e-10)
        err = np.abs(delta[:, 2])
        assert s.fit["maxDeviationLimit"] == .05 and s.fit["rmsTolerance"] == 1.
        assert s.fit["rmsDeviation"] <= base.fit["rmsDeviation"]
        assert s.fit["maxDeviation"] < base.fit["maxDeviation"]
        np.testing.assert_allclose([err.max(), np.sqrt(np.mean(err**2))],
                                   [s.fit["maxDeviation"], s.fit["rmsDeviation"]], atol=1e-10)
    # Force multiple design matrix blocks and change length units.
    scaled = S.fit_scattered_panel(1000*P, 1000., max_deviation=50.)
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 30 * 100 * P.itemsize):
        other = next(S.scattered_refinements(1000*P, scaled))
    np.testing.assert_allclose(other.poles/1000, first.poles, atol=1e-7, rtol=0)
    with np.testing.assert_raises_regex(ValueError, "order"):
        next(S.scattered_refinements(P[::-1], base))


def test_scattered_projection_drops_an_interior_multiplier_then_adds_a_contact():
    # The first two samples pin the first two mode coordinates to 1 and .5.
    # The third forces the second multiplier negative, releasing that sample.
    # The resulting correction exposes the fourth, on the opposite side.
    modes = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., .5, .25, 0.], [0., 0., .5, 1.]])
    target = 1 - np.sqrt(np.finfo(float).eps)
    z = np.array([1 + target, .5 + target, .375 + target, -target])
    h, rms = S._project_heights(np.zeros(4), z, 1., lambda p: p, np.eye(4).__getitem__, modes)
    # Signed multipliers certify the minimum. Only the released sample
    # has slack, and the modal displacement is the weighted sum of rows.
    expected = modes @ (modes.T @ [1., 0., 1.25, -.125])
    np.testing.assert_allclose(h, expected, rtol=0, atol=1e-14)
    assert np.max(abs(h - z)) <= 1.
    np.testing.assert_allclose(rms, np.sqrt(np.mean((expected - z)**2)), rtol=0, atol=1e-14)


def test_scattered_projection_checks_the_last_pivot_before_trying_bounded_residuals():
    from unittest.mock import patch

    # The first site hits its upper limit, then its neighbour releases
    # it. The last pivot restores it at the lower limit. Multipliers
    # 1 and 7 certify the minimum at those final heights.
    modes = np.array([[-3., 1.], [1., 0.]])
    expected = modes @ (modes.T @ [1., 7.])
    target = 1 - np.sqrt(np.finfo(float).eps)
    z = expected + target
    with patch("scipy.optimize.lsq_linear", side_effect=AssertionError):
        h, rms = S._project_heights(np.zeros(2), z, 1., lambda p: p, np.eye(2).__getitem__, modes)
    np.testing.assert_allclose(h, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(rms, target, rtol=0, atol=1e-14)


def test_scattered_projection_certifies_a_fully_binding_residual_box():
    from scipy.optimize import lsq_linear
    from unittest.mock import patch

    # These three returning contacts exhaust the pivots. Every site
    # binds, including sites whose final side opposes the initial error.
    modes = np.kron(np.eye(3), [[-3., 1.], [1., 0.]])
    dual = np.array([1., 7., -1., -6., 1., 5.])
    expected = modes @ (modes.T @ dual)
    target = 1 - np.sqrt(np.finfo(float).eps)
    z = expected + target * np.sign(dual)
    args = np.zeros(6), z, 1., lambda p: p, np.eye(6).__getitem__, modes
    active = []
    with patch("scipy.optimize.lsq_linear", side_effect=AssertionError):
        for _ in range(2):
            h, rms = S._project_heights(*args, active=active)
            np.testing.assert_allclose(h, expected, rtol=0, atol=1e-14)
            np.testing.assert_allclose(rms, target, rtol=0, atol=1e-14)
            np.testing.assert_array_equal(active[0].signs, -np.sign(dual))

    # Even with the right signs, a rounded correction outside the cap
    # must retry bounded least squares and refactor the contacts.
    qr = np.linalg.qr

    def rounded(a, **kwargs):
        if kwargs.get("mode") == "r" or solve.called:
            return qr(a, **kwargs)
        q, r = qr(a, **kwargs)
        q *= 1 - np.sqrt(np.finfo(float).eps)
        return q, r

    with patch("scipy.optimize.lsq_linear", wraps=lsq_linear) as solve, patch("numpy.linalg.qr", rounded):
        h, _ = S._project_heights(*args)
        solve.assert_called_once()
        np.testing.assert_allclose(h, expected, rtol=0, atol=1e-14)


def test_scattered_projection_recovers_opposite_contacts_and_checks_the_proposal():
    from unittest.mock import patch

    # Three returning contacts exhaust the pivot search. Include both
    # signs, a slack site and a free mode outside the sampled subspace.
    modes = np.eye(8)
    modes[:6, :6] = np.kron(np.eye(3), [[-3., 1.], [1., 0.]])
    dual = np.array([1., 7., -1., -6., 1., 5., 0., 0.])
    expected = modes @ (modes.T @ dual)
    target = 1 - np.sqrt(np.finfo(float).eps)
    z = expected[:7] + target * np.sign(dual[:7])
    z[-1] = .25
    args = np.zeros(8), z, 1., lambda p: p[:7], np.eye(8).__getitem__, modes
    for cache in ({"active": []}, {"path": []}):
        for _ in range(2):
            h, rms = S._project_heights(*args, **cache)
            np.testing.assert_allclose(h, expected, rtol=0, atol=1e-14)
            assert np.max(abs(h[:7] - z)) <= 1.
            np.testing.assert_allclose(rms, np.sqrt((6*target**2 + .25**2)/7), rtol=0, atol=1e-14)

    # Omit five contacts, then give the remaining one the wrong sign.
    # A reported success must pass both the peak and multiplier checks.
    with patch("scipy.optimize.lsq_linear") as solve:
        solve.return_value.success = True
        solve.return_value.active_mask = np.array([0, -1, 0, 0, 0, 0, 0])
        with np.testing.assert_raises_regex(ValueError, "could not resolve max_deviation"):
            S._project_heights(*args)
        solve.return_value.active_mask[1] = 1
        with np.testing.assert_raises_regex(ValueError, "fresh projection"):
            S._project_heights(*args)


def test_scattered_projection_predicts_one_release_only_if_the_old_site_has_slack():
    from scipy.linalg import lapack, qr_delete
    from unittest.mock import patch

    modes = np.eye(4)
    modes[2] = [0., .5, .25, 0.]
    modes[3, 2] = .5
    target = 1 - np.sqrt(np.finfo(float).eps)
    z = np.array([1 + target, .5 + target, .375 + target, -target])
    args = np.zeros(4), z, 1., lambda h: h, np.eye(4).__getitem__, modes

    def solve():
        path = []
        with patch.object(lapack, "dgeqrf", wraps=lapack.dgeqrf) as factor:
            h, _ = S._project_heights(*args, path=path)
        return h, path, [c.args[0].shape[1] for c in factor.call_args_list]

    # The reduced system predicts site 3. Only the first and last
    # pivots need fresh QR. Cached factors must fit the reported size.
    h, path, sizes = solve()
    assert sizes == [1, 3]
    assert path[-1].ids == [0, 2]
    assert all(a.flags.owndata for a in path[-1].factors)

    def inaccurate(*args, **kwargs):
        q, r = qr_delete(*args, **kwargs)
        # Leave site 1 outside its cap while site 3 is still worse.
        q[1] *= .8
        return q, r

    # Discard the prediction and resolve the full system before the
    # release. The rejected step must stay out of the replay prefix.
    with patch("scipy.linalg.qr_delete", side_effect=inaccurate):
        restored, path, sizes = solve()
    assert sizes == [1, 3, 2, 3]
    assert path[-1].ids == [0, 1]
    np.testing.assert_array_equal(restored, h)


def test_scattered_projection_predicts_the_first_of_two_competing_releases():
    from scipy.linalg import lapack
    from unittest.mock import patch

    # Inserting site 2 drives (1, 1/2) toward (-2, -7/4). Site 1
    # reaches zero first (2/9 vs 1/3), even though site 0 has the
    # more negative proposal. Dropping site 1 restores site 0 to 1/10.
    modes = np.eye(4)
    modes[2] = [1/4, 3/16, 1/16, 0.]
    modes[3, 2] = .5
    target = 1 - np.sqrt(np.finfo(float).eps)
    z = np.array([1 + target, .5 + target, 25/64 + target, -target])
    args = np.zeros(4), z, 1., lambda h: h, np.eye(4).__getitem__, modes
    with patch("scipy.linalg.qr_insert", side_effect=np.linalg.LinAlgError):
        fresh, error = S._project_heights(*args)
    path = []
    with patch.object(lapack, "dgeqrf", wraps=lapack.dgeqrf) as factor:
        h, rms = S._project_heights(*args, path=path)

    # Only the initial and final contacts require full factorizations.
    assert [call.args[0].shape[1] for call in factor.call_args_list] == [1, 3]
    assert path[-1].ids == [0, 2]
    assert abs(h[1] - z[1]) < target and abs(h - z).max() <= 1.
    np.testing.assert_array_equal(h, fresh)
    assert rms == error


def test_scattered_projection_drops_two_contacts_before_expanding_the_orthogonal_factor():
    from unittest.mock import patch
    from scipy.linalg import lapack

    # The fourth sample couples the second and third mode coordinates.
    # Release both contacts before the fifth binds on the opposite side.
    modes = np.eye(5)
    modes[3] = [0., .25, .25, .125, 0.]
    modes[4, 3] = .5
    target = 1 - np.sqrt(np.finfo(float).eps)
    z = np.array([1 + target, .75 + target, .5 + target, 7/16 + target, -target])
    with patch.object(lapack, "dgeqrf", wraps=lapack.dgeqrf) as factor, \
            patch.object(lapack, "dorgqr", wraps=lapack.dorgqr) as expand:
        h, rms = S._project_heights(np.zeros(5), z, 1., lambda p: p, np.eye(5).__getitem__, modes)

    # The two releases need fresh triangular solves only. Exclude
    # workspace queries when counting the orthogonal expansions.
    assert factor.call_count - sum(c.kwargs.get("lwork") != -1 for c in expand.call_args_list) == 2
    expected = modes @ (modes.T @ [1., 0., 0., 35/11, -7/44])
    np.testing.assert_allclose(h, expected, rtol=0, atol=1e-14)
    assert np.max(abs(h - z)) <= 1.
    np.testing.assert_allclose(rms, np.sqrt(np.mean((expected - z)**2)), rtol=0, atol=1e-14)


def test_scattered_projection_rechecks_appended_contacts_and_discards_a_divergent_path():
    from unittest.mock import patch

    eye = np.eye(6)
    z = np.array([5., 4., 3., 2., 4., -6.])
    path = []

    def check(n, expected):
        rows = []

        def sample(i):
            rows.append(i)
            return eye[i]

        args = np.zeros(6), z[:n], 1., lambda p: p[:n]
        h, rms = S._project_heights(*args, sample, eye, path=path)
        fresh, error = S._project_heights(*args, eye.__getitem__, eye)
        np.testing.assert_array_equal(h, fresh)
        assert rms == error and rows == expected

    check(4, [0, 1, 2, 3])
    # The new site ties the second. Keep its predecessor, then change
    # course before the old third pivot. An opposite peak wins outright.
    check(5, [4, 2, 3])
    check(6, [5, 0, 1, 4, 2, 3])
    path.clear()
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 0):
        check(4, [0, 1, 2, 3])
        assert not path


def test_scattered_projection_counts_shared_rows_once_at_the_cache_limit(monkeypatch):
    eye, free, path = np.eye(6), np.zeros(6), []
    z = np.arange(7., 1., -1.)
    # Three pivots. Each saves a height vector, one new signed row,
    # reduced Q and R, right hand sides and multipliers.
    budget = sum(6 + 6 + 6*k + k*k + 2*k for k in (1, 2, 3)) * eye.itemsize
    args = free, z[:5], 1., lambda p: p[:5], eye.__getitem__, eye
    monkeypatch.setattr(S, "_BASIS_CACHE_MAX_ENTRY", budget - 1)
    S._project_heights(*args, path=path)
    assert len(path) == 2
    monkeypatch.setattr(S, "_BASIS_CACHE_MAX_ENTRY", budget)
    S._project_heights(*args, path=path)
    assert len(path) == 3
    arrays = {id(a): a.nbytes for s in path
              for a in (s.h, *s.rows, *s.factors, s.rhs, s.weights)}
    assert sum(arrays.values()) == path[-1].size == budget

    # Resume at the end of the saved prefix with another sample.
    visited = []

    def sample(i):
        visited.append(i)
        return eye[i]

    h, rms = S._project_heights(free, z, 1., lambda p: p, sample, eye, path=path)
    fresh, error = S._project_heights(free, z, 1., lambda p: p, eye.__getitem__, eye)
    np.testing.assert_array_equal(h, fresh)
    assert rms == error and visited == [3, 4, 5]


def test_scattered_projection_replays_a_release_but_recomputes_the_final_contact():
    # Adding site 2 releases site 1 before 3 becomes binding. Keep the
    # reduced active set, including its multipliers, for the second solve.
    modes = np.eye(5)
    modes[2] = [0., .5, .25, 0., 0.]
    modes[3, 2] = .5
    target = 1 - np.sqrt(np.finfo(float).eps)
    z = np.array([1 + target, .5 + target, .375 + target, -target, .1 + target])
    eye, free, path = np.eye(5), np.zeros(5), []
    S._project_heights(free, z[:4], 1., lambda p: p[:4], eye.__getitem__, modes, path=path)
    visited = []

    def sample(i):
        visited.append(i)
        return eye[i]

    h, rms = S._project_heights(free, z, 1., lambda p: p, sample, modes, path=path)
    fresh, error = S._project_heights(free, z, 1., lambda p: p, eye.__getitem__, modes)
    np.testing.assert_array_equal(h, fresh)
    assert rms == error and visited == [3, 4]


def test_scattered_projection_reuses_the_last_active_rows_and_releases_a_neighbour():
    modes = np.eye(5)
    modes[2] = [0., .5, .25, 0., 0.]
    modes[3, 2] = .5
    target = 1 - np.sqrt(np.finfo(float).eps)
    z = np.array([1 + target, .5 + target, .375 + target, -target, .1 + target])
    eye, free, active = np.eye(5), np.zeros(5), []
    # Adding site 2 releases site 1, then site 3 binds on the opposite
    # side. The next solve must retain the new signs and reduced QR.
    for n, expected in [(2, [0, 1]), (4, [2, 3]), (5, [4])]:
        visited = []

        def sample(i):
            visited.append(i)
            return eye[i]

        args = free, z[:n], 1., lambda p: p[:n]
        h, rms = S._project_heights(*args, sample, modes, active=active)
        fresh, error = S._project_heights(*args, eye.__getitem__, modes)
        assert visited == expected
        np.testing.assert_allclose(h, fresh, rtol=0, atol=1e-14)
        np.testing.assert_allclose(rms, error, rtol=0, atol=1e-14)


def test_scattered_projection_rebuilds_signed_contacts_when_the_metric_changes():
    eye, seed = np.eye(3), []
    t = 1 - np.sqrt(np.finfo(float).eps)

    def project(free, scale=1., coupling=0.):
        scans = []

        def evaluate(h):
            scans.append(h)
            return h

        modes = eye.copy()
        modes[:, 0] = [scale, 0., scale * coupling]
        h, rms = S._project_heights(np.array(free), np.zeros(3), 1., evaluate,
                                    eye.__getitem__, modes, seed=seed)
        np.testing.assert_allclose(rms, np.linalg.norm(h) / np.sqrt(3), rtol=0, atol=1e-14)
        return h, len(scans)

    project([3., -2., 0.])
    # Changing h[0] by d also moves h[2] by coupling * d. The
    # predicted pair suffices after rebuilding its signed rows.
    h, scans = project([2.5, -2., 0.], 2., .25)
    np.testing.assert_allclose(h, [t, -t, .25 * (t - 2.5)], rtol=0, atol=1e-14)
    assert scans == 2
    # Stronger coupling adds a contact. With zero coupling, pinning
    # that third height is feasible but suboptimal. Then switch sides.
    np.testing.assert_allclose(project([3., -2., 0.], 1., 1.)[0], [t, -t, -t], rtol=0, atol=1e-14)
    np.testing.assert_allclose(project([3., -2., 0.])[0], [t, -t, 0.], rtol=0, atol=1e-14)
    np.testing.assert_allclose(project([-3., 2., 0.])[0], [-t, t, 0.], rtol=0, atol=1e-14)
    assert set(seed) == {(0, -1), (1, 1)}
    project([0., 0., 0.])
    assert not seed


def test_scattered_projection_refreshes_active_rhs_after_appending_a_sample():
    eye, free, active = np.eye(4), np.zeros(4), []
    z = np.array([4., -3., 2.])
    S._project_heights(free, z[:2], 1., lambda h: h[:2], eye.__getitem__, eye, active=active)

    def evaluate(h):
        # Appending a contact can change the last bit of a dot product.
        return np.array([np.spacing(4.), 0., 0.]) if h is free else h[:3]

    args = free, z, 1., evaluate, eye.__getitem__, eye
    h, rms = S._project_heights(*args, active=active)
    fresh, error = S._project_heights(*args)
    np.testing.assert_array_equal(h, fresh)
    assert rms == error


def test_scattered_projection_restarts_for_a_dependent_new_contact(monkeypatch):
    from types import SimpleNamespace
    from loadpath.panelerror import _MeshPeak

    # A stricter parallel constraint must replace the original one.
    # The augmented active system is singular, but a fresh solve can
    # start with the stronger constraint and leave the other slack.
    eye = np.eye(3)

    def solve(value):
        def append(h, *, batch):
            if mesh.rows:
                return False
            mesh.rows.append(eye[0])
            mesh.values.append(value)
            return True

        mesh = SimpleNamespace(z=np.array([2.]), rows=[], values=[], target=1., add_violation=append)
        return _MeshPeak.project(mesh, np.zeros(3), lambda h: h[:1], eye.__getitem__, eye)

    h, rms = solve(2.5)
    assert 1.5 <= h[0] <= 2. and rms == abs(h[0] - 2.)
    with np.testing.assert_raises_regex(ValueError, "dependent"):
        solve(-2.5)
    # A net beyond the factor budget can still use the prefix path.
    monkeypatch.setattr(S, "_BASIS_CACHE_MAX_ENTRY", eye.nbytes)
    np.testing.assert_array_equal(solve(2.5)[0], h)


def test_scattered_projection_refreshes_the_last_qr_even_within_the_peak():
    from scipy.linalg import qr_insert
    from unittest.mock import patch

    # A rounded update can leave every sample inside the cap but miss
    # the actual target. Only the fresh solve should set the final net.
    def rounded(*args, **kwargs):
        q, r = qr_insert(*args, **kwargs)
        return q, np.nextafter(r, 2*r)

    z = np.array([4., 3., 2., 0.])
    eye = np.eye(4)
    with patch("scipy.linalg.qr_insert", side_effect=rounded) as update:
        h, _ = S._project_heights(np.zeros(4), z, 1., lambda p: p, eye.__getitem__, eye)
    assert update.call_count > 0
    target = 1 - np.sqrt(np.finfo(float).eps)
    np.testing.assert_array_equal(h, np.maximum(0., z - target))


def test_scattered_projection_resolves_nearby_samples_and_rejects_conflicting_duplicates():
    # The two rows differ even though their Gram determinant rounds to zero.
    # Pinning the first height at 1 forces the second pole down to -4.
    step = np.sqrt(np.finfo(float).eps) / 2
    target = 1 - 2*step
    rows = np.array([[1., 0.], [1-step, step]])
    z = np.array([1 + target, 1 - 5*step - target])

    def project():
        return S._project_heights(np.zeros(2), z, 1., lambda p: rows @ p, rows.__getitem__, np.eye(2))

    h, rms = project()
    np.testing.assert_allclose(h, [1., -4.], rtol=0, atol=1e-14)
    assert np.max(abs(rows @ h - z)) <= 1.
    np.testing.assert_allclose(rms, target, rtol=0, atol=1e-14)
    rows[1] = rows[0]
    with np.testing.assert_raises_regex(ValueError, "dependent max_deviation"):
        project()


def test_scattered_projection_limits_a_local_bump_without_global_ripple():
    from unittest.mock import patch
    from loadpath import classa

    x, y = np.meshgrid(np.linspace(-20, 20, 17), np.linspace(-10, 10, 13))
    z = .3*np.cos(x/4) + .1*np.exp(-((x-5)**2 + 2*y**2) / 8)
    P = np.column_stack((x.ravel(), y.ravel(), z.ravel()))

    def projected(p, peak):
        return S.fit_scattered_panel(p, .05, max_deviation=peak, peak_method="project")

    free = S.fit_scattered_panel(P, .05)
    np.testing.assert_array_equal(projected(P, 1.).poles, free.poles)
    # For the same peak limit compare the integrated third derivatives
    # over the same physical rectangle in principal coordinates.
    span = np.ptp(P @ np.linalg.svd(P - P.mean(axis=0), full_matrices=False)[2].T, axis=0)
    E = S._energy(10, 10, 5, 5, False, False, "jerk", *span[:2])

    def jerk(s):
        p = s.poles.reshape(-1, 3)
        return np.sum(p * (E @ p))

    backoff = S.fit_scattered_panel(P, .05, max_deviation=.05)
    assert jerk(projected(P, .05)) < jerk(backoff)
    # A tighter peak defeats the global path even at least squares.
    with np.testing.assert_raises_regex(ValueError, "least-squares peak"):
        S.fit_scattered_panel(P, .05, max_deviation=.04)
    s = projected(P, .04)
    assert s.fit["peakMethod"] == "project"
    xyz = classa._face_eval(s.face()).derivs(s.sample_uv, order=0)[0, 0]
    errors = np.linalg.norm(xyz - P, axis=1)
    assert errors.max() <= .04 and np.sqrt(np.mean(errors**2)) <= .05
    np.testing.assert_allclose(errors.max(), s.fit["maxDeviation"], atol=1e-10)
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 0):
        np.testing.assert_allclose(projected(P, .04).poles, s.poles, atol=1e-8)
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 400 * 100 * P.itemsize):
        np.testing.assert_allclose(projected(np.tile(P, (3, 1)), .04).poles, s.poles, atol=1e-8)
    with np.testing.assert_raises_regex(ValueError, "peak_method"):
        S.fit_scattered_panel(P, .05, peak_method="other")


def test_scattered_projection_rechecks_rms_after_correcting_a_quadratic():
    # An isolated high point. The unconstrained quadratic is within RMS,
    # but constraining its peak exceeds RMS unless smoothing is reduced.
    x, y = np.meshgrid(np.linspace(-20, 20, 17), np.linspace(-10, 10, 13))
    z = x*x/200 + y*y/100 + .08*((x == 0) & (y == 0))
    P = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    opts = dict(max_deviation=.05, peak_method="project")
    assert S.fit_scattered_panel(P, .01).fit["maxDeviation"] > .05
    assert S.fit_scattered_panel(P, .05, **opts).fit["rmsDeviation"] > .01
    constrained = S.fit_scattered_panel(P, .01, **opts)
    assert constrained.fit["maxDeviation"] <= .05 and constrained.fit["rmsDeviation"] <= .01
    with np.testing.assert_raises_regex(ValueError, "both max_deviation and RMS"):
        S.fit_scattered_panel(P, .005, **opts)


def test_scattered_projection_handles_roundoff_in_an_unsampled_mode():
    from scipy.linalg import eigh
    from unittest.mock import patch

    def rounded(*args):
        e, Q = eigh(*args)
        # A 63-point trim on a 100-pole net leaves null modes in R.T @ R.
        # Reproduce the cancellation observed on thin trim proposals.
        assert np.isclose(e[-1], 1.)
        e[-1] = 1. + 1e-12
        return e, Q

    x, y = np.meshgrid(np.linspace(-20, 20, 9), np.linspace(-10, 10, 7))
    z = x*x/200 + y*y/100 + .08*((x == 0) & (y == 0))
    P = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    with patch("scipy.linalg.eigh", rounded), np.errstate(invalid="raise", divide="raise"):
        s = S.fit_scattered_panel(P, .01, max_deviation=.05, peak_method="project")
    assert s.fit["maxDeviation"] <= .05 and s.fit["rmsDeviation"] <= .01


def test_triangle_peak_encloses_an_interior_maximum_and_ignores_unused_points():
    from loadpath.panelerror import triangle_peak

    # z = 1 - (u-.37)^2 - (v-.31)^2 on the unit square.
    u, v = np.meshgrid([0., .5, 1.], [0., .5, 1.], indexing="ij")
    z = 1 - .37**2 - .31**2 + .74*u + .62*v - (u == 1) - (v == 1)
    face = S.Surface(np.stack((u, v, z), axis=-1), udeg=2, vdeg=2).face()
    uv = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.], [.2, .4]])
    xyz = np.column_stack((uv, [0., 0., 0., 0., 100.]))
    triangles = [[3, 2, 1], [0, 1, 2]]
    result = triangle_peak(face, xyz, triangles, uv, 1e-6)
    assert result["triangle"] == 1
    assert result["lower"] <= 1 <= result["upper"] <= result["lower"] + 1e-6
    np.testing.assert_allclose(result["point"], [.37, .31, 0], atol=.001)
    with np.testing.assert_raises_regex(ValueError, "outside"):
        triangle_peak(face, xyz, triangles, uv+1, 1e-6)
    with np.testing.assert_raises_regex(ValueError, "positive precision"):
        triangle_peak(face, xyz, triangles, uv, 0)


def test_triangle_peak_shares_corner_margins_and_keeps_projection_contacts():
    from loadpath.panelerror import _grid_peak, triangle_peak

    # z = u(1-u) + v(1-v). A small second triangle supplies a known
    # error at (1, 1). The first triangle interpolates all three corners.
    u, v = np.meshgrid([0., .5, 1.], [0., .5, 1.], indexing="ij")
    z = .5*(u == .5) + .5*(v == .5)
    surface = S.Surface(np.stack((u, v, z), axis=-1), 2, 2)
    faces = np.array([[0, 1, 2], [3, 4, 5]])

    def check(corner, best):
        uv = np.array([[0., 0.], [1., 0.], corner, [1., 1.], [.875, 1.], [1., .875]])
        xyz = np.column_stack((uv, (uv*(1-uv)).sum(axis=1)))
        xyz[3, 2] -= best
        return triangle_peak(surface.face(), xyz, faces, uv, 1e-6), np.column_stack((uv, xyz))

    # The hypotenuse coefficient is 1 but the actual maximum is .5.
    # A correction pass still needs that midpoint to constrain the fit.
    peak, vertices = check([0., 1.], .6)
    assert peak["samples"] == 6 and peak["lower"] == peak["upper"] == .6
    # Keep the same bound even if a coarse request already permits
    # retiring the triangle with its loose coefficient of 1.
    coarse = triangle_peak(surface.face(), vertices[:, 2:], faces, vertices[:, :2], .45)
    assert coarse == peak
    _, hits = _grid_peak(surface, vertices, faces, 1e-6, .45)
    np.testing.assert_allclose(hits, [[.5, .5, .5, .5, 0.]])

    # On an equilateral triangle every edge peaks at .25. Spending the
    # full margin on both incident edges would miss the centre at 1/3.
    peak, _ = check([.5, np.sqrt(3)/2], .3)
    assert peak["triangle"] == 0 and peak["lower"] <= 1/3 <= peak["upper"]


def test_triangle_normal_peak_can_certify_a_corner_but_keeps_a_nearby_turn():
    from loadpath.panelerror import triangle_normal_peak

    u, v = np.meshgrid(np.linspace(0, 1, 4), [0., 1.], indexing="ij")
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    xyz = np.column_stack((uv, np.zeros(3)))

    def check(poles):
        z = np.broadcast_to(np.array(poles)[:, None], u.shape)
        face = S.Surface(np.stack((u, v, z), axis=-1), 3, 1).face()
        return triangle_normal_peak(face, xyz, [[0, 1, 2]], uv, .001)

    # z' = u - u²/4. Both sloping edges fit the cone at u = 1.
    peak = check([0., 0., 1/6, 5/12])
    assert peak["samples"] == 3 and peak["uv"] == [1., 0.]
    assert peak["lowerDeg"] == peak["upperDeg"]
    np.testing.assert_allclose(peak["lowerDeg"], np.degrees(np.arctan(.75)), atol=1e-12, rtol=0)

    # z' = 1/2 + u/8 - u²/2. The margin at u = 1 only covers part
    # of the Taylor remainder. The real peak is at u = 1/8.
    peak = check([0., 1/6, 17/48, 19/48])
    exact = np.degrees(np.arctan(.5 + 1/128))
    assert peak["samples"] > 3 and peak["lowerDeg"] > np.degrees(np.arctan(.5))
    assert peak["lowerDeg"] <= exact <= peak["upperDeg"] <= peak["lowerDeg"] + .001


def test_triangle_normal_peak_uses_the_enclosing_circle_for_flat_corner_slopes():
    from loadpath.panelerror import triangle_normal_peak

    # z' = 2u(1-u). The curvature-scaled triangle collapses to a
    # segment, with Taylor radius 4/8. The normal length floor is 1.
    u, v = np.meshgrid(np.linspace(0, 1, 4), [0., 1.], indexing="ij")
    z = np.broadcast_to(np.array([0., 0., 1/3, 1/3])[:, None], u.shape)
    face = S.Surface(np.stack((u, v, z), axis=-1), 3, 1).face()
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    xyz = np.column_stack((uv, np.zeros(3)))
    peak = triangle_normal_peak(face, xyz, [[0, 1, 2]], uv, 31.)
    assert peak["samples"] == 3
    assert peak["lowerDeg"] <= np.degrees(np.arctan(.5)) <= peak["upperDeg"]
    np.testing.assert_allclose(peak["upperDeg"], 30.)


def test_triangle_normal_peak_shares_corner_clearance_without_hiding_an_interior_peak():
    from loadpath.panelerror import _normal_enclosure

    # z' = 3/4 + 3u/8 - u². The peak at u = 3/16 exceeds both
    # endpoint slopes. The endpoint clearances alone sum to less
    # than Q/2 = 1 on each sloping edge of the 45 degree cone.
    cells = np.array([[[0., 0., -.75, 0., 1.], [1., 0., -.125, 0., 1.], [0., 1., -.75, 0., 1.]]])
    source = np.array([[0., 0., 1.]])
    curvature = np.array([[2., 0.]])
    exact = np.arctan(.75 + (3/16)**2)
    for target in (np.pi/4, np.radians(38.)):
        angles, upper, _ = _normal_enclosure(cells, source, curvature, np.pi, target)
        assert angles.max() < exact <= upper[0]
        if target > exact:
            assert upper[0] <= target


def test_triangle_normal_peak_uses_clearance_along_the_level_edge():
    from loadpath.panelerror import _normal_enclosure

    # z' = 1/2 + u/2 - u² peaks at 9/16. At target slope 3/5 the
    # two u=0 corners have identical clearance. Their connecting edge
    # has zero Taylor cost, so they act like one corner with the sum
    # of their weights. Neither sloping edge fits an equal half share.
    corners = np.array([[0., 0., -.5, 0., 1.], [1., 0., 0., 0., 1.], [0., 1., -.5, 0., 1.]])
    cells = corners[[[0, 1, 2], [1, 2, 0], [2, 0, 1]]]
    source = np.tile([0., 0., 1.], (3, 1))
    curvature = np.tile([2., 0.], (3, 1))
    exact = np.arctan(9/16)
    for target in (np.arctan(.6), np.arctan(.55)):
        angles, upper, _ = _normal_enclosure(cells, source, curvature, np.pi, target)
        assert angles.max() < exact <= upper.min()
        if target > exact:
            assert upper.max() <= target


def test_triangle_normal_peak_cannot_spend_each_corner_margin_twice():
    from loadpath.panelerror import _normal_enclosure

    # N = (1/2 - 3r²/2, 0, 1), r measured from the centre of a unit
    # equilateral triangle. At the corners r² = 1/3. Giving each edge
    # both full diagonal terms would falsely cap the centre at asin(.4).
    cells = np.array([[[0., 0., 0., 0., 1.], [1., 0., 0., 0., 1.], [.5, np.sqrt(.75), 0., 0., 1.]]])
    source = np.array([[0., 0., 1.]])
    curvature = np.array([[3., 3.]])
    angles, upper, _ = _normal_enclosure(cells, source, curvature, np.pi, np.arcsin(.4))
    assert angles.max() == 0.
    assert upper[0] >= np.arctan(.5)


def test_triangle_normal_probes_keep_distinct_sites_and_knot_sides():
    from unittest.mock import patch
    from loadpath import classa, panelerror

    # Swapped coordinates collide in the midpoint lookup. Repeat the
    # first site before and after eviction, then straddle a short span.
    uv = np.array([[.25, .75], [.25, .75], [.75, .25], [.25, .75],
                   [np.nextafter(.5, 0.), .3], [.5, .3], [0., 1.], [1., 0.]])
    rng = np.random.default_rng(348)
    for p, q in [(5, 5), (3, 1)]:
        knots = np.r_[[0.]*(p+1), .49, .5, [1.]*(p+1)]
        net = rng.normal(size=(p+3, q+1, 3)) + [1e6, -2e6, 3e6]
        ev = classa._BSplineFace.from_surface(S.Surface(net, p, q, uknots=knots))
        # Exercise both reductions. Even a last-bit difference matters
        # when the limit equals a measured angle.
        for size in (S._BASIS_CACHE_MAX_ENTRY, 0):
            with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", size):
                for sites in (uv, uv[2:3]):
                    d = ev.derivs(sites, order=1)
                    actual = panelerror._panel_normals(ev, sites)
                    np.testing.assert_array_equal(actual, np.cross(d[1, 0], d[0, 1]))


def test_triangle_normal_probes_replay_overflow_under_numpy_policy():
    from loadpath import classa, panelerror

    x, y = np.meshgrid([0., 1e160], [0., 1e160], indexing="ij")
    ev = classa._BSplineFace.from_surface(S.Surface(np.stack((x, y, 0*x), axis=-1), 1, 1))
    with np.errstate(over="raise"), np.testing.assert_raises(FloatingPointError):
        panelerror._panel_normals(ev, np.array([[0., 0.], [.5, .5]]))


def test_triangle_normal_terms_keep_corner_signs_and_the_closing_edge():
    from loadpath.panelerror import _normal_terms

    # The mean normal points along Z. The facet faces Y.
    cells = np.array([[[0., 0., 3., 0., 4.], [.5, .5, 0., 4., 3.], [0., 1., -3., -4., 2.]]])
    source = np.array([[0., 1., 0.]])
    curvature = np.array([[2., 5.]])
    dot, sine, projection, q = _normal_terms(cells, source, curvature)
    np.testing.assert_array_equal(dot, [[0., 4., -4.]])
    np.testing.assert_array_equal(sine, [[5., 3., np.sqrt(13.)]])
    np.testing.assert_array_equal(projection, [[4., 3., 2.]])
    np.testing.assert_array_equal(q, [[1.75, 1.75, 5.]])

    # An overflowing axis length would silently project all corners to zero.
    cells[:, :, 2:] = [0., 0., 1e155]
    with np.errstate(over="raise"), np.testing.assert_raises(FloatingPointError):
        _normal_terms(cells, np.array([[0., 0., 1.]]), curvature)


def test_triangle_normal_area_projects_transverse_vectors_before_averaging():
    from loadpath.panelerror import _normal_terms

    # The cross products with Z average to (3, 4, 0) on the first
    # triangle and cancel on the second. Keep signed projections.
    cells = np.zeros((2, 3, 5))
    cells[0, :, 2:] = [[0., -5., 1.], [-12., 0., 2.], [0., 14., 3.]]
    cells[1, :, 2:] = [[1., 0., 1.], [1., 0., 1.], [-2., 0., 1.]]
    source = np.array([[0., 0., 1.]]*2)
    dot, sine, projection, _ = _normal_terms(cells, source, np.ones((2, 2)), transverse=True)
    np.testing.assert_array_equal(dot, [[1., 2., 3.], [1., 1., 1.]])
    np.testing.assert_array_equal(sine, [[5., 12., 14.], [1., 1., 2.]])
    np.testing.assert_allclose(projection, [[-3., 9.6, 8.4], [0., 0., 0.]])


def test_triangle_normal_area_clips_strictly_in_any_corner_order():
    from itertools import permutations
    from loadpath.panelerror import _positive_fraction

    rows = np.array([[0., 0., 0.], [-2., -1., 0.], [0., 0., 1.],
                     [-1., 0., 3.], [-1., -1., 1.], [-1., 1., 1.]])
    for order in permutations(range(3)):
        np.testing.assert_array_equal(_positive_fraction(rows[:, order]), [0., 0., 1., .75, .25, .75])
    with np.testing.assert_raises_regex(ValueError, "non-finite"):
        _positive_fraction(np.array([[0., np.nan, 1.]]))


def test_triangle_normal_area_uses_the_smallest_enclosing_circle():
    from itertools import permutations
    from loadpath.panelerror import _area_fractions

    # Squared edge lengths in curvature-scaled UV. The first four
    # circles span a diameter. For the acute isosceles triangle the
    # altitude is sqrt(4.5), so the circumradius is 5/(2*sqrt(4.5)).
    q = np.array([[0., 0., 0.], [0., 4., 4.], [1., 1., 3.],
                  [1., 2., 3.], [2., 5., 5.], [3., 3., 3.]])
    error = np.array([0., .5, 3/8, 3/8, 25/36, .5])
    # Offsetting [-1, -1, 1] by e clips off a similar triangle
    # with side ratio (1+e)/2. Scaling the entire field cancels.
    hull = np.tile([-1., -1., 1.], (len(q), 1))
    zero = np.zeros_like(q)
    for order in permutations(range(3)):
        for scale in (2.**-600, 1., 2.**600):
            args = hull*scale, zero, zero, q[:, order]*scale, 1.
            lo, hi = _area_fractions(*args)
            np.testing.assert_allclose(lo, ((1-error)/2)**2)
            np.testing.assert_allclose(hi, ((1+error)/2)**2)
            with np.errstate(under="raise"):
                np.testing.assert_array_equal((lo, hi), _area_fractions(*args))

    q[0, 1] = np.nan
    with np.testing.assert_raises_regex(ValueError, "non-finite"):
        _area_fractions(hull, zero, zero, q, 1.)


def test_triangle_normal_area_certifies_a_ruled_cubic_without_splitting():
    from loadpath.panelerror import triangle_normal_peak

    # z' = 2 + 4u(1-u). The corner clearance at 30° is sqrt(3) - 1/2,
    # between the exact remainder 8/8 and the old uniform bound 8/6.
    u, v = np.meshgrid(np.linspace(0, 1, 4), [0., 1.], indexing="ij")
    z = 2*u + np.array([0., 0., 2/3, 2/3])[:, None]
    face = S.Surface(np.stack((u, v, z), axis=-1), 3, 1).face()
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    xyz = np.column_stack((uv, np.zeros(3)))
    result = triangle_normal_peak(face, xyz, [[0, 1, 2]], uv, .001, limit_deg=30., area_precision=.001)
    row, = result["overLimit"]
    assert row["lowerFraction"] == row["upperFraction"] == 1.
    assert result["areaSamples"] == 0


def test_triangle_normal_area_tightens_near_the_interpolated_cut():
    from loadpath.panelerror import triangle_normal_peak

    # z' = u² crosses 1/4 at u = 1/2, leaving a similar triangle
    # with a quarter of the area. The corner interpolant crosses at
    # u = 1/4. The uniform Taylor radius alone gives an upper bound of 1.
    u, v = np.meshgrid(np.linspace(0, 1, 4), [0., 1.], indexing="ij")
    z = np.broadcast_to(np.array([0., 0., 0., 1/3])[:, None], u.shape)
    face = S.Surface(np.stack((u, v, z), axis=-1), 3, 1).face()
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    xyz = np.column_stack((uv, np.zeros(3)))
    limit = np.degrees(np.arctan(.25))
    for order in ([0, 1, 2], [1, 2, 0], [2, 0, 1]):
        result = triangle_normal_peak(face, xyz, [order], uv, .001, limit_deg=limit, area_precision=.55)
        row, = result["overLimit"]
        assert row["lowerFraction"] <= .25 <= row["upperFraction"] <= row["lowerFraction"] + .55
        assert result["areaSamples"] == 0


def test_triangle_normal_area_uses_the_nearest_corner_on_an_uncut_cell():
    from loadpath.panelerror import _normal_area

    # z' = 1/8 + u + u² always exceeds 1/16. A Taylor bound centred
    # on either minimum is exact there and costs 1 at the far end.
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])

    def normals(sites):
        u = sites[:, 0]
        return np.column_stack((-(.125 + u + u*u), np.zeros(len(u)), np.ones(len(u))))

    cells = np.column_stack((uv, normals(uv)))[None]
    source = np.array([[0., 0., 1.]])
    curvature = np.array([[2., 0.]])
    limit = np.arctan(1/16)
    for direction, angle, exact in [(source, limit, 1.), (-source, np.pi-limit, 0.)]:
        lo, hi, samples = _normal_area(cells, direction, curvature, normals, angle, .001)
        assert lo[0] == hi[0] == exact
        assert samples == 0


def test_triangle_normal_area_bisects_the_first_fastest_edge():
    from loadpath.panelerror import _area_edges

    cells = np.zeros((3, 3, 5))
    cells[0, :, 2] = [0., 1., 3.]
    cells[1, :, 3] = [0., 1., 0.]
    q = np.array([[0., 0., 0.], [0., 0., 0.], [1., 2., 1.]])
    rows = np.array([2, 0, 1])
    # Curvature alone, the closing edge, and a tie between edges 0 and 1.
    np.testing.assert_array_equal(_area_edges(cells, rows, q), [1, 2, 0])
    cells[0, 0, 4] = 1e155
    with np.errstate(over="raise"), np.testing.assert_raises(FloatingPointError):
        _area_edges(cells, rows, q)


def test_triangle_normal_differences_match_successive_u_then_v_differences():
    from loadpath.panelerror import _normal_differences

    # The dense span grid has interleaved pole and cell axes. Include
    # low degrees where some derivatives vanish and vary the cell scales.
    rng = np.random.default_rng(47)
    for p, q in ((1, 3), (2, 1), (5, 5), (4, 6)):
        cells = rng.normal(size=(3, 2, p+1, 3, q+1)).transpose(0, 1, 3, 2, 4)
        cells[:, 0] *= 1.e-3
        expected = np.zeros((4, 4, 2, 3))
        components = np.zeros((3, *expected.shape))
        for i in range(min(p, 3)+1):
            for j in range(min(q, 3-i)+1):
                if i + j:
                    d = np.diff(np.diff(cells, i, axis=-2), j, axis=-1)
                    expected[i, j] = (d*d).sum(axis=0).max(axis=(-2, -1))
                    components[:, i, j] = np.abs(d).max(axis=(-2, -1))
        actual = np.zeros_like(expected)
        _normal_differences(cells, actual)
        np.testing.assert_array_equal(actual, expected)
        actual.fill(0.)
        xyz = np.zeros_like(components)
        _normal_differences(cells, actual, xyz)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(xyz, components)


def test_triangle_normal_products_match_numpy_for_mixed_degrees():
    from loadpath import classa, panelerror

    # One small span box and one full grid. The linear axis has no
    # second or third partials. Exercise both U and V as that axis.
    uv = np.array([[.15, .4], [.16, .39], [.17, .41], [0., 0.], [1., 0.], [0., 1.]])
    faces = np.arange(6).reshape(2, 3)
    rng = np.random.default_rng(71)
    for p, q in [(1, 3), (5, 1), (4, 5)]:
        surface = S.Surface(rng.normal(size=(p+1, q+1, 3)), p, q)
        surface = surface.insert_knots(u=[.12, .69] if p > 1 else [], v=[.32] if q > 1 else [])
        ev = classa._BSplineFace.from_surface(surface)
        for finer in (False, True):
            with np.errstate(under="raise"):
                reference = panelerror._normal_second_bounds(ev, uv, faces, finer=finer)
            for n in (1, 2):
                bounds = panelerror._normal_second_bounds(ev, uv, faces[:n], finer=finer)
                np.testing.assert_array_equal(bounds, reference[:n])


def test_triangle_normal_products_replay_overflow_before_component_minimum():
    from loadpath import classa, panelerror

    # z = h(u³ + v). The norm product for Suuu × Sv overflows, but
    # the large parallel Z components drop out of the component bound.
    u, v = np.meshgrid(np.linspace(0, 1, 4), [0., 1.], indexing="ij")
    net = np.stack((u, v, 7e153*((u == 1) + v)), axis=-1)
    ev = classa._BSplineFace.from_surface(S.Surface(net, 3, 1))
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    faces = np.array([[0, 1, 2]])
    with np.errstate(over="raise"), np.testing.assert_raises(FloatingPointError):
        panelerror._normal_second_bounds(ev, uv, faces, finer=True)
    with np.errstate(over="ignore"):
        bounds = panelerror._normal_second_bounds(ev, uv, faces, finer=True)
    assert np.isfinite(bounds).all()


def test_triangle_normal_area_keeps_orthogonal_terms_on_a_height_patch():
    from loadpath import classa, panelerror

    # z = u²v + uv². All second surface derivatives are vertical.
    # Nuu=(0,-2,0), Nuv=(-2,-2,0), Nvv=(-2,0,0) everywhere.
    u, v = np.meshgrid([0., .5, 1.], [0., .5, 1.], indexing="ij")
    net = np.stack((u, v, (u == 1)*v + u*(v == 1)), axis=-1)
    ev = classa._BSplineFace.from_surface(S.Surface(net, 2, 2))
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    faces = np.array([[0, 1, 2]])
    bound = panelerror._normal_second_bounds(ev, uv, faces, finer=True)
    np.testing.assert_allclose(bound, 2 + np.sqrt(8))


def test_triangle_normal_area_sparse_bounds_match_full_nonuniform_spans():
    from loadpath import classa, panelerror

    net = np.random.default_rng(7).normal(size=(5, 4, 3))
    surface = S.Surface(net, 4, 3).insert_knots(u=[.2, .65], v=[.4])
    ev = classa._face_eval(surface.face())
    uv = np.array([[.2, .4], [.32, .55], [.47, .38], [.67, .61],
                   [0., 0.], [1., 0.], [0., 1.]])
    faces = np.array([[0, 1, 2], [3, 2, 1], [0, 1, 2]])
    # Adding the full-square box forces the dense scan on the same net.
    sparse = panelerror._normal_second_bounds(ev, uv, faces, finer=True)
    dense = panelerror._normal_second_bounds(ev, uv, np.vstack((faces, [4, 5, 6])), finer=True)
    np.testing.assert_array_equal(sparse, dense[:-1])
    # Replay the sparse gather with the separate NumPy differences.
    with np.errstate(under="raise"):
        reference = panelerror._normal_second_bounds(ev, uv, faces, finer=True)
    np.testing.assert_array_equal(sparse, reference)


def test_triangle_normal_limit_refines_below_the_face_peak():
    from loadpath.panelerror import triangle_normal_peak

    # z' = 4u(1-u). Triangle 0 reaches 45 degrees at u=.5, but
    # its corners are flat and the reversed triangle already reaches 180.
    u, v = np.meshgrid(np.linspace(0, 1, 4), [0., 1.], indexing="ij")
    z = np.broadcast_to(np.array([0., 0., 2/3, 2/3])[:, None], u.shape)
    face = S.Surface(np.stack((u, v, z), axis=-1), 3, 1).face()
    uv = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    xyz = np.column_stack((uv, np.zeros(4)))

    def check(limit):
        return triangle_normal_peak(face, xyz, [[0, 1, 2], [3, 1, 2]], uv, .001, limit_deg=limit)

    peak = check(44.)
    assert peak["lowerDeg"] == 180. and not peak["unresolved"]
    assert [r["triangle"] for r in peak["overLimit"]] == [0, 1]
    first = peak["overLimit"][0]
    assert first["uv"][0] == .5 and first["angleDeg"] == 45.
    near = check(45.00001)
    assert [r["triangle"] for r in near["overLimit"]] == [1]
    row, = near["unresolved"]
    assert row["triangle"] == 0 and row["angleDeg"] <= near["limitDeg"] < row["upperDeg"]
    assert row["upperDeg"] - row["angleDeg"] <= .001
    assert not check(46.)["unresolved"]
    assert "overLimit" not in check(None)
    with np.testing.assert_raises_regex(ValueError, "normal limit"):
        check(np.nan)


def test_triangle_normal_area_uses_the_peak_angle_on_constant_slopes():
    from loadpath.panelerror import triangle_normal_peak

    u, v = np.meshgrid([0., 1.], [0., 1.], indexing="ij")
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    xyz = np.column_stack((uv, np.zeros(3)))
    # A degree round trip, a projection onto a skew axis and the obtuse
    # cosine bound on a reversed facet can each move a strict comparison.
    for z, count in [(np.tan(np.radians(3.))*u, 1), ((3*u+5*v)/32, 1), ((u+3*v)/32, 2)]:
        face = S.Surface(np.stack((u, v, z), axis=-1), 1, 1).face()
        args = face, xyz, [[0, 1, 2], [0, 2, 1]][:count], uv, .001
        angle = triangle_normal_peak(*args)["lowerDeg"]
        equal = triangle_normal_peak(*args, limit_deg=angle, area_precision=.001)
        assert equal["upperDeg"] == angle and not equal["overLimit"] and not equal["unresolved"]
        below = triangle_normal_peak(*args, limit_deg=np.nextafter(angle, 0.), area_precision=.001)
        row, = below["overLimit"]
        assert row["triangle"] == count-1 and row["angleDeg"] == angle
        assert row["lowerFraction"] == row["upperFraction"] == 1.
        assert below["areaSamples"] == 0 and not below["unresolved"]


def test_triangle_normal_area_keeps_facet_order_across_flat_and_curved_spans():
    from loadpath.panelerror import triangle_normal_peak

    # x = 6u, z = max(2u-1, 0)^3. The flat span faces a 45° source.
    # On the curved span dz/dx exceeds 1/4 for u > 3/4, one quarter
    # of the second triangle by similarity.
    x, y = np.meshgrid([0., 1., 3., 5., 6.], [0., 1.], indexing="ij")
    z = np.zeros_like(x)
    z[-1] = 1.
    face = S.Surface(np.stack((x, y, z), axis=-1), 3, 1).face()
    uv = np.array([[0., 0.], [.25, 0.], [0., 1.], [.5, 0.], [1., 0.], [.5, 1.]])
    xyz = np.column_stack((6*uv[:, 0], uv[:, 1], [0., 1.5, 0., 0., 0., 0.]))
    result = triangle_normal_peak(face, xyz, [[0, 1, 2], [3, 4, 5]], uv, .001,
                                  limit_deg=np.degrees(np.arctan(.25)), area_precision=.001)
    flat, curved = result["overLimit"]
    assert flat["lowerFraction"] == flat["upperFraction"] == 1.
    assert curved["lowerFraction"] <= .25 <= curved["upperFraction"] <= curved["lowerFraction"] + .001


def test_triangle_normal_area_encloses_a_strip_missed_by_all_corners():
    from loadpath.panelerror import triangle_normal_peak

    # z' = 4u(1-u) exceeds tan(L) in a strip symmetric about u=.5.
    # On the lower triangle its area fraction equals the strip width.
    u, v = np.meshgrid(np.linspace(0, 1, 4), [0., 1.], indexing="ij")
    z = np.broadcast_to(np.array([0., 0., 2/3, 2/3])[:, None], u.shape)
    face = S.Surface(np.stack((u, v, z), axis=-1), 3, 1).face()
    uv = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    xyz = np.column_stack((uv, np.zeros(4)))
    args = face, xyz, [[0, 1, 2], [3, 1, 2]], uv, .001
    result = triangle_normal_peak(*args, limit_deg=44., area_precision=.001)
    a, b = result["overLimit"]
    exact = np.sqrt(1 - np.tan(np.radians(44.)))
    assert a["lowerFraction"] <= exact <= a["upperFraction"] <= a["lowerFraction"] + .001
    assert b["lowerFraction"] == b["upperFraction"] == 1.  # Reversed facet.
    assert result["areaSamples"] > 0
    near = triangle_normal_peak(*args, limit_deg=45.00001, area_precision=.01)
    row, = near["unresolved"]
    assert row["lowerFraction"] == 0 and row["upperFraction"] <= .01
    assert "areaSamples" not in triangle_normal_peak(*args, limit_deg=44.)
    with np.testing.assert_raises_regex(ValueError, "area_precision"):
        triangle_normal_peak(*args, area_precision=.01)
    with np.testing.assert_raises_regex(ValueError, "area_precision"):
        triangle_normal_peak(*args, limit_deg=44., area_precision=0)


def test_triangle_normal_area_clips_an_affine_normal_field():
    from loadpath.panelerror import triangle_normal_peak

    # For z=uv, N=(-v,-u,1) has zero Taylor remainder but the boundary
    # of the passing region is a quarter circle of radius 1/2.
    u, v = np.meshgrid([0., 1.], [0., 1.], indexing="ij")
    face = S.Surface(np.stack((u, v, u*v), axis=-1), 1, 1).face()
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    xyz = np.column_stack((uv, np.zeros(3)))
    limit = np.degrees(np.arctan(.5))
    result = triangle_normal_peak(face, xyz, [[0, 1, 2]], uv, .001, limit_deg=limit, area_precision=.001)
    row, = result["overLimit"]
    assert row["lowerFraction"] <= 1 - np.pi/8 <= row["upperFraction"] <= row["lowerFraction"] + .001
    # Reversing a facet and using the supplementary angle swaps the regions.
    result = triangle_normal_peak(face, xyz, [[0, 1, 2], [0, 2, 1]], uv, .001,
                                  limit_deg=180-limit, area_precision=.001)
    row, = result["overLimit"]
    assert row["triangle"] == 1
    assert row["lowerFraction"] <= np.pi/8 <= row["upperFraction"] <= row["lowerFraction"] + .001

    # z' = 3u - 1. The transverse vectors cancel at the mean, but two
    # disjoint strips (u < 1/6 and u > 1/2) exceed the same acute limit.
    u, v = np.meshgrid([0., .5, 1.], [0., 1.], indexing="ij")
    z = np.broadcast_to(np.array([0., -.5, .5])[:, None], u.shape)
    face = S.Surface(np.stack((u, v, z), axis=-1), 2, 1).face()
    result = triangle_normal_peak(face, xyz, [[0, 1, 2]], uv, .001, limit_deg=limit, area_precision=.001)
    row, = result["overLimit"]
    assert row["lowerFraction"] <= 5/9 <= row["upperFraction"] <= row["lowerFraction"] + .001


def test_triangle_normal_area_quarters_keep_midpoint_uncertainty():
    from loadpath.panelerror import _normal_area

    # On z = u³/3 the slope crosses 1/2 at sqrt(1/2). Treating
    # interpolated midpoint normals as exact would give 1/4 instead.
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    source = np.array([[0., 0., 1.]])
    curvature = np.array([[2., 0.]])

    def normals(x):
        return np.column_stack((-x[:, 0]**2, np.zeros(len(x)), np.ones(len(x))))

    cells = np.column_stack((uv, normals(uv)))[None]
    angle, area = np.arctan(.5), (1-np.sqrt(.5))**2
    for direction, limit, exact in [(source, angle, area), (-source, np.pi-angle, 1-area)]:
        args = cells, direction, curvature, normals, limit, .6
        lo, hi, samples = _normal_area(*args)
        # The parent alone leaves more than half the area uncertain.
        assert samples == 0 and lo[0] <= exact <= hi[0] < lo[0] + .5
        with np.errstate(under="raise"):
            a, b, count = _normal_area(*args)
        assert count == 0
        np.testing.assert_array_equal((lo, hi), (a, b))


def test_triangle_normal_area_quarters_tighten_the_affine_cone():
    from loadpath.panelerror import _normal_area

    # For z = uv, a single supporting plane through the diagonal
    # certifies half the triangle outside the quarter disk of radius 1/2.
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])

    def normals(x):
        return np.column_stack((-x[:, 1], -x[:, 0], np.ones(len(x))))

    cells = np.column_stack((uv, normals(uv)))[None]
    lo, hi, samples = _normal_area(
        cells, np.array([[0., 0., 1.]]), np.zeros((1, 2)), normals, np.arctan(.5), .3)
    assert samples == 0 and .5 < lo[0] <= 1-np.pi/8 <= hi[0]


def test_triangle_normal_area_checks_final_cuts_before_rejecting_an_oversized_facet():
    from unittest.mock import patch
    from loadpath.panelerror import _normal_area

    # On z = uv, angle > atan(.5) outside the quarter disk of radius .5.
    # At the first overflowing generation the final cuts tighten the gap
    # from .00315 to .00083. One generation earlier they still miss .001.
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    batches = []

    def normals(x):
        batches.append(len(x))
        return np.column_stack((-x[:, 1], -x[:, 0], np.ones(len(x))))

    cells = np.column_stack((uv, normals(uv)))[None]
    args = cells, np.array([[0., 0., 1.]]), np.zeros((1, 2)), normals, np.arctan(.5), .001
    batches.clear()
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 16*cells[0].nbytes):
        lo, hi, samples = _normal_area(*args)
    assert max(batches) <= 16 and sum(batches) == samples
    assert lo[0] <= 1-np.pi/8 <= hi[0] <= lo[0] + .001
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 12*cells[0].nbytes), \
            np.testing.assert_raises_regex(ValueError, "working set"):
        _normal_area(*args)


def test_triangle_normal_area_samples_curved_quarters_within_the_working_set():
    from unittest.mock import patch
    from loadpath.panelerror import _normal_area

    # On z = 3u³ - 3u² + 9u the slope is 8 + (3u-1)². By similarity
    # the strip |3u-1| <= 1/64 occupies 1/72 of this triangle. Interpolated
    # midpoints alone leave a gap above .001 at this batch size.
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    batches = []

    def normals(x):
        batches.append(len(x))
        return np.column_stack((-(8 + (3*x[:, 0]-1)**2), np.zeros(len(x)), np.ones(len(x))))

    cells = np.column_stack((uv, normals(uv)))[None]
    source = np.array([[0., 0., 1.]])
    angle = np.arctan(8 + 1/64**2)
    capacity = 264
    for direction, limit, exact in ((source, angle, 71/72), (-source, np.pi-angle, 1/72)):
        batches.clear()
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", capacity*cells[0].nbytes):
            lo, hi, samples = _normal_area(cells, direction, np.array([[18., 0.]]), normals, limit, .001)
        assert max(batches) <= capacity and sum(batches) == samples
        assert lo[0] <= exact <= hi[0] <= lo[0] + .001


def test_triangle_normal_area_refines_the_grid_as_a_quintic_contour_grows():
    from unittest.mock import patch
    from loadpath.panelerror import triangle_normal_peak

    # One facet cannot justify a finer grid at the start. The slope
    # (u/w)⁴ grows far beyond the trim in the first quarter span. The
    # contour at w/3 cuts off a similar triangle with area fraction 4/9.
    w = 1/32
    u, v = np.meshgrid(np.linspace(0, 1, 6), [0., 1.], indexing="ij")
    panel = S.Surface(np.stack((u, v, (u == 1)/(5*w**4)), axis=-1), 5, 1)
    uv = np.array([[0., 0.], [w, 0.], [0., w]])
    face = panel.face()
    angle = np.degrees(np.arctan(1/81))
    for sign, limit, exact in ((1, angle, 4/9), (-1, 180-angle, 5/9)):
        xyz = np.column_stack((sign*uv[:, 0], uv[:, 1], np.zeros(3)))
        for parts, precision in ((8, .001), (16, 1.e-6)):
            with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", parts**2 * panel.poles.nbytes):
                result = triangle_normal_peak(face, xyz, [[0, 1, 2]], uv, .001,
                                              limit_deg=limit, area_precision=precision)
            row, = result["overLimit"]
            assert row["lowerFraction"] <= exact <= row["upperFraction"] <= row["lowerFraction"] + precision


def test_triangle_normal_area_encloses_the_degree_limit_even_before_refinement():
    from unittest.mock import patch
    from loadpath.panelerror import triangle_normal_peak

    # For z = u^p the normal crosses the supplied obtuse limit at
    # p u^(p-1) = tan(180 - limit). The quadratic needs no bisection.
    for p, w, d in [(2, 1/256, 2), (5, 1/8, 4)]:
        u, v = np.meshgrid(np.linspace(0., 1., p+1), [0., 1.], indexing="ij")
        panel = S.Surface(np.stack((u, v, (u == 1.).astype(float)), axis=-1), p, 1)
        uv = np.array([[0., 0.], [w, 0.], [0., w]])
        xyz = np.column_stack((-uv[:, 0], uv[:, 1], np.zeros(3)))
        limit = 180 - np.degrees(np.arctan(p*(w/d)**(p-1)))
        crossing = (np.tan(np.radians(180-limit))/p)**(1/(p-1))
        exact = 1 - (1-crossing/w)**2
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 64 * panel.poles.nbytes):
            result = triangle_normal_peak(panel.face(), xyz, [[0, 1, 2]], uv, .001,
                                          limit_deg=limit, area_precision=1.e-6)
        row, = result["overLimit"]
        assert row["lowerFraction"] <= exact <= row["upperFraction"] <= row["lowerFraction"] + 1.e-6


def test_triangle_normal_area_resolves_reversed_shallow_slopes_in_degrees():
    from unittest.mock import patch
    from loadpath.panelerror import triangle_normal_peak

    # z = a u². On the reversed facet the passing strip ends at
    # tan(180 - L)/(2a). One degree ulp moves the cut appreciably.
    a, w = 1.e-11, 1/256
    u, v = np.meshgrid([0., .5, 1.], [0., 1.], indexing="ij")
    face = S.Surface(np.stack((u, v, a*(u == 1.)), axis=-1), 2, 1).face()
    uv = np.array([[0., 0.], [w, 0.], [0., w]])
    xyz = np.column_stack((-uv[:, 0], uv[:, 1], np.zeros(3)))
    angle = 180. - np.degrees(np.arctan(a*w))
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 16*120):
        for limit in (np.nextafter(angle, 0.), angle, np.nextafter(angle, 180.)):
            fraction = 1 - (1 - np.tan(np.radians(180.-limit))/(2*a*w))**2
            result = triangle_normal_peak(face, xyz, [[0, 1, 2]], uv, .001,
                                          limit_deg=limit, area_precision=1.e-6)
            row, = result["overLimit"]
            assert row["lowerFraction"] <= fraction <= row["upperFraction"] <= row["lowerFraction"] + 1.e-6
            assert result["areaSamples"] == 0


def test_triangle_normal_area_keeps_roundoff_on_cancelling_reversed_slopes():
    from unittest.mock import patch
    from loadpath.panelerror import triangle_normal_peak

    # A small angle can hide cancellation inside N x axis on a tilted
    # sheet or in Su itself near the stationary point of u² - 2cu.
    u, v = np.meshgrid([0., .5, 1.], [0., 1.], indexing="ij")
    for c, width, slope, a in [(0., 1., 1., 2.**-40), (.2, 2.**-40, 0., 1.)]:
        z = slope*u + a*((u == 1.) - 2*c*u)
        face = S.Surface(np.stack((u, v, z), axis=-1), 2, 1).face()
        uv = np.array([[c, 0.], [c+width, 0.], [c, width]])
        xyz = np.column_stack((-uv[:, 0], uv[:, 1], -slope*uv[:, 0]))
        angle = 180. - np.degrees(np.arctan(a*width/(1 + slope*(slope+a*width))))
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 16*120), \
                np.testing.assert_raises_regex(ValueError, "working set"):
            triangle_normal_peak(face, xyz, [[0, 1, 2]], uv, .001, limit_deg=angle, area_precision=1.e-6)


def test_triangle_normal_area_resolves_a_thin_reversed_source_facet():
    from unittest.mock import patch
    from loadpath.panelerror import triangle_normal_peak

    # The exact source normal is proportional to (-a, 0, -1). Its first
    # component loses significant digits when the two edges nearly agree.
    u, v = np.meshgrid([0., .5, 1.], [0., 1.], indexing="ij")
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    for a in (.1, 1.e-9, 1.e-11):
        face = S.Surface(np.stack((u, v, a*(u == 1.)), axis=-1), 2, 1).face()
        xyz = np.array([[0., 0., 0.], [-1., 1., a], [-1., 1.+2.**-43, a]])
        limit = 180. - np.degrees(np.arctan(2*a))
        slope = np.tan(np.radians(180. - limit))
        cut = (slope-a)/(2*a*(1+slope*a))
        fraction = 1 - (1-cut)**2
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 16*120):
            result = triangle_normal_peak(face, xyz, [[0, 1, 2]], uv, .001,
                                          limit_deg=limit, area_precision=1.e-6)
        peak = triangle_normal_peak(face, xyz, [[0, 1, 2]], uv, .001)
        assert peak["lowerDeg"] == result["lowerDeg"]
        expected = 180. - np.degrees(np.arctan(a))
        assert abs(peak["lowerDeg"] - expected) <= np.spacing(expected)
        row, = result["overLimit"]
        assert row["lowerFraction"] <= fraction <= row["upperFraction"] <= row["lowerFraction"] + 1.e-6


def test_triangle_normal_area_keeps_a_shallow_crossing_beside_a_reversed_facet():
    from unittest.mock import patch
    from loadpath.panelerror import triangle_normal_peak

    # z = a u³ cuts the first triangle at u = 1/2. An allowance based
    # on the other facet's 180 degree peak would exhaust the work budget.
    a = 3.e-11
    u, v = np.meshgrid(np.linspace(0., 1., 4), [0., 1.], indexing="ij")
    panel = S.Surface(np.stack((u, v, a*(u == 1.)), axis=-1), 3, 1)
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    xyz = np.column_stack((uv, np.zeros(3)))
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 16 * panel.poles.nbytes):
        result = triangle_normal_peak(panel.face(), xyz, [[0, 1, 2], [0, 2, 1]], uv, .001,
                                      limit_deg=np.degrees(np.arctan(3*a/4)), area_precision=1.e-6)
    near, far = result["overLimit"]
    assert near["lowerFraction"] <= .25 <= near["upperFraction"] <= near["lowerFraction"] + 1.e-6
    assert far["lowerFraction"] == far["upperFraction"] == 1.


def test_triangle_normal_area_resolves_an_affine_normal_of_varying_length():
    from loadpath.panelerror import triangle_normal_peak

    # x = (u + u²)/2 changes the normal length on a tilted plane.
    u, v = np.meshgrid([0., .25, 1.], [0., 1.], indexing="ij")
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    xyz = np.column_stack((uv, np.zeros(3)))
    # With z=u² the normal turns but stays perpendicular to the y axis.
    for z, source, angle in [(u, xyz, 45.), ((u == 1.).astype(float), xyz[:, [0, 2, 1]], 90.)]:
        face = S.Surface(np.stack((u, v, z), axis=-1), 2, 1).face()
        result = triangle_normal_peak(face, source, [[0, 1, 2]], uv, .001,
                                      limit_deg=np.nextafter(angle, 0.), area_precision=1.e-6)
        row, = result["overLimit"]
        assert row["lowerFraction"] == row["upperFraction"] == 1. and result["areaSamples"] == 0


def test_triangle_normal_area_does_not_retire_an_almost_constant_direction():
    from loadpath.panelerror import _area_candidates

    # (1+e)(1+2e) rounds to 1+3e, hiding the 2e² turn in a cross product.
    e = np.spacing(1.)
    vertices = np.array([[0., 0., -1-e, 0., 1.], [1., 0., -1-3*e, 0., 1+2*e], [0., 1., -1-e, 0., 1.]])
    entries = [dict(triangle=0, angleDeg=np.nextafter(45., 90.))]
    assert _area_candidates(entries, vertices, np.array([[0, 1, 2]]), np.zeros((1, 2)),
                            np.array([[0., 0., 1.]]), 45.) == entries


def test_triangle_normal_area_keeps_roundoff_at_a_refined_dyadic_crossing():
    from unittest.mock import patch
    from loadpath.panelerror import triangle_normal_peak

    # For z = u⁵ and a reversed facet, the intended crossing at w/4
    # moves slightly when the nearly 180 degree limit rounds to double.
    w = 1/16
    u, v = np.meshgrid(np.linspace(0, 1, 6), [0., 1.], indexing="ij")
    panel = S.Surface(np.stack((u, v, (u == 1).astype(float)), axis=-1), 5, 1)
    uv = np.array([[0., 0.], [w, 0.], [0., w]])
    xyz = np.column_stack((-uv[:, 0], uv[:, 1], np.zeros(3)))
    limit = 180 - np.degrees(np.arctan(5*(w/4)**4))
    crossing = (np.tan(np.radians(180-limit))/5)**.25
    exact = 1 - (1-crossing/w)**2
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 64 * panel.poles.nbytes):
        result = triangle_normal_peak(panel.face(), xyz, [[0, 1, 2]], uv, .001,
                                      limit_deg=limit, area_precision=1.e-6)
    row, = result["overLimit"]
    assert row["lowerFraction"] <= exact <= row["upperFraction"] <= row["lowerFraction"] + 1.e-6


def test_triangle_normal_area_localizes_the_remaining_contour_on_a_quartic():
    from unittest.mock import patch
    from loadpath.panelerror import triangle_normal_peak

    # z = u⁴. The slope crosses 4/d³ at u = 1/d, far from the peak
    # curvature at u = 1. The triangle to its right has area (1-1/d)²
    # relative to the source. Reversing the normal swaps the two areas.
    u, v = np.meshgrid(np.linspace(0, 1, 5), [0., 1.], indexing="ij")
    z = np.zeros_like(u)
    z[-1] = 1.
    face = S.Surface(np.stack((u, v, z), axis=-1), 4, 1).face()
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    xyz = np.column_stack((uv, np.zeros(3)))
    # The d=16 cut already passes with the original allocation of probes.
    # A local bound changes that allocation, so keep successful cuts.
    for d, sign, precision in ((15, 1, .001), (15, -1, .001), (16, -1, .005)):
        angle = np.degrees(np.arctan(4/d**3))
        exact = (1-1/d)**2
        if sign < 0:
            angle, exact = 180-angle, 1-exact
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 40*np.column_stack((uv, xyz)).nbytes):
            result = triangle_normal_peak(face, xyz*[sign, 1., 1.], [[0, 1, 2]], uv, .001,
                                          limit_deg=angle, area_precision=precision)
        row, = result["overLimit"]
        assert row["lowerFraction"] <= exact <= row["upperFraction"] <= row["lowerFraction"] + precision


def test_triangle_normal_area_local_cut_keeps_roundoff_at_a_reversed_quintic_crossing():
    from unittest.mock import patch
    from loadpath.panelerror import triangle_normal_peak

    # z = u⁵. At u = 1/8 the cut passes through subdivision vertices.
    # The obtuse limit and atan2 can round to neighboring radians.
    u, v = np.meshgrid(np.linspace(0, 1, 6), [0., 1.], indexing="ij")
    face = S.Surface(np.stack((u, v, (u == 1.).astype(float)), axis=-1), 5, 1).face()
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    xyz = np.column_stack((-uv[:, 0], uv[:, 1], np.zeros(3)))
    limit = 180-np.degrees(np.arctan(5/8**4))
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 128*np.column_stack((uv, xyz)).nbytes):
        result = triangle_normal_peak(face, xyz, [[0, 1, 2]], uv, .001, limit_deg=limit, area_precision=.001)
    row, = result["overLimit"]
    assert row["lowerFraction"] <= 1-(7/8)**2 <= row["upperFraction"] <= row["lowerFraction"] + .001


def test_triangle_normal_area_rejects_collapsed_quarters():
    from unittest.mock import patch
    from loadpath.panelerror import _normal_area

    # Midpoints rounding to an endpoint give unequal child areas.
    # Equal weights would report an upper bound below the exact 7/8.
    h = 4*np.spacing(.5)
    uv = np.array([[.5, 0.], [.5+h, 0.], [.5, 1.]])

    def normals(sites):
        x = (sites[:, 0]-.5)/h
        return np.column_stack((-(2+(x-.5)**2), np.zeros(len(x)), np.ones(len(x))))

    cells = np.column_stack((uv, normals(uv)))[None]
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 4*cells[0].nbytes), \
            np.testing.assert_raises_regex(ValueError, "working set"):
        _normal_area(cells, np.array([[0., 0., 1.]]), np.array([[2/h**2, 0.]]),
                     normals, np.arctan(2+1/256), .2)


def test_triangle_normal_area_evaluates_only_new_corners_after_bisection():
    from unittest.mock import patch
    from loadpath import panelerror

    # For z=uv the first facet is reversed. It retires immediately
    # while the second keeps refining around a quarter circle.
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])

    def normals(x):
        return np.column_stack((-x[:, 1], -x[:, 0], np.ones(len(x))))

    cells = np.tile(np.column_stack((uv, normals(uv))), (2, 1, 1))
    source = np.array([[0., 0., -1.], [0., 0., 1.]])
    counts = []
    field = panelerror._area_field

    def count(dot, transverse, limit):
        counts.append(dot.size)
        return field(dot, transverse, limit)

    with patch.object(panelerror, "_area_field", count):
        lo, hi, samples = panelerror._normal_area(
            cells, source, np.zeros((2, 2)), normals, np.arctan(.5), .001)
    assert lo[0] == hi[0] == 1.
    assert lo[1] <= 1 - np.pi/8 <= hi[1] <= lo[1] + .001
    assert counts[0] == 6 and sum(counts[1:]) == samples > 0


def test_triangle_normal_area_releases_projection_and_parents_before_new_probes():
    from unittest.mock import patch
    from weakref import ref
    from loadpath import panelerror

    # On the bilinear saddle the quarter circle needs several rounds.
    # Roots survive for restarts. Later parents and their projections
    # should be gone by the time the next spline batch needs workspace.
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    previous = []

    def normals(sites):
        assert all(item() is None for item in previous)
        return np.column_stack((-sites[:, 1], -sites[:, 0], np.ones(len(sites))))

    roots = np.column_stack((uv, normals(uv)))[None]
    terms = panelerror._normal_terms

    def track(cells, *args, **kwargs):
        values = terms(cells, *args, **kwargs)
        previous[:] = [ref(a) for a in values]
        if cells is not roots:
            previous.append(ref(cells))
        return values

    with patch.object(panelerror, "_normal_terms", track):
        lo, hi, samples = panelerror._normal_area(
            roots, np.array([[0., 0., 1.]]), np.zeros((1, 2)), normals, np.arctan(.5), .001)
    assert samples > 1
    assert lo[0] <= 1 - np.pi/8 <= hi[0] <= lo[0] + .001


def test_triangle_normal_area_looks_up_reordered_source_facets():
    from loadpath.panelerror import _normal_terms

    cells = np.random.default_rng(31).normal(size=(4, 3, 5))
    source = np.eye(3)
    curvature = np.array([[2., 5.], [7., 1.], [4., 3.]])
    ids = np.array([2, 0, 2, 1])
    for policy in ("ignore", "raise"):
        with np.errstate(under=policy):
            direct = _normal_terms(cells, source, curvature, transverse=True, ids=ids)
            gathered = _normal_terms(cells, source[ids], curvature[ids], transverse=True)
            np.testing.assert_array_equal(direct, gathered)


def test_triangle_normal_area_regroups_whole_facets_without_double_counting():
    from unittest.mock import patch
    from loadpath.panelerror import _normal_area

    # On z = uv the region below atan(.1) is a quarter disk. Vary
    # triangle size so facets finish at different depths and the queue
    # includes facets with some of their area already accounted for.
    radii = np.array([.5, .1, .25, .5, .4, .125, .625, .5])
    uv = (.1/radii)[:, None, None] * np.array([[0., 0.], [1., 0.], [0., 1.]])

    def normals(x):
        return np.column_stack((-x[:, 1], -x[:, 0], np.ones(len(x))))

    cells = np.concatenate((uv, normals(uv.reshape(-1, 2)).reshape(-1, 3, 3)), axis=2)
    source = np.tile([0., 0., 1.], (len(cells), 1))
    curvature = np.zeros((len(cells), 2))
    limit, precision = np.arctan(.1), .005
    full = _normal_area(cells, source, curvature, normals, limit, precision)
    calls = []

    def sample(x):
        calls.append(len(x))
        return normals(x)

    # Two batches at different depths fit in the shared storage.
    # Both must resume with the original area weights and no replay.
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 48*cells[0].nbytes):
        lo, hi, total = _normal_area(cells, source, curvature, sample, limit, precision)
    assert max(calls) <= 48 and sum(calls) == total == full[2]
    np.testing.assert_array_equal((lo, hi), full[:2])
    calls.clear()

    capacity = 24  # Fits each facet alone, but several groups must restart.
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", capacity*cells[0].nbytes):
        lo, hi, total = _normal_area(cells, source, curvature, sample, limit, precision)
    assert max(calls) <= capacity and sum(calls) == total > full[2]
    np.testing.assert_array_equal((lo, hi), full[:2])
    exact = 1 - np.pi*radii**2/2
    assert np.all((lo <= exact) & (exact <= hi) & (hi-lo <= precision))

    # A single facet cannot split its gap test across batches.
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", cells[0].nbytes), \
            np.testing.assert_raises_regex(ValueError, "working set"):
        _normal_area(cells[:1], source[:1], curvature[:1], normals, limit, precision)


def test_triangle_normal_peak_finds_a_slope_hidden_from_centres_and_edge_midpoints():
    from loadpath.panelerror import triangle_normal_peak

    # z' = 10u(1-u)(u-1/3)(u-1/2). The centre, corners and edge
    # midpoints of this triangle all have exactly the flat source normal.
    u, v = np.meshgrid(np.linspace(0, 1, 6), [0., 1.], indexing="ij")
    z = np.broadcast_to(np.array([0, 0, 1, -1, 1, 1])[:, None]/12, u.shape)
    panel = S.Surface(np.stack((u, v, z), axis=-1), 5, 1)
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    xyz = np.column_stack((uv, np.zeros(3)))
    slope = np.polynomial.Polynomial.fromroots([0., 1., 1/3, .5]) * -10
    exact = np.degrees(np.arctan(np.abs(slope(slope.deriv().roots())).max()))
    for triangles in ([[0, 1, 2]], [[2, 1, 0]]):
        peak = triangle_normal_peak(panel.face(), xyz, triangles, uv, .001)
        assert 13 < peak["lowerDeg"] <= exact <= peak["upperDeg"] <= peak["lowerDeg"] + .001
        assert sum(peak["uv"]) <= 1
        assert abs(peak["lowerDeg"] - np.degrees(np.arctan(abs(slope(peak["uv"][0]))))) < 1e-10


def test_triangle_normal_peak_localizes_curvature_outside_a_quintic_trim():
    from loadpath.panelerror import triangle_normal_peak

    # z = u^5. The trim ends inside the first quarter and the curvature
    # of the normal grows quadratically beyond it.
    u, v = np.meshgrid(np.linspace(0, 1, 6), [0., 1.], indexing="ij")
    face = S.Surface(np.stack((u, v, u == 1), axis=-1), 5, 1).face()
    end = 3/16
    uv = np.array([[x, y] for y in np.linspace(0, 1, 9) for x in (0., end)])
    triangles = np.arange(16)[:, None] + [0, 1, 2]
    triangles[1::2] = triangles[1::2, ::-1]
    peak = triangle_normal_peak(face, np.c_[uv, np.zeros(len(uv))], triangles, uv, .001)
    exact = np.degrees(np.arctan(5*end**4))
    np.testing.assert_allclose([peak["lowerDeg"], peak["upperDeg"]], exact)
    assert peak["samples"] <= len(uv) + 5*len(triangles)


def test_triangle_normal_peak_resolves_a_dense_strip_within_the_working_set():
    from loadpath.panelerror import triangle_normal_peak

    # z' = (u/end)^4 reaches 1 on the trim. Bounding it all the way to
    # u = 1/4 makes a single generation exceed the working set.
    end = 1/32
    u, v = np.meshgrid(np.linspace(0, 1, 6), [0., 1.], indexing="ij")
    z = (u == 1)/(5*end**4)
    face = S.Surface(np.stack((u, v, z), axis=-1), 5, 1).face()
    uv = np.array([[x, y] for y in np.linspace(0, 1, 513) for x in (0., end)])
    triangles = np.arange(1024)[:, None] + [0, 1, 2]
    triangles[1::2] = triangles[1::2, ::-1]
    peak = triangle_normal_peak(face, np.c_[uv, np.zeros(len(uv))], triangles, uv, .001)
    assert peak["lowerDeg"] <= 45 <= peak["upperDeg"] <= peak["lowerDeg"] + .001
    assert peak["uv"][0] == end


def test_triangle_normal_depth_preserves_small_differences_on_a_translated_span():
    from loadpath import classa, panelerror

    # On the last span x = 6u, y = v and z = K + (2u-1)^3, so |Nuu| = 48.
    # Subdividing positions first rounds the first eighth's rise away.
    x, v = np.meshgrid([0., 1., 3., 5., 6.], [0., 1.], indexing="ij")
    k = 2.**45
    z = np.broadcast_to(np.array([0., k, k, k, k+1])[:, None], x.shape)
    knots = np.r_[[0.]*4, .5, [1.]*4]
    face = S.Surface(np.stack((x, v, z), axis=-1), 3, 1, uknots=knots).face()
    uv = np.array([[.51, 0.], [.52, 0.], [.51, 1.]])
    bound = panelerror._normal_second_bounds(classa._face_eval(face), uv, np.array([[0, 1, 2]]),
                                             finer=True, extra=1)
    np.testing.assert_array_equal(bound, [[48., 0.]])


def test_triangle_normal_depth_respects_knot_spacing_and_net_size():
    from unittest.mock import patch
    from loadpath import classa, panelerror

    # Three cubic spans in U and one in V. A four-step gap accepts
    # quarters only, even with enough probes for eight parts per span.
    u, v = np.meshgrid(np.linspace(0, 1, 6), [0., 1.], indexing="ij")
    net = np.stack((u, v, u**2), axis=-1)
    probes = 3*8**2
    rows = np.arange(probes)
    cells = np.tile([[0., 0.], [1/24, 0.], [0., 1/8]], (probes, 1, 1))
    for gap, expected in [(4*np.spacing(.5), 2), (.25, 3)]:
        knots = np.r_[[0.]*4, .5, .5+gap, [1.]*4]
        ev = classa._face_eval(S.Surface(net, 3, 1, uknots=knots).face())
        assert panelerror._normal_depth(ev, cells, rows) == expected
        assert panelerror._normal_depth(ev, cells, rows[:-1]) == 2
        # A broad box inherits the interior maxima even on the finer grid.
        assert panelerror._normal_depth(ev, 4*cells, rows) == 2
        net_bytes = probes*4*2*3*net.itemsize
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", net_bytes-1):
            assert panelerror._normal_depth(ev, cells, rows) == 2


def test_triangle_normal_bounds_scale_by_the_original_knot_interval():
    from loadpath import classa, panelerror

    # On the last span x = ((u-1+h)/h)^3, y = v, so |Nuu| = 6/h^3.
    # The rounded last quarter takes two floating-point steps, not 1.5.
    step = np.spacing(.5)
    h = 6*step
    knots = np.r_[[0.]*4, 1-h, [1.]*4]
    x, v = np.meshgrid([0., 0., 0., 0., 1.], [0., 1.], indexing="ij")
    face = S.Surface(np.stack((x, v, np.zeros_like(x)), axis=-1), 3, 1, uknots=knots).face()
    uv = np.array([[1-step, 0.], [1., 0.], [1., 1.]])
    bound = panelerror._normal_second_bounds(classa._face_eval(face), uv, np.array([[0, 1, 2]]), finer=True)
    np.testing.assert_allclose(bound[0, 0], 6/h**3)


def test_triangle_normal_peak_keeps_halves_when_quarters_collapse():
    from loadpath.panelerror import triangle_normal_peak

    # A two-step knot interval off the trim can only be halved once.
    knots = np.r_[[0.]*4, .5, .5 + 2*np.spacing(.5), [1.]*4]
    t = np.convolve(knots[1:-1], np.ones(3)/3, "valid")
    u, v = np.meshgrid(np.linspace(0, 1, 4), t, indexing="ij")
    z = np.broadcast_to(np.array([0, 0, 1, 1])[:, None]/3, u.shape)
    face = S.Surface(np.stack((u, v, z), axis=-1), 3, 3, vknots=knots).face()
    uv = np.array([[x, y] for y in np.linspace(0, .125, 25) for x in (0., 1.)])
    triangles = np.arange(48)[:, None] + [0, 1, 2]
    triangles[1::2] = triangles[1::2, ::-1]
    peak = triangle_normal_peak(face, np.c_[uv, np.zeros(len(uv))], triangles, uv, .001)
    exact = np.degrees(np.arctan(.5))  # z' = 2u(1-u)
    assert peak["lowerDeg"] <= exact <= peak["upperDeg"] <= peak["lowerDeg"] + .001


def test_triangle_normal_peak_bounds_a_mixed_interior_extremum_across_knots():
    from loadpath.panelerror import triangle_normal_peak

    # z = x - x³/3 - xy² with (x,y) centred at (.37,.31).
    # |grad z|² = (1-r²)² + 4x²y² <= 1 since r² < 1 on the square.
    t = np.linspace(0, 1, 4)
    u, v = np.meshgrid(t, t, indexing="ij")
    x, y = u-.37, v-.31
    B = S.basis(4, 3, False, t)
    z = np.linalg.solve(B, np.linalg.solve(B, x-x**3/3-x*y*y).T).T
    panel = S.Surface(np.stack((u, v, z), axis=-1)).insert_knots(u=[.36, .83], v=[.28, .49])
    uv = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    xyz = np.column_stack((uv, np.zeros(4)))
    peak = triangle_normal_peak(panel.face(), xyz, [[3, 2, 1], [0, 1, 2]], uv, .0001)
    assert peak["triangle"] == 1
    assert peak["lowerDeg"] <= 45 <= peak["upperDeg"] <= peak["lowerDeg"] + .0001
    np.testing.assert_allclose(peak["uv"], [.37, .31], atol=.002)


def test_triangle_normal_peak_splits_an_affine_field_even_with_zero_curvature():
    from loadpath.panelerror import triangle_normal_peak

    u, v = np.meshgrid([0., .5, 1.], [0., 1.], indexing="ij")
    square = np.where(u == .5, -.25, .25)  # (u - .5)²
    uv = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    xyz = np.column_stack((uv, np.zeros(4)))
    # On the reversed facet all three corners read 135°, but the
    # interpolated normal is exactly opposite the facet at u = .5.
    face = S.Surface(np.stack((u, v, square), axis=-1), 2, 1).face()
    peak = triangle_normal_peak(face, xyz, [[0, 1, 2], [1, 2, 3]], uv, .01)
    assert peak["triangle"] == 1 and peak["lowerDeg"] == peak["upperDeg"] == 180.
    # The folded map has a vanishing normal on the same line.
    folded = S.Surface(np.stack((square, v, 0*u), axis=-1), 2, 1).face()
    with np.testing.assert_raises_regex(ValueError, "undefined panel normal"):
        triangle_normal_peak(folded, xyz, [[0, 1, 2]], uv, .01)


def test_triangle_normal_peak_preserves_reversed_facets_and_rejects_invalid_data():
    from loadpath.panelerror import triangle_normal_peak

    u, v = np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 4), indexing="ij")
    panel = S.Surface(np.stack((u, v, 0*u), axis=-1))
    uv = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    xyz = np.column_stack((uv, uv[:, 0]))
    triangles = [[0, 1, 2], [1, 2, 3]]
    peak = triangle_normal_peak(panel.face(), xyz, triangles, uv, .01)
    assert peak["triangle"] == 1
    np.testing.assert_allclose([peak["lowerDeg"], peak["upperDeg"]], 135.)
    with np.testing.assert_raises_regex(ValueError, "degenerate"):
        triangle_normal_peak(panel.face(), xyz, [[1, 2, 2]], uv, .01)
    with np.testing.assert_raises_regex(ValueError, "positive precision"):
        triangle_normal_peak(panel.face(), xyz, triangles, uv, np.nan)
    with np.testing.assert_raises_regex(ValueError, "C2"):
        triangle_normal_peak(panel.insert_knots(u=[.5, .5]).face(), xyz, triangles, uv, .01)
    panel.geom.SetWeight(2, 2, .75)
    with np.testing.assert_raises_regex(ValueError, "polynomial"):
        triangle_normal_peak(panel.face(), xyz, triangles, uv, .01)


def test_trim_loop_peak_on_a_closing_edge_and_at_a_vertex():
    from loadpath import classa, panelerror

    # Rational graph with its unique maximum at (.37, .31), on the
    # oblique closing edge v = .125 + .5u, between knots and off-centre.
    u, v = np.meshgrid([0., .5, 1.], [0., .5, 1.], indexing="ij")
    w = 1 + u*v
    z = w - .37**2 - .31**2 + .74*u + .62*v - (u == 1) - (v == 1)
    net = np.stack((u + (u == 1)*v, v + (v == 1)*u, z), axis=-1)
    surface = S.Surface(net/w[..., None], 2, 2, weights=w).insert_knots(u=[.36], v=[.32])
    ev = classa._face_eval(surface.face())
    uv = np.array([[1., .625], [.5, 1.], [0., .125]])
    xyz = np.column_stack((uv, np.zeros(3)))
    peak = panelerror._loop_peak(ev, xyz, uv, 1e-7)
    assert peak["edge"] == 2 and abs(peak["fraction"] - .37) < .001
    assert peak["lower"] <= 1 <= peak["upper"] <= peak["lower"] + 1e-7
    np.testing.assert_allclose(peak["point"], xyz[2] + peak["fraction"]*(xyz[0]-xyz[2]))
    np.testing.assert_allclose(peak["uv"], peak["point"][:2])

    # Splitting at the peak must assign the vertex to its outgoing edge.
    q = np.vstack((uv, [.37, .31]))
    peak = panelerror._loop_peak(ev, np.column_stack((q, np.zeros(4))), q, 1e-7)
    assert peak["edge"] == 3 and peak["fraction"] == 0.
    np.testing.assert_allclose(peak["lower"], 1., rtol=1e-13)
    with np.testing.assert_raises_regex(ValueError, "nonzero edges"):
        panelerror._loop_peak(ev, xyz, uv[[0, 1, 0]], 1e-7)


def test_triangle_boxes_cover_every_span_even_with_a_large_gather():
    from loadpath.panelerror import _box_maxima

    rng = np.random.default_rng(37)
    bounds = rng.random((9, 15, 2))
    x, y = np.array([0, 2, 5, 4]), np.array([0, 5, 1, 3])
    nx, ny = np.array([8, 0, 0, 3]), np.array([14, 6, 0, 0])
    expected = [bounds[i:i+w+1, j:j+h+1].max(axis=(0, 1))
                for i, j, w, h in zip(x, y, nx, ny)]
    np.testing.assert_array_equal(_box_maxima(bounds, x, y, nx, ny), expected)

    # Cover enough large rectangles to exercise the bounded-memory path.
    n = 1 + S._BASIS_CACHE_MAX_ENTRY // bounds.nbytes
    broad = [np.full(n, v[0]) for v in (x, y, nx, ny)]
    np.testing.assert_array_equal(_box_maxima(bounds, *broad), np.tile(expected[0], (n, 1)))


def test_triangle_curvature_matches_direct_cell_norms_for_edges_and_faces():
    from scipy.interpolate import BSpline
    from loadpath import panelerror as pe

    # Nonuniform, unequal axes. Include knot hits and an interior span
    # that can dominate the bounds even when it holds no sample vertex.
    U = BSpline(np.r_[[0.]*4, .25, .75, [1.]*4], np.eye(6), 3)
    V = BSpline(np.r_[[0.]*6, .4, [1.]*6], np.eye(7), 5)
    uv = np.array([[0., 0.], [.25, .4], [.75, 0.], [1., 1.], [.03, .05]])
    faces = np.array([[0, 1, 4], [2, 3, 1], [3, 0, 2]], dtype=np.int32)
    rng = np.random.default_rng(264)
    for finer in (False, True):
        u, A = pe._spans(U, finer)
        v, B = pe._spans(V, finer)
        du, dv = np.diff(u)[:, None], np.diff(v)[None, :]
        for dim in (1, 3):
            net = rng.normal(size=(6, 7, dim))
            controls = A @ net.transpose(2, 0, 1) @ B.T
            cells = controls.reshape(dim, len(u)-1, 4, len(v)-1, 6).transpose(0, 1, 3, 2, 4)

            def peak(d):
                return np.linalg.norm(d, axis=0).max(axis=(-2, -1))

            uu = 6*peak(np.diff(cells, 2, axis=-2))/du**2
            vv = 20*peak(np.diff(cells, 2, axis=-1))/dv**2
            uv_term = 15*peak(np.diff(np.diff(cells, axis=-1), axis=-2))/(du*dv)
            hull = np.stack((uu+uv_term, vv+uv_term), axis=-1)
            # A larger neighbouring cell can mask an underestimated bound
            # in the triangle lookup. Check every span before aggregation.
            actual = pe._curvature(U, V, net, uv, faces, finer, boxes=lambda bounds: bounds)
            np.testing.assert_array_equal(actual, hull)
            for ids in (faces, faces[::-1, :2]):
                expected = []
                for row in ids:
                    i = u[1:-1].searchsorted(uv[row, 0])
                    j = v[1:-1].searchsorted(uv[row, 1])
                    block = hull[i.min():i.max()+1, j.min():j.max()+1]
                    expected.append(block.max(axis=(0, 1)))
                np.testing.assert_array_equal(pe._curvature(U, V, net, uv, ids, finer), expected)


def test_triangle_second_norm_preserves_difference_order_and_nonfinite_cells():
    from loadpath.panelerror import _second_norm

    # The first row steps from 1 to 2, the others are constant.
    # Differencing along u first would round the mixed peak to 2.
    cells = np.zeros((3, 2, 4, 3, 5)).transpose(0, 1, 3, 2, 4)
    cells[0, 1, 2, 0] = [1., 2., 2., 2., 2.]
    cells[0, 1, 2, 1:] = 2.**54
    cells[1, 0, 1, 0, 0] = np.nan
    actual = np.empty((2, 3))
    _second_norm(cells, (0, 1), (1, 0), actual)
    np.testing.assert_array_equal(actual, [[0., np.nan, 0.], [0., 0., 1.]])


def test_triangle_span_lookup_reuses_indices_only_and_propagates_nan():
    from unittest.mock import patch
    from loadpath.panelerror import _box_reducer

    boxes = np.array([[0, 1], [0, 2], [1, 0], [2, 0]])
    lookup = _box_reducer(3, *boxes)
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 0):
        broad = _box_reducer(3, *boxes)
    bounds = np.arange(12.).reshape(2, 3, 2)
    for reduce in (lookup, broad):
        np.testing.assert_array_equal(reduce(bounds), [[10, 11], [10, 11]])
    bounds[0, 1] = [30., np.nan]
    for reduce in (lookup, broad):
        np.testing.assert_array_equal(reduce(bounds), [[30, np.nan], [10, 11]])


def test_triangle_span_scan_keeps_interior_and_far_edge_maxima_separate():
    from loadpath.panelerror import _box_reducer

    # Overlapping rectangles, a single row and a single cell. Neither
    # directional maximum of the large rectangle is at a corner.
    spans = np.array([[0, 1, 3], [1, 2, 3], [3, 0, 0], [3, 2, 0]])
    reduce = _box_reducer(5, *spans)
    bounds = np.zeros((4, 5, 2))
    bounds[1, 2] = [9., 1.]
    bounds[3, 3] = [2., 7.]
    bounds[1, 0] = [99., 99.]  # outside all three boxes
    np.testing.assert_array_equal(reduce(bounds), [[9., 7.], [9., 1.], [2., 7.]])
    bounds[1, 2] = [np.nan, 0.]
    bounds[1, 4] = [1., 8.]
    np.testing.assert_array_equal(reduce(bounds), [[np.nan, 8.], [np.nan, 8.], [2., 7.]])


def test_triangle_height_cache_preserves_bounds_and_witnesses_across_steps():
    from unittest.mock import patch
    from loadpath.panelerror import _HeightPeak

    # Unequal knot grids, a point on a knot and a vertex outside the trim.
    uv = np.array([[0., 0.], [.5, .15], [.8, .8], [.1, .9], [1., 1.]])
    triangles = np.array([[0, 1, 3], [1, 2, 3]])
    args = uv, np.array([0., .1, -.04, .03, 5.]), triangles, (7, 9), 1.e-5
    cached = _HeightPeak(*args)
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 0):
        plain = _HeightPeak(*args)
    assert cached.basis is not None and cached.boxes is not None
    assert plain.basis is None and plain.boxes is None
    rng = np.random.default_rng(813)
    for net in rng.normal(size=(3, 63)):
        for limit in (None, .1):
            a, b = cached.bound(net, limit=limit), plain.bound(net, limit=limit)
            assert a[:3] == b[:3] and a[4] == b[4]
            np.testing.assert_array_equal(a[3], b[3])


def test_triangle_basis_preserves_each_adaptive_midpoint_and_witness():
    from unittest.mock import patch
    from scipy.interpolate import BSpline
    from loadpath import panelerror

    # Reuse one scratch row for unequal degrees. The first split hits
    # a repeated knot, and later levels must retain the same edge order.
    U = BSpline(np.r_[[0.]*5, .5, .5, [1.]*5], np.eye(7), 4)
    V = BSpline(np.r_[[0.]*3, [1.]*3], np.eye(3), 2)
    uv = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    net = np.zeros((7, 3, 1))
    net[3, 1] = 1.

    def run():
        levels = []

        def record(ids, points, errors):
            levels.append((ids.tobytes(), points.tobytes(), errors.tobytes()))

        result = panelerror._bound(U, V, net, uv, np.zeros((4, 1)), np.array([[0, 1, 2], [3, 2, 1]]),
                                   1.e-5, on_midpoints=record)
        assert len(levels) > 1
        return levels, result[:3], result[3].tobytes(), result[4]

    with patch.object(panelerror, "_fill_basis_rows", return_value=False):
        expected = run()
    # Once the two span transforms are cached, no subdivision level
    # needs a generic spline evaluation on this regular chart.
    with patch.object(panelerror, "_fill_basis_rows", wraps=panelerror._fill_basis_rows) as fill:
        assert run() == expected
    if not panelerror.config.DISABLE_JIT:
        assert fill.call_count == 2 * (1 + len(expected[0]))


def test_triangle_quintic_weights_keep_knot_sides_and_replay_nonfinite_batches():
    from scipy.interpolate import BSpline
    from loadpath import panelerror

    knots = np.r_[[0.]*6, .125, [.625]*4, [1.]*6]
    basis = BSpline(knots, np.eye(11), 5)
    # The other axis can have higher degree. Leave its spare columns
    # poisoned and visit a repeated knot from both sides in one batch.
    work = np.full((1, 8), np.nan)
    sites = np.array([0., .125, np.nextafter(.625, 0.), .625, np.nextafter(.625, 1.), 1.])
    rows = np.zeros((len(sites), len(basis.c)))
    assert panelerror._quintic_values(knots, sites, work, rows)
    assert rows.tobytes() == basis(sites).tobytes()
    sites[2] = np.nan
    assert not panelerror._quintic_values(knots, sites, work, rows)
    np.testing.assert_array_equal(panelerror._basis_values(basis, sites[::-1], work), basis(sites[::-1]))


def test_triangle_bisection_preserves_corner_order_and_averages_only_source_data():
    from loadpath import panelerror

    rng = np.random.default_rng(541)
    rows = np.array([0, 2, 4, 5])
    for corners, offset in ((2, 5), (3, 3), (3, 5)):
        cells = rng.normal(size=(6, corners, 2*offset-2))
        edges = np.array([2, 0, 1, 2]) if corners == 3 else np.zeros(len(rows), int)
        # Rotate the selected edge to the front as in the original gather.
        order = (edges[:, None] + np.arange(corners)) % corners
        parents = cells[rows[:, None], order]
        mid = (parents[:, 0, :offset] + parents[:, 1, :offset]) / 2
        n = len(rows)
        for policy in ("ignore", "raise"):
            with np.errstate(under=policy):
                got = panelerror._bisect_cells(cells, rows, edges, offset)
            # The evaluator fills the signed errors and the right midpoint later.
            np.testing.assert_array_equal(got[:n, 1, :offset], mid)
            np.testing.assert_array_equal(got[:n, 0], parents[:, 0])
            np.testing.assert_array_equal(got[n:, 1], parents[:, 1])
            if corners == 3:
                np.testing.assert_array_equal(got[:n, 2], parents[:, 2])
                np.testing.assert_array_equal(got[n:, 2], parents[:, 2])

    # A nonfinite average must still respect the caller's overflow policy.
    cells.fill(np.finfo(float).max)
    with np.errstate(over="raise"), np.testing.assert_raises(FloatingPointError):
        panelerror._bisect_cells(cells, rows, edges, offset)


def test_triangle_corner_peak_follows_face_order_and_ignores_unused_vertices():
    from loadpath.panelerror import _start_cells

    corners = np.arange(20., dtype=float).reshape(5, 4)
    corners[:, 3] = [1., 2., 5., -2., 0.]
    faces = np.array([[4, 3, 0], [0, 1, 4]])
    cells = np.empty((2, 3, 4))
    lengths = np.linalg.norm(corners[:, 3:], axis=1)
    assert _start_cells(corners, faces, lengths, cells) == (0, 1)
    np.testing.assert_array_equal(cells, corners[faces])
    lengths[1] = np.nan
    assert _start_cells(corners, faces, lengths, cells) == (-1, -1)


def test_triangle_midpoint_peak_keeps_first_rounded_tie_and_both_owners():
    from loadpath.panelerror import _finish_children

    owners = np.array([3, 0, 2, 3])
    rows = np.array([0, 2, 3])
    ids = np.empty(6, dtype=int)
    for offset in (3, 5):
        cells = np.zeros((6, 3, 2*offset-2))
        mid = cells[:3, 1]
        mid[:, offset] = [-1., 1., .25]
        if offset == 5:
            # The second squared length is one ulp larger but both roots equal one.
            mid[1, 6] = 2.**-26
        assert _finish_children(cells, offset, owners, rows, ids) == (0, 1.)
        np.testing.assert_array_equal(cells[3:, 0], mid)
        np.testing.assert_array_equal(ids, [3, 2, 3, 3, 2, 3])
        mid[1, offset] = np.finfo(float).max
        with np.errstate(over="ignore"):
            assert _finish_children(cells, offset, owners, rows, ids)[0] == -1


def test_triangle_edge_selection_matches_bernstein_coefficients():
    from loadpath.panelerror import _split_edges

    # Duplicated, reordered owners as in a subdivision round. Two equal
    # edge coefficients on the first cell exercise deterministic bisection.
    rng = np.random.default_rng(73)
    owners = np.array([2, 0, 1, 0, 2, 1])
    curvature = rng.uniform(1., 6., (3, 2))
    for dim in (1, 3):
        offset = 2 + dim
        cells = rng.random((len(owners), 3, offset + dim))
        cells[0, 1] = cells[0, 0]
        cells[0, 2, :2] += 2.
        nxt = np.roll(cells, -1, axis=1)
        delta = (cells[:, :, :2] - nxt[:, :, :2])**2
        base = np.linalg.norm(cells[:, :, offset:] + nxt[:, :, offset:], axis=2)/2
        coeff = base + (delta * curvature[owners, None]).sum(axis=2)/4
        best = np.median(coeff.max(axis=1))
        for finer in (curvature[:0], curvature/2):
            upper = coeff.max(axis=1)
            if len(finer):
                tight = base + (delta * finer[owners, None]).sum(axis=2)/4
                upper[tight.max(axis=1) < best] = best
            keep = upper > best + .001
            rows, edges, retired = _split_edges(cells, offset, owners, curvature, finer, best, .001, best)
            np.testing.assert_array_equal(rows, np.flatnonzero(keep))
            np.testing.assert_array_equal(edges, coeff[keep].argmax(axis=1))
            assert edges[0] == 1 and retired == upper[~keep].max(initial=best)
        # A later level may need only a prefix of the same buffer, or
        # retire every cell. Stale choices must not enter either result.
        work = np.full((2, len(owners)), -1, dtype=np.intp)
        for size, threshold in [(len(owners), 0.), (2, best), (1, coeff.max())]:
            args = cells[:size], offset, owners[:size], curvature, curvature[:0], threshold, .001, threshold
            rows, edges, _ = _split_edges(*args, work=work)
            keep = coeff[:size].max(axis=1) > threshold + .001
            np.testing.assert_array_equal(rows, np.flatnonzero(keep))
            np.testing.assert_array_equal(edges, coeff[:size][keep].argmax(axis=1))
        with np.testing.assert_raises_regex(ValueError, "buffer"):
            _split_edges(*args, work=work[:, :0])
        cells[0, 1, -1] = np.nan
        with np.testing.assert_raises_regex(ValueError, "non-finite"):
            _split_edges(cells, offset, owners, curvature, curvature[:0], best, .001, best)


def test_triangle_peak_rational_interior_across_knots_and_after_elevation():
    from loadpath.panelerror import triangle_peak

    # S = (u, v, 1 - ((u-.37)^2 + (v-.31)^2)/(1+uv)). The mixed
    # weight derivative is nonzero and the peak misses every vertex.
    u, v = np.meshgrid([0., .5, 1.], [0., .5, 1.], indexing="ij")
    w = 1 + u*v
    z = w - .37**2 - .31**2 + .74*u + .62*v - (u == 1) - (v == 1)
    net = np.stack((u + (u == 1)*v, v + (v == 1)*u, z), axis=-1)
    s = S.Surface(net/w[..., None], 2, 2, weights=w)
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    xyz = np.column_stack((uv, np.zeros(3)))
    split = s.insert_knots(u=[.36], v=[.32])
    raised = split.geom.Copy()
    raised.IncreaseDegree(15, 7)
    for g in (split.geom, raised):
        row = triangle_peak(S.face(g), xyz, [[0, 1, 2]], uv, 1e-6)
        assert row["lower"] <= 1 <= row["upper"] <= row["lower"] + 1e-6
        point = np.array(g.Value(*row["uv"]).Coord())
        np.testing.assert_allclose(np.linalg.norm(point-row["point"]), row["lower"], atol=1e-12, rtol=0)
    with np.testing.assert_raises_regex(ValueError, "continuous first derivatives"):
        triangle_peak(split.insert_knots(u=[.36]).face(), xyz, [[0, 1, 2]], uv, 1e-6)

    # Here only quarter-unit increments can be returned for u.
    offset = 2.**50
    s.geom.SetUKnots(S._arr1([offset, offset+1]))
    with np.testing.assert_raises_regex(ValueError, "parameter resolution"):
        triangle_peak(s.face(), xyz, [[0, 1, 2]], uv+[offset, 0.], 1e-6)


def test_triangle_peak_pruning_preserves_the_violating_witness():
    from scipy.interpolate import BSpline
    from scipy.optimize import brentq
    from loadpath import panelerror

    # The quintic falls steeply outside the retained triangle. Its
    # strongly concave height has one interior maximum on this trim.
    basis = BSpline(np.r_[np.zeros(6), np.ones(6)], np.eye(6), 5)
    uv = np.array([[0., 0.], [.2, 0.], [0., .2]])
    t = np.arange(6)/5

    def profile(a):
        # Bernstein coefficients of -(u-a)^2 - 10 u^5.
        return -(t-a)**2 + t*(1-t)/4 - 10*(t == 1)

    net = 1 + profile(.07)[:, None] + profile(.09)[None, :]
    roots = np.array([brentq(lambda x: x + 25*x**4 - a, 0, a) for a in (.07, .09)])
    peak = 1 - np.sum((roots - [.07, .09])**2 + 10*roots**5)
    args = basis, basis, net[:, :, None], uv, np.zeros((3, 1)), np.array([[0, 1, 2]]), .00005
    full = panelerror._bound(*args)
    pruned = panelerror._bound(*args, limit=.8)
    assert pruned[0] == full[0] and pruned[2] == full[2] and pruned[4] < full[4]
    np.testing.assert_array_equal(pruned[3], full[3])
    assert pruned[0] <= peak <= pruned[1] <= pruned[0] + args[-1]
    # A still-feasible fit keeps its original upper bound and stopping rule.
    feasible = panelerror._bound(*args, limit=1.)
    assert feasible[:3] == full[:3] and feasible[4] == full[4]


def test_world_space_roundoff_cannot_hide_behind_an_exact_height_fit():
    # Greville coordinates on a flat panel lose precision on translation.
    x, y = np.meshgrid([-10., 0, 10], [-5., 0, 5])
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    i = np.array([0, 1, 3, 4])
    triangles = (i[:, None, None] + [[0, 1, 3], [3, 1, 4]]).reshape(-1, 3)
    settings = dict(rms_tolerance=.001, max_deviation=.0001, triangles=triangles, triangle_precision=.00001)
    S.fit_scattered_panel(points, **settings)
    with np.testing.assert_raises_regex(ValueError, "world-space"):
        S.fit_scattered_panel(points + 1e13, **settings)


def test_scattered_projection_batches_distinct_peaks_on_shared_edges(monkeypatch):
    from loadpath.panelerror import _MeshPeak

    # Each strip interpolates the four corner heights of 4u(1-u) + v(1-v).
    # The two triangles in a strip share the same peak on their diagonal.
    u, v = np.meshgrid([0., 1.], [0., .5, 1.])
    uv = np.column_stack((u.ravel(), v.ravel()))
    faces = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4]])
    i = np.arange(6)
    b = i*(5-i)/20
    h = (4*b[:, None] + b[None, :]).ravel()
    args = uv, (v*(1-v)).ravel(), faces, (6, 6)
    mesh = _MeshPeak(*args, 1.03, .001)
    assert mesh.add_violation(h, batch=True)
    assert mesh.values == [.125, .125]
    expected = [mesh.row([.5, t]) for t in (.25, .75)]
    np.testing.assert_array_equal(mesh.rows, expected)

    # The observed peak of 1.0625 exceeds this projection target but
    # the global upper bound already fits inside the reserved margin.
    accepted = _MeshPeak(*args, 1.06325, .001)
    assert not accepted.add_violation(h, batch=True)
    assert not accepted.rows

    # Even without room for extra rows the global witness must survive.
    monkeypatch.setattr(S, "_BASIS_CACHE_MAX_ENTRY", h.nbytes)
    limited = _MeshPeak(*args, 1.03, .001)
    assert limited.add_violation(h, batch=True)
    np.testing.assert_array_equal(limited.rows, expected[:1])

    # Earlier samples on the first strip's left edge are now slack.
    # They consume storage but must not exhaust the next batch.
    for free in (1, 2):
        previous = _MeshPeak(*args, 1.03, .001)
        for t in np.linspace(0., .5, h.size):
            previous.rows.append(previous.row((0., t)))
            previous.values.append(.5*t)
        monkeypatch.setattr(S, "_BASIS_CACHE_MAX_ENTRY", (h.size + free) * h.nbytes)
        assert previous.add_violation(h, batch=True)
        np.testing.assert_array_equal(previous.rows[h.size:], expected[:free])


def test_scattered_projection_keeps_batching_on_an_oblique_ripple():
    from loadpath.panelerror import triangle_peak

    # The fit revisits the triangle constraints while finding the RMS
    # multiplier. One new contact per pass exhausted the projection loop.
    x, y = np.meshgrid(np.linspace(-10, 10, 6), np.linspace(-6, 6, 6))
    z = (x*x + 2*y*y)/60 + np.cos(.3*x + .15*y + .4)
    points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    faces = (i[:, None, None] + [[0, 1, 6], [6, 1, 7]]).reshape(-1, 3)
    fit = S.fit_scattered_panel(points, .09, (7, 7), max_deviation=.18, peak_method="project",
                                triangles=faces, triangle_precision=.0001)
    assert fit.fit["rmsDeviation"] <= .09
    assert triangle_peak(fit.face(), points, faces, fit.sample_uv, .00001)["upper"] <= .18


def test_scattered_projection_resolves_parallel_crests_with_a_single_quintic_span():
    from loadpath.panelerror import triangle_peak

    # Correcting one triangle at a time on this symmetric crown led to
    # dependent active rows before the other crests could be constrained.
    x, y = np.meshgrid(np.linspace(-10, 10, 9), np.linspace(-6, 6, 9))
    z = .8*np.cos(.3*x) + y*y/20
    points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    faces = (i[:, None, None] + [[0, 1, 9], [9, 1, 10]]).reshape(-1, 3)
    fit = S.fit_scattered_panel(points, .12, (6, 6), max_deviation=.12, peak_method="project",
                                triangles=faces, triangle_precision=.0001)
    assert fit.fit["rmsDeviation"] <= .12
    assert triangle_peak(fit.face(), points, faces, fit.sample_uv, .00001)["upper"] <= .12


def test_projection_adds_an_interior_constraint_even_when_all_vertices_pass():
    from loadpath import classa
    from loadpath.panelerror import triangle_peak

    # The quadratic meets both vertex limits. Its crest runs between
    # samples and projecting it onto the peak limit consumes extra RMS.
    x, y = np.meshgrid(np.linspace(-10, 10, 7), np.linspace(-5, 5, 7))
    points = np.column_stack((x.ravel(), y.ravel(), (.8*np.cos(x*.3) + y*y/20).ravel()))
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    triangles = (i[:, None, None] + [[0, 1, 7], [7, 1, 8]]).reshape(-1, 3)
    settings = dict(rms_tolerance=.17, poles=(7, 7), max_deviation=.25, peak_method="project")
    vertex = S.fit_scattered_panel(points, **settings)
    assert vertex.fit["maxDeviation"] < .25
    assert triangle_peak(vertex.face(), points, triangles, vertex.sample_uv, .0001)["lower"] > .26
    fit = S.fit_scattered_panel(points, **settings, triangles=triangles, triangle_precision=.0001)
    assert triangle_peak(fit.face(), points, triangles, fit.sample_uv, .00005)["upper"] <= .25
    np.testing.assert_array_equal(fit.sample_uv, vertex.sample_uv)
    xyz = classa._face_eval(fit.face()).derivs(fit.sample_uv, order=0)[0, 0]
    rms = np.sqrt(np.mean(np.sum((xyz - points)**2, axis=1)))
    np.testing.assert_allclose(fit.fit["rmsDeviation"], rms, atol=1e-10)
    assert fit.fit["rmsDeviation"] <= .17


def test_surface_step_keeps_exact_uv_sides_after_compact_export():
    from unittest.mock import patch
    from OCP.BRep import BRep_Tool
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_Controller
    from loadpath import classa, step

    x, y = np.mgrid[-20.:20.:7j, -10.:10.:7j]
    panel = S.Surface(np.stack((x, y, np.cos(x/6)*np.sin(y/4)), axis=-1), 5, 5)
    STEPControl_Controller.Init_s()
    mode = "write.surfacecurve.mode"
    original = Interface_Static.IVal_s(mode)
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "panel.step")
            step.write_step(panel.face(), path, pcurves=False)
            with open(path) as f:
                assert "PCURVE(" not in f.read()
            for full in (True, False):
                Interface_Static.SetIVal_s(mode, 0)
                S.write_step(panel, path, full_precision=full)
                assert Interface_Static.IVal_s(mode) == 0
                face, = classa._topology(step.read_step(path))[0]
                geom = BRep_Tool.Surface_s(face)
                assert classa._uv_rectangle(face, *geom.Bounds())
                if full:
                    np.testing.assert_array_equal(S.Surface.from_geom(geom).poles, panel.poles)

            with patch("OCP.STEPControl.STEPControl_Writer") as writer:
                writer.return_value.Transfer.return_value = None
                with np.testing.assert_raises_regex(RuntimeError, "could not transfer"):
                    S.write_step(panel, path)
            assert Interface_Static.IVal_s(mode) == 0
    finally:
        Interface_Static.SetIVal_s(mode, original)


def test_panel_limit_between_samples_survives_step():
    from loadpath import classa, step
    from loadpath.panelerror import triangle_peak

    x, y = np.meshgrid(np.linspace(-10, 10, 7), np.linspace(-5, 5, 7))
    z = .8*np.cos(x*.3) + y*y/20
    points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    triangles = (i[:, None, None] + [[0, 1, 7], [7, 1, 8]]).reshape(-1, 3)
    settings = dict(rms_tolerance=.25, poles=(7, 7), max_deviation=.25)
    vertex = S.fit_scattered_panel(points, **settings)
    assert vertex.fit["maxDeviation"] <= .25
    assert triangle_peak(vertex.face(), points, triangles, vertex.sample_uv, .0001)["lower"] > .26
    fit = S.fit_scattered_panel(points, **settings, triangles=triangles, triangle_precision=.0001)
    assert fit.fit["rmsDeviation"] <= .25
    refined = next(S.scattered_refinements(points, fit))
    assert triangle_peak(refined.face(), points, triangles, refined.sample_uv, .00005)["upper"] <= .25
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "bounded.step")
        S.write_step(S.trim_panel(fit, triangles), path)
        face, = classa._topology(step.read_step(path))[0]
        assert triangle_peak(face, points, triangles, fit.sample_uv, .00005)["upper"] <= .25
    with np.testing.assert_raises_regex(ValueError, "triangle_precision"):
        S.fit_scattered_panel(points, **settings, triangles=triangles)
    with np.testing.assert_raises_regex(ValueError, "indexing"):
        S.fit_scattered_panel(points, **settings, triangles=triangles-1, triangle_precision=.001)


def test_mesh_trim_keeps_a_notch_and_a_hole_after_step():
    from OCP.BRepCheck import BRepCheck_Analyzer
    from loadpath.step import read_step

    # A flat 5 x 4 panel, missing one corner cell and one interior cell.
    points = np.array([[i, j, 0.] for i in range(6) for j in range(5)])
    triangles = []
    for i in range(5):
        for j in range(4):
            if (i, j) not in ((4, 3), (1, 1)):
                k = 5*i + j
                triangles.extend([[k, k+5, k+1], [k+1, k+5, k+6]])
    triangles = np.array(triangles)
    s = S.fit_scattered_panel(points[:-1], .01)
    a = S.trim_panel(s, triangles)
    b = S.trim_panel(s, triangles[:, ::-1])
    assert a.Orientation() != b.Orientation()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "panel.step")
        S.write_step(a, path)
        reopened = read_step(path)
        assert BRepCheck_Analyzer(reopened).IsValid()
        assert abs(S._area(reopened) - 18) < 1e-7
        assert len(S.boundary_edges(reopened)) == 22
    mixed = triangles.copy()
    mixed[0] = mixed[0, ::-1]
    with np.testing.assert_raises_regex(ValueError, "inconsistently wound"):
        S.trim_panel(s, mixed)
    with np.testing.assert_raises_regex(ValueError, "single connected"):
        S.trim_panel(s, triangles[[0, -1]])
    with np.testing.assert_raises_regex(ValueError, "nonmanifold"):
        S.trim_panel(s, np.vstack([triangles, triangles[0]]))
    # Both triangles have positive winding but traverse 0 -> 5 in the
    # same direction. No edge appears more than twice.
    with np.testing.assert_raises_regex(ValueError, "nonmanifold"):
        S.trim_panel(s, np.array([[0, 5, 1], [0, 5, 6]], dtype=np.uint16))


def test_panel_grid_preserves_third_derivatives_on_unequal_patches():
    """The split nets reproduce the joint fit through third order, even at the common corner."""
    from loadpath import classa

    x, y = np.meshgrid(np.linspace(-1, 1, 33), np.linspace(-1, 1, 25), indexing="ij")
    X = np.stack((80*x, 50*y, 5*x**3 + 3*y**3 + x*y + x*y**2), axis=-1)
    whole, patches = S.fit_panel_grid(X, 0.03, u_seams=[12], v_seams=[8], poles=(8, 7))
    assert whole.poles.shape == (12, 10, 3)
    # Force the large-network solver on the same unequal knot spans.
    from unittest.mock import patch
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 0):
        sparse, _ = S.fit_panel_grid(X, 0.03, u_seams=[12], v_seams=[8], poles=(8, 7))
    np.testing.assert_allclose(sparse.poles, whole.poles, atol=1e-7)
    assert 0.02999 < whole.fit["rmsDeviation"] <= 0.03
    t = np.linspace(0., 1., 7)
    for i, (u, du) in enumerate(((0., 12/32), (12/32, 20/32))):
        for j, (v, dv) in enumerate(((0., 8/24), (8/24, 16/24))):
            patch = patches[i][j]
            assert patch.poles.shape == (8, 7, 3)
            for a, b in ((0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (3, 0), (0, 3), (1, 2), (2, 1)):
                expected = whole.derivative(u + du*t, v + dv*t, a, b) * du**a * dv**b
                np.testing.assert_allclose(patch.derivative(t, t, a, b), expected, atol=1e-8)

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "joined.step")
        S.write_step(S.sew(sum(patches, [])), path)
        report = classa.check_file(path, target="A+", grid=36, samples=36)
        assert report["counts"]["graded"] == 4 and report["pass"], report


def test_panel_grid_symmetric_knots_keep_asymmetric_data():
    """Compare all parity blocks to a full solve, and all nine nets to OCC."""
    from unittest.mock import patch
    x, y = np.meshgrid(np.linspace(-1, 1, 37), np.linspace(-1, 1, 37), indexing="ij")
    points = np.stack([50*x, 100*y, x*y + np.sin(3*x + y + .2) + 5*x**3], axis=-1)
    cuts = [12, 24]
    args = dict(poles=(7, 8), u_seams=cuts, v_seams=cuts)
    whole, rows = S.fit_panel_grid(points, .05, **args)
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 0):
        reference, _ = S.fit_panel_grid(points, .05, **args)
    np.testing.assert_allclose(whole.poles, reference.poles, atol=1e-7, rtol=0)
    extra = np.repeat(np.asarray(cuts) / 36, 3)
    occ = whole.insert_knots(u=extra, v=extra)
    for i, row in enumerate(rows):
        for j, surface in enumerate(row):
            expected = occ.poles[6*i:6*i+7, 7*j:7*j+8]
            np.testing.assert_allclose(surface.poles, expected, atol=1e-11, rtol=0)


def test_panel_caps_worst_sample_even_when_quadratic_meets_rms():
    from loadpath import freeform
    from loadpath.schema import lint

    x, y = np.mgrid[-1:1:33j, -1:1:25j]
    X = np.stack([100*x, 60*y, 4*x*x + x*y - 2*y*y + 1.6*x**3 + .7*y**3], axis=-1)
    for degree in (3, 5):
        spec = dict(points=X.tolist(), poles=[10, 9], rmsTolerance=1., degree=degree)
        original = freeform._surface(spec)
        assert original.fit["maxDeviation"] > .8
        assert not lint({"surfaces": {"panel": dict(spec, maxDeviation=.15)}}, "freeform")
        capped = freeform._surface(dict(spec, maxDeviation=.15))
        d = np.linalg.norm(capped.grid(33, 25)[2] - X, axis=2)
        assert .14999 < d.max() <= capped.fit["maxDeviationLimit"] == .15
        assert np.sqrt(np.mean(d**2)) <= spec["rmsTolerance"]
        loose = freeform._surface(dict(spec, maxDeviation=1.))
        np.testing.assert_array_equal(loose.poles, original.poles)
        for invalid in (0, np.inf, np.nan):
            with np.testing.assert_raises_regex(ValueError, "max_deviation"):
                S.fit_panel(X, 1., degree=degree, max_deviation=invalid)
        noisy = X.copy()
        noisy[0, 0, 2] += 4
        with np.testing.assert_raises_regex(ValueError, "least-squares peak"):
            S.fit_panel(noisy, .4, (7, 7), degree=degree, max_deviation=.01)
    with np.testing.assert_raises_regex(ValueError, "maxDeviation"):
        freeform._surface(dict(points=X.tolist(), maxDeviation=.15))


def test_peak_limited_network_retains_seams_and_reuses_only_modes():
    from unittest.mock import patch

    x, y = np.mgrid[-1:1:33j, -1:1:25j]
    X = np.stack([100*x, 60*y, 4*x*x + x*y - 2*y*y + 1.6*x**3 + .7*y**3], axis=-1)
    opts = dict(u_seams=[16], v_seams=[8], poles=(8, 7))
    S._quintic_modes.cache_clear()
    original, _ = S.fit_panel_grid(X, .1, **opts)
    assert original.fit["maxDeviation"] > .3
    whole, parts = S.fit_panel_grid(X, .1, max_deviation=.15, **opts)
    assert S._quintic_modes.cache_info().hits == 1
    assert .14999 < whole.fit["maxDeviation"] <= .15
    # Reflect a coordinate without changing the lengths. The same modes
    # must give different poles. Moving the seam changes the modes too.
    mirror = np.array([-1., 1., 1.])
    reflected, _ = S.fit_panel_grid(X*mirror, .1, max_deviation=.15, **opts)
    np.testing.assert_allclose(reflected.poles, whole.poles*mirror, atol=1e-10)
    S.fit_panel_grid(X, .1, **dict(opts, v_seams=[12]))
    assert S._quintic_modes.cache_info().misses == 2
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 0):
        sparse, _ = S.fit_panel_grid(X, .1, max_deviation=.15, **opts)
    np.testing.assert_allclose(sparse.poles, whole.poles, atol=1e-7)
    for i, u in enumerate([slice(0, 17), slice(16, 33)]):
        for j, v in enumerate([slice(0, 9), slice(8, 25)]):
            points = X[u, v]
            patch_grid = parts[i][j].grid(*points.shape[:2])[2]
            assert np.max(np.linalg.norm(patch_grid - points, axis=2)) <= .15 + 1e-10
    t = np.linspace(0, 1, 7)
    for order in range(4):
        np.testing.assert_allclose(parts[0][0].derivative([1.], t, order, 0),
                                   parts[1][0].derivative([0.], t, order, 0), atol=1e-8)


def test_panel_grid_sample_limit_in_three_dimensions():
    """Use all three error components on an asymmetric quartic crown."""
    from unittest.mock import patch
    x, y = np.meshgrid(np.linspace(-1, 1, 33), np.linspace(-1, 1, 25), indexing="ij")
    X = np.stack((80*x + .4*y**4, 50*y + .3*x*y**3, 5*x**4 + 3*y**3 + x*y + x*y**2), axis=-1)
    args = dict(rms_tolerance=.25, u_seams=[12], v_seams=[8], poles=(8, 7))
    base, _ = S.fit_panel_grid(X, **args)
    assert base.fit["maxDeviation"] > .5
    loose, _ = S.fit_panel_grid(X, peak_method="project", max_deviation=1., **args)
    np.testing.assert_allclose(loose.poles, base.poles, atol=1e-11, rtol=0)

    bounded, faces = S.fit_panel_grid(X, peak_method="project", max_deviation=.5, **args)
    errors = np.linalg.norm(bounded.grid(33, 25)[2] - X, axis=2)
    assert .49999 < errors.max() <= .5 and np.sqrt(np.mean(errors**2)) <= .25
    assert bounded.fit["maxDeviationLimit"] == .5 and np.isclose(bounded.fit["maxDeviation"], errors.max())
    np.testing.assert_array_equal(faces[0][0].poles[-1], faces[1][0].poles[0])
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 0):
        sparse, _ = S.fit_panel_grid(X, peak_method="project", max_deviation=.5, **args)
    np.testing.assert_allclose(sparse.poles, bounded.poles, atol=1e-7, rtol=0)

    # Rigid motions preserve the physical ball at every fitting point.
    from scipy.spatial.transform import Rotation
    R = Rotation.from_rotvec([.3, -.2, .1]).as_matrix()
    moved, _ = S.fit_panel_grid(X @ R + 700, peak_method="project", max_deviation=.5, **args)
    np.testing.assert_allclose(moved.poles, bounded.poles @ R + 700, atol=1e-7, rtol=0)


def test_sparse_peak_projection_when_quadratic_already_meets_rms():
    """The unbounded RMS path ends at a quadratic before the sample cap is met."""
    from unittest.mock import patch
    x, y = np.mgrid[-1:1:33j, -1:1:25j]
    X = np.stack([100*x, 60*y, 4*x*x + x*y - 2*y*y + 1.6*x**3 + .7*y**3], axis=-1)
    opts = dict(u_seams=[16], v_seams=[8], poles=(8, 7))
    original, _ = S.fit_panel_grid(X, 1., **opts)
    assert original.fit["rmsDeviation"] < 1. and original.fit["maxDeviation"] > .8
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 0):
        fitted, _ = S.fit_panel_grid(X, 1., max_deviation=.15, peak_method="project", **opts)
    d = np.linalg.norm(fitted.grid(33, 25)[2] - X, axis=2)
    assert d.max() <= .15 and np.sqrt(np.mean(d**2)) < 1.


def test_height_projection_aligns_mixed_rows_after_partition():
    from unittest.mock import patch
    grid = np.array([[.8, .6, 0.], [0., 0., 0.]])
    probes = np.array([.68, .55])
    U = np.array([[1., 0.], [1., 0.]])
    W = np.array([[.6, .4, 0.], [.7, .3, 0.]])
    # A valid top-three partition interleaves grid, probe, grid. Both
    # probes are satisfied by the minimum displacement of the grid alone.
    with patch.object(np, "argpartition", return_value=np.array([3, 1, 2, 0])):
        Z = S._limit_heights(grid, np.eye(2), np.eye(3), probes, U, W,
                             np.zeros_like(grid), np.eye(6), np.ones(6), .5)
    target = .5 * (1 - np.sqrt(np.finfo(float).eps))
    np.testing.assert_allclose(Z, np.maximum(grid - target, 0), rtol=0, atol=1e-14)


def test_height_projection_checks_the_last_probe_of_a_blocked_scan():
    from unittest.mock import patch

    # The last probe alone forces a correction. Its index must still
    # refer to the right basis rows after the two blocks are combined.
    grid = np.zeros((2, 3))
    t = (np.arange(9) + .5)/9
    U = np.column_stack((1-t, t))
    W = np.column_stack(((1-t)**2, 2*t*(1-t), t*t))
    probes = np.zeros(len(t))
    probes[-1] = -.65
    args = (grid, np.eye(2), np.eye(3), probes, U, W, grid.copy(), np.eye(6), np.ones(6), .5)
    expected = S._limit_heights(*args)
    assert expected[-1, -1] < 0.
    # Five rows fit. Absorb the singleton tail into the second block
    # on the free net and again when checking the projected net.
    budget = 5 * (U.shape[1] + 2*W.shape[1] + 2) * U.itemsize
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", budget), patch.object(np, "einsum", wraps=np.einsum) as dot:
        projected = S._limit_heights(*args)
    np.testing.assert_array_equal(projected, expected)
    assert [c.args[1].shape[0] for c in dot.call_args_list if c.args[0] == "ij,ij->i"] == [4, 5, 4, 5]
    assert np.max(abs(np.sum((U @ projected)*W, axis=1) - probes)) <= .5


def test_height_projection_preserves_mixed_rectangles_and_contacts():
    from unittest.mock import patch

    # Three irregular probes, a 3 x 4 grid with two measurements at the
    # same site in each row, and one new contact in the final block.
    P = np.array([[.1, -.2, .3], [.4, .05, -.15]])
    t = np.linspace(0., 1., 3)
    U = S._IndexedProbeBasis(np.column_stack((1-t, t)), np.r_[1, 0, 2, np.repeat(np.arange(3), 4)])
    W = S._IndexedProbeBasis(np.eye(3), np.r_[1, 0, 1, np.tile([2, 0, 1, 2], 3)])
    budget = 5 * (U.shape[1] + 2*W.shape[1] + 2) * P.itemsize
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", budget):
        for step in (1, -1):
            axes = [S._AppendedProbeBasis(S._IndexedProbeBasis(b.basis, b.indices[::step]), b[:1])
                    for b in (U, W)]
            u, v = (b[:] for b in axes)
            first = 3 if step == 1 else 0
            start, stop, height, basis, _ = S._probe_rectangle(*axes, 4)
            assert (start, stop, height, len(basis)) == (first, first + 12, 3, 4)
            for index in (first + 4, -1):
                probes = np.einsum('ij,ij->i', u @ P, v)
                probes[index] += .65
                args = (P, np.eye(2), np.eye(3), probes)
                tail = (P, np.eye(6), np.ones(6), .5)
                expected = S._limit_heights(*args, u, v, *tail)
                actual = S._limit_heights(*args, *axes, *tail)
                np.testing.assert_array_equal(actual, expected)
                assert np.max(abs(np.sum((u @ actual)*v, axis=1) - probes)) <= .5
        # A single changed V column breaks the repeated pattern.
        W.indices[10] = 1
        assert S._probe_rectangle(U, W, 4) is None


def test_height_projection_reuses_only_fixed_rectangle_layout():
    from unittest.mock import patch

    grid = np.zeros((2, 2))
    t = np.linspace(0., 1., 4)
    table = np.column_stack((1-t, t))
    U = S._IndexedProbeBasis(table, np.repeat(np.arange(4), 4))
    W = S._IndexedProbeBasis(table, np.tile(np.arange(4), 4))
    warm = S._HeightActiveSet()
    budget = 5 * (U.shape[1] + 2*W.shape[1] + 2) * grid.itemsize
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", budget), \
            patch.object(S, "_find_probe_rectangle", wraps=S._find_probe_rectangle) as find:
        for n in range(3):
            # A changing target in the rectangle, then a tighter contact
            # beside it. Only the fixed axes can survive these retries.
            axes = [S._AppendedProbeBasis(b, b[:n]) for b in (U, W)]
            targets = np.zeros(len(U) + n)
            targets[0] = .6 + .05*n
            if n:
                targets[-1] = .8
            args = grid, np.eye(2), np.eye(2), targets
            tail = grid, np.eye(4), np.ones(4), .5
            expected = S._limit_heights(*args, axes[0][:], axes[1][:], *tail)
            actual = S._limit_heights(*args, *axes, *tail, warm=warm)
            assert expected is not None
            np.testing.assert_array_equal(actual, expected)
        assert find.call_count == 1
        assert len(S._probe_rectangle(U, W, 8, warm=warm)[3]) == 8
        other = S._IndexedProbeBasis(table, np.arange(16) // 4)
        assert S._probe_rectangle(U, other, 8, warm=warm) is None
        assert S._probe_rectangle(U, other, 8, warm=warm) is None
        assert find.call_count == 3


def test_height_projection_rechecks_appended_witnesses_after_reusing_first_batch():
    from unittest.mock import patch
    from scipy.optimize import nnls

    grid = np.zeros((2, 3))
    probes = np.array([.8, -.42, .65])
    U = np.array([[1., 0.], [1., 0.], [0., 1.]])
    W = np.array([[1., 0., 0.], [.5, .5, 0.], [1., 0., 0.]])
    modes, keep = np.eye(6), np.ones(6)
    first = []

    def project(n):
        args = grid, np.eye(2), np.eye(3), probes[:n], U[:n], W[:n], grid, modes, keep, .5
        with patch("scipy.optimize.nnls", wraps=nnls) as solve:
            expected = S._limit_heights(*args)
            calls = solve.call_count
            solve.reset_mock()
            actual = S._limit_heights(*args, first_batch=first)
        assert expected is not None
        np.testing.assert_array_equal(actual, expected)
        return calls, solve.call_count

    assert project(1) == (1, 1)
    # The second probe is feasible at the free net but the first
    # correction violates it. Only the second solve is still needed.
    assert project(2) == (2, 1)
    # A larger first batch invalidates the old correction.
    assert project(3) == (2, 2)
    assert project(3) == (2, 1)
    # Even a rounding change in the initial errors forces a fresh solve.
    probes[0] = np.nextafter(probes[0], 1.)
    assert project(3) == (2, 2)
    first.clear()
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 1):
        assert project(3) == (2, 2)
        assert not first


def test_height_projection_reuses_rows_with_new_weights_and_witnesses():
    from unittest.mock import patch
    from scipy.optimize import nnls
    grid = np.zeros((2, 3))
    grid[0, 0] = -.49
    probes = np.array([.6, -.65])
    U = np.array([[.5, .5], [1., 0.]])
    W = np.array([[1., 0., 0.], [0., 1., 0.]])
    modes = np.eye(6)
    keep = np.ones(6)
    P = np.zeros_like(grid)
    warm = S._HeightActiveSet()

    def project(n):
        args = grid, np.eye(2), np.eye(3), probes[:n], U[:n], W[:n], P, modes, keep, .5
        with patch("scipy.optimize.nnls", wraps=nnls) as solve:
            Z = S._limit_heights(*args, warm=warm)
        np.testing.assert_allclose(Z, S._limit_heights(*args), rtol=0, atol=1e-13)
        return solve.call_count

    # Enforcing the probe exposes a second, grid constraint.
    assert project(1) == 2
    assert project(1) == 1
    keep[0] = .01  # The first grid point is now free.
    project(1)
    np.testing.assert_array_equal(warm.projected, [[-.5, 0., 0., -.5, 0., 0.]])
    assert project(1) == 1
    project(2)  # The appended witness must be checked too.
    # Both old inequalities are now slack, so the prediction gives a
    # zero step. A fresh solve must enforce the opposite side instead.
    P[:, 0] = 1.3
    P[0, 1] = -.65
    project(2)


def test_height_projection_defers_only_the_free_net_probe_scan():
    from unittest.mock import patch
    grid = np.zeros((2, 3))
    grid[0, 0] = -.49
    probes = np.array([.6, 0., 0., -.65])
    U = np.array([[.5, .5], [1., 0.], [0., 1.], [1., 0.]])
    W = np.array([[1., 0., 0.], [0., 0., 1.], [0., 0., 1.], [0., 1., 0.]])
    P = np.zeros_like(grid)
    modes = np.eye(6)
    warm = S._HeightActiveSet()

    def project(n):
        return S._limit_heights(grid, np.eye(2), np.eye(3), probes[:n], U[:n], W[:n],
                                P, modes, np.ones(6), .5, warm=warm)

    project(3)  # The first probe brings the first grid point into the active set.
    projected = warm.projected
    P[0, 0] = .02  # The grid alone now proves the free net infeasible.
    with patch.object(np, "einsum", wraps=np.einsum) as dot:
        Z = project(3)
    # Evaluate the predicted probe, then check all three on the correction.
    assert warm.projected is projected
    assert [c.args[1].shape[0] for c in dot.call_args_list if c.args[0] == "ij,ij->i"] == [1, 3]
    target = .5 * (1 - np.sqrt(np.finfo(float).eps))
    expected = np.zeros_like(P)
    expected[0, 0] = target - .49
    expected[1, 0] = 2 * (.6 - target) - expected[0, 0]
    np.testing.assert_allclose(Z, expected, rtol=0, atol=1e-13)

    # A new witness outside the prediction needs another batch. Both
    # probe residuals must still be taken relative to the original P.
    expected[0, 1] = target - .65
    np.testing.assert_allclose(project(4), expected, rtol=0, atol=1e-13)
    P[:, 0] = [.01, .19]
    P[0, 1] = -.15
    assert project(4) is P  # Feasible at the limit, no inward correction.

    # A different metric moves the second height more cheaply. Reusing
    # the previous projected rows would give the wrong displacement.
    modes = np.diag([1., 1., 1., 5., 1., 1.])
    P.fill(0.)
    expected[:, 0] = 2 * (.6 - target) * np.array([1., 25.]) / 26
    np.testing.assert_allclose(project(4), expected, rtol=0, atol=1e-13)


def test_panel_grid_constrains_off_grid_heights_without_weighting_rms():
    x, y = np.mgrid[-8:8:17j, 6:-6:13j]
    X = np.stack((x, y, x + 2*y), axis=-1)
    # Even a perfectly quadratic grid fit has to check the extra samples.
    probes = np.array([[.5, -.5, -.2], [-2.25, 1.5, .45], [.5, -.5, -.2]])
    uv = (probes[:, :2] - [-8., 6.]) / [16., -12.]
    opts = dict(u_seams=[8], poles=(7, 6), max_deviation=.2, peak_method="project")
    s, rows = S.fit_panel_grid(X, .1, peak_samples=np.column_stack((uv, probes)), **opts)
    grid = s.grid(17, 13)[2]
    np.testing.assert_allclose(grid[:, :, :2], X[:, :, :2], atol=1e-12)
    d = np.linalg.norm(grid - X, axis=-1)
    assert d.max() <= .2 and np.isclose(np.mean(d**2), s.fit["rmsDeviation"]**2)
    assert s.fit["rmsDeviation"] <= .1
    observed = [s((a+8)/16, (6-b)/12)[0, 0] for a, b, _ in probes]
    peak = np.max(np.linalg.norm(observed - probes, axis=1))
    assert .19999 < peak <= .2 and np.isclose(peak, s.fit["peakSampleMax"])
    np.testing.assert_array_equal(rows[0][0].poles[-1], rows[1][0].poles[0])
    # Reuse exactly the same layout with the opposite measured deviations.
    probes[:, 2] = 2*(probes[:, 0] + 2*probes[:, 1]) - probes[:, 2]
    other, _ = S.fit_panel_grid(X, .1, peak_samples=np.column_stack((uv, probes)), **opts)
    np.testing.assert_allclose(grid + other.grid(17, 13)[2], 2*X, atol=1e-10)


def test_panel_grid_bounds_an_interior_miss_across_a_seam():
    from loadpath import classa, panelerror

    x, y = np.mgrid[-1:1:17j, -1:1:13j]
    X = np.stack((x, y, -.225*x*x - .30*y*y), axis=-1)
    # All three corners lie at z = -.3. The entire rim passes, but
    # the quadratic misses the triangle centroid on the seam by .3.
    xyz = X[[0, 16, 8], [3, 3, 12]]
    uv = (xyz[:, :2] + 1)/2
    samples = np.vstack(([.5, .5, 0, 0, 0], np.column_stack((uv, xyz))))
    samples.flags.writeable = False
    opts = dict(u_seams=[8], poles=(7, 6), peak_method="project", max_deviation=.25, peak_samples=samples)
    free, _ = S.fit_panel_grid(X, .1, **opts)
    assert free.fit["maxDeviation"] < 1e-12
    ev = classa._BSplineFace.from_surface(free)
    assert panelerror._loop_peak(ev, xyz, uv, 1e-6)["upper"] < .25
    assert panelerror.triangle_peak(free.face(), xyz, [[0, 1, 2]], uv, 1e-6)["lower"] > .29

    # The first probe, at the same XY as the centroid, is a separate
    # constraint. Neither its XYZ nor its index belongs to the triangle.
    fit, patches = S.fit_panel_grid(X, .1, **opts, peak_triangles=[[1, 2, 3]], triangle_precision=1e-5)
    assert fit.fit["triangleWitnessUV"] and fit.fit["peakSampleCount"] == len(samples)
    assert fit.fit["maxDeviation"] == fit.fit["trianglePeak"]["upper"] <= .25
    peak = panelerror.triangle_peak(fit.face(), xyz, [[0, 1, 2]], uv, 1e-7)
    assert peak["upper"] <= .25
    actual = np.array([fit(u, v)[0, 0] for u, v in samples[:, :2]])
    np.testing.assert_allclose(fit.fit["peakSampleMax"], np.linalg.norm(actual - samples[:, 2:], axis=1).max())
    d = np.linalg.norm(fit.grid(17, 13)[2] - X, axis=2)
    np.testing.assert_allclose(fit.fit["rmsDeviation"], np.sqrt(np.mean(d**2)))
    assert fit.fit["rmsDeviation"] <= .1
    for face, u in zip(patches, (1., 0.)):
        assert np.linalg.norm(face[0](u, .5)[0, 0] - xyz.mean(axis=0)) <= .25
    assert classa.check(S.sew(sum(patches, [])), target="A+")["pass"]


def test_panel_grid_reuses_fixed_probes_across_triangle_retries():
    from unittest.mock import patch

    x, y = np.mgrid[-1:1:17j, -1:1:13j]
    X = np.stack((x, y, -.225*x*x - .30*y*y), axis=-1)
    xyz = X[[0, 16, 8], [3, 3, 12]]
    # U is scattered and V repeats. A contact crosses the last scan
    # block and the RMS bound requires a second smoothing weight.
    t = np.linspace(-1, 1, 3*4096 + 1 - len(xyz))
    xyz = np.vstack((xyz, np.column_stack((t, 0*t, -.225*t*t))))
    samples = np.column_stack(((xyz[:, :2] + 1)/2, xyz))
    opts = dict(u_seams=[8], poles=(7, 6), peak_method="project")
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 512 * 1024), \
            patch.object(S, "_height_rows", wraps=S._height_rows) as rows:
        fit, _ = S.fit_panel_grid(X, .025, **opts, peak_samples=samples, max_deviation=.25,
                                  peak_triangles=[[0, 1, 2]], triangle_precision=.005)
    batches = [c.args[3] for c in rows.call_args_list]
    assert len(batches) > 2 and batches[0] is samples
    assert all(len(batch) < len(samples) for batch in batches[1:])
    contacts = batches[-1]
    np.testing.assert_array_equal(contacts[:, :2], fit.fit["triangleWitnessUV"])
    fresh, _ = S.fit_panel_grid(X, .025, **opts, peak_samples=np.vstack((samples, contacts)),
                                max_deviation=.25 - .005)
    np.testing.assert_array_equal(fit.poles, fresh.poles)


def _stripe_grid(size, frequency, peak):
    def panel(u, v):
        x, y = 2*u - 1, 1 - 2*v
        z = -.4*x*x - .48*y*y + .05*x*y + .3*np.sin(frequency*x - .6*y)
        return np.stack((size*x, size*y, z), axis=-1)

    # Reverse V and give the four patches unequal lengths. A uniform
    # single-patch derivative basis would miss the double seam knots.
    X = panel(*np.mgrid[0:1:19j, 0:1:16j])
    uv = np.mgrid[0:1:4j, 0:1:4j].reshape(2, -1).T
    xyz = panel(*uv.T)
    i = np.arange(16).reshape(4, 4)[:-1, :-1].ravel()
    triangles = (i[:, None, None] + [[0, 1, 4], [4, 1, 5]]).reshape(-1, 3)
    opts = dict(u_seams=[7], v_seams=[6], poles=(7, 7), max_deviation=peak, peak_method="project",
                peak_samples=np.column_stack((uv, xyz)), peak_triangles=triangles, triangle_precision=1e-5)
    return X, opts, uv, xyz, triangles


def _stripe_rates(X, s):
    from loadpath import classa, fairfit, highlightfit

    # Independent midpoints in both UV and light angle.
    t = (np.arange(51) + .5)/51
    D = classa._BSplineFace.from_surface(s).grid_derivs(t, t, order=3)
    span = X[-1, -1, :2] - X[0, 0, :2]
    jets = highlightfit._height_jets(D, np.array([0., 0., 1.]), span)
    angles = np.deg2rad(np.arange(7.5, 180, 15))
    field = highlightfit.zebra_field(jets, np.linalg.norm(span), angles)
    curvature = fairfit.variation_residual(np.stack([D[k] for k in fairfit._DERIVS], axis=1))
    return np.r_[np.sum(curvature**2), np.sum(field**2, axis=(0, 1, 3))]


def _cubic_stripe_grid(a, b, c):
    u, v = np.mgrid[0:1:13j, 0:1:9j]
    x, y = 2*u-1, 2*v-1
    X = np.stack((3*x, 3*y, -a*x*x - b*y*y + c*x**3), axis=-1)
    samples = np.dstack((u, v, X))[::6, ::4].reshape(-1, 5)
    triangles = (np.array([0, 1, 3, 4])[:, None, None] + [[0, 1, 3], [3, 1, 4]]).reshape(-1, 3)
    opts = dict(max_deviation=.21, peak_method="project", peak_samples=samples, peak_triangles=triangles,
                triangle_precision=1e-5, u_seams=[6], poles=(6, 6))
    return X, opts


def test_panel_grid_stripe_step_balances_conflicting_rates():
    from loadpath import classa, panelerror

    # The total loss descends on this cubic but stripe direction gets
    # worse even on short steps. A new direction also moves the peak.
    X, opts = _cubic_stripe_grid(.4, .4, .1)
    first, _ = S.fit_panel_grid(X, .02, **opts)
    refined, pieces = S.fit_panel_grid(X, .02, **opts, refine_stripes=True)
    assert refined.fit["stripeRefinement"] == "accepted"
    assert np.all(_stripe_rates(X, refined) < _stripe_rates(X, first))
    assert refined.fit["rmsDeviation"] <= first.fit["rmsDeviation"]
    assert len(refined.fit["triangleWitnessUV"]) > len(first.fit["triangleWitnessUV"])
    samples = opts["peak_samples"]
    bound = panelerror.triangle_peak(refined.face(), samples[:, 2:], opts["peak_triangles"], samples[:, :2], 1e-6)
    assert bound["upper"] <= .21
    assert classa.check(S.sew(sum(pieces, [])), target="A+")["pass"]


def test_panel_grid_stripe_step_shortens_balanced_direction():
    from unittest.mock import patch
    from loadpath import highlight

    # Here spacing opposes the original step. With no active contacts
    # the anchor stays at the incumbent when the new step is shortened.
    X, opts = _cubic_stripe_grid(.6, .08, .08)
    first, _ = S.fit_panel_grid(X, .015, **opts)
    full, _ = S.fit_panel_grid(X, .015, **opts, refine_stripes=True)
    assert full.fit["stripeRefinement"] == "accepted"
    with patch.object(highlight, "_regular_span_combs", side_effect=[False, True]):
        half, _ = S.fit_panel_grid(X, .015, **opts, refine_stripes=True)
    assert half.fit["stripeRefinement"] == "accepted"
    np.testing.assert_array_equal(half.poles, (first.poles + full.poles)/2)
    assert half.fit["rmsDeviation"] <= first.fit["rmsDeviation"]
    assert np.all(_stripe_rates(X, half) < _stripe_rates(X, first))


def test_panel_grid_stripe_step_keeps_rms_and_rechecks_moving_contacts():
    from unittest.mock import patch
    from loadpath import classa, panelerror

    X, opts, uv, xyz, triangles = _stripe_grid(3, 2.1, .11)
    first, _ = S.fit_panel_grid(X, .08, **opts)
    refined, pieces = S.fit_panel_grid(X, .08, **opts, refine_stripes=True)
    assert refined.fit["stripeRefinement"] == "accepted"
    assert len(refined.fit["triangleWitnessUV"]) > len(first.fit["triangleWitnessUV"])
    assert refined.fit["peakSampleCount"] == len(uv)
    assert refined.fit["rmsDeviation"] <= first.fit["rmsDeviation"]
    assert panelerror.triangle_peak(refined.face(), xyz, triangles, uv, 1e-6)["upper"] <= .11
    assert classa.check(S.sew(sum(pieces, [])), target="A+")["pass"]
    assert np.all(_stripe_rates(X, refined) < _stripe_rates(X, first))

    # A persistent reversal on a source station must preserve the
    # original triangle bound and poles.
    measure = classa._comb_metrics

    def reversal(shape, grid, faces, **kwargs):
        metrics = measure(shape, grid, faces, **kwargs)
        if grid == len(X):
            metrics[0]["wiggle"] = True
        return metrics

    with patch.object(classa, "_comb_metrics", reversal):
        kept, _ = S.fit_panel_grid(X, .08, **opts, refine_stripes=True)
    np.testing.assert_array_equal(kept.poles, first.poles)
    assert kept.fit == dict(first.fit, stripeRefinement="fallback")


def test_panel_grid_stripe_peaks_fall_on_each_unequal_patch():
    from loadpath import classa, highlightfit, panelerror

    X, opts, uv, xyz, triangles = _stripe_grid(3, 2.1, .11)
    opts["refine_stripes"] = True
    first, old = S.fit_panel_grid(X, .08, **opts)
    refined, pieces = S.fit_panel_grid(X, .08, **opts, refine_stripe_peaks=True)
    assert refined.fit["stripePeakRefinement"] == "accepted"
    assert refined.fit["rmsDeviation"] <= first.fit["rmsDeviation"]
    assert np.all(_stripe_rates(X, refined) < _stripe_rates(X, first))
    assert panelerror.triangle_peak(refined.face(), xyz, triangles, uv, 1e-6)["upper"] <= .11
    assert classa.check(S.sew(sum(pieces, [])), target="A+")["pass"]

    # Rescan the split faces under different lights. Derivatives scale
    # with each patch, while the stripe pitch uses the full diagonal.
    def peaks(patch):
        t = np.linspace(0, 1, 41)
        D = classa._BSplineFace.from_surface(patch).grid_derivs(t, t, order=3)
        span = patch.poles[-1, -1, :2] - patch.poles[0, 0, :2]
        jets = highlightfit._height_jets(D, np.array([0., 0., 1.]), span)
        angles = (np.arange(64) + .5)*np.pi/64
        field = highlightfit.zebra_field(jets, np.linalg.norm(X[-1, -1, :2] - X[0, 0, :2]), angles)
        return np.max(np.linalg.norm(field, axis=-1), axis=(0, 1))

    for before, after in zip(sum(old, []), sum(pieces, [])):
        assert np.all(peaks(after) < peaks(before))


def test_panel_grid_stripe_peaks_preserve_certified_first_step():
    from unittest.mock import patch
    from loadpath import highlightfit

    X, opts, *_ = _stripe_grid(3, 2.1, .11)
    with np.testing.assert_raises_regex(ValueError, "refine_stripe_peaks"):
        S.fit_panel_grid(X, .08, **opts, refine_stripe_peaks=True)
    opts["refine_stripes"] = True
    with np.testing.assert_raises_regex(ValueError, "refine_stripe_peaks"):
        S.fit_panel_grid(X, .08, **opts, refine_stripe_peaks=1)
    first, _ = S.fit_panel_grid(X, .08, **opts)
    with patch.object(highlightfit, "_improves_peaks", return_value=False) as guard:
        kept, _ = S.fit_panel_grid(X, .08, **opts, refine_stripe_peaks=True)
    assert guard.called
    np.testing.assert_array_equal(kept.poles, first.poles)
    assert kept.fit == dict(first.fit, stripePeakRefinement="fallback")

    # The steeper graph crosses unit slope between scan stations.
    X, opts, *_ = _stripe_grid(1.5, 4.4, .25)
    first, _ = S.fit_panel_grid(X, .08, **opts, refine_stripes=True)
    kept, _ = S.fit_panel_grid(X, .08, **opts, refine_stripes=True, refine_stripe_peaks=True)
    assert first.fit["stripeRefinement"] == "accepted"
    np.testing.assert_array_equal(kept.poles, first.poles)
    assert kept.fit == dict(first.fit, stripePeakRefinement="skipped")


def test_panel_grid_local_peak_correction_preserves_last_certificate_on_failure():
    from unittest.mock import Mock, patch
    from loadpath import highlight, panelerror

    X, opts, uv, xyz, triangles = _stripe_grid(4., 2.1, .1)
    opts.update(refine_stripes=True, refine_stripe_peaks=True)
    step = highlight._peak_step
    local = Mock(side_effect=[None, np.linalg.LinAlgError])

    def stop_at_correction(*args, exchange=False):
        return local() if exchange else step(*args)

    # A singular correction must return the very same net and triangle
    # certificate as stopping at the accepted patch peak step.
    with patch.object(highlight, "_peak_step", stop_at_correction):
        first, _ = S.fit_panel_grid(X, .08, **opts)
        kept, _ = S.fit_panel_grid(X, .08, **opts)
    assert local.call_count == 2 and first.fit["stripePeakRefinement"] == "accepted"
    assert kept.fit == first.fit
    np.testing.assert_array_equal(kept.poles, first.poles)

    refined, _ = S.fit_panel_grid(X, .08, **opts)
    assert refined.fit["stripePeakCorrection"] == "accepted"
    assert refined.fit["rmsDeviation"] <= first.fit["rmsDeviation"]
    assert np.all(_stripe_rates(X, refined) < _stripe_rates(X, first))
    assert panelerror.triangle_peak(refined.face(), xyz, triangles, uv, 1e-6)["upper"] <= .1


def test_panel_grid_local_correction_reduces_peaks_on_the_outer_rim():
    from unittest.mock import patch
    from loadpath import classa, highlight, highlightfit

    # Interior peaks on these unequal patches hide a rise in spacing
    # variation on the perimeter if only the patch maxima are checked.
    X, opts, *_ = _stripe_grid(3., 4.5, .21)
    opts.update(refine_stripes=True, refine_stripe_peaks=True)
    with patch.object(highlight, "_local_peaks", side_effect=ValueError):
        first, _ = S.fit_panel_grid(X, .08, **opts)
    refined, _ = S.fit_panel_grid(X, .08, **opts)
    assert first.fit["stripePeakRefinement"] == refined.fit["stripePeakCorrection"] == "accepted"
    assert "stripePeakCorrection" not in first.fit

    def peaks(surface):
        panel = classa._BSplineFace.from_surface(surface)
        span = X[-1, -1, :2] - X[0, 0, :2]
        t, ends = (np.arange(128) + .5)/128, np.array([0., 1.])
        jets = np.vstack([highlightfit._height_jets(panel.grid_derivs(u, v, order=3),
                                                    np.array([0., 0., 1.]), span)
                          for u, v in ((t, ends), (ends, t))])
        field = highlightfit.zebra_field(jets, np.linalg.norm(span), np.deg2rad(np.arange(180) + .5))
        return np.max(np.linalg.norm(field, axis=-1), axis=(0, 1))

    assert np.all(peaks(refined) < peaks(first))


def test_panel_grid_rim_correction_lowers_both_rates_on_each_side():
    from unittest.mock import patch
    from loadpath import classa, highlight, highlightfit, panelerror

    X, opts, uv, xyz, triangles = _stripe_grid(4., 2.1, .1)
    opts.update(refine_stripes=True, refine_stripe_peaks=True)
    with patch.object(highlight, "_edge_losses", side_effect=np.linalg.LinAlgError):
        first, _ = S.fit_panel_grid(X, .08, **opts)
    assert first.fit["stripePeakCorrection"] == "accepted"
    assert "stripeRimCorrection" not in first.fit

    # Even one side with no room to improve vetoes the entire step.
    # Keep the preceding net and its certificate on either failure.
    build = highlight._edge_losses

    def blocked(*args):
        edges = build(*args)
        edges[-1][1].reference[-1] = 0.
        return edges

    with patch.object(highlight, "_edge_losses", blocked):
        kept, _ = S.fit_panel_grid(X, .08, **opts)
    assert kept.fit == first.fit
    np.testing.assert_array_equal(kept.poles, first.poles)

    def side_energies(surface):
        # Different spatial midpoints and lights from the fit quadrature.
        t = (np.arange(128) + .5)/128
        rim = np.concatenate([np.column_stack((t, np.full_like(t, end)))[:, ::stride]
                              for stride in (1, -1) for end in (0., 1.)])
        D = classa._BSplineFace.from_surface(surface).derivs(rim, order=3)
        span = X[-1, -1, :2] - X[0, 0, :2]
        jets = highlightfit._height_jets(D, np.array([0., 0., 1.]), span)
        angles = (np.arange(64) + .5)*np.pi/64
        field = highlightfit.zebra_field(jets, np.linalg.norm(span), angles)
        return np.sum(field.reshape(4, -1, 2, 2)**2, axis=(1, 3))

    refined, _ = S.fit_panel_grid(X, .08, **opts)
    assert refined.fit["stripeRimCorrection"] == "accepted"
    assert np.all(side_energies(refined) < side_energies(first))
    assert refined.fit["rmsDeviation"] <= first.fit["rmsDeviation"]
    assert panelerror.triangle_peak(refined.face(), xyz, triangles, uv, 1e-6)["upper"] <= .1


def test_panel_grid_checks_perimeter_peaks_at_individual_lights():
    from unittest.mock import patch
    from loadpath import classa, highlight, highlightfit, panelerror

    X, opts, uv, xyz, triangles = _stripe_grid(4., 2.1, .1)
    opts.update(refine_stripes=True, refine_stripe_peaks=True)
    with patch.object(highlight, "_rim_lights", side_effect=ValueError):
        first, _ = S.fit_panel_grid(X, .08, **opts)
    assert first.fit["stripeRimCorrection"] == "accepted"
    assert "stripeLightCorrection" not in first.fit

    # A tie in spacing at one light between the fitting angles must
    # veto even an otherwise successful step. Keep the prior certificate.
    measure = highlightfit._light_maxima
    reference = []

    def tie(*args):
        np.testing.assert_array_equal(args[2], highlightfit._SWEEP)
        rates, sites = measure(*args)
        reference.append(rates[1, 1])
        rates[1, 1] = reference[0]
        return rates, sites

    with patch.object(highlightfit, "_light_maxima", tie):
        kept, _ = S.fit_panel_grid(X, .08, **opts)
    assert len(reference) > 1
    assert kept.fit == first.fit
    np.testing.assert_array_equal(kept.poles, first.poles)

    # Use separate stations and half-degree lights for the comparison.
    t = (np.arange(128) + .5)/128
    rim = np.concatenate([np.column_stack((t, np.full_like(t, end)))[:, ::stride]
                          for stride in (1, -1) for end in (0., 1.)])
    span = X[-1, -1, :2] - X[0, 0, :2]

    def peaks(surface):
        D = classa._BSplineFace.from_surface(surface).derivs(rim, order=3)
        jets = highlightfit._height_jets(D, np.array([0., 0., 1.]), span)
        field = highlightfit.zebra_field(jets, np.linalg.norm(span), np.deg2rad(np.arange(180) + .5))
        return np.max(np.sum(field**2, axis=-1), axis=0)

    # A coarser return walk can see a bracketed turn the denser
    # screens miss. Include every density between the two grades.
    from loadpath.panel import _GRADE_GRIDS

    with patch.object(highlight, "_regular_span_combs", wraps=highlight._regular_span_combs) as screen:
        refined, _ = S.fit_panel_grid(X, .08, **opts)
    sizes = {tuple(map(len, call.args[1])) for call in screen.call_args_list if call.kwargs.get("reverse")}
    low, high = _GRADE_GRIDS
    assert all((n, n) in sizes for n in range(low, high+1))
    # Include the original scan densities too. A square grid of the
    # same size does not necessarily pass through the off-centre seam.
    walks = [call.args[1] for call in screen.call_args_list if call.kwargs.get("reverse")]
    for axis, knots in enumerate((refined.uknots, refined.vknots)):
        breaks = np.unique(knots)
        crossed = {len(grid[1-axis]) for grid in walks if np.isin(breaks, grid[axis]).all()}
        assert set(range(low, high+1)) <= crossed
    assert refined.fit["stripeLightCorrection"] == "accepted"
    assert np.all(peaks(refined) < peaks(first))
    assert refined.fit["rmsDeviation"] <= first.fit["rmsDeviation"]
    assert panelerror.triangle_peak(refined.face(), xyz, triangles, uv, 1e-6)["upper"] <= .1


def test_panel_grid_retries_the_failed_return_walk_on_the_new_heights():
    from unittest.mock import patch
    from loadpath import classa, highlight
    from loadpath.panel import _GRADE_GRIDS

    X, opts, *_ = _stripe_grid(4., 2.1, .1)
    screen = highlight._regular_span_combs
    walks, retries = [], []

    def reject_twice(ev, grid, *, reverse=False):
        size = tuple(map(len, grid))
        walks.append((size, reverse))
        if size == (22, 22):
            retries.append((ev, ev.origin.copy(), ev.A.copy()))
            if len(retries) <= 2:
                return False
        return screen(ev, grid, reverse=reverse)

    with patch.object(highlight, "_regular_span_combs", reject_twice):
        result, _ = S.fit_panel_grid(X, .08, **opts, refine_stripes=True, refine_stripe_peaks=True)
    assert result.fit["stripeLightCorrection"] == "accepted"
    first = walks.index(((22, 22), True))
    assert walks[first:first+3] == [((22, 22), True)]*3
    # Success still requires every intermediate density on the last net.
    low, high = _GRADE_GRIDS
    for n in range(low, high+1):
        assert walks[first+2:].count(((n, n), True)) == 1
    assert len(retries) == 3
    assert len({id(ev) for ev, _, _ in retries}) == 1
    assert 0 < retries[-1][0]._grid_bytes <= S._BASIS_CACHE_MAX_ENTRY
    for (_, old, a), (_, new, b) in zip(retries, retries[1:]):
        assert old[2] != new[2] and not np.array_equal(a, b)
    fresh = classa._BSplineFace.from_surface(result)
    np.testing.assert_array_equal(retries[-1][1], fresh.origin)
    np.testing.assert_array_equal(retries[-1][2], fresh.A)


def test_stripe_peak_step_checks_interior_rows_and_appended_contacts():
    from unittest.mock import patch
    from loadpath import highlight

    # The active site steers the step. A different site limits its length,
    # then a new measurement at the same UV tightens it further.
    net = np.arange(16.).reshape(4, 4)
    u, v = np.indices(net.shape).reshape(2, -1)
    axes = [S._IndexedProbeBasis(np.eye(4), indices) for indices in (u, v)]
    rows = tuple(S._AppendedProbeBasis(b, b[9:10]) for b in axes)
    targets = np.r_[net.ravel(), net[2, 1]]
    targets[4] += .5
    targets[9] -= .375
    shift = net + 1

    def direction(active):
        np.testing.assert_array_equal(active, -np.eye(16)[4:5])
        return shift.ravel()

    budget = 5 * (4 + 2*4 + 2) * net.itemsize  # four probes per block
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", budget):
        for margin in (.5, .0625):
            targets[-1] = net[2, 1] - (.5 - margin)
            change = highlight._peak_step(net, net, np.eye(4), np.eye(4), rows, targets,
                                          .5, .001, np.eye(16), direction)
            np.testing.assert_array_equal(change, shift * (min(.125, margin) / shift[2, 1]))


def test_stripe_peak_step_adds_grid_and_probe_contacts_with_outward_signs():
    from loadpath import highlight

    # The first probe is binding. The step crosses the lower grid limit
    # and the upper limit of a second probe whose initial error is negative.
    net = np.zeros((2, 2))
    grid = np.array([[.4375, 0.]])
    rows = np.eye(2), np.array([[0., 1.], [0., 1.]])
    targets = np.array([-.5, .125])
    e = np.eye(4)

    def direction(active):
        if len(active) == 1:
            np.testing.assert_array_equal(active, e[1:2])
            return np.array([-.25, -.25, 0., .75])
        if len(active) == 2:  # The grid limit is reached first.
            np.testing.assert_array_equal(active, [-e[0], e[1]])
            return np.array([0., -.25, 0., .75])
        np.testing.assert_array_equal(active, [-e[0], e[1], e[3]])
        return -.25 * e[1]

    change = highlight._peak_step(net, grid, np.eye(2)[:1], np.eye(2), rows, targets,
                                  .5, .001, e, direction, exchange=True)
    np.testing.assert_array_equal(change, [[0., -.25], [0., 0.]])


def test_stripe_peak_step_exchanges_first_tied_contact_and_skips_zero_motion():
    from loadpath import highlight

    net = np.zeros((2, 2))
    grid = np.array([[0., .25]])
    axis = np.eye(2)
    rows = axis[1:], axis[1:]
    e = np.eye(4)
    args = net, grid, axis[:1], axis, rows, np.zeros(1), .5, .001, e

    def direction(active):
        if not len(active):
            # The grid and probe hit opposite limits halfway through the step.
            return -.5 * e[1] + e[3]
        np.testing.assert_array_equal(active, -e[1:2])
        return .5 * e[3]  # The probe now reaches its limit at the full step.

    change = highlight._peak_step(*args, direction, exchange=True)
    np.testing.assert_array_equal(change, [[0., 0.], [0., .5]])
    assert highlight._peak_step(*args, lambda active: np.zeros(4), exchange=True) is None

    # The final error rounds to exactly -.5, but the requested motion
    # exceeds the remaining travel by one representable step.
    motion = np.nextafter(-.25, -1.)
    assert motion - .25 == -.5
    change = highlight._peak_step(*args, lambda active: motion * e[1])
    assert change[0, 1] == -.25


def test_span_walks_keep_flat_rests_and_reverse_interval_lengths():
    from unittest.mock import patch
    from loadpath import classa, highlight

    # The middle turn sits at the flat-rest threshold. Rounding the
    # actual intervals to 1/12 would also split the return walk.
    t = np.linspace(0, 1, 13)
    eps = np.radians(classa.KINK_DEG)
    k = np.zeros((len(t), 3))
    k[4:7, 1] = np.array([3., 1., 3.]) * (eps / (1/12))
    flat = np.ones(k.size), np.zeros(k.size)
    across = np.linspace(0, 1, 3)
    for axes, combs in [((t, across), ((np.ones(k.size), k.ravel()), flat)),
                        ((across, t), (flat, (np.ones(k.size), k.T.ravel())))]:
        # Even forward, the three raw turns require the full rest test.
        assert not classa._clear_span_walks(combs, *axes, eps, classa.EXTREMA_OPEN, False)
        with patch.object(classa, "_screen_grid", return_value=(None, None, combs)):
            assert highlight._regular_span_combs(None, axes)
            assert not highlight._regular_span_combs(None, axes, reverse=True)


def test_panel_grid_light_sweep_catches_a_turn_between_square_grid_sections():
    from loadpath import classa, highlight
    from loadpath.panel import _GRADE_GRIDS

    # Two quintic spans across a ripple, with amplitude 4v(1-v).
    # The 22-station walk detects a third turn only near the centre,
    # which falls between the 22 transverse stations.
    x, y = np.meshgrid([0., 10., 30., 50., 70., 90., 100.], np.arange(6)*20., indexing="ij")
    z = np.outer([1, -1, 1, -3, 0, -3, 2], [0., .8, 1.2, 1.2, .8, 0.])
    low, high = _GRADE_GRIDS
    for xyz in ((x, y, z), (y.T, x.T, z.T)):
        surface = S.Surface(np.stack(xyz, axis=-1), 5, 5)
        ev = classa._BSplineFace.from_surface(surface)
        axes = tuple(np.linspace(0, 1, 12*(n-5)+1) for n in surface.poles.shape[:2])
        for n in range(low, high+1):
            assert highlight._regular_span_combs(ev, (np.linspace(0, 1, n),)*2, reverse=True)
        assert highlight._regular_span_combs(ev, axes, reverse=True)
        grid = next(grid for grid in highlight._crossed_grids(axes)
                    if not highlight._regular_span_combs(ev, grid, reverse=True))
        assert sorted(map(len, grid)) == [13, 22]
        assert highlight._regular_span_combs(ev, grid)
        assert not highlight._regular_span_combs(ev, grid, reverse=True)


def test_bracket_penalty_cannot_confirm_two_turns_at_one_station():
    from loadpath import classa, highlight

    # Unequal arc lengths on a steep quintic section. Station 3
    # confirms turn 1. Although 2 to 3 also clears one degree, the
    # walk has already consumed 3 when it starts a new leg at 2.
    h = [0, 0, 0, .8416, -.0854, 1.2584, 3.2843, 4.0736, 5.8756, 6.3999, 7.7054, 8.1967, 8.4467]
    x, y = np.meshgrid(5*S._greville(len(h), 5), 4*np.arange(6), indexing="ij")
    z = np.outer(h, [1, 1, .75, .5, 0, 0])
    surface = S.Surface(np.stack([x, y, z], axis=-1), 5, 5)
    axes = np.linspace(0., 1., 6), np.array([0., 1.])
    span = (5., 20.)
    u, v = highlight._axes(z.shape, span, axes, None)
    angle, row = highlight._turn_leg(z, u[:3], [a[0] for a in v[:2]], span[0], 2, 4)
    unit = np.radians(classa.KINK_DEG)*np.sqrt(2)
    rows, angles = highlight._bracket_penalty(surface, span, axes, np.eye(z.size), last_leg=True)
    np.testing.assert_allclose(rows, [row.ravel()/unit])
    np.testing.assert_allclose(angles, [angle/unit])


def test_bracket_penalty_keeps_the_walks_confirmations_and_actual_intervals():
    from unittest.mock import patch
    from loadpath import classa, highlight

    t = np.linspace(0., 1., 6)
    x, y = np.meshgrid(t, t, indexing="ij")
    surface = S.Surface(np.stack([x, y, x*y], axis=-1), 5, 5)
    eps = np.radians(classa.KINK_DEG)

    def legs(k, speed, *, last=False):
        axes = np.linspace(0., 1., len(k)), np.array([0., .4, 1.])
        K = np.zeros((len(k), 3))
        K[:, 1] = k
        speeds = np.broadcast_to(speed[:, None], K.shape)
        combs = ((speeds.ravel(), K.ravel()), (np.ones(K.size), np.zeros(K.size)))
        with patch.object(classa, "_screen_grid", return_value=(None, None, combs)), \
                patch.object(highlight, "_turn_leg", wraps=highlight._turn_leg) as leg:
            penalty = highlight._bracket_penalty(surface, (1., 1.), axes, np.eye(x.size), last_leg=last)
            assert (penalty is None) == highlight._regular_span_combs(None, axes, reverse=True)
            return [call.args[-2:] for call in leg.call_args_list]

    # A flat rest at 2 leaves turns 3, 4 and 6. Sample 5 confirms turn
    # 3, seeding the next leg at 4. It cannot also confirm that leg.
    k = eps*np.array([0., 3., 0., 3., 2.1, 2.6, 2.61, 1., 1.])
    speed = 8*np.array([1., 1., 1., 1., 3., 1., 1., 1., 1.])
    assert legs(k, speed) == [(3, 5), (4, 6)]
    assert legs(k[::-1], speed[::-1], last=True) == [(4, 6)]

    # At station 3 the accumulated difference reaches the threshold.
    # Restarting the arc sum at 1 rounds just below it and picks 5.
    h = 1.01
    m = np.nextafter(eps/(2*h), 0.)
    k = eps*np.array([-2., 0., -1.4, 0., -.8, -2., -2., -2., -2.])
    k[1], k[3] = -m, -2*m
    assert legs(k, np.full(9, 8*h)) == [(1, 3), (2, 4)]

    # Shifting the same ripple by two intervals puts it on opposite
    # sides of the threshold. Dividing speed by 12 reverses both calls.
    for i, expected in [(4, [(4, 6), (5, 7)]), (6, [])]:
        k = np.full(13, -2*(eps*12))
        k[i:i+4] = (eps*12)*np.array([-.5, -1.4, -1., -.8])
        assert legs(k, np.ones(13)) == expected


def test_ordinary_repair_penalizes_only_turns_beyond_the_allowance():
    from unittest.mock import patch
    from loadpath import classa, highlight

    t = np.linspace(0., 1., 6)
    x, y = np.meshgrid(t, t, indexing="ij")
    surface = S.Surface(np.stack([x, y, x*y], axis=-1), 5, 5)
    # One section has two legal turns, another has four. Each reversal
    # is confirmed one station later, including at the far boundary.
    k = np.zeros_like(x)
    k[:, 1] = [2., 5., 2., 5., 5., 5.]
    k[:, 2] = [2., 5., 2., 5., 2., 5.]
    k *= np.radians(classa.KINK_DEG)
    speed = np.full(x.size, 5.)
    combs = ((speed, k.ravel()), (speed, np.zeros_like(speed)))
    with patch.object(classa, "_screen_grid", return_value=(None, None, combs)), \
            patch.object(highlight, "_turn_leg", wraps=highlight._turn_leg) as leg:
        args = surface, (1., 1.), (t, t), np.eye(x.size)
        assert highlight._bracket_penalty(*args) is None
        coverage = np.zeros(2)
        rows, angles = highlight._bracket_penalty(*args, excess=True, coverage=coverage)
    # Two excess turns on one of six sections, counted once in each walk.
    np.testing.assert_array_equal(coverage, [2 / 6, 0.])
    assert rows.shape == (len(angles), x.size)
    assert [call.args[-2:] for call in leg.call_args_list] == [(3, 4), (4, 5)] * 2


def test_comb_repair_weights_each_extremum_by_its_surface_strip():
    from unittest.mock import patch
    from loadpath import classa, highlight

    # Unequal spans and transverse widths. Measure the area of a tilted
    # graph from its tangents independently of the two comb speeds.
    t = np.linspace(0., 1., 6)
    u, v = np.meshgrid(t, [0., .25, 1.], indexing="ij")
    x, y = np.meshgrid(5*t, 8*t, indexing="ij")
    face = S.Surface(np.stack((x, y, x*y), axis=-1), 5, 5)
    ones, zeros = np.ones_like(u), np.zeros_like(u)
    a = np.stack((5*ones, zeros, 40*v), axis=-1)
    b = np.stack((zeros, 8*ones, 40*u), axis=-1)
    area = np.linalg.norm(np.cross(a, b), axis=-1)
    widths = np.array([1/8, 1/2, 3/8])
    total = np.array([.1, .2, .2, .2, .2, .1]) @ area @ widths
    # Divide each area element by the walk speed to recover width
    # perpendicular to the tangent, then scale by the projected span.
    width = area * 5/np.linalg.norm(a, axis=-1)
    # The excess extrema at 3 and 4 are confirmed at 4 and 5. The
    # return walk must weight the original stations 2 and 1.
    expected = np.concatenate([(width[idx]*widths).T.ravel() for idx in ([3, 4], [2, 1])]) / total
    eps = np.radians(classa.KINK_DEG)
    k = eps*np.repeat([2., 5., 2., 5., 2., 5.], 3)
    combs = ((np.linalg.norm(a, axis=-1).ravel(), k),
             (np.linalg.norm(b, axis=-1).ravel(), np.zeros_like(k)))
    with patch.object(classa, "_screen_grid", return_value=(None, None, combs)), \
            patch.object(highlight, "_turn_leg", return_value=(eps, np.ones_like(x))):
        rows, angles = highlight._bracket_penalty(face, (5., 8.), (t, v[0]), np.eye(x.size), excess=True)
    np.testing.assert_allclose(angles**2, expected, rtol=1e-13)
    np.testing.assert_allclose(rows[:, 0]*eps, angles, rtol=1e-13)


def test_repair_brackets_hidden_reversals_without_inflating_span_coverage():
    from unittest.mock import patch
    from loadpath import classa, highlight

    t = np.linspace(0., 1., 6)
    x, y = np.meshgrid(t, t, indexing="ij")
    surface = S.Surface(np.stack([x, y, x**4 + x*y], axis=-1), 5, 5)
    # After the flat rest only the bracketed walk sees turns 3, 4, 6.
    # The ordinary reverse walk sees 2, 4, 5. Each has one excess leg.
    k = np.radians(classa.KINK_DEG)*np.array([0., 3., 0., 3., 2.1, 2.6, 2.61, 1., 1.])
    speed = 8*np.array([1., 1., 1., 1., 3., 1., 1., 1., 1.])
    for n in (2, 19):
        axes = np.linspace(0., 1., 9), np.linspace(0., 1., n)
        combs = ((speed.repeat(n), k.repeat(n)), (np.ones(9*n), np.zeros(9*n)))
        args = surface, (1., 1.), axes, np.eye(x.size)
        coverage = np.zeros(2)
        saved = {}
        reused_coverage = np.zeros(2)
        with patch.object(classa, "_screen_grid", return_value=(None, None, combs)):
            ordinary, angles = highlight._bracket_penalty(*args, excess=True, ordinary=saved)
            with patch.object(highlight, "_turn_leg", wraps=highlight._turn_leg) as leg:
                augmented = highlight._bracket_penalty(*args, excess=True, coverage=coverage, augment=True)
            with patch.object(highlight, "_turn_leg", wraps=highlight._turn_leg) as new_leg:
                reused = highlight._bracket_penalty(*args, excess=True, coverage=reused_coverage,
                                                    augment=True, ordinary=saved)
        assert len(ordinary) == len(angles) == n
        if n == 19:
            # 38 rows exceed the 36-pole budget. The ordinary proposal
            # is still available, without a traversal-dependent subset.
            assert augmented is None
            assert reused is None
            continue
        rows, values = augmented
        # The same section needs a new leg going forward even though
        # its reverse walk has already supplied a gradient.
        assert [call.args[-2:] for call in new_leg.call_args_list] == [(6, 7)]*n
        np.testing.assert_array_equal(reused[0], rows)
        np.testing.assert_array_equal(reused[1], values)
        np.testing.assert_array_equal(reused_coverage, coverage)
        np.testing.assert_array_equal(coverage, [1., 0.])
        np.testing.assert_allclose(rows[:n], ordinary)
        np.testing.assert_array_equal(values[:n], angles)
        assert len(rows) == len(values) == 2*n
        assert [call.args[-2:] for call in leg.call_args_list] == [(6, 7)]*n + [(5, 6)]*n


def test_repair_brackets_count_only_paired_hidden_walks_toward_smoothing():
    from unittest.mock import patch
    from loadpath import classa, highlight

    t = np.linspace(0., 1., 6)
    x, y = np.meshgrid(t, t, indexing="ij")
    surface = S.Surface(np.stack([x, y, x**4 + x*y], axis=-1), 5, 5)
    axes = np.linspace(0., 1., 9), np.linspace(0., 1., 4)
    # A symmetric dip gives one ordinary turn and three bracketed
    # turns from either end. The last two sections need a bracket
    # from opposite ends, so they must not pair with each other.
    dip = [1., 4., 3.1, 3.3, 4., 3.3, 3.1, 4., 1.]
    rest = [0., 3., 0., 3., 2.1, 2.6, 2.61, 1., 1.]
    k = np.radians(classa.KINK_DEG)*np.column_stack((dip, np.zeros(9), rest, rest[::-1]))
    speed = np.full_like(k, 8.)
    speed[4, 2:] *= 3
    combs = ((speed.ravel(), k.ravel()), (np.ones(k.size), np.zeros(k.size)))
    args = surface, (1., 1.), axes, np.eye(x.size)
    saved = {}
    with patch.object(classa, "_screen_grid", return_value=(None, None, combs)):
        for augment, count, share in [(False, 2, 2/4), (True, 6, 4/4)]:
            coverage = np.zeros(2)
            rows, angles = highlight._bracket_penalty(*args, excess=True, coverage=coverage,
                                                      augment=augment, ordinary=saved)
            assert len(rows) == len(angles) == count
            np.testing.assert_array_equal(coverage, [share, 0.])


def test_crossed_reverse_penalty_reuses_only_matching_uniform_rows():
    from loadpath import classa, highlight

    # Only three central sections need bracketing on the return walk.
    # Their turns (5, 9, 13) confirm at 10 and 13 for the two interior legs.
    x, y = np.meshgrid([0., 10., 30., 50., 70., 90., 100.], np.arange(6)*20., indexing="ij")
    z = np.outer([-3, 4, -1, 1, 0, 3, 4], [0., .8, 1.2, 1.2, .8, 0.])
    u, v = np.linspace(0, 1, 22), np.array([0., .25, .49, .5, .51, .9, 1.])
    span = 100., 100.
    unit = np.radians(classa.KINK_DEG)*np.sqrt(len(v))
    for axis, (xyz, axes) in enumerate([((x, y, z), (u, v)), ((y.T, x.T, z.T), (v, u))]):
        # Exercise the uniform basis and one just outside an exact match.
        knots = S._flat_knots(7, 5, False)
        if axis:
            knots[6] = np.nextafter(knots[6], 1.)
        surface = S.Surface(np.stack(xyz, axis=-1), 5, 5, vknots=knots if axis else None)
        e = classa._BSplineFace.from_surface(surface, cache_grid=True)
        assert highlight._regular_span_combs(e, axes)
        assert not highlight._regular_span_combs(e, axes, reverse=True)
        h = surface.poles[:, :, 2] - surface.poles[0, 0, 2]
        tables = highlight._axes(h.shape, span, axes, None, knots=(surface.uknots, surface.vknots))
        along = [a[::-1] for a in tables[axis][:3]]
        rows, angles = [], []
        for r in (2, 3, 4):
            across = [a[r] for a in tables[1-axis][:2]]
            for i, j in ((5, 10), (9, 13)):
                angle, row = highlight._turn_leg(h.T if axis else h, along, across, span[axis], i, j)
                rows.append((row.T if axis else row).ravel()/unit)
                angles.append(angle/unit)
        actual, values = highlight._bracket_penalty(surface, span, axes, np.eye(z.size), evaluator=e)
        np.testing.assert_array_equal(actual, rows)
        np.testing.assert_array_equal(values, angles)


def test_turn_leg_includes_arc_and_cross_slope_derivatives():
    from loadpath import highlight

    knots = S._panel_axis(19, 7, [7])[1], S._panel_axis(16, 7, [6])[1]
    span = (-6., 5.)
    axes = np.linspace(0, 1, 24), np.array([.31])
    rng = np.random.default_rng(19)
    z, direction = rng.normal(size=(2, len(knots[0])-6, len(knots[1])-6))*.2
    u, v = highlight._axes(z.shape, span, axes, None, knots=knots)
    for step in (1, -1):
        args = [a[::step] for a in u[:3]], [a[0] for a in v[:2]], span[0], 5, 14
        _, gradient = highlight._turn_leg(z, *args)
        perturbed, _ = highlight._turn_leg(z + 1e-20j*direction, *args)
        np.testing.assert_allclose(np.sum(gradient*direction), perturbed.imag/1e-20, rtol=1e-10)


def _bracket_grid(size, frequency):
    def panel(u, v):
        x, y = 2*u - 1, 1 - 2*v
        z = -.4*x*x - .48*y*y + .2*x*y + .025*np.cos(frequency*x - .2*y + .3) + .25*y**3
        return np.stack((size*x, size*y, z), axis=-1)

    X = panel(*np.mgrid[0:1:19j, 0:1:16j])
    uv = np.mgrid[0:1:9j, 0:1:9j].reshape(2, -1).T
    xyz = panel(*uv.T)
    i = np.arange(81).reshape(9, 9)[:-1, :-1].ravel()
    triangles = (i[:, None, None] + [[0, 1, 9], [9, 1, 10]]).reshape(-1, 3)
    opts = dict(u_seams=[9], v_seams=[], poles=(7, 7), max_deviation=.05, peak_method="project",
                peak_samples=np.column_stack((uv, xyz)), peak_triangles=triangles, triangle_precision=1e-5,
                refine_stripes=True, refine_stripe_peaks=True)
    return X, opts, uv, xyz, triangles


def test_panel_grid_repairs_bracketed_turns_after_peak_step():
    from unittest.mock import patch
    from loadpath import classa, highlight, panelerror

    X, opts, uv, xyz, triangles = _bracket_grid(6.9, 8.5)
    with patch.object(highlight, "_bracket_penalty", return_value=None):
        first, _ = S.fit_panel_grid(X, .025, **opts)
    refined, pieces = S.fit_panel_grid(X, .025, **opts)
    assert first.fit["stripePeakRefinement"] == refined.fit["stripeCombRepair"] == "accepted"

    def turns(surface, bracket):
        face = surface.face()
        return classa._comb_metrics(face, 24, [face], bracket_turns=bracket)[0]["extrema"]

    assert turns(first, False) == 1 and turns(first, True) == 3
    assert turns(refined, True) == 1
    assert refined.fit["rmsDeviation"] <= first.fit["rmsDeviation"]
    assert np.all(_stripe_rates(X, refined) < _stripe_rates(X, first))
    assert panelerror.triangle_peak(refined.face(), xyz, triangles, uv, 1e-6)["upper"] <= .05
    assert classa.check(S.sew(sum(pieces, [])), target="A+")["pass"]

    # An unresolved repair must preserve the complete certified peak step.
    with patch.object(highlight, "_bracket_penalty", side_effect=ValueError) as repair:
        kept, _ = S.fit_panel_grid(X, .025, **opts)
    assert repair.called and kept.fit == first.fit
    np.testing.assert_array_equal(kept.poles, first.poles)


def test_panel_grid_redirects_a_light_step_blocked_by_a_bracketed_turn():
    from unittest.mock import patch
    from loadpath import classa, highlight, panelerror

    X, opts, uv, xyz, triangles = _bracket_grid(7.5, 8.)
    # Here the earlier repair has no work to do. Only the final light
    # correction brings back a turn. Compare against backtracking alone.
    with patch.object(highlight, "_bracket_penalty", return_value=None):
        shortened, _ = S.fit_panel_grid(X, .025, **opts)
    with patch.object(highlight, "_bracket_penalty", wraps=highlight._bracket_penalty) as penalty:
        refined, pieces = S.fit_panel_grid(X, .025, **opts)
    assert "stripeCombRepair" not in refined.fit
    assert refined.fit["stripeLightCorrection"] == "accepted"
    assert not np.array_equal(refined.poles, shortened.poles)
    blocked, _, grid, _ = penalty.call_args.args
    for surface, clear in ((blocked, False), (refined, True)):
        ev = classa._BSplineFace.from_surface(surface)
        assert highlight._regular_span_combs(ev, grid, reverse=True) == clear
    assert panelerror.triangle_peak(refined.face(), xyz, triangles, uv, 1e-6)["upper"] <= .05
    assert classa.check(S.sew(sum(pieces, [])), target="A+")["pass"]


def test_panel_grid_peak_correction_respects_reversals_between_short_axis_sections():
    from loadpath import classa, highlight

    def panel(u, v):
        x, y = 2*u - 1, 1 - 2*v
        z = -.5*x*x - .48*y*y + .2*x*y + .025*np.cos(8*x - .2*y + .2) + .05*np.cos(2*x + 2*y)
        return np.stack((4.9*x, 4.9*y, z), axis=-1)

    X = panel(*np.mgrid[0:1:19j, 0:1:16j])
    uv = np.mgrid[0:1:9j, 0:1:9j].reshape(2, -1).T
    i = np.arange(81).reshape(9, 9)[:-1, :-1].ravel()
    triangles = (i[:, None, None] + [[0, 1, 9], [9, 1, 10]]).reshape(-1, 3)
    whole, _ = S.fit_panel_grid(X, .025, u_seams=[9], v_seams=[], poles=(8, 7),
                                max_deviation=.05, peak_method="project",
                                peak_samples=np.column_stack((uv, panel(*uv.T))),
                                peak_triangles=triangles, triangle_precision=1e-5,
                                refine_stripes=True, refine_stripe_peaks=True)
    # Six spans along U and two along V. A reverse U walk still
    # finds a reversal between the twelve transverse stations.
    evaluator = classa._BSplineFace.from_surface(whole)
    u, v = np.linspace(0, 1, 36), np.linspace(0, 1, 12)
    assert whole.fit["stripeCombRepair"] == "accepted"
    assert highlight._regular_span_combs(evaluator, (u, v), reverse=True)
    assert not highlight._regular_span_combs(evaluator, (u, u), reverse=True)
    assert "stripePeakCorrection" not in whole.fit


def test_panel_grid_stripe_step_shortens_past_turns_between_stations():
    from unittest.mock import patch
    from loadpath import classa, panelerror

    X, opts, uv, xyz, triangles = _stripe_grid(1.5, 4.4, .25)
    first, _ = S.fit_panel_grid(X, .08, **opts)
    with patch.object(classa, "_comb_metrics", wraps=classa._comb_metrics) as comb:
        refined, pieces = S.fit_panel_grid(X, .08, **opts, refine_stripes=True)
    assert refined.fit["stripeRefinement"] == "accepted"
    assert {16, 19, 31, 37} <= {c.args[1] for c in comb.call_args_list if c.kwargs.get("bracket_turns")}

    def reversal(scale, grid):
        poles = first.poles + scale*(refined.poles - first.poles)
        face = S.Surface(poles, 5, 5, uknots=first.uknots, vknots=first.vknots).face()
        return classa._comb_metrics(face, grid, [face], bracket_turns=True)[0]["wiggle"]

    # The full step fails on the scan. Half passes both station counts
    # but has an extra turn on an intervening section. The quarter passes.
    assert reversal(4, 16)
    assert not reversal(2, 16) and not reversal(2, 19)
    assert reversal(2, 31)
    assert not any(reversal(1, m) for m in (16, 19, 31, 37))
    assert refined.fit["rmsDeviation"] <= first.fit["rmsDeviation"]
    assert panelerror.triangle_peak(refined.face(), xyz, triangles, uv, 1e-6)["upper"] <= .25
    assert classa.check(S.sew(sum(pieces, [])), target="A+")["pass"]


def test_panel_grid_stripe_step_checks_short_spans_across_seams():
    from loadpath import classa, panelerror

    X, opts, uv, xyz, triangles = _stripe_grid(2., 4.7, .25)
    first, _ = S.fit_panel_grid(X, .08, **opts)
    refined, pieces = S.fit_panel_grid(X, .08, **opts, refine_stripes=True)
    assert refined.fit["stripeRefinement"] == "accepted"

    # The longer step passes both scan counts, their midpoints and the
    # standard trim screen. Independent sections see a third turn across
    # the split. Check the unsplit graph even when all four joins pass.
    poles = first.poles + 2*(refined.poles - first.poles)
    longer = S.Surface(poles, 5, 5, uknots=first.uknots, vknots=first.vknots)

    def turns(s, n):
        face = s.face()
        return classa._comb_metrics(face, n, [face], bracket_turns=True)[0]["extrema"]

    assert all(turns(longer, n) <= classa.EXTREMA_OPEN for n in (16, 19, 31, 37))
    for n in (33, 65, 93):
        assert turns(refined, n) <= classa.EXTREMA_OPEN < turns(longer, n)
    assert refined.fit["rmsDeviation"] <= first.fit["rmsDeviation"]
    assert panelerror.triangle_peak(refined.face(), xyz, triangles, uv, 1e-6)["upper"] <= .25
    assert classa.check(S.sew(sum(pieces, [])), target="A+")["pass"]


def test_panel_grid_stripe_step_requires_triangles_and_preserves_a_plane():
    x, y = np.mgrid[0:1:13j, 0:1:9j]
    X = np.stack((x, y, x + y), axis=-1)
    xyz = X[[0, 12, 0], [0, 0, 8]]
    opts = dict(max_deviation=.1, peak_method="project", peak_samples=np.column_stack((xyz[:, :2], xyz)),
                u_seams=[6], poles=(6, 6))
    with np.testing.assert_raises_regex(ValueError, "refine_stripes"):
        S.fit_panel_grid(X, .05, **opts, refine_stripes=True)
    opts.update(peak_triangles=[[0, 1, 2]], triangle_precision=1e-5)
    with np.testing.assert_raises_regex(ValueError, "refine_stripes"):
        S.fit_panel_grid(X, .05, **opts, refine_stripes="yes")
    first, _ = S.fit_panel_grid(X, .05, **opts)
    other, _ = S.fit_panel_grid(X, .05, **opts, refine_stripes=True)
    np.testing.assert_array_equal(other.poles, first.poles)
    assert other.fit == dict(first.fit, stripeRefinement="fallback")


def test_panel_grid_triangle_inputs_and_already_bounded_net():
    x, y = np.mgrid[0:1:13j, 0:1:9j]
    X = np.stack((x, y, x + y), axis=-1)
    xyz = X[[0, 12, 0], [0, 0, 8]]
    samples = np.column_stack((xyz[:, :2], xyz))
    opts = dict(max_deviation=.1, peak_method="project", peak_samples=samples, u_seams=[6], poles=(6, 6))
    plain, _ = S.fit_panel_grid(X, .05, **opts)
    opts.update(peak_triangles=[[0, 1, 2]], triangle_precision=1e-5)
    whole, _ = S.fit_panel_grid(X, .05, **opts)
    np.testing.assert_array_equal(whole.poles, plain.poles)
    assert not whole.fit["triangleWitnessUV"] and whole.fit["trianglePeak"]["upper"] <= .1
    for changes in (dict(peak_triangles=None), dict(peak_samples=None), dict(peak_method="fair"),
                    dict(triangle_precision=None), dict(triangle_precision=.1), dict(max_deviation=None),
                    dict(peak_triangles=[[0, 1, 3]]), dict(peak_triangles=[[0., 1., 2.]])):
        with np.testing.assert_raises_regex(ValueError, "triangle"):
            S.fit_panel_grid(X, .05, **dict(opts, **changes))


def test_panel_probe_cache_reuses_each_axis_within_the_matrix_budget():
    from collections import OrderedDict
    from unittest.mock import patch

    knots = tuple(S._flat_knots(6, 5, False))

    def axis(*t):
        return S._probe_basis(knots, np.array(t, float).tobytes())

    # Two layouts can retain four half-size axes or two full ones.
    budget = 4 * 6 * np.dtype(float).itemsize
    with patch.object(S, "_PROBE_CACHE", OrderedDict()), patch.object(S, "_PANEL_LAYOUTS", 2), \
            patch.object(S, "_BASIS_CACHE_MAX_ENTRY", budget):
        u, v = axis(0, 1), axis(.2, .3)
        w, r = axis(.4, .5), axis(1, 0)
        np.testing.assert_array_equal(r, u[::-1])
        assert axis(0, 1) is u
        # A fifth small axis evicts V, leaving the shared U in use.
        t = axis(.6, .7)
        assert len(S._PROBE_CACHE) == 4 and axis(0, 1) is u
        assert axis(.2, .3) is not v
        # A full table needs two slots' worth of space. Keep the two
        # most recent half tables and recompute displaced rows exactly.
        axis(0, .25, .5, 1)
        assert len(S._PROBE_CACHE) == 3 and axis(0, 1) is u
        assert axis(.6, .7) is not t
        np.testing.assert_array_equal(axis(.4, .5), w)


def test_panel_grid_scans_xyz_once_on_an_accepted_quadratic():
    from unittest.mock import patch

    x, y = np.mgrid[-8:8:17j, 6:-6:13j]
    X = np.stack((x, y, x + 2*y), axis=-1)
    t = (np.arange(9) + .5)/9
    probes = np.column_stack((t, t, 16*t - 8, 6 - 12*t, 4 - 8*t))
    probes[-1, -1] += .125
    probes.flags.writeable = False
    opts = dict(u_seams=[8], poles=(7, 6), max_deviation=.2, peak_method="project", peak_samples=probes)
    expected, _ = S.fit_panel_grid(X, .1, **opts)
    nu, nv = expected.poles.shape[:2]
    # The final probe carries the peak. Absorb it into the second block
    # and reuse the measured peak when reporting the accepted surface.
    budget = 5 * (nu + 4*nv + 6) * X.itemsize
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", budget), patch.object(np, "einsum", wraps=np.einsum) as dot:
        actual, _ = S.fit_panel_grid(X, .1, **opts)
    assert [c.args[1].shape[1] for c in dot.call_args_list if c.args[0] == "kij,ij->ik"] == [4, 5]
    np.testing.assert_array_equal(actual.poles, expected.poles)
    assert actual.fit == expected.fit
    assert np.isclose(actual.fit["maxDeviation"], .125)


def test_rectangular_xyz_peak_keeps_all_targets_and_separate_contacts():
    from unittest.mock import patch

    rng = np.random.default_rng(558)
    P = rng.normal(size=(9, 12, 3))*1000
    block = 32
    budget = (block+1) * (9 + 4*12 + 6) * P.itemsize
    # A 14-column scan with a repeated site, an off-grid point and
    # a lone tail absorbed by the last block. Reverse to move the
    # scattered point to the other side of the scan.
    u = np.r_[16, np.arange(16).repeat(14)]
    v = np.r_[3, np.tile(np.r_[np.arange(13), 12], 16)]
    for order in (1, -1):
        U = S._IndexedProbeBasis(rng.normal(size=(17, 9)), u[::order])
        W = S._IndexedProbeBasis(rng.normal(size=(13, 12)), v[::order])
        axes = tuple(S._AppendedProbeBasis(b, b[:2]) for b in (U, W))
        targets = np.zeros((len(U), 5))
        for rows in S._probe_blocks(len(U), block):
            targets[rows, 2:] = np.einsum('kij,ij->ik', U[rows] @ P.transpose(2, 0, 1), W[rows])
        contacts = targets[:2].copy()
        contacts[1, 3] += .75
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", budget):
            assert S._height_peak(P, axes, targets) == 0.
            for i, k in ((0, 1), (65, 0), (70, 2), (-1, 1)):
                other = targets.copy()
                other[i, 2+k] += .125
                assert S._height_peak(P, axes, other) == S._height_peak(P, (U[:], W[:]), other) > .12
            assert np.isclose(S._height_peak(P, axes, contacts, len(U)), .75)


def test_panel_grid_indexes_repeated_coordinates_without_merging_constraints():
    from unittest.mock import patch

    x, y = np.mgrid[-8:8:17j, 6:-6:13j]
    X = np.stack((x, y, x + 2*y), axis=-1)
    # Repeated U, scattered V. Include two adjacent floats and put two
    # different target heights at the same XY site across a block boundary.
    rng = np.random.default_rng(5703)
    sites = [0., .25, np.nextafter(.25, 1.), .5, 1.]
    u = rng.choice(sites, 513)
    v = rng.permutation(np.linspace(0., 1., len(u)))
    probes = np.column_stack((u, v, 16*u - 8, 6 - 12*v, 16*u + 4 - 24*v))
    probes[-1] = probes[0]
    probes[-1, 4] += .3
    probes.flags.writeable = False
    opts = dict(u_seams=[8], poles=(7, 6), max_deviation=.2, peak_method="project", peak_samples=probes)
    dense, _ = S.fit_panel_grid(X, .1, **opts)
    expected, _ = S._height_rows(X, dense.uknots, dense.vknots, probes)
    # Keep the eigensystem but force both dense probe axes over budget.
    budget = np.prod(dense.poles.shape[:2])**2 * X.itemsize
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", budget):
        U, W = S._height_rows(X, dense.uknots, dense.vknots, probes, indexed=True)
        assert U.basis.shape == (len(sites), dense.poles.shape[0])
        np.testing.assert_array_equal(U[:], expected)
        assert isinstance(W, np.ndarray)
        fit, _ = S.fit_panel_grid(X, .1, **opts)
    assert .19999 < fit.fit["peakSampleMax"] <= .2
    assert fit.fit == dense.fit
    np.testing.assert_array_equal(fit.poles, dense.poles)


def test_panel_grid_rejects_invalid_or_impossible_height_probes():
    x, y = np.mgrid[:9., :9.]
    X = np.stack((x, y, 0*x), axis=-1)
    opts = dict(max_deviation=.1, peak_method="project")
    for probes in ([], [[0., 0.]], [[.5, .5, 3., 4., 0.]], [[.5, .5, 4., 4., .5]]):
        with np.testing.assert_raises_regex(ValueError, "peak_samples"):
            S.fit_panel_grid(X, .1, peak_samples=probes, **opts)
    with np.testing.assert_raises_regex(ValueError, "peak_method"):
        S.fit_panel_grid(X, .1, peak_samples=[[.125, .125, 1., 1., 0.]])
    X[1, 0, 0] += .01
    with np.testing.assert_raises_regex(ValueError, "rectangular XY"):
        S.fit_panel_grid(X, .1, peak_samples=[[.125, .125, 1., 1., 0.]], **opts)


def test_panel_grid_impossible_sample_limit():
    x, y = np.meshgrid(np.arange(17.), np.arange(17.), indexing="ij")
    X = np.stack((x, y, (-1.)**x), axis=-1)
    for bad in (0., -1., np.inf, np.nan):
        with np.testing.assert_raises_regex(ValueError, "max_deviation"):
            S.fit_panel_grid(X, 2., peak_method="project", max_deviation=bad)
    with np.testing.assert_raises_regex(ValueError, "maximum error"):
        S.fit_panel_grid(X, 2., peak_method="project", max_deviation=.1)


def test_panel_grid_seams_and_budget():
    x, y = np.meshgrid(np.arange(26.), np.arange(12.), indexing="ij")
    X = np.stack([x, y, np.sin(x)], axis=-1)
    for cuts in ([0], [8, 8], [17, 8], [1], [25], [9.5]):
        with np.testing.assert_raises_regex(ValueError, "seams"):
            S.fit_panel_grid(X, 0.1, u_seams=cuts)
    with np.testing.assert_raises_regex(ValueError, "minimum RMS"):
        S.fit_panel_grid(X, 1e-6, u_seams=[8, 16], poles=(6, 6))
    whole, rows = S.fit_panel_grid(X, 0.7, u_seams=[8, 16], poles=(6, 6))
    assert len(rows) == 3 and all(len(row) == 1 for row in rows)
    np.testing.assert_allclose(rows[1][0].poles[-1], rows[2][0].poles[0])
    assert whole.fit["rmsDeviation"] <= 0.7


def test_shared_basis_derivatives_at_repeated_knots():
    from scipy.interpolate import BSpline

    for p in (2, 7, 15):
        knots = np.repeat([0., .17, .53, .81, 1.], [p+1, 1, p, min(p, 3), p+1])
        t = np.r_[np.linspace(0., 1., 31), np.unique(knots)]
        ref = BSpline(knots, np.eye(len(knots)-p-1), p)
        jet = S._coxdeboor(knots, p, t, 3, through=True)
        assert len(jet) == 4
        for d, block in enumerate(jet):
            np.testing.assert_array_equal(block, S._coxdeboor(knots, p, t, d))
            if d <= p:
                np.testing.assert_allclose(block, ref(t, nu=d), atol=1.e-9, rtol=1.e-12)
            else:
                assert not block.any()


def test_basis_quintic_matches_full_recurrence_on_both_sides_of_knots():
    from unittest.mock import patch

    # Include an isolated span, unevenly rounded thirds and columns
    # beyond the active span on both sides of the support.
    rng = np.random.default_rng(86)
    with patch.object(S, "_BASIS_CACHE", {}), np.errstate(under="ignore"):
        for n in (6, 8, 10, 17):
            knots = S._flat_knots(n, 5, False)
            edges = np.unique(knots)
            t = np.r_[-1., np.nextafter(edges, -np.inf), edges,
                      np.nextafter(edges, np.inf), 2., rng.random(128)]
            rng.shuffle(t)
            for d in range(7):
                expected = S._coxdeboor(knots, 5, np.clip(t, 0., 1.), d)
                np.testing.assert_array_equal(S.basis(n, 5, False, t, d), expected)
                repeated = np.repeat(t, 5)
                np.testing.assert_array_equal(S.basis(n, 5, False, repeated, d), np.repeat(expected, 5, axis=0))


def test_explicit_quintic_rows_match_full_jet_at_repeated_seams():
    from unittest.mock import patch

    edges = np.array([0., .17, .53, .81, 1.])
    knots = np.repeat(edges, [6, 2, 5, 1, 6])
    t = np.r_[np.nextafter(edges, -np.inf), edges, np.nextafter(edges, np.inf), .9, .2]
    x = np.clip(t, 0., 1.)
    expected = S._coxdeboor(knots, 5, x, 5, through=True)
    with np.errstate(under="ignore"), patch.object(S, "_coxdeboor", wraps=S._coxdeboor) as full:
        jet = S._open_basis(knots, 5, x, 5, through=True)
        for d, block in enumerate(expected):
            np.testing.assert_array_equal(jet[d], block)
            np.testing.assert_array_equal(S._axis_basis(knots, 5, False, t, d), block)
        if hasattr(S._quintic_basis_kernel(), "py_func"):
            full.assert_not_called()

    # An inactive span can still overflow its reciprocal. Keep NumPy's
    # behaviour on such knots and under strict underflow handling.
    tiny = np.r_[np.zeros(6), np.finfo(float).smallest_subnormal, np.ones(6)]
    with np.errstate(over="raise"), np.testing.assert_raises(FloatingPointError):
        S._axis_basis(tiny, 5, False, [.5])
    with np.errstate(under="raise"), np.testing.assert_raises(FloatingPointError):
        S._axis_basis(knots, 5, False, [1.e-100])


def test_basis_matches_opencascade():
    """The fast clamped basis is the one OpenCascade evaluates, values and slopes."""
    t = np.linspace(0, 1, 41)
    for n in (4, 9, 15):
        assert np.abs(S.basis(n, 3, False, t) - S._basis_occ(n, 3, False, t)).max() < 1e-12
        assert np.abs(S.basis(n, 3, False, t, 1) - S._basis_occ(n, 3, False, t, 1)).max() < 1e-9
    P = S.basis(8, 3, True, t)
    assert np.allclose(P.sum(1), 1.0)
    for per in (False, True):
        tt = t[:-1] if per else t
        for deg in (3, 5):
            for d in (0, 1, 2, 3):
                ref = S._basis_occ(11, deg, per, tt, d)
                assert np.abs(S.basis(11, deg, per, tt, d) - ref).max() < 1e-9 * max(1.0, np.abs(ref).max()), (per, deg, d)
    # the energy's exact integrals: x(u, v) = u^2 has x_uu = 2 over the unit
    # square (bending energy 4) and no third derivative (jerk 0)
    nu = 9
    w = np.linspace(0, 1, 30)
    X = np.stack([w[:, None] ** 2 + 0 * w[None, :], 0 * w[:, None] + w[None, :], np.zeros((30, 30))], -1)
    z = S.fit_surface(X, (nu, nu), fair=0.0).poles[..., 0].ravel()
    assert abs(z @ (S._energy(nu, nu, 3, 3, False, False, "bending") @ z) - 4.0) < 1e-6
    assert abs(z @ (S._energy(nu, nu, 3, 3, False, False, "jerk") @ z)) < 1e-6
    print("basis ok")


def test_panel_bands_match_full_tensor_products():
    # Unequal grid resolutions and aspect ratios catch swapped axes and
    # accidental reuse of length-dependent weights across different panels.
    mu, mv, nu, nv = 23, 29, 7, 10
    Bu = S.basis(nu, 3, False, np.linspace(0, 1, mu))
    Bv = S.basis(nv, 3, False, np.linspace(0, 1, mv))
    R = np.kron(Bu, Bv)
    A, terms = S._panel_bands(mu, mv, nu, nv)

    def unpack(band):
        offset, col = np.indices(band.shape)
        lower = np.zeros((nu * nv, nu * nv))
        valid = offset + col < len(lower)
        lower[(offset + col)[valid], col[valid]] = band[valid]
        return lower + np.tril(lower, -1).T

    np.testing.assert_allclose(unpack(A), R.T @ R, atol=1e-12)
    for lengths in [(70., 24.), (24., 70.)]:
        E = S._fairness_matrix(lambda a, b: terms[a, b], nu * nv, "jerk", *lengths, packed=True)
        expected = S._energy(nu, nv, 3, 3, False, False, "jerk", *lengths)
        np.testing.assert_allclose(unpack(E), expected.toarray(), atol=1e-12)


def test_panel_preserves_a_crown_and_spends_only_the_rms_budget():
    from loadpath import classa, freeform
    from loadpath.schema import lint
    u, v = np.meshgrid(np.linspace(-1, 1, 29), np.linspace(-1, 1, 25), indexing="ij")
    crown = np.stack((100*u, 40*v, 8*u*u + 3*u*v - v*v), axis=-1)
    noise = 0.2 * np.cos(4*np.pi*u)
    points = crown.copy()
    points[..., 2] += noise
    doc = {"points": points.tolist(), "rmsTolerance": 0.16}
    assert not [i for i in lint({"name": "roof", "surfaces": {"roof": doc}}, "freeform") if i["level"] == "error"]
    s = freeform._surface(doc)
    assert s.fit["rmsDeviation"] <= 0.16
    assert classa.check(s, grid=36)["pass"]
    exact = S.fit_panel(crown, 0.01)
    assert exact.fit["maxDeviation"] < 1e-10

    # A dense interpolating basis can amplify roundoff between samples.
    # A quadratic has zero jerk everywhere, even halfway between stations.
    u2, v2 = np.meshgrid(*[np.linspace(-1, 1, 127)] * 2, indexing="ij")
    dense = np.stack((100*u2, 40*v2, 8*u2*u2 + 3*u2*v2 - v2*v2), axis=-1)
    smooth = S.fit_panel(dense[::2, ::2], 0.01, poles=(64, 64))
    assert np.max(np.abs(smooth.grid(127, 127)[2] - dense)) < 1e-10

    points[..., 2] += 3*u**3
    tight = S.fit_panel(points, 0.15)
    assert 0.14999 < tight.fit["rmsDeviation"] <= 0.15
    wide = S.fit_panel(points, 0.15, poles=(8, 22))
    measured = np.linalg.norm(wide.grid(*u.shape)[2] - points, axis=-1)
    assert 0.14999 < np.sqrt(np.mean(measured**2)) <= 0.15
    other = S.fit_panel(points * 10 + 200, 1.5)
    assert np.allclose(tight.poles * 10 + 200, other.poles)
    with np.testing.assert_raises_regex(ValueError, "best RMS"):
        S.fit_panel(points, 0.01, poles=(4, 4))
    with np.testing.assert_raises_regex(ValueError, "combined"):
        freeform._surface(dict(doc, fair=0.1))
    with np.testing.assert_raises_regex(ValueError, "combined"):
        freeform._surface(dict(doc, tolerance=0.1))


def test_faired_tensor_fit_matches_sample_by_sample_system():
    from scipy import sparse
    u, v = np.linspace(0, 1, 21, endpoint=False), np.linspace(0, 1, 15) ** 2
    X = np.random.default_rng(24).normal(size=(len(u), len(v), 3))
    energy, weight = (1., .01), 1e-6
    s = S.fit_surface(X, (8, 6), uperiodic=True, fair=weight, u=u, v=v, energy=energy)
    R = sparse.kron(S.basis(8, 3, True, u), S.basis(6, 3, False, v), format="csr")
    E = s.energy(energy) * (weight * len(u) * len(v))
    expected = S._solve_sparse(R, X.reshape(-1, 3), E)
    np.testing.assert_allclose(s.poles.reshape(-1, 3), expected, atol=1e-11, rtol=1e-11)


def test_unsmoothed_grid_fit_solves_the_tensor_system_even_at_deficient_rank():
    rng = np.random.default_rng(23)
    for up, vp, nu, nv in [(False, False, 5, 6), (True, False, 5, 6),
                           (False, True, 10, 6), (True, True, 5, 6)]:
        u, v = np.linspace(0, 1, 8, endpoint=not up), np.linspace(0, 1, 11, endpoint=not vp)
        if up and vp:
            v[2:] = v[1]  # repeated observations, potentially conflicting
        X = rng.normal(size=(len(u), len(v), 3))
        s = S.fit_surface(X, (nu, nv), up, vp, fair=0, u=u, v=v, energy=(1, 1))
        R = np.kron(S.basis(nu, 3, up, u), S.basis(nv, 3, vp, v))
        P = s.poles.reshape(-1, 3)
        err = R @ P - X.reshape(-1, 3)
        ridge = S._SOLVE_RIDGE * np.diag(R.T @ R).mean()
        np.testing.assert_allclose(R.T @ err + ridge * P, 0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.pinv(R) @ (R @ P), P, atol=1e-11)
        assert abs(s.fit["maxDeviation"] - np.linalg.norm(err, axis=1).max()) < 1e-12


def test_curves():
    th = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    pts = np.c_[30 * np.cos(th), 20 * np.sin(th), 0 * th]
    c = S.fit_curve(pts, 40, closed=True, fair=0.0)
    assert c.fit_error < 0.002 and c.periodic
    # the curvature of an ellipse peaks at a / b^2 at the ends of its long axis
    assert abs(c.curvature(400).max() - 30 / 400) < 0.004
    # pencil wobble is smoothed, not followed
    rng = np.random.default_rng(0)
    noisy = pts + rng.normal(0, 0.3, pts.shape) * [1, 1, 0]
    s = S.fit_curve(noisy, 24, closed=True).sample(400)
    ang = np.arctan2(s[:, 1] / 20, s[:, 0] / 30)
    assert np.linalg.norm(s[:, :2] - np.c_[30 * np.cos(ang), 20 * np.sin(ang)], axis=1).max() < 0.25
    sp = S.spline(np.c_[np.arange(6.0), np.arange(6.0) ** 2, np.zeros(6)])
    assert np.allclose(sp(np.array([0.0, 1.0])), [[0, 0, 0], [5, 25, 0]], atol=1e-9)
    print("curves ok")


def test_panel_aspect_ratio_and_freeform_report():
    from loadpath import freeform
    from loadpath.schema import lint

    x, y = np.meshgrid(np.linspace(-1, 1, 21), np.linspace(-1, 1, 17), indexing="ij")
    crown = np.stack([100 * x, 30 * y, 5 * x**2 + 2 * x * y - y**2], -1)
    noisy = crown.copy()
    noisy[..., 2] += .2 * np.cos(3 * np.pi * y)
    spec = {"points": noisy.tolist(), "poles": [8, 10], "rmsTolerance": .1}
    assert not lint({"surfaces": {"panel": spec}, "steps": []}, "freeform")
    s = freeform._surface(spec)
    err = np.linalg.norm(s.grid(21, 17)[2] - noisy) / np.sqrt(x.size)
    assert .09999 < err <= .1 and np.isclose(err, s.fit["rmsDeviation"])
    from loadpath import classa
    before = classa.face_metrics(S.fit_surface(noisy, (8, 10), fair=1e-6), grid=36)[0]
    after = classa.face_metrics(s, grid=36)[0]
    assert after["extrema"] < before["extrema"] and after["cvEnergy"] < before["cvEnergy"]
    # The same shape in different units and with swapped axes.
    t = S.fit_panel(10 * noisy.transpose(1, 0, 2), 1., (10, 8))
    assert np.allclose(t.poles, 10 * s.poles.transpose(1, 0, 2), atol=1e-6)
    with tempfile.TemporaryDirectory() as tmp:
        result = freeform.build({"surfaces": {"panel": spec}}, tmp)
        assert result["ok"] and result["fits"]["panel"] == s.fit


def test_panel_fairing_at_measured_rms():
    from unittest.mock import patch

    def fit(points, poles=(12, 10), tolerance=0.08):
        return S.fit_surface(points, poles, degree=5, energy="jerk", rms_tolerance=tolerance)

    x, y = np.meshgrid(np.linspace(-1, 1, 33), np.linspace(-1, 1, 25), indexing="ij")
    clean = np.stack((300 * x, 100 * y, 20 * x**2 - 5 * x * y), axis=-1)
    panel = clean.copy()
    panel[..., 2] += 0.2 * np.sin(4 * np.pi * x) * np.cos(2 * np.pi * y)
    s = fit(panel)
    assert 0.07999 < s.fit["rmsDeviation"] <= 0.08
    # The sparse path for large nets minimizes the same objective.
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 0):
        sparse = fit(panel)
    assert np.allclose(sparse.poles, s.poles, atol=1e-7)
    offset = np.array([3000, 8000, -300])
    assert np.allclose(fit(panel + offset).poles - offset, s.poles, atol=1e-7)
    assert fit(clean).fit["maxDeviation"] < 1e-9
    with np.testing.assert_raises_regex(ValueError, "best RMS"):
        fit(panel, poles=(6, 6), tolerance=0.001)
    with np.testing.assert_raises_regex(ValueError, "either tolerance or rms_tolerance"):
        S.fit_surface(panel, tolerance=0.1, rms_tolerance=0.08)


def test_fit_and_fair_patch():
    s = _tube()
    assert s.fit["maxDeviation"] < 0.1
    # a fair patch: flat plateau at 12 inside r 10, the body (0) beyond r 28,
    # a soft sweep between with no overshoot past either
    xs = np.linspace(-40, 40, 41)
    Z, X = np.meshgrid(xs, xs)
    r = np.hypot(X, Z)
    on, far = r < 10, r > 28
    p = S.fair_patch((-40, 40), (-40, 40), np.c_[X[on], np.full(on.sum(), 12.0), Z[on]], poles=(24, 24), fair=1.0,
                     soft=np.c_[X[far], np.zeros(far.sum()), Z[far], np.ones(far.sum())])
    h = p.height(np.linspace(0, 32, 33), np.zeros(33))
    assert abs(h[0] - 12) < 0.05 and abs(h[5] - 12) < 0.05 and abs(h[-1]) < 0.3
    assert np.all(np.diff(h[10:30]) < 0.05), "the sweep falls steadily from the plateau to the body"
    # its height function agrees with the OpenCascade surface it builds
    P = p(np.array([0.3, 0.7]), np.array([0.5]))[:, 0]
    assert np.allclose(p.height(P[:, 0], P[:, 2]), P[:, 1], atol=1e-6)
    f = S.height_sdf(p)
    assert f(np.array([[0.0, 10.0, 0.0]]))[0] < 0 < f(np.array([[0.0, 14.0, 0.0]]))[0]
    print("fit and fair patch ok")


def test_grid_fairing_spends_an_rms_budget_without_moving_the_quadratic_trend():
    from loadpath import freeform
    from loadpath.schema import lint

    u, v = np.mgrid[-1:1:25j, -1:1:19j]
    clean = np.stack([300 * u, 150 * v, 10 * u**2 + 5 * u * v], axis=-1)
    X = clean.copy()
    X[..., 2] += np.sin(5 * u) * np.cos(4 * v)
    spec = {"points": X.tolist(), "poles": [10, 9], "degree": 5, "energy": "jerk", "rmsTolerance": 0.2}
    assert not lint({"surfaces": {"panel": spec}}, "freeform")
    with np.testing.assert_raises_regex(ValueError, "combined"):
        freeform._surface({**spec, "tolerance": 0.5})
    with np.testing.assert_raises_regex(ValueError, "either tolerance or rms_tolerance"):
        S.fit_surface(X, tolerance=0.5, rms_tolerance=0.2)
    s = freeform._surface(spec)
    np.testing.assert_allclose(s.poles, S.fit_panel(X, 0.2, (10, 9), degree=5).poles)
    assert 0.19999 < s.fit["rmsDeviation"] <= 0.2
    offset = np.array([2200., -1600., 400.])
    moved = freeform._surface({**spec, "points": (X + offset).tolist()})
    np.testing.assert_allclose(moved.poles - offset, s.poles, atol=1e-8, rtol=0)
    q = S.fit_surface(clean, (10, 9), energy="jerk", rms_tolerance=1.)
    assert q.fit["maxDeviation"] < 1e-9
    with np.testing.assert_raises_regex(ValueError, "best RMS"):
        S.fit_surface(X, (4, 4), rms_tolerance=1e-6)
    with np.testing.assert_raises_regex(ValueError, "independent"):
        S.fit_surface(X, (26, 4), rms_tolerance=1.)


def test_periodic_rms_fit_preserves_the_seam_and_spends_the_budget():
    u = np.arange(32) / 32
    v = np.linspace(0, 1, 8)**2
    angle, z = np.meshgrid(2 * np.pi * u, v, indexing="ij")
    grid = np.stack([np.cos(angle), np.sin(angle), z], axis=-1)
    tube = S.fit_surface(grid, (12, 5), uperiodic=True, v=v, rms_tolerance=0.01)
    rms = np.sqrt(np.mean(np.sum((tube(u, v) - grid)**2, axis=-1)))
    assert 0.00999 < rms <= 0.01
    assert tube.geom.IsUPeriodic()
    np.testing.assert_allclose(tube([0.], v), tube([1.], v))


def test_loft_with_rails():
    """Sections warped to meet a rail: the surface passes through the rail."""
    th = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    secs = [np.c_[20 * np.cos(th), 15 * np.sin(th), np.full(120, z)] for z in (0.0, 30.0, 60.0, 90.0)]
    zr = np.linspace(0, 90, 50)
    rail = np.c_[20 + 6 * np.sin(np.pi * zr / 90), np.zeros(50), zr]   # the +x silhouette bulges out 6 mm
    s = S.loft(secs, rails=[rail], n=96, poles=(24, 12), start=lambda i: secs[i][0])
    m = S.mesh(s, 0.02)
    import trimesh
    _, d, _ = trimesh.proximity.closest_point(m, rail[5:-5])
    assert d.max() < 0.25, d.max()           # the B-spline fit to the Gordon surface
    assert s.fit["networkMismatch"] < 1e-6
    plain = S.loft(secs, n=96, poles=(24, 12), start=lambda i: secs[i][0])
    assert np.abs(plain(np.array([0.0]), np.array([0.5]))[0, 0, 0] - 20.0) < 0.3
    print("loft ok")


def test_fill_solid_continuity_sdf():
    s = _tube()
    f = s.face()
    tops, bots = _ends(f)
    assert len(tops) == 1 and len(bots) == 1
    sharp, e0 = S.fill([(e, f, "G0") for e in tops])
    smooth, e1 = S.fill([(e, f, "G1") for e in tops])
    base, _ = S.fill([(e, f, "G0") for e in bots])
    r0, _ = Q.edge_continuity(S.sew_solid([f, sharp, base]))
    r1, _ = Q.edge_continuity(S.sew_solid([f, smooth, base]))
    top0 = [r for r in r0 if r["point"][2] > 50][0]
    top1 = [r for r in r1 if r["point"][2] > 50][0]
    assert top0["G1"] > 45.0, top0          # a flat-ish cap on a tube: a corner
    assert top1["G1"] < 0.5, top1           # held tangent
    assert e1["G1"] < 0.01
    # a G2 boundary is built G2 (the variational cap), not quietly G1
    dome, e2 = S.fill([(e, f, "G2") for e in tops])
    assert e2["G0"] < 5e-4 and e2["G1"] < np.radians(0.1) and e2["G2"] < 5e-4, e2
    r2, _ = Q.edge_continuity(S.sew_solid([f, dome, base]))
    top2 = [r for r in r2 if r["point"][2] > 50]
    assert max(r["G1"] for r in top2) < 0.1 and max(r["G2"] for r in top2) < 1e-3, top2
    md = S.mesh(dome, 0.05)
    assert 110.0 < md.bounds[1][2] < 125.0, "the tube's end closes as a dome, not a flat lid"
    sol = S.sew_solid([f, sharp, base])
    m = S.mesh(sol, 0.05)
    assert m.is_watertight
    d = S.sdf(sol, pitch=1.0)
    v = d(np.array([[0.0, 0.0, 50.0], [40.0, 0.0, 50.0], [0.0, 0.0, -6.0]]))
    assert v[0] < -10 and v[1] > 10 and v[2] > 0
    with tempfile.TemporaryDirectory() as tmp:
        p = S.write_step(sol, os.path.join(tmp, "tube.step"))
        assert os.path.getsize(p) > 5000
    sc = Q.surface_curvature(s, (16, 16))
    assert 5.0 < sc["minRadius"] < 25.0
    print("fill, solid, continuity, sdf ok")


def _sphere_patch(R=50.0):
    x = np.linspace(-30, 30, 61)
    X, Y = np.meshgrid(x, x, indexing="ij")
    return S.fit_surface(np.stack([X, Y, np.sqrt(R * R - X * X - Y * Y)], -1), (24, 24), fair=1e-9)


def _on_sphere(xy, R=50.0):
    return np.c_[xy, np.sqrt(R * R - (xy ** 2).sum(1))]


def test_jerk_plateau():
    """Least change of curvature: the sweep leaves a plateau with its
    curvature growing from zero, a fifth as fast as the thin plate's."""
    g = np.linspace(-30, 30, 41)
    X, Z = np.meshgrid(g, g, indexing="ij")
    r = np.hypot(X, Z)
    pins = np.c_[X[r <= 8], np.full((r <= 8).sum(), 4.0), Z[r <= 8]]
    soft = np.c_[X[r >= 22], np.zeros((r >= 22).sum()), Z[r >= 22], np.full((r >= 22).sum(), 10.0)]
    x = np.linspace(0, 30, 601)
    out = {}
    for en, fair in (("bending", 1e-2), ("jerk", 1.0)):
        p = S.fair_patch((-30, 30), (-30, 30), pins, poles=(36, 36), soft=soft, energy=en, fair=fair)
        h = p.height(x, 0 * x)
        k = np.gradient(np.gradient(h, x), x)
        out[en] = (np.abs(k).max(), np.abs(np.gradient(k, x)).max(), h)
        assert abs(h[0] - 4.0) < 1e-3 and abs(h[-1]) < 0.1 and h.min() > -0.1
    assert out["jerk"][0] < 0.8 * out["bending"][0], "a lower peak curvature"
    assert out["jerk"][1] < 0.35 * out["bending"][1], "and curvature that changes far more slowly"
    print("jerk plateau ok", out["bending"][:2], out["jerk"][:2])


def test_cut_and_g2_cap_follow_a_sphere():
    """An opening cut into a sphere and capped: the G2 cap carries the
    sphere's curvature across the edge and so follows the sphere; the G1
    cap leaves a flat spot."""
    R = 50.0
    s = _sphere_patch(R)
    th = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    loop = _on_sphere(np.c_[12 * np.cos(th), 9 * np.sin(th) + 2], R)
    outer, inner = S.cut(s, loop, keep="both")
    holes = S.hole_edges(outer)
    assert len(holes) == 1 and len(holes[0]) == 1
    area_cut = S.mesh(inner, 0.02).area
    assert abs(S.mesh(outer, 0.02).area + area_cut - S.mesh(s, 0.02).area) < 0.05
    dev = {}
    for c in ("G1", "G2"):
        fc, err = S.cap([(e, outer, c) for e in holes[0]], poles=(16, 16))
        assert err["G0"] < 1e-4 and err["G1"] < 0.01, err
        m = S.mesh(fc, 0.02)
        assert abs(m.area - area_cut) < 0.5
        dev[c] = float(np.abs(np.linalg.norm(m.vertices, axis=1) - R).max())
        if c == "G2":
            assert err["G2"] < 2e-4, err
            rows, summ = Q.edge_continuity(S.sew([outer, fc]))
            assert summ["edges"] >= 1 and summ["worstG1"] < 0.01 and summ["worstG2"] < 5e-4, summ
    assert dev["G2"] < 0.005 and dev["G1"] > 5 * dev["G2"], dev
    print("cut and cap ok", dev)


def test_blend_g2():
    """A boss blended into an opening: curvature carried across both joins."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    s = _sphere_patch()
    th = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    outer = S.cut(s, _on_sphere(np.c_[14 * np.cos(th) + 3, 11 * np.sin(th) + 2]))
    hole = S.hole_edges(outer)[0][0]
    u, v = np.linspace(0, 1, 48, endpoint=False), np.linspace(0, 1, 8)
    T = np.stack([np.c_[3 + 6 * np.cos(2 * np.pi * u) + 0.8 * vv, 2 + 6 * np.sin(2 * np.pi * u), np.full(48, 56 + 8 * vv)]
                  for vv in v], 1)
    tube = S.fit_surface(T, (16, 5), uperiodic=True, fair=1e-9).face()
    bot = min(S.boundary_edges(tube), key=lambda e: BRepAdaptor_Curve(e).Value(0.3).Z())
    worst = {}
    for c in ("G1", "G2"):
        b = S.blend((outer, hole), (tube, bot), c)
        assert b.fit["G0"] < 5e-4, b.fit
        rows, summ = Q.edge_continuity(S.sew([outer, b, tube]))
        assert summ["edges"] >= 2 and summ["worstG1"] < 0.01, summ
        worst[c] = summ["worstG2"]
    assert worst["G2"] < 2e-4 and worst["G1"] > 0.01, worst       # the sphere's curvature is 0.02 /mm
    # joins: every pair of faces graded, with a close-up of each
    g1 = Q.joins(S.sew([outer, S.blend((outer, hole), (tube, bot), "G1"), tube]))
    assert len(g1) == 2 and g1[0]["grade"] == "tangent" and g1[0]["G2"] > 0.01, g1
    with tempfile.TemporaryDirectory() as tmp:
        g2 = Q.join_sheet(S.sew([outer, b, tube]), os.path.join(tmp, "joins.png"))
        assert os.path.getsize(os.path.join(tmp, "joins.png")) > 20000
    assert len(g2) == 2 and all(j["grade"] == "curvature" for j in g2) and all(3.0 < j["radius"] < 20.0 for j in g2), g2
    # the lead: how far each face's shape carries into the blend
    near, far = S.blend((outer, hole), (tube, bot), lead=0.6), S.blend((outer, hole), (tube, bot), lead=(1.0, 1.5))
    assert near.fit["lead"][0] < 0.7 * b.fit["lead"][0] and far.fit["lead"][1] > 1.4 * b.fit["lead"][1]
    mid = lambda q: q(np.array([0.25]), np.array([0.5]))[0, 0]      # noqa: E731
    assert np.linalg.norm(mid(near) - mid(far)) > 0.3
    print("blend ok", worst)


def test_fillet_two_crossing_faces():
    """A post standing through a sphere: both cut back 3 mm from the other
    and joined G2, in place of the sharp intersection."""
    s = _sphere_patch()
    u, v = np.linspace(0, 1, 48, endpoint=False), np.linspace(0, 1, 8)
    T = np.stack([np.c_[3 + 6 * np.cos(2 * np.pi * u), 2 + 6 * np.sin(2 * np.pi * u), np.full(48, 44 + 16 * vv)]
                  for vv in v], 1)
    post = S.fit_surface(T, (16, 5), uperiodic=True, fair=1e-9)
    a, b, c = S.fillet(s, post, 3.0, keep=(None, (3.0, 2.0, 60.0)))
    assert b.fit["G0"] < 5e-4, b.fit
    assert S._area(a) < S._area(s.face()) - 150 and S.mesh(c, 0.05).bounds[0][2] > 51.0     # a hole in a; c above the skin
    rows, summ = Q.edge_continuity(S.sew([a, b, c]))
    assert summ["edges"] >= 2 and summ["worstG0"] < 1e-3 and summ["worstG1"] < 0.1 and summ["worstG2"] < 5e-4, summ
    # the new edge of the sphere lies 3 mm from the post's surface (a cylinder of radius 6 about (3, 2))
    kept, edges = S.setback(s, post, 3.0)
    fr = S._edge_frames(kept, edges, np.linspace(0, 1, 40, endpoint=False))
    assert np.abs(np.hypot(fr["P"][:, 0] - 3, fr["P"][:, 1] - 2) - 9.0).max() < 0.01
    print("fillet ok", summ)


def test_edit_stays_fair():
    g = np.linspace(-30, 30, 31)
    X, Z = np.meshgrid(g, g, indexing="ij")
    s = S.fit_surface(np.stack([X, 0.004 * (X ** 2 + Z ** 2), Z], -1), (20, 20))
    e = S.edit(s, [(0.5, 0.5, (0, 3, 0))], hold=[(0.25, 0.25)], freeze=3)
    at = lambda q, a, b: q(np.array([a]), np.array([b]))[0, 0]      # noqa: E731
    assert np.allclose(at(e, 0.5, 0.5) - at(s, 0.5, 0.5), (0, 3, 0), atol=1e-9)
    assert np.allclose(at(e, 0.25, 0.25), at(s, 0.25, 0.25), atol=1e-9)
    assert np.abs(e.poles[:3] - s.poles[:3]).max() == 0 and np.abs(e.poles[:, -3:] - s.poles[:, -3:]).max() == 0
    # a swell, no ripple: the change falls away steadily from the handle
    d = (e(np.linspace(0.5, 1, 30), np.array([0.5])) - s(np.linspace(0.5, 1, 30), np.array([0.5])))[:, 0, 1]
    assert np.all(np.diff(d) < 1e-9) and d[-1] == 0.0 and d.min() > -1e-9
    assert Q.surface_curvature(e, (30, 30))["minRadius"] > 15.0
    print("edit ok")


def test_zebra_surface():
    from loadpath.raster import Camera
    # Quadratic Bezier panel z = .2 v² - .14 v. The reflected ray
    # rotates through twice the tangent angle, even at the outer rows.
    poles = np.array([[[x, -.5, 0], [x, 0, -.07], [x, .5, .06]] for x in (-.5, .5)])
    s = S.Surface(poles, udeg=1, vdeg=2)
    cam = Camera(direction="top", width=81, height=81, ortho=81 / 80)
    v = np.linspace(1, 0, 81)
    angle = -2 * np.arctan(.4 * v - .14)
    expected = (140 + 100 * np.tanh(6 * np.sin(16 * angle))).astype(np.uint8)
    for n in ((6, 9), (26, 41)):
        image = Q.zebra_surface(s, cam, stripes=16, n=n)
        # Even between grid rows, the reflection agrees within one grey level.
        assert np.allclose(image[:, :, 0], expected[:, None], atol=1)


def test_perspective_zebra():
    import trimesh
    from loadpath.raster import Camera, render
    cam = Camera(position=(0, 0, 0), direction="top", width=41, height=41, fov=90)
    # On a flat mirror normal to the view, a row of vertical lights
    # reflects at the horizontal ray angles, independent of image height.
    mirror = trimesh.Trimesh([[-2, -2, -1], [2, -2, -1], [2, 2, -1], [-2, 2, -1]],
                             [[0, 1, 2], [2, 3, 0]])
    axis = 2 * cam.up
    img = Q.zebra_image(mirror, cam, axis=axis, stripes=8)
    assert np.array_equal(axis, 2 * cam.up)
    angle = np.arctan((np.arange(41) - 20) / cam.focal)
    expected = 140 - 100 * np.tanh(6 * np.sin(8 * angle))
    assert np.allclose(img[:, :, 0], expected, atol=1)

    shifted = Q.zebra_image(mirror, cam, axis=axis, stripes=8, phase=np.pi/2)
    expected = 140 + 100 * np.tanh(6 * np.cos(8 * angle))
    assert np.allclose(shifted[:, :, 0], expected, atol=1)

    # At the centre, screen weights (1/4, 1/4, 1/2) place this slanted
    # triangle at depth 2.5. The actual intersection is at depth 2,
    # in front of the flat triangle at 2.25.
    rays = np.array([[-0.8, -0.8, -1], [0.8, -0.8, -1], [0, 0.8, -1]])
    V = np.vstack([rays * [[1], [3], [3]], rays * 2.25])
    mesh = trimesh.Trimesh(V, [[0, 1, 2], [3, 4, 5]], process=False)
    r = render(mesh, cam)
    assert r["owner"][20, 20] == 0 and np.isclose(r["depth"][20, 20], 2)
    points = Q._pixel_interp(mesh, r, V)
    assert np.allclose(points[20, 20], (0, 0, -2))
    assert not r["mask"].all()
    np.testing.assert_array_equal(Q._pixel_interp(mesh, r, V, packed=True), points[r["mask"]])


def test_mesh_fairness():
    import trimesh
    sp = trimesh.creation.icosphere(5, radius=20)
    c = Q.mesh_curvature(sp)
    assert np.allclose(np.percentile(c["k1"], [1, 99]), 0.05, atol=0.002)
    r = Q.fairness(sp, min_radius=3)
    assert r["score"]["wobbleArea"] == 0 and r["score"]["tightArea"] == 0
    V = sp.vertices.copy()
    V *= (1 + 0.03 * np.exp(-(np.linalg.norm(V - [0, 0, 20], axis=1) / 4) ** 2))[:, None]
    lump = trimesh.Trimesh(V, sp.faces)
    r = Q.fairness(lump, min_radius=3)
    assert len(r["wobble"]) == 1 and np.linalg.norm(np.array(r["wobble"][0]["at"]) - [0, 0, 20.6]) < 2
    # leave the lump out on purpose: nothing found
    r = Q.fairness(lump, min_radius=3, ignore=lambda P: P[:, 2] > 15)
    assert not r["wobble"]
    from loadpath.raster import Camera
    with tempfile.TemporaryDirectory() as tmp:
        cam = Camera(direction="front", width=200, height=200)
        z = Q.zebra_image(lump, cam)
        assert z.shape == (200, 200, 3) and z.std() > 20
        Q.quality_sheet([sp, lump], os.path.join(tmp, "q.png"), [cam], titles=["sphere", "lump"])
        assert os.path.getsize(os.path.join(tmp, "q.png")) > 10_000
    print("mesh fairness ok")


def _drawn(outline_mm, scale, size=(400, 520), wobble=0.6, seed=0):
    """A pencil-ish drawing of an outline (k, 2 mm): grey paper, a dot grid,
    a dark wobbly stroke, at `scale` px per mm."""
    from skimage.draw import line
    rng = np.random.default_rng(seed)
    H, W = size
    img = np.full((H, W, 3), 225.0)
    img[::20, ::20] = 150.0
    P = outline_mm * scale
    P = P - P.mean(0) + [W / 2, H / 2]
    P += rng.normal(0, wobble, P.shape)
    for a, b in zip(P, np.roll(P, -1, axis=0)):
        rr, cc = line(int(H - a[1]), int(a[0]), int(H - b[1]), int(b[0]))
        ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        for dr in (-1, 0, 1):
            img[np.clip(rr[ok] + dr, 0, H - 1), cc[ok]] = 60.0
    return img.astype(np.uint8)


def test_sketch_match():
    """A drawn T traced, registered at an unknown scale, and measured: the
    shape it was drawn from matches closely, a fattened one shows where."""
    import trimesh
    head = trimesh.creation.box(extents=(120, 30, 40))
    head.apply_translation((0, 0, 20))
    stem = trimesh.creation.box(extents=(40, 30, 90))
    stem.apply_translation((0, 0, -45))
    T = trimesh.boolean.union([head, stem]) if trimesh.boolean.engines_available else trimesh.util.concatenate([head, stem])
    sil = SM.model_silhouette(T, "back")
    img = _drawn(sil["contour"], 2.5)
    m = SM.match_view(T, "back", img, name="T")
    assert abs(m["scale"] - 1 / 2.5) < 0.01, m["scale"]
    assert m["mean"] < 1.5 and m["iou"] > 0.95, SM.summary(m)
    fat = stem.copy()
    fat.apply_scale((1.4, 1.0, 1.0))
    T2 = trimesh.boolean.union([head, fat]) if trimesh.boolean.engines_available else trimesh.util.concatenate([head, fat])
    m2 = SM.match_view(T2, "back", img, name="fat stem", scale=m["scale"])
    side = [s for s in m2["segments"] if s["at"][1] < -20]
    assert max(s["mean"] for s in side) > 4.0, m2["segments"]
    rail = SM.outline_curve(m)
    pts = rail.sample(200)
    assert np.abs(pts[:, 1]).max() < 1e-6        # in the view's plane
    with tempfile.TemporaryDirectory() as tmp:
        SM.match_sheet([m, m2], os.path.join(tmp, "s.png"))
        assert os.path.getsize(os.path.join(tmp, "s.png")) > 10_000
    print("sketch match ok")


def _corner(kind, n, R=3.0):
    """An extruded 90 degree corner, flat - round - flat, as a strip mesh:
    an arc, or a round whose curvature grows from zero and falls back."""
    import trimesh
    s = np.linspace(0, 1, 4001)
    th = (np.pi / 2) * (s if kind == "arc" else s - np.sin(2 * np.pi * s) / (2 * np.pi))
    L = R * np.pi / 2 * (1 if kind == "arc" else 2)
    x, z = np.cumsum(np.cos(th)) * L / 4000, -np.cumsum(np.sin(th)) * L / 4000
    i = np.linspace(0, 4000, n + 1).astype(int)
    prof = np.r_[[[-15, 0]], np.c_[x[i], z[i]], [[x[-1], z[-1] - 15]]]
    ys = np.linspace(0, 40, 9)
    V = np.array([[px, y, pz] for px, pz in prof for y in ys])
    m = len(ys)
    F = [t for i in range(len(prof) - 1) for j in range(m - 1)
         for t in ([i * m + j, i * m + m + j, i * m + j + 1], [i * m + j + 1, i * m + m + j, i * m + m + j + 1])]
    return trimesh.Trimesh(V, F, process=False)


def test_mesh_joins_tell_an_arc_from_a_round_that_eases_in():
    import trimesh
    # a sharp box: one crease, every edge of it
    js = Q.mesh_joins(trimesh.creation.box(extents=(40, 30, 12)))
    assert [j["grade"] for j in js] == ["crease"] and abs(js[0]["angle"] - 90) < 1e-6 and abs(js[0]["length"] - 328) < 1e-6
    for n in (8, 16, 32):
        arc, = Q.mesh_joins(_corner("arc", n), min_radius=20)
        assert arc["grade"] == "tangent" and abs(arc["roundRadius"] - 3.0) < 0.05 and arc["rim"] > 0.95, arc
        eased, = Q.mesh_joins(_corner("eased", n), min_radius=20)
        assert eased["grade"] == "curvature" and eased["rim"] < 0.3, eased
    coarse, = Q.mesh_joins(_corner("arc", 4), min_radius=20)        # three facets across: the mesh cannot say
    assert coarse["grade"] == "unresolved", coarse
    with tempfile.TemporaryDirectory() as tmp:
        Q.mesh_join_sheet(_corner("arc", 16), os.path.join(tmp, "j.png"), min_radius=20)
        assert os.path.getsize(os.path.join(tmp, "j.png")) > 10_000
    print("mesh joins ok")


def test_freeform_document_builds_a_closed_g2_solid_and_audits():
    import json

    from loadpath import freeform, mcp_server
    from loadpath.schema import lint
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    with open(os.path.join(root, "examples", "freeform", "pod.json")) as fh:
        assert not lint(json.load(fh), "freeform")
    doc = {"name": "capsule", "closed": True,
           "surfaces": {"tube": {"loft": [{"centre": [0, 0, z], "radii": [r, 0.8 * r]}
                                          for z, r in ((0, 8), (12, 10), (26, 10), (38, 7))], "poles": [16, 8]}},
           "steps": [{"op": "edit", "surface": "tube", "moves": [{"at": [10, 0, 19], "by": [1.5, 0, 0]}]},
                     {"op": "cap", "edges": [{"surface": "tube", "edge": [8, 0, 0]}], "as": "foot"},
                     {"op": "cap", "edges": [{"surface": "tube", "edge": [7, 0, 38]}], "as": "head"}]}
    assert not lint(doc, "freeform")
    bad = lint({"surfaces": {"a": {"loft": [{"centre": [0, 0, 0]}]}}, "steps": [{"op": "weld"}]}, "freeform")
    assert len([i for i in bad if i["level"] == "error"]) >= 2, bad
    with tempfile.TemporaryDirectory() as tmp:
        r = mcp_server.guarded(mcp_server.freeform)(doc, "out", tmp)
        assert r["ok"] and r["closed"] and r["watertight"] and r["faces"] == 3, r
        assert r["grades"] == {"curvature": 2}, r["joins"]
        assert r["steps"][0]["handleError"] < 1e-6 and all(s["G0"] < 5e-4 and s["G2"] < 2e-3 for s in r["steps"][1:]), r["steps"]
        for k in ("step", "stl", "sheet", "report"):
            assert os.path.getsize(r[k]) > 300, k
        a = mcp_server.guarded(mcp_server.check_joins)("out/capsule.step", base_dir=tmp)       # the STEP read back
        assert a["ok"] and a["kind"] == "brep" and a["grades"] == {"curvature": 2}, a
        m = mcp_server.guarded(mcp_server.check_joins)("out/capsule.stl", base_dir=tmp)
        assert m["ok"] and m["kind"] == "mesh" and "crease" not in m["grades"], m["grades"]
        # an edge left open: built and written, but not ok when the document says closed
        doc["steps"].pop()
        r = freeform.build(doc, "open", tmp)
        assert not r["ok"] and not r["closed"] and "open" in r["error"], r
        e = mcp_server.guarded(mcp_server.check_joins)("nope.step", base_dir=tmp)
        assert e["ok"] is False and "no such file" in e["error"], e
    print("freeform document ok")


def test_adaptive_surface_finds_a_shoulder_and_reports_budget_misses():
    """A C2 cubic shoulder at u=.2 must cost one extra row, no columns."""
    u, v = np.linspace(0, 1, 81), np.linspace(0, 1, 21)
    x, y = np.meshgrid(u, v, indexing="ij")
    X = np.stack((50*x, 10*y, 600 * np.maximum(0.2 - x, 0)**3 * (1 + y)), axis=2)
    tol = 0.01
    fixed = S.fit_surface(X, (5, 4), fair=0)
    s = S.fit_surface(X, (5, 4), tolerance=tol)
    miss = np.linalg.norm(s(u, v) - X, axis=2).max()
    assert s.fit["withinTolerance"] and s.fit["maxDeviation"] == miss <= tol
    assert s.fit["poles"] == [5, 4] and 0 < s.fit["fair"] < 1e-5
    assert np.allclose(s.breaks("u"), [0, 0.2, 1])
    assert fixed.fit["maxDeviation"] > tol
    # With no smoothing, exchanging the grid axes finds the same knot
    # and reproduces the known surface even between the samples.
    exact = S.fit_surface(X.swapaxes(0, 1), tolerance=tol, fair=0)
    assert exact.fit["poles"] == [4, 5]
    assert np.allclose(exact.geom.Value(.53, .135).Coord(), [6.75, 5.3, 600 * .065**3 * 1.53], atol=1e-10, rtol=0)
    short = S.fit_surface(X, (4, 4), tolerance=tol)
    assert not short.fit["withinTolerance"] and short.fit["maxDeviation"] > tol
    assert short.fit["maxDeviation"] == np.linalg.norm(short(u, v) - X, axis=2).max()


def test_adaptive_knot_gain_matches_full_least_squares_on_uneven_grid():
    """Compare the projected score with refitting every possible extra row."""
    from unittest.mock import patch
    u, v = np.linspace(0, 1, 17)**2, np.linspace(0, 1, 8)
    x, y = np.meshgrid(u, v, indexing="ij")
    X = np.stack((x, y, np.cos(5 * x) * (1 + y) + np.sin(2 * y)), axis=2)
    Bv = S.basis(4, 3, False, v)
    sites = np.lib.stride_tricks.sliding_window_view(u[1:-1], 3).mean(axis=1)
    costs = []
    for k in sites:
        Bu = S._axis_basis(np.repeat([0., k, 1.], [4, 1, 4]), 3, False, u)
        _, rss, _, _ = np.linalg.lstsq(np.kron(Bu, Bv), X.reshape(-1, 3), rcond=None)
        costs.append(rss.sum())
    for scratch in (S._BASIS_CACHE_MAX_ENTRY, 3 * u.nbytes):
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", scratch):
            s = S.fit_surface(X, (5, 4), tolerance=1e-4, fair=0, u=u, v=v)
        assert s.uknots[4] == sites[np.argmin(costs)]
        np.testing.assert_allclose(np.square(s(u, v) - X).sum(), min(costs), rtol=1e-10)


def test_adaptive_long_axis_matches_projecting_every_knot():
    """On uneven samples and near-coincident knots, keep the dense winner."""
    rng = np.random.default_rng(519)
    n = 531
    for p in (3, 5):
        for t in (np.linspace(0, 1, n)**2, np.r_[0, np.linspace(.499, .501, n-2), 1]):
            sites = np.lib.stride_tricks.sliding_window_view(t[1:-1], p).mean(axis=1)
            knots = np.sort(np.r_[S._flat_knots(p + 1, p, False), sites[[n//3, n//2, 2*n//3]]])
            sites = np.setdiff1d(sites, knots)
            Q, _ = S._knot_basis(t, p, knots)
            r = rng.standard_normal((3, n, 5))
            r -= Q @ (Q.T @ r)
            H = S._truncated_powers(t, p, sites)
            h = H - Q @ (Q.T @ H)
            gains = np.sum((h.T @ r)**2, axis=(0, 2)) / np.sum(h*h, axis=0)
            gain, i = S._knot_gain(t, p, sites, None, Q, r)
            assert i == gains.argmax()
            np.testing.assert_allclose(gain, gains.max(), rtol=1e-10)


def test_adaptive_surface_two_axes_and_parameters():
    u, v = np.linspace(0, 1, 13)**2, np.linspace(0, 1, 10)
    x, y = np.meshgrid(u, v, indexing="ij")
    X = np.stack((x, y, np.sin(x * 9) * np.cos(y * 13)), axis=2)
    s = S.fit_surface(X, (len(u), len(v)), tolerance=1e-9, fair=0, u=u, v=v)
    assert s.fit["withinTolerance"] and np.linalg.norm(s(u, v) - X, axis=2).max() <= 1e-9
    for bad in ({"uperiodic": True}, {"u": u[::-1]}, {"poles": (3, 8)}):
        with np.testing.assert_raises(ValueError):
            S.fit_surface(X, tolerance=0.1, **bad)
    for tol in (-1, np.nan, np.inf):
        with np.testing.assert_raises(ValueError):
            S.fit_surface(X, tolerance=tol)


def test_adaptive_smoothing_matches_full_grid_penalty():
    """The reduced search must still solve the full integral on uneven spans."""
    from scipy import sparse
    from unittest.mock import patch
    u, v = np.linspace(0, 1, 31), np.linspace(0, 1, 17) ** 2
    x, y = np.meshgrid(u, v, indexing="ij")
    X = np.stack([10*x, 5*y, 200*np.maximum(.3 - x, 0)**3 * (1+y)], axis=2)
    centre = X.mean(axis=(0, 1))
    for energy, scratch in (("bending", S._BASIS_CACHE_MAX_ENTRY), ("jerk", 32),
                            ((1., .02), S._BASIS_CACHE_MAX_ENTRY)):
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", scratch):
            s = S.fit_surface(X, (5, 4), u=u, v=v, energy=energy, tolerance=.02)
        assert s.fit["poles"] == [5, 4] and not s.uniform
        assert 0 < s.fit["fair"] and s.fit["withinTolerance"]
        R = sparse.kron(s._basis("u", u, 0), s._basis("v", v, 0), format="csr")
        E = s.energy(energy) * (len(u) * len(v) * s.fit["fair"])
        ref = S._solve_sparse(R, (X - centre).reshape(-1, 3), E)
        np.testing.assert_allclose(s.poles.reshape(-1, 3), ref + centre, atol=1e-10, rtol=1e-11)
        assert s.fit["maxDeviation"] == np.linalg.norm(s(u, v) - X, axis=2).max() <= .02


def test_freeform_ring_round_trip_is_one_exact_solid():
    from OCP.BRep import BRep_Tool
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from loadpath import freeform
    from loadpath.step import read_step
    root = os.path.join(os.path.dirname(__file__), "..")
    with tempfile.TemporaryDirectory() as tmp:
        r = freeform.build(os.path.join(root, "examples", "freeform", "o-ring.json"), tmp)
        assert r["ok"] and r["closed"] and r["watertight"] and r["faces"] == 1, r
        shape = read_step(r["step"])
        # No shared edges on this single face. Both inspection panels still show the part.
        from PIL import Image
        with Image.open(r["sheet"]) as image:
            for panel in np.array_split(np.asarray(image.convert("L")), 2, axis=1):
                assert panel[panel.shape[0] // 2].min() < 128
    assert BRepCheck_Analyzer(shape).IsValid() and TopExp_Explorer(shape, TopAbs_SOLID).More()
    faces = TopExp_Explorer(shape, TopAbs_FACE)
    g = BRep_Tool.Surface_s(TopoDS.Face(faces.Current()))
    faces.Next()
    assert not faces.More() and g.IsURational() and g.IsVRational()
    u0, u1, v0, v1 = g.Bounds()
    for u in np.linspace(u0, u1, 16):
        for v in np.linspace(v0, v1, 18):
            x, y, z = g.Value(float(u), float(v)).Coord()
            assert abs(np.hypot(np.hypot(x, y) - 10, z) - 2) < 1e-9


def test_freeform_control_net_matches_revolved_profile_and_checks_inputs():
    from loadpath import freeform
    from loadpath.schema import lint
    # A quarter cylinder, with a knot at 1/5 of the axial parameter range.
    net = {"udeg": 2, "vdeg": 1, "vknots": [0, 0, 0.2, 1, 1],
           "poles": [[[x, y, z] for z in (0, 1, 4)] for x, y in ((3, 0), (3, 3), (0, 3))],
           "weights": [[1] * 3, [2**-0.5] * 3, [1] * 3]}
    sweep = {"angle": np.pi / 2, "profile": {"poles": net["poles"][0], "knots": net["vknots"], "degree": 1}}
    doc = {"surfaces": {"a": {"nurbs": net}, "b": {"revolve": sweep}}}
    assert not lint(doc, "freeform")
    a, b = map(freeform._surface, doc["surfaces"].values())
    u = np.linspace(0, 1, 11)
    np.testing.assert_allclose(a(u, u), b(u, u), atol=1e-12)
    np.testing.assert_allclose(a(u, 0.2)[..., 2], 1)
    with np.testing.assert_raises(RuntimeError):
        S.sew_solid([a])
    # With two rows frozen on each side this three-row net has no free poles.
    with tempfile.TemporaryDirectory() as tmp:
        edit = {"op": "edit", "surface": "a", "moves": [{"at": a(0.5, 0.5)[0, 0].tolist(), "by": [1, 0, 0]}]}
        patch = {"surfaces": {"a": {"nurbs": net}}, "steps": [edit]}
        r = freeform.build(patch, tmp)
        assert not r["ok"] and not os.listdir(tmp) and r["steps"][0]["handleError"] == 1, r
        patch["steps"].insert(0, {"op": "refine", "surface": "a", "u": [0.25, 0.75], "v": [0.25, 0.75]})
        r = freeform.build(patch, tmp)
        assert r["ok"] and r["steps"][0]["poles"] == [5, 5] and r["steps"][1]["handleError"] < 1e-9, r
    net["weights"][1][1] = 0
    assert any(i["level"] == "error" for i in lint(doc, "freeform"))
    net["weights"] = [[1] * 3] * 2
    with tempfile.TemporaryDirectory() as tmp:
        r = freeform.build(doc, tmp)
        assert not r["ok"] and not os.listdir(tmp)
        assert any(i["path"] == "$.surfaces.a" and "weights" in i["message"] for i in r["issues"]), r


def test_freeform_grid_reports_measured_tolerance_before_export():
    from loadpath import freeform
    pts = [[[x, y, int(x == 2)] for y in range(5)] for x in range(5)]
    grid = {"points": pts, "tolerance": 0.01, "poles": [4, 4]}
    with tempfile.TemporaryDirectory() as tmp:
        doc = {"surfaces": {"ridge": grid}}
        r = freeform.build(doc, tmp)
        assert not r["ok"] and not os.listdir(tmp)
        fit = r["fits"]["ridge"]
        assert not fit["withinTolerance"] and fit["maxDeviation"] > grid["tolerance"]
        grid["poles"] = [5, 4]
        r = freeform.build(doc, tmp)
        assert r["ok"] and r["fits"]["ridge"]["maxDeviation"] <= grid["tolerance"], r


def test_netprior_cage_prediction_uses_only_mesh_frame():
    import trimesh
    from loadpath.benchmarks.netprior import Probe, train

    probe = Probe()
    ball = trimesh.creation.icosphere(subdivisions=2)
    obs = probe.observe(ball)
    target = probe.cage(obs)
    target.V *= 0.95
    other = probe.observe(ball.copy().apply_scale([1, 1, 1.01]))
    model = train([([obs, other], target)])
    predicted = probe.cage(obs, model)
    assert np.linalg.norm(predicted.V - target.V) < np.linalg.norm(probe.cage(obs).V - target.V)
    moved = ball.copy().apply_scale(3).apply_translation([3, 5, -4])
    result = probe.cage(probe.observe(moved), model)
    np.testing.assert_array_equal(result.Q, predicted.Q)
    np.testing.assert_allclose(result.V, 3*predicted.V + [3, 5, -4], atol=1e-5)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("all surfacing tests passed")


def test_sdf_far_band_and_cubic():
    """A blend reads the field far from the skin: with a wide band and cubic
    interpolation it is the true distance there and smooth between nodes;
    the default (3 mm band, trilinear) steps."""
    import trimesh
    ball = trimesh.creation.icosphere(subdivisions=5, radius=20.0)
    P = np.column_stack([np.linspace(30.0, 31.0, 41), np.full(41, 3.1), np.full(41, 2.3)])
    true = trimesh.proximity.closest_point(ball, P)[1]                # outside: distance to the mesh
    coarse = S.sdf(ball, pitch=0.5, bounds=((-36.0,) * 3, (36.0,) * 3))(P)
    box = ((-36.0, -36.0, -36.0), (36.0, 36.0, 36.0))                 # the grid must reach the blend too
    good = S.sdf(ball, pitch=0.5, bounds=box, band=15.0, interp="cubic")(P)
    assert np.abs(good - true).max() < 0.02
    # second differences: the cubic field's curvature along the line is smooth
    d2 = lambda v: np.abs(np.diff(v, 2)).max()                         # noqa: E731
    assert d2(good) < 5 * d2(true) + 1e-5, (d2(good), d2(true))
    assert np.abs(coarse - true).max() > 3 * np.abs(good - true).max()


def test_basis_cache_keeps_no_large_evaluations():
    from loadpath import surfacing as SF
    SF._BASIS_CACHE.clear()
    t = np.linspace(0.0, 1.0, 200_000)
    SF.basis(12, 3, False, t)
    SF.basis(12, 3, False, t[:50])
    assert len(SF._BASIS_CACHE) == 1


def test_soft_subtract_rounds_the_rim_and_cuts_a_proud_face_flat():
    from loadpath.sdf_kit import box, soft_subtract, subtract
    plate = lambda P: box(P, (0, 0, -2), (10, 10, 2))           # top face z = 0
    hole = lambda P: box(P, (0, 0, 5), (3, 3, 5))               # a pocket from z = 0 up, 6 x 6
    rim = 1.0
    # just outside the pocket's corner on the plate's top: solid with a hard cut, rounded away with a soft one
    P = np.array([[3.1, 3.1, -0.05]])
    assert subtract(plate(P), hole(P))[0] < 0
    assert soft_subtract(plate(P), hole(P), rim)[0] > 0
    # a pad meant to land on the pocket's floor (z = 0): flush, it is shaved by rim / 4
    flush = lambda P: np.minimum(plate(P), box(P, (0, 0, -0.5), (2, 2, 0.5)))
    top = lambda f: max(z for z in np.arange(-1, 1, 0.005) if f(np.array([[0, 0, z]]))[0] < 0)
    assert abs(top(lambda P: soft_subtract(flush(P), hole(P), rim)) + rim / 4) < 0.02
    # drawn `rim` proud, the pocket cuts it flat where it should be
    proud = lambda P: np.minimum(plate(P), box(P, (0, 0, -0.5 + rim / 2), (2, 2, 0.5 + rim / 2)))
    assert abs(top(lambda P: soft_subtract(proud(P), hole(P), rim))) < 0.01
