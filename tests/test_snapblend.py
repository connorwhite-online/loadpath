"""Exact primitives and their joins to an unchanged spline rim."""
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loadpath import classa, snapblend, step, stepedit, surfacing as S


def _crown():
    x, y = np.meshgrid(np.linspace(-1., 1., 4), np.linspace(-2., 2., 4), indexing="ij")
    z = np.full_like(x, 5.)
    z[1:3, 1:3] += .1
    return S.Surface(np.stack((x, y, z), axis=-1))


def test_exact_centre_and_unchanged_outer_jets():
    original = _crown()
    plane = snapblend.plane_target(original, (0, 0, 5), (0, 0, 2))
    u, v = (.2, .65), (.15, .83)
    new, patches, bound = snapblend.reblend(original, plane, u=u, v=v, tolerance=.1)
    t = np.linspace(0, 1, 31)
    np.testing.assert_allclose(patches[1][1](t, t)[..., 2], 5., atol=1e-11)
    assert np.linalg.norm(new(t, t)-original(t, t), axis=2).max() <= bound <= .1
    for a, b in (([0., 1.], t), (t, [0., 1.])):
        for i, j in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)):
            np.testing.assert_allclose(new.derivative(a, b, i, j), original.derivative(a, b, i, j), atol=1e-10)
    edges, _ = classa.edge_metrics(S.sew(sum(patches, [])))
    assert len(edges) == 12 and max(e["G2"] for e in edges) < 1e-9
    with np.testing.assert_raises_regex(ValueError, "movement tolerance"):
        snapblend.reblend(original, plane, u=u, v=v, tolerance=1e-5)
    with np.testing.assert_raises_regex(ValueError, "increasing"):
        snapblend.reblend(original, plane, u=u[::-1], v=v, tolerance=.1)


def test_rational_cylinder_and_polynomial_source():
    arc = S.arc((0, 0, 0), 10., angle=np.pi/6)
    net = np.stack((arc.poles, arc.poles + [0., 0., 3.]), axis=1)
    target = S.Surface(net, 2, 1, weights=np.repeat(arc.weights[:, None], 2, axis=1))
    old = S.Surface(net, 2, 1).insert_knots(v=[.4])
    new, patches, bound = snapblend.reblend(old, target, u=(.25, .75), v=(.1, .85), tolerance=.5)
    t = np.linspace(0., 1., 47)
    cylinder = patches[1][1](t, t)
    np.testing.assert_allclose(np.linalg.norm(cylinder[..., :2], axis=2), 10., atol=1e-10)
    assert 0 < np.linalg.norm(new(t, t)-old(t, t), axis=2).max() <= bound


def test_c3_splice_keeps_rim_jets_and_matches_curvature_rates_after_step():
    arc = S.arc((0, 0, 0), 100., angle=.5)
    net = np.stack((arc.poles, arc.poles + [0., 0., 24.]), axis=1)
    target = S.Surface(net, 2, 1, weights=np.repeat(arc.weights[:, None], 2, axis=1))
    t = np.linspace(0, 1, 17)
    source = S.fit_surface(target(t, t) + [0., 0., .08], poles=(6, 6), degree=5, fair=0)
    u, v = (.25, .65), (.2, .75)
    new, patches, bound = snapblend.reblend(source, target, u=u, v=v, tolerance=.1, continuity=3)
    assert np.linalg.norm(new(t, t)-source(t, t), axis=2).max() <= bound <= .1
    x, y = (np.linspace(*limits, len(t)) for limits in (u, v))
    np.testing.assert_allclose(patches[1][1](t, t), target(x, y), atol=1e-10, rtol=0)
    for a, b in (([0., 1.], t), (t, [0., 1.])):
        for order in range(4):
            for i in range(order+1):
                np.testing.assert_allclose(new.derivative(a, b, i, order-i),
                                           source.derivative(a, b, i, order-i), atol=1e-8, rtol=0)
    with tempfile.TemporaryDirectory() as root:
        path = str(Path(root)/"cylinder.step")
        S.write_step(S.sew(sum(patches, [])), path, full_precision=True)
        r = classa.check_file(path, samples=36, grid=36, detail=True)
    assert r["counts"]["graded"] == r["counts"]["openEdges"] == 12
    for metric in ("G0", "G1", "G2", "G3"):
        assert max(e[metric] for e in r["edges"]) < 1e-8


def test_c3_rejects_a_c2_cut_and_keeps_the_movement_limit():
    old = _crown()
    plane = snapblend.plane_target(old, (0, 0, 5), (0, 0, 1))
    kw = dict(u=(.25, .75), v=(.3, .7), continuity=3)
    with np.testing.assert_raises_regex(ValueError, "less than C3"):
        snapblend.reblend(old.insert_knots(u=[.25]), plane, tolerance=.1, **kw)
    with np.testing.assert_raises_regex(ValueError, "movement tolerance"):
        snapblend.reblend(old, plane, tolerance=.001, **kw)
    with np.testing.assert_raises_regex(ValueError, "continuity"):
        snapblend.reblend(old, plane, tolerance=.1, u=kw["u"], v=kw["v"], continuity=4)


def test_c3_translation_spreads_across_the_band_independent_of_degree_and_knots():
    from scipy.special import betainc

    flat = snapblend.plane_target(_crown(), (0, 0, 5), (0, 0, 1))
    offset = flat.with_poles(flat.poles + [0., 0., .08])
    u, v = (.25, .65), (.2, .75)
    t = np.linspace(0., 1., 81)

    def ramp(lo, hi):
        # The integral of x^3 (1-x)^3, normalized to reach one at the core.
        return betainc(4, 4, np.minimum(1., np.minimum(t/lo, (1-t)/(1-hi))))

    expected = flat(t, t)
    expected[..., 2] += .08 * np.outer(ramp(*u), ramp(*v))
    g = offset.geom.Copy()
    g.IncreaseDegree(15, 9)
    raised = S.Surface.from_geom(g).insert_knots(u=[.08, .08, .5, .9], v=[.12, .85, .85])
    for target in (offset, raised):
        new, _, bound = snapblend.reblend(flat, target, u=u, v=v, tolerance=.1, continuity=3)
        assert bound <= .1
        np.testing.assert_allclose(new(t, t), expected, atol=1.e-11, rtol=0)


def test_c3_blend_is_invariant_to_rational_weight_scale():
    arc = S.arc((0, 0, 0), 100., angle=.5)
    net = np.stack((arc.poles, arc.poles + [0., 0., 24.]), axis=1)
    target = S.Surface(net, 2, 1, weights=np.repeat(arc.weights[:, None], 2, axis=1))
    t = np.linspace(0., 1., 19)
    g = target.geom.Copy()
    g.IncreaseDegree(9, 8)
    raised = S.Surface.from_geom(g)
    shift = np.array([0., 0., .08])
    source = raised.with_poles(raised.poles + shift)
    kw = dict(u=(.25, .75), v=(.2, .7), continuity=3)
    answers = []
    for scale in (1., 128.):
        scaled = S.Surface(net, 2, 1, weights=target.weights*scale)
        whole, _, bound = snapblend.reblend(source, scaled, tolerance=.1, **kw)
        np.testing.assert_allclose(bound, .08, atol=1.e-10, rtol=0)
        answers.append(whole(t, t))
    np.testing.assert_allclose(*answers, atol=1.e-10, rtol=0)
    # Rigid placement must account for the fixed source contribution
    # on partially blended rows as well as the moving target contribution.
    placed = snapblend.place_target(source, scaled, **kw)
    np.testing.assert_allclose(placed.poles, net + shift, atol=1.e-10, rtol=0)


def test_rigid_placement_recovers_a_displaced_arc_without_changing_its_radius():
    arc = S.arc((0, 0, 0), 10., angle=np.pi/6)
    net = np.stack((arc.poles, arc.poles + [0., 0., 3.]), axis=1)
    target = S.Surface(net, 2, 1, weights=np.repeat(arc.weights[:, None], 2, axis=1))
    shifted = target.with_poles(net[..., [2, 0, 1]] + [-1., 2., 3.])
    placed = snapblend.place_target(target, shifted, u=(.25, .75), v=(.2, .7))
    np.testing.assert_allclose(placed.poles, net, atol=1e-10)
    np.testing.assert_allclose(placed.weights, target.weights)
    c3 = snapblend.place_target(target, shifted, u=(.25, .75), v=(.2, .7), continuity=3)
    np.testing.assert_allclose(c3.poles, net, atol=1e-10)
    np.testing.assert_allclose(c3.weights, target.weights)


def test_placement_is_stationary_for_a_mixed_weight_c3_splice():
    arc = S.arc((0, 0, 0), 10., angle=.6)
    net = np.stack((arc.poles, .8*arc.poles + [0., 0., 7.]), axis=1)
    source = S.Surface(net, 2, 1).insert_knots(u=[.43])
    target = S.Surface(net[..., [2, 0, 1]] + [7., 3., -2.], 2, 1,
                       weights=np.repeat(arc.weights[:, None], 2, axis=1))
    kw = dict(u=(.25, .65), v=(.2, .75), continuity=3)
    placed = snapblend.place_target(source, target, **kw)
    old, new = snapblend._aligned(source, placed, **kw)
    whole, f = snapblend._splice(old, new, **kw)

    # Differentiate the actual edit energy for three translations and
    # three rotations. Use paired basis rows independent of the grid solve.
    u, wu = whole.quadrature("u")
    v, wv = whole.quadrature("v")
    uv = np.repeat(u, len(v)), np.tile(v, len(u))
    a, b = [np.linalg.norm(p[-1]-p[0], axis=1).mean() for p in (old.poles, old.poles.swapaxes(0, 1))]
    force, torque = np.zeros(3), np.zeros(3)
    for i, count in enumerate((1, 3, 3, 1)):
        j = 3-i
        op = whole.rows(*uv, i, j)
        delta = op @ whole.poles.reshape(-1, 3) - source.derivative(*uv, i, j, grid=False)
        residual = delta * (count*np.outer(wu, wv).reshape(-1, 1) / (a**i*b**j)**2)
        force += (op @ f.ravel()) @ residual
        arm = op @ (f[..., None]*new.poles).reshape(-1, 3)
        torque += np.cross(arm, residual).sum(0)
    np.testing.assert_allclose([force, torque], 0., atol=1.e-10)


def _check_band_stationarity(source, fair, u, v, order, freedom=1):
    # Check the global energy gradient using paired basis rows, without
    # support masks, shared grid derivatives or per-rectangle QR.
    old, _ = snapblend._aligned(source, fair, u, v, order)
    lengths = [np.linalg.norm(p[-1]-p[0], axis=1).mean() for p in (old.poles, old.poles.swapaxes(0, 1))]
    x, wx = fair.quadrature("u")
    y, wy = fair.quadrature("v")
    uv = np.repeat(x, len(y)), np.tile(y, len(x))
    net = fair.poles.reshape(-1, 3)
    gradient = np.zeros_like(net)
    for i, j, c in S._energy_terms("jerk", *lengths):
        op = fair.rows(*uv, i, j)
        residual = op @ net - source.derivative(*uv, i, j, grid=False)
        gradient += op.T @ (residual * (c*np.outer(wx, wy).reshape(-1, 1)))

    # Project onto every mode supported outside the exact core.
    A = snapblend._band_basis(fair.uknots, fair.udeg, u, order+1, freedom)
    B = snapblend._band_basis(fair.vknots, fair.vdeg, v, order+1, freedom)
    g = gradient.reshape(fair.poles.shape) / fair.weights[..., None]
    projected = A.T @ g.transpose(2, 0, 1) @ B
    edges = np.arange(-freedom, freedom)
    np.testing.assert_allclose(projected[:, edges, :], 0., atol=1.e-10)
    np.testing.assert_allclose(projected[:, :, edges], 0., atol=1.e-10)


def test_fair_band_reduces_edit_energy_with_fixed_frustum_core_and_rim_jets():
    radius, angle, height = 50., .5, 37.
    arc = S.arc((0, 0, 0), radius, angle=angle)
    net = np.stack((arc.poles, .85*arc.poles + [0., 0., height]), axis=1)
    target = S.Surface(net, 2, 1, weights=np.repeat(arc.weights[:, None], 2, axis=1))
    source = S.Surface(net + [.026, .018, .066], 2, 1).insert_knots(u=[.43])
    u, v = (.24, .68), (.27, .63)
    t = np.linspace(0., 1., 17)
    for order in (2, 3):
        kw = dict(u=u, v=v, continuity=order)
        plain, _, _ = snapblend.reblend(source, target, **kw, tolerance=.5)
        fair, patches, bound = snapblend.reblend(source, target, **kw, tolerance=.5, fair=True)
        x, wx = fair.quadrature("u")
        y, wy = fair.quadrature("v")

        def energy(s):
            # Measure the actual change from the original polynomial chart
            # using the base arc length and height of the frustum.
            total = 0.
            for i, j, c in S._energy_terms("jerk", radius*angle, height):
                delta = s.derivative(x, y, i, j) - source.derivative(x, y, i, j)
                total += c * (wx @ (delta**2).sum(axis=2) @ wy)
            return total

        assert energy(fair) < energy(plain)
        _check_band_stationarity(source, fair, u, v, order)
        hermite, ring, limit = snapblend.reblend(source, target, **kw, tolerance=.5, fair="hermite")
        assert hermite.udeg == hermite.vdeg == 2*order + 3
        assert energy(hermite) < energy(fair)
        _check_band_stationarity(source, hermite, u, v, order, freedom=2)
        core = target(np.linspace(*u, len(t)), np.linspace(*v, len(t)))
        for mode, result, faces, movement in ((True, fair, patches, bound), ("hermite", hermite, ring, limit)):
            assert np.linalg.norm(result(t, t)-source(t, t), axis=2).max() <= movement <= .5
            np.testing.assert_allclose(faces[1][1](t, t), core, atol=1.e-10, rtol=0)
            for a, b in (([0., 1.], t), (t, [0., 1.])):
                for i in range(order+1):
                    for j in range(order+1-i):
                        np.testing.assert_allclose(result.derivative(a, b, i, j),
                                                   source.derivative(a, b, i, j), atol=1.e-8, rtol=0)
            with np.testing.assert_raises_regex(ValueError, "movement tolerance"):
                snapblend.reblend(source, target, **kw, tolerance=.001, fair=mode)
    with np.testing.assert_raises_regex(ValueError, "expected fair"):
        snapblend.reblend(source, target, u=u, v=v, tolerance=.5, fair="unknown")


def test_band_solve_carries_partial_qr_across_strips():
    from unittest.mock import patch

    flat = snapblend.plane_target(_crown(), (0, 0, 5), (0, 0, 1))
    source = flat.with_poles(flat.poles * [50., 12.5, 1.])
    g = source.with_poles(source.poles + [0., 0., .08]).geom.Copy()
    g.IncreaseDegree(10, 10)
    target = S.Surface.from_geom(g)
    kw = dict(u=(.25, .65), v=(.2, .75), continuity=3, tolerance=.5, fair="hermite")
    expected, _, limit = snapblend.reblend(source, target, **kw)
    # The first strips have fewer equations than columns. Later strips
    # must include their rectangular R together with the new weighted rows.
    with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 1024):
        actual, _, bound = snapblend.reblend(source, target, **kw)
    np.testing.assert_allclose(actual.poles, expected.poles, atol=1.e-10, rtol=0)
    np.testing.assert_allclose(bound, limit, atol=1.e-10, rtol=0)


def test_peak_search_recovers_plane_between_opposite_crowns():
    crown = _crown()
    plane = snapblend.plane_target(crown, (0, 0, 5), (0, 0, 1))
    hollow = crown.with_poles(2*plane.poles - crown.poles)
    result = snapblend._peak_blend(crown, hollow, (.25, .75), (.25, .75))
    np.testing.assert_allclose(result.poles, plane.poles, atol=1.e-10, rtol=0)


def _height_peak(s, t):
    # Independent small-slope check on a shallow 100 x 50 height graph.
    return np.sqrt(sum(c*s.derivative(t, t, i, j)[..., 2]**2
                       for i, j, c in S._energy_terms("jerk", 100., 50.))).max()


def test_peak_band_reduces_local_rate_without_changing_degree_or_core():
    flat = snapblend.plane_target(_crown(), (0, 0, 5), (0, 0, 1))
    flat = flat.with_poles(flat.poles * [50., 12.5, 1.])
    target = flat.with_poles(flat.poles + [0., 0., .08]).geom.Copy()
    target.IncreaseDegree(11, 11)
    raised = S.Surface.from_geom(target)
    kw = dict(u=(.25, .65), v=(.2, .75), tolerance=.5)
    with np.testing.assert_raises_regex(ValueError, "continuity=3"):
        snapblend.reblend(flat, raised, fair="peak", **kw)
    with np.testing.assert_raises_regex(ValueError, 'fair="polish" needs continuity=3'):
        snapblend.reblend(flat, raised, fair="polish", **kw)
    kw["continuity"] = 3
    ref, _, _ = snapblend.reblend(flat, raised, fair="hermite", **kw)
    new, patches, bound = snapblend.reblend(flat, raised, fair="peak", **kw)
    # No spare control rows beyond the ordinary peak fit at degree 11.
    unchanged, _, _ = snapblend.reblend(flat, raised, fair="refined", **kw)
    np.testing.assert_array_equal(unchanged.poles, new.poles)
    polished, _, _ = snapblend.reblend(flat, raised, fair="polish", **kw)
    np.testing.assert_array_equal(polished.poles, new.poles)
    assert (new.udeg, new.vdeg) == (ref.udeg, ref.vdeg)
    t = np.linspace(0., 1., 113)
    assert np.linalg.norm(new(t, t)-flat(t, t), axis=2).max() <= bound <= kw["tolerance"]
    np.testing.assert_allclose(patches[1][1](t, t)[..., 2], 5.08, atol=1.e-10, rtol=0)

    assert _height_peak(new, t) < _height_peak(ref, t)
    # Extra knots split quadrature without restarting the endpoint weight.
    refined = raised.insert_knots(u=[.08, .08, .5, .9], v=[.12, .85, .85])
    other, _, _ = snapblend.reblend(flat, refined, fair="peak", **kw)
    np.testing.assert_allclose(other(t, t), new(t, t), atol=1.e-10, rtol=0)
    with np.testing.assert_raises_regex(ValueError, "movement tolerance"):
        snapblend.reblend(flat, raised, fair="peak", **dict(kw, tolerance=.001))


def test_refined_peak_uses_spare_band_rows_and_respects_movement_limit():
    crown = _crown()
    source = crown.with_poles(crown.poles * [50., 12.5, 1.])
    g = snapblend.plane_target(source, (0, 0, 5), (0, 0, 1)).geom.Copy()
    g.IncreaseDegree(13, 14)
    target = S.Surface.from_geom(g)
    kw = dict(u=(.25, .65), v=(.2, .75), continuity=3)
    ref, _, limit = snapblend.reblend(source, target, fair="peak", tolerance=.5, **kw)
    fine, faces, bound = snapblend.reblend(source, target, fair="refined", tolerance=.5, **kw)
    t = np.linspace(0., 1., 161)

    assert _height_peak(fine, t) < _height_peak(ref, t)
    assert np.linalg.norm(fine(t, t)-source(t, t), axis=2).max() <= bound <= .5
    np.testing.assert_allclose(faces[1][1](t, t)[..., 2], 5., atol=1e-10, rtol=0)
    for a, b in (([0., 1.], t), (t, [0., 1.])):
        for i in range(4):
            np.testing.assert_allclose(fine.derivative(a, b, i, 3-i),
                                       ref.derivative(a, b, i, 3-i), atol=1.e-8, rtol=0)
    # The finer solution has a wider control hull. Recheck the original
    # peak fit under a tighter limit and reject if neither fits.
    assert limit < bound
    other, _, actual = snapblend.reblend(source, target, fair="refined", tolerance=(limit+bound)/2, **kw)
    np.testing.assert_array_equal(other.poles, ref.poles)
    assert actual == limit
    with np.testing.assert_raises_regex(ValueError, "movement tolerance"):
        snapblend.reblend(source, target, fair="refined", tolerance=.001, **kw)


def test_peak_grid_preserves_sample_and_channel_order():
    from loadpath.fairfit import _DERIVS

    poles = _crown().poles
    s = S.Surface(poles, weights=1. + .03*poles[..., 0]*poles[..., 1]).insert_knots(v=[.6])
    x, y = np.array([.13, .79]), np.array([.21, .48, .77])
    U, V = [{d: s._basis(axis, t, d) for d in range(4)} for axis, t in (("u", x), ("v", y))]
    # The minimax solve uses one field. Its line search packs a second
    # field alongside it and indexes the result by flattened grid site.
    change = s.poles[..., ::-1] * [.1, -.2, .3]
    single = snapblend._peak_jets(s, U, V, s.poles)
    pair = snapblend._peak_jets(s, U, V, np.dstack((s.poles, change)))
    np.testing.assert_array_equal(single, pair[..., :3])
    # The tensor kernel consumes one contiguous sample grid per
    # coordinate, including when a strip has only one row.
    A = {k: a[:1] for k, a in U.items()}
    for surface in (s, S.Surface(s.poles, vknots=s.vknots)):
        with np.errstate(all="raise"):
            actual = snapblend._peak_jets(surface, A, V, surface.poles)
            separate = surface._partials(A, V, order=3, include_lower=True)
        assert actual[:, 0].flags.f_contiguous
        for k, ij in enumerate(_DERIVS):
            np.testing.assert_array_equal(actual[:, k], separate[ij][0])
    for field, surface in ((single, s), (pair[..., 3:], s.with_poles(change))):
        for k, (i, j) in enumerate(_DERIVS):
            expected = surface.derivative(x, y, i, j).reshape(-1, 3)
            np.testing.assert_allclose(field[:, k], expected, atol=1.e-11)


def test_peak_tables_distinguish_knots_and_sample_sites():
    # Identical dimensions and breaks, but the double knot moves.
    for inserted in ([.3, .3, .6], [.3, .6, .6]):
        s = _crown().insert_knots(u=inserted)
        for cuts in ((0., .2, .8, 1.), (0., .25, .8, 1.)):
            with np.errstate(all="warn", under="ignore"):
                a = snapblend._peak_basis(s, "u", cuts)
                b = snapblend._peak_basis(s, "u", cuts)
            with np.errstate(all="raise"):
                fresh = snapblend._peak_basis(s, "u", cuts)
            t = np.r_[np.linspace(cuts[:-1], cuts[1:], 2*s.udeg, endpoint=False).T.ravel(), 1.]
            for d in range(4):
                assert a[d] is b[d] and not a[d].flags.writeable
                assert fresh[d] is not a[d]
                np.testing.assert_array_equal(a[d], fresh[d])
                np.testing.assert_array_equal(a[d], s._basis("u", t, d))


def test_peak_rate_partials_match_separate_complex_steps():
    from unittest.mock import patch

    # Keep the single-site reduction and a short final block of components.
    samples = np.random.default_rng(56).normal(size=(7, 9, 3))
    for jets in (samples[:1], samples[::-2]):
        expected = np.empty_like(jets)
        for j, k in np.ndindex(jets.shape[1:]):
            perturbed = jets.astype(complex)
            perturbed[:, j, k] += 1.e-30j
            expected[:, j, k] = snapblend._rates(perturbed).imag / 1.e-30
        np.testing.assert_array_equal(snapblend._rate_partials(jets), expected)
        with patch.object(S, "_BASIS_CACHE_MAX_ENTRY", 4*perturbed.nbytes):
            np.testing.assert_array_equal(snapblend._rate_partials(jets), expected)


def test_peak_gradients_follow_a_rational_correction():
    from loadpath.fairfit import _DERIVS

    # Check paired samples on a skew chart with a repeated knot.
    s = _crown()
    poles = s.poles.copy()
    poles[..., 0] += .2*poles[..., 1]
    weights = 1. + .03*poles[..., 0]*poles[..., 1]
    s = S.Surface(poles, weights=weights).insert_knots(u=[.4, .4])
    x, y = np.array([.22, .57, .71]), np.array([.79, .35, .58])
    U, V = [{d: s._basis(axis, t, d) for d in range(4)} for axis, t in (("u", x), ("v", y))]

    def jets(surface):
        return np.stack([surface.derivative(x, y, i, j, grid=False) for i, j in _DERIVS], axis=1)

    modes = np.random.default_rng(17).normal(size=(*s.poles.shape[:2], 2))
    direction = np.array([[.2, -.1, .3], [-.15, .5, .2]])
    sparse = np.zeros_like(modes)
    sparse[1:3, 1, 0] = [1., -.5]
    sparse[-2, 2, 1] = 1.
    for net in (modes, sparse[..., ::-1]):
        grad = snapblend._peak_gradients(s, net, jets(s), U, V)
        h = 1.e-6
        step = h*(net @ direction)
        a, b = [snapblend._rates(jets(s.with_poles(s.poles + sign*step))) for sign in (1., -1.)]
        np.testing.assert_allclose(np.einsum("ijk,jk->i", grad, direction), (a-b)/(2*h), rtol=1.e-6)

    # A bad derivative outside both mode supports must still invalidate
    # this site, even though all its products are with zero.
    bad = dict(U)
    bad[3] = U[3].copy()
    bad[3][0, 0] = np.nan
    grad = snapblend._peak_gradients(s, sparse, jets(s), bad, V)
    assert np.isnan(grad[0]).all() and np.isfinite(grad[1:]).all()


def test_band_rank_certifies_only_well_separated_modes():
    from unittest.mock import patch

    R = np.asfortranarray([[2., -1., 3.], [0., 4., .5], [0., 0., -2.]])
    original = R.copy()
    with patch.object(np.linalg, "matrix_rank", wraps=np.linalg.matrix_rank) as svd:
        assert snapblend._full_band_rank(R)
        svd.assert_not_called()
        np.testing.assert_array_equal(R, original)

        # The last mode can be dependent despite a nonzero diagonal.
        # Defer both sides of the numerical cutoff to the original SVD.
        for scale, full in ((0., False), (1., False), (100., True)):
            R[-1, -1] = scale * np.finfo(float).eps
            assert snapblend._full_band_rank(R) == full
        assert svd.call_count == 3

    # A small candidate inverse alone is insufficient. Its residual
    # must expose a bad factorization even if LAPACK reports success.
    R[-1, -1] = 0.
    with patch("scipy.linalg.lapack.dtrtri", return_value=(np.eye(3), 0)):
        assert not snapblend._full_band_rank(R)


def test_balanced_step_improves_chart_and_join_peaks_and_can_fall_back():
    flat = snapblend.plane_target(_crown(), (0, 0, 5), (0, 0, 1))
    flat = flat.with_poles(flat.poles * [50., 12.5, 1.])
    g = flat.with_poles(flat.poles + [0., 0., .08]).geom.Copy()
    g.IncreaseDegree(15, 15)
    target = S.Surface.from_geom(g)
    u, v = (.25, .65), (.2, .75)
    with np.testing.assert_raises_regex(ValueError, "continuity=3"):
        snapblend.reblend(flat, target, u=u, v=v, tolerance=.5, fair="balanced")
    kw = dict(u=u, v=v, continuity=3)
    ref, _, limit = snapblend.reblend(flat, target, **kw, tolerance=.5, fair="refined")
    new, faces, bound = snapblend.reblend(flat, target, **kw, tolerance=.5, fair="balanced")
    t = np.linspace(0., 1., 161)

    def peaks(s):
        # Independent third derivatives in physical coordinates on the shallow graph.
        def rate(x, y):
            return np.sqrt(sum(c*s.derivative(x, y, i, j)[..., 2]**2
                               for i, j, c in S._energy_terms("jerk", 100., 50.))).max()
        return np.array([rate(t, t), max(rate(u, t), rate(t, v))])

    assert np.all(peaks(new) < peaks(ref))
    np.testing.assert_allclose(faces[1][1](t, t)[..., 2], 5.08, atol=1.e-10, rtol=0)
    for axis in (0, 1):
        np.testing.assert_array_equal(new.poles.swapaxes(0, axis)[np.r_[:4, -4:0]],
                                      ref.poles.swapaxes(0, axis)[np.r_[:4, -4:0]])
    assert limit < bound <= .5
    other, _, actual = snapblend.reblend(flat, target, **kw, tolerance=(limit+bound)/2, fair="balanced")
    np.testing.assert_array_equal(other.poles, ref.poles)
    assert actual == limit

    # Both chord lengths are positive, but collinear tangents leave no
    # normal for the curvature correction. Keep the input to that step.
    poles = np.zeros_like(ref.poles)
    poles[..., 0] = ref.poles[..., 0] + ref.poles[..., 1]
    singular = ref.with_poles(poles)
    with np.errstate(invalid="ignore", divide="ignore"):
        assert snapblend._balanced_band(singular, u, v) is singular


def test_local_can_recover_an_over_budget_cylinder():
    arc = S.arc((0, 0, 0), 50., angle=.51)
    p = np.stack((arc.poles, arc.poles + [0., 0., 32.]), axis=1)
    source = S.Surface(p + [.026, .018, .066], 2, 1)
    cylinder = S.Surface(p, 2, 1, weights=np.repeat(arc.weights[:, None], 2, axis=1))
    g = cylinder.geom.Copy()
    g.IncreaseDegree(13, 13)
    u, v = (.34, .70), (.29, .67)
    kw = dict(u=u, v=v, continuity=3)
    target = snapblend.place_target(source, S.Surface.from_geom(g), **kw)

    # Near the left transition, even the Balanced fit misses this budget.
    limit = .090009
    balanced, _, _ = snapblend.reblend(source, target, **kw, tolerance=.5, fair="balanced")
    x, y = [.2784], [.655]
    assert np.linalg.norm(balanced(x, y) - source(x, y)) > limit
    with np.testing.assert_raises_regex(ValueError, "movement tolerance"):
        snapblend.reblend(source, target, **kw, tolerance=limit, fair="balanced")
    new, faces, bound = snapblend.reblend(source, target, **kw, tolerance=limit, fair="local")
    t = np.linspace(0., 1., 97)
    assert np.linalg.norm(new(t, t) - source(t, t), axis=2).max() <= bound <= limit
    np.testing.assert_allclose(faces[1][1](t, t), target(np.linspace(*u, 97), np.linspace(*v, 97)),
                               atol=1.e-10, rtol=0)


def test_local_shortens_a_step_to_preserve_the_movement_bound():
    saddle = S.Surface([[[x, y, .2*(x/50.)*(y/25.)] for y in (-25., 25.)]
                        for x in (-50., 50.)], 1, 1)
    g = snapblend.plane_target(saddle, (0, 0, 0), (0, 0, 1)).geom.Copy()
    g.IncreaseDegree(16, 16)
    target = S.Surface.from_geom(g)
    kw = dict(u=(.375, .625), v=(.375, .625), continuity=3)
    start, _, low = snapblend.reblend(saddle, target, **kw, tolerance=.5, fair="balanced")
    full, _, high = snapblend.reblend(saddle, target, **kw, tolerance=.5, fair="local")
    # Enough room for a half step but not the full Local correction.
    limit = (low + 2*high)/3
    fit, _, bound = snapblend.reblend(saddle, target, **kw, tolerance=limit, fair="local")
    assert low < bound <= limit < high
    np.testing.assert_allclose(fit.poles, (start.poles + full.poles)/2, atol=1.e-10, rtol=0)

    # Now even half is over budget. Recover the midpoint between a
    # quarter and a half while retaining the same core and rim.
    tighter = low + 7*(high - low)/16
    shorter, _, actual = snapblend.reblend(saddle, target, **kw, tolerance=tighter, fair="local")
    assert low < actual <= tighter < bound
    np.testing.assert_allclose(shorter.poles, start.poles + 3*(full.poles - start.poles)/8,
                               atol=1.e-10, rtol=0)


def test_local_step_reduces_each_transition_and_free_join_peak():
    crown = _crown()
    source = crown.with_poles(crown.poles * [50., 12.5, 1.])
    flat = snapblend.plane_target(source, (0, 0, 5), (0, 0, 1))
    g = flat.geom.Copy()
    g.IncreaseDegree(15, 15)
    target = S.Surface.from_geom(g)
    u, v = (.25, .65), (.2, .75)
    with np.testing.assert_raises_regex(ValueError, "continuity=3"):
        snapblend.reblend(source, target, u=u, v=v, tolerance=.5, fair="local")
    kw = dict(u=u, v=v, continuity=3, tolerance=.5)
    ref, _, _ = snapblend.reblend(source, target, **kw, fair="balanced")
    new, faces, bound = snapblend.reblend(source, target, **kw, fair="local")

    # Independent samples on the split faces of this shallow graph.
    # Scale z derivatives to physical lengths, including on the shared edges.
    def peaks(s):
        t = np.linspace(0., 1., 98)
        result = []
        for i, (a, b) in enumerate(zip((0., *u), (*u, 1.))):
            for j, (c, d) in enumerate(zip((0., *v), (*v, 1.))):
                if i == j == 1:
                    continue
                x, y = a+(b-a)*t, c+(d-c)*t
                q = sum(w*s.derivative(x, y, m, n)[..., 2]**2
                        for m, n, w in S._energy_terms("jerk", 100., 50.))
                result.append(q.max())
                if i == 1:
                    result.extend((q[0].max(), q[-1].max()))
                if j == 1:
                    result.extend((q[:, 0].max(), q[:, -1].max()))
        return np.array(result)

    local_peaks = peaks(new)
    assert np.all(local_peaks < peaks(ref))
    assert bound <= .5
    np.testing.assert_allclose(faces[1][1].poles[..., 2], 5., atol=1.e-10, rtol=0)
    for axis in (0, 1):
        np.testing.assert_array_equal(new.poles.swapaxes(0, axis)[np.r_[:4, -4:0]],
                                      ref.poles.swapaxes(0, axis)[np.r_[:4, -4:0]])

    # With room for two full interior jets, another regional solve
    # improves the same sixteen peaks without enlarging the bound.
    polished, parts, limit = snapblend.reblend(source, target, **kw, fair="polish")
    assert np.all(peaks(polished) < local_peaks)
    assert limit <= bound
    assert np.linalg.norm(polished.poles - new.poles, axis=2).max() <= kw["tolerance"]
    np.testing.assert_array_equal(parts[1][1].poles, faces[1][1].poles)
    for axis in (0, 1):
        np.testing.assert_array_equal(polished.poles.swapaxes(0, axis)[np.r_[:4, -4:0]],
                                      new.poles.swapaxes(0, axis)[np.r_[:4, -4:0]])


def _check_polish_retry(width, height, u, v, *, chart_limited):
    from unittest.mock import patch

    crown = _crown()
    source = crown.with_poles(crown.poles * [width/2, height/4, 1.])
    flat = snapblend.plane_target(source, (0, 0, 5), (0, 0, 1)).geom.Copy()
    flat.IncreaseDegree(15, 15)
    target = S.Surface.from_geom(flat)
    kw = dict(u=u, v=v, continuity=3, tolerance=.5)
    propose = snapblend._balanced_proposal
    with (patch.object(snapblend, "_balanced_proposal", wraps=propose) as calls,
          patch.object(snapblend, "_check_band", wraps=snapblend._check_band) as checks):
        result, parts, bound = snapblend.reblend(source, target, **kw, fair="polish")
    # Balanced, Local, then two searches sharing the same Polish factor.
    assert calls.call_count == 4
    local, _, _, (_, factor, _), _ = calls.call_args_list[-2].args
    accepted, _, _, (_, reused, _), _, missed = calls.call_args_list[-1].args
    assert reused is factor and missed.any()
    # Distinguish a peak that limits the line search from a later guard
    # shortening the selected step.
    start, trial = checks.call_args_list[-2].args[:2]
    assert start is local
    assert (accepted is trial) == chart_limited
    assert accepted is not local and bound <= kw["tolerance"]
    assert np.linalg.norm(result.poles - local.poles, axis=2).max() <= kw["tolerance"]
    np.testing.assert_allclose(parts[1][1].poles[..., 2], 5., atol=1.e-10, rtol=0)

    # Independent third derivatives on the shallow graph.
    t = np.linspace(0., 1., 161)

    def peaks(s):
        def rate(x, y):
            return sum(c*s.derivative(x, y, i, j)[..., 2]**2
                       for i, j, c in S._energy_terms("jerk", width, height)).max()
        return np.array([rate(t, t), rate(u, t), rate(t, v)])

    assert np.all(peaks(result) < peaks(accepted))
    origin = accepted.poles.mean(axis=(0, 1))
    assert np.all(snapblend._region_peaks(result, u, v, origin)
                  < snapblend._region_peaks(accepted, u, v, origin))


def test_polish_recovers_peaks_after_shortening_the_chart_step():
    _check_polish_retry(160., 120., (.25, .65), (.2, .75), chart_limited=False)


def test_polish_relinearises_a_peak_limiting_the_chart_search():
    _check_polish_retry(50., 60., (.375, .625), (.375, .625), chart_limited=True)


def test_projecting_a_complete_deck_retains_one_closed_step_solid():
    from OCP.BRep import BRep_Tool
    from OCP.Geom import Geom_Plane

    corners = np.array([[-1, -2], [1, -2], [1, 2], [-1, 2]], float)
    wall = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        rows = [[[*xy, z] for xy in (a*r, b*r)] for r, z in ((2, 0), (2, 5), (1.5, 5), (1, 5))]
        wall.append(S.Surface(rows, 3, 1))
    base = np.column_stack((2*corners, np.zeros(4)))[[0, 1, 3, 2]].reshape(2, 2, 3)
    body = S.sew_solid([_crown(), S.Surface(base, 1, 1), *wall])
    with np.testing.assert_raises(ValueError):
        snapblend.snap_deck(body, (0, 0, 1), tolerance=.01)
    # A flat-ended vertical wall has an intentional 90 degree rim.
    sharp = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        sharp.append(S.Surface([[[*a, z], [*b, z]] for z in (0, 5)], 1, 1))
    cap = S.sew_solid([_crown(), S.Surface(base / 2, 1, 1), *sharp])
    with np.testing.assert_raises_regex(ValueError, "design crease"):
        snapblend.snap_deck(cap, (0, 0, 1), tolerance=.2)
    new, stats = snapblend.snap_deck(body, (0, 0, 1), tolerance=.2)
    assert len(stats["deck"]) == 1 and len(stats["neighbours"]) == 4
    with tempfile.TemporaryDirectory() as root:
        out = str(Path(root)/"deck.step")
        step.write_step(new, out, verify=True, decimals=None)
        model = stepedit.Model.read(out)
    assert model.solids == 1 and not model.open and step.shape_valid(model.shape)
    plane, = [i for i, f in enumerate(model.faces) if isinstance(BRep_Tool.Surface_s(f), Geom_Plane)]
    edges = [e for e in classa.edge_metrics(model.shape)[0] if plane in e["faces"]]
    assert len(edges) == 4
    for metric in ("G0", "G1", "G2"):
        assert max(e[metric] for e in edges) < 1e-8


if __name__ == "__main__":
    test_exact_centre_and_unchanged_outer_jets()
    test_rational_cylinder_and_polynomial_source()
    test_c3_splice_keeps_rim_jets_and_matches_curvature_rates_after_step()
    test_c3_rejects_a_c2_cut_and_keeps_the_movement_limit()
    test_c3_translation_spreads_across_the_band_independent_of_degree_and_knots()
    test_c3_blend_is_invariant_to_rational_weight_scale()
    test_rigid_placement_recovers_a_displaced_arc_without_changing_its_radius()
    test_placement_is_stationary_for_a_mixed_weight_c3_splice()
    test_fair_band_reduces_edit_energy_with_fixed_frustum_core_and_rim_jets()
    test_band_solve_carries_partial_qr_across_strips()
    test_peak_search_recovers_plane_between_opposite_crowns()
    test_peak_band_reduces_local_rate_without_changing_degree_or_core()
    test_refined_peak_uses_spare_band_rows_and_respects_movement_limit()
    test_peak_grid_preserves_sample_and_channel_order()
    test_peak_tables_distinguish_knots_and_sample_sites()
    test_peak_rate_partials_match_separate_complex_steps()
    test_peak_gradients_follow_a_rational_correction()
    test_band_rank_certifies_only_well_separated_modes()
    test_balanced_step_improves_chart_and_join_peaks_and_can_fall_back()
    test_local_can_recover_an_over_budget_cylinder()
    test_local_shortens_a_step_to_preserve_the_movement_bound()
    test_local_step_reduces_each_transition_and_free_join_peak()
    test_polish_recovers_peaks_after_shortening_the_chart_step()
    test_polish_relinearises_a_peak_limiting_the_chart_search()
    test_projecting_a_complete_deck_retains_one_closed_step_solid()
    print("snap reblend tests passed")
