"""Reflection-line fitting with analytic checks on a cubic, a bent sheet and a cage."""
import numpy as np

from loadpath import fairfit as ff, reflection as hf, subd
from loadpath.surfacing import Surface


def test_intrinsic_field_matches_reflected_phase_in_skew_coordinates():
    # z has zero slope at (0,0), so ordinary x,y derivatives are covariant
    # there. Feed a skew, non-unit parametrisation into the field evaluator.
    D = np.array([[3., 0., 0.], [-1., 2., 0.], [0., 0., 0.], [0., 0., 0.],
                  [0., 0., 0.], [0., 0., 0.], [0., 0., 0.], [0., 0., 0.], [0., 0., 0.]])
    B = np.array([[.3, .1], [.1, -.2]])
    T = np.array([.7, -.6, .15, .12])[[0, 1, 1, 2, 1, 2, 2, 3]].reshape(2, 2, 2)
    u, v = D[:2, :2]
    D[2:5, 2] = [a @ B @ b for a, b in [(u, u), (u, v), (v, v)]]
    D[5:, 2] = [np.einsum("ijk,i,j,k", T, a, b, c)
                for a, b, c in [(u, u, u), (u, u, v), (u, v, v), (v, v, v)]]
    field = hf._Field.__new__(hf._Field)
    field.views = hf._views([([.2, -.4, 1.], [.3, .8, -.1])])
    view, side, up = field.views[0]
    H, A, area = field.field(D[None])
    np.testing.assert_allclose(area, 6.)

    def ray(x, y):
        p = np.array([x, y])
        d = B @ p + .5*np.einsum("ijk,j,k->i", T, p, p)
        n = hf._unit(np.r_[-d, 1.])
        r = view - 2*(n @ view)*n
        return r @ side, r @ up

    def phase(x, y):
        a, b = ray(x, y)
        return np.arctan2(b, a)

    step = 1.e-4
    q = np.sum(np.square(ray(0., 0.)))
    z = phase(0, 0)
    xx = (phase(step, 0) - 2*z + phase(-step, 0)) / step**2
    yy = (phase(0, step) - 2*z + phase(0, -step)) / step**2
    xy = (phase(step, step) - phase(-step, step) - phase(step, -step) + phase(-step, -step)) / (4*step**2)
    np.testing.assert_allclose(H[0, 0], q*q*np.array([[xx, xy], [xy, yy]]), atol=1.e-7)
    np.testing.assert_allclose(A[0, 0], q*np.array([phase(step, 0)-phase(-step, 0),
                                                   phase(0, step)-phase(0, -step)])/(2*step), atol=1.e-7)
    # The phase is undefined at the pole of an angular chart, yet its
    # weighted variation has a finite zero limit.
    field.views = hf._views([([0., 0., 1.], [0., 0., 1.])])
    assert not field.field(D[None])[0].any()


def _graph():
    x, y = np.mgrid[-20:20:6j, -20:20:6j]
    return Surface(np.stack((x, y, .01*x*x + .02*x*y + .15*np.sin(x/3)), axis=2), 5, 5)


def test_panel_chain_rule_and_direction_spacing_split():
    panel = _graph()
    views = [([.1, .2, 1.], [1., 0., 0.])]
    X = hf._PanelField(panel, views)
    C = panel.poles.reshape(-1, 3)
    delta = np.random.default_rng(5).normal(size=C.shape)
    r, J = X.linearise(C, None)
    h = 1.e-5
    difference = (X.energy(C+h*delta) - X.energy(C-h*delta)) / (2*h)
    np.testing.assert_allclose(2*r @ (J @ ff._v(delta)), difference, rtol=1.e-6)
    stats = hf.measure_panel(panel, views=views)
    assert stats["directionRms"] > 0 and stats["spacingRms"] > 0
    np.testing.assert_allclose(stats["fieldRms"]**2, stats["directionRms"]**2 + stats["spacingRms"]**2)
    np.testing.assert_allclose(stats["energy"], r @ r)


def _with_opening(panel):
    from loadpath.surfacing import trim_panel

    triangles = []
    for i, j in np.ndindex(3, 3):
        if (i, j) != (1, 1):
            k = 4*i + j
            triangles.extend([(k, k+4, k+1), (k+4, k+5, k+1)])
    return trim_panel(panel, np.array(triangles))


def test_measure_face_excludes_a_trimmed_opening():
    a, b = np.mgrid[:4, :4]
    panel = Surface(np.stack((a, b, a*0.), axis=2))
    panel.sample_uv = panel.poles[:, :, :2].reshape(-1, 2)/3.
    face = _with_opening(panel)
    stats = hf.measure_face(face, views=[([0., 0., 1.], [1., 0., 0.])], grid=6)
    assert stats["samples"] == 32
    np.testing.assert_allclose(stats["area"], 8.)
    assert stats["fieldRms"] < 1.e-12


def test_measure_face_reuses_trim_runs_without_losing_boundary_samples():
    from unittest.mock import patch
    from loadpath import classa

    # All four sides of the offset opening pass through cell centres.
    # OCCT keeps those points, leaving 4 x 9 strictly inside the hole.
    panel = _graph()
    u, v = np.meshgrid([0., .125, .375, 1.], [0., .375, .875, 1.], indexing="ij")
    panel.sample_uv = np.column_stack((u.ravel(), v.ravel()))
    face = _with_opening(panel)
    views = [([.1, .2, 1.], [1., 0., 0.])]
    with patch.object(classa, "_inside", wraps=classa._inside) as query:
        actual = hf.measure_face(face, views=views, grid=20)
    assert sum(len(call.args[1]) for call in query.call_args_list) < 20**2
    assert actual["samples"] == 20**2 - 4*9
    with patch.object(classa, "_spline_inside", side_effect=lambda f, uv, u, v: classa._inside(f, uv)):
        assert actual == hf.measure_face(face, views=views, grid=20)


def test_measure_face_classifies_a_periodic_tube_pointwise():
    from unittest.mock import patch
    from loadpath import classa

    angle = np.linspace(0, 2*np.pi, 8, endpoint=False)
    poles = [[[2*np.cos(t), np.sin(t), z] for z in (0., 1.)] for t in angle]
    face = Surface(poles, vdeg=1, uperiodic=True).face()
    with patch.object(classa, "_spline_inside") as runs:
        stats = hf.measure_face(face, views=[([1., 0., 0.], [0., 0., 1.])], grid=12)
    runs.assert_not_called()
    assert stats["samples"] == 12**2


def test_step_direction_resolution_is_independent_of_uv_units():
    # At the origin of z = 1e-4*x*y² + b*x², A = (4b, 0) and
    # H_yy = 4e-4. Test either side of the phase resolution limit.
    x, y = np.mgrid[-20:20:3j, -20:20:3j]
    views = [([0., 0., 1.], [0., 1., 0.])]
    for b, scale in [(1e-9, 16.), (1e-11, 1/16)]:
        z = 1e-4*x*(2*y*y-400) + b*(2*x*x-400)
        panel = Surface(np.stack((x, y, z), axis=2), 2, 2)
        # Powers of two preserve the physical sample sites exactly.
        scaled = panel.with_poles(panel.poles)
        scaled.geom.SetUKnot(2, scale**2)
        scaled.geom.SetVKnot(2, scale)
        for n in (3, 67):  # Small grid and local spline support with JIT.
            expected = hf.measure_face(panel.face(), views=views, grid=n)
            assert hf.measure_face(scaled.face(), views=views, grid=n) == expected
        field = hf._StepField(scaled.face(), views, 3)
        live, _, _ = field.split(*field.field(field.D))
        assert live[4, 0] == (4*b*40 > np.sqrt(np.finfo(float).eps))


def test_step_view_blocks_keep_the_dense_reduction_across_a_hole():
    from unittest.mock import patch
    from loadpath import surfacing

    panel = _graph()
    u, v = np.meshgrid([0., .125, .375, 1.], [0., .375, .875, 1.], indexing="ij")
    panel.sample_uv = np.column_stack((u.ravel(), v.ravel()))
    face = _with_opening(panel)
    views = [(a, b) for a in np.eye(3) for b in np.eye(3) if not a @ b]
    # Repeated views still have their full weight. The oblique view
    # shares a light axis and takes the reduction past eight terms.
    views += [views[0], views[1], ([.1, .2, 1.], [1., 0., 0.])]
    field = hf._StepField(face, views, 20)
    dense = hf._Field.__new__(hf._Field)
    dense.w, dense.views, dense.derivs = field.w, field.views, field.derivs
    expected = dict(dense.metrics(None), samples=364)
    with patch.object(surfacing, "_probe_block_size", return_value=64), \
            patch.object(field, "field", wraps=field.field) as evaluate:
        assert field.metrics(None) == dense.metrics(None)
        assert [len(call.args[0]) for call in evaluate.call_args_list] == [64]*5 + [44]
        assert hf.measure_face(face, views=iter(views), grid=20) == expected


def test_step_field_keeps_paired_sums_at_a_collapsed_tangent():
    from unittest.mock import patch
    from loadpath import surfacing

    # At v=.5 the cubic has zero derivative. A fused V product can
    # leave a tiny positive area and report a perfectly flat field.
    x, y = np.meshgrid([0., 1.], [0., .1, 0., .1], indexing="ij")
    face = Surface(np.stack((x, y, x*0), axis=2), 1, 3).face()
    views = [([0., 0., 1.], [1., 0., 0.])]
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 0), np.errstate(invalid="ignore", divide="ignore"):
        field = hf._StepField(face, views, 3)
        assert not field.D[1::3, 1].any()
        with np.testing.assert_raises_regex(ValueError, "undefined reflection field"):
            hf.measure_face(face, views=views, grid=3)


def test_view_energies_match_full_fields_and_keep_complex_steps():
    rng = np.random.default_rng(154)
    views = list(rng.normal(size=(18, 2, 3)))
    panel = _graph()
    field = hf._PanelField(panel, views)
    single = hf._Field.__new__(hf._Field)
    D = field.derivs(panel.poles.reshape(-1, 3))
    shifted = D + 1e-20j*rng.normal(size=D.shape)
    for frames in (views[:1], views, views[:5] + views[:4]):
        field.views = hf._views(frames)
        H, A, da = field.field(D)
        live, d, direction = field.split(H, A, da)
        total, turn, area = field.field(D, energies=True)
        np.testing.assert_array_equal(area, da)
        np.testing.assert_array_equal(total, (H**2).sum(axis=(2, 3)))
        np.testing.assert_array_equal(turn, np.sum(direction**2, axis=2)*live)
        spacing = np.einsum("pvij,pvj->pvi", H, d)
        expected = np.where(live, (spacing**2).sum(axis=2), total)
        np.testing.assert_array_equal(field._sample_metrics(D)[1][:, 2], expected.mean(1))

        # Jacobians need all components, including both mixed entries.
        H, A, _ = field.field(shifted)
        assert H.imag.any() and A.imag.any()
        for i, frame in enumerate(field.views):
            single.views = [frame]
            h, a, _ = single.field(shifted)
            np.testing.assert_array_equal(H[:, i], h[:, 0])
            np.testing.assert_array_equal(A[:, i], a[:, 0])


def test_spacing_energy_resolves_weak_spacing_changes_and_pure_turns():
    field = hf._Field.__new__(hf._Field)
    field.views = hf._views([([0., 0., 1.], [0., 1., 0.])])
    # At a horizontal graph origin A is twice (z_xx, z_xy) and H
    # is twice the Hessian of z_x. A tiny spacing signal can disappear
    # in |H|² - turn, or roundoff can invent one on a pure turn.
    D = np.zeros((5, 9, 3))
    D[:, 0, 0] = D[:, 1, 1] = D[:, 7, 2] = 1.
    D[:2, 2, 2] = 1.
    D[0, 5, 2] = 1.e-9
    D[1, [3, 5, 6], 2] = [9., 81., -9.]
    limit = np.sqrt(np.finfo(float).eps)/2
    D[3:, 2, 2] = [limit, np.nextafter(limit, np.inf)]
    _, values = field._sample_metrics(D)
    np.testing.assert_allclose(values[0, 2], 4.e-18, atol=0.)
    # H annihilates (1, 9). A fictitious signal above this threshold
    # would activate the balanced objective in _solve.
    assert values[1, 2] <= np.finfo(float).eps*values[1, 0]
    # A stationary point and a direction exactly at the resolution
    # limit assign the full Hessian to spacing. One ulp higher it turns.
    np.testing.assert_array_equal(values[2:], [[4., 0., 4.], [4., 0., 4.], [4., 4., 0.]])
    field._local_grid = True
    np.testing.assert_array_equal(field._sample_metrics(D)[1], values)


def test_step_light_kernel_matches_each_numpy_projection():
    from unittest.mock import patch
    from loadpath import surfacing

    views = list(np.random.default_rng(157).normal(size=(5, 2, 3)))
    views += [views[0], views[2], ([0., 0., 1.], [0., 0., 1.])]
    with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 0):
        field = hf._StepField(_graph().face(), views, 13)
    D = field.D
    # Include a pole of the angular chart alongside regular curved sites.
    D[0, :2] = np.eye(3)[:2]
    spacing = np.empty((len(D), len(views)))
    with patch.object(hf, "_energy_kernel", return_value=None):
        expected = field.field(D, energies=True, spacing=spacing)
    actual = np.full_like(spacing, np.nan)
    with patch.object(hf._Field, "_length", wraps=hf._Field._length) as reference:
        measured = field.field(D, energies=True, spacing=actual)
        if hf._energy_kernel() is not None:
            reference.assert_not_called()
    for a, b in zip(measured, expected):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(actual, spacing)


def test_step_light_kernel_keeps_numpy_diagnostics_on_inactive_directions():
    field = hf._Field.__new__(hf._Field)
    field._local_grid = True
    D = np.zeros((8, 9, 3))
    D[:, 0, 0] = D[:, 1, 1] = 1.
    D[:, 2:5, 2] = 4.e153
    field.views = hf._views([([0., 0., 1.], [-1., 1., 0.])])
    # Squaring the gradient overflows even though the final scores are finite.
    with np.errstate(over="warn"), np.testing.assert_warns(RuntimeWarning):
        assert np.isfinite(field._sample_metrics(D)[1]).all()

    D.fill(0.)
    D[:, 0, 0] = D[:, 1, 1] = 1.e-15
    D[:, 2, 2], D[:, 5, 2] = 1.e-24, 1.e107
    field.views = hf._views([([0., 0., 1.], [0., 1., 0.])])
    # np.where evaluates the unused spacing projection too.
    with np.errstate(over="warn"), np.testing.assert_warns(RuntimeWarning):
        assert np.isfinite(field._sample_metrics(D)[1]).all()
    with np.errstate(over="raise"), np.testing.assert_raises(FloatingPointError):
        field._sample_metrics(D)


def test_step_field_reuses_grid_rows_across_a_trimmed_opening():
    from unittest.mock import patch
    from loadpath import classa, surfacing

    # The opening removes a different range on each axis. A row can
    # resume in a new span after a gap, including at a repeated knot.
    rng = np.random.default_rng(362)
    poles = rng.normal(size=(7, 8, 3)) + [2100., 0., -400.]
    knots = np.r_[[0.]*4, .25, .5, .5, [1.]*4]
    for panel in (Surface(poles, 5, 5),
                  Surface(poles, 3, 2, uknots=knots, weights=rng.uniform(.7, 1.3, (7, 8)))):
        u, v = np.meshgrid([0., .1, .4, 1.], [0., .2, .9, 1.], indexing="ij")
        panel.sample_uv = np.column_stack((u.ravel(), v.ravel()))
        face = _with_opening(panel)
        evaluator = classa._face_eval(face)
        x = (np.arange(15) + .5) / 15
        uv = np.column_stack((x.repeat(15), np.tile(x, 15)))
        inside = classa._inside(face, uv)
        assert 0 < inside.sum() < len(uv)
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", 0):
            ref = evaluator.derivs(uv[inside])
            with patch.object(classa, "_paired_derivatives", wraps=classa._paired_derivatives) as pairs:
                field = hf._StepField(face, [([0., 0., 1.], [1., 0., 0.])], 15)
            np.testing.assert_array_equal(field.D, np.stack([ref[k] for k in ff._DERIVS], axis=1))
            if hasattr(classa._fill_paired, "py_func"):
                pairs.assert_not_called()


def test_measure_face_streams_retained_sites_without_changing_probe_arithmetic():
    from unittest.mock import patch
    from loadpath import classa, surfacing

    rng = np.random.default_rng(32)
    views = list(rng.normal(size=(3, 2, 3)))
    for weights in (None, rng.uniform(.5, 1.5, (6, 6))):
        panel = Surface(_graph().poles, 5, 5, weights=weights)
        u, v = np.meshgrid([0., .1, .4, 1.], [0., .2, .9, 1.], indexing="ij")
        panel.sample_uv = np.column_stack((u.ravel(), v.ravel()))
        face = _with_opening(panel)
        e = classa._face_eval(face)
        x = (np.arange(15) + .5)/15
        uv = np.column_stack((x.repeat(15), np.tile(x, 15)))
        uv = uv[classa._inside(face, uv)]
        assert len(uv) == 185
        # Only the complete retained batch exceeds the dense workspace
        # budget. A fresh choice at each block would change the arithmetic.
        nu, nv, c = e.A.shape
        limit = (len(uv)-1)*4*e.A.itemsize*(nu + nv + nv*c)
        with patch.object(surfacing, "_BASIS_CACHE_MAX_ENTRY", limit), \
                patch.object(surfacing, "_probe_block_size", return_value=8):
            expected = e.derivs(uv)
            D = np.stack([expected[k] for k in ff._DERIVS], axis=1)
            with patch.object(classa, "_fill_trim_grid", wraps=classa._fill_trim_grid) as fill, \
                    patch.object(hf._StepField, "field", autospec=True, side_effect=hf._StepField.field) as score:
                stats = hf.measure_face(face, views=views, grid=15)
            # Resume inside rows, across the hole and into a singleton tail.
            blocks = [call.args[1] for call in score.call_args_list]
            assert [len(block) for block in blocks] == [8]*22 + [9]
            np.testing.assert_array_equal(np.concatenate(blocks), D)
            assert stats["samples"] == len(D)
            if hasattr(classa._fill_paired, "py_func"):
                assert fill.call_count == len(blocks)
            else:
                fill.assert_not_called()


def test_constant_curvature_cylinder_still_depends_on_the_light_axis():
    # Exact quarter-cylinder. Axial lights give angle=2*arc length + offset.
    # Tilting those lights leaves straight stripes, but changes the spacing.
    P = np.array([[[x, y, z] for z in (0., 1.)] for x, y in [(1., 0.), (1., 1.), (0., 1.)]])
    weights = np.tile([1., np.sqrt(.5), 1.], (2, 1)).T
    panel = Surface(P, 2, 1, weights=weights)
    axial = hf.measure_panel(panel, views=[([1, 0, 0], [0, 0, 1])])
    tilted = hf.measure_panel(panel, views=[([1, 0, 0], [0, 1, 1])])
    assert axial["fieldRms"] < 1.e-12
    assert tilted["directionRms"] < 1.e-12 and tilted["spacingRms"] > 0.1


def test_panel_polish_retains_grid_and_respects_tighter_soft_band():
    panel = _graph()
    u = np.linspace(0, 1, 19)
    source = panel(u, u)
    results = []
    for band in (.5, .05):
        fitted, report = hf.polish_panel(panel, source, direction=[0, 0, 1], band=band, rounds=2)
        np.testing.assert_array_equal(fitted.poles[:, :, :2], panel.poles[:, :, :2])
        assert report["after"]["fieldRms"] < report["before"]["fieldRms"]
        errors = np.linalg.norm(fitted(u, u)-source, axis=2)
        np.testing.assert_allclose(errors.max(), report["after"]["max"])
        assert (np.diff([row["score"] for row in report["trail"]]) < 0.).all()
        results.append(errors.max())
    assert results[1] < results[0]
    np.testing.assert_array_equal(panel(u, u), source)
    with np.testing.assert_raises_regex(ValueError, "band"):
        hf.polish_panel(panel, source, band=0)
    with np.testing.assert_raises_regex(ValueError, "strength"):
        hf.polish_panel(panel, source, strength=np.nan)
    with np.testing.assert_raises_regex(ValueError, "nonzero"):
        hf.polish_panel(panel, source, views=[([1, 0, 0], [0, 0, 0])])


def test_a_distant_flat_panel_needs_no_adjustment():
    a, b = np.mgrid[:5, :5]
    panel = Surface(25000. + np.stack((a, b, a*0.), axis=2))
    uv = np.linspace(0., 1., 11)
    fitted, report = hf.polish_panel(panel, panel(uv, uv))
    assert report["before"]["fieldRms"] == 0. and not report["trail"]
    np.testing.assert_array_equal(fitted.poles, panel.poles)


def test_repeating_stations_and_changing_units_preserve_the_fit():
    from scipy import sparse

    panel = _graph()
    uv = np.linspace(0., 1., 11)
    source = panel(uv, uv)
    direction = [0., 0., 1.]
    a, summary = hf.polish_panel(panel, source, direction=direction, band=.1, rounds=2)
    assert summary["after"]["max"] > .1    # the band is soft and active
    larger = panel.with_poles(panel.poles*1000.)
    b, _ = hf.polish_panel(larger, source*1000., direction=direction, band=100., rounds=2)
    np.testing.assert_allclose(a.poles, b.poles/1000., atol=1.e-10)

    axis, views = hf._panel_views(panel, None, direction)
    field = hf._PanelField(panel, views)
    M = panel.rows(uv[:, None], uv)
    target = source.reshape(-1, 3)
    P, _ = hf._solve(field, panel.poles.reshape(-1, 3), sparse.vstack([M, M]), np.vstack([target, target]),
                     sparse.kron(axis[:, None], sparse.eye(field.n)), .1, 2, lambda _: True)
    np.testing.assert_allclose(a.poles, P.reshape(a.poles.shape), atol=1.e-10)


def test_cage_polish_retains_declared_mirror_and_measures_each_face():
    P = np.array(list(np.ndindex(2, 2, 2))) * 5.
    Q = [[0, 1, 3, 2], [6, 7, 5, 4], [0, 4, 5, 1], [3, 7, 6, 2], [0, 2, 6, 4], [1, 5, 7, 3]]
    cage = subd.Cage(P.copy(), Q)
    pair = np.arange(8) ^ 4
    cage.mirrors = [dict(point=[2.5, 0., 0.], normal=[1., 0., 0.], index=pair)]
    mesh = ff.limit_mesh(subd.Hierarchy(cage, 2))
    views = [([.1, .2, 1.], [1., 0., 0.])]
    before = hf.measure(cage, views=views, per_face=True)
    assert len(before["faces"]) == len(Q)
    np.testing.assert_allclose(before["energy"], sum(r["energy"] for r in before["faces"]))
    fitted, report = hf.polish(cage, mesh, views=views, active_faces=[0], rounds=1)
    np.testing.assert_allclose(report["before"]["energy"], before["faces"][0]["energy"])
    assert report["after"]["energy"] < report["before"]["energy"] and not report["folds"]
    np.testing.assert_array_equal(cage.V, P)
    np.testing.assert_allclose(fitted.V[pair], fitted.V*[-1, 1, 1] + [5, 0, 0], atol=1.e-12)

    fine = subd.Hierarchy(cage, 2).fine
    H = subd.Hierarchy(fine, 2)
    footprint = hf._cage_field(H, views, [0])
    inactive = np.ones(fine.n, bool)
    inactive[footprint.cols[(footprint.W != 0).any(axis=1)]] = False
    edited, stats = hf.polish(fine, mesh, views=views, active_faces=[0], strength=.5, rounds=1)
    assert stats["affectedSamples"] < stats["samples"]
    assert inactive.any() and stats["trail"]
    np.testing.assert_array_equal(edited.V[inactive], fine.V[inactive])

    # Two-point Gauss on both axes quadruples the number of field stations.
    balanced, r = hf.polish(cage, mesh, order=2, balance=True, rounds=1, views=views)
    assert r["balance"] and r["trail"] and r["order"] == 2
    assert r["energySamples"] == hf._cage_field(subd.Hierarchy(cage, 2), views).n_pts*4
    end = hf.measure(balanced, order=2, views=views)
    for k in ("directionRms", "spacingRms", "fieldRms"):
        np.testing.assert_allclose(r["after"][k], end[k])
    terms = ["spacingRms", "directionRms"]
    ratio = sum((end[k]/r["before"][k])**2 for k in terms)/2
    np.testing.assert_allclose(r["trail"][-1]["energy"], end["area"]*r["before"]["fieldRms"]**2*ratio)
    with np.testing.assert_raises_regex(ValueError, "quadrature"):
        hf.measure(cage, order=0)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
