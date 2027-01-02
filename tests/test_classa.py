"""Class-A surface quality (classa.py): known answers for every number it reports.

Run: `python3 tests/test_classa.py` (seconds).
"""
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loadpath import classa as C                       # noqa: E402
from loadpath import surfacequality as Q               # noqa: E402
from loadpath import surfacing as SU                   # noqa: E402


def _graph(f, x0, x1, y0, y1):
    """A bicubic Bezier patch of z = f(x, y) (exact when f is a cubic polynomial in x, y):
    poles of the cubic Bezier form from the monomial coefficients via sampling the interpolant."""
    xs, ys = np.linspace(x0, x1, 4), np.linspace(y0, y1, 4)
    # cubic Bezier through 4 equispaced samples: poles solve B P = samples (Bernstein at 0, 1/3, 2/3, 1)
    t = np.linspace(0, 1, 4)
    B = np.array([[(1 - a) ** 3, 3 * a * (1 - a) ** 2, 3 * a * a * (1 - a), a ** 3] for a in t])
    Z = np.array([[f(x, y) for y in ys] for x in xs])
    P = np.linalg.solve(B, np.linalg.solve(B, Z.T).T)
    pts = np.array([[[xs[i], ys[j], P[i, j]] for j in range(4)] for i in range(4)])
    # x, y poles of a linear map are at equispaced values too: Bernstein of a line is exact at the samples
    return SU.Surface(pts)


def _shell(faces):
    return SU.sew(faces, tol=1e-6)


def _row(shape, **kw):
    rows, _ = C.edge_metrics(shape, 8, **kw)
    assert len(rows) == 1, len(rows)
    return rows[0]


def test_skew_parameters_preserve_section_curvature_and_rate():
    # x = u + v, y = h v, z = y²/2 + y³/6 at the origin. Both tangent
    # lengths round to 1, but their cross product still resolves h.
    h = 1e-9
    D = {key: np.zeros((1, 3)) for key in C._DERIV}
    D[1, 0][0] = [1, 0, 0]
    D[0, 1][0] = [1, h, 0]
    D[0, 2][0, 2], D[0, 3][0, 2] = h ** 2, h ** 3
    section = C.local(D, np.array([[0., 0., 1.]]), D[1, 0])
    np.testing.assert_allclose([section["dd"][0], section["k3"][0]], [1., 1.])


def test_normal_sections_share_tangents_across_directions():
    from unittest.mock import patch
    from loadpath import paneltrim

    # Skew graph with mixed partials and varying slope. Include a short
    # final block so the section axis cannot be confused with the sites.
    i, j = np.mgrid[:4, :4]
    patch3d = SU.Surface(np.stack((i + j, j/2, i*i*j/9 - i*j*j/6), axis=2), 3, 3)
    t = np.linspace(0., 1., 11)
    D = C._BSplineFace.from_surface(patch3d).derivs(np.column_stack((t, 1 - t**2)))
    n = C._unit(np.cross(D[1, 0], D[0, 1]))
    u = C._unit(D[1, 0])
    v = np.cross(n, u)
    directions = np.stack((u, u + v, v, v - u))
    separate = [C.local(D, n, direction) for direction in directions]
    with patch.object(C, "_dual_frame", wraps=C._dual_frame) as frame:
        together = C.local(D, n, directions)
        assert frame.call_count == 1
    for key in separate[0]:
        np.testing.assert_array_equal(together[key], np.stack([r[key] for r in separate]))
    expected = np.mean([r["k3"]**2 for r in separate], axis=0)
    with patch.object(SU, "_probe_block_size", return_value=4):
        np.testing.assert_array_equal(paneltrim._section_rates(D), expected)


def test_grid_unit_normals_write_only_the_selected_rectangle():
    rng = np.random.default_rng(87)
    du, dv = rng.standard_normal((2, 15, 3))
    expected = np.cross(du, dv)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    grid = np.zeros((6, 9, 3))
    block = grid[1:4, 2:7]
    assert C._grid_unit_normals(du, dv, block)
    np.testing.assert_array_equal(block.reshape(-1, 3), expected)
    block.fill(0.)
    assert not grid.any()
    dv[-1] = du[-1]
    assert not C._grid_unit_normals(du, dv, block)


def test_edge_geometry_preserves_normal_orientation_speed_and_gap():
    rng = np.random.default_rng(175)
    n = 37
    su, sv, bu, bv, pa, pb = rng.normal(size=(6, n, 3))
    duv = rng.normal(size=(n, 2))
    sgn = rng.choice([-1., 1.], (n, 2))
    sv[0] = su[0] + 1e-10*sv[0]
    bu[1] = 0.
    duv[2] = 0.
    pb[3] = pa[3]
    a = C._unit(np.cross(su, sv)) * sgn[:, :1]
    b = C._unit(np.cross(bu, bv)) * sgn[:, 1:]
    b[C._dot(a, b) < 0] *= -1
    t = su*duv[:, :1] + sv*duv[:, 1:]
    expected = (a, b, C._unit(t), np.linalg.norm(t, axis=1), np.linalg.norm(pa-pb, axis=1),
                np.linalg.norm(np.cross(a, b), axis=1), np.abs(C._dot(a, b)))
    actual = C._edge_frame(su, sv, bu, bv, pa, pb, duv, sgn)
    for x, y in zip(expected, actual, strict=True):
        assert x.tobytes() == y.tobytes()


def test_edge_peak_sites_keep_first_ties_and_diagnostic_order():
    # Ragged runs include singletons and ties between a regular sample
    # and an appended probe. Marker coordinates need absolute indices.
    offsets = np.array([0, 3, 4, 9])
    edges = [(17,), (5,), (31,)]
    for dtype in (np.float64, np.float32):
        fields = {"G0": np.array([2, 3, 3, 4, 0, 0, 0, 0, 0], dtype=dtype),
                  "G3": np.array([4, 3, 2, 1, 3, 7, 2, 7, 6], dtype=dtype)}
        sites = C._edge_locations(offsets, edges, fields)
        for key, values in fields.items():
            expected = [a + np.argmax(values[a:b]) for a, b in zip(offsets, offsets[1:])]
            np.testing.assert_array_equal(sites[key], expected)

        with np.testing.assert_raises_regex(ValueError, "one G0 value per edge sample"):
            C._edge_locations(offsets, edges, {"G0": fields["G0"][:-1]})

        # Report the first bad metric even if a later metric failed on
        # an earlier edge. A non-winning sample must still be checked.
        fields["G0"][-1] = np.nan
        fields["G3"][0] = np.inf
        with np.testing.assert_raises_regex(ValueError, "Non-finite G0 at edge 31"):
            C._edge_locations(offsets, edges, fields)


def test_edge_frame_defers_overflow_to_numpy():
    from unittest.mock import patch

    # A singular section must be diagnosed before a huge gap value
    # elsewhere in the batch can overflow the squared distance.
    a = {k: np.zeros((2, 3)) for k in C._DERIV}
    a[1, 0][:, 0] = 1.
    a[0, 1][1, 1] = 1.
    b = dict(a)
    b[0, 0] = np.array([[0., 0., 0.], [1e200, 0., 0.]])
    s = dict(faces=[], edges=[(7,)], offsets=[0, 2], DUV=np.ones((2, 2)), sgn=np.ones((2, 2)))
    with np.errstate(over="ignore"):
        assert C._edge_frame(a[1, 0], a[0, 1], b[1, 0], b[0, 1],
                             a[0, 0], b[0, 0], s["DUV"], s["sgn"]) is None
    with np.errstate(over="raise"), patch.object(C, "_derivs_for", side_effect=[a, b]):
        with np.testing.assert_raises_regex(ValueError, "Singular cross-section at edge 7"):
            C._measure_edges(s, 1., {})


def test_seam_sections_match_numpy_on_reversed_skew_and_singular_frames():
    from unittest.mock import patch

    rng = np.random.default_rng(133)
    D = {key: rng.normal(size=(31, 3)) for key in C._DERIV}
    D[0, 1][0] = D[1, 0][0] + 1e-9 * D[0, 1][0]
    D[1, 0][1] = 0.
    n = C._unit(np.cross(D[1, 0], D[0, 1]))
    n[::2] *= -1
    tangent = rng.normal(size=n.shape)
    tangent[2] = 0.
    with patch.object(C, "_section_frame", None):
        expected = C.local(D, n, tangent)
    compiled = hasattr(C._section_frame, "py_func")
    with patch.object(C, "_section_frame", wraps=C._section_frame) as frame:
        actual = C.local(D, n, tangent)
        assert frame.call_count == int(compiled)
        # A shared higher derivative broadcasts only in the NumPy path.
        shared = dict(D)
        shared[1, 2] = D[1, 2][:1]
        broadcast = C.local(shared, n, tangent)
        with np.errstate(under="raise"):
            strict = C.local(D, n, tangent)
        assert frame.call_count == int(compiled)
    for key in expected:
        assert actual[key].tobytes() == strict[key].tobytes() == expected[key].tobytes()
    expanded = dict(D)
    expanded[1, 2] = np.repeat(shared[1, 2], len(n), axis=0)
    np.testing.assert_array_equal(broadcast["k3"], C.local(expanded, n, tangent)["k3"])


def test_dense_section_projections_match_individual_directions():
    from unittest.mock import patch

    rng = np.random.default_rng(120)
    D = {key: rng.normal(size=(37, 3)) for key in C._DERIV}
    n = C._unit(np.cross(D[1, 0], D[0, 1]))
    n[::2] *= -1
    directions = rng.normal(size=(4, len(n), 3))
    # Exercise mixed third partials and retain the XYZ reduction order
    # even where the two tangent parameters are almost parallel.
    D[0, 1][0] = D[1, 0][0] + 1e-8 * D[0, 1][0]
    expected = [C.local(D, n, t) for t in directions]
    compiled = hasattr(C._section_projections, "py_func")
    with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", 1), \
            patch.object(C, "_section_projections", wraps=C._section_projections) as kernel:
        actual = C.local(D, n, directions)
        assert kernel.call_count == int(compiled)
        # A single derivative row broadcasts across sites in the array path.
        shared = dict(D)
        shared[2, 1] = D[2, 1][:1]
        broadcast = C.local(shared, n, directions)
        assert kernel.call_count == int(compiled)
    for key in actual:
        np.testing.assert_array_equal(actual[key], np.stack([r[key] for r in expected]))
    np.testing.assert_array_equal(broadcast["k3"], C.local(shared, n, directions)["k3"])


def test_fairing_section_terms_match_signed_rates_on_skew_charts():
    from unittest.mock import patch
    from loadpath import paneltrim

    # The mean square alone could hide a sign error or swapped directions.
    rng = np.random.default_rng(17)
    D = {key: rng.normal(size=(13, 3)) for key in C._DERIV}
    D[0, 1][0] = D[1, 0][0] + 1e-9 * D[0, 1][0]
    D[1, 0][1] = 0.
    n = C._unit(np.cross(D[1, 0], D[0, 1]))
    u = C._unit(D[1, 0])
    v = np.cross(n, u)
    rates = np.stack([C.local(D, n, t)["k3"] for t in (u, u + v, v, v - u)])
    normal, x, y, first, last = paneltrim._section_terms(D[1, 0], D[0, 1], D[2, 0], D[1, 1], D[0, 2])
    np.testing.assert_array_equal(first + C._dot(C._T3(D, (x, y)), normal) - last, rates)
    expected = np.mean(rates**2, axis=0)
    third = D[3, 0], D[2, 1], D[1, 2], D[0, 3]
    actual = np.empty_like(expected)
    paneltrim._finish_section_rates(third, normal, x, y, x**3, y**3, first, last, actual)
    np.testing.assert_array_equal(first, rates)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(paneltrim._section_rates(D), expected)
    with patch.object(paneltrim, "_section_terms") as compiled:
        np.testing.assert_array_equal(paneltrim._section_rates({k: a[::-1] for k, a in D.items()}), expected[::-1])
        with np.errstate(under="raise"):
            np.testing.assert_array_equal(paneltrim._section_rates(D), expected)
        compiled.assert_not_called()


def test_fairing_section_square_overflow_keeps_numpy_error_handling():
    import warnings
    from loadpath import paneltrim

    # The signed rates are finite, but their squares overflow.
    D = {key: np.zeros((1, 3)) for key in C._DERIV}
    D[1, 0][0, 0] = D[0, 1][0, 1] = 1.
    D[0, 3][0, 2] = 1e200
    with np.errstate(over="warn"), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        np.testing.assert_array_equal(paneltrim._section_rates(D), [np.inf])
    assert any(w.category is RuntimeWarning and "overflow" in str(w.message) for w in caught)
    with np.errstate(over="raise"), np.testing.assert_raises(FloatingPointError):
        paneltrim._section_rates(D)


def test_comb_kink_is_the_angle_between_both_slopes():
    # Same unit curvature, opposite signed rates at y = 0. With unit
    # comb scale the tangents (1, 2) and (1, -2) form an obtuse angle.
    a = _graph(lambda x, y: y ** 2 / 2 + y ** 3 / 3, 0, 1, -1, 0)
    b = _graph(lambda x, y: y ** 2 / 2 - y ** 3 / 3, 0, 1, 0, 1)
    r = _row(_shell([a, b]), size=1 / C.COMB_HEIGHT)
    assert abs(r["G3"] - 4.) < 1e-9
    assert abs(r["combKink"] - 2 * np.degrees(np.arctan(2.))) < 1e-9


def test_same_cubic_split_in_two_is_zero_everywhere():
    f = lambda x, y: 0.3 * x ** 3 + 0.2 * x * y * y - 0.1 * y ** 3 + 0.4 * x * x * y
    # one surface, trimmed in two faces sharing x = 0.5: exact C-infinity
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    g = _graph(f, 0, 1, 0, 1).geom
    fa = BRepBuilderAPI_MakeFace(g, 0.0, 0.5, 0.0, 1.0, 1e-7).Face()
    fb = BRepBuilderAPI_MakeFace(g, 0.5, 1.0, 0.0, 1.0, 1e-7).Face()
    r = _row(_shell([fa, fb]))
    for k in ("G0", "G1", "G2", "G3", "stripeKink", "stripeOffset", "combKink"):
        assert r[k] < 1e-7, (k, r[k])


def test_edge_derivatives_keep_face_order_and_trim_limits():
    from unittest.mock import patch

    # Unequal blocks of regular and extra probes. Face 2 has two
    # adjacent edges on side 0 and two separated edges on side 1.
    lengths = [3, 7, 4, 6]
    ids = np.repeat([(2, 1), (2, 2), (1, 0), (0, 2)], lengths, axis=0)
    rng = np.random.default_rng(53)
    uv = rng.random((2, len(ids), 2))
    left = np.zeros_like(uv, dtype=bool)
    uv[:, 3:5] = [.37, .5]
    left[:, 3, 1] = True
    samples = dict(fid=ids, offsets=np.cumsum([0, *lengths]), UV=uv, left=left)
    poles = rng.normal(size=(4, 7, 3))
    knots = np.repeat([0., .5, 1.], [4, 3, 4])
    faces = [C._BSplineFace.from_surface(SU.Surface(poles, vknots=knots, weights=w))
             for w in (rng.uniform(.5, 2., (4, 7)), None, None)]
    for side in (0, 1):
        with patch.object(faces[2], "derivs", wraps=faces[2].derivs) as evaluate:
            actual = C._derivs_for(samples, faces, side)
            evaluate.assert_called_once()
            if side == 0:
                sites, limits = evaluate.call_args.args
                assert np.shares_memory(sites, uv) and np.shares_memory(limits, left)
        assert not np.array_equal(actual[0, 1][3], actual[0, 1][4])
        for i, face in enumerate(faces):
            rows = np.flatnonzero(ids[:, side] == i)
            expected = face.derivs(uv[side, rows], left[side, rows])
            for key in C._DERIV:
                np.testing.assert_array_equal(actual[key][rows], expected[key])


def test_split_at_a_knot_reads_each_faces_own_span():
    """z = max(x - 1/2, 0)^p. Only the last B-spline basis function
    contributes to z; the p-th derivative jumps by p! at the split."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    for p, xs in ((2, [0., 0.25, 0.75, 1.]), (3, [0., 1/6, 0.5, 5/6, 1.])):
        net = np.array([[[x, y, 0.5 ** p if x == 1 else 0.] for y in np.linspace(0, 1, 4)] for x in xs])
        for along_u in (True, False):
            g = SU.Surface(net, p, 3).geom if along_u else SU.Surface(net.transpose(1, 0, 2), 3, p).geom
            faces = []
            for lo, hi in [(0., 0.5), (0.5, 1.)]:
                box = (lo, hi, 0., 1.) if along_u else (0., 1., lo, hi)
                faces.append(BRepBuilderAPI_MakeFace(g, *box, 1e-7).Face())
            sh = _shell(faces)
            r = _row(sh)
            assert r["G0"] < 1e-12 and r["G1"] < 1e-10, r
            if p == 2:
                assert abs(r["G2"] - 2) < 1e-10 and not C.check(sh)["pass"], r
            else:
                assert r["G2"] < 1e-10 and abs(r["G3"] - 6) < 1e-10, r
                assert C.check(sh, "A+")["class"] == "A"


def test_translated_planar_seam_keeps_its_flat_comb():
    # Exactly representable poles. The second case reparameterizes the
    # plane with rational weights along the seam.
    for rational in (False, True):
        patches = []
        for start in (-3, 0):
            patch = SU.Surface([[(x, y, 2000 + x / 8 + y / 16) for y in range(start, start + 4)]
                                for x in range(4)])
            if rational:
                for j in range(1, 5):
                    patch.geom.SetWeight(2, j, 0.5)
            patches.append(patch)
        report = C.check(_shell(patches), target="A+")
        assert report["counts"]["graded"] == 1 and report["pass"], report


def test_singular_seam_cannot_pass():
    # y = v², z = y/10 meets a flat panel at atan(1/10), but Sv
    # vanishes at the join. Retain pcurves so STEP import samples v=0.
    import tempfile
    from loadpath.step import write_step
    flat = _graph(lambda x, y: 0., 0, 1, -1, 0)
    fold = SU.Surface([[[x, y, y / 10] for y in (0., 0., 1/3, 1.)] for x in np.linspace(0, 1, 4)])
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "fold.step")
        write_step(_shell([flat, fold]), path, pcurves=True, decimals=None)
        with np.testing.assert_raises_regex(ValueError, "Singular cross-section at edge"):
            C.check_file(path, target="A+")


def test_nonfinite_seam_cannot_pass():
    from unittest.mock import patch
    with np.testing.assert_raises_regex(ValueError, "Non-finite"):
        C.stripe_kink(np.array([[np.nan, 0., 1.]]), np.ones((1, 3)), 0.1)

    shape = _shell([_graph(lambda x, y: 0., i, i + 1, 0, 1) for i in (-1, 0)])
    local = C.local

    def invalid_rate(*args):
        values = local(*args)
        values["k3"][0] = np.nan
        return values

    with patch.object(C, "local", invalid_rate), np.testing.assert_raises_regex(ValueError, "Non-finite G3 at edge"):
        C.check(shape, target="A+")


def test_notch_at_a_knot_reads_the_local_side_of_the_join():
    """An L and its missing corner on z = max(x - 1/2, 0)^2.
    Only one of their two shared edges has a curvature break."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    net = np.array([[[x, y, 0.25 if x == 1 else 0.] for y in np.linspace(0, 1, 4)]
                    for x in [0., 0.25, 0.75, 1.]])
    for along_u in (True, False):
        g = SU.Surface(net, 2, 3).geom if along_u else SU.Surface(net.transpose(1, 0, 2), 3, 2).geom
        path = [(0, 0), (1, 0), (1, 0.5), (0.5, 0.5), (0.5, 1), (0, 1), (0, 0)]
        wire = SU.wire_of(SU._edge_on(g, np.linspace(a, b, 4), False) for a, b in zip(path, path[1:]))
        notch = BRepBuilderAPI_MakeFace(g, wire, True).Face()
        corner = BRepBuilderAPI_MakeFace(g, 0.5, 1., 0.5, 1., 1e-7).Face()
        shell = _shell([notch, corner])
        for sh in (shell, shell.Reversed()):
            rep = C.check(sh, detail=True)
            smooth, jump = sorted(rep["edges"], key=lambda r: r["G2"])
            assert smooth["G2"] < 1e-10 and abs(jump["G2"] - 2) < 1e-10, rep["edges"]
            assert jump["pointJump"][0] == 0.5 and rep["counts"]["fail"]["kink"] == 1, rep


def test_tangent_break_between_regular_samples():
    # The middle basis function vanishes outside (.48, .52), between
    # 6/13 and 7/13. At .5 its value is 2/3, so dz/dy = 3 * .02 * 2/3.
    from OCP.gp import gp_Pnt
    a = _graph(lambda x, y: 0., 0, 1, -1, 0)
    b = _graph(lambda x, y: 0., 0, 1, 0, 1)
    for u in (.48, .49, .5, .51, .52):
        b.geom.InsertUKnot(u, 1, 1e-10)
    p = b.geom.Pole(5, 2)
    b.geom.SetPole(5, 2, gp_Pnt(p.X(), p.Y(), .02))
    for panels in ([a, b], [b, a]):
        sh = _shell(panels)
        report = C.check(sh)
        assert not report["pass"] and report["counts"]["fail"]["G1"] == 1, report
        worst = report["worst"]["G1"]
        assert abs(worst["value"] - np.degrees(np.arctan(.04))) < 1e-9, worst
        assert worst["point"] == [.5, 0., 0.]
        row, = C.edge_metrics(sh)[0]
        np.testing.assert_allclose(row["points"][:, 0], np.arange(1, 13) / 13)

    # An invalid extra probe still belongs to this edge.
    from unittest.mock import patch
    local = C.local

    def invalid_probe(*args):
        values = local(*args)
        values["k3"][-1] = np.nan
        return values

    with patch.object(C, "local", invalid_probe), np.testing.assert_raises_regex(
            ValueError, f"Non-finite G3 at edge {row['edge']}"):
        C.edge_metrics(sh)


def _slope_join(degree, interior, slopes):
    # x = u via Greville sites. The two rows at y=0 and y=1 make
    # dz/dy along the join a spline with the specified coefficients.
    flat = SU.Surface([[[x, y, 0.] for y in (-1., 0.)] for x in (0., 1.)], 1, 1)
    knots = np.r_[np.zeros(degree + 1), interior, np.ones(degree + 1)]
    x = np.convolve(knots[1:-1], np.ones(degree)/degree, mode="valid")
    poles = np.array([[[u, y, 0.] for y in (0., 1.)] for u in x])
    for index, slope in slopes.items():
        poles[index, 1, 2] = slope
    return _shell([flat, SU.Surface(poles, degree, 1, uknots=knots)])


def test_join_spans_resample_sparse_intervals_and_coincident_knots():
    from unittest.mock import patch

    # Each quarter span needs extra sites at 12 but not at 36.
    # At 13 the regular grid itself includes the central knot.
    shell = _slope_join(5, [.25, .5], {3: .01})
    fresh = C._Inspection(shell)
    expected = {n: C._edge_parameters(fresh.topology[1], n, fresh.evaluators)[0]
                for n in (12, 13, 36)}
    for budget, calls in [(0, 4), (SU._BASIS_CACHE_MAX_ENTRY, 1)]:
        inspection = C._Inspection(shell)
        edges, ev = inspection.topology[1], inspection.evaluators
        with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", budget), \
                patch.object(C, "_join_spans", wraps=C._join_spans) as prepare:
            for n in (12, 13, 36, 12):
                actual, = C._edge_parameters(edges, n, ev, inspection=inspection)
                np.testing.assert_array_equal(actual, expected[n])
                assert np.count_nonzero(actual == .5) == 1
        assert prepare.call_count == calls


def test_panel_grade_resamples_a_join_that_passes_the_coarse_grid():
    from loadpath import panel

    # The slope grows linearly along the join. G1 crosses 0.1° between
    # the last interior samples at x = 12/13 and x = 36/37.
    shell = _slope_join(1, [], {1: np.tan(np.deg2rad(.105))})
    coarse = C.check(shell, crease_deg=180., samples=12, grid=12)
    fine = C.check(shell, crease_deg=180., samples=36, grid=36)
    assert coarse["counts"]["graded"] == fine["counts"]["graded"] == 1
    assert coarse["pass"] and not fine["pass"]
    assert fine["failures"][0]["metric"] == "G1"
    grade = panel._grade(C._Inspection(shell), ([0., 1.], [-1., 0., 1.]))
    grade.pop("seconds")
    fine.pop("seconds")
    assert grade == fine


def test_smooth_quintic_spans_hidden_in_one_continuity_interval():
    # A single quintic basis function supported inside (.47, .53).
    # Its peak is 11/20 at .5. OCCT can group all the C4 knots into
    # one interval, with the uniform samples on either side of the bump.
    shell = _slope_join(5, np.linspace(.47, .53, 7), {6: .01})
    row, = C.edge_metrics(shell)[0]
    assert abs(row["G1"] - np.degrees(np.arctan(.01 * 11/20))) < 1e-10
    assert row["point"] == [.5, 0., 0.]


def test_join_peak_at_a_knot_between_well_sampled_spans():
    import tempfile
    from loadpath import step

    # Six regular samples in each quintic span, none at the knot.
    # The central basis peaks at 1 at x=.5. For z=.11 B(x) y²,
    # the tangent is continuous and the curvature jump is .22 B(x).
    interior = np.repeat(.5, 5)
    flat = SU.Surface([[[x, y, 0.] for y in (-1., 0.)] for x in (0., 1.)], 1, 1)
    x = np.linspace(0., 1., 11)
    poles = np.array([[[u, y, 0.] for y in (0., .5, 1.)] for u in x])
    poles[5, 2, 2] = .11
    panel = SU.Surface(poles, 5, 2, uknots=np.r_[np.zeros(6), interior, np.ones(6)])
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "curvature.step")
        SU.write_step(_shell([flat, panel]), path)
        shell = step.read_step(path)
    for samples in (12, 13):
        report = C.check(shell, samples=samples, detail=True)
        edge, = report["edges"]
        assert edge["G1"] < 1e-10 and abs(edge["G2"] - .22) < 1e-10
        assert report["class"] == "none" and report["counts"]["fail"]["kink"] == 1
        assert edge["stripeJump"] > 1 and edge["pointJump"] == [.5, 0., 0.]

    # A sparse span elsewhere on the edge must not hide the peak.
    mixed = _shell([flat, panel.insert_knots(u=[.98])])
    row, = C.edge_metrics(mixed)[0]
    assert abs(row["G2"] - .22) < 1e-10


def test_tangent_peak_at_a_simple_knot_between_well_sampled_spans():
    # The middle basis takes the value 3/8 at the C4 knot.
    shell = _slope_join(5, [.5], {3: np.tan(np.deg2rad(.101)) * 8/3})
    row, = C.edge_metrics(shell)[0]
    assert abs(row["G1"] - .101) < 1e-10
    assert row["point"] == [.5, 0., 0.]
    np.testing.assert_allclose(row["points"][:, 0], np.arange(1, 13)/13)


def test_single_sample_near_a_knot_misses_the_tangent_peak():
    import tempfile
    from loadpath import step

    # Only 6/13 lies in (.46, .52), just inside the left knot. On this
    # span dz/dy = tan(.35°) * 16 s²(1-s)² for local coordinate s.
    shape = _slope_join(4, np.repeat([.46, .52], 4), {6: np.tan(np.deg2rad(.35)) * 16/6})
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "peak.step")
        SU.write_step(shape, path)
        shell = step.read_step(path)
    rep = C.check(shell, target="A+")
    assert rep["class"] == "none" and rep["counts"]["fail"]["G1"] == 1
    assert abs(rep["worst"]["G1"]["value"] - .35) < 1e-9
    assert rep["worst"]["G1"]["point"] == [.49, 0., 0.]
    row, = C.edge_metrics(shell)[0]
    np.testing.assert_allclose(row["points"][:, 0], np.arange(1, 13)/13)
    np.testing.assert_allclose(row["centre"], [.5, 0., 0.], atol=1e-12)


def test_curvature_break_at_either_end_of_a_split_join():
    import tempfile
    from loadpath import step

    # On the first .04 of the edge, z = y² (1-x/.04)^5 / 8.
    # G1 is exact, but G2 drops from .25 to .25 (7/8)^5 by the
    # first uniform span probe, hiding a jump of more than one stripe.
    flat = SU.Surface([[[x, y, 0.] for y in (-1., 0.)] for x in (0., 1.)], 1, 1)
    # The outermost node lies in the first eighth of the span.
    inset = (1 + np.polynomial.chebyshev.chebpts1(7)[0]) / 2 / 8
    for knot, end in [(.04, 0), (.96, -1)]:
        knots = np.r_[np.zeros(6), knot, np.ones(6)]
        xs = np.convolve(knots[1:-1], np.ones(5)/5, mode="valid")
        poles = np.array([[[x, y, 0.] for y in (0., .5, 1.)] for x in xs])
        poles[end, -1, 2] = 1/8
        panel = SU.Surface(poles, 5, 2, uknots=knots)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "end.step")
            SU.write_step(_shell([flat, panel]), path, full_precision=True)
            shell = step.read_step(path)
        # At 160 samples the end span already has six regular sites.
        for samples in (12, 160):
            report = C.check(shell, samples=samples, detail=True)
            edge, = report["edges"]
            assert edge["G1"] < 1e-10 and abs(edge["G2"] - .25*(1-inset)**5) < 1e-10
            assert edge["stripeJump"] > 1 and report["counts"]["fail"]["kink"] == 1
            assert report["class"] == "none" and edge["pointJump"] == [xs[end], 0., 0.]
            row, = C.edge_metrics(shell, samples=samples)[0]
            np.testing.assert_allclose(row["points"][:, 0], np.arange(1, samples+1)/(samples+1))


def test_single_span_quintic_break_survives_knot_insertion():
    import tempfile
    from loadpath import step

    # z = y² (1-x)^5 / 8 or its mirror. The nearest of 12 regular
    # sites sees only (12/13)^5 of the end curvature. Inserting an
    # exact knot must not be necessary to catch the break.
    flat = SU.Surface([[[x, y, 0.] for y in (-1., 0.)] for x in (0., 1.)], 1, 1)
    inset = (1 + np.polynomial.chebyshev.chebpts1(7)[0]) / 2 / 8
    for end in (0, -1):
        poles = np.array([[[x, y, 0.] for y in (0., .5, 1.)] for x in np.linspace(0., 1., 6)])
        poles[end, -1, 2] = 1/8
        panel = SU.Surface(poles, 5, 2)
        for patch, span in [(panel, 1.), (panel.insert_knots(u=[.5]), .5)]:
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "quintic.step")
                SU.write_step(_shell([flat, patch]), path, full_precision=True)
                shell = step.read_step(path)
            report = C.check(shell, detail=True, faces=False)
            edge, = report["edges"]
            assert edge["G1"] < 1e-10
            assert abs(edge["G2"] - .25*(1-inset*span)**5) < 1e-10
            assert edge["stripeJump"] > 1 and report["counts"]["fail"]["kink"] == 1
            row, = C.edge_metrics(shell)[0]
            np.testing.assert_allclose(row["points"][:, 0], np.arange(1, 13)/13)


def test_low_degree_single_span_end_curvature():
    # With x measured from the edited end the jump .2 (1-x)^p is below
    # one stripe at x = 1/13, even for p = 2. Knot insertion is exact.
    flat = SU.Surface([[[x, y, 0.] for y in (-1., 0.)] for x in (0., 1.)], 1, 1)
    for p, end in [(2, 0), (3, -1), (4, 0)]:
        x, y = np.meshgrid(np.linspace(0., 1., p+1), [0., .5, 1.], indexing="ij")
        z = np.zeros_like(x)
        z[end, 2] = .1
        bent = SU.Surface(np.stack((x, y, z), axis=-1), p, 2)
        n = p + 1 + p % 2
        inset = (1 + np.polynomial.chebyshev.chebpts1(n)[0]) / (2*(n+1))
        for patch, span in [(bent, 1.), (bent.insert_knots(u=[.5]), .5)]:
            report = C.check(_shell([flat, patch]), detail=True, faces=False)
            edge, = report["edges"]
            assert edge["G1"] < 1e-10 and abs(edge["G2"] - .2*(1-inset*span)**p) < 1e-10
            assert edge["stripeJump"] > 1 and report["counts"]["fail"]["kink"] == 1


def test_end_curvature_at_a_transverse_step_trim():
    import tempfile
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from loadpath import step

    # At y = 2v-1 = 0 the retained side has z = .1 (1-x)^3 y².
    # At a simple quadratic knot the discarded side can be flat.
    flat = SU.Surface([[[x, y, 0.] for y in (-1., 0.)] for x in (0., 1.)], 1, 1)
    inset = (1 + np.polynomial.chebyshev.chebpts1(5)[0]) / 12
    for mode in ("interior", "knot", "boundary"):
        split = mode == "knot"
        ys = [-1., -.5, .5, 1.] if split else [-1., 0., 1.]
        poles = np.array([[[x, y, 0.] for y in ys] for x in np.linspace(0., 1., 4)])
        poles[0, :, 2] = [0., 0., 0., .1] if split else [.1, -.1, .1]
        knots = [0.]*3 + ([.5] if split else []) + [1.]*3
        g = SU.Surface(poles, 3, 2, vknots=knots).geom
        bounds = (0., 1., .5, 1.)
        if mode == "boundary":
            # The same join with the support cut back to the face.
            # A transverse knot leaves unequal derivative knot widths.
            g.Segment(*bounds)
            g = SU.Surface.from_geom(g).insert_knots(v=[.25]).geom
            bounds = (0., 1., 0., 1.)
        if split:
            g.UReverse()
            g.VReverse()
            g.ExchangeUV()
            bounds = (0., .5, 0., 1.)
        face = BRepBuilderAPI_MakeFace(g, *bounds, 1e-7).Face()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cut.step")
            SU.write_step(_shell([flat, face]), path, full_precision=True)
            report = C.check(step.read_step(path), detail=True, faces=False)
        edge, = report["edges"]
        assert edge["G1"] < 1e-10 and abs(edge["G2"] - .2*(1-inset)**3) < 1e-10
        assert edge["stripeJump"] > 1 and report["counts"]["fail"]["kink"] == 1


def test_confirm_a_near_limit_jump_inside_the_join():
    # At y = 0 the upper patch has curvature x³ and rate 3x³.
    # A second join at y = -1 sets the network comb reference.
    flat = _graph(lambda x, y: 0., 0., 1., -1., 0.)
    lower = _graph(lambda x, y: (y+1)**2, 0., 1., -2., -1.)
    upper = _graph(lambda x, y: x**3 * y**2 * (1+y) / 2, 0., 1., 0., 1.)
    shell = _shell([flat, lower, upper])
    for peak in (.999, 1.001):
        size = peak * C.STRIPE_PITCH
        rows, info = C.edge_metrics(shell, size=size)
        bottom, top = sorted(rows, key=lambda r: r["centre"][1])
        assert abs(info["kref"] - 2) < 1e-10 and abs(bottom["G2"] - 2) < 1e-10
        assert abs(top["centre"][0] - .5) < 1e-10 and len(top["points"]) == 12
        assert (top["stripeJump"] > 1) == (peak > 1)
        if peak > 1:
            # The new measurement is halfway from the threshold crossing
            # to x = 1. Neither the prediction nor the vertex is graded.
            x = (peak**(-1/3) + 1)/2
            assert abs(top["G2"] - x**3) < 1e-10
            comb = np.degrees(np.arctan(C.COMB_HEIGHT * size * 3*x**3 / 2))
            assert abs(top["combKink"] - comb) < 1e-10


def test_predicted_end_crossing_needs_a_measured_break():
    # The cube-root secant through the first two regular sites
    # overshoots at x = 0, but the jump is .999 (1-x²) everywhere.
    flat = _graph(lambda x, y: 0., 0., 1., -1., 0.)
    upper = _graph(lambda x, y: (1-x*x)*y*y/2, 0., 1., 0., 1.)
    rows, _ = C.edge_metrics(_shell([flat, upper]), size=.999*C.STRIPE_PITCH)
    assert .999*(1-(1/13)**2) < rows[0]["stripeJump"] < .999


def test_confirm_a_stripe_peak_between_interior_samples():
    flat = _graph(lambda x, y: 0., 0., 1., -1., 0.)
    for centre in (.5, .35):
        # The jump peaks midway between two equal samples, or beside
        # an inserted knot that makes the surrounding gaps unequal.
        def height(x, y):
            return (1 - ((x-centre)/(1-centre))**2) * y*y/2

        bent = _graph(height, 0., 1., 0., 1.)
        if centre != .5:
            bent = bent.insert_knots(u=[.25])
        rows, _ = C.edge_metrics(_shell([flat, bent]), size=1.001*C.STRIPE_PITCH)
        edge, = rows
        assert len(edge["points"]) == 12 and edge["G1"] < 1e-10
        assert abs(edge["stripeJump"] - 1.001) < 1e-10
        np.testing.assert_allclose(edge["pointJump"], [centre, 0., 0.], atol=1e-10)

    # The two flanking triples must agree on a single midpoint.
    t = np.array([.1, .2, .4, .6])
    probes = C._interior_stripe_probes(t, np.array([.9, .999, .999, .9]), 1.)
    np.testing.assert_allclose(list(probes), [.3], rtol=0, atol=1e-15)

    # On the windshield a knot and a regular site differ by one ulp.
    t = np.array([1/3, np.nextafter(1/3, 1.), .34])
    jump = np.array([.8, 1.4, 1.1]) * 1e-12
    assert not list(C._interior_stripe_probes(t, jump, 1.))


def test_rational_interior_peak_follows_physical_chord_after_step():
    import tempfile
    from loadpath import step

    # The normal curvature at y=0 is 4X(1-X), where geometric
    # weights give X=r*u/(1-u+r*u). The physical maximum stays at
    # X=.5 even when the edge parameter of that point moves.
    x, y = np.meshgrid(np.linspace(0., 1., 4), [0., .5, 1.], indexing="ij")
    for r in (1., 4., .25):
        w = np.broadcast_to(r**np.arange(4)[:, None], x.shape)
        z = np.zeros_like(x)
        flat = SU.Surface(np.stack((x, y-1, z), -1), 3, 2, weights=w)
        z[1:3, 2] = 2/3
        bent = SU.Surface(np.stack((x, y, z), -1), 3, 2, weights=w)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "chord.step")
            SU.write_step(_shell([flat, bent]), path, full_precision=True)
            shell = step.read_step(path)
        for peak in (.999, 1.001):
            rows, _ = C.edge_metrics(shell, size=peak*C.STRIPE_PITCH)
            edge, = rows
            assert edge["G0"] < 1e-10 and edge["G1"] < 1e-10
            assert (edge["stripeJump"] > 1) == (peak > 1)
            if peak > 1:
                assert abs(edge["stripeJump"] - peak) < 1e-10
                np.testing.assert_array_equal(edge["pointJump"], [.5, 0., 0.])


def test_asymmetric_stripe_break_after_step():
    import tempfile
    from loadpath import step

    # J(X) = 23/27 + X²(1-X) peaks at 1 at X=2/3. Use degree five
    # along the join so this is not a mode of the Bernstein basis.
    x, y = np.meshgrid(np.linspace(0., 1., 6), [0., .5, 1.], indexing="ij")
    i = np.arange(6)
    profile = 23/27 + i*(i-1)/20 - i*(i-1)*(i-2)/60
    for reverse in (False, True):
        powers = i if reverse else i[::-1]
        w = np.broadcast_to(8.**powers[:, None], x.shape)
        z = np.zeros_like(x)
        flat = SU.Surface(np.stack((x, y-1, z), -1), 5, 2, weights=w)
        z[:, 2] = (profile[::-1] if reverse else profile)/2
        bent = SU.Surface(np.stack((x, y, z), -1), 5, 2, weights=w)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "asymmetric.step")
            SU.write_step(_shell([flat, bent]), path, full_precision=True)
            shell = step.read_step(path)
        for peak in (.999, 1.001):
            rows, _ = C.edge_metrics(shell, size=peak*C.STRIPE_PITCH)
            edge, = rows
            assert edge["G0"] < 1e-9 and edge["G1"] < 1e-9
            assert (edge["stripeJump"] > 1) == (peak > 1)
            if peak > 1:
                assert abs(edge["stripeJump"] - peak) < 1e-9
                assert edge["pointJump"] == [.33 if reverse else .67, 0., 0.]


def test_cubic_stripe_probe_stays_in_the_middle_gap():
    # Unequal spacings, a shifted parameter and a non-unit angle limit.
    x = np.array([.4, .6, .8, .95])
    t = 5*x-2
    levels = 2.002 * (23/27 + x*x*(1-x))
    probes = C._interior_stripe_probes(t, levels, 5., limit=2.)
    np.testing.assert_allclose(list(probes), [5*2/3-2], rtol=0, atol=1e-13)
    # The outer two spans have only a one-sided stencil. A cubic
    # through these samples overshoots there, outside the middle gap.
    assert not list(C._interior_stripe_probes(t, np.array([.8, .8, 0., .8]), 5.))


def test_asymmetric_stripe_peak_beyond_a_quadratic_probe():
    # A parabola predicts a break at x=.523, where the actual jump is
    # just .99981. The cubic peak in the same gap still needs a check.
    def height(x, y):
        return (1.0001 - (x-.54)**2*(1 + 1.5*(x-.54))) * y*y/2

    flat = _graph(lambda x, y: 0., 0., 1., -1., 0.)
    upper = _graph(height, 0., 1., 0., 1.)
    rows, _ = C.edge_metrics(_shell([flat, upper]), samples=4, size=C.STRIPE_PITCH)
    assert abs(rows[0]["stripeJump"] - 1.0001) < 1e-10
    assert rows[0]["pointJump"] == [.54, 0., 0.]


def test_cubic_stripe_prediction_needs_a_measured_break():
    # At x=.2, .4, .6, .8 the quartic agrees with a cubic peaking
    # at 1.001. At the proposed site the actual jump is below one.
    from math import comb

    def jump(x):
        cubic = 1.001 - (x-.46)**2*(1 + 1.5*(x-.46))
        return cubic - 2*(x-.2)*(x-.4)*(x-.6)*(x-.8)

    t = np.linspace(0., 1., 5)
    basis = np.array([comb(4, i)*t**i*(1-t)**(4-i) for i in range(5)]).T
    x, y = np.meshgrid(1.2*t, [0., .5, 1.], indexing="ij")
    z = np.zeros_like(x)
    z[:, 2] = np.linalg.solve(basis, jump(1.2*t)/2)
    upper = SU.Surface(np.stack((x, y, z), -1), 4, 2)
    flat = _graph(lambda x, y: 0., 0., 1.2, -1., 0.)
    rows, _ = C.edge_metrics(_shell([flat, upper]), samples=5, size=C.STRIPE_PITCH)
    edge, = rows
    assert len(edge["points"]) == 5 and edge["pointJump"] == [.46, 0., 0.]
    assert abs(edge["stripeJump"] - jump(.46)) < 1e-10
    assert edge["stripeJump"] < 1


def test_chord_peak_uses_both_parameter_and_physical_spacing():
    # A quarter of the parameter span covers two fifths of the
    # straight edge. Its physical midpoint is at one third in t.
    t = np.array([-3., -1., 5.])
    jump = np.array([0., 4*.4*.6*1.001, 0.])
    xyz = np.zeros((3, 3))
    xyz[:, 0] = [0., 2., 5.]
    for indices in ([0, 1, 2], [0, 1, 1, 2]):
        # A second probe one ulp from the peak must not obscure it.
        sites = t[indices]
        if len(sites) == 4:
            sites[2] = np.nextafter(sites[1], sites[3])
        probes = C._interior_stripe_probes(sites, jump[indices], 8., points=xyz[indices])
        np.testing.assert_allclose(list(probes), [-3 + 8/3], rtol=0, atol=1e-14)
    for x in (0., 5., 1.e-18):
        xyz[1, 0] = x
        assert not list(C._interior_stripe_probes(t, jump, 8., points=xyz))


def test_interior_stripe_prediction_cannot_fail_a_flat_peak():
    # A parabola through three samples overshoots one stripe, but
    # the actual curvature 1 - (2x-1)^4 never exceeds one.
    flat = _graph(lambda x, y: 0., 0., 1., -1., 0.)
    x, y = np.meshgrid(np.linspace(0., 1., 5), [0., .5, 1.], indexing="ij")
    z = np.zeros_like(x)
    z[1::2, 2] = 1.
    bent = SU.Surface(np.stack((x, y, z), axis=-1), 4, 2)
    rows, _ = C.edge_metrics(_shell([flat, bent]), size=.99995*C.STRIPE_PITCH)
    assert abs(rows[0]["stripeJump"] - .99995) < 1e-10


def test_native_plane_keeps_the_spline_end_check_after_step():
    import tempfile
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_Plane
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt
    from loadpath import step

    plane = Geom_Plane(gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)))
    flat = BRepBuilderAPI_MakeFace(plane, 0., 1., -1., 0., 1e-7).Face()
    # At y=0 the plane contributes zero and the spline contributes
    # .2 times the cube of distance from the opposite end.
    x, y = np.meshgrid(np.linspace(0., 1., 4), [0., .5, 1.], indexing="ij")
    for end in (0, -1):
        z = np.zeros_like(x)
        z[end, 2] = .1
        w = None
        if end:
            # Make the patch rational but keep the straight edge affine.
            # Doubling the third row's weight doubles its contribution.
            w = np.ones_like(x)
            w[:, 2] = 2.
            z[end, 2] /= 2
        patch = SU.Surface(np.stack((x, y, z), -1), 3, 2, weights=w)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "plane.step")
            SU.write_step(_shell([patch, flat] if end else [flat, patch]), path, full_precision=True)
            shell = step.read_step(path)
        for peak in (.999, 1.001):
            rows, _ = C.edge_metrics(shell, size=peak*C.STRIPE_PITCH/.2)
            edge, = rows
            assert edge["G0"] < 1e-7 and edge["G1"] < 1e-7
            assert (edge["stripeJump"] > 1) == (peak > 1)
            assert edge["stripeJump"] < peak


def test_rational_join_confirms_a_marginal_jump_inside_either_end():
    # The sheets meet at y=0 with curvature jump .2*(1-X)^p, where
    # X=r*s/(1-s+r*s) is distance from the edited end in space.
    for p, r, end in ((2, 4., 0), (5, 16., -1)):
        x, y = np.meshgrid(np.linspace(0., 1., p+1), [0., .5, 1.], indexing="ij")
        w = np.broadcast_to(r**np.arange(p+1)[:, None], x.shape)
        if end:
            w = w[::-1]
        z = np.zeros_like(x)
        flat = SU.Surface(np.stack((x, y-1, z), -1), p, 2, weights=w)
        z[end, 2] = .1
        bent = SU.Surface(np.stack((x, y, z), -1), p, 2, weights=w)
        shell = _shell([s.insert_knots(u=[.5]) for s in (flat, bent)])
        for peak in (.999, 1.001):
            rows, _ = C.edge_metrics(shell, size=peak*C.STRIPE_PITCH/.2)
            edge, = rows
            assert len(edge["points"]) == 12 and edge["G1"] < 1e-10
            assert (edge["stripeJump"] > 1) == (peak > 1)
            if peak > 1:
                # Use the midpoint in edge parameter after mapping
                # the threshold crossing back from the rational map.
                zc = (peak**(1/p)-1)/r
                s = zc/(1+zc)/2
                expected = peak*((1-s)/(1-s+r*s))**p
                assert abs(edge["stripeJump"]-expected) < 1e-10


def test_rational_end_overshoot_is_checked_on_the_surface():
    from unittest.mock import patch

    # The break is .9999*(1-X²) stripes. It flattens at the end,
    # where extrapolating the reciprocal root predicts a crossing.
    def weighted(surface):
        w = np.broadcast_to(4.**np.arange(4)[:, None], (4, 4))
        return SU.Surface(surface.poles, 3, 3, weights=w)

    lower = weighted(_graph(lambda x, y: 0., 0., 1., -1., 0.))
    upper = weighted(_graph(lambda x, y: (1-x*x)*y*y/2, 0., 1., 0., 1.))
    with patch.object(C, "_edge_samples", wraps=C._edge_samples) as sample:
        rows, _ = C.edge_metrics(_shell([lower, upper]), size=.9999*C.STRIPE_PITCH)
    first, second = (call.kwargs["params"][0] for call in sample.call_args_list)
    np.testing.assert_array_equal(second[:-1], first)
    u = second[-1]
    assert 0 < u < min(first)
    expected = .9999*(1-(4*u/(1+3*u))**2)
    assert abs(rows[0]["stripeJump"]-expected) < 1e-10 and rows[0]["stripeJump"] < 1


def test_rational_end_prediction_needs_a_finite_positive_intercept():
    # A vanishing second sample has no reciprocal. A rapid drop
    # from .9 to .1 would fit a pole between the vertex and first site.
    assert C._rational_end_gap(0., 1., .1, .2, .9, 0.) is None
    assert C._rational_end_gap(0., 1., .1, .2, .9, .1) is None
    # The same model on a reversed, translated edge.
    gap = C._rational_end_gap(5., 1., 4., 3., 5/6, .5)
    assert abs(gap + 4/7) < 1e-14


def test_rational_speed_cannot_hide_a_terminal_curvature_break():
    import tempfile
    from loadpath import step

    # Common weights r^i replace x by r*u/(1-u+r*u). The two sheets
    # still meet tangentially, with curvature jump .2*(1-x)^p or .2*x^p.
    for p, r, end in [(2, 4., 0), (5, 32., -1)]:
        x, y = np.meshgrid(np.linspace(0., 1., p+1), [0., .5, 1.], indexing="ij")
        z = np.zeros_like(x)
        w = np.broadcast_to(r**np.arange(p+1)[:, None], x.shape)
        if end:
            w = w[::-1]
        flat = SU.Surface(np.stack((x, y-1, z), axis=-1), p, 2, weights=w)
        z[end, -1] = .1
        bent = SU.Surface(np.stack((x, y, z), axis=-1), p, 2, weights=w)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "weighted.step")
            SU.write_step(_shell([flat, bent]), path, full_precision=True)
            shell = step.read_step(path)
        report = C.check(shell, target="A+", detail=True)
        edge, = report["edges"]
        n = p + 1 + p % 2
        inset = (1 + np.polynomial.chebyshev.chebpts1(n)[0]) / (2*(n+1))
        assert edge["G1"] < 1e-10 and abs(edge["G2"] - .2*(1-inset)**p) < 1e-10
        assert edge["stripeJump"] > 1 and report["counts"]["fail"]["kink"] == 1
        assert report["class"] == "none" and report["counts"]["graded"] == 1

    # An interior weight alone can suppress the end basis. Both
    # endpoint weights and the first adjacent weight are one.
    x, y = np.mgrid[0:1:4j, 0:1:3j]
    w = np.ones_like(x)
    w[2] = 1024.
    z = np.zeros_like(x)
    flat = SU.Surface(np.stack((x, y-1, z), axis=-1), 3, 2, weights=w)
    z[0, -1] = .1
    bent = SU.Surface(np.stack((x, y, z), axis=-1), 3, 2, weights=w)
    edge, = C.edge_metrics(_shell([flat, bent]))[0]
    # The first regular site at 1/13 sees less than 5% of the peak.
    assert .19 < edge["G2"] <= .2 and edge["stripeJump"] > 1


def test_rational_speed_can_hide_an_interior_curvature_break():
    import tempfile
    from loadpath import step

    # x = 8u/(1+7u). The jump .5 B1^5(x) peaks at x=.2, between
    # the end probes and the first uniform site (x=.4).
    x, y = np.mgrid[0:1:6j, 0:1:3j]
    for reverse in (False, True):
        w = np.broadcast_to(8.**np.arange(6)[:, None], x.shape)
        z = np.zeros_like(x)
        if reverse:
            w = w[::-1]
        flat = SU.Surface(np.stack((x, y-1, z), axis=-1), 5, 2, weights=w)
        z[-2 if reverse else 1, -1] = .25
        bent = SU.Surface(np.stack((x, y, z), axis=-1), 5, 2, weights=w)
        pair = [flat, bent]
        if reverse:
            pair = [s.insert_knots(u=[.5]) for s in pair]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "interior.step")
            SU.write_step(_shell(pair), path, full_precision=True)
            shell = step.read_step(path)
        report = C.check(shell, detail=True)
        edge, = report["edges"]
        assert edge["G1"] < 1e-10 and abs(edge["G2"] - .5*.8**4) < 1e-10
        assert edge["pointJump"] == [.8 if reverse else .2, 0., 0.]
        assert edge["stripeJump"] > 1 and report["counts"]["fail"]["kink"] == 1
        assert report["class"] == "none"
        # Reusing the finer grid's geometry must preserve the weight peak.
        inspection = C._Inspection(shell)
        C.check(inspection, samples=36, faces=False)
        assert C.check(inspection, detail=True, faces=False)["edges"] == report["edges"]


def test_turning_weight_probes_match_scalar_spline_on_clipped_pieces():
    from scipy.interpolate import BSpline
    from scipy.optimize import brentq

    # The right piece starts at a fivefold knot. The two slopes there
    # differ. Use the full spline as a reference for both clipped pieces.
    knots = np.r_[[0.]*6, [.375]*5, .625, [1.]*6]
    weights = [1., 8., 1., 1., 2., 1., 4., 1., 16., 1., 2., 1.]
    spline = BSpline(knots, weights, 5)
    work = np.full((2, 6), np.nan)
    for x in (.375, .625, np.nextafter(.375, 0.), 1., 0.):
        pair = C._weight_value_slope(spline.t, 5, spline.c, x, work)
        np.testing.assert_allclose(pair, [spline(x), spline(x, 1)], rtol=1e-13, atol=1e-13)

    memo = {}
    for a, b in ((.125, .375), (.375, .875), (.875, .375)):
        def residual(s, i):
            x = a + (b-a)*s
            return 5*s - i + s*(1-s)*(b-a)*spline(x, 1)/spline(x)

        expected = [brentq(residual, 0., 1., args=(i,), xtol=np.finfo(float).eps) for i in range(1, 5)]
        sites = C._rational_weight_modes(spline.t, 5, spline.c, a, b, memo)
        assert C._rational_weight_modes(spline.t, 5, spline.c.copy(), a, b, memo) is sites
        np.testing.assert_allclose(sites, expected, rtol=0., atol=1e-14)


def _check_rational_peak_after_step(weights, height, peak, positions):
    import tempfile
    from loadpath import step

    degree = len(weights) - 1
    x, y = np.mgrid[0:1:len(weights)*1j, 0:1:3j]
    w = np.broadcast_to(np.array(weights)[:, None], x.shape)
    for reverse in (False, True):
        if reverse:
            w = w[::-1]
        h = np.zeros_like(x)
        flat = SU.Surface(np.stack((x, y-1, h), -1), degree, 2, weights=w)
        h[-2 if reverse else 1, -1] = height
        bent = SU.Surface(np.stack((x, y, h), -1), degree, 2, weights=w)
        pair = [flat, bent]
        if reverse:
            pair = [s.insert_knots(u=[.25, .75]) for s in pair]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "weight.step")
            SU.write_step(_shell(pair), path, full_precision=True)
            shell = step.read_step(path)
        report = C.check(shell, target="A+", detail=True)
        edge, = report["edges"]
        assert edge["G1"] < 1e-10 and abs(edge["G2"] - peak) < 1e-12
        assert edge["pointJump"] == [positions[reverse], 0., 0.]
        assert edge["stripeJump"] > 1 and report["counts"]["fail"]["kink"] == 1
        assert report["class"] == "none"


def test_interior_weight_peak_hides_a_break_despite_equal_end_weights():
    from scipy.optimize import brentq

    # R1 = 5u(1-u)^4 / (1 + 630u²(1-u)^3). Along the join the
    # transverse curvature is 2 R1. Its maximum in odds z = u/(1-u)
    # solves 640z² + 20z³ + 15z⁴ + 4z⁵ = 1, at physical x = 1/5.
    z = brentq(lambda z: z*z*(640 + z*(20 + z*(15 + 4*z))) - 1, 0., 1.)
    u = z/(1+z)
    peak = 10*u*(1-u)**4 / (1 + 630*u**2*(1-u)**3)
    _check_rational_peak_after_step([1., 1., 64., 1., 1., 1.], 1., peak, (.2, .8))


def test_monotone_weights_can_hide_a_curvature_break():
    from scipy.optimize import brentq

    # With weights (1, 2, 192, 256), the transverse curvature (5/3) R1
    # is 10z / (1 + 6z + 576z² + 256z³) in odds z = u/(1-u).
    # Its maximum is at physical x = 1/3, far from the site predicted
    # by a constant ratio between successive weights.
    z = brentq(lambda z: z*z*(576 + 512*z) - 1, 0., 1.)
    peak = 10*z / (1 + 6*z + 576*z*z + 256*z**3)
    _check_rational_peak_after_step([1., 2., 192., 256.], 5/6, peak, (.33, .67))


def test_geometric_weights_need_a_bezier_span_for_the_shortcut():
    # A simple interior knot changes the Bernstein coefficients on
    # the left span from (1, 2, 4, 8) to (1, 2, 3, 4.5).
    w = 2.**np.arange(5)
    ends = np.repeat([0., 1.], 4)
    assert not list(C._rational_weight_modes(ends, 3, w[:4], .125, .875))
    t = np.insert(ends, 4, .5)
    memo = {}
    sites = C._rational_weight_modes(t, 3, w, 0., .5, memo)
    assert len(sites) == 2
    z = sites[0] / (1-sites[0])
    assert abs(9*z*z + 9*z**3 - 1) < 1e-12
    for knots, weights in ((np.insert(ends, 4, .75), w), (t, w[::-1])):
        other = C._rational_weight_modes(knots, 3, weights, 0., .5, memo)
        assert other != sites
        assert other == C._rational_weight_modes(knots, 3, weights, 0., .5)


def test_opposite_rational_speeds_hide_a_break_between_knots():
    import tempfile
    from loadpath import step

    # Two quintics meet at u=.5. Their weights grow by 8 and then
    # shrink by 8, so the two ends of the join have identical weights.
    # On the first piece X=2x=8t/(1+7t), t=2u. The curvature jump
    # .5 B1^5(X) peaks at X=.2, hence x=.1, or x=.9 on the mirror.
    x, y = np.mgrid[0:1:11j, 0:1:3j]
    knots = [0.]*6 + [.5]*5 + [1.]*6
    i = np.arange(11)
    w = np.broadcast_to(8.**np.minimum(i, 10-i)[:, None], x.shape)
    for reverse in (False, True):
        z = np.zeros_like(x)
        flat = SU.Surface(np.stack((x, y-1, z), -1), 5, 2, uknots=knots, weights=w)
        z[-2 if reverse else 1, -1] = .25
        bent = SU.Surface(np.stack((x, y, z), -1), 5, 2, uknots=knots, weights=w)
        pair = [flat, bent]
        if reverse:
            pair = [s.insert_knots(u=[.25, .75]) for s in pair]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pieces.step")
            SU.write_step(_shell(pair), path, full_precision=True)
            shell = step.read_step(path)
        report = C.check(shell, target="A+", detail=True)
        edge, = report["edges"]
        assert edge["G1"] < 1e-10 and abs(edge["G2"] - .5*.8**4) < 1e-10
        assert edge["pointJump"] == [.9 if reverse else .1, 0., 0.]
        assert edge["stripeJump"] > 1 and report["counts"]["fail"]["kink"] == 1
        assert report["class"] == "none"


def test_degree_elevation_keeps_rational_curvature_peaks_after_step():
    import tempfile
    from loadpath import step

    # One quintic, or two joined at a fivefold knot with opposite
    # progressions. B1^5 peaks at .2 and B2^5 at .4 on the first
    # half, so both physical peaks lie at x=.2. Elevating the degree
    # preserves the height and the jump 2h at y=0.
    for pieces, degree, peak in [(1, 8, .8**4), (2, 7, 10*.4**2*.6**3)]:
        n = 5*pieces
        i, j = np.mgrid[:n+1, :3]
        x, y = i/n, j/2
        w = 2.**(i if pieces == 1 else np.minimum(i, n-i))
        knots = [0.]*6 + [.5]*(n-5) + [1.]*6
        for h in (.09, .07):
            z = np.zeros_like(x)
            flat = SU.Surface(np.stack((x, y-1, z), -1), 5, 2, uknots=knots, weights=w)
            z[pieces, -1] = h/peak
            bent = SU.Surface(np.stack((x, y, z), -1), 5, 2, uknots=knots, weights=w)
            pair = []
            for patch in (flat, bent):
                g = patch.geom.Copy()
                if pieces == 2:
                    g.UReverse()
                g.IncreaseDegree(degree, 2)
                pair.append(SU.Surface.from_geom(g))
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "elevated.step")
                SU.write_step(_shell(pair), path, full_precision=True)
                shell = step.read_step(path)
            report = C.check(shell, target="A+", detail=True)
            edge, = report["edges"]
            assert edge["G1"] < 1e-10 and abs(edge["G2"] - 2*h) < 1e-12
            assert edge["pointJump"] == [.2, 0., 0.]
            assert (edge["stripeJump"] > 1) == (h == .09)
            assert report["class"] == ("none" if h == .09 else "A+")


def test_elevated_weight_derivative_at_a_cut_next_to_a_knot():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace

    # X = 8u/(1+7u) reaches .5 at the cut. Expanding B1^5(2X)
    # gives coefficients 2i*(-1)^(i+1). The inward knot span at
    # the cut is too short to difference the two clamped weights.
    i, j = np.mgrid[:6, :3]
    end = 1/9
    faces = []
    for a, b in ((0., .5), (.5, 1.)):
        z = .235*2*i*(-1.)**(i+1+j) if a else np.zeros_like(i)
        g = SU.Surface(np.stack((i/5, j-1, z), -1), 5, 2, weights=8.**i).geom
        g.IncreaseDegree(7, 2)
        s = SU.Surface.from_geom(g).insert_knots(u=[np.nextafter(end, 0.)])
        faces.append(BRepBuilderAPI_MakeFace(s.geom, 0., end, a, b, 1e-7).Face())
    edge, = C.check(_shell(faces), detail=True)["edges"]
    assert abs(edge["G2"] - .47*.8**4) < 1e-12
    assert edge["stripeJump"] > 1


def test_rational_speed_on_a_partial_interior_join():
    import tempfile
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from loadpath import step

    # Same jump .5 B1^5(x) along v=.5, trimmed at u=1/9 where x=.5.
    # Its peak at x=.2 is now 2/5 of the way along the retained edge.
    x, y = np.mgrid[0:1:6j, -1:1:3j]
    w = 8.**(5*x)
    z = np.zeros_like(x)
    faces = []
    for a, b in ((0., .5), (.5, 1.)):
        if a:
            z[1] = [.25, -.25, .25]
        patch = SU.Surface(np.stack((x, y, z), axis=-1), 5, 2, weights=w)
        faces.append(BRepBuilderAPI_MakeFace(patch.geom, 0., 1/9, a, b, 1e-7).Face())
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "partial.step")
        SU.write_step(_shell(faces), path, full_precision=True)
        shell = step.read_step(path)
    edge, = C.check(shell, detail=True)["edges"]
    assert abs(edge["G2"] - .5*.8**4) < 1e-10
    assert edge["pointJump"] == [.2, 0., 0.]


def test_polynomial_transverse_speed_can_hide_a_curvature_break():
    import tempfile
    from loadpath import step

    # X=x+shear*v, y=r*v*(1-v)+v² and z=h*2x(1-x)*v². At v=0 the
    # normal curvature 4h*x*(1-x)/r² peaks at 1/33 from the slow
    # end for r=(1+31x)/32, independent of shear along the join.
    x, v = np.mgrid[0:1:3j, 0:1:3j]
    z = np.zeros_like(x)
    flat = SU.Surface(np.stack((x, v-1, z), -1), 2, 2)
    z[1, 2] = .18/32
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "speed.step")
        for reverse, shear in ((False, 0.), (True, .125)):
            y = v.copy()
            y[:, 1] *= (1 + 31*(1-x[:, 1] if reverse else x[:, 1]))/32
            bent = SU.Surface(np.stack((x + shear*v, y, z), -1), 2, 2)
            for face in (bent, bent.insert_knots(u=[.25, .75])):
                SU.write_step(_shell([flat, face]), path, full_precision=True)
                report = C.check(step.read_step(path), detail=True)
                edge, = report["edges"]
                assert edge["G1"] < 1e-10 and abs(edge["G2"] - .18) < 1e-10
                assert edge["pointJump"] == [.97 if reverse else .03, 0., 0.]
                assert edge["stripeJump"] > 1 and report["class"] == "none"


def test_trimmed_polynomial_join_keeps_only_the_retained_speed_peak():
    import tempfile
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from loadpath import step

    # For t=2v-1 the upper patch has y=r*t+(1-r)*t² and
    # z=2h*x*(1-x)*t². Cutting the join at v=.5 leaves the peak
    # at x=1/33 in the original parameter, even after trimming x.
    x, v = np.mgrid[0:1:3j, 0:1:3j]
    flat = SU.Surface(np.stack((x, v-1, np.zeros_like(x)), -1), 2, 2)
    r = (1+31*x[:, 0])/32
    y = np.column_stack((1-2*r, r-1, np.ones_like(r)))
    z = np.zeros_like(x)
    z[1] = np.array([1., -1., 1.])*(.19/32)
    bent = SU.Surface(np.stack((x, y, z), -1), 2, 2)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "partial.step")
        for start in (0., .125):
            faces = [BRepBuilderAPI_MakeFace(p.geom, start, .75, low, 1., 1e-7).Face()
                     for p, low in ((flat, 0.), (bent, .5))]
            SU.write_step(_shell(faces), path, full_precision=True)
            report = C.check(step.read_step(path), target="A", detail=True)
            edge, = report["edges"]
            assert edge["G1"] < 1e-10
            assert report["pass"] == (start > 0.)
            if start == 0.:
                assert abs(edge["G2"] - .19) < 1e-10
                assert edge["pointJump"] == [.03, 0., 0.]


def test_piecewise_polynomial_speed_at_a_double_knot_after_step():
    import tempfile
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from loadpath import step

    # Two quadratic pieces share a slow row at x=3/8. The two outside
    # speeds are equal. In either local coordinate s measured away from
    # the knot, r=(1+31s)/32 and 4h*s*(1-s)/r² peaks at s=1/33.
    x, v = np.mgrid[0:1:3j, 0:1:3j]
    flat = SU.Surface(np.stack((x, v-1, np.zeros_like(x)), -1), 2, 2)
    x, y = np.meshgrid([0., .1875, .375, .6875, 1.], [0., .5, 1.], indexing="ij")
    y[:, 1] *= [1., 33/64, 1/32, 33/64, 1.]
    knots = [0.]*3 + [.375]*2 + [1.]*3
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "pieces.step")
        for row, point, interval in ((1, .36, (0., .375-1/256)), (3, .39, (.375+1/256, 1.))):
            z = np.zeros_like(x)
            z[row, 2] = .20/32
            bent = SU.Surface(np.stack((x, y, z), -1), 2, 2, uknots=knots)
            # First keep both pieces, then trim away the knot but keep
            # the peak, then remove the peak too.
            refined = bent.insert_knots(u=[.125, .75])
            away = (0., .25) if row == 1 else (.5, 1.)
            for patch, limits in ((bent, (0., 1.)), (refined, interval), (refined, away)):
                surface = patch.geom.Copy()
                lo, hi = limits
                bounds = (lo, hi, 0., 1.)
                if row == 3:
                    # The upper trace runs backwards in V.
                    surface.UReverse()
                    surface.ExchangeUV()
                    bounds = (0., 1., 1-hi, 1-lo)
                faces = [BRepBuilderAPI_MakeFace(flat.geom, lo, hi, 0., 1., 1e-7).Face(),
                         BRepBuilderAPI_MakeFace(surface, *bounds, 1e-7).Face()]
                SU.write_step(_shell(faces), path, full_precision=True)
                report = C.check(step.read_step(path), target="A", detail=True)
                edge, = report["edges"]
                assert edge["G1"] < 1e-10
                assert report["pass"] == (limits == away)
                if limits != away:
                    assert abs(edge["G2"] - .20) < 1e-10
                    assert edge["pointJump"] == [point, 0., 0.]


def test_interior_polynomial_speed_minimum_after_step():
    import tempfile
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from loadpath import step

    # y=h(x)*v*(1-v)+v² with h=m+(x-c)². After removing the varying
    # shear along the join, normal curvature is .18*m²/h² at v=0.
    x, v = np.mgrid[0:1:3j, 0:1:3j]
    flat = SU.Surface(np.stack((x, v-1, np.zeros_like(x)), -1), 2, 2)

    def dip(c, m):
        y, z = v.copy(), np.zeros_like(x)
        y[:, 1] *= m + np.array([c*c, c*(c-1), (1-c)**2])
        z[:, 2] = .09*m*m
        return SU.Surface(np.stack((x + .5*x*v, y, z), -1), 2, 2)

    bent = dip(13/32, 1/256)
    split = bent.insert_knots(u=[.25, .75, .75])
    # Near the end only the far tangent to h reaches zero on [0,1].
    near = dip(1/64, 1/32)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "dip.step")
        for patch, lo, peak in ((bent, 0., .41), (split, .125, .41),
                                (split, .625, None), (near, 0., .02)):
            faces = [BRepBuilderAPI_MakeFace(p.geom, lo, 1., 0., 1., 1e-7).Face()
                     for p in (flat, patch)]
            SU.write_step(_shell(faces), path, full_precision=True)
            report = C.check(step.read_step(path), target="A", detail=True)
            edge, = report["edges"]
            assert edge["G1"] < 1e-10
            assert report["pass"] == (peak is None)
            if peak is not None:
                assert abs(edge["G2"] - .18) < 1e-10
                assert edge["pointJump"] == [peak, 0., 0.]


def test_transverse_rate_removes_shear_and_weight_derivatives():
    # D = 3*T + V. Only V dot (D' - 3*T') contributes to the rate.
    T, dT = np.array([[2., 0., 0.], [0., 2., -.5]])
    D, dD = 3*T + [0., 3., 4.], 3*dT + [10., 4., -2.]
    trace = np.array([T, dT])
    inward = np.array([D, dD])
    assert C._transverse_rate(trace, inward) == (25., 4.)
    assert C._transverse_rate(np.zeros_like(trace), inward) == (0., 0.)

    # Encode the same derivatives in homogeneous coordinates, with
    # nonconstant weights in both directions and a mixed derivative.
    P = np.array([17., -3., 5.])
    w, u, uu, v, uv = 2., -5., 3., 7., -4.
    trace = np.array([np.r_[w*P, w], np.r_[w*T + u*P, u],
                      np.r_[w*dT + 2*u*T + uu*P, uu]])
    inward = np.array([np.r_[w*D + v*P, v],
                       np.r_[w*dD + u*D + v*T + uv*P, uv]])
    assert C._transverse_rate(trace, inward) == (25., 4.)


def test_compressed_rows_keep_strict_limits_and_order_at_both_ends():
    # Unequal spans. The left product is exactly the limit at 4,
    # and the right one at 1. Interleave both ends with an interior peak.
    x = np.array([1., 0., .5, 1., 0., 1., 0.])
    first = np.zeros((len(x), 3))
    first[:, 1] = -1.
    second = np.zeros_like(first)
    second[:, 2] = [-2., 4., 20., 1., -5., np.nextafter(1., 2.), np.nextafter(4., 5.)]
    left, right = C._compressed_rows(x, first, second, 0., 1., .5, 2., 2.)
    np.testing.assert_array_equal(left, [4, 6])
    np.testing.assert_array_equal(right, [0, 5])
    # A NaN in a different component must still request NumPy replay.
    second[2, 1] = np.nan
    assert C._compressed_rows(x, first, second, 0., 1., .5, 2., 2.) is None


def test_projected_steps_keep_small_offsets_across_repeated_knots():
    from scipy.interpolate import BSpline

    t = [-2., -2., -2., 0., 0., 1., 4., 4., 4.]
    basis = BSpline(t, np.eye(6), 2)
    w = np.array([1., 2., 3., 1., 2., 1.])
    poles = np.zeros((3, 6, 3))
    poles[1, :, 0] = 1.
    poles[1, :, 1] = np.arange(6)
    poles[2] = 3*poles[1]
    # Only the offset from the triple step should survive projection.
    offset = np.arange(1., 7.)*2.**-47
    poles[2, :, 1] += offset
    project = C._projected_steps(basis, poles, w)
    for u in (-2., -.25, 0., .25, 1., 3., 4.):
        row = basis(u)*w
        expected = (row @ offset)/row.sum()
        projected, = project(u, 0)
        np.testing.assert_allclose(projected, [0., expected, 0.], rtol=1.e-14, atol=0.)

    # The last Bernstein numerator fits uint64 but not int64. Rounding
    # before projection erases the first pole's entire contribution.
    basis = BSpline([0., 0., 0., 1., 1., 1.], np.eye(3), 2)
    poles = poles[:, :3].copy()
    poles[2] = 3*poles[1]
    poles[2, 0, 1] += 1.
    project = C._projected_steps(basis, poles, None)
    np.testing.assert_array_equal(project(1-2.**-32, 0), [[0., 2.**-64, 0.]])


def test_projected_steps_prepare_once_per_span():
    from scipy.interpolate import BSpline
    from unittest.mock import patch

    # A Bezier span followed by two unequal B-spline spans. The
    # Greville abscissae reproduce u, even one float from a knot.
    t = [-.375]*5 + [.125]*4 + [.75] + [2.25]*5
    basis = BSpline(t, np.eye(10), 4)
    poles = np.zeros((3, 10, 3))
    poles[1, :, 0] = 1.
    poles[2, :, 1] = [sum(t[i+1:i+5])/4 for i in range(10)]
    with patch.object(C, "_integer_basis", wraps=C._integer_basis) as prepare:
        project = C._projected_steps(basis, poles, None)
        for u in (-.375, 0., np.nextafter(.125, 0.), .125, .5, .75, 1., 2.25):
            np.testing.assert_array_equal(project(u, 0), [[0., u, 0.]])
        assert prepare.call_count == 3


def test_compressed_mixed_derivatives_preserve_a_sheared_graph():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace

    # S = (t + y/2, y, 2t + t²y), y = hv + (1-h)v². At v=0,
    # Suv.z = 2h t t' and Suvv = 2(1-h)/h * Suv. The latter must
    # cancel in the reduced chart even when the pole steps are tiny.
    h = 1/1024
    a = np.arange(3)[:, None]/2
    y = np.broadcast_to([0., h/2, 1.], (3, 3))
    poles = np.stack((a+y/2, y, 2*a+np.array([0., 0., 1.])[:, None]*y), -1)
    u = np.array([1/3, .5, 2/3])
    for r in (1., 2.):
        # Weights 1,r,r² replace u by t = ru/(1-u+ru).
        w = np.broadcast_to(r**np.arange(3)[:, None], y.shape)
        patch = SU.Surface(poles, 2, 2, weights=None if r == 1 else w)
        if r == 1:
            patch = patch.insert_knots(u=[.5])
        face = BRepBuilderAPI_MakeFace(patch.geom, 1.e-7).Face()
        ev = C._face_eval(face)
        uv = np.column_stack((u, np.zeros_like(u)))
        left = np.zeros_like(uv, bool)
        D = ev.derivs(uv, left)
        C._compressed_partials(face, ev, uv, left, D)
        expected = 2*h*r*r*u/(1-u+r*u)**3
        np.testing.assert_allclose(D[1, 1][:, 2], expected, rtol=1.e-14)
        np.testing.assert_allclose(D[1, 2], 0., atol=1.e-14)


def test_compressed_join_preserves_a_smooth_parabolic_section():
    # Both patches lie on z=x/4+y/2+y²/128. Above y=0 the parameter
    # y=6(v²+h*v*(1-v)) has small speed but large acceleration at v=0.
    def panel(y, square):
        poles = [[[12*i, a, 3*i+a/2+b/128] for a, b in zip(y, square)] for i in range(2)]
        return SU.Surface(np.array(poles), 1, len(y)-1)

    h = 1/512
    lower = panel([-6., -3., 0.], [36., 0., 0.])
    upper = panel([0., 1.5*h, 1+2*h, 3+1.5*h, 6.], [0., 0., 6*h*h, 18*h, 36.])
    report = C.check(_shell([lower, upper]), target="A+", detail=True)
    edge, = report["edges"]
    assert edge["combKink"] < 1 and report["class"] == "A+"


def test_compressed_join_with_rotating_tangent_plane():
    # z = (3/4 + x/16)y + y²/128, x = 12u. Above the seam, y =
    # 6(v²+h v(1-v)), h = m + 3(3u-1)²/16. At the minimum near 1/3
    # the transverse pole steps cancel. Adding 9m³ v³(1-v)/512
    # changes k' there by 1/8192, just over one degree on this part.
    def patch(sign, h, edit=0.):
        # Products in degree-four Bernstein form along the seam.
        h = h * np.array([1., 2., 1.])
        scale = np.array([1., 4., 6., 4., 1.])
        a = np.linspace(.75, 1.5, 5)
        b = np.convolve(h, [1., 2., 1.]) / scale
        ab = np.convolve(h, [.75, 2.25, 1.5]) / scale
        zero, one = np.zeros(5), np.ones(5)
        x = np.broadcast_to(np.arange(5)[:, None]*3., (5, 5))
        y = sign*np.column_stack((zero, 1.5*b, one+2*b, 3+1.5*b, 6*one))
        z = sign*np.column_stack((zero, 1.5*ab, a+2*ab, 3*a+1.5*ab, 6*a))
        z += np.column_stack((zero, zero, 6*np.convolve(h, h)/scale, 18*b, 36*one))/128
        z[:, 3] += edit/4
        return SU.Surface(np.stack((x, y, z), -1), 4, 4)

    lower = patch(-1, 1.)
    speeds = [1/512]
    if np.finfo(np.longdouble).eps < np.finfo(float).eps:
        speeds.append(1/1024)
    for m in speeds:
        for edit in (0., 9*m**3/512):
            upper = patch(1, m + np.array([1., -2., 4.])*3/16, edit)
            report = C.check(_shell([lower, upper]), target="A+", detail=True)
            edge, = report["edges"]
            assert (edge["combKink"] > 1) == bool(edit)
            assert report["class"] == ("A" if edit else "A+")

    # Reversing the edge and slowing the transverse coordinate again
    # with geometric weights must preserve both the graph and the break.
    m = 1/4096
    weights = np.broadcast_to(.5**np.arange(5), (5, 5))
    for edit in (0., -9*m**3/512):
        upper = patch(1, m + np.array([1., -2., 4.])*3/16, edit)
        for step, w in ((1, None), (-1, weights)):
            faces = [SU.Surface(f.poles[::step].copy(), 4, 4, weights=w) for f in (lower, upper)]
            report = C.check(_shell(faces), target="A+", detail=True)
            edge, = report["edges"]
            assert (edge["combKink"] > 1) == bool(edit)
            assert report["class"] == ("A" if edit else "A+")

    # With both parameters reversed, the cubic changes k' by
    # n/(4096*144) at u=1/3. The comb angles are 0.988° and 1.005°.
    m = 1/2048
    for n, grade in ((-60, "A+"), (61, "A")):
        upper = patch(1, m + np.array([1., -2., 4.])*3/16, n*m**3/4096)
        faces = [SU.Surface(f.poles[::-1, ::-1].copy(), 4, 4) for f in (lower, upper)]
        report = C.check(_shell(faces), target="A+", detail=True)
        edge, = report["edges"]
        assert (edge["combKink"] > 1) == (grade == "A")
        assert report["class"] == grade


def test_slow_opposing_charts_resolve_both_sides_of_the_comb_limit():
    # y = ±6(v²+h*v*(1-v)), x = 12u ± y/4. The normal section is
    # (15y/16 + y²/128 + delta*v³*(1-v))/(5/4) against y. At y=0 its
    # curvature is .0064 and the cubic changes k' by ±n/900000.
    h = 1/1024
    for n in (-36, 38):
        delta = n*2.**-43
        faces = []
        for sign in (-1, 1):
            y = sign*np.array([0., 1.5*h, 1+2*h, 3+1.5*h, 6.])
            x = np.array([0., 12.])[:, None] + sign*y/4
            z = .75*x + 15*y/16 + np.array([0., 0., 6*h*h, 18*h, 36.])/128
            z[:, 3] += delta/4
            faces.append(SU.Surface(np.stack((x, np.broadcast_to(y, x.shape), z), -1), 1, 4))
        report = C.check(_shell(faces), target="A+", detail=True)
        edge, = report["edges"]
        assert abs(edge["G3"] - 2*abs(n)/900000) < 1.e-7
        assert report["class"] == ("A+" if n == -36 else "A")


def test_transverse_speed_minimum_after_an_initial_rise():
    import tempfile
    from loadpath import step

    # At v=0 the speed across the join is 100*h(u), where
    # h=m+(u-.5)²*(u+.125). Its slope is positive at both ends.
    # The normal curvature .002*m²/h² peaks between regular samples.
    m = 1/1024
    h = m + np.convolve([.25, -.5, .25], [.125, 1.125]) / [1, 3, 3, 1]
    u, v = np.mgrid[0:1:4j, 0:1:3j]
    z = np.zeros_like(u)
    flat = SU.Surface(100*np.stack((u, 2*(v-1), z), -1), 3, 2)
    z[:, 2] = .1*m*m
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rise.step")
        for speed in (h, h[::-1]):
            bent = SU.Surface(100*np.stack((u, v*speed[:, None], z), -1), 3, 2)
            SU.write_step(_shell([flat, bent]), path, full_precision=True)
            shell = step.read_step(path)
            report = C.check(shell, target="A+", detail=True)
            edge, = report["edges"]
            assert edge["G1"] < 1e-10 and abs(edge["G2"] - .002) < 1e-12
            assert edge["pointJump"] == [50., 0., 0.]
            row, = C.edge_metrics(shell)[0]
            np.testing.assert_allclose(row["points"][:, 0], 100*np.arange(1, 13)/13)
            assert edge["stripeJump"] > 1 and report["counts"]["fail"]["kink"] == 1


def test_transverse_speed_minimum_between_two_rises_after_step():
    import tempfile
    from loadpath import step

    # At the join h = m + 16*(u-.5)²*(3/8-(u-.5)²). Speed rises
    # inward from both ends, hiding the dip between two maxima.
    m = 1/1024
    h = m + np.array([.5, 1., -1.5, 1., .5])
    u, v = np.mgrid[0:1:5j, 0:1:3j]
    z = np.zeros_like(u)
    flat = SU.Surface(100*np.stack((u, 2*(v-1), z), -1), 4, 2)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rises.step")
        for bend in (.1, .05):
            z[:, 2] = bend*m*m
            bent = SU.Surface(100*np.stack((u, v*h[:, None], z), -1), 4, 2)
            SU.write_step(_shell([flat, bent]), path, full_precision=True)
            report = C.check(step.read_step(path), target="A+", detail=True)
            edge, = report["edges"]
            # Normal curvature is 2*bend*m²/(100*h²) on the bent side.
            assert edge["G1"] < 1e-10 and abs(edge["G2"] - 2*bend/100) < 1e-12
            assert edge["pointJump"] == [50., 0., 0.]
            assert report["counts"]["fail"]["kink"] == (bend == .1)


def test_two_speed_minima_on_one_step_join():
    import tempfile
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from loadpath import step

    # Quartic speed h = m + (u²-u+d)² has minima at a and 1-a.
    # At v=0 the normal curvature is .22*m²*u/h² or its mirror.
    # The midpoint is stationary too, but misses the larger peak.
    a, m = 13/64, 1/1024
    d = a*(1-a)
    h = m+d*d + np.array([0., -d/2, (1-4*d)/6, -d/2, 0.])
    u, v = np.mgrid[0:1:5j, 0:1:3j]
    flat = SU.Surface(np.stack((u, v-1, np.zeros_like(u)), -1), 4, 2)
    y, z = v.copy(), np.zeros_like(u)
    y[:, 1] *= h
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "dips.step")
        for left, lo, peak in ((False, 0., .8), (True, 0., .2), (True, .5, .8)):
            z[:, 2] = .11*m*m*(1-u[:, 0] if left else u[:, 0])
            bent = SU.Surface(np.stack((u + .5*v, y, z), -1), 4, 2)
            faces = [BRepBuilderAPI_MakeFace(p.geom, lo, 1., 0., 1., 1e-7).Face()
                     for p in (flat, bent)]
            SU.write_step(_shell(faces), path, full_precision=True)
            report = C.check(step.read_step(path), target="A", detail=True)
            edge, = report["edges"]
            assert edge["G1"] < 1e-10
            assert report["pass"] == (lo == .5)
            assert edge["G2"] >= .22*(a if lo == .5 else 1-a) - 1e-10
            assert edge["pointJump"] == [peak, 0., 0.]


def test_two_speed_minima_in_one_sampling_interval_after_step():
    import tempfile
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from loadpath import step

    # Both minima of h = m + ((u-a)*(u-b))² and the maximum between
    # them lie between 1/6 and 1/3. Only the dip at b breaks A.
    a, b, m = 3/16, 9/32, 1/65536
    # Multiply the quadratic in Bernstein form including binomial factors.
    q = np.array([a*b, 2*a*b-a-b, (1-a)*(1-b)])
    h = m + np.convolve(q, q)/[1, 4, 6, 4, 1]
    u, v = np.mgrid[0:1:5j, 0:1:3j]
    flat = SU.Surface(np.stack((u, v-1, np.zeros_like(u)), -1), 4, 2)
    y, z = v.copy(), np.zeros_like(u)
    y[:, 1] *= h
    z[:, 2] = .3*m*m*u[:, 0]
    bent = SU.Surface(np.stack((u + .5*v, y, z), -1), 4, 2)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "close-dips.step")
        for hi, retained in ((1., b), ((a+b)/2, a)):
            faces = [BRepBuilderAPI_MakeFace(p.geom, 0., hi, 0., 1., 1e-7).Face()
                     for p in (flat, bent)]
            SU.write_step(_shell(faces), path, full_precision=True)
            report = C.check(step.read_step(path), target="A", detail=True)
            edge, = report["edges"]
            assert report["pass"] == (hi < b)
            assert edge["G1"] < 1e-10
            # Normal curvature at the retained dip is .6*m²*u/h².
            assert edge["G2"] >= .6*retained - 1e-10
            assert edge["pointJump"] == [round(retained, 2), 0., 0.]


def test_interior_rational_speed_minimum_after_step():
    import tempfile
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from loadpath import step

    # At t=0 the transverse speed after removing shear is H/W.
    # Curvature is 2*A*W/H², so its maximum is near the speed minimum.
    c, m = 13/32, 1/64
    A = .086*m*m
    slow = c + .5*m/(1 + np.sqrt(1 + .25*m))
    peak = c + .5*m/(2 + np.sqrt(4 + .75*m))

    def curvature(x):
        return 2*A*(1 + .5*(x-c))/(m + (x-c)**2)**2

    u, v = np.mgrid[0:1:4j, 0:1:3j]
    flat = SU.Surface(np.stack((u, v-1, np.zeros_like(u)), -1), 3, 2)
    # Cubic Bernstein coefficients of u², H=m+(u-c)² and W=1+.5*(u-c).
    uu = u*(3*u-1)/2
    H, W = m+c*c-2*c*u+uu, 1+.5*(u-c)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rational-dip.step")
        for cut, lo, hi in ((.5, .074, .861), (.5, .625, .861), (0., 0., 1.)):
            # With x=u-t/2 and weight W+t/2, keep t >= 0. Reverse
            # the trace so the constant cut can round by an ulp in STEP.
            t = (v-cut)/(1-cut)
            tt = np.array([1., -1., 1.] if cut else [0., 0., 1.])
            weight = W + .5*t
            x = u + .5*(uu-c*u) + .5*u*t - .5*(W*t + .5*tt)
            y = H*t + (W+.5-H)*tt
            net = np.stack((x, y, A*np.broadcast_to(tt, u.shape)), -1)
            bent = SU.Surface(net/weight[:, :, None], 3, 2, weights=weight)
            if not cut:
                bent = bent.insert_knots(u=[.25, .75])
            bent.geom.UReverse()
            bent.geom.VReverse()
            bent.geom.ExchangeUV()
            faces = [BRepBuilderAPI_MakeFace(flat.geom, lo, hi, 0., 1., 1e-7).Face(),
                     BRepBuilderAPI_MakeFace(bent.geom, 0., 1.-cut, 1.-hi, 1.-lo, 1e-7).Face()]
            SU.write_step(_shell(faces), path, full_precision=True)
            report = C.check(step.read_step(path), target="A", detail=True)
            edge, = report["edges"]
            assert report["counts"]["singularFaces"] == 0
            assert edge["G1"] < 1e-10
            assert report["pass"] == (lo > slow)
            if lo < slow:
                assert curvature(slow)-1e-10 <= edge["G2"] <= curvature(peak)+1e-10
                assert edge["pointJump"] == [.41, 0., 0.]


def test_transverse_weights_use_distinct_roots_for_the_same_spline():
    # For W=1+15u the maxima of u(1-u)/W and u(1-u)/W² differ.
    t = np.r_[0., 0., 0., 1., 1., 1.]
    w = np.array([1., 8.5, 16.])
    memo = {}
    boundary, = C._rational_weight_modes(t, 2, w, 0., 1., memo)
    interior, = C._rational_weight_modes(t, 2, np.ones(3), 0., 1., memo, inward=w)
    assert abs(boundary - 1/5) < 1e-14
    assert abs(interior - 1/17) < 1e-14


def test_transverse_weights_keep_boundary_probes_and_distinguish_both_rows():
    # A=1+c*u. With a constant inward sum, curvature follows
    # u*(1-u)*A, while the boundary factor follows u*(1-u)/A.
    t = np.repeat([0., 1.], 3)
    memo = {}
    for c in (3., 8.):
        w = 1 + c*np.array([0., .5, 1.])
        peak = (c-1 + np.sqrt((c-1)**2 + 3*c))/(3*c)
        for a, b in ((0., 1.), (1., 0.)):
            def sites(inward):
                return C._rational_weight_modes(t, 2, w, a, b, memo, inward=inward)

            boundary, = sites(None)
            assert sites(2*w) == (boundary,)
            keep, extra = sites(np.ones(3))
            assert keep == boundary
            assert abs(a + (b-a)*extra - peak) < 1e-14


def test_transverse_weights_shift_the_peak_on_a_geometric_boundary():
    import tempfile
    from loadpath import step

    # At v=0 the boundary sum A=(1+u)² gives x=2u/(1+u). The next
    # row has B=(1+u)(1+31u)/4, so y_v=B/A. The curvature jump is
    # 4h*u*(1-u)*A/B². Its peak h/2 occurs at u=1/33, x=1/17.
    x, y = np.mgrid[0:1:3j, 0:1:3j]
    z = np.zeros_like(x)
    w = np.broadcast_to([1., 2., 4.], x.shape).T.copy()
    flat = SU.Surface(np.stack((x, y-1, z), -1), 2, 2, weights=w.copy())
    w[:, 1] = np.array([1., 17., 64.])/4
    w[:, 2] = 1.
    z[1, 2] = .36
    bent = SU.Surface(np.stack((x, y, z), -1), 2, 2, weights=w)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "mixed.step")
        for face in (bent, bent.insert_knots(u=[.25, .75])):
            SU.write_step(_shell([flat, face]), path, full_precision=True)
            report = C.check(step.read_step(path), detail=True)
            edge, = report["edges"]
            assert edge["G1"] < 1e-10 and abs(edge["G2"] - .18) < 1e-10
            assert edge["pointJump"] == [round(1/17, 2), 0., 0.]
            assert edge["stripeJump"] > 1 and report["class"] == "none"


def test_transverse_weights_shift_the_interior_curvature_peak():
    import tempfile
    from loadpath import step

    # At v=0, x=u, y_v=(1+31u)/4 and z_v=0. Transverse curvature
    # 4h*u*(1-u)/y_v² peaks at u=1/33 with value h/2.
    x, y = np.mgrid[0:1:3j, 0:1:3j]
    z = np.zeros_like(x)
    flat = SU.Surface(np.stack((x, y-1, z), axis=-1), 2, 2)
    w = np.ones_like(x)
    w[:, 1] = (1 + 31*x[:, 1])/4
    z[1, 2] = .36
    bent = SU.Surface(np.stack((x, y, z), axis=-1), 2, 2, weights=w)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "peak.step")
        for face in (bent, bent.insert_knots(u=[.25, .75])):
            SU.write_step(_shell([flat, face]), path, full_precision=True)
            report = C.check(step.read_step(path), detail=True)
            edge, = report["edges"]
            assert edge["G1"] < 1e-10 and abs(edge["G2"] - .18) < 1e-10
            assert edge["pointJump"] == [round(1/33, 2), 0., 0.]
            assert edge["stripeJump"] > 1 and report["class"] == "none"


def test_transverse_weights_can_hide_a_break_on_a_uniform_boundary():
    import tempfile
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.Geom2d import Geom2d_Line
    from OCP.gp import gp_Dir2d, gp_Pnt2d
    from loadpath import step

    # Along v=0, x=u and z_v=0. Only the first interior row has
    # varying weights, giving y_v=1+16u and z_vv=.2(1-u)².
    x, y = np.mgrid[0:1:3j, 0:1:3j]
    z = np.zeros_like(x)
    flat = SU.Surface(np.stack((x, y-1, z), axis=-1), 2, 2)
    w = np.ones_like(x)
    w[:, 1] = 1 + 16*x[:, 1]
    z[0, -1] = .1
    bent = SU.Surface(np.stack((x, y, z), axis=-1), 2, 2, weights=w)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "transverse.step")
        SU.write_step(_shell([flat, bent]), path, full_precision=True)
        shell = step.read_step(path)
    report = C.check(shell, detail=True)
    edge, = report["edges"]
    s = (1 + np.polynomial.chebyshev.chebpts1(3)[0])/8
    u = s/(9*(1-s) + s)
    assert edge["G1"] < 1e-10 and abs(edge["G2"] - .2*((1-u)/(1+16*u))**2) < 1e-10
    assert edge["stripeJump"] > 1 and report["counts"]["fail"]["kink"] == 1
    assert report["class"] == "none"

    # A slightly off-corner UV trace as on a sewn Carrera hood cell.
    # Retain the probe and measure the actual gap along the tilted line.
    shell = _shell([flat, bent])
    (_, join, a, b, _), = C._topology(shell)[1]
    face = a if C._face_eval(a).rational else b
    offset = C._UV_TOL/2
    curve = Geom2d_Line(gp_Pnt2d(0., offset), gp_Dir2d(1., -offset))
    BRep_Builder().UpdateEdge(join, curve, face, BRep_Tool.Tolerance_s(join))
    assert step.shape_valid(shell)
    row, = C.edge_metrics(shell)[0]
    assert row["stripeJump"] > 1 and row["G0"] > offset

    # Shortening just the plane splits the rational side in two.
    # The shared half still has the same curvature break at u=0.
    half = SU.Surface(np.stack((x/2, y-1, np.zeros_like(x)), axis=-1), 2, 2)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "partial.step")
        SU.write_step(_shell([half, bent]), path, full_precision=True)
        shell = step.read_step(path)
    report = C.check(shell, detail=True)
    edge, = report["edges"]
    u = .5*s/(9*(1-s) + s)
    assert abs(edge["G2"] - .2*((1-u)/(1+16*u))**2) < 1e-10
    assert edge["stripeJump"] > 1 and report["class"] == "none"


def test_rational_interior_trim():
    import tempfile
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from loadpath import step

    # Both sheets extend across the join at v=.5. With weights 4^i,
    # X=4u/(1+3u), Y=2v-1, Z=h(1-X)²Y² on the upper sheet.
    x, y = np.mgrid[0:1:3j, -1:1:3j]
    w = 4**(2*x)
    for h in (.1, .08):
        z = np.zeros_like(x)
        faces = []
        for a, b in ((0., .5), (.5, 1.)):
            if a:
                z[0] = [h, -h, h]
            patch = SU.Surface(np.stack((x, y, z), axis=-1), 2, 2, weights=w)
            faces.append(BRepBuilderAPI_MakeFace(patch.geom, 0., 1., a, b, 1e-7).Face())
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "interior.step")
            SU.write_step(_shell(faces), path, full_precision=True)
            shell = step.read_step(path)
        report = C.check(shell, target="A+", detail=True)
        edge, = report["edges"]
        s = (1 + np.polynomial.chebyshev.chebpts1(3)[0])/8
        assert abs(edge["G2"] - 2*h*(1-s)**2) < 1e-10
        assert (edge["stripeJump"] > 1) == (h == .1)
        assert report["class"] == ("none" if h == .1 else "A+")


def test_trim_at_double_knot_uses_inward_weights():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace

    # Only the retained half has the transverse speed 1+16x. Picking
    # the outer neighbour at the knot would give a constant weight.
    flat = SU.Surface([[[u, v, 0.] for v in (-1., 0.)] for u in (0., 1.)], 1, 1)
    x, y = np.mgrid[0:1:3j, -1:1:5j]
    z, w = np.zeros_like(x), np.ones_like(x)
    z[0, -1] = .1
    w[:, 3] = 1 + 16*x[:, 3]
    net = np.stack((x, y, z), axis=-1)
    knots = [0.]*3 + [.5]*2 + [1.]*3
    for reverse in (False, True):
        # The join runs along v. Mirror the transverse coordinate u.
        order = slice(None, None, -1 if reverse else 1)
        patch = SU.Surface(net[:, order].swapaxes(0, 1), 2, 2,
                           uknots=knots, weights=w[:, order].T)
        a, b = (0., .5) if reverse else (.5, 1.)
        bent = BRepBuilderAPI_MakeFace(patch.geom, a, b, 0., 1., 1e-7).Face()
        edge, = C.edge_metrics(_shell([flat, bent]))[0]
        s = (1 + np.polynomial.chebyshev.chebpts1(3)[0])/8
        v = s/(9*(1-s) + s)
        assert abs(edge["G2"] - .2*((1-v)/(1+16*v))**2) < 1e-10
        assert edge["stripeJump"] > 1


def test_trim_basis_matches_knot_insertion():
    from scipy.interpolate import insert

    # A cut between knots and a cut at a double knot. Compare both
    # one-sided control polygons with explicit cubic knot insertion.
    t = np.array([0.]*4 + [.2, .4, .4, .7] + [1.]*4)
    weights = np.array([1., 3., 2., 5., 13., 1., 8., 4.])
    for x in (.35, .4):
        knots, w, _ = insert(x, (t, weights, 3), 3 - np.count_nonzero(t == x))
        cut = np.searchsorted(knots, x) - 1
        for reverse in (False, True):
            active, basis = C._trim_basis(t, 3, x, reverse)
            indices = cut + (-1 if reverse else 1)*np.arange(4)
            np.testing.assert_allclose(basis @ weights[active], w[indices], rtol=1e-14)


def test_trim_basis_and_bezier_extraction_at_one_ulp_cuts():
    from scipy.interpolate import BSpline

    # A C1 knot with unequal spans. The derivative must use the last
    # two de Boor points before the cut, even on the one-ulp slivers.
    p = 5
    t = np.r_[np.zeros(6), .1, .1001, np.repeat(.63, 4), .8, np.ones(6)]
    basis = BSpline(t, np.eye(len(t)-p-1), p)
    a, b = np.nextafter(.63, [0., 1.])
    for x in (a, .63, b):
        for reverse in (False, True):
            active, rows, slope = C._trim_basis(t, p, x, reverse, with_slope=True)
            # Trapping arithmetic takes the NumPy path, also used without JIT.
            with np.errstate(all="raise"):
                indices, expected, derivative = C._trim_basis(t, p, x, reverse, with_slope=True)
            assert active == indices
            np.testing.assert_array_equal(rows, expected)
            np.testing.assert_array_equal(slope, derivative)
            sign = -1 if reverse else 1
            np.testing.assert_allclose(slope, sign*basis(x, 1)[active], atol=1e-14)

    for interval in ((a, b), (.10002, b), (a, .91)):
        with np.errstate(all="raise"):
            expected = C._bezier_spans(basis, rational=True, interval=interval)
        rows = C._bezier_spans(basis, rational=True, interval=interval)
        np.testing.assert_array_equal(rows, expected)
        np.testing.assert_allclose(rows[[0, -1]], basis(interval), atol=1e-15)


def test_curvature_peak_just_inside_a_knot_on_a_widening_strip():
    import tempfile
    from loadpath import step

    # Across .55 < x < .56 let s run from 0 to 1 (or backwards).
    # y = .01 (1+a s) v, z = .0016 s v². Along v = 0 the tangent
    # plane is flat but G2 = 32s/(1+a s)² peaks at 8/a for s = 1/a.
    # At a=16 the knots and quarter points see at most .32.
    flat = SU.Surface([[[x, y, 0.] for y in (-.05, 0.)] for x in (0., 1.)], 1, 1)
    for start, a, degree, dense in [(0, 16, 2, 399), (1, 20, 5, 799)]:
        profile = [(0., start), (.55, start), (.56, 1-start), (1., 1-start)]
        poles = [[[x, .01*(1+a*s)*v, .0016*s if v == 1 else 0.]
                  for v in (0., .5, 1.)] for x, s in profile]
        strip = SU.Surface(poles, 1, 2, uknots=[0., 0., .55, .56, 1., 1.])
        if degree == 5:
            g = strip.geom.Copy()
            g.IncreaseDegree(5, 2)
            strip = SU.Surface.from_geom(g)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "strip.step")
            SU.write_step(_shell([flat, strip]), path, full_precision=True)
            shell = step.read_step(path)
        # The dense grid already has the same 3 or 7 interior sites
        # as the sparse rule. The peaks fall between them and a knot.
        for samples in (12, 36, dense):
            report = C.check(shell, samples=samples, detail=True)
            edge, = report["edges"]
            assert edge["G1"] < 1e-10 and 8/a - .001 < edge["G2"] <= 8/a
            assert edge["pointJump"] == [.56 if start else .55, 0., 0.]
            assert edge["stripeJump"] > 1 and report["counts"]["fail"]["kink"] == 1
            assert report["class"] == "none"


def test_join_span_bounded_by_knots_on_opposite_faces():
    import tempfile
    from loadpath import step

    # z = h(x) y^p where h is zero up to the face's knot, then
    # m (1 - ((x - .5)/.03)^2). The two faces differ only between
    # .47 and .53. Each individual span contains six regular samples.
    def patch(c, side, p, m):
        y = np.linspace(-.04, 0., p+1) if side < 0 else np.linspace(0., .04, p+1)
        poles = np.array([[[x, v, 0.] for v in y] for x in (0., c/2, c, (1+c)/2, 1.)])
        # The quadratic Bernstein coefficients after c are 0,
        # (1-c) h'(c)/2 and h(1).
        poles[3:, 0 if side < 0 else -1, 2] = m * (side*.04)**p * np.array([
            (1-c)*(.5-c)/.03**2, 1-(.5/.03)**2])
        return SU.Surface(poles, 2, p, uknots=np.repeat([0., c, 1.], [3, 2, 3]))

    for p, m in [(1, .002), (2, .25)]:
        panels = [patch(.47, -1, p, m), patch(.53, 1, p, m)]
        for faces in (panels, panels[::-1]):
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "joint.step")
                SU.write_step(_shell(faces), path, full_precision=True)
                shell = step.read_step(path)
            report = C.check(shell, target="A+", detail=True)
            edge, = report["edges"]
            assert report["class"] == "none"
            if p == 1:
                assert abs(edge["G1"] - np.degrees(np.arctan(m))) < 1e-9
                assert edge["point"] == [.5, 0., 0.]
            else:
                assert edge["G1"] < 1e-9 and abs(edge["G2"] - 2*m) < 1e-9
                assert edge["stripeJump"] > 1 and edge["pointJump"] == [.5, 0., 0.]


def test_join_preserves_individual_span_probes_at_roundoff():
    from unittest.mock import patch

    ev = C._BSplineFace.from_surface(SU.Surface(np.zeros((4, 4, 3))))
    sides = [(None, None, ev)] * 2
    for length in (.5, 8.):
        t = length * np.arange(1, 13)/13
        a = length * np.array([0., .125, 1.])
        b = a.copy()
        b[1] += length * np.finfo(float).eps
        # Keep both crossings and both sets of sparse-span probes.
        # The gap itself should not create a third set.
        expected = np.union1d(C._interval_probes(a, 3, t), C._interval_probes(b, 3, t))
        with patch.object(C, "_span_bounds", side_effect=[(a, []), (b, [])]):
            np.testing.assert_array_equal(np.unique(C._span_probes(sides, t)), expected)


def test_tangent_peaks_either_side_of_an_unsampled_span_midpoint():
    # Opposite quintic Bernstein coefficients cancel exactly at the
    # endpoints and midpoint. At one quarter, B2 - B3 = 45/256.
    shell = _slope_join(5, np.repeat([.48, .52], 5), {7: .02, 8: -.02})
    row, = C.edge_metrics(shell)[0]
    assert row["G1"] >= np.degrees(np.arctan(.02 * 45/256)) - 1e-10


def test_nonlinear_pcurve_crosses_short_spans_after_step():
    # Both panels meet along a straight segment. Only the first uses
    # x = u. On the second, x = u + .04 u(1-u), so the peak at u = .5
    # is at x = .51. The entire bump fits between samples 6 and 7 of 12.
    import tempfile
    from OCP.gp import gp_Pnt
    from loadpath import step

    a = _graph(lambda x, y: 0., 0, 1, -1, 0)
    b = SU.Surface([[[x, y, 0.] for y in np.linspace(0, 1, 4)]
                    for x in (0., 1.04 / 3, 2.04 / 3, 1.)])
    for u in (.48, .49, .5, .51, .52):
        b.geom.InsertUKnot(u, 1, 1e-10)
    p = b.geom.Pole(5, 2)
    b.geom.SetPole(5, 2, gp_Pnt(p.X(), p.Y(), .02))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "seam.step")
        SU.write_step(_shell([a, b]), path)
        report = C.check(step.read_step(path))
    assert not report["pass"] and report["counts"]["fail"]["G1"] == 1, report
    worst = report["worst"]["G1"]
    assert worst["point"] == [.51, 0., 0.]
    # Slope at the peak is .02 times the cubic endpoint derivative
    # times the central uniform B-spline basis, 3 * .02 * (2/3).
    assert abs(worst["value"] - np.degrees(np.arctan(.04))) < 1e-8, worst


def test_nonlinear_pcurve_finds_a_quintic_break_inside_one_cn_interval():
    import tempfile
    from OCP.gp import gp_Pnt
    from loadpath import step

    # The edge parameter is x on the plane. Write x = u + .04 u(1-u)
    # in the degree-five Bernstein basis on the other side. A simple
    # knot leaves C4 continuity, so even CN can miss the entire bump.
    plane = SU.Surface([[[x, y, 0.] for y in (-1., 0.)] for x in (0., 1.)], 1, 1)
    x = [i/5 + .04*i*(5-i)/20 for i in range(6)]
    panel = SU.Surface([[[a, y, 0.] for y in (0., 1.)] for a in x], 5, 1)
    for u in np.linspace(.47, .53, 7):
        panel.geom.InsertUKnot(u, 1, 1e-10)
    p = panel.geom.Pole(7, 2)
    panel.geom.SetPole(7, 2, gp_Pnt(p.X(), p.Y(), .01))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "quintic.step")
        SU.write_step(_shell([plane, panel]), path)
        shape = step.read_step(path)
    # At u = .5 (x = .51) the central basis reaches 11/20.
    for sh in (shape, shape.Reversed()):
        report = C.check(sh, faces=False, target="A+", detail=True)
        assert report["counts"]["fail"]["G1"] == 1
        worst = report["worst"]["G1"]
        assert abs(worst["value"] - np.degrees(np.arctan(.01 * 11/20))) < 1e-9
        assert worst["point"] == [.51, 0., 0.]
        row, = C.edge_metrics(sh)[0]
        np.testing.assert_allclose(row["points"][:, 0], np.arange(1, 13)/13)


def test_periodic_surface_keeps_axial_knot_probes_after_step():
    import tempfile
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Pnt
    from loadpath import step

    # Two quarters of a periodic quintic tube meet at v = 1/2.
    # Opposite radial offsets leave the join fixed but tilt its tangent.
    h = np.pi / 8
    angles = (np.arange(16) - 10) * h

    def tube(x):
        poles = [[[a, np.cos(t), np.sin(t)] for t in angles] for a in x]
        return SU.Surface(poles, len(x)-1, 5, vperiodic=True).geom

    def face(g, lo, hi):
        return BRepBuilderAPI_MakeFace(g, 0., 1., lo, hi, 1e-7).Face()

    # A cardinal quintic has derivatives ±5/12 and ±1/24 one
    # and two poles from the centre. The axial basis peaks at 11/20.
    slope = .01 * (11/20) * (5/6) / (5/6*np.sin(h) + np.sin(2*h)/12)
    for r in (0., .04):  # straight and nonlinear UV traces
        g = tube([i/5 + r*i*(5-i)/20 for i in range(6)])
        for u in np.linspace(.47, .53, 7):
            g.InsertUKnot(u, 1, 1e-10)
        for i, dy in [(10, -.01), (12, .01)]:
            p = g.Pole(7, i)
            g.SetPole(7, i, gp_Pnt(p.X(), p.Y()+dy, p.Z()))
        shell = _shell([face(tube([0., 1.]), .25, .5), face(g, .5, .75)])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tube.step")
            SU.write_step(shell, path, full_precision=True)
            report = C.check(step.read_step(path), faces=False, target="A+")
        assert report["counts"]["fail"]["G1"] == 1
        worst = report["worst"]["G1"]
        assert abs(worst["value"] - np.degrees(np.arctan(slope))) < 1e-9
        assert worst["point"][0] == .5 + r/4


def test_periodic_join_keeps_the_inward_tangent_at_a_shifted_knot():
    import tempfile
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Pnt
    from loadpath import step

    # The two pcurves reach the same knot at 1.1 and .1. Subtracting
    # the period from 1.1 lands on the wrong side of the join.
    angles = np.arange(8) * np.pi/4
    poles = [[[x, 100*np.cos(t), 100*np.sin(t)] for x in (-20., 20.)] for t in angles]
    g = SU.Surface(poles, 5, 1, uperiodic=True).geom
    g.InsertUKnot(.1, 5, 1e-10)
    for offset in (0., .1):
        for j in (1, 2):
            p = g.Pole(5, j)
            g.SetPole(5, j, gp_Pnt(p.X(), p.Y(), p.Z() + offset))
        # Multiplicity five makes row six interpolating. The two
        # adjacent control polygon legs give the exact tangent angle.
        a, b = np.diff([g.Pole(i, 1).Coord() for i in (5, 6, 7)], axis=0)
        angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b))
        shell = _shell([BRepBuilderAPI_MakeFace(g, lo, hi, 0., 1., 1e-7).Face()
                        for lo, hi in ((.8, 1.1), (.1, .25))])
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "tube.step")
            SU.write_step(shell, path, full_precision=True)
            report = C.check(step.read_step(path), target="A+")
        assert abs(report["worst"]["G1"]["value"] - angle) < 1e-9
        assert report["pass"] == (offset == 0.)


def test_periodic_knot_neighbours_keep_their_own_span():
    # The third derivative of a periodic cubic is constant in each
    # span. Even when subtraction rounds a neighbour onto the knot,
    # only the exact hit should obey the requested one-sided limit.
    ev = C._face_eval(_tube(_ellipse(10., 8.), n=20))
    for knot, shift in ((.1, 1.), (.2, 1.), (.75, -1.), (0., -1.)):
        x = knot + shift
        u = np.array([np.nextafter(x, -np.inf), x, x, np.nextafter(x, np.inf)])
        uv = np.column_stack((u, np.full(4, .5)))
        left = np.zeros_like(uv, dtype=bool)
        left[[1, 3], 0] = True
        expected = ev.derivs([[(knot + d) % 1., .5] for d in (-.025, .025)])[3, 0]
        np.testing.assert_allclose(ev.derivs(uv, left)[3, 0], expected[[0, 0, 1, 1]], atol=1e-8)

    # The reconstructed seam lo + period is one float above the
    # actual upper knot. That neighbour belongs to the open span.
    knots = np.array([-.2, -.1, 0., .02, .08])
    x = np.array([.08, np.nextafter(.08, np.inf)])
    C._wrap_parameters(x, knots, np.ptp(knots))
    assert x[0] == knots[0] < x[1] < knots[1]


def test_periodic_slot_uses_the_retained_side_of_an_interior_knot():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace

    # The left edge of this hole ends a section at 1.1 inside the
    # face's UV box. Only its middle station is on the shifted cut.
    angles = np.arange(20) * (2*np.pi / 20)
    poles = [[[x, 100*np.cos(t), 100*np.sin(t)] for x in (-20., 20.)] for t in angles]
    g = SU.Surface(poles, 3, 1, uperiodic=True).geom
    maker = BRepBuilderAPI_MakeFace(g, .8, 1.2, 0., 1., 1e-7)
    slot = [(1.1, .3), (1.1, .7), (1.14, .7), (1.14, .3), (1.1, .3)]
    maker.Add(SU.wire_of(SU._edge_on(g, np.linspace(a, b, 4), False) for a, b in zip(slot, slot[1:])))
    panel = C._CombFace(maker.Face())
    u, v = np.array([.8, 1.1, 1.2]), np.array([0., .5, 1.])
    sites, d = C._trim_derivs(panel, u, v, C._GridUV(u, v), np.ones(9, bool), 3)
    np.testing.assert_array_equal(sites, [4])
    np.testing.assert_allclose(d[3, 0], panel.evaluator.derivs([[.075, .5]])[3, 0], atol=1e-8)


def test_periodic_pcurve_reaches_shifted_knots_beyond_its_endpoints():
    from OCP.Geom2d import Geom2d_BezierCurve, Geom2d_Line
    from OCP.OCP.collections import Array1_gp_Pnt2d
    from OCP.gp import gp_Dir2d, gp_Pnt2d

    # u = shift + 2t(1-t) crosses a seam twice and touches the
    # following knot. The ends alone do not bound the periods visited.
    for shift in (2.875, -3.125):
        poles = Array1_gp_Pnt2d(1, 3)
        for i, x in enumerate((shift, shift+1, shift)):
            poles.SetValue(i+1, gp_Pnt2d(x, i/2))
        curve = Geom2d_BezierCurve(poles)
        cuts = C._pcurve_crossings(curve, 0., 1., [.375], [.6], ((.25, 1.), None))
        np.testing.assert_allclose(sorted(cuts), [.25, .5, .6, .75])

    # Decreasing V, crossing three copies of the same knot and two
    # seams. Both representations must exclude the trim limits.
    line = Geom2d_Line(gp_Pnt2d(0., 2.), gp_Dir2d(0., -1.))
    knots = np.array([]), np.array([.25]), (None, (0., 1.))
    expected = [.75, 1., 1.75, 2., 2.75]
    np.testing.assert_allclose(sorted(C._line_crossings(line, 0., 3., *knots)), expected)
    poles = Array1_gp_Pnt2d(1, 2)
    poles.SetValue(1, line.Value(0.))
    poles.SetValue(2, line.Value(3.))
    cuts = C._pcurve_crossings(Geom2d_BezierCurve(poles), 0., 1., *knots)
    np.testing.assert_allclose(3 * np.sort(cuts), expected)

    # At t=.2 the line lies on the seam at 3*.1. Subtracting .1
    # from that value rounds the recovered t just inside the edge.
    line = Geom2d_Line(gp_Pnt2d(.1, 0.), gp_Dir2d(1., 0.))
    assert not C._line_crossings(line, .2, .25, [], [], ((0., .1), None))


def test_pcurve_can_cross_a_knot_twice_on_a_trimmed_edge():
    from unittest.mock import patch
    from OCP.Geom2d import Geom2d_BezierCurve
    from OCP.OCP.collections import Array1_gp_Pnt2d
    from OCP.gp import gp_Pnt2d

    # u = 2t(1-t), v = t. Cross u = 3/8 twice and touch u = 1/2.
    poles = Array1_gp_Pnt2d(1, 3)
    for i, xy in enumerate([(0., 0.), (1., .5), (0., 1.)], 1):
        poles.SetValue(i, gp_Pnt2d(*xy))
    curve = Geom2d_BezierCurve(poles)
    knots = [.375, .375, .5], [.6]
    np.testing.assert_allclose(sorted(C._pcurve_crossings(curve, 0., 1., *knots)), [.25, .5, .6, .75])
    np.testing.assert_allclose(sorted(C._pcurve_crossings(curve, .3, .7, *knots)), [.5, .6])

    with patch("OCP.Geom2dInt.Geom2dInt_GInter") as intersect:
        intersect.return_value.IsDone.return_value = False
        with np.testing.assert_raises_regex(ValueError, "pcurve.*V knot"):
            C._pcurve_crossings(curve, 0., 1., [], [.6])


def test_pcurve_overlap_only_cuts_at_interior_ends():
    from OCP.Geom2d import Geom2d_BSplineCurve
    from OCP.OCP.collections import Array1_gp_Pnt2d
    from OCP.gp import gp_Pnt2d
    from loadpath.turnedstep import _knots

    def crossings(x):
        poles = Array1_gp_Pnt2d(1, 4)
        for i, u in enumerate(x):
            poles.SetValue(i+1, gp_Pnt2d(u, i/3))
        c = Geom2d_BSplineCurve(poles, *_knots([0., 0., 1/3, 2/3, 1., 1.]), 1)
        return np.unique(C._pcurve_crossings(c, .1, .9, [.5], []))

    # A full overlap can return the trim start rounded to .10000000000000002.
    assert not len(crossings([.5]*4))
    np.testing.assert_allclose(crossings([0., .5, .5, 1.]), [1/3, 2/3])


def test_tangent_angle_is_read_back():
    th = np.radians(7.0)
    a = _graph(lambda x, y: 0.0, -1, 0, 0, 1)
    b = _graph(lambda x, y: np.tan(th) * x, 0, 1, 0, 1)
    r = _row(_shell([a, b]))
    assert abs(r["G1"] - 7.0) < 1e-9, r["G1"]
    assert abs(r["stripeOffset"] - 14.0) < 1e-8
    assert r["G0"] < 1e-9 and r["G2"] < 1e-9


def test_curvature_break_and_the_stripe_kink_formula():
    """z = c x^2/2 + k y^2/2 with k = ka (y < 0) and kb (y > 0): G1 across y = 0, the cross-section
    curvature jumps ka -> kb and the worst stripe kink is atan((kb - ka) / (2 sqrt(ka kb)))."""
    c, ka, kb = 0.5, 0.2, 0.8
    # short in x: the cross-section plane is square to the edge, which tilts by c x off the x axis
    a = _graph(lambda x, y: 0.5 * c * x * x + 0.5 * ka * y * y, -0.02, 0.02, -1, 0)
    b = _graph(lambda x, y: 0.5 * c * x * x + 0.5 * kb * y * y, -0.02, 0.02, 0, 1)
    r = _row(_shell([a, b]))
    assert r["G1"] < 1e-8
    assert abs(r["G2"] - (kb - ka)) < 1e-3 * (kb - ka), r["G2"]
    assert abs(r["G2rel"] - (kb - ka) / (kb + ka)) < 1e-3
    want = np.degrees(np.arctan((kb - ka) / (2 * np.sqrt(ka * kb))))
    assert abs(r["stripeKink"] - want) < 0.05, (r["stripeKink"], want)
    assert r["G3"] < 1e-8


def test_visible_stripe_turn_between_passing_jump_samples():
    # The two diagonal shape operators share TT. At x=0 the kink
    # is asin((kb-ka)/(kb+ka)), with both gradients always visible.
    k = .5
    lower = _graph(lambda x, y: k*(x*x + y*y)/2, -.5, .5, -1., 0.)
    for angle in (.999, 1.001):
        sine = np.sin(np.radians(angle))
        delta = 2*k*sine/(1-sine)

        def height(x, y):
            return (k*x*x + (k + delta*(1-4*x*x))*y*y)/2

        upper = _graph(height, -.5, .5, 0., 1.)
        rows, _ = C.edge_metrics(_shell([lower, upper]))
        edge, = rows
        assert edge["stripeJump"] < 1 and edge["G1"] < 1e-9
        assert (edge["stripeKink"] > 1) == (angle > 1)
        if angle > 1:
            assert abs(edge["stripeKink"] - angle) < 1e-9
            assert edge["pointKink"] == [0., 0., 0.]

        # Reparameterize both graphs so x=0 moves to u=1/9. Here
        # only the chord fit suggests measuring the angular peak.
        weights = np.broadcast_to(8.**np.arange(4)[:, None], (4, 4))
        pair = [SU.Surface(s.poles, weights=weights) for s in (lower, upper)]
        rows, _ = C.edge_metrics(_shell(pair))
        assert rows[0]["stripeJump"] < 1
        assert (rows[0]["stripeKink"] > 1) == (angle > 1)


def test_stripe_turn_across_visibility_transition():
    # Along y=0 the transverse curvatures (10x ± delta/2)/sqrt(1+x²/4)
    # change sign between x = ±1/26. Both have magnitude above the
    # visibility threshold there. Near x=.025 their magnitudes reach
    # the threshold and the visible turn can exceed one degree.
    def sheet(offset, y0):
        return _graph(lambda x, y: (.5*x*x + (10*x + offset)*y*y)/2, -.5, .5, y0, y0+1.)

    for delta in (.004, .01):
        shape = _shell([sheet(-delta/2, -1.), sheet(delta/2, 0.)])
        rows, _ = C.edge_metrics(shape, size=4*C.STRIPE_PITCH)
        edge, = rows
        assert edge["G1"] < 1e-9 and edge["stripeJump"] < 1
        assert len(edge["points"]) == 12
        assert (edge["stripeKink"] > 1) == (delta == .01)


def test_stripe_visible_only_between_samples():
    # z=(x² ± d y²)/2 gives TT=(1+x²)^(-3/2), below v even at the
    # two nearest sites x=±1/26. At x=0 the limiting light reaches
    # v on both sides with tan²(psi)=(1-v²)/(v²-d²).
    v = .998
    for angle in (.999, 1.001):
        h = np.tan(np.radians(angle/2))
        d = v*h / np.sqrt(1-v*v + h*h)
        lower = _graph(lambda x, y: (x*x - d*y*y)/2, -.5, .5, -1., 0.)
        upper = _graph(lambda x, y: (x*x + d*y*y)/2, -.5, .5, 0., 1.)
        rows, _ = C.edge_metrics(_shell([lower, upper]), size=C.STRIPE_PITCH/v)
        edge, = rows
        assert edge["stripeJump"] < 1 and len(edge["points"]) == 12
        assert abs(edge["stripeKink"] - angle) < 1e-8


def test_partly_visible_stripe_peak_between_samples():
    # Same diagonal operators as above, shifted so some regular sites
    # see a turn. It vanishes at the visibility boundary, but TT is
    # smooth through it and peaks at x=0. Reweighting changes only u.
    for c, v, ratio, samples in ((.3, .99975, 1., 12), (.45, .998, 3., 12),
                                  (.45, .998, 1., 36)):
        for angle in (.999, 1.001):
            h = np.tan(np.radians(angle/2))
            d = v*h / np.sqrt(1-v*v + h*h)
            lower = _graph(lambda x, y: (x*x - d*y*y)/2, -c, 1-c, -1., 0.)
            upper = _graph(lambda x, y: (x*x + d*y*y)/2, -c, 1-c, 0., 1.)
            pair = [lower, upper]
            if ratio != 1:
                weights = np.broadcast_to(ratio**np.arange(4)[:, None], (4, 4))
                pair = [SU.Surface(s.poles, weights=weights) for s in pair]
            edge, = C.edge_metrics(_shell(pair), samples=samples, size=C.STRIPE_PITCH/v)[0]
            assert edge["stripeJump"] < 1 and len(edge["points"]) == samples
            assert (edge["stripeKink"] > 1) == (angle > 1)
            assert 0 < edge["stripeKink"] <= angle + 1e-8


def test_affine_stripe_peak_with_uneven_edge_speed():
    # The vertex of the parabolic section can lie in the first or last
    # gap. Test a wholly hidden peak and one with a visible shoulder.
    for c, width, v, ratio in ((.445, 3.25, .9997, 1.), (.19, 1., .9997, 5.),
                               (.81, 1., .9997, .2), (.27, 1., .999, 5.),
                               (.125, 1., .99925, 4.), (.875, 1., .99925, .25),
                               # The transverse curvature overtakes the edge
                               # curvature within the outer three samples.
                               (.0008*3.5, 3.5, .9996, 6.), (.983*3.5, 3.5, .9996, 1/6)):
        weights = np.broadcast_to(ratio**np.arange(4)[:, None], (4, 4))
        for angle in (1.0005, .9995):
            h = np.tan(np.radians(angle/2))
            d = v*h / np.sqrt(1-v*v + h*h)
            lower = _graph(lambda x, y: (x*x - d*y*y)/2, -c, width-c, -1., 0.)
            upper = _graph(lambda x, y: (x*x + d*y*y)/2, -c, width-c, 0., 1.)
            pair = [lower, upper]
            if ratio != 1:
                pair = [SU.Surface(s.poles, weights=weights) for s in pair]
            edge, = C.edge_metrics(_shell(pair), samples=12, size=C.STRIPE_PITCH/v)[0]
            assert edge["stripeJump"] < 1 and len(edge["points"]) == 12
            assert (edge["stripeKink"] > 1) == (angle > 1)
            assert abs(edge["stripeKink"] - angle) < 1e-8


def test_affine_stripe_probes_stay_inside_the_samples():
    # With K=2/(1+4x²)^(3/2), the first sample can be largest
    # whether or not x=0 is inside the interval. Repeat one site.
    t = np.array([3., 3., 3.5, 4.])
    for vertex in (2.9, 3.1, 3.9, 4.1):
        speed = np.hypot(1., 2*(t-vertex))
        k = 2/speed**3
        probes = list(C._affine_stripe_probes(t, k, speed, 1.99, 1.))
        if t[0] < vertex < t[-1]:
            probe, = probes
            assert abs(probe - vertex) < 1e-12
        else:
            assert not probes
    assert not list(C._affine_stripe_probes(t, np.zeros_like(t), speed, 1., 1.))


def _offset_turn_pair(centre, c, v, angle):
    # z=(x² ± A(x)y²)/2. With u=1+x², tan²(turn/2) on the visible
    # interval is A²(1-v²u³)/(v²u-A²). Choose A and its slope so the
    # maximum is at c, while the curvature peaks at zero.
    u = 1+c*c
    h = np.tan(np.radians(angle/2))
    f = 1-v*v*u**3+h*h
    d = v*h*np.sqrt(u/f)
    slope = c*(1/u+3*v*v*u*u/f)

    def height(x, y):
        return d*(1+slope*(x-c))*y*y

    lower = _graph(lambda x, y: (x*x-height(x, y))/2, -centre, 1-centre, -1., 0.)
    upper = _graph(lambda x, y: (x*x+height(x, y))/2, -centre, 1-centre, 0., 1.)
    return _shell([lower, upper])


def test_hidden_stripe_turn_off_the_curvature_peak():
    # The samples at ±1/26 hide the stripe for the higher threshold.
    assert .995 < (1+(1/26)**2)**(-1.5) < .998
    for c in (-1/156, 1/156):
        for v, angle in ((.998, .995), (.998, 1.005), (.995, 1.0005)):
            pair = _offset_turn_pair(.5, c, v, angle)
            edge, = C.edge_metrics(pair, samples=12, size=C.STRIPE_PITCH/v)[0]
            assert edge["stripeJump"] < 1 and len(edge["points"]) == 12
            assert 0 < edge["stripeKink"] <= angle + 1e-8
            assert (edge["stripeKink"] > 1) == (angle > 1)


def test_stripe_peak_in_an_unsampled_end_gap():
    # The visible interval has radius 0.01633. At .005 the stripe is
    # hidden even at 36 sites. At .985 one shoulder becomes visible.
    v = .9996
    for centre in (.005, .985):
        for angle in (.999, 1.001):
            pair = _offset_turn_pair(centre, 0., v, angle)
            for samples in (12, 36):
                edge, = C.edge_metrics(pair, samples=samples, size=C.STRIPE_PITCH/v)[0]
                assert len(edge["points"]) == samples and edge["stripeJump"] < 1
                assert abs(edge["stripeKink"] - angle) < 1e-8

    # Varying transverse curvature moves the turn back onto the
    # join even though the curvature vertex is beyond the edge.
    for centre, peak in ((-.0004, .0045), (1.0004, -.0045)):
        for angle in (.999, 1.001):
            pair = _offset_turn_pair(centre, peak, .998, angle)
            edge, = C.edge_metrics(pair, samples=12, size=C.STRIPE_PITCH/.998)[0]
            assert 0 < edge["stripeKink"] <= angle + 1e-8
            assert (edge["stripeKink"] > 1) == (angle > 1)

    # With constant transverse curvature the maximum is at the
    # open end. A secant predicts where the stripe disappears.
    for angle in (.999, 1.04):
        pair = _offset_turn_pair(-.001, 0., v, angle)
        edge, = C.edge_metrics(pair, samples=12, size=C.STRIPE_PITCH/v)[0]
        assert 0 < edge["stripeKink"] < angle
        assert (edge["stripeKink"] > 1) == (angle > 1)


def test_terminal_curvature_switch_with_coincident_probes():
    # Count distinct sites. A transverse peak can mask either the
    # middle or the last curvature of the first resolved triple.
    t = np.array([.07, np.nextafter(.07, 1.), .14, .21, .28, .35])
    speed = np.hypot(1., t-.005)
    k = 1/speed**3
    for i in (2, 3):
        d = np.zeros_like(k)
        d[i] = (1+k[i])/2
        ops = tuple(np.column_stack((k, 0*d, sign*d)) for sign in (-1, 1))
        probes = C._hidden_stripe_probes(t, ops, .9996, 1., None, speed, degree=3, ends=(0., 1.))
        assert any(abs(u-.005) < 1e-12 for u in probes)


def test_terminal_visibility_respects_the_open_edge():
    # An outward step of one interval reaches a pole of the map.
    # Neither it nor a continuation across the pole is usable.
    for peak in (1., 2.):
        assert C._terminal_parameter(0., .25, .5, 1., 2., peak) is None
    # The peak maps exactly to a vertex. Leave it out on both ends.
    for end, a, b in ((0., .25, .5), (1., .75, .5)):
        assert C._terminal_parameter(end, a, b, 1., 1., 1.) is None


def test_stripe_maximum_between_visibility_probes():
    # At 12 samples the maximum falls between probes in a hidden
    # interval. At 36 it lies across a regular site from the vertex.
    v = .998
    for samples, centre, peak in ((12, .5, .0045), (36, .43, .0056)):
        for angle in (.999, 1.001):
            pair = _offset_turn_pair(centre, peak, v, angle)
            edge, = C.edge_metrics(pair, samples=samples, size=C.STRIPE_PITCH/v)[0]
            assert len(edge["points"]) == samples and edge["stripeJump"] < 1
            assert edge["stripeKink"] <= angle + 1e-8
            assert (edge["stripeKink"] > 1) == (angle > 1)


def test_stripe_light_terms_on_a_rotated_saddle():
    # Principal curvatures 2 and -1 with (3/5, 4/5) the first axis.
    # The transverse jump is 1/2. Check both choices of normal and side.
    a = np.array([.08, 1.44, .92])
    b = a + [0., 0., .5]
    for left, right in ((a, b), (-b, -a)):
        np.testing.assert_allclose(C._stripe_light_terms(left, right), [.24, .34/np.sqrt(.75)])
    assert C._stripe_light_terms([1., 0., -1.], b) is None


def test_visibility_window_in_distance():
    # The visible interval of 1 + w² - (x-c)² is c ± w.
    # Keep its shoulders in distance under reversal and unequal weights.
    x = np.array([0., .15, .3, .7, .85, 1.])
    c, w = .46, .08
    bound = 1 + w*w - (x-c)**2
    count, inset = C._span_rule(4)
    for r in (1., 4., .25):
        t = x/(r*(1-x)+x)
        speed = r/(1+(r-1)*t)**2
        peak = c/(r*(1-c)+c)
        for u, k, v, p in ((t, bound, speed, peak), (1-t[::-1], bound[::-1], speed[::-1], 1-peak)):
            sites = np.array(list(C._visibility_window_probes(u, k, v, 1., 4, [p, p])))
            if u is not t:
                sites = 1-sites
            z = r*sites/(1+(r-1)*sites)
            offsets = np.sort(z-c)
            assert len(z) == 2*(count+1)
            np.testing.assert_allclose(offsets, -offsets[::-1], atol=1e-12)
            assert abs(offsets[-1] - w*(1-inset)) < 1e-12
        t[1] = t[0]
        assert not list(C._visibility_window_probes(t, bound, speed, 1., 4, [peak]))


def test_visibility_window_with_coincident_sites():
    # A nearly repeated site on the flank must not suppress either
    # shoulder of a peak between two different sites.
    t = np.array([0., .1, .2, .4, .6, .8, 1.])

    def probes(x):
        k = 1.001 - (x-.5)**2
        return list(C._visibility_peak_probes(x, k, 1., 1., None, np.ones_like(x), 5))

    base = probes(t)
    assert min(base) < .48 < .52 < max(base)
    assert set(base) <= set(probes(np.insert(t, 3, np.nextafter(.2, 1.))))


def test_visibility_peak_and_strongest_turn_in_same_gap():
    # On z=(x² ± .0295(1+1.5x)y²)/2, visibility peaks at x=0 but
    # the growing transverse jump puts a break farther into the gap.
    v = .96

    def section(x):
        f = np.sqrt(1+x*x)
        k, d = 1/f**3, .0295*(1+1.5*x)/f
        slope = d * np.sqrt(np.maximum(0., 1-(v/k)**2)/(v*v-d*d))
        return k, d, 2*np.degrees(np.arctan(slope))

    x = .09*np.arange(-3, 4) - .01
    k, d, turns = section(x)
    assert turns.max() < 1 and section(0.)[2] < 1 < section(.035)[2]
    pair = [np.column_stack((k, x*0, sign*d)) for sign in (-1, 1)]
    probes = C._visibility_probes(x, 2*d/v, pair, np.sqrt(1+x*x), v,
                                   degree=3, turns=turns, span=.72)
    assert section(np.array(list(probes)))[2].max() > 1


def test_stripe_visibility_peak_on_one_side_of_a_join():
    # Near x=0 only the lower face hides the stripe. Its transverse curvature
    # peaks at x=0, off the regular grid and off the gap midpoint.
    a, d, v = .22, .2505, .25

    def sheet(offset, y0):
        return _graph(lambda x, y: (a*x*x + (d+offset-x*x)*y*y)/2, -.51, .49, y0, y0+1.)

    t = np.sqrt((v*v-a*a)/(d*d-v*v))
    for delta in (.04, .06):
        angle = np.degrees(np.arctan((d+delta)*t/a) - np.arctan(d*t/a))
        shape = _shell([sheet(0., -1.), sheet(delta, 0.)])
        edge, = C.edge_metrics(shape, size=C.STRIPE_PITCH/v)[0]
        assert (edge["stripeKink"] > 1) == (delta == .06)
        assert abs(edge["stripeKink"] - angle) < .001


def test_hidden_stripe_probes_follow_mixed_curvature_in_distance():
    # At distance x=4t/(1+3t), the eigenvalues on the limiting side
    # are ±rho. The first peak is missed by a fit in t alone. For the
    # second, a probe exactly at the cutoff still borders a visible gap.
    t = np.array([0., .2, 1.])
    x = np.array([0., .5, 1.])
    points = np.column_stack((x, x*0, x*0))
    for c, peak in ((.28, 1.001), (.375, 1.015625)):
        rho = peak - (x-c)**2
        left = np.column_stack((x*0, rho, x*0))
        right = left + [0., 0., .1]
        sites = list(C._hidden_stripe_probes(t, (left, right), 1., 1., points))
        assert any(abs(u - c/(4-3*c)) < 1e-12 for u in sites)


def test_stripe_peak_between_visibility_crossings():
    # At x=0 the operators are diag(k, ±d). The limiting light has
    # tan²(psi) = (k²-v²)/(v²-d²) and the turn is 2 atan(d tan(psi)/k).
    # Sampling only the visibility crossings misses the peak between them.
    k, v = .5, .25

    def sheet(offset, y0):
        return _graph(lambda x, y: (k*x*x + (10*x + offset)*y*y)/2, -.5, .5, y0, y0+1.)

    for angle in (.999, 1.001):
        h = np.tan(np.radians(angle/2))
        d = k*v*h / np.sqrt(k*k - v*v + (k*h)**2)
        shape = _shell([sheet(-d, -1.), sheet(d, 0.)])
        rows, _ = C.edge_metrics(shape, size=C.STRIPE_PITCH/v)
        edge, = rows
        assert edge["G1"] < 1e-9 and edge["stripeJump"] < 1
        assert abs(edge["stripeKink"] - angle) < 1e-8


def test_visibility_probes_follow_rational_edge_speed():
    # In distance x = 4t/(1+3t) the smaller curvature 4x-2 crosses
    # the two visibility limits at x=1/4 and x=3/4. The magnitudes
    # at both endpoints are identical.
    t = np.array([0., 1.])
    speed = np.array([4., .25])
    W = np.array([[3., 0., -2.], [3., 0., 2.]])
    jumps = np.full(2, .04)
    forward = list(C._visibility_probes(t, jumps, [W], speed, 1.))
    reverse = list(C._visibility_probes(t, jumps, [W[::-1]], speed[::-1], 1.))
    np.testing.assert_allclose(sorted(forward), [1/13, 3/7])
    np.testing.assert_allclose(sorted(1-u for u in reverse), [1/13, 3/7])


def test_visibility_refinement_straddles_a_sampled_peak():
    # The curvature reaches the cutoff at the first site. A peak
    # sampled at the second site can lie in either of the first two
    # gaps. A level run beyond it must not propagate the refinement.
    t = np.arange(4.)
    W = np.array([[3., 0., 1.]] + [[3., 0., .5]]*3)
    turns = np.array([.5, .9, .9, .9])
    # Speed ratios of 16 and 1/16 put the distance midpoints at
    # parameter fractions 1/5 and 4/5 in the two gaps.
    speed = np.array([4., .25, 4., .25])
    for direction in (1, -1):
        probes = C._visibility_probes(t, np.full(4, .04), [W[::direction]], speed[::direction], 1.,
                                      degree=3, turns=turns[::direction])
        sites = np.array(list(probes))
        if direction < 0:
            sites = 3 - sites
        assert np.all((0 < sites) & (sites < 2))
        assert np.any(np.isclose(sites, .2)) and np.any(np.isclose(sites, 1.8))


def test_visible_stripe_turn_near_either_end():
    # The same diagonal operators as above, now with the curvature
    # difference on a terminal basis. The peak is at the excluded end.
    k = .5
    lower = _graph(lambda x, y: k*(x*x + y*y)/2, 0., 1., -1., 0.)
    for end in (0, 1):
        for peak in (.999, 1.001):
            sine = np.sin(np.radians(peak))
            delta = 2*k*sine/(1-sine)

            def height(x, y):
                return (k*x*x + (k + delta*abs(1-end-x)**3)*y*y)/2

            upper = _graph(height, 0., 1., 0., 1.)
            pair = [lower, upper]
            if end:
                w = np.broadcast_to(4.**np.arange(3, -1, -1)[:, None], (4, 4))
                pair = [SU.Surface(s.poles, weights=w) for s in pair]
            rows, _ = C.edge_metrics(_shell(pair))
            edge, = rows
            assert edge["stripeJump"] < 1 and edge["G1"] < 1e-9
            assert len(edge["points"]) == 12 and edge["stripeKink"] < peak
            assert (edge["stripeKink"] > 1) == (peak > 1)


def test_narrow_stripe_turn_near_vertex():
    # At the vertex transverse curvatures are proportional to k and k + delta.
    # The reciprocal-sine secant overestimates the cubic break width
    # and misses the crossing entirely for the quadratic profile.
    k = .5
    lower = _graph(lambda x, y: k*(x*x + y*y)/2, 0., 1., -1., 0.)
    for end, profile in ((0, lambda s: (1-s)**3), (1, lambda s: 1-s+s*s/2)):
        for peak in (.9999, 1.0001):
            sine = np.sin(np.radians(peak))
            delta = 2*k*sine/(1-sine)

            def height(x, y):
                return (k*x*x + (k + delta*profile(abs(x-end)))*y*y)/2

            upper = _graph(height, 0., 1., 0., 1.)
            rows, _ = C.edge_metrics(_shell([lower, upper]))
            edge, = rows
            assert len(edge["points"]) == 12 and edge["stripeJump"] < 1
            assert edge["stripeKink"] < peak
            assert (edge["stripeKink"] > 1) == (peak > 1)


def test_visibility_probe_needs_resolved_parameters():
    # Coincident span probes rounded apart on a STEP join can turn
    # roundoff in an almost zero angle into a steep apparent slope.
    x = 1.e-4
    t = np.array([x, x + np.finfo(float).eps, .5])
    assert not list(C._end_turn_probes(t, np.array([4.e-9, 3.99e-9, 0.]), 0., 1.))


def test_predicted_end_turn_cannot_fail_a_flat_peak():
    # Fitting the two nearest angles to an end basis predicts a break
    # beyond the last site. The true maximum stays below one degree.
    from unittest.mock import patch

    k = .5
    sine = np.sin(np.radians(.999))
    delta = 2*k*sine/(1-sine)
    lower = _graph(lambda x, y: k*(x*x + y*y)/2, 0., 1., -1., 0.)
    upper = _graph(lambda x, y: (k*x*x + (k + delta*(1-x*x))*y*y)/2, 0., 1., 0., 1.)
    with patch.object(C, "_edge_samples", wraps=C._edge_samples) as sample:
        rows, _ = C.edge_metrics(_shell([lower, upper]))
    first, second = (call.kwargs["params"][0] for call in sample.call_args_list)
    np.testing.assert_array_equal(second[:len(first)], first)
    x = min(second)
    assert 0 < x < min(first)
    change = delta*(1-x*x)
    expected = np.degrees(np.arcsin(change/(2*k + change)))
    assert abs(rows[0]["stripeKink"] - expected) < 1e-9 and rows[0]["stripeKink"] < .999


def test_predicted_stripe_turn_needs_a_measured_angle():
    # The flatter quartic profile makes a quadratic predict >1 degree.
    # Its actual peak between the two central sites is still below one.
    k = .5
    lower = _graph(lambda x, y: k*(x*x + y*y)/2, -.5, .5, -1., 0.)
    sine = np.sin(np.radians(.99995))
    delta = 2*k*sine/(1-sine)
    x, y = np.meshgrid(np.linspace(-.5, .5, 5), [0., .5, 1.], indexing="ij")
    # Bernstein coefficients for x², y² and (1 - (2x)^4) y².
    z = k/2 * (np.array([.25, 0., -1/12, 0., .25])[:, None] + [0., 0., 1.])
    z[1::2, 2] += delta
    upper = SU.Surface(np.stack((x, y, z), axis=-1), 4, 2)
    rows, _ = C.edge_metrics(_shell([lower, upper]))
    assert abs(rows[0]["stripeKink"] - .99995) < 1e-9


def test_stripe_kink_closed_form_matches_a_sweep():
    rng = np.random.default_rng(1)
    W = rng.normal(size=(300, 2, 3))
    got = C.stripe_kink(W[:, 0], W[:, 1])                  # no visibility limit
    psi = np.linspace(0, np.pi, 40001)
    g = np.stack([np.cos(psi), np.sin(psi)], -1)
    for i in range(0, 300, 7):
        def M(w):
            return np.array([[w[0], w[1]], [w[1], w[2]]])
        x, y = g @ M(W[i, 0]).T, g @ M(W[i, 1]).T
        ang = np.degrees(np.arctan2(np.abs(x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]), (x * y).sum(1))).max()
        assert got[i] >= ang - 1e-6 and (abs(ang - got[i]) < 1e-5 or got[i] > 179.9), (ang, got[i])   # a 180 degree cusp is missed by a sweep


def test_stripe_kink_visibility_per_site():
    from unittest.mock import patch

    # For (cos t, 0) against (cos t, 2 sin t), the largest bend is
    # atan(2 |tan t|) at |cos t| = visible. Above 1 the first side vanishes.
    a = np.array([[1., 0, 0]] * 3 + [[9, 12, 16], [0, 0, 0], [1, 0, 1], [0, 0, 0]])
    b = np.array([[1., 0, 2]] * 3 + [[9, 12, 41], [0, 0, -1], [1, 0, -1], [-1, -1, -1]])
    visible = np.array([.6, .8, 1.1, 25., .5, 0., 0.])
    # Only the line (3, 4) reaches 25 at the fourth site, giving gradients
    # (15, 20) and (15, 40). The last dot can have two negative zero
    # products. A plane must still give zero kink, even at zero cutoff.
    want = np.degrees([np.arctan(8/3), np.arctan(3/2), 0.,
                       np.arctan(40/15) - np.arctan(20/15), 0., np.pi, 0.])
    for left, right in ((a, b), (b, a)):
        got = C.stripe_kink(left, right, visible)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)
        with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", 0):
            np.testing.assert_array_equal(C.stripe_kink(left, right, visible), got)


def test_stripe_kink_skips_only_wholly_hidden_blocks():
    from unittest.mock import patch

    # A rank-one cusp reaches the inclusive cutoff along the first axis.
    # One ulp lower it disappears, even opposite a strong gradient.
    limit = 1.0 - 1e-9
    dim = np.nextafter(limit, 0.)
    a = np.array([[dim, 0., 0.], [0., 0., 2.], [limit, 0., 0.]])
    b = np.array([[-2., 0., 0.], [0., 0., -dim], [-2., 0., 0.]])
    with np.errstate(all="ignore"), patch.object(C, "_stripe_directions", wraps=C._stripe_directions) as search:
        np.testing.assert_array_equal(C.stripe_kink(a[:2], b[:2], 1.), [0., 0.])
        search.assert_not_called()
        np.testing.assert_array_equal(C.stripe_kink(a, b, 1.), [0., 0., 180.])
        search.assert_called_once()


def test_stripe_visibility_roots_keep_each_side_and_its_principal_axes():
    # A rank-one operator of eigenvalue 25 has |W gamma| = 25 |cos(psi - top)|.
    # The two sides have distinct axes. At the last site neither side
    # reaches the level, but their principal directions still exist.
    a = np.tile([9., 12., 16.], (3, 1))
    b = np.tile([16., -12., 9.], (3, 1))
    visible = np.array([15., 25., 26.])
    for dtype in (np.float64, np.float32):
        directions = C._stripe_directions(a, b.astype(dtype), visible**2)
        for start, axis in [(6, np.arctan2(4., 3.)), (10, np.arctan2(-3., 4.))]:
            plus, minus, top, other = directions[start:start+4]
            assert top.dtype == (a.dtype if start == 6 else dtype)
            # One ulp at pi covers rounding the phase and adding a quarter turn.
            tol = np.spacing(top.dtype.type(np.pi))
            np.testing.assert_allclose(top, axis, atol=tol, rtol=0)
            np.testing.assert_allclose(other, axis + np.pi / 2, atol=tol, rtol=0)
            for root, sign in [(plus, 1), (minus, -1)]:
                np.testing.assert_allclose(root, [axis + sign * np.arccos(15/25), axis, 0.],
                                           atol=tol, rtol=0)


def test_packed_stripe_products_keep_precision_and_limiting_direction():
    rng = np.random.default_rng(42)
    for dtype in (np.float64, np.float32, np.float16):
        a, b = rng.normal(size=(2, 23, 3)).astype(dtype)
        a = np.asfortranarray(a)
        for other in (a, b):
            # Expand the symmetric matrices independently. In half
            # precision einsum can round differently from two products.
            A, B = [w[:, [0, 1, 1, 2]].copy().reshape(-1, 2, 2) for w in (a, other)]
            full = np.einsum("kji,kjl->kil", A, B)
            got = np.stack(C._stripe_product(a, other), axis=1)
            np.testing.assert_array_equal(got, full.reshape(-1, 4))

    # As gamma tends to (-1, 0) from above the gradients approach
    # the directions (1, -1) and (0, 1). A negative zero in atan2
    # can select the other side of this vanishing gradient.
    a = np.array([[-1., 1., 2.]])
    b = np.array([[0., -0., 1.]])
    for left, right in ((a, b), (b, a)):
        np.testing.assert_allclose(C.stripe_kink(left, right), [135.], rtol=0, atol=1e-10)
    with np.testing.assert_raises_regex(ValueError, "matching"):
        C.stripe_kink(np.repeat(a, 2, axis=0), np.repeat(b, 3, axis=0))


def test_panel_box_resolves_interior_extrema_and_defers_trims():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Precision import Precision
    # One off-centre peak. Neither the pole hull nor the knot corners give its height.
    def f(x, y):
        return 12 - 3 * (x - .23)**2 - 5 * (y - .612)**2
    s = _graph(f, 0, 1, 0, 1).insert_knots(u=[.08, .08, .65, .68], v=[.1, .11, .75, .88])
    tol = Precision.Confusion_s()
    expected = np.linalg.norm(np.array([1., 1., 12 - f(1, 0)]) + 2 * tol)
    for scale in (1, -1):       # reverse which signed extremum is inside the face
        face = s.with_poles(s.poles * scale + [1234, 12, -500]).face()
        assert abs(C._panel_size(face) - expected) < tol
        assert C.part_size(face) == C._panel_size(face)
    # A rectangular crop that cuts away the maximum cannot use the support.
    crop = BRepBuilderAPI_MakeFace(s.geom, .5, 1., .5, 1., tol).Face()
    assert C._panel_size(crop) is None
    assert abs(C.part_size(crop) - np.linalg.norm([.5, .5, f(.5, .612) - f(1, 1)])) < 1e-6
    assert C._panel_size(s.insert_knots(u=[.08]).face()) is None


def test_single_polynomial_span_keeps_competing_extrema_after_step():
    import tempfile
    from math import comb
    from numpy.polynomial import Chebyshev
    from OCP.Precision import Precision
    from loadpath import step

    # z = 25 (f(u) + f(v)), where f(t) = T_11(2t-1) - t. The tilt
    # makes the first and last interior lobes set the stripe scale.
    n = 11
    a = [(-1)**(n-i) * comb(2*n, 2*i) / comb(n, i) - i/n for i in range(n+1)]
    i, j = np.indices((n+1, n+1))
    panel = SU.Surface(np.stack((120*i/n, 60*j/n, 25*np.add.outer(a, a)), -1), n, n)
    f = Chebyshev.basis(n, domain=[0, 1]) - Chebyshev([.5, .5], domain=[0, 1])
    span = np.ptp(f(np.r_[0., f.deriv().roots(), 1.]))
    tol = Precision.Confusion_s()
    expected = np.linalg.norm(np.array([120., 60., 50*span]) + 2*tol)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "lobes.step")
        for surface in (panel, panel.insert_knots(u=[.5], v=[.5])):
            SU.write_step(surface, path, full_precision=True)
            assert abs(C.part_size(step.read_step(path)) - expected) < tol


def test_single_span_ridge_reduction_charges_transverse_drift():
    from OCP.Precision import Precision

    # The trough 2v = u + .23 reaches both u edges. A small quadratic
    # across it leaves the only minimum at u = .42, away from the rim.
    tol = Precision.Confusion_s()
    for tilt in (0., tol/8, 1e-4):
        def height(u, v):
            return 40*(2*v - u - .23)**2 + tilt*(u - .42)**2

        panel = _graph(height, 0, 1, 0, 1)
        for net in (panel.poles, panel.poles.transpose(1, 0, 2)):
            peak = C._ridge_peak(-net[:, :, 2], tol)
            if tilt > tol:
                assert peak is None
            else:
                assert abs(peak) < tol
            bounds, origin, _ = C._panel_extrema(SU.Surface(net).face(), tol)
            assert abs(origin[2] - bounds[2]) < tol
            assert abs(origin[2] + bounds[5] - height(0, 1)) < tol


def test_short_knot_spans_set_the_stripe_scale_at_a_distant_join():
    import tempfile
    from OCP.Precision import Precision
    from loadpath import step

    # The middle cardinal cubic peaks at 2/3 at u=.252. Across v the
    # two inner poles give 60v(1-v), so the crown is 10 mm high.
    x, y = np.mgrid[0:100:9j, 0:50:4j]
    z = np.zeros_like(x)
    z[4, 1:3] = 20.
    knots = [0.]*4 + [.25, .251, .252, .253, .254] + [1.]*4
    crown = SU.Surface(np.stack((x, y, z), axis=-1), uknots=knots)
    # Same height along a full-width ridge. On the first span, with
    # t = u/.008, the active basis peaks at t = 9/19 with value 225/361.
    x, y = np.mgrid[0:100:6j, 0:50:4j]
    z = np.zeros_like(x)
    z[1, :] = 10 * 361/225
    knots = [0.]*4 + [.008, .018] + [1.]*4
    ridge = SU.Surface(np.stack((x, y, z), axis=-1), uknots=knots)
    # Raising the degree and repeating a knot preserves the ridge even
    # though the new basis permits a jump in the second derivative.
    g = ridge.geom.Copy()
    g.IncreaseDegree(5, 3)
    repeated = SU.Surface.from_geom(g).insert_knots(u=[.008])
    # Neither a full-multiplicity knot nor further degree elevation
    # changes the position of the peak on the first span.
    g.IncreaseDegree(6, 3)
    sextic = SU.Surface.from_geom(g)
    # Exchange axes and reverse the shared side's parameter. STEP
    # can now store the same straight trim as a two-pole spline.
    across = SU.Surface(sextic.poles[:, ::-1].transpose(1, 0, 2), 3, 6, vknots=sextic.uknots)
    # On the first quadratic span the second basis is 2t - 13t²/9.
    # It peaks at 9/13. Vary the height along a ruling, then put the
    # peak inside both axes using (1 + 4v - 5v²) * 5/9 at v = 2/5.
    def quadratic(profile):
        x, y = np.meshgrid(np.linspace(0, 100, 5), np.linspace(0, 50, len(profile)), indexing="ij")
        z = np.zeros_like(x)
        z[1] = 10 * 13/9 * np.array(profile)
        return SU.Surface(np.stack((x, y, z), axis=-1), 2, len(profile)-1, uknots=knots[1:-1])

    ruled = quadratic([.5, 1.])
    swapped = SU.Surface(ruled.poles[:, ::-1].transpose(1, 0, 2), 1, 2, vknots=ruled.uknots)
    dome = quadratic([5/9, 5/3, 0.])
    # The tensor basis B peaks at (9/13)(1/2). Doubling the weight
    # of its pole changes that factor to 2B/(1+B), peaking at 18/35.
    poles = dome.poles.copy()
    poles[:, :, 2] = 0.
    poles[1, 1, 2] = 10 * 35/18
    weights = np.ones(poles.shape[:2])
    weights[1, 1] = 2.
    rational = SU.Surface(poles, 2, 2, uknots=dome.uknots, weights=weights)
    # A single span can hide the same peak. Weights 20**i replace u
    # by t = 20u/(1+19u). The product B1^5(t) B1^2(v) peaks at
    # t=1/5 (u=1/81), v=1/2. Double its weight as above.
    i, j = np.mgrid[:6, :3]
    peak = (i == 1) & (j == 1)
    f = .5 * (4/5)**4
    poles = np.stack((20*i, 25*j, peak * (10 * (1+f)/(2*f))), axis=-1)
    single = SU.Surface(poles, 5, 2, weights=20.**i * (1 + peak))
    # At x=100 each sheet is flat. The continuation has curvature -k
    # there. Omitting the peak puts this jump below one stripe.
    k = C.STRIPE_PITCH / 130.2
    end = _graph(lambda x, y: -k/2 * (x-100)**2, 100, 120, 0, 50)
    # A C0 knot or degree elevation on the neighbour leaves the
    # parabola unchanged. Its kernel box must not hide the ridge.
    elevated = end.geom.Copy()
    elevated.IncreaseDegree(6, 3)
    tol = Precision.Confusion_s()
    assert C._panel_extrema(_notched_face(single.geom), tol) is None
    diagonal = np.linalg.norm(np.array([120., 50., 10. + 200*k]) + 2*tol)
    for pair in ([crown, end], [end.insert_knots(u=[.5]), crown],
                 [ridge, end], [ridge.insert_knots(u=[.008 * 9/19]), end],
                 [repeated, end], [ridge, end.insert_knots(u=[.5]*3)],
                 [SU.Surface.from_geom(elevated), ridge],
                 [ridge.insert_knots(u=[.018]*2), end], [end, sextic],
                 [across, end.insert_knots(u=[.5])], [ruled, end], [end, swapped], [dome, end],
                 [rational, end], [end.insert_knots(u=[.5]), rational], [single, end]):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "crown.step")
            SU.write_step(_shell(pair), path, full_precision=True)
            shell = step.read_step(path)
        report = C.check(shell, detail=True)
        edge, = report["edges"]
        assert abs(report["size"] - diagonal) < tol
        assert report["size"] == C.part_size(shell) == C._Inspection(shell).size
        assert edge["G1"] < 1e-10 and abs(edge["G2"] - k) < 1e-12
        assert abs(edge["stripeJump"] - k * diagonal / C.STRIPE_PITCH) < 1e-9
        assert report["class"] == "none" and report["counts"]["fail"]["kink"] == 1


def test_nearly_level_ridge_still_needs_both_directions():
    from OCP.Precision import Precision

    # Even the nearest knot at x=.5 misses the trough by more than tol.
    def f(x, y):
        return 1e-5 * (x - .27)**2 + 1000 * (y - .37)**2

    g = _graph(f, 0, 1, 0, 1).geom
    g.IncreaseDegree(4, 5)
    face = SU.Surface.from_geom(g).insert_knots(u=[.5]).face()
    tol = Precision.Confusion_s()
    bounds, origin, _ = C._panel_extrema(face, tol)
    assert abs(origin[2] - bounds[2]) < tol
    assert abs(origin[2] + bounds[5] - f(1, 1)) < tol


def test_discarded_corner_cannot_change_stripe_scale_on_a_mixed_shell():
    from OCP.Precision import Precision
    from loadpath import step

    def base(x, y):
        return -.01 * ((x - .25)**2 + (y - .75)**2)

    panel = _graph(base, 0, 1, 0, 1).insert_knots(u=[.5]*3, v=[.5]*3)
    # Full UV bounds alone do not make a rational patch a rectangle.
    weights = np.ones(panel.poles.shape[:2])
    weights[-1, -1] = 2.
    rational = SU.Surface(panel.poles, uknots=panel.uknots, vknots=panel.vknots, weights=weights)
    assert C._panel_extrema(_notched_face(rational.geom), Precision.Confusion_s()) is None
    # The lower neighbour sets both Z extrema, at (.25, -1) and (1, -.1875).
    lower = _graph(lambda x, y: base(x, y) + .05*y*y, 0, 1, -1, 0)
    tol = Precision.Confusion_s()
    expected = np.linalg.norm(np.array([1., 2., .019375 + .01265625]) + 2*tol)
    for extension in (0., 10.):
        poles = panel.poles.copy()
        poles[-1, -1, 2] += extension  # supported entirely in the missing quadrant
        face = _notched_face(panel.with_poles(poles).geom)
        for order in ([face, lower], [lower, face]):
            shell = _shell(order)
            assert step.shape_valid(shell)
            report = C.check(shell, target="A+")
            assert abs(report["size"] - expected) < tol
            assert report["pass"] and report["counts"]["graded"] == 1


def _oblique_quintic(f, extension):
    g = _graph(f, 0, 1, 0, 1).geom
    g.IncreaseDegree(5, 5)
    panel = SU.Surface.from_geom(g).insert_knots(u=[.11, .34, .71], v=[.12, .38, .84])
    poles = panel.poles.copy()
    # The last basis function vanishes unless u > .71 and v > .84.
    # The retained pentagon lies entirely in u + v <= 1.23.
    poles[-1, -1, 2] += extension
    panel = panel.with_poles(poles)
    panel.sample_uv = np.array([[0, 0], [1, 0], [1, .23], [.23, 1], [0, 1]])
    return SU.trim_panel(panel, np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]]))


def test_rim_bisection_keeps_both_orders_at_the_workspace_limit():
    from unittest.mock import patch
    from OCP.Precision import Precision

    # Both slanted edges reach the minimum at u = 3/8, in opposite
    # halves. The straight connector needs no subdivision.
    e = C._BSplineFace.from_surface(_graph(lambda u, v: (u-.375)**2, 0, 1, 0, 1))
    lines = np.array([[[0., 0.], [1., .25]], [[1., .25], [1., 1.]], [[1., 1.], [0., .75]]])
    second = np.zeros((3, 3))
    second[0, 2] = 2.
    tol = Precision.Confusion_s()
    budget = 4 * max(e.A.shape[0], 3*e.A.shape[1]) * 8
    with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", budget - 1):
        assert C._rim_extrema(e, lines, second, tol) is None
    with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", budget):
        with np.errstate(under="raise"):
            expected = C._rim_extrema(e, lines, second, tol)
        with patch.object(np, "vstack", wraps=np.vstack) as stack:
            actual = C._rim_extrema(e, lines, second, tol)
    np.testing.assert_array_equal(actual, expected)
    assert abs(e.origin[2] - actual[2]) < tol
    if C._spline_row_jit():
        stack.assert_not_called()


def test_oblique_trim_resolves_edge_and_interior_extrema():
    from OCP.Precision import Precision

    def f(u, v):
        return u * (v + .1) * (u + v - .8)

    # On u + v = s, u(v + .1) <= ((s + .1)/2)**2. The bound is tight
    # at the interior minimum (s = .5) and at the edge maximum (s = 1.23).
    tol = Precision.Confusion_s()
    expected = np.linalg.norm(np.array([1., 1., f(.665, .565) - f(.3, .2)]) + 2*tol)
    face = _oblique_quintic(f, -10.)
    size = C.part_size(face)
    assert abs(size - expected) < tol
    assert C._panel_size(face) == size


def test_oblique_trim_keeps_a_peak_in_a_partly_cut_span():
    from OCP.Precision import Precision

    def f(u, v):
        return 2 - (u - .477)**2 - (v - .697)**2

    # The peak is inside the cut span, the minimum at (1, 0).
    # Including the discarded corner instead gives a height over 11.
    tol = Precision.Confusion_s()
    expected = np.linalg.norm(np.array([1., 1., 2 - f(1, 0)]) + 2*tol)
    for extension in (0., 10.):
        face = _oblique_quintic(f, extension)
        assert abs(C.part_size(face) - expected) < tol


def test_stationary_mask_keeps_tolerance_ties_in_both_directions():
    from OCP.Precision import Precision

    tol = Precision.Confusion_s()
    # Only the first difference can bring the hull within reach of zero.
    edge = np.array([0., tol, 1., 2.])
    beyond = edge.copy()
    beyond[1] = np.nextafter(tol, np.inf)
    rows = np.array([edge, beyond, -edge, -beyond])
    nets = np.repeat(rows[:, :, None], 6, axis=2)
    for batch in (nets, nets.transpose(0, 2, 1)):
        expected = [True, False, True, False]
        np.testing.assert_array_equal(C._stationary_mask(batch, tol), expected)
        with np.errstate(over="raise"):
            np.testing.assert_array_equal(C._stationary_mask(batch, tol), expected)


def test_oblique_trim_rejects_monotone_spans_before_building_a_grid():
    from unittest.mock import patch
    from OCP.Precision import Precision

    # The high corner lies beyond the diagonal cut. The maximum on the
    # retained part is on the cut, and neither derivative vanishes.
    face = _oblique_quintic(lambda u, v: u+v, 0.)
    tol = Precision.Confusion_s()
    with patch.object(np, "meshgrid", wraps=np.meshgrid) as grid:
        bounds, origin, trimmed = C._panel_extrema(face, tol)
    assert trimmed and abs(bounds[5] + origin[2] - 1.23) < tol
    grid.assert_not_called()


def test_shell_skips_only_enclosed_oblique_trims():
    from unittest.mock import patch
    from OCP.BRep import BRep_Builder
    from OCP.Precision import Precision
    from OCP.TopoDS import TopoDS_Compound

    # The first cut spans [-1, 2] in X and Y and [-2, 4] in Z. Only
    # the third panel extends it, at a stationary point off the rim.
    outer = _graph(lambda x, y: 2*x, -1, 2, -1, 2)
    outer.sample_uv = np.array([[0, 0], [1, 0], [1, .25], [.25, 1], [0, 1]])
    frame = SU.trim_panel(outer, np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]]))
    inner = _oblique_quintic(lambda u, v: u + v, 0.)
    crown = _oblique_quintic(lambda u, v: 6 - (u-.3)**2 - (v-.4)**2, 0.)
    builder, group = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(group)
    for face in (frame, inner, crown):
        builder.Add(group, face)
    tol = Precision.Confusion_s()
    expected = np.linalg.norm(np.array([3., 3., 8.]) + 2*tol)
    with patch.object(C, "_rim_extrema", wraps=C._rim_extrema) as rim:
        size = C.part_size(group)
    assert abs(size - expected) < tol and size == C._Inspection(group).size
    assert rim.call_count == 2


def test_oblique_trim_keeps_a_stationary_knot_on_a_steep_graph():
    from OCP.Precision import Precision

    # The peak lies exactly on both knot lines. Curvature in Z
    # does not affect the constant X or Y along the straight sides.
    def f(u, v):
        return -1000 * ((u - .34)**2 + (v - .38)**2)

    tol = Precision.Confusion_s()
    expected = np.linalg.norm(np.array([1., 1., -f(1, 0)]) + 2*tol)
    face = _oblique_quintic(f, 1000.)
    assert abs(C._panel_size(face) - expected) < tol


def test_oblique_hole_excludes_the_stationary_point():
    from OCP.Precision import Precision

    # A diamond removes the centre of the bowl. The four nearest
    # points are in the middle of the hole edges.
    panel = _graph(lambda u, v: (u-.5)**2 + (v-.5)**2, 0, 1, 0, 1)
    panel.sample_uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1],
                                [.5, .25], [.75, .5], [.5, .75], [.25, .5]])
    triangles = [[0, 1, 4], [1, 2, 5], [2, 3, 6], [3, 0, 7],
                 [0, 4, 7], [1, 5, 4], [2, 6, 5], [3, 7, 6]]
    tol = Precision.Confusion_s()
    expected = np.linalg.norm(np.array([1., 1., .5 - .25**2/2]) + 2*tol)
    for mesh in (np.array(triangles), np.array(triangles)[:, ::-1]):
        assert abs(C._panel_size(SU.trim_panel(panel, mesh)) - expected) < tol


def test_oblique_trim_moves_a_stationary_point_across_a_slanted_edge():
    from OCP.Precision import Precision

    # Retain s = v - u/2 - .625 <= 0. The bowl's minimum moves from
    # a discarded knot cell through a cut cell and onto the face.
    # At s = 0 the edge minimum is at (.382, .816), between knots.
    tol = Precision.Confusion_s()
    mesh = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]])
    for d in (.12, .002, -.002):
        def f(u, v):
            return (u + v/2 - .79)**2 + (v - u/2 - .625 - d)**2/8

        g = _graph(f, 0, 1, 0, 1).geom
        g.IncreaseDegree(3, 5)
        panel = SU.Surface.from_geom(g).insert_knots(u=[.31, .35, .35, .40], v=[.812]*4 + [.85, .9, .95])
        panel.sample_uv = np.array([[0., 0.], [1., 0.], [1., 1.], [.75, 1.], [0., .625]])
        for triangles in (mesh, mesh[:, ::-1]):
            face = SU.trim_panel(panel, triangles)
            bounds, origin, trimmed = C._panel_extrema(face, tol)
            assert trimmed
            np.testing.assert_allclose(origin - bounds[:3], [0., 0., max(d, 0.)**2/8], rtol=0, atol=tol)
            np.testing.assert_allclose(origin + bounds[3:], [1., 1., f(0, 0)], rtol=0, atol=tol)


def test_standalone_size_walks_each_oblique_wire_once():
    from unittest.mock import patch
    from OCP.Precision import Precision

    # Two trims of the same bowl. Only the second keeps its minimum.
    panel = _graph(lambda u, v: (u-.75)**2 + (v-.75)**2, 0, 1, 0, 1)
    triangles = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]])
    tol = Precision.Confusion_s()
    for s in (.25, .75):
        panel.sample_uv = np.array([[0, 0], [1, 0], [1, s], [s, 1], [0, 1]])
        face = SU.trim_panel(panel, triangles)
        # The discarded minimum projects onto u + v = 1 + s.
        height = 2*.75**2 - max(.5-s, 0.)**2/2
        expected = np.linalg.norm(np.array([1., 1., height]) + 2*tol)
        with patch.object(C, "_spline_boxes", wraps=C._spline_boxes) as walk:
            assert abs(C.part_size(face) - expected) < tol
        walk.assert_called_once()


def test_oblique_size_and_combs_share_the_wire_but_resample():
    from unittest.mock import patch

    # The maximum is inside the face and off the subdivision lines.
    # Size refinement needs several levels after clearing the wire.
    panel = _graph(lambda u, v: 1 - (u-.31)**2 - (v-.43)**2, 0, 1, 0, 1)
    panel.sample_uv = np.array([[0, 0], [1, 0], [1, .25], [.25, 1], [0, 1]])
    face = SU.trim_panel(panel, np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]]))
    size = C.part_size(face)
    expected = C.face_metrics(face, grid=36, size=size)
    with patch.object(C, "_spline_boxes", wraps=C._spline_boxes) as boxes, \
            patch.object(C, "_spline_inside", wraps=C._spline_inside) as grids, \
            patch.object(C, "_classify_points", wraps=C._classify_points) as queries:
        report = C.check(face, grid=12, refine_grid=36, detail=True)
    assert report["size"] == size and report["faceMetrics"] == expected
    boxes.assert_called_once()
    assert [len(call.args[1]) for call in grids.call_args_list] == [12**2, 36**2]
    assert len(queries.call_args_list) > 2
    assert all(call.args[0] is queries.call_args_list[0].args[0] for call in queries.call_args_list)
    # Even a cached five-edge wire needs a budget above ten endpoints.
    cached = C._CombFace(face)
    trim = C._trim_boxes(cached, 36**2)
    assert trim is not None and C._trim_boxes(cached, 11) is trim
    assert C._trim_boxes(cached, 10) is None


def test_compound_reuses_each_placed_trim_but_resamples_both_grids():
    from unittest.mock import patch
    from OCP.BRep import BRep_Builder
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS_Compound
    from OCP.gp import gp_Trsf, gp_Vec

    # Two placements of one cut bowl, the second reversed in a nested group.
    panel = _graph(lambda u, v: (u-.31)**2 + (v-.43)**2, 0, 1, 0, 1)
    panel.sample_uv = np.array([[0, 0], [1, 0], [1, .25], [.25, 1], [0, 1]])
    face = SU.trim_panel(panel, np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]]))
    builder = BRep_Builder()
    group, nested = TopoDS_Compound(), TopoDS_Compound()
    builder.MakeCompound(group)
    builder.MakeCompound(nested)
    builder.Add(group, face)
    builder.Add(nested, face.Reversed())
    shift = gp_Trsf()
    shift.SetTranslation(gp_Vec(3., 0., 5.))
    builder.Add(group, nested.Moved(TopLoc_Location(shift)))

    size = C.part_size(group)
    expected = C.face_metrics(group, grid=24, size=size)
    with patch.object(C, "_spline_boxes", wraps=C._spline_boxes) as walks, \
            patch.object(C, "_spline_inside", wraps=C._spline_inside) as grids:
        report = C.check(group, grid=12, refine_grid=24, detail=True)
    assert report["size"] == size and report["faceMetrics"] == expected
    assert walks.call_count == 2
    assert [len(c.args[1]) for c in grids.call_args_list] == [12**2, 12**2, 24**2, 24**2]

    # A smaller workspace must still give the same grade one panel at a time.
    with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", 2048):
        assert C._share_compound_panels(nested) and not C._share_compound_panels(group)
        streamed = C.check(group, grid=12, refine_grid=24, detail=True)
    for r in (report, streamed):
        del r["seconds"]
    assert report == streamed


def test_trim_insertion_shares_layout_but_rechecks_poles_and_continuity():
    from unittest.mock import patch
    from OCP.Precision import Precision

    # The notch follows the two C0 knots. Its high point is at
    # (1, .5) or (.5, 1), even when the height changes.
    def sheet(height):
        s = _graph(lambda u, v: height*(u + v), 0, 1, 0, 1)
        return s.insert_knots(u=[.25] + [.5]*3, v=[.5]*3 + [.75])

    tol = Precision.Confusion_s()
    first, second = sheet(1.), sheet(2.)
    size = C._panel_size(_notched_face(first.geom))
    assert abs(size - np.linalg.norm(np.array([1., 1., 1.5]) + 2*tol)) < tol
    with patch.object(C, "_insert_spans", side_effect=AssertionError("repeated insertion")):
        size = C._panel_size(_notched_face(second.geom))
        assert abs(size - np.linalg.norm(np.array([1., 1., 3.]) + 2*tol)) < tol
        # An oblique cut on the very same surface still needs C1.
        second.sample_uv = np.array([[0, 0], [1, 0], [1, .25], [.25, 1], [0, 1]])
        oblique = SU.trim_panel(second, np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]]))
        assert C._panel_size(oblique) is None


def test_knot_trim_bounds_include_retained_interior_peaks_only():
    from OCP.Precision import Precision

    def peak(x, y):
        return 1 - (x - .19)**2 - (y - .84)**2

    # The minimum lies at (1, 0). An even higher peak in the removed
    # corner has no bearing on either extremum.
    panel = _graph(peak, 0, 1, 0, 1).insert_knots(u=[.125, .5, .5], v=[.5, .5])
    poles = panel.poles.copy()
    poles[-1, -1, 2] += 8.
    face = _notched_face(panel.with_poles(poles).geom)
    tol = Precision.Confusion_s()
    expected = np.linalg.norm(np.array([1., 1., 1 - peak(1., 0.)]) + 2*tol)
    assert abs(C._panel_size(face) - expected) < tol
    # Same notch across the middle of a span must defer to OCCT.
    off = _graph(peak, 0, 1, 0, 1).insert_knots(u=[.125, .51], v=[.5])
    assert C._panel_size(_notched_face(off.geom)) is None


def test_knot_trim_excludes_a_hole_but_defers_a_bowed_rim():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Precision import Precision
    from loadpath import step

    panel = _graph(lambda x, y: (x-.5)**2 + (y-.5)**2, 0, 1, 0, 1)
    g = panel.insert_knots(u=[.25, .75], v=[.25, .75]).geom
    path = [(.25, .25), (.25, .75), (.75, .75), (.75, .25), (.25, .25)]
    curves = [np.linspace(a, b, 4) for a, b in zip(path, path[1:])]
    tol = Precision.Confusion_s()
    for bow in (0., .1):
        curves[0][1:3, 0] += bow
        hole = SU.wire_of(SU._edge_on(g, points, False) for points in curves)
        maker = BRepBuilderAPI_MakeFace(g, tol)
        maker.Add(hole)
        face = maker.Face()
        assert step.shape_valid(face)
        if bow:
            assert C._panel_size(face) is None
        else:
            # The minimum is on the middle of a hole edge, not at the centre.
            expected = np.linalg.norm(np.array([1., 1., .5 - .25**2]) + 2*tol)
            assert abs(C._panel_size(face) - expected) < tol


def test_refined_shell_size_includes_extrema_in_both_local_frames():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Precision import Precision

    def f(x, y):
        return 12 - 3 * (x - .23)**2 - 5 * (y - .612)**2

    def panel(lo, hi, du, dv):
        s = _graph(f, lo, hi, 0, 1).insert_knots(u=[.08, .65, .68], v=[.1, .11, .75, .88])
        geom = s.geom.Copy()
        geom.IncreaseDegree(du, dv)
        elevated = SU.Surface.from_geom(geom)
        return elevated.with_poles(elevated.poles + [1250, -350, 800])

    left, right = panel(-1, 0, 4, 5), panel(0, 1, 5, 4)
    tol = Precision.Confusion_s()
    diagonal = np.linalg.norm(np.array([2., 1., 12 - f(-1, 0)]) + 2 * tol)
    for a, b in ((left, right), (right, left)):
        size = C._panel_size(_shell([a, b]))
        assert size is not None and abs(size - diagonal) < tol
    # Split the right half across two elevated panels. The far end still
    # sets the X maximum and the left half sets the Z minimum.
    split = _shell([left, panel(0, .5, 6, 5), panel(.5, 1, 4, 6)])
    assert abs(C._panel_size(split) - diagonal) < tol
    # A single cropped face invalidates the shortcut for the entire shell.
    crop = BRepBuilderAPI_MakeFace(right.geom, 0., .1, 0., 1., tol).Face()
    assert C._panel_size(_shell([left, crop])) is None


def test_shell_grade_reads_each_spline_once_and_resamples_the_combs():
    from unittest.mock import patch

    # Enough spans for sizing to extract Bézier cells on both faces.
    def panel(x):
        s = _graph(lambda u, v: .03*u*u + .02*v*v, x, x+1, 0, 1)
        return s.insert_knots(u=[.2, .45, .7], v=[.1, .4, .9])

    shell = _shell([panel(-1), panel(0)])
    size = C.part_size(shell)
    expected = C.face_metrics(shell, grid=36, size=size)
    edges, _ = C.edge_metrics(shell, samples=12)
    with patch.object(C._BSplineFace, "__init__", autospec=True, side_effect=C._BSplineFace.__init__) as read, \
            patch.object(C, "_bezier_spans", wraps=C._bezier_spans) as spans, \
            patch.object(C, "_comb_metrics", wraps=C._comb_metrics) as combs:
        grade = C.check(shell, target="A+", grid=12, refine_grid=36, detail=True)
    assert grade["pass"] and grade["size"] == size
    assert [call.args[1] for call in combs.call_args_list] == [12, 36]
    assert grade["faceMetrics"] == expected
    assert grade["edges"] == [{k: v for k, v in row.items() if k != "points"} for row in edges]
    assert read.call_count == 2
    assert spans.call_count == 2  # distinct U and V knots shared by the two faces
    # A missing or out-of-order entry must not size both faces from
    # the same net, even when their UV boxes and knots are identical.
    panels = C._Inspection(shell).panels
    assert C._panel_size(shell, panels[1:]) == size


def test_bezier_extraction_captures_degree_five_terms_in_short_spans():
    from scipy.interpolate import BSpline
    from scipy.special import comb

    # On the first span the fourth basis is a multiple of t³. Even
    # a large fourth weight must leave the first three controls alone.
    t = np.r_[np.zeros(4), .25, .251, .252, .253, .254, np.ones(4)]
    basis = BSpline(t, np.eye(9), 3)
    rows = C._bezier_spans(basis, rational=True)
    assert rows.min() >= 0 and rows[2, 3] == 0

    # Include independent first and second derivatives at .63.
    for p, repeats in ((1, 1), (2, 1), (2, 2), (3, 2), (4, 2), (5, 2),
                       (4, 3), (5, 4), (3, 3), (5, 5), (6, 1), (9, 9)):
        t = np.r_[np.zeros(p + 1), .1, .1001, np.repeat(.63, repeats), np.ones(p + 1)]
        basis = BSpline(t, np.eye(len(t) - p - 1), p)
        if repeats == p:
            from loadpath import panelerror
            assert C._bezier_spans(basis) is None
            with np.testing.assert_raises_regex(ValueError, "continuous first derivatives"):
                panelerror._spans(basis)
            rows = C._bezier_spans(basis, allow_c0=True)
        else:
            rows = C._bezier_spans(basis)
        spans = rows.reshape(-1, p + 1, len(basis.c))
        x = np.linspace(0, 1, p + 3)[:, None]
        j = np.arange(p + 1)
        bernstein = comb(p, j) * x**j * (1 - x)**(p - j)
        knots = np.unique(t)
        for a, b, coefficients in zip(knots, knots[1:], spans):
            np.testing.assert_allclose(bernstein @ coefficients, basis(a + x[:, 0] * (b - a)), atol=1e-12)

        # Crop across the short span, then strictly inside one span.
        for lo, hi in ((.10002, .63), (.2, .4)):
            rows = C._bezier_spans(basis, rational=True, interval=(lo, hi))
            cuts = np.unique(np.clip(knots, lo, hi))
            spans = rows.reshape(len(cuts)-1, p+1, len(basis.c))
            assert rows.min() >= 0.
            for a, b, coefficients in zip(cuts, cuts[1:], spans):
                np.testing.assert_allclose(bernstein @ coefficients, basis(a + x[:, 0] * (b - a)), atol=1e-12)


def test_polynomial_crop_sets_the_stripe_scale_from_the_retained_peak():
    import tempfile
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Precision import Precision
    from loadpath import step

    # The central cubic reaches 2/3 on the middle knot. Multiplying
    # by 60v(1-v) gives a 10 mm crown at v=1/2 and 7.5 mm at v=3/4.
    x, y = np.mgrid[0:100:9j, 0:50:3j]
    z = np.zeros_like(x)
    z[4, 1] = 30.
    knots = np.r_[[0.]*4, .25 + np.arange(5)/1024, [1.]*4]
    g = SU.Surface(np.stack((x, y, z), -1), 3, 2, uknots=knots).geom
    tol = Precision.Confusion_s()
    for lo, height in ((.125, 10.), (.75, 7.5)):
        face = BRepBuilderAPI_MakeFace(g, 0., 1., lo, .875, tol).Face()
        expected = np.linalg.norm(np.array([100., 50*(.875-lo), height]) + 2*tol)
        assert abs(C.part_size(face) - expected) < tol

    # Missing the crown reduces the shell diagonal below 126 mm and
    # hides a curvature break at the far end of the same panel.
    crop = BRepBuilderAPI_MakeFace(g, 0., 1., .125, .875, tol).Face()
    k = C.STRIPE_PITCH / 126
    end = _graph(lambda x, y: -k/2 * (x-100)**2, 100, 120, 6.25, 43.75)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "crown.step")
        SU.write_step(_shell([crop, end]), path, full_precision=True)
        shell = step.read_step(path)
    report = C.check(shell, detail=True)
    edge, = report["edges"]
    expected = np.linalg.norm(np.array([120., 37.5, 10. + 200*k]) + 2*tol)
    assert abs(report["size"] - expected) < tol
    assert report["size"] == C.part_size(shell)
    assert edge["G1"] < 1e-10 and abs(edge["G2"] - k) < 1e-12
    assert abs(edge["stripeJump"] - expected/126) < 1e-9
    assert report["class"] == "none" and report["counts"]["fail"]["kink"] == 1


def test_polynomial_crop_charges_trim_drift_in_spatial_units():
    from OCP.Precision import Precision
    from loadpath.booleans import box

    tol = Precision.Confusion_s()
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    path = [(0., .25), (1., .25), (1., .75-tol/8), (0., .75), (0., .25)]
    for height in (1., 1000.):
        g = SU.Surface(np.stack((x, height*y, x*0), -1), 1, 1).geom
        face = _bezier_crop(g, zip(path, path[1:]))
        assert not C._CombFace(face).rectangle
        size = C._panel_size(face, crop_box=box)
        if height == 1.:
            assert abs(size - np.linalg.norm(np.array([1., .5, 0.]) + 2*tol)) < tol
        else:
            assert size is None


def test_trim_envelope_bounds_a_refitted_step_gap_without_closing_the_classifier():
    import tempfile
    from OCP.Precision import Precision
    from loadpath import step

    # STEP refits the sloped left edge near the top corner. The two
    # pcurves disagree there, but their 3D edges meet at the same vertex.
    w, h, a = 256., 2.**-16, .125
    s, t = np.mgrid[0:1:4j, 0:1:4j]
    y = w*(t + np.array([0., 1., 1., 0.])[:, None]/96)
    panel = SU.Surface(np.stack((48*s, y, 24*(t-s)), -1))
    panel.sample_uv = np.array([[0., 0.], [1., 0.], [1., 1.], [a, 1+h]])
    face = SU.trim_panel(panel, np.array([[0, 1, 2], [0, 2, 3]]))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "refit.step")
        SU.write_step(face, path, full_precision=True)
        reopened = step.read_step(path)
    assert step.shape_valid(reopened)
    trimmed, = C._topology(reopened)[0]
    assert C._trim_boxes(trimmed, 4096) is None
    # Y peaks on the top trim. Z peaks at its left end.
    q = (1 - 32*h/(1-a))/2
    ymax = w*(1 + h*(1-q)/(1-a) + q*(1-q)/32)
    tol = Precision.Confusion_s()
    expected = np.linalg.norm(np.array([48., ymax, 24*(2+h-a)]) + 2*tol)
    for shape in (face, reopened):
        assert abs(C.part_size(shape) - expected) < tol
    assert C._trim_boxes(trimmed, 4096) is None


def test_vertex_path_rejects_a_bow_between_coincident_trim_ends():
    from OCP.Precision import Precision

    # Both ends coincide with the vertex to kernel precision. The
    # diagonal between them leaves its tolerance ball at the midpoint.
    tol = Precision.Confusion_s()
    u, v = np.mgrid[0:1:4j, 0:1:4j]
    uv = np.array([[0., 0.], [1., 1.]])
    for height in (0., 2*tol):
        z = height*np.array([0., 4/3, 4/3, 0.])[:, None] + 0*v
        panel = SU.Surface(np.stack((u*tol/2, v*tol/2, z), -1))
        assert bool(C._vertex_path(panel, uv, np.zeros(3), tol)) == (height == 0.)


def test_oblique_trim_excludes_the_support_corner_after_step():
    import tempfile
    from OCP.Precision import Precision
    from loadpath import step

    # At the top left, Z = 6*(1+h-a). The untrimmed (0,1)
    # corner at Z = 6 makes the one-stripe check fail spuriously.
    w, h, a = 2048., 2.**-16, .125
    s, t = np.mgrid[0:1:4j, 0:1:4j]
    ss = np.array([0., 0., 1/3, 1.])[:, None]
    panel = SU.Surface(np.stack((48*s, w*(t+(s-ss)/32), 6*(t-s)), -1))
    panel.sample_uv = np.array([[0., 0.], [1., 0.], [1., 1.], [a, 1+h]])
    face = SU.trim_panel(panel, np.array([[0, 1, 2], [0, 2, 3]]))
    # Join a parabola at s=1. Shift the transverse tangent along
    # the join to make its Y component zero. In that frame the
    # left profile has second derivative 12/32 in Z.
    tangent = np.array([0., w, 6.])
    normal = np.cross([48., 0., -6*31/32], tangent / np.linalg.norm(tangent))
    k = C.STRIPE_PITCH / 2064.931
    acc = 12/32 + k*np.linalg.norm(normal)**3/normal[2]
    z = 6*(t-1) - 1.5*31/32*s + acc*ss/32
    side = SU.Surface(np.stack((48+12*s, w*t, z), -1))
    shell = _shell([face, side.face()])
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "corner.step")
        SU.write_step(shell, path, full_precision=True)
        reopened = step.read_step(path)
    # The top trim peaks between vertices. The far end of the side sets min Z.
    q = (1 - 32*h/(1-a))/2
    ymax = w*(1 + h*(1-q)/(1-a) + q*(1-q)/32)
    tol = Precision.Confusion_s()
    expected = np.linalg.norm(np.array([60., ymax, 6*(1+h-a)-z[-1, 0]]) + 2*tol)
    for shape in (shell, reopened):
        report = C.check(shape, target="A+", samples=12, grid=18, detail=True)
        edge, = report["edges"]
        assert abs(report["size"] - expected) < tol
        assert report["size"] == C.part_size(shape)
        assert abs(edge["G2"] - k) < 1e-12
        assert abs(edge["stripeJump"] - expected/2064.931) < 1e-9
        assert report["class"] == "A+"


def test_short_rim_span_exposes_a_stripe_break_after_step():
    import tempfile
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Precision import Precision
    from loadpath import step

    # The middle span rises to 36t(1-t) in its own parameter.
    # An oblique cut away from the ridge puts sizing on the kernel path.
    x, y = np.mgrid[0:10, 0:2]
    z = np.zeros_like(x)
    z[4:6] = 12
    knots = np.repeat([0., .375, .375 + 2.**-19, 1.], [4, 3, 3, 4])
    panel = SU.Surface(np.stack((x, 2*y, z), -1), 3, 1, uknots=knots)
    tol = Precision.Confusion_s()
    # Edges ending at u=.25 still reference the full 3D spline.
    # The cropped face stops at x=2, before the ridge starts.
    crop = BRepBuilderAPI_MakeFace(panel.geom, 0., .25, 0., 1., tol).Face()
    lo, hi = C._fallback_box(crop)
    np.testing.assert_allclose(hi-lo, np.array([2., 2., 0.]) + 2*tol, rtol=0., atol=tol)

    panel.sample_uv = np.array([[0., 0.], [1., 0.], [1., 1.], [.125, 1.], [0., .5]])
    face = SU.trim_panel(panel, np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]]))
    k = C.STRIPE_PITCH / 12
    end = _graph(lambda x, y: -k*(x-9)**2/2, 9., 11., 0., 2.)
    shell = _shell([face, end])
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ridge.step")
        SU.write_step(shell, path, full_precision=True)
        reopened = step.read_step(path)
    expected = np.linalg.norm(np.array([11., 2., 9. + 2*k]) + 2*tol)
    for shape in (shell, reopened):
        report = C.check(shape, target="A+", samples=12, grid=17, detail=True)
        edge, = report["edges"]
        assert abs(report["size"] - expected) < tol
        assert report["size"] == C.part_size(shape)
        assert abs(edge["G2"] - k) < 1e-12
        assert abs(edge["stripeJump"] - expected/12) < 1e-9
        assert report["class"] == "none" and report["counts"]["fail"]["kink"] == 1


def test_enclosed_endpoints_cannot_hide_a_short_rim_span():
    from OCP.BRep import BRep_Builder
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.Precision import Precision
    from OCP.TopoDS import TopoDS_Compound
    from OCP.gp import gp_Pnt

    # The blocks' combined box encloses all edge endpoints. The weights
    # reparameterize the middle span by t = 2u/(1+u). Its height
    # 90t(1-t)^2 reaches 40/3 at t=1/3, well above both blocks.
    x, y = np.mgrid[0:10, 0:2]
    z = np.zeros_like(x)
    z[4] = 30
    weights = np.ones_like(x, dtype=float)
    weights[3:7] = np.array([1., 2., 4., 8.])[:, None]
    knots = np.repeat([0., .375, .375 + 2.**-30, 1.], [4, 3, 3, 4])
    panel = SU.Surface(np.stack((x, 2*y, z), -1), 3, 1, uknots=knots, weights=weights)
    builder, group = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(group)
    builder.Add(group, panel.face())
    for left in (-2., 10.):
        block = BRepPrimAPI_MakeBox(gp_Pnt(left, -1., -2.), gp_Pnt(left+1, 3., 1.))
        builder.Add(group, block.Shape())
    tol = Precision.Confusion_s()
    _, hi = C._fallback_box(group)
    assert abs(hi[2] - (40/3 + tol)) < tol


def test_fallback_keeps_a_step_rim_past_the_support_in_the_stripe_scale():
    import tempfile
    from OCP.Precision import Precision
    from loadpath import step

    # A triangular panel extends past the last knot opposite its join
    # with a parabola. Clipping the tip hides a one-stripe break.
    height, h = 10000., 2.**-16
    panel = _graph(lambda x, y: 0., 0., 100., 0., height)
    panel.sample_uv = np.array([[0., 0.], [1., 0.], [0., 1+h]])
    face = SU.trim_panel(panel, np.array([[0, 1, 2]]))
    k = C.STRIPE_PITCH / np.hypot(100., 100. + height*(1+h/2))
    side = _graph(lambda x, y: k*y**2/2, 0., 100., -100., 0.)
    shell = _shell([side, face])
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "tip.step")
        SU.write_step(shell, path, full_precision=True)
        reopened = step.read_step(path)
    tol = Precision.Confusion_s()
    expected = np.linalg.norm(np.array([100., 100. + height*(1+h), 5000*k]) + 2*tol)
    for shape in (shell, reopened):
        report = C.check(shape, target="A+", samples=12, grid=17, detail=True)
        edge, = report["edges"]
        assert abs(report["size"] - expected) < tol
        assert report["size"] == C.part_size(shape)
        assert abs(edge["G2"] - k) < 1e-12
        assert abs(edge["stripeJump"] - k*expected/C.STRIPE_PITCH) < 1e-9
        assert report["class"] == "none" and report["counts"]["fail"]["kink"] == 1


def test_fallback_keeps_an_edge_peak_between_vertices_beside_a_resolved_trim():
    from OCP.BRep import BRep_Builder
    from OCP.Precision import Precision
    from OCP.TopoDS import TopoDS_Compound

    # On the slanted top edge Y = height*(1 + h*(1-u) + u*(1-u)/32).
    # The 3D curve reaches its maximum at u = .5 - 16h.
    height, h = 10000., 2.**-16
    u, v = np.mgrid[0:1:4j, 0:1:4j]
    y = height * (v + np.array([0., 1., 1., 0.])[:, None]/96)
    panel = SU.Surface(np.stack((48*u, y, 24*(v-u)), -1))
    panel.sample_uv = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1+h]])
    face = SU.trim_panel(panel, np.array([[0, 1, 2], [0, 2, 3]]))
    builder, group = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(group)
    builder.Add(group, _oblique_quintic(lambda x, y: x+y, 0.))
    builder.Add(group, face)
    tol = Precision.Confusion_s()
    r = .5 - 16*h
    peak = height * (1 + h*(1-r) + r*(1-r)/32)
    expected = np.linalg.norm(np.array([48., peak, 24*(2+h)]) + 2*tol)
    for shape in (face, group):
        assert abs(C.part_size(shape) - expected) < tol


def test_polynomial_overhang_keeps_a_short_span_in_the_stripe_scale():
    import tempfile
    from OCP.Precision import Precision
    from loadpath import step

    # The cardinal cubic peaks at 2/3, the two middle V functions
    # sum to 3v(1-v). A bowed top edge grows the Y range by 25h.
    x, y = np.mgrid[0:100:9j, 0:50:4j]
    z = np.zeros_like(x)
    z[4, 1:3] = 20.
    knots = np.r_[[0.]*4, .25 + np.arange(5)/1024, [1.]*4]
    g = SU.Surface(np.stack((x, y, z), -1), uknots=knots).geom
    a, b, c, d = (0., 0.), (1., 0.), (1., 1.), (0., 1.)
    h = 2.**-38
    face = _bezier_crop(g, ([a, b], [b, c], [c, (.5, 1+h), d], [d, a]))
    # Losing the 10 mm peak would put this break below one stripe.
    k = C.STRIPE_PITCH / 130.2
    end = _graph(lambda x, y: -k/2 * (x-100)**2, 100, 120, 0, 50)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "overhang.step")
        SU.write_step(_shell([face, end]), path, full_precision=True)
        shell = step.read_step(path)
    assert step.shape_valid(shell)
    assert any(p.bounds[3] > 1. for p in C._Inspection(shell).panels)
    tol = Precision.Confusion_s()
    expected = np.linalg.norm(np.array([120., 50+25*h, 10+200*k]) + 2*tol)
    report = C.check(shell, detail=True)
    edge, = report["edges"]
    assert abs(report["size"] - expected) < tol
    assert report["size"] == C.part_size(shell)
    assert abs(edge["G2"] - k) < 1e-12
    assert abs(edge["stripeJump"] - expected/130.2) < 1e-9
    assert report["class"] == "none" and report["counts"]["fail"]["kink"] == 1


def test_polynomial_overhang_checks_spatial_drift_even_at_full_uv_bounds():
    from OCP.Precision import Precision
    from loadpath.booleans import box

    tol = Precision.Confusion_s()
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    # With the last corner inside, UVBounds still matches the knots.
    # Neither sign of the offset should relax grid classification.
    for h in (-C._UV_TOL/4, C._UV_TOL/4, 2*C._UV_TOL):
        path = [(0., 0.), (1., 0.), (1., 1.), (0., 1+h), (0., 0.)]
        for height in (1., 1000.):
            g = SU.Surface(np.stack((x, height*y, 0*x), -1), 1, 1).geom
            face = _bezier_crop(g, zip(path, path[1:]))
            assert not C._CombFace(face).rectangle
            size = C._panel_size(face, crop_box=box)
            if height == 1. and abs(h) <= C._UV_TOL:
                assert size is not None
                expected = np.linalg.norm(np.array([1., 1+max(h, 0.), 0.]) + 2*tol)
                assert abs(size - expected) < tol
            else:
                assert size is None


def test_polynomial_overhang_accounts_for_growth_beyond_a_short_end_span():
    from OCP.Precision import Precision
    from loadpath.booleans import box

    # On [0, 2h], Y = tol/16 * (1 - (1-v/(2h))^8). The derivative
    # hull on the support predicts only tol/4 across h, but at -h
    # the extrapolation adds more than tol to the diagonal.
    tol = Precision.Confusion_s()
    h = 2.**-32
    x, y = np.mgrid[0:1:2j, 0:1:17j]
    y[:, 1:9] = tol/16
    knots = np.repeat([0., 2*h, 1.], [9, 8, 9])
    g = SU.Surface(np.stack((x, y, 0*x), -1), 1, 8, vknots=knots).geom
    path = [(0., -h), (1., -h), (1., 1.), (0., 1.), (0., -h)]
    face = _bezier_crop(g, zip(path, path[1:]))
    assert C._CombFace(face).rectangle
    assert np.hypot(1., 1-g.Value(.5, -h).Y()) > np.sqrt(2.) + tol
    assert C._panel_size(face, crop_box=box) is None


def test_rational_crop_keeps_a_compressed_peak_in_the_stripe_scale():
    import tempfile
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Precision import Precision
    from loadpath import step

    # X=72t with t=32u/(1+31u), Y=64v. The product B1^4(t) B1^2(v)
    # peaks at u=1/97, v=1/2 with value 27/128. The crop keeps this
    # 16 mm peak but removes 8 mm from each end of the Y range.
    tol = Precision.Confusion_s()
    i, j = np.mgrid[:5, :3]
    z = 16*128/27 * ((i == 1) & (j == 1))
    s = SU.Surface(np.stack((18*i, 32*j, z), -1), 4, 2, weights=32.**i)
    crop = BRepBuilderAPI_MakeFace(s.geom, 0., 1., .125, .875, tol).Face()
    # The continuation bends away from the flat end at X=72. Omitting
    # the peak makes the same curvature jump appear below one stripe.
    k = C.STRIPE_PITCH / 102.5
    end = _graph(lambda x, y: -k/2 * (x-72)**2, 72, 90, 8, 56)
    expected = np.linalg.norm(np.array([90., 48., 16+162*k]) + 2*tol)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "crop.step")
        SU.write_step(_shell([crop, end]), path, full_precision=True)
        shell = step.read_step(path)
        # A detached panel inside the box makes STEP wrap the shells in
        # a compound. Missing the same crown would now give a false pass.
        inside = _graph(lambda x, y: 4., 75., 80., 10., 15.)
        SU.write_step([shell, inside], path, full_precision=True)
        assembly = step.read_step(path)
    report = C.check(shell, detail=True)
    edge, = report["edges"]
    assert abs(report["size"] - expected) < tol
    assert report["size"] == C.part_size(shell) == C._Inspection(shell).size
    assert edge["G1"] < 1e-10 and abs(edge["G2"] - k) < 1e-12
    assert abs(edge["stripeJump"] - expected*k/C.STRIPE_PITCH) < 1e-9
    assert report["class"] == "none" and report["counts"]["fail"]["kink"] == 1
    grouped = C.check(assembly, detail=True)
    assert abs(grouped["size"] - expected) < tol
    assert grouped["class"] == "none" and grouped["counts"]["fail"]["kink"] == 1


def test_nested_panel_compound_accumulates_locations_and_defers_mixed_shapes():
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.Precision import Precision
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS_Compound
    from OCP.gp import gp_Pnt, gp_Trsf, gp_Vec
    from loadpath.booleans import box

    builder = BRep_Builder()
    group, nested = TopoDS_Compound(), TopoDS_Compound()
    builder.MakeCompound(group)
    builder.MakeCompound(nested)
    face = _graph(lambda x, y: 0., 0., 10., 0., 20.).face()
    shift = gp_Trsf()
    shift.SetTranslation(gp_Vec(3., 0., 5.))
    loc = TopLoc_Location(shift)
    builder.Add(group, face)
    builder.Add(nested, face.Moved(loc))
    builder.Add(group, nested.Moved(loc))
    tol = Precision.Confusion_s()
    expected = np.linalg.norm(np.array([16., 20., 10.]) + 2*tol)
    assert abs(C._panel_size(group) - expected) < tol
    builder.Add(group, BRepBuilderAPI_MakeVertex(gp_Pnt(100., 0., 0.)).Vertex())
    assert C._panel_size(group, crop_box=box) is None
    lo, hi = box(group)
    assert C.part_size(group) == np.linalg.norm(hi-lo)


def test_reversed_step_crop_keeps_the_analytic_stripe_scale():
    import tempfile
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Precision import Precision
    from loadpath import step

    # Each quintic spans 100 mm. The crop retains the inner 50 mm
    # of each. On the retained left half, X = x/50 and
    # z = 8 B1^5(X) (y/50)^2. The right half and neighbour are flat.
    i, j = np.mgrid[:11, :3]
    x, y = 20*i-50., 50.*(j-1)
    w = 7.**np.minimum(i, 10-i)
    knots = [0.]*6 + [.5]*5 + [1.]*6
    z = np.zeros_like(x)
    flat = SU.Surface(np.stack((x, y, z), -1), 5, 2, uknots=knots, weights=w)
    # Expand B1^5(2t-1) in the original span's Bernstein basis.
    z[1] = 8*16*np.array([1., -1., 1.])
    z[0] = -5*z[1]
    net = np.stack((x, y, z), -1)[::-1].swapaxes(0, 1)
    bent = SU.Surface(net, 2, 5, vknots=knots, weights=w.T)
    cuts = [.25, .75]
    tol = Precision.Confusion_s()
    a = BRepBuilderAPI_MakeFace(bent.insert_knots(v=cuts).geom, .5, 1., .0625, .9375, tol).Face()
    b = BRepBuilderAPI_MakeFace(flat.insert_knots(u=cuts).geom, .0625, .9375, 0., .5, tol).Face()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "reversed.step")
        SU.write_step(_shell([a, b]), path, full_precision=True)
        shell = step.read_step(path)
    report = C.check(shell, detail=True)
    edge, = report["edges"]
    peak = 8*.8**4
    expected = np.linalg.norm(np.array([100., 100., peak]) + 2*tol)
    assert abs(report["size"] - expected) < tol
    assert report["size"] == C.part_size(shell) == C._Inspection(shell).size
    assert abs(edge["G2"] - 2*peak/50**2) < 1e-12
    assert abs(edge["stripeJump"] - expected*edge["G2"]/C.STRIPE_PITCH) < 1e-9


def test_extended_trim_needs_surface_support_and_a_spatial_bound():
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom2d import Geom2d_BSplineCurve
    from OCP.OCP.collections import Array1_gp_Pnt2d
    from OCP.Precision import Precision

    # Extend one side by half the UV tolerance. Its endpoint costs
    # too much height on the large face and leaves the support at v=1.
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    tol = Precision.Confusion_s()
    for degree, top, height in [(1, .75, 1.), (1, .75, 1000.), (1, 1., 1.), (2, .75, 1.)]:
        g = SU.Surface(np.stack((x, height*y, x*0), -1), 1, 1, weights=2**x).geom
        face = BRepBuilderAPI_MakeFace(g, 0., 1., .25, top, tol).Face()
        edge = next(e for e in SU.boundary_edges(face) if BRep_Tool.Range_s(e, face) == (.25, top))
        line = BRep_Tool.CurveOnSurface_s(edge, face, 0., 0.)
        n = degree + 1
        poles = Array1_gp_Pnt2d(1, n)
        for i, t in enumerate(np.linspace(.25, top, n)):
            poles.SetValue(i+1, line.Value(t))
        spline = Geom2d_BSplineCurve(poles, SU._arr1([.25, top]), SU._arr1([n, n], "int"), degree)
        builder = BRep_Builder()
        builder.UpdateEdge(edge, spline, face, tol)
        builder.Range(edge, face, .25, top + C._UV_TOL/2)
        panel = C._CombFace(face)
        size = C._panel_size(face, [panel])
        assert (size is not None) == (degree == 1 and top < 1. and height == 1.)
        # Keep extended trims out of the shared trim-box cache.
        assert panel.trim_boxes is None
        assert C._trim_boxes(panel, 36**2) is None


def test_rational_crops_on_one_carrier_use_their_own_intervals():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Precision import Precision

    # Both axes have the same knots. X=2u/(1+u), Y=v. The cuts discard
    # entire spans, split others and meet at a repeated knot.
    tol = Precision.Confusion_s()
    x, y = np.mgrid[0:1:3j, 0:1:3j]
    s = SU.Surface(np.stack((x, y, x*0), -1), 2, 2, weights=4**x)
    knots = [.125, .5, .5, .875]
    g = s.insert_knots(u=knots, v=knots).geom
    left, right = [BRepBuilderAPI_MakeFace(g, a, b, .25, .75, tol).Face()
                   for a, b in ((.125, .5), (.5, .875))]
    for faces in ([left, right], [right, left]):
        size = C._panel_size(_shell(faces))
        assert abs(size - np.linalg.norm(np.array([14/15-2/9, .5, 0.]) + 2*tol)) < tol


def test_nearly_rectangular_rational_crop_needs_a_spatial_bound():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Precision import Precision

    # Same UV discrepancy on a small and a large face. It encloses
    # more than the spatial tolerance on the second face.
    tol = Precision.Confusion_s()
    path = [(0., .25), (1., .25), (1., .75-C._UV_TOL/2), (0., .75), (0., .25)]
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    for height in (1., 1000.):
        g = SU.Surface(np.stack((x, height*y, x*0), -1), 1, 1, weights=2**x).geom
        wire = SU.wire_of(SU._edge_on(g, np.linspace(a, b, 4), False) for a, b in zip(path, path[1:]))
        face = BRepBuilderAPI_MakeFace(g, wire, True).Face()
        assert not C._CombFace(face).rectangle
        if height == 1.:
            assert abs(C._panel_size(face) - np.linalg.norm(np.array([1., .5, 0.]) + 2*tol)) < tol
        else:
            assert C._panel_size(face) is None


def _bezier_crop(g, sides):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace
    from OCP.BRepLib import BRepLib
    from OCP.Geom2d import Geom2d_BSplineCurve
    from OCP.OCP.collections import Array1_gp_Pnt2d
    from OCP.gp import gp_Pnt2d
    from loadpath.turnedstep import _knots

    edges = []
    for points in sides:
        n = len(points)
        poles = Array1_gp_Pnt2d(1, n)
        for i, xy in enumerate(points, 1):
            poles.SetValue(i, gp_Pnt2d(*xy))
        curve = Geom2d_BSplineCurve(poles, *_knots([0.]*n + [1.]*n), n-1)
        edges.append(BRepBuilderAPI_MakeEdge(curve, g).Edge())
    face = BRepBuilderAPI_MakeFace(g, SU.wire_of(edges), True).Face()
    BRepLib.BuildCurves3d_s(face)
    return face


def test_extended_trim_bounds_a_peak_beyond_the_pcurve_knots():
    from OCP.Geom2d import Geom2d_BSplineCurve
    from OCP.OCP.collections import Array1_gp_Pnt2d
    from OCP.gp import gp_Pnt2d

    # y = t*(17/8-t) peaks at 17/16. Neither the original control
    # hull nor the extended edge endpoints reach above 9/8.
    points = [(0., 0.), (.5, 17/16), (1., 9/8)]
    for a, b, order in [(1/8, 9/8, points), (-1/8, 7/8, points[::-1])]:
        poles = Array1_gp_Pnt2d(1, 3)
        for i, xy in enumerate(order, 1):
            poles.SetValue(i, gp_Pnt2d(*xy))
        curve = Geom2d_BSplineCurve(poles, SU._arr1([0., 1.]), SU._arr1([3, 3], "int"), 2)
        sites, (_, upper), _ = C._pcurve_extrema(curve, a, b)
        assert abs(upper[1] - (17/16)**2) < 1e-14
        assert abs(sites[:, 1].max() - upper[1]) < 1e-14
        assert C._pcurve_extrema(curve, 1., 2.) is None
        assert C._pcurve_extrema(curve, 0., 1.25) is None


def test_rational_overhang_includes_a_refitted_cubic_past_its_last_knot():
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.Precision import Precision
    from loadpath import step

    # STEP can put the edge end one float beyond the last knot.
    # v = 1 + 3*h*t²*(1-t) reaches 1 + 4*h/9 at t = 2/3.
    h, length, weight = 2.**-32, 1000., 128.
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    patch = SU.Surface(np.stack((x, length*y, 0*x), -1), 1, 1, weights=weight**(1-y))
    p, q, r, s = (0., 0.), (1., 0.), (1., 1.), (0., 1.)
    face = _bezier_crop(patch.geom, ([p, q], [q, r], [r, (2/3, 1.), (1/3, 1+h), s], [s, p]))
    edge = next(e for e in SU.boundary_edges(face)
                if BRep_Tool.CurveOnSurface_s(e, face, 0., 0.).Degree() == 3)
    BRep_Builder().Range(edge, face, 0., np.nextafter(1., 2.))
    assert step.shape_valid(face)
    tol = Precision.Confusion_s()
    peak = length*(1+4*h/9)/(1-(weight-1)*4*h/9)
    expected = np.linalg.norm(np.array([1., peak, 0.]) + 2*tol)

    def clipped(f):
        return np.zeros(3)-tol, np.array([1., length, 0.])+tol

    panel = C._CombFace(face)
    size = C._panel_size(face, [panel], crop_box=clipped)
    assert size is not None and abs(size - expected) < tol
    assert panel.trim_boxes is None and C._trim_boxes(panel, 36**2) is None


def test_rational_overhang_needs_a_spatial_bound():
    from unittest.mock import patch as mock_patch
    from OCP.Precision import Precision
    from loadpath import booleans, step

    # The right rim reaches u = 1+h/2 at v = 1/2. Its X coordinate
    # u/(a*(1-u)+u) can move much further than the UV discrepancy.
    h = C._UV_TOL/2
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    p, q, r, s = (0., 0.), (1., 0.), (1., 1.), (0., 1.)
    sides = ([p, q], [q, (1+h, .5), r], [r, s], [s, p])
    tol = Precision.Confusion_s()
    for a in (2., 1000.):
        surface = SU.Surface(np.stack((x, y, 0*x), -1), 1, 1, weights=a**(1-x))
        peak = (1+h/2)/(1-(a-1)*h/2)
        expected = np.linalg.norm(np.array([peak, 1., 0.]) + 2*tol)
        for patch in (surface, surface.insert_knots(u=[.25, .75])):
            face = _bezier_crop(patch.geom, sides)
            assert step.shape_valid(face)
            panel = C._CombFace(face)
            assert not panel.rectangle
            size = C._panel_size(face)
            assert size == C._panel_size(face, [panel])
            if a == 2.:
                assert size is not None and abs(size - expected) < tol
            else:
                assert size is None
                # Keep a resolved kernel peak but reject an undersized box.
                for width in (peak, .5):
                    lo, hi = np.zeros(3)-tol, np.array([width, 1., 0.])+tol
                    with mock_patch.object(booleans, "box", return_value=(lo, hi)) as kernel:
                        estimate = C.part_size(panel)
                    assert kernel.call_count == 1
                    kept = np.array([max(1., width), 1., 0.])
                    assert abs(estimate - np.linalg.norm(kept + 2*tol)) < tol


def test_rational_overhang_extends_only_the_terminal_polynomials():
    from scipy.interpolate import BPoly

    # Large extensions in span units make a shared-span width error visible.
    t = np.linspace(0., 1., 11)
    for n in (1, 3):
        poles = np.arange(n*4*2, dtype=float).reshape(n, 4, 2)**2
        extended = poles.copy()
        C._extend_end_spans(extended, .25, .5)
        for i in range(n):
            start, end = (-.25 if i == 0 else 0.), (1.5 if i == n-1 else 1.)
            original = BPoly(poles[i, :, None], [0., 1.])
            actual = BPoly(extended[i, :, None], [0., 1.])
            np.testing.assert_allclose(actual(t), original(start + (end-start)*t), atol=1e-12, rtol=1e-13)


def test_rational_overhang_bounds_each_side_separately():
    from unittest.mock import patch as mock_patch
    from OCP.Precision import Precision
    from loadpath import booleans, step

    # The bowed top reaches v = 1+h/2. It changes Y = height*v/(2-v)
    # but cannot change the much wider X range of the shallow panel.
    h = C._UV_TOL/2
    tol = Precision.Confusion_s()
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    p, q, r, s = (0., 0.), (1., 0.), (1., 1.), (0., 1.)
    sides = ([p, q], [q, r], [r, (.5, 1+h), s], [s, p])
    for height in (1., 1000.):
        surface = SU.Surface(np.stack((1000*x, height*y, 0*x), -1), 1, 1, weights=2.**(1-y))
        peak = height * (1+h/2)/(1-h/2)
        expected = np.linalg.norm(np.array([1000., peak, 0.]) + 2*tol)
        for patch in (surface, surface.insert_knots(u=[.5], v=[.25, .75])):
            face = _bezier_crop(patch.geom, sides)
            assert step.shape_valid(face)
            # A tall panel still needs the kernel for Y. Its loose X
            # estimate must not leak into the diagonal in either case.
            box = -np.ones(3)*tol, np.array([1001., peak, 0.])+tol
            with mock_patch.object(booleans, "box", return_value=box) as kernel:
                size = C.part_size(face)
            assert kernel.call_count == int(height == 1000.)
            assert abs(size - expected) < tol


def test_rational_overhang_recovers_a_peak_beyond_the_last_knot():
    from OCP.BRep import BRep_Builder
    from OCP.Precision import Precision
    from OCP.TopoDS import TopoDS_Shell
    from loadpath import step

    # Y = length*v/(a*(1-v)+v). A cubic rim adds 3*h*t*(1-t)^2
    # to v, peaking at t = 1/3, away from both ends and the midpoint.
    h, length, a = C._UV_TOL/2, 1000., 128.
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    origin = np.array([4096., -8192., 512.])
    patch = SU.Surface(origin + np.stack((x, length*y, 0*x), -1), 1, 1, weights=a**(1-y))
    patch = patch.insert_knots(u=[.25, .75], v=[.5])
    p, q, r, s = (0., 0.), (1., 0.), (1., 1.), (0., 1.)
    sides = ([p, q], [q, r], [r, (2/3, 1+h), (1/3, 1.), s], [s, p])
    face = _bezier_crop(patch.geom, sides)
    assert step.shape_valid(face)
    tol = Precision.Confusion_s()
    peak = length * (1+4*h/9)/(1-(a-1)*4*h/9)
    expected = np.linalg.norm(np.array([1., peak, 0.])+2*tol)

    # Simulate a face box that stops at v = 1 despite the trim.
    def clipped(f):
        return origin-tol, origin + [1., length, 0.] + tol

    assert C._panel_size(face) is None
    assert abs(C._panel_size(face, crop_box=clipped) - expected) < tol
    builder, shell = BRep_Builder(), TopoDS_Shell()
    builder.MakeShell(shell)
    builder.Add(shell, face)
    assert abs(C._panel_size(shell, crop_box=clipped) - expected) < tol


def test_rational_overhang_bounds_an_oscillating_rim():
    from OCP.Precision import Precision
    from loadpath import step

    # U(t) = 3*h*t*(1-t)*(1-2*t) on the left. Both endpoints and the
    # midpoint lie at zero, but the curve reaches -h/sqrt(12).
    h, tol = 2.**-24, Precision.Confusion_s()
    p, q, r, s = (0., 0.), (1., 0.), (1., 1.), (0., 1.)
    sides = ([p, q], [q, r], [r, s], [s, (h, 2/3), (-h, 1/3), p])
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    patch = SU.Surface(np.stack((1000*x, y, 0*x), -1), 1, 1, weights=2.**x)
    d = h/np.sqrt(12.)
    reach = 2000*d/(1-d)  # X = 2000*U/(1+U)
    expected = np.linalg.norm(np.array([1000+reach, 1., 0.])+2*tol)

    for sheet in (patch, patch.insert_knots(u=[.25, .75])):
        face = _bezier_crop(sheet.geom, sides)
        assert step.shape_valid(face)
        size = C._panel_size(face)
        assert size is not None and abs(size - expected) < tol
        assert C.part_size(C._CombFace(face)) == size

    # On a tilted sheet the rim attains min X away from min Y.
    # A box clipped at U = 0 must recover the reach in X alone.
    tilted = SU.Surface(np.stack((1000*x, y, 1000*x+y), -1), 1, 1, weights=2.**x)
    face = _bezier_crop(tilted.geom, sides)
    assert step.shape_valid(face)

    def clipped(f):
        return -np.ones(3)*tol, np.array([1000., 1., 1001.])+tol

    expected = np.linalg.norm(np.array([1000+reach, 1., 1001.])+2*tol)
    assert C._panel_size(face) is None
    assert abs(C._panel_size(face, crop_box=clipped) - expected) < tol

    # Crossing a knot or losing the positive denominator bound must
    # still defer the entire face to the kernel.
    for knot in (h/2, 2*h):
        face = _bezier_crop(patch.insert_knots(u=[knot]).geom, sides)
        assert step.shape_valid(face)
        assert C._panel_extrema(face, tol, crop_box=C._DEFER_CROP) is None


def test_rational_overhang_excludes_an_unattained_outer_corner():
    from OCP.Precision import Precision

    # The highest Y on this tilted plane is at the centre of the bow.
    # Z = X+Y still peaks at the right endpoint, where Y is only 1000.
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    patch = SU.Surface(1000*np.stack((x, y, x+y), -1), 1, 1, weights=2.**(1-y))
    h, tol = C._UV_TOL/2, Precision.Confusion_s()
    p, q, r, s = (0., 0.), (1., 0.), (1., 1.), (0., 1.)
    sides = ([p, q], [q, r], [r, (.5, 1+h), s], [s, p])
    peak = 1000*(1+h/2)/(1-h/2)
    for sheet in (patch, patch.insert_knots(u=[.25, .75], v=[.5])):
        face = _bezier_crop(sheet.geom, sides)
        box = C._panel_extrema(face, tol, crop_box=C._DEFER_CROP)
        np.testing.assert_allclose(box.upper[3:], [1000., peak, 2000.], atol=tol, rtol=0.)


def test_rational_overhang_bounds_an_edge_peak_between_corners():
    from OCP.Precision import Precision
    from loadpath import step

    # Z = X - 8*(v-t)^2. The outer rectangle puts the full bow at
    # the peak even when it is close to the end of the trimmed edge.
    x, y = np.mgrid[0:1:2j, 0:1:3j]
    h, tol = C._UV_TOL/2, Precision.Confusion_s()
    for end, t in ((1., 1-1/1024), (1., .5), (.75, 1/1024)):
        # The opposite corner can sit a little closer to v=0 than q.
        low = 2.**-42 if end < 1 else 0.
        p, q, r, s = (0., 0.), (end, low), (end, 1.), (0., 1.)
        sides = ([p, q], [q, (end+h, (1+low)/2), r], [r, s], [s, p])
        z = 1000*x - 8*np.array([t*t, t*(t-1), (1-t)**2])
        patch = SU.Surface(np.stack((1000*x, y, z), -1), 1, 2, weights=4.**(1-x))
        w = (t-low)/(1-low)
        u = end + 2*h*w*(1-w)
        reached = 1000*u/(4-3*u)
        for sheet in (patch, patch.insert_knots(u=[.5], v=[.5])):
            g, path = sheet.geom, sides
            if end < 1:  # Also exercise a crop inside the knots on the V edge.
                g.ExchangeUV()
                path = [[(v, u) for u, v in side[::-1]] for side in sides[::-1]]
            face = _bezier_crop(g, path)
            assert step.shape_valid(face)
            box = C._panel_extrema(face, tol, crop_box=C._DEFER_CROP)
            ceiling = box.upper[5] + box.origin[2]
            assert reached - 1e-12 <= ceiling <= reached + tol


def test_rational_overhang_bounds_a_peak_above_the_inner_rectangle():
    from OCP.Precision import Precision
    from loadpath import step

    # The right rim crosses U = 1. Its largest U and the peak in Z
    # are far apart. At v the rim already beats the inset rectangle
    # by much more than the box tolerance.
    h, v = 2.**-32, 1-1/1024
    p, q, r, s = (0., 0.), (1., 0.), (1., 1.), (0., 1.)
    sides = ([p, q], [q, (1-h, 1/3), (1+h, 2/3), r], [r, s], [s, p])
    u = 1 + 3*h*v*(1-v)*(2*v-1)
    reached = 1000*u/(4-3*u)
    tol = Precision.Confusion_s()
    x, y = np.mgrid[0:1:2j, 0:1:3j]
    for ratio in (1., 2.):
        # Z = X - 8*(Y-t)^2, Y = ratio*V/(1-V+ratio*V).
        t = ratio*v/(1-v+ratio*v)
        z = 1000*x - 8*np.array([t*t, t*(t-1), (1-t)**2])
        weights = 4.**(1-x)*ratio**(2*y)
        patch = SU.Surface(np.stack((1000*x, y, z), -1), 1, 2, weights=weights)
        for sheet in (patch, patch.insert_knots(u=[.5], v=[.5])):
            g, path = sheet.geom, sides
            if ratio != 1:
                g.ExchangeUV()
                path = [[(b, a) for a, b in side[::-1]] for side in sides[::-1]]
            face = _bezier_crop(g, path)
            assert step.shape_valid(face)
            box = C._panel_extrema(face, tol, crop_box=C._DEFER_CROP)
            assert box.lower[5] + box.origin[2] < reached - tol
            assert reached - 1e-12 <= box.upper[5] + box.origin[2] <= reached + tol


def test_rational_overhang_locates_a_peak_inside_an_oscillating_trim():
    from OCP.Precision import Precision
    from loadpath import step

    # On the rim U = 1+d(v), X = 1000 U/(4-3U), Y = 2v/(1+v).
    # Set t so X - 8*(Y-t)^2 is stationary at v. Its second derivative
    # in Y is negative throughout (|d'| <= 3h, |d''| <= 18h).
    h, tol = 2.**-32, Precision.Confusion_s()
    p, q, r, s = (0., 0.), (1., 0.), (1., 1.), (0., 1.)
    sides = ([p, q], [q, (1-h, 1/3), (1+h, 2/3), r], [r, s], [s, p])
    x, y = np.mgrid[0:1:2j, 0:1:3j]
    for v, sign, split in ((.25, 1, False), (.75, -1, False),
                           (.25, 1, True), (.75, -1, True)):
        d = 3*h*v*(1-v)*(2*v-1)
        slope = 4000*3*h*(-6*v*v+6*v-1)*(1+v)**2/(2*(1-3*d)**2)
        t = 2*v/(1+v) - slope/16
        peak = 1000*(1+d)/(1-3*d) - 8*(slope/16)**2
        z = 1000*x - 8*np.array([t*t, t*(t-1), (1-t)**2])
        # In the second coordinate X-Y the maximum is at q, where
        # the rim reaches X=1000 and dX/dY is strictly below one.
        sheet = SU.Surface(np.stack((1000*x, 1000*x-y, sign*z), -1), 1, 2,
                           weights=4.**(1-x)*2.**(2*y))
        # Both neighbours of a knot at the stationary point can beat
        # the inset, even though knot insertion preserves the geometry.
        if split:
            sheet = sheet.insert_knots(v=[v])
        g, path, axis = sheet.geom, sides, 5
        if sign < 0:
            g = sheet.insert_knots(u=[.5], v=[.5]).geom
            g.ExchangeUV()
            path = [[(b, a) for a, b in side[::-1]] for side in sides[::-1]]
            axis = 2
        face = _bezier_crop(g, path)
        assert step.shape_valid(face)
        box = C._panel_extrema(face, tol, crop_box=C._DEFER_CROP)
        assert peak - 1e-12 <= box.upper[axis] + sign*box.origin[2] <= peak + tol
        # The kernel can include the entire bow or miss even the inset.
        for width in (1001., 999.):
            estimate = box.estimate(tol, lambda _: (-np.full(3, width), np.full(3, width)))
            assert abs(estimate[axis] + sign*box.origin[2] - peak) <= tol
            assert abs(estimate[4] + box.origin[1] - 1000) <= tol


def test_rational_overhang_strip_ranges_match_closed_hulls():
    # Touching a knot counts on both sides. One arc lies in a gap,
    # another doubles back, and the last strip meets only a straight box.
    left, right = np.array([0., .5, .875]), np.array([.5, .625, 1.])
    arcs = np.array([[[.25, .5], [.125, .5], [.25, .5]],
                     [[0., .7], [-1., .8], [0., .75]],
                     [[.5, .125], [.75, .625], [.625, 0.]]])
    low, high = np.array([[.75, .875]]), np.array([[1., 1.]])
    rows = np.tile([[4., -3., 1.], [5., -1., 2.]], (6, 1, 1))
    width = .5
    lo, hi, caps, first, stop = C._rim_strip_caps(rows, arcs, low, high, left, right, width)
    np.testing.assert_array_equal(lo, [0., .25, .5, .5625, .875, .9375])
    np.testing.assert_array_equal(hi, [.25, .5, .5625, .625, .9375, 1.])
    lower = np.vstack((arcs.min(axis=1), low))
    upper = np.vstack((arcs.max(axis=1), high))
    meets = (lower[:, 1] <= hi[:, None]) & (upper[:, 1] >= lo[:, None])
    i = np.arange(len(rows))[:, None]
    np.testing.assert_array_equal((first <= i) & (i < stop), meets[:, :len(arcs)])
    x = np.where(meets, lower[:, 0], np.inf).min(axis=1) / width
    np.testing.assert_array_equal(caps, np.maximum(4-3*x, (5-x)/2))
    # Missing coverage or an unrepresentable midpoint must defer.
    assert C._rim_strip_caps(rows, arcs, low[:0], high[:0], left, right, width) is None
    right[-1] = np.nextafter(left[-1], 1.)
    assert C._rim_strip_caps(rows, arcs, low, high, left, right, width) is None


def test_rational_overhang_prunes_strips_and_arcs_in_order():
    # A tied strip drops out. Arcs can span a gap, hit just a dropped
    # strip, or miss all strips even when every strip survives.
    caps = np.array([0., 2., 1., 3., 0.])
    first = np.array([0, 3, 2, 1, 5, 0])
    stop = np.array([1, 4, 3, 2, 5, 5])
    i = np.arange(len(caps))[:, None]
    meets = (first <= i) & (i < stop)
    for excess in (-1., 1., 3.):
        rows = np.arange(45.).reshape(5, 3, 3)
        lo, hi = np.arange(5.), np.arange(5.) + .5
        arcs = np.arange(48.).reshape(6, 4, 2)
        keep = caps > excess
        expected = rows[keep], lo[keep], hi[keep], arcs[meets[keep].any(axis=0)]
        n, m = C._prune_rim(rows, lo, hi, caps, first, stop, arcs, excess)
        for got, want in zip((rows[:n], lo[:n], hi[:n], arcs[:m]), expected):
            np.testing.assert_array_equal(got, want)


def test_rational_overhang_compares_separated_edge_peaks():
    from OCP.Precision import Precision
    from loadpath import step

    h, tol = 2.**-32, Precision.Confusion_s()
    p, q, r, s = (0., 0.), (1., 0.), (1., 1.), (0., 1.)
    sides = ([p, q], [q, (1-h, 1/3), (1+h, 2/3), r], [r, s], [s, p])
    # Z = X - 8*v*(v-c)^2 reaches 1000 at q. For v <= 1/2, X <= 1000.
    # Beyond that, the penalty is at least 1/4 mm. The largest control
    # height is near c, separated from q by an inactive knot span.
    x, v = np.mgrid[0:1:2j, 0:1:4j]
    c = .25
    z = 1000*x - 8*np.array([0., c*c/3, 2*c*(c-1)/3, (1-c)**2])
    sheet = SU.Surface(np.stack((1000*x, v, z), -1), 1, 3, weights=4.**(1-x))
    face = _bezier_crop(sheet.insert_knots(v=[1/16, 1/8, .5]).geom, sides)
    assert step.shape_valid(face)
    box = C._panel_extrema(face, tol, crop_box=C._DEFER_CROP)
    # Trapping invalid operations selects the dense NumPy path.
    with np.errstate(invalid="raise"):
        dense = C._panel_extrema(face, tol, crop_box=C._DEFER_CROP)
    np.testing.assert_array_equal(box.upper, dense.upper)
    assert box.peaks == dense.peaks
    assert 1000 - 1e-12 <= box.upper[5] + box.origin[2] <= 1000 + tol
    low = box.estimate(tol, lambda _: (-np.full(3, 999.), np.full(3, 999.)))
    assert abs(low[5] + box.origin[2] - 1000) <= tol


def test_rational_overhang_retains_the_saddle_corner():
    from OCP.Precision import Precision
    from loadpath import step

    # On z=xy both coordinates at the shared trim corner reach b.
    # The inset stops at (1,1,1), more than a diagonal tolerance short.
    a, d = 500., C._UV_TOL/4
    tol = Precision.Confusion_s()
    b = (1+d)/(1-(a-1)*d)
    expected = np.linalg.norm(np.array([b, b, b*b]) + 2*tol)
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    for reverse in (False, True):
        u = 1-x if reverse else x
        surface = SU.Surface(np.stack((u, y, u*y), -1), 1, 1, weights=a**(2-u-y))
        lo, hi = (-d, 1.) if reverse else (0., 1+d)
        path = [(lo, 0.), (hi, 0.), (hi, 1+d), (lo, 1+d), (lo, 0.)]
        for patch in (surface, surface.insert_knots(u=[.25, .75], v=[.5])):
            face = _bezier_crop(patch.geom, zip(path, path[1:]))
            assert step.shape_valid(face)
            size = C._panel_size(face)
            assert size is not None and abs(size - expected) < tol
            assert size == C.part_size(C._CombFace(face))


def _sloping_ridge_report(path):
    import tempfile
    from loadpath import step

    i, j = np.mgrid[:5, :3]
    z = 16*128/27 * ((i == 1) & (j == 1))
    g = SU.Surface(np.stack((18*i, 64*j, z), -1), 4, 2, weights=32.**i).geom
    face = _bezier_crop(g, zip(path, path[1:]))
    k = C.STRIPE_PITCH/132
    i, j = np.mgrid[:3, :2]
    end = SU.Surface(np.stack((72.+9*i, 16+96*j, -162*k*(i == 2)), -1), 2, 1)
    with tempfile.TemporaryDirectory() as tmp:
        file = os.path.join(tmp, "slope.step")
        SU.write_step(_shell([face, end]), file, full_precision=True)
        return C.check(step.read_step(file), detail=True), k


def test_sloping_rational_crop_keeps_the_stripe_failure_after_step():
    from OCP.Precision import Precision

    # The 16 mm peak at u=1/97 is inside the sloping left cut.
    # X'(0)=72*32, so the missing strip spans at most 2^-24 mm in X.
    path = [(0., .125), (1., .125), (1., .875), (2.**-24/(72*32), .875), (0., .125)]
    report, k = _sloping_ridge_report(path)
    edge, = report["edges"]
    tol = Precision.Confusion_s()
    expected = np.linalg.norm(np.array([90., 96., 16+162*k]) + 2*tol)
    assert abs(report["size"] - expected) < tol
    assert abs(edge["G2"] - k) < 1e-12 and edge["stripeJump"] > 1.
    assert not report["pass"] and report["counts"]["fail"]["kink"] == 1


def test_refitted_rational_crop_keeps_the_stripe_failure_after_step():
    # STEP can replace this almost horizontal top with an oscillating
    # cubic. Its Y extent can grow, but the full peak at v=1/2 remains.
    from OCP.Precision import Precision

    path = [(0., .125), (1., .125), (1., .875), (0., .875-2.**-31), (0., .125)]
    report, k = _sloping_ridge_report(path)
    edge, = report["edges"]
    tol = Precision.Confusion_s()
    minimum = np.linalg.norm(np.array([90., 96., 16+162*k]) + 2*tol)
    assert report["size"] >= minimum - tol
    assert abs(edge["G2"] - k) < 1e-12 and edge["stripeJump"] > 1.
    assert not report["pass"] and report["counts"]["fail"]["kink"] == 1


def test_rational_crop_at_uv_tolerance_keeps_the_inset_test():
    # Moving the inset one float inside the face must not turn UV
    # roundoff into a resolved cut. The missing strip is 1e-6 mm tall.
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    g = SU.Surface(np.stack((x, 1000*y, 0*x), -1), 1, 1, weights=2**x).geom
    a, b, c, d = (0., 0.), (1., C._UV_TOL), (1., .75), (0., .75)
    face = _bezier_crop(g, ([a, b], [b, c], [c, d], [d, a]))
    assert C._panel_size(face) is None


def test_rational_crop_constrains_kernel_sides_independently():
    from unittest.mock import patch
    from OCP.Precision import Precision
    from loadpath import booleans

    # The bowed upper edge reaches half the height of its control
    # polygon above the endpoints. Its uncertain strip is wider than
    # the spatial tolerance, while the other three sides are exact.
    tol = Precision.Confusion_s()
    h = C._UV_TOL/2
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    g = SU.Surface(np.stack((x, 1000*y, 0*x), -1), 1, 1, weights=1+x).geom
    a, b, c, d = (0., .25), (1., .25), (1., .75-h), (0., .75-h)
    face = _bezier_crop(g, ([a, b], [b, c], [c, (.5, .75), d], [d, a]))
    assert C._panel_size(face) is None
    # Simulate a loose lower Y limit and a missed upper peak, then
    # a plausible upper estimate inside the surviving interval.
    peak = 1000*(.75-h/2)
    inside = 1000*(.75-h/4)
    for top, expected in ((1000*(.75-h), peak), (inside, inside)):
        lo = np.array([0., 249., 0.]) - tol
        hi = np.array([1., top, 0.]) + tol
        with patch.object(booleans, "box", return_value=(lo, hi)) as kernel:
            size = C.part_size(C._CombFace(face))
        assert kernel.call_count == 1
        assert abs(size - np.linalg.norm(np.array([1., expected-250, 0.]) + 2*tol)) < tol


def test_rational_crop_excludes_the_missing_corner_from_kernel_bounds():
    from unittest.mock import patch
    from OCP.Precision import Precision
    from loadpath import booleans

    tol = Precision.Confusion_s()
    length, h = 2048., 2.**-30
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    a, b, c, d = (0., .25), (1., .25), (1., .75-h), (0., .75)
    for sign in (1., -1.):
        # X/L = 2u/(1+u), Y/L = v. On the top edge X/2+Y
        # increases to c, while Y peaks at d. No point has both maxima.
        poles = length*np.stack((x, y, sign*(x/2+y)), -1)
        g = SU.Surface(poles, 1, 1, weights=1+x).geom
        face = _bezier_crop(g, ([a, b], [b, c], [c, d], [d, a]))
        assert C._panel_size(face) is None
        # Simulate the kernel taking Z from the uncut upper right corner.
        lo = length*np.array([0., .25, .25])
        hi = length*np.array([1., .75, 1.25])
        if sign < 0:
            lo[2], hi[2] = -hi[2], -lo[2]
        with patch.object(booleans, "box", return_value=(lo-tol, hi+tol)) as kernel:
            size = C.part_size(face)
        assert kernel.call_count == 1
        assert abs(size - np.linalg.norm(length*np.array([1., .5, 1.-h]) + 2*tol)) < tol


def test_rational_crop_keeps_attained_rim_height_within_kernel_tolerance():
    from OCP.Precision import Precision

    # The kernel can miss a known height by less than the tolerance
    # even when the inset alone leaves a larger uncertainty.
    tol = Precision.Confusion_s()
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    g = SU.Surface(np.stack((x, 1024*y, 0*x), -1), 1, 1, weights=1+x).geom
    a, b, c, d = (0., .25), (1., .25), (1., .75-2.**-30), (0., .75)
    face = _bezier_crop(g, ([a, b], [b, c], [c, d], [d, a]))
    lo = np.array([0., 256., 0.]) - tol
    hi = np.array([1., 768.-tol/2, 0.]) + tol
    heights, origin, _ = C._panel_extrema(face, tol, crop_box=lambda f: (lo, hi))
    assert abs(heights[4] + origin[1] - 768.) <= np.spacing(768.)


def test_rational_crop_keeps_kernel_padding_local_in_a_shell():
    from unittest.mock import patch
    from OCP.BRep import BRep_Builder
    from OCP.Precision import Precision
    from OCP.TopoDS import TopoDS_Shell
    from loadpath import booleans

    tol = Precision.Confusion_s()
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    origin = np.array([8192., -32768., 4096.])
    right = SU.Surface(origin + np.stack((x, 1000*y, 0*x), -1), 1, 1, weights=1+x)
    left = SU.Surface(origin + np.stack((x-1, 250+500*y, 0*x), -1), 1, 1, weights=1+x)
    a, b, c, d = (0., .25), (1., .25), (1., .75-C._UV_TOL/2), (0., .75)
    face = _bezier_crop(right.geom, ([a, b], [b, c], [c, d], [d, a]))
    expected = np.linalg.norm(np.array([2., 500., 0.]) + 2*tol)
    # Sew once so reversing the traversal cannot refit the common edge.
    faces = C._topology(_shell([left.face(), face]))[0]
    for order in (faces, faces[::-1]):
        builder, shell = BRep_Builder(), TopoDS_Shell()
        builder.MakeShell(shell)
        for f in order:
            builder.Add(shell, f)
        # Only the cropped face needs the kernel. The left face sets
        # the lower X bound, and the shell adds padding exactly once.
        lo, hi = origin + [0., 250., 0.] - tol, origin + [1., 751., 0.] + tol
        with patch.object(booleans, "box", return_value=(lo, hi)) as kernel:
            size = C.part_size(shell)
        assert kernel.call_count == 1 and abs(size - expected) < tol


def test_rational_crop_skips_enclosed_kernel_boxes_in_a_shell():
    from unittest.mock import patch
    from OCP.BRep import BRep_Builder
    from OCP.Precision import Precision
    from OCP.TopoDS import TopoDS_Shell
    from loadpath import booleans

    # Four strips of Z = X/2 + Y in different local frames. Every
    # narrow cut needs OCCT alone, but the end strips set all six
    # limits together. The middle two can at most tie the Y limits.
    tol = Precision.Confusion_s()
    origin = np.array([8192., -32768., 4096.])
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    cuts = []
    top = [.75, .75-2.**-30, .75, .75-2.**-30, .75]
    for i in range(4):
        poles = origin + 1024*np.stack((x+i, y, (x+i)/2+y), -1)
        g = SU.Surface(poles, 1, 1, weights=1+x).geom
        a, b, c, d = (0., .25), (1., .25), (1., top[i+1]), (0., top[i])
        cuts.append(_bezier_crop(g, ([a, b], [b, c], [c, d], [d, a])))
    faces = C._topology(_shell(cuts))[0]
    assert len(faces) == 4 and all(C._panel_size(f) is None for f in faces)
    expected = np.linalg.norm(1024*np.array([4., .5, 2.5]) + 2*tol)
    for order in (faces, faces[2:]+faces[:2], faces[::-1]):
        builder, shell = BRep_Builder(), TopoDS_Shell()
        builder.MakeShell(shell)
        for f in order:
            builder.Add(shell, f)
        with patch.object(booleans, "box", wraps=booleans.box) as kernel:
            size = C.part_size(shell)
        assert abs(size - expected) < tol
        assert kernel.call_count == 2


def test_rational_crop_certified_peaks_share_the_diagonal_budget():
    from unittest.mock import Mock
    from OCP.Precision import Precision

    tol = Precision.Confusion_s()
    budget = tol / np.sqrt(12.)
    lower = np.ones(6)
    peaks = {3: 2.}
    upper = np.ones(6) + budget
    upper[3] += 1.
    crop = C._CropBounds(None, np.zeros(3), lower, upper, peaks=peaks)
    kernel = Mock(return_value=(-lower[:3]-tol, lower[3:]+tol))
    mid = crop.estimate(tol, kernel)
    kernel.assert_not_called()
    assert np.all(upper - mid <= budget) and mid[3] >= peaks[3]
    assert lower[3] == 1.

    # Another face may supply every other side. A single unresolved
    # interval must still ask the kernel, even if a rim sample reaches it.
    upper[0] = 1. + 3*budget
    crop.rim = upper.copy()
    crop.estimate(tol, kernel)
    kernel.assert_called_once()


def test_rational_crop_rechecks_a_side_when_the_largest_hull_falls_short():
    from OCP.Precision import Precision

    tol = Precision.Confusion_s()
    # The first two hulls overlap. The second crop sets the maximum
    # even though its ceiling is lower. The third can only tie it.
    calls = []

    def box(i):
        calls.append(i)
        return np.full(3, -1.-tol), np.full(3, (2., 4., 4.)[i]+tol)

    crops = [C._CropBounds(i, np.zeros(3), np.ones(6), np.array([1., 1., 1., h, h, h]))
             for i, h in enumerate((6., 5., 4.))]
    best = C._include_crops(crops, np.zeros(3), np.ones(6), tol, box)
    np.testing.assert_array_equal(best, [1., 1., 1., 4., 4., 4.])
    assert calls == [0, 1]


def test_wide_rational_crop_bounds_a_peak_between_trim_knots():
    from OCP.Precision import Precision

    # Top edge V(t) = 5/8 + t/2 - 3t²/4 peaks at t=1/3. Its control
    # hull reaches 7/8 and the midpoint misses the actual maximum.
    a, b, c, d = (0., .25), (1., .25), (1., .625), (0., .375)
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    for tilted in (False, True):
        z = x+y if tilted else 0*x
        g = SU.Surface(np.stack((x, y, z), -1), 1, 1, weights=2**x).geom
        face = _bezier_crop(g, ([a, b], [b, c], [c, (.5, .875), d], [d, a]))
        size = C._panel_size(face)
        if tilted:
            # The upper-right corner would maximize X+Y. It was cut
            # away, so even the tight UV box cannot certify this trim.
            assert size is None
        else:
            tol = Precision.Confusion_s()
            expected = np.linalg.norm(np.array([1., 17/24-.25, 0.]) + 2*tol)
            assert size is not None and abs(size - expected) < tol
            assert size == C._panel_size(face, [C._CombFace(face)])


def test_rational_crop_bounds_a_clipped_corner_on_a_tilted_plane():
    from OCP.Precision import Precision

    # X = 2u/(1+u), Y = v. Along the bowed edge from c to d,
    # X drops at least t/2 while Y only gains 2h t(1-t). Thus X+Y
    # peaks at c, even though the UV box reaches another h/2 higher.
    h = 2.**-16
    a, b, c, d = (0., .25), (1., .25), (1., .625), (0., .625)
    sides = [[a, b], [b, c], [c, (.5, .625+h), d], [d, a]]
    tol = Precision.Confusion_s()
    expected = np.linalg.norm(np.array([1., .375+h/2, 1.375]) + 2*tol)
    for flip_u, flip_v in ((False, False), (True, False), (False, True), (True, True)):
        def reflect(u, v):
            return (1-u if flip_u else u, 1-v if flip_v else v)

        x, y = reflect(*np.mgrid[0:1:2j, 0:1:2j])
        z = -(x+y) if flip_u else x+y
        s = SU.Surface(np.stack((x, y, z), -1), 1, 1, weights=1+x)
        if flip_u or flip_v:
            s = s.insert_knots(u=[.25, .75], v=[.5])
        path = [[reflect(*pt) for pt in edge] for edge in sides]
        if flip_u != flip_v:
            path = [edge[::-1] for edge in reversed(path)]
        face = _bezier_crop(s.geom, path)
        size = C._panel_size(face)
        assert size is not None and abs(size - expected) < tol
        assert size == C._panel_size(face, [C._CombFace(face)])


def test_rational_crop_keeps_a_second_peak_near_a_trimmed_corner():
    # Z = 2v/(1+v) + (u-1/4)^2 (u-1) + hu/8. The outer box peaks
    # at the upper right, but the retained edge is higher at u=1/4
    # than at either end. Bounding the corner alone would miss it.
    h = 2.**-16
    a, b, c, d = (0., .25), (1., .25), (1., .625), (0., .625)
    x, y = np.mgrid[0:1:4j, 0:1:2j]
    z = y + np.array([-1., 2., -3., 0.])[:, None]/16 + h*x/8
    s = SU.Surface(np.stack((x, y, z), -1), 3, 1, weights=1+y)
    g = s.insert_knots(u=[.25]).geom
    face = _bezier_crop(g, ([a, b], [b, c], [c, (.5, .625+h), d], [d, a]))
    assert g.Value(.25, .625+3*h/8).Z() > g.Value(*c).Z()
    assert C._panel_size(face) is None


def test_bezier_bisection_keeps_scaled_ties_and_child_order():
    from types import SimpleNamespace

    # U has degree two, V three. Both scaled second differences equal
    # -6 on the middle patch. On the first, only the raw U bend is larger.
    e = SimpleNamespace(p=2, q=3)
    nets = np.zeros((3, 3, 4))
    nets[:, 1, :] = np.array([1.25, 1.5, 1.75])[:, None]
    nets[:, :, 1:3] += 1.
    np.testing.assert_array_equal(C._concave_u(e, nets), [False, True, True])
    expected = np.concatenate([
        np.stack(np.split(nets[0] @ C._halves(e.q).T, 2, axis=1)),
        (C._halves(e.p) @ nets[1:]).reshape(4, 3, 4)])
    for group, children in [(nets, expected), (nets[:1], expected[:2]), (nets[1:], expected[2:])]:
        np.testing.assert_array_equal(C._bisect_nets(e, group), children)

    # Two first differences still tie here. Expanding a - 2b + c
    # would instead round the first row's V difference below one.
    square = np.array([[[0., 2.**-54, 1.], [0., 0., 1.], [1., 1., 2.]]])
    assert C._concave_u(SimpleNamespace(p=2, q=2), square)[0]


def test_rational_crop_compacts_children_without_losing_discarded_caps():
    # Two parents on the same side. The highest pruned child ties
    # the threshold, while two consecutive children must move forward.
    axis = np.array([0, 0, 0, 0, 3, 3, 4, 4])
    peaks = np.array([5., 6., 7., 4., 8., 9., 3., 2.])
    best = np.array([0., 0., 0., 7., 3., 0.])
    caps = np.array([0., 1., 2., 0., 4., 5.])
    values = np.zeros((8, 2, 3))
    values[:, 0, 1] = peaks
    values[3, -1, -1] = 4.  # Only the last sibling rules out the first.
    den = np.arange(1., 49.).reshape(values.shape)
    num = values * den
    live = [1, 2, 5]
    children = axis, num, den, values
    expected = [a[live] for a in children]
    n = C._compact_rational(*children, peaks, best, 1., caps)
    assert n == len(live)
    for a, subset in zip(children, expected):
        np.testing.assert_array_equal(a[:n], subset)
    np.testing.assert_array_equal(best, [4., 0., 0., 7., 3., 0.])
    np.testing.assert_array_equal(caps, [5., 1., 2., 8., 4., 5.])


def test_rational_crop_hull_keeps_the_upper_bound_after_subdivision():
    from OCP.Precision import Precision

    # Z = 6u - 9u² peaks at 1/3. No dyadic split corner attains it.
    x, y = np.mgrid[0:1:3j, 0:1:2j]
    z = np.array([0., 3., -3.])[:, None] + 0*y
    g = SU.Surface(np.stack((x, y, z), -1), 2, 1, weights=2**y).geom
    e = C._BSplineFace(g)
    nets = e.A.transpose(2, 0, 1)[:, None]
    tol = Precision.Confusion_s()
    lo = C._rational_extrema(e, nets, tol)[0]
    hi = C._rational_extrema(e, nets, tol, upper=True)[0]
    assert lo[5] < 1. <= hi[5] <= lo[5] + tol
    np.testing.assert_array_equal(hi[:5], [0., 0., 3., 1., 1.])


def test_rational_crop_encloses_the_diagonal_and_samples_the_curved_rim():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Precision import Precision

    # The uncertain top strip spans 3/4 of the spatial tolerance in Y.
    # A cubic with equal inner ordinates reaches 3/4 of its hull height.
    tol = Precision.Confusion_s()
    gap = C._UV_TOL/2
    height = 3*tol/(4*gap)
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    for tilted in (False, True):
        g = SU.Surface(np.stack((x, height*y, tilted*height*y), -1), 1, 1, weights=2**x).geom
        path = [(0., .25), (1., .25), (1., .75-gap), (0., .75-gap), (0., .25)]
        sides = [np.linspace(a, b, 4) for a, b in zip(path, path[1:])]
        t = sides[2][:, 0]
        sides[2][:, 1] += 3*gap*t*(1-t)
        wire = SU.wire_of(SU._edge_on(g, line, False) for line in sides)
        face = BRepBuilderAPI_MakeFace(g, wire, True).Face()
        size = C._panel_size(face)
        if tilted:
            # The same strip in Z as well would exceed one tolerance
            # along the diagonal, despite both coordinates passing.
            assert size is None
        else:
            expected = np.linalg.norm(np.array([1., height*(.5-gap/4), 0.]) + 2*tol)
            assert size is not None and abs(size - expected) < tol/2


def test_spline_trim_reuses_a_sizing_walk_within_the_grid_budget():
    from unittest.mock import patch

    g = _graph(lambda x, y: x*y, 0, 1, 0, 1).geom
    a, b, c, d = (0., 0.), (1., 0.), (1., 1.), (0., 1.)
    for poles in (3, 10):
        rim = np.linspace(c, d, poles)
        rim[1:-1, 1] = .875
        face = _bezier_crop(g, [(a, b), (b, c), rim, (d, a)])
        p = C._CombFace(face)
        with patch.object(C, "_spline_boxes", wraps=C._spline_boxes) as walk:
            assert C._crop_rectangles(p, p.bounds, include_hulls=True) is not None
            boxes = p.trim_boxes[1]
            original = boxes[0].copy()
            # Exercise both limiting cases, eight endpoints and ten poles.
            limit = max(8, poles) + 1
            assert C._trim_boxes(p, limit) is boxes
            assert C._trim_boxes(p, limit, lines_only=True) is None
            for n in (36, 12):
                u = np.linspace(0, 1, n)
                uv = np.column_stack((np.repeat(u, n), np.tile(u, n)))
                np.testing.assert_array_equal(C._spline_inside(p, uv, u, u), C._inside(face, uv))
            assert walk.call_count == 1
            assert C._trim_boxes(p, limit-1) is None
            assert C._trim_boxes(p, limit) is boxes
            np.testing.assert_array_equal(boxes[0], original)


def test_spline_crop_insets_both_sides_at_a_tied_closing_gap():
    g = _graph(lambda x, y: x*y, 0, 1, 0, 1).geom
    gap = C._UV_TOL/2
    a, b, c, d, e = (gap, 0.), (1., 0.), (1., 1.), (0., 1.), (0., gap)
    p = C._CombFace(_bezier_crop(g, [(a, b), (b, c), (c, (.5, .875), d), (d, e)]))
    boxes = C._trim_boxes(p, 16)
    original = boxes[0].copy()
    unit = (0., 1., 0., 1.)
    inset = np.nextafter(gap, 1.)
    expected = inset, 1., inset, np.nextafter(.875, 0.)
    assert C._crop_rectangles(p, unit) == (expected, unit)
    # A one-ulp overrun expands the outer rectangle only when permitted.
    short = (*unit[:3], np.nextafter(1., 0.))
    assert C._crop_rectangles(p, short) is None
    assert C._crop_rectangles(p, short, include_hulls=True) == (expected, unit)
    np.testing.assert_array_equal(boxes[0], original)


def test_rational_crop_bounds_each_corner_gap_once():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Precision import Precision
    from loadpath import step

    tol = Precision.Confusion_s()
    gap = C._UV_TOL/2
    height = tol/(3*gap)
    x, y = np.mgrid[0:1:2j, 0:1:2j]
    g = SU.Surface(np.stack((x, height*y, x*0), -1), 1, 1, weights=2**x).geom

    def crop(start, stop):
        path = [start, (1., start[1]), (1., .75), (0., .75), stop]
        wire = SU.wire_of(SU._edge_on(g, np.linspace(a, b, 4), False) for a, b in zip(path, path[1:]))
        face = BRepBuilderAPI_MakeFace(g, wire, True).Face()
        assert step.shape_valid(face)
        return C._CombFace(face)

    # The bottom strip already contains both gaps. Charging either
    # twice would exceed the half-tolerance budget for the inner box.
    p = crop((0., .25+gap), (0., .25))
    size = C._panel_size(p.face)
    assert size is not None and size == C._panel_size(p.face, [p])
    # The opposite rim is unchanged. Only the bottom gap can cost height.
    expected = np.linalg.norm(np.array([1., .5*height, 0.]) + 2*tol)
    assert abs(size - expected) < tol/2

    # Two exact sides with a diagonal closing gap. The inner rectangle
    # must clear the whole bridge even though neither side needs inset.
    p = crop((gap, .25), (0., .25+gap))
    (u, _, v, _), _ = C._crop_rectangles(p, p.bounds)
    assert u > gap or v > .25+gap


def test_stripe_scale_uses_the_trimmed_panel():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    # Two unit-wide strips. Only the first unit of the parabola is kept.
    plane = _graph(lambda x, y: 0., -1, 1, -1, 0)
    parabola = _graph(lambda x, y: 0.05 * y ** 2, -1, 1, 0, 100)
    strip = BRepBuilderAPI_MakeFace(parabola.geom, 0., 1., 0., 0.01, 1e-7).Face()
    report = C.check(_shell([plane, strip]))
    diagonal = np.linalg.norm([2., 2., 0.05])
    assert abs(report["size"] - diagonal) < 1e-6
    assert abs(report["worst"]["kink"]["stripeJump"] - 0.1 * diagonal / C.STRIPE_PITCH) < 1e-6
    assert report["pass"], report["failures"]


def test_plane_meets_cylinder_tangentially():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_CylindricalSurface, Geom_Plane
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt, gp_Pln
    R = 20.0
    # axis along y through (0, 0, R): the cylinder touches the plane z = 0 at x = 0, running along y
    cyl = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 0, R), gp_Dir(0, 1, 0), gp_Dir(1, 0, 0)), R)
    fc = BRepBuilderAPI_MakeFace(cyl, np.pi / 2, np.pi, 0.0, 10.0, 1e-7).Face()      # from the touching line out along x < 0
    pl = Geom_Plane(gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)))
    fp = BRepBuilderAPI_MakeFace(pl, -30.0, 0.0, 0.0, 10.0, 1e-7).Face()
    r = _row(_shell([fc, fp]))
    assert r["G1"] < 1e-6 and r["G0"] < 1e-6
    assert abs(r["G2"] - 1.0 / R) < 1e-9, r["G2"]
    assert abs(r["G2rel"] - 1.0) < 1e-9
    assert r["stripeKink"] == 0.0                      # the plane has no stripes to kink against ...
    size = C.part_size(_shell([fc, fp]))
    assert abs(r["stripeJump"] - size / R / C.STRIPE_PITCH) < 1e-6      # ... they end: G2 x size / pitch of them
    assert r["G3"] < 1e-9


def test_sphere_patch_has_curvature_one_over_r_and_no_comb_wiggle():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_SphericalSurface
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt
    R = 12.0
    f = BRepBuilderAPI_MakeFace(Geom_SphericalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), R),
                                0.2, 1.0, -0.6, 0.6, 1e-7).Face()
    fm = C.face_metrics(f, 10, size=2 * R)
    assert abs(fm[0]["kmax"] - 1.0 / R) < 1e-9, fm
    assert fm[0]["extrema"] == 0 and not fm[0]["wiggle"]
    assert fm[0]["cvEnergy"] < 1e-12                     # a circle's comb is flat


def test_shared_comb_normals_match_each_direction_on_a_rational_patch():
    panel = _graph(lambda x, y: x*x*y - y**3, -1, 2, -2, 1)
    panel.geom.SetWeight(2, 3, .75)
    t = np.linspace(0, 1, 17)
    D = C._face_eval(panel.face()).grid_derivs(t, t)
    shared = C._comb_normal(np.cross(D[1, 0], D[0, 1]))
    for tag, a, b, aa, sign in (("u", (1, 0), (0, 1), (2, 0), 1),
                                ("v", (0, 1), (1, 0), (0, 2), -1)):
        # Build each oriented frame independently using row reductions.
        area = sign * np.cross(D[a], D[b])
        length = np.linalg.norm(area, axis=1, keepdims=True)
        n = area / length
        change = sign * (np.cross(D[aa], D[b]) + np.cross(D[a], D[1, 1]))
        dn = (change - n * (n * change).sum(axis=1, keepdims=True)) / length
        actual, derivative = C._comb_frame(D, tag, len(t), 1., shared)
        np.testing.assert_array_equal(actual, n)
        np.testing.assert_array_equal(derivative, dn)


def test_regular_comb_grid_matches_both_directions_on_a_skew_patch():
    from OCP.Precision import Precision

    panel = _graph(lambda x, y: .03*x*x*y - .02*y**3, -1, 2, -2, 1)
    panel.geom.SetWeight(2, 3, .75)
    t = np.linspace(0, 1, 17)
    D = C._face_eval(panel.face()).grid_derivs(t, t, order=2)
    # Skew the patch and put the parameter axes in very different units.
    skew = np.array([[1., .2, -.1], [.5, 1., .35], [.1, -.2, 1.]])
    du, dv = 1.e-4, 1.e3
    u, v, uu, vv = [D[a, b] @ skew / (du**a * dv**b) for a, b in ((1, 0), (0, 1), (2, 0), (0, 2))]
    combs = C._regular_comb_grid(u, v, uu, vv, du**2, dv**2, Precision.Confusion_s()**2, C.SINGULAR)
    assert combs is not None
    normal, _ = C._comb_normal(np.cross(u, v))
    for (speed, curvature), a, aa in zip(combs, (u, v), (uu, vv)):
        square = C._dot(a, a)
        np.testing.assert_array_equal(speed, np.sqrt(square))
        np.testing.assert_array_equal(curvature, C._dot(aa, normal) / square)


def test_regular_comb_rates_match_the_directional_frames():
    from OCP.Precision import Precision

    panel = _graph(lambda x, y: .03*x*x*y - .02*y**3, -1, 2, -2, 1)
    panel.geom.SetWeight(2, 3, .75)
    t = np.linspace(0, 1, 17)
    D = C._face_eval(panel.face()).grid_derivs(t, t)
    u, v = D[1, 0], D[0, 1]
    shared = C._comb_normal(np.cross(u, v))
    rates = np.empty(len(u)), np.empty(len(u))
    args = (u, v, D[2, 0], D[0, 2], 1., 1., Precision.Confusion_s()**2, C.SINGULAR,
            (D[1, 1], D[3, 0], D[0, 3], *rates))
    combs = C._regular_comb_grid(*args)
    assert combs is not None
    for tag, a, aa, aaa, actual in (("u", u, D[2, 0], D[3, 0], rates[0]),
                                   ("v", v, D[0, 2], D[0, 3], rates[1])):
        n, dn = C._comb_frame(D, tag, len(t), 1., shared)
        square = C._dot(a, a)
        k = C._dot(aa, n) / square
        dk = (C._dot(aaa, n) + C._dot(aa, dn)) / square - k * 2. * C._dot(a, aa) / square
        np.testing.assert_array_equal(actual, dk / np.sqrt(square))
    # A bad third derivative must send the whole grid back to the general path.
    D[0, 3][-1, 1] = np.nan
    assert C._regular_comb_grid(*args) is None


def test_adaptive_comb_stations_keep_trim_ends_and_break_pitch_ties_in_order():
    from types import SimpleNamespace

    # Four U spans need 16 steps. In V the initial counts are 4, 4, 6.
    # The widest pitch wins one step, then the first of two tied pitches.
    knots = np.repeat([0., .25, .5, 1.], [4, 2, 3, 4])
    surface = SU.Surface(np.zeros((7, 9, 3)), 3, 3, vknots=knots)
    ev = C._BSplineFace.from_surface(surface)
    panel = SimpleNamespace(evaluator=ev, bounds=(0., 1., 0., 1.))
    u, v = C._comb_stations(panel)
    np.testing.assert_array_equal(u, np.linspace(0., 1., 17))
    np.testing.assert_array_equal(v, np.r_[np.linspace(0., .25, 5, endpoint=False),
                                          np.linspace(.25, .5, 4, endpoint=False),
                                          np.linspace(.5, 1., 8)])

    # Trim to one span. The nearby knot must not replace the lower
    # endpoint, even when the opposite axis forces a much finer grid.
    lo = np.nextafter(.5, 0.)
    panel.bounds = (0., 1., lo, .93)
    u, v = C._comb_stations(panel, per_span=7)
    expected = [np.linspace(a, a + .25, 7, endpoint=False) for a in (0., .25, .5, .75)]
    np.testing.assert_array_equal(u, np.concatenate(expected + [[1.]]))
    np.testing.assert_array_equal(v, np.linspace(lo, .93, 29))


def test_adaptive_comb_follows_both_periodic_axes_outside_the_base_period():
    from types import SimpleNamespace

    s = SU.Surface(np.zeros((16, 16, 3)), 3, 3, uperiodic=True, vperiodic=True)
    # Same twelve spans, including a seam, in different copies of the chart.
    panel = SimpleNamespace(evaluator=C._BSplineFace.from_surface(s),
                            bounds=(-.375, .375, 1.625, 2.375))
    u, v = C._comb_stations(panel)
    expected = np.linspace(-.375, .375, 12*C.SPAN_STATIONS + 1)
    np.testing.assert_array_equal(u, expected)
    np.testing.assert_array_equal(v, expected + 2)


def test_adaptive_comb_catches_a_dent_beyond_the_periodic_seam(tmp_path):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Pnt
    from loadpath import step

    # Round trip a tube trimmed across U = 1. STEP can move the trim
    # back a period. The dent then lies beyond the few extra knots
    # supplied to evaluate the cubic at the start of its period.
    angles = np.arange(20) * (2*np.pi / 20)
    poles = [[[x, 100*np.cos(t), 100*np.sin(t)] for x in (-20., 20.)] for t in angles]
    g = SU.Surface(poles, 3, 1, uperiodic=True).geom
    for u in np.linspace(.773, .777, 5):
        g.InsertUKnot(u, 1, 1e-10)
    for dent in (False, True):
        if dent:
            # The 20th basis function has support only on [.773, .777].
            for j in (1, 2):
                p = g.Pole(20, j)
                g.SetPole(20, j, gp_Pnt(p.X(), .998*p.Y(), .998*p.Z()))
        face = BRepBuilderAPI_MakeFace(g, .61, 1.41, 0., 1., 1e-7).Face()
        path = str(tmp_path / "tube.step")
        SU.write_step(face, path, full_precision=True)
        report = C.check(step.read_step(path), detail=True)
        m, = report["faceMetrics"]
        assert report["pass"] == (not dent)
        assert m["wiggle"] == dent


def test_polynomial_comb_grid_preserves_endpoints_and_pole_limits():
    # Separate axis counts catch swapped section order. Restore the world
    # offset before comparing positions at either end of every section.
    # Greville coordinates give uniform projected speeds until one edge
    # collapses, so only the latter case needs the limiting normal.
    x, y = np.meshgrid(SU._greville(9, 5), SU._greville(19, 5), indexing="ij")
    poles = np.stack((x, y, x*y), axis=-1) + [2.**20, -350., -2.**22]
    u, v = np.linspace(0., 1., 17), np.linspace(0., 1., 36)
    for collapsed in (False, True):
        if collapsed:
            poles[0] = poles[0, 0]
        e = C._BSplineFace.from_surface(SU.Surface(poles, 5, 5))
        full = e.grid_derivs(u, v, order=2)
        D, ends, combs = C._screen_grid(e, u, v)
        assert (combs is None) == collapsed
        assert (0, 0) not in D and ((1, 1) in D) == collapsed
        for k in D:
            np.testing.assert_array_equal(D[k], full[k])
        grid = full[0, 0].reshape(len(u), len(v), 3)
        np.testing.assert_array_equal(ends[0], grid[[0, -1]].swapaxes(0, 1))
        np.testing.assert_array_equal(ends[1], grid[:, [0, -1]])

        light, ends, open_combs = C._screen_grid(e, u, v, combs_only=True)
        assert ends is None and set(light) == {(1, 0), (0, 1), (2, 0), (0, 2)}
        if collapsed:
            assert open_combs is None
        else:
            np.testing.assert_array_equal(open_combs, combs)

        # A dimensional report keeps only positions and tangents on
        # success. The collapsed end needs the full third-order frame.
        full = e.grid_derivs(u, v)
        kept, combs, rates = C._report_grid(e, u, v)
        assert (combs is None) == collapsed
        assert set(kept) == (set(full) if collapsed else {(0, 0), (1, 0), (0, 1)})
        for key in kept:
            np.testing.assert_array_equal(kept[key], full[key])
        if not collapsed:
            np.testing.assert_array_equal(combs, open_combs)
            assert np.isfinite(rates).all()

    # A partial rectangle ending on a knot needs the original one-sided
    # basis. Form and reference callbacks also consume every position.
    for last, need in ((.5, False), (1., True)):
        e.bounds = (0., 1., 0., last)
        D, ends, _ = C._screen_grid(e, u, v*last, need_positions=need)
        assert ends is None
        for k, values in e.grid_derivs(u, v*last, order=2).items():
            np.testing.assert_array_equal(D[k], values)


def test_partial_polynomial_comb_grid_keeps_inside_knot_limit():
    # The upper edge ends at a triple knot with two distinct tangents.
    knots = np.repeat([0., .5, 1.], [4, 3, 4])
    x, y = np.meshgrid(np.linspace(0., 1., 7), np.linspace(0., 1., 4), indexing="ij")
    poles = np.stack((x, y, x*y + np.maximum(x-.5, 0.)), axis=-1)
    e = C._BSplineFace.from_surface(SU.Surface(poles, 3, 3, uknots=knots), cache_grid=True)
    u, v = np.linspace(0., .5, 13), np.linspace(.1, .9, 7)
    right = e.grid_derivs(u, v, order=2)[1, 0][-len(v):]
    e.bounds = (0., .5, .1, .9)
    full, _, expected = C._screen_grid(e, u, v)
    assert not np.array_equal(right, full[1, 0][-len(v):])
    assert expected is not None

    D, ends, combs = C._screen_grid(e, u, v, combs_only=True)
    assert ends is None and set(D) == {(1, 0), (0, 1), (2, 0), (0, 2)}
    for key in D:
        np.testing.assert_array_equal(D[key], full[key])
    np.testing.assert_array_equal(combs, expected)
    positions, _, _ = C._screen_grid(e, u, v, need_positions=True, combs_only=True)
    np.testing.assert_array_equal(positions[0, 0], full[0, 0])


def test_report_strips_match_full_rates_closure_and_markers():
    from unittest.mock import patch

    x, y = np.meshgrid(SU._greville(9, 5), SU._greville(10, 5), indexing="ij")
    poles = np.stack((x+.2*y, y-.1*x, (x-.5)**3 + .05*x*y), axis=-1)
    panel = SU.Surface(poles + [2.**20, -350., -2.**22], 5, 5)
    e = C._BSplineFace.from_surface(panel)
    # End on an interior knot. Four rows per strip leave one final row.
    e.bounds = (0., .75, 0., 1.)
    u, v = np.linspace(0., .75, 17), np.linspace(0., 1., 13)
    D, expected, rates = C._report_grid(e, u, v)
    budget = 4 * len(v) * 8 * 3 * e.A.itemsize
    assert C._strip_report(e, u, v, .9, 180.) is None
    with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", budget):
        actual, slopes, closed, point = C._strip_report(e, u, v, .9, 180.)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(slopes, rates)
    for ax, key in enumerate(((1, 0), (0, 1))):
        p, t = (D[k].reshape(len(u), len(v), 3).swapaxes(ax, 1) for k in ((0, 0), key))
        np.testing.assert_array_equal(closed[ax], C._closed(p, t, .9, 180.))
    assert closed[0].all() and not closed[1].any()
    for i in (0, len(v)*4-1, len(v)*4, len(u)*len(v)-1):
        np.testing.assert_array_equal(point(i), D[0, 0][i])

    face = panel.face()
    full = C.face_metrics(face, grid=17, size=3.)
    with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", budget):
        assert C.face_metrics(face, grid=17, size=3.) == full


def test_rational_report_strips_preserve_knot_limits_and_markers():
    from unittest.mock import patch

    # x = 2u/(1+u) has a fourfold speed range but no singular sites.
    panel = _graph(lambda x, y: .08*x*x*y - .03*y**3, 0, 1, 0, 1)
    weights = np.broadcast_to(2.**np.arange(4)[:, None], (4, 4))
    s = SU.Surface(panel.poles + [2.**16, -350., -2.**18], weights=weights)
    s = s.insert_knots(u=[.5], v=[.5])
    # The far corner contributes third derivatives on the cut only
    # from the exterior. Apply the one-sided limits after the quotient.
    poles = s.poles.copy()
    poles[-1, -1, 2] += 1.
    face = _notched_face(s.with_poles(poles).geom)
    t = np.linspace(0., 1., 17)
    full, = C.face_metrics(face, grid=len(t), size=2.)
    assert not full["singular"]
    # Four rows per strip, one row in the last.
    budget = 4 * len(t) * len(C._DERIV) * (4 + 3) * t.itemsize
    with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", budget):
        if SU._grid_quotient_kernel() is None:
            assert C.face_metrics(face, grid=len(t), size=2.) == [full]
            return
        with patch.object(C, "_report_grid", side_effect=AssertionError("unexpected full grid")):
            assert C.face_metrics(face, grid=len(t), size=2.) == [full]
        e = C._BSplineFace.from_surface(s)
        u = t[:13]
        _, _, _, point = C._strip_report(e, u, t, .001, .1)
        positions = e.grid_derivs(u, t)[0, 0]
        for i in (0, 4*len(t)-1, 4*len(t), len(positions)-1):
            np.testing.assert_array_equal(point(i), positions[i])
        with np.errstate(over="raise"):
            assert C._strip_report(e, u, t, .001, .1) is None

        # A collapsed last parallel needs the full frame. Check both
        # ends before computing any interior strip's quotient.
        poles[-1] = poles[-1, 0]
        collapsed = C._BSplineFace.from_surface(s.with_poles(poles))
        with patch.object(C, "_regular_comb_grid", wraps=C._regular_comb_grid) as block:
            assert C._strip_report(collapsed, t, t, .001, .1) is None
            assert block.call_count == 2


def test_report_strips_use_only_retained_speeds_for_the_median():
    from unittest.mock import patch

    # dx/du = .35 + 1.3u. The slow end passes at the full median
    # of 1, but fails when most retained samples are near the fast end.
    x, y = np.meshgrid([0., .175, 1.], [0., 1.], indexing="ij")
    e = C._BSplineFace.from_surface(SU.Surface(np.stack((x, y, 0*x), axis=-1), 2, 1))
    t = np.linspace(0., 1., 17)
    keep = np.repeat((t == 0.) | (t >= .75), len(t))
    with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", 4 * len(t) * 8 * 3 * t.itemsize):
        assert C._strip_report(e, t, t, .001, .1) is not None
        assert C._strip_report(e, t, t, .001, .1, inside=keep) is None
        with np.errstate(invalid="raise"):
            assert C._strip_report(e, t, t, .001, .1) is None


def test_report_strips_defer_slow_axes_and_a_collapsed_last_row():
    from unittest.mock import patch

    # x = .1u + .9u². Every three-row strip passes the speed test
    # locally, but the speed across the full face runs from .1 to 1.9.
    u = np.linspace(0., 1., 17)
    x, y = np.meshgrid([0., .05, 1.], [0., 1.], indexing="ij")
    poles = np.stack((x, y, .05*x*y), axis=-1)
    for collapsed in (False, True):
        if collapsed:
            poles[..., 0] = np.linspace(0., 1., 3)[:, None]
            poles[-1] = poles[-1, 0]
        e = C._BSplineFace.from_surface(SU.Surface(poles, 2, 1))
        budget = 3 * len(u) * 8 * 3 * e.A.itemsize
        with (patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", budget),
              patch.object(C, "_regular_comb_grid", wraps=C._regular_comb_grid) as block):
            assert C._strip_report(e, u, u, .001, .1) is None
            assert block.call_count == 6


def test_regular_comb_grid_defers_uncertain_speeds_and_poles():
    from OCP.Precision import Precision

    u = np.tile([1., 0., 0.], (9, 1))
    v = np.tile([0., 1., 0.], (9, 1))
    zero = np.zeros_like(u)
    confusion = Precision.Confusion_s()

    def screen(du=1., dv=1.):
        return C._regular_comb_grid(u, v, zero, zero, du**2, dv**2, confusion**2, C.SINGULAR)

    assert screen() is not None
    assert screen(du=confusion) is None and screen(dv=confusion) is None
    for tangent, col in ((u, 0), (v, 1)):
        tangent[0, col] = C.SINGULAR
        assert screen() is not None
        tangent[0, col] = np.nextafter(C.SINGULAR, 0.)
        assert screen() is None
        # The median still passes. The cheaper sufficient test cannot
        # decide and must leave the mask to the directional calculation.
        tangent[0, col] = 2 / C.SINGULAR
        assert screen() is None
        tangent[0, col] = 0.
        assert screen() is None
        tangent[0, col] = 1.
    v[4] = u[4]
    assert screen() is None
    # The parameter span can overflow the pole check even when the
    # speed squared is finite. Keep NumPy's diagnostic on that path.
    v[4] = v[0]
    u[:, 0] = 1.e153
    with np.errstate(over="ignore"):
        assert screen(du=100.) is None


def test_collapsed_rational_sphere_has_a_flat_comb_to_its_pole():
    """Tensor product of two exact rational arcs. The meridians keep
    curvature 1/R and zero curvature derivative right up to the pole."""
    radius = 12.0
    arc = [(1., 0.), (1., 1.), (0., 1.)]
    poles = np.array([[[r * x, r * y, z] for r, z in arc] for x, y in arc])
    rot = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3
    poles = radius * poles @ rot + [320., -215., 140.]
    weights = [1., np.sqrt(0.5), 1.]
    for net, parallel, meridian in ((poles, "u", "v"), (poles[:, ::-1].transpose(1, 0, 2), "v", "u")):
        surface = SU.Surface(net, 2, 2)
        for i, w in enumerate(weights, 1):
            for j, h in enumerate(weights, 1):
                surface.geom.SetWeight(i, j, w * h)
        m, = C.face_metrics(surface.face(), grid=16, size=2 * radius)
        assert m["singular"] and not m["wiggle"] and m["extrema"] == 0, m
        assert m["maskedSamples"][parallel] >= 16 and m["maskedSamples"][meridian] == 0, m
        assert abs(m["kmax"] - 1 / radius) < 1e-9, m
        assert m["rate"] < 1e-7 and m["cvEnergy"] < 1e-12, m
        # The screening path has only second partials at the collapsed end.
        face = surface.face()
        check, = C._comb_metrics(face, 16, [face])
        assert check == {k: m[k] for k in check}
        # A meridian limit cannot replace the parallel's zero normal.
        t = np.linspace(0, 1, 16)
        D = C._face_eval(face).grid_derivs(t, t, order=2)
        shared = C._comb_normal(np.cross(D[1, 0], D[0, 1]))
        original = tuple(x.copy() for x in shared)
        C._comb_frame(D, meridian, len(t), 1., shared, derivative=False)
        for actual, expected in zip(shared, original):
            np.testing.assert_array_equal(actual, expected)


def test_partial_derivatives_for_deviations_and_reflections():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere
    uv = np.array([[.2, .5], [.7, .4], [.3, .9]])
    face = C._topology(BRepPrimAPI_MakeSphere(12.).Shape())[0][0]
    net = _graph(lambda x, y: x*x*y, 0, 1, 0, 1)
    net.geom.SetWeight(2, 3, .6)
    for ev in (C._face_eval(face), C._face_eval(net.face())):
        full = ev.derivs(uv)
        for order in (0, 1, 2):
            part = ev.derivs(uv, order=order)
            assert set(part) == {k for k in full if sum(k) <= order}
            for k in part:
                np.testing.assert_allclose(part[k], full[k], atol=1e-12)


def test_local_span_search_includes_both_outer_spans_and_repeated_knots():
    from scipy.interpolate import BSpline

    # One span has no interior knots. The longer nonuniform vector
    # includes a full-multiplicity crease near the upper end.
    for p, inner in ((2, []), (5, [-2., -.75, -.75, 1., 1., 1., 1., 1., 1.25]),
                     (6, [-2.5]*4 + [-1.75]*4 + [.2]*4)):
        knots = np.r_[[-3.]*(p+1), inner, [2.]*(p+1)]
        count = len(knots) - p - 1
        dense = BSpline(knots, np.eye(count), p, extrapolate=True)
        edges = np.unique(knots)
        probes = np.r_[-3.25, np.nextafter(edges, -np.inf), edges,
                       np.nextafter(edges, np.inf), 2.25]
        rows = np.zeros((4, p+1))
        for x in probes:
            start = C._span_derivatives(knots, p, x, rows)
            assert start == np.searchsorted(inner, x, side="right")
            for d in range(min(p, 3) + 1):
                np.testing.assert_allclose(rows[d], dense(x, d)[start:start+p+1], rtol=1e-13, atol=1e-13)
            # Short recurrences must overwrite all requested rows, even
            # when no previous probe left valid intermediate derivatives.
            for order in range(min(p, 3)):
                partial = np.full((order + 1, p + 1), np.nan)
                assert C._span_derivatives(knots, p, x, partial) == start
                np.testing.assert_array_equal(partial, rows[:order + 1])


def test_unit_cubic_rows_keep_the_span_recurrence_at_both_ends():
    from scipy.interpolate import BSpline

    knots = np.repeat([0., 1.], 4)
    # Moving just the two unused outer knots forces the general path
    # without changing any denominator in this span.
    reference = np.r_[-1., knots[1:-1], 2.]
    sites = [-.25, -0., 0., np.nextafter(0., 1.), .13, np.float32(.33), .6,
             np.nextafter(1., 0.), 1., np.nextafter(1., 2.), 1.25]
    for x in sites:
        full = np.empty((4, 4))
        assert C._span_derivatives(reference, 3, x, full) == 0
        for order in range(4):
            rows = np.full((4, 4), np.nan)
            assert C._span_derivatives(knots, 3, x, rows, order) == 0
            assert rows[:order+1].tobytes() == full[:order+1].tobytes()
            assert np.isnan(rows[order+1:]).all()
    # One span need not be clamped or have unit width.
    for t in (np.r_[-1., -1., 0., 0., 1., 1., 2., 2.], knots * 2.):
        basis = BSpline(t, np.eye(4), 3)
        C._span_derivatives(t, 3, .37, full)
        np.testing.assert_allclose(full, [basis(.37, d) for d in range(4)], atol=1e-14)


def test_compressed_bezier_keeps_the_general_span_weights():
    from scipy.interpolate import BSpline

    for p in (1, 4, 5, 20):
        for lo, hi in ((0., 1.), (-.13, .87), (-2., 1.3)):
            t = np.repeat([lo, hi], p+1)
            u = np.array([hi, lo-.1, np.nextafter(hi, lo), .31, hi+.2, lo])
            # The outer two knots never enter the recurrence. Moving them
            # selects the general path without changing any active weight.
            general = np.r_[lo-1, t[1:-1], hi+1]
            a, b = [C._compressed_basis(BSpline(knots, np.eye(p+1), p), u)
                    for knots in (t, general)]
            np.testing.assert_array_equal(a.indptr, b.indptr)
            np.testing.assert_array_equal(a.indices, b.indices)
            np.testing.assert_array_equal(a.data, b.data)


def test_dense_basis_rows_match_scipy_on_both_sides_and_outside_the_chart():
    knots = np.r_[[0.]*6, .13, [.6]*5, [1.]*6]
    ev = C._BSplineFace.from_surface(SU.Surface(np.zeros((12, 4, 3)), 5, 2, uknots=knots))
    sites = np.array([1., .6, -.02, .13, 1.04, np.nextafter(.6, 0.), 0., .23])
    for basis in (ev._Bu, ev._Bv):
        extended = C._compressed_basis(basis, sites).toarray()
        expected = SU._coxdeboor(basis.t.astype(np.longdouble), basis.k, sites.astype(np.longdouble))
        np.testing.assert_allclose(extended, expected, atol=0, rtol=16*np.finfo(np.longdouble).eps)
        blend, rate = C._compressed_blends(basis, sites, None)
        np.testing.assert_allclose(rate(basis.c, blend(basis.c)), basis(sites, 1), rtol=1.e-13, atol=1.e-14)
        for order in range(4):
            for t in (sites, np.r_[sites, np.nan]):
                rows = ev._basis_rows(basis, t, order, 0)
                for a in range(order + 1):
                    expected = basis(t, a) if a <= basis.k else np.zeros_like(rows[0])
                    np.testing.assert_array_equal(rows[a], expected)


def test_matching_spline_axes_reuse_validation_but_keep_independent_coefficients():
    from unittest.mock import patch
    from scipy.interpolate import BSpline

    knots = np.r_[[0.]*4, .3, .3, [1.]*4]

    def panel():
        surface = SU.Surface(np.zeros((6, 6, 3)), uknots=knots, vknots=knots)
        return C._BSplineFace.from_surface(surface)

    first = panel()
    first._Bu.c[0, 0] = 0.
    first._Bu.t[4] = .2
    with patch.object(BSpline, "__init__", side_effect=AssertionError("revalidated matching knots")):
        second = panel()
    for basis in (first._Bv, second._Bu, second._Bv):
        np.testing.assert_array_equal(basis.c, np.eye(6))
        np.testing.assert_array_equal(basis.t, knots)
    # One ULP at the repeated knot is enough to invalidate this axis.
    bad = knots.copy()
    bad[4] = np.nextafter(bad[5], 1.)
    with np.testing.assert_raises(ValueError):
        C._identity_basis(bad, 3, 6)
    with np.testing.assert_raises(ValueError):
        C._identity_basis(knots, 3, 5)


def test_identity_basis_respects_cache_budget_and_strided_input():
    from unittest.mock import patch
    from scipy.interpolate import BSpline

    knots = np.repeat([0., .4, 1.], [4, 2, 4])
    strided = np.column_stack((knots, -knots))[:, 0]
    ref = BSpline(knots, np.eye(6), 3)
    t = np.array([-.1, .4, .8, 1.])
    for budget in (0, SU._BASIS_CACHE_MAX_ENTRY):
        with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", budget):
            before = C._identity_template.cache_info()
            basis = C._identity_basis(strided, 3, 6)
            if not budget:
                assert C._identity_template.cache_info() == before
        for order in range(4):
            np.testing.assert_array_equal(basis(t, order), ref(t, order))


def test_grid_basis_reuse_respects_sides_orders_and_the_shared_byte_limit():
    from unittest.mock import patch

    knots = np.r_[[0.]*4, .5, .5, .5, [1.]*4]
    surface = SU.Surface(np.random.default_rng(27).normal(size=(7, 6, 3)), 3, 2, uknots=knots)
    fresh = C._BSplineFace.from_surface(surface)
    cached = C._BSplineFace.from_surface(surface, cache_grid=True)
    u, v = np.linspace(0, 1, 9), np.linspace(0, 1, 11)
    # Allow both axes once but no more. A trim ending at the crease
    # needs a left limit even on the same nominal grid.
    size = u.nbytes * (1 + 7*3) + v.nbytes * (1 + 6*3)
    with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", size):
        for end, order in ((1., 2), (.5, 2), (1., 3), (1., 2)):
            fresh.bounds = cached.bounds = (0., end, 0., 1.)
            ref = fresh.grid_derivs(u, v, order=order)
            got = cached.grid_derivs(u, v, order=order)
            for k in ref:
                np.testing.assert_array_equal(got[k], ref[k])
            assert len(cached._grid_rows) == 2 and cached._grid_bytes == size


def test_dense_paired_xyz_keeps_the_numpy_sum_at_both_limits_of_a_crease():
    rng = np.random.default_rng(417)
    poles = rng.normal(size=(8, 10, 3)) + [3e6, -4e6, 8e6]
    knots = np.r_[[0.]*4, .12, [.5]*3, .81, .93, [1.]*4]
    ev = C._BSplineFace.from_surface(SU.Surface(poles, 5, 3, vknots=knots), cache_pairs=True)
    uv = np.array([[.3, .5], [.3, .5], [0., 0.], [1., 1.], [.2, -.01], [.8, 1.02]])
    left = np.zeros_like(uv, dtype=bool)
    left[0, 1] = True
    u, v = ev._parameters(*uv.T, left)
    for order in range(4):
        X, Bv = ev._tensor_factors(u, v, order, 0)
        values = ev.derivs(uv, left, order=order)
        for (a, b), xyz in values.items():
            expected = np.einsum("kj,kjc->kc", Bv[b], X[a])
            np.testing.assert_array_equal(C._paired_xyz(Bv[b], X[a]), expected)
            if a == b == 0:
                expected += ev.origin
            np.testing.assert_array_equal(xyz, expected)
    assert not np.array_equal(values[0, 1][0], values[0, 1][1])


def test_paired_rows_survive_pole_changes_but_not_changes_of_site_or_side():
    from unittest.mock import patch
    from scipy.interpolate import BSpline

    rng = np.random.default_rng(39)
    poles = rng.normal(size=(9, 7, 3))
    knots = np.r_[[0.]*6, [.5]*3, [1.]*6]

    def panel(p):
        return SU.Surface(p, 5, 5, uknots=knots)

    trial = C._BSplineFace.from_surface(panel(poles), cache_pairs=True)
    uv = np.array([[0., .2], [.5, .7], [.9, 1.]])
    for order in (0, 1, 3):
        trial.derivs(uv, order=order)
    # Move all three coordinates, including the origin of the local frame.
    moved = np.asfortranarray(poles + rng.normal(size=poles.shape) + [3e6, -4e6, 8e6])
    trial._replace_polynomial_poles(moved)
    fresh = C._BSplineFace.from_surface(panel(moved))
    for order in (0, 1, 3):
        expected = fresh.derivs(uv, order=order)
        repeated = AssertionError("repeated basis evaluation")
        with (patch.object(BSpline, "__call__", side_effect=repeated),
              patch.object(C, "_fill_basis_rows", side_effect=repeated, py_func=True)):
            got = trial.derivs(uv, order=order)
        for k in expected:
            np.testing.assert_array_equal(got[k], expected[k])
    uv[0, 1] = .8
    left = uv == .5
    got = trial.derivs(uv, left)
    for k, value in fresh.derivs(uv, left).items():
        np.testing.assert_array_equal(got[k], value)
    for bad in (poles[:-1], np.full_like(poles, np.nan)):
        with np.testing.assert_raises(ValueError):
            trial._replace_polynomial_poles(bad)


def test_rational_quotient_matches_numpy_on_paired_sites_and_grids():
    from unittest.mock import Mock, patch

    rng = np.random.default_rng(147)
    knots = np.r_[[0.]*4, [.5]*3, [1.]*4]
    poles = rng.normal(size=(7, 4, 3)) + [1e6, -2e6, 3e6]
    surface = SU.Surface(poles, 3, 2, uknots=knots, weights=rng.uniform(.25, 2., (7, 4)))
    ev = C._BSplineFace.from_surface(surface)
    uv = np.array([[0., .4], [.5, .3], [.5, .3], [1., .8]])
    left = np.zeros_like(uv, dtype=bool)
    left[1, 0] = True

    def evaluate():
        return ev.derivs(uv, left), ev.grid_derivs(uv[:, 0], uv[:3, 1])

    with patch.object(SU, "_grid_quotient_kernel", return_value=None):
        reference = evaluate()
    kernel = SU._grid_quotient_kernel()
    compiled = Mock(wraps=kernel)
    with patch.object(SU, "_grid_quotient_kernel", return_value=compiled if kernel else None):
        actual = evaluate()
        with np.errstate(under="raise"):
            ev.derivs(uv, left)
        ev.derivs(uv, left, order=2)
        assert compiled.call_count == (2 if kernel else 0)
    for expected, got in zip(reference, actual):
        for key in C._DERIV:
            assert got[key].flags.c_contiguous
            assert got[key].tobytes() == expected[key].tobytes()


def test_zero_extrapolated_weight_keeps_numpy_diagnostics():
    import warnings

    # W = 1 + u outside the bilinear chart, so the quotient has a pole at -1.
    s = SU.Surface(np.arange(12).reshape(2, 2, 3), 1, 1, weights=[[1., 1.], [2., 2.]])
    ev = C._BSplineFace.from_surface(s)
    uv = np.array([[-1., .5]])
    with warnings.catch_warnings(record=True) as caught, np.errstate(divide="warn", invalid="ignore"):
        warnings.simplefilter("always", RuntimeWarning)
        assert np.isneginf(ev.derivs(uv)[0, 0]).all()
    assert any("divide by zero" in str(w.message) for w in caught)
    with np.errstate(divide="raise"), np.testing.assert_raises(FloatingPointError):
        ev.derivs(uv)


def test_paired_spline_derivatives_match_dense_at_knots_and_periodic_seams():
    from unittest.mock import patch

    rng = np.random.default_rng(258)
    poles = rng.normal(size=(9, 8, 3)) + [4200., -200., 10.]
    weights = rng.uniform(.6, 1.4, size=poles.shape[:2])
    # Include both limits of repeated knots, the ends of a periodic
    # direction, and parameters beyond each end. Orders above a basis
    # degree can still contribute through the rational quotient rule.
    knots = np.r_[[0.]*4, .28, .5, .5, .5, .79, [1.]*4]
    uv = np.vstack(([[.5, .25], [0., 1.], [1., 0.], [.28, .42], [-.01, 1.02]],
                    rng.random((17, 2))))
    uv = np.repeat(uv, 2, axis=0)
    left = np.zeros_like(uv, dtype=bool)
    left[::2] = True
    for surface in (SU.Surface(poles, 3, 5, uknots=knots),
                    SU.Surface(poles, 5, 5),
                    SU.Surface(poles, 5, 5, True, True, weights=weights),
                    SU.Surface(poles, 3, 2, False, True, uknots=knots, weights=weights),
                    SU.Surface(poles, 1, 2, True, False, weights=weights)):
        ev = C._BSplineFace.from_surface(surface)
        # Keep the reference independent of both uses of _span_derivatives.
        with patch.object(ev, "_end_spans", False):
            ref = ev.derivs(uv, left)
        for k, values in ev.derivs(uv, left).items():
            np.testing.assert_array_equal(values, ref[k])
        # Force the large-batch path on a small set of edge cases.
        with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", 0):
            for order in range(4):
                result = ev.derivs(uv, left, order=order)
                assert set(result) == {k for k in ref if sum(k) <= order}
                for k, values in result.items():
                    np.testing.assert_allclose(values, ref[k], rtol=1e-11, atol=1e-10)


def test_paired_spline_keeps_each_homogeneous_sum_in_pole_order():
    # At the ends of a linear u span, the two rows are the endpoint
    # and the exact pole difference. Check v sums before division by w.
    tu = np.array([0., 0., 1., 1.])
    tv = np.r_[[0.]*6, .25, .25, [1.]*6]
    u = np.array([0., 1., 0., 1.])
    v = np.array([.13, np.nextafter(.25, 0.), .25, .78])
    rng = np.random.default_rng(119)
    net = rng.normal(size=(2, 8, 4))
    net[:, :, 3] = rng.uniform(.25, 2., size=(2, 8))
    for channels in (3, 4):
        poles = net[:, :, :channels].copy()
        raw = C._paired_derivatives(poles, tu, tv, u, v, 3)
        for n, t in enumerate(v):
            basis = np.zeros((4, 6))
            j = C._span_derivatives(tv, 5, t, basis)
            rows = (poles[int(u[n])], poles[1] - poles[0])
            for r, (a, b) in enumerate(C._DERIV):
                expected = np.zeros(channels)
                if a < len(rows):
                    for l in range(6):
                        expected += basis[b, l] * rows[a][j+l]
                np.testing.assert_array_equal(raw[r, n], expected)


def test_paired_curvature_rows_match_individual_contractions():
    # Check the paired second and third u rows before rational division.
    # At order two the last row must also work without a partner.
    rng = np.random.default_rng(536)
    tu = np.r_[[0.]*6, .2, [.5]*5, [1.]*6]
    tv = np.r_[[0.]*6, .25, .8, [1.]*6]
    u = np.array([0., .17, np.nextafter(.5, 0.), .5, .72, 1.])
    v = np.array([1., .8, .32, .25, .13, 0.])
    for channels in (3, 4):
        net = rng.normal(size=(12, 8, channels))
        if channels == 4:
            net[:, :, 3] = rng.uniform(.5, 2., net.shape[:2])
        expected = np.zeros((len(C._DERIV), len(u), channels))
        U, V = np.empty((2, 4, 6))
        X = np.empty((6, channels))
        for n in range(len(u)):
            i = C._span_derivatives(tu, 5, u[n], U)
            j = C._span_derivatives(tv, 5, v[n], V)
            for r, (a, b) in enumerate(C._DERIV):
                C._contract_u(net, U, i, j, a, X, None, None)
                for l in range(6):
                    expected[r, n] += V[b, l] * X[l]
        for order in (2, 3):
            result = C._paired_derivatives(net, tu, tv, u, v, order)
            np.testing.assert_array_equal(result, expected[:len(result)])


def test_paired_quintic_tangents_match_higher_order_on_both_sides_of_a_crease():
    # The first-order pass accumulates position and u tangent together.
    # The third-order pass sums each v derivative separately.
    rng = np.random.default_rng(63)
    knots = np.r_[[0.]*6, [.5]*5, [1.]*6]
    sites = np.array([0., np.nextafter(.5, 0.), .5, 1., .73, .11])
    for channels in (3, 4):
        net = rng.normal(size=(11, 11, channels))
        if channels == 4:
            net[:, :, 3] = rng.uniform(.5, 2., size=net.shape[:2])
        args = net, knots, knots, sites, sites[::-1].copy()
        first = C._paired_derivatives(*args, 1)
        full = C._paired_derivatives(*args, 3)
        np.testing.assert_array_equal(first, full[:3])

    # An extrapolated point on a degenerate first span still fails
    # before any basis division, even in the compiled batch.
    bad = knots.copy()
    bad[6] = 0.
    with np.testing.assert_raises(ZeroDivisionError):
        C._paired_derivatives(net, bad, knots, np.array([-.1]), sites[:1], 1)


def test_paired_cap_probes_match_general_contraction_at_repeated_knots():
    from loadpath import subdg2

    rng = np.random.default_rng(606)
    p = subdg2.DEGREE
    knots = np.repeat(*subdg2.knots(3))
    n = len(knots) - p - 1
    edges = np.unique(knots)
    u = np.r_[np.nextafter(edges, -np.inf), edges, np.nextafter(edges, np.inf), .37]
    v = u[::-1].copy()
    for c in (3, 4):
        net = rng.normal(size=(n, n, c))
        for order in range(4):
            result = C._paired_derivatives(net, knots, knots, u, v, order)
            expected = np.empty_like(result)
            U, V = np.zeros((2, order + 1, p + 1))
            X, Y = np.empty((2, p + 1, c))
            C._fill_paired(net, knots, knots, u, v, U, V, X, Y, expected, (p, p), order)
            np.testing.assert_array_equal(result, expected)


def test_paired_tangents_keep_both_rows_on_unequal_spans_and_degrees():
    # A short linear span in one direction and a cubic crease in the
    # other. Switch their roles so either tangent can have the longer row.
    linear = np.array([0., 0., .01, 1., 1.])
    cubic = np.r_[[0.]*4, [.5]*3, [1.]*4]
    u = np.array([0., .01, .74, 1., .003])
    v = np.array([1., .2, np.nextafter(.5, 0.), .5, 0.])
    rng = np.random.default_rng(72)
    for channels in (3, 4):
        net = rng.normal(size=(3, 7, channels))
        if channels == 4:
            net[:, :, 3] = rng.uniform(.5, 2., size=net.shape[:2])
        for args in ((net, linear, cubic, u, v),
                     (net.transpose(1, 0, 2).copy(), cubic, linear, v, u)):
            first = C._paired_derivatives(*args, 1)
            np.testing.assert_array_equal(first, C._paired_derivatives(*args, 3)[:3])


def test_zebra_spline_evaluator_wraps_rational_poles():
    rng = np.random.default_rng(731)
    poles = rng.normal(size=(6, 7, 3))
    weights = rng.uniform(.5, 1.5, size=poles.shape[:2])
    uv = np.vstack((rng.random((10, 2)), [[0., 0.], [1., 1.], [.25, 1.]]))
    for periodic in [(True, False), (False, True), (True, True), (False, False)]:
        s = SU.Surface(poles.copy(), 2, 3, *periodic, weights=weights)
        d = C._BSplineFace.from_surface(s).derivs(uv, order=1)
        for (a, b), value in d.items():
            ref = s.derivative(*uv.T, du=a, dv=b, grid=False)
            np.testing.assert_allclose(value, ref, atol=1e-11)
        normals = Q._visible_normals([(s, 2)], np.zeros(len(uv), dtype=int), uv)
        np.testing.assert_allclose(normals, Q._zebra_normals(d[1, 0], d[0, 1]), atol=1e-12)
        np.testing.assert_array_equal(s.poles, poles)
        np.testing.assert_array_equal(s.weights, weights)


def test_closed_face_grades_both_sides_of_its_step_seam():
    import tempfile
    from OCP.BRep import BRep_Tool
    from OCP.gp import gp_Pnt

    # Unroll the periodic representation and clamp both ends, keeping
    # the same smooth geometry. Then tilt just the first tangent.
    g = BRep_Tool.Surface_s(_tube(_ellipse(10., 10.), n=24))
    g.SetUNotPeriodic()
    g.Segment(*g.Bounds())
    smooth = C.check(SU.face(g))
    assert smooth["pass"] and smooth["counts"]["graded"] == 1, smooth
    for j in range(1, g.NbVPoles() + 1):
        x, y, z = g.Pole(2, j).Coord()
        g.SetPole(2, j, gp_Pnt(x - .03, y, z))

    def tangent(i, j):
        return np.subtract(g.Pole(i, 1).Coord(), g.Pole(j, 1).Coord())

    a, b = tangent(2, 1), tangent(g.NbUPoles(), g.NbUPoles() - 1)
    angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "tube.step")
        SU.write_step(SU.face(g), path)
        report = C.check_file(path)
    assert not report["pass"] and report["counts"]["fail"]["G1"] == 1, report
    assert report["counts"]["openEdges"] == 2
    assert report["worst"]["G1"]["faces"] == [0, 0]
    assert abs(report["worst"]["G1"]["value"] - angle) < 1e-8


def test_a_periodic_seam_is_not_an_open_edge():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere

    sphere = BRepPrimAPI_MakeSphere(12.).Shape()
    assert C.check(sphere)["counts"]["openEdges"] == 0
    # Two open rims, one seam along the cylinder.
    assert C.check(_tube(_ellipse(12, 12)))["counts"]["openEdges"] == 2
    # A periodic cubic is C2. Its constant third derivative on each
    # span must be read from that span even where the parameters wrap.
    ev = C._face_eval(_tube(_ellipse(12, 12), n=8))
    d = ev.derivs([[u, 0.5] for u in (0., 1/16, 15/16, 1.)])[(3, 0)]
    assert np.allclose(d[0], d[1]) and np.allclose(d[2], d[3]) and not np.allclose(d[0], d[3])


def test_a_jump_is_marked_where_the_curvature_break_peaks():
    # Along y=0 the tangent agrees everywhere. The flat side has no
    # stripes and the curvature across the edge grows like 2(1+x).
    a = _graph(lambda x, y: 0.0, 0, 1, -1, 0)
    b = _graph(lambda x, y: (1 + x) * y ** 2, 0, 1, 0, 1)
    shape = _shell([a, b])
    rep = C.check(shape, samples=12)
    worst = rep["worst"]["kink"]
    assert worst["stripeJump"] > 1 and worst["point"] == [round(12 / 13, 2), 0., 0.], worst
    assert next(r["point"] for r in rep["failures"] if r["metric"] == "kink") == worst["point"]

    assert worst["value"] == worst["stripeJump"] and worst["unit"] == "stripes" and worst["stripeKink"] == 0
    _check_closeup(shape, rep, "stripe jump", worst["point"])

    # Both effects fail. The curvature difference grows to the right,
    # but the ratio (and therefore the kink angle) is largest at the left.
    a = _graph(lambda x, y: 0.25 * x ** 2 + (0.3 + 5 * x) * y ** 2 / 2, -0.02, 0.02, -1, 0)
    b = _graph(lambda x, y: 0.25 * x ** 2 + (1 + 10 * x) * y ** 2 / 2, -0.02, 0.02, 0, 1)
    worst = C.check(_shell([a, b]))["worst"]["kink"]
    assert worst["value"] == worst["stripeKink"] > worst["stripeJump"] > 1, worst
    assert worst["unit"] == "deg" and worst["point"][0] < 0, worst


def _check_closeup(shape, rep, label, point):
    from unittest.mock import patch
    with patch.object(Q, "_closeups") as draw:
        assert C.failure_sheet(shape, rep, "sheet.png") == "sheet.png"
    items, titles = draw.call_args.args[1:3]
    assert label in titles[0] and items[0]["centre"] == point, titles
    assert np.isclose(np.linalg.norm(items[0]["normal"]), 1)
    # Meshing for display must leave the analytical grade unchanged.
    assert C.part_size(shape) == rep["size"]


def test_a_ripple_is_a_wiggle_and_a_bowl_is_not():
    ripple = _graph(lambda x, y: 0.0, 0, 1, 0, 1)         # replaced below by a spline through a sine
    xs = np.linspace(0, 1, 40)
    P = np.array([[[x, y, 0.03 * np.sin(3 * np.pi * x)] for y in np.linspace(0, 1, 6)] for x in xs])
    rip = SU.Surface(P)
    ripple_metrics = C.face_metrics(rip.face(), 24, size=1.5)[0]
    assert ripple_metrics["wiggle"]
    shape = rip.face()
    rep = C.check(shape, grid=24)
    assert rep["worst"]["wiggle"]["point"] == ripple_metrics["turn"]
    _check_closeup(shape, rep, "face 0 (open section)\nwiggle", ripple_metrics["turn"])
    # Same panel with U in hundredths and V unchanged, as can happen on STEP import.
    rip.geom.SetUKnots(SU._arr1(100 * C._arr(rip.geom.UKnots())))
    scaled = C.face_metrics(rip.face(), 24, size=1.5)[0]
    assert scaled["wiggle"] and not scaled["singular"], scaled
    for key in ("kmax", "rate", "cvEnergy", "extrema", "inflections"):
        np.testing.assert_allclose(scaled[key], ripple_metrics[key])
    bowl = _graph(lambda x, y: 0.2 * (x * x + y * y), 0, 1, 0, 1)
    assert not C.face_metrics(bowl.face(), 24, size=1.5)[0]["wiggle"]


def _graph_mesh(f, n=120):
    """A fine triangle mesh of z = f(x) over the unit square, with exact normals."""
    x, y = np.meshgrid(np.linspace(-0.1, 1.1, n), np.linspace(-0.1, 1.1, n), indexing="ij")
    h = 1e-6
    V = np.c_[x.ravel(), y.ravel(), f(x.ravel())]
    N = np.c_[-(f(x.ravel() + h) - f(x.ravel() - h)) / (2 * h), np.zeros(n * n), np.ones(n * n)]
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    return V, np.r_[np.c_[a, b, c], np.c_[a, c, d]], N


def test_mesh_form_fit_matches_six_edge_equations():
    # Mixed slopes, a sliver, a line and a point. Test the fit before
    # area weighting can mask a problem on a collapsed triangle.
    rng = np.random.default_rng(212)
    points = rng.normal(size=(11, 3, 3))
    points[:3] *= np.array([1e-7, 1e-6, 1e4])[:, None, None]
    points[-3:] = [[[0., 0., 0.], [1., 0., 0.], [.25, 1e-8, 0.]],
                   [[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]],
                   np.zeros((3, 3))]
    normals = C._unit(rng.normal(size=points.shape))

    def opposite_edges(p):
        return np.roll(p, 1, axis=1) - np.roll(p, -1, axis=1)

    e, dn = opposite_edges(points), opposite_edges(normals)
    a = C._unit(e[:, 2])
    b = np.cross(C._unit(np.cross(e[:, 2], -e[:, 1])), a)
    eu, ev = (np.einsum("tkj,tj->tk", e, d) for d in (a, b))
    du, dv = (np.einsum("tkj,tj->tk", dn, d) for d in (a, b))

    # Original dense fit. The middle coefficient uses all six rows in order.
    A = np.zeros((len(e), 6, 3))
    A[:, :3, 0], A[:, :3, 1] = eu, ev
    A[:, 3:, 1], A[:, 3:, 2] = eu, ev
    gram = np.einsum("tki,tkj->tij", A, A) + 1e-12 * np.eye(3)
    rhs = np.einsum("tki,tk->ti", A, np.column_stack((du, dv)))
    expected = np.linalg.solve(gram, rhs[..., None])[..., 0].T
    assert np.isfinite(expected).all()
    for block in (1, 4, len(e)):
        for i in range(0, len(e), block):
            rows = slice(i, i + block)
            got = C.MeshForm._fit_shape_operator(e[rows], normals[rows], a[rows], b[rows])
            np.testing.assert_array_equal(got, expected[:, rows])


def test_mesh_form_vertex_sums_keep_corner_order():
    # At vertex 0 the two large values must cancel before the unit
    # contribution. The last face contributes twice at vertex 2.
    faces = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1], [1, 2, 2]])
    values = np.array([[2.**54, 1.], [1., 2.], [-2.**54, 3.], [0., 4.]])
    total = np.zeros((3, 2))
    C._add_at_corners(total, faces, values)
    np.testing.assert_array_equal(total[:, 1], [6., 10., 14.])
    assert total[0, 0] == 1.


def test_mesh_form_batches_keep_shared_vertex_weights():
    from unittest.mock import patch

    # An uneven fan shares the centre in different corners across
    # batches. Include a collapsed triangle and an unused vertex.
    t = np.arange(12) * np.pi / 6
    V = np.vstack(([0., 0., 0.], np.c_[2*np.cos(t), np.sin(t), .3*np.cos(3*t)], [0., 0., 1.]))
    F = np.array([np.roll([0, i+1, (i+1) % 12 + 1], i % 3) for i in range(12)] + [[1, 1, 2]])
    lengths = np.linalg.norm(V[F] - np.roll(V[F], 1, axis=1), axis=2)
    for N in (None, V + [.2, -.1, 1.]):
        whole = C.MeshForm(V, F, N)
        with patch.object(SU, "_probe_block_size", return_value=4), \
                patch.object(np.linalg, "solve", wraps=np.linalg.solve) as solve:
            mesh = C.MeshForm(V, F, N)
        assert [len(call.args[0]) for call in solve.call_args_list] == [4, 4, 5]
        assert mesh.resolution == np.median(lengths)
        np.testing.assert_array_equal(mesh.tree.data, V[F].mean(axis=1))
        np.testing.assert_array_equal(mesh.N, whole.N)
        np.testing.assert_array_equal(mesh.S, whole.S)
        np.testing.assert_array_equal(mesh.S[-1], np.zeros((3, 3)))


def test_mesh_form_dense_field_keeps_corner_weights_and_directions():
    from unittest.mock import patch

    # A saddle with known normals. Mix corners, a shared edge and
    # interiors of both triangles, revisiting one site in both combs.
    x, y = np.array([[0., 2., 2., 0.], [0., 0., 1., 1.]])
    V = np.c_[x, y, (x*x + x*y - y*y)/8]
    mesh = C.MeshForm(V, [[0, 1, 2], [2, 3, 0]], np.c_[-2*x-y, 2*y-x, np.full(4, 8.)])
    t = np.array([1, 0, 1, 0, 0, 1])
    weights = np.array([[1., 0., 0.], [.25, 0., .75], [.75, 0., .25],
                        [.125, .5, .375], [0., 1., 0.], [.5, .25, .25]])
    closest = np.einsum("ij,ijk->ik", weights, V[mesh.F[t]])
    # Even this six-site comb should use the corner walk. Request
    # floating-point traps to get the independent array calculation.
    with np.errstate(all="raise"):
        original = mesh._field(closest, t)
    compiled = hasattr(C._mesh_field_rows, "py_func")
    with patch.object(C, "_mesh_field_rows", wraps=C._mesh_field_rows) as kernel:
        field = mesh._field(closest, t)
        assert kernel.call_count == int(compiled)
        with np.errstate(invalid="raise"):
            guarded = mesh._field(closest, t)
        for T in (np.array([1., -.5, .25]), V[[2, 1, 0, 3, 1, 2]][::-1]):
            got = field(T)
            np.testing.assert_array_equal(got, original(T))
            np.testing.assert_array_equal(got, guarded(T))
            for value, d, w, face in zip(got, np.broadcast_to(T, closest.shape), weights, mesh.F[t]):
                n = w @ mesh.N[face]
                p = d - (d @ n) * n / (n @ n)
                op = sum(a * mesh.S[j] for a, j in zip(w, face))
                np.testing.assert_allclose(value, (p @ op @ p) / max(p @ p, 1e-300), atol=1e-14)
        assert kernel.call_count == int(compiled)


def test_mesh_form_corner_walk_matches_numpy_on_strided_sites():
    rng = np.random.default_rng(17)
    vertices = rng.normal(size=(24, 3))
    mesh = C.MeshForm(vertices, np.arange(24).reshape(-1, 3), rng.normal(size=vertices.shape))
    ids = rng.integers(len(mesh.F), size=257)[::-1]
    weights = rng.dirichlet(np.ones(3), len(ids))
    points = np.empty((len(ids), 6))[:, ::2]
    points[:] = np.einsum("ij,ijk->ik", weights, vertices[mesh.F[ids]])
    with np.errstate(all="raise"):
        operators, normals = mesh._interpolate(points, ids)
    actual, directions = mesh._interpolate(points, ids)
    np.testing.assert_array_equal(actual, operators)
    np.testing.assert_array_equal(directions, normals)


def test_mesh_form_directional_curvature_matches_numpy():
    from unittest.mock import patch

    rng = np.random.default_rng(91)
    vertices = rng.normal(size=(12, 3))
    mesh = C.MeshForm(vertices, np.arange(12).reshape(-1, 3), rng.normal(size=vertices.shape))
    ids = rng.integers(len(mesh.F), size=37)
    points = vertices[mesh.F[ids]].mean(1)
    field = mesh._field(points, ids)
    normals = mesh._interpolate(points, ids)[1]
    tangents = rng.normal(size=(len(ids), 6))[:, ::-2]
    tangents[0], tangents[1] = 0., normals[1]  # zero and nearly vanished projections
    compiled = hasattr(C._mesh_curvatures, "py_func")
    with patch.object(C, "_mesh_curvatures", wraps=C._mesh_curvatures) as kernel:
        actual = field(tangents)
        with np.errstate(invalid="raise"):
            expected = field(tangents)
            broadcast = field(tangents[2])
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(field(tangents[2]), broadcast)
        assert kernel.call_count == int(compiled)


def test_mesh_form_interpolates_at_the_closest_point_on_a_skew_edge():
    from unittest.mock import patch
    from loadpath import closestjit

    # The planar projections land outside AB, beyond A and inside ABC.
    # On AB the foot (.5, 0, 0) has weights (.75, .25, 0), whereas
    # clipping the planar weights can give (.5, .5, 0) in this order.
    vertices = [[0., 0., 0.], [2., 0., 0.], [1., 1., 0.]]
    normals = [[-.6, 0., .8], [.6, 0., .8], [0., 0., 1.]]
    points = np.array([[.5, -.5, .25], [-.125, -.5, -.25], [.5, .25, .5]])
    tangents = np.tile([1., 0., 0.], (3, 1))
    # Sxx = .6, Sxy = Syy = 0. Projecting the x tangent onto
    # the plane normal to (nx, 0, nz) gives k = .6 nz²/(nx² + nz²).
    expected = .6 * np.array([.8**2 / (.3**2 + .8**2), .8**2, .85**2 / (.3**2 + .85**2)])
    for compiled in (closestjit.available(), False):
        with patch.object(closestjit, "available", return_value=compiled):
            for order in ([0, 1, 2], [1, 2, 0], [2, 0, 1]):
                mesh = C.MeshForm(vertices, [order], normals)
                np.testing.assert_allclose(mesh(points, tangents), expected, rtol=1e-11)
                field, offsets = mesh._sample(points, need_offset=True)
                np.testing.assert_allclose(field(tangents), expected, rtol=1e-11)
                np.testing.assert_array_equal(offsets, points[:, 2])


def test_mesh_form_thin_facets_keep_their_feet_and_field_in_each_order():
    from itertools import permutations

    # A slightly lower regular triangle must lose to the segment.
    # The sliver has a real interior with weights (.4, .3, .3).
    for corners, height, query, expected, weights in [
        ((0, 1, 0), 0., [.44, .2, .3], [.44, 0., 0.], [.56, .44, 0.]),
        ((0, 1, 2), 0., [.44, .2, .3], [.44, 0., 0.], [.56, .44, 0.]),
        ((0, 1, 2), 1e-8, [.39, 3e-9, .25], [.39, 3e-9, 0.], [.4, .3, .3]),
    ]:
        V = np.array([[0., 0., 0.], [1., 0., 0.], [.3 if height else .1, height, 0.],
                      [0., 0., -.01], [1., 0., -.01], [0., -1., -.01]])
        for order in permutations(corners):
            mesh = C.MeshForm(V, [order, (3, 4, 5)], np.tile([0., 0., 1.], (6, 1)))
            # Basis tensors expose each interpolated corner weight.
            mesh.S[:3] = np.eye(3)[:, :, None] * np.eye(3)[:, None, :]
            for search in (mesh._nearest, mesh._nearest_numpy):
                foot, ids = search(np.array([query]))
                np.testing.assert_array_equal(ids, [0])
                np.testing.assert_allclose(foot, [expected], rtol=0., atol=1e-15)
                for invalid in ("warn", "raise"):
                    with np.errstate(invalid=invalid):
                        field, _ = mesh._interpolate(foot, ids)
                    np.testing.assert_allclose(np.diag(field[0]), weights, rtol=0., atol=1e-15)


def test_mesh_form_reuses_only_the_selected_offset_planes():
    from unittest.mock import patch

    # The first and third facets have winding opposite their supplied
    # normals. The last facet is a segment and has no offset plane.
    V = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                  [2., 0., 0.], [2., 1., 0.], [2., 0., 1.]])
    N = np.repeat([[0., 0., 1.], [-1., 0., 0.]], 3, axis=0)
    mesh = C.MeshForm(V, [[0, 2, 1], [1, 2, 3], [3, 4, 5], [0, 0, 1]], N)
    ids = np.array([2, 0, 3, 2, 0, 2, 0, 2])
    feet = V[[3, 0, 1, 4, 2, 5, 1, 3]]
    points = feet + np.array([[.5, 0., 0.], [0., 0., .25], [0., 0., 1.],
                              [-.25, 0., 0.], [0., 0., -.5], [1., 0., 0.],
                              [0., 0., .75], [-.5, 0., 0.]])
    expected = np.array([-.5, .25, 0., .25, -.5, -1., .75, .5])
    with patch.object(mesh, "_offset_normals", wraps=mesh._offset_normals) as normals:
        np.testing.assert_array_equal(mesh._offset(points, feet, ids), expected)
        normals.assert_called_once()
        np.testing.assert_array_equal(normals.call_args.args[0], [0, 2, 3])
    np.testing.assert_array_equal(mesh._offset(points[:-1], feet[:-1], ids[:-1]), expected[:-1])
    mesh.N *= -1
    np.testing.assert_array_equal(mesh._offset(points, feet, ids), -expected)


def test_mesh_form_fallback_searches_past_nearby_centroids():
    from unittest.mock import patch
    from loadpath import closestjit

    # The sliver wins despite every small triangle having a nearer centre.
    # The second query is equidistant from copies in different blocks.
    small = np.array([[0., 0., 1.], [1., 0., 1.], [.5, 1., 1.]])
    sliver = np.array([[0., 0., 0.], [2., 0., 0.], [100., 1., 0.]])
    segment = np.array([[0., 0., -2.], [2., 0., -2.], [2., 0., -2.]])
    V = np.vstack([small]*7 + [sliver, segment])
    mesh = C.MeshForm(V, np.arange(len(V)).reshape(-1, 3))
    X = np.array([[.5, -.5, .25], [.5, .25, 1.25], [1., -.5, -2.]])
    with patch.object(closestjit, "available", return_value=False), \
            patch.object(SU, "_probe_block_size", return_value=3), \
            patch.object(mesh, "_project", wraps=mesh._project) as project:
        feet, ids = mesh._nearest(X)
        np.testing.assert_array_equal(ids, [7, 0, 8])
        np.testing.assert_allclose(feet, [[.5, 0., 0.], [.5, .25, 1.], [1., 0., -2.]])
        np.testing.assert_array_equal(mesh.offset(X[::-1]), [0., .25, .25])
        assert max(len(call.args[0]) for call in project.call_args_list) <= 3

    point = C.MeshForm(np.zeros((1, 3)), [[0, 0, 0]])
    with np.errstate(all="raise"):
        feet, ids = point._nearest_numpy(np.zeros((1, 3)))
    np.testing.assert_array_equal(feet, np.zeros((1, 3)))
    np.testing.assert_array_equal(ids, [0])


def test_mesh_form_prefers_a_plane_only_at_equal_distance():
    from unittest.mock import patch
    from loadpath import closestjit

    # The first segment lies on the lower edge of two ordinary faces.
    # Only those faces can supply the signed plane offset. The last
    # segment is separate and must still win when it is closer.
    V = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.],
                  [0., 0., 2.], [2., 0., 2.]])
    F = np.array([[0, 0, 1], [0, 1, 2], [0, 1, 2], [3, 3, 4]])
    mesh = C.MeshForm(V, F)
    X = np.array([[1., -.125, .25], [1., -.125, 1.25]])
    if closestjit.available():
        cand = np.broadcast_to(np.arange(len(F)), (len(X), len(F)))
        _, ids = closestjit.closest_k(X, V[F], cand)
        np.testing.assert_array_equal(ids, [1, 3])
    for compiled, block in [(True, 1), (False, 1), (False, 32)]:
        with patch.object(closestjit, "available", return_value=compiled), \
                patch.object(SU, "_probe_block_size", return_value=block):
            feet, ids = mesh._nearest(X)
            np.testing.assert_array_equal(ids, [1, 3])
            np.testing.assert_array_equal(feet, [[1., 0., 0.], [1., 0., 2.]])
            np.testing.assert_array_equal(mesh.offset(X), [.25, 0.])


def test_mesh_form_reads_a_sphere_and_a_cylinder():
    # a sphere: 1/R along every direction; a cylinder: cos^2 of the angle to the section, over R
    u, v = np.meshgrid(np.linspace(0.3, 2.8, 90), np.linspace(0, 2 * np.pi, 180), indexing="ij")
    S = np.c_[(np.sin(u) * np.cos(v)).ravel(), (np.sin(u) * np.sin(v)).ravel(), np.cos(u).ravel()]
    i = np.arange(90 * 180).reshape(90, 180)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    F = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    sphere = C.MeshForm(10 * S, F, S)
    p = 10 * S[i[45, ::20]]
    t = np.cross(p, [0.3, 0.2, 1.0])
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    np.testing.assert_allclose(sphere(p, t), 0.1, rtol=2e-3)
    Cy = np.c_[np.cos(v).ravel(), np.sin(v).ravel(), 4 * u.ravel()]
    N = Cy * [1, 1, 0]
    cyl = C.MeshForm(5 * Cy * [1, 1, 0.2] + [0, 0, 0], F, N)
    for deg in (0, 30, 60, 90):
        w = np.radians(deg)
        q = np.array([[5.0, 0, 3.0]])
        k = cyl(q, [[0, np.cos(w), np.sin(w)]])
        assert abs(k[0] - np.cos(w) ** 2 / 5) < 2e-3, (deg, k)


def test_a_face_may_turn_as_often_as_the_form_it_follows():
    # the sine panel fails on its own (a ripple over a flat), but not judged against a sine body it
    # follows; judged against a flat body, or a body with one bump, the ripple is still a wiggle
    xs = np.linspace(0, 1, 40)
    sine = lambda x: 0.03 * np.sin(3 * np.pi * x)          # noqa: E731
    rip = SU.Surface(np.array([[[x, y, sine(x)] for y in np.linspace(0, 1, 6)] for x in xs])).face()
    own = C.face_metrics(rip, 24, size=1.5)[0]
    assert own["wiggle"], own
    m = C.face_metrics(rip, 24, size=1.5, form=C.MeshForm(*_graph_mesh(sine)))[0]
    assert not m["wiggle"] and m["addedExtrema"] <= C.EXTREMA_OPEN, m
    for other in (lambda x: 0.0 * x, lambda x: 0.03 * np.sin(np.pi * x)):
        m = C.face_metrics(rip, 24, size=1.5, form=C.MeshForm(*_graph_mesh(other)))[0]
        assert m["wiggle"] and m["addedExtrema"] > C.EXTREMA_OPEN, m
    rep = C.check(rip, grid=24, form=C.MeshForm(*_graph_mesh(sine)))
    assert rep["counts"]["wiggleFaces"] == 0 and rep["worst"]["wiggle"]["value"] <= rep["worst"]["wiggle"]["limit"], rep


def test_a_matching_form_cannot_hide_a_reference_failure():
    def sine(x):
        return .03 * np.sin(3 * np.pi * x)

    def flat(points, tangents):
        return np.zeros(len(points))

    flat.offset = lambda points: points[:, 2]
    form = C.MeshForm(*_graph_mesh(sine))
    face = SU.Surface(np.array([[[x, y, sine(x)] for y in np.linspace(0, 1, 6)]
                                for x in np.linspace(0, 1, 40)])).face()
    # The form alone passes. The flat reference still sees
    # the ripple, and even below its noise floor sees an extra turn.
    assert not C.face_metrics(face, 24, form=form)[0]["wiggle"]
    for noise in (0., 1.):
        flat.noise = noise
        ref, = C.face_metrics(face, 24, reference=flat)
        both, = C.face_metrics(face, 24, form=form, reference=flat)
        assert ref["wiggle"] and (ref["ripple"]["deg"] >= C.KINK_DEG) == (flat.noise == 0.)
        assert both["wiggle"]
        assert both.pop("addedExtrema") <= C.EXTREMA_OPEN
        assert both == ref
        assert not C.check(face, grid=24, form=form, reference=flat)["pass"]


def test_a_long_panel_keeps_its_transverse_comb_in_either_knot_scale():
    # Stretch the ripple along its straight generators. A narrow strip still
    # has the same transverse curvature, even if its long axis uses [0, 1].
    net = np.array([[[x, y, 0.03 * np.sin(3 * np.pi * x)] for y in np.linspace(0, 20, 6)]
                    for x in np.linspace(0, 1, 40)])
    panel = SU.Surface(net)
    narrow, = C.face_metrics(panel.face(), grid=24)
    g = panel.geom
    for i in range(g.NbVKnots(), 0, -1):
        g.SetVKnot(i, 20 * g.VKnot(i))
    scaled, = C.face_metrics(panel.face(), grid=24)
    for m in (narrow, scaled):
        assert m["wiggle"] and not m["singular"], m
        assert m["maskedSamples"] == {"u": 0, "v": 0}
    for key in ("extrema", "kmax", "rate", "cvEnergy"):
        assert np.isclose(narrow[key], scaled[key]), (key, narrow, scaled)


def test_two_rounded_corners_with_a_flat_between_are_form_not_a_wiggle():
    # a section that runs flat, round, flat, round, flat (a rounded box's top from side to side, G2 ramps):
    # three curvature turns, no wobble. The same with a wobble on one round still fails, and so does a
    # ripple over a flat (its dips go below the level of its ends)
    s = np.linspace(0, 1, 2001)

    def face(k):
        th = np.cumsum(k) * (s[1] - s[0])
        x, z = np.cumsum(np.cos(th)) * (s[1] - s[0]), -np.cumsum(np.sin(th)) * (s[1] - s[0])
        pick = np.linspace(0, len(s) - 1, 90).astype(int)
        return SU.Surface(np.array([[[x[i], y, z[i]] for y in np.linspace(0, 0.3, 5)] for i in pick])).face()
    bump = lambda c, w: np.where(np.abs(s - c) < w, np.cos(0.5 * np.pi * (s - c) / w) ** 2, 0.0)   # noqa: E731
    form = 6.0 * (bump(0.25, 0.12) + bump(0.75, 0.12))
    m = C.face_metrics(face(form), 24, size=1.5)[0]
    assert not m["wiggle"] and m["extrema"] <= 2, m
    wide = (5.0 * (bump(0.35, 0.3) + bump(0.85, 0.1))
            + np.where(np.abs(s - 0.35) < 0.15, 2.0 * np.sin(2 * np.pi * (s - 0.2) / 0.1), 0.0))
    m = C.face_metrics(face(wide), 48, size=1.5)[0]
    assert m["wiggle"] and m["extrema"] >= 3, m
    k = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.4, 1.0, 0.0])
    ds = np.ones(len(k) - 1)
    assert C._turns_between_rests(k, ds, [1, 2, 3, 4, 5, 6, 7], 0.1) == [5, 6, 7]
    assert C._most_between_rests(k, ds, [1, 2, 3, 4, 5, 6, 7], 0.1) == 3      # rests at 2 and 4; bump, dip, bump after


def test_open_comb_rest_uses_cumulative_stations_and_keeps_first_tie():
    # Adding the shorter leg to station 3 rounds to 4. The dip at
    # station 4 is exactly at the limit, even though this leg alone
    # would split the two groups. One step below it splits the tie.
    k = np.array([[0., 4., -3., 4., 1., 4., -3., 4., 0.]])
    ds = np.ones_like(k)
    ds[0, 3:5] = np.nextafter(1., 0.), 2.
    for dip, expected in ((1., list(range(1, 8))), (np.nextafter(1., 0.), [1, 2, 3])):
        k[0, 4] = dip
        for strict in ("ignore", "raise"):
            with np.errstate(under=strict):
                rows = list(C._comb_sections(k, ds, np.array([False]), 1., True))
                assert rows == [(0, False, expected, 0)]
                assert C._open_comb_peak(k, ds, 1., bracket=True) == len(expected)


def test_open_comb_batch_matches_trimmed_sections():
    # A rest between two teeth, a ripple, a constant and a turn right
    # at the angular threshold. Exercise both array strides of the grid.
    k = np.array([[0, 1, 0, 1, 0, 0, 0],
                  [0, 1, -1, 1, -1, 1, 0],
                  [1, 1, 1, 1, 1, 1, 1],
                  [0, 1, 0, 0, 0, 0, 0]], float)
    ds = np.ones_like(k)
    ds[1] = [.5, 1, .25, 1, .5, .25, .5]
    closed = np.zeros(len(k), bool)
    for checks_only in (False, True):
        def rows(values, lengths):
            return [(r, loop, list(turns), count) for r, loop, turns, count in
                    C._comb_sections(values, lengths, closed, 1., checks_only)]

        batch = rows(k, ds)
        assert batch == rows(k.T.copy().T, ds.T.copy().T)
        # An invalid column on the right forces the trimmed walk on
        # the exact same stretches, with the same original indices.
        assert batch == rows(np.c_[k, np.full(len(k), np.nan)], np.c_[ds, ds[:, -1]])
        # Only the two unit-length sign changes reach the threshold.
        # The other sign changes have lengths 1/4 and 1/2.
        assert batch[1][3] == (0 if checks_only else 2)
        assert batch[3][2] == [1]


def test_open_comb_peak_preserves_rests_and_angular_threshold():
    # The first pair of bumps has a flat rest. The second has a deep
    # dip, so counting every turn or clipping to the limit both fail.
    k = np.array([[0, 1, 0, 1, 0],
                  [0, 1, -1, 1, 0],
                  [1, 1, 1, 1, 1],
                  [0, 1, 0, 0, 0]], float)
    ds = np.ones_like(k)
    ds[3, 0] = np.nextafter(1., 0.)
    for order in ("C", "F"):
        values, lengths = k.copy(order=order), ds.copy(order=order)
        for r, expected in enumerate((1, 3, 0, 0)):
            assert C._open_comb_peak(values[r:r+1], lengths[r:r+1], 1.) == expected
        assert C._open_comb_peak(values, lengths, 1.) == 3
        for eps in (np.nextafter(1., 0.), 1., np.nextafter(1., 2.)):
            rows = C._comb_sections(values, lengths, np.zeros(len(k), bool), eps, True)
            assert C._open_comb_peak(values, lengths, eps) == max(len(row[2]) for row in rows)


def test_open_comb_screen_stops_only_after_a_confirmed_excess():
    # A straight rest splits the first pair of teeth. Only the bracketed
    # walk rejects the second row. A full report needs the third row too.
    k = np.array([[0, 1, 0, 1, 0, 0, 0],
                  [1, 3, 2.1, 2.2, 3.15, 2, 2],
                  [0, 1, -1, 1, -1, 1, 0]], float)
    ds = np.ones_like(k)
    assert C._open_comb_peak(k[:1], ds[:1], 1., bracket=True, stop_on_excess=True) == 1
    assert C._open_comb_peak(k, ds, 1., bracket=True, stop_on_excess=True) == 3
    assert C._open_comb_peak(k, ds, 1., bracket=True) == 5


def test_fit_brackets_late_turns_without_changing_the_grade_walk():
    # The drop from 3 to 2.1 is too short to confirm the reversal.
    # By the time it registers at 2.2 the dip is already behind us.
    k = np.array([1., 3., 2.1, 2.2, 3.15, 2.])
    ds = np.ones((1, len(k)))
    for row in (k, -k):
        dense = np.interp(np.arange(0., 5.5, .5), np.arange(len(k)), row)
        assert C._open_turns(dense, np.full(len(dense)-1, .5), 1.) == [2, 5, 8]
        assert C._open_comb_peak(row[None], ds, 1., bracket=True) == 3
        assert C._open_comb_peak(row[None], ds, 1.) == 1
        assert C._open_turns(row, ds[0, :-1], 1.) == [1]
    # Place that dip on the return walk only. Reversing precomputed
    # lengths would use the short first leg at the end and miss it.
    u, v = np.arange(2.), np.arange(len(k), dtype=float)
    speed = np.ones((len(u), len(v)))
    speed[1, 0] = .2
    flat = np.ones(speed.size), np.zeros(speed.size)
    combs = flat, (speed.ravel(), np.r_[np.zeros_like(k), k[::-1]])
    assert C._clear_span_walks(combs, u, v, 1., C.EXTREMA_OPEN, False)
    assert not C._clear_span_walks(combs, u, v, 1., C.EXTREMA_OPEN, True)
    # A straight rest still separates the two bumps. A weaker second
    # peak stays below the very same angular threshold in both walks.
    assert C._open_comb_peak((k-k[2])[None], ds, 1., bracket=True) == 1
    k[4] = 2.4
    assert C._open_comb_peak(k[None], ds, 1., bracket=True) == 1


def test_span_walks_match_explicit_legs_on_strided_axes():
    # A subsampled fitting grid, with a late reversal in the last section.
    # The first return leg starts at a different speed from the last
    # outbound leg. Test the threshold and its two neighbours.
    t = (np.arange(12.)**2)[::2]
    k = np.array([2., 3.15, 2.2, 2.1, 3., 1.])
    speed = np.r_[.2/(t[1]-t[0]), 1./np.diff(t)]  # unit legs on return
    flat = np.ones(2*len(t)), np.zeros(2*len(t))
    rows = np.stack((speed, speed)), np.stack((np.zeros_like(k), k))
    across = tuple(a.ravel() for a in rows)
    down = tuple(a.T.ravel() for a in rows)
    threshold = k[1]-k[0]  # last return leg, bracketed walk only
    for eps in (np.nextafter(threshold, 0.), threshold, np.nextafter(threshold, np.inf)):
        peak = 0
        for step in (1, -1):
            ds = speed[::step][:-1] * np.abs(np.diff(t[::step]))
            for bracket in (False, True):
                peak = max(peak, len(C._turns(k[::step], ds, eps, bracket)))
            reverse = step == -1
            ok = peak <= C.EXTREMA_OPEN
            assert ok == (not reverse or eps > threshold)
            assert C._clear_span_walks((flat, across), np.arange(2.), t, eps, C.EXTREMA_OPEN, reverse) == ok
            assert C._clear_span_walks((down, flat), t, np.arange(2.), eps, C.EXTREMA_OPEN, reverse) == ok


def test_bracket_replay_keeps_both_rest_decisions():
    # Both walks see three turns, but only the second finds a flat
    # rest between the teeth. It must not override the first failure.
    k = np.array([-.75, 1.75, 1.75, .75, 1.5, 1.25, -1.])
    ds = np.ones(len(k)-1)
    plain, changed = C._turn_walk(k, ds, 1., False)
    alternate = C._turns(k, ds, 1., True)
    assert changed and plain == [1, 3, 5] and alternate == [1, 3, 4]
    assert C._most_between_rests(k, ds, plain, 1.) == 3
    assert C._most_between_rests(k, ds, alternate, 1.) == 1
    assert C._open_comb_peak(k[None], np.ones((1, len(k))), 1., bracket=True) == 3
    # A reversal on the descending leg never needs a different seed.
    direct = np.array([0., 2., 0., 2., 0.])
    assert C._turn_walk(direct, ds[:4], 1., False) == ([1, 2, 3], False)


def test_open_counts_keep_a_late_bracket_after_exceeding_the_limit():
    # The first four reversals are unambiguous. Straight rests split
    # them apart, so only the late bracket exposes a three-turn ripple.
    k = np.array([[0., 2., 0., 2., 0., 2., 1.1, 1.2, 2.15, 1.]])
    seg = np.ones_like(k)
    K, ds, active = C._open_rows(k, seg, 1.)
    assert C._count_open_rows(K, ds, active, 1., C.EXTREMA_OPEN, True) == (
        0, [(0, False), (0, True)])
    assert C._open_comb_peak(k, seg, 1.) == 1
    assert C._open_comb_peak(k, seg, 1., bracket=True) == 3


def test_trim_gaps_separate_turns_and_inflections():
    # Two ripples, a flat between teeth, and isolated hits too short to
    # grade. Markers keep their grid indices even after several gaps.
    gap = np.nan
    k = np.array([[-1, 1, -1, gap, -1, 1, -1, 1, gap, -1, 1],
                  [gap, 1, gap, -1, 1, gap, 0, 1, 0, 1, 0],
                  [gap] * 11])
    ds = np.ones_like(k)
    ds[0, 0] = .5  # enough for a turn but too short for a visible sign change
    closed = np.zeros(len(k), bool)
    for values, lengths in ((k, ds), (k.T.copy().T, ds.T.copy().T)):
        for checks_only in (False, True):
            sections = [(r, loop, list(turns), count) for r, loop, turns, count in
                        C._comb_sections(values, lengths, closed, 1., checks_only)]
            assert sections == [(0, False, [1], 0 if checks_only else 1),
                                (0, False, [5, 6], 0 if checks_only else 3),
                                (1, False, [7], 0)]


def test_trimmed_comb_peak_keeps_first_marker_and_separate_inflection_peak():
    gap = np.nan
    # The first two-turn stretch starts after a gap. The tied second
    # row supplies the most inflections. Ignore the last two-point hit.
    k = np.array([[-1, 1, -1, gap, 0, 1, 0, 1, gap, -1, 1],
                  [gap, -1, 1, -1, 1, gap, 0, 0, 0, 0, 0]])
    for order in ("C", "F"):
        values = k.copy(order=order)
        ds = np.ones_like(values)
        assert C._trimmed_comb_peak(values, ds, 1., False) == (4, 2, 0, 6, 3)
        assert C._trimmed_comb_peak(values, ds, 1., True) == (4, 2, 0, 6, 0)

    # A flat rest separates two teeth. Only the individual walk
    # can decide whether this is a ripple.
    k = np.array([[gap, 0., 1., 0., 1., 0.]])
    assert C._trimmed_comb_peak(k, np.ones_like(k), 1., True) is None

    # Prefix sums in the walk can round up while NumPy's range test
    # rounds down. In that case a later tied turn can win instead.
    eps = 1.e-12
    k = np.r_[np.zeros(19), 1., 0., gap, 0., 1., 0.]
    ds = np.r_[np.full(19, eps / 19), 1.e-30, np.ones(5)]
    rows = list(C._comb_sections(k[None], ds[None], np.array([False]), eps, False))
    expected = (2, 1, 0, next(t[0] for _, _, t, _ in rows if t), 0)
    if C._turns(k[:21], ds[:20], eps) and not rows[0][2]:
        expected = None
    assert C._trimmed_comb_peak(k[None], ds[None], eps, False) == expected


def test_open_rectangle_report_preserves_first_turn_and_inflections():
    from unittest.mock import patch

    # On z = t³, k = 6t/(1 + 9t⁴)^(3/2) peaks at ±45^(-1/4).
    # The second turn lies at sample 3/7 on the first tied row.
    # Dividing the height by nine leaves one inflection but no turn.
    for height, marker in ((lambda x, y: x**3, [.43, -1., .08]),
                           (lambda x, y: y**3, [-1., .43, .08]),
                           (lambda x, y: x**3 / 9, None)):
        face = _graph(height, -1, 1, -1, 1).face()
        with patch.object(C, "_trimmed_comb_peak", return_value=None):
            expected, = C.face_metrics(face, grid=8, size=3.)
        with patch.object(C, "_comb_sections", wraps=C._comb_sections) as rows:
            actual, = C.face_metrics(face, grid=8, size=3.)
        assert actual == expected
        assert actual["combSections"] == {"u": 8, "v": 8}
        assert actual["inflections"] == 1 and actual["turn"] == marker
        assert actual["extrema"] == (0 if marker is None else 2)
        if hasattr(C._regular_comb_grid, "py_func") and np.geterr()["under"] == "ignore":
            rows.assert_not_called()


def test_comb_report_rechecks_a_trim_between_grid_stations():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace

    # No column meets the notch at eight stations. At nine it splits
    # the four rows beyond the midpoint, even on a reused face.
    g = _graph(lambda x, y: x**3, -1, 1, -1, 1).geom
    path = [(0, 0), (1, 0), (1, 1), (.52, 1), (.52, .5), (.48, .5), (.48, 1), (0, 1), (0, 0)]
    wire = SU.wire_of(SU._edge_on(g, np.linspace(a, b, 4), False) for a, b in zip(path, path[1:]))
    face = BRepBuilderAPI_MakeFace(g, wire, True).Face()
    panel = C._CombFace(face)
    assert not panel.rectangle
    for grid, rows in ((8, 8), (9, 13), (8, 8)):
        report, = C._comb_metrics(face, grid, [panel], size=3.)
        assert report["combSections"] == {"u": rows, "v": grid}
        assert np.isfinite(report["cvEnergy"]) and report["cvEnergy"] > 0


def test_comb_grid_agrees_with_individual_samples():
    from OCP.BRepTools import BRepTools
    panel = _graph(lambda x, y: x * x * y + y ** 3, 0, 1, 0, 1)
    panel.geom.SetWeight(2, 3, 0.75)
    assert C._uv_rectangle(panel.face(), *BRepTools.UVBounds_s(panel.face()))
    for face in (panel.face(), _tube(_ellipse(2, 3), n=8)):
        e = C._face_eval(face)
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
        u, v = np.linspace(u0, u1, 9), np.linspace(v0, v1, 9)
        grid = e.derivs(np.column_stack([u, v]), grid=True)
        pairs = e.derivs([(x, y) for x in u for y in v])
        for key in pairs:
            np.testing.assert_allclose(grid[key], pairs[key], atol=1e-10)
        # A rectangular image tile can include both ends of a periodic axis.
        tile = e.grid_derivs(u[::2], v, order=1)
        for key, values in tile.items():
            np.testing.assert_allclose(values, pairs[key].reshape(len(u), len(v), 3)[::2].reshape(-1, 3),
                                       atol=1e-10)


def test_imported_spline_grid_uses_whole_trim_hulls():
    from unittest.mock import patch
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepTools import BRepTools

    # An inward bowed cubic excludes stations far from its endpoint box.
    g = _graph(lambda u, v: u*u*v, 0, 1, 0, 1).geom
    path = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]
    curves = [np.linspace(a, b, 4) for a, b in zip(path, path[1:])]
    curves[2][1:3, 1] = .75
    wire = SU.wire_of(SU._edge_on(g, points, False) for points in curves)
    face = BRepBuilderAPI_MakeFace(g, wire, True).Face()
    u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
    us, vs = np.linspace(u0, u1, 73), np.linspace(v0, v1, 73)
    uv = np.column_stack([np.repeat(us, len(vs)), np.tile(vs, len(us))])
    expected = C._inside(face, uv)
    assert not expected.reshape(73, 73)[36, 60]
    cached = C._CombFace(face)
    assert C._trim_boxes(cached, len(uv)) is not None
    assert C._trim_boxes(cached, len(uv), lines_only=True) is None
    with patch.object(C, "_inside", wraps=C._inside) as query:
        actual = C._spline_inside(face, uv, us, vs)
    assert len(query.call_args.args[1]) < len(uv)
    np.testing.assert_array_equal(actual, expected)
    with patch.object(C, "_spline_inside", side_effect=lambda f, x, u, v: C._inside(f, x)):
        slow = C.face_metrics(face, 73, size=1.5)
    assert C.face_metrics(face, 73, size=1.5) == slow


def test_spline_grid_defers_a_wire_with_a_uv_gap():
    from unittest.mock import patch
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepLib import BRepLib
    from OCP.Geom2d import Geom2d_Line
    from OCP.TopExp import TopExp
    from OCP.gp import gp_Dir2d, gp_Pnt2d

    # The wire closes in 3D within the vertex tolerance. In UV its
    # upper right corner spans a gap across multiple grid stations.
    g = _graph(lambda x, y: .001*x*y, 0, 1, 0, 1).geom
    segments = np.array([[[0, 0], [1, 0]], [[1, 0], [1, .96]],
                         [[.96, 1], [0, 1]], [[0, 1], [0, 0]]])
    edges = []
    for a, b in segments:
        line = Geom2d_Line(gp_Pnt2d(*a), gp_Dir2d(*(b-a)))
        edges.append(BRepBuilderAPI_MakeEdge(line, g, 0., np.linalg.norm(b-a)).Edge())
    BRep_Builder().UpdateVertex(TopExp.LastVertex_s(edges[1]), .06)
    BRep_Builder().UpdateVertex(TopExp.FirstVertex_s(edges[2]), .06)
    face = BRepBuilderAPI_MakeFace(g, SU.wire_of(edges), True).Face()
    BRepLib.BuildCurves3d_s(face)
    assert BRepCheck_Analyzer(face).IsValid()
    stations = np.linspace(0, 1, 143)
    uv = np.column_stack([np.repeat(stations, 143), np.tile(stations, 143)])
    with patch.object(C, "_inside", wraps=C._inside) as query:
        actual = C._spline_inside(face, uv, stations, stations)
    assert len(query.call_args.args[1]) == len(uv)
    np.testing.assert_array_equal(actual, C._inside(face, uv))


def test_a_trimmed_face_is_graded_on_what_it_keeps():
    # the rippled surface again, but the face keeps only a strip a sixth of a wave wide: what was cut
    # away is not the face's to answer for (rectangles under star-point caps are trimmed like this)
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    xs = np.linspace(0, 1, 40)
    P = np.array([[[x, y, 0.03 * np.sin(3 * np.pi * x)] for y in np.linspace(0, 1, 6)] for x in xs])
    g = SU.Surface(P).geom
    u0, u1, v0, v1 = g.Bounds()
    strip = BRepBuilderAPI_MakeFace(g, u0, u0 + (u1 - u0) / 9, v0, v1, 1e-7).Face()
    m = C.face_metrics(strip, 24, size=1.5)[0]
    assert not m["wiggle"] and m["extrema"] == 0, m
    mask = np.array([1, 0, 1, 1, 1, 0, 1, 1], bool)
    assert [idx.tolist() for idx, loop in C._stretches(mask, False)] == [[0], [2, 3, 4], [6, 7]]
    assert [idx.tolist() for idx, loop in C._stretches(mask, True)] == [[2, 3, 4], [6, 0]]


def _notched_face(g):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    path = [(0, 0), (1, 0), (1, .5), (.5, .5), (.5, 1), (0, 1), (0, 0)]
    wire = SU.wire_of(SU._edge_on(g, np.linspace(a, b, 4), False) for a, b in zip(path, path[1:]))
    return BRepBuilderAPI_MakeFace(g, wire, True).Face()


def test_trimmed_comb_skips_only_exterior_samples():
    from OCP.Precision import Precision

    # One retained chord on a plane. Neither a collapsed corner nor a
    # large exterior speed can affect the median on that chord.
    u = np.tile([1., 0., 0.], (9, 1))
    v = np.tile([0., 1., 0.], (9, 1))
    u[0] = 0.
    v[-1] *= 10.
    keep = np.repeat([False, True, False], 3)
    zero = np.zeros_like(u)
    rates = np.empty(9), np.empty(9)
    args = (u, v, zero, zero, 1., 1., Precision.Confusion_s()**2, C.SINGULAR,
            (zero, zero, zero, *rates))
    assert C._regular_comb_grid(*args) is None
    combs = C._regular_comb_grid(*args, inside=keep)
    for (speed, k), dk in zip(combs, rates):
        for x, expected in ((speed, 1.), (k, 0.), (dk, 0.)):
            assert np.all(x[keep] == expected) and np.isnan(x[~keep]).all()
    for i in (0, -1):
        keep[i] = True
        assert C._regular_comb_grid(*args, inside=keep) is None
        keep[i] = False


def test_trimmed_rate_peak_and_energy_exclude_the_leading_corner():
    from unittest.mock import patch

    # On z = y³ the peak rate at y = 0 survives at just one grid site.
    # The cut also removes nearly half the terms from the mean square.
    panel = _graph(lambda x, y: y**3, 0, 1, 0, 1)
    panel.sample_uv = np.array([[1., 0.], [1., 1.], [0., 1.]])
    face = SU.trim_panel(panel, np.array([[0, 1, 2]]))
    with patch.object(C, "_regular_comb_grid", None):
        expected, = C.face_metrics(face, grid=17, size=2.)
    with patch.object(np, "nanmean", wraps=np.nanmean) as mean:
        actual, = C.face_metrics(face, grid=17, size=2.)
    assert actual == expected and actual["point"] == [1., 0., 0.]
    if hasattr(C._regular_comb_grid, "py_func") and np.geterr()["under"] == "ignore":
        mean.assert_not_called()


def test_trimmed_comb_callbacks_keep_the_full_tangent_grid():
    face = _notched_face(_graph(lambda x, y: .02*x**3, 0, 1, 0, 1).geom)

    def flat(points, tangents):
        assert points.shape == tangents.shape == (17**2, 3)
        np.testing.assert_allclose(np.linalg.norm(tangents, axis=1), 1.)
        return np.zeros(len(points))

    baseline, = C.face_metrics(face, grid=17, size=2.)
    for name in ("form", "reference"):
        actual, = C.face_metrics(face, grid=17, size=2., **{name: flat})
        for key in ("kmax", "rate", "cvEnergy", "combSections"):
            assert actual[key] == baseline[key]


def test_reference_noise_keeps_the_station_minimum_on_every_face():
    # A 10 mm reference wave over the right plane vanishes at each
    # of 12 stations. The requested eight steps per wave resolve it.
    shape = _shell([_graph(lambda x, y: 0., x0, x0 + 110, 0, 10).face() for x0 in (0, 110)])
    k = 2 * np.pi / 10

    def phase(points):
        return k * np.maximum(points[:, 0] - 110, 0.)

    def reference(points, tangents):
        a = phase(points)
        slope = .01 * k * (1 - np.cos(a)) * np.sin(a)
        second = .01 * k**2 * (np.cos(a) - np.cos(2*a))
        return second * tangents[:, 0]**2 / (1 + slope**2)**1.5

    reference.noise = .001
    for offsets in (False, True):
        if offsets:
            reference.offset = lambda points: -.005 * (1 - np.cos(phase(points)))**2
        result = C.check(shape, reference=reference, refine_grid=89, detail=True)
        flat, wave = sorted(result["faceMetrics"], key=lambda m: m["ripple"]["deg"])
        assert flat["grid"] == wave["grid"] == 89
        assert not flat["wiggle"] and wave["wiggle"]
        assert wave["ripple"]["deg"] > C.KINK_DEG
        assert result["class"] == "none"


def test_mesh_comb_samples_once_per_face_grid():
    from unittest.mock import patch

    # A subclass follows the ordinary callback path, looking up the
    # triangles independently for each direction and each offset.
    class Separate(C.MeshForm):
        pass

    data = _graph_mesh(lambda x: .02*np.sin(4*np.pi*x), n=41)
    mesh, separate = C.MeshForm(*data), Separate(*data)
    face = _notched_face(_graph(lambda x, y: .02*x**3 - .01*x*y, 0, 1, 0, 1).geom)
    for name, reads in (("form", 2), ("reference", 4)):
        for grid, size in ((17, 2.), (23, None)):
            with patch.object(separate, "_nearest", wraps=separate._nearest) as lookup:
                expected = C._comb_metrics(face, grid, [face], size=size, **{name: separate})
                assert lookup.call_count == reads
            with patch.object(mesh, "_nearest", wraps=mesh._nearest) as lookup:
                actual = C._comb_metrics(face, grid, [face], size=size, **{name: mesh})
                assert lookup.call_count == 1
                assert lookup.call_args.args[0].shape == (grid**2, 3)
            assert actual == expected

    # A caller can supply its own offset even on a stock mesh.
    with patch.object(mesh, "offset", wraps=mesh.offset) as offset:
        C.face_metrics(face, grid=17, size=2., reference=mesh)
        assert offset.call_count == 2


def test_mirrored_mesh_comb_samples_each_side_once():
    from unittest.mock import patch

    class Separate(C.MirrorForm):
        pass

    face = _notched_face(_graph(lambda x, y: .02*x**3 - .01*x*y, 0, 1, 0, 1).geom)
    mesh = C.MeshForm(*_graph_mesh(lambda x: .02*np.sin(4*np.pi*x), n=41))
    plane = ([.47, .5, 0.], [1., 1., 0.])
    mirror = C.MirrorForm(mesh, *plane, noise=.001)
    separate = Separate(mesh, *plane, noise=.001)
    for name, reads in (("form", 4), ("reference", 8)):
        with patch.object(mesh, "_nearest", wraps=mesh._nearest) as lookup:
            expected = C.face_metrics(face, grid=17, size=2., **{name: separate})
            assert lookup.call_count == reads
            lookup.reset_mock()
            assert C.face_metrics(face, grid=17, size=2., **{name: mirror}) == expected
            assert lookup.call_count == 2
            left, right = (call.args[0] for call in lookup.call_args_list)
            np.testing.assert_array_equal(right, mirror._flip(left, mirror.p))

    # Instance overrides at either level still see both comb directions.
    for obj, calls in ((mirror, 2), (mesh, 4)):
        with patch.object(obj, "offset", wraps=obj.offset) as offset:
            C.face_metrics(face, grid=17, size=2., reference=mirror)
            assert offset.call_count == calls
    with patch.object(mirror, "_flip", wraps=mirror._flip) as flip:
        C.face_metrics(face, grid=17, size=2., reference=mirror)
        assert flip.call_count == 6  # point, tangent and offset point per direction


def test_reference_steps_on_a_cubic_with_known_arclength():
    # The speed of (t, t², 2t³/3) is 1 + 2t². The midpoint
    # contribution matters even though both end speeds are exact.
    t = np.array([0., .1, .4, .5, 1.])
    p = np.column_stack((t, t**2, 2*t**3/3))
    d = np.column_stack((np.ones_like(t), 2*t, 2*t**2))
    speed = 1 + 2*t**2
    expected = np.diff(t + 2*t**3/3)
    for step in (1, -1):
        points = p[None, ::step]
        tangents = step * d[None, ::step]
        lengths, = C._reference_steps(points, tangents, speed[None, ::step], step*t[::step])
        np.testing.assert_allclose(lengths[:-1], expected[::step], rtol=1e-14, atol=0.)


def test_reference_steps_match_numpy_in_both_grid_directions():
    # Unequal axis counts and pitches expose a transposed weight or endpoint.
    rng = np.random.default_rng(42)
    p, d = rng.normal(size=(2, 7, 11, 3))
    speed = np.sqrt(C._dot(d, d))
    for axis in (0, 1):
        x, v, s = (a.swapaxes(axis, 1) for a in (p, d, speed))
        t = np.linspace(0., 1., x.shape[1])**2
        with np.errstate(all="raise"):
            expected = C._reference_steps(x, v, s, t)
        lengths = C._reference_steps(x, v, s, t)
        np.testing.assert_array_equal(lengths, expected)
        assert np.all(lengths[:, -1] == 0.)

    p[0, 0, 0] = 1e200
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        C._reference_steps(p, d, speed, np.arange(p.shape[1]))


def test_reference_ripple_ignores_parameter_speed_on_a_tilted_plane():
    # The signed offset is linear in distance. Measuring each interval
    # at its first speed alone gives 1.09° one way and 0.79° in reverse.
    net = np.array([[[x, y, 0.] for y in np.linspace(0., 40., 4)]
                    for x in (0., 6.25, 18.75, 100.)])

    def tilted(points, tangents):
        return np.zeros(len(points))

    tilted.offset = lambda p: .004*p[:, 0]
    for poles in (net, net[::-1]):
        for panel in (SU.Surface(poles, 2, 3), SU.Surface(poles.swapaxes(0, 1), 3, 2)):
            m, = C.face_metrics(panel.face(), size=110., reference=tilted)
            assert not m["singular"] and not m["wiggle"]
            assert m["ripple"]["deg"] < 1e-10


def test_open_ripple_batches_keep_each_arc_fit_and_crest():
    from unittest.mock import patch

    # A strided comb with a different arc coordinate on each row.
    rng = np.random.default_rng(234)
    rows = rng.normal(size=(31, 7)).T
    steps = rng.uniform(.5, 2., rows.shape)
    steps[:, -1] = np.nan   # no outgoing interval at the last station
    original = rows.copy()
    for integrate in (False, True):
        expected = []
        for row, ds in zip(rows, steps[:, :-1]):
            s = np.r_[0., np.cumsum(ds)]
            A = np.column_stack((np.ones(len(s)), s, s*s))
            d = row
            if integrate:
                for _ in range(2):
                    d = np.r_[0., np.cumsum(.5*(d[1:] + d[:-1])*ds)]
            r = d - A @ np.linalg.lstsq(A, d, rcond=None)[0]
            crest = np.empty(1, np.intp)
            peak = C._ripple_peak(s, r, .1, 2., crest)
            expected.append((peak, crest[0] if peak[0] else None))
        for budget in (1, SU._BASIS_CACHE_MAX_ENTRY):
            with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", budget):
                actual = C._ripple_rows(rows, steps, np.zeros(len(rows), bool), .1, 2., integrate=integrate)
            for (peak, at), (want, index) in zip(actual, expected, strict=True):
                assert at == index
                np.testing.assert_allclose(peak, want)
            np.testing.assert_array_equal(rows, original)


def test_ripple_fit_keeps_numpy_rank_cutoff_on_short_arcs():
    # On this scale s² is below the nine-station singular value cutoff.
    # A linear fit leaves the central crest. Fitting all three terms erases it.
    d = np.arange(9.)**2 * 1e-11
    peak, at = C._ripple(None, np.full(8, 1e-8), offset=d, locate=True)
    assert at == 4 and peak[0] > np.radians(C.KINK_DEG)
    np.testing.assert_allclose(peak[1:], (20/3 * 1e-11, 152/15 * 1e-8))


def test_ripple_crossings_and_visibility_limits():
    # Orthogonal to 1, s, s² on unit steps. Only the three-sample crest
    # between 15/8 and 33/8 qualifies, despite the taller one-sample dips.
    off = np.array([3., -7., 1., 6., 1., -7., 3.])
    seg = np.ones(6)
    peak = C._ripple(None, seg, offset=off)
    np.testing.assert_allclose(peak, (16 * np.pi**2 / 3, 6., 4.5))
    # Two trapezoidal integrals give off + 26*s - 3, the same residual.
    dk = np.array([0., 64., -56., 36., -56., 64., 0.])
    np.testing.assert_allclose(C._ripple(dk, seg), peak)
    _, amp, L = peak
    assert C._ripple(None, seg, offset=off, floor=amp) == (0., 0., 0.)
    assert C._ripple(None, seg, offset=off, floor=np.nextafter(amp, 0.), shortest=L/2) == peak
    assert C._ripple(None, seg, offset=off, shortest=np.nextafter(L/2, np.inf)) == (0., 0., 0.)
    split = np.r_[off, np.nan, 2 * off]
    np.testing.assert_allclose(C._ripple(None, np.ones(14), offset=split), (2 * peak[0], 2 * amp, L))
    assert C._ripple(None, np.ones(14), offset=split, locate=True)[1] == 11
    split[3::8] = np.nan
    assert C._ripple(None, np.ones(14), offset=split) == (0., 0., 0.)
    assert C._ripple(None, np.ones(14), offset=split, locate=True)[1] is None


def test_wrapped_ripple_follows_the_original_nonuniform_steps():
    off = np.array([3., -7., 1., 6., 1., -7., 3.])
    ds = np.array([.9, 1.1, .8, 1.2, .85, 1.15])
    peak = C._ripple(None, ds, offset=off)
    assert peak[0] > 0
    # The first three intervals run up to the duplicate endpoint.
    # No length across the missing samples should enter the fit.
    wrapped = np.r_[off[3:], np.nan, np.nan, off[:4]]
    steps = np.r_[ds[3:], np.nan, np.nan, np.nan, ds[:3]]
    assert C._ripple(None, steps, offset=wrapped) == (0., 0., 0.)
    assert C._ripple(None, steps, offset=wrapped, closed=True) == peak
    wrapped[0] = wrapped[-1] = np.nan
    assert C._ripple(None, steps, offset=wrapped, closed=True) == (0., 0., 0.)


def test_closed_ripple_follows_the_crest_through_every_seam():
    # Trapezoidal primitives of dk, each centred on the ring, are
    # [0,-10,4,-2,0,2,-4,10] and off. Crossings flank site 0 at ±4/3.
    dk = np.array([-40., 20., 8., -20., 24., -20., 8., 20.])
    off = np.array([6., 1., -2., -1., -2., -1., -2., 1.])
    for seam in range(8):
        def lap(x):
            a = np.roll(x, seam)
            return np.append(a, a[0])
        for d, o in ((lap(dk + 2.), None), (None, lap(off + 3.))):
            peak, at = C._ripple(d, np.ones(8), offset=o, closed=True, locate=True)
            np.testing.assert_allclose(peak, (4*np.pi**2*6/(16/3), 6., 16/3))
            assert at == seam

    # The smallest usable ring still has three sites on its positive arc.
    row = .002*np.array([1., 2., 1., -4., 1.])
    peak, at = C._ripple(None, np.ones(4), offset=row, closed=True, locate=True)
    np.testing.assert_allclose(peak, (4*np.pi**2*.004/4.8, .004, 4.8))
    assert at == 1

    # Unequal intervals, a zero at each crossing and no extra sample
    # at the seam. Equal positive and negative areas on the two arcs.
    row = np.array([2., 1., 0., -1., -2., -1., 0., 1., 2.])
    ds = np.array([1., 2., 1., 1., 1., 2., 1., 1.])

    def read(**kw):
        return C._ripple(None, ds, offset=row, closed=True, **kw)

    assert read(shortest=5.)[1:] == (2., 10.)
    assert read(shortest=np.nextafter(5., np.inf)) == read(floor=2.) == (0., 0., 0.)
    assert C._ripple(np.full(9, 0.1), ds, closed=True, locate=True) == ((0., 0., 0.), None)


def test_closed_reference_ripple_on_a_reopened_cylinder():
    import tempfile
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_CylindricalSurface
    from OCP.gp import gp_Ax3

    h = np.pi / 4
    g = Geom_CylindricalSurface(gp_Ax3(), 1/h)

    def profile(points, values):
        x, y, z = points.T
        i = np.rint(np.abs(np.arctan2(y, x))/h).astype(int)
        return .001*(1-z*z) * np.take(values, i)

    def reference(points, tangents):
        return (h + profile(points, [-40, 20, 8, -20, 24])) * (1 - tangents[:, 2]**2)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ring.step")
        SU.write_step(BRepBuilderAPI_MakeFace(g, 0., 2*np.pi, -1., 1., 1e-7).Face(), path)
        for direct in (False, True):
            if direct:
                reference.offset = lambda p: profile(p, [6, 1, -2, -1, -2])
            report = C.check_file(path, grid=9, reference=reference, detail=True)
            m, = report["faceMetrics"]
            r = m["ripple"]
            np.testing.assert_allclose([r["um"], r["mm"], r["deg"]], [6., 16/3, np.degrees(.0045*np.pi**2)])
            assert m["simple"] and m["wiggle"] and not report["pass"]
            assert r["closed"] and r["axis"] == "u" and r["point"] == [1.27, 0., 0.]
            assert report["worst"]["wiggle"]["point"] == r["point"]


def test_reference_ripple_on_a_trimmed_cylinder_across_the_step_seam():
    import tempfile
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_CylindricalSurface
    from OCP.gp import gp_Ax3

    # Unit arc steps. The hole leaves sites 9,10,11,0,1,2,3 on each
    # interior ring. Each half alone is too short to see the crest.
    h = np.pi / 6
    g = Geom_CylindricalSurface(gp_Ax3(), 1/h)
    maker = BRepBuilderAPI_MakeFace(g, 0., 2*np.pi, -1., 1., 1e-7)
    hole = [(3.5*h, -.9), (3.5*h, .9), (8.5*h, .9), (8.5*h, -.9), (3.5*h, -.9)]
    maker.Add(SU.wire_of(SU._edge_on(g, np.linspace(a, b, 4), False) for a, b in zip(hole, hole[1:])))

    # The two profiles from test_ripple_crossings_and_visibility_limits,
    # scaled to microns and tapered quadratically to zero on the rims.
    def profile(points, values):
        x, y, z = points.T
        i = np.rint(np.abs(np.arctan2(y, x))/h).astype(int)
        return .001*(1-z*z) * np.take(values, i)

    def reference(points, tangents):
        return (h + profile(points, [36, -56, 64, 0, 0, 0, 0])) * (1 - tangents[:, 2]**2)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "tube.step")
        SU.write_step(maker.Face(), path)
        for direct in (False, True):
            if direct:
                reference.offset = lambda p: profile(p, [6, 1, -7, 3, 0, 0, 0])
            report = C.check_file(path, grid=13, reference=reference, detail=True)
            m, = report["faceMetrics"]
            r = m["ripple"]
            np.testing.assert_allclose([r["um"], r["mm"], r["deg"]], [6., 4.5, np.degrees(.016*np.pi**2/3)])
            assert m["simple"] and m["wiggle"] and not report["pass"], m
            assert r["axis"] == "u" and not r["closed"] and r["point"] == [1.91, 0., 0.]
            failure, = report["failures"]
            assert failure == dict(report["worst"]["wiggle"], metric="wiggle")
            assert failure["point"] == r["point"] and failure["value"] == r["deg"]
            assert failure["unit"] == "deg" and failure["limit"] == C.KINK_DEG


def test_reference_ripple_ranks_the_visible_crest_before_limiting_the_sheet():
    from unittest.mock import patch

    # Two planes with no curvature extrema. The V profile has a 6 um
    # crest at x=3 and a 12 um crest at x=9, both at y=3.
    shape = _shell([_graph(lambda x, y: 0., x, x+6, 0, 6).face() for x in (0, 6)])

    def reference(points, tangents):
        return np.zeros(len(points))

    def offset(points):
        x, y, _ = points.T
        width = np.where(x < 6, 1 - ((x-3)/3)**2, 2 * (1 - ((x-9)/3)**2))
        return .001 * width * np.take([3., -7., 1., 6., 1., -7., 3.], np.rint(y).astype(int))

    reference.offset = offset
    report = C.check(shape, grid=7, reference=reference, limit=1)
    assert report["counts"]["wiggleFaces"] == 2
    failure, = report["failures"]
    assert failure == dict(report["worst"]["wiggle"], metric="wiggle")
    assert failure["axis"] == "v" and failure["point"] == [9., 3., 0.]
    np.testing.assert_allclose([failure["amplitudeUm"], failure["wavelengthMm"]], [12., 4.5])
    with patch.object(Q, "_closeups") as draw:
        C.failure_sheet(shape, report, "sheet.png")
        _, items, titles, *_ = draw.call_args.args
        assert items[0]["centre"] == failure["point"] and "V ripple" in titles[0]


def test_ripple_keeps_the_first_tied_half_wave():
    # The zero sample doesn't split the first crest. At s = 3 the
    # amplitude and wavelength both double, leaving the turn unchanged.
    s = np.array([0., 1., 2., 5., 6., 9.])
    r = np.array([1., 0., 1., -2., -2., -2.])
    assert C._ripple_peak(s, r, 0., 0.)[1:] == (1., 6.)
    assert C._ripple_peak(s[-1] - s[::-1], r[::-1], 0., 0.)[1:] == (2., 12.)
    crest = np.empty(1, np.intp)
    C._ripple_peak(s, r, 0., 0., crest)
    assert crest[0] == 0


def test_ripple_reuses_the_directional_section_lengths():
    from unittest.mock import patch

    face = _notched_face(_graph(lambda x, y: .2*x**3 - .1*x*y**2, 0, 1, 0, 1).geom)

    def flat(points, tangents):
        return np.zeros(len(points))

    for direct in (False, True):
        if direct:
            flat.offset = lambda points: points[:, 2]
        with patch.object(C, "_comb_sections", wraps=C._comb_sections) as walks, \
                patch.object(C, "_ripple", wraps=C._ripple) as ripples:
            C.face_metrics(face, grid=17, size=2., form=flat, reference=flat)
        assert walks.call_count == 6 and ripples.call_count == 34
        for axis in (0, 1):
            lengths = walks.call_args_list[3*axis].args[1]
            assert np.ptp(lengths) > 0
            for walk in walks.call_args_list[3*axis+1:3*axis+3]:
                assert walk.args[1] is lengths
            for r, call in enumerate(ripples.call_args_list[17*axis:17*(axis+1)]):
                assert ("offset" in call.kwargs) == direct
                assert np.shares_memory(call.args[1], lengths)
                np.testing.assert_array_equal(call.args[1], lengths[r])


def test_trimmed_comb_checks_speeds_across_empty_strips():
    from unittest.mock import patch

    # x = .1u + .9u². Each three-row strip is regular on its own.
    x, y = np.meshgrid([0., .05, 1.], [0., 1.], indexing="ij")
    e = C._BSplineFace.from_surface(SU.Surface(np.stack((x, y, .05*x*y), axis=-1), 2, 1))
    t = np.linspace(0., 1., 17)
    keep = np.ones((len(t), len(t)), bool)
    keep[6:9] = False
    budget = 3 * len(t) * 8 * 3 * e.A.itemsize
    with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", budget):
        # The empty middle strip must not hide the .1 to 1.9 range.
        assert C._strip_report(e, t, t, .001, .1, inside=keep.ravel()) is None
        keep[:6] = False
        assert C._strip_report(e, t, t, .001, .1, inside=keep.ravel()) is not None


def test_trimmed_comb_fast_path_matches_directional_checks():
    from unittest.mock import patch

    # Extend the spline steeply beyond both cuts. Full-grid speed
    # bounds fail, but the retained patch and its derivatives are regular.
    panel = _graph(lambda x, y: .1*x*x*y - .04*y**3, 0, 1, 0, 1).insert_knots(u=[.5], v=[.5])
    poles = panel.poles.copy()
    poles[-1, -1, 2] += 20.
    face = _notched_face(panel.with_poles(poles).geom)
    for grid, size in ((17, None), (17, 2.), (143, 2.)):
        with patch.object(C, "_regular_comb_grid", None):
            expected = C._comb_metrics(face, grid, [face], size=size)
        with patch.object(C, "_comb_frame", wraps=C._comb_frame) as frame:
            actual = C._comb_metrics(face, grid, [face], size=size)
        assert actual == expected and not actual[0]["singular"]
        if hasattr(C._regular_comb_grid, "py_func") and np.geterr()["under"] == "ignore":
            frame.assert_not_called()


def test_notch_discards_curvature_and_rate_outside_the_face():
    # z = (2u-1)_+^p (2v-1)_+^p / 4. The entire L is flat, even
    # though the missing corner has a jump in derivative p on each cut.
    for p in (2, 3):
        t = SU._greville(p + 2, p)
        net = np.array([[[x, y, 0.] for y in t] for x in t])
        net[-1, -1, 2] = .25
        face = _notched_face(SU.Surface(net, p, p).geom)
        for grid in (9, 257):
            m, = C.face_metrics(face, grid, size=1.)
            assert m["kmax"] == m["rate"] == m["cvEnergy"] == 0


def test_notch_preserves_the_knot_limit_along_the_cut():
    # z = (u-.75)_+^2 (2v)^3. At (.75,.5) the trim ends the V section
    # but the U section continues. Its right curvature there is exactly 2.
    # Adding a simple V knot must not switch U to the flat left side.
    net = np.array([[[x, y, .5 if x == y == 1 else 0.] for y in np.linspace(0, 1, 4)]
                    for x in [0., .375, .875, 1.]])
    g = SU.Surface(net, 2, 3, uknots=[0, 0, 0, .75, 1, 1, 1]).geom
    g.InsertVKnot(.5, 1, 1e-10)
    for _ in range(2):
        m, = C.face_metrics(_notched_face(g), grid=9, size=1.)
        np.testing.assert_allclose(m["kmax"], 2.)
        g.ExchangeUV()


def test_notch_extension_cannot_hide_a_curvature_turn():
    from scipy.interpolate import BSpline
    # z = f(u) (2v-1)_+^3. On v=1 the sign of the normal curvature
    # follows f'', with three turns through the last retained station.
    # Changing f'' just beyond the cut leaves the entire face unchanged.
    for extension in (0., 2.):
        f = BSpline([0, 0, .125, .25, .375, .5, .5, 1, 1],
                    [0, 1, -1, 1, 0, extension, extension], 1).antiderivative(2)
        u = [f.t[i+1:i+4].mean() for i in range(len(f.t)-4)]
        net = np.array([[[x, y, z if y == 1 else 0.] for y in SU._greville(5, 3)]
                        for x, z in zip(u, f.c)])
        for surface in (SU.Surface(net, uknots=f.t), SU.Surface(net.transpose(1, 0, 2), vknots=f.t)):
            face = _notched_face(surface.geom)
            report = C.check(face, target="A+", grid=9, detail=True)
            screen, = C._comb_metrics(face, 9, [face])
            assert screen["extrema"] == report["faceMetrics"][0]["extrema"] == 3
            assert screen["wiggle"] and not report["pass"]


def test_isolated_hits_on_a_diagonal_trim_are_not_a_comb():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    g = _graph(lambda u, v: 0., 0, 10, 0, 10).geom
    path = [(0, 0), (.04, 0), (1, .96), (1, 1), (.96, 1), (0, .04), (0, 0)]
    wire = SU.wire_of(SU._edge_on(g, np.linspace(a, b, 4), False) for a, b in zip(path, path[1:]))
    face = BRepBuilderAPI_MakeFace(g, wire, True).Face()
    m, = C.face_metrics(face)
    assert m["combSections"] == {"u": 0, "v": 0}
    with np.testing.assert_raises_regex(ValueError, "No measurable u/v comb on face 0"):
        C.check(face, grid=12)
    # Left to choose, the check reads such a face again with more stations.
    default, = C.check(face, detail=True)["faceMetrics"]
    assert min(default["combSections"].values()) > 0 and default["grid"] > 12
    assert C.check(face, faces=False)["pass"]
    refined = C.check(face, grid=12, refine_grid=36, detail=True)
    assert refined["pass"] and min(refined["faceMetrics"][0]["combSections"].values()) > 0


def test_ripple_on_the_shorter_arm_of_a_notched_face():
    # The bridge across the bottom of the U is flat. Only its narrow
    # right arm ripples, so grading just the longest run misses the defect.
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    xs = np.linspace(0, 1, 80)
    height = np.where(xs > 0.7, 0.01 * np.sin(12 * np.pi * (xs - 0.7)), 0.)
    poles = np.array([[[x, y, h * y ** 3] for y in np.linspace(0, 1, 4)] for x, h in zip(xs, height)])
    g = SU.Surface(poles).geom
    path = [(0, 0), (1, 0), (1, 1), (0.68, 1), (0.68, 0.01), (0.5, 0.01), (0.5, 1), (0, 1), (0, 0)]
    wire = SU.wire_of(SU._edge_on(g, np.linspace(a, b, 4), False) for a, b in zip(path, path[1:]))
    face = BRepBuilderAPI_MakeFace(g, wire, True).Face()
    assert not C._uv_rectangle(face, 0., 1., 0., 1.)
    m, = C.face_metrics(face, grid=48, size=1.5)
    assert m["wiggle"] and m["turn"][0] > 0.68 and m["turn"][1] > 0.01, m

    # The default density comes from the knots and finds the ripple. A
    # fixed 12 misses it, so there a finer comb must veto the pass and
    # locate it exactly as an independent inspection would.
    from unittest.mock import patch
    # Neither the curvature walk nor its energy can bridge the notch.
    screen = C._comb_metrics(face, 48, [face])
    assert screen[0]["combSections"]["u"] > 48 and screen[0]["wiggle"]
    with patch.object(C, "_regular_comb_grid", None):
        assert C._comb_metrics(face, 48, [face]) == screen
        assert C.face_metrics(face, grid=48, size=1.5) == [m]
    assert C.check(face)["counts"]["fail"]["wiggle"] == 1
    assert C.check(face, grid=12)["pass"]
    dense = C.check(face, grid=36, detail=True)
    assert not dense["pass"]
    with patch.object(C, "edge_metrics", wraps=C.edge_metrics) as edges:
        refined = C.check(face, grid=12, refine_grid=36, detail=True)
        edges.assert_called_once()
    dense.pop("seconds")
    refined.pop("seconds")
    assert refined == dense
    # A failure on the first grid stands even if a later grid differs.
    first = C.check(face, grid=36, refine_grid=48)
    assert first["worst"] == dense["worst"]


def _tube(section, phase=0.0, n=64, length=30.0):
    """A periodic bicubic tube along z, its poles round section(theta) -> (k, 2), the seam at theta = phase."""
    th = phase + np.linspace(0, 2 * np.pi, n, endpoint=False)
    P = np.array([[[x, y, z] for z in np.linspace(0, length, 4)] for x, y in section(th)])
    return SU.Surface(P, uperiodic=True).face()


def _ellipse(a, b, bump=0.0, lobes=0):
    return lambda t: np.column_stack([a * np.cos(t), b * np.sin(t)]) * (1.0 + bump * np.sin(lobes * t))[:, None]


def test_comb_closure_checks_tangents_only_when_endpoints_can_meet():
    from unittest.mock import patch

    points = np.zeros((3, 4, 3))
    points[:, -1, 0] = [.01, 0., .02]
    tangents = np.zeros_like(points)
    tangents[:, :, 0] = 1.
    tangents[1, -1, 0] = -1.
    # One meeting right at the gap limit, one reversed, one too far.
    np.testing.assert_array_equal(C._closed(points, tangents, .01, .1), [True, False, False])
    with patch.object(np, "cross", wraps=np.cross) as cross:
        assert not C._closed(points[2:], tangents[2:], .01, .1).any()
        cross.assert_not_called()


def test_candidate_comb_checks_use_the_full_closure_decision():
    from unittest.mock import patch

    for shape, needs_size in [(_graph(lambda x, y: x*y, 0, 10, 0, 3), False),
                              (_graph(lambda x, y: 0, 0, .005, 0, 3), True),
                              (_tube(_ellipse(12, 6)), True), (_tube(_ellipse(12, 6, .4, 6)), True)]:
        faces = C._topology(shape)[0]
        full, = C.face_metrics(shape, grid=36)
        with patch.object(C, "part_size", wraps=C.part_size) as measure:
            checks, = C._comb_metrics(shape, 36, faces)
        assert measure.call_count == int(needs_size)
        assert checks == {key: full[key] for key in ("wiggle", "singular", "combSections", "closed", "extrema")}


def test_a_closed_section_is_allowed_the_four_extrema_closure_forces():
    """A closed curve that is not a circle has four curvature extrema (four-vertex theorem): a 2:1
    elliptic tube passes wherever its seam is, as a circular one does; a ripple of six lobes, 2 % of
    the radius, round the same ellipse adds pairs of extrema and fails."""
    for ph in (0.0, np.pi / 4):                            # seam on the sharpest point, and between extrema
        m = C.face_metrics(_tube(_ellipse(12, 6), ph))[0]
        assert m["closed"] and m["extrema"] == 4 and m["extremaLimit"] == 4 and not m["wiggle"], m
    c = C.face_metrics(_tube(_ellipse(10, 10)))[0]
    assert c["extrema"] == 0 and not c["wiggle"], c
    rip = _tube(_ellipse(12, 6, 0.02, 6))
    r = C.face_metrics(rip, 24)[0]                          # 23 samples round: six lobes resolved
    assert r["closed"] and r["extrema"] >= 6 and r["wiggle"], r
    assert C.check(_tube(_ellipse(12, 6)))["pass"]
    w = C.check(rip, grid=24)["worst"]["wiggle"]
    assert w["value"] >= 6 and w["limit"] == 4 and w["closed"], w
    # a closed iso-curve with a cut-out is the stretch left, read across the seam
    (idx, loop), = C._stretches(np.array([1, 1, 0, 1, 1, 1, 1], bool), True)
    assert idx.tolist() == [3, 4, 5, 0, 1] and not loop
    (idx, loop), = C._stretches(np.ones(7, bool), True)
    assert idx.tolist() == [0, 1, 2, 3, 4, 5] and loop


def test_g3_matches_a_numeric_plane_section():
    rng = np.random.default_rng(3)
    P = np.array([[[i / 3, j / 3, 0.3 * rng.normal()] for j in range(4)] for i in range(4)])
    sf = C._BSplineFace(SU.Surface(P).geom)
    D = sf.derivs(np.array([[0.4, 0.5]]))
    n = C._unit(np.cross(D[(1, 0)], D[(0, 1)]))
    T = np.array([[0.6, 0.3, 0.0]])
    L = C.local(D, n, T)
    p0, d, Tt = D[(0, 0)][0], L["d"][0], L["T"][0]

    def S(uv):
        return sf.derivs(np.array([uv]))[(0, 0)][0]

    def sect(s):
        uv = np.array([0.4, 0.5])
        for _ in range(30):
            x = S(uv)
            J = sf.derivs(uv[None])
            Jm = np.array([[J[(1, 0)][0] @ Tt, J[(0, 1)][0] @ Tt], [J[(1, 0)][0] @ d, J[(0, 1)][0] @ d]])
            uv = uv - np.linalg.solve(Jm, [(x - p0) @ Tt, (x - p0) @ d - s])
        return S(uv)

    h = 0.01

    def kappa(s):
        c0, cp, cm = sect(s), sect(s + h), sect(s - h)
        c1, c2 = (cp - cm) / (2 * h), (cp - 2 * c0 + cm) / h ** 2
        return np.cross(c1, c2) @ Tt / np.linalg.norm(c1) ** 3

    ks = [kappa(s) for s in (-2 * h, -h, 0, h, 2 * h)]
    assert abs(ks[2] - L["dd"][0]) < 1e-3 * max(1, abs(ks[2])), (ks[2], L["dd"][0])
    dk = (-ks[4] + 8 * ks[3] - 8 * ks[1] + ks[0]) / (12 * h)
    assert abs(dk - L["k3"][0]) < 1e-3 * abs(dk), (dk, L["k3"][0])


def test_native_plane_and_cylinder_derivatives_match_occ():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf
    tr = gp_Trsf()
    tr.SetRotation(gp_Ax1(gp_Pnt(10, -2, 5), gp_Dir(2, 3, 7)), 1.2)
    shape = BRepBuilderAPI_Transform(BRepPrimAPI_MakeCylinder(3, 7).Shape(), tr, False).Shape()
    faces = C._topology(shape)[0]
    assert len(faces) == 3
    for f in faces:
        fast, original = C._face_eval(f), C._AdaptorFace(f)
        assert isinstance(fast, C._ElementaryFace)
        uv = np.random.default_rng(0).uniform([original.umin, original.vmin],
                                              [original.umax, original.vmax], (71, 2))
        for order in range(4):
            a, b = fast.derivs(uv, order=order), original.derivs(uv, order=order)
            assert a.keys() == b.keys()
            for key in a:
                np.testing.assert_allclose(a[key], b[key], rtol=1e-12, atol=1e-12)


def test_native_narrow_annulus_gets_real_interior_comb_sections():
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Pnt, gp_Dir
    outside = BRepPrimAPI_MakeCylinder(10., 2.).Shape()
    axis = gp_Ax2(gp_Pnt(0, 0, -1), gp_Dir(0, 0, 1))
    inside = BRepPrimAPI_MakeCylinder(axis, 9.95, 4.).Shape()
    tube = BRepAlgoAPI_Cut(outside, inside).Shape()
    for grid in (12, 36):
        report = C.check(tube, grid=grid, detail=True)
        assert report["pass"] and len(report["faceMetrics"]) == 4
        flat = [m for m in report["faceMetrics"] if not m["kmax"]]
        assert len(flat) == 2
        for m in flat:
            assert min(m["combSections"].values()) > 0 and not m["singular"]


def test_fast_path_equals_the_slow_path_and_is_faster():
    f = lambda x, y: 0.4 * x ** 3 + 0.5 * np.sin(2 * y)
    ps = [_graph(f, i / 3, (i + 1) / 3, j / 3, (j + 1) / 3) for i in range(3) for j in range(3)]
    sh = _shell(ps)
    fast, _ = Q.edge_continuity(sh, 10)
    slow, _ = Q.edge_continuity_slow(sh, 10)
    A = {r["edge"]: r for r in fast}
    assert len(fast) == len(slow) == 12
    for r in slow:
        for k, tol in (("G0", 1e-9), ("G1", 1e-5), ("G2", 1e-9)):      # the slow G1 is an arccos: good to 1e-6 deg
            assert abs(A[r["edge"]][k] - r[k]) < tol, (k, A[r["edge"]][k], r[k])
        assert A[r["edge"]]["faces"] == r["faces"]


def test_grade_names_the_place_and_excludes_creases():
    th = np.radians(5.0)
    a = _graph(lambda x, y: 0.0, -1, 0, 0, 1)
    b = _graph(lambda x, y: np.tan(th) * x, 0, 1, 0, 1)
    sh = _shell([a, b])
    rep = C.check(sh)
    assert not rep["pass"] and rep["class"] == "none"
    w = rep["worst"]["G1"]
    assert abs(w["value"] - 5.0) < 1e-6 and w["limit"] == 0.1 and len(w["faces"]) == 2 and len(w["point"]) == 3
    assert rep["failures"][0]["metric"] == "G1"
    # a 5 degree edge declared a crease is not judged
    ok = C.check(sh, creases=[w["edge"]])
    assert ok["pass"] and ok["counts"]["creases"] == 1 and ok["creases"] == [w["edge"]]
    assert C.check(sh, crease_deg=3.0)["pass"]
    # two faces of one cubic: Class A+
    f = lambda x, y: 0.3 * x ** 3 + 0.2 * x * y * y
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    g = _graph(f, 0, 1, 0, 1).geom
    sh2 = _shell([BRepBuilderAPI_MakeFace(g, 0.0, 0.5, 0.0, 1.0, 1e-7).Face(),
                  BRepBuilderAPI_MakeFace(g, 0.5, 1.0, 0.0, 1.0, 1e-7).Face()])
    r2 = C.check(sh2, "A+")
    assert r2["pass"] and r2["class"] == "A+", r2["worst"]


def test_failure_sheet_shows_comb_turns_and_disappearing_stripes():
    from unittest.mock import patch
    rip = _tube(_ellipse(12, 6, 0.02, 6))
    a = _graph(lambda x, y: 0.0, 0, 1, -1, 0)
    b = _graph(lambda x, y: (1 + x) * y ** 2, 0, 1, 0, 1)
    for shape, grid, label in [(rip, 24, "wiggle"), (_shell([a, b]), 12, "stripe jump")]:
        rep = C.check(shape, grid=grid)
        with patch.object(Q, "_closeups") as draw:
            assert C.failure_sheet(shape, rep, "sheet.png") == "sheet.png"
            _, items, titles, *_ = draw.call_args.args
            assert label in titles[0], titles
            assert items[0]["centre"] == rep["failures"][0]["point"]
            assert np.isclose(np.linalg.norm(items[0]["normal"]), 1)


TESTS = [test_same_cubic_split_in_two_is_zero_everywhere, test_tangent_angle_is_read_back,
         test_translated_planar_seam_keeps_its_flat_comb, test_nonfinite_seam_cannot_pass,
         test_singular_seam_cannot_pass,
         test_skew_parameters_preserve_section_curvature_and_rate, test_comb_kink_is_the_angle_between_both_slopes,
         test_normal_sections_share_tangents_across_directions,
         test_grid_unit_normals_write_only_the_selected_rectangle,
         test_edge_geometry_preserves_normal_orientation_speed_and_gap, test_edge_frame_defers_overflow_to_numpy,
         test_edge_peak_sites_keep_first_ties_and_diagnostic_order,
         test_seam_sections_match_numpy_on_reversed_skew_and_singular_frames,
         test_edge_derivatives_keep_face_order_and_trim_limits,
         test_dense_section_projections_match_individual_directions,
         test_fairing_section_terms_match_signed_rates_on_skew_charts,
         test_fairing_section_square_overflow_keeps_numpy_error_handling,
         test_split_at_a_knot_reads_each_faces_own_span, test_notch_at_a_knot_reads_the_local_side_of_the_join,
         test_tangent_break_between_regular_samples, test_join_peak_at_a_knot_between_well_sampled_spans,
         test_tangent_peak_at_a_simple_knot_between_well_sampled_spans,
         test_single_sample_near_a_knot_misses_the_tangent_peak,
         test_curvature_break_at_either_end_of_a_split_join,
         test_single_span_quintic_break_survives_knot_insertion,
         test_low_degree_single_span_end_curvature,
         test_end_curvature_at_a_transverse_step_trim,
         test_confirm_a_near_limit_jump_inside_the_join,
         test_predicted_end_crossing_needs_a_measured_break,
         test_confirm_a_stripe_peak_between_interior_samples,
         test_rational_interior_peak_follows_physical_chord_after_step,
         test_asymmetric_stripe_break_after_step,
         test_cubic_stripe_probe_stays_in_the_middle_gap,
         test_asymmetric_stripe_peak_beyond_a_quadratic_probe,
         test_cubic_stripe_prediction_needs_a_measured_break,
         test_chord_peak_uses_both_parameter_and_physical_spacing,
         test_interior_stripe_prediction_cannot_fail_a_flat_peak,
         test_native_plane_keeps_the_spline_end_check_after_step,
         test_rational_join_confirms_a_marginal_jump_inside_either_end,
         test_rational_end_overshoot_is_checked_on_the_surface,
         test_rational_end_prediction_needs_a_finite_positive_intercept,
         test_rational_speed_cannot_hide_a_terminal_curvature_break,
         test_rational_speed_can_hide_an_interior_curvature_break,
         test_turning_weight_probes_match_scalar_spline_on_clipped_pieces,
         test_interior_weight_peak_hides_a_break_despite_equal_end_weights,
         test_monotone_weights_can_hide_a_curvature_break,
         test_geometric_weights_need_a_bezier_span_for_the_shortcut,
         test_opposite_rational_speeds_hide_a_break_between_knots,
         test_degree_elevation_keeps_rational_curvature_peaks_after_step,
         test_elevated_weight_derivative_at_a_cut_next_to_a_knot,
         test_rational_speed_on_a_partial_interior_join,
         test_polynomial_transverse_speed_can_hide_a_curvature_break,
         test_trimmed_polynomial_join_keeps_only_the_retained_speed_peak,
         test_piecewise_polynomial_speed_at_a_double_knot_after_step,
         test_interior_polynomial_speed_minimum_after_step,
         test_transverse_rate_removes_shear_and_weight_derivatives,
         test_compressed_rows_keep_strict_limits_and_order_at_both_ends,
         test_projected_steps_keep_small_offsets_across_repeated_knots,
         test_projected_steps_prepare_once_per_span,
         test_compressed_mixed_derivatives_preserve_a_sheared_graph,
         test_compressed_join_preserves_a_smooth_parabolic_section,
         test_compressed_join_with_rotating_tangent_plane,
         test_slow_opposing_charts_resolve_both_sides_of_the_comb_limit,
         test_transverse_speed_minimum_after_an_initial_rise,
         test_transverse_speed_minimum_between_two_rises_after_step,
         test_two_speed_minima_on_one_step_join,
         test_two_speed_minima_in_one_sampling_interval_after_step,
         test_interior_rational_speed_minimum_after_step,
         test_transverse_weights_use_distinct_roots_for_the_same_spline,
         test_transverse_weights_keep_boundary_probes_and_distinguish_both_rows,
         test_transverse_weights_shift_the_peak_on_a_geometric_boundary,
         test_transverse_weights_shift_the_interior_curvature_peak,
         test_transverse_weights_can_hide_a_break_on_a_uniform_boundary,
         test_rational_interior_trim,
         test_trim_at_double_knot_uses_inward_weights,
         test_trim_basis_matches_knot_insertion,
         test_trim_basis_and_bezier_extraction_at_one_ulp_cuts,
         test_curvature_peak_just_inside_a_knot_on_a_widening_strip,
         test_join_span_bounded_by_knots_on_opposite_faces,
         test_join_preserves_individual_span_probes_at_roundoff,
         test_tangent_peaks_either_side_of_an_unsampled_span_midpoint,
         test_join_spans_resample_sparse_intervals_and_coincident_knots,
         test_panel_grade_resamples_a_join_that_passes_the_coarse_grid,
         test_smooth_quintic_spans_hidden_in_one_continuity_interval,
         test_nonlinear_pcurve_finds_a_quintic_break_inside_one_cn_interval,
         test_periodic_surface_keeps_axial_knot_probes_after_step,
         test_periodic_join_keeps_the_inward_tangent_at_a_shifted_knot,
         test_periodic_knot_neighbours_keep_their_own_span,
         test_periodic_slot_uses_the_retained_side_of_an_interior_knot,
         test_periodic_pcurve_reaches_shifted_knots_beyond_its_endpoints,
         test_pcurve_can_cross_a_knot_twice_on_a_trimmed_edge,
         test_pcurve_overlap_only_cuts_at_interior_ends,
         test_nonlinear_pcurve_crosses_short_spans_after_step,
         test_curvature_break_and_the_stripe_kink_formula, test_visible_stripe_turn_between_passing_jump_samples,
         test_stripe_visible_only_between_samples, test_partly_visible_stripe_peak_between_samples,
         test_affine_stripe_peak_with_uneven_edge_speed, test_affine_stripe_probes_stay_inside_the_samples,
         test_hidden_stripe_turn_off_the_curvature_peak, test_visibility_window_in_distance,
         test_terminal_curvature_switch_with_coincident_probes,
         test_stripe_peak_in_an_unsampled_end_gap, test_terminal_visibility_respects_the_open_edge,
         test_stripe_maximum_between_visibility_probes, test_stripe_light_terms_on_a_rotated_saddle,
         test_visibility_window_with_coincident_sites,
         test_visibility_peak_and_strongest_turn_in_same_gap, test_stripe_visibility_peak_on_one_side_of_a_join,
         test_hidden_stripe_probes_follow_mixed_curvature_in_distance,
         test_stripe_turn_across_visibility_transition, test_stripe_peak_between_visibility_crossings,
         test_visibility_probes_follow_rational_edge_speed, test_visibility_refinement_straddles_a_sampled_peak,
         test_visible_stripe_turn_near_either_end, test_narrow_stripe_turn_near_vertex,
         test_visibility_probe_needs_resolved_parameters, test_predicted_end_turn_cannot_fail_a_flat_peak,
         test_predicted_stripe_turn_needs_a_measured_angle, test_stripe_kink_closed_form_matches_a_sweep,
         test_stripe_kink_visibility_per_site, test_stripe_kink_skips_only_wholly_hidden_blocks,
         test_stripe_visibility_roots_keep_each_side_and_its_principal_axes,
         test_packed_stripe_products_keep_precision_and_limiting_direction,
         test_discarded_corner_cannot_change_stripe_scale_on_a_mixed_shell,
         test_rim_bisection_keeps_both_orders_at_the_workspace_limit,
         test_oblique_trim_resolves_edge_and_interior_extrema, test_oblique_trim_keeps_a_peak_in_a_partly_cut_span,
         test_stationary_mask_keeps_tolerance_ties_in_both_directions,
         test_oblique_trim_rejects_monotone_spans_before_building_a_grid,
         test_shell_skips_only_enclosed_oblique_trims,
         test_oblique_trim_keeps_a_stationary_knot_on_a_steep_graph, test_oblique_hole_excludes_the_stationary_point,
         test_oblique_trim_moves_a_stationary_point_across_a_slanted_edge,
         test_standalone_size_walks_each_oblique_wire_once, test_oblique_size_and_combs_share_the_wire_but_resample,
         test_trim_insertion_shares_layout_but_rechecks_poles_and_continuity,
         test_knot_trim_bounds_include_retained_interior_peaks_only, test_knot_trim_excludes_a_hole_but_defers_a_bowed_rim,
         test_rational_crop_keeps_a_compressed_peak_in_the_stripe_scale,
         test_compound_reuses_each_placed_trim_but_resamples_both_grids,
         test_nested_panel_compound_accumulates_locations_and_defers_mixed_shapes,
         test_rational_crops_on_one_carrier_use_their_own_intervals,
         test_nearly_rectangular_rational_crop_needs_a_spatial_bound,
         test_extended_trim_bounds_a_peak_beyond_the_pcurve_knots,
         test_rational_overhang_includes_a_refitted_cubic_past_its_last_knot,
         test_rational_overhang_needs_a_spatial_bound,
         test_rational_overhang_extends_only_the_terminal_polynomials,
         test_rational_overhang_bounds_each_side_separately,
         test_rational_overhang_recovers_a_peak_beyond_the_last_knot,
         test_rational_overhang_bounds_an_oscillating_rim,
         test_rational_overhang_excludes_an_unattained_outer_corner,
         test_rational_overhang_bounds_an_edge_peak_between_corners,
         test_rational_overhang_bounds_a_peak_above_the_inner_rectangle,
         test_rational_overhang_locates_a_peak_inside_an_oscillating_trim,
         test_rational_overhang_strip_ranges_match_closed_hulls,
         test_rational_overhang_prunes_strips_and_arcs_in_order,
         test_rational_overhang_compares_separated_edge_peaks,
         test_rational_overhang_retains_the_saddle_corner,
         test_sloping_rational_crop_keeps_the_stripe_failure_after_step,
         test_refitted_rational_crop_keeps_the_stripe_failure_after_step,
         test_wide_rational_crop_bounds_a_peak_between_trim_knots,
         test_rational_crop_bounds_a_clipped_corner_on_a_tilted_plane,
         test_rational_crop_keeps_a_second_peak_near_a_trimmed_corner,
         test_rational_crop_at_uv_tolerance_keeps_the_inset_test,
         test_rational_crop_constrains_kernel_sides_independently,
         test_rational_crop_excludes_the_missing_corner_from_kernel_bounds,
         test_rational_crop_keeps_attained_rim_height_within_kernel_tolerance,
         test_rational_crop_keeps_kernel_padding_local_in_a_shell,
         test_rational_crop_skips_enclosed_kernel_boxes_in_a_shell,
         test_rational_crop_rechecks_a_side_when_the_largest_hull_falls_short,
         test_rational_crop_certified_peaks_share_the_diagonal_budget,
         test_bezier_bisection_keeps_scaled_ties_and_child_order,
         test_rational_crop_compacts_children_without_losing_discarded_caps,
         test_rational_crop_hull_keeps_the_upper_bound_after_subdivision,
         test_rational_crop_encloses_the_diagonal_and_samples_the_curved_rim,
         test_reversed_step_crop_keeps_the_analytic_stripe_scale,
         test_extended_trim_needs_surface_support_and_a_spatial_bound,
         test_spline_trim_reuses_a_sizing_walk_within_the_grid_budget,
         test_spline_crop_insets_both_sides_at_a_tied_closing_gap,
         test_rational_crop_bounds_each_corner_gap_once,
         test_stripe_scale_uses_the_trimmed_panel, test_panel_box_resolves_interior_extrema_and_defers_trims,
         test_single_polynomial_span_keeps_competing_extrema_after_step,
         test_single_span_ridge_reduction_charges_transverse_drift,
         test_short_knot_spans_set_the_stripe_scale_at_a_distant_join,
         test_polynomial_crop_sets_the_stripe_scale_from_the_retained_peak,
         test_polynomial_crop_charges_trim_drift_in_spatial_units,
         test_trim_envelope_bounds_a_refitted_step_gap_without_closing_the_classifier,
         test_vertex_path_rejects_a_bow_between_coincident_trim_ends,
         test_oblique_trim_excludes_the_support_corner_after_step,
         test_short_rim_span_exposes_a_stripe_break_after_step,
         test_enclosed_endpoints_cannot_hide_a_short_rim_span,
         test_fallback_keeps_a_step_rim_past_the_support_in_the_stripe_scale,
         test_fallback_keeps_an_edge_peak_between_vertices_beside_a_resolved_trim,
         test_polynomial_overhang_keeps_a_short_span_in_the_stripe_scale,
         test_polynomial_overhang_checks_spatial_drift_even_at_full_uv_bounds,
         test_polynomial_overhang_accounts_for_growth_beyond_a_short_end_span,
         test_nearly_level_ridge_still_needs_both_directions,
         test_refined_shell_size_includes_extrema_in_both_local_frames,
         test_shell_grade_reads_each_spline_once_and_resamples_the_combs,
         test_bezier_extraction_captures_degree_five_terms_in_short_spans,
         test_plane_meets_cylinder_tangentially, test_sphere_patch_has_curvature_one_over_r_and_no_comb_wiggle,
         test_shared_comb_normals_match_each_direction_on_a_rational_patch,
         test_regular_comb_grid_matches_both_directions_on_a_skew_patch,
         test_regular_comb_rates_match_the_directional_frames,
         test_adaptive_comb_stations_keep_trim_ends_and_break_pitch_ties_in_order,
         test_adaptive_comb_follows_both_periodic_axes_outside_the_base_period,
         test_polynomial_comb_grid_preserves_endpoints_and_pole_limits,
         test_report_strips_match_full_rates_closure_and_markers,
         test_rational_report_strips_preserve_knot_limits_and_markers,
         test_report_strips_use_only_retained_speeds_for_the_median,
         test_report_strips_defer_slow_axes_and_a_collapsed_last_row,
         test_regular_comb_grid_defers_uncertain_speeds_and_poles,
         test_collapsed_rational_sphere_has_a_flat_comb_to_its_pole, test_partial_derivatives_for_deviations_and_reflections, test_a_periodic_seam_is_not_an_open_edge, test_closed_face_grades_both_sides_of_its_step_seam,
         test_local_span_search_includes_both_outer_spans_and_repeated_knots,
         test_unit_cubic_rows_keep_the_span_recurrence_at_both_ends,
         test_compressed_bezier_keeps_the_general_span_weights,
         test_dense_basis_rows_match_scipy_on_both_sides_and_outside_the_chart,
         test_matching_spline_axes_reuse_validation_but_keep_independent_coefficients,
         test_identity_basis_respects_cache_budget_and_strided_input,
         test_grid_basis_reuse_respects_sides_orders_and_the_shared_byte_limit,
         test_paired_rows_survive_pole_changes_but_not_changes_of_site_or_side,
         test_rational_quotient_matches_numpy_on_paired_sites_and_grids,
         test_zero_extrapolated_weight_keeps_numpy_diagnostics,
         test_paired_spline_derivatives_match_dense_at_knots_and_periodic_seams,
         test_paired_spline_keeps_each_homogeneous_sum_in_pole_order,
         test_paired_curvature_rows_match_individual_contractions,
         test_paired_quintic_tangents_match_higher_order_on_both_sides_of_a_crease,
         test_paired_tangents_keep_both_rows_on_unequal_spans_and_degrees,
         test_zebra_spline_evaluator_wraps_rational_poles,
         test_a_jump_is_marked_where_the_curvature_break_peaks,
         test_a_ripple_is_a_wiggle_and_a_bowl_is_not, test_two_rounded_corners_with_a_flat_between_are_form_not_a_wiggle,
         test_a_matching_form_cannot_hide_a_reference_failure,
         test_a_long_panel_keeps_its_transverse_comb_in_either_knot_scale,
         test_open_comb_rest_uses_cumulative_stations_and_keeps_first_tie,
         test_open_comb_batch_matches_trimmed_sections, test_open_comb_peak_preserves_rests_and_angular_threshold,
         test_open_comb_screen_stops_only_after_a_confirmed_excess,
         test_fit_brackets_late_turns_without_changing_the_grade_walk,
         test_span_walks_match_explicit_legs_on_strided_axes,
         test_bracket_replay_keeps_both_rest_decisions,
         test_open_counts_keep_a_late_bracket_after_exceeding_the_limit,
         test_trim_gaps_separate_turns_and_inflections,
         test_trimmed_comb_peak_keeps_first_marker_and_separate_inflection_peak,
         test_open_rectangle_report_preserves_first_turn_and_inflections,
         test_comb_report_rechecks_a_trim_between_grid_stations,
         test_comb_grid_agrees_with_individual_samples,
         test_imported_spline_grid_uses_whole_trim_hulls, test_spline_grid_defers_a_wire_with_a_uv_gap,
         test_isolated_hits_on_a_diagonal_trim_are_not_a_comb,
         test_trimmed_rate_peak_and_energy_exclude_the_leading_corner,
         test_mesh_form_fit_matches_six_edge_equations, test_mesh_form_vertex_sums_keep_corner_order,
         test_mesh_form_batches_keep_shared_vertex_weights,
         test_mesh_form_dense_field_keeps_corner_weights_and_directions,
         test_mesh_form_corner_walk_matches_numpy_on_strided_sites,
         test_mesh_form_directional_curvature_matches_numpy,
         test_mesh_form_interpolates_at_the_closest_point_on_a_skew_edge,
         test_mesh_form_reuses_only_the_selected_offset_planes, test_mesh_form_fallback_searches_past_nearby_centroids,
         test_mesh_form_prefers_a_plane_only_at_equal_distance,
         test_trimmed_comb_callbacks_keep_the_full_tangent_grid, test_mesh_comb_samples_once_per_face_grid,
         test_reference_noise_keeps_the_station_minimum_on_every_face,
         test_mirrored_mesh_comb_samples_each_side_once,
         test_reference_steps_on_a_cubic_with_known_arclength,
         test_reference_steps_match_numpy_in_both_grid_directions,
         test_reference_ripple_ignores_parameter_speed_on_a_tilted_plane,
         test_open_ripple_batches_keep_each_arc_fit_and_crest, test_ripple_fit_keeps_numpy_rank_cutoff_on_short_arcs,
         test_ripple_crossings_and_visibility_limits, test_ripple_keeps_the_first_tied_half_wave,
         test_closed_ripple_follows_the_crest_through_every_seam, test_closed_reference_ripple_on_a_reopened_cylinder,
         test_wrapped_ripple_follows_the_original_nonuniform_steps,
         test_reference_ripple_on_a_trimmed_cylinder_across_the_step_seam,
         test_reference_ripple_ranks_the_visible_crest_before_limiting_the_sheet,
         test_ripple_reuses_the_directional_section_lengths, test_trimmed_comb_checks_speeds_across_empty_strips,
         test_trimmed_comb_skips_only_exterior_samples, test_trimmed_comb_fast_path_matches_directional_checks,
         test_notch_discards_curvature_and_rate_outside_the_face, test_notch_preserves_the_knot_limit_along_the_cut,
         test_notch_extension_cannot_hide_a_curvature_turn,
         test_a_trimmed_face_is_graded_on_what_it_keeps, test_ripple_on_the_shorter_arm_of_a_notched_face,
         test_comb_closure_checks_tangents_only_when_endpoints_can_meet,
         test_candidate_comb_checks_use_the_full_closure_decision,
         test_a_closed_section_is_allowed_the_four_extrema_closure_forces, test_g3_matches_a_numeric_plane_section,
         test_native_plane_and_cylinder_derivatives_match_occ, test_native_narrow_annulus_gets_real_interior_comb_sections,
         test_fast_path_equals_the_slow_path_and_is_faster, test_grade_names_the_place_and_excludes_creases,
         test_failure_sheet_shows_comb_turns_and_disappearing_stripes]

if __name__ == "__main__":
    bad = 0
    for t in TESTS:
        t0 = time.time()
        try:
            t()
            print(f"PASS {t.__name__} ({time.time() - t0:.1f}s)")
        except Exception as e:
            import traceback
            bad += 1
            print(f"FAIL {t.__name__}: {e!r}")
            traceback.print_exc()
    print(f"\nall {len(TESTS)} passed" if not bad else f"\n{bad} failed")
    sys.exit(1 if bad else 0)


def _crown_case(n=1200):
    """A 160 x 60 mm crown with a shoulder dip (three comb extrema: real form, not a wiggle) and a
    reference mesh of it with exact normals, fine enough (0.14 mm) that its comb is read to ~1%."""
    L, W = 160.0, 60.0
    crown = lambda x: 4.0 * (1 - (2 * x / L - 1) ** 2) - 3.0 * np.exp(-((x - 0.8 * L) / 12) ** 2)  # noqa: E731

    def face(a):
        f = lambda x: crown(x) + a * np.sin(2 * np.pi * x / 40)                               # noqa: E731
        xs = np.linspace(0, L, 400)
        return SU.Surface(np.array([[[x, y, f(x)] for y in np.linspace(0, W, 6)] for x in xs])).face(), f

    def mesh(f):
        x, y = np.meshgrid(np.linspace(-5, L + 5, n), np.linspace(-5, W + 5, 40), indexing="ij")
        X, h = x.ravel(), 1e-5
        V = np.c_[X, y.ravel(), f(X)]
        N = np.c_[-(f(X + h) - f(X - h)) / (2 * h), np.zeros_like(X), np.ones_like(X)]
        i = np.arange(n * 40).reshape(n, 40)
        a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
        return C.MeshForm(V, np.r_[np.c_[a, b, c], np.c_[a, c, d]], N)
    return L, crown, face, mesh


def test_a_face_is_judged_extremum_for_extremum_against_a_reference():
    # calibration panels: the crown fails the flat limit on its own (three extrema) but matches its
    # reference; a 40 mm ripple of 10 um on it passes and one of 50 um fails (the visible line, a
    # half-wave turning its comb by KINK_DEG, sits at 18 um there); a rippled face judged against
    # a reference with the same ripple passes, so the ripple is read on what the face adds
    L, crown, face, mesh = _crown_case()
    ref = mesh(crown)
    fair, _ = face(0.0)
    m = C.face_metrics(fair, 48, size=L, reference=ref)[0]
    assert not m["simple"] and not m["wiggle"] and m["extrema"] == m["referenceExtrema"] == 3, m
    small, _ = face(0.01)
    m = C.face_metrics(small, 48, size=L, reference=ref)[0]
    assert not m["wiggle"] and m["ripple"]["deg"] < C.KINK_DEG, m
    big, f = face(0.05)
    m = C.face_metrics(big, 48, size=L, reference=ref)[0]
    assert m["wiggle"] and 30 < m["ripple"]["um"] < 70, m
    m = C.face_metrics(big, 48, size=L, reference=mesh(f))[0]
    assert not m["wiggle"], m
    # a ripple no taller than the reference's own noise cannot be told from it
    m = C.face_metrics(big, 48, size=L, reference=C.MirrorForm(ref, [L / 2, 30, 0], [0, 1, 0], noise=0.06))[0]
    assert m["ripple"]["um"] == 0 and m["extrema"] <= m["referenceExtrema"], m


def test_a_ripple_shorter_than_the_reference_can_carry_is_not_read():
    # a 60 um ripple at 6 mm on a 60 mm run: visible on its own, but not against a reference whose
    # facets are 2 mm (a crest needs two edges, so its shortest half-wave is 4 mm)
    s = np.linspace(0, 60, 241)
    off = 0.06 * np.sin(2 * np.pi * s / 6)
    seg = np.diff(s)
    turn, amp, L = C._ripple(None, np.r_[seg, seg[-1]], offset=off)
    assert np.degrees(turn) > C.KINK_DEG and abs(L - 6) < 0.5, (turn, amp, L)    # the end crests move with the quadratic taken out
    assert C._ripple(None, np.r_[seg, seg[-1]], offset=off, shortest=4.0)[0] == 0
    L_, _, face, mesh = _crown_case(n=81)
    assert abs(mesh(lambda x: 0 * x).resolution - 2.125) < 0.2


def test_a_reference_reads_its_closest_triangle_not_its_nearest_centroid():
    from unittest.mock import patch
    from loadpath import closestjit

    # a cylinder of long strips (a CAD tessellation's slivers): a point on a strip near its end is nearer
    # the centroid of the strip beside it than its own, whose plane then reads it off the surface
    a = np.linspace(0, np.pi / 2, 9)
    ring = np.c_[10 * np.cos(a), 10 * np.sin(a)]
    V = np.r_[np.c_[ring, np.zeros(9)], np.c_[ring, np.full(9, 200.0)]]
    F = np.array([[i, i + 1, 10 + i] for i in range(8)] + [[i, 10 + i, 9 + i] for i in range(8)])
    N = np.c_[V[:, :2] / 10, np.zeros(18)]
    form = C.MeshForm(V, F, N)
    rng = np.random.default_rng(0)
    t = rng.integers(0, len(F), 200)
    w = rng.dirichlet([1, 1, 1], 200)
    X = np.einsum("tk,tkj->tj", w, V[F[t]])
    assert np.abs(form.offset(X)).max() < 1e-9
    with patch.object(closestjit, "available", return_value=False):
        feet, ids = form._nearest(X)
        np.testing.assert_array_equal(ids, t)
        np.testing.assert_allclose(feet, X, rtol=0., atol=1e-9)
        assert np.abs(form.offset(X)).max() < 1e-9


def _section(z, s):
    slope = np.gradient(z, s, edge_order=2)
    return np.gradient(slope, s, edge_order=2) / (1 + slope**2)**1.5


@pytest.mark.parametrize("base", [lambda s: 0*s, lambda s: -s*s/240])
def test_bump_cancels_itself_and_form_does_not(base):
    # A Gaussian of height a and width w tilts the section by 0.607 a/w either way.
    s = np.linspace(-50, 50, 801)
    eps = np.radians(1)
    assert C._bump(_section(base(s), s), s, eps)[0] == 0
    height, width = .1, 5.
    value, at = C._bump(_section(base(s) + height * np.exp(-((s - 7) / width)**2 / 2), s), s, eps)
    assert np.degrees(value) == pytest.approx(np.degrees(2 * .607 * height / width), rel=.1)
    assert s[at] == pytest.approx(7, abs=2)


def test_bump_swing_range_matches_serial_extrema_on_every_subwindow():
    # Scratch outside the current window can still hold a larger swing
    # from a previous trend. Exercise either parity and an odd final peak.
    swing = np.array([99., -0., 2., -3., -1., 4., -5., 0., -99.])
    for start in range(len(swing)):
        low = high = 0.
        for stop in range(start + 1, len(swing) + 1):
            x = swing[stop - 1]
            low, high = min(low, x), max(high, x)
            actual = C._swing_range(swing, start, stop)
            assert np.asarray(actual).tobytes() == np.asarray([low, high]).tobytes()


def test_bump_form_keeps_equal_curvature_ranges():
    # The cubic goes from -.5 to .5 through zero. Only the midpoint
    # contributes to the added curvature, with range exactly h.
    s = np.array([0., .5, 1.])
    for h in (np.nextafter(1., 0.), 1., np.nextafter(1., np.inf)):
        k = np.array([-.5, h, .5])
        for row in (k, -k):
            assert C._bump_is_form(row, s, 0, 2, 1., 0., 0.) == (h < 1.)


def test_bump_form_rejection_keeps_shorter_winner():
    # The three impulses cancel in turn and offset. Their range is 3.
    # The linear trend spans more than 3 on [1,9] and [1,8], less on
    # [1,7]. The first loss moves the form test ahead of the integral
    # on float64 stations. Compare with [1,7] alone in both orders.
    for dtype in (np.float64, np.float32):
        s = np.arange(11, dtype=dtype)
        s[7:] = [6.5, 6.875, 8., 9.]
        k = (17/32) * (s - 4)
        k[3:6] += [-1., 2., -1.]
        for row in (k, -k):
            value, at = C._bump(row[:-2], s[:-2], .5)
            assert value == pytest.approx(1.) and at == 4
            assert C._bump(row, s, .5) == (value, at)
            assert C._bump(row, s, .5, best=np.nextafter(value, 0.)) == (value, at)
            assert C._bump(row, s, .5, best=value) == (value, 0)


def test_bump_form_blocks_keep_boundary_peaks_and_both_slope_signs():
    # Uneven stations, partial first and last blocks. The exact Hermite
    # trend changes by two between the endpoints. A residual of the same
    # range must still reach the station test, even at a block boundary.
    n = C._FORM_MIN_SPAN + 19
    a, b = 3, n - 2
    s = np.linspace(0., 1., n)**2
    w = s[b] - s[a]
    t = (s - s[a]) / w
    t2, t3 = t*t, t*t*t
    for da, db in ((1., -2.), (-2., 1.)):
        trend = -(1 - 3*t2 + 2*t3) + (3*t2 - 2*t3) + w * (da*(t - 2*t2 + t3) + db*(t3 - t2))
        for sign in (1., -1.):
            k = sign * trend
            args = a, b, w, sign*da, sign*db
            assert C._form_dominates(k, s, C._curvature_blocks(k), *args)
            for i in (C._FORM_BLOCK - 1, C._FORM_BLOCK, b - 1):
                peak = k.copy()
                peak[i] += 2*sign
                assert not C._form_dominates(peak, s, C._curvature_blocks(peak), *args)


def test_bump_form_uses_interior_stations_when_endpoint_curvatures_match():
    # At both ends the trend is zero. Its value at the middle station
    # proves a range of one, even when the flanking samples are uneven.
    n = 2 * C._FORM_MIN_SPAN
    s = np.linspace(0., 1., n + 1)
    lobes = n//8, n//2, 3*n//4
    for sign in (1., -1.):
        k = sign * 4*s*(1-s)
        args = 0, n, 1., sign*4, -sign*4
        blocks = C._curvature_blocks(k)
        assert not C._form_dominates(k, s, blocks, *args)
        assert C._form_dominates(k, s, blocks, *args, lobes)
        assert C._bump_is_form(k, s, *args)
        # The added range now ties the form. Keep the window.
        k[n//2] += sign
        assert not C._form_dominates(k, s, C._curvature_blocks(k), *args, lobes)
        assert not C._bump_is_form(k, s, *args)


def test_bump_form_controls_bound_interior_turns_and_leave_room_for_rounding():
    # The trend peaks at 3/4 with both inner Bernstein controls at 1.
    # Comparing only the endpoints would miss the turn entirely.
    n = C._FORM_MIN_SPAN
    s = np.linspace(0., 4., n + 1)
    t = s / 4
    lobes = n//8, n//2, 3*n//4
    margin = 256 * np.finfo(float).eps * 4**2 * 1.5
    for sign in (1., -1.):
        args = 0, n, 4., sign*.75, -sign*.75
        for span in (.5, .75, np.nextafter(1., 2.), 1.25):
            k = sign * (3*t*(1-t))
            k[lobes[0]] -= sign*.25
            k[lobes[1]] += sign*(span - .25)
            assert C._added_dominates(k, s, *args, lobes, margin) == (span == 1.25)
            assert C._bump_is_form(k, s, *args) == (span < .75)


def test_long_bump_beats_cutoff_by_one_float_on_a_sloping_form():
    # The outer window spans 4096 unit intervals. After removing the
    # linear form the three impulses cancel in both turn and offset,
    # leaving swings of -h and +h. Shorter windows fail the net test.
    s = np.arange(4099.)
    h = 1/32
    mid = len(s) // 2
    k = s * 2.**-32
    k[[3, mid, -4]] += [-h, 2*h, -h]
    eps = np.radians(C.KINK_DEG)
    for row in (k, -k):
        assert C._bump(row, s, eps, best=np.nextafter(2*h, 0.)) == (2*h, mid)
        assert C._bump(row, s, eps, best=2*h) == (2*h, 0)


def test_bump_score_accounts_for_offset_before_choosing_a_winner():
    # With unit spacing the three nonzero curvatures sum to zero.
    # Across the six-interval window the endpoint trend vanishes.
    # The remaining turns are -h/2, d/2, (h+d)/2, hence swing h
    # and integrated offset d. Shorter windows fail the net turn test.
    def section(h, d):
        return np.array([0., 0., 0., -h, 2*h + d, -h - d, 0., 0., 0.])

    eps = np.radians(C.KINK_DEG)
    s = np.arange(9.)
    h = 1/32
    for d in (0., 1.5*h, 3*h):
        value = h - 2*d/6
        assert C._bump(section(h, d), s, eps) == (value, 4 if value else 0)

    # Halving h keeps the intervening troughs below the minimum
    # turn for a centre. The two equal crests tie below one degree.
    small = h / 2
    repeated = np.tile(section(small, 0.), 2)
    assert C._bump(repeated, np.arange(18.), eps) == (small, 4)

    # A larger swing loses on offset. The equal opposite bump
    # must not move the marker away from the first winner.
    rows = np.array([section(h, 0.), section(9*h/8, 3*h/4), -section(h, 0.)])
    assert C._worst_bump(rows, np.ones_like(rows), np.diff(s), np.zeros(3, bool), eps) == (h, 0, 4)

    # Both directions can have a bump below the grade limit. Keep the
    # first marker on a tie, but even a one-ulp improvement must win.
    rows = np.array([section(0., 0.), -section(small, 0.)])
    grid = rows, np.ones_like(rows), np.diff(s), np.zeros(2, bool), eps
    assert C._worst_bump(*grid, h) == (h, 0, 0)
    assert C._worst_bump(*grid, small) == (small, 0, 0)
    assert C._worst_bump(*grid, np.nextafter(small, 0.)) == (small, 1, 4)


def test_trimmed_ring_bump_keeps_intervals_and_marker_across_the_seam():
    # Unit arc steps, with different speeds and parameter intervals.
    # The closing leg ends at the repeated site. Neither leg at the gap
    # has a usable speed.
    eps = np.radians(C.KINK_DEG)
    h = 1 / 32
    k = np.array([0., 0., 0., -h, 2*h, -h, 0., 0., 0., np.nan])
    speed = np.array([1., 3., 5., 3., 1., 3., 5., 3., 1., np.nan])
    steps = 2 / (speed + np.roll(speed, -1))
    for seam in range(len(k)):
        idx = (np.arange(len(k) + 1) + seam) % len(k)
        args = k[idx][None, :], speed[idx][None, :], steps[idx[:-1]], np.array([True]), eps
        assert C._worst_bump(*args) == (h, 0, (4 - seam) % len(k))
        assert C._worst_bump(*args, h) == (h, 0, 0)
    # The same split on an open section really does cut the bump in two.
    idx = (np.arange(len(k) + 1) + 4) % len(k)
    assert C._worst_bump(k[idx][None, :], speed[idx][None, :], steps[idx[:-1]],
                         np.array([False]), eps) == (0., 0, 0)


def test_trimmed_bump_reports_its_open_arc_on_a_periodic_face(tmp_path):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace

    # Slightly oval tube. A dent fades to zero at both complete rims.
    # The slot leaves the dent on a single open arc across the U seam.
    t = (np.arange(120) - 2) * (2*np.pi / 120)
    t = (t + np.pi) % (2*np.pi) - np.pi
    radius = 100 + 3*np.sin(2*t)
    r = radius[:, None] - np.exp(-.5*(t/.1)**2)[:, None]*[0., .5, 0.]
    poles = np.stack([np.broadcast_to([-20., 0., 20.], r.shape),
                      r*np.cos(t[:, None]), r*np.sin(t[:, None])], axis=2)
    g = SU.Surface(poles, udeg=5, vdeg=2, uperiodic=True).geom
    maker = BRepBuilderAPI_MakeFace(g, *g.Bounds(), 1e-7)
    a = .6 / (2*np.pi)
    slot = [(a, .003), (a, .997), (1-a, .997), (1-a, .003), (a, .003)]
    maker.Add(SU.wire_of(SU._edge_on(g, np.linspace(p, q, 4), False) for p, q in zip(slot, slot[1:])))
    path = str(tmp_path / "dent.step")
    SU.write_step(maker.Face(), path)
    report = C.check_file(path, grid=121, detail=True)
    m, = report["faceMetrics"]
    assert m["closed"] and m["extrema"] == m["extremaLimit"] == 4
    assert not report["pass"] and m["wiggle"]
    failure, = report["failures"]
    assert failure == dict(report["worst"]["wiggle"], metric="wiggle")
    assert not failure["closed"] and failure["unit"] == "deg"
    assert failure["value"] == m["bump"]["deg"] > C.KINK_DEG
    assert failure["point"] == m["bump"]["point"] == [0., 99.7, .01]


def test_bump_veto_includes_equality_without_moving_the_report_peak():
    eps = np.radians(C.KINK_DEG)
    # Rows are searched from alternating ends. The far edge is just
    # visible, but a full report must still find the larger middle row.
    k = np.array([0., 0., 0., -1., 2., -1., 0., 0., 0.])
    below = np.nextafter(eps, 0.)
    rows = np.outer([below, 2*eps, eps], k)
    grid = rows, np.ones_like(rows), np.ones(8), np.zeros(3, bool), eps
    assert C._worst_bump(*grid, below, eps) == (eps, 2, 4)
    assert C._worst_bump(*grid) == (2*eps, 1, 4)


@pytest.mark.parametrize("rows", [4, 5])
def test_bump_search_keeps_the_first_row_and_stretch_on_ties(rows):
    # The far edge is visited before the middle. The middle row has
    # two equal bumps separated by a trim, both tied with the edge.
    h = 1 / 32
    bump = np.array([0., 0., 0., -h, 2*h, -h, 0., 0., 0.])
    k = np.full((rows, 19), np.nan)
    k[-1, 10:] = bump
    mid = rows // 2
    k[mid, :9] = k[mid, 10:] = -bump
    grid = k, np.ones_like(k), np.ones(18), np.zeros(rows, bool), np.radians(C.KINK_DEG)
    assert C._worst_bump(*grid) == (h, mid, 4)
    assert C._worst_bump(*grid, h) == (h, 0, 0)

    # One representable step below the edge must lose, even though
    # the middle row would take precedence if the scores were equal.
    k[mid] *= np.nextafter(1., 0.)
    assert C._worst_bump(*grid) == (h, rows - 1, 14)


@pytest.mark.parametrize("samples, score", [
    ([1, 1, -2, 2, 3, -2, -3, 2, -2, -2], 247/1296),
    ([0, 0, -2, -2, 3, 1, -3, 2, -1, -2], 211/2592),
])
def test_nested_bump_can_win_inside_a_losing_window(samples, score):
    # The only windows at centre 4 span stations 1..7 and 1..8.
    # The long one scores below zero. The short one needs the change
    # at its endpoint in the first case and the cubic term in the second.
    k = np.array(samples) / 4
    s = np.arange(len(k), dtype=float)
    # Removing the last sample leaves just the shorter window.
    short, at = C._bump(k[:-1], s[:-1], 1.)
    assert at == 4 and short == pytest.approx(score, abs=1e-14)
    assert C._bump(k, s, 1.) == (short, at)
    assert C._bump(-k, s, 1., best=np.nextafter(short, 0.)) == (short, at)
    assert C._bump(k, s, 1., best=short) == (short, 0)


@pytest.mark.parametrize("samples, score", [
    ([1, 0, 0, -2, -2, 3, 0, -2, -1, -3], 5291/10368),
    ([1, 1, 3, -2, 2, 3, 1, -2, 0, 0], 2461/3456),
])
def test_nested_bump_can_win_with_a_shared_right_endpoint(samples, score):
    # The windows at centre 5 span 1..8 and 2..8. Preserving the
    # shorter winner needs the shift in net turn in the first case
    # and the cubic Bernstein control in the second.
    k = np.array(samples) / 4
    s = np.arange(len(k), dtype=float)
    short, at = C._bump(k[1:], s[1:], 1.)
    assert at == 4 and short == pytest.approx(score, abs=1e-14)
    assert C._bump(k, s, 1.) == (short, 5)
    assert C._bump(-k, s, 1., best=np.nextafter(short, 0.)) == (short, 5)
    assert C._bump(k, s, 1., best=short) == (short, 0)


def test_bump_net_turn_keeps_the_sampled_right_endpoints():
    # Only endpoint 7 clears the net turn check. The slope at 6 sees
    # the last impulse and slopes from 8 onwards see the steep ramp.
    # We visit all 47 ends. At 48 the stride doubles, visiting only
    # even indices from 52 to 6.
    s = np.arange(55.)
    s[7:] = 6 + np.arange(1, 49) / 128
    k = (s - 4) / 64
    k[3:6] += [-1., 2., -1.]
    k[9:] += 2 * (s[9:] - s[8])
    for row in (k, -k):
        assert C._bump(row[:-1], s[:-1], .5, best=np.nextafter(1., 0.)) == (1., 4)
        assert C._bump(row, s, .5) == (0., 0)


def test_bump_screen_keeps_a_winner_one_float_above_the_cutoff():
    # A symmetric bump on a linear trend. In exact arithmetic the swing
    # is one and the offset vanishes. Horner rounds the upper bound below
    # the score from the expanded integral on the six-interval window.
    s = np.arange(9.)
    k = 3.5 - s / 8
    k[3:6] += [-1., 2., -1.]
    score, at = C._bump(k, s, 1.)
    assert at == 4 and score == pytest.approx(1., abs=1e-14)
    assert C._bump(k, s, 1., best=np.nextafter(score, 0.)) == (score, at)
    assert C._bump(k, s, 1., best=score) == (score, 0)


def test_bump_chords_bound_offset_and_hidden_turn_on_partial_blocks():
    # Clip the first and last blocks to [0, 4]. The three straight
    # pieces have swing 2 and signed areas -1/2, 2 and 3/2. The score
    # is 1/2. Averaging the unevenly spaced samples would be wrong.
    s = np.array([-2., 0., .125, .5, 1., 2., 2.5, 2.75, 3., 3.25, 3.5, 4., 5.])
    turn = np.where(s < 1, -s, np.where(s < 3, 2*s - 3, 3*(4 - s)))

    def loses(best):
        chords = C._turn_chords(s, turn, 4)
        return C._chord_loses(s, turn, 4, chords, 1, 11, w=4., k0=0., c2=0., c3=0., c4=0.,
                              scale=0., net=0., best=best)

    assert loses(.75)
    assert not loses(np.nextafter(.5, 0.))
    # Same chord endpoints, but a deeper trough inside the first block.
    turn[3] = -3.
    assert not loses(.75)


def test_bump_chord_bounds_the_integrated_trend_between_equal_ends():
    # The measured turn is flat. The trend integral t(1-t)(1-2t)
    # vanishes at both ends but reaches +/-3/32 at the quarter points.
    s = np.arange(5.)
    turn = np.zeros_like(s)
    chords = C._turn_chords(s, turn, 4)
    assert not C._chord_loses(s, turn, 4, chords, 0, 4, w=4., k0=.25, c2=-.75, c3=.5, c4=0.,
                              scale=14., net=0., best=np.nextafter(3/16, 0.))


def test_dense_bump_keeps_the_winner_one_float_above_a_tie():
    # Three impulses on a straight section. The integrated turn has
    # plateaus at -h and h with equal lengths and zero net offset.
    s = np.arange(1025.)
    k = np.zeros_like(s)
    h = 1/32
    k[[3, 512, -4]] = [-h, 2*h, -h]
    eps = np.radians(C.KINK_DEG)
    assert C._bump(k, s, eps, best=np.nextafter(2*h, 0.)) == (2*h, 512)
    assert C._bump(k, s, eps, best=2*h) == (2*h, 0)


def test_designed_sections_read_no_bump():
    s = np.linspace(-50, 50, 801)
    eps = np.radians(1)

    def bell(at, w):
        return np.exp(-((s - at) / w)**2)

    for comb in (.08 * bell(0, 11),                                        # a rounded corner
                 .08 * bell(0, 11) - .004 * (bell(-22, 7) + bell(22, 7)),  # ... with a spline's overshoot
                 .02 * (bell(-12, 6) - bell(12, 6)),                       # a joggle
                 .08 * (bell(-20, 8) + bell(20, 8))):                      # two corners and a flat
        assert C._bump(comb, s, eps)[0] < eps


def _edge_bump_poles():
    heights = [-5.47, -4.312, -4.085, -3.642, -3.793, -5.566, -9.532, -15.27, -20.864, -27.52, -35.578, -43.606]
    return np.array([[[x, y, z] for y in np.linspace(0, 60, 6)] for x, z in zip(np.linspace(0, 800, 12), heights)])


def test_a_bump_beside_the_face_edge_is_read_at_more_stations():
    # Its outer lobe turns within a station or two of the end, so the first
    # reading finds next to nothing where 257 stations find 1.2 degrees.
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    poles = _edge_bump_poles()
    face = BRepBuilderAPI_MakeFace(SU.Surface(poles, udeg=5, vdeg=5).geom, 1e-6).Face()
    coarse, = C.face_metrics(face, grid=36, size=800.)
    fine, = C.face_metrics(face, grid=257, size=800.)
    default, = C.face_metrics(face, size=800.)
    assert 0 < coarse["bump"]["deg"] < C.KINK_DEG <= fine["bump"]["deg"]
    assert default["wiggle"] and default["bump"]["deg"] >= C.KINK_DEG and default["face"] == 0


@pytest.mark.parametrize("axis", ["u", "v"])
@pytest.mark.parametrize("rational", [False, True])
@pytest.mark.parametrize("samples", [257, 260])
def test_section_bumps_keep_full_walk_and_uv_across_strips(axis, rational, samples):
    from unittest.mock import patch

    poles = _edge_bump_poles()
    poles[:, :, 2] *= np.linspace(.6, 1.4, poles.shape[1])
    if axis == "v":
        poles = poles.swapaxes(0, 1)
    weights = 1 + poles[:, :, 0]/8000 if rational else None
    panel = SU.Surface(poles, 5, 5, weights=weights)
    t = np.linspace(0., 1., samples)
    cuts = np.linspace(0., 1., 9)
    u, v = (t, cuts) if axis == "u" else (cuts, t)
    D = C._BSplineFace.from_surface(panel).grid_derivs(u, v, order=2)
    normal, _ = C._comb_normal(np.cross(D[1, 0], D[0, 1]))
    a, b = (1, 0) if axis == "u" else (0, 1)
    square = C._dot(D[a, b], D[a, b])
    k = C._dot(D[2*a, 2*b], normal) / square
    speed, curvature = [x.reshape(len(u), len(v)).swapaxes(b, 1) for x in (np.sqrt(square), k)]
    order = [8, 0, 3, 3, 1, 5, 7, 2, 4]
    # Force both section and station batches, including a short tail.
    with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", 8192), patch.object(
            C, "_section_combs", wraps=C._section_combs) as combs:
        pair = C.section_bumps_both(panel, axis, cuts[order], len(t))
        assert sum(len(call.args[2]) for call in combs.call_args_list) == len(order)
    for reverse, paired in zip((False, True), pair, strict=True):
        with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", 8192):
            rows = C.section_bumps(panel, axis, cuts[order], len(t), reverse=reverse)
        assert rows == paired
        assert rows[0] == C.section_bumps(panel, axis, [1.], len(t), reverse=reverse)[0]
        assert max(row["deg"] for row in rows) > C.KINK_DEG
        step = -1 if reverse else 1
        for i, row in zip(order, rows, strict=True):
            s = speed[i, ::step]
            # With 260 stations the steps differ in their low bits.
            arc = np.r_[0., np.cumsum(.5*(s[1:]+s[:-1])*np.abs(np.diff(t[::step])))]
            value, j = C._bump(curvature[i, ::step].copy(), arc, np.radians(C.KINK_DEG))
            assert row["section"] == cuts[i]
            assert row["deg"] == np.degrees(value)
            station = t[::step][j]
            uv = [station, cuts[i]] if axis == "u" else [cuts[i], station]
            assert row["uv"] == (uv if value else None)


def test_section_bumps_rebuild_arc_from_each_end_at_the_limit():
    # A unit-spaced bump exactly at the limit. The end intervals
    # differ in both speed and parameter width, away from the bump.
    eps = np.radians(C.KINK_DEG)
    k = eps * np.array([0., 0., 0., -1., 2., -1., 0., 0., 0., 0.])
    speed = np.ones_like(k)
    speed[-1] = 3.
    steps = np.ones(len(k) - 1)
    steps[0], steps[-1] = .75, .25
    arc = np.full_like(k, np.nan)
    original = k.copy()
    for direction, station in ((1, 4), (-1, 5)):
        assert C._section_bump(k, speed, steps, eps, direction, arc) == (eps, station)
        np.testing.assert_array_equal(k, original)
        lengths = .5 * (speed[1:] + speed[:-1]) * steps
        np.testing.assert_array_equal(arc, np.r_[0., np.cumsum(lengths[::direction])])


@pytest.mark.parametrize("axis", ["u", "v"])
def test_section_bumps_check_transverse_speed_against_the_whole_cut(axis):
    from contextlib import nullcontext
    from unittest.mock import patch

    # At the straight edge of a tapered plane the walk speed is one.
    # The transverse speed can collapse at the far edge or between
    # two regular ends. Strip medians would miss either collapse.
    u, v = np.mgrid[0.:1.:4j, 0.:1.:4j]
    t = np.linspace(0., 1., 257)
    profiles = [(1 - (1 - end)*u, 1 - (1 - end)*t) for end in (.4, .2, .1)]
    # Cubic Bernstein coefficients of 1 - 4*.95*t*(1-t).
    middle = 1 - 4*.95/3
    profiles.append((np.array([1., middle, middle, 1.])[:, None], 1 - 4*.95*t*(1-t)))
    for width, expected in profiles:
        poles = np.stack((u, v * width, np.zeros_like(u)), axis=-1)
        panel = SU.Surface(poles if axis == "u" else poles.swapaxes(0, 1))
        fails = expected.min() < C.SINGULAR * np.median(expected)
        outcome = pytest.raises(ValueError, match="singular") if fails else nullcontext()
        with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", 4096), patch.object(
                np, "median", wraps=np.median) as median, outcome:
            C.section_bumps_both(panel, axis, [0.], len(expected))
        if expected.min() < C.SINGULAR:
            np.testing.assert_allclose(median.call_args.args[0], expected, rtol=1e-13, atol=0.)
        else:
            median.assert_not_called()


def test_section_bumps_require_regular_open_sections():
    plane = _graph(lambda x, y: 0., 0., 1., 0., 1.)
    assert C.section_bumps(plane, "v", [.5], 5) == [{"section": .5, "deg": 0., "uv": None}]
    forward, reverse = C.section_bumps_both(plane, "v", [.5], 5)
    assert forward == reverse == C.section_bumps(plane, "v", [.5], 5)
    with pytest.raises(ValueError, match="boolean"):
        C.section_bumps(plane, "v", [.5], 5, reverse="both")
    for args in [("z", [.5], 5), ("u", [], 5), ("v", [np.nan], 5), ("u", [1.1], 5), ("v", [0.], 4)]:
        with pytest.raises(ValueError):
            C.section_bumps(plane, *args)
    poles = plane.poles.copy()
    poles[0] = poles[0, 0]
    with pytest.raises(ValueError, match="singular"):
        C.section_bumps(SU.Surface(poles), "u", [.5], 17)
    with pytest.raises(ValueError, match="singular"):
        C.section_bumps_both(SU.Surface(poles), "u", [.5], 17)
    # A nonzero speed can still fall below the section's median-based
    # limit. Checking only within each derivative strip would miss it.
    from unittest.mock import patch
    poles = plane.poles.copy()
    poles[:, :, 0] = np.array([0., .05, .4, 1.])[:, None]
    with patch.object(SU, "_BASIS_CACHE_MAX_ENTRY", 256), pytest.raises(ValueError, match="singular"):
        C.section_bumps(SU.Surface(poles), "u", [.5], 257)
