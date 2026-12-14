"""Intent-level surface edits (surfaceedit.py): each tool's result is
measured on the real faces, here against OpenCascade's own
`edge_continuity` on the sewn faces and against analytic cases."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from loadpath import surfaceedit as E            # noqa: E402
from loadpath import surfacequality as Q         # noqa: E402
from loadpath import surfacing as S              # noqa: E402


def _plane(x0, x1, tilt_deg=0.0, n=4):
    """A bicubic patch on x0..x1 (u along x), 10 mm wide in y; the part
    of it at x > 0 tilted up by `tilt_deg`."""
    P = np.zeros((n, n, 3))
    for i in range(n):
        for j in range(n):
            x = x0 + (x1 - x0) * i / (n - 1)
            P[i, j] = (x, 10.0 * j / (n - 1), math.tan(math.radians(tilt_deg)) * max(x, 0.0))
    return S.Surface(P)


def _occt(*faces):
    return Q.edge_continuity(S.sew([f.face() if isinstance(f, S.Surface) else f for f in faces], 1e-3))[1]


def _half_cylinder(z0, z1):
    """Two exact rational quadrants. The first gets only 1/8 of the parameter range."""
    ring = 5.0 * np.array([(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)])
    w = np.array([1, math.sqrt(0.5), 1, math.sqrt(0.5), 1])
    P = np.empty((6, 5, 3))
    P[:, :, :2] = ring
    P[:, :, 2] = np.linspace(z0, z1, 6)[:, None]
    return S.Surface(P, 3, 2, weights=np.tile(w, (6, 1)),
                     uknots=[0] * 4 + [0.4] * 2 + [1] * 4, vknots=[0] * 3 + [0.125] * 2 + [1] * 3)


def test_project_to_a_short_span_next_to_a_repeated_knot():
    a = _half_cylinder(0, 10)
    b = S.Surface(a.poles, 3, 2, uknots=a.uknots, vknots=np.where(a.vknots == 0.125, 0.001, a.vknots),
                  weights=a.weights)
    P = b(0, np.linspace(0, 0.001, 77))[0]
    t = E._SurfRef(b, "u0").project(P)
    assert np.max(np.abs(P - b(0, t)[0])) < 1e-12


def test_match_flags_an_opened_cylindrical_seam_even_when_g0_is_met():
    a, b = [S.revolve(S.Curve([(r, 0, 0), (r, 0, 10)], degree=1)) for r in (5, 5.1)]
    r = E.match(a, "u1", b, "u0", "G0", verify=False)
    assert r["after"]["G0"] < 1e-9 and not r["ok"] and r["openedSeams"] == ["u"]


def test_match_preserves_rational_arc_and_nonuniform_knots():
    a, b = _half_cylinder(-10, 0), _half_cylinder(0, 10)
    P = a.poles.copy()
    P[-2, :, :2] *= 1.04
    r = E.match(a.with_poles(P), "u1", b, None, "G2")
    assert r["before"]["G1"] > 5 and r["ok"], r["after"]
    fixed = r["surface"]
    assert np.array_equal(a.uknots, fixed.uknots) and np.array_equal(a.vknots, fixed.vknots)
    assert np.array_equal(a.weights, fixed.weights) and np.array_equal(a.poles[:-3], fixed.poles[:-3])
    seam = fixed(1, np.linspace(0, 1, 67))[0]
    assert np.max(np.abs(np.linalg.norm(seam[:, :2], axis=1) - 5)) < 1e-9
    assert r["occt"]["after"]["G2"] <= r["tol"]["g2"]


def test_c3_matches_all_jets_at_a_four_way_corner_and_preserves_the_far_rim():
    # Each adjoining strip has its own span layout. Cross-derivatives
    # must agree as functions along the join, even between knot lines.
    g = S._greville(9, 3)
    rng = np.random.default_rng(4)

    def panel(i, j):
        x, y = np.meshgrid(g + i, g + j, indexing="ij")
        z = .1 * x * y + rng.normal(0, .0003, x.shape)
        return S.Surface(np.stack([x, y, z], -1)).insert_knots(u=.25 if i else .75, v=.25 if j else .75)

    grid = [[panel(i, j) for j in range(2)] for i in range(2)]
    result = E.match_all(grid, "C3")
    assert result["ok"] and result["joinCheck"]["counts"]["graded"] == 4
    new = result["surfaces"]
    assert np.array_equal(new[0][0].poles[:-4, :-4], grid[0][0].poles[:-4, :-4])
    t = np.linspace(0, 1, 57)
    for i in (0, 1):
        for du, dv in np.ndindex(4, 4):
            if du + dv <= 3:
                np.testing.assert_allclose(new[0][i].derivative(1, t, du, dv),
                                           new[1][i].derivative(0, t, du, dv), atol=1e-8)
                np.testing.assert_allclose(new[i][0].derivative(t, 1, du, dv),
                                           new[i][1].derivative(t, 0, du, dv), atol=1e-8)
    assert E.match_all(new, "C3")["moved"]["max"] < 1e-12


def test_c3_requires_compatible_parameterizations():
    a, b = _plane(-10, 0), _plane(0, 10)
    for other, why in [(b.insert_knots(v=.4), "knot vectors"),
                       (b.with_poles(b.poles[:, ::-1]), "directions"),
                       (S.Surface(b.poles, weights=np.ones((4, 4))), "polynomial")]:
        with np.testing.assert_raises_regex(ValueError, why):
            E.match_all([[a], [other]], "C3")


def test_c3_preserves_unequal_panel_splits_and_refuses_a_fold_from_unit_steps():
    # Unit steps make a 78.125 mm strip match its 921.875 mm neighbour.
    # The edge is C3 and the sewn B-rep valid even as the strip turns back.
    u, v = np.meshgrid(np.linspace(0, 1, 65), np.linspace(0, 1, 9), indexing="ij")
    X = np.stack((1000*u, 500*v, 0*u), axis=-1)
    _, grid = S.fit_panel_grid(X, .1, u_seams=[5], poles=(6, 6))
    with np.testing.assert_raises_regex(ValueError, "reverses or collapses"):
        E.match_all(grid, "C3")
    result = E.match_all(grid, "C3", c3_widths=([5, 59], [1]))
    assert result["ok"] and result["moved"]["max"] < 1e-10
    for widths in (([1], [1]), ([5, 0], [1]), ([5, 59], [np.nan])):
        with np.testing.assert_raises_regex(ValueError, "c3_widths"):
            E.match_all(grid, "C3", c3_widths=widths)


def test_c3_matches_global_derivatives_of_unequal_patches():
    # The axes are swapped from the unequal panel split above. The
    # mismatched height requires a real correction across this v seam.
    a, b = _plane(-3, 0), _plane(0, 7, tilt_deg=2)
    grid = [[S.Surface(p.poles.transpose(1, 0, 2)) for p in (a, b)]]
    result = E.match_all(grid, "C3", c3_widths=([1], [3, 7]))
    assert result["ok"] and result["moved"]["max"] > 0
    left, right = result["surfaces"][0]
    t = np.linspace(0, 1, 17)
    for k in range(4):
        np.testing.assert_allclose(left.derivative(t, 1, dv=k) / 3**k,
                                   right.derivative(t, 0, dv=k) / 7**k, atol=1e-10)


def test_c3_unequal_strips_preserve_planes_in_both_directions():
    def plane(x, y, width, height):
        u, v = np.meshgrid(x + width * S._greville(9, 3), y + height * S._greville(8, 3), indexing="ij")
        return S.Surface(np.stack([u, v, np.zeros_like(u)], -1))

    grid = [[plane(x, y, w, h) for y, h in ((0, 30), (30, 40))] for x, w in ((-100, 100), (0, 5))]
    # The common seam is smooth even when an equal-step projection
    # folds the shorter strip back on itself, away from the seam.
    with np.testing.assert_raises_regex(ValueError, "reverses or collapses"):
        E.match_all(grid, "C3")
    for spans in ("auto", ([100, 5], [30, 40])):
        r = E.match_all(grid, "C3", c3_widths=spans)
        assert r["ok"] and r["moved"]["max"] < 1e-10
        for widths, ratio in zip(r["c3Widths"], (5/100, 40/30)):
            assert abs(widths[1] / widths[0] - ratio) < 1e-12
    for spans in ("guess", ([1], [1, 1]), ([1, 0], [1, 1]), ([1, 1], [1, np.nan])):
        with np.testing.assert_raises_regex(ValueError, "c3_widths"):
            E.match_all(grid, "C3", c3_widths=spans)


def test_c3_recovers_unequal_quintic_chart_from_curved_seams():
    u, v = np.meshgrid(np.linspace(0, 1, 33), np.linspace(0, 1, 33), indexing="ij")
    points = np.stack([100*u, 80*v, 12*u*u + 7*u*v - 3*v*v + 4*u**3], axis=-1)
    _, grid = S.fit_panel_grid(points, .01, u_seams=[12], v_seams=[18])
    r = E.match_all(grid, "C3", c3_widths="auto")
    assert r["ok"] and r["moved"]["max"] < 1e-10
    np.testing.assert_allclose(r["c3Widths"], [[12/20, 1], [1, 14/18]], atol=1e-11)


def test_c3_bounds_the_entire_edit_from_the_unelevated_inputs():
    a, b = _plane(-10, 0), _plane(0, 10)
    p = b.poles.copy()
    p[-1, :, 2] = .05
    b = b.with_poles(p)
    grid = [[a], [b]]
    loose = E.match_all(grid, "C3", max_move=.01)
    assert loose["elevations"] == 0 and loose["moved"]["max"] > .001
    r = E.match_all(grid, "C3", max_move=.001)
    assert r["ok"] and r["elevations"] == 2
    assert r["moved"]["max"] <= r["moved"]["max_pole"] <= .001
    for old, (s,) in zip((a, b), r["surfaces"]):
        assert (old.udeg, old.vdeg) == (3, 3)
        assert (s.udeg, s.vdeg) == (5, 3)  # no join across v
        d = np.linalg.norm(s.grid(301, 21)[2] - old.grid(301, 21)[2], axis=2)
        assert d.max() <= r["moved"]["max_pole"]
    with np.testing.assert_raises_regex(ValueError, "cannot certify"):
        E.match_all(grid, "C3", max_move=.001, max_poles=5)
    for limit in (0, np.nan, np.inf, -.01):
        with np.testing.assert_raises_regex(ValueError, "max_move"):
            E.match_all(grid, "C3", max_move=limit)
    with np.testing.assert_raises_regex(ValueError, "max_move"):
        E.match_all(grid, "G2", max_move=.001)


def test_c3_refines_only_across_a_join_to_meet_a_submicron_bound():
    # A cubic lift opens the third derivative at v=0 without disturbing
    # position, normal or curvature. Keep nonuniform knots along the seam.
    a, b = [S.Surface(s.poles.transpose(1, 0, 2)).insert_knots(u=.125)
            for s in (_plane(-10, 0), _plane(0, 10))]
    p = b.poles.copy()
    p[:, -1, 2] = .05
    grid = [[a, b.with_poles(p)]]
    for rounds, poles in ((0, 48), (1, 48), (2, 8)):
        with np.testing.assert_raises_regex(ValueError, "cannot certify"):
            E.match_all(grid, "C3", max_move=.0001, c3_refine=rounds, max_poles=poles)

    r = E.match_all(grid, "C3", max_move=.0001, c3_refine=3, max_poles=9)
    assert r["ok"] and r["elevations"] == r["refined"] == 2
    assert r["moved"]["max"] <= r["moved"]["max_pole"] <= .0001
    for old, new in zip(grid[0], r["surfaces"][0]):
        assert (old.vdeg, old.poles.shape[1]) == (3, 4)
        assert (new.udeg, new.vdeg) == (3, 5)
        np.testing.assert_array_equal(new.uknots, old.uknots)
        np.testing.assert_array_equal(new.vknots[6:-6], [.25, .5, .75])
        d = np.linalg.norm(new.grid(31, 301)[2] - old.grid(31, 301)[2], axis=2)
        assert d.max() <= r["moved"]["max_pole"]

    for invalid in (-1, 1.5, True, "1"):
        with np.testing.assert_raises_regex(ValueError, "c3_refine"):
            E.match_all(grid, "C3", max_move=.01, c3_refine=invalid)
    for mode in ("C3", "G2"):
        with np.testing.assert_raises_regex(ValueError, "c3_refine"):
            E.match_all(grid, mode, c3_refine=1)


def test_c3_refines_a_four_way_corner_without_losing_alignment():
    def panel(i, j):
        x, y = np.meshgrid(np.linspace(i - 1, i, 4), np.linspace(j - 1, j, 4), indexing="ij")
        z = np.zeros_like(x)
        z[-1, :] += .05 * i
        z[:, -1] += .05 * j
        return S.Surface(np.stack([10*x, 10*y, z], axis=-1))

    grid = [[panel(i, j) for j in range(2)] for i in range(2)]
    r = E.match_all(grid, "C3", max_move=.0001, c3_refine=2)
    assert r["ok"] and r["refined"] == 2 and r["joinCheck"]["counts"]["graded"] == 4
    assert r["moved"]["max_pole"] <= .0001


def test_match_all_reads_both_directions_on_a_reversed_rational_edge():
    a, b = _half_cylinder(-10, 0), _half_cylinder(0, 10)
    # Put the shared arc on v1/v0 and reverse its direction on b.
    a = S.Surface(a.poles.transpose(1, 0, 2), 2, 3, uknots=a.vknots, vknots=a.uknots, weights=a.weights.T)
    P = b.poles[:, ::-1].transpose(1, 0, 2).copy()
    P[:, 1, :2] *= 1.04
    b = S.Surface(P, 2, 3, uknots=1 - b.vknots[::-1], vknots=b.uknots, weights=b.weights.T[::-1])
    r = E.match_all([[a, b]], "G1")
    assert r["before"]["worst"]["G1"] > 5 and r["ok"], r["after"]
    x, y = r["surfaces"][0]
    assert np.array_equal(a.weights, x.weights) and np.array_equal(b.uknots, y.uknots)
    assert _occt(x, y)["worstG1"] <= r["tol"]["g1"]


def test_tolerances_are_the_ones_joins_grades_with():
    t = E.default_tolerances()
    assert t["g1"] == 0.5 and t["g2"] == 0.002 and t["g0"] == 1e-3
    for bad in ("G3", "G4"):
        try:
            E.match(_plane(0, 10), "u0", _plane(-10, 0), "u1", bad)
        except (NotImplementedError, ValueError):
            pass
        else:
            raise AssertionError(f"{bad} should be refused")


def test_match_g1_removes_a_two_degree_kink_and_moves_only_the_rows_near_the_edge():
    b, a = _plane(-10, 0), _plane(0, 10, 2.0)
    r = E.match(a, "u0", b, "u1", "G1")
    assert abs(r["before"]["G1"] - 2.0) < 1e-9 and r["before"]["G0"] < 1e-12
    assert r["ok"] and r["after"]["G1"] < 1e-6 and r["after"]["G0"] < 1e-9, r["after"]
    assert r["occt"]["before"]["G1"] > 1.99 and r["occt"]["after"]["G1"] < 1e-6, r["occt"]
    # rows 0 and 1 are the only ones that may move; the far rows are bit-identical
    assert np.array_equal(r["surface"].poles[2:], a.poles[2:])
    assert 0 < r["moved"]["max"] < 0.1 and r["alpha"]["min"] > 0     # a 2 degree kink over 10 mm
    # the measured result is reproducible: no hidden state
    r2 = E.match(a, "u0", b, "u1", "G1")
    assert np.array_equal(r["surface"].poles, r2["surface"].poles)


def test_match_g2_plane_to_cylinder_tangent_join():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_CylindricalSurface
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt
    R = 20.0
    cyl = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 0, R), gp_Dir(0, 1, 0), gp_Dir(1, 0, 0)), R)
    face = BRepBuilderAPI_MakeFace(cyl, math.pi / 2, math.pi / 2 + 0.5, 0, 10, 1e-7).Face()   # tangent to z = 0 along x = 0
    P = np.array([[[10 * i / 3, 10 * j / 3, 0.0] for j in range(4)] for i in range(4)])
    flat = S.Surface(P)
    g1 = E.match(flat, "u0", face, None, "G1")
    assert abs(g1["before"]["G2"] - 1 / R) < 1e-9 and g1["moved"]["max"] < 1e-9     # already tangent: nothing to do
    r = E.match(flat, "u0", face, None, "G2")
    assert r["ok"] and r["before"]["G2"] > 0.049 and r["after"]["G2"] < 1e-8, (r["before"], r["after"])
    assert r["after"]["G1"] < 1e-6 and r["after"]["G0"] < 1e-8
    assert 0.05 < r["moved"]["max"] < 1.0                    # the move is reported: curvature 1/20 over 10 mm is ~0.3 mm
    assert np.array_equal(r["surface"].poles[3], flat.poles[3])
    o = _occt(face, r["surface"])
    assert o["worstG2"] < 1e-8 and o["worstG1"] < 1e-6       # OpenCascade reads the same
    assert abs(r["after"]["G2"] - o["worstG2"]) < 1e-8


def test_match_refines_until_the_asked_tolerance_holds():
    """A curved b edge a cubic edge cannot follow exactly: poles are added
    (exactly, `refine`) until the measured gap is inside the tolerance."""
    tb = S._greville(9, 3)                      # b's edge has 9 poles: a 4-pole edge cannot follow it
    b = S.Surface(np.array([[[-10 + 10 * i / 3, 30 * t_, 4 * math.sin(6 * t_)] for t_ in tb] for i in range(4)]))
    a = S.Surface(np.array([[[10 * i / 3, 30 * j / 3, 4 * math.sin(6 * j / 3)] for j in range(4)] for i in range(4)]))
    r = E.match(a, "u0", b, "u1", "G1", tol={"g1": 0.01}, max_poles=80)
    assert r["ok"] and r["after"]["G1"] <= 0.01 and r["after"]["G0"] <= 1e-3 and r["refined"] >= 1
    assert r["poles"][1] > 4 and r["moved"]["max"] > 0
    s = E.refine(a)
    u = np.linspace(0, 1, 9)
    assert np.abs(s(u, u) - a(u, u)).max() < 1e-12 and s.poles.shape[0] == 5      # exact


def test_fair_removes_a_ripple_within_the_move_bound_and_keeps_the_edges():
    n = 24
    x = 60 * S._greville(n, 3)
    X, Y = np.meshgrid(x, x, indexing="ij")
    win = np.exp(-(((X - 30) / 12) ** 2 + ((Y - 30) / 12) ** 2))
    ripple = 0.04 * win * np.sin(2 * np.pi * X / 15) * np.cos(2 * np.pi * Y / 20)
    s = S.Surface(np.stack([X, Y, 0.01 * X + ripple], -1))
    r = E.fair(s, max_move=0.04)
    assert r["ok"] and r["bound"]["pole_max"] <= 0.04 and r["moved"]["max"] <= 0.04
    assert r["reduction"]["rms"] > 20 and r["reduction"]["isophote_bend"] > 20, r["reduction"]
    assert r["after"]["rms"] < r["before"]["rms"] / 20
    # three pole rows at every side did not move: G2 with any neighbour is untouched
    P0, P1 = s.poles, r["surface"].poles
    assert np.array_equal(P0[:3], P1[:3]) and np.array_equal(P0[-3:], P1[-3:])
    assert np.array_equal(P0[:, :3], P1[:, :3]) and np.array_equal(P0[:, -3:], P1[:, -3:])
    # a bound below the ripple takes part of it out, never more than the bound
    r2 = E.fair(s, max_move=0.01)
    assert r2["moved"]["max"] <= 0.01 and 1.5 < r2["reduction"]["rms"] < r["reduction"]["rms"]
    # no tolerance given is an error, not a default
    try:
        E.fair(s, max_move=None)
    except ValueError:
        pass
    else:
        raise AssertionError("max_move is required")


def test_move_passes_through_the_targets_and_leaves_the_edges_alone():
    n = 10
    x = 40 * S._greville(n, 3)
    X, Y = np.meshgrid(x, x, indexing="ij")
    s = S.Surface(np.stack([X, Y, 3 * np.sin(X / 20) * np.cos(Y / 25)], -1))
    left = E.match(S.Surface(np.stack([X - 45, Y, 0 * X], -1)), "u1", s, "u0", "G2")["surface"]
    targets = [((0.5, 0.5), (20.0, 20.0, 9.0)), (np.array([30.0, 10.0, 0.0]), (30.0, 10.0, -2.0))]
    r = E.move(s, targets, hold="G2", keep=[(0.5, 0.9)], neighbours={"u0": (left, "u1")})
    assert r["ok"] and r["miss"] < 1e-9, r["miss"]
    assert np.linalg.norm(r["surface"](np.array([0.5]), np.array([0.5]))[0, 0] - [20, 20, 9]) < 1e-9
    assert r["before"]["u0"] == r["after"]["u0"]            # the join with the neighbour is bit-for-bit as it was
    assert r["rows_unchanged"] and r["moved"]["max"] > 1.0
    assert np.array_equal(r["surface"].poles[:3], s.poles[:3])


def test_match_all_restores_g2_on_every_interior_edge_of_a_perturbed_grid():
    n = 9
    u = np.linspace(0, 1, 40)
    X = np.array([[(30 * a, 30 * b, 4 * math.sin(2.2 * a + 0.5) * math.cos(1.7 * b) + 3 * a * b) for b in u] for a in u])
    big = S.fit_surface(X, (n, n), fair=0.0)
    k, pn = 2, 6
    g = S._greville(pn, 3)
    Bi = np.linalg.inv(S.basis(pn, 3, False, g))
    grid = [[S.Surface(np.einsum("ai,ijc,bj->abc", Bi, big((i + g) / k, (j + g) / k), Bi)) for j in range(k)] for i in range(k)]
    exact = E.match_all(grid, "G2")
    assert exact["before"]["worst"]["G2"] < 1e-9 and exact["moved"]["max"] < 1e-9       # a C2 spline is already G2
    rng = np.random.default_rng(1)
    bad = [[S.Surface(p.poles + rng.normal(0, 0.01, p.poles.shape)) for p in row] for row in grid]
    r = E.match_all(bad, "G2")
    t = r["tol"]
    assert r["before"]["worst"]["G1"] > 1.0 and r["before"]["worst"]["G2"] > 0.01
    assert r["ok"] and len(r["after"]["edges"]) == 4, r["after"]["worst"]
    w = r["after"]["worst"]
    assert w["G0"] <= t["g0"] and w["G1"] <= t["g1"] and w["G2"] <= t["g2"]
    o = r["occt"]["after"]
    assert o["edges"] == 4 and o["G0"] <= t["g0"] and o["G1"] <= t["g1"] and o["G2"] <= t["g2"], o
    assert r["moved"]["max"] < 0.2                      # the noise was 0.01 mm per pole


def test_blend_is_measured_on_the_sewn_faces_and_check_hooks_in():
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    def plane(x0, x1, z0, z1):
        return S.Surface(np.array([[[x0 + (x1 - x0) * i / 3, 10 * j / 3, z0 + (z1 - z0) * i / 3] for j in range(4)]
                                   for i in range(4)])).face()

    def edge_at(f, x):
        mid = lambda e: BRepAdaptor_Curve(e).Value(0.5 * (BRepAdaptor_Curve(e).FirstParameter() + BRepAdaptor_Curve(e).LastParameter())).X()   # noqa: E731
        return min(S.boundary_edges(f), key=lambda e: abs(mid(e) - x))
    fa, fb = plane(-10, 0, 0, 0), plane(6, 16, 1, 3)
    seen = []
    r = E.blend((fa, edge_at(fa, 0)), (fb, edge_at(fb, 6)), "G2", check=lambda res: seen.append(res["kind"]) or {"ok": True})
    assert r["ok"] and r["after"]["G1"] < 1e-6 and r["after"]["G2"] < 1e-6 and seen == ["blend"]
    assert r["check"] == {"ok": True}
    bad = E.blend((fa, edge_at(fa, 0)), (fb, edge_at(fb, 6)), "G1", check=lambda res: False)
    assert not bad["ok"]                                  # a check that says no turns ok off


def test_match_with_the_other_sides_held_is_not_singular():
    """A sample whose jets depend only on held poles (a corner, with the next side held) is an all-zero row
    of the constraint Jacobian: it used to make the factorisation exactly singular. Here the held side edges
    kink at the corner, so G1 there is infeasible: the answer is a measured not-ok, not an exception."""
    b, a = _plane(-10, 0, n=7), _plane(0, 10, 2.0, n=7)
    r = E.match(a, "u0", b, "u1", "G1", hold="G0")
    assert not r["ok"] and r["after"]["G0"] < 1e-8
    assert np.array_equal(r["surface"].poles[:, 0], a.poles[:, 0]) and np.array_equal(r["surface"].poles[:, -1], a.poles[:, -1])
    r = E.match(a, "u0", b, "u1", "G1", hold={"u1": "G2"})            # the far side only: feasible
    assert r["ok"] and r["after"]["G1"] < 1e-6 and np.array_equal(r["surface"].poles[4:], a.poles[4:])


def test_nonuniform_nurbs_move_and_fair_keep_the_basis_and_hold_edges():
    # Exact quarter cylinder. Its axial spans are graded, with a double
    # interior knot. Measure on OpenCascade's surface independently.
    knots = [0] * 4 + [0.1, 0.18, 0.18, 0.65] + [1] * 4
    z = [20 * np.mean(knots[j + 1:j + 4]) for j in range(8)]
    P = np.array([[[x, y, a] for a in z] for x, y in [(10, 0), (10, 10), (0, 10)]])
    w = np.outer([1, np.sqrt(0.5), 1], np.ones(len(z)))
    s = S.Surface(P, 2, 3, vknots=knots, weights=w)
    assert E.curvature_variation(s)["max"] < 1e-10

    def point(sf, uv):
        return np.array(sf.geom.Value(*uv).Coord())

    uv, pin = (0.32, 0.36), (0.6, 0.76)
    where = point(s, uv)
    target = where + [0.1, -0.02, 0.05]
    m = E.move(s, [(where, target)], hold="G0", keep=[pin])
    assert m["ok"] and np.linalg.norm(point(m["surface"], uv) - target) < 1e-9
    assert np.linalg.norm(point(m["surface"], pin) - point(s, pin)) < 1e-9

    # One pole is inside this region, at v = (0.1 + 0.18 + 0.18) / 3.
    P = P.copy()
    P[1, 3, 0] += 0.1
    noisy = s.with_poles(P)
    f = E.fair(noisy, max_move=0.05, hold_edges="G0", region=(0.4, 0.6, 0.14, 0.16))
    assert f["ok"] and f["after"]["energy"] < f["before"]["energy"]
    delta = np.linalg.norm(f["surface"].poles - P, axis=2)
    assert np.count_nonzero(delta) == 1 and 0 < delta[1, 3] <= 0.05 + 1e-12
    for r in (m, f):
        out = r["surface"]
        assert np.array_equal(out.weights, w) and np.array_equal(out.vknots, knots)
        assert np.array_equal(out.poles[[0, -1]], s.poles[[0, -1]])
        assert np.array_equal(out.poles[:, [0, -1]], s.poles[:, [0, -1]])


def test_curvature_variation_of_a_rational_sphere_octant():
    w = np.array([1, np.sqrt(0.5), 1])
    P = np.array([[[x, y, 0], [x, y, 10], [0, 0, 10]] for x, y in [(10, 0), (10, 10), (0, 10)]])
    s = S.Surface(P, 2, 2, weights=np.outer(w, w))
    rep = E.curvature_variation(s, n=(21, 23))
    assert rep["max"] < 1e-10 and np.isfinite(rep["isophote_bend"]), rep


def test_zero_jerk_bilinear_patch_edits():
    s = S.Surface([[[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]]], 1, 1)
    f = E.fair(s, 0.01, hold_edges=None)
    assert f["ok"] and f["moved"]["max"] == 0
    m = E.move(s, [((0.5, 0.5), (0.5, 0.5, 0.1))], hold=None, energy="jerk")
    assert m["ok"] and m["miss"] < 1e-9
    locked = E.move(s, [((0.5, 0.5), (0.5, 0.5, 0.1))])
    assert not locked["ok"] and np.array_equal(s.poles, locked["surface"].poles)


def test_locate_on_a_plane_with_nonuniform_speed():
    # x(u) = 100u / (1 + 99u). The nearest starting grid point has
    # negative second derivative of squared distance along u.
    s = S.Surface([[[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]]],
                  1, 1, weights=[[1, 1], [100, 100]])
    assert np.linalg.norm(np.array(E.locate(s, [1 / 1.99, 0.5, 0])) - [0.01, 0.5]) < 1e-12


def test_opening_a_clamped_revolution_seam_is_reported():
    s = S.revolve(S.Curve([(10, 0, 0), (10, 0, 20)], 1))
    targets = [((0.08, 0.41), s(0.08, 0.41)[0, 0] + [0.01, 0, 0.1])]
    # With only two axial poles even G0 freezes the entire control net.
    locked = E.move(s, targets, hold="G0")
    assert not locked["ok"] and locked["miss"] > 0.1 and not locked["openedSeams"]
    one_side = {"u0": "G0"}
    m = E.move(s, targets, hold=one_side)
    assert m["miss"] < 1e-9 and m["surface"].fit["openedSeams"] == ["u"]
    for r in (m, E.fair(s, max_move=0.05, hold_edges=one_side)):
        assert not r["ok"] and r["openedSeams"] == ["u"] and not r["surface"].geom.IsUClosed()


def test_fair_resolves_a_short_stiff_span_and_reports_nonnegative_energy():
    knots = [0] * 4 + [0.001, 0.35, 0.55, 0.7] + [1] * 4
    x = [10 * np.mean(knots[i + 1:i + 4]) for i in range(8)]
    X, Y = np.meshgrid(x, x, indexing="ij")
    Z = np.zeros_like(X)
    Z[1, 3] = 0.04
    s = S.Surface(np.stack([X, Y, Z], -1), uknots=knots, vknots=knots)
    f = E.fair(s, 0.04, hold_edges="G0")
    assert f["ok"] and 0 <= f["after"]["energy"] < f["before"]["energy"]
    assert abs(f["surface"].poles[1, 3, 2]) < 1e-8


def test_reblend_after_plane_snap_preserves_opposite_jet():
    from loadpath.primitiveblend import reblend
    from loadpath.primitivefit import snap_panel
    # Straight seam along y. A shallow crown becomes a plane, but the
    # other end of the adjoining skin curves up to a 3 mm shoulder.
    u = S._greville(9, 5)
    v = S._greville(6, 5)
    x, y = np.meshgrid(u, v, indexing="ij")
    left = S.Surface(np.stack((60*(x - 1), 20*y, .18*x*x), axis=-1), 5, 5)
    right = S.Surface(np.stack((60*x, 20*y, .18*(1 + x)**2 + 3*x**3), axis=-1), 5, 5)
    snapped, report = snap_panel(left)
    assert report["kind"] == "plane"
    q = reblend(snapped, right)
    assert q.fit["join"]["edges"] == 1 and q.fit["join"]["G2"] < 1e-8
    assert 0 < q.fit["movementBound"] <= .5
    np.testing.assert_array_equal(q.poles[-3:], right.poles[-3:])
    with np.testing.assert_raises_regex(ValueError, "movement bound"):
        reblend(snapped, right, tolerance=.001)

    # A perpendicular wall is a design crease.
    wall = S.Surface(np.stack((0*x, 20*y, 10*x), axis=-1), 5, 5)
    with np.testing.assert_raises_regex(ValueError, "crease"):
        reblend(snapped, wall)


def test_reblend_to_circular_primitive_keeps_curved_shoulder():
    from loadpath.primitiveblend import reblend

    # The cylinder and the adjoining freeform both start at u=0.
    arc = S.revolve(S.Curve([[0, 0, 0], [0, 20, 0]], 1), [0, 0, -100], [0, -1, 0], .5)
    u, v = np.mgrid[0:1:19j, 0:1:9j]
    pts = np.stack((60*u, 20*v, -.1 - 18*u**2 + 3*u**3), axis=-1)
    shoulder = S.fit_panel(pts, 1e-5, (9, 6), degree=5)
    fixed = reblend(arc, shoulder, "u0", "u0")
    assert fixed.fit["movementBound"] <= .5
    delta = _occt(arc, fixed)
    assert delta["edges"] == 1 and delta["worstG0"] < 1e-8 and delta["worstG2"] < 1e-8
    np.testing.assert_array_equal(fixed.poles[-3:], shoulder.poles[-3:])


def test_snap_plane_and_reblend_both_neighbours_on_step():
    import tempfile
    from loadpath import classa, primitive_snap
    net = _plane(-5, 5, n=6).poles.copy()
    net[1:-1, :, 2] = .04
    panel = S.Surface(net)
    left, right = _plane(-10, -5, n=6), _plane(5, 10, n=6)
    result = primitive_snap.snap(panel, .1, [("u0", left, "u1"), ("u1", right, "u0")])
    assert result["kind"] == "plane" and max(result["neighbourBoundsMm"]) <= .1
    assert np.ptp(result["surface"].poles[..., 2]) < 1.e-12
    assert np.array_equal(panel.poles, net)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "deck.step")
        S.write_step(S.sew([result["surface"], *result["neighbours"]]), path, full_precision=True)
        report = classa.check_file(path, samples=36, detail=True)
        assert report["pass"] and report["counts"]["graded"] == 2, report
        assert max(edge["G2"] for edge in report["edges"]) < 1e-9


def test_snap_exact_sections_and_rational_movement_bound():
    from loadpath import primitive_snap as snap
    a = S.arc([0, 0, 0], 5., angle=1.3)
    path = np.array([[0., 0., 0.], [0., 1., 5.], [0., 0., 10.]])
    sweep = S.Surface(a.poles[:, None]+path, 2, 2, weights=np.tile(a.weights[:, None], (1, 3)))
    cyl = S.revolve(S.Curve([(5, 0, 0), (5, 0, 10)], 1), angle=1.3)
    cone = S.revolve(S.Curve([(5, 0, 0), (6, 0, 10)], 1), angle=1.3)
    P = cyl.poles.copy()
    P[1, :, 0] += 1.
    for kind, patch in (("cylinder", cyl), ("cone", cone), ("extrusion", cyl.with_poles(P)),
                        ("circular_sweep", sweep)):
        result = snap.snap(patch, 1e-6)
        assert result["kind"] == kind and result["boundMm"] < 1e-10, result
    # Distinct bases, knots and rational weights. Check an interior peak.
    altered = S.Surface(sweep.poles, 2, 2).insert_knots(u=[.22, .73], v=[.15])
    t = np.linspace(0., 1., 81)
    actual = np.linalg.norm(sweep(t, t) - altered(t, t), axis=2).max()
    assert 0 < actual <= snap._bound(sweep, altered)


def test_rational_movement_bound_resolves_a_half_unit_peak_across_spans():
    from loadpath.primitive_snap import _bound

    x, y = np.meshgrid(np.arange(3.), np.arange(3.), indexing="ij")
    weights = np.ones_like(x)
    weights[1, 1] = 3
    flat = S.Surface(np.stack((x, y, np.zeros_like(x)), axis=-1), 2, 2, weights=weights)
    poles = flat.poles.copy()
    poles[1, 1, 2] = 1
    # For B = 4u(1-u)v(1-v), displacement is 3B/(1+2B), peaking at
    # exactly 1/2. Split only one input, away from the peak.
    a, b = flat.insert_knots(u=[.25]), flat.with_poles(poles)
    for source, target in ((a, b), (b, a)):
        assert _bound(source, target) > .5
        assert _bound(source, target, .5) == .5
        assert _bound(source, target, np.nextafter(.5, 0.)) >= .5


def test_snap_tangent_developable_skips_the_singular_curve():
    from loadpath import primitive_snap
    # Twisted cubic C=(u,u²,u³) and C' in the same cubic Bernstein basis.
    C = np.array([[0, 0, 0], [1/3, 0, 0], [2/3, 1/3, 0], [1, 1, 1]])
    D = np.array([[1, 0, 0], [1, 2/3, 0], [1, 4/3, 1], [1, 2, 3]])
    for a in (.5, -1.5, -.5):
        net = C[:, None] + D[:, None] * (a + np.arange(2))[:, None]
        result = primitive_snap.snap(S.Surface(net, 3, 1), 1e-6)
        if a == -.5:
            assert not result["ok"]
        else:
            assert result["kind"] == "tangentDevelopable" and result["boundMm"] < 1e-10


def test_snap_rejects_a_pinch_and_an_overbudget_neighbour():
    from loadpath import primitive_snap
    net = _plane(0, 1).poles.copy()
    net[0] = net[0, 0]
    assert not primitive_snap.snap(S.Surface(net), .1)["ok"]
    plane = _plane(0, 1)
    shifted = _plane(-1, 0).with_poles(_plane(-1, 0).poles + [0., 0., 1.])
    result = primitive_snap.snap(plane, .1, [("u0", shifted, "u1")])
    assert not result["ok"] and result["surface"] is plane and result["neighbours"][0] is shifted


def test_snap_crown_to_plane_reblends_both_neighbours_without_moving_far_jets():
    from loadpath.primitive_snap import snap

    u, v = np.mgrid[-1:1:33j, -1:1:17j]
    points = np.stack((80*u, 10*v, .2*(1 - u*u) + .1*v*v), axis=2)
    _, rows = S.fit_panel_grid(points, .05, u_seams=[8, 24])
    a, b, c = [row[0] for row in rows]
    neighbours = [("u0", a, "u1"), ("u1", c, "u0")]
    r = snap(b, .2, neighbours=neighbours)
    assert r["ok"] and r["kind"] == "plane"
    assert r["boundMm"] > .01 and r["boundMm"] <= .2
    plane = r["surface"]
    assert np.ptp(plane.poles[:, :, 2]) < 1e-10
    assert max(r["neighbourBoundsMm"]) <= .2
    for before, after in zip(neighbours, r["neighbours"]):
        assert _occt(plane, after)["worstG2"] < 1e-7
        poles = E._fwd(after.poles, before[2])
        assert np.ptp(poles[:4, :, 2]) < 1e-9  # third-order contact with the plane
        np.testing.assert_array_equal(poles[-3:], E._fwd(before[1].poles, before[2])[-3:])


def test_snap_round_sections_and_tapered_rulings_are_exact():
    from loadpath.primitive_snap import snap

    for kind, meridian in (("cylinder", S.Curve([(12, 0, 0), (12, 0, 9)], 1)),
                           ("cone", S.Curve([(12, 0, 0), (9, 0, 9)], 1)),
                           ("sphere", S.arc([0, 0, 0], 12, y=[0, 0, 1], angle=.65)),
                           ("torus", S.arc([20, 0, 0], 12, y=[0, 0, 1], angle=.65))):
        exact = S.revolve(meridian, angle=1.9)
        noisy = exact.poles.copy()
        noisy[1, 0, 0] += .002
        r = snap(exact.with_poles(noisy), .01)
        assert r["kind"] == kind and 0 < r["boundMm"] <= .01, r
        # A circular section has constant curvature even on a rational span.
        s = r["surface"]
        t = np.linspace(0, 1, 101)
        a, b = s.derivative(t, .23, 1, 0), s.derivative(t, .23, 2, 0)
        assert np.ptp(np.linalg.norm(np.cross(a, b), axis=2) / np.linalg.norm(a, axis=2)**3) < 1e-12

    # Distinct angular and axial knot intervals on an exact half cylinder.
    original = _half_cylinder(0, 12)
    r = snap(original, 1e-8, kinds="cylinder")
    assert r["ok"] and r["boundMm"] <= 1e-8, r

    profile = np.array([[0., 0., 0.], [1., 0., 4.], [3., 0., -2.], [5., 0., 1.]])
    for kind, scale in (("extrusion", 1.), ("generalizedCone", 1.5)):
        poles = np.stack((profile, scale*profile + [0., 12., 0.]))
        poles[0, 1, 0] += .002
        r = snap(S.Surface(poles, 1, 3), .01)
        assert r["kind"] == kind and r["boundMm"] <= .01, r
        s = r["surface"]
        n = np.cross(s.derivative(t, t, 1, 0), s.derivative(t, t, 0, 1))
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        np.testing.assert_allclose(n[0], n[-1], atol=1e-12)


def test_snap_rejects_failed_neighbour_or_off_grid_displacement():
    from loadpath.primitive_snap import snap, _bound

    a, b, c = _plane(-10., 0.), _plane(0., 10.), _plane(10., 20.)
    c = c.with_poles(c.poles + [0., 0., .5])
    neighbours = [("u0", a, "u1"), ("u1", c, "u0")]
    r = snap(b, .1, neighbours=neighbours, kinds=["plane"])
    assert not r["ok"] and r["surface"] is b and r["neighbours"] == [a, c]
    partial = a.with_poles(a.poles * [1., .5, 1.])
    r = snap(b, .1, neighbours=[("u0", partial, "u1")], kinds="plane")
    assert not r["ok"] and "full G2 join" in r["trials"][0]["reason"]
    wall = c.with_poles(c.poles[:, :, [2, 1, 0]])
    with np.testing.assert_raises_regex(ValueError, "crease"):
        snap(b, .1, neighbours=[("u0", wall, "u1")])
    # All corners agree. The internal tensor product displacement peaks
    # between the nodes, where a vertex-only or coarse test could pass.
    P = b.poles.copy()
    P[1:3, 1:3, 2] = 1.
    raised = b.with_poles(P)
    assert _bound(b, raised, .55) > .55
    assert .5625 <= _bound(b, raised, .57) <= .57


def test_shared_plane_support_checks_creases_and_the_other_side_of_a_thin_wall():
    from loadpath import subd
    from loadpath.primitiveblend import plane_support

    V = np.array([[x, y, z] for x in (0, 4) for y in (0, 4) for z in (0, 1)], float)
    Q = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    V[7, 2] += .1
    cage = subd.Cage(V.copy(), Q)
    moved, plane = plane_support(cage, [1, 3, 5], .2)
    np.testing.assert_allclose(moved.V[1::2], plane.closest(moved.V[1::2]), atol=1e-12)
    np.testing.assert_array_equal(moved.V[::2], V[::2])
    np.testing.assert_array_equal(cage.V, V)
    # The refit must share the height error with the lower controls.
    assert 1 < moved.V[7, 2] < 1.1
    assert plane_support(cage, [1, 3, 5, 7], .001) is None
    assert plane_support(subd.Cage(V, Q, sharp=[[1, 3]]), [1, 3, 5], .2) is None
    # The whole box fits in this band. Flattening it would collapse the sides.
    assert plane_support(cage, [1, 3, 5], 2.) is None
    with np.testing.assert_raises(ValueError):
        plane_support(cage, [1, 3], .2)


def test_reblend_keeps_a_fixed_plane_and_the_far_jet_or_returns_no_geometry():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Pln
    from loadpath.primitiveblend import reblend_fixed

    plane = BRepBuilderAPI_MakeFace(gp_Pln(), -10., 0., 0., 10.).Face()
    s = _plane(.05, 10, tilt_deg=2, n=7)
    # Make the seam affine, like the plane's own straight edge.
    poles = s.poles.copy()
    poles[:, :, 1] = 10*s.greville("v")
    s = s.with_poles(poles)
    edge = E._ref(plane, None, s, "u0").edge
    request = [(edge, s, "u0")]
    result = reblend_fixed(plane, request, max_move=.5)
    assert result["ok"], result["report"]
    patch, = result["surfaces"]
    assert np.array_equal(patch.poles[-3:], s.poles[-3:])
    assert np.abs(patch.poles[:3, :, 2]).max() < 1e-12
    join, = result["report"]["sewn"]
    assert max(join[k] for k in ("G0", "G1", "G2")) < 1e-9
    failed = reblend_fixed(plane, request, max_move=.01)
    assert not failed["ok"] and failed["shape"] is None and "budget" in failed["report"]["reason"]
    with np.testing.assert_raises_regex(ValueError, "own open edge"):
        reblend_fixed(plane, request * 2, max_move=.5)
    # A strip on the same side as the plane would double back over the face.
    overlap = _plane(-.05, -10, n=7)
    assert not reblend_fixed(plane, [(edge, overlap, "u0")], max_move=.5)["ok"]


def test_reblend_curved_primitives_keeps_the_analytic_face_and_rational_weights():
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import (Geom_CylindricalSurface, Geom_ConicalSurface, Geom_SphericalSurface,
                          Geom_SurfaceOfLinearExtrusion, Geom_ToroidalSurface)
    from OCP.gp import gp_Ax3, gp_Dir
    from loadpath.primitiveblend import reblend_fixed

    t = np.linspace(0, 10, 6)
    for g, v0, r in [(Geom_CylindricalSurface(gp_Ax3(), 10.), -10., 10 + .01*t*t),
                     (Geom_ConicalSurface(gp_Ax3(), np.arctan(.3), 10.), -10., 10 + .3*t + .01*t*t),
                     (Geom_ToroidalSurface(gp_Ax3(), 20., 10.), -np.pi/4, 30 - .04*t*t),
                     (Geom_SphericalSurface(gp_Ax3(), 10.), -np.pi/4, 10 - .04*t*t)]:
        face = BRepBuilderAPI_MakeFace(g, 0., np.pi/2, v0, 0., 1e-7).Face()
        s = S.revolve(S.Curve(np.c_[r + .1, 0*t, t], degree=5), angle=np.pi/2)
        edge = E._ref(face, None, s, "v0").edge
        result = reblend_fixed(face, [(edge, s, "v0")], max_move=.5)
        assert result["ok"], result["report"]
        assert np.array_equal(result["surfaces"][0].weights, s.weights)
        assert result["report"]["strips"][0]["before"]["G2"] > 0.01
        assert result["report"]["sewn"][0]["G2"] < 1e-9

    profile = S.Curve([[0, 0, 0], [3, 1, 0], [7, 1, 0], [10, 0, 0]])
    g = Geom_SurfaceOfLinearExtrusion(profile.geom, gp_Dir(0, 0, 1))
    face = BRepBuilderAPI_MakeFace(g, 0., 1., -10., 0., 1e-7).Face()
    s = S.Surface(profile.poles[:, None] + np.c_[t*0, t*t*.01+.1, t][None], 3, 5)
    edge = E._ref(face, None, s, "v0").edge
    result = reblend_fixed(face, [(edge, s, "v0")], max_move=.5)
    assert result["ok"] and result["report"]["sewn"][0]["G2"] < 1e-9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
    print("all surfaceedit tests passed")
