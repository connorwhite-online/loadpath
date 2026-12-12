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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
    print("all surfaceedit tests passed")
