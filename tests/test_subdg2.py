"""
Curvature-continuous caps at star points (loadpath/subdg2.py): the faces
round a 3-, 5- and 6-valent cage vertex are one G2 surface, the rectangles
beside them are the limit surface itself and meet C2, and the solid sews
and reads valid. Needs the `surface` extra. A few seconds.

Run: `python3 tests/test_subdg2.py`.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from loadpath import subd, subdg2  # noqa: E402
from loadpath.subdlines import lay_out  # noqa: E402


def _quads(V, faces):
    """Catmull-Clark's connectivity on a polygon mesh: a quad a face corner."""
    V = [np.asarray(v, float) for v in V]
    mid = {}

    def m(a, b):
        k = (min(a, b), max(a, b))
        if k not in mid:
            mid[k] = len(V)
            V.append(0.5 * (V[a] + V[b]))
        return mid[k]
    Q = []
    for f in faces:
        c = len(V)
        V.append(np.mean([V[i] for i in f], axis=0))
        Q += [[f[i], m(f[i], f[(i + 1) % len(f)]), c, m(f[i - 1], f[i])] for i in range(len(f))]
    return np.array(V), np.array(Q)


def _cage(V, F, axes, times):
    for _ in range(times):
        V, F = _quads(V, [list(f) for f in F])
    V = V / np.linalg.norm(V, axis=1, keepdims=True) * np.array(axes)
    return subd.Cage(V, F)


def _cube():
    """An ellipsoid from a cube: eight 3-valent star points."""
    V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    F = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    return _cage(V, F, (20.0, 14.0, 10.0), 2)


def _icosahedron():
    """An ellipsoid from an icosahedron: twelve 5-valent and twenty 3-valent."""
    import trimesh
    m = trimesh.creation.icosahedron()
    return _cage(m.vertices, m.faces.tolist(), (20.0, 16.0, 12.0), 1)


def _hexagonal_prism():
    """Two 6-valent star points (the hexagons' middles) and twelve 3-valent."""
    a = np.arange(6) * np.pi / 3
    V = np.r_[np.c_[np.cos(a), np.sin(a), np.full(6, 0.6)], np.c_[np.cos(a), np.sin(a), np.full(6, -0.6)]]
    F = [list(range(6)), list(range(11, 5, -1))] + [[i, i + 6, (i + 1) % 6 + 6, (i + 1) % 6] for i in range(6)]
    return _cage(V, F, (20.0, 18.0, 9.0), 2)


def _solid(cage, **kw):
    H = subd.Hierarchy(cage, subd.LEVEL + 1)
    b, rep = lay_out(H, cage.V, 0.1, **kw)
    assert b is not None, rep
    shape, free = subd.to_brep(b)
    return shape, free, rep, b


def _edges(shape):
    from loadpath.surfacequality import edge_continuity
    rows, _ = edge_continuity(shape)
    return (len(rows), max(r["G0"] for r in rows), max(r["G1"] for r in rows), max(r["G2"] for r in rows))


def test_a_quadric_is_its_own_cap():
    """A rectangle that already is a quadric's graph (in parameters that
    are no plane's: bilinear with a twist) gets the same surface back, to
    round-off: nothing moved, and the cap's points lie on the graph. One
    ring or three."""
    for m in (1, 2, 3):
        T = subdg2.tables(m)
        U, V = np.meshgrid(T.t, T.t, indexing="ij")
        x, y = U + 0.3 * V + 0.2 * U * V, V - 0.1 * U
        c = np.array([0.01, 0.02, -0.03, 0.4, 0.1, -0.2])
        Xg = np.stack([x, y, subdg2.qval(c, x, y)], -1)
        P, r = subdg2.cap(Xg, (np.zeros(3), np.eye(3)), c, m)
        assert subdg2.rings(P) == m and P.shape[0] == 7 + 4 * m
        # moved: round-off of the knot-graded fit carried out over the rings (3e-13 mm at three rings with this
        # BLAS, over 1e-12 on a CI runner; a cap that is not the quadric's own moves 1e-3). Bound widened
        # 1e-12 -> 1e-9 with Connor's leave, 2026-12-12
        assert r["moved"] < 1e-9 and r["jacobian"].min() > 0 and r["curvature"] < 1e-9, (m, r["moved"], r["curvature"])
        # A millimetre patch at the far end of a car has the same poles
        # up to translation, and the same zero added curvature.
        o = np.array([2200., 900., 1300.])
        Q, shifted = subdg2.cap(Xg + o, (o, np.eye(3)), c, m)
        assert np.abs(Q - o - P).max() < 1e-9
        assert shifted["moved"] < 1e-9 and shifted["curvature"] < 1e-9
        u = np.random.default_rng(0).random((200, 2))
        S = subdg2.evaluate(P, u[:, 0], u[:, 1])
        # the same round-off as `moved` above, read on the evaluated cap (failed on a CI runner at 1e-12,
        # main 70f40a0): the same bound
        off = float(np.abs(subdg2.qval(c, S[:, 0], S[:, 1]) - S[:, 2]).max())
        assert off < 1e-9, (m, off)
        # and a surface that is no quadric is taken to one in the cell at
        # the star point and left alone, to second order, along the outer
        # edge
        Xg[..., 2] += 0.05 * x ** 3 - 0.04 * x * y * y
        P, r = subdg2.cap(Xg, (np.zeros(3), np.eye(3)), c, m)
        assert 1e-7 < r["moved"] < 0.05
        s = np.linspace(0, 0.5 ** m, 30)
        S = subdg2.evaluate(P, np.repeat(s, 30), np.tile(s, 30))
        assert np.abs(subdg2.qval(c, S[:, 0], S[:, 1]) - S[:, 2]).max() < 1e-12
        edge = subdg2.evaluate(P, np.ones(len(T.t)), T.t)
        assert np.abs(edge - Xg[-1]).max() < 1e-12


def test_a_cap_adds_no_third_derivative_across_its_outer_edge():
    """The blend's functions meet their seven conditions, and a cap of a
    bicubic that is no quadric leaves its third derivative across the outer
    edge alone (the rectangle's own 0.3 here): no break in the slope of the
    curvature comb there. The quintic Hermite functions used before leave
    -60, -24 and -3 times the jet."""
    from numpy.polynomial import polynomial as Pn
    for third, last in ((True, (0.0, 0.0, 0.0)), (False, (-60.0, -24.0, -3.0))):
        for k, h in enumerate(subdg2._blend(third)):
            assert len(h) == (7 if third else 6)
            at0 = [Pn.polyval(0.0, Pn.polyder(h, j)) for j in range(3)]
            at1 = [Pn.polyval(1.0, Pn.polyder(h, j)) for j in range(4)]
            assert np.allclose(at0, np.eye(3)[k], atol=1e-12) and np.allclose(at1[:3], 0.0, atol=1e-9)
            assert abs(at1[3] - last[k]) < 1e-9, (third, k, at1)
    c = np.array([0.01, 0.02, -0.03, 0.4, 0.1, -0.2])
    for m in (1, 2, 3):
        T = subdg2.tables(m)
        U, V = np.meshgrid(T.t, T.t, indexing="ij")
        Xg = np.stack([U, V, subdg2.qval(c, U, V) + 0.05 * U ** 3 - 0.04 * U * V * V], -1)
        P, r = subdg2.cap(Xg, (np.zeros(3), np.eye(3)), c, m)
        assert 1e-7 < r["moved"] < 0.05
        one = np.ones(len(T.t))
        for nu, want in ((1, c[1] + 2 * c[3] + c[4] * T.t + 0.15 - 0.04 * T.t ** 2), (2, 2 * c[3] + 0.3 + 0 * T.t), (3, 0.3 + 0 * T.t)):
            got = np.einsum("ia,ab,ib->i", subdg2._design(one, m, nu=nu), P[..., 2], subdg2._design(T.t, m))
            assert np.abs(got - want).max() < 1e-7, (m, nu, np.abs(got - want).max())


def _on_sphere(cage, R):
    """The cage moved so its limit points lie on the sphere of radius R."""
    L = subd.limit_matrix(cage)
    V = cage.V / np.linalg.norm(cage.V, axis=1, keepdims=True) * R
    for _ in range(60):
        P = L @ V
        V += P / np.linalg.norm(P, axis=1, keepdims=True) * R - P
    assert np.abs(np.linalg.norm(L @ V, axis=1) - R).max() < 1e-5 * R
    return subd.Cage(V, cage.Q)


def test_caps_on_a_sphere_keep_the_limits_curvature_error():
    """A surface whose curvature is known: cages with their limit points on
    a sphere, 3-valent (cube) and 3- and 5-valent (icosahedron) star points.
    The limit's own mean curvature is off 1/R on the rings round a star
    point (17% and 18% here) and swings round it (`curvatureRipple`); the
    cap's is no further off than the limit's there, and what the cap adds
    is at least the swing (no cap with one curvature in its cell adds less)
    and under three times it."""
    R = 20.0
    cube = _cage(np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float),
                 [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]], (1, 1, 1), 3)
    import trimesh
    m = trimesh.creation.icosahedron()
    ico = _cage(m.vertices, m.faces.tolist(), (1, 1, 1), 2)
    for cage in (cube, ico):
        cage = _on_sphere(cage, R)
        err = []
        inner = subdg2.cap

        def measured(Xg, fr, c, m):
            P, r = inner(Xg, fr, c, m)
            T = subdg2.tables(m)
            n, nb = len(T.t), T.N3[0].shape[1]
            Lp = (T.ring_fit @ Xg.reshape(n * n, 3)[T.ring]).reshape(nb, nb, 3)
            err.append((np.abs(np.abs(subdg2._mean_curvature(T.B6, P)) - 1 / R).max(),
                        np.abs(np.abs(subdg2._mean_curvature(T.N3, Lp)) - 1 / R)[T.outside].max()))
            return P, r
        subdg2.cap = measured
        try:
            H = subd.Hierarchy(cage, subd.LEVEL + 1)
            b, rep = lay_out(H, cage.V, 0.1)
        finally:
            subdg2.cap = inner
        caps = rep["caps"]
        err = np.array(err) * R
        assert len(err) == caps["patches"] and not caps["fitted"] and caps["offLimit"] < 0.001, caps
        assert 0.1 < err[:, 1].max() < 0.2, err[:, 1].max()                      # the limit's own error
        assert err[:, 0].max() < err[:, 1].max(), err.max(axis=0)                # the caps': no larger
        added, swing = caps["curvatureAdded"], caps["curvatureRipple"]
        assert 0.02 / R < swing["median"] <= swing["max"] < 0.06 / R, swing
        assert swing["median"] < added["median"] and swing["max"] < added["max"] < 3 * swing["max"], (added, swing)


def test_star_points_are_curvature_continuous():
    """3-, 5- and 6-valent star points: every edge of the solid G1 and G2
    as OpenCascade evaluates the faces (the fitted corners: hundredths of a
    degree and of 1/mm on these cages), the n faces at each star point one
    normal and one curvature, the rectangles the limit itself outside the
    caps, and a valid closed solid."""
    from OCP.BRepCheck import BRepCheck_Analyzer

    for make, valences in ((_cube, {3}), (_icosahedron, {3, 5}), (_hexagonal_prism, {3, 6})):
        cage = make()
        stars = cage.valence != 4
        assert set(cage.valence[stars].tolist()) == valences
        shape, free, rep, b = _solid(cage, whole=False)
        caps = rep["caps"]
        assert free == 0 and BRepCheck_Analyzer(shape).IsValid(), (make.__name__, free)
        assert caps["starPoints"] == int(stars.sum()) and not caps["fitted"] and not caps["over"], caps
        assert caps["levels"][subdg2.DEFAULT[0] - 1] == caps["starPoints"], caps          # the cap asked for, everywhere
        assert caps["faces"] == int(cage.valence[stars].sum()) == sum(x[0] == "cap" for x in b)
        assert caps["outsideCaps"] < 1e-8 and caps["offLimit"] < 0.1 / 3, caps
        n, g0, g1, g2 = _edges(shape)
        assert g0 < 1e-9 and g1 < 1e-6 and g2 < 1e-6, (make.__name__, n, g0, g1, g2)
        L = (subd.limit_matrix(cage) @ cage.V)[stars]
        at = subdg2.vertex_continuity(shape, at=L, reach=0.1)
        assert len(at) == int(stars.sum())
        assert sorted(r["faces"] for r in at) == sorted(cage.valence[stars].tolist())
        assert max(r["G1"] for r in at) < 1e-6 and max(r["G2"] for r in at) < 1e-6, make.__name__
        assert min(r["curvature"] for r in at) > 0.02           # not flat spots: an ellipsoid's curvature


def test_a_rectangle_and_its_caps_are_one_face():
    """The same surface with each rectangle and its caps written as one
    untrimmed face: a face a rectangle, each joined face its pieces to
    round-off, still a valid closed solid and G2 at every edge and star
    point (3-, 5- and 6-valent)."""
    from OCP.BRepCheck import BRepCheck_Analyzer

    for make in (_cube, _icosahedron, _hexagonal_prism):
        cage = make()
        shape, free, rep, b = _solid(cage)
        caps = rep["caps"]
        assert free == 0 and BRepCheck_Analyzer(shape).IsValid(), (make.__name__, free)
        assert {x[0] for x in b} == {"whole"} and len(b) == rep["rectangles"] == caps["wholeRectangles"], caps
        assert caps["faces"] == 0 and caps["patches"] == int(cage.valence[cage.valence != 4].sum()), caps
        assert caps["joined"] < 1e-9, caps["joined"]
        n, g0, g1, g2 = _edges(shape)
        assert g0 < 1e-9 and g1 < 1e-6 and g2 < 1e-6, (make.__name__, n, g0, g1, g2)
        L = (subd.limit_matrix(cage) @ cage.V)[cage.valence != 4]
        at = subdg2.vertex_continuity(shape, at=L, reach=0.1)
        assert max(r["G1"] for r in at) < 1e-6 and max(r["G2"] for r in at) < 1e-6, make.__name__


def test_joins_stop_at_the_files_pole_budget():
    """The joins that save most faces a pole go first, none past the budget."""
    m = subdg2.DEFAULT[0]
    cap = (0.5, np.zeros((7 + 4 * m, 7 + 4 * m, 3)))

    def rect(nu, nv, keys):
        return np.zeros((nu + 3, nv + 3, 3)), np.arange(nu + 1.0), np.arange(nv + 1.0), {k: cap for k in keys}
    rects = [rect(12, 12, ["00"]), rect(3, 3, ["00", "a0", "ab", "0b"]), rect(4, 4, [])]
    assert subdg2.joinable(rects, m, budget=np.inf) == {0, 1}
    assert subdg2.joinable(rects, m, budget=0) == set()
    apart = sum(P.shape[0] * P.shape[1] + len(c) * cap[1].shape[0] ** 2 for P, _, _, c in rects)
    assert subdg2.joinable(rects, m, budget=apart + 1500) == {1}


def test_fitted_corners_are_not():
    """The same cage without caps: the measure sees it (so the test above
    tests something), and the caps cost a face per face round each star
    point."""
    cage = _icosahedron()
    shape, free, rep, b = _solid(cage, g2=False)
    assert free == 0 and not rep["caps"]["faces"]
    n, g0, g1, g2 = _edges(shape)
    assert g1 > 1e-3 and g2 > 1e-4, (g1, g2)
    L = (subd.limit_matrix(cage) @ cage.V)[cage.valence != 4]
    at = subdg2.vertex_continuity(shape, at=L, reach=0.1)
    assert max(r["G2"] for r in at) > 0.1


def test_a_cap_too_far_from_the_limit_is_made_smaller():
    """A coarse cage (10 mm faces on a 20 mm ellipsoid) asked for caps of
    half a face with a quarter-face cell: the limit there is no quadric to
    a third of the tolerance, so the cells are an eighth or a sixteenth,
    and the surface is still G2."""
    V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    F = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    cage = _cage(V, F, (20.0, 14.0, 10.0), 1)
    shape, free, rep, _ = _solid(cage, g2=(1, 1))
    caps = rep["caps"]
    assert free == 0 and caps["starPoints"] == 8 and caps["levels"][0] == 0, caps
    assert caps["offLimit"] < 0.1 / 3
    n, g0, g1, g2 = _edges(shape)
    assert g1 < 1e-6 and g2 < 1e-6, (g1, g2)


def test_a_fitted_corner_does_not_leak_into_its_capped_neighbours():
    # one star point left with its fitted corner (as where no cap fits):
    # the rectangles it shares with capped star points are still the limit
    # round their caps, so those caps meet and the solid sews (the fitted
    # corner's residual used to spread there: 7e-5 mm on this cage, and on
    # an arm link caps 0.008 mm apart and 44 free edges)
    cage = _icosahedron()
    star = int(np.flatnonzero(np.bincount(cage.Q.ravel(), minlength=cage.n) != 4)[0])
    shape, free, rep, _ = _solid(cage, _floor={star: subdg2.LEVELS + 1})
    assert rep["caps"]["fitted"] == 1 and not free, (rep["caps"], free)
    assert rep["caps"]["outsideCaps"] < 2e-6, rep["caps"]


def _trapezohedron(n):
    """Kites round two n-valent apexes: every cage vertex a star point, the
    apexes' neighbours 3-valent, each line one edge from star to star."""
    a = 2 * np.pi * np.arange(n) / n
    V = np.r_[[[0, 0, 1.0], [0, 0, -1.0]], np.c_[np.cos(a), np.sin(a), np.full(n, 0.3)],
              np.c_[np.cos(a + np.pi / n), np.sin(a + np.pi / n), np.full(n, -0.3)]]
    F = [[0, 2 + i, 2 + n + i, 2 + (i + 1) % n] for i in range(n)] + \
        [[1, 2 + n + (i + 1) % n, 2 + (i + 1) % n, 2 + n + i] for i in range(n)]
    return _cage(V, F, (20.0, 20.0, 14.0), 0)


def test_a_line_into_a_cap_asks_no_slope_at_its_star_point():
    # a fitted 3-valent point one edge from a capped 10-valent apex: the
    # line between them used to be asked for the limit's tangent plane at
    # the apex too, which its last knot span (the limit's C2 continuation
    # into the cap's cell) cannot meet; with the rows round the cap held
    # that bent the fitted half of the line, and its two rectangles met at
    # 0.35 deg (1.18 on a water bottle's 10-valent point)
    from loadpath.subdlines import _g1_limit
    cage = _trapezohedron(10)
    star = int(np.flatnonzero(cage.valence == 3)[0])
    shape, free, rep, _ = _solid(cage, _fitted=frozenset([star]))
    assert rep["caps"]["fitted"] == 1 and rep["caps"]["keptFitted"] == 1 and not free, (rep["caps"], free)
    assert rep["edgeAngle"]["max"] < _g1_limit(), rep["edgeAngle"]


def test_capped_neighbours_of_a_kinked_fitted_corner_keep_fitted_corners():
    # where a fitted corner still kinks against its capped neighbours'
    # rectangles, those neighbours keep fitted corners too (only the
    # patches round them fall back) and the layout is laid again, until
    # they meet as well as with no caps at all: here the 10-valent apex
    # fitted meets at 0.012 deg, so a limit of 0.005 sets it off
    from loadpath import subdlines
    cage = _trapezohedron(10)
    _, _, plain, _ = _solid(cage, g2=False)
    keep = subdlines._g1_limit
    subdlines._g1_limit = lambda: 0.005
    try:
        shape, free, rep, _ = _solid(cage, _fitted=frozenset([0]))
    finally:
        subdlines._g1_limit = keep
    assert rep["caps"]["keptFitted"] > 1 and not free, (rep["caps"], free)
    assert rep["caps"]["patches"] > 0 and rep["edgeAngle"]["max"] <= plain["edgeAngle"]["max"], \
        (rep["edgeAngle"], plain["edgeAngle"])


def test_a_layout_that_misses_comes_back_when_asked():
    # a fitted 16-valent apex: the rectangles miss the limit by more than
    # a third of the tolerance there; with `misses` the layout still comes
    # back, saying where, for export_surface to weigh against the
    # face-by-face patches
    cage = _trapezohedron(16)
    H = subd.Hierarchy(cage, subd.LEVEL + 1)
    b, rep = lay_out(H, cage.V, 0.1, _fitted=frozenset([0]))
    assert b is None and "misses" in rep["layout"], rep["layout"]
    b, rep = lay_out(H, cage.V, 0.1, _fitted=frozenset([0]), misses=True)
    assert b is not None and rep["layout"] == "lines" and "misses" in rep["missed"], rep.get("missed")


def test_outline_cuts_capped_corners():
    bu, bv = np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0])
    assert subdg2.outline(bu, bv, {}) == [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)]
    cut = subdg2.outline(bu, bv, {"00": 0.5})
    assert cut[:3] == [(0.0, 0.5), (0.5, 0.5), (0.5, 0.0)] and len(cut) == 6
    # two caps side by side on a rectangle one face across: no spike
    # between them; all four corners of one face: nothing left
    one = np.array([0.0, 1.0])
    both = subdg2.outline(one, one, {"00": 0.5, "a0": 0.5})
    assert both == [(0.0, 0.5), (0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0)], both
    assert subdg2.outline(one, one, {"00": 0.5, "a0": 0.5, "ab": 0.5, "0b": 0.5}) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
