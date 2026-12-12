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
        assert r["moved"] < 1e-12 and r["jacobian"].min() > 0 and r["curvature"] < 1e-9
        u = np.random.default_rng(0).random((200, 2))
        S = subdg2.evaluate(P, u[:, 0], u[:, 1])
        assert np.abs(subdg2.qval(c, S[:, 0], S[:, 1]) - S[:, 2]).max() < 1e-12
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
        shape, free, rep, b = _solid(cage)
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
