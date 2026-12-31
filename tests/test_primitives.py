"""Parts of flats and cylinders rebuilt from their own surfaces (primitiveread, primitivesolid): the same shape gives
the same faces however its mesh is numbered or nudged, and a smooth one is left to the cage."""
import numpy as np

from test_cage_growth import pod

from loadpath import primitiveread, primitivesolid, selfx
from loadpath.benchmarks.generated import degrade
from loadpath.resurface import canonical


def _mesh(sdf, half, pitch, **over):
    lo = -np.asarray(half, float) - 4.37 * pitch
    n = np.ceil(-2 * lo / pitch).astype(int) + 1
    P = np.stack(np.meshgrid(*(lo[i] + np.arange(n[i]) * pitch for i in range(3)), indexing="ij"), -1).reshape(-1, 3)
    return degrade(sdf(P).reshape(n), lo, pitch, "typical", 0, **over)[0]


def _recover(mesh, out=None):
    return primitivesolid.recover(canonical(mesh), out, None, "A", False, None)


def test_a_boxy_pod_keeps_every_edge_in_every_copy(tmp_path):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    mesh = pod()
    for k in (0, 1):
        m = mesh.copy()
        m.vertices = m.vertices + np.random.default_rng(k).normal(0, 1e-6, m.vertices.shape)
        r = _recover(m, tmp_path / "pod.step")
        assert r["valid"] and r["patches"]["faces"] == {"plane": 7, "cylinder": 1}
        x, curves = TopExp_Explorer(r["shape"], TopAbs_EDGE), set()
        while x.More():
            curves.add(BRepAdaptor_Curve(TopoDS.Edge(x.Current())).GetType().name.split("_")[-1])
            x.Next()
        assert curves == {"Line", "Circle"}
        # the box is 300 x 200 x 100 on a 60 mm leg; its mesh is lumpy by 0.8 mm
        assert np.abs(r["surface"].bounds - [[-150, -100, -60], [150, 100, 100]]).max() < 1.0
    assert (tmp_path / "pod.step").exists()


def test_a_smooth_shape_is_declined():
    def egg(P):
        q = P / [40.0, 25.0, 18.0]
        return (np.linalg.norm(q, axis=1) - 1) * 18.0

    assert primitiveread.read(canonical(_mesh(egg, (40, 25, 18), 1.0))) is None


def test_what_is_neither_flat_nor_round_becomes_one_spline_face():
    def domed(P):
        q = np.abs(P + [0, 0, 5.0]) - [30.0, 20.0, 5.0]
        box = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
        ball = np.linalg.norm(P + [0, 0, 6.0], axis=1) - 14.0
        return np.minimum(box, np.maximum(ball, -P[:, 2] - 5.0))

    r = _recover(_mesh(domed, (30, 20, 10), 0.8, lumps=0.05, melt=0.3, warp=0.0, jitter=0.02))
    assert r["valid"] and r["patches"]["faces"]["plane"] == 6 and r["patches"]["faces"]["blend"] <= 2
    assert r["deviation"]["p99"] < 0.3


def test_a_crossing_no_deeper_than_the_edges_tolerance_is_let_pass():
    V = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [2, 2, -0.01], [4, 2, 5], [2, 4, 5]], float)
    F = np.array([[0, 1, 2], [3, 4, 5]])
    assert len(selfx.crossing_deeper(V, F, 0.0)) == 2 and len(selfx.crossing_deeper(V, F, 0.02)) == 0
    V[3, 2] = -1.0
    assert len(selfx.crossing_deeper(V, F, 0.02)) == 2


def test_a_split_ring_that_waves_is_laid_flat_with_its_slot_open():
    n, a = 5, np.linspace(0.06, 2 * np.pi - 0.06, 72)    # a waving ring has more length round it than a flat one has room for
    A, R = np.meshgrid(a, np.linspace(4, 8, n), indexing="ij")
    x, y = R * np.cos(A), R * np.sin(A)
    i = (np.arange(len(a) - 1)[:, None] * n + np.arange(n - 1)).ravel()
    F = np.r_[np.c_[i, i + 1, i + n + 1], np.c_[i, i + n + 1, i + n]]
    X = np.c_[x.ravel(), y.ravel(), 0.05 * (x ** 2 - y ** 2).ravel()]
    uv = primitivesolid._flatten(X, F)
    assert not primitivesolid._overlaps(uv, F).any()
    e = F[:, [0, 1]]
    stretch = np.linalg.norm(uv[e[:, 1]] - uv[e[:, 0]], axis=1) / np.linalg.norm(X[e[:, 1]] - X[e[:, 0]], axis=1)
    assert 0.9 < stretch.min() and stretch.max() < 1.1
    # the same ring laid with one end over the other
    turn = np.repeat(np.linspace(0, 2.2 * np.pi, len(a)), n)
    assert primitivesolid._overlaps(np.c_[R.ravel() * np.cos(turn), R.ravel() * np.sin(turn)][:, ::-1] * [1, -1], F).any()


def test_a_patch_that_meets_itself_behind_an_opening_is_told_from_one_with_holes():
    import trimesh

    F = np.asarray(trimesh.creation.torus(10.0, 3.0, major_sections=24, minor_sections=12).faces)
    assert primitivesolid._handles(F) == 1 and primitivesolid._handles(F[1:]) == 1
    m = trimesh.creation.icosphere(3)
    F = np.asarray(m.faces)
    assert primitivesolid._handles(F[1:]) == 0 and primitivesolid._handles(F[np.abs(m.triangles_center[:, 2]) < 0.5]) == 0


def test_faces_read_back_in_another_order_are_still_known():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

    from loadpath.stepedit import Model

    f = Model(BRepPrimAPI_MakeBox(3.0, 4.0, 5.0).Shape()).faces
    order = [3, 0, 5, 1, 4, 2]
    assert primitivesolid._same_faces(f, [f[i] for i in order]).tolist() == order


def test_a_diagonal_drawn_by_two_faces_is_halved_in_one():
    from loadpath.productfit import _undoubled

    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    F = np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]])
    m = _undoubled(V, F, np.array([0, 0, 1, 1]))
    assert m.is_watertight and m.is_winding_consistent and len(m.faces) == 6 and m.euler_number == 2 and abs(m.area - 2) < 1e-12


def test_a_surfaces_bend_is_read_off_its_normals():
    k = np.r_[[0.0] * 3, np.linspace(0, 4, 9), [4.0] * 3]
    g = (k[1:-3] + k[2:-2] + k[3:-1]) / 3                # Greville points: poles there give a plane back exactly
    x, y = np.meshgrid(g, g, indexing="ij")
    q = np.random.default_rng(0).uniform(0.6, 3.4, (50, 2))
    q[:, 0] = 2                                          # along the valley of a parabola of 5 mm radius
    bent = primitivesolid._bends(np.stack([x, y, (x - 2) ** 2 / 10], 2), (k, k), q)
    assert abs(bent * 5 - 1) < 0.02
    assert primitivesolid._bends(np.stack([x, y, 0 * x], 2), (k, k), q) < 1e-9


def test_one_tight_spot_does_not_ripple_the_skin_round_it():
    def skin(x, y):                                      # 50 and 80 mm radii, and a bump of 0.9 mm radius on them
        b = 0.8 * np.exp(-((x - 8) ** 2 + (y - 8) ** 2) / 0.8)
        n = np.c_[2.5 * b * (x - 8) - x / 50, 2.5 * b * (y - 8) - y / 80, np.ones(len(x))]
        return np.c_[x, y, x * x / 100 + y * y / 160 + b], n / np.linalg.norm(n, axis=1)[:, None]

    k, s = np.linspace(-12, 12, 49), np.linspace(-12, 12, 200)
    uv = np.stack(np.meshgrid(k, k, indexing="ij"), 2).reshape(-1, 2)
    X, N = skin(*uv.T)
    X[:, 2] += np.random.default_rng(0).normal(0, 0.004, len(X))
    rim = np.concatenate([np.c_[s, 0 * s - 12], np.c_[s, 0 * s + 12], np.c_[0 * s - 12, s], np.c_[0 * s + 12, s]])
    B = skin(*rim.T)[0]
    poles, knots, _, _ = primitivesolid._fit(uv, X, rim, B, np.full(B.shape, np.nan), uv, X, 24.0 ** 2, 0.5, 0.01, share=np.ones(len(uv)), face=N)
    calm = (np.linalg.norm(uv - 8, axis=1) > 4) & (np.abs(uv).max(1) < 11.9)
    off = np.degrees(np.arccos(np.clip((primitivesolid._normals(poles, knots, uv[calm]) * N[calm]).sum(1), -1, 1)))
    assert np.median(off) < 0.05 and np.percentile(off, 99) < 0.15               # 0.03 and 0.10; one stiffness for all: 0.11 and 0.29


def test_one_crooked_border_point_does_not_loosen_the_whole_skin():
    k, s = np.linspace(-12, 12, 49), np.linspace(-12, 12, 81)
    uv = np.stack(np.meshgrid(k, k, indexing="ij"), 2).reshape(-1, 2)

    def skin(q):
        return np.c_[q, (q ** 2).sum(1) / 100]

    X, N = skin(uv), np.c_[-uv / 50, np.ones(len(uv))]
    rim = np.concatenate([np.c_[s, 0 * s - 12], np.c_[s, 0 * s + 12], np.c_[0 * s - 12, s], np.c_[0 * s + 12, s]])
    B = skin(rim)
    B[40, 2] += 0.08
    soft = primitivesolid._fit(uv, X, rim, B, np.full(B.shape, np.nan), uv, X, 24.0 ** 2, 0.5, 0.01, share=np.ones(len(uv)), face=N)[3][1]
    assert np.ndim(soft) and np.mean(soft < soft.max() / 2) < 0.5


def test_a_ruffled_cut_does_not_shake_the_skin_beside_it():
    k, s = np.linspace(-12, 12, 49), np.linspace(-12, 12, 97)
    uv = np.stack(np.meshgrid(k, k, indexing="ij"), 2).reshape(-1, 2)

    def skin(q):
        return np.c_[q, (q ** 2).sum(1) / 100]

    X, N = skin(uv), np.c_[-uv / 50, np.ones(len(uv))]
    N /= np.linalg.norm(N, axis=1)[:, None]
    sides = [np.c_[s, 0 * s - 12], np.c_[s, 0 * s + 12], np.c_[0 * s - 12, s], np.c_[0 * s + 12, s]]
    B = [skin(q) for q in sides]
    B[0][:, 2] += np.interp(s, k, np.random.default_rng(0).normal(0, 0.006, len(k)))
    ones = np.ones(len(uv)) * 24.0 ** 2 / len(uv)
    poles, t, uvs, (V, soft) = primitivesolid._fit(uv, X, np.concatenate(sides), np.concatenate(B), np.full((4 * len(s), 3), np.nan), uv, X,
                                                   24.0 ** 2, 0.5, 0.01, share=ones, face=N)
    uvs, cut = np.split(uvs, 4), [True, False, False, False]
    C, state, moved, part = primitivesolid._ease(t, (V, X, ones, soft, N), uvs, B, cut, 0.5, 0.01, np.zeros(len(X)))
    near = (uv[:, 1] < -9) & (np.abs(uv[:, 0]) < 11)

    def lean(C):
        return np.degrees(np.arccos(np.clip(np.abs((primitivesolid._normals(C, t, uv[near]) * N[near]).sum(1)), 0, 1))).max()

    assert lean(C) < 0.6 * lean(poles.reshape(-1, 3))    # 1.22 to 0.61 degrees
    assert part[near].min() > 0.5 and not part[uv[:, 1] > -4].any()
    held = primitivesolid._rows(primitivesolid._basis(t[0], moved[1][:, 0]), primitivesolid._basis(t[1], moved[1][:, 1])) @ C
    assert np.linalg.norm(held - B[1], axis=1).max() < primitivesolid.GAP
    B[0] = skin(sides[0])                                # and once its border has gone there it is fitted from here on
    again = primitivesolid._again(t, moved, state, B, 0.5, 0.01)
    assert again[1] is t and lean(again[0].reshape(-1, 3)) < 0.6 * lean(poles.reshape(-1, 3))
    assert primitivesolid._again(t, moved, state, [b + [0, 0, 0.1 * (b is B[0])] for b in B], 0.5, 0.001) is None
    strip = uv[:, 1] < -6                                # no calm part to run on from
    assert primitivesolid._ease(t, (V[strip], X[strip], ones[strip], soft, N), uvs, B, cut, 0.5, 0.01, 0 * V[strip, 0]) is None


def test_an_edge_is_a_line_of_the_mesh_and_no_facet_of_a_rounding():
    V = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [0, 5, 0.5], [10, 5, 0.5]], float)       # a roof, 11 degrees each side
    F = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 5], [0, 5, 4], [4, 5, 2], [4, 2, 3], [0, 4, 3], [1, 2, 5]])
    L, key = -1 - np.array([0, 0, 1, 1, 2, 2, 3, 4]), None
    for held in (False, True):
        s = primitivesolid.Shell(V, F, L, [], None, 0.01, np.ones(len(F)), primitivesolid.Kept(), True, lambda X: X, np.radians(30), np.full(len(V), held))
        key, = (k for k, vs in s.chain.items() if set(vs) == {4, 5})
        assert s.soft(key).all() != held
    kept = s.kept                                        # its curve is used again as long as the facets beside it are no finer than it was drawn for
    same, finer = (primitivesolid.Shell(V, F, L, [], None, 0.01, h, kept, True, s.skin, s.turn, s.held) for h in (np.ones(len(F)), np.where(L == -2, 0.5, 1.0)))
    assert s.edge(key) is same.edge(key) and finer.edge(key) is not s.edge(key)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))


def test_a_round_turning_a_corner_is_read_from_its_two_tangents():
    # The cylinder can touch the inside or the outside of the rolling ball.
    axis = np.array([2., -1., 2.]) / 3
    centre = np.array([3., -7., 11.])
    x, y = primitiveread._frame(axis)
    u, v = np.meshgrid(np.linspace(-1, 1, 17), np.linspace(0, np.pi / 2, 13))
    radial = np.cos(u.ravel()[:, None]) * x + np.sin(u.ravel()[:, None]) * y
    v = v.ravel()[:, None]
    plane = primitiveread.Surface("plane", centre + 2 * axis, -axis)
    for side in (-1, 1):
        cylinder = primitiveread.Surface("cylinder", centre - axis, axis, 7 + side * 2)
        X = centre + (7 + side * 2 * np.cos(v)) * radial + 2 * np.sin(v) * axis
        t = primitiveread.corner(X, plane, cylinder, 0.01)
        np.testing.assert_allclose(t.c, centre)
        np.testing.assert_allclose([t.major, t.r], [7, 2])
        np.testing.assert_allclose(t.dist(X), 0, atol=1e-12)
        # An elliptical section, even with the same cylinder and plane, is not a round.
        assert primitiveread.corner(X + (1 - np.sin(v)) * axis, plane, cylinder, 0.01) is None


def test_torus_guides_the_trim_but_preserves_corners_and_neighbours():
    # A quarter round, with each cut into its neighbour by a quarter millimetre.
    from types import SimpleNamespace

    plane = primitiveread.Surface("plane", [0, 0, 2], [0, 0, 1])
    cylinder = primitiveread.Surface("cylinder", [0, 0, 0], [0, 0, 1], 9)
    u = np.linspace(-1, 1, 9)
    radial = np.column_stack([np.cos(u), np.sin(u), np.zeros_like(u)])
    axis = plane.d
    inside = np.vstack([(7 + 2 * np.cos(v)) * radial + 2 * np.sin(v) * axis for v in (0.3, 0.7, 1.1)])
    points = np.vstack([7.25 * radial + 2 * axis, 9 * radial + 0.25 * axis, inside])
    chain = {(0, 1): np.arange(9), (0, 2): np.arange(9, 18)}
    patch = SimpleNamespace(W=points.copy(), F=np.arange(len(points)).reshape(-1, 3),
                            comp=np.zeros(len(points) // 3, int), label=np.array([-1, 0, 1]),
                            area=[50], loops={0: [list(zip(chain, [False, True]))]},
                            chain=chain, P=[plane, cylinder], sigma=0.01, guided=set())
    primitivesolid.Shell._rounds(patch, 2)
    np.testing.assert_array_equal(patch.W[[0, 8, 9, 17]], points[[0, 8, 9, 17]])
    np.testing.assert_array_equal(patch.W[18:], inside)
    np.testing.assert_allclose(plane.dist(patch.W[:9]), 0, atol=1e-12)
    np.testing.assert_allclose(cylinder.dist(patch.W[9:18]), 0, atol=1e-12)
    np.testing.assert_allclose(patch.W[[4, 13]], [[7, 0, 2], [9, 0, 0]], atol=1e-12)
