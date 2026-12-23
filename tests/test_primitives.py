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


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-q"]))
