# ci-group: step
"""A half built as a CAD solid from its construction (halfcad.py)."""
import numpy as np
import pytest

pytest.importorskip("OCP")
from loadpath import halfcad


def _rounded(size, r, seg=40):
    import manifold3d as m3d

    from loadpath.shapes import trimesh_from_manifold
    x, y, z = (s / 2 - r for s in size)
    return trimesh_from_manifold(m3d.Manifold.batch_hull([m3d.Manifold.sphere(r, seg).translate((a, b, c))
                                                          for a in (-x, x) for b in (-y, y) for c in (-z, z)]))


def _box_volume(size, r):
    a, b, c = (s - 2 * r for s in size)
    return a * b * c + 2 * r * (a * b + b * c + a * c) + np.pi * r * r * (a + b + c) + 4 / 3 * np.pi * r ** 3


def test_a_rounded_box_and_its_offset_are_exact():
    p = halfcad.convex(_rounded((70, 34, 18), 3.0))
    assert len(p.N) == 6 and set(p.rounds.values()) == {3.0} and len(p.rounds) == 12
    for t in (0.0, 1.2):
        s = p.moved(t).solid()
        assert halfcad.volume(s) == pytest.approx(_box_volume([q - 2 * t for q in (70, 34, 18)], 3.0 - t), rel=1e-6)
        assert len(halfcad._all(s, "face")) == 26


def test_crossing_ribs_are_one_valid_room():
    from loadpath.step import shape_valid

    p = halfcad.convex(_rounded((70, 34, 18), 3.0)).moved(1.2)
    room = p.solid()
    solids = halfcad.rib(p, 0, 2.0, 0.78, 1.2, 0.3) + halfcad.rib(p, 1, 0.0, 0.78, 1.2, 0.3)
    left = halfcad._bool("cut", room, solids)
    assert shape_valid(left) and len(halfcad._all(left, "solid")) == 1
    (foot, top) = halfcad.rib_profile(1.2, 0.78, 0.3)
    assert foot[0][1] == 0 and top[-1][1] == pytest.approx(0.78) and np.allclose(foot[-1], top[0], atol=0.02)
    for Q in (foot, top):                                     # no curvature at either end: its first and last three points are on a line
        for a, b, c in (Q[:3], Q[3:]):
            assert abs(np.linalg.det([b - a, c - a])) < 1e-9


def test_a_half_with_a_lip_a_boss_and_a_rib(tmp_path):
    pytest.importorskip("numba")
    from test_halfstep import _half

    _, study, mesh, report = _half()
    r = halfcad.write(study, mesh, report, str(tmp_path / "half.step"))
    assert r["ok"], r
    assert r["volume"] == pytest.approx(mesh.volume, rel=5e-3) and r["faces"] < 120 and r["cornersOver"] < 0.05, r
