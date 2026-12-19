"""tube: dome tip, seam placement.

Run: python3 tests/test_tube.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest

pytest.importorskip("OCP")
from loadpath import tube as T


def tapered(n=9, m=32):
    th = np.linspace(0, 2 * np.pi, m, endpoint=False)
    rows = []
    for x in np.linspace(0, 100, n):
        r = 12 - 4 * x / 100
        rows.append(np.c_[np.full(m, x), 1.4 * r * np.cos(th), r * np.sin(th)])
    return np.array(rows)


def test_dome_ends_in_one_point_along_the_axis():
    g = T.dome(tapered(), rows=6)
    assert np.allclose(g[-1], g[-1][0])                               # one point
    assert g[-1][0][0] > g[-8][0][0] and abs(g[-1][0][1]) < 1e-9


def test_fit_is_close_and_tip_collapses():
    g = T.dome(tapered(), rows=8)
    s = T.fit_tube(g)
    assert s.fit["maxDeviation"] < 0.05
    assert np.allclose(s.poles[-1], s.poles[-1][0])
    u = np.linspace(0, 1, 400)
    sp = np.linalg.norm(s.derivative(u, np.array([0.3]), 1, 0)[:, 0], axis=1)
    assert sp.max() < 3 * sp.mean()                          # no oscillation between the data rows (it was 25 x)
    # a dome meets its tip square on: the meridian runs across the axis there (tangent plane perpendicular to it)
    p = s(np.array([0.99]), np.array([0.0]))[0, 0]
    tip = g[-1][0]
    assert np.linalg.norm(s(np.array([1.0]), np.array([0.0]))[0, 0] - tip) < 1e-9
    assert abs(tip[0] - p[0]) < 0.4 * np.linalg.norm(p[1:] - tip[1:])


def test_roll_seam_faces_the_requested_side():
    g = tapered()
    r = T.roll_seam(g, (0, 0, -1))
    off = r[:, 0] - r.mean(axis=1)
    assert off.mean(axis=0) @ np.array([0, 0, -1]) > 0.95 * np.linalg.norm(off.mean(axis=0))
    assert r.shape == g.shape and np.allclose(np.sort(r.reshape(-1, 3), axis=0), np.sort(g.reshape(-1, 3), axis=0))


def test_seam_clear_marks_columns_near_points():
    g = tapered()
    ok = T.seam_clear(g, [g[4, 5]], 3.0)
    assert not ok[5] and ok.sum() < len(ok)


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)


def test_a_flat_crown_tip_is_level_and_the_skin_faces_outward():
    """The tip axis is the normal of the rings' plane, not the line between
    the last two centroids (off-centre rings tilted it), and the skin faces out."""
    th = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rows = [np.c_[10 * np.cos(th), 10 * np.sin(th), np.full(24, z)] for z in (0, 10, 20, 30)]
    rows.append(np.c_[6 * np.cos(th) + 2.5, 6 * np.sin(th), np.full(24, 30.0)])     # flat crown, ring off to one side
    rows.append(np.c_[2 * np.cos(th) + 5, 2 * np.sin(th), np.full(24, 30.0)])
    rows.append(np.tile(np.array([[5.0, 0, 30.0]]), (24, 1)))
    X = np.array(rows)
    a = T._tip_axis(X, X[-1].mean(axis=0))
    assert abs(a[2] - 1) < 1e-9, a
    for G in (X, X[:, ::-1]):
        s = T.fit_tube(G)
        assert T._outward(s, G)
        assert s.fit["maxDeviation"] < 0.5
