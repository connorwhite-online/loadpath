"""groove: a part line cut along a projected curve.

Run: python3 tests/test_groove.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest

pytest.importorskip("OCP")
pytest.importorskip("trimesh")
from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere

from loadpath import booleans as B
from loadpath import groove as G


def line(R_=50.0, n=9, half=30.0):
    y = np.linspace(-half, half, n)
    return np.c_[np.full(n, 5.0), y, np.full(n, R_ + 5.0)]        # above the ball: projection puts it on the skin


def test_project_curve_lands_on_the_skin():
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()
    p, n, rep = G.project_curve(ball, line(), (0, 0, -1))
    assert rep["ok"] and np.allclose(np.linalg.norm(p, axis=1), 50.0, atol=0.05)


def test_groove_removes_strip_area_times_depth():
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()
    res, rep = G.groove(ball, line(), width=3.0, depth=2.0, direction=(0, 0, -1))
    assert rep["ok"], rep
    length = 60.0 * 50.0 / 50.0                                     # a straight chord in y, projected arc is a bit longer
    assert rep["removed"] == pytest.approx(3.0 * 2.0 * length, rel=0.05)
    assert B.is_valid(res) and len(B.solids(res)) == 1


def test_lip_removes_more():
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()
    _, plain = G.groove(ball, line(), 3.0, 2.0)
    _, lipped = G.groove(ball, line(), 3.0, 2.0, lip=(2.0, 0.5))
    assert lipped["ok"] and lipped["removed"] > plain["removed"] * 1.2


def test_rounded_groove_is_smooth_over_every_edge():
    from loadpath import classa
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()
    res, rep = G.groove(ball, line(), 3.0, 2.0, round_top=0.6, round_floor=0.6)
    assert rep["ok"], rep
    graded = classa.check(res)
    fail = graded["counts"]["fail"]
    assert not fail["G1"] and not fail["kink"] and graded["counts"]["creases"] == 0


def test_miss_is_reported_not_snapped():
    ball = BRepPrimAPI_MakeSphere(50.0).Shape()
    c = line()
    c[4, 0] = 80.0                                                  # one point off the ball
    res, rep = G.groove(ball, c, 3.0, 2.0)
    assert not rep["ok"] and "no skin" in rep["failed"]


def test_seam_is_an_inset_in_the_skin_without_a_boolean():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_regionpull as TR
    faces = TR.skin()                                           # the creased two-panel body, top at z = 25
    curve = np.c_[np.full(9, 100.0), np.linspace(-12, 12, 9), np.full(9, 40.0)]
    new, rep = G.seam(faces, curve, width=6.0, depth=1.0, direction=(0, 0, -1))
    assert rep["peak"] == pytest.approx(1.0, abs=0.05) and rep["fitMiss"] < 0.05 and rep["beyondBlend"]["max"] < 0.05
    top = faces[1] if rep["facesChanged"] == 1 else None
    moved = [(a, b) for a, b in zip(faces, new) if not np.array_equal(a.poles, b.poles)]
    u = np.linspace(0, 1, 201)
    a, b = moved[0]
    A, Bm = a(u, u).reshape(-1, 3), b(u, u).reshape(-1, 3)
    k = np.argmin(np.linalg.norm(A - np.array([100.0, 0.0, 25.0]), axis=1))
    assert Bm[k][2] - A[k][2] == pytest.approx(-1.0, abs=0.06)       # the floor is 1 mm down along -z at the curve


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)


def test_seam_on_a_closed_tube_skin_either_way_round():
    """A strip narrower than the sample pitch selects cells on a periodic
    skin whichever way its parameters face, and reaches its depth."""
    sys.path.insert(0, str(Path(__file__).parent))
    import test_tube as tt
    from loadpath import tube as T
    s = T.fit_tube(T.dome(tt.tapered(), rows=8))
    curve = np.c_[np.linspace(30, 70, 9), np.zeros(9), np.full(9, 30.0)]
    for sk in (s, type(s)(s.poles[:, ::-1], s.udeg, s.vdeg, s.uperiodic, s.vperiodic)):
        new, rep = G.seam([sk], curve, 1.3, 1.0, (0, 0, -1))
        assert rep["peak"] > 0.95, rep
        assert rep["fitMiss"] < 0.2, rep
