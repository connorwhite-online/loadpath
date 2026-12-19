"""Region pull on a NURBS skin, and compare.

Run: python3 tests/test_regionpull.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest

pytest.importorskip("OCP")
from loadpath import regionpull as R
from loadpath import sections as K


def skin():
    """Two creased panels of a box-like body (a crease line shared between them)."""
    grid = []
    for x in np.linspace(0, 200, 7):
        w = 40 - 6 * (x / 200) ** 2 * 5
        pts, creases = K.section([(-w, 0), (w, 0), (0.8 * w, 25), (-0.8 * w, 25)], [8, 8, 0, 0])
        grid.append(K.place(pts, x))
    return K.fit_skin(np.array(grid), poles=(8, 30), creases_v=creases)


def test_pull_hits_the_requested_peak_and_stays_local():
    faces = skin()
    reg = R.Region.from_faces(faces, [0])
    new, rep = R.region_pull(faces, reg, 3.0, 20.0, direction=(0, 0, 1))
    assert rep["ok"], rep
    assert rep["peak"] == pytest.approx(3.0, abs=0.03)                    # the request is what is realised
    assert rep["inside"]["max"] == pytest.approx(3.0, abs=0.05)
    assert rep["fitMiss"] <= 0.02
    assert rep["seamGap"] <= rep["seamGapBefore"] + 0.02                 # faces still meet


def test_reports_the_crease_the_region_overlaps():
    faces = skin()
    reg = R.Region.from_faces(faces, [0])
    _, rep = R.region_pull(faces, reg, 2.0, 15.0, direction=(0, 0, 1))
    cr = rep["features"]["creases"]
    assert cr and cr[0]["angle"] > 20 and cr[0]["maxMove"] > 0.5          # the shared crease moved


def test_far_faces_are_untouched_and_compare_sees_exact_zero():
    faces = skin()
    reg = R.Region.from_outline(faces, np.array([[-10, -5, 50], [30, -5, 50], [30, 5, 50], [-10, 5, 50.0]]), (0, 0, -1))
    new, rep = R.region_pull(faces, reg, 1.0, 5.0, direction=(0, 0, 1))
    assert rep["outside"]["max"] <= 1.0 + 1e-6
    same = R.compare(faces, [f for f in faces])
    assert same["inside"]["max"] == 0 and same["outside"]["max"] == 0 and same["facesChanged"] == 0


def test_empty_outline_is_refused():
    faces = skin()
    with pytest.raises(ValueError):
        R.Region.from_outline(faces, np.array([[500, 500, 50], [510, 500, 50], [510, 510, 50.0]]), (0, 0, -1))


TOP = np.array([[40, -10, 30], [90, -10, 30], [90, 10, 30], [40, 10, 30.0]])


def test_beyond_the_blend_nothing_moves_and_has_its_own_line():
    faces = skin()
    reg = R.Region.from_outline(faces, TOP, (0, 0, -1))
    new, rep = R.region_pull(faces, reg, 2.0, 12.0)
    assert rep["beyondBlend"]["max"] <= 0.01 and rep["outside"]["max"] > 1.0       # the blend moves, beyond it does not
    assert rep["direction"][2] > 0.8                                              # default is the surface normal (up), not the view (down)
    assert rep["peak"] == pytest.approx(2.0, abs=0.03)


def test_wrapped_one_piece_surface_pulls():
    from loadpath import tube as T
    th = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    g = np.array([np.c_[np.full(32, x), 1.4 * (12 - 4 * x / 100) * np.cos(th), (12 - 4 * x / 100) * np.sin(th)] for x in np.linspace(0, 100, 9)])
    tube = T.fit_tube(T.dome(g, rows=8))
    assert tube.vperiodic
    reg = R.Region.from_outline([tube], [[20, -5, 12], [40, -5, 12], [40, 5, 12], [20, 5, 12]], (0, 0, -1), pitch=1.5)
    new, rep = R.region_pull([tube], reg, 2.0, 15.0, direction=(0, 0, 1), max_poles=300)
    assert rep["ok"], rep
    assert rep["beyondBlend"]["max"] <= 0.01


def test_keep_curves_stay_exactly_and_set_the_blend():
    faces = skin()
    reg = R.Region.from_outline(faces, TOP, (0, 0, -1))
    keep = [np.c_[np.full(20, 130.0), np.linspace(-10, 10, 20), np.full(20, 30.0)]]      # a curve on the top, 40 mm from the selection
    # snap the curve onto the skin by evaluating the nearest face points
    P = np.concatenate([f(np.linspace(0, 1, 60), np.linspace(0, 1, 60)).reshape(-1, 3) for f in faces])
    keep = [np.array([P[np.argmin(np.linalg.norm(P - q, axis=1))] for q in keep[0]])]
    new, rep = R.region_pull(faces, reg, 2.0, None, keep=keep)
    assert rep["falloff"] == pytest.approx(2 * float(reg.mesh_dist(keep[0]).min()), rel=1e-6)
    moves = []
    for q in keep[0]:
        for f, g in zip(faces, new):
            u = np.linspace(0, 1, 201)
            A, Bm = f(u, u).reshape(-1, 3), g(u, u).reshape(-1, 3)
            k = np.argmin(np.linalg.norm(A - q, axis=1))
            if np.linalg.norm(A[k] - q) < 0.3:
                moves.append(np.linalg.norm(Bm[k] - A[k]))
    assert moves and max(moves) < 5e-3


def test_part_of_one_face_is_a_selection():
    faces = skin()
    reg = R.Region.from_uv(faces, 0, (0.3, 0.6, 0.3, 0.6))
    new, rep = R.region_pull(faces, reg, 1.5, 10.0, direction=(0, 0, 1))
    assert rep["ok"] and rep["inside"]["max"] == pytest.approx(1.5, abs=0.05) and rep["beyondBlend"]["max"] <= 0.01


def test_surface_distance_stretch_and_pointwise_run():
    faces = skin()
    reg = R.Region.from_outline(faces, TOP, (0, 0, -1))
    for kw in ({"distance": "surface", "tol": 0.05}, {"distance": "stretched", "stretch": (0.3, 1, 1)}, {"direction": "pointwise"}):
        new, rep = R.region_pull(faces, reg, 1.0, 10.0, **kw)
        assert rep["ok"] and rep["facesChanged"] >= 1 and rep["inside"]["max"] == pytest.approx(1.0, abs=0.06), (kw, rep)
        assert rep["beyondBlend"]["max"] <= 0.05, kw


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
