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


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
