"""cagedev: per-face deviation of a cage from a reference mesh or depth pictures."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")
from test_cagestep import cube_cage

from loadpath import cagedev as D
from loadpath.subd import Hierarchy


def reference(cage, bump=0.0):
    H = Hierarchy(cage, 4)
    L = H.limit()
    m = trimesh.Trimesh(L, np.vstack([H.fine.Q[:, [0, 1, 2]], H.fine.Q[:, [0, 2, 3]]]), process=False)
    if bump:
        near = np.linalg.norm(m.vertices - [40, 20, 20], axis=1) < 8        # the +x face's centre
        m.vertices[near] += [bump, 0, 0]
    return m


def test_a_bump_on_the_reference_shows_on_the_faces_beside_it():
    cage = cube_cage(False, 2)
    clean = D.by_face(cage, mesh=reference(cage))
    assert clean["max"] < 0.05
    rep = D.by_face(cage, mesh=reference(cage, bump=1.0))
    assert rep["max"] > 0.5
    assert np.linalg.norm(np.array(rep["worst"][0]["at"]) - [40, 20, 20]) < 20 and rep["worst"][0]["at"][0] > 25
    far = rep["centres"][:, 0] < 10
    assert rep["faces"]["max"][far].max() < 0.1                              # faces far from the bump are untouched
    assert len(rep["faces"]["max"]) == len(cage.Q)


def test_depth_pictures_grade_the_faces_that_face_the_camera():
    from loadpath import depthskin as DS
    cage = cube_cage(False, 2)
    ref = reference(cage)
    view = DS.render(ref, (0, 0, -1), 0.25)
    rep = D.by_face(cage, views=[view])
    assert rep["max"] < 0.5 and rep["faces"]["n"].sum() > 0
    shifted = DS.View(view.depth + 1.0, view.direction, view.pixel, view.origin)       # picture's skin 1 mm farther
    r2 = D.by_face(cage, views=[shifted])
    assert r2["faces"]["signed"][r2["faces"]["n"] > 0].mean() > 0.5
