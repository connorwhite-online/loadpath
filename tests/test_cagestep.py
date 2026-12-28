"""SubD cage to STEP and cage edits by region.

Run: python3 tests/test_cagestep.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest

pytest.importorskip("OCP")
from loadpath import cagestep as G
from loadpath.subd import Cage, Hierarchy, subdivision_matrix

TMP = Path(tempfile.mkdtemp())


def cube_cage(creased, levels):
    V = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * 40
    Q = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    c = V[Q].mean(1)
    n = np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]])
    flip = (n * (c - V.mean(0))).sum(1) < 0
    Q[flip] = Q[flip][:, ::-1]
    cage = Cage(V, Q)
    cage = Cage(V, Q, sharp=cage.E if creased else None)
    for _ in range(levels):
        S, Q2, sh = subdivision_matrix(cage)
        cage = Cage(S @ cage.V, Q2, sharp=sh)
    return cage


def test_creased_cage_to_step():
    rep = G.cage_to_step(cube_cage(True, 2), TMP / "box.step")
    assert rep["valid"] and rep["freeEdges"] == 0 and rep["stepFaces"] == 6
    assert rep["deviation"]["max"] < 0.05
    assert rep["volume"] == pytest.approx(64000, rel=1e-3)          # creases stayed sharp: a true box


def test_cage_layout_is_one_patch_per_quad_with_a_deviation_report():
    cage = cube_cage(False, 2)                                      # a rounded cube: 8 valence-3 corners
    rep = G.cage_to_step(cage, TMP / "rounded.step", layout="cage", grade=True)
    assert rep["cappedPatches"] == rep["starPatches"] == 24
    assert rep["classA"]["pass"] and rep["classA"]["worst"]["kink"] < 1.0
    assert rep["valid"] and rep["freeEdges"] == 0
    assert rep["stepFaces"] == len(cage.Q) == rep["cageFaces"]
    assert rep["deviation"]["regularMax"] < 1e-6                    # regular patches are the limit surface itself
    assert rep["deviation"]["max"] < 0.05 and rep["starPatches"] > 0
    assert rep["edgeAngleDeg"]["p99"] < 0.5                         # G1 or better across every shared edge
    sharp = G.cage_to_step(cube_cage(True, 2), TMP / "sharp.step", layout="cage")
    assert sharp["cappedPatches"] == 0
    assert sharp["valid"] and sharp["volume"] == pytest.approx(64000, rel=1e-3) and sharp["creases"] > 0


def test_whole_face_caps_follow_rotated_quads_and_stop_blending_on_the_outer_rings():
    from loadpath import subd, subdg2

    c = cube_cage(False, 1)
    c = Cage(c.V, [np.roll(q, i % 4) for i, q in enumerate(c.Q)])
    H = Hierarchy(c, subd.LEVEL + 1)
    caps = subdg2.cage_caps(H, c.V, 0.02)
    assert len(caps) == len(c.Q) and len({r for r, _ in caps.values()}) == 4
    X = H.limit()
    t = np.linspace(0, 1, H.G.shape[1])
    u, v = np.meshgrid(t, t, indexing="ij")
    outer = np.maximum(u, v) >= subdg2.size(*subdg2.DEFAULT)
    for q, (r, P) in caps.items():
        exact = X[np.rot90(H.G[q], r)[outer]]
        assert np.max(np.abs(subdg2.evaluate(P, u[outer], v[outer]) - exact)) < 1e-9

    # A tighter budget needs one more subdivision locally. If even
    # that blend is too large, keep the original fitted patches.
    fine = subdg2.cage_caps(H, c.V, 0.0005)
    assert fine.keys() == caps.keys()
    assert all(subdg2.rings(P) == subdg2.rings(caps[q][1]) + 1 for q, (_, P) in fine.items())
    assert not subdg2.cage_caps(H, c.V, 0.00002)

    # Here every star touches others across outer edges. A dart blocks
    # its own stars and the fitted boundary curves must propagate.
    dart = Cage(c.V, c.Q, sharp=c.E[:1])
    assert not subdg2.cage_caps(Hierarchy(dart, subd.LEVEL + 1), dart.V, 0.02)


def test_loop_follows_a_curve_and_stays_quads():
    cage = cube_cage(False, 2)
    L = Hierarchy(cage, 3).limit()
    top = L[(np.abs(L[:, 1] - 12) < 0.8) & (L[:, 2] > L[:, 2].max() - 12)]
    top = top[np.argsort(top[:, 0])][::6]
    new, rep = G.insert_loop(cage, top)
    assert len(new.Q) > len(cage.Q) and new.Q.shape[1] == 4
    assert rep["loopDeviation"] < 0.1 and rep["pulledToCurve"] > 0
    assert G.cage_to_step(new, TMP / "loop.step")["valid"]


def test_faces_in_and_inset_region():
    cage = cube_cage(True, 2)
    outline = np.array([[5, 5, 50], [35, 5, 50], [35, 35, 50], [5, 35, 50.0]])
    top = G.faces_in(cage, outline, (0, 0, -1))
    assert len(top) > 0 and np.allclose(cage.V[cage.Q[top]][:, :, 2].mean(1), 40, atol=1.0)
    ins = G.inset_region(cage, outline, (0, 0, -1), 0.5)
    assert ins is not None and len(ins.Q) > len(cage.Q) and G.cage_to_step(ins, TMP / "inset.step")["valid"]


def test_open_cage_is_refused():
    from loadpath.subd import CageTopologyError
    with pytest.raises(CageTopologyError):
        Cage(np.eye(4, 3), [[0, 1, 2, 3]])


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)


def test_crease_along_a_curve_marks_only_the_part_near_it():
    cage = cube_cage(False, 2)
    L = Hierarchy(cage, 3).limit()
    top = L[(np.abs(L[:, 1] - 12) < 0.8) & (L[:, 2] > L[:, 2].max() - 12)]
    top = top[np.argsort(top[:, 0])][::6]
    new, rep = G.crease_along(cage, top)
    assert rep["creaseEdges"] > 0 and rep["creaseDeviation"] < 0.1, rep
    assert len(new.sharp) == rep["creaseEdges"]
    assert G.cage_to_step(new, TMP / "crease.step", layout="cage")["valid"]
