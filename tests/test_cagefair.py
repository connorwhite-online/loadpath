"""cagefair: a rippled cage gets smoother within the move cap; creases stay put."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pytest

pytest.importorskip("OCP")
from test_cagestep import cube_cage

from loadpath import cagefair as F
from loadpath.subd import Cage


def rippled(creased=False, amp=0.06):
    c = cube_cage(creased, 3)
    V = c.V
    r = (V - V.mean(0)) / np.linalg.norm(V - V.mean(0), axis=1, keepdims=True)
    return c, Cage(V + amp * np.sin(V[:, [1]] * 0.9) * np.sin(V[:, [2]] * 0.8 + V[:, [0]] * 0.3) * r, c.Q, sharp=c.sharp)


def test_move_is_capped_and_energy_falls():
    _, r = rippled()
    L = F._laplacian(r)
    for cap in (0.1, 0.02):
        new, rep = F.fair(r, cap)
        assert rep["ok"] and rep["maxMove"] <= cap * (1 + 1e-9)
        e = lambda c: float(np.linalg.norm(L @ (L @ c.V)))
        assert e(new) < e(r)


def test_creased_box_stays_a_box():
    from loadpath.cagestep import cage_to_step
    import tempfile
    _, r = rippled(creased=True, amp=0.0)
    new, rep = F.fair(r, 0.1)
    assert rep["heldVertices"] == int((r.sharpness > 0).sum()) and rep["maxMove"] <= 0.1 * (1 + 1e-9)
    s = cage_to_step(new, Path(tempfile.mkdtemp()) / "b.step")
    assert s["volume"] == pytest.approx(64000, rel=1e-3) and s["valid"]


def test_wiggle_falls_on_the_stripe_grade():
    _, r = rippled()
    _, rep = F.fair(r, 0.1, grade=True)
    assert rep["after"]["classA"]["worst"]["wiggle"] < rep["before"]["classA"]["worst"]["wiggle"], rep
    assert rep["after"]["valid"]
