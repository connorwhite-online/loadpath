"""cagecreases: the cage edges along a box mesh's hard edges are found, and nothing else."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")
from test_cagestep import cube_cage

from loadpath import cagecreases as K


def box_and_cage():
    c = cube_cage(True, 2)                                   # vertices on the box's edges...
    from loadpath.subd import Cage
    c = Cage(c.V + np.array([0.6, -0.5, 0.4]) * (np.abs(c.V - 20) > 19.9), c.Q)     # ...nudged off them, and not creased
    m = trimesh.creation.box((40, 40, 40))
    m.apply_translation((20, 20, 20))
    return c, m


def test_the_twelve_box_edges_are_found_and_only_them():
    c, m = box_and_cage()
    pairs, rep = K.sharp_pairs(c, m)
    assert len(pairs) == 12 * 4, rep                         # four cage edges along each of the 12 edges
    mid = (c.V[pairs[:, 0]] + c.V[pairs[:, 1]]) / 2
    on = (np.isclose(mid, 0, atol=6) | np.isclose(mid, 40, atol=6)).sum(1)
    assert (on >= 2).all()                                   # each lies on an edge of the box (two coordinates at an extreme)


def test_snapping_puts_the_crease_on_the_box_edge():
    from loadpath.subd import Cage
    c, m = box_and_cage()
    pairs, rep, snapped = K.sharp_pairs(c, m, snap=True)
    vs = np.unique(pairs)
    x = snapped.V[vs]
    assert (np.isclose(x, 0, atol=1e-6) | np.isclose(x, 40, atol=1e-6)).sum(1).min() >= 2
    assert len(snapped.sharp) == len(pairs)


def test_a_smooth_mesh_has_no_hard_edges():
    c, _ = box_and_cage()
    pairs, rep = K.sharp_pairs(c, trimesh.creation.icosphere(3, 20.0))
    assert len(pairs) == 0


def test_min_chain_drops_fragments():
    c, m = box_and_cage()
    assert len(K.sharp_pairs(c, m, min_chain=48)[0]) == 48         # the twelve edges meet at corners: one chain of 48
    assert len(K.sharp_pairs(c, m, min_chain=49)[0]) == 0
