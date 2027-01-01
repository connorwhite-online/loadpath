# ci-group: resurface
"""The wall of a hole the body stands all round is the hole's, whole (#217): reconstruct._holes_carried."""
import numpy as np
import pytest

pytest.importorskip("manifold3d")

import loadpath.reconstruct as rc  # noqa: E402
from loadpath.domain import build_domain  # noqa: E402
from loadpath.shapes import shape_from_spec  # noqa: E402
from loadpath.spec import study_from_dict  # noqa: E402


def _z(x, y, z0, z1, r):
    return {"type": "cylinder", "p0": [x, y, z0], "p1": [x, y, z1], "r": r}


HEADS = [(8.3, 7.9), (17.9, 8.4)]
RAW = {
    "name": "bolt face", "material": "alsi10mg", "process": {"type": "lpbf"}, "minMember": 3.0,
    "designSpace": [{"type": "box", "min": [0, 0, 0], "max": [26, 16, 12]}],
    "preserve": [{"id": "far", "shape": {"type": "box", "min": [0, 0, 0], "max": [3.2, 16, 3.2]}}],
    "keepOut": [{"id": "bolts", "shape": {"type": "union", "shapes": [s for x, y in HEADS
                                                                     for s in (_z(x, y, -1, 4, 1.5), _z(x, y, 4, 13, 2.7))]}}],
    "supports": [{"region": "far"}],
    "loadCases": [{"name": "push", "loads": [{"shape": {"type": "box", "min": [24, 0, 0], "max": [26, 16, 12]}, "force": [0, 0, -100]}]}],
    "goal": {"volumeFraction": 0.5}, "resolution": {"pitch": 1.6},
}


def _wall(st, d, x):
    """Share of the counterbores' walls that are there: points 0.1 mm behind them, off the floor and the mouth."""
    mesh, info = rc.reconstruct(st, d, x)
    assert info["watertight"] and info["bodies"] == 1
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    p = np.concatenate([np.column_stack([cx + 2.8 * np.cos(a), cy + 2.8 * np.sin(a), np.full(72, z)]) for cx, cy in HEADS for z in (5, 6.5, 8, 9.5)])
    return float(mesh.contains(p).mean())


def test_a_solid_block_keeps_its_counterbores_whole(monkeypatch):      # FAILS: the second hole is opened 0.7 mm wide (see the commit)
    st = study_from_dict(RAW)
    d = build_domain(st)
    x = np.ones(d.n_elem)
    assert _wall(st, d, x) == 1.0
    monkeypatch.setattr(rc, "HOLE_CARRY", 0)
    torn = _wall(st, d, x)
    print(torn)
    assert torn < 0.97


def test_a_face_the_body_only_stands_beside_is_left_alone():
    """A web beside the hole's wall, not round it: run on, its rounded edge would be cut to a feather."""
    st = study_from_dict(RAW)
    d = build_domain(st)
    c = d.mesh.elem_centers()
    grid = d.full_grid((c[:, 1] > 9.0).astype(float))
    holes = [k.shape for k in st.keep_out]
    assert np.array_equal(rc._holes_carried(grid, d, holes, []), grid)
    full = d.full_grid(np.ones(d.n_elem))
    assert (rc._holes_carried(full, d, holes, []) != full).any()
    block = shape_from_spec({"type": "box", "min": [0, 0, 0], "max": [26, 16, 12]})
    assert np.array_equal(rc._holes_carried(full, d, holes, [block]), full)      # a drawn wall is exact without
