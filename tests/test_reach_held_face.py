# ci-group: study
"""A part reaches what holds or loads it on every grid, not only where the grid happens to end on it (#293)."""
from dataclasses import replace

import numpy as np
import pytest

from loadpath.domain import build_domain
from loadpath.reconstruct import reconstruct
from loadpath.shapes import shape_from_spec
from loadpath.spec import study_from_dict
from loadpath.study import run_study


def _box(lo, hi):
    return {"type": "box", "min": lo, "max": hi}


def _round(x, z, r, y=30):
    return {"type": "cylinder", "center": [x, 0, z], "axis": "y", "length": y, "r": r}


def _study(pitch, supports, bores=(), iterations=8):
    return study_from_dict({
        "name": "arm", "material": "petg", "process": {"type": "fdm"}, "minMember": 3.0,
        "designSpace": [_box([0, -8, 0], [60, 8, 30])],
        "preserve": [{"id": "eye", "shape": _round(52, 15, 7, 16)},
                     *([{"id": "pad", "shape": _box([0, -8, 0], [6, 8, 6])}] if supports[0].get("region") == "pad" else [])],
        "keepOut": [{"id": "pin", "shape": _round(52, 15, 3.5)}, *bores],
        "supports": supports, "loadCases": [{"name": "hang", "loads": [{"region": "pin", "force": [0, 0, -200]}]}],
        "goal": {"volumeFraction": 0.3}, "maxIterations": iterations, "resolution": {"pitch": pitch}})


def _wall(depth):
    return [{"shape": _box([-1, -9, -1], [depth, 9, 31])}]


def _clamped(d):
    """Free cells held at every corner: nothing in them can strain, so the optimizer empties them."""
    return int((d.fixed.reshape(-1, 3).all(axis=1)[d.mesh.enode].all(axis=1) & ~d.preserve).sum())


# the grid's end plane stands 0, 0.9 and 1.35 mm off the wall; at 2.7 past the region drawn for it
@pytest.mark.parametrize("pitch", [2.0, 2.29, 2.73])
@pytest.mark.parametrize("depth", [0.5, 4.0])
def test_a_wall_holds_the_part_by_its_face(pitch, depth):
    d = build_domain(_study(pitch, _wall(depth)))
    assert _clamped(d) == 0
    assert d.mesh.node_xyz[d.support_nodes][:, 0].min() < 1e-9


@pytest.mark.parametrize("pitch", [2.0, 2.29, 2.73])
def test_a_load_presses_the_face_not_the_layer_behind_it(pitch):
    st = _study(pitch, _wall(0.5))
    st.load_cases[0].loads[0] = replace(st.load_cases[0].loads[0], region=None,
                                        shape=shape_from_spec(_box([20, -9, 27], [45, 9, 31])))
    d = build_domain(st)
    z = d.mesh.node_xyz[:, 2]
    assert z[np.abs(d.loads[0]).reshape(-1, 3).sum(axis=1) > 0].min() > z.max() - 1e-9


def test_a_face_drawn_as_a_pad_is_held_whole():
    # preserved cells are there whatever they carry, so a check's and the optimizer's hold agree on them
    st = _study(2.0, [{"region": "pad"}])
    d = build_domain(st)
    inside = st.region_shape("pad")[0].sdf(d.mesh.node_xyz) <= 1e-9
    drawn = np.zeros(d.mesh.n_nodes, bool)
    drawn[d.mesh.enode[d.preserve].ravel()] = True
    assert d.support_nodes[inside & drawn].all()


@pytest.mark.parametrize("pitch", [2.184, 2.289])
def test_the_part_reaches_its_wall(pitch):
    part = run_study(_study(pitch, _wall(4.0))).outcomes[0].mesh
    assert part.bounds[0][0] == pytest.approx(0.0, abs=1e-3)        # 2.8 mm before


@pytest.mark.parametrize("pitch", [2.1, 2.289])
def test_material_beside_a_held_bore_reaches_it(pitch):
    st = _study(pitch, [{"region": "b"}], [{"id": "b", "shape": _round(8, 15, 4)}])
    d = build_domain(st)
    part = reconstruct(st, d, np.ones(d.mesh.n_elem))[0]
    v = part.vertices[np.abs(part.vertices[:, 1]) < 5]
    off = st.region_shape("b")[0].sdf(v)
    off = off[off < 0.75 * pitch]                   # the wall round the bore
    assert np.median(off) < 0.03 * pitch            # 0.2 of a cell before
    assert off.max() < 0.15 * pitch                 # half the step the surface is drawn on
