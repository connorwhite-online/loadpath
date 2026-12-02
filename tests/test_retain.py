"""retain: a cage of preserved material round an object, open only where the
object is put in (docs/GENERAL-DESIGN.md gap 12m).  Run: python3 tests/test_retain.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loadpath import spec


def _study(**kw):
    d = {"name": "h", "designSpace": {"type": "box", "min": [-30, -15, -70], "max": [30, 15, 0]},
         "retain": [{"object": {"type": "cylinder", "center": [0, 0, -55], "axis": "y", "length": 34, "r": 4},
                     "open": ["+x", "+z"], "wall": 2, **kw}],
         "supports": [{"region": {"type": "box", "min": [-30, -15, -1], "max": [30, 15, 0]}}],
         "loadCases": [{"loads": [{"region": {"type": "box", "min": [-4, -5, -59], "max": [4, 5, -51]},
                                   "force": [0, 0, -60]}]}],
         "material": "PETG", "goal": {"safetyFactor": 2}}
    return spec.study_from_dict(d)


def test_cage_closed_except_open():
    st = _study()
    cage = next(r for r in st.preserve if r.id == "retain-0")
    below, above, east, west_in = (0, 0, -60), (0, 0, -50), (8, 0, -55), (-5, 0, -55)
    sd = cage.shape.sdf(np.array([below, above, east, west_in], float))
    assert sd[0] < 0 and sd[3] < 0, sd      # below and beside it: material
    assert sd[1] > 0 and sd[2] > 0, sd      # the +z and +x ways stay open
    assert any(r.id == "retain-0-object" for r in st.keep_out)


def test_needs_a_wall():
    try:
        _study(wall=None)
    except ValueError as e:
        assert "wall" in str(e)
    else:
        raise AssertionError("no wall and no minMember should refuse")


def test_travelling_load_turns_with_its_patch():
    d = {"name": "w", "designSpace": {"type": "cylinder", "center": [0, 0, 0], "axis": "z", "length": 6, "r": 20},
         "keepOut": [{"id": "bore", "shape": {"type": "cylinder", "center": [0, 0, 0], "axis": "z", "length": 8,
                                              "r": 4}}],
         "supports": [{"region": "bore"}],
         "loadCases": [{"name": "rope", "loads": [{"shape": {"type": "box", "center": [18, 0, 0], "size": [4, 4, 6]},
                                                   "force": [0, -40, 0], "travel": {"about": "z", "steps": 4}}]}],
         "material": "PETG", "goal": {"safetyFactor": 2}}
    st = spec.study_from_dict(d)
    assert [c.name for c in st.load_cases] == ["rope@0", "rope@90", "rope@180", "rope@270"]
    f = np.array([c.loads[0].force for c in st.load_cases])
    assert np.allclose(f[1], [40, 0, 0], atol=1e-6) and np.allclose(f[2], [0, 40, 0], atol=1e-6), f
    lo1 = st.load_cases[1].loads[0].shape.bounds()[0]
    assert np.allclose(lo1, [-2, 16, -3], atol=1e-6), lo1     # the patch is at +y


def test_tet_reading_judges_the_raster_across_the_lines():
    from loadpath.crosscheck import _equivalent

    sig = np.array([[10.0, 0, 0, 0, 0, 0]])           # 10 MPa along x
    assert abs(_equivalent(sig, 1.0)[0] - 10.0) < 1e-9
    across_x = _equivalent(sig, 1.0, ([1.0, 0, 0], 0.7))[0]
    along = _equivalent(sig, 1.0, ([0, 1.0, 0], 0.7))[0]
    assert abs(across_x - 10.0 / 0.7) < 1e-9, across_x   # lines across x: read against 0.7 of the strength
    assert abs(along - 10.0) < 1e-9, along               # lines along x: von Mises only


TESTS = [test_tet_reading_judges_the_raster_across_the_lines, test_cage_closed_except_open, test_needs_a_wall, test_travelling_load_turns_with_its_patch]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print("ok", t.__name__)
