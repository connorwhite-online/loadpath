# ci-group: study
"""duct.py: the loss of a duct designed from its ports, against published coefficients (90-degree bends of Miller's
Internal Flow Systems 1990, cones, laminar friction in squares and rectangles), against airflow.py's laminar
solver, and the shape it hands over: its ports, its keep-outs, its wall and its ceilings."""
import math

import numpy as np
import pytest

from loadpath import duct


def _port(c, d, dia):
    return {"center": c, "direction": d, "diameter": dia}


ELBOW = [_port([0, 0, 0], [0, 0, -1], 40), _port([160, 0, 120], [1, 0, 0], 40)]


def _arc(rd, d):
    a = np.linspace(0, math.pi / 2, 200)
    return np.c_[rd * d * np.sin(a), rd * d * (1 - np.cos(a)), 0 * a]


def _air_flow(re, d):
    return re * 1.85e-5 / 1.18 * math.pi / 4 * d * 1e-3 * 60000


@pytest.mark.parametrize("aspect,fre", [(1.0, 56.91), (0.5, 62.19), (0.25, 72.93)])
def test_laminar_friction_in_rectangles(aspect, fre):
    # Shah & London 1978, fully developed: exact f Re on the hydraulic diameter; the round pipe's 64 comes with it
    dh = 2 * aspect / (1 + aspect)
    got = 100 * float(duct.friction(100.0, aspect=aspect, dh_over_root_a=dh / math.sqrt(aspect)))
    assert got == pytest.approx(fre, rel=0.05)
    assert float(duct.friction(100.0)) == pytest.approx(0.64)


# Miller's chart for a smooth 90-degree bend, friction along it included, as fitted in the open-source `fluids`
# package (bend_rounded_Miller, 1.x, read 2026-12-31): {(R/D, Re): K}
MILLER = {(1.5, 2e4): 0.331, (1.5, 1e5): 0.245, (2, 2e4): 0.287, (2, 1e5): 0.219, (3, 2e4): 0.276, (3, 1e5): 0.210,
          (5, 2e4): 0.336, (5, 1e5): 0.256, (1, 1e5): 0.308}


@pytest.mark.parametrize("rd,re", MILLER)
def test_turbulent_bends_match_millers(rd, re):
    """Through rate(), on the bend's own arc: the bend finder, the friction split and Ito's fit together."""
    r = duct.rate(_arc(rd, 50.0), math.pi / 4 * 2500, _air_flow(re, 50.0), entry="developed")
    assert r["bends"][0]["turn"] == pytest.approx(90, abs=1.5)
    assert r["lossCoefficient"] == pytest.approx(MILLER[rd, re], rel=0.15)


@pytest.mark.parametrize("angle,k", [(15, 0.094), (20, 0.135)])
def test_turbulent_widening_matches_millers_cone(angle, k):
    length = 10 / math.tan(math.radians(angle / 2))                   # 40 to 60 mm
    x = np.linspace(0, length, 200)
    area = math.pi / 4 * (40 + 20 * x / length) ** 2
    r = duct.rate(np.c_[x, 0 * x, 0 * x], area, _air_flow(1e5, 40.0), entry="developed")
    assert r["lossCoefficient"] == pytest.approx(k, rel=0.15)


@pytest.mark.parametrize("ports,re", [([_port([0, 0, 0], [0, 0, -1], 10), _port([35, 0, 40], [1, 0, 0], 10)], 200),
                                      ([_port([0, 0, 0], [-1, 0, 0], 10), _port([70, 20, 0], [1, 0, 0], 10)], 100)])
def test_designed_duct_matches_the_laminar_solver(ports, re):
    d = duct.design({"ports": ports, "flow": _air_flow(re, 10.0)})
    r = duct.solve_laminar(d, cells=12)
    assert r["converged"]
    assert r["ratio"] == pytest.approx(1.0, abs=0.15)


def test_design_beats_a_plain_elbow_and_prints_in_powder():
    flow = 600
    d = duct.design({"ports": [_port([0, 0, 0], [-1, 0, 0], 30), _port([100, 100, 0], [0, 1, 0], 30)], "flow": flow})
    arc = _arc(1.5, 30.0)
    lead = np.linspace(0, 55, 60)[:-1]
    plain = np.r_[np.c_[lead, 0 * lead, 0 * lead], arc + [55, 0, 0], np.c_[100 + 0 * lead, 45 + lead + 55 / 59, 0 * lead]]
    assert d.report["totalPressureLoss"] < 0.8 * duct.rate(plain, math.pi / 4 * 900, flow)["totalPressureLoss"]
    assert np.allclose(d.path[[0, -1]], [[0, 0, 0], [100, 100, 0]], atol=1e-6)
    assert np.allclose(np.linalg.norm(d.inner[[0, -1]], axis=2), 15)
    ok = duct.check(d)
    assert ok["ok"], ok["problems"]


def test_big_level_run_gets_a_raised_crown_in_fdm_only():
    spec = {"ports": [_port([0, 0, 0], [-1, 0, 0], 40), _port([250, 60, 0], [1, 0, 0], 40)], "flow": 600, "build": [0, 0, 1]}
    d = duct.design({**spec, "process": "fdm"})
    ok = duct.check(d)
    assert ok["ok"], ok["problems"]
    assert d.report["raisedCrown"] > 0.1
    bare = duct.design({**spec, "process": "sls"})
    assert bare.report["raisedCrown"] < 1e-6
    bare.process = "fdm"                                              # left round, the same run would not build
    assert duct._ceilings(bare)["unbuildableArea"] > 1.0


def test_goes_round_a_keepout_and_keeps_rectangular_ports():
    from loadpath.shapes import shape_from_spec
    ball = {"type": "sphere", "center": [60, 0, 0], "r": 15}
    d = duct.design({"ports": [{"center": [0, 0, 0], "direction": [-1, 0, 0], "size": [20, 10], "across": [0, 1, 0]},
                               {"center": [120, 0, 0], "direction": [1, 0, 0], "size": [20, 10], "across": [0, 0, 1]}],
                     "flow": 100, "keepOut": [ball], "clearance": 1.0})
    assert shape_from_spec(ball).sdf(d.mesh.vertices).min() > 0.9
    end = d._loops(d.inner)[-1]
    assert np.allclose(np.ptp(end, axis=0), [0, 10, 20], atol=0.02)
    assert d.mesh.is_watertight and d.mesh.volume > 0


def test_says_no_when_nothing_fits_and_when_the_spec_is_wrong():
    tight = [_port([0, 0, 0], [-1, 0, 0], 20), _port([0, 22, 0], [-1, 0, 0], 20)]
    box = {"type": "box", "min": [0, -20, -15], "max": [30, 50, 15]}
    with pytest.raises(ValueError, match="no duct fits"):
        duct.design({"ports": tight, "flow": 300, "envelope": box})
    with pytest.raises(ValueError, match="unknown duct field"):
        duct.design({"ports": ELBOW, "flow": 1, "bend": 3})
    with pytest.raises(ValueError, match="laminar"):
        duct.solve_laminar(duct.design({"ports": ELBOW, "flow": 600}))
