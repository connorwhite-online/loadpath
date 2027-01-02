# ci-group: enclosure
"""Vents: the flow against closed forms, and what stands in one named."""
import math

import numpy as np
import pytest
import trimesh

from loadpath import interiorvents as V
from loadpath.convection import air_properties
from loadpath.cooling import CD, G
from loadpath.interior import _Reading, grade


def box(lo, hi):
    return trimesh.creation.box(bounds=[lo, hi])


def _pull(h):
    (ro, *_), (ri, *_), (rm, *_) = (air_properties(t) for t in (25.0, 35.0, 30.0))
    return math.sqrt((ro - ri) / rm * G * h)           # sqrt(g' H), m/s


def test_two_vents_and_one_tall_opening_pass_what_their_closed_forms_say():
    big = {"area": 1e4, "edge": 400.0, "depth": 0.0}
    q, each = V.flow([{**big, "z": (0, 0)}, {**big, "z": (1000, 1000)}], 35.0)
    assert q == pytest.approx(CD * 0.01 * _pull(1.0), rel=0.01) and each[0] == pytest.approx(-each[1])
    tall = {"area": 1e5, "edge": 2200.0, "depth": 0.0, "z": (0, 1000)}              # Brown & Solvason 1962
    assert V.flow([tall], 35.0)[0] == pytest.approx(CD * 0.1 / 3 * _pull(1.0), rel=0.01)
    assert V.flow([{**big, "z": (5, 5)}], 35.0)[0] == 0.0                            # one level: nothing drives it
    # a small hole is viscous: Sampson's 3 mu Q / r^3 is its whole resistance when slow, and a slot's depth adds 12 mu L / (w^3 l)
    mu = float(air_properties(30.0)[3])
    assert V.resistance(math.pi, 2 * math.pi, 0.0)[0] == pytest.approx(3 * mu / 1e-9)
    thin, deep = (V.resistance(40.0, 84.0, L)[0] for L in (0.0, 2.0))
    w, ln = 21 - math.sqrt(21 ** 2 - 40), 40 / (21 - math.sqrt(21 ** 2 - 40))
    assert deep - thin == pytest.approx(12 * mu * 2e-3 / (w ** 3 * ln * 1e-12), rel=1e-6)


def _product(*behind, watts=1.0, **more):
    """A 60 x 40 x 30 box of 2 mm, a slot low in one side and one high in the other, a board that makes heat between them."""
    shell = trimesh.boolean.difference([box((0, 0, 0), (60, 40, 30)), box((2, 2, 2), (58, 38, 28)),
                                        box((-1, 10, 5), (3, 30, 8)), box((57, 10, 22), (61, 30, 25))], engine="manifold")
    part = trimesh.boolean.union([shell, *behind], engine="manifold") if behind else shell
    return {"name": "box", "parts": [{"id": "case", "shape": part, "material": "petg", "process": "fdm"}],
            "components": [{"id": "board", "shape": box((15, 10, 14), (45, 30, 16)), "watts": watts, **more}],
            "openings": [{"id": "vent-low", "shape": box((-1, 10, 5), (3, 30, 8)), "inward": "+x"},
                         {"id": "vent-high", "shape": box((57, 10, 22), (61, 30, 25)), "inward": "-x"}]}


def _rows(p):
    return {q["subject"]: q for q in V.vents(_Reading(p, None))["rows"]}


def test_open_vents_pass_and_cool_the_part():
    got = _rows(_product())
    assert got["vent-low: air"]["value"] == pytest.approx(1.0, abs=0.02) and got["vent-low: air"]["verdict"] == "pass"
    heat = got["board: heat"]
    assert heat["verdict"] == "info" and heat["flow"] > 0 and heat["value"] < heat["sealed"]
    assert _rows(_product(maxTemp=200.0))["board: heat"]["verdict"] == "pass"
    assert _rows(_product(maxTemp=30.0))["board: heat"]["verdict"] == "fail"
    # a cell makes none and sits in the same air: it is held to its own limit by that, and a second source warms them all
    p = _product(maxTemp=200.0)
    p["components"] += [{"id": "cell", "shape": box((20, 12, 18), (40, 28, 21)), "maxTemp": 45.0}]
    one = _rows(p)
    p["components"] += [{"id": "amp", "shape": box((20, 12, 9), (40, 28, 11)), "watts": 3.0}]
    two = _rows(p)
    assert one["cell: heat"]["verdict"] == "pass" and one["cell: heat"]["value"] < one["board: heat"]["value"]
    assert two["cell: heat"]["verdict"] == "fail" and two["board: heat"]["value"] > one["board: heat"]["value"] + 10


def test_a_wall_right_behind_a_vent_is_named_and_one_farther_off_is_not():
    near = _rows(_product(box((2.3, 1, 1), (3.5, 39, 12))))["vent-low: air"]
    # 0.3 mm off the wall: edge x 0.3 of the slot's 60 mm2
    assert near["by"] == "case" and near["value"] == pytest.approx(46 * 0.3 / 60, abs=0.08)
    far = _rows(_product(box((5, 1, 1), (6.2, 39, 12))))["vent-low: air"]
    assert far["value"] == pytest.approx(1.0, abs=0.02)


def test_a_vent_into_a_closed_pocket_fails():
    pocket = box((1, 8, 3), (12, 32, 12)).difference(box((2, 9.5, 4.5), (10.5, 30.5, 10.5)), engine="manifold")
    pocket = pocket.difference(box((-1, 10, 5), (3, 30, 8)), engine="manifold")
    got = _rows(_product(pocket))
    assert got["vent-low: air"]["verdict"] == "fail" and "no air that the board stands in" in got["vent-low: air"]["why"]
    assert got["vent-high: air"]["verdict"] == "pass" and "vent-low" not in got["board: heat"]["why"]


def test_the_interior_report_has_the_measure_and_a_product_without_vents_or_heat_is_not_judged():
    p = _product()
    assert next(m for m in grade(p)["measures"] if m["id"] == "vents")["verdict"] == "pass"
    for c in p["components"]:
        c.pop("watts")
    p["openings"] = []
    m = V.vents(_Reading(p, None))
    assert m["verdict"] == "info" and m["judged"] == 0
