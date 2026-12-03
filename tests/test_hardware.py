"""Bought hardware against the solve's reactions (hardware.py) and the joint's separation (jointcap.py).
The expected numbers are hand arithmetic from the textbook formulas (ISO 281, ISO 76, Shigley ch. 6-8).
Run: python3 tests/test_hardware.py (or pytest)."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pytest

from loadpath import hardware as hw
from loadpath import spec

STUDY = {"designSpace": {"type": "box", "min": [0, 0, 0], "max": [10, 10, 10]},
         "supports": [{"shape": {"type": "box", "min": [-1, -1, -1], "max": [1, 11, 11]}}],
         "loadCases": [{"name": "pull", "loads": [{"shape": {"type": "box", "min": [9, 0, 0], "max": [10, 10, 10]},
                                                   "force": [0, 0, -1]}]}],
         "material": "pla", "goal": {"safetyFactor": 2}}


def _react(force, name="seat", extra=()):
    return [{"support": name, "cases": [{"name": "pull", "force": list(force)}, *extra]}]


def test_bearing_life_is_iso_281():
    assert abs(hw.bearing_life(10000, 2000, "ball") - 125.0) < 1e-9            # (C/P)^3 million revolutions
    assert abs(hw.bearing_life(10000, 2000, "ball", 0.95) - 80.0) < 1e-9       # a1 = 0.64
    assert abs(hw.bearing_life(10000, 2000, "roller") - 5 ** (10 / 3)) < 1e-9
    assert abs(125e6 / (60 * 1800) - 1157.4) < 0.1                             # hours at 1800 rpm
    assert abs(hw.bearing_static(5000, 2000) - 2.5) < 1e-12
    with pytest.raises(ValueError):
        hw.bearing_life(1, 1, "ball", 0.93)


def test_bearing_row_reads_the_worst_case_and_names_a_short_life():
    s = spec.study_from_dict({**STUDY, "hardware": [
        {"id": "b1", "type": "bearing", "support": "seat", "axis": [0, 0, 1], "dynamicRating": 10000,
         "staticRating": 5000, "rpm": 1800, "hours": 2000}]})
    rows, warns = hw.hardware_rows(s, _react([1200, 1600, 0]), 1.0)          # 2000 N radial
    r = rows[0]
    assert abs(r["radial"] - 2000) < 1e-9 and r["axial"] == 0
    assert abs(r["L10Hours"] - 1157.4) < 0.1 and abs(r["lifeMargin"] - 1157.4 / 2000) < 1e-3
    assert abs(r["staticFactor"] - 2.5) < 1e-9
    assert r["margin"] == pytest.approx(r["lifeMargin"]) and any("rating life" in w for w in warns), warns
    # a gentler load passes silently, and the preload case is not a duty
    rows2, warns2 = hw.hardware_rows(s, _react([300, 400, 0], extra=[{"name": "preload", "force": [0, 0, 9e9]}]), 1.0)
    assert rows2[0]["margin"] > 1 and not warns2, (rows2, warns2)


def test_bearing_with_axial_load_asks_for_the_catalogue_factors():
    s = spec.study_from_dict({**STUDY, "hardware": [
        {"id": "b1", "type": "bearing", "support": "seat", "axis": [0, 0, 1], "dynamicRating": 10000}]})
    _, warns = hw.hardware_rows(s, _react([0, 100, 400]), None)
    assert any("catalogue" in w for w in warns), warns


def test_pin_is_bending_plus_transverse_shear():
    sig, tau, vm = hw.pin_static(1000.0, 10.0, 20.0, "cantilever", 1)
    assert abs(sig - 32 * 20000 / (math.pi * 1000)) < 1e-9 and abs(sig - 203.72) < 0.01
    assert abs(tau - 4 * 1000 / (3 * math.pi * 25)) < 1e-9 and abs(tau - 16.97) < 0.01
    assert abs(vm - math.sqrt(sig ** 2 + 3 * tau ** 2)) < 1e-9 and abs(vm - 205.8) < 0.1
    # simply supported, load at mid-span: a quarter of F L; double shear halves the shear
    sig2, tau2, _ = hw.pin_static(1000.0, 10.0, 20.0, "simple", 2)
    assert abs(sig2 - sig / 4) < 1e-9 and abs(tau2 - tau / 2) < 1e-9


def test_marin_endurance_and_shaft_goodman():
    # Se = 0.5 Sut ka kb ke: Sut 690, machined, d 32 mm, 99%: ka 0.798, kb 0.856, ke 0.814 -> 191.8 MPa
    assert abs(hw.marin_endurance(690.0, 32.0, "machined", 0.99) - 191.8) < 1.0
    # fully reversed bending alone: n = Se / (32 Kf M / pi d^3)
    M, d = 100000.0, 30.0
    n, Se = hw.shaft_fatigue(d, 690.0, Ma=M)
    assert abs(n - Se / (32 * M / (math.pi * d ** 3))) < 1e-6 * n
    # a steady torque alone: Goodman on the mean line, n = Sut / (sqrt(3) 16 T / pi d^3)
    n2, _ = hw.shaft_fatigue(d, 690.0, Tm=80000.0)
    assert abs(n2 - 690.0 / (math.sqrt(3) * 16 * 80000 / (math.pi * d ** 3))) < 1e-6 * n2


def test_pin_row_flags_a_weak_pin_by_its_criterion():
    s = spec.study_from_dict({**STUDY, "hardware": [
        {"id": "p", "type": "pin", "support": "seat", "diameter": 3, "lever": 15, "yield": 250,
         "ultimate": 400, "rotating": True}]})
    rows, warns = hw.hardware_rows(s, _react([0, 0, 300]), 2.0)
    r = rows[0]
    assert r["yieldMargin"] < 2 and "von Mises" in r["criterion"] and "fatigueMargin" in r
    assert any("(pin)" in w for w in warns), warns
    # a pin with no matching support says so rather than reading nothing
    _, warns2 = hw.hardware_rows(s, _react([0, 0, 300], name="other"), 2.0)
    assert any("no support named" in w for w in warns2)


def test_joint_constant_and_separation():
    # frustum on a steel member, d 10, L 20, bearing face 1.5 d: Shigley 8-20 by hand = 4.55e6 N/mm
    km = hw.frustum_stiffness(205000.0, 10.0, 20.0, 15.0)
    assert abs(km - 4.55e6) / 4.55e6 < 0.01, km
    C, kb, km2 = hw.joint_constant(10.0, 20.0, 15.0, 205000.0)
    assert abs(kb - math.pi * 25 * 205000 / 20) < 1e-6 and abs(C - kb / (kb + km2)) < 1e-12 and 0 < C < 0.5
    # a soft (plastic) clamped part: the screw is the stiff one and takes most of an external load
    C_soft, _, _ = hw.joint_constant(10.0, 20.0, 15.0, 2000.0)
    assert C_soft > C
    assert abs(hw.separation_margin(1000.0, 400.0, 0.2) - 1000 / 320) < 1e-12


def test_screw_row_gives_the_separation_margin():
    from loadpath.jointcap import joint_capacity
    f = {"id": "s1", "size": "M5", "seat": [0, 0, 10], "direction": "-z", "grip": 10, "end": "face"}
    d = {"name": "j", "designSpace": {"type": "box", "min": [-20, -20, 0], "max": [20, 20, 10]}, "fasteners": [f],
         "supports": [{"region": "s1-bore", "fix": "xy"}],
         "loadCases": [{"name": "pull", "loads": [{"shape": {"type": "box", "min": [15, -5, 0], "max": [20, 5, 10]},
                                                   "force": [0, 0, 50]}]}],
         "material": "pla", "goal": {"safetyFactor": 2}}
    st = spec.study_from_dict(d)
    react = [{"support": "s1-bore", "cases": [{"name": "pull", "force": [0, 0, 400.0]},
                                              {"name": "preload", "force": [0, 0, 9e9]}]}]
    rows, warns = joint_capacity(st, react, 2.0)
    r = rows[0]
    assert 0 < r["jointConstant"] < 1 and r["separationMargin"] > 0
    pre = st.joints[0]["preload"]
    from loadpath.durability import clamp_retention
    want = clamp_retention(st.material, getattr(st, "durability", None)) * pre / (400.0 * (1 - r["jointConstant"]))
    assert abs(r["separationMargin"] - want) < 1e-6 * want
    big = [{"support": "s1-bore", "cases": [{"name": "pull", "force": [0, 0, 5000.0]}]}]
    _, warns2 = joint_capacity(st, big, 2.0)
    assert any("opens at" in w for w in warns2), warns2


def test_report_carries_the_hardware_rows_from_a_real_solve():
    import trimesh
    from loadpath.verify import verify_part
    d = {"designSpace": {"type": "box", "min": [0, 0, 0], "max": [100, 10, 10]},
         "supports": [{"shape": {"type": "box", "min": [-1, -1, -1], "max": [0.01, 11, 11]}}],
         "loadCases": [{"name": "tip", "loads": [{"shape": {"type": "box", "min": [99, -1, -1], "max": [101, 11, 11]},
                                                   "force": [0, 0, -10]}]}],
         "material": {"E": 2000, "nu": 0.3, "strength": 50, "density": 1.2}, "goal": {"safetyFactor": 2},
         "resolution": {"pitch": 2.0},
         "hardware": [{"id": "dowel", "type": "pin", "support": "supports[0]", "diameter": 2, "lever": 8,
                       "yield": 250}]}
    bar = trimesh.creation.box(extents=[100, 10, 10])
    bar.apply_translation([50, 5, 5])
    rep = verify_part(spec.study_from_dict(d), bar, max_cells=20_000, refine=0)
    r = rep["hardware"][0]
    assert abs(r["force"] - 10.0) < 1e-3 and r["id"] == "dowel"
    sig = 32 * 10 * 8 / (math.pi * 8)
    assert abs(r["bending"] - sig) < 1e-3 * sig and r["yieldMargin"] > 2


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok", name)
            except Exception as exc:     # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(exc))
    sys.exit(1 if fails else 0)
