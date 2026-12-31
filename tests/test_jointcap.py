"""Joint capacity: a screw's reaction against what it holds (docs/GENERAL-DESIGN.md gap 9).
Run: python3 tests/test_jointcap.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loadpath import spec
from loadpath.jointcap import joint_capacity


def _study(grade=None, end="face", **options):
    f = {"id": "s1", "size": "M5", "seat": [0, 0, 10], "direction": "-z", "grip": 10, "end": end}
    f.update(options)
    if grade:
        f["grade"] = grade
    d = {"name": "j", "designSpace": {"type": "box", "min": [-20, -20, 0], "max": [20, 20, 10]},
         "fasteners": [f], "supports": [{"region": "s1-bore", "fix": "xy"}],
         "loadCases": [{"name": "pull", "loads": [{"shape": {"type": "box", "min": [15, -5, 0], "max": [20, 5, 10]},
                                                   "force": [0, 0, 50]}]}],
         "material": "pla", "goal": {"safetyFactor": 2}}
    return spec.study_from_dict(d)


def _react(force):
    return [{"support": "s1-bore", "cases": [{"name": "pull", "force": force}, {"name": "preload", "force": [0, 0, 9e9]}]}]


def test_shear_reads_the_screw_not_the_preload_case():
    st = _study()
    rows, warns = joint_capacity(st, _react([100.0, 0, 0]), 2.0)
    r = rows[0]
    area = 0.25 * np.pi * (0.83 * 5) ** 2
    assert abs(r["shearLimit"] - 0.6 * 400 * area) < 1e-6
    assert abs(r["margin"] - r["shearLimit"] / 100.0) < 1e-6 and r["case"] == "pull"
    assert not [w for w in warns if 'slips' not in w]    # an M5 class 4.8 holds ~3 kN across: 100 N is fine


def test_a_small_overloaded_screw_is_named():
    st = _study()
    rows, warns = joint_capacity(st, _react([2500.0, 0, 0]), 2.0)
    assert rows[0]["margin"] < 2.0 and any("fasteners[].grade" in w for w in warns), (rows, warns)
    st88 = _study("8.8")
    rows2, warns2 = joint_capacity(st88, _react([2500.0, 0, 0]), 2.0)
    assert rows2[0]["margin"] > 1.9 * rows[0]["margin"], (rows, rows2)   # class 8.8 holds twice the shear


def test_thread_strip_in_the_part():
    st = _study(end="thread")
    rows, _ = joint_capacity(st, _react([0, 0, 400.0]), 2.0)
    assert rows[0].get("stripLimit", 0) > 0
    assert rows[0]["limitedBy"] in ("screw", "thread strip")


def test_slip_is_named_when_the_clamp_cannot_hold_it():
    st = _study()
    rows, warns = joint_capacity(st, _react([5000.0, 0, 0]), 1.0)
    r = rows[0]
    assert r["slipLimit"] > 0 and r["slips"] and r["frictionAssumed"], r
    assert any("slips" in w for w in warns), warns
    rows2, _ = joint_capacity(st, _react([5.0, 0, 0]), 1.0)
    assert not rows2[0]["slips"], rows2


def test_insert_pullout_carries_citation_and_fresh_preload():
    rating = {"force": 900, "source": "Synthetic test fixture, specimen A"}
    st = _study(end="thread", insert=7, preload=100, insertPullout=rating)
    rows, warns = joint_capacity(st, _react([0, 0, -500]), 2)
    row = rows[0]
    assert row["limitedBy"] == "insert pull-out" and row["margin"] == 1.5
    assert row["insertPullout"] == {**rating, "case": "pull", "demand": 600, "preload": 100, "margin": 1.5}
    assert "stripLimit" not in row
    assert any("insert pull-out margin 1.50" in w for w in warns)


def test_insert_reports_its_own_worst_case_when_shear_governs():
    rating = {"force": 900, "source": "Synthetic test fixture, specimen B"}
    st = _study(end="thread", insert=7, preload=0, insertPullout=rating)
    unloaded, _ = joint_capacity(st, _react([100, 0, 0]), 2)
    assert unloaded[0]["insertPullout"]["margin"] is None
    reactions = _react([0, 0, 300])
    reactions[0]["cases"].append({"name": "side", "force": [3500, 0, 0]})
    rows, _ = joint_capacity(st, reactions, 2)
    assert rows[0]["case"] == "side" and rows[0]["limitedBy"] == "screw"
    assert rows[0]["insertPullout"]["case"] == "pull"
    assert rows[0]["insertPullout"]["margin"] == 3


def test_insert_does_not_hide_screw_or_slip_warning():
    rating = {"force": 300, "source": "Synthetic test fixture, specimen C"}
    st = _study(end="thread", insert=7, preload=100, insertPullout=rating)
    reactions = _react([0, 0, 500])
    reactions[0]["cases"].append({"name": "side", "force": [3500, 0, 0]})
    rows, warns = joint_capacity(st, reactions, 2)
    assert rows[0]["limitedBy"] == "insert pull-out"
    assert any("screw in case 'side'" in w for w in warns)
    assert any("slips" in w and "side" in w for w in warns)


def test_insert_diameter_supplies_no_rating():
    import pytest

    rows, warns = joint_capacity(_study(end="thread", insert=7), _react([0, 0, 500]), 2)
    assert "insertPullout" not in rows[0] and any("pull-out unchecked" in w for w in warns)
    for force in (0, -1, True, float("nan"), float("inf"), "900"):
        with pytest.raises(ValueError, match="insertPullout"):
            _study(end="thread", insert=7, insertPullout={"force": force, "source": "fixture"})
    with pytest.raises(ValueError, match="source"):
        _study(end="thread", insert=7, insertPullout={"force": 900, "source": " "})
    with pytest.raises(ValueError, match="diameter"):
        _study(end="thread", insertPullout={"force": 900, "source": "fixture"})


TESTS = [test_slip_is_named_when_the_clamp_cannot_hold_it, test_shear_reads_the_screw_not_the_preload_case, test_a_small_overloaded_screw_is_named,
         test_thread_strip_in_the_part]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print("ok", t.__name__)
