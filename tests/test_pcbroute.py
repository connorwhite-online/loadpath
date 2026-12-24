"""
Physics behind the board router (loadpath/pcbroute.py): impedance widths from the stackup, power widths
from current, and the rules turned into net classes. The routing itself needs KiCad and Freerouting and is
run by the board's own script; here only what can be checked against closed forms.

Run: `python3 tests/test_pcbroute.py`
"""
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadpath import pcbroute as pr  # noqa: E402


def test_microstrip_matches_fr4_rule_of_thumb():
    # 50 ohm on 1.6 mm FR-4 (er 4.4) is a strip about 1.9 times the dielectric height wide
    z = pr.microstrip_z0(1.9 * 1.6, 1.6, 4.4)
    assert abs(z - 50) < 1.5, z


def test_wider_trace_is_lower_impedance_and_solver_inverts():
    assert pr.microstrip_z0(0.3, 0.134, 4.3) < pr.microstrip_z0(0.2, 0.134, 4.3)
    w = pr.solve_width(50, lambda w: pr.microstrip_z0(w, 0.134, 4.3, 0.035))
    assert abs(pr.microstrip_z0(w, 0.134, 4.3, 0.035) - 50) < 1e-6


def test_ipc2221_chart_point_and_inverse():
    w = pr.ipc2221_width(1.0, 10, 0.035)            # IPC-2221 chart: 1 A, 10 C, 1 oz outer ~ 0.3 mm
    assert abs(w - 0.30) < 0.02, w
    assert abs(pr.ipc2221_rise(1.0, w, 0.035) - 10) < 1e-6
    assert pr.ipc2221_width(1.0, 10, 0.035, internal=True) > 1.9 * w   # inner layers run hotter


def test_diff_pair_coupling_lowers_zdiff_below_twice_z0():
    z0 = pr.microstrip_z0(0.2, 0.1, 4.2)
    assert pr.diff_microstrip_z0(0.2, 0.1, 0.1, 4.2) < 2 * z0
    assert pr.diff_microstrip_z0(0.2, 0.5, 0.1, 4.2) > pr.diff_microstrip_z0(0.2, 0.1, 0.1, 4.2)


def test_rules_to_classes_and_missing_stackup_refused():
    st = pr.Stackup([("F.Cu", 0.035), ("In1.Cu", 0.015)], [(0.1, 4.2)], "test")
    rules = pr.Rules(st, [{"name": "rf", "kind": "rf", "nets": ["ANT*"], "layers": ["F.Cu"]},
                          {"name": "p", "kind": "power", "current": 3, "maxWidth": 0.3, "nets": ["VSYS"]}])
    cl = {c.name: c for c in pr.net_classes(rules, ["ANT1", "VSYS", "X"])}
    assert abs(pr.microstrip_z0(cl["rf"].width, 0.1, 4.2, 0.035) - 50) < 0.1
    assert cl["p"].width == 0.3 and "pour" in cl["p"].why
    try:
        pr.net_classes(pr.Rules(None, rules.classes), ["ANT1"])
    except pr.StackupMissing:
        return
    raise AssertionError("an RF class on a board with no stackup must be refused")


TESTS = [test_microstrip_matches_fr4_rule_of_thumb, test_wider_trace_is_lower_impedance_and_solver_inverts,
         test_ipc2221_chart_point_and_inverse, test_diff_pair_coupling_lowers_zdiff_below_twice_z0,
         test_rules_to_classes_and_missing_stackup_refused]

if __name__ == "__main__":
    bad = 0
    for t in TESTS:
        try:
            t()
            print("ok  ", t.__name__)
        except Exception:
            bad += 1
            print("FAIL", t.__name__)
            traceback.print_exc()
    sys.exit(1 if bad else 0)
