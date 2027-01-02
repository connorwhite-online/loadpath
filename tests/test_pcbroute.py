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


def test_every_net_kicad_finds_open_is_counted_ground_too():
    by, missing = pr.read_report("""** Drc report for a.kicad_pcb **

** Found 3 DRC violations **
[clearance]: Clearance violation (netclass 'Default' clearance 0.1500 mm; actual 0.1000 mm)
    Rule: netclass 'Default'; Severity: error
    @(1.0000 mm, 2.0000 mm): Track [SDA] on F.Cu, length 0.5000 mm
    @(1.0000 mm, 2.2000 mm): Pad 2 [GND] of R1 on F.Cu
[clearance]: Clearance violation (netclass 'Default' clearance 0.1500 mm; actual 0.0000 mm)
    Rule: netclass 'Default'; Severity: error
    @(1.0000 mm, 2.0000 mm): Polygon on F.Cu
    @(1.0000 mm, 2.2000 mm): Pad 2 [GND] of R1 on F.Cu
[track_width]: Track width (netclass 'Default' min width 0.1500 mm; actual 0.1000 mm)
    Rule: netclass 'Default'; Severity: error
    @(1.0000 mm, 2.0000 mm): Track [SDA] on F.Cu, length 0.5000 mm

** Found 3 unconnected pads **
[unconnected_items]: Missing connection between items
    Local override; Severity: error
    @(1.0000 mm, 2.0000 mm): Pad 2 [GND] of SW1 on F.Cu
    @(4.0000 mm, 2.0000 mm): Zone [GND] on In1.Cu
[unconnected_items]: Missing connection between items
    Local override; Severity: error
    @(1.0000 mm, 2.0000 mm): Via [GND] on F.Cu - B.Cu
    @(4.0000 mm, 2.0000 mm): Pad 1 [GND] of C4 on F.Cu
[unconnected_items]: Missing connection between items
    Local override; Severity: error
    @(1.0000 mm, 2.0000 mm): Pad 31 [Net-(U4-U0RXD/PROG/GPIO44)] of U4 on F.Cu
    @(4.0000 mm, 2.0000 mm): Track [Net-(U4-U0RXD/PROG/GPIO44)] on F.Cu, length 0.5000 mm

** Found 0 Footprint errors **
""")
    assert by == {"clearance": 2, "track_width": 1}
    assert [pr._net_of(q[0]) for q in missing] == ["GND", "GND", "Net-(U4-U0RXD/PROG/GPIO44)"]


TESTS = [test_every_net_kicad_finds_open_is_counted_ground_too, test_microstrip_matches_fr4_rule_of_thumb, test_wider_trace_is_lower_impedance_and_solver_inverts,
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
