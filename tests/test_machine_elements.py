# ci-group: study
"""Shafts, springs, gears and welds against closed forms and published worked answers (machine_elements.py).

Run: python3 -m pytest tests/test_machine_elements.py. "Shigley" is Mechanical Engineering Design, 11th edition;
a problem's number names the published answer it is held to."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loadpath import machine_elements as me
from loadpath import spec

E, RHO = 205000.0, 7.85
STUDY = {"designSpace": {"type": "box", "min": [0, 0, 0], "max": [100, 10, 10]},
         "supports": [{"shape": {"type": "box", "min": [-1, -1, -1], "max": [0.01, 11, 11]}}],
         "loadCases": [{"name": "tip", "loads": [{"shape": {"type": "box", "min": [99, -1, -1], "max": [101, 11, 11]},
                                                  "force": [0, 0, -10]}]}],
         "material": {"E": 2000, "nu": 0.3, "strength": 50, "density": 1.2}, "goal": {"safetyFactor": 2},
         "resolution": {"pitch": 2.0}}


def near(a, b, tol):
    assert abs(a - b) <= tol * abs(b), (a, b, a / b - 1)


def rows(*elements, goal=1.0, reactions=None):
    return me.machine_element_rows(SimpleNamespace(raw={"machineElements": list(elements)}), reactions, goal)


def check(row, name):
    return next(c for c in row["checks"] if c["check"] == name)


# ---- shaft

def test_shaft_deflection_and_slope_match_beam_theory():
    d, L, F = 10.0, 400.0, 100.0
    I = math.pi * d ** 4 / 64
    s = me.shaft_solve([{"length": L, "diameter": d}], [{"at": 0}, {"at": L}], [{"at": L / 2, "force": [F, 0, 0]}])
    near(abs(s["deflection"]).max(), F * L ** 3 / (48 * E * I), 0.005)
    near(s["slope"][0], F * L ** 2 / (16 * E * I), 0.005)
    near(s["moment"].max(), F * L / 4, 1e-6)
    assert [round(float(r[0]), 6) for r in s["reactions"]] == [50.0, 50.0]        # pushed the way the load pushes
    # an end moment on one bearing: M L / 3 E I there, M L / 6 E I at the other
    s = me.shaft_solve([{"length": L, "diameter": d}], [{"at": 0}, {"at": L}], [{"at": 0, "moment": [0, 5000, 0]}])
    near(s["slope"][0], 5000 * L / (3 * E * I), 0.005)
    near(s["slope"][-1], 5000 * L / (6 * E * I), 0.005)


def test_a_moment_and_the_force_couple_it_stands_for_bend_the_shaft_the_same_way():
    seg, brg = [{"length": 300, "diameter": 12}], [{"at": 0}, {"at": 300}]
    for axis, f, m in (((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
                       ((1, 0, 0), (0, 0, 1), (0, -1, 0))):
        # r x F for a force f at +1 mm along the axis and -f at -1 mm: a 2 mm couple
        a = me.shaft_solve(seg, brg, [{"at": 101, "force": [1000 * q for q in f]},
                                      {"at": 99, "force": [-1000 * q for q in f]}], axis=axis)
        b = me.shaft_solve(seg, brg, [{"at": 100, "moment": [2000 * q for q in m]}], axis=axis)
        i, j = (int(abs(s["x"] - 50).argmin()) for s in (a, b))
        assert a["deflection"][i] @ f * (b["deflection"][j] @ f) > 0
        near(a["deflection"][i] @ f, b["deflection"][j] @ f, 0.02)


def test_stepped_cantilever_matches_the_two_part_integral():
    F, a, b, d1, d2 = 50.0, 120.0, 180.0, 14.0, 9.0          # b long thick root, a long thin tip
    I1, I2 = (math.pi * d ** 4 / 64 for d in (d1, d2))
    s = me.shaft_solve([{"length": b, "diameter": d1}, {"length": a, "diameter": d2}],
                       [{"at": 0, "clamped": True}], [{"at": a + b, "force": [0, F, 0]}])
    near(abs(s["deflection"][-1]).max(), F / (3 * E) * (((a + b) ** 3 - a ** 3) / I1 + a ** 3 / I2), 0.005)


def test_critical_speed_matches_the_uniform_and_single_disc_shafts():
    d, L = 10.0, 400.0
    I, A = math.pi * d ** 4 / 64, math.pi * d * d / 4
    c = math.sqrt(E * I / (RHO * 1e-9 * A)) * 60 / (2 * math.pi)
    seg = [{"length": L, "diameter": d}]
    near(me.shaft_solve(seg, [{"at": 0}, {"at": L}])["criticalRpm"], (math.pi / L) ** 2 * c, 0.005)
    near(me.shaft_solve(seg, [{"at": 0, "clamped": True}])["criticalRpm"], (1.8751 / L) ** 2 * c, 0.005)
    disc = me.shaft_solve(seg, [{"at": 0}, {"at": L}], masses=[{"at": L / 2, "mass": 2.0}], density=0)
    near(disc["criticalRpm"], math.sqrt(48 * E * I / L ** 3 / 2e-3) * 60 / (2 * math.pi), 0.005)
    a = 100.0                                                # disc overhung past the second bearing
    over = me.shaft_solve(seg, [{"at": 0}, {"at": L - a}], masses=[{"at": L, "mass": 2.0}], density=0)
    near(over["criticalRpm"], math.sqrt(3 * E * I / (a * a * L) / 2e-3) * 60 / (2 * math.pi), 0.005)


def test_a_hollow_shaft_and_a_soft_bearing():
    d, b, L, k = 20.0, 14.0, 500.0, 300.0
    I = math.pi * (d ** 4 - b ** 4) / 64
    s = me.shaft_solve([{"length": L, "diameter": d, "bore": b}], [{"at": 0, "stiffness": k}, {"at": L, "stiffness": k}],
                       [{"at": L / 2, "force": [0, 100, 0]}])
    near(abs(s["deflection"]).max(), 100 * L ** 3 / (48 * E * I) + 100 / (2 * k), 0.005)
    with pytest.raises(ValueError, match="two bearings"):
        me.shaft_solve([{"length": L, "diameter": d}], [{"at": 0}])


def test_shoulder_kt_reads_the_first_guesses_of_shigley_table_7_1():
    kt, kts = me.shoulder_kt(1.2, 1.0, 0.02)                  # sharp: 2.7, 2.2; well rounded: 1.7, 1.5
    assert abs(kt - 2.7) < 0.3 and abs(kts - 2.2) < 0.3
    kt, kts = me.shoulder_kt(1.2, 1.0, 0.1)
    assert abs(kt - 1.7) < 0.1 and abs(kts - 1.5) < 0.2
    lo, hi = me.shoulder_kt(1.399, 1.0, 0.1), me.shoulder_kt(1.401, 1.0, 0.1)      # the two fits meet at h/r = 2
    near(lo[0], hi[0], 0.01)
    assert 1 < me.notch_kf(1.7, 1.0, 700) < 1.7


def test_shaft_reports_radius_for_the_requested_static_factor():
    # Simply supported, midspan point force. Shoulder at x=50 sees F*50/2.
    force = 100 * (math.pi * 12**3 / 32) / 25
    shaft = {"id": "stepped", "type": "shaft", "axis": [1, 0, 0], "yield": 380,
             "segments": [{"length": 50, "diameter": 12}, {"length": 150, "diameter": 16}],
             "bearings": [{"at": 0}, {"at": 200}],
             "loads": [{"at": 100, "force": [0, 0, -force]}]}
    (row,), _ = rows(shaft, goal=2)
    result, = row["shoulderRadii"]
    assert result["at"] == 50
    assert result["radius"] == pytest.approx(.80765, abs=1e-4)
    assert result["margin"] >= 2
    shaft["loads"][0]["force"][0] = 100
    (axial,), _ = rows(shaft, goal=2)
    assert "shoulderRadii" not in axial


def test_shaft_row_names_what_fails():
    shaft = {"id": "s", "type": "shaft", "axis": [1, 0, 0], "rpm": 3000, "yield": 390, "ultimate": 470,
             "segments": [{"length": 50, "diameter": 12}, {"length": 150, "diameter": 16}],
             "bearings": [{"at": 10}, {"at": 190}],
             "loads": [{"at": 100, "force": [0, 0, -400], "torque": 8000}, {"at": 0, "torque": -8000}]}
    (r,), warns = rows(shaft, goal=2.0)
    M = 400 * 90 / 2
    assert check(r, "yield")["value"] >= 32 * M / (math.pi * 16 ** 3) * 0.999
    assert check(r, "critical speed")["ok"] and check(r, "fatigue")["at"] == pytest.approx(50)
    assert any("sharp shoulders" in a for a in r["assumed"])
    assert abs(sum(b["force"][2] for b in r["bearings"]) + 400) < 1e-6
    # torsion only between the drive and the load
    J = [math.pi * d ** 4 / 32 for d in (12, 16)]
    near(math.radians(r["twist"]), 8000 / (E / 2.58) * (50 / J[0] + 50 / J[1]), 0.01)
    (r2,), w2 = rows({**shaft, "rpm": 60000, "loads": shaft["loads"][:1]}, goal=2.0)
    assert not r2["ok"] and any("critical speed" in w for w in w2) and any("add up to" in w for w in w2)


def test_a_seat_the_study_loads_too_little_is_named():
    shaft = {"id": "s", "type": "shaft", "axis": [1, 0, 0], "yield": 390, "segments": [{"length": 100, "diameter": 8}],
             "bearings": [{"at": 0, "seat": "left"}, {"at": 100, "seat": "right"}],
             "loads": [{"at": 50, "force": [0, 0, -200]}]}
    raw = {"machineElements": [shaft], "loadCases": [{"name": "run", "loads": [
        {"region": "left", "force": [0, 0, -100]}, {"region": "right", "force": [0, 0, -20]}]}]}
    _, warns = me.machine_element_rows(SimpleNamespace(raw=raw))
    seats = [w for w in warns if "the shaft puts" in w]
    assert len(seats) == 1 and "'right'" in seats[0] and "100 N" in seats[0]


# ---- spring

def test_spring_problem_10_3():
    G = me.wire_moduli("music", 2.5)[1]
    k = me.spring_rate(2.5, 28.5, 13, G)
    near(k, 1.314, 0.01)
    Ssy = 0.45 * me.wire_strength("music", 2.5)[0]
    near(Ssy, 871.2, 0.01)
    near(Ssy / me.spring_stress(1.0, 2.5, 28.5), 167.9, 0.01)
    base = {"id": "k", "type": "spring", "wire": "music", "wireDiameter": 2.5, "outerDiameter": 31, "totalCoils": 14,
            "ends": "plain-ground", "force": 100}
    (r,), _ = rows({**base, "freeLength": 162.8})
    near(r["solidHeight"], 35.0, 1e-9)
    assert any(c["check"] == "buckling" for c in r["checks"])
    # the published critical free length, 149.9 mm, is 2.63 D / 0.5: plain steel's E and G, not this wire's
    steel = {**base, "E": 206800, "G": 79300}
    assert [any(c["check"] == "buckling" for c in rows({**steel, "freeLength": q})[0][0]["checks"])
            for q in (149, 151)] == [False, True]


def test_spring_problem_10_16_is_solid_safe():
    (r,), warns = rows({"id": "k", "type": "spring", "wire": "music", "wireDiameter": 1.2, "outerDiameter": 6.5,
                        "totalCoils": 10.2, "freeLength": 15.7, "force": 40})
    near(r["rate"], 17.35, 0.01)
    # the published 641.4 MPa took K_B as 1.368; (4C + 2) / (4C - 3) at its C of 4.417 is 1.341
    near(check(r, "wire shear when solid")["value"], 641.4 * 1.341 / 1.368, 0.01)
    assert r["ok"] and not warns
    # driven near its surge, and squeezed past solid
    (r,), warns = rows({"id": "k", "type": "spring", "wireDiameter": 1.2, "outerDiameter": 6.5, "totalCoils": 10.2,
                        "freeLength": 15.7, "force": 58, "frequency": 200})
    assert not check(r, "solid force over working force")["ok"] and not check(r, "surge")["ok"] and len(warns) == 2
    m = math.pi * 1.2 ** 2 / 4 * math.pi * 5.3 * 8.2 * 7.85e-9
    near(r["surgeFrequency"], 0.5 * math.sqrt(r["rate"] / m), 1e-6)


def test_spring_problem_10_17_is_not_solid_safe():
    (r,), warns = rows({"id": "k", "type": "spring", "wire": "oil-tempered", "wireDiameter": 3.5, "outerDiameter": 50.6,
                        "totalCoils": 5.5, "freeLength": 75.5, "force": 100, "G": 79300, "guided": True})
    near(r["rate"], 4.067, 0.01)
    c = check(r, "wire shear when solid")
    near(c["value"], 702.8, 0.01)
    near(c["margin"], 1.04, 0.01)
    assert not c["ok"] and any("when solid" in w for w in warns)


def test_extension_and_torsion_springs():
    (r,), _ = rows({"id": "e", "type": "spring", "kind": "extension", "wireDiameter": 1, "meanDiameter": 8,
                    "totalCoils": 20, "force": 15, "initialTension": 5})
    near(r["deflection"], 10 / r["rate"], 1e-9)
    assert r["governs"].startswith("hook")                   # the hook goes before the coil, as real ones do
    d, D, N = 2.0, 16.0, 6.0
    (r,), _ = rows({"id": "t", "type": "spring", "kind": "torsion", "wireDiameter": d, "meanDiameter": D,
                    "activeCoils": N, "moment": 800})
    near(r["rate"], 196500 * math.pi * d ** 4 / 64 / (math.pi * D * N), 0.07)     # E I / wire length


# ---- gear

def test_lewis_example_14_1_and_the_table_from_the_generated_tooth():
    (r,), _ = rows({"id": "g", "type": "gear", "module": 25.4 / 8, "teeth": 16, "mateTeeth": 50, "face": 38.1,
                    "tangentialForce": 1620 * 1.525, "yield": 207})          # the example's velocity factor on the load
    near(r["lewisStress"], 69.0, 0.01)
    for z in (12, 14, 17, 20, 25, 30, 50, 100, 300):
        f = me.tooth_form(z, hf=1.25, rho=0.3)[2]
        near(f["rootThickness"] ** 2 / (6 * f["leverArm"]), me.lewis_y(z), 0.03)


def test_tooth_root_stress_holds_against_finite_elements():
    # largest principal stress at the root over Ft / (b m), plane-stress quadratic triangles on the generated tooth
    # (2026-12-31): (teeth, shift, pressure angle, rack tip radius) -> FE
    for z, x, al, rho, fe in ((14, 0, 20, .38, 3.437), (17, 0, 20, .38, 3.154), (20, 0, 20, .38, 2.988),
                              (30, 0, 20, .38, 2.653), (50, 0, 20, .38, 2.451), (100, 0, 20, .38, 2.299),
                              (20, 0, 20, .2, 3.362), (25, 0, 25, .25, 2.740), (20, .4, 20, .38, 2.647)):
        g = me.gear_mesh(1, z, z, al, x)
        YF, YS, _ = me.tooth_form(z, g["contactRatio"], g["tipDiameters"][0], al, x, 1.25, rho)
        assert 1.0 <= YF * YS / fe <= 1.12, (z, x, al, YF * YS / fe)


def test_contact_stress_example_14_3_and_agma_factors_of_example_14_4():
    psi, inch, lbf = 0.006894757, 25.4, 4.448222
    s = me.contact_stress(380 * lbf, 1.5 * inch, 2 * inch, 50 / 16, 20, 30e6 * psi, 0.292, 14.5e6 * psi, 0.211, 1.525)
    near(s, 72400 * psi, 0.01)
    near(me.agma_kv(801.1 / 196.85, 6), 1.377, 0.005)
    near(me.agma_km(1.5 * inch, 1.7 * inch), 1.22, 0.005)
    g = me.gear_mesh(2, 20, 40)
    assert abs(g["centreDistance"] - 60) < 1e-9 and abs(g["contactRatio"] - 1.64) < 0.01
    assert me.gear_mesh(2, 20, 40, x1=0.3, x2=0.2)["workingPressureAngle"] > 20


def test_gear_rows_flag_the_undercut_printed_pinion():
    g = {"id": "p", "type": "gear", "module": 1, "teeth": 10, "mateTeeth": 40, "face": 8, "torque": 500,
         "material": "pla", "rpm": 60, "hours": 200}
    (r,), warns = rows(g, goal=1.5)
    assert any("undercut" in w for w in warns)
    c = check(r, "tooth root, fatigue")
    assert not c["ok"] and c["limit"] < check(r, "tooth root, static")["limit"] / 5
    near(r["tangentialForce"], 100, 1e-9)
    (steel,), _ = rows({**g, "material": None, "yield": 390, "ultimate": 470, "teeth": 20, "reversing": True})
    (oneway,), _ = rows({**g, "material": None, "yield": 390, "ultimate": 470, "teeth": 20})
    assert check(steel, "tooth root, fatigue")["margin"] < check(oneway, "tooth root, fatigue")["margin"]


# ---- weld

def _beads(b, d, both=False):
    x = [[[0, y, 0], [b, y, 0]] for y in (0, d)]
    return x + ([[[q, 0, 0], [q, d, 0]] for q in (0, b)] if both else [])


def test_weld_problems_9_19_9_21_and_9_25():
    # F in kN 175 mm from the group's middle, 5 mm legs: the answers are MPa per kN
    for lines, d, want in ((_beads(50, 50), 50, 23.1), (_beads(50, 30), 30, 35.8), (_beads(50, 50, True), 50, 11.54)):
        w = me.weld_stress(lines, 5, [0, 1000, 0], at=[25 + 175, d / 2, 0])
        near(w["stress"], want, 0.01)


def test_weld_in_bending_and_round_a_tube():
    # two horizontal beads b long, d apart, out-of-plane moment: M / (0.707 h b d) (Shigley table 9-2, case 3)
    w = me.weld_stress(_beads(60, 40), 6, [0, 0, 0], [50000, 0, 0])
    near(w["stress"], 50000 / (6 / math.sqrt(2) * 60 * 40), 1e-6)
    r = 15.0
    c = me._circle({"center": [1, 2, 3], "axis": [0, 0, 1], "radius": r})
    near(me.weld_stress(c, 4, [0, 0, 0], [0, 0, 1e4])["stress"], 1e4 / (2 * math.pi * r ** 2 * 4 / math.sqrt(2)), 0.002)
    near(me.weld_stress(c, 4, [0, 0, 0], [1e4, 0, 0])["stress"], 1e4 / (math.pi * r ** 2 * 4 / math.sqrt(2)), 0.002)


def test_a_single_bead_twisted_about_itself_does_not_pass():
    weld = {"id": "w", "type": "weld", "leg": 5, "lines": [[[0, 0, 0], [50, 0, 0]]], "yield": 250, "at": [25, 40, 0],
            "force": [0, 0, 100]}
    (r,), warns = rows(weld)
    assert not r["ok"] and any("own line" in w for w in warns)


def test_an_element_that_cannot_be_read_is_reported_not_raised():
    got, warns = rows({"id": "a", "type": "shaft", "axis": [0, 0, 1], "bearings": [{"at": 0}], "segments":
                       [{"length": 10, "diameter": 3}]}, {"id": "b", "type": "gear", "module": 1})
    assert [r["ok"] for r in got] == [False, False] and len(warns) == 2 and "mateTeeth" in warns[1]


# ---- in a study

def test_report_carries_the_rows_and_the_weld_takes_its_supports_reaction():
    import trimesh

    from loadpath.schema import lint
    from loadpath.verify import verify_part
    d = {**STUDY, "machineElements": [
        {"id": "foot", "type": "weld", "leg": 3, "support": "supports[0]", "yield": 250,
         "lines": [[[0, 0, 0], [0, 10, 0]], [[0, 0, 10], [0, 10, 10]]]},
        {"id": "axle", "type": "shaft", "axis": [1, 0, 0], "yield": 250, "segments": [{"length": 60, "diameter": 6}],
         "bearings": [{"at": 0}, {"at": 60}], "loads": [{"at": 30, "force": [0, 0, -50]}]}]}
    assert not lint(d)
    bar = trimesh.creation.box(extents=[100, 10, 10])
    bar.apply_translation([50, 5, 5])
    rep = verify_part(spec.study_from_dict(d), bar, max_cells=20_000, refine=0)
    foot, axle = rep["machineElements"]
    # 10 N on a 100 mm arm: the couple between beads 10 mm apart, and the shear
    c = check(foot, "throat stress")
    near(c["value"], math.hypot(1000 / 10 / 10, 10 / 20) / (3 / math.sqrt(2)), 0.03)
    assert c["case"] == "tip" and axle["ok"]


def test_check_warns_before_the_solve():
    from loadpath.tasks import check_study
    r = check_study({**STUDY, "machineElements": [{"id": "k", "type": "spring", "wireDiameter": 1, "meanDiameter": 8,
                                                  "activeCoils": 5, "force": 200}]})
    assert r["ok"] and any("'k'" in w and "wire shear" in w for w in r["warnings"])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
