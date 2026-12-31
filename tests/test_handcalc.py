"""Hand calculation beside the solve (handcalc.py): statics closure, the beam anchor, the pre-solve envelope.
Run: python3 tests/test_handcalc.py (or pytest)."""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import trimesh

from loadpath import handcalc
from loadpath.spec import study_from_dict
from loadpath.tasks import check_study
from loadpath.verify import verify_part

L, B, H = 100.0, 10.0, 10.0
CANTILEVER = {
    "designSpace": {"type": "box", "min": [0, 0, 0], "max": [L, B, H]},
    "supports": [{"shape": {"type": "box", "min": [-1, -1, -1], "max": [0.01, 11, 11]}}],
    "loadCases": [{"name": "tip", "loads": [{"shape": {"type": "box", "min": [99, -1, -1], "max": [101, 11, 11]},
                                             "force": [0, 0, -10]}]}],
    "material": {"E": 2000, "nu": 0.3, "strength": 50, "density": 1.2},
    "goal": {"safetyFactor": 2},
    "resolution": {"pitch": 2.0},
}


def _bar():
    bar = trimesh.creation.box(extents=[L, B, H])
    bar.apply_translation([L / 2, B / 2, H / 2])
    return bar


def _box_contains(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return lambda p: np.all((p >= lo) & (p <= hi), axis=1)


def test_section_stress_is_m_c_over_i_plus_n_over_a():
    cont = _box_contains([0, 0, 0], [L, B, H])
    Z = B * H ** 2 / 6.0
    # a 10 N downward force 80 mm along from the cut: M = 800 N·mm about y, c = 5, I = b h^3 / 12
    r = handcalc.section_stress(cont, [20, 5, 5], [1, 0, 0], [0, 0, -10], [100, 5, 5], None, 20.0, 96)
    assert abs(r[0] - 800 / Z) / (800 / Z) < 0.03, r
    assert abs(r[1] - B * H) / (B * H) < 0.03 and abs(r[2] - H) < 0.5
    # a pull along the axis adds N / A on top of the bending
    r2 = handcalc.section_stress(cont, [20, 5, 5], [1, 0, 0], [30, 0, -10], [100, 5, 5], None, 20.0, 96)
    assert abs(r2[0] - (800 / Z + 30 / (B * H))) / r2[0] < 0.03, r2
    # an off-centre axial pull is bending as well: e = 2 mm gives M = 30 * 2
    r3 = handcalc.section_stress(cont, [20, 5, 5], [1, 0, 0], [30, 0, 0], [100, 5, 7], None, 20.0, 96)
    assert abs(r3[0] - (30 / (B * H) + 60 / Z)) / r3[0] < 0.03, r3


def test_mesh_section_matches_a_sphere_and_stays_cheap():
    # a 20k-face sphere of radius 30 pulled sideways at its pole: at the cut 24 mm from the support the section
    # is a disc of radius 18, M = 10 * 54, sigma = M r / (pi r^4 / 4). trimesh's contains() ran an 80k-face
    # mesh of this kind out of memory; the plane slice does it in well under a second.
    import time
    m = trimesh.creation.icosphere(subdivisions=5, radius=30)
    t0 = time.time()
    r = handcalc._cuts(handcalc.MeshSection(m), [-30, 0, 0], [30, 0, 0], [0, 0, -10], None, 40.0, 80)
    assert time.time() - t0 < 5.0
    want = 540.0 * 18 / (np.pi * 18 ** 4 / 4)
    assert abs(r["peak"] - want) / want < 0.04 and abs(r["area"] - np.pi * 324) / (np.pi * 324) < 0.04, (r, want)


def test_statics_closure_flags_a_load_that_did_not_act():
    s = study_from_dict(CANTILEVER)
    ok = [{"support": "supports[0]", "cases": [{"name": "tip", "force": [0, 0, -10.0]}]}]
    rows = handcalc.statics(s, ok)
    assert rows[0]["ok"] and rows[0]["gap"] < 1e-12
    bad = [{"support": "supports[0]", "cases": [{"name": "tip", "force": [0, 0, -6.0]}]}]     # 40% of it went missing
    r = handcalc.statics(s, bad)[0]
    assert not r["ok"] and abs(r["gap"] - 0.4) < 1e-9
    # a free (inertia-relief) part has nothing to react against: no rows at all
    assert handcalc.statics(study_from_dict({**CANTILEVER, "supports": [], "inertiaRelief": True}), ok) == []


def test_statics_closure_of_a_self_balanced_load_set_reads_against_the_load_carried():
    two = {**CANTILEVER, "loadCases": [{"name": "drop", "loads": [
        {"shape": {"type": "box", "min": [99, -1, -1], "max": [101, 11, 11]}, "force": [0, 0, -100.0]},
        {"shape": {"type": "box", "min": [49, -1, -1], "max": [51, 11, 11]}, "force": [0, 0, 100.001]}]}]}
    s = study_from_dict(two)
    near = [{"support": "supports[0]", "cases": [{"name": "drop", "force": [0, 0, 0.5]}]}]    # 0.25% of the load carried
    r = handcalc.statics(s, near)[0]
    assert r["ok"] and r["gap"] < 0.01, r
    far = [{"support": "supports[0]", "cases": [{"name": "drop", "force": [0, 0, 20.0]}]}]    # 10% of it
    assert not handcalc.statics(s, far)[0]["ok"]


def test_beam_anchor_on_a_solved_cantilever():
    rep = verify_part(study_from_dict(CANTILEVER), _bar(), max_cells=20_000, refine=0)
    hc = rep["handCalc"]
    assert hc["statics"][0]["ok"], hc
    b = hc["beam"][0]
    # the worst cut is the one nearest the support still in the span (a tenth of the lever out): M = 10 * 90
    want = 10 * 0.9 * L / (B * H ** 2 / 6.0)
    assert abs(b["nominalPeak"] - want) / want < 0.05, (b, want)
    assert 0.85 <= b["ratio"] <= 1.6 and not b["below"] and not b["high"], b
    assert not [w for w in rep.get("warnings", []) if "beam estimate" in w or "react" in w], rep.get("warnings")


def test_a_solve_far_under_the_beam_is_flagged():
    s = study_from_dict(CANTILEVER)
    reactions = [{"support": "supports[0]", "at": [0.0, 5.0, 5.0], "cases": [{"name": "tip", "force": [0, 0, -10.0]}]}]
    cases = [{"name": "tip", "peakStress": 2.0}]            # the beam says about 5.4 MPa: 2 is far under
    out, warns = handcalc.handcalc_rows(s, _bar(), reactions, cases)
    assert out["beam"][0]["below"] and any("beam estimate" in w for w in warns), (out, warns)
    out2, warns2 = handcalc.handcalc_rows(s, _bar(), reactions, [{"name": "tip", "peakStress": 9.0}])
    assert not out2["beam"][0]["below"] and not warns2        # concentration over the beam is normal
    out3, warns3 = handcalc.handcalc_rows(s, _bar(), reactions, [{"name": "tip", "peakStress": 80.0}])
    assert out3["beam"][0]["high"] and any("rarely concentrates" in w for w in warns3)


def test_short_stubby_parts_are_not_read_as_beams():
    s = study_from_dict({**CANTILEVER, "designSpace": {"type": "box", "min": [0, 0, 0], "max": [12, 10, 10]},
                         "loadCases": [{"name": "tip", "loads": [{"shape": {"type": "box", "min": [11, -1, -1],
                                                                            "max": [13, 11, 11]},
                                                                  "force": [0, 0, -10]}]}]})
    stub = trimesh.creation.box(extents=[12, 10, 10])
    stub.apply_translation([6, 5, 5])
    reactions = [{"support": "supports[0]", "at": [0.0, 5.0, 5.0], "cases": [{"name": "tip", "force": [0, 0, -10.0]}]}]
    out, _ = handcalc.handcalc_rows(s, stub, reactions, [{"name": "tip", "peakStress": 1.0}])
    assert "beam" not in out, out


def test_envelope_warns_before_the_solve_when_even_a_solid_bar_cannot_hold_it():
    heavy = copy.deepcopy(CANTILEVER)
    heavy["loadCases"][0]["loads"][0]["force"] = [0, 0, -400]
    w = check_study(heavy)["warnings"]
    assert any("design space as a solid bar" in x for x in w), w
    # 10 N is 5 MPa nominal against 25 MPa allowed: silent
    assert not any("solid bar" in x for x in check_study(CANTILEVER)["warnings"])
    # the warning is the 15%-margin reference, not a proof: a load a hair under the allowable stays quiet
    rows = handcalc.envelope(study_from_dict(CANTILEVER))
    assert rows and rows[0]["solidPeak"] < rows[0]["allowable"] and not rows[0]["over"]


def test_simply_supported_midspan_and_eccentric_loads():
    P = 40.
    for a in (L / 2, 17., 93.):
        b = L - a
        r = handcalc.simply_supported(L, [(a, P)])
        np.testing.assert_allclose([r["left"], r["right"], r["peakMoment"], r["peakAt"]],
                                   [P*b/L, P*a/L, P*a*b/L, a], rtol=1e-12)
        np.testing.assert_allclose([s["shear"] for s in r["stations"]], [P*b/L, -P*a/L, 0.])


def test_simply_supported_superposition_and_signed_peak():
    # Two upward loads create a constant hogging moment between them.
    # The downward force at the left pin goes straight into that pin.
    r = handcalc.simply_supported(L, [(75, -10), (25, -4), (0, 15), (25, -6)])
    assert (r["left"], r["right"], r["peakMoment"]) == (5, -10, -250)
    assert [s["moment"] for s in r["stations"]] == [0, -250, -250, 0]
    assert [s["shear"] for s in r["stations"]] == [-10, 0, 10, 0]


def test_simply_supported_rejects_invalid_span_and_loads():
    for span, loads in [(0, []), (np.inf, []), (L, [(101, 1)]), (L, [(1, np.nan)])]:
        with np.testing.assert_raises(ValueError):
            handcalc.simply_supported(span, loads)


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok", name)
            except Exception as exc:     # noqa: BLE001
                import traceback
                traceback.print_exc()
                fails += 1
                print("FAIL", name, repr(exc))
    sys.exit(1 if fails else 0)
