"""What the tetrahedral cross-check solves, and what it names instead: the part's own weight against a beam's closed form,
and every load it does not cover said on the part."""
import numpy as np
import pytest
import trimesh

from loadpath import study as st
from loadpath.crosscheck import crosscheck, unsupported
from loadpath.delivery import attention
from loadpath.spec import study_from_dict

L, B, H = 100.0, 10.0, 10.0


def _beam(force=(0, 0, -1e-6), **more):
    tip = {"shape": {"type": "box", "min": [L - 0.5, 0, 0], "max": [L, B, H]}, "force": list(force)}
    return study_from_dict({
        "designSpace": [{"type": "box", "min": [0, 0, 0], "max": [L, B, H]}], "material": "pa12",
        "supports": [{"shape": {"type": "box", "min": [0, 0, 0], "max": [0.5, B, H]}}],
        "loadCases": [{"name": "tip", "loads": [tip]}], "goal": {"safetyFactor": 2.0}, **more})


def _solid():
    m = trimesh.creation.box((L, B, H))
    m.apply_translation((L / 2, B / 2, H / 2))
    return m


@pytest.mark.parametrize("axis", [1, 2])
def test_a_beam_sags_under_its_own_weight_as_the_closed_form_says(axis):
    g = np.zeros(3)
    g[axis] = -9810.0       # 1000 g: the tip's load is nothing beside it
    s = _beam(gravity=g.tolist())
    E, nu = s.material.E, s.material.nu
    w = s.material.density * 1e-6 * 9810.0 * B * H          # N/mm
    inertia = B * H ** 3 / 12.0
    # bending, and shear (Cowper's coefficient for a rectangle)
    sag = w * L ** 4 / (8 * E * inertia) + w * L ** 2 / (2 * 10 * (1 + nu) / (12 + 11 * nu) * E / (2 * (1 + nu)) * B * H)
    assert unsupported(s) is None
    case = crosscheck(s, _solid(), size=2.5)["cases"][0]
    # (the support holds the first 0.5 mm: a beam that much shorter sags 2% less)
    assert case["deflection"] == pytest.approx(sag, rel=0.02)
    # The stress is averaged over the material's length, which takes its share off any bending peak. So what is left of
    # the closed form, w (L - x)^2 / 2 over the section modulus, is held against what a tip load's F (L - x) is left with
    F = np.zeros(3)
    F[axis] = -5.0
    pull = crosscheck(_beam(force=F), _solid(), size=2.5)["cases"][0]
    Z = B * H ** 2 / 6

    def left(c, moment):
        x = c["peakAt"][0]
        assert x < 0.15 * L
        return c["peakStress"] * Z / moment(x)

    # (within 5%: the peak is one mesh point's ball, and the two loads peak at neighbouring points)
    got, plain = left(case, lambda x: w * (L - x) ** 2 / 2), left(pull, lambda x: 5.0 * (L - x))
    assert got == pytest.approx(plain, rel=0.05) and 0.8 < got < 1.0


def test_weight_adds_to_the_loads_and_scales_with_gravity():
    load = [{"name": "pull", "loads": [{"shape": {"type": "box", "min": [L - 0.5, 0, 0], "max": [L, B, H]},
                                        "force": [0, 0, 0.5]}]}]
    def tip(g):
        r = crosscheck(_beam(loadCases=load, **({"gravity": [0, 0, g]} if g else {})), _solid(), size=5.0)
        return r["cases"][0]["deflection"]

    up, one, two = tip(0), tip(-9.81), tip(-19.62)
    assert up > one > two > 0 and up - one == pytest.approx(one - two, rel=1e-3)


HEAT = {"thermal": {"ambient": 60}}     # runs warm: softened


def test_every_load_the_tets_do_not_solve_is_named(monkeypatch):
    shape = {"type": "box", "min": [L - 0.5, 0, 0], "max": [L, B, H]}
    hit = [{"name": "hit", "loads": [{"shape": shape, "force": [0, 0, -1]}], "impact": {"energy": 0.5}}]
    assert "impact" in unsupported(_beam(loadCases=hit))
    assert "heat" in unsupported(_beam(**HEAT))
    assert unsupported(_beam()) is None
    # and said on the part: in strengthCheck, and in what an agent is told to look at
    s = _beam(loadCases=hit)
    o = st.Outcome(1.0, None, {"safetyFactor": 3.0, "analysisPitch": 1.5, "tetsNotRun": st.tets_not_run(s)}, {}, {})
    row = o.summary()
    assert row["strengthCheck"]["method"] == "voxel" and "impact" in row["strengthCheck"]["tetsNotRun"]
    assert any("not confirmed on the tetrahedral check, which did not run" in w and "impact" in w for w in attention(row, {}))
    assert st.tets_not_run(_beam()) is None and st.tets_not_run(_beam(goal={"volumeFraction": 0.3})) is None


def test_a_searched_part_says_it_was_not_read_on_tets():
    s = _beam(**HEAT, maxIterations=3, resolution={"maxElements": 400, "pitchStarts": 1},
              goal={"safetyFactor": 2.0, "volumeFraction": 0.6, "method": "search"})
    res = st.run_study(s)
    for o in res.outcomes:
        assert (o.report.get("confirm") or {}).get("method") != "tet"
        assert "heat" in o.summary()["strengthCheck"]["tetsNotRun"]
