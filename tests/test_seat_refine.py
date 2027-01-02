"""A tet reading near its goal is read again on finer elements until it settles, and one that does not is not passed
on its own number (crosscheck.settle)."""
from types import SimpleNamespace

import pytest

from loadpath import crosscheck, study as st


def _run(monkeypatch, reads, goal=2.0, finest=0.0):
    """settle on a part whose safety factor at each element size is `reads`, starting at 1.5 mm."""
    calls = []

    def fake(study, mesh, size=None, contact_band=None, **kw):
        calls.append(round(size, 2))
        return {"safetyFactor": reads[round(size, 2)], "elementSize": size}

    monkeypatch.setattr(crosscheck, "crosscheck", fake)
    monkeypatch.setattr(crosscheck, "fit_size", lambda volume, size, budget=None: max(size, finest))
    study = SimpleNamespace(goal=SimpleNamespace(safety_factor=goal))
    o = SimpleNamespace(mesh=SimpleNamespace(volume=1000.0), report={})
    return st._settled(study, o, {"safetyFactor": reads[1.5], "elementSize": 1.5}, 3.0), calls, o


def test_a_reading_that_holds_on_finer_elements_is_settled(monkeypatch):
    got, calls, o = _run(monkeypatch, {1.5: 2.22, 1.0: 2.15})
    assert calls == [1.0] and got["safetyFactor"] == 2.15 and got["convergence"]["settled"] and not o.report


def test_a_reading_that_moves_is_refined_once_more(monkeypatch):
    # the wrist yoke's
    got, calls, _ = _run(monkeypatch, {1.5: 2.28, 1.0: 2.58, 0.75: 2.54})
    assert calls == [1.0, 0.75] and got["safetyFactor"] == 2.54 and got["convergence"]["settled"]


def test_a_false_peak_on_the_first_mesh_does_not_fail_the_part(monkeypatch):
    got, _, _ = _run(monkeypatch, {1.5: 0.8, 1.0: 2.4, 0.75: 2.42})
    assert got["safetyFactor"] == 2.42 and got["convergence"]["settled"]


def test_a_reading_that_keeps_falling_does_not_pass_on_its_own_number(monkeypatch):
    got, _, o = _run(monkeypatch, {1.5: 2.7, 1.0: 2.4, 0.75: 2.1})
    assert got["convergence"]["read"] == 2.1 and got["safetyFactor"] < 2.0
    assert "not settled" in o.report["warnings"][0]


def test_a_part_that_fails_however_it_settles_is_not_read_again(monkeypatch):
    # a bolted bracket's candidate: the third read took 290 s and said 1.49 of 2.5
    got, calls, o = _run(monkeypatch, {1.5: 1.64, 1.0: 1.53}, goal=2.5)
    assert calls == [1.0] and got["safetyFactor"] < 1.53 and "out of reach" in o.report["warnings"][0]
    # one a finer read could still pass is
    _, calls, _ = _run(monkeypatch, {1.5: 1.21, 1.0: 1.39, 0.75: 1.37}, goal=1.5)
    assert calls == [1.0, 0.75]


def test_where_finer_elements_do_not_fit_a_coarser_mesh_says_how_far_off_the_reading_is(monkeypatch):
    got, calls, _ = _run(monkeypatch, {1.5: 2.2, 2.25: 2.25}, finest=1.4)
    assert calls == [2.25] and got["safetyFactor"] == 2.2 and got["convergence"]["settled"]
    got, _, o = _run(monkeypatch, {1.5: 2.2, 2.25: 3.0}, finest=1.4)
    assert got["safetyFactor"] < 2.0 and "memory" in o.report["warnings"][0]


def test_a_comfortable_reading_is_left_alone(monkeypatch):
    got, calls, _ = _run(monkeypatch, {1.5: 3.0})
    assert calls == [] and "convergence" not in got


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_a_loose_part_is_not_read_again(monkeypatch):
    # a piece hanging by nothing moves further than the part is long: finer elements took 17 minutes to say it again
    import trimesh

    monkeypatch.setattr(crosscheck, "crosscheck", lambda *a, **k: pytest.fail("read again"))
    study = SimpleNamespace(goal=SimpleNamespace(safety_factor=1.5))
    first = {"safetyFactor": 7e-5, "elementSize": 1.5, "cases": [{"name": "push", "deflection": 400.0}]}
    got = crosscheck.settle(study, trimesh.creation.box((50, 50, 60)), first)
    assert got["safetyFactor"] == 7e-5 and "loose" in got["convergence"]["stopped"] and not got["convergence"]["settled"]


@pytest.mark.parametrize("left_open", [False, True])
def test_a_part_the_tets_measure_too_weak_is_not_passed_on_voxels(monkeypatch, left_open):
    # the turret: voxel 2.11 for 2, tets 1.59 on the pick and short on the next one up, delivered on the voxels. Here
    # the tets always fall short: measured under the goal, or at it and counted lower for not having settled
    from loadpath.spec import study_from_dict

    beam = {"designSpace": [{"type": "box", "min": [0, 0, 0], "max": [60, 10, 20]}], "material": "pa12",
            "supports": [{"shape": {"type": "box", "min": [0, 0, 0], "max": [1, 10, 20]}}],
            "loadCases": [{"name": "tip", "loads": [{"shape": {"type": "box", "min": [59, 0, 8], "max": [60, 10, 12]},
                                                    "force": [0, 0, -20]}]}],
            "goal": {"safetyFactor": 2.0, "method": "search", "confirm": "tet"}, "maxIterations": 5,
            "resolution": {"maxElements": 400, "pitchStarts": 1}}
    monkeypatch.setattr(st, "_MAX_SEARCH_RUNS", 3)
    monkeypatch.setattr(st, "_TET_EXTRA_RUNS", 1)
    monkeypatch.setattr(st, "_TET_DISAGREE", 0.0)     # (the beam is strong: 1.8 is under half its voxel reading)
    monkeypatch.setenv("LOADPATH_CONFIRM_CELLS", "3000")
    monkeypatch.setattr(st._TetPrefetch, "submit", lambda *a, **k: None)
    monkeypatch.setattr(st, "_settled", lambda study, o, cc, band: cc)

    def short(study, mesh, **k):
        conv = {"convergence": {"settled": False, "read": 2.05, "readings": [], "stopped": "x"}} if left_open else {}
        return {"safetyFactor": 1.8, "elementSize": 1.0, "nodes": 1, "elements": 1, "seconds": 0.0, **conv,
                "cases": [{"name": "tip", "peakStress": 10.0, "peakAt": [0, 0, 0], "deflection": 0.1,
                           "maxDisplacement": 0.1}]}

    monkeypatch.setattr(crosscheck, "crosscheck", short)
    res = st.run_study(study_from_dict(beam))
    tets = [o for o in res.outcomes if "tetCheck" in o.report or (o.report.get("confirm") or {}).get("method") == "tet"]
    assert tets and any(o.passes for o in tets) == left_open
