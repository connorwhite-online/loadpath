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
    # (after a first reading that far off, the two that agree are borne out by a third)
    got, _, _ = _run(monkeypatch, {1.5: 0.8, 1.0: 2.4, 0.75: 2.42, 0.5: 2.42})
    assert got["safetyFactor"] == 2.42 and got["convergence"]["settled"]


def test_a_reading_that_keeps_falling_does_not_pass_on_its_own_number(monkeypatch):
    got, _, o = _run(monkeypatch, {1.5: 2.7, 1.0: 2.4, 0.75: 2.1})
    assert got["convergence"]["read"] == 2.1 and got["safetyFactor"] < 2.0
    assert "not settled" in o.report["warnings"][0]


def test_two_meshes_agreeing_by_chance_do_not_pass_a_part(monkeypatch):
    # voron-uhp-mount under a side load: 1.89 to 1.98 on every mesh from 0.45 to 0.3 mm
    got, calls, _ = _run(monkeypatch, {1.5: 1.72, 1.0: 2.03, 0.75: 2.03, 0.5: 1.93})
    assert calls == [1.0, 0.75, 0.5] and got["safetyFactor"] == 1.93


def test_a_pass_inside_what_may_still_move_is_counted_with_that_off(monkeypatch):
    got, calls, o = _run(monkeypatch, {1.5: 1.88, 1.0: 2.16, 0.75: 2.10, 0.5: 2.01})
    assert len(calls) == 3 and got["convergence"]["read"] == 2.01 and got["safetyFactor"] < 2.0 and o.report["warnings"]
    # the same move well clear of the goal costs nothing more
    got, calls, o = _run(monkeypatch, {1.5: 1.88, 1.0: 2.16, 0.75: 2.10}, goal=1.6)
    assert calls == [1.0, 0.75] and got["safetyFactor"] == 2.10 and not o.report


def test_a_corner_finer_than_the_elements_says_so(monkeypatch):
    monkeypatch.setattr(crosscheck, "crosscheck", lambda study, mesh, size=None, **k: {
        "safetyFactor": 3.0 * size, "elementSize": size,
        "stressReading": {"of": "mesh", "radius": size / 2, "materialLength": 0.05}})
    monkeypatch.setattr(crosscheck, "fit_size", lambda volume, size, budget=None: size)
    study = SimpleNamespace(goal=SimpleNamespace(safety_factor=2.0))
    got = crosscheck.settle(study, SimpleNamespace(volume=1000.0), {"safetyFactor": 2.7, "elementSize": 0.9})
    assert not got["convergence"]["settled"] and "sharp corner" in got["convergence"]["stopped"]
    assert got["safetyFactor"] < got["convergence"]["read"]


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


def test_a_part_the_coarse_mesh_took_apart_is_read_where_it_is_whole(monkeypatch):
    # two blocks on a 0.9 mm neck: two pieces at 1.5 mm elements, one at 1.0 mm
    import trimesh
    from trimesh.creation import box
    from trimesh.transformations import translation_matrix as at

    part = trimesh.boolean.union([box((10, 10, 10)), box((10, 10, 10), at((13, 0, 0))),
                                  box((6, 0.9, 0.9), at((6.5, 0.37, 0.41)))], engine="manifold")
    calls = []

    def read(study, mesh, size=None, **k):
        calls.append(size)
        return {"safetyFactor": 2.5, "elementSize": size, "cases": [{"name": "push", "deflection": 0.1}]}

    monkeypatch.setattr(crosscheck, "crosscheck", read)
    study = SimpleNamespace(goal=SimpleNamespace(safety_factor=2.0))
    first = {"safetyFactor": 7e-5, "elementSize": 1.5, "cases": [{"name": "push", "deflection": 400.0}]}
    got = crosscheck.settle(study, part, first)
    assert calls == pytest.approx([1.0, 0.75]) and got["safetyFactor"] == 2.5 and got["convergence"]["settled"]


def _beam_read_at(monkeypatch, sf, force=20.0, start=0.3, disagree=0.0, goal=None, moved=0.1, **more):
    """A small beam with a goal of 2 that the voxels pass, searched with every tet reading `sf` (or `sf(mesh)`)."""
    from loadpath.spec import study_from_dict

    beam = {"designSpace": [{"type": "box", "min": [0, 0, 0], "max": [60, 10, 20]}], "material": "pa12",
            "supports": [{"shape": {"type": "box", "min": [0, 0, 0], "max": [1, 10, 20]}}],
            "loadCases": [{"name": "tip", "loads": [{"shape": {"type": "box", "min": [59, 0, 8], "max": [60, 10, 12]},
                                                    "force": [0, 0, -force]}]}],
            "goal": {"safetyFactor": 2.0, "volumeFraction": start, "method": "search", "confirm": "tet", **(goal or {})},
            "maxIterations": 5,
            "resolution": {"maxElements": 400, "pitchStarts": 1}}
    monkeypatch.setattr(st, "_MAX_SEARCH_RUNS", 3)
    monkeypatch.setattr(st, "_TET_EXTRA_RUNS", 1)
    monkeypatch.setattr(st, "_TET_DISAGREE", disagree)   # (the beam is strong: 1.8 is under half its voxel reading)
    monkeypatch.setenv("LOADPATH_CONFIRM_CELLS", "3000")
    monkeypatch.setattr(st._TetPrefetch, "submit", lambda *a, **k: None)
    monkeypatch.setattr(st, "_settled", lambda study, o, cc, band: cc)

    def short(study, mesh, **k):
        got = sf(mesh) if callable(sf) else sf
        return {"safetyFactor": got, "elementSize": 1.0, "nodes": 1, "elements": 1, "seconds": 0.0, **more,
                "cases": [{"name": "tip", "safetyFactor": got, "peakStress": 10.0, "peakAt": [0, 0, 0], "deflection": moved,
                           "maxDisplacement": moved}]}

    monkeypatch.setattr(crosscheck, "crosscheck", short)
    return st.run_study(study_from_dict(beam))


@pytest.mark.parametrize("disagree, read", [(0.0, 2), (1.0, 1)])
def test_a_goal_the_solid_block_misses_on_tets_ends_the_search(monkeypatch, disagree, read):
    # a mount whose bolts bend it at 2.5 for 3 when it is solid: the voxels passed the block, and 147 g went out at 2.4
    # (loaded until the voxels pass it by little: with room to spare the block is not asked)
    # and a part read far under its voxel reading is enough to ask (corpus-bracket-4: 1.2 against 5.0)
    res = _beam_read_at(monkeypatch, 1.1, force=100.0, start=0.6, disagree=disagree)
    *parts, block = res.outcomes
    assert block.volume_fraction == 1.0 and block.report["bound"]["outOfReach"] and res.best is None
    assert sum((o.report.get("confirm") or {}).get("method") == "tet" for o in parts) == read
    assert any("as one solid block" in w and "reads safety factor 1.10" in w for w in res.warnings)


@pytest.mark.parametrize("left_open", [False, True])
def test_a_part_the_tets_measure_too_weak_is_not_passed_on_voxels(monkeypatch, left_open):
    # the turret: voxel 2.11 for 2, tets 1.59 on the pick and short on the next one up, delivered on the voxels. Here
    # the tets always fall short: measured under the goal, or at it and counted lower for not having settled
    conv = {"convergence": {"settled": False, "read": 2.05, "readings": [], "stopped": "x"}} if left_open else {}
    res = _beam_read_at(monkeypatch, 1.8, **conv)
    tets = [o for o in res.outcomes if "tetCheck" in o.report or (o.report.get("confirm") or {}).get("method") == "tet"]
    assert tets and any(o.passes for o in tets) == left_open
    # and the result says which check its number is from
    for o in tets:
        row = o.summary()["strengthCheck"]
        assert row["safetyFactor"] == o.report["safetyFactor"] and row["size"] > 0
        assert row["method"] == ("voxel" if "tetCheck" in o.report else "tet")
        assert ("tets" in row) == ("tetCheck" in o.report)


def test_a_part_the_tets_find_too_floppy_is_not_passed_on_voxels(monkeypatch):
    # the robot upper arm: tets 0.60 and 0.541 mm for 0.54 at a safety factor of 6.5, then 175.3 g passed on voxels
    res = _beam_read_at(monkeypatch, 6.5, goal={"maxDeflection": 50.0}, moved=51.0)
    read = [o for o in res.outcomes if (o.report.get("confirm") or {}).get("method") == "tet"]
    assert len(read) >= 2 and not any(o.passes for o in res.outcomes) and res.best is None
    assert not any("tetCheck" in o.report for o in res.outcomes)


def test_a_tet_check_that_fails_to_run_says_so_and_passes_nothing_it_refused(monkeypatch):
    def broken(mesh):
        raise RuntimeError("no mesh")

    o = (res := _beam_read_at(monkeypatch, broken)).outcomes[res.best]
    check = o.summary()["strengthCheck"]
    assert o.report["confirm"]["method"] == check["method"].replace("voxel", "voxel-fine") == "voxel-fine"
    assert check["tetsNotRun"] == "it failed: no mesh"
    from loadpath.delivery import attention
    assert any("not confirmed on the tetrahedral check" in w and "no mesh" in w for w in attention(o.summary(), {}))
    # refused once, then broken: the voxels do not pass the next part at the margin the first one lost
    reads = iter([1.0])

    def once(mesh):
        try:
            return next(reads)
        except StopIteration:
            raise RuntimeError("no mesh") from None

    res = _beam_read_at(monkeypatch, once)
    weak = [q for q in res.outcomes if q.report.get("refusedShare") is not None]
    assert len(weak) == 1 and not weak[0].passes
    assert all(q.report["margin"] * weak[0].report["refusedShare"] >= 1.0 for q in res.outcomes if q.passes)


@pytest.mark.parametrize("short, by", [({"safetyFactor": 1.9}, "strength"), ({"cases": [{"deflection": 0.6}]}, "bending"),
                                       ({"bucklingFactor": 1.9}, "buckling"),
                                       ({"cases": [{"deflection": 0.1, "clearances": [{"travel": 1.1, "maxTravel": 1.0}]}]},
                                        "clearance"),
                                       ({"contacts": [{"safetyFactor": 1.9}]}, "joint")])
def test_what_the_tets_refuse_stays_refused_whatever_the_goal(short, by):
    goal = SimpleNamespace(safety_factor=2.0, max_deflection=0.5, buckling=True, clearances=[SimpleNamespace(name="c")])
    study = SimpleNamespace(goal=goal, vibration=None, durability=None, load_cases=[], mass_properties=None)
    fine = {"safetyFactor": 3.0, "bucklingFactor": 9.0, "cases": [{"deflection": 0.3}]}
    r = {**fine, **short}
    o = SimpleNamespace(voxel_sf=3.0, tet_k=1.0, passes=False,
                        report={**r, "voxelCases": fine["cases"], "confirm": {"safetyFactor": r["safetyFactor"]}})
    assert st._measured_weak(study, o) and not st._measured_weak(
        study, SimpleNamespace(report={**fine, "confirm": {"safetyFactor": 3.0}}))
    assert 0 < st._refused_share(study, o) <= 1.0


def test_a_part_like_one_the_tets_refused_does_not_pass_on_voxels():
    def part(margin, **r):
        return SimpleNamespace(passes=True, tet_k=None, volume_fraction=0.05, report={"margin": margin, "mass": 1.0, **r})

    # the upper arm: 179.8 g kept 0.884 of its voxel margin on tets
    refused = SimpleNamespace(passes=False, tet_k=0.63, report={"margin": 0.998, "refusedShare": 0.884})
    like, far, read = part(1.047, confirm={}), part(1.3, confirm={}), part(1.01, tetCheck={})
    assert st._hold_refusals([refused, like, far, read])
    assert (like.passes, far.passes, read.passes) == (False, True, True) and "not confirmed" in like.report["warnings"][0]
    assert st._repick([refused, like, far], 1) == 2 and st._repick([refused, like], 1) is None
    assert not st._hold_refusals([part(1.01)])


def test_one_parts_tet_ratio_does_not_fail_the_heavier_ones(monkeypatch):
    # the turret: tets 0.22 of the voxels at 181 g, where the voxels missed the peak, and 327.7 g was read through that
    # ratio as 2.06 where its own tets read 4.66; the parts between were never measured
    seen = []

    def sf(mesh):
        seen.append(mesh.volume)
        return 0.3 if len(seen) == 1 else 2.1

    res = _beam_read_at(monkeypatch, sf, disagree=0.5)
    fails, best = [o for o in res.outcomes if o.report.get("confirm", {}).get("safetyFactor") == 0.3], res.outcomes[res.best]
    assert len(fails) == 1 and best.report["confirm"]["safetyFactor"] == 2.1
    tried = sorted(o.volume_fraction for o in res.outcomes)
    assert best.volume_fraction == tried[tried.index(fails[0].volume_fraction) + 1]


def test_the_step_up_starts_from_the_part_the_tets_found_weak():
    def part(vf, margin, tet_k=None):
        return SimpleNamespace(volume_fraction=vf, tet_k=tet_k, report={"margin": margin})

    weak = part(0.06, 0.734, 0.22)
    # 12% closed over a hole: 8.6% is next, not 15%
    assert st._tet_step_up([weak, part(0.12, 0.85), part(0.03, 0.4)], 0.06) == pytest.approx(0.0858, abs=1e-4)
    # tried already, or nothing heavier tried: the search's own step from the top
    assert st._tet_step_up([weak, part(0.12, 0.85), part(0.088, 0.9)], 0.06) is None
    assert st._tet_step_up([weak], 0.06) is None and st._tet_step_up([part(0.1, 0.5)], None) is None


def test_a_support_in_a_hole_that_is_filled_in_is_refused():
    # the turret's dowels: "bore": false leaves drawn material whole
    from loadpath.spec import study_from_dict

    def study(**hole):
        return study_from_dict({
            "designSpace": [{"type": "box", "min": [0, 0, 0], "max": [60, 20, 20]}], "material": "pa12",
            "preserve": [{"id": "hub", "shape": {"type": "box", "min": [0, 0, 0], "max": [20, 20, 10]}}],
            "keepOut": [{"id": "dowel", "shape": {"type": "cylinder", "p0": [10, 10, -0.5], "p1": [10, 10, 8], "r": 3},
                         **hole}],
            "supports": [{"region": "dowel", "push": "radial"}],
            "loads": [{"shape": {"type": "box", "min": [59, 0, 0], "max": [60, 20, 20]}, "force": [0, 0, -5]}]})

    with pytest.raises(ValueError, match="cutsPreserve"):
        study(bore=False)
    study(bore=False, cutsPreserve=True)
    study()
