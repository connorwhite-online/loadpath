"""
Tests for `loadpath rebuild` (rebuild.py): editing a study by id-keyed path,
the noop tier, and the keep/cold choice against the accepted margin band.
The verify is stubbed (it is verify_part, tested elsewhere); small and fast.
Run: `python3 tests/test_rebuild.py`.
"""
import copy
import json
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadpath import rebuild as rb  # noqa: E402

CASE = json.loads((ROOT / "loadpath" / "evals" / "cases" / "bell-crank.json").read_text())


def _prev(tmp: Path) -> Path:
    prev = tmp / "prev"
    prev.mkdir()
    (prev / "study.json").write_text(json.dumps(CASE))
    (prev / "part.stl").write_text("solid x\nendsolid x\n")
    rep = {"best": 0, "seconds": 100.0, "outcomes": [{"stl": "/elsewhere/part.stl", "mass": 24.6,
           "cases": [{"name": "push", "safetyFactor": 4.4, "deflection": 0.05}]}]}
    (prev / "report.json").write_text(json.dumps(rep))
    return prev


def test_set_path_by_id():
    new = rb.apply_edits(CASE, [{"path": "loadCases[push].loads[0].force", "value": [0, 700, 0]}])
    assert new["loadCases"][0]["loads"][0]["force"] == [0, 700, 0]
    assert CASE["loadCases"][0]["loads"][0]["force"] == [0, 500, 0]   # the original is untouched
    try:
        rb.apply_edits(CASE, [{"path": "keepOut[nope].r", "value": 1}])
    except KeyError:
        return
    raise AssertionError("an unknown id must raise")


def test_dry_run_names_the_change_and_scale():
    with tempfile.TemporaryDirectory() as t:
        prev = _prev(Path(t))
        rec = rb.rebuild(str(prev), None, str(Path(t) / "new"), edits=[
            {"path": "loadCases[push].loads[0].force", "value": [0, 750, 0]}], dry_run=True)
        assert [c["path"] for c in rec["inputsChanged"]] == ["loadCases[push].loads[0].force"]
        assert abs(rec["uniformLoadScale"]["factor"] - 1.5) < 1e-9
        assert rec["policy"]["tier"] == "dry-run"


def test_noop_delivers_previous_part():
    with tempfile.TemporaryDirectory() as t:
        prev = _prev(Path(t))
        new = Path(t) / "new"
        study = Path(t) / "same.json"
        study.write_text(json.dumps(CASE))
        rec = rb.rebuild(str(prev), str(study), str(new))
        assert rec["policy"]["tier"] == "noop" and rec["stagesRecomputed"] == []
        assert (new / "best.stl").exists() and (new / "rebuild.json").exists()


def test_keep_only_inside_the_band(monkeypatch=None):
    def run(margin):
        orig = rb.verify_under
        rb.verify_under = lambda *a, **k: {"margin": margin, "passes": margin >= 1.0,
                                           "report": {"mass": 24.6, "cases": []}}
        try:
            with tempfile.TemporaryDirectory() as t:
                prev = _prev(Path(t))
                try:
                    return rb.rebuild(str(prev), None, str(Path(t) / "n"), edits=[
                        {"path": "loadCases[push].loads[0].force", "value": [0, 700, 0]}],
                        run_args=["--no-such-flag"])
                except SystemExit:
                    return {}
        finally:
            rb.verify_under = orig
    assert run(1.05)["policy"]["tier"] == "keep"
    assert run(1.5)["policy"]["tier"] == "cold" and "above" in run(1.5)["policy"]["why"]
    assert run(0.9)["policy"]["tier"] == "cold" and "fails" in run(0.9)["policy"]["why"]


def _prev_with_field(tmp: Path, margin_at=((0.25, 3.9), (0.125, 3.5), (0.0625, 1.5)), cells=40) -> Path:
    import numpy as np

    from loadpath.study import load_field, save_field

    prev = _prev(tmp)
    outs = [{"stl": f"/elsewhere/p{i}.stl", "mass": 400 * v, "volumeFraction": v, "margin": m, "passes": m >= 1,
             "cases": []} for i, (v, m) in enumerate(margin_at)]
    best = len(outs) - 1
    (prev / f"p{best}.stl").write_text("solid x\nendsolid x\n")
    (prev / "report.json").write_text(json.dumps({"best": best, "seconds": 100.0, "outcomes": outs,
                                                  "domain": {"pitch": 2.0, "cells": cells}}))
    xp = np.linspace(0, 1, cells)
    save_field(str(prev / f"p{best}.field.npz"), xp, 2.0, cells, level=xp, design=xp ** 2)
    assert np.allclose(load_field(str(prev / f"p{best}.field.npz"))[0], xp, atol=1e-6)   # remesh reads what it did
    return prev


def test_step_fraction_from_the_measured_slope():
    import math

    outs = [{"volumeFraction": 0.25, "margin": 3.9}, {"volumeFraction": 0.125, "margin": 3.5},
            {"volumeFraction": 0.0625, "margin": 1.5}]
    a = rb.margin_slope(outs, 2, heavier=True)
    assert abs(a - math.log(3.5 / 1.5) / math.log(2)) < 1e-12      # the pick and the fraction next to it
    assert rb.margin_slope(outs, 2, heavier=False) == a            # nothing lighter: the other side
    assert rb.margin_slope(outs[2:], 0, True) is None              # one outcome measures no slope
    assert rb.margin_slope([outs[2], {"volumeFraction": 0.1, "margin": 1.2}], 0, True) is None   # not rising
    # on margin ~ vf ** a through the measured point, the step lands on the aim
    v = rb.step_fraction(0.0625, 0.8, a)
    assert abs(0.8 * (v / 0.0625) ** a - rb.AIM) < 1e-12
    assert abs(rb.step_fraction(0.1, 0.5, None) - 0.1 * rb.AIM / 0.5) < 1e-12   # the search's linear step


def test_seed_brackets_and_refuses_another_grid():
    import os
    import types

    with tempfile.TemporaryDirectory() as t:
        prev = _prev_with_field(Path(t))
        out = Path(t) / "o"
        out.mkdir()
        path, what = rb.write_seed(str(prev), json.loads((prev / "report.json").read_text()), 0.8, str(out))
        assert path and "design variables" in what and "slope" in what
        os.environ[rb.SEED_ENV] = path
        try:
            assert rb.seed_carry() == {"pitch": 2.0}
            seed = rb.Seed.open(types.SimpleNamespace(n_elem=40, pitch=2.0))
            assert seed.ok and seed.bracket() == ((0.0625, 0.8), None)     # a failing part is the low end
            v = seed.first_fraction(0.02, 0.7)
            assert 0.0625 < v <= 0.125
            assert abs(seed.x[-1] - 1.0) < 1e-6 and abs(seed.x[20] - (20 / 39) ** 2) < 1e-6   # x, not xphys
            # still failing at v: the slope is the one read under the edited study now
            nxt = seed.next_fraction(v, 0.9)
            import math
            a = math.log(0.9 / 0.8) / math.log(v / 0.0625)
            assert abs(nxt - v * (rb.AIM / 0.9) ** (1 / a)) < 1e-12
            assert not seed.summary()["used"]
            assert not rb.Seed.open(types.SimpleNamespace(n_elem=41, pitch=2.0)).ok
            assert not rb.Seed.open(types.SimpleNamespace(n_elem=40, pitch=2.1)).ok
        finally:
            del os.environ[rb.SEED_ENV]
        assert rb.Seed.open(types.SimpleNamespace(n_elem=40, pitch=2.0)) is None and rb.seed_carry() is None
        # a part with margin to spare is the high end, and steps down
        path, _ = rb.write_seed(str(prev), json.loads((prev / "report.json").read_text()), 1.5, str(out))
        os.environ[rb.SEED_ENV] = path
        try:
            seed = rb.Seed.open(types.SimpleNamespace(n_elem=40, pitch=2.0))
            assert seed.bracket() == (None, (0.0625, 1.5)) and 0.03125 <= seed.first_fraction(0.02, 0.7) < 0.0625
        finally:
            del os.environ[rb.SEED_ENV]


def test_step_delivers_only_what_the_run_passed():
    """The step's run is stubbed (a report.json as `loadpath run` leaves it): rebuild delivers its pick only
    when the search started from the seed and the pick passes, keeps a passing previous part when nothing
    lighter passed, and otherwise runs cold."""
    import subprocess
    import types

    def run(margin, used, new_passes, new_mass=20.0):
        calls = []

        def fake(cmd, **kw):
            seeded = rb.SEED_ENV in (kw.get("env") or {})
            calls.append("step" if seeded else "cold")
            out = Path(cmd[cmd.index("--out") + 1])
            rep = {"best": 0 if (new_passes or not seeded) else None, "seconds": 1.0,
                   "domain": {"rebuildSeed": {"used": used, "why": "w"}} if seeded else {},
                   "outcomes": [{"stl": str(out / "n.stl"), "mass": new_mass if seeded else 30.0,
                                 "passes": bool(new_passes or not seeded), "margin": 1.05, "cases": []}]}
            (out / "report.json").write_text(json.dumps(rep))
            (out / "n.stl").write_text("solid x\nendsolid x\n")
            return types.SimpleNamespace(returncode=0, stderr="")

        orig, orig_run = rb.verify_under, subprocess.run
        rb.verify_under = lambda *a, **k: {"margin": margin, "passes": margin >= 1.0,
                                           "report": {"mass": 24.6, "cases": []}}
        subprocess.run = fake
        try:
            with tempfile.TemporaryDirectory() as t:
                prev = _prev_with_field(Path(t))
                rec = rb.rebuild(str(prev), None, str(Path(t) / "n"), edits=[
                    {"path": "loadCases[push].loads[0].force", "value": [0, 900, 0]}])
                return rec, calls, sorted(p.name for p in (Path(t) / "n").iterdir())
        finally:
            rb.verify_under, subprocess.run = orig, orig_run

    rec, calls, files = run(0.8, True, True)
    assert rec["policy"]["tier"] == "step" and calls == ["step"] and rec["validator"]["passes"]
    assert rec["step"]["search"]["used"] and rec["mass"]["after"] == 20.0
    rec, calls, files = run(0.8, False, True)          # the search did not use the seed: not a step
    assert rec["policy"]["tier"] == "cold" and calls == ["step", "cold"] and "step-rejected" in files
    assert "no step" in rec["policy"]["why"] and rec["mass"]["after"] == 30.0
    rec, calls, files = run(0.8, True, False)          # nothing from the previous design passed
    assert rec["policy"]["tier"] == "cold" and calls == ["step", "cold"]
    rec, calls, files = run(1.5, True, False)          # the previous part passes and nothing lighter did
    assert rec["policy"]["tier"] == "keep" and calls == ["step"] and "best.stl" in files
    rec, calls, files = run(1.5, True, True, new_mass=40.0)   # (24.6 g before: heavier is no step down)
    assert rec["policy"]["tier"] == "keep" and rec["mass"]["after"] == 24.6
    rec, calls, files = run(1.5, True, True)
    assert rec["policy"]["tier"] == "step" and rec["mass"]["after"] == 20.0


def test_warm_tier_for_a_moved_feature():
    """A moved boss changes the grid: the step does not apply, the warm tier runs the edited study from the mapped
    design (run and map stubbed), delivers its pick when the seed was used and it passes, and says cold when the map
    was refused (the run was a cold one already, so it is not run twice)."""
    import subprocess
    import types

    def run(used, passes):
        calls = []

        def fake(cmd, **kw):
            calls.append("seeded" if rb.SEED_ENV in (kw.get("env") or {}) else "cold")
            out = Path(cmd[cmd.index("--out") + 1])
            rep = {"best": 0, "seconds": 1.0, "domain": {"rebuildSeed": {"used": used, "why": "refused"}},
                   "outcomes": [{"stl": str(out / "n.stl"), "mass": 20.0, "passes": passes, "margin": 1.05, "cases": []}]}
            (out / "report.json").write_text(json.dumps(rep))
            (out / "n.stl").write_text("solid x\nendsolid x\n")
            return types.SimpleNamespace(returncode=0, stderr="")

        saved = (rb.verify_under, subprocess.run, rb.warm_applies, rb.write_warm_seed)
        rb.verify_under = lambda *a, **k: {"margin": 0.7, "passes": False, "report": {"mass": 24.6, "cases": []}}
        rb.warm_applies = lambda *a, **k: None
        rb.write_warm_seed = lambda *a, **k: ("/s.npz", "mapped")
        subprocess.run = fake
        try:
            with tempfile.TemporaryDirectory() as t:
                prev = _prev_with_field(Path(t))
                rec = rb.rebuild(str(prev), None, str(Path(t) / "n"), edits=[
                    {"path": "keepOut[a-pin].shape.center", "value": [52, 0, 0]}])
                return rec, calls
        finally:
            rb.verify_under, subprocess.run, rb.warm_applies, rb.write_warm_seed = saved

    rec, calls = run(True, True)
    assert rec["policy"]["tier"] == "warm" and calls == ["seeded"] and rec["validator"]["passes"]
    rec, calls = run(False, True)
    assert rec["policy"]["tier"] == "cold" and calls == ["seeded"] and "not used" in rec["policy"]["why"]
    rec, calls = run(True, False)          # the warm pick did not pass: the edited study runs cold
    assert rec["policy"]["tier"] == "cold" and calls == ["seeded", "cold"]


def test_step_only_where_the_grid_stands():
    old = CASE
    new = rb.apply_edits(old, [{"path": "loadCases[push].loads[0].force", "value": [0, 900, 0]}])
    ch = rb.diff_studies(old, new)
    assert rb.step_applies(ch, sorted(rb.impact_of(ch, None)), rb.uniform_load_scale(old, new), new) is None
    turned = rb.apply_edits(old, [{"path": "loadCases[push].loads[0].force", "value": [300, 400, 0]}])
    ch = rb.diff_studies(old, turned)
    assert "domain" in rb.step_applies(ch, sorted(rb.impact_of(ch, None)), rb.uniform_load_scale(old, turned), turned)
    target = rb.apply_edits(old, [{"path": "goal.safetyFactor", "value": 4.0}])
    ch = rb.diff_studies(old, target)
    stages = sorted(rb.impact_of(ch, None))
    assert ("domain" in stages) == (rb.step_applies(ch, stages, None, target) is not None)


def test_search_starts_from_the_seed():
    """The search itself (study._search) on a small lug: seeded, its first part is warm from the previous
    design at the fraction the seed's margin points at, and the seed's fraction is one end of its bracket."""
    import os

    import numpy as np

    import loadpath.study as S
    from loadpath.spec import study_from_dict

    lug = {
        "name": "lug",
        "designSpace": {"type": "box", "min": [0, -15, -4], "max": [60, 15, 4]},
        "preserve": [{"id": "eye", "shape": {"type": "cylinder", "center": [48, 0, 0], "axis": "z", "length": 8, "r": 9}}],
        "keepOut": [{"id": "pin", "shape": {"type": "cylinder", "center": [48, 0, 0], "axis": "z", "length": 12, "r": 4}}],
        "supports": [{"shape": {"type": "box", "min": [-1, -16, -5], "max": [0.01, 16, 5]}}],
        "loadCases": [{"name": "pull", "loads": [{"region": "pin", "force": [0, -80, 0]}]}],
        "material": "pa12", "goal": {"volumeFraction": 0.3}, "symmetry": ["z"],
        "resolution": {"pitch": 2.0}, "maxIterations": 25,
    }
    from loadpath.domain import build_domain
    from loadpath.simp import filter_radius

    st = study_from_dict(copy.deepcopy(lug))
    dom = build_domain(st, cut_walls=True)
    o = S.design_at(st, dom, filter_radius(dom, st.length_scale, st.min_hole), 0.3, verify=False)   # the "previous" design
    with tempfile.TemporaryDirectory() as t:
        seed = os.path.join(t, "seed.npz")
        # a previous part that read margin 0.8 under the edited study: the step goes up from its design
        np.savez_compressed(seed, x=np.asarray(o.x, np.float32), vf=0.3, margin=0.8, slope=1.0, pitch=dom.pitch,
                            carry=json.dumps({"method": "search"}))
        runs, S._MAX_SEARCH_RUNS = S._MAX_SEARCH_RUNS, 1
        os.environ[rb.SEED_ENV] = seed
        os.environ["LOADPATH_BOUND"] = "0"      # (not the solid block's reading: one part is what this test reads)
        try:
            r = S.run_study(study_from_dict({**copy.deepcopy(lug), "resolution": {},
                                             "goal": {"safetyFactor": 3.0, "volumeFraction": 0.6, "confirm": "voxel"}}))
        finally:
            del os.environ[rb.SEED_ENV], os.environ["LOADPATH_BOUND"]
            S._MAX_SEARCH_RUNS = runs
    info = r.domain["rebuildSeed"]
    assert info["used"] and r.domain["pitch"] == dom.pitch and r.domain["cells"] == dom.n_elem   # the seed's grid
    q = r.outcomes[0]
    assert abs(q.volume_fraction - 0.3 * rb.AIM / 0.8) < 1e-9 and q.report["start"].startswith("warm from the previous design")
    assert q.report.get("margin") is not None          # read by the search's own check, as any part


def test_keep_check_reads_the_study_as_the_run_settled_it():
    """verify_under reads a part through the grid and build direction the previous run settled (carried_study),
    as the step's run does: without them the wall bracket's part read 1.21 at x2.2 where the run read 0.97
    (no layer-bond limit). The carry is read from the previous folder (previous_carry)."""
    from loadpath.spec import study_from_dict

    wall = json.loads((ROOT / "loadpath" / "evals" / "cases" / "wall-bracket.json").read_text())
    st = study_from_dict(wall, base_dir=str(ROOT / "loadpath" / "evals" / "cases"))
    assert st.process.build == "auto" and st.pitch is None
    with tempfile.TemporaryDirectory() as t:
        prev = _prev_with_field(Path(t))
        rep = json.loads((prev / "report.json").read_text())
        rep["orientation"] = [{"direction": "+y"}]
        (prev / "report.json").write_text(json.dumps(rep))
        carry = rb.previous_carry(str(prev))
    assert carry["pitch"] == 2.0 and carry["build"] == "+y" and carry["overhangs"] is False
    got = rb.carried_study(st, carry)
    assert got.pitch == 2.0 and got.process.build != "auto" and got.process.overhangs_declared
    assert rb.previous_carry("/nonexistent") is None


def test_spawn_hands_its_job_the_given_environment():
    import os
    import subprocess

    from loadpath import mcp_server

    seen = {}

    class P:
        pid = 1

    def popen(cmd, **kw):
        seen.update(kw["env"])
        return P()

    orig, home = subprocess.Popen, os.environ.get("LOADPATH_HOME")
    with tempfile.TemporaryDirectory() as t:
        os.environ["LOADPATH_HOME"] = t
        subprocess.Popen = popen
        try:
            mcp_server._spawn("study", "n", {}, ["version"], env={rb.SEED_ENV: "/s.npz"})
        finally:
            subprocess.Popen = orig
            if home is None:
                del os.environ["LOADPATH_HOME"]
            else:
                os.environ["LOADPATH_HOME"] = home
    assert seen[rb.SEED_ENV] == "/s.npz" and seen["PYTHONUNBUFFERED"] == "1"


def test_edit_verb_routes_surface_and_study_edits():
    from loadpath import editverb, mcp_server
    with tempfile.TemporaryDirectory() as d:
        step = Path(d) / "car.step"
        step.write_text("ISO-10303-21;")
        assert editverb.is_surface_output(str(step)) and editverb.is_surface_output(d)
        prev = _prev(Path(d))
        assert not editverb.is_surface_output(str(prev))
        try:
            editverb.edit(str(step), None, str(Path(d) / "o"), edits=None)
            raise AssertionError("a surface output with no handles must be refused")
        except ValueError as exc:
            assert "handles" in str(exc)
        try:
            editverb.edit(str(prev), None, str(Path(d) / "o"), edits=[{"path": "a", "value": 1}], handles=[{}])
            raise AssertionError("handles and study edits together must be refused")
        except ValueError:
            pass
        got = mcp_server.edit_job(str(step), handles=[{"handle": "h", "delta": [0, 0, 1]}], base_dir=d)
        assert got["ok"] is False and got["error"]  # surfedit missing or the output unreadable: a clear error, not a crash
    assert "loadpath_edit" in mcp_server.TOOLS and "loadpath_rebuild" in mcp_server.TOOLS


def test_failed_confirm_falls_to_the_next_part_that_passed():
    """Quick mode has no confirm runs: the lighter pick failed its one confirm and the heavier part that passed
    its analysis (wall bracket moved 6 mm: 44.6 g) was dropped, so the rebuild paid for a cold run too. It is
    confirmed next, lightest first; one that fails the confirm is never delivered."""
    from types import SimpleNamespace as NS

    from loadpath.study import _confirm_next

    def out(vf, mass, passes=True):
        return NS(volume_fraction=vf, passes=passes, report={"mass": mass})

    outs = [out(0.05, 30.0, False), out(0.07, 40.0), out(0.08, 44.6), out(0.2, 90.0)]
    asked = []

    def confirm(margins):
        def f(o):
            asked.append(o.volume_fraction)
            return margins[o.volume_fraction]
        return f

    # the 0.07 part fails its confirm, the 0.08 holds: it is delivered and the 0.2 one is never confirmed
    assert _confirm_next(outs, outs[0], set(), confirm({0.07: 0.8, 0.08: 1.8}), None) == 2
    assert asked == [0.07, 0.08] and not outs[1].passes and outs[2].passes
    # nothing holds: nothing is delivered
    outs = [out(0.05, 30.0, False), out(0.07, 40.0)]
    assert _confirm_next(outs, outs[0], set(), confirm({0.07: 0.5}), None) is None
    # a confirmed lighter part ends the walk without another confirm
    outs = [out(0.05, 30.0, False), out(0.07, 40.0), out(0.08, 44.6)]
    asked.clear()
    assert _confirm_next(outs, outs[0], {1}, confirm({}), None) == 1 and not asked
    # out of time: no confirm is started
    assert _confirm_next(outs, outs[0], set(), confirm({}), lambda: True) is None


if __name__ == "__main__":
    bad = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception:
                bad += 1
                print("FAIL", name)
                traceback.print_exc()
    sys.exit(1 if bad else 0)
