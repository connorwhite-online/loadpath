"""Peak memory per eval case: measured from outside, refused before the start, stopped before the kernel (membudget)."""
# ci-group: study
import json
import os
import subprocess
import sys

import pytest

from loadpath import membudget as mb
from loadpath.evals import run as ev


def _hold(mb_, how="here"):
    """Touch `mb_` MB, here or in a process of its own, and return a row."""
    code = f"import numpy as np, time; x = np.ones(int({mb_}e6 / 8)); time.sleep(0.6)"
    if how == "child":
        subprocess.run([sys.executable, "-c", code], check=True)
    else:
        exec(code, {})  # noqa: S102 - our own two lines
    return {"case": "hold", "pass": True, "blob": "x" * 300_000}     # larger than a pipe's buffer


def _exit(code):
    os._exit(code)


def _row(path, out, tier="full", critic=None, spread=False):
    return _hold(1500 if "big" in path else 1)


def test_peak_counts_what_the_case_started():
    row, mem = mb.run(_hold, 400, "child")
    assert row["pass"] and len(row["blob"]) == 300_000
    # the array, and two interpreters under 0.4 GB each
    assert 0.4 <= mem["peakGB"] <= 1.2, mem


def test_a_case_over_the_limit_is_stopped_and_says_so():
    row, mem = mb.run(_hold, 1500, limit=0.9e9)
    assert row is None and 0.9 <= mem["peakGB"] < 1.7 and mem["allowedGB"] == 0.9
    assert "stopped for memory" in mb.failure(mem) and "0.9 GB allowed" in mb.failure(mem)
    row, mem = mb.run(_exit, 3)
    assert row is None and mem["died"] == 3 and "exit code 3" in mb.failure(mem)


def test_a_run_cut_off_leaves_its_peak(tmp_path):
    held = iter([True, True, False])
    note = tmp_path / "c.memory.json"
    seen = []

    def running():
        if note.exists():
            seen.append(json.load(open(note)))
        return next(held)
    mem = mb.watch(os.getpid(), running, None, "c", str(tmp_path))
    book = mb.record("full", seen[-1], str(tmp_path / "book.json"))
    assert book["full"]["c"]["peakGB"] == mem["peakGB"] > 0 and book["full"]["c"]["unfinished"]
    assert not note.exists()            # a finished case has it in its row


def test_refusal_reads_the_record_and_names_the_field(tmp_path, monkeypatch):
    monkeypatch.setattr(mb, "free_bytes", lambda: 64e9)       # not what this box has free while the tests run
    p = str(tmp_path / "memory.json")
    rows = [{"case": "a", "seconds": 10, "memory": {"peakGB": 8.3, "allowedGB": 13.0}},
            {"case": "b", "seconds": 10, "memory": {"peakGB": 12.9, "allowedGB": 13.0, "stopped": "it held 13 GB"}},
            {"case": "crashed", "memory": {"peakGB": 1.0, "died": 1}}, {"case": "not run", "refused": True}]
    book = mb.record("full", rows, p, "abc")
    assert set(book["full"]) == {"a", "b"} and json.load(open(p)) == book
    assert mb.refusal("full", "a", 8.4e9, book) is None
    assert mb.refusal("full", "never measured", 1e9, book) is None
    why = mb.refusal("full", "a", 4.3e9, book)
    assert "peaked at 8.3 GB" in why and "No setting has been measured" in why, why
    # a stopped case showed a floor, not a peak: no better off on the same box
    assert "outgrew 13.0 GB" in mb.refusal("full", "b", 13.2e9, book)
    # only a setting that ran to its end in the room there is gets named, and the case's own peak stays
    tries = [{"case": "a", "set": "goal.confirm=voxel", "pass": True, "memory": {"peakGB": 4.0}},
             {"case": "a", "set": "x=1", "pass": True, "memory": {"peakGB": 5.0}},
             {"case": "a", "set": "x=2", "memory": {"peakGB": 4.1, "stopped": "over"}}]
    book = mb.record("full", tries, p)
    why = mb.refusal("full", "a", 4.3e9, book)
    assert "--set goal.confirm=voxel fits: 4.0 GB" in why and book["full"]["a"]["peakGB"] == 8.3, why


def test_set_changes_the_case_as_run(monkeypatch):
    monkeypatch.setenv("LOADPATH_EVAL_SET", "goal.confirm=voxel resolution.maxElements=9000")
    raw = {"goal": {"safetyFactor": 2}}
    assert ev._apply_set(raw) == {"goal": {"safetyFactor": 2, "confirm": "voxel"}, "resolution": {"maxElements": 9000}}
    assert raw == {"goal": {"safetyFactor": 2}}


def test_evals_stop_the_big_case_and_keep_the_others(tmp_path):
    rows = [ev._measured(_row, f, str(tmp_path), "coarse", None, False, 0.9e9) for f in ("small.json", "big.json")]
    assert rows[0]["pass"] and rows[0]["memory"]["peakGB"] < 0.9
    assert rows[1]["case"] == "big" and not rows[1]["pass"] and "stopped for memory" in rows[1]["error"]


def _side_by_side(path, out, tier="full", critic=None, spread=False):
    # two searches at once unless told one at a time
    return _hold(300 if os.environ.get("LOADPATH_WORKERS") == "1" else 1500)


def test_a_stopped_case_runs_again_one_search_at_a_time(tmp_path, monkeypatch):
    for k in mb._ALONE:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(mb, "RECORDS", str(tmp_path / "memory.json"))
    row = ev._measured(_side_by_side, "beam.json", str(tmp_path), "full", None, False, 0.9e9)
    assert row["pass"] and row["memory"]["oneAtATime"] and "stopped" not in row["memory"]
    assert not set(mb._ALONE) & set(os.environ)
    # the record starts it that way next time: no first attempt over the limit
    mb.record("full", [{**row, "case": "beam"}])
    seen = []
    mb.measured("full", "beam", lambda: (seen.append({k: os.environ.get(k) for k in mb._ALONE}), {"peakGB": 1.0}))
    assert seen == [mb._ALONE]


def test_a_refused_case_is_a_row_not_a_run(tmp_path, monkeypatch):
    monkeypatch.setattr(mb, "free_bytes", lambda: 64e9)
    monkeypatch.setattr(mb, "RECORDS", str(tmp_path / "memory.json"))
    mb.record("full", [{"case": "arm-link", "memory": {"peakGB": 6.0, "allowedGB": 13.0}}], commit="abc")
    f = os.path.join(ev.HERE, "cases", "arm-link.json")
    rows = ev._refused([f], "full", 3e9)
    assert rows[0]["refused"] and not rows[0]["pass"]
    assert ev._refused([f], "full", 7e9) == {}
    assert ev._case_bytes(f, "full") == 6.0e9


def test_a_crash_or_another_tier_is_not_recorded(tmp_path):
    p, mem = str(tmp_path / "book.json"), {"peakGB": 2.5}
    assert mb.record("full", [{"case": "speaker", "tier": "full", "error": "KeyError: 'face'", "memory": mem}], p) == {"full": {}}
    with pytest.raises(ValueError, match="coarse"):
        mb.record("full", [{"case": "hub", "tier": "coarse", "memory": mem}], p)


def test_a_box_filled_by_others_is_not_the_cases_peak(tmp_path, monkeypatch):
    free = iter([9e9, 9e9])                                  # `allowed` and the start; then another program's 8.6 GB
    monkeypatch.setattr(mb, "free_bytes", lambda: next(free, 0.4e9))
    monkeypatch.setattr(mb, "_stop", lambda tree: None)
    mem = mb.watch(os.getpid(), lambda: True)
    assert mem["othersGB"] > 7 and "others on it" in mem["stopped"]
    assert mb.record("full", [{"case": "small", "memory": mem}], str(tmp_path / "b.json")) == {"full": {}}


def _guarded(monkeypatch, tmp_path, stops, *flags):
    """guard() on stand-in children: each writes the checkpoint a run would; `stops` says which are stopped."""
    out, seen, real = tmp_path / "out", [], subprocess.Popen

    def popen(cmd, env=None, **kw):
        seen.append((cmd[3:], {k: env.get(k) for k in mb._ALONE}, env["LOADPATH_RUN_STARTED"]))
        (out / "checkpoint" / "calls").mkdir(parents=True, exist_ok=True)
        (out / "checkpoint" / "run.json").write_text("{}")
        return real([sys.executable, "-c", "pass"], env=env)

    monkeypatch.setattr(mb.subprocess, "Popen", popen)
    monkeypatch.setattr(mb, "watch", lambda pid, running, limit, **kw:
                        {"peakGB": 3.0, **({"stopped": "it held 3.0 GB"} if stops.pop(0) else {})})
    monkeypatch.setattr(mb.signal, "signal", lambda *a: None)
    for k in (*mb._ALONE, "LOADPATH_GUARD"):
        monkeypatch.delenv(k, raising=False)
    return mb.guard(["run", "s.json", "--out", str(out), *flags]), seen, out


def test_a_stopped_run_goes_on_from_its_checkpoint_one_thing_at_a_time(monkeypatch, tmp_path):
    code, seen, out = _guarded(monkeypatch, tmp_path, [True, False])
    assert code == 0 and len(seen) == 2
    assert seen[0][0][:2] == ["run", "s.json"] and set(seen[0][1].values()) == {None}
    assert seen[1][0] == ["run", "--resume", str(out)] and seen[1][1] == mb._ALONE
    assert seen[0][2] == seen[1][2]                 # one clock: --time-limit does not start over


def test_a_run_stopped_twice_ends_with_the_reason(monkeypatch, tmp_path, capsys):
    code, seen, out = _guarded(monkeypatch, tmp_path, [True, True])
    st = json.loads((out / "status.json").read_text())
    assert code == 1 and st["state"] == "failed" and "it held 3.0 GB" in st["error"] and "--resume" in st["error"]
    assert json.loads(capsys.readouterr().out)["error"] == st["error"]
    # without checkpoints there is nothing to go on from: it starts again
    _, seen, _ = _guarded(monkeypatch, tmp_path, [True, False], "--no-checkpoint")
    assert seen[1][0][:2] == ["run", "s.json"]


def test_only_a_grid_that_cannot_start_is_refused(monkeypatch):
    monkeypatch.setattr(mb, "free_bytes", lambda: 14e9)
    assert mb.grid_refusal(150_000, 1.0) is None    # study._run_bytes plans 8.9 GB for it; many such runs fit
    assert "resolution.pitch" in mb.grid_refusal(3_000_000, 0.5)
    assert mb.grid_refusal(150_000, 1.0, limit=1e9)
