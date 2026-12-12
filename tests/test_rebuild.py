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
