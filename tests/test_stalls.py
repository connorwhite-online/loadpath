# ci-group: study
"""bench/stalls.py: the stage seconds sum to the wall time, and a solve past the limits is called a stall in
whichever process it ran."""
import importlib.util
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("stalls", os.path.join(ROOT, "bench", "stalls.py"))
stalls = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stalls)


def _stage(t, tid, stage):
    return {"t": t, "ev": "stage", "tid": tid, "stage": stage}


def test_stage_seconds_sum_to_the_wall_time():
    procs = {"1": [_stage(1, 7, "verify"), _stage(5, 7, None), _stage(8, 7, "optimize"), _stage(9, 7, None)],
             # the prefetch counts only alone (5 to 6); its process is killed at 6
             "2": [_stage(2, 7, "tet prefetch"), {"t": 6, "ev": "hot", "lines": {}}],
             "3": [_stage(3, 7, "optimize"), _stage(5, 7, None)]}
    s = stalls.stage_seconds(procs, 0, 10)
    assert abs(sum(s.values()) - 10) < 1e-9
    assert abs(s["verify"] - 3) < 1e-9 and abs(s["optimize"] - 2) < 1e-9   # 3 to 5 shared
    assert abs(s["tet prefetch"] - 1) < 1e-9 and abs(s["other"] - 4) < 1e-9


def test_the_hook_reaches_a_child_process_and_flags_a_slow_cg(tmp_path):
    events, hook = tmp_path / "events", tmp_path / "hook"
    events.mkdir()
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(stalls.HOOK % stalls.__file__)
    # a 1D Laplacian without a preconditioner takes a CG as many iterations as it has points
    child = ("import numpy as np, scipy.sparse as sp\nfrom scipy.sparse.linalg import cg\n"
             "n = 700\nk = sp.diags([-1, 2, -1], [-1, 0, 1], shape=(n, n)).tocsr()\n"
             "assert cg(k, np.random.default_rng(0).random(n), rtol=1e-10, maxiter=5000)[1] == 0\n")
    parent = f"import subprocess, sys\nsys.exit(subprocess.run([sys.executable, '-c', {child!r}]).returncode)"
    env = {**os.environ, "PYTHONPATH": str(hook), "LOADPATH_STALLS_OUT": str(events)}
    assert subprocess.run([sys.executable, "-c", parent], env=env).returncode == 0
    (tmp_path / "case.json").write_text(json.dumps({"case": "x", "start": 0, "end": 1, "result": "pass"}))
    s = stalls.summary(str(tmp_path))
    assert len(s["stalls"]) == 1 and s["stalls"][0]["its"] > stalls.STALL_ITERS and s["stalls"][0]["n"] == 700
    assert "STALL: cg, 700 dofs" in stalls.table([s])


def test_the_stage_functions_still_exist():
    """A renamed stage function would read as `other`."""
    import ast

    for mod, fns in stalls.STAGES.items():
        with open(os.path.join(ROOT, *mod.split(".")) + ".py") as fh:
            names = {n.name for n in ast.parse(fh.read()).body if isinstance(n, ast.FunctionDef)}
        assert not set(fns) - names, (mod, set(fns) - names)
