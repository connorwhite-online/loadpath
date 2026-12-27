"""python -m loadpath.evals.strengthfirst run|summary --out DIR [--parts a,b] [--seeds 1,2]

run: for each part and arm (search, constrained) and seed, copy the eval case without its `expect` block
with goal.method set, run it as a child process (LOADPATH_JITTER=seed), keep the run folder.
summary: one table from the report.json files (mass, tet-confirmed SF, deflection, bodies, wall time).
Assumed: the report's best outcome is the delivered part; its `confirm` block is the independent fine-mesh check.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.join(os.path.dirname(HERE), "cases")
PARTS = ["wall-bracket", "bell-crank", "mbb-beam", "arm-link-cast"]
ARMS = ["search", "constrained"]


GRID = {0: 1.0, 1: 0.85, 2: 1.15}     # scatter by grid (maxElements x factor), not seed: jitter leaves constrained identical


def study_for(part: str, arm: str, seed: int = 0) -> dict:
    d = json.load(open(os.path.join(CASES, part + ".json")))
    d.pop("expect", None)
    base, *mods = arm.split("-")     # "constrained-it300", "constrained-vf0.3" (start fraction), or both
    d.setdefault("goal", {})["method"] = base
    for m in mods:
        if m.startswith("it"):
            d["maxIterations"] = int(m[2:])
        elif m.startswith("px"):     # element size x factor: the knob the constrained arm honours (pitch = minMember / 2.5)
            d.setdefault("resolution", {})["pitch"] = round(float(d.get("minMember", 3.0)) / 2.5 * float(m[2:]), 3)
        elif m.startswith("vf"):
            d["goal"]["volumeFraction"] = float(m[2:])     # the fraction the compliance start design is made at
    if seed in GRID and GRID[seed] != 1.0 and (d.get("resolution") or {}).get("maxElements"):
        d["resolution"]["maxElements"] = int(d["resolution"]["maxElements"] * GRID[seed])
    return d


def run(out: str, parts, seeds, timeout_min=90, jobs=2, arms=None):
    os.makedirs(out, exist_ok=True)
    todo = [(p, a, s) for s in seeds for p in parts for a in (arms or ARMS)]
    running = []
    env0 = dict(os.environ, LOADPATH_THREADS=str(max(1, (os.cpu_count() or 2) // jobs)))
    while todo or running:
        running = [(k, pr) for k, pr in running if pr.poll() is None]
        while todo and len(running) < jobs:
            p, a, s = todo.pop(0)
            tag = f"{p}-{a}-s{s}"
            d = os.path.join(out, tag)
            if os.path.exists(os.path.join(d, "report.json")):
                continue
            os.makedirs(d, exist_ok=True)
            sp = os.path.join(out, tag + ".study.json")
            json.dump(study_for(p, a, s), open(sp, "w"), indent=1)
            env = dict(env0, LOADPATH_TET_PREFETCH="0")      # seeds are grids now (GRID), no jitter
            t0 = time.time()
            cmd = [sys.executable, "-m", "loadpath", "run", sp, "--out", d, "--no-render", "--viewer", "none",
                   "--no-bundle", "--time-limit", str(timeout_min), "--base-dir", CASES]
            pr = subprocess.Popen(cmd, env=env, stdout=open(os.path.join(out, tag + ".log"), "w"),
                                  stderr=subprocess.STDOUT)
            running.append(((tag, t0), pr))
        time.sleep(5)


def summary(out: str) -> str:
    rows = []
    for f in sorted(glob.glob(os.path.join(out, "*", "report.json"))):
        tag = os.path.basename(os.path.dirname(f))
        r = json.load(open(f))
        b = r.get("deliver") or {}
        defl = b.get("maxDeflection")
        sf = b.get("governingSafetyFactor", b.get("safetyFactor"))
        rows.append((tag, b.get("mass"), sf, defl, b.get("bodies"), r.get("seconds"), b.get("safetyFactorMethod")))
    lines = ["| run | mass g | SF (confirm) | defl mm | bodies | s |", "|---|---|---|---|---|---|"]
    for t, m, sf, d, bo, s, _ in rows:
        lines.append(f"| {t} | {m:.2f} | {sf:.2f} | {d:.3f} | {bo} | {s:.0f} |" if m is not None and sf is not None
                     and d is not None else f"| {t} | {m} | {sf} | {d} | {bo} | {s} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default=",".join(PARTS))
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--arms", default=",".join(ARMS), help="search, constrained, auto")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.out, a.parts.split(","), [int(x) for x in a.seeds.split(",")], jobs=a.jobs, arms=a.arms.split(","))
    else:
        print(summary(a.out))


if __name__ == "__main__":
    main()
