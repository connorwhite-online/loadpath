"""Where the wall time of a shared-set case goes, and which of its steps stall.

    python bench/stalls.py <case> [<case> ...] [--tier full|coarse] [--limit MIN] [--out DIR]
    python bench/stalls.py --all            every case of loadpath/evals/cases and the truth suite, one at a time
    python bench/stalls.py --table DIR      the table again from the event files of an earlier run

A case is a name from loadpath/evals/cases (run by loadpath.evals.run) or a case id of
loadpath.evals.truth.run --list. It runs as it always does, alone, with no source changed: a hook in
every Python process it starts (a `sitecustomize` on PYTHONPATH) times the stage functions of STAGES and
every linear and eigen solve, and samples the main thread's innermost loadpath line once a second.

Reads as:
- stage table: wall seconds, summing to the case's wall time. A second in which several threads or
  processes work is shared between their stages; the tet prefetch (niced, beside the search) counts only
  while nothing else does; `other` is time under none of the stages.
- STALL: one solve over 100 s, or an iterative one over 300 iterations (docs/NEXT.md, Speed).
- hot lines: where the main threads stood, for time that is no solve. The sampler needs the GIL, so time
  inside a long compiled call lands on the line after it: a pointer to look with py-spy, not a measurement.

Checked: the stage seconds sum to the wall time by construction (tests/test_stalls.py).
The hook costs nothing seen: arm-link, full tier, 4-core box: 103 and 104 s with it, 111 s without (2026-12-31).
"""
from __future__ import annotations

import argparse
import collections
import functools
import glob
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STALL_SECONDS, STALL_ITERS = 100.0, 300

# module -> {function: stage}. The innermost one running names the time.
STAGES = {
    "loadpath.simp": {"optimize": "optimize"},
    "loadpath.constrained": {"optimize_constrained": "optimize (constrained)"},
    "loadpath.switch": {"optimize_switch": "optimize (switch)", "_as_printed": "check (switch)",
                        "check_fire_nonlinear": "check (switch)", "part_compliance": "check (switch)"},
    "loadpath.feel": {"feel_readings": "check (feel)", "feel_readings_cut": "check (feel)",
                      "check_isolation_modal": "check (feel)"},
    "loadpath.cooling": {"_run_cooling_once": "optimize (cooling)", "delivered_readings": "check (cooling)"},
    "loadpath.skinreview": {"skin_review": "skin review", "skin_preflight": "skin review",
                            "finish_review": "skin review"},
    "loadpath.orient": {"choose_build_direction": "orient", "rank_orientations": "orient"},
    "loadpath.domain": {"build_domain": "domain"},
    "loadpath.reconstruct": {"reconstruct": "reconstruct"},
    "loadpath.verify": {"verify_part": "verify", "body_intrusion": "body intrusion", "modal_check": "verify"},
    "loadpath.crosscheck": {"crosscheck": "tet check", "_tet_mesh": "tet mesh"},
    "loadpath.study": {"_prefetch_main": "tet prefetch"},
    "loadpath.placement": {"place": "placement", "insertion_path": "assembly paths",
                           "insertion_motion": "assembly paths"},
    "loadpath.enclosure": {"_settle_legs": "assembly paths", "_first_way": "assembly paths",
                           "enclosure": "enclosure (rest)", "exterior_check": "exterior check",
                           "paths_into_skin": "paths into skin", "check_delivered": "delivered check (rest)",
                           "_retention_check": "retention"},
    "loadpath.shells": {"apply_split": "split", "check_closed": "split"},
    "loadpath.exterior": {"load_exterior": "exterior intake"},
    "loadpath.step": {"export_step": "STEP export"},
    "loadpath.resurface": {"resurface": "resurface"},
    "loadpath.tasks": {"heat_exchanger": "heat exchanger"},
}
BACKGROUND = "tet prefetch"
# a wrapped function that is a solve, not a stage: module -> [(class or None, name)]
SOLVES = {
    "loadpath.direct": [("DirectSolver", "solve_many")],
    "loadpath.mg": [("GridElasticity", "_solve")],
    "loadpath.tetsolve": [(None, "cg")],
    "scipy.sparse.linalg": [(None, n) for n in ("cg", "gmres", "minres", "bicgstab", "eigsh", "lobpcg", "splu",
                                                "spsolve")],
}


# --------------------------------------------------------------- in the case's processes

class _Recorder:
    def __init__(self, out):
        self.fh = open(os.path.join(out, f"{os.getpid()}.jsonl"), "a", buffering=1)
        self.lock = threading.Lock()
        self.stacks = {}                  # thread id -> [stage, ...]
        self.busy = threading.local()     # inside a timed solve: its inner solves are its own
        self.hot = collections.Counter()
        self.note("process", argv=" ".join(sys.orig_argv)[:200], ppid=os.getppid())
        threading.Thread(target=self._sample, daemon=True, name="stalls").start()

    def note(self, ev, **kw):
        line = json.dumps({"t": round(time.time(), 3), "ev": ev, **kw}) + "\n"
        with self.lock:
            self.fh.write(line)

    def stage(self, f, name):
        @functools.wraps(f)
        def g(*a, **k):
            tid = threading.get_ident()
            st = self.stacks.setdefault(tid, [])
            st.append(name)
            self.note("stage", tid=tid, stage=name)
            try:
                return f(*a, **k)
            finally:
                st.pop()
                self.note("stage", tid=tid, stage=st[-1] if st else None)
        return g

    def solve(self, f, name):
        @functools.wraps(f)
        def g(*a, **k):
            if getattr(self.busy, "on", False):
                return f(*a, **k)
            its = [0]
            if name in ("cg", "gmres", "minres", "bicgstab"):
                cb = k.get("callback")

                def count(x):
                    its[0] += 1
                    if cb is not None:
                        cb(x)
                k = {**k, "callback": count}
                if name == "gmres":
                    k.setdefault("callback_type", "pr_norm")
            self.busy.on = True
            t, ok, out = time.time(), False, None
            try:
                out = f(*a, **k)
                ok = True
                return out
            finally:
                self.busy.on = False
                if name == "mg" and ok:
                    its[0] = int(out[1])
                elif name == "tet cg" and ok:
                    its[0] = int(max(out[1], default=0))
                st = self.stacks.get(threading.get_ident()) or [None]
                self.note("solve", solver=name, n=_size(a), its=its[0], took=round(time.time() - t, 3), ok=ok,
                          stage=st[-1], where=_caller())
        return g

    def _sample(self):
        main, last, flushed = threading.main_thread().ident, time.time(), time.time()
        while True:
            time.sleep(1.0)
            now = time.time()
            frame = sys._current_frames().get(main)
            if frame is not None:
                self.hot[_line(frame)] += now - last
            last = now
            if now - flushed > 20:
                self.flush()
                flushed = now

    def flush(self):
        for _ in range(3):
            try:
                hot = dict(self.hot.most_common(40))
                break
            except RuntimeError:          # grew while read
                continue
        else:
            return
        self.note("hot", lines={k: round(v, 1) for k, v in hot.items()})


def _size(args):
    for a in args:
        if getattr(a, "shape", None):
            return int(a.shape[0])
        mesh = getattr(a, "mesh", None)
        if mesh is not None and hasattr(mesh, "n_dof"):
            return int(mesh.n_dof)
    return 0


def _line(frame):
    """`file:function:line` of the innermost loadpath frame, and what it called outside loadpath."""
    leaf = None
    while frame is not None:
        co = frame.f_code
        if f"{os.sep}loadpath{os.sep}" in co.co_filename and "bench" not in co.co_filename:
            where = f"{os.path.basename(co.co_filename)}:{co.co_name}:{frame.f_lineno}"
            return f"{where} > {leaf}" if leaf else where
        if leaf is None:
            leaf = co.co_name
        frame = frame.f_back
    return f"(no loadpath frame) {leaf}"


def _caller():
    return _line(sys._getframe(2))


def _patch(mod, rec):
    for fn, stage in STAGES.get(mod.__name__, {}).items():
        if not hasattr(mod, fn):
            rec.note("missing", name=f"{mod.__name__}.{fn}")
            continue
        setattr(mod, fn, rec.stage(getattr(mod, fn), stage))
    for cls, fn in SOLVES.get(mod.__name__, ()):
        owner = getattr(mod, cls) if cls else mod
        name = {"loadpath.direct": "factor", "loadpath.mg": "mg", "loadpath.tetsolve": "tet cg"}.get(mod.__name__, fn)
        setattr(owner, fn, rec.solve(getattr(owner, fn), name))


class _Finder:
    """Patches a module of STAGES or SOLVES the moment it has loaded, before anyone imports a name from it."""

    def __init__(self, rec):
        self.rec, self.off = rec, threading.local()

    def find_spec(self, name, path=None, target=None):
        if name not in STAGES and name not in SOLVES or getattr(self.off, "on", False):
            return None
        self.off.on = True
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self.off.on = False
        if spec is None or spec.loader is None:
            return None
        run, rec = spec.loader.exec_module, self.rec

        def exec_module(module):
            run(module)
            _patch(module, rec)
        spec.loader.exec_module = exec_module
        return spec


def install(out):
    """Called by the sitecustomize of every process of a case."""
    import atexit

    rec = _Recorder(out)
    sys.meta_path.insert(0, _Finder(rec))
    atexit.register(rec.flush)
    return rec


HOOK = '''import importlib.util, os, sys
_here = os.path.dirname(os.path.abspath(__file__))
# the machine's own sitecustomize still runs
for _p in sys.path:
    _f = os.path.join(_p or ".", "sitecustomize.py")
    if os.path.abspath(_p or ".") != _here and os.path.exists(_f):
        exec(compile(open(_f).read(), _f, "exec"), {"__name__": "sitecustomize", "__file__": _f})
        break
_s = importlib.util.spec_from_file_location("loadpath_stalls", %r)
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
_m.install(os.environ["LOADPATH_STALLS_OUT"])
'''


# --------------------------------------------------------------- reading the events

def read(events):
    """{pid: [event, ...]} of a case's event files."""
    procs = {}
    for f in glob.glob(os.path.join(events, "*.jsonl")):
        rows = []
        for line in open(f):
            try:
                rows.append(json.loads(line))
            except ValueError:            # the line a kill cut short
                pass
        if rows:
            procs[os.path.basename(f)[:-6]] = rows
    return procs


def stage_seconds(procs, t0, t1):
    """{stage: wall seconds} between t0 and t1; sums to t1 - t0."""
    marks = []                            # (time, thread, stage or None)
    for pid, rows in procs.items():
        for r in rows:
            if r["ev"] == "stage":
                marks.append((r["t"], (pid, r["tid"]), r["stage"]))
        end = rows[-1]["t"]
        for th in {(pid, r["tid"]) for r in rows if r["ev"] == "stage"}:
            marks.append((end, th, None))   # a killed process ends its stages
    marks.sort(key=lambda m: m[0])
    on, out, last = {}, collections.Counter(), t0

    def spend(until):
        nonlocal last
        dt = min(until, t1) - last
        if dt <= 0:
            return
        work = [s for s in on.values() if s != BACKGROUND] or list(on.values())
        for s in work or ["other"]:
            out[s] += dt / max(len(work), 1)
        last += dt

    for t, th, stage in marks:
        spend(t)
        if stage is None:
            on.pop(th, None)
        else:
            on[th] = stage
    spend(t1)
    return out


def summary(d):
    """The numbers of one case from its directory (case.json and events/)."""
    procs = read(os.path.join(d, "events"))
    try:
        info = json.load(open(os.path.join(d, "case.json")))
    except OSError:                       # still running: what it has done so far
        info = {"case": os.path.basename(d), "start": min(r[0]["t"] for r in procs.values()), "end": time.time(),
                "result": "running"}
    solves = [{**r, "pid": pid} for pid, rows in procs.items() for r in rows if r["ev"] == "solve"]
    hot = collections.Counter()
    for rows in procs.values():
        lines = [r["lines"] for r in rows if r["ev"] == "hot"]
        if lines:                         # a main thread waiting on its workers says nothing
            hot.update({k: v for k, v in lines[-1].items()
                        if "membudget.py:watch" not in k and not k.endswith(("> wait", "> _try_wait", "> main", "> poll", ") main"))})
    missing = sorted({r["name"] for rows in procs.values() for r in rows if r["ev"] == "missing"})
    return {**info, "stages": dict(stage_seconds(procs, info["start"], info["end"]).most_common()),
            "solves": len(solves), "solveSeconds": round(sum(s["took"] for s in solves), 1),
            "slowest": sorted(solves, key=lambda s: -s["took"])[:5],
            "stalls": [s for s in solves if s["took"] > STALL_SECONDS or s["its"] > STALL_ITERS],
            "hot": hot.most_common(12), "missing": missing}


def table(sums):
    """Markdown: a row per case, then what stands out in each."""
    md = ["| case | wall s | result | stages (s, % of wall) | solves | slowest solve | stalls |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for s in sums:
        wall = s["end"] - s["start"]
        big = [f"{k} {v:.0f} ({100 * v / wall:.0f}%)" for k, v in s["stages"].items() if v >= 0.03 * wall]
        w = s["slowest"][0] if s["slowest"] else None
        slow = f"{w['solver']} {w['n']} dofs, {w['its']} its, {w['took']:.0f} s" if w else "-"
        md.append(f"| {s['case']} | {wall:.0f} | {s['result']} | {', '.join(big)} | {s['solves']} in "
                  f"{s['solveSeconds']:.0f} s | {slow} | {len(s['stalls'])} |")
    for s in sums:
        md.append(f"\n### {s['case']}")
        for x in sorted(s["stalls"], key=lambda x: -x["took"])[:10]:
            md.append(f"- STALL: {x['solver']}, {x['n']} dofs, {x['its']} iterations, {x['took']:.0f} s in "
                      f"{x['stage']} at `{x['where']}`" + ("" if x["ok"] else " (raised)"))
        md += [f"- {v:.0f} s `{k}`" for k, v in s["hot"]]
        if s["missing"]:
            md.append(f"- stage functions no longer in the code (fix STAGES): {', '.join(s['missing'])}")
    return "\n".join(md) + "\n"


# --------------------------------------------------------------- running cases

def _known():
    """({eval case names}, {truth case ids})"""
    cases = os.path.join(ROOT, "loadpath", "evals", "cases", "*.json")
    truth = json.load(open(os.path.join(ROOT, "loadpath", "evals", "truth", "manifest.json")))["cases"]
    return ({os.path.splitext(os.path.basename(f))[0] for f in glob.glob(cases)},
            {c["id"] for c in truth if not c.get("eval")})


def _result(card):
    """`pass, 54.2 g, SF 19.0` from a scorecard, or why there is none."""
    try:
        rows = json.load(open(card))
    except (OSError, ValueError):
        return "no scorecard"
    r = (rows if isinstance(rows, list) else rows.get("cases") or [{}])[0]
    if r.get("skipped"):
        return "skipped"
    b = r.get("best") if isinstance(r.get("best"), dict) else {}
    parts = ["pass" if r.get("pass") else "FAIL"]
    if b.get("mass") is not None:
        parts.append(f"{b['mass']:.2f} g")
    if b.get("safetyFactor") is not None:
        parts.append(f"SF {b['safetyFactor']:.2f}")
    if r.get("error"):
        parts.append(str(r["error"])[:80])
    return ", ".join(parts)


def run(case, out, tier="full", limit=None):
    evals, _truth = _known()
    d = os.path.abspath(os.path.join(out, case))
    events, hook = os.path.join(d, "events"), os.path.join(d, "hook")
    for p in (events, hook):
        os.makedirs(p, exist_ok=True)
    for f in glob.glob(os.path.join(events, "*.jsonl")) + glob.glob(os.path.join(d, "case.json")):
        os.remove(f)                      # of this case's last run
    with open(os.path.join(hook, "sitecustomize.py"), "w") as fh:
        fh.write(HOOK % os.path.abspath(__file__))
    env = {**os.environ, "LOADPATH_STALLS_OUT": events,
           "PYTHONPATH": os.pathsep.join([hook] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))}
    scored = os.path.join(d, "out")
    cmd = [sys.executable, "-m", "loadpath.evals.run", case, "--jobs", "1", "--ignore-memory", "--tier", tier, "--out", scored] \
        if case in evals else \
        [sys.executable, "-m", "loadpath.evals.truth.run", case, "--tier", "full" if tier == "full" else "fast",
         "--ignore-memory", "--out", scored]
    t0, cut = time.time(), False
    with open(os.path.join(d, "run.log"), "w") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            proc.wait(timeout=limit * 60 if limit else None)
        except BaseException as exc:
            _stop(proc)
            cut = True
            if not isinstance(exc, subprocess.TimeoutExpired):
                raise
    card = os.path.join(scored, "scorecard.json" if case in evals else "results.json")
    info = {"case": case, "tier": tier, "start": t0, "end": time.time(),
            "result": f"stopped at {limit} min" if cut else _result(card)}
    with open(os.path.join(d, "case.json"), "w") as fh:
        json.dump(info, fh)
    return summary(d)


def _stop(proc):
    """Ends the case and the processes it started (some in sessions of their own)."""
    ps = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True).stdout
    kids = collections.defaultdict(list)
    for line in ps.splitlines():
        pid, ppid = map(int, line.split())
        kids[ppid].append(pid)
    todo = [proc.pid]
    while todo:
        pid = todo.pop()
        todo += kids[pid]
        try:
            os.kill(pid, 9)
        except ProcessLookupError:
            pass
    proc.wait()


def main(argv=None):
    p = argparse.ArgumentParser(prog="bench/stalls.py", description=__doc__.split("\n")[0])
    p.add_argument("cases", nargs="*")
    p.add_argument("--all", action="store_true")
    p.add_argument("--tier", choices=["full", "coarse"], default="full")
    p.add_argument("--limit", type=float, help="minutes a case may take; its table is then of what ran")
    p.add_argument("--out", default="stalls-out")
    p.add_argument("--table", metavar="DIR")
    a = p.parse_args(argv)
    if a.table:
        print(table([summary(os.path.dirname(f)) for f in sorted(glob.glob(os.path.join(a.table, "*", "events")))]))
        return 0
    evals, truth = _known()
    cases = a.cases or (sorted(evals) + sorted(truth) if a.all else [])
    unknown = set(cases) - evals - truth
    if unknown or not cases:
        p.error(f"unknown case(s) {sorted(unknown)}" if unknown else "name a case, or --all")
    sums = []
    for c in cases:
        sums.append(run(c, a.out, a.tier, a.limit))
        print(table(sums[-1:]), flush=True)
    with open(os.path.join(a.out, "stalls.md"), "w") as fh:
        fh.write(table(sums))
    return 0


if __name__ == "__main__":
    sys.exit(main())
