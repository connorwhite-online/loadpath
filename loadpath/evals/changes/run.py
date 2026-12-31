"""Run the change benchmark on real parts.

    python -m loadpath.evals.changes.run --list
    python -m loadpath.evals.changes.run PART [PART ...] [--changes move-hole,stretch-10] [--arms cad-edit,loadpath]
                                         [--repeat N] [--full] [--out DIR] [--timeout MIN] [--redo ARM]
    python -m loadpath.evals.changes.run PART --arms cad-agent --prep      # folders + PROMPT.md, to drive by hand
    python -m loadpath.evals.changes.run PART --arms cad-agent --score     # judge what was left in them

Parts are the loaded cases of evals/truth/manifest.json and those of cases.py; the ones held out there need --held-out.
--repeat N does every loadpath run N times, its baseline too, and the table shows the spread. Arms (each makes a baseline part, then one part per change):

    cad-edit        plain CAD with no engineering: the designer's part with the same edit made to it (hole moved,
                    length stretched), nothing resized. The floor: what a change costs if nobody re-checks strength.
    loadpath        `loadpath rebuild` of the baseline run under the changed study (keep, step, warm or cold: its choice)
    loadpath-cold   `loadpath run` of the changed study from nothing
    cad-agent, loadpath-agent   an agent with the prompt in prompts.py, run by --agent-cmd in the part's folder
                    (the prompt on stdin); needs a signed-in agent

An arm only leaves a part.stl. A separate process, which never sees which arm made it, re-reads that file under the
changed study (briefs.score) and says pass or fail against the whole safety factor asked for. A part whose only fault
is a safety factor between NEAR and all of it fails too, counted apart as a near miss; an arm's own claim is recorded beside it (`claims`), never used.
Minutes and peak memory are the arm's, not the validator's. Finished rows are kept in DIR and not run again.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import statistics
import subprocess
import sys
import threading
import time

from . import edits, prompts
from .cases import CASES, HELD_OUT

NEAR = 0.9            # a near miss reaches this share of the safety factor: briefs.SF_SLACK, where the other evals pass a part
# analysis cells of the two readings a part must both pass. Over ten parts read on 40k to 200k cells (README.md) the other
# evals' 40k was up to 24% off the 200k reading, either way; two parts moved 16% and more between these two as well.
CELLS = (120_000, 200_000)
ARMS = ("cad-edit", "loadpath", "loadpath-cold", "cad-agent", "loadpath-agent")
AGENTS = ("cad-agent", "loadpath-agent")
AGENT_CMD = "claude -p --output-format json --max-turns 150 --allowedTools Bash Read Write Edit Glob Grep mcp__loadpath"


# ---------------------------------------------------------------------------------------------------- measuring
def _tree_rss(root):
    """Resident memory (GB) of process `root` and everything under it, read from `ps` (Linux and macOS)."""
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout
    kids, rss = {}, {}
    for line in out.splitlines():
        pid, ppid, kb = map(int, line.split())
        kids.setdefault(ppid, []).append(pid)
        rss[pid] = kb
    todo, seen = [root], set()
    while todo:
        p = todo.pop()
        if p not in seen:
            seen.add(p)
            todo += kids.get(p, [])
    return sum(rss.get(p, 0) for p in seen) / 1048576.0


def measured(cmd, log, timeout, cwd=None, stdin=None, env=None, every=0.5):
    """Run `cmd`; {seconds, peakGB, status}. peakGB is the largest sum over the process tree seen at `every` s (pages
    shared by forked workers count once per process, so it reads high, never low by more than a spike between reads)."""
    from ... import membudget

    t0, peak, low = time.time(), [0.0], []
    with open(log, "w") as fh:
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=cwd, env=env, text=True,
                             stdin=subprocess.PIPE if stdin else subprocess.DEVNULL, start_new_session=True)
        stop = threading.Event()

        def watch():
            last = 0.0
            while not stop.wait(min(every, membudget.EVERY)):
                free = membudget.free_bytes()
                if free is not None and free < membudget.RESERVE_BYTES:
                    # before the kernel picks what to kill: a CI runner went down whole (so101-rotation-pitch-stall)
                    low.append(free)
                    _kill(p)
                    return
                if time.time() - last >= every:
                    peak[0], last = max(peak[0], _tree_rss(p.pid)), time.time()
        w = threading.Thread(target=watch, daemon=True)
        w.start()
        try:
            p.communicate(stdin, timeout=timeout)
            status = "ok" if p.returncode == 0 else "stopped: out of memory" if low else ("killed (out of memory?)" if p.returncode in (-9, 137)
                                                     else f"exit {p.returncode}")
        except subprocess.TimeoutExpired:
            _kill(p)
            status = f"stopped at {timeout / 60:g} min"
        finally:
            stop.set()
            w.join()
    return {"seconds": round(time.time() - t0, 1), "peakGB": round(peak[0], 2), "status": status}


def _kill(p):
    import signal

    try:
        os.killpg(p.pid, signal.SIGKILL)      # the session measured() started, so only what this arm spawned
    except ProcessLookupError:
        pass
    p.wait()


# ---------------------------------------------------------------------------------------------------- validating
def judge(study_path, stl, cells=CELLS):
    """Pass or fail of one delivered part under one study, by loadpath's verifier (briefs.score: one body, inside
    the envelope, keep-outs clear, interfaces present), and by the whole safety factor in every case (strict)."""
    from .. import briefs

    study = json.load(open(study_path))
    here = os.path.dirname(os.path.abspath(study_path))
    # an arm gets no mass limit: heavy is reported, not failed. (1.05: the unedited part is the whole envelope.)
    want = {"safetyFactor": study["goal"].get("safetyFactor", 2.0), "maxSolidFraction": 1.05}
    briefs.ASSETS = here                 # where briefs.gold_study resolves mesh paths; this process scores one part
    rows = [briefs.score({"id": study["name"], "gold": study, "pass": want}, stl, n) for n in cells]
    row = strict(lowest(rows), want["safetyFactor"])
    if os.path.exists(stl):
        row["fingerprint"] = _sha(stl)
    return row


def lowest(rows):
    """One verdict from the same part read on several grids: the reading with the lowest safety factor, with every
    grid's in `readings`. A grid that could not read the part (a failure and no safety factor) decides alone."""
    low = dict(min(rows, key=lambda r: r["safetyFactor"] if r.get("safetyFactor") is not None else -1.0))
    low["readings"] = [r.get("safetyFactor") for r in rows]
    return low


def strict(row, goal):
    """briefs.score passes a part at NEAR x `goal`, because an agent's grid differs from the scorer's. Here the goal is
    the goal: a case below it fails the part, and `nearMiss` says that this is all that is wrong with it."""
    low = [c for c in row.get("cases") or [] if NEAR * goal <= c["safetyFactor"] < goal]
    row["goal"], row["nearMiss"] = goal, bool(low) and not row["failures"]
    row["failures"] = row["failures"] + [f"SF {c['safetyFactor']:.3f} < {goal} in '{c['name']}'" for c in low]
    row["pass"] = not row["failures"]
    return row


def _sha(path):
    import hashlib

    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def _validate(study_path, work, cells=CELLS):
    """judge() in its own process, on a copy in an empty folder: neither the path nor a neighbouring file says which
    arm made it."""
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        stl, out = os.path.join(d, "part.stl"), os.path.join(d, "verdict.json")
        _copy(os.path.join(work, "part.stl"), stl)
        r = subprocess.run([sys.executable, "-m", "loadpath.evals.changes.run", "--judge", study_path, stl, out,
                            "--cells", ",".join(map(str, cells))],
                           capture_output=True, text=True)
        if not os.path.exists(out):
            return {"pass": False, "failures": [f"validator died (exit {r.returncode}): " + r.stderr.strip()[-200:]]}
        return json.load(open(out))


# --------------------------------------------------------------------------------------------------------- arms
def _claims(out):
    """What the run says of its own part (shown beside the validator's word, not used)."""
    try:
        rep = json.load(open(os.path.join(out, "report.json")))
        o = rep["outcomes"][rep["best"]]
        read = o["confirm"] if isinstance(o.get("confirm"), dict) and o["confirm"].get("safetyFactor") else o
        return {"passes": o.get("passes"), "mass": round(o["mass"], 2), "margin": o.get("margin"),
                "safetyFactor": read.get("safetyFactor")}
    except (OSError, KeyError, TypeError, IndexError, ValueError):
        pass
    try:                                # a kept part has no run of its own: rebuild.json speaks for it
        rec = json.load(open(os.path.join(out, "rebuild.json")))
        if (rec.get("mass") or {}).get("after") is not None:
            return {"passes": rec["validator"]["passes"], "mass": round(rec["mass"]["after"], 2),
                    "margin": rec["validator"].get("margin")}
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def _copy(src, dst):
    if os.path.exists(src):
        shutil.copy(src, dst)


def make(arm, change, root, a):
    """Leave root/<arm>/<change>/part.stl; returns the measurements."""
    work = os.path.join(root, arm, change)
    studies = os.path.join(root, "studies")
    study_path = os.path.join(studies, change + ".json")
    base = os.path.join(root, arm, "baseline")
    log, limit = os.path.join(work, "log.txt"), a.timeout * 60
    py = [sys.executable, "-m", "loadpath"]
    quick = [] if a.full else ["--quick"]
    if arm == "cad-edit":
        # the edit itself was made (and timed) when the studies were written: the envelope is the edited part
        study = json.load(open(study_path))
        edits.space_mesh(study, studies).export(os.path.join(work, "part.stl"))
        t = json.load(open(os.path.join(studies, "changes.json"))).get(change, {}).get("editSeconds", 0.0)
        return {"seconds": t, "peakGB": None, "status": "ok"}
    if arm in ("loadpath", "loadpath-cold"):
        out = os.path.join(work, "out")
        twin = os.path.join(root, "loadpath-cold" if arm == "loadpath" else "loadpath", change)
        if change == "baseline" and arm not in a.redo and os.path.exists(os.path.join(twin, "row.json")):
            # both arms start from the same run of the same study: it is made once
            row = json.load(open(os.path.join(twin, "row.json")))
            if row.get("mode") == ("full" if a.full else "quick"):
                shutil.copytree(twin, work, dirs_exist_ok=True)
                return {k: row.get(k) for k in ("seconds", "peakGB", "status", "claims", "tier", "code")}
        prev = os.path.join(root, "loadpath", "baseline", "out")
        if change != "baseline" and arm == "loadpath" and _claims(prev):
            cmd = py + ["rebuild", prev, study_path, "--out", out] + quick
        else:
            cmd = py + ["run", study_path, "--out", out, "--no-render"] + quick
        m = measured(cmd, log, limit)
        _copy(os.path.join(out, "best.stl"), os.path.join(work, "part.stl"))
        m["claims"] = _claims(out)
        try:
            m["tier"] = json.load(open(os.path.join(out, "rebuild.json")))["policy"]["tier"]
        except (OSError, KeyError, ValueError):
            m["tier"] = "cold"
        return m
    return _agent(arm, change, root, work, study_path, base, log, limit, a)


def _agent(arm, change, root, work, study_path, base, log, limit, a):
    if a.score:
        return {"seconds": None, "peakGB": None, "status": "scored by hand-driven run"}
    from ...spec import study_from_dict

    studies = os.path.dirname(study_path)
    study = json.load(open(study_path))
    if change != "baseline":
        for n in ("part.stl", "notes.md", prompts.SOURCE[arm]):
            if os.path.exists(os.path.join(base, n)):
                shutil.copy(os.path.join(base, n), work)
    for n in {s["path"] for sec in ("preserve", "keepOut") for it in study[sec] for s in edits._walk(it["shape"])
              if s["type"] == "mesh"}:
        shutil.copy(os.path.join(studies, n), work)
    first = json.load(open(os.path.join(studies, "baseline.json")))
    edits.space_mesh(first, studies).export(os.path.join(work, "original.stl"))
    edits.space_mesh(study, studies).export(os.path.join(work, "envelope.stl"))
    mat = study_from_dict(study, base_dir=studies).material
    say = json.load(open(os.path.join(studies, "changes.json")))
    text = (prompts.baseline(arm, study, mat) if change == "baseline" else
            prompts.change(arm, study, mat, say[change]["text"]))
    with open(os.path.join(work, "PROMPT.md"), "w") as fh:
        fh.write(text)
    if a.prep:
        return None
    had = _sha(os.path.join(work, "part.stl")) if os.path.exists(os.path.join(work, "part.stl")) else None
    m = measured(shlex.split(a.agent_cmd), log, limit, cwd=work, stdin=text)
    if had and _sha(os.path.join(work, "part.stl")) == had:
        m["note"] = "delivered the baseline part unchanged"
    if arm == "cad-agent" and "loadpath" in open(log).read():
        m["note"] = "its output names loadpath: read log.txt before counting this run"
    return m


# ------------------------------------------------------------------------------------------------- driving, table
def write_studies(case, manifest, root, changes):
    """root/studies: baseline.json, one study per change, their meshes, and changes.json (text, or why not)."""
    from ..truth import run as truth

    d = os.path.join(root, "studies")
    book = os.path.join(d, "changes.json")
    said = json.load(open(book)) if os.path.exists(book) else {}
    first = os.path.join(d, "baseline.json")
    if not os.path.exists(first):
        shutil.copytree(os.path.dirname(truth.import_study(case, manifest, os.path.join(root, "import"))), d,
                        dirs_exist_ok=True)
        shutil.move(os.path.join(d, case["id"] + ".json"), first)
    study = json.load(open(first))
    for c in changes:
        if c in said:
            continue
        t0 = time.time()
        try:
            new, text = edits.apply(c, study, d)
        except edits.NotApplicable as e:
            said[c] = {"notApplicable": str(e)}
        else:
            with open(os.path.join(d, c + ".json"), "w") as fh:
                json.dump(new, fh, indent=1)
            said[c] = {"text": text, "editSeconds": round(time.time() - t0, 1)}
        with open(book, "w") as fh:
            json.dump(said, fh, indent=1)
    return said


def run_part(case, manifest, a):
    """Every run of one part. Run 1 lives in DIR/<part>, run k in DIR/<part>/run<k> with the same study files: its
    rebuilds start from its own baseline, so the spread is that of the whole chain."""
    first = os.path.join(a.out, case["id"])
    os.makedirs(first, exist_ok=True)
    said = write_studies(case, manifest, first, a.changes)
    rows = []
    for k in range(1, a.repeat + 1):
        root = first if k == 1 else os.path.join(first, f"run{k}")
        if k > 1:
            shutil.copytree(os.path.join(first, "studies"), os.path.join(root, "studies"), dirs_exist_ok=True)
        # the CAD edit is arithmetic: a second one is the same file
        rows += _run_once(case, root, said, [x for x in a.arms if k == 1 or x != "cad-edit"], k, a)
    return rows


def _run_once(case, root, said, arms, k, a):
    rows = []
    for arm in arms:
        for change in ["baseline"] + list(a.changes):
            if "notApplicable" in said.get(change, {}):
                rows.append({"part": case["id"], "arm": arm, "change": change, "run": k, "na": said[change]["notApplicable"]})
                continue
            work = os.path.join(root, arm, change)
            done = os.path.join(work, "row.json")
            mode = "full" if a.full else "quick"
            if os.path.exists(done) and arm not in a.redo:
                row = json.load(open(done))
                if row.get("mode") == mode or arm not in ("loadpath", "loadpath-cold"):
                    rows.append(row)
                    continue
                raise SystemExit(f"{work} holds a {row.get('mode')} run: give another --out, or --redo {arm}")
            if not a.score:
                shutil.rmtree(work, ignore_errors=True)
            os.makedirs(work, exist_ok=True)
            m = make(arm, change, root, a)
            if m is None:
                print("prepared", work)
                continue
            v = _validate(os.path.join(root, "studies", change + ".json"), work)
            row = {"part": case["id"], "arm": arm, "change": change, "run": k, "mode": mode, "code": _code(),
                   "oneAtATime": a.one_at_a_time, **m, **{k: v.get(k) for k in (
                "pass", "nearMiss", "goal", "mass", "safetyFactor", "readings", "failures", "cases", "keepOutIntrusion", "preserveMissing", "fingerprint")}}
            json.dump(row, open(done, "w"), indent=1)
            rows.append(row)
            print(_line(row), flush=True)
    return rows


def _code():
    """The loadpath commit a row was made with ("+" when files were edited), or None outside a git checkout."""
    here = os.path.dirname(os.path.abspath(__file__))
    git = lambda *a: subprocess.run(["git", "-C", here, *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    sha = git("rev-parse", "--short", "HEAD")
    return sha + ("+" if git("status", "--porcelain", "-uno") else "") if sha else None


def _num(v, fmt):
    return "" if v is None else format(v, fmt)


def _word(r):
    return "pass" if r["pass"] else "near miss" if r.get("nearMiss") else "FAIL"


def _line(r):
    if r.get("na"):
        return f"| {r['part']} | {r['change']} | {r['arm']} | n/a | | | | | | | {r['na']} |"
    notes = "; ".join(r.get("failures") or [])
    if r.get("status", "ok") != "ok":
        notes = "; ".join(x for x in (r["status"], notes) if x)
    c = r.get("claims")
    if c and bool(c.get("passes")) != bool(r["pass"]):
        notes += f"; the run itself says {'pass' if c.get('passes') else 'fail'}"
    if c is None and r["arm"].startswith("loadpath") and r["arm"] != "loadpath-agent" and r.get("status") == "ok":
        notes += "; the run delivered nothing and says so"
    if r.get("note"):
        notes += "; " + r["note"]
    read = [x for x in r.get("readings") or [] if x is not None]
    if read and max(read) > 1.1 * min(read):
        notes += f"; not settled, {min(read):.2f} to {max(read):.2f} by grid"
    s = r.get("seconds")
    return (f"| {r['part']} | {r['change']} | {r['arm']} | {_word(r)} | {_num(r.get('mass'), '.1f')} | "
            f"{_num(r.get('safetyFactor'), '.2f')} | {_num((c or {}).get('safetyFactor'), '.2f')} | {_num(s and s / 60, '.1f')} | {_num(r.get('peakGB'), '.1f')} | "
            f"{r.get('tier', '')} | {notes.strip('; ')} |")


def _share(rows):
    return f"{sum(bool(r['pass']) for r in rows)}/{len(rows)}"


def out_of_reach(rows):
    """{(part, change): SF} where the whole envelope, solid, is too weak: cad-edit is that solid, so its strength
    failure says the change most likely has no answer inside the envelope (not proof: a notch can go with material)."""
    return {(r["part"], r["change"]): r.get("safetyFactor") for r in rows if r["arm"] == "cad-edit" and not r.get("na")
            and any(f.startswith("SF ") for f in r.get("failures") or [])}


def _range(values, fmt):
    v = [x for x in values if x is not None]
    return "" if not v else format(v[0], fmt) if min(v) == max(v) else f"{min(v):{fmt}} to {max(v):{fmt}}"


def spread(rows):
    """One line per part, change and arm that ran more than once: least to most over the runs."""
    runs = {}
    for r in rows:
        if not r.get("na"):
            runs.setdefault((r["part"], r["change"], r["arm"]), []).append(r)
    lines = [f"| {p} | {c} | {arm} | {_share(g)} | {sum(bool(r.get('nearMiss')) for r in g)} | "
             f"{_range([r.get('mass') for r in g], '.1f')} | {_range([r.get('safetyFactor') for r in g], '.2f')} | "
             f"{_range([r['seconds'] / 60 if r.get('seconds') is not None else None for r in g], '.1f')} |"
             for (p, c, arm), g in runs.items() if len(g) > 1]
    return (["", "Over repeated runs, least to most:", "", "| part | change | arm | passed | near misses | mass g | SF | min |",
             "|---|---|---|---|---|---|---|---|"] + lines) if lines else []


def table(rows):
    hard = out_of_reach(rows)
    lines = ["| part | change | arm | validator | mass g | SF | run's own SF | min | peak GB | tier | notes |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    lines += [_line(r) for r in rows] + spread(rows)
    if hard:
        lines += ["", "Even the solid envelope is too weak for: "
                  + ", ".join(f"{p} {c} (SF {sf:.2f})" for (p, c), sf in hard.items())
                  + ". Those rows count as failed below; the second number leaves them out."]
    lines += ["", "| arm | changes passed | near misses | median min per change | worst min | worst peak GB | mass against cad-edit |",
              "|---|---|---|---|---|---|---|"]
    ref = {(r["part"], r["change"]): r for r in rows if r["arm"] == "cad-edit" and r.get("pass")}
    for arm in dict.fromkeys(r["arm"] for r in rows):
        ch = [r for r in rows if r["arm"] == arm and r["change"] != "baseline" and not r.get("na")]
        if not ch:
            continue
        sec = [r["seconds"] / 60 for r in ch if r.get("seconds") is not None]
        gb = [r["peakGB"] for r in ch if r.get("peakGB") is not None]
        # only where both parts pass: a light part that breaks is not lighter
        rel = [r["mass"] / ref[k]["mass"] for r in ch if r["pass"] and (k := (r["part"], r["change"])) in ref]
        lines.append(f"| {arm} | {_share(ch)}{', ' + _share([r for r in ch if (r['part'], r['change']) not in hard]) if hard else ''} | "
                     f"{sum(bool(r.get('nearMiss')) for r in ch)} | "
                     f"{_num(statistics.median(sec) if sec else None, '.1f')} | {_num(max(sec, default=None), '.1f')} | "
                     f"{_num(max(gb, default=None), '.1f')} | "
                     + (f"{statistics.median(rel):.2f}x (median of {len(rel)})" if rel else "") + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("parts", nargs="*")
    ap.add_argument("--list", action="store_true", help="the parts, and the changes")
    ap.add_argument("--changes", default=",".join(edits.CHANGES))
    ap.add_argument("--arms", default="cad-edit,loadpath")
    ap.add_argument("--repeat", type=int, default=1, metavar="N", help="do every loadpath run N times, for the spread")
    ap.add_argument("--held-out", action="store_true", help="allow the held-out parts: to report, never to shape a fix")
    ap.add_argument("--full", action="store_true", help="full grids (hours per part); default is loadpath's --quick")
    ap.add_argument("--out", default="changes-out")
    ap.add_argument("--one-at-a-time", action="store_true",
                    help="less memory, more minutes: nothing side by side inside a run (membudget.one_at_a_time)")
    ap.add_argument("--timeout", type=float, default=90, help="minutes per part made")
    ap.add_argument("--redo", default="", help="arms to run again although DIR holds their rows")
    ap.add_argument("--agent-cmd", default=AGENT_CMD)
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--judge", nargs=3, metavar=("STUDY", "STL", "OUT"), help=argparse.SUPPRESS)
    ap.add_argument("--cells", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.judge:
        v = judge(*a.judge[:2], [int(n) for n in a.cells.split(",")])
        with open(a.judge[2], "w") as fh:
            json.dump(v, fh, indent=1)
        return 0
    from ..truth import fetch

    m = fetch.load_manifest()
    cases = {c["id"]: c for c in m["cases"] + CASES if c.get("import") and not c.get("blocked")}
    if a.list:
        print("\n".join(c + ("   (held out)" if c in HELD_OUT else "") for c in cases), "\n\nchanges:", ", ".join(edits.CHANGES), "\narms:", ", ".join(ARMS))
        return 0
    a.changes, a.arms, a.redo = ([x for x in v.split(",") if x] for v in (a.changes, a.arms, a.redo))
    for what, given, known in (("part", a.parts, cases), ("change", a.changes, edits.CHANGES),
                               ("arm", a.arms + a.redo, ARMS)):
        bad = [x for x in given if x not in known]
        if bad:
            ap.error(f"unknown {what}: {', '.join(bad)} (known: {', '.join(known)})")
    if not a.parts:
        ap.error("name a part (--list prints them)")
    kept = [p for p in a.parts if p in HELD_OUT]
    if kept and not a.held_out:
        ap.error(f"held out: {', '.join(kept)} (cases.py says why; --held-out runs them to report a result)")
    a.out = os.path.abspath(a.out)
    from ... import membudget

    with membudget.one_at_a_time(a.one_at_a_time):
        rows = [r for p in a.parts for r in run_part(cases[p], m, a)]
    if a.prep:
        return 0
    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    md = table(rows)
    with open(os.path.join(a.out, "results.md"), "w") as fh:
        fh.write(md)
    print("\n" + md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
