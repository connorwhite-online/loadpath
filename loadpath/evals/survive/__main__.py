"""Run the survive-change eval.

    python -m loadpath.evals.survive list
    python -m loadpath.evals.survive gold            # build + lint every changed gold study
    python -m loadpath.evals.survive prompt ARM PART [CHANGE]
    python -m loadpath.evals.survive run --out DIR --arm loadpath|cad [--parts a,b] [--changes x,y]
    python -m loadpath.evals.survive table DIR

Per arm and part: a baseline run from the original brief, then each change on a
copy of the baseline folder (the agent's own source: study.json or cad.py).
Both arms use the same agent, model, timeout and turn limit.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

from .. import briefs as B
from .changes import ALL, PARTS, changed_brief

ARMS = ("loadpath", "cad")

LOADPATH_TOOLS = (
    "You have loadpath for this: its MCP tools (server `loadpath`) and the `loadpath` command line."
)
CAD_TOOLS = (
    "Use plain CAD and engineering: python with build123d (installed), numpy, scipy, trimesh, and any open-source "
    "package you can pip install (scikit-fem, gmsh and so on) for your own strength checks, plus hand calculations. "
    "Do not use or install loadpath, and do not look in any loadpath checkout."
)
DELIVER = {
    "loadpath": "  part.stl     the part to print (your final, verified outcome)\n"
                "  study.json   the study that produced it\n"
                "  notes.md     two or three lines: the outcome's mass and safety factor, and your assumptions",
    "cad": "  part.stl     the part to print, one solid, in millimetres, in the same axes as the brief\n"
           "  cad.py       the script that regenerates it (the source of record: a later change will start from it)\n"
           "  notes.md     two or three lines: the part's mass and your safety factor, and your assumptions",
}
TAIL = ("\nThis machine is shared: run one heavy job at a time and keep any mesh or grid modest. "
        "Work it through on your own; nobody will answer questions, so make reasonable engineering assumptions "
        "and note them. Do not read loadpath/evals (that is the answer key).\n")


ROUND2 = ("\nTarget: safety factor 2 against yield, using 51 MPa as the printed-PLA in-plane tensile strength "
          "(Prusament PLA datasheet, layers carry it in plane). Make it as light as you can while meeting that.\n")


# round 3 (2026-12-27): everything the scorer holds a part to is in the brief, for both arms
FACTS = {
    "camera-mount-pla": ("\nTarget: safety factor 2 against failure, as light as you can. Printed PLA strength: 51 MPa in the layer plane, "
                         "but only 17 MPa across layers (interlayer bond), and the layers stack along the print direction "
                         "named above, so any tension acting along that direction (for example bending of a tall thin "
                         "section) must stay under 17 MPa / 2. Loads act in any direction.\n"),
    "milled-sensor-plate-6061": ("\nTarget (all must hold): safety factor 2 on yield in both load cases; deflection at the sensor boss "
                                 "under 0.1 mm (0.15 mm if the change says so); the part at most 60% of the mass of the "
                                 "solid 100 x 60 x 15 box (as light as you can below that); one body. Material 6061-T6: "
                                 "E 68.9 GPa, nu 0.33, yield 276 MPa, density 2.7 g/cm3. Where milling applies: from +Z only, "
                                 "one setup, 3 axes; no more than 100 mm3 of the part's material may sit where the cutter "
                                 "cannot reach and no more than 150 mm3 of undercut, with the stated end-mill diameter. "
                                 "Where the change says laser powder-bed: AlSi10Mg E 72 GPa, nu 0.33, yield 275 MPa "
                                 "(239 MPa across layers), density 2.67 g/cm3, building along +Z, normal printed-metal "
                                 "overhang and minimum-wall rules apply.\n"),
}


def baseline_prompt(arm: str, brief: dict) -> str:
    return (f"{brief['brief']}\n\n{LOADPATH_TOOLS if arm == 'loadpath' else CAD_TOOLS}\n"
            f"When you are done, leave in the current folder:\n{DELIVER[arm]}\n{TAIL}")


def change_prompt(arm: str, brief: dict, change) -> str:
    src = "study.json" if arm == "loadpath" else "cad.py"
    return (f"Earlier you made this part for me. The original request was:\n\n{brief['brief']}\n\n"
            f"Your files from then (part.stl, {src}, notes.md) are in this folder. Now there is a change:\n\n"
            f"{change.text}\n\nUpdate the part for the new situation, starting from your {src} (it is the source of "
            f"record). Everything in the original request still applies unless the change says otherwise.\n\n"
            f"{LOADPATH_TOOLS if arm == 'loadpath' else CAD_TOOLS}\n"
            f"When you are done, leave in the current folder, replacing the old ones:\n{DELIVER[arm]}\n{TAIL}")


def _tools(arm):
    return [t for t in B.ALLOWED_TOOLS if arm == "loadpath" or t != "mcp__loadpath"]


def drive(arm: str, work: str, text: str, model, timeout: float, threads: int, resumes: int = 4) -> dict:
    """One headless agent in `work` (same loop as briefs.run_agent, minus its brief plumbing)."""
    os.makedirs(work, exist_ok=True)
    with open(os.path.join(work, "PROMPT.md"), "w") as fh:
        fh.write(text)
    env = dict(os.environ, LOADPATH_HOME=os.path.join(work, ".jobs"))
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env[k] = str(threads)
    base = ["--output-format", "stream-json", "--verbose", "--allowedTools", *_tools(arm), "--max-turns", "150"]
    if arm == "loadpath":
        cfg = os.path.join(work, ".mcp.json")
        B._mcp_config(cfg)
        base += ["--mcp-config", cfg]
    else:
        venv = os.environ.get("SURVIVE_CAD_VENV")
        if not venv:
            raise SystemExit("set SURVIVE_CAD_VENV to a venv with build123d and without loadpath")
        env["PATH"] = os.path.join(venv, "bin") + os.pathsep + env["PATH"]
        env["VIRTUAL_ENV"] = venv
        env["PYTHONNOUSERSITE"] = "1"
        env.pop("PYTHONPATH", None)
    if model:
        base += ["--model", model]
    tr = os.path.join(work, ".transcript.jsonl")
    t0, status, n, cmd = time.time(), "ok", 0, ["claude", "-p", text, *base]
    while True:
        left = timeout - (time.time() - t0)
        with open(tr, "a") as tf, open(os.path.join(work, ".agent.err"), "a") as ef:
            try:
                subprocess.run(cmd, cwd=work, env=env, stdout=tf, stderr=ef, timeout=max(left, 1))
            except subprocess.TimeoutExpired:
                status = "timeout"
                break
        if arm != "loadpath" or n >= resumes or not B._live_runs(work):
            break
        while B._live_runs(work) and time.time() - t0 < timeout:
            time.sleep(15)
        sid = B._session_id(tr)
        if sid is None or time.time() - t0 >= timeout:
            break
        n += 1
        cmd = ["claude", "-p", B.RESUME, "--resume", sid, *base]
    stats = B._tool_stats(tr)
    stats.update({"seconds": round(time.time() - t0, 1), "agentStatus": status, "resumed": n})
    return stats


def _score(brief, work):
    row = B.score(brief, os.path.join(work, "part.stl"))
    row["sourceWritten"] = os.path.exists(os.path.join(work, "study.json" if "study.json" in os.listdir(work) else "cad.py"))
    return row


def run_part(arm, part, only, out, model, timeout, threads):
    brief = B.load(part)
    root = os.path.join(out, arm, part)
    base = os.path.join(root, "baseline")
    rows = []
    if not os.path.exists(os.path.join(base, "score.json")):
        if os.path.exists(base):
            shutil.rmtree(base)
        for a in brief.get("attachments", []):
            os.makedirs(base, exist_ok=True)
            shutil.copy(os.path.join(B.BRIEFS, a), base)
        stats = drive(arm, base, baseline_prompt(arm, brief), model, timeout, threads)
        row = _score(brief, base)
        row.update(stats, arm=arm, part=part, change="baseline")
        json.dump(row, open(os.path.join(base, "score.json"), "w"), indent=1)
    rows.append(json.load(open(os.path.join(base, "score.json"))))
    for ch in ALL[part]:
        if only and ch.id not in only:
            continue
        work = os.path.join(root, ch.id)
        if os.path.exists(os.path.join(work, "score.json")):
            rows.append(json.load(open(os.path.join(work, "score.json"))))
            continue
        if os.path.exists(work):
            shutil.rmtree(work)
        shutil.copytree(base, work, ignore=shutil.ignore_patterns(".transcript.jsonl", ".agent.err", ".jobs", "score.json", "PROMPT.md"))
        stats = drive(arm, work, change_prompt(arm, brief, ch), model, timeout, threads)
        row = _score(changed_brief(brief, ch), work)
        row.update(stats, arm=arm, part=part, change=ch.id)
        json.dump(row, open(os.path.join(work, "score.json"), "w"), indent=1)
        rows.append(row)
    return rows


def prep(arm, part, change, out, round2=False, round3=False):
    """Make the work folder for one run and write its prompt (for agents driven by hand, e.g. subagents)."""
    brief = B.load(part)
    root = os.path.join(out, arm, part)
    if change == "baseline":
        work, text = os.path.join(root, "baseline"), baseline_prompt(arm, brief)
        os.makedirs(work, exist_ok=True)
        for a in brief.get("attachments", []):
            shutil.copy(os.path.join(B.BRIEFS, a), work)
    else:
        ch = next(c for c in ALL[part] if c.id == change)
        work, text = os.path.join(root, change), change_prompt(arm, brief, ch)
        if os.path.exists(work):
            shutil.rmtree(work)
        shutil.copytree(os.path.join(root, "baseline"), work,
                        ignore=shutil.ignore_patterns(".transcript.jsonl", ".agent.err", ".jobs", "score.json", "PROMPT.md"))
    open(os.path.join(work, "PROMPT.md"), "w").write(text + (ROUND2 if round2 else "") + (FACTS.get(part, "") if round3 else ""))
    return work


def score_run(arm, part, change, out, **stats):
    brief = B.load(part)
    work = os.path.join(out, arm, part, change)
    if change != "baseline":
        brief = changed_brief(brief, next(c for c in ALL[part] if c.id == change))
    row = _score(brief, work)
    row.update(stats, arm=arm, part=part, change=change)
    json.dump(row, open(os.path.join(work, "score.json"), "w"), indent=1)
    return row


def table(out):
    rows = []
    for dp, _, fs in os.walk(out):
        if "score.json" in fs:
            rows.append(json.load(open(os.path.join(dp, "score.json"))))
    lines = ["| arm | part | change | pass | mass g | SF | min s | $ | failures |", "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["arm"], r["part"], r["change"] != "baseline", r["change"])):
        lines.append(f"| {r['arm']} | {r['part']} | {r['change']} | {'PASS' if r['pass'] else 'fail'} | {r.get('mass')} | "
                     f"{r.get('safetyFactor')} | {round((r.get('seconds') or 0)/60)} | {r.get('costUSD') and round(r['costUSD'],2)} | "
                     f"{'; '.join(r['failures'])[:120]} |")
    for arm in ARMS:
        ch = [r for r in rows if r["arm"] == arm and r["change"] != "baseline"]
        if ch:
            lines.append(f"\n{arm}: {sum(r['pass'] for r in ch)}/{len(ch)} changes pass; baselines "
                         f"{sum(r['pass'] for r in rows if r['arm']==arm and r['change']=='baseline')}/"
                         f"{len([r for r in rows if r['arm']==arm and r['change']=='baseline'])}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="survive")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("gold")
    p = sub.add_parser("prompt"); p.add_argument("arm"); p.add_argument("part"); p.add_argument("change", nargs="?")
    r = sub.add_parser("run"); r.add_argument("--out", required=True); r.add_argument("--arm", required=True, choices=ARMS)
    r.add_argument("--parts"); r.add_argument("--changes"); r.add_argument("--model"); r.add_argument("--timeout", type=float, default=5400)
    r.add_argument("--threads", type=int, default=2)
    q = sub.add_parser("prep"); q.add_argument("--out", required=True); q.add_argument("arm"); q.add_argument("part"); q.add_argument("change"); q.add_argument("--round2", action="store_true"); q.add_argument("--round3", action="store_true")
    c = sub.add_parser("score"); c.add_argument("--out", required=True); c.add_argument("arm"); c.add_argument("part"); c.add_argument("change")
    c.add_argument("--stats", default="{}", help="JSON of agent stats (seconds, tokens, toolCalls...)")
    t = sub.add_parser("table"); t.add_argument("out")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for part, chs in PARTS.items():
            print(part)
            for c in chs:
                print("  ", c.id, "-", c.text)
    elif a.cmd == "gold":
        for part, chs in PARTS.items():
            brief = B.load(part)
            for c in chs:
                b = changed_brief(brief, c)
                B.gold_study(b)   # builds the study: schema errors surface here
                print("ok", b["id"])
    elif a.cmd == "prompt":
        brief = B.load(a.part)
        print(baseline_prompt(a.arm, brief) if not a.change else
              change_prompt(a.arm, brief, next(c for c in ALL[a.part] if c.id == a.change)))
    elif a.cmd == "prep":
        print(prep(a.arm, a.part, a.change, a.out, a.round2, a.round3))
    elif a.cmd == "score":
        r = score_run(a.arm, a.part, a.change, a.out, **json.loads(a.stats))
        print(json.dumps({k: r.get(k) for k in ("pass", "mass", "safetyFactor", "failures")}))
    elif a.cmd == "run":
        parts = a.parts.split(",") if a.parts else list(PARTS)
        only = set(a.changes.split(",")) if a.changes else None
        for part in parts:
            run_part(a.arm, part, only, a.out, a.model, a.timeout, a.threads)
        print(table(a.out))
    else:
        print(table(a.out))


if __name__ == "__main__":
    main()
