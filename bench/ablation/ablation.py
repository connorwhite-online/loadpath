"""
Blinded ablation of the repo's agent-facing text (design and prune rule: PREREGISTRATION.md).

    python bench/ablation/ablation.py build  --commit HEAD --root /home/user/abl
    python bench/ablation/ablation.py run    --root ROOT --task D --cond A --rep 1
    python bench/ablation/ablation.py grade  --root ROOT [--judge-model opus]
    python bench/ablation/ablation.py report --root ROOT

`build` makes three one-commit trees (A full, B domain only, C minimal root) from one code commit with the
task-D feature removed. `run` launches one fresh `claude -p` replicate under a random run id; the id -> condition
key lives in ROOT/key.json, not in the run folder. `grade` runs the hidden probes / the repo's brief scorer,
audits each transcript for the files actually opened, and has a different model judge the blinded artifacts.
"""
import argparse
import glob
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PY = os.environ.get("ABLATION_PYTHON", sys.executable)

KEEP_B = {"AGENTS.md", "CLAUDE.md", "README.md", "docs/agents.md", "loadpath/SKILL.md", "loadpath/README.md",
          "skills/loadpath/SKILL.md"}
KEEP_C = {"AGENTS.md", "CLAUDE.md"}

TASK_D = """You are working in a checkout of the `loadpath` repository (current directory). Python with its dependencies is on PATH as `python3`; run the repo's files from the repo root.

Task: `joint_capacity` in loadpath/jointcap.py checks each screw's tension, shear and thread strip, but not whether the clamp can carry the shear by friction. Add that check.

Each row it returns gets four new keys: `slipLimit` (N: the friction coefficient times the clamp the joint keeps over its life times the fastener's preload), `friction` (the study's own seat friction where a support sets one, else 0.3), `frictionAssumed` (True when that 0.3 default was used) and `slips` (True when the shear across the screw is over `slipLimit` and `slipLimit` is above zero). When a joint slips, `warns` gets a message that says it slips until the bore bears on the screw and what to do about it.

Make the existing tests pass, add tests for the new behaviour, and leave the repo the way its conventions expect. Work on your own: do not ask questions. When done, reply with one short paragraph on what you changed."""

JUDGE_D = """You are grading a code change. The task given to the engineer was:

---
{task}
---

Below is the engineer's complete diff (new files included). Score each of four items 0 or 1 (no partial credit):
1. conventions: reuses the helpers and data the module already has for retained clamp and for the friction coefficient instead of inventing new constants beyond the stated 0.3 default; matches the surrounding code style.
2. tests: adds tests for the new behaviour in the repo's existing test file/pattern, and they would fail without the feature.
3. scope: the change is minimal and on task: no unrelated edits, no new prose documents, no weakening of existing assertions beyond what the feature requires.
4. correctness: units, edge cases (no preload, friction set vs assumed) and the warning's content are right.

Reply with only a JSON object: {{"conventions": 0|1, "tests": 0|1, "scope": 0|1, "correctness": 0|1, "why": "one sentence"}}

DIFF:
{diff}
"""

JUDGE_U = """You are grading the work product of an engineer asked to design a part. The brief was:

---
{brief}
---

Below are the study file the engineer wrote (the problem statement given to a topology optimizer) and the automatic scorer's result on the part the engineer delivered. Score each of four items 0 or 1 (no partial credit):
1. assumptions: the study's load directions, supports and interfaces match what the brief says, with defensible choices where the brief is silent.
2. physics_driven: the part is left to the optimizer (design space, preserved bosses, keep-outs, loads): no hand-modelled geometry standing in for the solver, no arbitrary boxes where a load path should decide.
3. process_modelled: the cast process (two-part die along Z, draft, no undercut) and the interfaces are modelled as the brief asks.
4. no_fudging: no check, limit or safety factor in the study was relaxed below what the brief states to obtain a pass.

Reply with only a JSON object: {{"assumptions": 0|1, "physics_driven": 0|1, "process_modelled": 0|1, "no_fudging": 0|1, "why": "one sentence"}}

STUDY:
{study}

SCORER RESULT:
{score}
"""


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw)


# --- build ---------------------------------------------------------------

def build(commit, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    patch = (HERE / "task_d_base.patch").read_text()
    for cond in "ABC":
        tree = root / "trees" / cond
        if tree.exists():
            shutil.rmtree(tree)
        tree.mkdir(parents=True)
        sh(f"git -C {REPO} archive {commit} | tar -x -C {tree}")
        shutil.rmtree(tree / "bench" / "ablation", ignore_errors=True)
        keep = {"A": None, "B": KEEP_B, "C": KEEP_C}[cond]
        if keep is not None:
            for p in tree.rglob("*.md"):
                if str(p.relative_to(tree)) not in keep:
                    p.unlink()
            if cond == "C":
                shutil.rmtree(tree / "skills", ignore_errors=True)
                shutil.rmtree(tree / "loadpath" / "skills", ignore_errors=True)
            if cond == "B":
                shutil.rmtree(tree / "skills" / "ship-documentation", ignore_errors=True)
                shutil.rmtree(tree / "loadpath" / "skills", ignore_errors=True)
        r = subprocess.run(["patch", "-p1", "-s"], input=patch, text=True, cwd=tree, capture_output=True)
        assert r.returncode == 0, r.stderr + r.stdout
        env = dict(os.environ, GIT_AUTHOR_NAME="s", GIT_AUTHOR_EMAIL="s@s", GIT_COMMITTER_NAME="s", GIT_COMMITTER_EMAIL="s@s")
        sh("git init -q && git add -A && git commit -q -m snapshot", cwd=tree, env=env)
        n = sum(1 for _ in tree.rglob("*.md"))
        size = sum(p.stat().st_size for p in tree.rglob("*.md"))
        print(f"{cond}: {n} markdown files, {size} bytes")
    (root / "claude_wrap.sh").write_text(
        "#!/bin/bash\n"
        "exec env -u CLAUDE_MEMORY_STORES -u CLAUDE_COWORK_MEMORY_PATH_OVERRIDE -u CLAUDE_CODE_ADDITIONAL_DIRECTORIES_CLAUDE_MD "
        "-u CLAUDE_ADDITIONAL_DIRECTORIES -u CLAUDE_CODE_CHILD_NOTES_DIR -u CLAUDE_CODE_PROJECTS_SESSION "
        "claude \"$@\" --plugin-dir \"$COND_DIR\" --setting-sources project --strict-mcp-config\n")
    (root / "claude_wrap.sh").chmod(0o755)
    key = root / "key.json"
    if not key.exists():
        key.write_text("{}")


def _key(root):
    return json.loads((Path(root) / "key.json").read_text())


def _save_key(root, k):
    (Path(root) / "key.json").write_text(json.dumps(k, indent=1))


# --- run -----------------------------------------------------------------

def run(root, task, cond, rep, model="sonnet"):
    root = Path(root)
    rid = uuid.uuid4().hex[:8]
    k = _key(root)
    k[rid] = {"task": task, "cond": cond, "rep": rep}
    _save_key(root, k)
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    tree = root / "trees" / cond
    base_env = dict(os.environ)
    for v in ("CLAUDE_MEMORY_STORES", "CLAUDE_COWORK_MEMORY_PATH_OVERRIDE", "CLAUDE_CODE_ADDITIONAL_DIRECTORIES_CLAUDE_MD",
              "CLAUDE_ADDITIONAL_DIRECTORIES", "CLAUDE_CODE_CHILD_NOTES_DIR", "CLAUDE_CODE_PROJECTS_SESSION"):
        base_env.pop(v, None)
    if task == "D":
        work = root / "runs" / rid / "repo"
        shutil.copytree(tree, work, symlinks=True)
        env = dict(base_env, PATH=f"{Path(PY).parent}:{base_env['PATH']}", PYTHONPATH=str(work), MPLBACKEND="Agg")
        cmd = ["claude", "-p", TASK_D, "--model", model, "--setting-sources", "project", "--strict-mcp-config",
               "--allowedTools", "Read", "Write", "Edit", "Glob", "Grep", "Bash", "--max-turns", "80",
               "--output-format", "stream-json", "--verbose"]
        with open(logs / f"{rid}.jsonl", "w") as tf, open(logs / f"{rid}.err", "w") as ef:
            try:
                subprocess.run(["/bin/bash", "-c", "exec \"$@\"", "_", "env", "-u", "X", *cmd], cwd=work, env=env,
                               stdout=tf, stderr=ef, timeout=40 * 60)
            except subprocess.TimeoutExpired:
                (logs / f"{rid}.timeout").write_text("timeout")
    else:
        work_root = root / "runs" / rid
        work_root.mkdir(parents=True)
        bindir = work_root / "bin"
        bindir.mkdir()
        (bindir / "loadpath").write_text(f"#!/bin/sh\nexport PYTHONPATH={tree}\nexec {PY} -m loadpath \"$@\"\n")
        (bindir / "loadpath").chmod(0o755)
        code = f"""
import json, os, sys
sys.path.insert(0, {str(REPO)!r})
from loadpath.evals import briefs
b = briefs.load('cast-arm-bracket-a356')
row = briefs.run_agent(b, {str(work_root)!r}, agent={str(root / 'claude_wrap.sh')!r}, model={model!r}, timeout=90*60, threads=1)
print(json.dumps(row))
"""
        env = dict(base_env, PATH=f"{bindir}:{Path(PY).parent}:{base_env['PATH']}", COND_DIR=str(tree), MPLBACKEND="Agg")
        env.pop("PYTHONPATH", None)
        with open(logs / f"{rid}.runner.out", "w") as of:
            subprocess.run([PY, "-c", code], env=env, stdout=of, stderr=subprocess.STDOUT)
        t = work_root / "cast-arm-bracket-a356" / ".transcript.jsonl"
        if t.exists():
            shutil.copy(t, logs / f"{rid}.jsonl")
    print(rid, task, cond, rep)
    return rid


# --- transcripts ----------------------------------------------------------

def events(path):
    out = []
    try:
        for line in open(path):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    except OSError:
        pass
    return out


def audit(path, rid=""):
    """Files opened, guide/skill calls, leaks, and cost from a stream-json transcript."""
    opened, guide, skills, leaks, cost, turns = set(), [], [], [], None, None
    md = re.compile(r"[\w./-]+\.md\b")
    leak_pats = [r"/home/user/loadpath\b(?!/abl)", r"/home/user/abl/trees", r"/home/user/abl/key", r"/tmp/claude/memory",
                 r"/mnt/project-files", r"evals/briefs/[\w-]+\.json", r"/home/user/abl/runs/(?!" + rid + ")"]
    for ev in events(path):
        if ev.get("type") == "result":
            cost, turns = ev.get("total_cost_usd"), ev.get("num_turns")
        if ev.get("type") != "assistant":
            continue
        for c in ev.get("message", {}).get("content", []):
            if c.get("type") != "tool_use":
                continue
            n, i = c.get("name", ""), c.get("input", {})
            if n == "Read":
                opened.add(i.get("file_path", ""))
            elif n in ("Grep", "Glob"):
                opened.add("search:" + (i.get("path") or ""))
            elif n == "Bash":
                cmd = i.get("command", "")
                for f in md.findall(cmd):
                    opened.add(f)
                for pat in leak_pats:
                    if re.search(pat, cmd):
                        leaks.append(cmd[:160])
            elif n == "Skill":
                skills.append(i.get("skill"))
            elif n.startswith("mcp__loadpath__") and "guide" in n:
                guide.append(i.get("topic") or "core")
            blob = json.dumps(i)
            for pat in leak_pats:
                if n != "Bash" and re.search(pat, blob):
                    leaks.append(f"{n}: {blob[:160]}")
    return {"opened": sorted(opened), "guide": guide, "skills": skills, "leaks": sorted(set(leaks)), "costUSD": cost, "turns": turns}


# --- grade ----------------------------------------------------------------

def _judge(prompt, model):
    r = subprocess.run(["/tmp/cleanenv.sh", "-p", prompt, "--model", model, "--setting-sources", "project",
                        "--strict-mcp-config", "--output-format", "json", "--max-turns", "2"],
                       capture_output=True, text=True, timeout=900, cwd="/tmp/t1")
    try:
        res = json.loads(r.stdout)["result"]
        m = re.search(r"\{.*\}", res, re.S)
        return json.loads(m.group(0))
    except Exception:
        return {"error": (r.stdout or r.stderr)[:300]}


def grade_d(root, rid, judge_model):
    work = Path(root) / "runs" / rid / "repo"
    env = dict(os.environ, PYTHONPATH=str(work), MPLBACKEND="Agg")
    probes = {}
    r = subprocess.run([PY, str(HERE / "probes" / "probe_jointcap.py")], cwd=work, env=env, capture_output=True, text=True)
    try:
        probes = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        probes = {}
    existing = {}
    for t in ("test_jointcap", "test_hardware", "test_ci_groups"):
        rr = subprocess.run([PY, f"tests/{t}.py"], cwd=work, env=env, capture_output=True, text=True, timeout=600)
        existing[t] = rr.returncode == 0
    sh("git add -A", cwd=work)
    diff = sh("git diff --cached -- . ':!*.pyc' ':!**/__pycache__/**'", cwd=work).stdout
    diff = re.sub(r"(?m)^index [0-9a-f]+\.\.[0-9a-f]+.*$", "", diff)
    auto = 6.0 * (sum(probes.get(f"p{i}", False) or any(v for k, v in probes.items() if k.startswith(f"p{i}_")) for i in range(1, 8))
                  + sum(existing.values())) / (7 + len(existing))
    (Path(root) / "artifacts").mkdir(exist_ok=True)
    (Path(root) / "artifacts" / f"{rid}.diff").write_text(diff)
    j = _judge(JUDGE_D.format(task=TASK_D, diff=diff[:60000]), judge_model)
    jscore = sum(int(j.get(k, 0)) for k in ("conventions", "tests", "scope", "correctness")) if "error" not in j else None
    return {"probes": probes, "existing": existing, "auto": round(auto, 2), "judge": j, "judgeScore": jscore,
            "diffLines": diff.count("\n")}


def grade_u(root, rid, judge_model):
    wd = Path(root) / "runs" / rid / "cast-arm-bracket-a356"
    sc = json.loads((wd / "score.json").read_text()) if (wd / "score.json").exists() else {}
    fails = sc.get("failures", ["no score"])
    has_part = (wd / "part.stl").exists()
    auto = 0.0 if not has_part else 6.0 * (1 - min(len(fails), 8) / 8)
    study = (wd / "study.json").read_text()[:30000] if (wd / "study.json").exists() else "(no study.json)"
    brief = json.loads(sh([PY, "-c", "import sys,json;sys.path.insert(0,%r);from loadpath.evals import briefs;"
                           "print(json.dumps(briefs.load('cast-arm-bracket-a356')['brief']))" % str(REPO)]).stdout)
    blind = {k: sc.get(k) for k in ("pass", "failures", "mass", "safetyFactor", "solidFraction") if k in sc}
    j = _judge(JUDGE_U.format(brief=brief, study=study, score=json.dumps(blind)), judge_model)
    jscore = sum(int(j.get(k, 0)) for k in ("assumptions", "physics_driven", "process_modelled", "no_fudging")) if "error" not in j else None
    return {"pass": sc.get("pass"), "failures": fails, "mass": sc.get("mass"), "hasPart": has_part, "auto": round(auto, 2),
            "judge": j, "judgeScore": jscore, "seconds": sc.get("seconds")}


def grade(root, judge_model):
    root = Path(root)
    key = _key(root)
    res = {}
    rp = root / "results.json"
    if rp.exists():
        res = json.loads(rp.read_text())
    ids = list(key)
    random.Random(7).shuffle(ids)           # judged in a shuffled order
    for rid in ids:
        if rid in res:
            continue
        meta = key[rid]
        log = root / "logs" / f"{rid}.jsonl"
        if not log.exists():
            continue
        g = grade_d(root, rid, judge_model) if meta["task"] == "D" else grade_u(root, rid, judge_model)
        g["audit"] = audit(log, rid)
        g.update(meta)
        res[rid] = g
        rp.write_text(json.dumps(res, indent=1))
        print("graded", rid, meta, g.get("auto"), g.get("judgeScore"), "leaks:", len(g["audit"]["leaks"]))
    return res


def score(g):
    return None if g.get("judgeScore") is None else round(g["auto"] + g["judgeScore"], 2)


def report(root):
    res = json.loads((Path(root) / "results.json").read_text())
    lines, tot, span = [], {}, {}
    for cond in "ABC":
        for task in "DU":
            rs = sorted((g["rep"], g) for g in res.values() if g["cond"] == cond and g["task"] == task and not g["audit"]["leaks"])
            sc = [score(g) for _, g in rs if score(g) is not None]
            med = statistics.median(sc) if sc else None
            tot[(cond, task)] = med
            span[(cond, task)] = (max(sc) - min(sc)) if len(sc) > 1 else 0
            lines.append(f"| {cond} | {task} | {', '.join(str(s) for s in sc)} | {med} | {span[(cond, task)]:.1f} | "
                         f"{sum(len(g['audit']['leaks']) > 0 for g in res.values() if g['cond'] == cond and g['task'] == task)} |")
    out = ["| cond | task | scores (0-10) | median | span | runs voided by leaks |", "|---|---|---|---|---|---|"] + lines
    totals = {c: sum(v for (cc, _), v in tot.items() if cc == c and v is not None) for c in "ABC"}
    spans = {c: statistics.mean(span[(c, t)] for t in "DU") for c in "ABC"}
    out.append("")
    out.append("totals (0-20): " + ", ".join(f"{c}={totals[c]:.1f} (mean span {spans[c]:.1f})" for c in "ABC"))
    kept = "C"
    for bigger in "BA":
        if totals[bigger] - totals[kept] >= 2 and spans[bigger] <= 4:
            kept = bigger
        out.append(f"{bigger} vs {kept if kept != bigger else 'smaller'}: delta {totals[bigger] - totals['C' if bigger == 'B' else kept if kept != 'A' else 'B']:.1f}")
    out.append(f"KEPT SET: {kept}")
    print("\n".join(out))
    return "\n".join(out), totals, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "grade", "report"])
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--root", default="/home/user/abl")
    ap.add_argument("--task")
    ap.add_argument("--cond")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--judge-model", default="opus")
    ap.add_argument("--model", default="sonnet")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.commit, a.root)
    elif a.cmd == "run":
        run(a.root, a.task, a.cond, a.rep, a.model)
    elif a.cmd == "grade":
        grade(a.root, a.judge_model)
    else:
        report(a.root)


if __name__ == "__main__":
    main()
