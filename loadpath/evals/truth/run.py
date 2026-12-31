"""One runner for every ground-truth case: surfacing, strength, fit, printability.

    python -m loadpath.evals.truth.run [case ...] [--tier fast|full] [--out DIR]
                                       [--baseline results.json] [--list]

Cases and tiers are in manifest.json. `fast`: offline, a minute or two (a
synthetic form whose truth is analytic, plus the answer-key check on any
cached STEP). `full`: every case; downloads sources into the cache (fetch.py),
each case in its own process. A surfacing case builds its key from a STEP (or
a synthetic form), degrades it (answerkey.py), runs `loadpath.resurface` and is
graded by grade.py; a case with `eval` runs the existing evals case
(loadpath/evals/cases/<eval>.json via evals.run.run_case) and its checks are
filed under strength / fit / printability, so the table reads the same.

Writes DIR/results.json and DIR/results.md. --baseline FILE lists regressions:
a case that passed and now fails, or a to-truth error more than 10% worse
(mesh-level noise of two runs of the same seed is far below that).
Exit code = failing cases (or regressions with --gate regressions).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

from ... import membudget
from . import fetch

KIND_OF_CHECK = {"safetyFactor": "strength", "deflection": "strength", "buckling": "strength", "mass": "strength",
                 "massReduction": "strength", "bodies": "strength",
                 "clearanceUse": "fit", "keepOutIntrusion": "fit", "preserveMissing": "fit", "closedBores": "fit",
                 "member": "printability", "crease": "printability", "overhang": "printability",
                 "processWall": "printability", "trappedVolume": "printability", "warpSpan": "printability",
                 "cupArea": "printability", "boundaryCut": "printability", "seconds": "time"}


def _cases(m, ids, tier):
    out = [c for c in m["cases"] if (c["id"] in ids if ids else tier in c.get("tiers", ["full"]))]
    missing = set(ids or ()) - {c["id"] for c in out}
    if missing:
        raise SystemExit(f"unknown case(s): {', '.join(sorted(missing))}")
    return out


def key_for(case, manifest, cache=None):
    """(noisy, truth, info) of a surfacing case, cached beside the sources."""
    import trimesh

    from ...benchmarks import generated as g

    if case.get("synthetic"):
        noisy, info = g.generate(case["synthetic"], case.get("level", "typical"), seed=case.get("seed", 0),
                                 pitch=case.get("pitch", 0.5))
        return noisy, g.truth(case["synthetic"]), info
    src = next(s for s in manifest["sources"] if s["id"] == case["source"])
    d = cache or fetch.cache_dir()
    stem = os.path.join(d, f"{case['id']}.{case.get('level', 'typical')}.s{case.get('seed', 0)}")
    step, _ = fetch.fetch(src)
    from . import answerkey

    truth = answerkey.truth_mesh(step)
    if case.get("noisy"):                    # a real generator's mesh, registered to the STEP (docs/development-notes/TRUTH-EVALS.md)
        noisy = trimesh.load(os.path.expanduser(case["noisy"]), force="mesh")
        return noisy, truth, {"level": "real", "generator": case.get("generator")}
    if os.path.exists(stem + ".noisy.stl"):
        noisy = trimesh.load(stem + ".noisy.stl")
        info = json.load(open(stem + ".json"))
    else:
        noisy, info = answerkey.degraded(truth, case.get("level", "typical"), case.get("seed", 0), case.get("pitch"))
        noisy.export(stem + ".noisy.stl")
        json.dump(info, open(stem + ".json", "w"))
    return noisy, truth, info


def run_surfacing(case, manifest, out):
    from ...resurface import resurface
    from .grade import grade_surfacing

    noisy, truth, info = key_for(case, manifest)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    r = resurface(noisy, out=os.path.join(out, case["id"] + ".step"), **case.get("options", {}))
    sec = time.time() - t0
    row = grade_surfacing(case["id"], r, noisy, truth, sec)
    row["noise"] = {k: info.get(k) for k in ("level", "seed", "lumps", "wavelength", "melt", "warp", "jitter")}
    return row


def run_eval_case(case, out, tier):
    """An existing evals case, its checks refiled by kind."""
    from .. import run as evalrun

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cases", case["eval"] + ".json")
    row = evalrun.run_case(path, out, tier="coarse" if tier == "fast" else "full")
    checks = [dict(c, kind=KIND_OF_CHECK.get(c["check"], "other")) for c in row.get("checks", [])]
    return {"case": case["id"], "kind": "+".join(sorted({c["kind"] for c in checks})) or "eval",
            "pass": bool(row.get("pass")), "seconds": round(row.get("seconds", 0.0), 1), "checks": checks,
            "metrics": row.get("best", {}), **({"error": row["error"]} if row.get("error") else {}),
            **({"choice": row["methodChoice"]} if row.get("methodChoice") else {})}


def _tip_load(study, d, feats, imp):
    """A transverse load on the far end of the part from its support face: `tip` is {"torqueNm": T} (a servo's
    stall torque reacted over the part's length, F = T / lever) or {"forceN": F} (a weight carried at the end).
    The far end is the design-space vertex farthest from the support face's centre; the load lands on a box of
    `patchMm` round it, and the lever is the distance to it. The force acts perpendicular to the lever, along the
    axis in which the part is thinnest (its weakest bending direction). Everything is read from the part, so no
    number here is a guess about its shape."""
    import numpy as np
    import trimesh

    tip = imp["tip"]
    sid = imp.get("support") or feats["interfaces"][0]["id"]
    face = next(f for f in feats["faces"] if f["id"] == next(i for i in feats["interfaces"] if i["id"] == sid)["face"])
    c = np.asarray(face["center"], float)
    ds = trimesh.load(os.path.join(d, study["designSpace"][0]["path"]), force="mesh")
    v = np.asarray(ds.vertices, float)
    k = int(np.argmax(np.linalg.norm(v - c, axis=1)))
    p = v[k]
    lever_v = p - c
    lever = float(np.linalg.norm(lever_v))
    u = lever_v / lever
    h = tip.get("patchMm", 6.0) / 2
    lo, hi = np.asarray(ds.bounds[0]), np.asarray(ds.bounds[1])
    F = tip["forceN"] if "forceN" in tip else tip["torqueNm"] * 1000.0 / lever
    ext = hi - lo
    cand = [i for i in range(3) if abs(u[i]) < 0.6] or [0, 1, 2]
    thin = min(cand, key=lambda i: ext[i])
    force = [0.0, 0.0, 0.0]
    force[thin] = -F
    mn, mx = np.maximum(p - h, lo), np.minimum(p + h, hi)
    box = {"type": "box", "min": mn.round(3).tolist(), "max": mx.round(3).tolist()}
    # the load patch is where the weight or the horn bears: material the optimizer may not remove (a load on
    # cells that can vanish is ill-posed: the PSU mount read safety factor 0.0 whenever the corner was dropped)
    study["preserve"] = list(study.get("preserve", [])) + [{"id": "tip-patch", "shape": box}]
    return {"name": "tip", "loads": [{"shape": box, "force": force}]}


def _pocket_moment(study, d, manifest, pm):
    """A servo's stall torque as a moment on the walls of the pocket it sits in: the servo body mesh is placed in
    the part's frame from the URDF's two link poses (the part's own mesh pose and the servo's), and the load region
    is that body's surface, so the walls it touches carry the torque with the screws."""
    import numpy as np
    import trimesh
    from scipy.spatial.transform import Rotation as R

    def pose(q):
        M = np.eye(4)
        M[:3, :3] = R.from_euler("xyz", q["rpy"]).as_matrix()
        M[:3, 3] = q["xyz"]
        return M

    M = np.linalg.inv(pose(pm["partPose"])) @ pose(pm["bodyPose"])
    M[:3, 3] *= pm["scale"]
    src = next(s for s in manifest["sources"] if s["id"] == pm["source"])
    body = trimesh.load(fetch.fetch(src)[0], force="mesh")
    body.apply_scale(pm["scale"])
    body.apply_transform(M)
    name = pm["source"] + "-in-part.stl"
    body.export(os.path.join(d, name))
    shape = {"type": "mesh", "path": name}
    return {"name": "stall", "loads": [{"shape": shape, **({"moment": pm["moment"]} if "moment" in pm else {})}]}


def import_study(case, manifest, out):
    """The study file of a pinned CAD part as the design space (loadpath.cadimport) with loads written down in the
    case ("physics" says how each number was derived); its meshes land beside it. Also what evals.changes starts from."""
    from ... import cadimport

    src = next(s for s in manifest["sources"] if s["id"] == case["source"])
    path, _ = fetch.fetch(src)
    d = os.path.join(out, case["id"])
    imp = case["import"]
    r = cadimport.import_part(path, d, name=case["id"], material=imp.get("material", "petg"),
                              process=imp.get("process"), space=imp.get("space", "part"),
                              support=imp.get("support"), loads=[(k, v) for k, v in imp["loads"].items()],
                              safety_factor=imp.get("safetyFactor", 2.0))
    study = dict(r["study"], name=case["id"], description=case.get("physics", ""), expect=case["expect"])
    if imp.get("tip"):
        study["loadCases"] = [_tip_load(study, d, r["features"], imp)]
    if imp.get("moments"):
        # a servo's stall torque is a couple on its mounting bolts, not a push: a moment about the joint axis
        # (N.mm) on the interface's hole region, which the solver spreads over the bolts
        study["loadCases"] = [{"name": "stall", "loads": [{"region": f"{k}-hole", "moment": v}
                                                          for k, v in imp["moments"].items()]}]
    if imp.get("pocketMoment"):
        study["loadCases"] = [_pocket_moment(study, d, manifest, imp["pocketMoment"])]
    if imp.get("pocketPush"):
        # the same torque, equal and opposite: applied where the horn bolts, reacted by the servo body in its pocket
        # as a push-only seat on every wall (no pull on a wall the part lifts off) plus the servo's screws held fixed
        pp = imp["pocketPush"]
        pocket = _pocket_moment(study, d, manifest, pp)
        study["keepOut"] = list(study.get("keepOut", [])) + [{"id": "servo-body", "shape": pocket["loads"][0]["shape"]}]
        study["supports"] = [{"region": f"{pp['screws']}-hole"}, {"region": "servo-body", "push": "normal"}]
        # a stall can turn either way and the pocket pushes one way only: both directions are load cases
        study["loadCases"] = [{"name": f"stall{'+' if k > 0 else '-'}", "loads": [{"region": f"{pp['torqueOn']}-hole",
                                                                                 "moment": [k * x for x in pp["torque"]]}]}
                              for k in (1, -1)]
    if imp.get("study"):
        # written-out regions (a seat box, a pin) and load cases: keepOut is added to, supports and loadCases replace
        st = imp["study"]
        study["keepOut"] = list(study.get("keepOut", [])) + st.get("keepOut", [])
        for k in ("supports", "loadCases"):
            if k in st:
                study[k] = st[k]
    cpath = os.path.join(d, case["id"] + ".json")
    with open(cpath, "w") as fh:
        json.dump(study, fh)
    return cpath


def run_import_case(case, manifest, out, tier):
    """An imported part (import_study) run like any eval case and checked against `expect`."""
    from .. import run as evalrun

    row = evalrun.run_case(import_study(case, manifest, out), out, tier="coarse" if tier == "fast" else "full")
    checks = [dict(c, kind=KIND_OF_CHECK.get(c["check"], "other")) for c in row.get("checks", [])]
    return {"case": case["id"], "kind": "+".join(sorted({c["kind"] for c in checks})) or "strength",
            "pass": bool(row.get("pass")), "seconds": round(row.get("seconds", 0.0), 1), "checks": checks,
            "metrics": row.get("best", {}), **({"error": row["error"]} if row.get("error") else {})}


def run_case(case, manifest, out, tier):
    if case.get("import"):
        return run_import_case(case, manifest, out, tier)
    if case.get("eval"):
        return run_eval_case(case, out, tier)
    return run_surfacing(case, manifest, out)


def _raw(case, tier):
    """What of a case sets its grid (membudget.fitting_field): the eval case's file, or a loaded import's study."""
    if case.get("eval") or case.get("import"):
        from .. import run as evalrun

        if case.get("eval"):
            with open(os.path.join(evalrun.HERE, "cases", case["eval"] + ".json")) as fh:
                raw = json.load(fh)
        else:
            raw = {"resolution": {}}
        return evalrun.apply_tier(raw, "coarse" if tier == "fast" else "full")
    return {}


def _isolated(case_id, out, tier, limit=None):
    """One case in a fresh process (a surfacing run can hold several GB), its memory watched (membudget)."""
    p = os.path.join(out, case_id + ".row.json")
    t0 = time.time()
    log = os.path.join(out, case_id + ".log")      # stage lines as they happen: a killed run still says where it was
    if os.path.exists(p):
        os.remove(p)               # an earlier run's row must not stand in for this one's
    with open(log, "w") as lf:
        w = subprocess.Popen([sys.executable, "-m", "loadpath.evals.truth.run", "--worker", case_id, "--out", out,
                        "--tier", tier], stdout=lf, stderr=subprocess.STDOUT, text=True,
                       env=dict(os.environ, PYTHONUNBUFFERED="1"))
        mem = membudget.watch(w.pid, lambda: w.poll() is None, limit, case_id, out)
        w.wait()
    r = type("R", (), {"stdout": open(log).read(), "stderr": ""})
    if os.path.exists(p):
        return {**json.load(open(p)), "memory": mem}
    if "stopped" not in mem:
        mem["died"] = w.returncode
    return {"case": case_id, "kind": "died", "pass": False, "seconds": round(time.time() - t0, 1), "memory": mem,
            "error": membudget.failure(mem) + "; " + (r.stderr or r.stdout)[-600:], "checks": [], "metrics": {}}


def table(rows):
    lines = ["| case | pass | s | peak GB | to truth rms (input) | p99 | faces | Class-A | notes |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        m = r.get("metrics", {})
        ca = next((c for c in r["checks"] if c["check"] == "classA"), None)
        gb = (r.get("memory") or {}).get("peakGB", "")
        if r["kind"] == "surfacing":
            lines.append(f"| {r['case']} | {'pass' if r['pass'] else 'FAIL'} | {r['seconds']} | {gb} | "
                         f"{m.get('toTruthRms')} ({m.get('inputToTruthRms')}) | {m.get('toTruthP99')} | {m.get('faces')} | "
                         f"{'yes' if ca and ca['pass'] else 'no, ' + str(m.get('wiggleFaces')) + ' wiggle'} | |")
        else:
            bad = [f"{c['check']} {c['value']}{c['op']}{c['limit']}" for c in r["checks"] if not c["pass"]]
            if m.get("mass") is not None and m.get("massReduction") is not None:
                # a pass that is nearly the whole solid block is not a design: show the mass against it
                bad.append(f"{m['mass']:.1f} g, {100 * m['massReduction']:.0f}% under the solid block"
                           + (f"; method {r['choice'].get('method')}: {r['choice'].get('reason', '')}" if r.get("choice") else ""))
            lines.append(f"| {r['case']} ({r['kind']}) | {'pass' if r['pass'] else 'FAIL'} | {r['seconds']} | {gb} | | | | | "
                         f"{'; '.join(bad) or r.get('error', '')} |")
    return "\n".join(lines) + "\n"


def regressions(rows, base, tolerance=0.10):
    b = {r["case"]: r for r in base}
    out = []
    for r in rows:
        o = b.get(r["case"])
        if not o:
            continue
        if o["pass"] and not r["pass"]:
            out.append(f"{r['case']}: passed, now fails")
        x, y = r.get("metrics", {}).get("toTruthRms"), o.get("metrics", {}).get("toTruthRms")
        if x and y and x > y * (1 + tolerance):
            out.append(f"{r['case']}: to-truth rms {y} -> {x}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cases", nargs="*")
    ap.add_argument("--tier", choices=["fast", "full"], default="fast")
    ap.add_argument("--out", default="truth-out")
    ap.add_argument("--baseline")
    ap.add_argument("--gate", choices=["failures", "regressions"], default="failures")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--memory-limit", type=float, metavar="GB",
                    help="refuse or stop a case that needs more than this (default: what is free on this box)")
    ap.add_argument("--ignore-memory", action="store_true",
                    help="start cases whose recorded peak does not fit too (still stopped at the limit)")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    m = fetch.load_manifest()
    os.makedirs(a.out, exist_ok=True)
    if a.worker:
        case = next(c for c in m["cases"] if c["id"] == a.worker)
        try:
            row = run_case(case, m, a.out, a.tier)
        except Exception as e:                       # a crash is a failed case with its reason, not a lost run
            row = {"case": case["id"], "kind": "died", "pass": False, "seconds": 0, "checks": [], "metrics": {},
                   "error": f"{type(e).__name__}: {e}"[:600]}
        json.dump(row, open(os.path.join(a.out, case["id"] + ".row.json"), "w"), indent=1, default=str)
        return 0
    cases = _cases(m, a.cases, a.tier)
    limit = a.memory_limit * 1e9 if a.memory_limit else None
    if a.list:
        for c in cases:
            print(membudget.line("truth-" + a.tier, " ".join((c["id"], "+".join(c["kinds"]), ",".join(c.get("tiers", [])))),
                                 _raw(c, a.tier), limit, case=c["id"]))
        return 0
    rows = []
    for c in cases:
        why = None if a.ignore_memory else membudget.refusal("truth-" + a.tier, c["id"], _raw(c, a.tier), limit)
        rows.append({"case": c["id"], "kind": "refused", "refused": True, "pass": False, "seconds": 0.0, "checks": [],
                     "metrics": {}, "error": why} if why else _isolated(c["id"], a.out, a.tier, limit))
    json.dump(rows, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=str)
    md = table(rows)
    open(os.path.join(a.out, "results.md"), "w").write(md)
    print(md)
    bad = [r for r in rows if not r["pass"]]
    reg = []
    if a.baseline and os.path.exists(a.baseline):
        reg = regressions(rows, json.load(open(a.baseline)))
        print("regressions:", *(reg or ["none"]), sep="\n  ")
    return len(reg) if a.gate == "regressions" else len(bad)


if __name__ == "__main__":
    sys.exit(main())
