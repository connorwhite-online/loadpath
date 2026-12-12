"""Re-editing: change one input of a study that already ran and get the part
back without searching again where the edit did not call for it.
`loadpath rebuild PREV_OUT study.json --out NEW` (design: docs/REBUILD.md).

What it does today (the tiers of docs/REBUILD.md section 3.1 that are built):

- noop: nothing in the study changed. The previous part is delivered as it
  was; nothing is computed.
- keep: the previous delivered part is the first candidate. It is verified
  under the edited study with the same check `loadpath run` gives its
  outcomes (verify.verify_part). If it passes with a margin inside the band
  a search itself accepts (study._ACCEPT_LO..study._ACCEPT_HI, the same
  [1, 1.12) the constrained and fraction searches stop in), it is delivered
  unchanged: the geometry did not move, because the physics did not ask it to.
- cold: it fails the edited study, or has more margin than the band (so the
  part could be lighter): the edited study runs from scratch (`loadpath run`),
  and the report says why and how much of the part changed. The warm tiers
  (step, mapped warm start) are not built; docs/REBUILD.md says what they need.

Whatever is delivered went through verify_part, so a rebuild's part is judged
by the validator a cold run's part is, never by a rescaled prediction.

rebuild.json (in the new OUT): inputs changed (studydiff paths keyed by id),
the stages those inputs can reach (studydiff.impact), the tier and why,
seconds against the previous run, mass and safety factor per case before and
after, and the geometry change as volume added and removed per region named
after the study's own ids (geomdiff). Assumed: the previous run's best
outcome (report.json `best`) is the part to keep.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

from .studydiff import diff_studies, impact_of, uniform_load_scale

# the band a search accepts a passing part in (study.py: _CONSTRAINED_DONE,
# and `1.0 <= hi_pass[1] < 1.12` in the fraction search)
ACCEPT_LO = 1.0
ACCEPT_HI = 1.12


def _json(path):
    with open(path) as fh:
        return json.load(fh)


def _prev_study_path(prev_out: str) -> str | None:
    """The study the previous run ran: its own copy (OUT/study.json, written
    by `run` now) or the path its run.json recorded."""
    own = os.path.join(prev_out, "study.json")
    if os.path.exists(own):
        return own
    try:
        saved = _json(os.path.join(prev_out, "checkpoint", "run.json"))
        argv = saved["argv"]
        p = os.path.join(saved["cwd"], argv[argv.index("run") + 1] if "run" in argv else argv[0])
        return p if os.path.exists(p) else None
    except (OSError, ValueError, KeyError, IndexError):
        return None


def _set_path(d: dict, path: str, value) -> None:
    """--set a.b[id].c=JSON: dotted keys; a list item by index or by id/name."""
    import re

    cur = d
    toks = re.findall(r"[^.\[\]]+", path)
    for i, t in enumerate(toks):
        last = i == len(toks) - 1
        if isinstance(cur, list):
            if t.isdigit():
                k = int(t)
            else:
                k = next((j for j, it in enumerate(cur) if isinstance(it, dict) and t in (it.get("id"), it.get("name"))),
                         None)
                if k is None:
                    raise KeyError(f"no list item {t!r} on the way to {path}")
            if last:
                cur[k] = value
            else:
                cur = cur[k]
        else:
            if last:
                cur[t] = value
            else:
                cur = cur[t]


def apply_edits(study: dict, edits: list[dict]) -> dict:
    import copy

    new = copy.deepcopy(study)
    for e in edits:
        _set_path(new, e["path"], e["value"])
    return new


def _best_part(prev_out: str) -> tuple[str, dict]:
    r = _json(os.path.join(prev_out, "report.json"))
    if r.get("best") is None:
        raise ValueError(f"{prev_out} has no best outcome to keep")
    o = r["outcomes"][r["best"]]
    return os.path.join(prev_out, os.path.basename(o["stl"])), r


def verify_under(study_raw: dict, mesh_path: str, base_dir: str) -> dict:
    """The check `loadpath verify` gives a finished part, against an edited
    study: margin (study._margin) and the report."""
    import trimesh

    from .domain import choose_pitch
    from .spec import study_from_dict
    from .study import _margin
    from .verify import verify_part

    study = study_from_dict(study_raw, base_dir=base_dir)
    mesh = trimesh.load(mesh_path, force="mesh")
    pitch = choose_pitch(study)
    rep = verify_part(study, mesh, max_cells=60_000, min_pitch=0.5 * pitch, contact_band=pitch, max_pitch=pitch)
    m = _margin(study, rep)
    return {"margin": m, "passes": None if m is None else bool(m >= ACCEPT_LO and rep.get("bodies", 1) <= 1),
            "report": rep, "study": study, "mesh": mesh}


def _cases(rep: dict) -> dict:
    return {c["name"]: {"safetyFactor": c.get("safetyFactor"), "deflection": c.get("deflection")}
            for c in rep.get("cases", [])}


def rebuild(prev_out: str, new_study_path: str | None, out: str, edits: list[dict] | None = None,
            policy: str = "auto", dry_run: bool = False, run_args: list[str] | None = None,
            run_cold: bool = True) -> dict:
    t0 = time.time()
    prev_out = os.path.abspath(prev_out)
    out = os.path.abspath(out)
    if out == prev_out:
        raise ValueError("--out must differ from the previous run's folder (its checkpoint is what a rebuild reuses)")
    prev_path = _prev_study_path(prev_out)
    if prev_path is None:
        raise ValueError(f"{prev_out} holds no study (study.json or a run.json that names it)")
    old = _json(prev_path)
    if (new_study_path is None) == (not edits):
        raise ValueError("give a new study file or edits, not both and not neither")
    if edits:
        new = apply_edits(old, edits)
        base_dir = os.path.dirname(prev_path)
    else:
        new = _json(new_study_path)
        base_dir = os.path.dirname(os.path.abspath(new_study_path))
    changes = diff_studies(old, new)
    stages = sorted(impact_of(changes, None)) if changes else []
    scale = uniform_load_scale(old, new)
    part, prev_report = _best_part(prev_out)
    prev_o = prev_report["outcomes"][prev_report["best"]]
    rec: dict = {
        "previous": {"out": prev_out, "study": prev_path},
        "inputsChanged": [{"path": c.path, "kind": c.kind, "before": c.old, "after": c.new} for c in changes],
        "stagesReached": stages,
        **({"uniformLoadScale": {"factor": scale.factor, "stress": scale.stress, "safetyFactor": scale.safety_factor}}
           if scale else {}),
    }
    if dry_run:
        rec["policy"] = {"tier": "dry-run"}
        return rec
    os.makedirs(out, exist_ok=True)
    new_path = os.path.join(out, "study.json")
    with open(new_path, "w") as fh:
        json.dump(new, fh, indent=1)
    best_stl = os.path.join(out, "best.stl")
    if not changes:
        shutil.copy(part, best_stl)
        rec.update(policy={"tier": "noop", "why": "no input changed"}, seconds={"rebuild": time.time() - t0,
                   "previousRun": prev_report.get("seconds")}, mass={"before": prev_o["mass"], "after": prev_o["mass"]},
                   stagesRecomputed=[])
        return _finish(out, rec)
    tier, why, keep = "cold", "", None
    if policy in ("auto", "keep"):
        keep = verify_under(new, part, base_dir)
        m = keep["margin"]
        if keep["passes"] and m is not None and m < ACCEPT_HI:
            tier, why = "keep", f"the previous part passes the edited study with margin {m:.3f} inside [{ACCEPT_LO}, {ACCEPT_HI})"
        elif keep["passes"]:
            why = f"the previous part passes with margin {m:.3f}, above {ACCEPT_HI}: a lighter part exists"
        else:
            why = ("the previous part fails the edited study" + (f" (margin {m:.3f})" if m is not None else ""))
    else:
        why = f"policy {policy}"
    if tier == "keep":
        shutil.copy(part, best_stl)
        rep = keep["report"]
        rec.update(policy={"tier": "keep", "why": why}, stagesRecomputed=["verify"],
                   mass={"before": prev_o["mass"], "after": rep["mass"]},
                   cases={"before": _cases(prev_o), "after": _cases(rep)},
                   validator={"passes": True, "margin": keep["margin"]},
                   geometry={"added": 0.0, "removed": 0.0, "unchangedShare": 1.0, "regions": []})
        rec["seconds"] = {"rebuild": time.time() - t0, "previousRun": prev_report.get("seconds")}
        return _finish(out, rec)
    # cold: the edited study from scratch
    if not run_cold:
        # the caller (the MCP tool) starts it as a job of its own
        rec.update(policy={"tier": "cold", "why": why}, needsRun=True, editedStudy=new, baseDir=base_dir)
        return _finish(out, rec)
    cmd = [sys.executable, "-m", "loadpath", "run", new_path, "--out", out, "--base-dir", base_dir] + list(run_args or [])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        rec.update(policy={"tier": "cold", "why": why}, error=proc.stderr[-2000:])
        return _finish(out, rec)
    rep = _json(os.path.join(out, "report.json"))
    o = rep["outcomes"][rep["best"]] if rep.get("best") is not None else None
    rec.update(policy={"tier": "cold", "why": why}, stagesRecomputed=["domain", "optimize", "mesh", "verify"],
               mass={"before": prev_o["mass"], "after": o and o["mass"]},
               cases={"before": _cases(prev_o), "after": _cases(o) if o else {}},
               validator={"passes": bool(o and o.get("passes")), "margin": o and o.get("margin")})
    if o is not None:
        try:
            import trimesh

            from .geomdiff import geometry_diff
            from .spec import study_from_dict

            ga = geometry_diff(trimesh.load(part, force="mesh"), trimesh.load(os.path.join(out, os.path.basename(o["stl"])),
                                                                            force="mesh"),
                               study_from_dict(old, base_dir=os.path.dirname(prev_path)),
                               study_from_dict(new, base_dir=base_dir))
            rec["geometry"] = {k: ga[k] for k in ("volumeA", "volumeB", "added", "removed", "iou")}
            rec["geometry"]["regions"] = [{"name": p["region"], "added": p["volume"], "sign": "+", "distance": p["distance"]}
                                          for p in ga["addedPieces"][:8]] + \
                                         [{"name": p["region"], "removed": p["volume"], "sign": "-", "distance": p["distance"]}
                                          for p in ga["removedPieces"][:8]]
        except Exception as exc:  # the diff is a report, not the delivery
            rec["geometry"] = {"error": f"{type(exc).__name__}: {exc}"}
    rec["seconds"] = {"rebuild": time.time() - t0, "previousRun": prev_report.get("seconds")}
    return _finish(out, rec)


def _finish(out: str, rec: dict) -> dict:
    with open(os.path.join(out, "rebuild.json"), "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    rec["rebuildJson"] = os.path.join(out, "rebuild.json")
    return rec
