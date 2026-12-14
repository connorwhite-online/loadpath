"""Grade one surfacing result against its answer key, the same way for every case.

Row schema (shared with loadpath.evals.run scorecards): {"case", "kind",
"pass", "seconds", "checks": [{"check", "value", "op", "limit", "pass"}],
"metrics": {...}}. Checks that gate (`pass`) and targets that are tracked but
do not fail a case (`target`: true) are kept apart: Class-A and the 60 s end to
end target are open work, a result worse than its own input is a regression.

Gates, each with its limit from physics or from the case itself:
- valid: the STEP is one closed valid solid (no free edges).
- closerThanInput: the result's RMS distance to the truth (both ways,
  samples of each against the other) is no more than the input's own. A
  surfacing that is farther from the answer than the lumpy mesh it was given
  has made it worse, whatever it looks like. When resurface sealed its input
  (`result["seal"]`), the result is one closed skin and the truth an open
  assembly (the Flipper One's: 7 bodies, ports and vents onto a hollow
  housing; 42% of its outside area lay inside the measured case's result
  and 98% of it is reachable from outside through those openings), so the
  truth and the input are sealed by the same rule (`sealed`: envelope.seal_mesh
  at the result's pitch and limit) and the gate compares skin with skin. The
  unsealed distances stay in the row as "...Open".
Targets (reported, never gating): classA (classa.check pass), seconds <= 60
(resurface_bench.TIME_GATE_S), and the numbers: toTruth rms/p99, toInput
rms/p99 (what a user sees), faces, wiggle faces.
"""
from __future__ import annotations

import numpy as np

TIME_TARGET_S = 60.0


def _samples(m, n, seed=0):
    import trimesh

    return trimesh.sample.sample_surface(m, n, seed=seed)[0]


def two_way(a, b, n=30000, seed=0):
    """Distances (mm) from samples of mesh a to mesh b and of b to a, pooled."""
    import trimesh

    d = np.concatenate([np.abs(trimesh.proximity.closest_point(b, _samples(a, n, seed))[1]),
                        np.abs(trimesh.proximity.closest_point(a, _samples(b, n, seed))[1])])
    return dict(rms=float(np.sqrt((d ** 2).mean())), p99=float(np.percentile(d, 99)), max=float(d.max()))

def sealed(m, seal):
    """m closed by the rule resurface closes its input by (`result["seal"]`: envelope.seal_mesh at its
    pitch and limit, the same search, rooms included) and reduced to its outer skin, the boundary piece
    of largest area (a void left closed inside is no part of an exterior). Each mesh gets its own search
    at that limit, so the truth's skin is the truth's exterior at the tolerance the result was held to;
    a fixed ball instead leaves out the rooms the search fills (the measured case's hollow housing:
    0.84 mm rms where the search's skin gives 0.21). Returns (mesh, report)."""
    from ...envelope import seal_mesh

    sk, rep = seal_mesh(m.vertices, m.faces, pitch=seal["pitch"], limit=seal["limit"])
    parts = sk.split(only_watertight=False)
    if len(parts) > 1:
        sk = max(parts, key=lambda p: p.area)
    rep["pieces"] = len(parts)
    return sk, rep


def _chk(name, value, op, limit, ok, target=False):
    c = {"check": name, "value": value, "op": op, "limit": limit, "pass": bool(ok)}
    if target:
        c["target"] = True
    return c


def grade_surfacing(case, result, noisy, truth, seconds, n=30000):
    """`result`: the dict `loadpath.resurface.resurface` returns; `noisy`: what it was given;
    `truth`: the clean mesh. Returns one row."""
    surf = result["surface"]
    seal = result.get("seal")
    t_open, t_in_open = two_way(surf, truth, n), two_way(noisy, truth, n)
    if seal and seal.get("limit") is not None:
        st, srt = sealed(truth, seal)
        sn, _ = sealed(noisy, seal)
        t_res, t_in, i_res = two_way(surf, st, n), two_way(sn, st, n), two_way(surf, sn, n)
    else:
        srt = None
        t_res, t_in, i_res = t_open, t_in_open, two_way(surf, noisy, n)
    q = result.get("quality") or {}
    counts = q.get("counts") or {}
    valid = bool(result.get("valid")) and not result.get("freeEdges")
    checks = [
        _chk("valid", valid, "==", True, valid),
        _chk("closerThanInput", round(t_res["rms"], 4), "<=", round(t_in["rms"], 4), t_res["rms"] <= t_in["rms"]),
        _chk("classA", bool(q.get("pass")), "==", True, q.get("pass"), target=True),
        _chk("seconds", round(seconds, 1), "<=", TIME_TARGET_S, seconds <= TIME_TARGET_S, target=True),
    ]
    metrics = {"toTruthRms": t_res["rms"], "toTruthP99": t_res["p99"], "inputToTruthRms": t_in["rms"],
               "inputToTruthP99": t_in["p99"], "toInputRms": i_res["rms"], "toInputP99": i_res["p99"],
               "faces": result.get("faces"), "wiggleFaces": counts.get("wiggleFaces"),
               "failFaces": (counts.get("fail") or {}), "quads": result.get("quads"),
               "toTruthRmsOpen": t_open["rms"], "inputToTruthRmsOpen": t_in_open["rms"],
               "truthSealProbe": None if srt is None else srt["probe"]}
    metrics["improvement"] = round(t_in["rms"] / max(t_res["rms"], 1e-9), 2)
    return {"case": case, "kind": "surfacing", "seconds": round(seconds, 1),
            "pass": all(c["pass"] for c in checks if not c.get("target")), "checks": checks,
            "metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}}
