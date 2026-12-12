"""Baseline: parametric CAD "rebuild after one edit" (build123d / OpenCascade).

Model: base plate with N features; each feature = a boss (cylinder fused on) plus a through hole
(cut), applied one after another like a feature history. One parameter (hole 0 x position) is edited.
History regeneration in a feature-tree CAD replays the tree from the first dirty feature; a script
re-runs everything, so "edit" here = rerun the whole script with the new parameter. That is an upper
bound on what a tree can skip: features before the edited one could be cached, features after it
depend on it (booleans are sequential). We also report 'tail' = replay only from the edited feature
when it is placed last, as a best case for a smart history engine (needs a cached solid, so it is a
lower bound on regen cost, not what any specific product does).

Not measured: loads, stress, safety factor. Parametric regen does not re-check them (see REGEN_NOTES.md).
FreeCAD was not installed (no apt candidate here); see the results JSON.
Run: python3 bench/regen_cad.py [--reps 5]
"""
import argparse, json, math, os, platform, statistics, subprocess, sys, time

FEATURE_COUNTS = (10, 50, 200)


def build(n, hole0_x=0.0, fillet=False, upto=None, base=None):
    from build123d import Box, Cylinder, Pos, Align
    cols = math.ceil(math.sqrt(n))
    pitch = 16.0
    rows = math.ceil(n / cols)
    w, d = cols * pitch + 10, rows * pitch + 10
    part = base if base is not None else Box(w, d, 8)
    start = 0 if base is None else upto
    for i in range(start, n):
        x = (i % cols - (cols - 1) / 2) * pitch + (hole0_x if i == 0 else 0.0)
        y = (i // cols - (rows - 1) / 2) * pitch
        part = part + Pos(x, y, 4 + 3) * Cylinder(5, 6)          # boss
        part = part - Pos(x, y, 0) * Cylinder(2.5, 40)           # through hole
    return part


def time_fn(fn, reps):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); r = fn(); ts.append(time.perf_counter() - t)
    return r, ts


def stats(ts):
    return {"median_s": statistics.median(ts), "min_s": min(ts), "max_s": max(ts), "reps": len(ts)}


def cold(n):
    code = ("import time;t=time.perf_counter();import build123d;ti=time.perf_counter()-t;"
            f"import sys;sys.path.insert(0,{os.path.dirname(os.path.abspath(__file__))!r});"
            f"import regen_cad;t=time.perf_counter();regen_cad.build({n});print(ti,time.perf_counter()-t)")
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True).stdout.split()
    return float(out[0]), float(out[1])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    import build123d
    res = {"build123d": build123d.__version__, "python": platform.python_version(),
           "cpu_count": os.cpu_count(), "platform": platform.platform(),
           "freecad": "not measured: no apt/pip candidate installed in this sandbox", "cases": []}
    for n in FEATURE_COUNTS:
        cold_imp, cold_build = cold(n)                       # fresh process, import excluded from build
        base, t_regen = time_fn(lambda: build(n), a.reps)    # warm full regenerate from history
        _, t_edit = time_fn(lambda: build(n, hole0_x=1.0 + 0.1 * len(t_regen)), a.reps)
        edited = build(n, hole0_x=2.0)
        # best case for an incremental engine: edited feature is last, prefix cached
        prefix = build(n - 1) if n > 1 else None
        _, t_tail = time_fn(lambda: build(n, base=prefix, upto=n - 1), a.reps)
        # sanity: edit changed the geometry, volume changes only by tiny amount
        res["cases"].append({
            "features": n, "volume_mm3": base.volume, "volume_edited_mm3": edited.volume,
            "faces": len(base.faces()), "valid": bool(base.is_valid), "edited_valid": bool(edited.is_valid),
            "import_cold_s": cold_imp, "build_cold_process_s": cold_build,
            "regen_warm": stats(t_regen), "edit_rerun_all": stats(t_edit),
            "last_feature_only_prefix_cached": stats(t_tail),
        })
        print(n, json.dumps(res["cases"][-1]["regen_warm"]), json.dumps(res["cases"][-1]["edit_rerun_all"]), flush=True)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "regen_cad_results.json")
    json.dump(res, open(out, "w"), indent=2)


if __name__ == "__main__":
    main()
