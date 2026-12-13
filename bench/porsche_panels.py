"""Repeat the Carrera panel evaluation in docs/RESURFACE.md.

Pass the pinned GLB as a local file. A wider hood crop is a negative
control: a single faired panel should not follow the wipers. Compare
loading for each window against decoding once per batch.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np

from loadpath import classa, step
from loadpath.__main__ import _surface_stdout
from loadpath.panel import _layout, _PanelMap, load_panel_mesh, panel_step

WINDOWS = {"roof": (-440, 410, -680, 80), "hood": (-365, 335, 1020, 1850),
           "hood-wipers": (-365, 335, 920, 1850)}
JOINED = {"roof": (-470, 440, -700, 95), "hood": (-470, 440, 980, 1850),
          "windshield": (-565, 535, 295, 730), "rear": (-460, 430, -1490, -940),
          "hood-wipers": WINDOWS["hood-wipers"]}
SHA256 = "84d4d99f2b36d5b191e91dbd28d96669b5ea94810ca3a336714fe18db4beb0fa"


def zebra(mesh, path, window, panel):
    """Left: first-hit triangle normals. Right: analytic STEP normals.
    Same +Y orthographic camera, diagonal strip lights, 7.5 degree pitch.
    """
    from PIL import Image

    def stripes(n):
        x, y, z = n.T
        angle = np.arctan2(2*y*(.8*x + .6*z), 2*y*y - 1)
        return np.where(np.sin(48*angle + .5) > 0, 240, 20).astype(np.uint8)

    x0, x1, z0, z1 = window
    # One pixel per millimetre. The panel's U follows Z and V follows X.
    w, h = x1 - x0, z1 - z0
    rows = []
    for block in np.array_split(np.arange(h), 32):
        u, v = np.meshgrid((block + .5)/h, (np.arange(w) + .5)/w, indexing="ij")
        uv = np.column_stack((u.ravel(), v.ravel()))
        origin = np.column_stack((x0 + w*uv[:, 1], np.full(len(uv), mesh.bounds[1, 1] + mesh.scale),
                                  z0 + h*uv[:, 0]))
        ids = mesh.ray.intersects_first(origin, np.broadcast_to([0., -1., 0.], origin.shape))
        if (ids < 0).any():
            raise ValueError("missing source rays")
        _, normals = panel.evaluate_grid(origin[::w, 2], origin[:w, 0])
        n = normals.reshape(-1, 3)
        rows.append(np.hstack([stripes(a).reshape(-1, w) for a in (mesh.face_normals[ids], n)]))
    Image.fromarray(np.vstack(rows)).save(path.with_suffix(".png"))


def deviation_map(path, xy, error, limits, tolerance):
    """Plot the actual +Y hits in zebra orientation, largest errors on top."""
    from matplotlib.figure import Figure
    from matplotlib.colors import ListedColormap, BoundaryNorm

    fig = Figure(figsize=(7, 6), layout="constrained")
    ax = fig.subplots()
    levels = np.array([0, .5, 1, 2]) * tolerance
    colors = ListedColormap(["#c6e5ec", "#3887ab", "#ed9a27"])
    colors.set_over("#a41942")
    order = np.argsort(error)
    dots = ax.scatter(xy[order, 1], xy[order, 0], c=error[order], s=3, linewidths=0,
                      cmap=colors, norm=BoundaryNorm(levels, colors.N))
    z, x = xy[order[-1]]
    ax.scatter(x, z, s=120, facecolors="none", edgecolors="black", clip_on=False)
    ax.set(xlim=(limits[1][0], limits[1][-1]), ylim=(limits[0][-1], limits[0][0]),
           aspect="equal", xlabel="X (mm)", ylabel="Z (mm)",
           title=f"{path.stem}   /   Peak {error.max():.3f} mm at X {x:.1f}, Z {z:.1f}")
    fig.colorbar(dots, ax=ax, orientation="horizontal", extend="max",
                 ticks=levels, label="Distance to reopened STEP (mm)")
    fig.savefig(path, dpi=160)


def audit(mesh, shape, panel, tolerance, map_path=None):
    """Off-grid rays and doubled comb density, separate from fitting and timings."""
    xy = np.random.default_rng(5731).uniform([a[0] for a in panel.lines], [a[-1] for a in panel.lines],
                                            size=(50_000, 2))
    # Cast on the full assembly independently of panel_step's triangle rejection.
    origins = np.column_stack((xy[:, 1], np.full(len(xy), mesh.bounds[1, 1] + mesh.scale), xy[:, 0]))
    hit, ids, _ = mesh.ray.intersects_location(origins, np.broadcast_to([0., -1., 0.], origins.shape),
                                               multiple_hits=False)
    if len(ids) != len(xy):
        raise ValueError("missing validation rays")
    heights = np.empty(len(ids))
    heights[ids] = hit[:, 1]
    validation, error = panel.deviation(xy, heights, tolerance)
    if map_path is not None:
        deviation_map(map_path, xy, error, panel.lines, tolerance)
    grade = classa.check(shape, target="A+", crease_deg=180., grid=72, samples=72)
    return dict(validation=validation, quality=grade,
                ok=validation["pass"] and grade["pass"] and grade["counts"]["graded"] == 4)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--joined", action="store_true", help="wider panels and glass, each with four graded joins")
    p.add_argument("--polish", action="store_true", help="try reducing fit peaks on each panel")
    p.add_argument("--paint", action="store_true", help="also audit the paint layer under the joined hood")
    args = p.parse_args()
    if args.paint and not args.joined:
        p.error("--paint requires --joined")
    windows = JOINED if args.joined else WINDOWS
    if hashlib.sha256(args.source.read_bytes()).hexdigest() != SHA256:
        p.error("expected the PlayCanvas Carrera GLB linked in docs/RESURFACE.md")
    args.out.mkdir(parents=True, exist_ok=True)

    def run(name, source, output=None):
        a, b, c, d = windows[name]
        seams = [("x", (a+b)/2), ("z", (c+d)/2)] if args.joined else []
        with _surface_stdout():
            return panel_step(source, args.out / ((output or name) + ".step"), view="+y", scale=1000,
                              window=windows[name], tolerance=.5, seams=seams, polish=args.polish)

    run("roof", args.source)  # warm imports, kernel and file cache
    results = {name: [] for name in windows}
    batches = {"reload": [], "reuse": []}
    cpu = {mode: [] for mode in batches}
    for trial in range(3):
        for mode in (("reload", "reuse") if trial % 2 == 0 else ("reuse", "reload")):
            start, start_cpu = perf_counter(), process_time()
            source = args.source
            if mode == "reuse":
                mesh = source = load_panel_mesh(args.source)
            batch = {name: run(name, source) for name in windows}
            batches[mode].append(perf_counter() - start)
            cpu[mode].append(process_time() - start_cpu)
            if mode == "reload":
                for name, report in batch.items():
                    results[name].append(report)
            else:
                for name, report in batch.items():
                    ref = results[name][0]
                    if (report["ok"], report["fit"]["poles"], report["validation"]) != (
                            ref["ok"], ref["fit"]["poles"], ref["validation"]):
                        raise RuntimeError(f"panel differed after reuse: {name}")
    (args.out / "porsche-benchmark.json").write_text(json.dumps(results, indent=2, default=float))
    throughput = {"windows": list(windows), "batchSeconds": batches, "batchCpuSeconds": cpu,
                  "panelsPerSecond": {k: len(windows) / median(v) for k, v in batches.items()}}
    (args.out / "porsche-throughput.json").write_text(json.dumps(throughput, indent=2))
    print("panels per second including decode", throughput["panelsPerSecond"])
    mesh.apply_scale(1000)
    audits = {}
    for name, runs in results.items():
        r = runs[0]
        print(name, "pass" if r["ok"] else "fail", r["fit"]["poles"], r["validation"],
              "graded joins", r["quality"]["counts"]["graded"],
              "median seconds", round(median(t["seconds"] for t in runs), 3))
        path = args.out / (name + ".step")
        shape = step.read_step(str(path))
        panel = _PanelMap(shape, *_layout("+y", windows[name], r.get("seams", [])))
        if args.joined:
            audits[name] = audit(mesh, shape, panel, r["tolerance"],
                                 path.with_suffix(".deviation.png"))
        if name != "hood-wipers":
            zebra(mesh, path, windows[name], panel)
    if args.paint:
        # Keep the original assembly, wiper control and throughput runs unchanged.
        paint = load_panel_mesh(args.source, material="paint")
        r = run("hood", paint, "hood-paint")
        path = args.out / "hood-paint.step"
        path.with_suffix(".json").write_text(json.dumps(r, indent=2, default=float))
        shape = step.read_step(str(path))
        panel = _PanelMap(shape, *_layout("+y", windows["hood"], r["seams"]))
        paint.apply_scale(1000)
        audits["hood-paint"] = audit(paint, shape, panel, r["tolerance"],
                                     path.with_suffix(".deviation.png"))
        print("hood-paint", audits["hood-paint"]["validation"])
        zebra(paint, path, windows["hood"], panel)
        results["hood-paint"] = [r]
    if audits:
        (args.out / "audit.json").write_text(json.dumps(audits, indent=2, default=float))
    return int(any(r["ok"] != (name != "hood-wipers")
                   for name, runs in results.items() for r in runs + ([audits[name]] if audits else [])))


if __name__ == "__main__":
    raise SystemExit(main())
