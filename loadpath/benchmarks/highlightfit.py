"""Zebra variation on the six primary boot.008_0 Carrera panels.

OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.highlightfit porsche.glb out
Reference: https://raw.githubusercontent.com/playcanvas/web-components/3bbc62b84a657016813082075b1a0d5afb5d996b/examples/assets/models/porsche-911-carrera-4s.glb

Compare the current scattered-panel fitter (jerk), fairfit's geometric
variation residual and the highlight residual. The last two use identical
source samples, quintic nets, starting shapes, data weighting and solver.
fair_fit itself needs closed cages. These are independent open sheets.
Evaluate each reopened STEP with four unseen light angles halfway between
the training angles, at three interior quadrature points per triangle.
The plane of projection is the same for all fits of a given panel.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .. import classa, fairfit, highlightfit, paneltrim, step, surfacing as S, turned


def _measure(panel, surface, path):
    face = S.trim_panel(surface, panel.faces)
    saved = step.write_step(face, str(path), pcurves=True, decimals=None, verify=True, keep_readback=True)
    if not saved["readBackValid"]:
        raise ValueError(f"invalid STEP on readback: {path}")
    face, = classa._topology(saved["readBackShape"])[0]
    grade = turned.grade(face, "A")
    uv = surface.sample_uv[panel.faces]
    # The 3-point degree-two triangle rule, disjoint from training centroids.
    test = ((uv.sum(1, keepdims=True) + 3*uv)/6).reshape(-1, 2)
    evaluate = classa._face_eval(face)
    D = evaluate.derivs(test)
    P = panel.vertices
    axes = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][:2]
    normal = np.cross(*axes)
    sx, sy = np.ptp(P @ axes.T, axis=0)
    jets = np.column_stack([(D[i, j] @ normal) / (sx**i * sy**j) for i, j in fairfit._DERIVS])
    angles = (np.arange(4) + .5) * np.pi/4
    rates = highlightfit.zebra_field(jets, np.hypot(sx, sy), angles)
    squared = (rates**2).sum(axis=-1).mean(axis=1).reshape(len(uv), 3, 2).mean(axis=1)
    direction, spacing = np.sqrt(np.average(squared, axis=0, weights=panel.area_faces))
    centres = evaluate.derivs(uv.mean(1), order=0)[0, 0]
    error = np.linalg.norm(centres - panel.triangles_center, axis=1)
    return dict(grade=grade["class"], vertexRmsMm=surface.fit["rmsDeviation"],
                vertexMaxMm=surface.fit["maxDeviation"],
                centreRmsMm=float(np.sqrt(np.average(error**2, weights=panel.area_faces))),
                centreMaxMm=float(error.max()), directionRadPerM=float(1000*direction),
                logSpacingPerM=float(1000*spacing))


def benchmark(source, out, band=.5):
    import trimesh

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scene = trimesh.load_scene(source, process=False, skip_materials=True)
    transform, key = scene.graph["boot.008_0"]
    mesh = scene.geometry[key].copy().apply_transform(transform).apply_scale(1000)
    panels = list(paneltrim.panel_regions(mesh, min_area=100_000))
    if len(panels) != 6:
        raise ValueError(f"expected six primary Porsche paint faces, got {len(panels)}")
    rows = []
    for i, panel in enumerate(panels):
        row = dict(face=i+1, areaMm2=float(panel.area), centreMm=panel.centroid.tolist())
        for method in ("jerk", "variation", "highlight"):
            if method == "jerk":
                fit = S.fit_scattered_panel(panel.vertices, band)
            else:
                fit = highlightfit.fit_panel(panel.vertices, panel.faces, band, energy=method)
            row[method] = _measure(panel, fit, out / f"{i+1:02}-{method}.step")
        rows.append(row)
    area = [row["areaMm2"] for row in rows]
    summary = {}
    for method in ("jerk", "variation", "highlight"):
        values = [row[method] for row in rows]
        summary[method] = {k: float(np.sqrt(np.average([v[k]**2 for v in values], weights=area)))
                           for k in ("directionRadPerM", "logSpacingPerM", "centreRmsMm")}
        summary[method].update(maxVertexMm=max(v["vertexMaxMm"] for v in values),
                               maxCentreMm=max(v["centreMaxMm"] for v in values),
                               grades=[v["grade"] for v in values])
    report = dict(bandMm=band, testAnglesDeg=[22.5, 67.5, 112.5, 157.5], faces=rows, summary=summary)
    (out / "highlight.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb")
    parser.add_argument("out", type=Path)
    parser.add_argument("--band", type=float, default=.5)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.glb, args.out, args.band)["summary"], indent=2))
