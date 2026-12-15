"""Zebra variation on the six primary boot.008_0 Carrera panels.

OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.highlightfit porsche.glb out
Reference: https://raw.githubusercontent.com/playcanvas/web-components/3bbc62b84a657016813082075b1a0d5afb5d996b/examples/assets/models/porsche-911-carrera-4s.glb

Compare the current scattered-panel fitter (jerk), fairfit's geometric
variation residual and the highlight residual. The last two use identical
source samples, quintic nets, starting shapes, data weighting and solver.
fair_fit itself needs closed cages. These are independent open sheets.
Evaluate each reopened STEP with four light angles halfway between
the training angles, at three interior quadrature points per triangle.
The plane of projection is the same for all fits of a given panel.
With --guarded, also measure the length-weighted errors at trim edge
midpoints and integrate the squared error along each trim, including holes.
With --triangle-precision in mm, compare guarded fits with and without
the peak term. Bound the worst deviation across all projected source
triangles for every method after STEP readback.
With --light-rounds and --triangle-precision, also refine the peak fit
using 15-degree light intervals. The four test angles remain unseen.
With --zebra-refine and --light-rounds, also try to reduce the worst
direction and spacing rates at the training centroids. That pass covers
all light angles. The three interior test points remain independent.
With --span-refine and --zebra-refine, also compare an optional distance
correction after bisecting each knot span. Report the resulting pole
counts and whether the larger net was accepted on each face.
With --zebra-rtol, also search all light angles for the largest local
direction and log-spacing rates at the same three probes per triangle.
The angular bounds do not cover the space between probes. Witness angles
are measured from the first principal axis toward the second modulo 180°.
acrossStrips and viewNormal are unit vectors in model coordinates. Triangle and probe
indices are zero-based. The summary locates the largest attained rate,
with the upper bound and four-light maximum taken across all faces.
"""
import argparse
import json
from time import process_time
from pathlib import Path

import numpy as np

from .. import classa, fairfit, highlightfit, paneltrim, step, surfacing as S, turned


_ZEBRA_RATES = (("direction", "directionRadPerM"), ("logSpacing", "logSpacingPerM"))


def _measure(panel, surface, path, rim=None, triangle_precision=None, zebra_rtol=None):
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
    result = dict(grade=grade["class"], vertexRmsMm=surface.fit["rmsDeviation"],
                  vertexMaxMm=surface.fit["maxDeviation"],
                  centreRmsMm=float(np.sqrt(np.average(error**2, weights=panel.area_faces))),
                  centreMaxMm=float(error.max()), directionRadPerM=float(1000*direction),
                  logSpacingPerM=float(1000*spacing))
    if rim is not None:
        edges, lengths = rim
        mids = evaluate.derivs(surface.sample_uv[edges].mean(1), order=0)[0, 0]
        distance = np.linalg.norm(mids - P[edges].mean(1), axis=1)
        i, j = edges.T
        q = surface.sample_uv
        edge, t, w = highlightfit._edge_rule(q[i], q[j], surface.poles.shape[:2])
        i, j = edges[edge].T
        xyz = evaluate.derivs(q[i] + t[:, None]*(q[j]-q[i]), order=0)[0, 0]
        delta = xyz - (P[i] + t[:, None]*(P[j]-P[i]))
        integral = np.average(np.sum(delta**2, axis=1), weights=lengths[edge]*w)
        result.update(trimRmsMm=float(np.sqrt(np.average(distance**2, weights=lengths))),
                      trimIntegratedRmsMm=float(np.sqrt(integral)),
                      trimMaxMm=float(distance.max()))
    if triangle_precision is not None:
        from ..panelerror import triangle_peak
        result["trianglePeak"] = triangle_peak(face, P, panel.faces, surface.sample_uv, triangle_precision)
    if zebra_rtol is not None:
        peaks = highlightfit.zebra_peaks(jets, np.hypot(sx, sy), zebra_rtol)
        result["zebraPeaks"] = {}
        for k, (name, units) in enumerate(_ZEBRA_RATES):
            r = peaks[name]
            i = r["index"]
            result["zebraPeaks"][units] = dict(
                lower=1000*r["lower"], upper=1000*r["upper"],
                fourLightMax=float(1000*np.linalg.norm(rates[:, :, k], axis=-1).max()),
                angleDeg=float(np.rad2deg(r["angle"])), triangle=i//3, probe=i%3,
                acrossStrips=(np.cos(r["angle"])*axes[0] + np.sin(r["angle"])*axes[1]).tolist(),
                viewNormal=normal.tolist(),
                uv=test[i].tolist(), pointMm=D[0, 0][i].tolist())
    return result


def _fit(panel, method, band, triangle_precision=None, light_rounds=0):
    if method == "jerk":
        return S.fit_scattered_panel(panel.vertices, band)
    energy, _, loss = method.partition("-")
    span = energy == "span"
    zebra = energy in ("zebra", "span")
    refine = light_rounds if energy == "refined" or zebra else 0
    if energy in ("peak", "refined") or zebra:
        energy = "guarded"
    else:
        triangle_precision = None
    return highlightfit.fit_panel(panel.vertices, panel.faces, band, energy=energy,
                                  loss=loss or "quadratic", triangle_precision=triangle_precision,
                                  light_rounds=refine, zebra_refine=zebra, span_refine=span)


def benchmark(source, out, band=.5, repeats=0, *, balanced=False, cubic=False, guarded=False,
              triangle_precision=None, light_rounds=0, zebra_rtol=None, zebra_refine=False, span_refine=False):
    import trimesh

    highlightfit._check_light_rounds(light_rounds, triangle_precision, zebra_refine, span_refine)
    if zebra_rtol is not None and not 0 < zebra_rtol < 1:
        raise ValueError("expected 0 < zebra_rtol < 1")
    if triangle_precision is not None:
        if not np.isfinite(triangle_precision) or triangle_precision <= 0:
            raise ValueError("expected positive finite triangle precision in mm")
        guarded = True
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scene = trimesh.load_scene(source, process=False, skip_materials=True)
    transform, key = scene.graph["boot.008_0"]
    mesh = scene.geometry[key].copy().apply_transform(transform).apply_scale(1000)
    panels = list(paneltrim.panel_regions(mesh, min_area=100_000))
    if len(panels) != 6:
        raise ValueError(f"expected six primary Porsche paint faces, got {len(panels)}")
    methods = ("jerk", "variation", "highlight")
    if balanced:
        methods += ("balanced",)
    if guarded:
        methods += ("guarded",)
    if triangle_precision is not None:
        methods += ("peak",)
    if light_rounds:
        methods += ("refined",)
    if zebra_refine:
        methods += ("zebra",)
    if span_refine:
        methods += ("span",)
    if cubic:
        methods += tuple(m + "-cubic" for m in methods if m != "jerk")
    if repeats:
        # Warm all methods, rotate execution order and exclude STEP I/O.
        times = {m: [] for m in methods}
        for trial in range(-1, repeats):
            start = trial % len(methods)
            for method in methods[start:] + methods[:start]:
                t = process_time()
                for panel in panels:
                    _fit(panel, method, band, triangle_precision, light_rounds)
                if trial >= 0:
                    times[method].append(process_time() - t)
        (out / "fit-times.json").write_text(json.dumps(times, indent=2) + "\n")
    rows = []
    for i, panel in enumerate(panels):
        row = dict(face=i+1, areaMm2=float(panel.area), centreMm=panel.centroid.tolist())
        rim = None
        if guarded:
            boundary = np.bincount(panel.edges_unique_inverse) == 1
            rim = panel.edges_unique[boundary], panel.edges_unique_length[boundary]
            row["trimLengthMm"] = float(rim[1].sum())
        for method in methods:
            fit = _fit(panel, method, band, triangle_precision, light_rounds)
            row[method] = _measure(panel, fit, out / f"{i+1:02}-{method}.step", rim, triangle_precision, zebra_rtol)
            if "lightTrail" in fit.fit:
                row[method]["lightTrail"] = fit.fit["lightTrail"]
            if "zebraAccepted" in fit.fit:
                row[method]["zebraAccepted"] = fit.fit["zebraAccepted"]
            if "spanAccepted" in fit.fit:
                row[method].update(spanAccepted=fit.fit["spanAccepted"], poles=fit.fit["poles"])
        rows.append(row)
    area = [row["areaMm2"] for row in rows]
    summary = {}
    for method in methods:
        values = [row[method] for row in rows]
        summary[method] = {k: float(np.sqrt(np.average([v[k]**2 for v in values], weights=area)))
                           for k in ("directionRadPerM", "logSpacingPerM", "centreRmsMm")}
        summary[method].update(maxVertexMm=max(v["vertexMaxMm"] for v in values),
                               maxCentreMm=max(v["centreMaxMm"] for v in values),
                               grades=[v["grade"] for v in values])
        if guarded:
            lengths = [row["trimLengthMm"] for row in rows]
            for k in ("trimRmsMm", "trimIntegratedRmsMm"):
                summary[method][k] = float(np.sqrt(np.average([v[k]**2 for v in values], weights=lengths)))
            summary[method]["maxTrimMm"] = max(v["trimMaxMm"] for v in values)
        if triangle_precision is not None:
            summary[method]["maxTriangleMm"] = max(v["trianglePeak"]["upper"] for v in values)
        if zebra_rtol is not None:
            summary[method]["zebraPeaks"] = {}
            for _, units in _ZEBRA_RATES:
                peaks = [v["zebraPeaks"][units] for v in values]
                i = max(range(len(peaks)), key=lambda j: peaks[j]["lower"])
                summary[method]["zebraPeaks"][units] = dict(
                    peaks[i], face=rows[i]["face"], upper=max(p["upper"] for p in peaks),
                    fourLightMax=max(p["fourLightMax"] for p in peaks))
    report = dict(bandMm=band, testAnglesDeg=[22.5, 67.5, 112.5, 157.5], faces=rows, summary=summary)
    if triangle_precision is not None:
        report["trianglePrecisionMm"] = triangle_precision
    if light_rounds:
        report["lightRounds"] = int(light_rounds)
    if zebra_rtol is not None:
        report["zebraRtol"] = float(zebra_rtol)
    (out / "highlight.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb")
    parser.add_argument("out", type=Path)
    parser.add_argument("--band", type=float, default=.5)
    parser.add_argument("--repeats", type=int, default=0, help="warm CPU timings per method")
    parser.add_argument("--balanced", action="store_true", help="include the peak-preserving angular pass")
    parser.add_argument("--cubic", action="store_true", help="also compare cubic out-of-band penalties")
    parser.add_argument("--guarded", action="store_true", help="also protect triangle centres and trim midpoints")
    parser.add_argument("--triangle-precision", type=float,
                        help="compare whole-triangle peak fitting at this precision in mm")
    parser.add_argument("--light-rounds", type=int, default=0,
                        help="extra twelve-light steps for the refined peak fit (requires --triangle-precision)")
    parser.add_argument("--zebra-rtol", type=float,
                        help="bound local peaks across all light angles at fixed STEP probes to this relative tolerance")
    parser.add_argument("--zebra-refine", action="store_true",
                        help="try a guarded all-angle peak correction after --light-rounds")
    parser.add_argument("--span-refine", action="store_true",
                        help="try one more guarded correction on bisected spans after --zebra-refine")
    args = parser.parse_args()
    if args.repeats < 0:
        parser.error("repeats must be nonnegative")
    report = benchmark(args.glb, args.out, args.band, args.repeats, balanced=args.balanced,
                       cubic=args.cubic, guarded=args.guarded, triangle_precision=args.triangle_precision,
                       light_rounds=args.light_rounds, zebra_rtol=args.zebra_rtol, zebra_refine=args.zebra_refine,
                       span_refine=args.span_refine)
    print(json.dumps(report["summary"], indent=2))
