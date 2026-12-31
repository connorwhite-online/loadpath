"""Grade loadpath outputs after STEP exchange, with no design reference.

From the checkout with the surface extra, run python -m loadpath.evals.surfaces.run.
Each cases/*.json names a STEP relative to that file ({"step": "part.step"})
or builds the freeform example ({"pod": "G2"}). The filename stem is the id.
A poor grade is a result. Missing geometry or an unreadable grade is an error.

"smooth" counts the shared edges within 0.05 degrees and under one stripe of kink or jump,
out of all of them: a crease is not smooth, whether or not it was meant.

Two things the grade of the edges and a coarse comb cannot see are added here.
- Cracks. Faces that do not meet share no edge, so there is nothing to grade
  and a cracked sheet reads A+. A case says how many open edges its design
  has ({"step": ..., "openEdges": 6}, default 0, a closed solid). Any other
  count is no class.
- Waves inside a face. classa's comb takes 12 stations across a face however
  finely the face can bend. Each face is read again at SPAN_STATIONS per
  shortest knot span: a spline cannot hold a wave finer than its knots.
  Checked on 240 single-patch sheets with a random local ripple (periods of
  2 to 6 spans, degree 3 and 5): against 12 stations per span, the fixed 12
  missed 57 of the 222 over the limit, 4 per span missed none and flagged
  one more. A 0.2 mm dent and a 0.1 mm wave that read A+ at 12 bend the
  zebra plainly (tests/test_surface_suite.py plants both).
"""
import argparse
import json
import math
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ... import classa, surfacing
from ...step import read_step

CASES = Path(__file__).with_name("cases")
METRICS = ("G0", "G1", "G2", "G2rel", "stripeKink", "stripeJump")
SPAN_STATIONS = 4
COARSE = 12  # classa.check's own comb grid


def stations(panel):
    """Comb stations per axis that put SPAN_STATIONS in the face's shortest knot span."""
    count = COARSE
    u0, u1, v0, v1 = panel.bounds
    for knots, lo, hi in ((getattr(panel.evaluator, "tu", ()), u0, u1), (getattr(panel.evaluator, "tv", ()), v0, v1)):
        breaks = np.unique(knots) if len(knots) else np.array([lo, hi])
        # whole spans the face reaches into: a trim cutting a sliver off one makes no finer wave
        inside = (breaks[1:] > lo + 1e-9 * (hi - lo)) & (breaks[:-1] < hi - 1e-9 * (hi - lo))
        spans = np.diff(breaks)[inside]
        spans = spans[spans > 1e-9 * (hi - lo)]
        if len(spans):
            count = max(count, SPAN_STATIONS * math.ceil((hi - lo) / spans.min() - 1e-6) + 1)
    return count


def fine_combs(shape, size, count):
    """`classa.face_metrics` of each face at its own `stations` (None where no comb can be read)."""
    faces, _, _ = classa._topology(shape)
    if len(faces) != count:
        raise ValueError(f"{len(faces)} faces read against {count} graded")
    out = []
    for face in faces:
        panel = classa._CombFace(face)
        out.append(next(iter(classa.face_metrics(None, stations(panel), size, {"faces": [panel], "size": size})), None))
    return out


def grade(path, open_edges=0):
    shape = read_step(str(path))
    try:
        report = classa.check(shape, detail=True)
    except ValueError:                                        # a thin strip across its own parameters misses the coarse grid
        report = classa.check(shape, detail=True, grid=5 * COARSE)
    creases = set(report["creases"])
    edges = [row for row in report["edges"] if row["edge"] not in creases]
    limit = classa.thresholds("A+", report["size"])
    smooth = sum(row["G1"] <= limit["G1"] and row["stripeKink"] <= limit["kink"] and row["stripeJump"] <= 1 for row in report["edges"])
    peaks = {key: max((row[key] for row in edges), default=None) for key in METRICS}
    # Keep what the coarse comb found: this reading may only add faces.
    readings = list(zip(report["faceMetrics"], fine_combs(shape, report["size"], report["counts"]["faces"])))
    wavy = [i for i, pair in enumerate(readings) if any(f["wiggle"] for f in pair if f)]
    counts = {**report["counts"], "wiggleFaces": len(wavy), "openDeclared": open_edges, "smooth": smooth}
    counts["fail"] = {**counts["fail"], "wiggle": len(wavy), "open": abs(counts["openEdges"] - open_edges)}
    ok = not wavy and counts["openEdges"] == open_edges
    return {"class": report["class"] if ok else "none", "counts": counts, "wavy": wavy, **peaks,
            "extrema": [max(f["extrema"] for f in pair if f) for pair in readings]}


def evaluate(case):
    spec = json.loads(case.read_text(encoding="utf-8"))
    open_edges = spec.pop("openEdges", 0)
    if spec.keys() == {"step"}:
        return grade(case.parent / spec["step"], open_edges)
    if spec.keys() == {"pod"} and spec["pod"] in ("G1", "G2"):
        from examples.freeform import pod

        with TemporaryDirectory() as folder:
            path = Path(folder) / "pod.step"
            solid, _, _ = pod.build(spec["pod"])
            surfacing.write_step(solid, str(path))
            return grade(path, open_edges)
    raise ValueError(f"Unknown surface case: {case}")


def view_results(names):
    """Bodies from side and top pictures, then with the front one as well."""
    from ...viewfit import body_from_views
    from .views import form, pictures

    with TemporaryDirectory() as folder:
        for name in names:
            mesh = form(name)
            drawn = pictures(mesh)
            for tag, front in (("2", None), ("3", drawn["front"])):
                path = str(Path(folder) / f"{name}{tag}.step")
                body_from_views(drawn["side"], drawn["top"], path, length=mesh.extents[2], front=front)
                yield f"views-{name}-{tag}", grade(path)


def results(case):
    if case.stem == "views":
        yield from view_results(json.loads(case.read_text(encoding="utf-8"))["forms"])
        return
    if case.stem not in ("curves", "blends"):
        yield case.stem, evaluate(case)
        return
    build = import_module(f".{case.stem}", __package__).build
    spec = json.loads(case.read_text(encoding="utf-8"))
    open_edges = spec.pop("openEdges", 0)
    with TemporaryDirectory() as folder:
        for name, made in build(**spec):
            path = str(Path(folder) / f"{name}.step")
            surfacing.write_step(surfacing.sew(made) if isinstance(made, list) else made, path)
            yield f"{case.stem}-{name}", grade(path, open_edges)


def main():
    cases = sorted(CASES.glob("*.json"))
    if not cases:
        raise ValueError(f"No surface cases in {CASES}")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", choices=[case.stem for case in cases])
    selected = parser.parse_args().case
    print("case class graded/shared smooth open/declared wavyFaces extrema/face G0(mm) G1(deg) G2(1/mm) G2rel kink(deg) jump(stripes)")
    for case in cases:
        if selected and case.stem != selected:
            continue
        for name, result in results(case):
            counts = result["counts"]
            print(name, result["class"], f"{counts['graded']}/{counts['edges']}", counts["smooth"],
                  f"{counts['openEdges']}/{counts['openDeclared']}", counts["wiggleFaces"], ",".join(map(str, result["extrema"])),
                  *("-" if result[k] is None else f"{result[k]:.6g}" for k in METRICS), flush=True)


if __name__ == "__main__":
    main()
