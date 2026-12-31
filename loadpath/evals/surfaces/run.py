"""Grade loadpath outputs after STEP exchange, with no design reference.

From the checkout with the surface extra, run python -m loadpath.evals.surfaces.run.
Each cases/*.json names a STEP relative to that file ({"step": "part.step"})
or builds the freeform example ({"pod": "G2"}). The filename stem is the id.
A poor grade is a result. Missing geometry or an unreadable grade is an error.

"smooth" counts the shared edges within 0.05 degrees and under one stripe of kink or jump,
out of all of them: a crease is not smooth, whether or not it was meant.

Faces that do not meet share no edge, so there is nothing to grade and a
cracked sheet reads A+. A case therefore says how many open edges its design
has ({"step": ..., "openEdges": 6}, default 0, a closed solid). Any other
count is class none.
"""
import argparse
import json
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from ... import classa, surfacing

CASES = Path(__file__).with_name("cases")
METRICS = ("G0", "G1", "G2", "G2rel", "stripeKink", "stripeJump")


def grade(path, open_edges=0):
    report = classa.check_file(str(path), detail=True)
    creases = set(report["creases"])
    edges = [row for row in report["edges"] if row["edge"] not in creases]
    limit = classa.thresholds("A+", report["size"])
    smooth = sum(row["G1"] <= limit["G1"] and row["stripeKink"] <= limit["kink"] and row["stripeJump"] <= 1 for row in report["edges"])
    peaks = {key: max((row[key] for row in edges), default=None) for key in METRICS}
    counts = {**report["counts"], "openDeclared": open_edges, "smooth": smooth}
    counts["fail"] = {**counts["fail"], "open": abs(counts["openEdges"] - open_edges)}
    return {"class": "none" if counts["fail"]["open"] else report["class"], "counts": counts, "wavy": [i for i, f in enumerate(report["faceMetrics"]) if f["wiggle"]], **peaks,
            "extrema": [f["extrema"] for f in report["faceMetrics"]],
            "bump": [round(f["bump"]["deg"], 2) for f in report["faceMetrics"]]}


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


def view_results(names, inked=()):
    """Bodies from side and top pictures, then with the front one as well, and from line drawings."""
    from ...viewfit import body_from_views
    from .views import drawing, form, pictures

    with TemporaryDirectory() as folder:
        for name in names:
            mesh = form(name)
            drawn = pictures(mesh)
            for tag, front in (("2", None), ("3", drawn["front"])):
                path = str(Path(folder) / f"{name}{tag}.step")
                body_from_views(drawn["side"], drawn["top"], path, length=mesh.extents[2], front=front)
                yield f"views-{name}-{tag}", grade(path)
        for name in inked:
            drawn, path = drawing(name), str(Path(folder) / f"{name}.step")
            body_from_views(drawn["side"], drawn["top"], path, length=120., front=drawn["front"])
            yield f"views-{name}-ink", grade(path)


def results(case):
    if case.stem == "views":
        yield from view_results(**{"names" if k == "forms" else k: v for k, v in json.loads(case.read_text(encoding="utf-8")).items()})
        return
    if case.stem == "skins":
        from .skins import build as skins

        for name, path in skins(**json.loads(case.read_text(encoding="utf-8"))):
            yield f"skins-{name}", grade(path)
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
    print("case class graded/shared smooth open/declared wavyFaces/faces extrema/face bump(deg)/face G0(mm) G1(deg) G2(1/mm) G2rel kink(deg) jump(stripes)")
    for case in cases:
        if selected and case.stem != selected:
            continue
        for name, result in results(case):
            counts = result["counts"]
            print(name, result["class"], f"{counts['graded']}/{counts['edges']}", counts["smooth"],
                  f"{counts['openEdges']}/{counts['openDeclared']}", f"{counts['wiggleFaces']}/{counts['faces']}", ",".join(map(str, result["extrema"])),
                  ",".join(map(str, result["bump"])),
                  *("-" if result[k] is None else f"{result[k]:.6g}" for k in METRICS), flush=True)


if __name__ == "__main__":
    main()
