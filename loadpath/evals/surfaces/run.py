"""Grade loadpath outputs after STEP exchange, with no design reference.

From the checkout with the surface extra, run python -m loadpath.evals.surfaces.run.
Each cases/*.json names a STEP relative to that file ({"step": "part.step"})
or builds the freeform example ({"pod": "G2"}). The filename stem is the id.
A poor grade is a result. Missing geometry or an unreadable grade is an error.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ... import classa, surfacing

CASES = Path(__file__).with_name("cases")
METRICS = ("G0", "G1", "G2", "G2rel", "stripeKink", "stripeJump")


def grade(path):
    report = classa.check_file(str(path), detail=True)
    creases = set(report["creases"])
    edges = [row for row in report["edges"] if row["edge"] not in creases]
    peaks = {key: max((row[key] for row in edges), default=None) for key in METRICS}
    return {"class": report["class"], "counts": report["counts"], **peaks,
            "extrema": [f["extrema"] for f in report["faceMetrics"]]}


def evaluate(case):
    spec = json.loads(case.read_text(encoding="utf-8"))
    if spec.keys() == {"step"}:
        return grade(case.parent / spec["step"])
    if spec.keys() == {"pod"} and spec["pod"] in ("G1", "G2"):
        from examples.freeform import pod

        with TemporaryDirectory() as folder:
            path = Path(folder) / "pod.step"
            solid, _, _ = pod.build(spec["pod"])
            surfacing.write_step(solid, str(path))
            return grade(path)
    raise ValueError(f"Unknown surface case: {case}")


def results(case):
    if case.stem != "curves":
        yield case.stem, evaluate(case)
        return
    from .curves import build

    with TemporaryDirectory() as folder:
        for name, faces in build(**json.loads(case.read_text(encoding="utf-8"))):
            path = str(Path(folder) / f"{name}.step")
            surfacing.write_step(surfacing.sew(faces), path)
            yield f"curves-{name}", grade(path)


def main():
    cases = sorted(CASES.glob("*.json"))
    if not cases:
        raise ValueError(f"No surface cases in {CASES}")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", choices=[case.stem for case in cases])
    selected = parser.parse_args().case
    print("case class graded/shared open wiggleFaces extrema/face G0(mm) G1(deg) G2(1/mm) G2rel kink(deg) jump(stripes)")
    for case in cases:
        if selected and case.stem != selected:
            continue
        for name, result in results(case):
            counts = result["counts"]
            print(name, result["class"], f"{counts['graded']}/{counts['edges']}",
                  counts["openEdges"], counts["wiggleFaces"], ",".join(map(str, result["extrema"])),
                  *("-" if result[k] is None else f"{result[k]:.6g}" for k in METRICS), flush=True)


if __name__ == "__main__":
    main()
