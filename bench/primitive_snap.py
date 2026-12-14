"""Measure primitive replacements on the generated remote and four paint windows.

OPENBLAS_NUM_THREADS=1 python bench/primitive_snap.py porsche.glb output-directory
Use the same pinned asset and fitting points as bench/porsche.py --compare-peaks.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from loadpath import classa, panel, primitivefit, surfacing as S
from loadpath.benchmarks import generated


def remote_grid():
    mesh, info = generated.generate("remote", seed=0, pitch=.5)
    xy = panel._grid(np.linspace(-60, 60, 33), np.linspace(-15, 15, 33))
    grid = np.column_stack((xy, panel._heights(mesh, xy))).reshape(33, 33, 3)
    return grid, info


def remote_split(grid, budget, folder):
    """Snap one half of the remote top and repair the adjacent half.

    The join is internal to the top. Its sharp outer perimeter stays
    outside this window. The opposite jet of the neighbour remains fixed.
    """
    from loadpath import primitiveblend, step, surfaceedit, surfacequality

    _, rows = S.fit_panel_grid(grid, budget, poles=(8, 10), u_seams=[16])
    left, right = rows[0][0], rows[1][0]
    fixed, report = primitivefit.snap_panel(left)
    if report["kind"] != "plane":
        raise ValueError("expected a planar candidate for the remote top")
    report["beforeRepair"] = surfaceedit._measure_pair(fixed, 'u1', right, 'u0')
    times = []
    for _ in range(7):
        start = perf_counter()
        repaired = primitiveblend.reblend(fixed, right)
        times.append((perf_counter() - start)*1000)
    report["blendMedianMs"] = float(np.median(times))
    report["neighbourMovementBound"] = repaired.fit["movementBound"]
    shape = S.sew([fixed.face(), repaired.face()])
    path = S.write_step(shape, folder / "remote-split.step")
    report["readback"] = surfacequality.edge_continuity(step.read_step(path))[1]
    report["readbackGrade"] = classa.check_file(path, grid=65, samples=36)["class"]
    return report


def cases(path, grid, budget):
    from porsche import panels

    yield "remote", S.fit_panel(grid, budget, (10, 10), degree=5)
    for name, points, extra, _ in panels(path, compare_peaks=True):
        grid = points[::2, ::2]
        budget = S.fit_surface(grid).fit["rmsDeviation"]
        yield name, S.fit_panel(grid, budget, (16, 16), degree=5, max_deviation=.5,
                                peak_method="fair", peak_samples=extra)


def measure(path, folder):
    folder.mkdir(parents=True, exist_ok=True)
    grid, info = remote_grid()
    results = {"remoteSplit": remote_split(grid, info["lumps"], folder)}
    for name, source in cases(path, grid, info["lumps"]):
        times = []
        for _ in range(7):
            start = perf_counter()
            target, report = primitivefit.snap_panel(source, tolerance=.5)
            times.append((perf_counter() - start)*1000)
        report["medianMs"] = float(np.median(times))
        if name == "remote":
            report["truthRms"] = [float(np.mean(generated.remote_sdf(f.grid(65, 65)[2].reshape(-1, 3))**2)**.5)
                                  for f in (source, target)]
        step = S.write_step(target.face(), folder / (name + ".step"))
        report["readbackGrade"] = classa.check_file(step, grid=65)["class"]
        results[name] = report
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report = json.dumps(measure(args.glb, args.folder), indent=2)
    (args.folder / "primitive-snap.json").write_text(report + "\n")
    print(report)
