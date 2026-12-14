"""Compare curvature variation with the added reflection term on six Carrera faces.

OPENBLAS_NUM_THREADS=1 python bench/porsche_highlight.py porsche.glb --output nets.npz

Use the pinned GLB and unchanged paint and glass windows of the two
Porsche benchmarks. The plates share samples, control layouts, soft source
band, optimizer and quadrature. Only the fitted energy differs. The
baseline uses fairfit's exact graph residual, without a closed cage.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from loadpath import classa, highlight
from loadpath.benchmarks.porsche import panels as glass, _median_ms
from porsche import panels as paint


def six(path):
    yield from paint(path)
    for name, points in glass(path, n=65).items():
        if name in ("windshield", "rear_glass"):
            # Return the glass from Z up to the scene's Y up, increasing Z.
            yield name, points[:, ::-1, [0, 2, 1]] * [1, 1, -1]


def benchmark(path, output, band=.5):
    nets, rows = {}, {}
    for name, X in six(path):
        axis = 0 if name.startswith("door") else 1
        lengths = np.ptp(X[:, :, [1-axis, 2]], axis=(0, 1))
        t = np.linspace(0, 1, len(X))[1::2]
        poles = (12, 12)
        B = highlight._matrix(poles, lengths, (t, t))
        for mode in ("fairfit", "highlight"):
            f, ms = _median_ms(lambda: highlight.fit(X[::2, ::2], axis, band, poles=poles, energy=mode))
            key = name + "_" + mode
            nets[key] = f.poles
            miss = np.linalg.norm(f(t, t) - X[1::2, 1::2], axis=2)
            jet = B @ f.poles[:, :, axis].ravel()
            # Mean squared relative change in stripe frequency and
            # direction, summed over the two stripe fields, per mm².
            field = np.mean(np.sum(highlight._residual(jet, np.linalg.norm(lengths))**2, axis=1))
            report = classa.check(f, grid=65, detail=True)
            rows[key] = dict(fit=f.fit, medianMs=ms, fieldVariation=float(field),
                             testRms=float(np.mean(miss**2)**.5), testMax=float(miss.max()),
                             outsideBand=int((miss > band).sum()), grade=report["class"],
                             cvEnergy=report["faceMetrics"][0]["cvEnergy"])
            print(key, rows[key])
    np.savez(output, **nets)
    Path(output).with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb")
    parser.add_argument("--output", type=Path, default=Path("highlight.npz"))
    parser.add_argument("--band", type=float, default=.5)
    args = parser.parse_args()
    benchmark(args.glb, args.output, args.band)
