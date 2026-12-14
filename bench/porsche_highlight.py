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

from loadpath import classa, fairfit, highlight, step, surfacing
from loadpath.benchmarks.porsche import panels as glass, _median_ms
from porsche import panels as paint


def six(path):
    yield from paint(path)
    for name, points in glass(path, n=65).items():
        if name in ("windshield", "rear_glass"):
            # Return the glass from Z up to the scene's Y up, increasing Z.
            yield name, points[:, ::-1, [0, 2, 1]] * [1, 1, -1]


def _rotations(jet, diagonal):
    """Check the angular integral by independent 1° midpoint summation.

    Project the Hessian onto the gradient (spacing) and its perpendicular
    (turning). At stationary points these are undefined, so include the
    unsplit energy there in the total only. Keep the two-light scale.
    """
    _, grad, hess = highlight.field(jet)
    scores = []
    for angle in np.deg2rad(np.arange(180) + .5):
        light = np.array([np.cos(angle), np.sin(angle)])
        g = light @ grad
        H = light @ hess.reshape(-1, 2, 4)
        norm = np.linalg.norm(g, axis=1, keepdims=True)
        n = np.divide(g, norm, out=np.zeros_like(g), where=norm > 0)
        H /= np.hypot(norm, 1/diagonal)
        T = H.reshape(-1, 2, 2)
        normal = np.einsum("ni,nij->nj", n, T)
        tangent = np.einsum("ni,nij->nj", n[:, ::-1] * [1, -1], T)
        scores.append([2*np.sum(A**2)/len(g) for A in (H, tangent, normal)])
    mean, turn, spacing = np.mean(scores, axis=0)
    return dict(rotatedMean=mean, rotatedTurn=turn, rotatedSpacing=spacing,
                rotatedWorst=max(row[0] for row in scores))


def benchmark(path, output, band=.5, step_dir=None):
    if step_dir is not None:
        step_dir.mkdir(parents=True, exist_ok=True)
    nets, rows = {}, {}
    for name, X in six(path):
        axis = 0 if name.startswith("door") else 1
        lengths = np.ptp(X[:, :, [1-axis, 2]], axis=(0, 1))
        t = np.linspace(0, 1, len(X))[1::2]
        poles = (12, 12)
        B = highlight._matrix(poles, lengths, (t, t))
        for mode in ("fairfit", "highlight", "isotropic"):
            f, ms = _median_ms(lambda: highlight.fit(X[::2, ::2], axis, band, poles=poles, energy=mode))
            key = name + "_" + mode
            nets[key] = f.poles
            miss = np.linalg.norm(f(t, t) - X[1::2, 1::2], axis=2)
            jet = B @ f.poles[:, :, axis].ravel()
            checked = f
            if step_dir is not None:
                saved = surfacing.write_step(f, step_dir/(key + ".step"), full_precision=True)
                shape = step.read_step(saved)
                if not step.shape_valid(shape):
                    raise ValueError(f"invalid STEP for {key}")
                checked, = classa._topology(shape)[0]
                D = classa._face_eval(checked).grid_derivs(t, t)
                miss = np.linalg.norm(D[0, 0] - X[1::2, 1::2].reshape(-1, 3), axis=1)
                jet = np.column_stack([D[i, j][:, axis] / lengths[0]**i / lengths[1]**j
                                       for i, j in fairfit._DERIVS])
            # Mean squared relative change in stripe frequency and
            # direction, summed over the two stripe fields, per mm².
            field = np.mean(np.sum(highlight._residual(jet, np.linalg.norm(lengths))**2, axis=1))
            report = classa.check(checked, grid=65, detail=True)
            rows[key] = dict(fit=f.fit, stepReadback=step_dir is not None,
                             **_rotations(jet, np.linalg.norm(lengths)), medianMs=ms, fieldVariation=float(field),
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
    parser.add_argument("--step-dir", type=Path, help="export and score reopened STEP faces")
    args = parser.parse_args()
    benchmark(args.glb, args.output, args.band, args.step_dir)
