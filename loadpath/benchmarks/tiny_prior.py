"""CPU-only scope experiment for sparse net prediction from a noisy mesh.

Run OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.tiny_prior [--out DIR].
Check on generated mouse, bottle and remote against clean SDF roots at
unseen cell centres. Each input uses a known visible window in the part
frame. No segmentation, seam prediction or assembly is attempted. Patches
overlap, so the independent units are shapes and noise seeds, not patches.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .. import panel, surfacing
from . import generated


# World axes in local u, v, height order. Each window stays inside the
# silhouette, including the narrow neck viewed from +Y on the bottle.
_WINDOWS = {
    "mouse": ((0, 1, 2), (-32., -12.), (8, 3)),
    "bottle": ((0, 2, 1), (-8., 8.), (2, 16)),
    "remote": ((0, 1, 2), (-64., -16.), (16, 4)),
}
_SPAN = 16.  # mm, comparable with the synthetic 12 mm ripple wavelength
_N = 11
_T = np.linspace(0., 1., _N)


def _basis(t):
    b = surfacing.basis(4, 3, False, t)
    return np.kron(b, b)


def _truth(name, xy):
    """Find the outer crossing along the visible axis by bisection."""
    axes = _WINDOWS[name][0]
    order = np.argsort(axes)
    f = generated.FORMS[name]
    lo = np.full(len(xy), 0. if name == "bottle" else 8.)
    hi = np.full(len(xy), float(f["bounds"][1][axes[2]]))

    def inside(z):
        return f["sdf"](np.column_stack((xy, z))[:, order]) < 0.

    if not inside(lo).all() or inside(hi).any():
        raise ValueError("clean window does not bracket a visible surface")
    for _ in range(40):
        mid = .5 * (lo + hi)
        mask = inside(mid)
        lo, hi = np.where(mask, mid, lo), np.where(mask, hi, mid)
    return .5 * (lo + hi)


def _example(name, seeds):
    axes, origin, count = _WINDOWS[name]
    half = (_N - 1) // 2
    x, y = [o + np.arange(n*half + 1) * (_SPAN / (_N-1)) for o, n in zip(origin, count)]
    xy = panel._grid(x, y)
    starts = np.indices((count[0]-1, count[1]-1)).reshape(2, -1).T * half
    offsets = np.indices((_N, _N)).reshape(2, -1).T
    i, j = (starts[:, None] + offsets).transpose(2, 0, 1)
    ids = i * len(y) + j
    # Evaluate between samples on both axes; never wrap to the next row.
    corners = xy[ids.reshape(-1, _N, _N)]
    centres = .5 * (corners[:, :-1, :-1] + corners[:, 1:, 1:])
    clean = _truth(name, xy)[ids]
    test = _truth(name, centres.reshape(-1, 2)).reshape(len(ids), -1)
    observed = []
    for seed in seeds:
        mesh, _ = generated.generate(name, level="typical", pitch=1., seed=seed)
        mesh.vertices = np.asarray(mesh.vertices)[:, axes]
        observed.append(panel._heights(mesh, xy)[ids])
    return np.stack(observed), clean, test, xy[ids[:, 0]]


def _train(observed, clean):
    """Ridge regression from a detrended height map to 16 height poles.

    Keep affine maps exact by construction. Scale the regularizer by the
    per-sample noise variance across training replicas, as for independent
    input noise. The simulator itself also contains correlated noise.
    """
    B = _basis(_T)
    plane = np.column_stack((np.ones(_N**2), panel._grid(_T, _T)))
    remove = np.eye(len(B)) - plane @ np.linalg.pinv(plane)
    least = np.linalg.pinv(B).T
    features = observed @ remove
    x = features.reshape(-1, len(B))
    y = np.broadcast_to(clean @ remove @ least, (*observed.shape[:2], 16)).reshape(-1, 16)
    penalty = len(x) * np.var(features, axis=0, ddof=1).mean()
    weights = np.linalg.solve(x.T @ x + penalty * np.eye(len(B)), x.T @ y)
    return least + remove @ (weights - least)


def _nets(name, starts, poles):
    knots = np.linspace(0., _SPAN, 4)
    uv = panel._grid(knots, knots)
    xyz = np.concatenate((starts[:, None] + uv, poles[..., None]), axis=-1)
    return xyz[..., np.argsort(_WINDOWS[name][0])].reshape(-1, 4, 4, 3)


def run(out=None):
    start = perf_counter()
    train, test = range(6), range(6, 9)
    data = {name: _example(name, [*train, *test]) for name in _WINDOWS}
    prepared = perf_counter()

    def fit(names):
        samples = np.concatenate([data[n][0][:len(train)] for n in names], axis=1)
        labels = np.concatenate([data[n][1] for n in names])
        return _train(samples, labels)

    model = fit(data)
    trained = perf_counter()
    result = dict(trainSeeds=list(train), testSeeds=list(test), pitchMM=1., spanMM=_SPAN,
                  noise="typical", coefficients=model.size,
                  prepSeconds=prepared-start, trainSeconds=trained-prepared, forms={})
    B = _basis(_T)
    centres = _basis(.5 * (_T[:-1] + _T[1:]))
    least = np.linalg.pinv(B).T
    # A low-order smoother checks whether learning beats merely suppressing
    # all cubic detail. Read its quadratic graph on the same bicubic net.
    u, v = panel._grid(_T, _T).T
    terms = np.column_stack((np.ones_like(u), u, v, u*u, u*v, v*v))
    quadratic = np.linalg.pinv(terms).T @ (terms.T @ least)
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "weights.npy", model)
    for name, (observed, clean, truth, starts) in data.items():
        X = observed[len(train):]
        other = fit([n for n in data if n != name])
        metrics = {}
        for label, poles in (("leastSquares", X @ least), ("quadratic", X @ quadratic),
                             ("prior", X @ model),
                             ("unseenForm", X @ other), ("cleanFit", clean @ least)):
            errors = poles @ centres.T - truth
            metrics[label] = dict(rmsMM=float(np.sqrt(np.mean(errors**2))),
                                  p99MM=float(np.percentile(abs(errors), 99)))
        result["forms"][name] = dict(patchesPerMesh=len(clean), **metrics)
        if out is not None:
            np.save(out / f"{name}_seed{test.start}.npy", _nets(name, starts, X[0] @ model))
    result["seconds"] = perf_counter() - start
    if out is not None:
        (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out")
    print(json.dumps(run(parser.parse_args().out), indent=2))
