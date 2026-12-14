"""Small CPU probe of a learned control net for generated mouse, bottle and remote meshes.

    python -m loadpath.benchmarks.control_prior --out prior

Assume the family and canonical axes are known. The net spans the whole
closed body. Each family has a fixed Catmull-Clark topology with consistent
vertex indexing. Training labels are least-squares control nets fitted to
separate clean meshes. Only the noisy mesh enters predict(). Check both
directions against unseen clean triangles, including an undeformed case.
This tests interpolation within three synthetic families, not new products.
"""
import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from .. import fairfit, subd
from . import generated


# Long axis, then quad counts along X, Y, Z. Fixed before fitting so the
# direct fit, mean net and regression have the same representation budget.
_LAYOUTS = {"mouse": (0, (8, 6, 4)), "bottle": (2, (4, 4, 14)), "remote": (0, (12, 4, 2))}


def _direct(mesh, cells):
    """Box layout as in test_fairfit, seeded at nearest mesh vertices."""
    from scipy.spatial import cKDTree

    grid = np.moveaxis(np.indices(np.add(cells, 1)), 0, -1)
    boundary = ((grid == 0) | (grid == cells)).any(3)
    idx = np.full(boundary.shape, -1)
    idx[boundary] = np.arange(boundary.sum())
    faces = []
    for i in range(3):
        sides = idx.transpose(i, (i + 1) % 3, (i + 2) % 3)
        for side in (0, -1):
            a = sides[side]
            q = np.stack((a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]), -1)
            faces.append(q.reshape(-1, 4) if side else q.reshape(-1, 4)[:, ::-1])
    box = mesh.bounds[0] + mesh.extents * (grid[boundary] / cells)
    ids = cKDTree(mesh.vertices).query(box)[1]
    cage = subd.Cage(mesh.vertices[ids], np.vstack(faces))
    return subd.fit_cage(cage, mesh, level=2, iterations=6)[0]


def _features(vertices, axis):
    """Robust bounds and two transverse ranges in eight axial bands.

    Quantiles discard isolated extreme vertices. This assumes the roughly
    uniform sampling of marching cubes, with at least one vertex per band.
    """
    lo, hi = np.quantile(vertices, [.005, .995], axis=0)
    span = hi - lo
    if np.any(span <= 0):
        raise ValueError("expected a three-dimensional mesh")
    unit = (vertices - lo) / span
    bands = np.clip((8 * unit[:, axis]).astype(int), 0, 7)
    cross = np.delete(unit, axis, axis=1)
    if len(np.unique(bands)) != 8:
        raise ValueError("expected mesh vertices in every longitudinal band")
    x = np.array([np.quantile(cross[bands == i], [.02, .98], axis=0) for i in range(8)])
    return x.ravel(), lo, span


def _ridge(X, Y):
    """Fit all control coordinates at once. Choose shrinkage by analytic
    leave-one-out error on training shapes only. Include the mean net."""
    x, y = X.mean(0), Y.mean(0)
    U, s, V = np.linalg.svd(X - x, full_matrices=False)
    target = (Y - y).reshape(len(X), -1)
    T = U.T @ target
    best = np.mean((target / (1 - 1 / len(X)))**2)
    slope = np.zeros((X.shape[1], target.shape[1]))
    # The positive singular values give a range of observed feature scales.
    for penalty in s[s > s[0] * np.finfo(float).eps * max(X.shape)]**2:
        gain = s / (s**2 + penalty)
        shrink = gain * s
        residual = target - (U * shrink) @ T
        leverage = 1 / len(X) + (U**2) @ shrink
        if leverage.max() >= 1:
            continue
        loss = np.mean((residual / (1 - leverage[:, None]))**2)
        if loss < best:
            best, slope = loss, (V.T * gain) @ T
    return dict(center=x, mean=y, slope=slope)


def predict(mesh, model, *, mean_only=False):
    """Return a closed control net from one aligned mesh and a saved model."""
    x, lo, scale = _features(np.asarray(mesh.vertices), int(model["axis"]))
    net = model["mean"]
    if not mean_only:
        net = net + ((x - model["center"]) @ model["slope"]).reshape(net.shape)
    return subd.Cage(lo + net * scale, model["quads"])


def _example(name, field, pitch, seed, canonical=False):
    """Vary length, width, height, taper and barrel on paired mesh vertices.
    Vary geometry and generator noise independently with separate streams."""
    from numpy.random import SeedSequence, default_rng

    a, b = SeedSequence(seed).spawn(2)
    noisy, clean, _ = generated.degrade(*field, pitch, level="typical", seed=a)
    if not canonical:
        rng = default_rng(b)
        scale = rng.uniform(.9, 1.1, 3)
        taper, barrel = rng.uniform(-.12, .12, 2)
        axis = _LAYOUTS[name][0]
        low, high = np.asarray(generated.FORMS[name]["bounds"])
        mid = (low + high) / 2
        for mesh in (noisy, clean):
            v = np.asarray(mesh.vertices) - mid
            t = 2 * v[:, axis] / (high[axis] - low[axis])
            v[:, np.arange(3) != axis] *= (1 + taper*t + barrel*(1 - t*t))[:, None]
            mesh.vertices = mid + v * scale
    return noisy, clean


def _score(mesh, clean):
    import trimesh

    def distances(a, b):
        p = trimesh.sample.sample_surface(a, 4096, seed=7)[0]
        q, _ = subd._closest(b, p, subd._edge_for(b))
        return np.linalg.norm(q - p, axis=1)

    d = np.r_[distances(mesh, clean), distances(clean, mesh)]
    return dict(rmsMm=float(np.sqrt(np.mean(d*d))), p99Mm=float(np.percentile(d, 99)))


def benchmark(name, out, pitch=1.25):
    axis, cells = _LAYOUTS[name]
    start = process_time()
    field = generated._field(name, pitch)
    X, Y = [], []
    for seed in range(12):
        noisy, clean = _example(name, field, pitch, seed)
        net = _direct(clean, cells)
        x, lo, scale = _features(np.asarray(noisy.vertices), axis)
        X.append(x)
        Y.append((net.V - lo) / scale)
    train = process_time()
    model = dict(_ridge(np.array(X), np.array(Y)), axis=axis, quads=net.Q)
    fitted = process_time()
    np.savez(out / f"{name}-model.npz", **model)
    rows = []
    for seed in range(12, 16):
        canonical = seed == 12
        noisy, clean = _example(name, field, pitch, seed, canonical)
        row = dict(seed=seed, canonical=canonical, input=_score(noisy, clean))
        for method, fit in (("direct", lambda: _direct(noisy, cells)),
                            ("mean", lambda: predict(noisy, model, mean_only=True)),
                            ("learned", lambda: predict(noisy, model))):
            before = process_time()
            cage = fit()
            elapsed = process_time() - before
            H = subd.Hierarchy(cage, level=3)
            row[method] = dict(_score(fairfit.limit_mesh(H), clean), cpuMs=elapsed * 1000,
                               folds=len(subd._folds(H, cage.V)))
            if method == "learned" and canonical:
                np.savez(out / f"{name}-prediction.npz", vertices=cage.V, quads=cage.Q)
        rows.append(row)
    return dict(form=name, pitchMm=pitch, level="typical", trainingSeeds=list(range(12)),
                controls=net.n, parameters=sum(model[k].size for k in ("center", "mean", "slope")),
                preparationCpuS=train-start, regressionCpuS=fitted-train, tests=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for name in _LAYOUTS:
        result = benchmark(name, args.out)
        print(json.dumps(result, allow_nan=False), flush=True)
        results.append(result)
    (args.out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
