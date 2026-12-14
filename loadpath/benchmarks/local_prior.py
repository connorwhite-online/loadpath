"""Pilot learned prior on generated mouse, bottle and remote mesh patches.

    python -m loadpath.benchmarks.local_prior out

In nets.npz, mouse_weights was trained on the bottle and remote only.
Use predict_mesh(mesh, weights) on a new mesh in millimetres.

Learn a linear map from non-affine modes of a noisy height scan to the
correction of a bicubic Bezier net. No class, axis or estimated symmetry
labels enter inference. Each fold excludes an entire product and the
test noise seeds. The three shapes are far too few to establish transfer.
Each target is a visible square patch. Error is measured along test rays
to the clean mesh and between analytic and clean facet normals, on the
same staggered grid. Sites can overlap. There is no topology or joining
model and little coverage of sharp details. Use the raytrace extra.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np

from . import generated
from .. import surfacing


# Two typical noise wavelengths per patch, six intervals per wavelength.
WIDTH = 2 * generated.LEVELS["typical"]["wavelength"]
GRID = np.linspace(0., 1., 13)
CHECK = (GRID[1:] + GRID[:-1]) / 2
FORMS = ("mouse", "bottle", "remote")
TRAIN = (0, 1, 2, 3)
TEST = (4, 5)
SITES = 64


def _basis(degree, samples):
    return surfacing.basis(degree + 1, degree, False, samples)


# Keep the constant and linear terms out of the input to the learned
# correction. Orthogonal polynomials put each mode in the same L2 metric.
_Q = np.linalg.qr(np.vander(GRID, 4, increasing=True))[0]
_TO_POLES = np.linalg.lstsq(_basis(3, GRID), _Q, rcond=None)[0]
_ORDER = np.indices((4, 4)).sum(0)
_NONAFFINE = _ORDER >= 2


def _modes(z):
    return _Q.T @ z @ _Q


def train(noisy, clean):
    """Fit 13 x 16 weights by least squares, augmenting square symmetries."""
    def augment(z):
        turns = np.concatenate([np.rot90(z, k, axes=(1, 2)) for k in range(4)])
        return _modes(np.concatenate([turns, turns[:, ::-1]]))

    if noisy.shape != clean.shape or noisy.ndim != 3 or not len(noisy) or noisy.shape[1:] != (len(GRID),)*2:
        raise ValueError("expected paired batches of 13 by 13 scans")
    x = augment(noisy)
    y = augment(clean) - x
    return np.linalg.lstsq(x[:, _NONAFFINE], y.reshape(len(y), 16), rcond=None)[0]


def predict(heights, weights):
    """From (..., 13, 13) ray heights to (..., 4, 4, 3) local XYZ poles in mm."""
    x = _modes(heights)
    correction = (x[..., _NONAFFINE] @ weights).reshape(x.shape)
    z = _TO_POLES @ (x + correction) @ _TO_POLES.T
    u = WIDTH * np.linspace(-.5, .5, 4)
    return np.stack(np.broadcast_arrays(u[:, None], u[None, :], z), axis=-1)


def _frames(mesh, seed):
    import trimesh

    points, ids = trimesh.sample.sample_surface(mesh, SITES, seed=seed)
    n = mesh.face_normals[ids]
    x = np.cross(np.eye(3)[np.argmin(np.abs(n), axis=1)], n)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return points, np.stack([x, np.cross(n, x), n], axis=1)


def _rays(mesh, sites, frames, samples, normals=False):
    xy = WIDTH * (samples - .5)
    offsets = np.stack(np.meshgrid(xy, xy, indexing="ij"), axis=-1)
    origins = sites[:, None, None] + np.einsum("ijk,nkl->nijl", offsets, frames[:, :2])
    directions = np.broadcast_to(frames[:, None, None, 2], origins.shape).reshape(-1, 3)
    origins = origins.reshape(-1, 3)
    hits, ids, triangles = mesh.ray.intersects_location(origins + directions * mesh.scale, -directions,
                                                         multiple_hits=False)
    heights = np.full(len(directions), np.nan)
    heights[ids] = np.sum((hits - origins[ids]) * directions[ids], axis=1)
    h = heights.reshape(len(sites), len(samples), len(samples))
    if not normals:
        return h, None
    n = np.full_like(directions, np.nan)
    n[ids] = mesh.face_normals[triangles]
    return h, np.einsum("nijk,nlk->nijl", n.reshape(*h.shape, 3), frames)


class _Batch(NamedTuple):
    scan: np.ndarray
    truth: np.ndarray
    sites: np.ndarray
    frames: np.ndarray
    visible: int
    measured: tuple | None


def _scans(mesh, seed):
    # Choose the charts solely on the input mesh. Keep full, visible height
    # grids with no steeper than 1:1 slopes along either scan direction.
    sites, frames = _frames(mesh, seed)
    z, _ = _rays(mesh, sites, frames, GRID)
    keep = np.isfinite(z).all((1, 2))
    keep &= np.isclose(z[:, len(GRID) // 2, len(GRID) // 2], 0.)
    for axis in (1, 2):
        keep &= np.abs(np.diff(z, axis=axis)).max((1, 2)) <= WIDTH / (len(GRID) - 1)
    if not keep.any():
        raise ValueError("no visible squares inside the slope limit")
    return z[keep], sites[keep], frames[keep]


def _world(local, sites, frames):
    return sites[:, None, None, :] + np.einsum("nijk,nkl->nijl", local, frames)


def predict_mesh(mesh, weights, seed=0):
    """Predict independent, possibly overlapping 4x4 XYZ control nets in world mm."""
    scan, sites, frames = _scans(mesh, seed)
    return _world(predict(scan, weights), sites, frames)


def _patches(mesh, truth, seed, test):
    z, sites, frames = _scans(mesh, seed)
    target, clean_n = _rays(truth, sites, frames, CHECK if test else GRID, normals=test)
    scored = np.isfinite(target).all((1, 2))
    measured = None
    if test:
        raw, raw_n = _rays(mesh, sites, frames, CHECK, normals=True)
        scored &= np.isfinite(raw).all((1, 2))
        measured = raw[scored], raw_n[scored], clean_n[scored]
    if not scored.any():
        raise ValueError("no fully covered visible patches to score")
    return _Batch(z[scored], target[scored], sites[scored], frames[scored], len(z), measured)


def _errors(residuals):
    d, a = residuals[..., 0], residuals[..., 1]
    return dict(rmsMm=float(np.sqrt(np.mean(d**2))), p99Mm=float(np.percentile(np.abs(d), 99)),
                maxMm=float(np.abs(d).max()), normalRmsDeg=float(np.sqrt(np.mean(a**2))))


def _score(batch, weights):
    raw, raw_n, clean_n = batch.measured
    start = perf_counter()
    local = predict(batch.scan, weights)
    elapsed = perf_counter() - start
    B = _basis(3, CHECK)
    D = surfacing.basis(4, 3, False, CHECK, deriv=1) / WIDTH

    def residual(z, n):
        angle = np.arctan2(np.linalg.norm(np.cross(n, clean_n), axis=-1), np.sum(n * clean_n, axis=-1))
        return np.stack((z - batch.truth, np.degrees(angle)), axis=-1)

    def score(net):
        z = B @ net @ B.T
        normal = np.stack((-(D @ net @ B.T), -(B @ net @ D.T), np.ones_like(z)), -1)
        return residual(z, normal)

    errors = {"mesh": residual(raw, raw_n), "prior": score(local[..., 2])}
    # Ordinary least squares in nested spaces on the same input lattice.
    x = _modes(batch.scan)
    for name, mask in (("plane", _ORDER <= 1), ("quadratic", _ORDER <= 2), ("bicubic", True)):
        errors[name] = score(_TO_POLES @ (x * mask) @ _TO_POLES.T)
    return errors, _world(local, batch.sites, batch.frames), elapsed


def benchmark(out):
    """One bounded, CPU-only synthetic experiment. Write measured runs and nets."""
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    data, counts = {}, {}
    for name in FORMS:
        truth = generated.truth(name, pitch=.5)
        for seed in TRAIN + TEST:
            mesh, _ = generated.generate(name, level="typical", pitch=1., seed=seed)
            batch = _patches(mesh, truth, seed, seed in TEST)
            data[name, seed] = batch
            counts[f"{name}-{seed}"] = dict(visible=batch.visible, scored=len(batch.scan))
        del truth
    report = dict(widthMm=WIDTH, samples=len(GRID), checkSamples=len(CHECK), sitesPerMesh=SITES,
                  trainSeeds=TRAIN, testSeeds=TEST, prepareSeconds=perf_counter()-start, patches=counts,
                  folds={})
    arrays = {}
    for name in FORMS:
        trainset = [v for (form, seed), v in data.items() if form != name and seed in TRAIN]
        inputs = np.concatenate([b.scan for b in trainset])
        labels = np.concatenate([b.truth for b in trainset])
        t = perf_counter()
        weights = train(inputs, labels)
        fit = perf_counter() - t
        arrays[f"{name}_weights"] = weights
        errors, by_seed, predict_time = {}, {}, 0.
        for seed in TEST:
            diff, poles, seconds = _score(data[name, seed], weights)
            arrays[f"{name}_{seed}_poles"] = poles
            by_seed[seed] = {key: _errors(delta) for key, delta in diff.items()}
            predict_time += seconds
            for key, delta in diff.items():
                errors.setdefault(key, []).append(delta)
        report["folds"][name] = dict(trainPatches=len(inputs), testPatches=sum(map(len, errors["prior"])),
                                     parameters=weights.size, trainMs=1000*fit, predictMs=1000*predict_time,
                                     bySeed=by_seed, errors={k: _errors(np.concatenate(v)) for k, v in errors.items()})
    np.savez_compressed(out / "nets.npz", **arrays)
    report["totalSeconds"] = perf_counter() - start
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    print(json.dumps(benchmark(parser.parse_args().out), indent=2))
