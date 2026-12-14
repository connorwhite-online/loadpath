"""Do independent generated meshes average down ripple-scale noise?

python -m loadpath.benchmarks.averaging

Assumes a shared scale, approximate pose and one visible sheet per window.
Checked on generated.degrade mouse backs, bottle walls and remote tops.
Alignment uses only noisy meshes. Identical first-hit rays give correspondence
across different triangulations. The clean mesh is used only for scoring.
Results describe those windows, not sharp edges, hidden surfaces or real
generator runs, whose errors may be correlated.
"""
import argparse
from itertools import combinations
import json
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..panel import _grid, _heights
from . import generated


# Frame (ray-plane axes, depth axis) and smooth interior in mm.
WINDOWS = {
    "mouse": ((0, 1, 2), (-35, 35), (-16, 16)),
    "bottle": ((1, 2, 0), (-18, 18), (10, 90)),
    "remote": ((0, 1, 2), (-60, 60), (-16, 16)),
}


def register(mesh, anchor, *, iterations=20):
    """Rigid point-to-plane ICP. Start with centres of mass aligned.

    Use equal-area samples from the moving mesh. Solve the infinitesimal
    rotation about the anchor centre to keep translations well scaled.
    """
    centre = anchor.center_mass
    ref = anchor.triangles_center - centre
    normals = anchor.face_normals
    tree = cKDTree(ref)
    from trimesh.sample import sample_surface

    p = sample_surface(mesh, 4096, seed=0)[0] - mesh.center_mass
    rotation, shift = np.eye(3), np.zeros(3)
    for _ in range(iterations):
        q = p @ rotation.T + shift
        _, idx = tree.query(q)
        n = normals[idx]
        rhs = np.einsum("ij,ij->i", ref[idx] - q, n)
        delta = np.linalg.lstsq(np.column_stack((np.cross(q, n), n)), rhs, rcond=None)[0]
        R = Rotation.from_rotvec(delta[:3]).as_matrix()
        rotation, shift = R @ rotation, R @ shift + delta[3:]
    result = mesh.copy()
    result.vertices = (mesh.vertices - mesh.center_mass) @ rotation.T + shift + centre
    return result


def heights(mesh, window, pitch):
    axes, x, y = window
    mesh = mesh.copy()
    mesh.vertices = mesh.vertices[:, axes]
    u, v = [np.arange(a, b, pitch) for a, b in (x, y)]
    return _heights(mesh, _grid(u, v)).reshape(len(u), len(v))


def ripple(error, pitch, wavelength):
    """RMS in a factor-of-two band either side of the nominal wavelength.

    Remove the best-fit plane and Hann-taper to limit leakage from bulk
    pose error. Normalize by the window's mean squared gain (Parseval).
    """
    x, y = np.indices(error.shape)
    basis = np.column_stack((x.ravel(), y.ravel(), np.ones(error.size)))
    trend = basis @ np.linalg.lstsq(basis, error.ravel(), rcond=None)[0]
    window = np.outer(*(np.hanning(n) for n in error.shape))
    spectrum = np.fft.fft2((error - trend.reshape(error.shape)) * window)
    u, v = [np.fft.fftfreq(n, pitch) for n in error.shape]
    freq = np.hypot(u[:, None], v) * wavelength
    power = abs(spectrum[(freq >= .5) & (freq <= 2)])**2
    if not power.size:
        raise ValueError("no frequency bins in the ripple band")
    return float(np.sqrt(power.sum() / (error.size * np.sum(window**2))))


def batch(name, first_seed, pitch=1., level="typical"):
    """Use each of five independent generations as the anchor in turn.
    Perturb the others by small poses (2 degrees and 1 mm standard deviation
    per axis). Score every subset with each possible anchor in that subset.
    """
    field, lo = generated._field(name, pitch)
    rng = np.random.default_rng(first_seed)
    window = WINDOWS[name]
    meshes, moved = [], []
    for seed in range(first_seed, first_seed + 5):
        mesh, truth, info = generated.degrade(field, lo, pitch, level=level, seed=seed)
        meshes.append(mesh)
        R = Rotation.from_rotvec(np.deg2rad(rng.normal(0, 2, 3))).as_matrix()
        posed = mesh.copy()
        posed.vertices = mesh.vertices @ R.T + rng.normal(0, 1, 3)
        moved.append(posed)
    target = heights(truth, window, pitch)
    metrics = {1: [], 3: [], 5: []}
    for i, anchor in enumerate(meshes):
        reference = heights(anchor, window, pitch)
        others = [heights(register(m, anchor), window, pitch) for j, m in enumerate(moved) if i != j]
        for count in metrics:
            for group in combinations(others, count - 1):
                error = np.mean((reference, *group), axis=0) - target
                metrics[count].append([ripple(error, pitch, info["wavelength"]),
                                       np.sqrt(np.mean(error**2)), np.percentile(abs(error), 99)])
    return {count: np.mean(values, axis=0) for count, values in metrics.items()}


def run(batches=3, pitch=1., level="typical"):
    if batches < 1 or not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("positive batch count and pitch required")
    report = dict(level=level, pitch_mm=pitch, batches=batches, first_seed=0, forms={})
    for name in WINDOWS:
        start = perf_counter()
        rows = [batch(name, i*5, pitch, level) for i in range(batches)]
        summary = {}
        for count in (1, 3, 5):
            values = np.array([r[count] for r in rows])
            band, rms, p99 = values.mean(axis=0)
            summary[count] = dict(rippleRms_mm=float(band), heightRms_mm=float(rms), p99_mm=float(p99),
                                  rippleEachBatch_mm=values[:, 0].tolist())
        report["forms"][name] = dict(seconds=perf_counter()-start, byCount=summary)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--pitch", type=float, default=1.)
    parser.add_argument("--level", choices=generated.LEVELS, default="typical")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
