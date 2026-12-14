"""Does averaging several generations cancel short-wave surface noise?

python -m loadpath.benchmarks.fusion_trials /tmp/multisample

Checked on generated.degrade's mouse, bottle and remote. Treat each run
as an independent observation at the same physical scale, in approximately
the same orientation. A small random pose tests registration. The first
mesh defines the frame. Only the evaluator sees the clean mesh or poses.
This cannot simulate different designs, missing parts or correlated errors
from a real generator. All lengths in mm.

In meanScores, raw averages the individual scores of every unposed
input. Entries 1, 3 and 5 use that many inputs from each batch, including
the anchor. Compare 3 and 5 with 1 to isolate averaging from remeshing.
rippleRmsMm measures band-filtered signed errors at fixed surface points.
rmsMm and p99Mm sample the extracted skin and the truth in both directions.
The timings separate ICP from fusion, excluding pose injection and scoring.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .. import resurface, subd
from . import generated, multisample


def _closed(mesh):
    # Marching can emit a zero-area triangle when two vertices coincide.
    if np.any(mesh.area_faces == 0):
        mesh.update_faces(mesh.area_faces > 0)
        mesh.remove_unreferenced_vertices()
    if not mesh.is_volume:
        raise ValueError("signed averaging requires closed, consistently oriented meshes")
    return mesh


def averages(meshes, pitch, counts):
    """March the mean of the first k aligned signed distance fields.

    Same lattice for every k, including a one-source remeshing control.
    Stream one field at a time and use exact nearest magnitudes. The
    fast winding field can perturb even the distance to a clean plane.
    Vertex counts, triangle indices and sampling densities need not match.
    """
    bounds = np.stack([m.bounds for m in meshes])
    # Fixed grid phase independent of future runs. As in generated._field,
    # offset the lattice from flat faces on integer grid coordinates.
    lo = (np.floor(bounds[:, 0].min(0) / pitch) - 1.37) * pitch
    hi = bounds[:, 1].max(0) + pitch
    shape = np.ceil((hi - lo) / pitch).astype(int) + 1
    points = lo + np.indices(shape, dtype=float).reshape(3, -1).T * pitch
    total = np.zeros(len(points))
    for k, mesh in enumerate(meshes, 1):
        total += subd._signed_distance(mesh, points)
        if k in counts:
            # Each test product is one skin. A skinny triangle can flip
            # the pseudonormal sign far away, producing isolated crumbs
            # on marching (also seen in subd._even).
            surface = generated._march((total / k).reshape(shape), lo, pitch)
            pieces = surface.split(only_watertight=False, repair=False)
            yield k, _closed(max(pieces, key=lambda part: part.area))


def _band(points, wavelength):
    """Difference of Gaussian averages on the clean skin.

    The generator smooths white noise with sigma = wavelength / (2 pi).
    Subtract the average over twice that width. This rejects a constant
    offset and attenuates both jitter and broad warp. Euclidean neighbours
    approximate a surface neighbourhood on these thick, single skins.
    """
    from scipy.sparse import diags

    sigma = wavelength / (2*np.pi)
    tree = cKDTree(points)
    d = tree.sparse_distance_matrix(tree, 3 * (2*sigma), output_type="coo_matrix").tocsr()

    def kernel(width):
        w = d.copy()
        w.data = np.exp(-0.5 * (w.data / width)**2)
        return diags(1 / np.asarray(w.sum(axis=1)).ravel()) @ w

    return kernel(sigma) - kernel(2*sigma)


def _rms(values):
    return float(np.sqrt(np.mean(values**2)))


def _evaluator(truth, wavelength, n):
    # Fixed clean sample points for every mesh. Score shape both ways
    # so missing material and excess material both count.
    points = trimesh.sample.sample_surface(truth, n, seed=0)[0]
    band = _band(points, wavelength)

    def evaluate(mesh):
        errors = subd._signed_distance(mesh, points)
        reverse = trimesh.sample.sample_surface(mesh, n, seed=1)[0]
        distance = np.r_[errors, resurface._nearest(truth, reverse)[1]]
        return dict(rippleRmsMm=_rms(band @ errors), rmsMm=_rms(distance),
                    p99Mm=float(np.percentile(np.abs(distance), 99)),
                    volumeErrorPct=float(100 * (mesh.volume / truth.volume - 1)))

    return evaluate


def _pose(mesh, seed, degrees, shift):
    """Synthetic pose perturbation independent of field noise."""
    rng = np.random.default_rng([seed, 1])
    axis = rng.normal(size=3)
    rot = Rotation.from_rotvec(np.deg2rad(degrees) * axis / np.linalg.norm(axis)).as_matrix()
    transform = np.eye(4)
    transform[:3, :3] = rot
    transform[:3, 3] = mesh.centroid - rot @ mesh.centroid + rng.uniform(-shift, shift, 3)
    return mesh.copy().apply_transform(transform)


def _mean(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def experiment(name, groups=3, pitch=1., level="typical", samples=6000, degrees=5., shift=5.):
    """Use separate batches of five. No seed selected by its score."""
    if groups < 1 or not np.isfinite(pitch) or pitch <= 0 or samples < 1:
        raise ValueError("groups, pitch and sample count must be positive")
    start = perf_counter()
    field, lo = generated._field(name, pitch)
    runs = []
    for group in range(groups):
        seeds = list(range(5*group, 5*group+5))
        raw = []
        for seed in seeds:
            mesh, truth, info = generated.degrade(field, lo, pitch, level=level, seed=seed)
            raw.append(_closed(mesh))
        if not group:
            evaluate = _evaluator(truth, info["wavelength"], samples)

        posed = [_pose(mesh, seed, degrees, shift) for mesh, seed in zip(raw[1:], seeds[1:])]
        t0 = perf_counter()
        aligned = multisample.register([raw[0], *posed])
        t1 = perf_counter()
        means = dict(averages(aligned, pitch, (1, 3, 5)))
        t2 = perf_counter()
        scores = {str(k): evaluate(mesh) for k, mesh in means.items()}
        inputs = [evaluate(m) for m in raw]
        scores["raw"] = _mean(inputs)

        # Check registration against the same noisy realization before
        # perturbation. Rotation of a cylinder need not match vertex IDs.
        def alignment(ms):
            return _rms(np.concatenate([resurface._nearest(m, p.vertices)[1]
                                        for m, p in zip(raw[1:], ms)]))

        runs.append(dict(seeds=seeds, individual=inputs, scores=scores,
                         poseRmsMm=alignment(posed), alignedRmsMm=alignment(aligned[1:]),
                         registrationSeconds=t1-t0, averagingSeconds=t2-t1))
    average = {k: _mean([r["scores"][k] for r in runs]) for k in scores}
    summary = _mean([{k: r[k] for k in ("poseRmsMm", "alignedRmsMm", "registrationSeconds",
                                        "averagingSeconds")} for r in runs])
    return dict(form=name, level=level, gridMm=pitch, wavelengthMm=info["wavelength"], samplesPerSide=samples,
                rotationDeg=degrees, shiftPerAxisMm=shift, groups=groups, meanScores=average,
                **summary, totalSeconds=perf_counter()-start, runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--form", choices=generated.FORMS, action="append")
    parser.add_argument("--groups", type=int, default=3)
    parser.add_argument("--pitch", type=float, default=1.)
    parser.add_argument("--level", choices=generated.LEVELS, default="typical")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name in args.form or generated.FORMS:
        report = experiment(name, args.groups, args.pitch, args.level)
        (args.out / (name + ".json")).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(name, report["meanScores"], report["totalSeconds"], flush=True)


if __name__ == "__main__":
    main()
