"""Tiny CPU experiment: can a mesh predict sparse Catmull-Clark controls?

OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.netprior

Only three distinct clean shapes (benchmarks.generated). Seeds change noise,
not design. Report both unseen noise and leaving the entire shape out. The
fixed 96-quad topology assumes canonical axes and a single radial sheet about
the bounding-box centre. No symmetry, name or clean bounds at inference.
Labels are fitted cages, not design CAD. Two-way distances to clean meshes
and folds of the subdivided limit check shape, not Class A or STEP validity.
"""
import json
from time import perf_counter

import numpy as np
import trimesh

from .. import sparsecage, subd
from ..resurface import _nearest
from . import generated
from .resurface_bench import _samples, _stats


class Probe:
    """Same ray order and quad connectivity for every mesh, in its own box."""

    def __init__(self):
        box = sparsecage._Box([np.linspace(0, 1, 5)] * 3)
        cage = subd.Cage(box.ijk / 2 - 1, box.Q)
        self.H = subd.Hierarchy(cage, level=2)
        self.directions = self.H.limit()
        self.inverse = np.linalg.pinv(self.H.M.toarray())

    def observe(self, mesh):
        centre = mesh.bounds.mean(axis=0)
        scale = mesh.extents.max()
        rays = self.directions * mesh.extents
        hits, ids, _ = mesh.ray.intersects_location(
            np.broadcast_to(centre, rays.shape), rays, multiple_hits=False)
        if len(ids) != len(rays):
            raise ValueError("need a closed radial skin about the box centre")
        # Direct least squares: limit points should match the measured skin.
        estimate = self.inverse @ ((hits[np.argsort(ids)] - centre) / scale)
        return estimate, centre, scale

    def cage(self, observation, prior=None):
        controls, centre, scale = observation
        if prior is not None:
            controls = controls + ((controls.ravel() @ prior[0].T) @ prior[1]).reshape(controls.shape)
        return subd.Cage(centre + scale * controls, self.H.cage.Q)

    def refine(self, mesh, observation):
        cage = self.cage(observation)
        return subd.fit_cage(cage, mesh, H=self.H)[0]


def train(groups):
    """Ridge regression of control corrections, stored in dual form.
    Regularize by the mean squared feature noise measured on repeats of
    the same training object. Each group pairs observations with a net."""
    features, corrections, noise = [], [], []
    for observations, target in groups:
        x = np.array([control.ravel() for control, _, _ in observations])
        y = np.array([((target.V - centre) / scale).ravel() for _, centre, scale in observations])
        features.append(x)
        corrections.append(y - x)
        noise.extend(np.sum((x - x.mean(axis=0))**2, axis=1))
    X = np.vstack(features)
    return X, np.linalg.solve(X @ X.T + np.mean(noise)*np.eye(len(X)), np.vstack(corrections))


def _measure(cage, H, truth, target):
    q = H.fine.Q
    t = np.vstack((q[:, [0, 1, 2]], q[:, [0, 2, 3]]))
    surface = trimesh.Trimesh(H.limit(cage.V), t, process=False)
    distances = np.concatenate([_nearest(a, _samples(b, 2048, seed=42))[1]
                                for a, b in ((truth, surface), (surface, truth))])
    return dict(**_stats(distances), folds=len(subd._folds(H, cage.V)),
                controlRms=float(np.sqrt(np.mean(np.sum((cage.V - target.V)**2, axis=1)))))


def _summary(rows):
    """Arithmetic means of case metrics, so all forms carry equal weight."""
    result = {}
    for method in rows[0]["scores"]:
        scores = [r["scores"][method] for r in rows]
        result[method] = dict(meanRmsMm=float(np.mean([s["rms"] for s in scores])),
                              meanP99Mm=float(np.mean([s["p99"] for s in scores])),
                              meanControlRmsMm=float(np.mean([s["controlRms"] for s in scores])),
                              foldedCases=sum(s["folds"] > 0 for s in scores))
    return result


def benchmark():
    start = perf_counter()
    probe = Probe()
    # One clean target per family. No validation seeds participate in fitting.
    pitch = 1.
    train_seeds, test_seeds = range(4), range(4, 6)
    levels = ("typical", "rough")
    truth, groups = {}, {}
    for name in generated.FORMS:
        clean = truth[name] = generated.truth(name, pitch)
        target = probe.refine(clean, probe.observe(clean))
        observations = [probe.observe(generated.generate(name, level, seed, pitch)[0])
                        for level in levels for seed in train_seeds]
        groups[name] = observations, target
    prepared = perf_counter()
    prior = train(groups.values())
    trained = perf_counter()
    H = subd.Hierarchy(probe.H.cage)
    times, rows = [], []
    for name, (_, target) in groups.items():
        transfer = train([group for key, group in groups.items() if key != name])
        for level in levels:
            for seed in test_seeds:
                mesh = generated.generate(name, level, seed, pitch)[0]
                t = perf_counter()
                obs = probe.observe(mesh)
                predicted = probe.cage(obs, prior)
                times.append(perf_counter() - t)
                cages = dict(direct=probe.cage(obs), iterative=probe.refine(mesh, obs),
                             predicted=predicted, unseenShape=probe.cage(obs, transfer))
                rows.append(dict(name=name, level=level, seed=seed,
                                 scores={k: _measure(v, H, truth[name], target) for k, v in cages.items()}))
    return dict(controls=probe.H.cage.n, quads=len(probe.H.cage.Q), rays=len(probe.directions),
                trainSeeds=list(train_seeds), testSeeds=list(test_seeds), trainMeshes=len(prior[0]),
                modelBytes=sum(a.nbytes for a in prior), pitchMm=pitch, prepareS=prepared-start,
                ridgeMs=(trained-prepared)*1000, medianPredictMs=float(np.median(times)*1000),
                totalS=perf_counter()-start, summary=_summary(rows), rows=rows)


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
