"""Does averaging independent generations recover the skin beneath the ripples?

OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.multisample --seed 0

Compare five calls to generated.degrade on the same concept. Assume closed
oriented meshes at a common scale and roughly consistent poses. Each moving
mesh gets a small rigid pose error before local point-to-plane ICP against
the first mesh. The signed-distance mean needs no shared tessellation.
Only scoring uses the clean mesh and the generator's ripple wavelength.

Checked against an independently tessellated rigid copy and repeated noise
in tests/test_resurface.py. These synthetic runs share geometry and melt.
A real generator may also change the design or repeat the same defects.
"""
import argparse
import json

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import generated as g
from .resurface_bench import _samples, _stats, m_taubin
from .. import symmetry
from ..resurface import _nearest


def _register(mesh, target, seed):
    """Rigid ICP on area samples, with the target's interpolated normals."""
    p = _samples(mesh, symmetry.N_FIT, seed)
    centre = np.asarray(target.centre)
    t = centre - mesh.center_mass
    R = np.eye(3)
    for _ in range(20):
        x = p @ R.T + t
        q, n = target.nearest(x, fine=True)
        # Linearise rotation about the target centre, not the file origin.
        A = np.column_stack((np.cross(x - centre, n), n))
        step = np.linalg.lstsq(A, ((q - x) * n).sum(axis=1), rcond=None)[0]
        rot = Rotation.from_rotvec(step[:3]).as_matrix()
        R, t = rot @ R, rot @ (t - centre) + centre + step[3:]
        if np.linalg.norm(A @ step) < np.sqrt(len(p)) * target.L * 1e-7:
            break
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = R, t
    return mesh.copy().apply_transform(transform)


def register(meshes):
    """Return copies in the first mesh's frame. No scale or reflection fit."""
    ref, *rest = meshes
    target = symmetry._Ctx(ref)
    return [ref.copy(), *(_register(m, target, i) for i, m in enumerate(rest, 1))]


def fields(meshes, pitch):
    """Each registered mesh's signed distances on one padded grid, in mm."""
    import igl

    # Keep the grid phase fixed when adding another run to the ensemble.
    lo = (np.floor(np.min([m.bounds[0] for m in meshes], axis=0) / pitch) - 1.5) * pitch
    hi = np.max([m.bounds[1] for m in meshes], axis=0) + pitch
    shape = np.ceil((hi - lo) / pitch).astype(int) + 1
    grid = np.indices(shape).reshape(3, -1).T * pitch + lo
    data = []
    for m in meshes:
        # Vertex jitter can invert tiny triangles. A local pseudonormal
        # then gives spurious interior or exterior islands far from the skin.
        d = igl.signed_distance(grid, np.asarray(m.vertices), np.asarray(m.faces),
                                igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[0]
        data.append(d.reshape(shape))
    return np.stack(data), lo


def _band(p, wavelength):
    """Gaussian half-power edges as in symmetry.lump_spectrum. Measure
    the two octaves from half to twice the generator wavelength on the
    same area samples of truth for every result.
    """
    from scipy import sparse

    tree = cKDTree(p)
    filters = []
    for edge in (wavelength / 2, wavelength * 2):
        sigma = edge * np.sqrt(np.log(2)) / (2 * np.pi)
        D = tree.sparse_distance_matrix(tree, 3 * sigma, output_type="coo_matrix")
        D.data = np.exp(-0.5 * (D.data / sigma)**2)
        W = D.tocsr()
        filters.append(sparse.diags(1 / np.asarray(W.sum(axis=1)).ravel()) @ W)

    def rms(error):
        fine, coarse = (np.mean((W @ error)**2) for W in filters)
        return float(np.sqrt(max(0., fine - coarse)))
    return rms


def _measure(truth, groups, wavelength):
    """Pool equal numbers of area samples per mesh for each control."""
    p, faces = trimesh.sample.sample_surface(truth, symmetry.N_SAMPLES, seed=0)
    ripple = _band(p, wavelength)
    rows = {}
    for method, meshes in groups.items():
        distances, band = [], []
        for mesh in meshes:
            q, d, _ = _nearest(mesh, p)
            # Signed deviation along the clean normal for the spectrum.
            band.append(ripple(((q - p) * truth.face_normals[faces]).sum(axis=1)))
            distances.extend([d, _nearest(truth, _samples(mesh, len(p)))[1]])
        rows[method] = dict(_stats(np.concatenate(distances)), ripple=float(np.sqrt(np.mean(np.square(band)))))
    return rows


def benchmark(name, level="typical", pitch=1., seed=0):
    """RMS/p99/max bidirectional distances and ripple band RMS, all mm.
    The controls pool all five seeds. Raw and Taubin use their original
    poses. Single registers and re-marches each run on exactly the grid
    used for the averages, isolating the effect of averaging. Mean3 and
    mean5 use the first three and all five registered fields respectively.
    """
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("expected a positive finite grid pitch")
    F, lo = g._field(name, pitch)
    raw, posed = [], []
    rng = np.random.default_rng(seed)
    for i in range(5):
        mesh, truth, info = g.degrade(F, lo, pitch, level, seed+i)
        raw.append(mesh)
        # Pose perturbations on the scale of a grid cell at the edge.
        moved = mesh.copy()
        if i:
            rotation = Rotation.from_rotvec(rng.normal(size=3) * pitch / mesh.scale)
            moved.vertices = rotation.apply(mesh.vertices) + rng.normal(size=3) * pitch
        posed.append(moved)
    data, origin = fields(register(posed), pitch)
    groups = dict(raw=raw, taubin=[m_taubin(m)["surface"] for m in raw],
                  single=[g._march(d, origin, pitch) for d in data])
    for count in (3, 5):
        groups[f"mean{count}"] = [g._march(data[:count].mean(axis=0), origin, pitch)]
    return dict(form=name, level=level, pitch=pitch, seeds=list(range(seed, seed+5)),
                wavelength=info["wavelength"], mm=_measure(truth, groups, info["wavelength"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forms", nargs="+", choices=g.FORMS, default=list(g.FORMS))
    parser.add_argument("--level", choices=g.LEVELS, default="typical")
    parser.add_argument("--pitch", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    for form in args.forms:
        print(json.dumps(benchmark(form, args.level, args.pitch, args.seed)), flush=True)
