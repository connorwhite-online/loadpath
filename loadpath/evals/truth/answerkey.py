"""An answer key from a clean STEP: the truth mesh, its signed distance, and
the degraded mesh a generator (Tripo, Meshy, ...) would have handed over.

The degrade is `loadpath.benchmarks.generated.degrade` (melt, lumps, warp,
grid, jitter, sized by the part: errors are a share of the form's size). The
signed distance it needs is built here from the STEP's own tessellation:
unsigned distance to a dense surface sampling (spacing a quarter of the grid
pitch, so at most ~pitch/8 high), signed by the sample's own face normal near
the surface and by a filled voxelisation away from it. Assumed, in one line:
the STEP is in millimetres (checked against `real size` in the manifest) and
the tessellation chord error (DEFAULT_TOLERANCE in cadimport) is far below the
lumps the degrade adds.
"""
from __future__ import annotations

import numpy as np


def truth_mesh(step_path, tolerance=None):
    """The STEP as one closed triangle mesh, mm (cadimport.load_part)."""
    from ...cadimport import load_part

    part = load_part(str(step_path)) if tolerance is None else load_part(str(step_path), tolerance)
    return part.mesh


def signed_field(mesh, pitch, margin=None):
    """Signed distance (negative inside) of a closed mesh on a grid: (F, lo)."""
    import trimesh
    from scipy import ndimage
    from scipy.spatial import cKDTree

    margin = 8.0 * pitch if margin is None else margin
    lo = np.asarray(mesh.bounds[0], float) - margin
    hi = np.asarray(mesh.bounds[1], float) + margin
    n = np.ceil((hi - lo) / pitch).astype(int) + 1
    ax = [lo[i] + np.arange(n[i]) * pitch + 0.37 * pitch * 0 for i in range(3)]
    # unsigned distance, banded: farther than the band is read from the voxel EDT
    spacing = 0.25 * pitch
    count = int(mesh.area / spacing ** 2)
    S, fi = trimesh.sample.sample_surface(mesh, count, seed=0)
    N = mesh.face_normals[fi]
    tree = cKDTree(S)
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    d, j = tree.query(G, workers=-1)
    side = np.einsum("ij,ij->i", G - S[j], N[j])
    sign = np.where(side < 0, -1.0, 1.0)
    # far from the surface the nearest sample's normal side is unreliable (concave corners):
    # take the sign from a filled voxelisation there
    vox = mesh.voxelized(pitch).fill()
    inside = np.zeros(n, bool)
    idx = np.rint((np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3) - vox.translation) / pitch).astype(int)
    ok = np.all((idx >= 0) & (idx < np.array(vox.matrix.shape)), axis=1)
    flat = np.zeros(len(G), bool)
    flat[ok] = vox.matrix[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
    far = d > 2.0 * pitch
    sign = np.where(far, np.where(flat, -1.0, 1.0), sign)
    return (sign * d).reshape(n), lo


def degraded(mesh, level="typical", seed=0, pitch=None, **over):
    """(noisy mesh, truth marched from the field, info) for one clean mesh."""
    from ...benchmarks import generated as g

    size = float(mesh.extents.max())
    pitch = float(pitch or max(size / 280.0, 0.25))
    F, lo = signed_field(mesh, pitch)
    noisy, t, info = g.degrade(F, lo, pitch, level=level, seed=seed, size=size, **over)
    info["form"] = "step"
    return noisy, info
