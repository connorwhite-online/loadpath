"""
A skin from depth pictures taken in chosen directions, undercuts included: `View`, `carve`, `render`.

Each picture is an orthographic depth image: for every pixel the distance
along the view direction to the first skin, NaN where nothing is seen. One
picture only knows its front; it cannot see behind a bulge. Pictures from
other directions (the underside of a thumb flare from below, a lip from the
side) carve what it cannot. `carve` keeps the volume that lies behind every
picture's visible skin and inside every silhouette (a depth-aware visual
hull), then meshes its boundary with marching cubes, so an undercut seen from
any one picture survives and a wrongly deep ray is cut by the others.

    views = [View(depth_top, (0, 0, -1), pixel=0.5, origin=o1),
             View(depth_bottom, (0, 0, 1), pixel=0.5, origin=o2),
             View(depth_side, (-1, 0, 0), pixel=0.5, origin=o3)]
    mesh, rep = carve(views, pitch=0.5)          # a watertight trimesh
    # then: loadpath resurface / subd surface -> a faired NURBS skin

Geometry convention: image row i / column j sit at `origin + pixel*(j*u + i*v)`
on the picture plane, u, v from `recess._frame(direction)`; depth is measured
from that plane along `direction`. `render(mesh, direction, pixel)` makes such
a picture from a mesh (for tests and for comparing with a designer's mesh).

Assumptions: orthographic cameras, depth known to under `tol` (default 0.5
pitch); what no picture constrains stays solid (a cavity seen from no
direction is not recovered). Checked on a C-clamp whose gap between two slabs top and bottom pictures
fill and a side picture cuts back out: volume within 5 % of the exact 2,880 mm3
(tests/test_depthskin.py); a ball from front and back within 3 %.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import recess as R


@dataclass
class View:
    depth: np.ndarray
    direction: tuple
    pixel: float
    origin: tuple = (0.0, 0.0, 0.0)

    def axes(self):
        d = R._unit(self.direction)
        u, v = R._frame(d)
        return d, u, v


def render(mesh, direction, pixel, margin=2.0):
    """Orthographic depth picture of a trimesh, as a View (NaN = background)."""
    d = R._unit(direction)
    u, v = R._frame(d)
    V = np.asarray(mesh.vertices, float)
    a, b, h = V @ u, V @ v, V @ d
    j0, i0 = a.min() - margin, b.min() - margin
    W = int(np.ceil((a.max() - a.min() + 2 * margin) / pixel)) + 1
    H = int(np.ceil((b.max() - b.min() + 2 * margin) / pixel)) + 1
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    plane = h.min() - margin
    origin = j0 * u + i0 * v + plane * d
    o = origin + (jj.ravel()[:, None] * u + ii.ravel()[:, None] * v) * pixel
    loc, ray, _ = mesh.ray.intersects_location(o, np.tile(d, (len(o), 1)), multiple_hits=False)
    depth = np.full(H * W, np.nan)
    depth[ray] = (loc - origin) @ d
    return View(depth.reshape(H, W), tuple(d), pixel, tuple(origin))


def _empty(view, P, tol):
    """True where a point lies in front of the picture's skin or off its silhouette."""
    d, u, v = view.axes()
    q = P - np.asarray(view.origin, float)
    j = np.rint((q @ u) / view.pixel).astype(int)
    i = np.rint((q @ v) / view.pixel).astype(int)
    H, W = view.depth.shape
    inside = (i >= 0) & (i < H) & (j >= 0) & (j < W)
    z = view.depth[np.clip(i, 0, H - 1), np.clip(j, 0, W - 1)]
    return ~inside | np.isnan(z) | (q @ d < z - tol)


def carve(views, pitch=None, tol=None, box=None):
    """Mesh the volume behind every view's visible skin. Returns (trimesh, report)."""
    import trimesh
    from skimage import measure
    pitch = pitch or min(v.pixel for v in views)
    tol = 0.5 * pitch if tol is None else tol
    if box is None:
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for w in views:                                           # the box the pictures can see
            d, u, v = w.axes()
            H, W = w.depth.shape
            i, j = np.where(~np.isnan(w.depth))
            if not len(i):
                continue
            p = np.asarray(w.origin) + (j[:, None] * u + i[:, None] * v) * w.pixel + w.depth[i, j][:, None] * d
            lo, hi = np.minimum(lo, p.min(0)), np.maximum(hi, p.max(0))
        box = (lo - 2 * pitch, hi + 2 * pitch)
    lo, hi = map(np.asarray, box)
    n = np.ceil((hi - lo) / pitch).astype(int) + 1
    if np.prod(n) > 6e7:
        return None, {"ok": False, "failed": f"{int(np.prod(n))} voxels: raise pitch"}
    grid = np.stack(np.meshgrid(*[lo[k] + pitch * np.arange(n[k]) for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
    solid = np.ones(len(grid), bool)
    for w in views:
        for s in range(0, len(grid), 2_000_000):
            sl = slice(s, s + 2_000_000)
            solid[sl] &= ~_empty(w, grid[sl], tol)
    occ = solid.reshape(n)
    if not occ.any():
        return None, {"ok": False, "failed": "the pictures leave no volume (do their origins and directions agree?)"}
    occ = np.pad(occ, 1)
    V, F, _, _ = measure.marching_cubes(occ.astype(float), 0.5, spacing=(pitch,) * 3)
    V = V + lo - pitch
    m = trimesh.Trimesh(V, F, process=True)
    trimesh.repair.fix_inversion(m)
    return m, {"ok": True, "watertight": bool(m.is_watertight), "volume": float(m.volume), "faces": int(len(F))}
