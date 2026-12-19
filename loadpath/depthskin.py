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

`skin_from_depth(view, outline)` is the one-call version for a single picture:
a fitted B-spline skin under a plan outline, trimmed to it. `load_depth(png,
direction, pixel=, scale=)` reads an exact 16-bit depth file (value x scale mm,
0 = no skin; scale and pixel size from arguments or a JSON sidecar, never
guessed).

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


def load_depth(path, direction, pixel=None, scale=None, offset=None, origin=(0.0, 0.0, 0.0), sidecar=None):
    """A View from an exact 16-bit depth PNG: depth mm = value * scale + offset,
    value 0 = no surface. `scale`/`offset`/`pixel` (mm per pixel) come from the
    arguments, else from a JSON sidecar (`<path>.json` unless `sidecar` names
    one) that carries them under any of: scale | mm_per_unit | depth_scale,
    offset | depth_offset | near, pixel | pixel_mm | mm_per_pixel. A missing
    number raises, never defaults: a wrong depth scale is a silent error."""
    import json
    from pathlib import Path
    from PIL import Image
    img = np.asarray(Image.open(path))
    if img.dtype != np.uint16:
        raise ValueError(f"{path} is {img.dtype}, expected a 16-bit depth file")
    side = {}
    sc = Path(sidecar) if sidecar else Path(str(path) + ".json")
    if not sc.exists() and not sidecar:
        sc = Path(path).with_suffix(".json")
    if sc.exists():
        side = json.loads(sc.read_text())
    pick = lambda given, keys: given if given is not None else next((float(side[k]) for k in keys if k in side), None)
    scale = pick(scale, ("scale", "mm_per_unit", "depth_scale"))
    offset = pick(offset, ("offset", "depth_offset", "near"))
    pixel = pick(pixel, ("pixel", "pixel_mm", "mm_per_pixel"))
    if scale is None or pixel is None:
        raise ValueError("depth scale (mm per unit) and pixel size (mm) are needed: pass them or put them in the JSON sidecar")
    d = img.astype(float) * scale + (offset or 0.0)
    d[img == 0] = np.nan
    return View(d, tuple(direction), float(pixel), tuple(origin))


def skin_from_depth(view, outline, poles=(24, 24), fair=1e-9, max_grid=110, margin=3):
    """One call: a fitted B-spline skin from one depth picture, trimmed to a
    plan outline. `outline` is a closed polygon either in the picture's mm
    ((N, 2): x along the image columns, y along its rows, from the picture's
    origin) or in world mm ((N, 3), projected along the view). Returns
    (face, report); the report has the fit deviation and the trimmed area.
    A view with no skin under part of the outline fails, listing how many
    pixels are empty, instead of fitting across the hole."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from . import surfacing as S
    from . import trim as T
    d, u, v = view.axes()
    o = np.asarray(view.origin, float)
    Q = np.asarray(outline, float)
    if Q.shape[1] == 2:
        xy = Q
    else:
        q = Q - o
        xy = np.c_[q @ u, q @ v]
    H, W = view.depth.shape
    j0 = int(np.floor(xy[:, 0].min() / view.pixel)) - margin
    j1 = int(np.ceil(xy[:, 0].max() / view.pixel)) + margin
    i0 = int(np.floor(xy[:, 1].min() / view.pixel)) - margin
    i1 = int(np.ceil(xy[:, 1].max() / view.pixel)) + margin
    if j0 < 0 or i0 < 0 or j1 >= W or i1 >= H:
        return None, {"ok": False, "failed": "the outline reaches outside the picture"}
    step = max(1, int(np.ceil(max(i1 - i0, j1 - j0) / max_grid)))
    ii, jj = np.arange(i0, i1 + 1, step), np.arange(j0, j1 + 1, step)
    Z = view.depth[np.ix_(ii, jj)]
    bad = int(np.isnan(Z).sum())
    if bad:
        return None, {"ok": False, "failed": f"{bad} of {Z.size} pixels around the outline have no depth (the picture sees no skin there)"}
    grid = o + (jj[None, :, None] * u + ii[:, None, None] * v) * view.pixel + Z[:, :, None] * d
    s = S.fit_surface(grid, poles=poles, fair=fair)
    face = BRepBuilderAPI_MakeFace(s.geom, 1e-7).Face()
    # the outline in 3D: on the skin at its own (x, y)
    from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((ii * view.pixel, jj * view.pixel), Z, bounds_error=False, fill_value=None)
    z = f(np.c_[xy[:, 1], xy[:, 0]])
    ring = o + xy[:, 0:1] * u + xy[:, 1:2] * v + z[:, None] * d
    res, rep = T.trim(face, ring, tuple(d), keep="inside")
    rep["fit"] = dict(s.fit)
    rep["grid"] = list(Z.shape)
    return res, rep
