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
a fitted B-spline skin under a plan outline, trimmed to it. `load_depth(png)`
reads an exact 16-bit depth file with its JSON sidecar (decoding in its docstring;
nothing is guessed, a missing key raises).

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
    frame: tuple = None            # (d, u, v) when the picture names its own image axes (load_depth)

    def axes(self):
        if self.frame is not None:
            return tuple(np.asarray(a, float) for a in self.frame)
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


_KEYS = ("near_mm", "far_mm", "width_px", "height_px", "pixel_mm", "right_axis", "up_axis", "toward_camera_axis")


def load_depth(path, sidecar=None):
    """A View from an exact 16-bit depth PNG and its JSON sidecar (`<path>.json`
    or `path` with .json, unless `sidecar` names it). The sidecar's keys: near_mm,
    far_mm, width_px, height_px, pixel_mm, right_axis, up_axis, toward_camera_axis
    (world unit vectors for image columns, image rows upward, and depth).
    Decoding: pixel 0 = no surface; v in 1..65535 is depth = far + (v - 1) /
    65534 x (near - far) along toward_camera_axis, and the pixel (row, col) sits at
    right x ((col + 0.5) - W/2) x pixel + up x (H/2 - (row + 0.5)) x pixel +
    toward x depth, the model origin at the image centre. Missing keys, a
    size that does not match the file, or a non-16-bit file raise."""
    import json
    from pathlib import Path
    from PIL import Image
    img = np.asarray(Image.open(path))
    if img.dtype != np.uint16 or img.ndim != 2:
        raise ValueError(f"{path} is {img.dtype} {img.shape}, expected a one-channel 16-bit depth file")
    sc = Path(sidecar) if sidecar else Path(str(path) + ".json")
    if not sc.exists() and not sidecar:
        sc = Path(path).with_suffix(".json")
    if not sc.exists():
        raise ValueError(f"no sidecar next to {path}: the pixel size, axes and depth range are needed")
    side = json.loads(sc.read_text())
    miss = [k for k in _KEYS if k not in side]
    if miss:
        raise ValueError(f"the sidecar lacks {miss}")
    H, W = img.shape
    if (int(side["width_px"]), int(side["height_px"])) != (W, H):
        raise ValueError(f"the sidecar says {side['width_px']} x {side['height_px']} px, the file is {W} x {H}")
    near, far, px = float(side["near_mm"]), float(side["far_mm"]), float(side["pixel_mm"])
    right, up, toward = (np.asarray(side[k], float) for k in ("right_axis", "up_axis", "toward_camera_axis"))
    depth = far + (img.astype(float) - 1) / 65534.0 * (near - far)       # mm along `toward`, an absolute coordinate
    if "scale" in side and "offset" in side:                              # the same decoding written as value x scale + offset
        alt = img.astype(float) * float(side["scale"]) + float(side["offset"])
        live = img > 0
        if live.any() and np.abs(alt[live] - depth[live]).max() > 0.01:
            raise ValueError("the sidecar's scale/offset and near_mm/far_mm decode the depth differently (> 0.01 mm)")
    depth[img == 0] = np.nan
    # View convention: depth grows away from the camera along d = -toward; rows go down: v = -up
    d, u, v = -toward, right, -up
    origin = right * (0.5 - W / 2) * px + up * (H / 2 - 0.5) * px
    return View(-depth, tuple(d), px, tuple(origin), frame=(d, u, v))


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


def sections_from_depth(view, stations, floor, axis=0, n=64, stride=1):
    """Closed sections of a body from one depth picture plus its floor: for each
    station (a world coordinate along `axis`, 0 = x, 1 = y, 2 = z, perpendicular
    to the view) the picture's skin profile across the body is the top, `floor` the
    bottom, joined at the silhouette ends. `floor` is a number (a flat floor at that
    height) or a function of the across coordinate, `floor(across) -> height`; the
    "height" is the world axis along the view and "across" the remaining one.
    Returns a (stations, n, 3) grid whose columns correspond (each section starts at
    its left silhouette end and runs over the top), ready for `tube.dome` and
    `tube.fit_tube`. Stations with no skin in the picture raise."""
    from . import surfacing as S
    d, u, v = view.axes()
    h_ax = int(np.argmax(np.abs(d)))
    if axis == h_ax:
        raise ValueError("the station axis must be perpendicular to the view direction")
    a_ax = ({0, 1, 2} - {h_ax, axis}).pop()
    H, W = view.depth.shape
    ii, jj = np.where(~np.isnan(view.depth[::stride, ::stride]))
    ii, jj = ii * stride, jj * stride
    P = np.asarray(view.origin) + (jj[:, None] * u + ii[:, None] * v) * view.pixel + view.depth[ii, jj][:, None] * d
    out, start = [], None
    for x in stations:
        sel = np.abs(P[:, axis] - x) <= 0.5 * view.pixel * max(stride, 1)
        if sel.sum() < 4:
            raise ValueError(f"the picture has no skin at station {x}")
        q = P[sel]
        order = np.argsort(q[:, a_ax])
        q = q[order]
        across, height = q[:, a_ax], q[:, h_ax]
        # the top: a profile smoothed over the pixels sharing the same across value
        top = np.c_[across, height]
        fl = np.array([floor(a) if callable(floor) else float(floor) for a in across])
        bottom = np.c_[across[::-1], fl[::-1]]
        poly2 = np.vstack([top, bottom])
        poly = np.zeros((len(poly2), 3))
        poly[:, axis], poly[:, a_ax], poly[:, h_ax] = x, poly2[:, 0], poly2[:, 1]
        sec = S.resample(poly, n, closed=True, start=start if start is not None else poly[0])
        if start is None:
            start = sec[0]
        out.append(sec)
    return np.array(out)


def skin_from_views(views, path, pitch=None, tolerance=None, box=None, **kw):
    """Several depth pictures in, one smooth sewn STEP out. The pictures are
    carved (`carve`: an undercut one sees survives, a wrongly deep ray is cut
    by the others) and the closed result is fitted with `subd.export_surface`
    (a few smooth patches, G1 or better). Load each with `load_depth`.
    Returns the report: `carve` (volume, faces), `surface` (the STEP report).
    A top picture alone fills a hollow under a rim; add the side or front one.
    Assumes the mesh's own deviation bound `tolerance` (default: the pitch)."""
    from . import subd
    mesh, rep = carve(views, pitch=pitch, box=box)
    if mesh is None:
        return {"ok": False, "carve": rep}
    pitch = pitch or min(v.pixel for v in views)
    out = subd.export_surface(mesh, path, tolerance=tolerance or pitch, **kw)
    return {"ok": bool(rep["ok"] and out.get("valid", out.get("ok", True))), "carve": rep, "surface": out}
