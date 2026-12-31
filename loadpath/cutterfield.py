"""The surface a cutter leaves, as a distance field the part is meshed from.

A milled part used to be meshed first and made reachable afterwards: every
grid cell of void the cutter could not get into was filled with a small box. The boxes met the smooth surface a fraction of
a cell off it, so struts came out covered in pits and steps (issue #201).
Here the same closing is done on a signed distance, before the mesh:

For a direction the cutter comes from, the material it cannot get past is

    S(p)  = min over t >= 0 of d(p + t e)       the part swept away from the cutter
    F     = S grown sideways by the cutter's radius, then shrunk by it

and the part is the overlap of F over the directions (a point is void if any
one setup clears it). The first line is exact outside for a distance d. The
second is done twice, because each reading is good where the other is not:
in slices across the axis, from points on each contour between grid nodes
(the walls), and on the height the cutter comes down to over each column (the
floors). The one that puts the surface nearer is used.

The cutter is a flat end mill, as in `manufacture.machinable`, taken MARGIN
larger than drawn. A fill thinner than FILM (the tolerance the wall is milled
to) is left out, so where the part was reachable its surface does not move.

Checked in tests/test_manufacture.py on a slot, a pocket's corners and crossing
bars, and on three designs, before and after: jagged edge length
(`manufacture.rough_edges`) 1377 -> 4 mm on the bell crank and 8277 -> 0 mm on
the motor bracket of docs/EXPLORE.md, void the cutter cannot reach 39 -> 9 and
231 -> 11 mm^3; the milled sensor plate of the briefs 38 -> 11 mm^3, its margin on
the same field 1.05 -> 1.03, inside mesh noise. Used for one side
too, where levels cut in 2D (profilemill) left terraces: 341 -> 2 mm on the bell
crank. 2.5-axis floors (`stepDown`) are not shaped here."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .profilemill import FILM, MARGIN

BAND = 2.5            # cells either side of the surface the distance is exact in
SOFTEN = 1.0          # cells the field is averaged over where the cutter's closing added material
FLOOR_SLOPE = 0.5     # rise over run below which a surface is read as a floor


def applies(study) -> bool:
    acc = getattr(study, "access", None)
    return acc is not None and acc.kind == "milling" and not acc.step


def distance(mesh, lo, dims, pitch):
    """Signed distance (negative inside) at the cell centres of a grid: exact
    within BAND cells of the surface, to the nearest cell beyond."""
    from .closestjit import Grid
    from .verify import voxelize

    solid, _ = voxelize(mesh, pitch, box=(lo, lo + np.asarray(dims) * pitch))
    edt = ndimage.distance_transform_edt
    d = ((edt(~solid) - edt(solid)) * pitch).astype(np.float32)
    ijk = np.argwhere(np.abs(d) < BAND * pitch)
    pts = lo + (ijk + 0.5) * pitch
    tri = np.asarray(mesh.triangles, float)
    near, _, _ = Grid(tri, 2.0 * pitch).closest(pts)
    d[tuple(ijk.T)] = np.linalg.norm(near - pts, axis=1) * np.where(solid[tuple(ijk.T)], -1.0, 1.0)
    return d


def _contour(f):
    """Points (in cells) where a 2D field crosses zero along the grid lines."""
    out = []
    for a in (0, 1):
        g = np.moveaxis(f, a, 0)
        i, j = np.nonzero((g[:-1] < 0) != (g[1:] < 0))
        if len(i):
            u, v = g[i, j], g[i + 1, j]
            p = np.stack([i + u / (u - v), j.astype(float)], 1)
            out.append(p if a == 0 else p[:, ::-1])
    return np.concatenate(out) if out else np.zeros((0, 2))


def _slice_closed(s, r):
    """A slice's material grown by r and shrunk back (cells): negative inside, exact near its edge; -inf deep inside."""
    from scipy.spatial import cKDTree

    pts = _contour(s)
    if not len(pts):
        return np.where(s < 0, -np.inf, r)
    solid = s < 0
    rough = ndimage.distance_transform_edt(~solid)
    grown = np.where(solid, -r, 1.0)                  # < 0 where the cutter's centre cannot stand
    q = np.argwhere(~solid & (rough < r + BAND))
    if len(q):
        grown[tuple(q.T)] = cKDTree(pts).query(q, workers=-1)[0] - r
    centre = _contour(grown)
    out = np.full(s.shape, -np.inf)
    stand = grown >= 0
    out[stand] = r
    if not len(centre):
        return out
    rough = ndimage.distance_transform_edt(~stand)
    q = np.argwhere(~stand & (rough < r + BAND))
    if len(q):
        c = r - cKDTree(centre).query(q, workers=-1)[0]
        out[tuple(q.T)] = np.where(c < -BAND, -np.inf, c)
    return out


def _heights(s):
    """Height (cells, along the last axis) the material reaches in each column; -inf in an empty one."""
    solid = s < 0
    n = s.shape[-1]
    top = np.where(solid.any(-1), n - 1 - np.argmax(solid[..., ::-1], axis=-1), -1)
    h = np.full(top.shape, -np.inf)
    i, j = np.nonzero(top >= 0)
    k = top[i, j]
    a, b = s[i, j, k], s[i, j, np.minimum(k + 1, n - 1)]
    h[i, j] = k + np.where(b > 0, a / np.where(b > 0, a - b, 1.0), 0.5)
    return h


def blocked(d, axis: int, sign: int, r: float, film: float):
    """Field (negative inside, in cells) of what a cutter of radius r coming from `sign` of `axis` leaves of d."""
    g = np.moveaxis(d, axis, -1)
    if sign < 0:
        g = g[..., ::-1]
    # running minimum from the cutter's side inward
    s = np.minimum.accumulate(g[..., ::-1], axis=-1)[..., ::-1]
    if r <= 0:                    # no cutter given: only what no straight tool gets past
        s = s[..., ::-1] if sign < 0 else s
        return np.moveaxis(s, -1, axis)
    pad = int(np.ceil(r)) + 2
    s = np.pad(s, ((pad, pad), (pad, pad), (0, 0)), mode="constant", constant_values=float(r))
    n = int(np.ceil(r))
    uu, vv = np.mgrid[-n:n + 1, -n:n + 1]
    disk = uu ** 2 + vv ** 2 <= r * r
    h = ndimage.maximum_filter(_heights(s), footprint=disk, mode="constant", cval=-np.inf)
    h = ndimage.minimum_filter(h, footprint=disk, mode="constant", cval=-np.inf)
    # On a slope the disk's whole cells read as steps in the height, while the slices' contours lie true: the height
    # is for the floors.
    level = np.where(np.isfinite(h), h, -2.0 * s.shape[-1])
    flat = np.hypot(ndimage.sobel(level, 0), ndimage.sobel(level, 1)) / 8.0 < FLOOR_SLOPE
    out = np.empty_like(s)
    for k in range(s.shape[-1]):
        wall = _slice_closed(s[..., k], r)
        floor = np.where(np.isfinite(h), k - h, np.inf)
        fill = np.where((np.abs(wall) < np.abs(floor)) | (~flat & np.isfinite(wall)), wall, floor)
        out[..., k] = np.minimum(s[..., k], fill + film)
    out = out[pad:-pad, pad:-pad]
    if sign < 0:
        out = out[..., ::-1]
    return np.moveaxis(out, -1, axis)


def closure(designed, drawn, study, design_pitch: float, spread: float, margin: float = MARGIN, film: float = FILM):
    """(the designed material and the `drawn` shapes, None or a solid, as the cutter leaves them; info). `spread` (mm):
    how far past a drawn flat face the surface eases off it."""
    from skimage.measure import marching_cubes

    from .manufacture import reach_grid
    from .reconstruct import _snap_to_flat_faces
    from .shapes import manifold_from_trimesh, trimesh_from_manifold

    import trimesh

    acc = study.access
    radius = float(acc.tool_radius or 0.0) * margin
    mesh = trimesh_from_manifold(designed + drawn if drawn is not None else designed)
    lo, dims, pitch = reach_grid(mesh, acc, design_pitch)
    d = distance(mesh, np.asarray(lo, float), dims, pitch) / pitch
    f = np.full(d.shape, -np.inf, np.float32)
    for a, sign in acc.directions:
        f = np.maximum(f, blocked(d, a, sign, radius / pitch, film / pitch))
    f = np.clip(f, -4.0, 4.0)
    # The two readings of the fill, and its edge on the part's own surface, meet a fraction of a cell apart: averaged
    # over a cell where material was added, and nowhere else.
    added = ndimage.gaussian_filter((np.clip(d, -4.0, 4.0) - f > 0.5 * film / pitch).astype(np.float32), 1.5)
    w = np.clip(4.0 * added, 0.0, 1.0)
    f = w * ndimage.gaussian_filter(f, SOFTEN) + (1.0 - w) * f
    # (a node on the level welds the surface to itself there: reconstruct._isosurface)
    f = np.where(np.abs(f) < 1e-3, 1e-3, f)
    v, faces, _, _ = marching_cubes(np.pad(f, 1, constant_values=4.0), 0.0)
    out = trimesh.Trimesh(np.asarray(lo) + (v - 0.5) * pitch, faces, process=True)
    if out.volume < 0:
        out.invert()
    # the grid's own facets are finer than the surface needs, and a STEP file carries each one
    out = trimesh_from_manifold(manifold_from_trimesh(out).simplify(0.2 * film))
    if study.preserve:
        # back onto the drawn faces it ran along: a micron either side of one, the union tears its rim
        _snap_to_flat_faces(out, [r.shape for r in study.preserve], pitch, spread, proud=film)
    return manifold_from_trimesh(out), {"pitch": float(pitch), "radius": radius}
