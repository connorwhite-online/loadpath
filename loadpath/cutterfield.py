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

A cutter stands only so far out of its holder (`Access.cutters`), so its
centre is also kept the holder's radius away from whatever stands higher than
that above its tip, and each wider cutter reaches deeper: what a set of them
leaves is the overlap of what each does.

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


def _to_contour(f, about):
    """Distance (cells) from every cell to where a 2D field turns negative: exact within BAND of `about`, else by whole
    cells. None when it never does."""
    from scipy.spatial import cKDTree

    solid = f < 0
    if not solid.any():
        return None
    d = ndimage.distance_transform_edt(~solid)
    pts = _contour(f)
    q = np.argwhere(~solid & (np.abs(d - about) < BAND + 1.0))
    if len(pts) and len(q):
        d[tuple(q.T)] = cKDTree(pts).query(q, workers=-1)[0]
    return d


def _slice_closed(s, r, high=None, holder=0.0):
    """A slice's material grown by r and shrunk back (cells): negative inside, exact near its edge; -inf deep inside.
    `high`: the slice the cutter's holder is level with, which keeps its centre `holder` away."""
    grown = None                                      # < 0 where the cutter's centre cannot stand
    for f, by in ((s, r), (high, holder)):
        d = None if f is None else _to_contour(f, by)
        if d is not None:
            grown = d - by if grown is None else np.minimum(grown, d - by)
    if grown is None:
        return np.full(s.shape, float(r))
    back = _to_contour(-grown, r)
    if back is None:
        return np.full(s.shape, -np.inf)
    c = r - back
    return np.where(c < -BAND, -np.inf, c)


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


def _swept(d, axis: int, sign: int):
    """The part swept away from a cutter coming from `sign` of `axis`, that axis last and the cutter at its end."""
    g = np.moveaxis(d, axis, -1)
    if sign < 0:
        g = g[..., ::-1]
    return np.minimum.accumulate(g[..., ::-1], axis=-1)[..., ::-1]


def blocked(d, axis: int, sign: int, tools, film: float):
    """Field (negative inside, in cells) of what cutters coming from `sign` of `axis` leave of d, each of `tools`
    (radius, reach below the holder or None, holder radius) taking what it can."""
    s = _swept(d, axis, sign)
    out = None
    for r, reach, holder in tools:
        left = s if r <= 0 else _one_cutter(s, r, reach, holder, film)
        out = left if out is None else np.maximum(out, left)
    if sign < 0:
        out = out[..., ::-1]
    return np.moveaxis(out, -1, axis)


def _one_cutter(s, r, reach, holder, film):
    from .manufacture import _disk_max

    n = s.shape[-1]
    if reach is not None and n <= reach:
        reach = None
    pad = int(np.ceil(max(r, holder if reach is not None else 0.0))) + 2
    s = np.pad(s, ((pad, pad), (pad, pad), (0, 0)), mode="constant", constant_values=float(r))
    h = _heights(s)
    tip = _disk_max(h, r)
    if reach is not None:
        tip = np.maximum(tip, _disk_max(h, holder) - reach)
    h = -_disk_max(-tip, r)
    # On a slope the disk's whole cells read as steps in the height, while the slices' contours lie true: the height
    # is for the floors.
    level = np.where(np.isfinite(h), h, -2.0 * n)
    flat = np.hypot(ndimage.sobel(level, 0), ndimage.sobel(level, 1)) / 8.0 < FLOOR_SLOPE
    out = np.empty_like(s)
    for k in range(n):
        up = k + int(round(reach)) if reach is not None else n
        wall = _slice_closed(s[..., k], r, s[..., up] if up < n else None, holder)
        floor = np.where(np.isfinite(h), k - h, np.inf)
        fill = np.where((np.abs(wall) < np.abs(floor)) | (~flat & np.isfinite(wall)), wall, floor)
        out[..., k] = np.minimum(s[..., k], fill + film)
    return out[pad:-pad, pad:-pad]


def _cutters_needed(solid, access, pitch):
    """The smallest cutter, and as few wider ones as clear what it cannot reach down to: each the one that adds most,
    until what is left to add is under a ten-thousandth of what is cut."""
    from .manufacture import _cut_from

    def cut(tool):
        return np.stack([_cut_from(solid, d, [tool], pitch) for d in access.directions]) & ~solid

    first, *more = access.cutters()
    done = cut(first)
    left = cut((first[0], None, 0.0)) & ~done         # what its length alone keeps it from
    least = max(27, 1e-4 * done.sum())
    used = [first]
    gains = {t: cut(t) & left for t in more} if left.sum() > least else {}
    while gains:
        best = max(gains, key=lambda t: gains[t].sum())
        if gains[best].sum() <= least:
            break
        used.append(best)
        got = gains.pop(best)
        gains = {t: g & ~got for t, g in gains.items()}
    return sorted(used)


def closure(designed, drawn, study, design_pitch: float, spread: float, margin: float = MARGIN, film: float = FILM):
    """(the designed material and the `drawn` shapes, None or a solid, as the cutter leaves them; info). `spread` (mm):
    how far past a drawn flat face the surface eases off it."""
    from skimage.measure import marching_cubes

    from .manufacture import reach_grid
    from .reconstruct import _snap_to_flat_faces
    from .shapes import manifold_from_trimesh, trimesh_from_manifold

    import trimesh

    acc = study.access
    mesh = trimesh_from_manifold(designed + drawn if drawn is not None else designed)
    lo, dims, pitch = reach_grid(mesh, acc, design_pitch)
    d = distance(mesh, np.asarray(lo, float), dims, pitch) / pitch
    # each cutter a margin wider than drawn, and two cells short of its reach, so any grid reads it inside both
    tools = [(margin * r / pitch, None if reach is None else reach / pitch - 2.0, holder / pitch)
             for r, reach, holder in _cutters_needed(d < 0, acc, pitch)]
    f = np.full(d.shape, -np.inf, np.float32)
    for a, sign in acc.directions:
        f = np.maximum(f, blocked(d, a, sign, tools, film / pitch))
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
    return manifold_from_trimesh(out), {"pitch": float(pitch), "radius": tools[0][0] * pitch,
                                        "cutters": [round(2.0 * t[0] * pitch / margin, 3) for t in tools]}
