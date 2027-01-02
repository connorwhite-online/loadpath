"""
From a density field to a part you can print.

1. Smooth the projected density on a 2x finer grid and take the 0.5
   isosurface (marching cubes). Upsampling first is what turns voxel steps
   into the organic surface; smoothing the field (not the mesh) keeps it
   watertight. Before the blur, along members (rods) the surface is
   averaged along the member's own axis (_axial_smooth), which takes out
   the grid's staircase on members tilted a little off the grid.
2. Drop specks: components too small to matter are optimizer noise.
3. Exact booleans with manifold3d: union the preserved primitives, then
   subtract the keep-outs. The isosurface can only approximate a bore to
   within a cell; after the subtract, a 22mm bearing seat is 22mm.
4. Keep the bodies connected to the preserved geometry (and the largest
   body), decimate to a triangle budget, and return a closed manifold mesh.
"""
from __future__ import annotations

import os

import numpy as np
from scipy import ndimage

from .domain import Domain
from .edtops import edt
from .mate import HeldFace, carry_to_face, mated_faces, rolled_rim
from .shapes import _SLIVER, Cylinder, manifold_from_trimesh, stl_weld, trimesh_from_manifold
from .spec import Study

__all__ = ["reconstruct", "ReconstructOptions"]


class ReconstructOptions:
    def __init__(self, upsample=3, smooth_sigma=0.9, level=0.5, max_triangles=250_000,
                 min_body_fraction=0.002, taubin_iterations=25, blend=None, blend_k=0.8, fillet=True, seat=True,
                 close=None, axial=True, axial_debias=None, skin_fillet=1.2, fair=True):
        self.upsample = upsample            # field refinement before meshing
        self.smooth_sigma = smooth_sigma    # in fine cells
        self.level = level
        self.max_triangles = max_triangles
        self.min_body_fraction = min_body_fraction
        # Volume-preserving Taubin smoothing of the organic surface, before
        # the exact booleans (which then restore every crisp face and bore).
        self.taubin_iterations = taubin_iterations
        # Fillet between the organic body and preserved geometry: its radius
        # in mm (None: 1.5 x minMember, at least 3), and the smooth-max
        # strength of the older density blend (fillet=False). At 3 mm the
        # motor mount's pads, which stand 1 mm proud of the plate round them,
        # kept 108 mm of crease; at 4.5 (its minMember is 3) about 4.
        self.blend = blend
        self.blend_k = blend_k
        # Fillet in distance space (True) or the older density smooth max.
        self.fillet = fillet
        # Move material at flush faces onto the face (_seat_on_flush_faces).
        self.seat = seat
        # Round every concave edge of the organic body itself, not only where
        # it meets preserved geometry: a morphological closing in distance
        # space by this radius in mm (None: half the minMember, at least 1;
        # 0 turns it off). It only ever adds material, into corners and into
        # slots narrower than twice the radius (below the minimum member,
        # so unprintable anyway).
        self.close = close
        # Average the field along each member's own axis before smoothing
        # (_axial_smooth): a member tilted a few degrees off the grid
        # otherwise keeps the grid's staircase as a row of bumps and necks.
        self.axial = axial
        # Debias that average (see _axial_smooth) so thin members keep their
        # volume; None follows resolution.keepThinMembers (off by default).
        self.axial_debias = axial_debias
        # Fillet radius (mm, about) where the organic body meets the skin;
        # 0 or None: a hard inside corner, as before.
        self.skin_fillet = skin_fillet
        # Make the smoothed surface's curvature continuous (fairform.fair_iso).
        self.fair = fair
        # ... and put it on a spline field's level, curvature continuous by construction (g2field.settle)
        self.g2 = True
        # points (mm) where the surface smoothing is undone: reconstruct's
        # second pass, at contacts the first one left
        self.unsmooth = None
        # [(point mm, radius mm)]: a concave junction rounded by this radius
        # within reach of the point (on top of `close`): sized from the
        # stress the junction carries (study._round_junctions)
        self.round_at = None   # [(point mm, radius mm or None: the member's thickness)] (study._round_hotspots)
        # round keep-out rims in the field (SOFT_CUT); off for a cast or
        # milled part, whose walls the draw or the cutter shapes
        self.soft_cut = True


def _smooth_max(a, b, k):
    """Polynomial smooth maximum: max(a, b) plus a bump of up to k/4 where the
    two are close. On density fields this is a fillet where they meet."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.maximum(a, b) + h * h * k * 0.25


def _smooth_min(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def _smooth_union(a, b, k):
    """Polynomial smooth minimum of two signed distances: their union with a
    fillet where the surfaces meet. The fillet's sag from the sharp corner is
    k/4; at a right angle it reaches about k (1 - 1/sqrt(2)) out along each
    surface, roughly a round of radius k / (2 (sqrt(2) - 1)) = 1.2 k."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


# A blend made by `_smooth_union` is tangent to both surfaces where it starts
# but its curvature jumps there, from the surface's own to about a third of
# its peak in one step: a reflection kinks along both edges of every junction
# (G1). `_g2_union`'s correction, k (0.24 h^3 - 0.044 h^5), starts with zero
# value, slope and curvature, so the blend leaves each surface with that
# surface's own curvature (G2); the coefficients are the C2 quintic with the
# lowest peak curvature for the material it adds (a right-angle corner:
# 3.12 / k at the quadratic's area, 2.87 / k for the quadratic). At the same k
# its tightest radius is 0.253 k against the quadratic's 0.348 k, so a blend
# that is to be no tighter, and so raise stress no more, uses k x G2_SCALE.
G2_SCALE = 0.348 / 0.2526


def _g2_union(a, b, k):
    """Smooth minimum of two signed distances that is curvature continuous
    (C2) where the blend starts: their union with a G2 fillet. Same reach
    (|a - b| < k) as `_smooth_union`; see G2_SCALE for the same tightest
    radius."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    h3 = h * h * h
    return np.minimum(a, b) - k * h3 * (0.24 - 0.044 * h * h)


def member_thickness(fine, origin, step, at, level=0.5, reach=12.0):
    """Full thickness (mm) of the member a surface point `at` sits on:
    twice the inscribed radius at the medial ridge reached by climbing the
    inside distance from `at`. Peterson's shoulder-fillet curves flatten
    (Kt near 1) once the round is as large as the thinner member it joins,
    so this is the round a stress hotspot at a junction asks for."""
    c = np.round((at - origin) / step).astype(int)
    h = int(np.ceil(reach / step))
    lo = np.maximum(c - h, 0)
    hi = np.minimum(c + h + 1, fine.shape)
    if np.any(hi <= lo):
        return 0.0
    depth = -_field_distance(fine[tuple(slice(a, b) for a, b in zip(lo, hi))], step, level)
    p = np.clip(c - lo, 0, np.array(depth.shape) - 1)
    offs = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                     if (i, j, k) != (0, 0, 0)])
    for _ in range(4 * h):
        q = np.clip(p + offs, 0, np.array(depth.shape) - 1)
        v = depth[q[:, 0], q[:, 1], q[:, 2]]
        if v.max() <= depth[tuple(p)]:
            break
        p = q[int(np.argmax(v))]
    return float(2.0 * max(depth[tuple(p)], 0.0))


def _round_near(fine, origin, step, at, r, level=0.5, env=None):
    """A closing of radius `r` (concave edges rounded to r, convex and flat
    surface unchanged) in a box round `at`, eased out to nothing between
    2 r and 3 r from it so the larger round meets the rest of the part
    without a step."""
    c = np.round((at - origin) / step).astype(int)
    h = int(np.ceil(3.0 * r / step)) + 3
    lo = np.maximum(c - h, 0)
    hi = np.minimum(c + h + 1, fine.shape)
    if np.any(hi <= lo):
        return fine
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    sub = fine[sl]
    grown = _field_distance(sub, step, level) - r < 0
    d2 = (ndimage.distance_transform_edt(~grown) - ndimage.distance_transform_edt(grown)) * step
    d2 += np.where(grown, 0.5 * step, -0.5 * step)
    closed = ndimage.gaussian_filter(np.clip(level - (d2 + r) / (4.0 * step), 0.0, 1.0), 1.0)
    idx = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), -1)
    dist = np.linalg.norm((idx - c) * step, axis=-1)
    w = np.clip((3.0 * r - dist) / r, 0.0, 1.0)
    w = w * w * (3.0 - 2.0 * w)
    closed = sub + w * (np.maximum(sub, closed) - sub)
    if env is not None:
        closed = np.minimum(closed, np.maximum(env[sl], sub))
    out = fine.copy()
    out[sl] = np.maximum(sub, closed)
    return out


def _field_distance(fine, step, level=0.5):
    """Signed distance (mm, negative inside) to the `level` surface of a
    smooth density field: exact distance transforms away from the surface,
    and the field's own gradient within a couple of cells of it, where a
    distance transform would only resolve whole cells."""
    inside = fine >= level
    d = (edt(~inside) - edt(inside)) * step
    d += np.where(inside, 0.5 * step, -0.5 * step)
    g = np.linalg.norm(np.stack(np.gradient(fine, step)), axis=0)
    near = (np.abs(fine - level) < 0.45) & (g > 1e-6)
    lin = (level - fine) / np.maximum(g, 1e-6)
    ok = near & (np.abs(lin) < 2.0 * step)
    d[ok] = lin[ok]
    return d


STUBS = True          # take out the struts that end in nothing (stubs.py)
SWEEPS = 3            # face-neighbour passes of _surface_distance's closest-point sweep
MEMBER_FLOOR = 0.67   # share of minMember: thinner members go, thicker ones are built out to minMember
OPEN_TOL = 0.25       # cells: how far past the part's surface _open and _thicken read it


def _surface_distance(fine, step, level=0.5, reach=None):
    """Signed distance (mm, negative inside) to the `level` surface, to a
    fraction of a cell everywhere: the field's own gradient within a cell or
    so of the surface, and further away the distance to the nearest of those
    cells plus that cell's own distance. (_field_distance's transforms away
    from the surface count whole cells: half a cell of error in a member's
    depth. Its gradient band also reached the ridge of a member two cells
    across, where the gradient vanishes and the linear reading ran deep.)"""
    inside = fine >= level
    grad = np.stack(np.gradient(fine, step))
    g = np.linalg.norm(grad, axis=0)
    lin = (level - fine) / np.maximum(g, 1e-6)
    band = (np.abs(fine - level) < 0.3) & (g > 1e-6) & (np.abs(lin) < 0.75 * step)
    if not band.any():
        return _field_distance(fine, step, level)
    _, idx = edt(~band, return_indices=True)
    # the surface point each band cell sees along its gradient, and the
    # distance to the one nearest
    shape = fine.shape
    flat = np.ravel_multi_index(tuple(idx), shape).ravel()
    del idx
    # each band cell's surface point, along its gradient
    bc = np.flatnonzero(band.ravel())
    cs = np.stack(np.unravel_index(bc, shape), axis=1) * step
    gb = np.stack([grad[a].ravel()[bc] for a in range(3)], axis=1)
    cs += (lin.ravel()[bc] / np.maximum(g.ravel()[bc], 1e-6))[:, None] * gb
    surf = np.zeros((fine.size, 3))
    surf[bc] = cs
    del cs, gb, grad
    surf = surf.astype(np.float32)
    sp = surf[flat]                 # the nearest band cell's surface point
    del surf, flat
    pts = (np.stack(np.unravel_index(np.arange(fine.size), shape), axis=1) * step).astype(np.float32)
    best = ((sp - pts) ** 2).sum(axis=1)
    # It is only near the nearest surface point (it always reads too far):
    # take the nearest of the surface points the cell's neighbours see too,
    # a closest-point sweep. (Any surface point is a fair candidate, so a
    # neighbour index that wraps round a row does no harm.) Only within
    # `reach` mm of the surface, if given.
    sel = np.flatnonzero(~band.ravel() & (best < reach * reach)) if reach else np.flatnonzero(~band.ravel())
    spl, ptl, bl = sp[sel], pts[sel], best[sel]
    del pts
    strides = np.array([shape[1] * shape[2], shape[2], 1])
    offs = [s * int(st) for st in strides for s in (-1, 1)]
    for _ in range(SWEEPS):
        for off in offs:
            cand = sp[np.clip(sel + off, 0, fine.size - 1)]
            dc = ((cand - ptl) ** 2).sum(axis=1)
            better = dc < bl
            bl[better] = dc[better]
            spl[better] = cand[better]
        sp[sel] = spl
    best[sel] = bl
    dist = np.sqrt(best).reshape(shape)
    return np.where(band, lin, np.where(inside, -dist, dist))


def _hold_members(fine, step, min_member, level=0.5, floor=MEMBER_FLOOR, tol=OPEN_TOL):
    """The field with every member at least `min_member` across, or gone.

    Each point's member half-thickness h is the deepest point of the part
    within reach of it (read on the grid's cells, so a member whose axis
    falls between cells reads up to about half a cell thin, which only
    builds it out further). Where h is under `floor` x half the minimum the
    member goes, by an opening in distance space: the part's points at
    least that deep, grown back out by as much, which leaves the rest
    exactly as it was. Where h is between that and half the minimum the
    surface moves out by the difference, to the minimum.

    The voxel-ball grey opening this replaces had a ball no wider than its
    whole cells reach (1.15 mm across a rod, 0.81 across a plate at minMember
    3 on 0.81 mm cells), so it passed 2.3 mm rods and 1.6 mm plates, and a
    strut nearer the minimum came out necked to 1.3-2.2 mm instead of whole.
    An exact opening by the minimum alone met struts that wander round it
    along their length (a tilted strut's staircase on the analysis grid) and
    kept them as a string of beads, necked between; building out first
    leaves it only the struts well under the minimum, which go whole."""
    R = 0.5 * float(min_member)
    width = 2.0 * step
    d = _surface_distance(fine, step, level, reach=2.0 * R + step)
    k = int(np.ceil(R / step)) + 1
    h = ndimage.maximum_filter(-d, size=2 * k + 1)
    target = R + tol * step
    need = np.where((h >= floor * R) & (h < target), target - h, 0.0)
    if need.any():
        fine = np.maximum(fine, np.where(need > 0, np.clip(level - (d - need) / (2.0 * width), 0.0, 1.0), 0.0))
        d = _surface_distance(fine, step, level, reach=2.0 * R + step)
    r = floor * R
    e = d + r                       # distance to the eroded surface
    core = e <= 0.0
    if not core.any():
        return np.zeros_like(fine)
    far, idx = edt(~core, return_indices=True)
    # from outside the core: to its nearest cell, plus that cell's own
    # (sub-cell) distance to the core's surface
    de = np.where(core, e, far * step + e[tuple(idx)])
    del idx, far
    # read `tol` cells past the opening's surface, so it never shaves a
    # member it keeps
    return np.minimum(fine, np.clip(level - (de - r - tol * step) / (2.0 * width), 0.0, 1.0))


class _GridSDF:
    """The primitives' signed distances on one fine grid, each group (the
    flush faces, preserved shapes, design space, keep-outs) evaluated once
    and kept: _isosurface asked for the same ones up to three times, and
    each was a min over a stacked (shapes, cells) array. A running minimum
    gives the same values."""

    def __init__(self, shape, origin, step):
        self.shape, self.origin, self.step = tuple(shape), origin, step
        self._pts = None
        self._min = {}

    @property
    def pts(self):
        if self._pts is None:
            idx = np.stack(np.meshgrid(*[np.arange(n) for n in self.shape], indexing="ij"), -1).reshape(-1, 3)
            self._pts = self.origin + idx * self.step
            self._pts.setflags(write=False)   # one grid for good: shapes may keep what they read on it
        return self._pts

    def min(self, shapes):
        key = tuple(id(s) for s in shapes)
        if key not in self._min:
            self._min[key] = _shared_min(tuple(shapes), self.shape, self.origin, self.step, lambda: self.pts)
        return self._min[key]


# The same primitives on the same fine grid, across outcomes: every
# outcome of a search meshes on its study's one design grid, so the
# preserved shapes', keep-outs' and design space's distances repeat. They
# were 6 s of each outcome's meshing on the wrist yoke (Cylinder.sdf on
# a few million points). Kept by the shapes themselves (held here, so
# their ids stay theirs) and the grid; least recently used first out past
# _SDF_CACHE_BYTES. The values are the ones _min_sdf gives.
_SDF_CACHE: "OrderedDict" = None
_SDF_CACHE_BYTES = 200e6
_SDF_LOCK = None


def _shared_min(shapes, shape, origin, step, pts):
    global _SDF_CACHE, _SDF_LOCK
    import threading
    from collections import OrderedDict

    if _SDF_CACHE is None:
        _SDF_CACHE, _SDF_LOCK = OrderedDict(), threading.Lock()
    key = (tuple(id(s) for s in shapes), tuple(shape), tuple(np.asarray(origin, float).tolist()), float(step))
    with _SDF_LOCK:
        hit = _SDF_CACHE.get(key)
        if hit is not None and all(a is b for a, b in zip(hit[0], shapes)):
            _SDF_CACHE.move_to_end(key)
            return hit[1]
    val = _grid_min_sdf(shapes, shape, step, pts())
    val.setflags(write=False)
    with _SDF_LOCK:
        _SDF_CACHE[key] = (shapes, val)
        total = sum(v[1].nbytes for v in _SDF_CACHE.values())
        while total > _SDF_CACHE_BYTES and len(_SDF_CACHE) > 1:
            _, (_, old) = _SDF_CACHE.popitem(last=False)
            total -= old.nbytes
    return val


def _min_sdf(shapes, pts):
    """min over `shapes` of their signed distance at `pts`."""
    from .shapes import sdf_each

    out = None
    for _, d in sdf_each(shapes, pts):
        out = np.array(d, float) if out is None else np.minimum(out, d, out=out)
    return out


def _boolean_in(shape) -> bool:
    """Whether `shape` is (or is built on) an intersect or subtract, whose
    sdf is exact inside but only a lower bound outside."""
    from .shapes import Boolean, Shape

    if isinstance(shape, Boolean):
        return True
    kids = list(getattr(shape, "shapes", None) or []) + list(getattr(shape, "parts", None) or [])
    base = getattr(shape, "base", None)
    if isinstance(base, Shape):
        kids.append(base)
    return any(_boolean_in(k) for k in kids)


def _grid_min_sdf(shapes, grid_shape, step, pts):
    """_min_sdf on a regular grid (`pts` its cell centers, C order), with
    each subtract or intersect shape's outside distance made true to the
    grid: max(a, -b) is a lower bound there, and across a subtract's
    opening it reads the cutter's far faces as near ones. The fan plate's
    duct rim (a box minus its opening, the opening's cutter 1 mm taller
    than the rim) read 0.5 mm from every point of the opening at the rim's
    top, so the flush seating and fillets treated the whole opening as
    the rim's face and severed the ribs the optimizer ran up through it.
    The sign is exact, so the distance from outside is the distance to
    the shape's own cells (an EDT), less half a cell for the cell centers;
    never under the sdf's own bound."""
    from .shapes import sdf_each

    out = None
    for sh, d in sdf_each(shapes, pts):
        d = np.array(d, float)
        if _boolean_in(sh):
            occ = (d <= 0.0).reshape(grid_shape)
            if occ.any() and not occ.all():
                e = edt(~occ).ravel() * step - 0.5 * step
                d = np.where(d > 0.0, np.maximum(d, e), d)
        out = d if out is None else np.minimum(out, d, out=out)
    return out



def _member_room(sdfs: "_GridSDF", design, preserve, keep_out, r: float, step: float):
    """Where a keep-out leaves room for a member, as a 0..1 field (None:
    everywhere).

    The optimizer's material comes in members no thinner than the minimum
    member; its cells are whole cells. Between a keep-out and the design
    space's wall (or a second keep-out) the room can be thinner than any
    member: a screw head's clearance 0.25 mm inside the wall of a small
    part leaves a crescent that is whole cells to the analysis and, once
    the clearance is cut exactly, a wall tapering to a feather edge round
    the head (a snap hook's two bosses; the feather was then chewed back
    raggedly as unformable). Material stays only where a ball of the
    minimum member's diameter fits in the space outside the keep-outs
    (with the drawn shapes, which it may thicken): the opening of that
    space, whose boundary is the ball's own round, so the wall ends in a
    round where the room runs out. Only what the keep-outs take: where
    the design space is itself thinner than a member (a drawn thin wall
    to fill), nothing changes."""
    global _SDF_CACHE, _SDF_LOCK
    key = ("room", tuple(id(s) for s in (*design, None, *preserve, None, *keep_out)), sdfs.shape,
           tuple(np.asarray(sdfs.origin, float).tolist()), float(step), float(r))
    if _SDF_CACHE is not None:
        with _SDF_LOCK:
            hit = _SDF_CACHE.get(key)
            if hit is not None:
                _SDF_CACHE.move_to_end(key)
                return hit[1] if len(hit[1]) else None
    body = sdfs.min(list(design) + list(preserve))
    dk = sdfs.min(keep_out)
    near = (dk < 2.0 * r + 2.0 * step) & (body < step) & (dk > -3.0 * step)
    val = None
    if near.any():
        def opened(sd):
            # Signed distance (about) to where a ball of radius r fits inside
            # sd < 0: to the nearest cell q the ball's centre can sit at, plus
            # that cell's own depth past r (|p - q| + sd(q); 0 on the ball's
            # surface when q is on the core's, and sub-cell where the binary
            # core's distance alone is a cell coarse: read that way, a cell of
            # material went from beside every bore)
            core = (sd < -r).reshape(sdfs.shape)
            if not core.any():
                return np.full(sd.shape, np.inf)
            e, idx = edt(~core, return_indices=True)
            q = np.ravel_multi_index(tuple(i.ravel() for i in idx), sdfs.shape)
            return e.ravel() * step + sd[q]

        whole = opened(body)
        free = opened(np.maximum(body, -dk))
        # short of room by more than the design space itself is
        short = free - np.maximum(whole, 0.0)
        short[~np.isfinite(whole)] = 0.0
        # (half a cell's grace: the cut is the 0.5 level of a ramp one cell wide)
        val = np.where(near, np.clip(1.0 - short / step, 0.0, 1.0), 1.0)
        # A drawn shape is not a member: it is as thin as it was drawn (a
        # duct's 1.2 mm wall running to a knife edge between two air
        # passages), and it comes back exactly either way. Taken out of
        # the field here, the blueprint stood alone beside what was left
        # and the two surfaces crossed.
        if preserve:
            val = np.maximum(val, np.clip(1.0 - sdfs.min(preserve) / step, 0.0, 1.0))
        # Inside a keep-out, what the material just outside it has: where
        # there is room up to the keep-out's face the material runs on through
        # it and the exact cut ends it on that face (ended here, a fraction
        # of a cell off the face, it left a crumpled rim), and where there is
        # none it is gone on both sides.
        inside = (dk < 0.0).reshape(sdfs.shape)
        if inside.any() and not inside.all():
            idx = edt(inside, return_distances=False, return_indices=True)
            q = np.ravel_multi_index(tuple(i.ravel() for i in idx), sdfs.shape)
            val = np.where(inside.ravel() & near, val[q], val)
        val = np.clip(ndimage.gaussian_filter(val.reshape(sdfs.shape), 0.7).ravel(), 0.0, 1.0)
        if val.min() >= 1.0:
            val = None
        else:
            val.setflags(write=False)
    if _SDF_CACHE is not None:
        with _SDF_LOCK:
            _SDF_CACHE[key] = ((*design, *preserve, *keep_out), val if val is not None else np.zeros(0))
    return val


def _fill_unmachinable(part, study, domain, envelope):
    """Fill the void a milled part's cutter cannot reach, on the reach grid.

    The optimizer's field honours milling access, but meshing (upsampling,
    smoothing, the flush trims) moves the surface by a fraction of a cell,
    and every such step that leans a wall out or tightens a corner under the
    tool radius is a pocket the shop cannot cut: a plate milled from +z came
    out with 760 mm^3 unreachable (limit ~100), most of it along its bottom
    edges. Filling those cells (the morphological closing the cutter itself
    would leave) makes the delivered part machinable as measured by
    `manufacture.report`, which reads on the same grid. Returns (part,
    filled volume in mm^3); only ever adds material, inside the design space.
    """
    import manifold3d as m3d

    from .manufacture import _reach_by_direction, reach_grid
    from .verify import voxelize

    acc = study.access
    mesh = trimesh_from_manifold(part)
    # on the reach grid, the one `manufacture.report` reads on: filling on
    # the (coarser) design grid closed the cells that grid saw and left the
    # sub-cell crescents and slivers, which the same plate read as 1000
    # mm^3 on any other grid
    lo, dims, pitch = reach_grid(mesh, acc, float(domain.pitch))
    lo = np.asarray(lo, float)
    hi = lo + np.asarray(dims) * pitch
    solid, _ = voxelize(mesh, pitch, box=(lo, hi))
    cut = np.zeros_like(solid)
    for c in _reach_by_direction(solid, acc, pitch, acc.tool_radius or 0.0):
        cut |= c
    b = np.asarray(mesh.bounds, float)
    ctr = [lo[i] + (np.arange(solid.shape[i]) + 0.5) * pitch for i in range(3)]
    inb = [(c > b[0][i]) & (c < b[1][i]) for i, c in enumerate(ctr)]
    stock = inb[0][:, None, None] & inb[1][None, :, None] & inb[2][None, None, :]
    fill = ~solid & ~cut & stock
    if not fill.any():
        return part, 0.0
    idx = np.argwhere(fill)
    pts = lo + (idx + 0.5) * pitch
    inside = np.zeros(len(pts), bool)
    for sh in study.design_space:
        inside |= sh.contains(pts)
    fill[tuple(idx[~inside].T)] = False
    if study.keep_out:
        keep = np.zeros(solid.size, bool)
        allpts = np.stack(np.meshgrid(*ctr, indexing="ij"), -1).reshape(-1, 3)
        for r in study.keep_out:
            keep |= r.shape.contains(allpts)
        fill &= ~ndimage.binary_dilation(keep.reshape(solid.shape), iterations=1)
    n = int(fill.sum())
    if n == 0:
        return part, 0.0
    # one box per run of filled cells along x, a hair oversize so the
    # boxes fuse with each other and the part
    eps = 1e-3 * pitch
    boxes = []
    for j, k in zip(*np.nonzero(fill.any(axis=0))):
        col = np.concatenate(([False], fill[:, j, k], [False]))
        edges = np.flatnonzero(col[1:] != col[:-1])
        for i0, i1 in zip(edges[::2], edges[1::2]):
            a = lo + np.array([i0, j, k], float) * pitch - eps
            size = np.array([(i1 - i0) * pitch, pitch, pitch]) + 2 * eps
            boxes.append(m3d.Manifold.cube(size.tolist()).translate(a.tolist()))
    filler = m3d.Manifold.batch_boolean(boxes, m3d.OpType.Add) ^ envelope
    out = m3d.Manifold.batch_boolean([part, filler], m3d.OpType.Add)
    # A box meets the organic surface a fraction of a cell off, which can
    # seal a sliver of air inside (decompose lists it as a body of negative
    # volume) and leave zero-volume scraps. A milled part has no enclosed
    # void, so rebuild it from its solid bodies: that fills them.
    bodies = out.decompose()
    total = max(b.volume() for b in bodies)
    solid_bodies = [b for b in bodies if b.volume() > 1e-3 * total]
    if len(solid_bodies) != len(bodies):
        out = (m3d.Manifold.batch_boolean(solid_bodies, m3d.OpType.Add)
               if len(solid_bodies) > 1 else solid_bodies[0])
    return out, float(n * pitch ** 3)

def _seat_on_flush_faces(fine, domain: Domain, upsample: int, pad: int, flush, design, grid=None):
    """Move material at a flush face (a wall the part is held against) onto
    the face itself.

    The grid is centered on the design space, for exact symmetry, so along an
    axis whose length is not a whole number of cells the outer cell layer
    hangs past each end face by up to half a cell. A plate the optimizer
    builds against a wall occupies that layer: it was analyzed as a full cell
    thick, but the part is trimmed at the real face, so it was delivered
    thinner by the overhang (the printed hook's wall plate, 1.46 mm p5 against
    a 1.95 mm cell; the wall bracket's seat). Near a box face that a flush
    region touches, the field is translated inward by that face's overhang,
    so the plate keeps its analyzed thickness from the face in, easing back
    to the field as it was over the next cells."""
    from .shapes import Box

    step = domain.pitch / upsample
    origin = domain.origin - pad * domain.pitch + 0.5 * step
    shape = fine.shape
    grid = grid if grid is not None else _GridSDF(shape, origin, step)
    pts = grid.pts
    near = None
    out = fine
    grid_lo = domain.origin
    grid_hi = domain.origin + np.asarray(domain.dims) * domain.pitch
    for b in design:
        if not isinstance(b, Box):
            continue
        for a in range(3):
            for sign, face, hang in ((1, b.lo[a], b.lo[a] - grid_lo[a]), (-1, b.hi[a], grid_hi[a] - b.hi[a])):
                # (only a face the grid ends at: hanging past it by under
                # a cell. A face inside the grid (a design space of two
                # boxes, the upper one standing on the lower) is no grid
                # end, and seating on it shifted the field by its whole
                # height: the fan plate's deck lost its bottom 2 mm and
                # its ribs grew a slab at the seam.)
                if hang < 0.5 * step or hang >= domain.pitch:
                    continue
                if near is None:
                    near = grid.min(flush) < 1.5 * domain.pitch
                inward = sign * (pts[:, a] - face)       # mm inside the face
                w = np.clip((2.5 * domain.pitch - inward) / (1.5 * domain.pitch), 0.0, 1.0) * near
                if not w.any():
                    continue
                shift = np.zeros(3)
                shift[a] = sign * hang / step
                moved = ndimage.shift(out, shift, order=1, mode="nearest")
                w = w.reshape(shape)
                out = w * moved + (1.0 - w) * out
    return out


FINE_CELLS = 8e6

# _axial_smooth: the Hessian's scale and the axis tensor's spread (Gaussian
# sigmas in grid cells), the smoothing length along the axis (sigma, cells),
# the coherence range over which it fades in, and the bilateral range (cells):
# samples whose surface lies further than that from the point's own are
# another feature (a branch, a member's end), not a step of the staircase.
AXIAL_SCALE = 1.5
AXIAL_SPREAD = 1.5
AXIAL_LENGTH = 3.0
AXIAL_COHERENCE = (0.5, 0.8)
AXIAL_RANGE = 1.5


def _rod_axes(g, scale=AXIAL_SCALE, spread=AXIAL_SPREAD):
    """Where the density `g` has rods, and along which axis: the tensor
    sum of s e e^T spread over `spread` cells, with e the Hessian's flat
    direction at `scale` and s its rod strength (the smaller of the two
    strong curvatures, both negative: a ridge line, not a plate or a blob)."""
    H = np.empty(g.shape + (3, 3))
    for i in range(3):
        for j in range(i, 3):
            order = [0, 0, 0]
            order[i] += 1
            order[j] += 1
            H[..., i, j] = H[..., j, i] = ndimage.gaussian_filter(g, scale, order=order)
    lam, vec = np.linalg.eigh(H)
    del H
    o = np.argsort(np.abs(lam), axis=-1)
    lam = np.take_along_axis(lam, o, -1)
    e = np.take_along_axis(vec, o[..., None, :], -1)[..., :, 0]
    del vec
    l1, l2, l3 = lam[..., 0], lam[..., 1], lam[..., 2]
    s = np.where((l2 < 0) & (l3 < 0), np.clip(-l2 - np.abs(l1), 0.0, None), 0.0)
    del lam
    T = {}
    for i in range(3):
        for j in range(i, 3):
            T[i, j] = ndimage.gaussian_filter(s * e[..., i] * e[..., j], spread)
    return T


def _linear_at(field, coords):
    """ndimage.map_coordinates(field, coords, order=1, mode="nearest"), the
    points split over threads: each point's value is computed alone, so the
    same bits, and scipy lets go of the GIL inside (2M points 0.36 -> 0.14 s
    on 4 cores). _axial_smooth samples 2 x 21 of these per part: 43 s of
    the robot upper arm's 1265 s full-tier run (2026-11-20)."""
    n = coords.shape[1]
    try:
        cores = int(os.environ.get("LOADPATH_THREADS") or 0) or len(os.sched_getaffinity(0))
    except (ValueError, AttributeError):
        cores = os.cpu_count() or 1
    parts = min(cores, n // 100_000)
    if parts <= 1 or field.dtype.kind != "f":
        return ndimage.map_coordinates(field, coords, order=1, mode="nearest")
    from concurrent.futures import ThreadPoolExecutor

    out = np.empty(n, field.dtype)
    cuts = np.linspace(0, n, parts + 1).astype(int)

    def one(i):
        a, b = cuts[i], cuts[i + 1]
        out[a:b] = ndimage.map_coordinates(field, coords[:, a:b], order=1, mode="nearest")

    with ThreadPoolExecutor(parts) as ex:
        list(ex.map(one, range(parts)))
    return out


def _axial_smooth(fine, coarse, upsample, length=AXIAL_LENGTH, coherence=AXIAL_COHERENCE, rng=AXIAL_RANGE,
                  reach=2.5, samples=21, debias=False):
    """Average the surface's position along the local member axis.

    A member tilted slightly off the grid is voxelized as a staircase: its
    top and bottom step a cell at a time, a cell / tan(tilt) apart along it,
    so its section swings by about a cell, out of phase top and bottom. The
    isotropic upsample and blur below only round each step off, and the part
    came out with a row of bumps and necks along every long stem (the robot arm's
    upper arm: +-0.6 mm on an 11 mm stem every 19 mm, about 9% less bending
    stiffness than the same mass at constant section, and the stress
    concentrated at every neck). The steps carry no design intent: the
    optimizer's filter blurs over more than a cell, and its sensitivities saw
    the staircase only as the grid's error.

    Where the material round a point is a rod with one clear axis
    (_rod_axes: coherent, and strong against the part's own rods), the
    field's signed distance there is replaced by its Gaussian average along
    that axis over `length` cells, and the field's 0.5 level moved to the
    averaged surface (averaging the density instead shrank thin members,
    whose upsampled density never reaches 1). The average is bilateral:
    samples whose distance differs from the point's by much more than a
    step (`rng` cells) count less, so a branch leaving the member, or the
    member's own end, is not smeared along it. Plates, blobs and junctions
    of several directions keep the field as it was; only voxels within a
    cell and a half of the surface change.

    Averaging a round member's distance along a line that is not exactly
    its axis is biased outward: the distance to a convex surface is convex,
    so every sample off the axis reads further out than the point (about
    offset^2 / 2r, so the thinner the member the worse), and the member
    shrank. Thin members lost the most: a graded rod two cells across lost
    15% of its volume, 1.5 cells 38%, and the MJF wrist link (sub-cell
    struts on 2.44 mm cells) meshed 2-4% light at every density. The bias
    is a steady offset where the staircase is a ripple, so the average is
    taken twice and extrapolated back (2 A d - A A d, as Taubin's inflate
    step undoes Laplacian shrinkage): the bias cancels to first order and
    the ripple, already nearly gone after one pass, stays small. The rods
    keep their volume to 0.5-2%.

    It is opt-in (debias, on with resolution.keepThinMembers), like the
    volume-keeping surface smoothing, and for the same reason: the shrinking
    one-pass average reads better on the evals. Debiased on everywhere, the
    full tier went mbb-beam 13.8 -> 15.0 g at target, motor-mount 19.8 ->
    22.1, hook 23.9 -> 24.8, wrist yoke 16.7 -> 17.2: those parts verify
    lighter with their thin members slightly shrunk. The wrist link went
    34.2 -> 33.2 (31.4 with the pass off), but its verified SF swings 2-3x
    between near-identical meshes of the same density (its peak sits on
    sub-cell struts), so that case's 31 vs 34 g is mostly search noise."""
    g = np.asarray(coarse, float)
    T = _rod_axes(g)
    size = 2 * int(np.ceil(1.5 * upsample)) + 1
    band = (ndimage.maximum_filter(fine, size=size) > 0.02) & (ndimage.minimum_filter(fine, size=size) < 0.98)
    fi = np.argwhere(band)
    del band
    if not len(fi):
        return fine
    # fine index i sits at coarse index (i + 0.5) / upsample - 0.5 (see _isosurface)
    cc = ((fi + 0.5) / upsample - 0.5).T
    t = np.empty((len(fi), 3, 3))
    for (i, j), a in T.items():
        t[:, i, j] = t[:, j, i] = _linear_at(a, cc)
    del cc
    mu, vec = np.linalg.eigh(t)
    del t
    top = np.maximum(mu[:, 2], 1e-30)
    coh = (mu[:, 2] - mu[:, 1]) / top
    # strength against the part's own rods, so a design's scale does not matter
    ref = np.percentile(top, 90)
    lo, hi = coherence
    w = np.clip((coh - lo) / (hi - lo), 0.0, 1.0) * np.clip(2.0 * top / max(ref, 1e-30), 0.0, 1.0)
    keep = w > 0.0
    fi, axis, w = fi[keep], vec[keep, :, 2].T, w[keep]
    if not len(fi):
        return fine
    z = np.linspace(-reach, reach, samples)
    gz = np.exp(-0.5 * z * z)
    base = fi.T.astype(float)
    dist = _field_distance(fine, 1.0, 0.5)        # in fine cells
    i, j, k = fi.T
    d0 = dist[i, j, k]
    r2 = (rng * upsample) ** 2

    def along(field, ref):
        num = np.zeros(len(fi))
        den = np.zeros(len(fi))
        for zk, gk in zip(z, gz):
            dk = _linear_at(field, base + (w * (zk * length * upsample)) * axis)
            wk = gk * np.exp(-0.5 * (dk - ref) ** 2 / r2)
            num += wk * dk
            den += wk
        return num / den

    avg = along(dist, d0)
    if debias:
        A = dist.copy()
        A[i, j, k] = avg
        avg2 = along(A, avg)
        del A
        avg = 2.0 * avg - avg2
    # move the field's 0.5 level by the change in distance, keeping its ramp
    grad = np.linalg.norm(np.stack(np.gradient(fine)), axis=0)[i, j, k]
    out = fine.copy()
    out[i, j, k] = np.clip(fine[i, j, k] + (d0 - avg) * np.maximum(grad, 0.25), 0.0, 1.0)
    return out




def _process_min_wall(study):
    """The thinnest wall the study's powder-bed or resin process forms (mm),
    or None for any other process (FDM's walls are its extrusion widths)."""
    proc = getattr(study, "process", None)
    kind = str(getattr(proc, "kind", "") or "").lower()
    from .processcheck import POWDER, RESIN, rules_for
    if kind not in POWDER + RESIN:
        return None
    return float(rules_for(proc, getattr(study, "material", None))["minWall"])


def _drop_unformed(part, study, cut_ko, min_wall):
    """Where the designed surface meets a keep-out at a slant, the material
    between them tapers to a feather edge, finer than any design grid sees.
    A powder bed or resin vat forms what a ball of its minimum wall's
    diameter sweeps (processcheck._walls); a feather edge reaching further
    than that wall from the rest does not form, or breaks off in
    depowdering (the robot wrist link's, 12 mm^3 reaching 1.3 mm at a J6
    driver bore). Those pieces are cut from the part, so it ends there as
    it will print. Only the designed material: a drawn shape cut thin by a
    keep-out is the designer's, and stays for processcheck to report.
    Returns (part, [{volumeMm3, reachMm, at}])."""
    out = []
    # what is left behind a dropped edge can be thin again (material wedged
    # between two keep-outs nearer than the wall): a few rounds
    for _ in range(3):
        part, more = _drop_unformed_once(part, study, cut_ko, min_wall)
        out += more
        if not more:
            break
    return part, out


def _drawn_unformed(study, kos, pts, p, min_wall) -> bool:
    """Whether the drawn shapes alone, less the cut keep-outs, leave
    material at the cells `pts` that a ball of `min_wall` diameter cannot
    sweep: a sliver the designer drew, which is theirs to resolve
    (processcheck names it). Read on the drawn shapes' own exact distance,
    on the delivered part's grid round the cells. False when the drawn
    shapes alone form there: then a piece the part cannot form is the
    designed material's doing, even where its own cells sit within a wall
    of the formed part. The MJF wrist link's J6 mount boss (2026-11-24):
    designed material lapped the boss's rim under the J6 servo's keep-out,
    a 0.59 mm piece reaching 1.3 mm whose far cells were the boss's skin,
    so it was left as drawn and failed the process check, while the boss
    alone is a 2.4 mm ring."""
    if not len(pts) or not study.preserve:
        return False
    r = 0.5 * min_wall
    pad = 2.0 * min_wall + 3.0 * p
    lo, hi = pts.min(axis=0) - pad, pts.max(axis=0) + pad
    ax = [np.arange(a, b + 0.5 * p, p) for a, b in zip(lo, hi)]
    g = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1).reshape(-1, 3)
    sd = np.min([rr.shape.sdf(g) for rr in study.preserve], axis=0)
    if kos:
        sd = np.maximum(sd, -np.min([k.sdf(g) for k in kos], axis=0))
    sd = sd.reshape(tuple(len(a) for a in ax))
    solid = sd < 0
    if not solid.any():
        return False
    core = edt(np.pad(solid, 1))[1:-1, 1:-1, 1:-1] * p > r
    if not core.any():
        return True
    swept = edt(~core) * p <= r + 0.5 * p
    far = edt(~swept) * p
    idx = np.clip(np.rint((pts - lo) / p).astype(int), 0, np.array(solid.shape) - 1)
    at = solid[tuple(idx.T)]
    return bool(at.any() and far[tuple(idx.T)][at].max() > min_wall + p)


def _drop_unformed_once(part, study, cut_ko, min_wall):
    import manifold3d as m3d
    from skimage.measure import marching_cubes

    from .processcheck import _choose_pitch, _grid, _unformed
    from .shapes import trimesh_from_manifold
    from .sharp import exact_manifold
    from .voxels import wall_thickness

    mesh = trimesh_from_manifold(part)
    if not len(mesh.faces):
        return part, []
    p = _choose_pitch(np.asarray(mesh.extents, float), min_wall)
    if p > 0.5 * min_wall + 1e-9:
        return part, []
    solid, origin = _grid(mesh, np.eye(3), None, p, pad=4)
    w = wall_thickness(solid, p, cap_mm=4.0 * min_wall, limit_mm=min_wall, spots=0, thin_cells=True)
    pieces, _, _ = _unformed(solid, w.get("thinCells"), p, min_wall, min_wall + p, cells=True)
    if not pieces:
        return part, []
    drawn = [r.shape for r in study.preserve]
    kos = [r.shape for r in cut_ko]
    cut, out = np.zeros(solid.shape, bool), []
    for u in pieces:
        pts = origin + (u["cells"] + 0.5) * p
        # touching a keep-out (within a minimum wall of its face), and designed
        near = np.min([k.sdf(pts) for k in kos], axis=0) < min_wall + p
        mine = ~(np.min([s.sdf(pts) for s in drawn], axis=0) < 0) if drawn else np.ones(len(pts), bool)
        # the designed cells must themselves reach past the wall: a drawn
        # sliver's piece also takes in the designed surface beside it, a
        # cell deep, which only rounds
        if near.any() and mine.any() and (u["cellReach"][mine].max() > min_wall + p
                                          or not _drawn_unformed(study, kos, pts[~mine], p, min_wall)):
            # its designed cells (the cut below leaves the drawn shapes whole)
            cut[tuple(u["cells"][mine].T)] = True
            out.append({"volumeMm3": round(float(mine.sum() * p ** 3), 2), "reachMm": u["reachMm"],
                        "at": [round(float(c), 2) for c in pts[mine].mean(axis=0)]})
    if not out:
        return part, []
    # Cut along what the ball sweeps, not round the pieces' cells: the
    # surface at a ball's radius from the cells a ball fits in (the opening's
    # own boundary) meets the printed surface tangentially, a round, where a
    # cut round the cells left a new knife edge to peel again. Only near the
    # pieces, and running out from them: the full cut within a cell of a
    # piece, a cell shallower for each cell further, so its end is a ramp
    # into the surface. (It used to end at the edge of a mask two cells
    # round the pieces, a staircase wall through whatever thin material ran
    # on past it: 8 mm of the wrist yoke's 13 mm of crease on one part, 38
    # of 50 mm on the part its eval failed on.)
    r = 0.5 * min_wall / p
    core = edt(np.pad(solid, 1))[1:-1, 1:-1, 1:-1] > r
    far = edt(~core).astype(np.float32) - r
    away = edt(~cut).astype(np.float32)
    f = np.pad(np.clip(far, -2.0, 2.0) - np.maximum(away - 1.0, 0.0), 2, constant_values=-2.0)
    if f.max() <= 0.0:
        return part, []
    # the ramp is whole cells deep and the clip whole cells high, so the
    # field lands on the level exactly at grid points, where marching cubes
    # joins sheets at a vertex: not a manifold, and the cut was silently
    # skipped (the MJF wrist link's horn-bore skin, 2123 cells, 329 zeros)
    f[f == 0.0] = -1e-3
    v, faces, _, _ = marching_cubes(f, 0.0)
    v = origin + (v - 2 + 0.5) * p
    blob = m3d.Manifold(m3d.Mesh(vert_properties=v.astype(np.float32), tri_verts=faces[:, ::-1].astype(np.uint32)))
    if blob.status() != m3d.Error.NoError:
        raise ValueError(f"the cut along the ball's sweep is not a solid ({blob.status()})")
    if blob.is_empty():
        return part, []
    if drawn:
        blob = blob - m3d.Manifold.batch_boolean([exact_manifold(r.shape) for r in study.preserve], m3d.OpType.Add)
    return part - blob, out


# The drawn (preserved) shapes are exact: the boolean union adds them as
# drawn. In the field each stands a hair under its own surface (`_drawn_level`), the
# fillet meets it drawn DRAWN_INSET fine cells inside so the mesh leaves the
# face at an angle. (A second fillet on a grid of its own over the seam was
# tried on 2026-12-31: its own noise showed more than what it covered.)
DRAWN_INSET = float(os.environ.get("LOADPATH_DRAWN_INSET", "0.6"))
DRAWN_SINK = 0.05    # design cells: twice how far the upsampled field rises over a flat drawn face (lug, 0.03 mm at 1.2)


# A member's shoulder at a drawn shape is a stepped section: its stress
# concentration falls with the fillet's radius over the member's thickness
# (Peterson's stepped bar: Kt ~1.7 at r/d 0.1, ~1.4 at 0.25, flattening
# past it). A fixed blend left a 6 mm member a radius under 1 mm into its
# boss; the blend is sized so its tightest radius is FILLET_SHARE of the
# thickness of the member arriving, never under the study's own blend and
# reaching no further than FILLET_REACH member thicknesses.
FILLET_SHARE = float(os.environ.get("LOADPATH_FILLET_SHARE", "0.25"))
FILLET_KMAX = 12.0   # mm: the widest blend, whatever the member


def _member_distance(dm, sd, step):
    """Distance to the body as it stands out of the drawn shapes. The field holds the shapes too, so beside one `dm` is
    the shape's own distance over again and a smooth union would round half a corner: there it is read from the
    material outside the shape instead."""
    out = (dm < 0) & (sd > 0.5 * step)
    if not out.any():
        return dm
    far = ndimage.gaussian_filter((edt(~out) - 0.5) * step, 1.0)
    c = np.clip((sd - dm) / step, 0.0, 1.0)              # 1 where the member is the nearer
    return c * dm + (1.0 - c) * np.maximum(dm, far)


def _stress_sized_k(dm, step, k0, sd=None, within=None):
    """Per fine cell, the blend width k (mm) whose tightest radius (0.2526 k,
    _g2_union) is FILLET_SHARE of the thickness of the member nearest it.

    Only where the member's surface crosses the drawn one at an angle (a
    corner to fill): where the two run side by side (a body wrapping a
    drawn ring) a smooth union inflates the pair by up to 0.2 k, so a wide
    blend there stood the body proud of the ring and left a ledge at its
    ends (arm link shoulder boss). There it fades to none: the drawn shape is
    in the field itself (`_drawn_level`), so a base blend only coated it
    (4 to 15% of a small part's mass)."""
    depth = np.clip(-dm, 0.0, None)
    if sd is not None:
        # a member's own thickness, not the drawn shape's, inside the design space
        depth[(sd < 0) | (False if within is None else ~within)] = 0.0
    kmax = max(float(k0), FILLET_KMAX)
    rad = int(np.ceil(kmax / step))
    thick = 2.0 * ndimage.maximum_filter(depth, size=2 * rad + 1, mode="constant")
    k = np.clip(FILLET_SHARE * thick / 0.2526, float(k0), kmax)
    if sd is not None:
        ga, gb = np.gradient(dm, step), np.gradient(sd, step)
        dot = sum(a * b for a, b in zip(ga, gb))
        na = np.sqrt(sum(a * a for a in ga)) * np.sqrt(sum(b * b for b in gb))
        cos = np.where(na > 1e-9, dot / np.maximum(na, 1e-9), 0.0)
        # side by side (cos near 1) -> none; crossing at 60 deg or more -> full
        w = np.clip((0.95 - cos) / 0.45, 0.0, 1.0)
        # and only near a member: material out of the drawn shape, inside the
        # design space (`within`). At the shape's own rim the two also part,
        # where the field runs on through the boundary: a lug's bosses stood
        # 0.2 mm proud of their cylinders at both ends
        out = (dm < 0) & (sd > 1.5 * step)
        if within is not None:
            out &= within
        w *= np.clip(2.0 - 2.0 * edt(~out) * step / k, 0.0, 1.0) if out.any() else 0.0
        w = ndimage.gaussian_filter(w, 2.0)
        k = np.maximum(w * k, 1e-3 * step)
    return k


# Where a keep-out (a bore, a slot, a part's way in) crosses the generated
# body, an exact cut leaves a knife edge all round its rim: sharp to the
# hand, a feather edge wherever the body meets the keep-out at a shallow
# angle (thinner than the process prints, so it chips or curls), and a rim
# the slicer and the eye both read as broken. The field is cut first with a
# G2 round instead (sdf_kit.soft_subtract's rule, in the pipeline), so the
# exact cut afterwards only trims the fit. The round's size is physics:
# - a free rim (nothing bears on it): FILLET_SHARE of the thickness of the
#   member it ends, as at a drawn shape (Peterson: little gained past 0.25 t);
# - a bearing rim (a load or support acts there: a pin's bore, a screw's
#   clamp face): an edge break of RIM_BEARING_SHARE x t. A round there is
#   lost contact: r off each end of a bore of length t shortens its bearing
#   by 2r, and the bearing stress rises by 1 / (1 - 2r/t): +25% at 0.1 t;
# - beside a drawn shape the drawn shape's own edge stands (the body runs
#   flush to it), so the round fades to the edge break there.
# Never under 2 fine cells (the field cannot hold a tighter one) and never
# past the cut: it only removes material, and only within k of the rim.
SOFT_CUT = os.environ.get("LOADPATH_SOFT_CUT", "1") != "0"
RIM_BEARING_SHARE = float(os.environ.get("LOADPATH_RIM_BEARING_SHARE", "0.1"))


def _bearing_shapes(study):
    """The shapes loads and supports act on: their rims keep an edge break only."""
    regions = {r.id: r.shape for r in list(study.keep_out) + list(study.preserve)}
    out = []
    things = list(study.supports) + [ld for lc in study.load_cases for ld in lc.loads]
    for t in things:
        sh = getattr(t, "shape", None)
        if sh is None and getattr(t, "region", None) in regions:
            sh = regions[t.region]
        if sh is not None:
            out.append(sh)
    return out


def _soft_cut(fine, dk, keep, step, level, sdfs, bearing, pitch, design=(), env=None):
    """Cut the keep-outs (signed distance `dk`, negative inside) out of the
    field with rounded rims (see SOFT_CUT). `keep` (0..1) marks where the
    body is run flush into a drawn shape's face instead."""
    near = dk < FILLET_KMAX
    if not near.any():
        return fine
    dm = _field_distance(fine, step, level)
    depth = np.clip(-dm, 0.0, None)
    rad = int(np.ceil(4.0 / step))
    # the thickness of the member ending at the rim, read just outside the cut
    # (inside it the field is already thinned by smoothing across the face)
    thick = 2.0 * ndimage.maximum_filter(np.where(dk > 0, depth, 0.0), size=2 * rad + 1, mode="constant")
    kmin = 2.0 * step
    share = np.full(fine.shape, FILLET_SHARE)
    if bearing:
        db = sdfs.min(bearing).reshape(fine.shape)
        w = np.clip((db - pitch) / pitch, 0.0, 1.0)          # bearing within a cell, free two cells out
        share = RIM_BEARING_SHARE + w * (FILLET_SHARE - RIM_BEARING_SHARE)
    k = np.clip(share * thick / 0.2526, kmin, FILLET_KMAX)
    # Only where the body's surface leaves the keep-out's at an angle (a
    # rim): where the body lies along the keep-out's face (a floor under a
    # board's room, a wall beside it) a smooth max of the two shaves the
    # body by 0.2 k, a whole wall's worth at a wall-sized round (the wall
    # box lost 6% of its mass so). There it keeps the least round.
    ga, gb = np.gradient(dm, step), np.gradient(dk, step)
    dot = sum(a * b for a, b in zip(ga, gb))
    na = np.sqrt(sum(a * a for a in ga)) * np.sqrt(sum(b * b for b in gb))
    cos = np.where(na > 1e-9, dot / np.maximum(na, 1e-9), 0.0)
    w = ndimage.gaussian_filter(np.clip((cos + 0.95) / 0.45, 0.0, 1.0), 2.0)
    k = kmin + w * (k - kmin)
    if keep is not None:
        k = kmin + (1.0 - keep) * (k - kmin)
    k = ndimage.gaussian_filter(k, 2.0)
    # smooth max of the body and the cut: -(G2 union of -dm and dk)
    du = -_g2_union(-dm, dk, k)
    width = 2.0 * step
    cut = np.clip(level - du / (2.0 * width), 0.0, 1.0)
    if keep is not None:
        # flush into a drawn face: the field stands, the exact cut ends it
        cut = keep * fine + (1.0 - keep) * cut
    return np.where(near, np.minimum(fine, cut), fine)


def _clear_free_faces(du, dm, preserve, pts, step, inset, level=0.5, design=()):
    """Keep a drawn shape's flat faces that no member stands on clear of the
    fillet: a boss's end face is a seat (a washer, a screw head, a mating
    part), and a blend into a member below it rose over the rim and buried
    the face in a dome. Over such a face the fillet may not rise past its
    plane; past its rim it may, along a 45 degree slope, so the fillet runs
    up to the rim in a ramp and no lip stands over the face. A face a member
    stands on (member material lying on it) is left alone: the fillet there
    is the member's shoulder on the face. Nor is a face on the design
    space's boundary: nothing can stand over it, and clearing it only
    pulled the material wrapping the shape back from its rim in a ledge
    (arm link shoulder boss)."""
    shape = du.shape
    member = (dm < 0).reshape(-1)
    du = du.reshape(-1).copy()
    for sh in _pieces(preserve):
        for at, n, lateral in _flat_faces(sh):
            if design and float(_min_sdf(design, (np.asarray(at, float) + step * np.asarray(n, float))[None])[0]) > 0:
                continue
            s = (pts - at) @ n
            near = (s > -inset - 2.0 * step) & (s < 12.0)
            if not near.any():
                continue
            i = np.nonzero(near)[0]
            lat = lateral(pts[i])
            on = (s[i] > 0) & (s[i] < 1.5 * step) & (lat <= 0)
            if on.any() and member[i[on]].mean() > 0.02:
                continue
            # the allowed side: s <= lat - inset (in the face, the inset
            # plane under it; past the rim a 45 degree ramp)
            a = s[i] - (lat - inset)
            du[i] = _smooth_max(du[i], a, 2.0 * step)
    return du.reshape(shape)


# In fine cells: how far a drawn face stands out where the body covers it, and how far inside the cover's edge it starts to (_cover).
COVER_TOP = 1.0
COVER_START = 1.5


def _past_rims(sd, preserve, design, keep_out, sdfs, step, reach, back=0.5, seats=False):
    """[(cells, the points under them, their shape, the face's normal)]: per drawn end face that is cut flush, the cells beside it (within
    `reach` of its rim) that lie less than `back` steps under its plane or past it, and those points moved to `back` steps under.

    Cut flush: past its plane there is no room beside the rim, the design space ends there or a keep-out begins (a motor's face). With
    `seats`, the faces with room beside them that a keep-out clears instead (under a screw head; a bore through the face clears less than
    half of it). Any other end face stands free in the design space, and the fillet keeps its own edge there."""
    near, out = np.flatnonzero(sd.reshape(-1) < reach + 4.0 * step), []
    p = sdfs.pts[near]
    taken = np.zeros(len(near), bool)
    if design:
        taken |= sdfs.min(design)[near] > 0
    if len(keep_out):
        taken |= sdfs.min(keep_out)[near] < 0
    for sh in _pieces(preserve):
        for at, n, lateral in _flat_faces(sh):
            at, n = np.asarray(at, float), np.asarray(n, float)
            s = (p - at) @ n
            past = np.flatnonzero((s > 0) & (s < 2.0 * step))
            lat = lateral(p[past])
            beside, over = past[(lat > 0) & (lat < 3.0 * step)], past[lat <= 0]
            flush = not len(beside) or taken[beside].mean() > 0.5
            if flush if seats else not flush:
                continue
            if seats and not (len(over) and taken[over].mean() > 0.5):
                continue
            s = s + back * step
            k = s > 0
            k[k] = lateral(p[k]) < reach
            out.append((near[k], p[k] - s[k, None] * n, sh, n))
    return out


def _cells_at(pts, sdfs, shape, step):
    ijk = np.clip(np.rint((pts - sdfs.origin) / step).astype(int), 0, np.array(shape) - 1)
    return np.ravel_multi_index(tuple(ijk.T), shape)


def _cover(du, sd, preserve, design, keep_out, sdfs, step, r, inset, clearance):
    """The drawn shapes' signed distance for the union with the body: their faces stand COVER_TOP cells out where the body covers them and
    `inset` inside (where they add nothing) where they are bare, and run on past an end face that is cut flush (_past_rims).

    A fillet runs out onto a drawn face almost side by side with it, so there a hundredth of a millimetre moves the cover's edge by half a
    millimetre: it wandered, worst along a boss's rim, which it crossed back and forth (torn crescents up to a millimetre deep under a face a
    washer sits on: 58% of the bell crank's pivot rim). So the cover's footprint on the drawn faces is settled first, with no gap in it that
    has no room for a fillet of the blend's radius `r`: a strip left bare between the cover and the rim is covered when it is narrower than
    `r`, and one between two members on the same boss when it is narrower than two of them. A face no member reaches stays bare and exact. The
    cover then leaves the drawn face at an angle, never as a skin thinner than a cell."""
    shape = du.shape
    ext, past = sd.reshape(-1).copy(), np.zeros(sd.size, bool)
    foot = np.arange(sd.size)                       # past a rim a cell takes what the cell under it, in the face's plane, has
    for i, q, sh, _ in _past_rims(sd, preserve, design, keep_out, sdfs, step, r):
        ext[i] = np.minimum(ext[i], sh.sdf(q))
        past[i] = True
        foot[i] = _cells_at(q, sdfs, shape, step)
    # past a seat a keep-out clears, the body beside it is the wall of the clearance: read on, so that wall closes the same way
    high = np.zeros(sd.size)                        # mm past such a seat
    for i, q, sh, n in _past_rims(sd, preserve, design, keep_out, sdfs, step, r, seats=True):
        up = (sdfs.pts[i] - q) @ n - 0.5 * step
        i, q, up = i[(up > 0) & (up < r)], q[(up > 0) & (up < r)], up[(up > 0) & (up < r)]
        ext[i], high[i] = sh.sdf(q), up
    ext, past, high = ext.reshape(shape), past.reshape(shape), high.reshape(shape)
    band = (ext > 0.5 * step) & (ext <= 1.7 * step)     # the cells lining the drawn faces: a cover thinner than half a cell is none
    face = band & ~past
    seen = face & (du < 0)
    if not seen.any():
        return ext + inset

    # up to the rim, straight along the face's normal: a strip left bare over the cover
    under = seen.reshape(-1).copy()
    for i, q, _, n in _past_rims(sd, preserve, design, keep_out, sdfs, step, r, back=r / step):
        up = (sdfs.pts[i] - q) @ n
        for h in np.arange(0.0, r, step):
            under[i] |= seen.reshape(-1)[_cells_at(q + h * n, sdfs, shape, step)] & (up >= h)
    under = under.reshape(shape) & band
    # and between members: closed by a ball of the blend's radius along the face
    bare = band & (edt(~under) * step > r)
    into = edt(~bare) * step - r if bare.any() else np.full(shape, np.inf)
    reach = (8.0 if high.any() else 2.0 * COVER_START) * step       # past the ends of the clips below
    e = np.where(into > 0, np.minimum(into, reach), -np.minimum(edt(~seen) * step, reach))      # mm inside the footprint's edge
    # smoothed along the face, then carried out from it
    share = ndimage.gaussian_filter(face.astype(float), 1.5)
    e = ndimage.gaussian_filter(np.where(face, e, 0.0), 1.5) / np.maximum(share, 1e-6)
    e = e[tuple(edt(~face, return_distances=False, return_indices=True))].reshape(-1)[foot].reshape(shape)
    out = np.clip(e - COVER_START * step, -inset, COVER_TOP * step)
    # (over a seat left bare nothing stands: the keep-out takes what lies further in than this. Within `clearance` of the keep-out the field
    # takes what stands at that distance, so a wall thinner than it would be lost again)
    wall = np.clip(np.minimum(e - COVER_START * step, r - high), -6.0 * step, clearance + COVER_TOP * step)
    return ext - np.where(high > 0, wall, out)


HELD = 0.5           # density beside a drawn shape from which its edge cells stay as full as analysed: the surface's level


def _filter_shed(domain: Domain, min_member, preserve):
    """The density the optimizer's filter leaves round the cells of the drawn shapes (`preserve`) when nothing grows beside them, on
    the level `simp.boundary_field` gives the surface; its largest, with the filter cut short at the design space's edge. The cells
    the domain pins under a load are grown material, not drawn: counted here, a shelf's top was taken for a boss's spill and came out
    dished 1.6 mm."""
    from .simp import GridFilter, filter_radius

    r = filter_radius(domain, min_member)
    h = GridFilter(domain, r)
    drawn = domain.preserve & (_min_sdf(preserve, domain.mesh.elem_centers()) < 0.5 * domain.pitch)
    f = (h @ drawn.astype(float)) / h.sum()
    return domain.full_grid(np.clip(0.5 + r / domain.pitch * (f - 0.5), 0.0, 1.0))


def _without_shed(grid, domain: Domain, preserve, min_member):
    """The field without what the density filter alone sheds round the drawn shapes: 0.14 in a cell beside a boss, 0.57
    where the design space ends at it. That is not material that grew. Meshed, it stood 1 mm proud of an arm link's
    shoulder boss and was cut flat by the design box. A cell keeps its density within a cell of more than the shapes
    account for; elsewhere it takes the shape's own level where that is less."""
    shed = _filter_shed(domain, min_member, preserve)
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in grid.shape], indexing="ij"), -1).reshape(-1, 3)
    sd = _min_sdf(preserve, domain.origin + (idx + 0.5) * domain.pitch).reshape(grid.shape)
    out = (sd >= 0.25 * domain.pitch) & (shed > 0)
    grew = np.where(sd < 0.25 * domain.pitch, 0.0, (grid - shed) / np.maximum(1.0 - shed, 1e-9))
    keep = _ease01(ndimage.maximum_filter(grew, 3, mode="nearest") / HELD)
    level = np.minimum(grid, np.clip(0.5 - DRAWN_SINK - sd / domain.pitch, 0.0, 1.0))
    return np.where(out, level + (grid - level) * keep, grid)


def _drawn_level(grid, domain: Domain, preserve):
    """The field with each drawn shape at its own surface: cells in it, or whose centre is within a
    quarter cell outside, take the density that puts the 0.5 level DRAWN_SINK under the drawn face.

    As analysed those cells are full whatever part of them the shape covers, so the mesh stood up to
    half a cell proud of the face, as steps that stopped short of its ends (the ring on a handlebar
    mount). Emptying them instead and carrying the field in from the neighbours (2e7cb87a to
    2026-12-31) broke a skin thinner than a cell into flakes: 18 to 64% of the rim of a bell crank's,
    a hook's and an arm link's bosses read ragged (`transitions`), 4 to 37% like this, and the coat
    round them weighed up to 5% of the part (six parts, one saved field each, same strength).
    What is left ragged is mostly a member running out thin on a boss's flush face."""
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in grid.shape], indexing="ij"), -1).reshape(-1, 3)
    sd = _min_sdf(preserve, domain.origin + (idx + 0.5) * domain.pitch).reshape(grid.shape)
    own = sd < 0.25 * domain.pitch
    level = np.clip(0.5 - DRAWN_SINK - sd / domain.pitch, 0.0, 1.0)
    # Where grown material stands against the shape, its edge cells stay as full as analysed, from half full beside
    # them (the level the surface is drawn at) on: at the shape's own level they were a notch in a leg that a boss
    # with a thin wall is buried in, and a dent in its skin (engine bracket, 1.3 mm of wall, 2.6 mm cells).
    out = (~own).astype(float)
    near = ndimage.gaussian_filter(out, 0.7, mode="nearest")
    beside = ndimage.gaussian_filter(np.where(own, 0.0, grid), 0.7, mode="nearest") / np.maximum(near, 1e-9)
    level += (1.0 - level) * _ease01(np.where(near > 0.05, beside, 0.0) / HELD)
    return np.where(own, level, grid)


def _isosurface(domain: Domain, xphys: np.ndarray, o: ReconstructOptions, keep_out=(), min_member=None,
                flush=(), preserve=(), design=(), draft=None, skin=(), bearing=(), mates=(), settle=None,
                wall=None, spots=()):
    grid = domain.full_grid(xphys)
    if preserve and o.fillet and o.blend > 0:
        grid = _drawn_level(_without_shed(grid, domain, preserve, min_member), domain, preserve)
    pad = 3
    # Pad with void, so material that reaches the design space's boundary
    # rounds off just inside it: the exact intersection with the design
    # space then has nothing to cut, and no flat sawn-off faces appear where
    # the box happened to end (the robot arm's wrist yoke had several). Only where a
    # part must sit flush against something (`flush`: its supports, a wall)
    # is the edge replicated, so the material runs on through the boundary
    # and the intersection cuts it off flat there, on purpose (the printed
    # hook's wall face). Two cells of that, then one of void so marching
    # cubes still closes the surface.
    padded = np.pad(grid, pad)
    if flush:
        edge = np.pad(np.pad(grid, pad - 1, mode="edge"), 1)
        idx = np.stack(np.meshgrid(*[np.arange(n) for n in padded.shape], indexing="ij"), -1).reshape(-1, 3)
        centers = domain.origin + (idx - pad + 0.5) * domain.pitch
        # A part seats on a cylinder's end, never on its round side: past a design space face that only touches the side
        # the edge is void like any other, or the side is carried straight out and cut flat there.
        past = (idx < pad) | (idx >= np.asarray(padded.shape) - pad)
        near = np.zeros(len(idx), bool)
        for s in flush:
            d = _grid_min_sdf([s], padded.shape, domain.pitch, centers)
            side = np.abs(s.axis) < 1e-6 if isinstance(s, Cylinder) else np.zeros(3, bool)
            near |= (d < 1.5 * domain.pitch) & ~(past & side).any(axis=1)
        padded = np.where(near.reshape(padded.shape), edge, padded)
    if mates:
        # a face a body sits on: the contact runs on to it, and the exact cut ends it there (mate.py)
        active = np.pad(domain.full_grid(np.ones(domain.mesh.n_elem)) > 0, pad)
        padded = carry_to_face(padded, active, domain.origin - pad * domain.pitch, domain.pitch, mates)
    grid = padded
    # Cubic upsampling: linear interpolation of a voxel field leaves the
    # staircase in the isosurface as faceted terraces.
    fine = np.clip(ndimage.zoom(grid, o.upsample, order=3, mode="nearest", grid_mode=True), 0.0, 1.0)
    # the fine grid's cell centers (see `origin` below), and the shapes'
    # distances on them, computed once for all the steps that follow
    sdfs = _GridSDF(fine.shape, domain.origin - pad * domain.pitch + 0.5 * (domain.pitch / o.upsample),
                    domain.pitch / o.upsample)
    if flush and design and o.seat:
        fine = _seat_on_flush_faces(fine, domain, o.upsample, pad, flush, design, grid=sdfs)
    if o.axial:
        fine = _axial_smooth(fine, grid, o.upsample, debias=bool(o.axial_debias))
    if o.smooth_sigma > 0:
        fine = ndimage.gaussian_filter(fine, o.smooth_sigma)
    if min_member:
        # Every member at the minimum or gone (_hold_members): a member well
        # under it goes, one a little under is built out to it. Smoothing a
        # member that ends inside the design space tapers it to a knife edge,
        # and that sliver is both unprintable and a stress raiser that grew
        # with every refinement of the verification grid (14 -> 58 MPa on the
        # arm link at a flange tip).
        step_ = domain.pitch / o.upsample
        if 0.5 * float(min_member) >= step_:
            opened = _hold_members(fine, step_, float(min_member), o.level)
            fine = _keep_joints(fine, opened, step_, float(min_member), o.level)
    step = domain.pitch / o.upsample
    # zoom(grid_mode=True) maps fine cell centers to coarse cell centers, so
    # fine index i sits at coarse-cell coordinate (i + 0.5) / upsample - 0.5.
    origin = domain.origin - pad * domain.pitch + 0.5 * step
    if preserve and o.blend > 0 and not o.fillet:
        # Fillet the organic body into the preserved geometry: the preserved
        # shapes as a density field that crosses 0.5 at their surface and
        # ramps over `blend` mm, smooth-max'd into the optimized field. Where
        # a member meets a boss the bump fills the crease; elsewhere the
        # preserve field stays under 0.5 and changes nothing. (The exact union
        # in reconstruct() still restores the crisp faces and bores.)
        sd = sdfs.min(preserve).reshape(fine.shape)
        pf = np.clip(0.5 - sd / (2.0 * o.blend), 0.0, 1.0)
        fine = _smooth_max(fine, pf, o.blend_k)
    if design:
        # Round material off where it meets the design space's boundary: a
        # smooth minimum with the envelope's own density field, which is 0.5
        # on the boundary and 1 a cell inside it. Material that runs into the
        # boundary ends there with rounded edges instead of a sawn-off face
        # with sharp ones; material lying along it keeps its full thickness.
        # (A multiplicative fade, tried first, thinned every member lying on
        # a boundary face by half a cell: the arm link's flange plates went
        # from 3.4 to 1.5 mm and failed the member check.)
        sd = sdfs.min(design)
        env = np.clip(0.5 - sd / (2.0 * domain.pitch), 0.0, 1.0)
        if flush:
            near = sdfs.min(flush) < 1.5 * domain.pitch
            env[near] = 1.0
        if preserve and o.fillet and o.blend > 0:
            # Not round a preserved shape either: where a boss runs the full
            # height of the design space, material beside it rounded off
            # just under the boss's crisp end face and left a lip all round
            # its rim (the bell crank's bosses, 40 mm of crease). Within
            # `blend` of preserved geometry the material runs on to the
            # boundary and ends flush with the boss's face, easing back to
            # the rounding further out.
            dp = sdfs.min(preserve)
            env = np.maximum(env, np.clip(2.0 - dp / o.blend, 0.0, 1.0))
        rounded = _smooth_min(fine, env.reshape(fine.shape), 0.5)
        # (it thins a member lying along the boundary by about half a cell:
        # where one so thinned was all that joined two bodies, it stays)
        fine = _keep_joints(fine, rounded, step, float(min_member), o.level) if min_member else rounded
    if preserve and o.blend > 0 and o.fillet:
        # (after the boundary rounding: a fillet made before it was rounded
        # away again where a member's top met a full-height boss, bell crank)
        # Fillet the organic body into the preserved geometry in distance
        # space: the organic surface and the preserved shapes as signed
        # distances, joined by a smooth union of radius about `blend` mm, then
        # back to a density with its 0.5 level on the blended surface. A
        # density-space smooth max (fillet=False, above) only bumps the
        # field by k/4 within a cell or two of the junction, so members still
        # met bosses in a hard crease (the robot arm's wrist yoke, QA 10/28). The
        # exact union in reconstruct() then adds the preserved shapes, which
        # the fillet meets tangentially, so it leaves no crease of its own.
        # (`blend` is the equivalent round: the tightest radius of the blend
        # is 0.29 x it, 0.87 mm at the default 3 mm, close to the 0.86 mm
        # over which PA 12 averages stress at a notch, failure.material_length;
        # G2: the same tightest radius, curvature continuous at its edges)
        sd = sdfs.min(preserve).reshape(fine.shape)
        k = o.blend / 1.2 * G2_SCALE
        inset = DRAWN_INSET * step
        dm = _field_distance(fine, step, o.level)
        dm = _member_distance(dm, sd, step)
        if FILLET_SHARE > 0:
            k = _stress_sized_k(dm, step, k, sd, (sdfs.min(design) < 0).reshape(fine.shape) if design else None)
        du = _g2_union(dm, sd + inset, k)
        cover = _cover(du, sd, preserve, design, keep_out, sdfs, step, o.blend, inset, 0.5 * domain.pitch)
        du = np.minimum(du, _g2_union(dm, cover, np.minimum(k, step)))
        du = _clear_free_faces(du, dm, preserve, sdfs.pts, step, inset, o.level, design)
        # back to density, over the same width the smoothing gave the field
        width = 2.0 * step
        filleted = np.clip(o.level - du / (2.0 * width), 0.0, 1.0)
        # only the fillets, not a second shell of the drawn shape inside
        # it: cut off deep enough inside that the cut's own surface (a
        # cliff in the field, which marching cubes renders ragged) is
        # well clear of the drawn face (at half the inset it lay 0.3 mm
        # under it and showed through as a striped seam)
        filleted[sd < -(inset + 2.0 * step)] = 0.0
        if design:
            # after the boundary rounding, and never past the boundary itself
            filleted = np.minimum(filleted, env.reshape(fine.shape))
        fine = np.maximum(fine, filleted)
    if skin and o.fillet and o.skin_fillet and o.skin_fillet > 0:
        # Blend the organic body into the skin as well: every rib, wall and
        # mount meets the exterior's inside with a fillet of about
        # `skin_fillet` mm, as a moulded part's would, not in a hard
        # inside corner (the touch microphone's interior read as parts
        # stuck on). The skin's field is drawn `inset` inside the skin
        # itself, so the fillets leave its inner face at an angle and the
        # mesh never runs along it (the exact skin goes in afterwards; a
        # surface lying on it welds into slivers). No run-on to the
        # boundary: that filled a push pad's whole cavity.
        sk = sdfs.min(skin).reshape(fine.shape)
        inset = min(0.35, 0.3 * float(o.skin_fillet))
        du = _g2_union(_field_distance(fine, step, o.level), sk + inset, o.skin_fillet * G2_SCALE)
        width = 2.0 * step
        filleted = np.clip(o.level - du / (2.0 * width), 0.0, 1.0)
        # only the fillets: not the inset skin itself, which the exact skin
        # covers (a second shell of mesh inside it, for nothing)
        filleted[sk < -0.5 * inset] = 0.0
        if design:
            filleted = np.minimum(filleted, env.reshape(fine.shape))
        fine = np.maximum(fine, filleted)
    if o.fillet and o.close and o.close > 0:
        # Closing: grow the surface out by `close`, re-distance, and shrink it
        # back. Where the body is convex or flat that returns it unchanged;
        # into a concave edge between two members it leaves a fillet of that
        # radius. Struts meeting at a sharp angle otherwise keep a crease the
        # preserve fillet never sees (the robot arm's upper arm, 51 mm of it once its
        # thrust disk was no longer pinned solid).
        grown = _field_distance(fine, step, o.level) - o.close < 0
        d2 = (edt(~grown) - edt(grown)) * step
        d2 += np.where(grown, 0.5 * step, -0.5 * step)
        # the re-distance is exact only to the grid's cells: smooth it over a
        # cell, or its staircase lands just outside the body as ridges
        closed = ndimage.gaussian_filter(np.clip(o.level - (d2 + o.close) / (4.0 * step), 0.0, 1.0), 1.0)
        if design:
            closed = np.minimum(closed, env.reshape(fine.shape))
        fine = np.maximum(fine, closed)
    if o.fillet and o.round_at:
        # stress-sized rounds at the verified hotspots (study._round_hotspots); a
        # None radius is the member's own thickness, resolved here in place
        for i, (at, r) in enumerate(o.round_at):
            at = np.asarray(at, float)
            if r is None:
                r = member_thickness(fine, origin, step, at, o.level)
                o.round_at[i] = (at, r)
            if r > 0:
                fine = _round_near(fine, origin, step, at, float(r), o.level,
                                   env.reshape(fine.shape) if design else None)
    if STUBS:
        from .stubs import prune

        fine, _ = prune(domain, fine, o.level, pad, o.upsample)
    parting = settled = None
    if draft is not None:
        # Draft for a cast or molded part (manufacture.drafted_distance):
        # every wall leans in by the draft angle going away from the
        # parting plane, so each mold half pulls clear. Done on the smooth
        # field, after every rounding and fillet, so the walls the mesh
        # gets are the drafted ones; it only adds material. Keep-outs and
        # preserved shapes stay exact (the booleans below): bores and
        # bosses are machined after casting or drafted in CAD.
        from .manufacture import DRAFT_MARGIN, DRAFT_MARGIN_STEP, drafted_distance, parting_index

        a, sgn, sides, angle, part_at = draft
        inside = fine >= o.level
        if sides == 2:
            if part_at is None:
                p_idx = parting_index(inside, a)
            else:
                p_idx = int(round((part_at - origin[a]) / step))
            parting = float(origin[a] + p_idx * step)
        else:
            p_idx = None
        dist = _field_distance(fine, step, o.level)
        if settle is not None and inside.any():
            # The surface is smoothed before the walls are leaned, not after:
            # smoothing rounds the ledge where a section steps in just past
            # the parting plane down across it, leaning those walls the wrong
            # way for the other mold half. The lean then starts from the
            # smooth surface's own distance.
            settled = _meshed(np.pad(fine, 1), origin - step, step, o.level, min_member)
            settle(settled)
            dist = _distance_to(settled, dist, origin, step)
        # built DRAFT_MARGIN steeper than asked: meshing reads a wall's
        # draft up to about half a degree shallow (manufacture.DRAFT_MARGIN),
        # more on coarse cells
        angle = angle + DRAFT_MARGIN * max(1.0, step / DRAFT_MARGIN_STEP)
        dd = drafted_distance(dist, a, sgn, sides, p_idx, step, angle)
        width = 2.0 * step
        leaned = np.clip(o.level - dd / (2.0 * width), 0.0, 1.0)
        fine = np.maximum(fine, leaned) if settled is None else leaned
        if design:
            # The design space is a hard limit, so where the part runs
            # along its walls the draft leans in from them instead (the
            # space's largest drafted subset, which only removes), except
            # at the faces the part is held and loaded at, which stay flush.
            env_d = drafted_distance(sdfs.min(design).reshape(fine.shape), a, sgn, sides, p_idx, step, angle,
                                     grow=False)
            # (only at the faces it is held and loaded at: material running
            # on past a preserved boss to the space's wall, as the fillet
            # lets it, came out a sawn-off face with no draft at all, 160
            # mm^2 of the coarse cast arm link's 330 under draft)
            held = [f for f in flush if not any(f is p for p in preserve)]
            if held:
                near = (sdfs.min(held) < 1.5 * domain.pitch).reshape(fine.shape)
                env_d = np.where(near, -np.inf, env_d)
            if preserve and o.fillet and o.blend > 0:
                # beside a drawn boss's end face, square to the draw, the body runs on through the face's plane for the exact trim to
                # cut: ended on the plane itself, the mesh wandered over it and left the rim in saw teeth
                lean = env_d.reshape(-1)
                for i, q, _, n in _past_rims(sdfs.min(preserve), preserve, design, (), sdfs, step, o.blend, back=2.0):
                    if abs(n[a]) > 0.999:
                        lean[i] = lean[_cells_at(q, sdfs, fine.shape, step)]
                env_d = lean.reshape(fine.shape)
            fine = np.minimum(fine, np.clip(o.level - env_d / (2.0 * width), 0.0, 1.0))
    if keep_out:
        # Fade the field to zero at every keep-out surface. Smoothing and
        # upsampling otherwise carry material across a keep-out (a cable
        # channel through the middle of a link), and the exact subtract
        # afterwards leaves a skin a fraction of a millimetre thick wrapped
        # round it: unprintable, and found by the eval suite's member check.
        clearance = 0.5 * domain.pitch
        d = sdfs.min(keep_out)
        fade = np.clip(d / clearance, 0.0, 1.0)
        keep = None
        if (preserve or mates) and o.fillet and o.blend > 0:
            # ...except beside preserved geometry: a pad that bears on a
            # keep-out (a motor face) ends exactly at it, and the faded
            # material round it ended a clearance short, leaving the pad's
            # end standing proud in a step all round (the motor mount's
            # pads and pilot ring). There the exact subtract does the cut.
            keep = np.clip(2.0 - sdfs.min(preserve) / o.blend, 0.0, 1.0) if preserve else np.zeros(d.shape)
            if mates:
                # So does the contact with a body a load comes through, and it
                # ends at the face's edge in a round of `blend` (two cells, or
                # the field cannot hold it): past it the
                # body rounds off itself, and material run on there wrapped it
                # in a torn lip.
                past = rolled_rim(sdfs.pts, fine.shape, step, mates, max(float(o.blend), 2.0 * step), d,
                                  fine.ravel() > o.level, domain.pitch)
                over = np.isfinite(past)
                keep = np.where(over, 1.0, keep)
            fade = np.maximum(fade, keep)
            # For the exact subtract to cut cleanly the material has to run
            # on through the keep-out's face, and the field does not: no
            # design cell touches a keep-out, so within a cell of one the
            # field is only what upsampling and the fillets carried there,
            # and its surface wandered back and forth across the face (a
            # torn rim round a screw head's clearance, flutes up a column
            # beside it). Within the clearance, and on into the keep-out,
            # the field is what stands at the clearance, carried along the
            # keep-out's normal: solid there runs on through the face, void
            # there leaves the gap, and a surface between them crosses the
            # face square.
            band = (d < clearance).reshape(fine.shape)
            if band.any() and not band.all():
                idx = edt(band, return_distances=False, return_indices=True)
                # (the nearest cell changes in steps: smoothed over a cell,
                # or the carried surface is terraced)
                through = ndimage.gaussian_filter(fine[tuple(idx)], 1.0)
                w = (keep * (d > -3.0 * domain.pitch)).reshape(fine.shape) * band
                fine = w * through + (1.0 - w) * fine
            if mates:
                rim = np.where(over, np.clip(o.level - past / (4.0 * step), 0.0, 1.0), 1.0)
                fine = np.minimum(fine, rim.reshape(fine.shape))
        if SOFT_CUT and o.fillet and getattr(o, "soft_cut", True):
            fine = _soft_cut(fine, d.reshape(fine.shape), keep.reshape(fine.shape) if keep is not None
                             else None, step, o.level, sdfs, bearing, domain.pitch, design,
                             env.reshape(fine.shape) if design else None)
        else:
            fine = fine * fade.reshape(fine.shape)
        if design and min_member and 0.5 * float(min_member) >= step:
            room = _member_room(sdfs, design, preserve, keep_out, 0.5 * float(min_member), step)
            if room is not None:
                fine = fine * room.reshape(fine.shape)
        if spots and min_member and 0.5 * float(min_member) >= step:
            fine = fine * _past_openings(fine, d.reshape(fine.shape), sdfs, preserve, spots, step, o.level, float(min_member), clearance)
    if fine.max() < o.level:
        raise ValueError("the optimized density never reaches solid; nothing to mesh")
    seats = []
    if mates and o.fillet and o.blend > 0 and draft is None:
        # the plate behind a face a body sits on comes out whole, with one flat back (seatband.py)
        from .seatband import complete

        fine, seats = complete(fine, sdfs.pts, origin, step, o.level, mates, keep_out, preserve, min_member, wall or 0.0,
                               o.blend, domain.pitch, design)
    wraps = []
    if preserve and o.fillet and o.blend > 0 and draft is None:
        # a drawn mounting plate thinner than a member, carried by the body, has the body round its whole rim
        from .seatband import wrap

        fine, wraps = wrap(fine, sdfs.pts, origin, step, o.level, preserve, design, keep_out, min_member, wall or 0.0,
                           o.blend, domain.pitch)
    # One more layer of void all round: marching cubes leaves the surface open
    # wherever the field is solid on the array's edge, and smoothing, the
    # fillet and the closing above can carry it there through the single
    # void layer of padding. Unseen below ~100k cells; at 845k (0.53 mm
    # cells) the arm link's flush faces came out with 1700 open edges and
    # manifold3d refused the mesh. Where the edge was void this changes
    # nothing.
    fine = np.pad(fine, 1)
    origin = origin - step
    mesh = _meshed(fine, origin, step, o.level, min_member if parting is None else None)
    if seats:
        mesh.metadata["seats"] = seats
    if wraps:
        mesh.metadata["wrapped"] = wraps
    if parting is not None:
        mesh.metadata["parting"] = parting
    return mesh


def _meshed(fine, origin, step, level, min_member=None):
    """The `level` surface of a field on a grid whose outer layer is void."""
    import trimesh
    from skimage.measure import marching_cubes

    # A node sitting exactly on the level puts the surface's crossings on all
    # its edges at the node itself: triangles of no area that merge into
    # edges shared by four faces, which manifold3d refuses. Rare in a
    # smoothed field, but a keep-out's fade is a clipped ramp, and half of a
    # fully solid cell is the level to the last bit (a tilted insertion
    # path's sweep left two such nodes in 1.4M and the whole part failed to
    # mesh). Move those a hair to the void side. "On the level" is as an STL
    # stores it: a crossing within a millionth of a cell of its node lands on
    # the node once the vertices are float32 and welded (the shrouded arm
    # link: 2,964 such triangles where its interior met the skin, 1,887 open
    # edges, at a guard of 1e-6). At 1e-3 the surface moves well under a
    # thousandth of a cell.
    on = np.abs(fine - level) < 1e-3
    if on.any():
        fine = np.where(on, level - 1e-3, fine)
    verts, faces, _, _ = marching_cubes(fine, level, spacing=(step, step, step))
    verts = verts + origin
    mesh = trimesh.Trimesh(verts, faces[:, ::-1], process=True)
    if mesh.volume < 0:
        mesh.invert()
    if min_member:
        # Each vertex's member half-thickness (mm) on this field, before the
        # mesh is smoothed: the deepest point inside within reach of it.
        # _smooth_surface holds members to the minimum with it. Read on the
        # sub-cell surface distance: _field_distance's gradient band runs
        # deep on a member a few cells across (1.44 mm on a rod 1.26 mm in
        # radius), which let the smoothing take an SLS rod (minMember 1.6)
        # to 1.3 mm.
        reach = int(np.ceil(0.5 * float(min_member) / step)) + 1
        depth = np.clip(-_surface_distance(fine, step, level, reach=0.5 * float(min_member) + 2.0 * step),
                        0.0, None)
        half = ndimage.maximum_filter(depth, size=2 * reach + 1)
        ijk = np.rint((np.asarray(mesh.vertices) - origin) / step).astype(int)
        ijk = np.clip(ijk, 0, np.array(fine.shape) - 1)
        mesh.metadata["halfThickness"] = half[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    return mesh


def _distance_to(mesh, dist, origin, step):
    """`dist` (signed distance on a grid, to a surface near `mesh`), read off `mesh`
    itself wherever it matters to a surface: within four cells."""
    from .fields import MeshField

    near = np.argwhere(np.abs(dist) < 4.0 * step)
    out = dist.copy()
    out[tuple(near.T)] = MeshField(mesh, pitch=step, band=6.0 * step)(origin + near * step)
    return out


def _pieces(shapes):
    """`shapes` with each union of separate pieces (the eight bosses one servo mounts on, one region) as those pieces, for what is done
    face by face: read as one shape it has no flat face and no cylinder, and its bosses came out with none of the work on their rims. A
    union whose pieces touch stays whole: its pieces' faces are not all its own."""
    from .shapes import Union

    out = []
    for sh in shapes:
        b = [s.bounds() for s in sh.shapes] if isinstance(sh, Union) else []
        apart = all((np.asarray(b[i][1]) < b[j][0]).any() or (np.asarray(b[j][1]) < b[i][0]).any()
                    for i in range(len(b)) for j in range(i))
        out += _pieces(sh.shapes) if b and apart else [sh]
    return out


def _seat_clearances(study, domain=None, xphys=None, level=0.5):
    """Clearances (they cut the designed material, nothing drawn) over the seats a keep-out stands on: a boss's end face under a screw's
    driver, a hub's face on a servo's horn. Where the keep-out leaves only a ring of the face narrower than a member can be, whatever grows
    onto that ring is a film with a knife edge on one side and a wandering line on the other; the keep-out is taken out to the boss's own
    rim instead, as a spot face is, as far as it reaches. Not where the body stands round three quarters of the ring or more: that is a
    counterbore already, and wider it would only thin the wall (the motor mount's feet: safety factor 7.3 to 6.2)."""
    import copy

    from .shapes import Cylinder

    out = []
    grid = None if domain is None else np.pad(domain.full_grid(np.asarray(xphys, float)), 1)
    ring = float(study.min_member or 3.0)
    for reg in study.preserve:
        if reg.id == "skin":
            continue
        for sh in _pieces([reg.shape]):
            if not isinstance(sh, Cylinder):
                continue
            for at, n in ((sh.p0, -sh.axis), (sh.p1, sh.axis)):
                u = np.cross(n, np.eye(3)[np.argmin(np.abs(n))])
                u /= np.linalg.norm(u)
                t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
                around = np.cos(t)[:, None] * u + np.sin(t)[:, None] * np.cross(n, u)
                rho = sh.r * np.sqrt((np.arange(8) + 0.5) / 8)
                disk = (rho[:, None, None] * around).reshape(-1, 3)
                for r in study.keep_out:
                    def over(s, at=at, n=n, sh=sh, r=r, disk=disk, around=around):
                        rim = r.shape.sdf(at + s * n + sh.r * around)
                        return (r.shape.sdf(at + s * n + disk) < 0).mean() > 0.5 and rim.max() < ring and rim.max() > 1e-3
                    if over(-0.25) or not over(0.25):          # (through the face: a bore in a ring, not what stands on a seat)
                        continue
                    if grid is not None:
                        up = at + 0.5 * domain.pitch * n + (sh.r + 0.5 * domain.pitch) * around
                        stands = ndimage.map_coordinates(grid, ((up - domain.origin) / domain.pitch + 0.5).T, order=1) > 0.5 * level
                        if stands.mean() > 0.75:
                            continue
                    far = 0.25
                    while far < 200.0 and over(far + 0.25):
                        far += 0.25
                    c = copy.copy(r)
                    c.id, c.shape, c.bore = f"{r.id}-seat", Cylinder(at, at + (far + 0.25) * n, sh.r), False
                    c.cuts, c.cuts_declared, c.body, c.wall = False, False, None, None
                    out.append(c)
                    break
    return out


def _past_openings(fine, d, sdfs, preserve, spots, step, level, min_member, clearance):
    """What stands beside the clearances `spots` over a seat, as a 0..1 field: walls a member thick or more, less goes. A body that laps a
    boss a millimetre deep is whole against the boss; once the seat over it is open to the boss's rim, what stands past the seat is a wall
    that thin with nothing behind it, and it came out chewed (the wrist yoke's servo bosses). So the body past the seat's plane is opened by
    a ball `_hold_members`' floor across, the boss counted with it: it ends in the ball's own round level with the seat."""
    r = 0.5 * MEMBER_FLOOR * min_member
    near = sdfs.min(spots).reshape(fine.shape) < min_member + 2.0 * r
    body = np.minimum(_surface_distance(fine, step, level, reach=2.0 * r + step), sdfs.min(preserve).reshape(fine.shape))
    e = np.maximum(body, -d) + r
    core = e <= 0.0
    if not core.any() or not near.any():
        return np.ones(fine.shape)
    far, idx = edt(~core, return_indices=True)
    past = np.where(core, 0.0, far * step + e[tuple(idx)]) - r - OPEN_TOL * step
    # inside the clearance the field runs on for the exact cut: what goes beside it goes with it
    inside = d < clearance
    past = np.where(inside, past[tuple(edt(inside, return_distances=False, return_indices=True))], past) if not inside.all() else past
    return np.where(near, np.clip(1.0 - past / (2.0 * step), 0.0, 1.0), 1.0)


def _flat_faces(shape):
    """The flat faces of a preserved shape, as (point, outward normal,
    lateral) with lateral(p) the distance from p's projection to the face
    (0 on it). Box faces, square or turned, and cylinder end caps;
    anything else has none."""
    from .shapes import Box, OrientedBox

    out = []
    if isinstance(shape, OrientedBox):
        # (what a scan drafts, a hair off the axes: unlisted, its pad got no flat-face handling at all)
        half = 0.5 * shape.size
        for a in range(3):
            others = [i for i in range(3) if i != a]
            def lateral(p, sh=shape, o=others, h=half):
                q = np.abs((p - sh.center) @ sh.R.T)[:, o] - h[o]
                return np.linalg.norm(np.maximum(q, 0.0), axis=1)
            for sign in (-1.0, 1.0):
                n = sign * shape.R[a]
                out.append((shape.center + half[a] * n, n, lateral))
    elif isinstance(shape, Cylinder):
        def lateral(p, sh=shape):
            d = p - sh.p0
            radial = np.linalg.norm(d - (d @ sh.axis)[:, None] * sh.axis, axis=1)
            return np.maximum(np.maximum(radial - sh.r, sh.r_inner - radial), 0.0)
        out += [(shape.p0, -shape.axis, lateral), (shape.p1, shape.axis, lateral)]
    elif isinstance(shape, Box):
        for a in range(3):
            others = [i for i in range(3) if i != a]
            def lateral(p, sh=shape, o=others):
                q = p[:, o]
                return np.linalg.norm(np.maximum(np.maximum(sh.lo[o] - q, q - sh.hi[o]), 0.0), axis=1)
            for sign, at in ((-1.0, shape.lo), (1.0, shape.hi)):
                n = np.zeros(3)
                n[a] = sign
                out.append((at, n, lateral))
    return out


def _run_out(d, d0, width):
    """Height above a face for a surface standing `d` off it: 0 up to `d0` (which may lie behind the face), untouched
    from `d0 + width`, leaving the face with no slope and joining the rest with no change of slope or curvature."""
    u = np.clip((d - d0) / width, 0.0, 1.0)
    a = (d0 + width) / width
    c4 = 3.0 * a - 2.0
    c3, c2 = -(1.0 + 8.0 * c4) / 3.0, 1.0 + 2.0 * c4
    return np.where(d < d0 + width, width * u * u * (c2 + u * (c3 + u * c4)), d)


def _ease01(x):
    x = np.clip(x, 0.0, 1.0)
    return x**3 * (10.0 - 15.0 * x + 6.0 * x * x)


def _snap_to_flat_faces(mesh, preserve, reach: float, spread: float, proud: float = 0.0):
    """Run the organic surface out onto a preserved shape's flat face where
    it comes alongside it, facing the same way, within `reach` (mm).

    The density field resolves a millimetre at best, so where the body runs
    on flush with a boss's end face its surface lands a fraction of a
    millimetre off the face, and the exact union leaves the boss's rim
    standing in a hairline step all round (the robot arm's turret: 70 mm of crease
    round its J1 hub's mating face, and the body half a millimetre proud of
    that face where the fillet had bulged past it). Half a `reach` under the
    plane goes onto it, and the next three rise to meet it with no slope
    (`_run_out`): a surface meeting the plane at a small angle crosses it
    along a line that wanders with every hundredth of a millimetre, a crumbled
    edge (bell crank), and one arriving with no angle leaves no edge to see.
    Past the face's own footprint the move eases off over `spread` mm. Up to
    `proud` mm outside the plane is taken as lying on it."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    v = np.asarray(mesh.vertices, float).copy()
    vn = np.asarray(mesh.vertex_normals, float)
    d0, width = 0.5 * reach, 3.0 * reach
    moved = False
    u = np.asarray(mesh.edges_unique)
    edges = coo_matrix((np.linalg.norm(v[u[:, 0]] - v[u[:, 1]], axis=1) + 1e-12, u.T), shape=(len(v), len(v))).tocsr()
    edges = edges + edges.T
    planes = []                                               # (coplanar faces as one: one by one, each moved it again)
    for sh in _pieces(preserve):
        for at, n, lateral in _flat_faces(sh):
            same = next((p for p in planes if p[1] @ n > 1.0 - 1e-9 and abs((at - p[0]) @ n) < 1e-6), None)
            if same:
                same[2].append(lateral)
            else:
                planes.append((at, n, [lateral]))
    for at, n, laterals in planes:
        d = (at - v) @ n                                      # depth under the plane
        # only ever out onto the plane, adding material: moving a surface
        # in onto it thins whatever stands on the face (the motor mount's
        # web over a bolt boss: SF 3.35 -> 2.73)
        near = (d > -proud) & (d < d0 + width)
        face = near & (vn @ n > 0.85)                         # within 32 degrees of facing the same way
        if not (face & (d < d0)).any():
            continue
        # the walls beside what faces the plane move with it, fading over three cells down them: by each vertex's own
        # normal, the foot of a wall stayed behind while the floor beside it rose, and the skin folded over between them
        # (motor mount, flakes where a pad's web meets the pilot ring)
        along = dijkstra(edges, indices=np.nonzero(face)[0], limit=4.0 * reach, min_only=True) / reach
        near &= along < 4.0
        lat = np.full(len(v), np.inf)
        lat[near] = np.min([lateral(v[near]) for lateral in laterals], axis=0)
        on = face & (d < d0) & (lat < reach + max(spread, 4.0 * reach))
        i = np.nonzero(near & (d != 0))[0]
        if not on.any() or not len(i):
            continue
        to = _run_out(d[i], d0, width)
        to[to < 0.003 * reach] = 0.0                          # on the plane, not a hair under it
        # (fully for a cell past the edge too: a vertex left a hundredth of a millimetre off is still a step)
        w = _ease01(1.0 - (lat[i] - reach) / max(spread, 4.0 * reach))
        w *= _ease01((4.0 - along[i]) / 3.0)
        # (deeper, only as the approach to where it does reach the face: a top standing clear under it stays)
        w *= _ease01((10.0 - cKDTree(v[on]).query(v[i], distance_upper_bound=11.0 * reach)[0] / reach) / 5.0)
        v[i] += (w * (d[i] - to))[:, None] * n
        moved = moved or bool((w > 0).any())
    if moved:
        mesh.vertices = v
    return mesh


FOOT_SINK = 0.35     # field steps: how far inside a drawn cylinder a fillet starts to be run out onto it. Short of the
                     # body's own skin there (0.75), so what covers the bare side beyond the fillet stays under 0.05 mm
FOOT_RISE = 5.0      # field steps of height the run-out takes to rejoin the fillet


def _run_out_on_cylinders(mesh, preserve, step: float):
    """Bring the foot of each fillet down onto a drawn boss's side with no slope.

    The body stands a fraction of a step inside a drawn shape so that no film of it covers the exact face; the fillet
    therefore comes through that face partway up, at 8 degrees and more, a line that can be seen all round (hook eye,
    arm link). Heights over the cylinder are mapped so the fillet leaves the face itself with no slope (`_run_out`),
    within six steps of where a member stands on it and easing off towards the boss's ends."""
    from scipy.spatial import cKDTree

    d0 = FOOT_SINK * step
    width = FOOT_RISE * step
    for sh in _pieces(preserve):
        if not isinstance(sh, Cylinder):
            continue
        v = np.asarray(mesh.vertices, float)
        w = v - sh.p0
        t = w @ sh.axis
        q = w - t[:, None] * sh.axis
        rho = np.linalg.norm(q, axis=1)
        h = rho - sh.r
        end = np.minimum(t, np.linalg.norm(sh.p1 - sh.p0) - t)
        stands = (end > 0) & (h > 0.3 * step) & (h < 4.0 * step)
        i = np.nonzero((end > 0) & (h > -3.0 * step) & (h < width - d0))[0]
        if not stands.any() or not len(i):
            continue
        near = cKDTree(v[stands]).query(v[i], distance_upper_bound=7.0 * step)[0]
        hi = h[i]
        # (a hundredth of a step under the face where flat on it, so the exact union has no coincident skins to part)
        to = np.where(hi < -d0, hi + d0, _run_out(hi, -d0, width))
        to -= 0.01 * step * (1.0 - np.clip((hi + d0) / width, 0.0, 1.0)) ** 3
        s = _ease01(end[i] / (3.0 * step)) * _ease01((6.0 - near / step) / 3.0)
        v = v.copy()
        v[i] += (s * (to - hi) / np.maximum(rho[i], 1e-9))[:, None] * q[i]
        mesh.vertices = v
    return mesh


def _solid_pieces(man):
    """`man` without the sheets a boolean leaves where two copies of one
    surface nearly coincide, or None when nothing
    is left: a piece whose mean thickness, 2 V / A, is under the length STEP
    export welds at (step.WELD) is a sheet."""
    import manifold3d as m3d

    from .step import WELD

    keep = [b for b in man.decompose() if 2.0 * b.volume() > WELD * b.surface_area()]
    if not keep:
        return None
    return keep[0] if len(keep) == 1 else m3d.Manifold.batch_boolean(keep, m3d.OpType.Add)


class _Repairs:
    """What each repair of the part added and took away after it was cut to
    its drawn shapes, for the STEP file (_attach_plan). Read across one
    repair at a time: _join_slivers rounds the whole part to float32 in
    between, and a difference across it is mostly micron sheets over every
    face (the SO-101 rotation link: 1,006 of 1,011 pieces)."""

    def __init__(self):
        self.added = self.removed = None

    def note(self, before, after):
        if after is before:
            return after
        for name, d in (("added", after - before), ("removed", before - after)):
            d = _solid_pieces(d)
            if d is not None:
                old = getattr(self, name)
                setattr(self, name, d if old is None else old + d)
        return after


def _attach_plan(mesh, study, organic, repairs=None):
    """Remember how the part was built, exact shapes and all, for STEP
    export (step.py): ((organic & envelope) - clearance keep-outs | preserved)
    - cutting keep-outs. `repairs` (_Repairs): what was added after those
    cuts joins the organic body (so it is decimated with it, and no gap opens
    between them), and again after a clearance zone's cut where it stands in
    one; what was taken away goes last. Without them the file held the
    design before its repairs: a belt tensioner whose arm is joined to its
    boss by a bar was exported in two pieces."""
    from .shapes import MeshShape, Union
    from .sharp import Exact, Op, Organic
    from .step import attach_plan

    def one(shapes):
        return shapes[0] if len(shapes) == 1 else Union(shapes)

    added, removed = (repairs.added, repairs.removed) if repairs is not None else (None, None)
    if added is not None:
        organic = organic + added
    org = Organic(None, ["organic"], mesh=trimesh_from_manifold(organic))   # a trimesh: parts cross processes
    env = list(study.design_space) + [r.shape for r in study.preserve]
    p = Op("intersect", [org, Exact(one(env), "envelope")])
    clear_ko = [r.shape for r in study.keep_out if not getattr(r, "cuts", True)]
    cut_ko = [r.shape for r in study.keep_out if getattr(r, "cuts", True)]
    if clear_ko:
        p = Op("subtract", [p, Exact(one(clear_ko), "keep-out")])
        if added is not None:
            from .sharp import exact_manifold

            inside = _solid_pieces(added ^ exact_manifold(one(clear_ko)))
            if inside is not None:
                p = Op("union", [p, Exact(MeshShape(trimesh_from_manifold(inside)), "repair")])
    if study.preserve:
        pres = one([r.shape for r in study.preserve])
        p = Op("union", [p, Exact(pres, "preserve")])
        p.keep_with = pres
    if cut_ko:
        keep = getattr(p, "keep_with", None)
        p = Op("subtract", [p, Exact(one(cut_ko), "keep-out")])
        skin = [r.shape for r in study.preserve if r.id == "skin"]
        if skin and any(not r.bore for r in study.keep_out if getattr(r, "cuts", True)):
            bores = [r.shape for r in study.keep_out if getattr(r, "cuts", True) and r.bore]
            sk = Exact(skin[0], "skin")
            p = Op("union", [p, Op("subtract", [sk, Exact(one(bores), "keep-out")]) if bores else sk])
        if keep is not None:
            p.keep_with = keep
    if removed is not None:
        keep = getattr(p, "keep_with", None)
        p = Op("subtract", [p, Exact(MeshShape(trimesh_from_manifold(removed)), "repair")])
        if keep is not None:
            p.keep_with = keep
    attach_plan(mesh, p)


PINCH_R = 0.08


def _stl_pinches(part):
    """`part` as an STL stores it (float32, welded by position) and the
    edges of it that are not on exactly two faces: kissing edges, and slits
    a weld opens. Returns (welded positions, (n, 2) vertex pairs into them,
    their length together in mm). _stl_bad_edges: trimesh's weld and an
    axis-0 unique here took 13 GB on the speaker's cooling part."""
    mg = part.to_mesh64() if hasattr(part, "to_mesh64") else part.to_mesh()
    faces = np.asarray(mg.tri_verts, np.int64)
    if not len(faces):
        return np.zeros((0, 3)), np.zeros((0, 2), np.int64), 0.0
    if os.environ.get("LOADPATH_DIAG"):
        import sys

        vp = np.asarray(mg.vert_properties, float)[:, :3]
        area = 0.5 * np.linalg.norm(np.cross(vp[faces[:, 1]] - vp[faces[:, 0]], vp[faces[:, 2]] - vp[faces[:, 0]]), axis=1)
        print(f"pinch read: {len(faces)} triangles, {int((area < 0.005).sum())} under 0.005 mm2, "
              f"{int((area < 1e-4).sum())} under 1e-4 mm2", file=sys.stderr, flush=True)
    bad, wv = _stl_bad_edges(np.asarray(mg.vert_properties, float)[:, :3], faces)
    return wv, bad, float(np.linalg.norm(wv[bad[:, 0]] - wv[bad[:, 1]], axis=1).sum())


# pinches tried one at a time in a round whose necks, together, did not help
PINCH_SINGLY = 12


def _fill_pinches(part, rounds: int = 6, clip=None, keep_out=None, hold=None):
    """Join bodies that touch along an edge or at a point (balls PINCH_R, then 1.5x larger each round a
    contact is left). manifold3d keeps
    such a contact on separate vertices, so the part is closed in memory,
    but an STL has no topology and every reader welds the two by position:
    a non-manifold edge, and a slicer or printability check reads the file
    as not watertight (the touch microphone's pad: 26 edges where the exact
    skin met the optimized interior along a line). A ball of PINCH_R mm at
    each such edge unites the two into a neck. `clip` (a manifold) bounds
    the balls: the envelope less the keep-outs, so a neck never puts
    material in a keep-out or proud of a preserved skin. A contact on a
    keep-out's face (`keep_out`) cannot be filled there, so it is opened
    instead: the ball is cut away, all but what `hold` (the preserved
    shapes) keeps.

    A round's necks are kept only if they leave less such edge (by length)
    than they found. Where they leave as much or more, one of the contacts
    is a void under the surface that reaches a flat face along a line, and
    a ball in it ends tangent to the void's walls: the wrist yoke's 12%
    part went from 2 edges to 133 in six rounds, the mesh came out one
    manifold3d refuses, and the search lost the outcome to "verification
    failed".
    The contacts are then taken one at a time (PINCH_SINGLY of them): the
    neck if it helps, else the ball cut away (all but what `hold` keeps),
    which opens the void with a pit a printer does not resolve, else the
    same two with a block in place of the ball (six faces off the grid's
    axes cross the surface in a few long edges where a ball's facets leave
    dozens of short ones for the weld to merge: on that yoke, 547 mm from
    the origin where float32 resolves 0.06 microns, every ball left 3 to
    29 edges and a block none), else left alone. Returns (part, count)."""
    import manifold3d as m3d

    def ball(q, r, block=False):
        b = m3d.Manifold.cube((2 * r, 2 * r, 2 * r), True).rotate((17.0, 31.0, 43.0)) if block \
            else m3d.Manifold.sphere(r, 48)
        return b.translate(tuple(map(float, q)))

    def cut(part, balls):
        c = m3d.Manifold.batch_boolean(balls, m3d.OpType.Add)
        return part - (c - hold if hold is not None else c)

    def neck(part, balls):
        if keep_out is not None:
            at_ko = [b for b in balls if (b ^ keep_out).volume() > 1e-9]
            balls = [b for b in balls if (b ^ keep_out).volume() <= 1e-9]
            if at_ko:
                part = cut(part, at_ko)
        if clip is not None and balls:
            balls = [m3d.Manifold.batch_boolean(balls, m3d.OpType.Add) ^ clip]
        return m3d.Manifold.batch_boolean([part] + balls, m3d.OpType.Add)

    total = 0
    m, bad, length = _stl_pinches(part)
    for k in range(rounds):
        if not len(bad):
            break
        # a ball can leave a contact of its own: each round a size larger
        r = PINCH_R * 1.5 ** k
        mids = m[bad].mean(axis=1)
        # one ball per cluster of pinched edges a ball apart (greedy, in
        # order; kept points hashed by r-sized cell so each test looks at
        # 27 cells, not every ball so far: the plain pass was quadratic and
        # stalled on a generated skin's 25k contacts)
        keep, grid = [], {}
        for q in mids:
            key = tuple(np.floor(q / r).astype(int))
            near = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for k_ in grid.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                            if np.linalg.norm(keep[k_] - q) <= r:
                                near = True
                                break
                        if near:
                            break
                    if near:
                        break
                if near:
                    break
            if not near:
                grid.setdefault(key, []).append(len(keep))
                keep.append(q)
        cand = neck(part, [ball(q, r) for q in keep])
        got = _stl_pinches(cand)
        if got[2] < length - 1e-9:
            part, (m, bad, length) = cand, got
            total += len(keep)
            continue
        # A single trial changes the part only inside its ball (a block's
        # corners reach r*sqrt(3)), and the STL weld is by position, so the
        # pinch length a trial adds or removes is the same inside a box round
        # the ball as in the whole mesh. Measuring the box (`part ^ box`: a
        # closed manifold the size of the ball, not the 2M-triangle skin)
        # gives the same verdict at a fraction of the time and memory: the
        # Dream Recorder's 2M-triangle skin took 36 s a trial for 4 trials of
        # each of 12 contacts a round. The whole mesh is read again once the
        # round's trials are done.
        changed = False
        for q in keep[:PINCH_SINGLY]:
            h = 3.0 * r
            at = tuple(map(float, q))
            box = m3d.Manifold.cube((2 * h, 2 * h, 2 * h), True).translate(at)
            # the trials run on the part's piece in a larger box (cut once: every boolean with the whole
            # skin builds its tree again), the winner on the whole part
            local = part ^ m3d.Manifold.cube((4 * h, 4 * h, 4 * h), True).translate(at)
            before = _stl_pinches(local ^ box)[2]
            for op, block in ((neck, False), (cut, False), (neck, True), (cut, True)):
                if _stl_pinches(op(local, [ball(q, r, block)]) ^ box)[2] < before - 1e-9:
                    part = op(part, [ball(q, r, block)])
                    changed = True
                    total += 1
                    break
        if changed:
            m, bad, length = _stl_pinches(part)
    return part, total


def _outside(part, keep_out):
    """Everything round `part` but the keep-outs (a manifold), or None when
    there are none: the bound for balls that may stand proud of the drawn
    shapes but never in a bore."""
    import manifold3d as m3d

    if keep_out is None:
        return None
    bb = np.asarray(part.bounding_box(), float)
    lo, hi = bb[:3] - 1.0, bb[3:] + 1.0
    return m3d.Manifold.cube(tuple(map(float, hi - lo))).translate(tuple(map(float, lo))) - keep_out


def _stl_bad_edges(verts, faces):
    """The edges an STL reader would find open or shared by more than two
    faces: vertices rounded to float32 and welded by position, as every
    reader does. Returns (bad edges as welded vertex pairs, welded
    positions). Plain numpy on 1-D keys: trimesh's merge_vertices and an
    axis-0 unique took ~60 s and 2-3 GB a call on a generated cover skin."""
    v32 = np.ascontiguousarray(np.asarray(verts, np.float32) + np.float32(0.0))   # -0 welds to +0
    used = np.unique(faces)
    key = v32[used].view(np.dtype((np.void, 12))).ravel()
    uk, inv = np.unique(key, return_inverse=True)
    weld = np.empty(len(v32), np.int64)
    weld[used] = inv.ravel()
    wv = uk.view(np.float32).reshape(-1, 3).astype(float)
    f = weld[faces]
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    n = np.int64(len(wv))
    ek, c = np.unique(e[:, 0] * n + e[:, 1], return_counts=True)
    b = ek[(c > 2) | (c == 1)]
    return np.stack([b // n, b % n], axis=1), wv


def _stl_watertight(mesh) -> bool:
    """Watertight as an STL reader sees it: float32 vertices welded by
    position, every edge on exactly two faces."""
    if not len(mesh.faces):
        return False
    return not len(_stl_bad_edges(mesh.vertices, np.asarray(mesh.faces, np.int64))[0])


def _join_slivers(part):
    """`part` without the slivers an STL would open. Solids whose walls lie a
    rounding step apart (a preserved ring cut from the part and saved, over
    the part it was cut from) leave gaps and films a micron thin and less
    between them in a boolean: closed in double precision, 1,022 edges on
    other than two faces once an imported servo bracket was saved. Welded as
    the STL stores it (stl_weld) the films cancel, and manifold3d takes the
    solid back and collapses what edges are left under _SLIVER. A part with
    no such edge comes back as it is; so does one the weld does not help (two
    bodies that truly touch along an edge: _fill_pinches joins those)."""
    import trimesh

    if not hasattr(part, "to_mesh64"):
        return part

    def read(m):
        g = m.to_mesh64()
        v, f = np.asarray(g.vert_properties, float)[:, :3], np.asarray(g.tri_verts, np.int64)
        return v, f, len(_stl_bad_edges(v, f)[0]) if len(f) else 0

    v, f, best = read(part)
    cur, volume = part, part.volume()
    for tol in (0.1 * _SLIVER, _SLIVER):
        if not best:
            break
        try:
            cur = manifold_from_trimesh(trimesh.Trimesh(*stl_weld(v, f), process=False)).simplify(tol)
        except ValueError:
            break
        v, f, bad = read(cur)
        # no point of the surface moves farther than tol
        if bad < best and abs(cur.volume() - volume) <= tol * cur.surface_area():
            part, best = cur, bad
    return part


def _unfold_float32(mesh, info=None):
    """The part as an STL stores it (float32, welded by position) can fold
    where a boolean left sub-micron slivers: faces cross faces they share
    no vertex with, and the delivery's soundness check refuses it (a
    scanner cover's skin at its window and USB opening, 55 faces). Welded
    in float32 and passed back through manifold3d with edges under `tol`
    collapsed, it comes out unfolded: the first of 1e-5 .. 1e-3 mm that
    does, closed and within 1e-3 of the volume, is kept; else `mesh`."""
    import trimesh

    from .crease import crossing_faces

    def f32(m):
        return trimesh.Trimesh(*stl_weld(m.vertices, m.faces), process=False)

    def folds(m):
        return len(crossing_faces(np.asarray(m.vertices, float), np.asarray(m.faces), np.arange(len(m.faces))))

    try:
        cur = f32(mesh)
        n0 = folds(cur)
        if not n0:
            return mesh
        v0 = abs(float(cur.volume))
        for tol in (1e-5, 1e-4, 1e-3):
            m2 = _drop_slivers(trimesh_from_manifold(manifold_from_trimesh(cur).simplify(tol)))
            w = f32(m2)
            if _stl_watertight(w) and abs(abs(float(w.volume)) - v0) <= 1e-3 * v0:
                k = folds(w)
                if k == 0:
                    if info is not None:
                        info["unfolded"] = {"crossingFaces": n0, "tolerance": tol}
                    return m2
                cur = w
        # a fold lying in a flat face: collapsing edges turns more triangles over (7 crossing faces became 59 at 5e-3 mm)
        cur = f32(mesh)
        v, f = np.asarray(cur.vertices, float), np.asarray(cur.faces)
        m2 = f32(trimesh.Trimesh(v, _redraw_flat_folds(v, f, crossing_faces(v, f, np.arange(len(f)))), process=False))
        if _stl_watertight(m2) and abs(abs(float(m2.volume)) - v0) <= 1e-3 * v0 and not folds(m2):
            if info is not None:
                info["unfolded"] = {"crossingFaces": n0, "redrawn": True}
            return m2
    except Exception as exc:  # noqa: BLE001 - the mesh stands; the soundness check reports it
        if info is not None:
            info["unfoldFailed"] = f"{type(exc).__name__}: {exc}"
    return mesh


def _redraw_flat_folds(v, f, crossing, tol=1e-3, rings=8):
    """The faces `f` with each of `crossing` that lies in a flat face cut out with the flat faces round it, out to the
    first ring whose outline is a simple polygon, and that polygon triangulated afresh on its own corners. The outline
    stays as it was, so a closed mesh stays closed, and no point of the surface moves farther than `tol` mm. Seen where a
    hole's moved seat lies in the plane of an old face: slivers 1e-5 mm wide turned back over their neighbours, and two
    of a robot-arm mount's lightest designs refused (10.0 and 10.6 g; the 11.0 g one was delivered)."""
    import manifold3d
    from shapely.geometry import Polygon

    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(n, axis=1)
    order = np.argsort(f.ravel(), kind="stable")
    start = np.searchsorted(f.ravel()[order], np.arange(len(v) + 1))

    def round_(faces):
        return np.unique(np.concatenate([order[start[a]:start[a + 1]] // 3 for a in np.unique(f[faces])]))

    def outline(patch):
        """The patch's boundary loops, or None where two meet at a corner."""
        e = f[patch][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        on = set(map(tuple, e.tolist()))
        follow = {}
        for a, b in on:
            if (b, a) not in on:
                if a in follow:
                    return None
                follow[a] = b
        loops = []
        while follow:
            a, loop = next(iter(follow)), []
            while a in follow:
                loop.append(a)
                a = follow.pop(a)
            loops.append(loop)
        return loops

    def redrawn(seed):
        near = round_([seed])
        for big in near[np.argsort(-size[near])][:4]:
            z = n[big] / max(size[big], 1e-300)
            o = v[f[big, 0]]
            flat = np.abs((tri - o) @ z).max(axis=1) <= tol
            if not flat[seed]:
                continue
            x = np.cross(z, np.eye(3)[np.argmin(np.abs(z))])
            x /= np.linalg.norm(x)
            axes = np.c_[x, np.cross(z, x)]
            patch = np.array([seed])
            for _ in range(rings):
                more = round_(patch)
                patch = more[flat[more] & ~gone[more]]
                loops = outline(patch)
                if not loops:
                    continue
                rims = [(v[q] - o) @ axes for q in loops]
                outer = [k for k, q in enumerate(rims) if Polygon(q).exterior.is_ccw]
                if len(outer) != 1 or not Polygon(rims[outer[0]], [q for k, q in enumerate(rims) if k != outer[0]]).is_valid:
                    continue
                t = np.asarray(manifold3d.triangulate(rims, 0.0))
                if len(t):
                    return patch, np.concatenate(loops)[t]
        return None

    gone, new = np.zeros(len(f), bool), []
    for seed in crossing:
        got = None if gone[seed] else redrawn(int(seed))
        if got is not None:
            gone[got[0]] = True
            new.append(got[1])
    return np.concatenate([f[~gone], *new])


def _drop_slivers(mesh):
    """Drop zero-volume shells (a pair of coincident triangles facing apart)
    that a boolean can leave on a flat face. manifold3d keeps them on vertices
    of their own, so the mesh in memory is closed, but any STL reader welds
    them into the part, where they read as non-manifold edges (the wrist link
    in docs/tutorials/agent-mcp was not watertight once saved). Returns the
    welded mesh without them, or `mesh` itself when there are none."""
    import trimesh

    m = mesh.copy()
    m.merge_vertices()
    if not len(m.faces):
        return mesh
    lab = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces))
    tri = m.vertices[m.faces]
    vol = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
    per = np.bincount(lab, weights=vol)
    sliver = np.abs(per) < 1e-6 * max(abs(per.sum()), 1e-9)
    if not sliver.any():
        return mesh
    # the welded copy: in manifold3d's own topology the part's faces either
    # side of a sliver are joined through it, so dropping it unwelded opens holes
    m.update_faces(~sliver[lab])
    m.remove_unreferenced_vertices()
    return m


def _smooth_surface(iso, domain: Domain, xphys: np.ndarray, iterations: int, keep_thin=False, lamb=0.5,
                    nu=0.53, min_member=None, unsmooth=None, keep_out=()):
    """Smooth the isosurface: alternating steps v += f (L v - v), the first
    shrinking (lamb), the second shrinking on thick members and inflating
    (Taubin's) on members about two cells thick or less.

    This code long passed nu = -0.53 to trimesh.smoothing.filter_taubin,
    which subtracts its nu, so both steps shrank: plain Laplacian smoothing.
    On thick members that rounds the staircase off in a way the evals are
    tuned to: true Taubin everywhere read worse (mass at target SF +3% to
    +10% on six full-tier cases, the wrist yoke failing on creases). But it
    is curvature flow, and members one or two cells thick shrink until they
    nearly part: the robot-arm wrist yoke's stress-constrained design at 15k
    cells lost 20% of its mesh volume (verified peak 33 -> 176 MPa) and the
    camera boom's two-cell walls came out one cell thick (16x softer).
    Capping each vertex's shift instead (0.1 / 0.25 cell) only halved the
    damage. So it is opt-in (resolution.keepThinMembers): the member's
    half-thickness at a vertex is the largest distance to void within two
    cells; Taubin at 1.5 cells or less, as before at 2.5 or more, blended
    between. That keeps the yoke at SF 1.22 and the motor mount's 15k
    design at 1.42 (0.95 before); a narrower window (1.0-1.5) kept only
    0.43 on the yoke. Off, every vertex smooths as before."""
    w = 1.0
    if keep_thin:
        grid = domain.full_grid(np.asarray(xphys, float)) > 0.5
        half = ndimage.maximum_filter(edt(grid), size=5)
        ijk = np.floor((np.asarray(iso.vertices) - domain.origin) / domain.pitch).astype(int)
        ijk = np.clip(ijk, 0, np.array(grid.shape) - 1)
        w = np.clip((half[ijk[:, 0], ijk[:, 1], ijk[:, 2]] - THIN[0]) / (THIN[1] - THIN[0]), 0.0, 1.0)[:, None]
    second = nu * (2.0 * w - 1.0)          # -nu thin (Taubin), +nu thick (as before)
    lap = _umbrella(iso)
    v0 = np.asarray(iso.vertices, float).copy()
    v = v0.copy()
    for k in range(iterations):
        v = v + (lamb if k % 2 == 0 else second) * (lap @ v - v)
    half = iso.metadata.get("halfThickness") if min_member else None
    iso.vertices = v
    if half is not None and len(half) == len(v):
        # Never smooth a member below the minimum: shrinking smoothing takes
        # 1.2-1.7 mm off a 3-4 mm strut's diameter (a rod the opening in
        # _isosurface left 3.7 mm across came out 2.0, one left 2.4 came
        # out 0.85), so a re-mesh of the same density grew slivers a third
        # of minMember that set the part's safety factor (the robot arm's wrist link,
        # 0.95 mm against a 3 mm minimum, SF 0.66 where its neighbours read
        # 1.6-2.2). Where the smoothing's net inward shift (averaged over a
        # few rings, so the staircase still comes off) is more than the
        # member's half-thickness over half the minimum allows, the vertex
        # goes back out by the difference: never past where it started, and
        # members thick enough to spare it smooth exactly as before.
        # (Letting it go further out, to make members the opening passed at
        # 2.4 mm a full 3, changed the wrist link's readings by under 2%.)
        allow = np.maximum(np.asarray(half, float) - 0.5 * float(min_member), 0.0)
        n = np.asarray(iso.vertex_normals, float)
        dn = np.einsum("ij,ij->i", v - v0, n)
        for _ in range(HOLD_SPREAD):
            dn = lap @ dn
        back = np.maximum(-dn - allow, 0.0)
        if back.any():
            for _ in range(2):
                back = lap @ back
            iso.vertices = v + n * back[:, None]
    if keep_out:
        # The field fades to nothing half a cell short of every keep-out, so
        # the unsmoothed surface stands clear of it; smoothing can carry it
        # onto the keep-out's face, and the exact cut there leaves the
        # surface touching the face along lines an STL weld reads as non-
        # manifold (the shrouded arm link's cable channel: ~400 edges).
        # Where a vertex came within a quarter cell of a keep-out, it goes
        # back to where it started, easing over two rings.
        vv = np.asarray(iso.vertices, float)
        d_new = np.min([sh.sdf(vv) for sh in keep_out], axis=0)
        d_old = np.min([sh.sdf(v0) for sh in keep_out], axis=0)
        w = ((d_new < 0.25 * domain.pitch) & (d_old > d_new)).astype(float)
        # Not where the surface runs on through the keep-out (beside drawn
        # shapes, _isosurface): there the exact cut ends it on the face, and
        # going back left the marching cubes' own facets all along the cut
        # (a torn rim round a screw head's clearance).
        through = (d_old < 0.0).astype(float)
        if w.any() and through.any():
            for _ in range(3):
                through = np.maximum(through, (lap @ through > 0).astype(float))
            w[through > 0] = 0.0
        if w.any():
            for _ in range(2):
                w = np.maximum(w, lap @ w)
            w = _ease_over_shift(w, lap, vv, v0)
            iso.vertices = (1.0 - w[:, None]) * vv + w[:, None] * v0
    if unsmooth is not None and len(unsmooth):
        # Back to the unsmoothed surface round given points (contacts the
        # smoothed surface made with itself: see reconstruct), fully within
        # three cells and easing to the smoothed one at six.
        from scipy.spatial import cKDTree

        d, _ = cKDTree(np.asarray(unsmooth, float)).query(np.asarray(iso.vertices, float),
                                                          distance_upper_bound=6.0 * domain.pitch)
        w = np.clip((6.0 * domain.pitch - d) / (3.0 * domain.pitch), 0.0, 1.0)[:, None]
        if w.any():
            iso.vertices = (1.0 - w) * np.asarray(iso.vertices, float) + w * v0
    _unfold_smoothing(iso, v0, lap)


UNFOLD_ROUNDS = 6    # passes of _unfold_smoothing, each undoing the smoothing one ring further out


def _unfold_smoothing(iso, v0, lap):
    """Undo the smoothing wherever it folded the surface through itself.

    Marching cubes is sound by construction; smoothing is not. Each step
    moves a vertex toward its neighbours' mean, and a feature smaller than
    the smoothing's reach (25 steps diffuse about five edges) collapses
    rather than rounds: the walls of a sub-cell tunnel or pocket pass
    through each other. Such features come from a field that hovers on the
    level over a weak gradient, where its ripples (a few hundredths of a
    density unit) put the 0.5 crossing on either side by turns. The caster
    fork's parts had them on a grey band at the wheel's clearance, 0.2-0.5
    mm across: the 25 steps folded 9 to 13 faces there, every part read
    unsound, and the 16 g designs were never delivered. The surface the
    field gives there is the right one; the smoothing only has nothing to
    round. So the faces that cross go back to their marching-cubes place,
    two rings round them easing back (_ease_over_shift, so the blend itself
    cannot fold), a ring further out each pass until none cross. Where
    nothing folds (every eval part) nothing moves."""
    from .crease import crossing_faces

    f = np.asarray(iso.faces)
    v = np.asarray(iso.vertices, float)
    seed = np.zeros(len(v))
    rings = 2
    for _ in range(UNFOLD_ROUNDS):
        x = crossing_faces(v, f, np.arange(len(f)))
        if not len(x):
            break
        seed[f[x].ravel()] = 1.0
        w = seed.copy()
        for _ in range(rings):
            w = np.maximum(w, (lap @ w > 0).astype(float))
        seed = w
        w = _ease_over_shift(w, lap, v, v0)
        v = (1.0 - w[:, None]) * v + w[:, None] * v0
        rings += 1
    iso.vertices = v


EASE_SHARE = 0.5    # of an edge's length: the most a blend's weight step may move one end past the other


def _ease_over_shift(w, lap, a, b, share=EASE_SHARE):
    """The least weight field no smaller than `w` that a blend
    (1 - w) a + w b of two surfaces on the same mesh can take without
    folding: between two neighbours the weight may differ by no more than
    moves one of them `share` of their edge's length relative to the other,
    so the blend eases off over a distance of 1 / share times the shift it
    undoes.

    Both surfaces are sound and so is any blend of them by one weight; what
    folds a blend is the weight's step. An edge of the blend is the blend of
    the two surfaces' edges plus (w_i - w_j) times the shift b - a there,
    and where the shift is longer than the edge a step of the weight lays
    that vertex across its neighbours. At the blind end of a tapped hole the
    smoothing draws the cap of the pocket 1-2 cells along the hole, over
    edges of a third of a cell: back at their start within a quarter cell of
    the hole and smoothed two rings on, the faces between crossed (2 to 12
    of them, 1e-4 to 0.04 mm^2), and the drawer pull lost 8 of its 12
    designs to the soundness check for it. Where the shift is short against
    the edges (everywhere else) `w` is returned as it came."""
    c = lap.tocoo()
    i, j = c.row, c.col
    keep = i < j
    i, j = i[keep], j[keep]
    d = np.linalg.norm(b - a, axis=1)
    length = np.minimum(np.linalg.norm(a[i] - a[j], axis=1), np.linalg.norm(b[i] - b[j], axis=1))
    step = share * length / np.maximum(np.maximum(d[i], d[j]), 1e-12)
    w = np.asarray(w, float).copy()
    live = np.ones(len(i), bool)
    for _ in range(10 * len(w)):
        ii, jj, st = i[live], j[live], step[live]
        if not len(ii):
            break
        up = w.copy()
        np.maximum.at(up, ii, w[jj] - st)
        np.maximum.at(up, jj, w[ii] - st)
        moved = up > w + 1e-9
        if not moved.any():
            break
        w = up
        # only edges at a vertex that rose can raise another
        live = moved[i] | moved[j]
    return w


def _umbrella(mesh):
    """The operator _smooth_surface steps by: each vertex's mean of its
    distinct edge neighbours, a sparse matrix whose rows sum to 1.

    trimesh.smoothing.laplacian_calculation divides a row by its count of
    half-edges but keeps a repeated one once, so at a vertex of a zero-area
    triangle (a face with a repeated vertex; edges on four faces or more)
    the row sums under 1, and every step pulls that vertex toward the world
    origin instead of toward its neighbours. Marching cubes leaves such
    triangles wherever the field sits on the level at a node, and the
    closing, capped at the envelope's 0.5 on the design space's faces, puts
    a whole face on the level when it lies on a fine-grid plane. The fan
    bracket's faces at z -6, 12, 26 and 43 did (loadpath 9815ad1, before
    _isosurface's on-level guard): 25 steps threw vertices 30-150 mm toward
    the origin and folded the surface back through its arms. The exact trim
    kept the folds as hairline slits, 0.06-0.2 mm across, that a tet check
    read as cracks (90-260 MPa in every load case). 7% of the volume went
    with them, and the part still read watertight and one body. On a clean
    mesh this matrix is trimesh's, entry for entry."""
    from scipy.sparse import csr_matrix

    f = np.asarray(mesh.faces)
    n = len(mesh.vertices)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e[e[:, 0] != e[:, 1]], axis=1), axis=0)
    row = np.concatenate([e[:, 0], e[:, 1]])
    col = np.concatenate([e[:, 1], e[:, 0]])
    deg = np.bincount(row, minlength=n).astype(float)
    lone = np.flatnonzero(deg == 0)            # on no edge: stays where it is
    w = np.concatenate([1.0 / deg[row], np.ones(len(lone))])
    return csr_matrix((w, (np.concatenate([row, lone]), np.concatenate([col, lone]))), shape=(n, n))


HOLD_SPREAD = 10     # averaging passes over the smoothing's shift before _smooth_surface holds a member
THIN = (1.5, 2.5)    # member half-thickness (cells): Taubin below the first, shrinking above the second


JOINT_BODY = 0.01    # a body the opening leaves is worth rejoining at this share of the part's volume


def _keep_joints(before, opened, step: float, min_member: float, level: float = 0.5):
    """The opening, except where it cuts the part in two: a member thinner
    than the minimum that is the only thing joining two sizeable bodies (the
    Ti64 arm link's wrist bearing hung on 2.9 mm members at a 3 mm minimum,
    and with them opened away it was a separate body, its load on nothing)
    is kept, built out to the minimum member round its own ridge. A thin
    piece that joins nothing, a fin or a knife edge, still goes."""
    solid = opened >= level
    lab, n = ndimage.label(solid)
    if n == 0:
        return opened
    size = np.bincount(lab.ravel())
    size[0] = 0
    big = size >= JOINT_BODY * size.sum()
    if big.sum() < 2:
        return opened
    # everything the opening took or left in scraps: what joins the bodies
    # can run through a scrap the opening left on its own
    removed = (before >= level) & ~big[lab]
    rl, rn = ndimage.label(removed)
    if rn == 0:
        return opened
    # which sizeable bodies each removed piece touches
    near = ndimage.binary_dilation(removed)
    touch = near & big[lab]
    # the removed piece beside each touching cell
    owner = ndimage.grey_dilation(rl, size=(3, 3, 3))
    pairs = np.unique(np.stack([owner[touch], lab[touch]], axis=1), axis=0)
    pairs = pairs[pairs[:, 0] > 0]
    if not len(pairs):
        return opened
    counts = np.bincount(pairs[:, 0], minlength=rn + 1)
    joint = counts >= 2
    if not joint.any():
        return opened
    neck = joint[rl]
    # the neck's ridge, and a tube of the minimum member's radius round it
    depth = edt(before >= level)
    ridge = neck & (depth >= ndimage.maximum_filter(depth, size=3))
    if not ridge.any():
        ridge = neck
    d = edt(~ridge) * step
    tube = np.clip(level - (d - 0.5 * min_member) / (2.0 * step), 0.0, 1.0)
    tube = np.where(ndimage.binary_dilation(neck, iterations=int(np.ceil(0.5 * min_member / step)) + 2), tube, 0.0)
    return np.maximum(opened, np.maximum(np.where(neck, before, 0.0), tube))


BRIDGE_FLOOR = 0.15   # lowest density a bridge (_bridge_pieces) may run through
BRIDGE_SIDE = 0.6     # density given the cells beside a bridge's path


def _bridge_pieces(domain: Domain, xphys: np.ndarray, level: float = 0.5):
    """Densities with every loaded piece joined back to the supports, and a
    note of what was added (None when nothing was cut off).

    At low fractions the optimizer can hold a loaded boss on members it left
    grey (0.2-0.5): the Ti64 arm link at 0.2-0.25 carried its wrist bearing
    on cells that never reach 0.5, so the 0.5 surface left the bearing a
    separate body, verification found the load on nothing, and the search
    climbed to 140-240 g at SF 60-180. Here each loaded piece the 0.5 level
    leaves apart from the supported material is joined to it along the path
    of least missing density through cells at BRIDGE_FLOOR or more (the
    optimizer's own grey route), raised to solid; the opening and the member
    hold downstream size it to minMember. Mirrored for symmetric studies."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    x = np.asarray(xphys, float)
    mesh = domain.mesh
    ijk = mesh.elem_ijk
    solid = x >= level
    lut = np.full(domain.dims, -1, int)
    lut[tuple(ijk.T)] = np.arange(len(x))
    grid = np.zeros(domain.dims, bool)
    grid[tuple(ijk[solid].T)] = True
    lab, n = ndimage.label(grid)
    el_lab = lab[tuple(ijk.T)]
    sup_el = domain.support_nodes[mesh.enode].any(axis=1)
    load_el = domain.load_nodes[mesh.enode].any(axis=1)
    main = set(np.unique(el_lab[sup_el & solid]).tolist()) - {0}
    if not main:
        return x, None
    loaded = set(np.unique(el_lab[load_el & solid]).tolist()) - {0}
    cut = sorted(loaded - main)
    # a load region with no solid at all next to it is cut off too
    if not cut and not (load_el.any() and not (load_el & solid).any()):
        return x, None
    ok = x >= BRIDGE_FLOOR
    # 6-neighbour graph over the cells a bridge may use; entering a cell
    # costs its missing density (solid cells almost nothing)
    rows, cols = [], []
    for a in range(3):
        off = np.zeros(3, int)
        off[a] = 1
        nb = ijk + off
        inside = (nb < np.array(domain.dims)).all(axis=1)
        j = np.full(len(x), -1)
        j[inside] = lut[tuple(nb[inside].T)]
        m = (j >= 0) & ok & np.where(j >= 0, ok[np.maximum(j, 0)], False)
        rows += [np.nonzero(m)[0], j[m]]
        cols += [j[m], np.nonzero(m)[0]]
    r, c = np.concatenate(rows), np.concatenate(cols)
    w = np.maximum(level - x[c], 0.0) + 1e-3
    gph = csr_matrix((w, (r, c)), shape=(len(x), len(x)))
    src = np.nonzero(np.isin(el_lab, list(main)) & solid)[0]
    added = np.zeros(len(x), bool)
    joined = 0
    targets = [np.nonzero((el_lab == k) & solid)[0] for k in cut]
    if not (load_el & solid).any():
        targets.append(np.nonzero(load_el & ok)[0])
    for tgt in targets:
        if not len(tgt):
            continue
        dist, pred, _ = dijkstra(gph, indices=src, min_only=True, return_predecessors=True)
        t = tgt[np.argmin(dist[tgt])]
        if not np.isfinite(dist[t]):
            continue
        while t >= 0 and not added[t]:
            added[t] = True
            t = pred[t]
        joined += 1
        src = np.union1d(src, np.nonzero(added)[0])
        src = np.union1d(src, tgt)
    if not added.any():
        return x, None
    for _axis, mi in (domain.mirror or {}).items():
        mm = mi[added]
        added[mm[mm >= 0]] = True
    out = x.copy()
    out[added] = np.maximum(out[added], 1.0)
    # one cell either side as well: a path one cell across is under most
    # minimum members, and the opening would take it straight out again
    g = np.zeros(domain.dims, bool)
    g[tuple(ijk[added].T)] = True
    side = ndimage.binary_dilation(g)[tuple(ijk.T)] & ~added
    out[side] = np.maximum(out[side], BRIDGE_SIDE)
    return out, {"pieces": joined, "cells": int((added & ~solid).sum())}


def _drop_specks(man, cell: float, held, min_tris: int = 200000):
    """`man` without its closed components under a cell of volume (zero-thickness slivers read 0 or a hair under) and 200 triangles that `held(points)` says the
    field has no material at, and the volume dropped. The same pieces the fragment loop drops one by one, found
    in one pass over the mesh: a shell cut by openings thinner than twice its skin left 3,500 of them in 2.2M
    triangles, and decomposing that into bodies took 12 GB."""
    import manifold3d as m3d
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    mesh = man.to_mesh()
    F, P = np.asarray(mesh.tri_verts, np.int64), np.asarray(mesh.vert_properties[:, :3], float)
    n = len(P)
    if len(F) < min_tris:
        return man, 0.0
    _, lab = connected_components(sparse.coo_matrix((np.ones(F.size), (np.repeat(F[:, 0], 3), F.ravel())), shape=(n, n)), directed=False)
    fl = lab[F[:, 0]]
    k = int(lab.max()) + 1
    tris = np.bincount(fl, minlength=k)
    vol = np.bincount(fl, weights=np.einsum("ij,ij->i", P[F[:, 0]], np.cross(P[F[:, 1]], P[F[:, 2]])) / 6.0, minlength=k)
    cand = np.where((tris < 200) & (np.abs(vol) < cell))[0]
    if not len(cand):
        return man, 0.0
    cen = np.zeros((k, 3))
    cnt = np.bincount(lab, minlength=k)
    for a in range(3):
        cen[:, a] = np.bincount(lab, weights=P[:, a], minlength=k) / np.maximum(cnt, 1)
    # a zero-thickness sliver (under a thousandth of a cell) is no material wherever it stands; a larger speck goes
    # when the field has none there
    drop = np.array([c for c in cand if abs(vol[c]) < 1e-3 * cell or not held(cen[c])])
    if not len(drop):
        return man, 0.0
    keep = ~np.isin(fl, drop)
    out = m3d.Manifold(m3d.Mesh(vert_properties=np.array(mesh.vert_properties, np.float32), tri_verts=np.array(mesh.tri_verts[keep], np.uint32)))
    return out, float(np.abs(vol[drop]).sum())


def _diag(label, man) -> None:
    """LOADPATH_DIAG: the triangle count of a manifold at a step of the reconstruction."""
    if os.environ.get("LOADPATH_DIAG"):
        import sys

        print(f"reconstruct {label}: {man.num_tri()} triangles", file=sys.stderr, flush=True)


def _bodies(man):
    if os.environ.get("LOADPATH_DIAG"):
        import sys

        print(f"bodies: decompose {man.num_tri()} triangles", file=sys.stderr, flush=True)
    return sorted(man.decompose(), key=lambda b: -b.volume())


WELD_GAP = 1.0   # of a cell: surfaces in face-sharing cells can stand up to a cell apart


def _gap_weld(a, b, tol: float, step: float):
    """Material filling the gap between two bodies (trimesh) where their
    surfaces stand within `tol` of each other: a hull per `step`-sized patch
    of the facing surfaces (with its neighbours, so the hulls overlap), each
    spanning the gap between the points that face each other and no further.
    None where they nowhere come that close."""
    import manifold3d as m3d
    import trimesh
    from scipy.spatial import cKDTree

    lo, hi = b.bounds[0] - 2 * tol, b.bounds[1] + 2 * tol

    def near(m, lo, hi, n_per):
        t = m.triangles
        f = np.all((t.min(axis=1) <= hi) & (t.max(axis=1) >= lo), axis=1)
        if not f.any():
            return np.zeros((0, 3))
        sub = m.submesh([np.nonzero(f)[0]], append=True)
        n = int(min(400_000, max(2000, sub.area * n_per)))
        return np.asarray(trimesh.sample.sample_surface_even(sub, n, seed=0)[0], float)

    dens = 1.0 / (0.25 * tol) ** 2
    pa = near(a, lo, hi, dens)
    if not len(pa):
        return None
    pb = near(b, pa.min(axis=0) - tol, pa.max(axis=0) + tol, dens)
    if not len(pb):
        return None
    d, i = cKDTree(pa).query(pb, distance_upper_bound=tol)
    on = d < tol
    if not on.any():
        return None
    # span the gap the bodies stand at, not every surface within tol: past
    # it the hulls only fillet the sides round the joint (a cradle 0.72 mm
    # over a skin, welded at a full cell, grew a 2 mm fillet round its foot).
    # The margin is the sample spacing, which reads the gap that much wide
    on &= d < d[on].min() + 0.25 * tol
    q, r = pb[on], pa[i[on]]
    key = np.floor(q / step).astype(int)
    groups = {}
    for n, k in enumerate(map(tuple, key)):
        groups.setdefault(k, []).append(n)
    hulls = []
    for k in groups:
        sel = [n for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
               for n in groups.get((k[0] + dx, k[1] + dy, k[2] + dz), ())]
        pts = np.vstack([q[sel], r[sel]])
        if len(pts) < 4:
            continue
        h = m3d.Manifold.hull_points(pts)
        if h.volume() > 1e-9:
            hulls.append(h)
    if not hulls:
        return None
    out = m3d.Manifold.batch_boolean(hulls, m3d.OpType.Add)
    if os.environ.get("LOADPATH_DIAG"):
        import sys

        print(f"gap weld: {len(hulls)} hulls from {int(on.sum())} facing points, {out.num_tri()} triangles, "
              f"volume {out.volume():.2f} mm3", file=sys.stderr, flush=True)
    return out


def _bridge_loose(part, kept, min_member: float, clip=None):
    """The part with each body that stands apart from the main one joined to it by a round bar of the
    minimum member along the shortest way between them, kept inside `clip` (the envelope less the
    keep-outs). The one-piece requirement asks the same of the optimizer (a bar of the minimum member
    from the held group to each other one, onepiece.py) and the optimizer can meet it in gray cells
    the meshing then drops: a 3.8 mm bore ring 14 mm off the part (so101-rotation-pitch-stall) left the
    part in 3 bodies, and a part in bodies is a failed outcome. A bar that would stand in a keep-out
    is not built (the body stays loose and is counted). Returns (part, bodies, total bar volume)."""
    import manifold3d as m3d
    import trimesh
    from scipy.spatial import cKDTree

    if len(kept) < 2 or not min_member or min_member <= 0:
        return part, kept, 0.0
    r = 0.5 * float(min_member)
    vol = 0.0
    for _ in range(len(kept) - 1):
        bodies = [b for b in _bodies(part) if b.volume() > 0]
        if len(bodies) < 2:
            break
        main = trimesh_from_manifold(bodies[0])
        mv = np.asarray(main.vertices)
        tree = cKDTree(mv)
        cands = []
        for b in bodies[1:]:
            v = np.asarray(trimesh_from_manifold(b).vertices)
            d, i = tree.query(v)
            for k in np.argsort(d)[:: max(1, len(d) // 40)][:40]:
                cands.append((float(d[k]), mv[i[k]], v[k]))
        cands.sort(key=lambda c: c[0])
        bar, joined = None, None
        for _, q, p in cands[:60]:
            c = m3d.Manifold.batch_hull([m3d.Manifold.sphere(r, 48).translate(tuple(map(float, x))) for x in (p, q)])
            if clip is not None:
                # only what stands in the envelope, outside every keep-out, is built (the bar's ends are in the
                # bodies it joins, which may stand outside it: a preserved ring)
                c = c ^ (clip + part)
            j = part + c
            if len([b for b in _bodies(j) if b.volume() > 0]) < len(bodies):
                bar, joined = c, j
                break
        if bar is None:
            break
        vol += float((joined - part).volume())
        part = joined
    left = [b for b in _bodies(part) if b.volume() > 0]
    return part, left, vol


def _weld_field_joints(part, kept, field: "_FieldBodies", pitch: float, clip=None):
    """The part with each drawn body the optimized field joins to the main
    one welded to it across the gap the exact shapes leave, and the welds'
    volume (0 when none was needed).

    The grid cannot see a gap under a cell: a speaker's drawn driver
    cradle stood 0.05 mm from the skin, their cells shared faces, and the
    optimizer carried the driver through that joint with no material of its
    own. The exact union then delivered the cradle as a body of its own,
    loose inside the shell with the driver's load on it. Where the field
    has the two joined, the part was designed on that joint, so it is built:
    the gap is filled where the surfaces stand within WELD_GAP of a cell,
    bounded by `clip` (the envelope less the keep-outs that cut)."""
    import manifold3d as m3d

    if len(kept) < 2 or field is None:
        return part, kept, 0.0
    main = field.of(kept[0])
    tol = WELD_GAP * pitch
    joined = [kept[0]]
    joined_mesh = None      # the joined bodies as a mesh, rebuilt only when a weld adds one (meshing a 500k-triangle
                            # skin for each of hundreds of fragments filled 12 GB)
    welds, rest = [], []
    for b in kept[1:]:
        w = None
        if field.of(b) & main:
            if joined_mesh is None:
                joined_mesh = trimesh_from_manifold(m3d.Manifold.batch_boolean(joined, m3d.OpType.Add))
            w = _gap_weld(joined_mesh, trimesh_from_manifold(b), tol, pitch)
            if w is not None and clip is not None:
                w = w ^ clip
        if w is not None and w.volume() > 1e-9:
            welds.append(w)
            joined.append(b)
            joined_mesh = None
        else:
            rest.append(b)
    if not welds:
        return part, kept, 0.0
    weld = m3d.Manifold.batch_boolean(welds, m3d.OpType.Add)
    vol = float((weld - part).volume())
    if os.environ.get("LOADPATH_DIAG"):
        import sys

        print(f"weld joints: part {part.num_tri()} triangles, weld {weld.num_tri()}, new material {vol:.2f} mm3",
              file=sys.stderr, flush=True)
    part = part + weld
    if os.environ.get("LOADPATH_DIAG"):
        print(f"weld joints: part after {part.num_tri()} triangles", file=sys.stderr, flush=True)
    bodies = [b for b in _bodies(part) if b.volume() > 0]
    return part, bodies[:1] + [b for b in bodies[1:] if any((b ^ r).volume() > 1e-6 for r in rest)], vol


class _FieldBodies:
    """The optimized field's own solid bodies (26-connected cells at the
    meshing level), to tell a fragment the field made from one meshing cut
    loose: a piece whose cells the field joins to the main body was severed
    by reconstruction (the fan plate's ribs, cut at its duct rim's top
    face), and dropping it silently loses optimized material."""

    def __init__(self, domain: Domain, xphys, level: float, with_skin: bool = True):
        x = np.asarray(xphys, float)
        sk = getattr(domain, "skin", None)
        if with_skin and sk is not None and len(sk.elem):
            # a thin skin's cells carry the skin's own stiffness whatever
            # their density (switch._SkinCells): the design analysed a body
            # resting on them as joined to the shell through them (the smart
            # button's cell cradle, 0.72 mm over the skin round its back
            # opening, carried the cell's load through the skin cells it
            # shares faces with), and the exact skin is delivered
            x = x.copy()
            x[np.asarray(sk.elem)] = np.maximum(x[np.asarray(sk.elem)], level)
        g = domain.full_grid(x) >= level
        self.labels, _ = ndimage.label(g, structure=np.ones((3, 3, 3), bool))
        self.origin = np.asarray(domain.origin, float)
        self.pitch = float(domain.pitch)

    def of(self, man) -> set:
        """The field bodies a manifold's surface runs through (its vertices,
        and the same half a cell in along the normals)."""
        m = trimesh_from_manifold(man)
        if not len(m.vertices):
            return set()
        v = np.asarray(m.vertices, float)
        pts = np.vstack([v, v - 0.5 * self.pitch * np.asarray(m.vertex_normals, float)])
        ijk = np.floor((pts - self.origin) / self.pitch).astype(int)
        ok = np.all((ijk >= 0) & (ijk < np.array(self.labels.shape)), axis=1)
        lab = self.labels[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        return set(int(x) for x in np.unique(lab) if x > 0)


def _fragment(man, stage: str, field: "_FieldBodies | None", main: set) -> dict:
    try:
        b = man.bounding_box()
        lo, hi = [float(x) for x in b.min], [float(x) for x in b.max]
    except Exception:  # noqa: BLE001 - older manifold3d: from the mesh
        m = trimesh_from_manifold(man)
        lo, hi = [float(x) for x in m.bounds[0]], [float(x) for x in m.bounds[1]]
    f = {"stage": stage, "volume": float(man.volume()), "bboxMin": lo, "bboxMax": hi}
    if field is not None:
        f["connectedInField"] = bool(field.of(man) & main)
    return f


def _release_memory():
    """Hand freed memory back before the meshing booleans, the largest allocation of a run: what the optimizer
    freed stayed in the allocator (4.4 GB resident at the start of the Dream Recorder's mesh stage, 12 GB at its peak)."""
    import ctypes
    import gc

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # not glibc
        pass


def reconstruct(study: Study, domain: Domain, xphys: np.ndarray, opts: ReconstructOptions | None = None):
    """Returns (trimesh.Trimesh, info dict)."""
    mesh, info = _reconstructed(study, domain, xphys, opts)
    if info.pop("faired", False):
        from .unevenness import read

        # kept on the mesh for the surface block of the run (surfaceread.read): only
        # here is it known that the surface was generated, not drawn
        info["surface"] = mesh.metadata["generatedSurface"] = read(study, mesh, study.min_member or 2.0 * domain.pitch)
    return mesh, info


def _take_out(part, study, cut_ko):
    """`part` less the cutting keep-outs, with the skin a way in took put back."""
    import manifold3d as m3d

    from .sharp import exact_manifold

    ko = m3d.Manifold.batch_boolean([exact_manifold(r.shape) for r in cut_ko], m3d.OpType.Add)
    _diag('keep-outs', ko)
    part = part - ko
    _diag('part - keep-outs', part)
    skin = [r for r in study.preserve if r.id == "skin"]
    if skin and any(not r.bore for r in cut_ko):
        # a way in does not cut the exterior; only a bore does
        sk = exact_manifold(skin[0].shape)
        bores = [exact_manifold(r.shape) for r in cut_ko if r.bore]
        # put back only the skin the keep-outs took out (the skin elsewhere is in the part already, and a union
        # of the part with a second copy of the whole skin broke its coincident faces into slivers: 845k
        # triangles became 1.96M on the Dream Recorder, 1.2M of the pinch read's 1.6M under 0.005 mm2, 15 GB)
        sk = sk ^ ko
        part = part + (sk - m3d.Manifold.batch_boolean(bores, m3d.OpType.Add) if bores else sk)
        _diag('part + skin', part)
    return part


def drawn_fault(study) -> str | None:
    """What the study draws (its preserved shapes, less its keep-outs and the real parts' bodies, with nothing grown),
    united and finished as a part is, when that is no sound solid: the drawn shapes and the bodies that meet where it
    fails, and how. None when it is sound."""
    import manifold3d as m3d

    from .buildcheck import INTRUDE, _distance, sound_check
    from .sharp import exact_manifold

    if not study.preserve:
        return None
    part = m3d.Manifold.batch_boolean([exact_manifold(r.shape) for r in study.preserve], m3d.OpType.Add)
    cut_ko = [r for r in study.keep_out if getattr(r, "cuts", True)]
    if cut_ko:
        part = _take_out(part, study, cut_ko)
    part, _ = _fill_pinches(_join_slivers(part))
    if bodies := [exact_manifold(r.body) for r in study.keep_out if getattr(r, "body", None) is not None]:
        part = part - m3d.Manifold.batch_boolean(bodies, m3d.OpType.Add)
    row = sound_check(_unfold_float32(_drop_slivers(trimesh_from_manifold(part))))
    if row["ok"]:
        return None
    near = [(what, r.id) for what, rs in (("drawn", study.preserve), ("keep-out", study.keep_out)) for r in rs
            if _distance(trimesh_from_manifold(exact_manifold(r.shape)), [row["at"]])[0] <= INTRUDE
            or getattr(r, "body", None) is not None
            and _distance(trimesh_from_manifold(exact_manifold(r.body)), [row["at"]])[0] <= INTRUDE]
    return (", ".join(f"{what} {i!r}" for what, i in near) or "the drawn shapes") + f" at {tuple(row['at'])}: {row['detail']}"


def _reconstructed(study: Study, domain: Domain, xphys: np.ndarray, opts: ReconstructOptions | None = None):
    free = getattr(domain, "stock_free", None)
    if free is not None and free.any():
        # a bought member's cells away from its joints (stock.py) are not printed material: left at 1
        # they would mesh as a crust round the member's clearance
        xphys = np.where(free, 0.0, xphys)
    _release_memory()
    mesh, info = _reconstruct(study, domain, xphys, opts)
    o = opts or ReconstructOptions()
    if info.get("watertight", True) or not o.taubin_iterations:
        return mesh, info
    # Surface smoothing moves a narrow slot's walls toward each other, and
    # where they meet the smoothed surface touches itself: the booleans
    # keep it, the pinch balls cannot close it, and the STL weld reads
    # non-manifold edges (the shrouded arm link: 2,431, most deep in the
    # interior; meshed unsmoothed it was watertight). Mesh again with the
    # smoothing undone round each such edge, three times at most.
    import copy

    pts = None
    for _ in range(3):
        bad = _open_edge_points(mesh)
        if not len(bad):
            break
        pts = bad if pts is None else np.vstack([pts, bad])
        o2 = copy.copy(o)
        o2.unsmooth = pts
        again, info2 = _reconstruct(study, domain, xphys, o2)
        mesh, info = again, info2
        info["unsmoothedAt"] = int(len(pts))
        if info.get("watertight"):
            break
    return mesh, info


def _open_edge_points(mesh) -> np.ndarray:
    """Midpoints of the edges an STL weld leaves on other than two faces."""
    m = mesh.copy()
    m.vertices = m.vertices.astype(np.float32).astype(float)
    m.merge_vertices()
    if not len(m.faces):
        return np.zeros((0, 3))
    u, c = np.unique(m.edges_sorted, axis=0, return_counts=True)
    return m.vertices[u[c != 2]].mean(axis=1)


def _reconstruct(study: Study, domain: Domain, xphys: np.ndarray, opts: ReconstructOptions | None = None):
    import manifold3d as m3d

    o = opts or ReconstructOptions()
    seats = _seat_clearances(study, domain, xphys, o.level)
    if seats:
        import copy

        study = copy.copy(study)
        study.keep_out = list(study.keep_out) + seats
    mesh_block = (getattr(study, "raw", None) or {}).get("mesh") or {}
    if mesh_block:
        # a study's own say over the delivered surface: bigger blends read as grown, not assembled
        import copy
        o = copy.copy(o)
        if mesh_block.get("close") is not None:
            o.close = float(mesh_block["close"])
        if mesh_block.get("fillet") is not None:
            o.blend = float(mesh_block["fillet"])
        if mesh_block.get("smooth") is not None:
            o.smooth_sigma = float(mesh_block["smooth"])
        if mesh_block.get("taubin") is not None:
            o.taubin_iterations = int(mesh_block["taubin"])
    if o.blend is None:
        import copy
        o = copy.copy(o)
        o.blend = max(3.0, 1.5 * float(study.min_member or 0.0))
    if o.close is None:
        import copy
        o = copy.copy(o)
        o.close = max(1.0, 0.5 * float(study.min_member or 0.0))
    if o.axial_debias is None:
        import copy
        o = copy.copy(o)
        o.axial_debias = bool((getattr(study, "raw", None) or {}).get("resolution", {}).get("keepThinMembers", False))
    from . import cutterfield

    if o.axial and getattr(study, "access", None) is not None and not cutterfield.applies(study):
        # A cast part's field is already shaped for its draw, and averaging
        # it along a member's tilted axis leans those walls into undercuts:
        # the cast arm link went from 141 to 630 mm^3 of undercut (limit
        # 150) with it on. A milled part is shaped to its cutter after this
        # (cutterfield), so its struts are smoothed like any other's: left
        # out, the grid's staircase stood on them as ripples (issue #201).
        import copy
        o = copy.copy(o)
        o.axial = False
    if getattr(study, "access", None) is not None and getattr(o, "soft_cut", True):
        # Nor are a keep-out's rims rounded in the field there: the round
        # turns through the draw direction, a band of wall with no draft
        # round every rim (the cast arm link: 1109 mm^2 under its 1.5 deg
        # of draft, limit 300, with soft cuts on; 56 without)
        import copy
        o = copy.copy(o)
        o.soft_cut = False
    # Upsampling refines a coarse grid's staircase; a fine grid has none to
    # speak of, and 3x on 845k cells meant a 23M-cell field and 330 s of
    # meshing for 2M triangles. Cap the refined field near FINE_CELLS (eval
    # grids, all under ~150k box cells, keep their 3x).
    box = float(np.prod(domain.dims))
    cap = max(1, int((FINE_CELLS / box) ** (1.0 / 3.0)))
    if o.upsample > cap:
        import copy
        o = copy.copy(o)
        o.upsample = cap
    # where the part must reach the boundary: its supports and its loads
    flush = []
    for sup in study.supports:
        try:
            flush.append(sup.shape if sup.shape is not None else study.region_shape(sup.region)[0])
        except ValueError:
            pass
    for case in study.load_cases:
        for ld in case.loads:
            try:
                flush.append(ld.shape if ld.shape is not None else study.region_shape(ld.region)[0])
            except ValueError:
                pass
    if o.fillet and o.blend > 0:
        # Material against a preserved shape runs on through the design
        # space's boundary like a flush face, so the exact trim below cuts it
        # level with the shape's own end face instead of leaving the end a
        # fraction of a millimetre proud of it (a lip round every full-height
        # boss: the bell crank's).
        # Not the design space's skin: it wraps the whole exterior, and as a
        # flush face it seats the field outward everywhere and fills the
        # interior (a push pad's 7.8 cm^3 interior meshed as 17 cm^3).
        flush = flush + [r.shape for r in study.preserve if r.id != "skin"]
    acc = getattr(study, "access", None)
    if acc is not None and acc.kind == "milling":
        # The stock face no cutter reaches (the bottom of a part milled from
        # +z) stays flat stock: flush, so the mesh cannot round its edges
        # into a sliver of undercut. A plate milled from +z with only its bolt
        # holes held read 590-790 mm^3 unreachable, all at its bottom edges.
        from .shapes import Box

        lo, hi = (np.asarray(b, float) for b in study.bounds())
        t = 0.5 * domain.pitch
        for a in range(3):
            signs = {sg for ax, sg in acc.directions if ax == a}
            if len(signs) != 1:
                continue
            blo, bhi = lo.copy(), hi.copy()
            if signs == {1}:      # cut from +a: the -a face is stock
                blo[a], bhi[a] = lo[a] - t, lo[a] + t
            else:
                blo[a], bhi[a] = hi[a] - t, hi[a] + t
            flush.append(Box(blo, bhi))
    draft = None
    if acc is not None and acc.kind == "casting" and acc.draft > 0:
        from .manufacture import symmetric_parting

        centre = domain.origin + 0.5 * np.asarray(domain.dims) * domain.pitch
        draft = (acc.draw[0], acc.draw[1], len(acc.directions), acc.draft, symmetric_parting(study, acc, centre))
    xphys, bridged = _bridge_pieces(domain, xphys, o.level)

    def smooth(iso):
        keep_thin = bool((getattr(study, "raw", None) or {}).get("resolution", {}).get("keepThinMembers", False))
        _smooth_surface(iso, domain, xphys, o.taubin_iterations, keep_thin, min_member=study.min_member,
                        unsmooth=o.unsmooth, keep_out=[r.shape for r in study.keep_out])
        if o.fair:
            from .fairform import fair_iso

            fair_iso(iso, domain.pitch, [r.shape for r in list(study.preserve) + list(study.keep_out)]
                     + [HeldFace(f, 2.0 * domain.pitch) for f in mated_faces(study)],
                     unsmooth=o.unsmooth, within=list(study.design_space) + [r.shape for r in study.preserve])

    # a drafted cast part is smoothed on the way (_isosurface), before its walls are leaned
    settle = smooth if draft is not None and o.taubin_iterations and o.fair else None
    # The field is filleted and run on into preserved shapes (below), but not
    # into the design space's skin: it wraps the whole exterior, so a 3 mm
    # fillet to it lines every inside corner, and the run-on near it fills
    # the cavity outright (a push pad's 7.8 cm^3 interior meshed as 16.9).
    # The exact union afterwards still adds the skin itself.
    inner = [r.shape for r in study.preserve if r.id != "skin"]
    try:
        iso = _isosurface(domain, xphys, o, [r.shape for r in study.keep_out], study.min_member,
                          flush=flush, preserve=inner, design=list(study.design_space),
                          draft=draft, skin=[r.shape for r in study.preserve if r.id == "skin"],
                          bearing=_bearing_shapes(study), mates=mated_faces(study), settle=settle,
                          wall=_process_min_wall(study), spots=[c.shape for c in seats])
    except ValueError as exc:
        # Nothing designed, but preserved geometry to deliver: a fixed
        # exterior whose bare skin already meets every target (a touch
        # zone the skin alone makes pliable) is the skin itself.
        if "never reaches solid" not in str(exc) or not study.preserve:
            raise
        iso = None
    parting = iso.metadata.get("parting") if iso is not None else None
    info = {"isoTriangles": int(len(iso.faces)) if iso is not None else 0}
    for key in ("seats", "wrapped"):
        if iso is not None and iso.metadata.get(key):
            info[key] = iso.metadata[key]
    if bridged:
        info["bridged"] = bridged
    if iso is None:
        pass
    elif draft is not None:
        if settle is not None:
            from .fairform import lay_edges

            info["faired"] = True
            iso.faces = lay_edges(np.asarray(iso.vertices), iso.faces)
            if o.g2:
                from .g2field import settle as onto_field
                from .manufacture import wall_draft

                def steep(T):
                    # (the rim of a channel across the draw, cored or drilled, is rounded over a field step like any other)
                    lean, drawn, line = wall_draft(study, acc, domain.pitch, parting, T, past=domain.pitch / o.upsample)
                    return (lean < acc.draft) & ~drawn & ~line

                info["g2"] = onto_field(iso, domain.pitch / o.upsample, o.max_triangles,
                                        list(study.design_space) + [r.shape for r in study.preserve],
                                        wrong=steep)
    elif o.taubin_iterations:
        smooth(iso)
        info["faired"] = o.fair
        if o.fair and o.g2:
            from .g2field import settle as onto_field

            info["g2"] = onto_field(iso, domain.pitch / o.upsample, o.max_triangles,
                                    list(study.design_space) + [r.shape for r in study.preserve])
    if iso is not None and study.preserve and o.fillet and o.blend > 0:
        _snap_to_flat_faces(iso, [r.shape for r in study.preserve], domain.pitch / o.upsample, o.blend)
        _run_out_on_cylinders(iso, [r.shape for r in study.preserve], domain.pitch / o.upsample)
    if iso is None:
        organic = m3d.Manifold()
    elif len(iso.faces) > o.max_triangles:
        # Decimate the organic surface before the booleans, never after: a
        # decimated part shaves the exact preserved faces (a bore wall moved
        # a few hundredths of a millimetre reads as preserved geometry lost).
        try:
            simplified = iso.simplify_quadric_decimation(face_count=o.max_triangles)
            if simplified.is_watertight:
                iso = simplified
        except Exception:  # noqa: BLE001 - decimation is an optimization, never fatal
            pass
    if iso is not None:
        try:
            organic = manifold_from_trimesh(iso)
        except ValueError:
            # Marching cubes is closed by construction, but a degenerate sliver can
            # still trip manifold3d; trimesh's repair is enough for those.
            import trimesh
            trimesh.repair.fix_winding(iso)
            trimesh.repair.fill_holes(iso)
            organic = manifold_from_trimesh(iso)

    total = organic.volume()
    # Drop the small bodies by cutting them away, not by rebuilding from the
    # big ones: decompose() lists an enclosed cavity's surface as a body of
    # negative volume, and rebuilding without it filled the cavity. Inside a
    # closed exterior (a handheld's skin, every rib joined to it) the whole
    # interior is one such cavity: the part came out solid, 90 cm^3 for 17%.
    organic_bodies = _bodies(organic)
    small = [b for b in organic_bodies if 0 < b.volume() < o.min_body_fraction * total]
    fragments = []
    field = None
    if small:
        field = _FieldBodies(domain, xphys, o.level)
        main = field.of(organic_bodies[0]) if field is not None else set()
        fragments += [_fragment(b, "organic", field, main) for b in small]
        organic = organic - (m3d.Manifold.batch_boolean(small, m3d.OpType.Add) if len(small) > 1 else small[0])

    # Trim to the design space (and preserved geometry) exactly: flat,
    # flush faces wherever the design reaches its boundary. Circles fine
    # enough to be 0.002 mm true (sharp.exact_manifold): at a fixed 96
    # segments a 48 mm sleeve's facets were 0.026 mm off its cylinder.
    from .sharp import exact_manifold

    envelope = m3d.Manifold.batch_boolean(
        [exact_manifold(sh) for sh in study.design_space] + [exact_manifold(r.shape) for r in study.preserve],
        m3d.OpType.Add)
    organic_raw = organic
    _diag('organic', organic)
    _diag('envelope', envelope)
    organic = organic ^ envelope
    _diag('organic ^ envelope', organic)
    # A clearance keep-out (bore false) keeps the designed material out and
    # leaves what is drawn (preserved shapes, the skin): the whole zone comes
    # out of the designed material, then the drawn shapes go in. (Cutting
    # the zone less the drawn shapes left the designed material meeting the
    # touch microphone's rails along their edges: a row of necks on each.)
    # A bore, or one with cutsPreserve, cuts through everything.
    clear_ko = [r for r in study.keep_out if not getattr(r, "cuts", True)]
    if clear_ko:
        ck = m3d.Manifold.batch_boolean([exact_manifold(r.shape) for r in clear_ko], m3d.OpType.Add)
        organic = organic - ck
    part = organic
    if study.preserve:
        pres = m3d.Manifold.batch_boolean([exact_manifold(r.shape) for r in study.preserve], m3d.OpType.Add)
        _diag('pres', pres)
        part = part + pres
        _diag('organic + pres', part)
    if acc is not None and acc.kind == "milling":
        from . import profilemill

        if cutterfield.applies(study):
            # shaped untrimmed, so the design space and the drawn shapes
            # still cut and stand exactly
            before = part.volume()
            shaped, pinfo = cutterfield.closure(organic_raw, pres if study.preserve else None, study,
                                                 float(domain.pitch), o.blend)
            part = shaped ^ envelope
            if clear_ko:
                part = part - ck
            if study.preserve:
                part = part + pres
            filled = max(float(part.volume() - before), 0.0)
            info["cutterShaped"] = pinfo
        elif profilemill.applies(study):
            # 2.5-axis from one side: stack of exact 2D levels, corners opened to
            # the cutter, so reach holds by construction on any grid
            part, filled, pinfo = profilemill.closure(part, study, envelope)
            info["profileMilled"] = pinfo
        else:
            part, filled = _fill_unmachinable(part, study, domain, envelope)
        if filled:
            info["unmachinableFilled"] = filled
            # the STEP is built from this one: the filled part, not the
            # design plus the fill, whose stepped walls run a hair off the
            # design's own and leave sheets between (96 bodies where the part is one)
            organic_raw = part
    cut_ko = [r for r in study.keep_out if getattr(r, "cuts", True)]
    if cut_ko:
        part = _take_out(part, study, cut_ko)

    # decompose() lists an enclosed cavity as a body of negative volume: it
    # is the part's (a sealed plenum's), not a fragment
    field = None
    specks = 0.0
    if study.preserve:
        # (without the skin's forced cells: a sliver of the exact skin is no member the field carried)
        def _held(c, f=_FieldBodies(domain, xphys, o.level, with_skin=False)):
            i = np.floor((c - f.origin) / f.pitch).astype(int)
            return bool(np.all(i >= 0) and np.all(i < np.array(f.labels.shape)) and f.labels[tuple(i)] > 0)
        part, specks = _drop_specks(part, float(domain.pitch) ** 3, _held)
    bodies = [b for b in _bodies(part) if b.volume() > 0]
    if not bodies:
        raise ValueError("reconstruction produced an empty part")
    # A body is part of the result if it is the main one or it carries
    # preserved geometry; anything else is a fragment the subtract cut loose.
    kept = [bodies[0]]
    loose = []
    dropped = specks
    if study.preserve:
        pres_man = m3d.Manifold.batch_boolean([exact_manifold(r.shape) for r in study.preserve], m3d.OpType.Add)
    cell = float(domain.pitch) ** 3
    for b in bodies[1:]:
        if study.preserve and (b ^ pres_man).volume() > 1e-6:
            if b.volume() < cell:
                # a sliver of a drawn shape smaller than a cell, standing
                # apart from everything (the speaker cradle's flank, 0.2 mm
                # thick where its trim met the driver's clearance: 0.4 mm^3)
                # is one the grid never held and the design never carried:
                # it goes unless the field has material there
                field = field or _FieldBodies(domain, xphys, o.level)
                if not field.of(b):
                    loose.append(b)
                    dropped += b.volume()
                    continue
            kept.append(b)
        else:
            loose.append(b)
            dropped += b.volume()
    if loose:
        # cut the fragments away rather than rebuilding from the kept
        # bodies, which would fill every enclosed cavity
        field = field or _FieldBodies(domain, xphys, o.level)
        main = set()
        for b in kept:
            main |= field.of(b)
        fragments += [_fragment(b, "trim", field, main) for b in loose]
        part = part - (m3d.Manifold.batch_boolean(loose, m3d.OpType.Add) if len(loose) > 1 else loose[0])
        # out of the STEP's body too: a bar put in below can touch one, and
        # it would come back (a shelf bracket's 1,609 mm^3 rib)
        for b in loose:
            organic_raw = organic_raw - b
    repairs, planned = _Repairs(), part
    if len(kept) > 1:
        field = field or _FieldBodies(domain, xphys, o.level)
        wclip = envelope
        if cut_ko:
            wclip = envelope - m3d.Manifold.batch_boolean([exact_manifold(r.shape) for r in cut_ko],
                                                          m3d.OpType.Add)
        part, kept, welded = _weld_field_joints(part, kept, field, float(domain.pitch), wclip)
        if welded:
            info["weldedGapVolume"] = welded
        if len(kept) > 1 and getattr(study, "min_member", None):
            part, kept, bridged = _bridge_loose(part, kept, float(study.min_member), wclip)
            if bridged:
                info["bridgedLooseVolume"] = round(bridged, 4)
        if info.get("weldedGapVolume") or info.get("bridgedLooseVolume"):
            repairs.note(planned, part)
    info["bodies"] = len(kept)
    # (the organic specks dropped before the trim count too: a rib severed
    # in the field's meshing is one of those)
    info["droppedFragmentVolume"] = float(dropped + sum(f["volume"] for f in fragments if f["stage"] == "organic"))
    if fragments:
        info["droppedFragments"] = sorted(fragments, key=lambda f: -f["volume"])[:20]
        severed = [f for f in fragments if f.get("connectedInField")]
        if severed:
            info["severedFragmentVolume"] = float(sum(f["volume"] for f in severed))

    # a neck may stand in a clearance zone (where the drawn shapes it joins
    # stand too: the touch microphone's rails in its board's clear zone,
    # met flush there by the cut interior), never in a bore or a way in
    clip, ko_all, hold = envelope, None, None
    if cut_ko:
        ko_all = m3d.Manifold.batch_boolean([exact_manifold(r.shape) for r in cut_ko], m3d.OpType.Add)
        clip = envelope - ko_all
    if study.preserve:
        hold = m3d.Manifold.batch_boolean([exact_manifold(r.shape) for r in study.preserve], m3d.OpType.Add)
    min_wall = _process_min_wall(study)
    if min_wall and cut_ko:
        try:
            formed, unformed = _drop_unformed(part, study, cut_ko, min_wall)
            part = repairs.note(part, formed) if unformed else formed
        except Exception as exc:  # noqa: BLE001 - the part stands as meshed; processcheck still reports
            unformed = []
            info["unformedDropFailed"] = f"{type(exc).__name__}: {exc}"
        if unformed:
            info["unformedDropped"] = unformed
    part = opened = _join_slivers(part)
    part, pinches = _fill_pinches(part, clip=clip, keep_out=ko_all, hold=hold)
    if pinches and not _stl_watertight(_drop_slivers(trimesh_from_manifold(part))):
        # contacts the clipped balls could not close (where three drawn
        # surfaces meet, the touch microphone's base, rails and skin):
        # balls of at most 0.27 mm, free of the envelope and the drawn
        # skin but never in a cut keep-out: a bore or a driver's way in is
        # where a pin, a screw head or a tool goes (the MJF wrist link's J6
        # driver bore took 1.3 mm^3 of balls at its boss face, unclipped)
        part, more = _fill_pinches(part, rounds=4, clip=_outside(part, ko_all))
        pinches += more
    if pinches:
        info["pinchesFilled"] = pinches
        repairs.note(opened, part)
    bodies = [r.body for r in study.keep_out if getattr(r, "body", None) is not None]
    if bodies:
        # last of all, the real parts' bodies out of everything: two solids
        # cannot share space, whatever put material there (a pinch ball, a
        # neck the fallback grew, a sliver between a cut and a weld; the
        # smart button's board kept 0.08 mm of one)
        bm = m3d.Manifold.batch_boolean([exact_manifold(b) for b in bodies], m3d.OpType.Add)
        before = part
        part = part - bm
        if before.volume() - part.volume() > 1e-6:
            info["bodyCut"] = round(float(before.volume() - part.volume()), 4)
            repairs.note(before, part)
    mesh = _drop_slivers(trimesh_from_manifold(part))
    if not _stl_watertight(mesh):
        # a boolean can leave sliver pairs only an STL's weld exposes
        # (edges shared by four faces); a pass back through manifold3d
        # drops them. It refuses a mesh that is not a 2-manifold (the full-
        # tier wrist yoke's search part, the sensor puck's 15% outcome
        # unwelded): weld by position first, as an STL reader would, and
        # keep the mesh as it is if it still refuses.
        import trimesh

        w = trimesh.Trimesh(*stl_weld(mesh.vertices, mesh.faces), process=False)
        try:
            again = _drop_slivers(trimesh_from_manifold(manifold_from_trimesh(w)))
        except ValueError:
            again = None
        if again is not None and _stl_watertight(again):
            mesh = again
    unbroken = None
    if mesh_block.get("edgeBreak"):
        from .edgebreak import break_edges, turned_caps

        cut, info["edgeBreak"] = break_edges(mesh, float(mesh_block["edgeBreak"]))
        # where a cutter runs out of a face it leaves slivers that an STL's weld tears open
        cut = _drop_slivers(cut)
        try:
            weld = trimesh_from_manifold(manifold_from_trimesh(type(cut)(*stl_weld(cut.vertices, cut.faces), process=False)).simplify(1e-5))
            weld = _drop_slivers(weld)
            weld.faces = turned_caps(np.asarray(weld.vertices), weld.faces)
            cut = weld if _stl_watertight(weld) else cut
        except ValueError:                       # not one solid once welded
            pass
        if _stl_watertight(cut):
            mesh, unbroken = cut, mesh
        else:
            info["edgeBreak"] = {"size": float(mesh_block["edgeBreak"]), "edges": 0, "length": 0.0, "removed": 0.0,
                                 "warning": "the edges stay sharp: broken, the part was no closed solid as an STL"}
    mesh = _unfold_float32(mesh, info)
    if parting is not None:
        mesh.metadata["parting"] = parting
        info["parting"] = parting
    if unbroken is not None:
        mesh.metadata["unbroken"] = unbroken
    _attach_plan(mesh, study, organic_raw, repairs)
    info["triangles"] = int(len(mesh.faces))
    info["volume"] = float(mesh.volume)
    info["watertight"] = bool(mesh.is_watertight) and _stl_watertight(mesh)
    return mesh, info
