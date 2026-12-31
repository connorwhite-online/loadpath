"""The warm tier of `loadpath rebuild` (docs/REBUILD.md 3.3): a feature of the
study moved or resized (a hole, a keep-out, a preserved boss, a support or
load region), so the design grid changed, and the previous design is mapped
onto the new grid as the optimizer's start instead of searching from scratch.

What it does, in the order the optimizer reads it:

1. Resample the previous design variables onto the new cell centres, linearly,
   as study._coarse_start does between grids. The weights are the old grid's
   active cells, so void next to a cell does not pull its value to zero.
2. Find the changed cells on the new grid: where the old and the new preserve,
   active (design space minus keep-out) or support/load-touching masks differ
   (when the two grids are offset by part of a cell, a difference one cell thick
   is the grid's own and is dropped).
   Each connected patch of them is one changed feature; within that patch's own
   size (the diameter of the largest ball inside it: Saint-Venant, the disturbance of a local
   change dies out over about the size of the change) the design is reset to the
   uniform fraction. Cells that are only added room reset themselves, not their
   neighbours. Elsewhere the old layout stands. No constant sets the distance.
3. New preserved cells are pinned solid (the optimizer does it again), voids
   are not cells of the new mesh; the free cells are scaled to the fraction the
   search asks for.
4. Every loaded interface must still stand on a piece of the start that a
   support holds (loose_loads: the kept layout, solid at 0.5 before it is
   scaled to the fraction, plus the reset cells, which start with material
   everywhere). If not, the start is refused and the run goes cold: a start
   with a load on void is one the optimizer never recovers from
   (study._coarse_start says the same of a coarse start). Not "one piece": a
   delivered part can leave a support it does not need on a piece of its own
   (the belt tensioner's does), and scaling a layout down to a larger design
   space's fraction takes its thin members under 0.5 without moving them.

The mapped start enters `study.run_one` through rebuild.Seed, the same seeded
path the step tier uses, so what is delivered went through verify_part and the
confirm read as a cold run's pick does. Assumed: the grid pitch is the previous
run's (carried_study sets it), so the map is a shift and a local reset, not a
change of scale. Checked against: tests/test_warmmap.py (the geometry of the
map) and docs/REBUILD.md section 6 (bell-crank, a boss moved by its radius).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

_CONN26 = np.ones((3, 3, 3), bool)


def cell_flags(domain) -> tuple[np.ndarray, np.ndarray]:
    """(preserved, touching) per active cell: pinned solid; and holding a support or load node."""
    mesh = domain.mesh
    nodes = np.asarray(domain.support_nodes, bool) | np.asarray(domain.load_nodes, bool)
    return np.asarray(domain.preserve, bool).copy(), nodes[mesh.enode].any(axis=1)


def grid_of(domain) -> dict:
    """What a later grid needs of this one: origin, pitch, dims, the active cells and their flags."""
    pres, touch = cell_flags(domain)
    return {"origin": np.asarray(domain.origin, float), "pitch": float(domain.pitch),
            "dims": np.asarray(domain.dims, int), "ijk": np.asarray(domain.mesh.elem_ijk, np.int32),
            "pres": pres, "touch": touch}


def _full(dims, ijk, values, fill=0.0):
    g = np.full(tuple(int(d) for d in dims), fill, values.dtype if hasattr(values, "dtype") else float)
    g[tuple(np.asarray(ijk).T)] = values
    return g


def changed_cells(old: dict, domain) -> tuple[np.ndarray, np.ndarray]:
    """On the new grid (domain.dims): the cells where the masks of the previous grid (active, preserved,
    touching a support or load), read at the new cell centres, differ from the new ones; and those of them that are
    only room, free cells where there was no design space (a longer envelope, a hole that moved away)."""
    pitch = float(domain.pitch)
    dims = tuple(int(d) for d in domain.dims)
    ii = np.stack(np.meshgrid(*[np.arange(d) for d in dims], indexing="ij"), axis=-1).reshape(-1, 3)
    centers = np.asarray(domain.origin, float) + (ii + 0.5) * pitch
    f = (centers - old["origin"]) / pitch - 0.5          # in the old grid's cell coordinates
    near = np.rint(f).astype(int)
    inside = ((near >= 0) & (near < old["dims"])).all(axis=1)
    o_act = np.zeros(len(ii), bool)
    o_pres = np.zeros(len(ii), bool)
    o_touch = np.zeros(len(ii), bool)
    nj = tuple(np.clip(near, 0, old["dims"] - 1).T)
    for dst, src in ((o_act, np.ones(len(old["ijk"]), bool)), (o_pres, old["pres"]), (o_touch, old["touch"])):
        dst[:] = _full(old["dims"], old["ijk"], src, False)[nj] & inside
    n_act = np.zeros(dims, bool)
    n_act[tuple(domain.mesh.elem_ijk.T)] = True
    n_pres, n_touch = cell_flags(domain)
    gp = _full(dims, domain.mesh.elem_ijk, n_pres, False).ravel()
    gt = _full(dims, domain.mesh.elem_ijk, n_touch, False).ravel()
    ga = n_act.ravel()
    changed = ((o_act != ga) | (o_pres != gp) | (o_touch != gt)).reshape(dims)
    room = (~o_act & ga & ~gp & ~gt).reshape(dims)
    shift = (np.asarray(domain.origin, float) - old["origin"]) / pitch
    if np.abs(shift - np.rint(shift)).max() > 1e-6:
        # The grids are offset by a part of a cell (the design space grew), so a surface the study did not
        # touch is cut by different cells: a difference one cell thick is the grid's, not the study's. A
        # change must be thicker than a cell on each side to count (an opening by one cell).
        changed = ndimage.binary_opening(changed, structure=_CONN26)
    return changed, room & changed


def resample(old: dict, x_old: np.ndarray, domain) -> np.ndarray:
    """The previous design at the new active cells' centres (linear, weighted by the old active cells)."""
    mesh = domain.mesh
    f = (mesh.elem_centers() - old["origin"]) / old["pitch"] - 0.5
    gx = _full(old["dims"], old["ijk"], np.asarray(x_old, float), 0.0)
    gw = _full(old["dims"], old["ijk"], np.ones(len(old["ijk"])), 0.0)
    num = ndimage.map_coordinates(gx, f.T, order=1, mode="nearest")
    den = ndimage.map_coordinates(gw, f.T, order=1, mode="nearest")
    return np.where(den > 1e-9, num / np.maximum(den, 1e-9), np.nan)


def reset_zone(changed: np.ndarray) -> tuple[np.ndarray, list]:
    """Cells within one feature size of a changed cell: each connected patch of changed cells resets the
    cells nearer to it than its own size, the diameter of the largest ball inside the patch (in cells, at
    least one). A bore moved by its radius leaves a crescent about a radius thick, and a keep-out drawn
    as a long bar moved sideways a sliver as wide as the move: the disturbance of a local change dies out
    over its thickness, not over the length of the bar."""
    lbl, n = ndimage.label(changed, structure=_CONN26)
    if n == 0:
        return np.zeros(changed.shape, bool), []
    ext = np.empty(n)
    for k, box in enumerate(ndimage.find_objects(lbl)):
        sl = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in box)
        inner = lbl[sl] == k + 1
        # only cells of the grid around the patch bound it: a patch through the whole thickness of a plate
        # (a bore) is as wide as it is across the plate, not one cell deep
        ext[k] = max(1.0, 2.0 * float(ndimage.distance_transform_edt(inner).max()) - 1.0) if not inner.all() \
            else float(max(inner.shape))
    dist, idx = ndimage.distance_transform_edt(lbl == 0, return_indices=True)
    nearest = lbl[tuple(idx)]                            # the patch each cell is nearest to
    zone = (lbl > 0) | (dist <= ext[np.maximum(nearest, 1) - 1])
    return zone, [{"cells": int((lbl == k + 1).sum()), "extent": float(ext[k])} for k in range(n)]


def _scale_to(x: np.ndarray, free: np.ndarray, vf: float) -> np.ndarray:
    """Scale the free cells' values by one factor (clipped to 1) so their mean is vf."""
    if not free.any() or x[free].sum() <= 0:
        return np.where(free, vf, x)
    lo, hi = 0.0, 1.0
    while np.clip(hi * x[free], 0, 1).mean() < vf and hi < 1e6:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if np.clip(mid * x[free], 0, 1).mean() < vf:
            lo = mid
        else:
            hi = mid
    out = x.copy()
    out[free] = np.clip(hi * x[free], 0, 1)
    return out


def loose_loads(domain, solid: np.ndarray) -> int:
    """How many of the loads and the drawn interfaces that hold nothing (onepiece.interface_groups) stand on no piece of the solid cells that also stands on a support."""
    from .onepiece import interface_groups, support_groups

    mesh = domain.mesh
    ijk = tuple(mesh.elem_ijk.T)
    lbl, _ = ndimage.label(_full(domain.dims, mesh.elem_ijk, np.asarray(solid, bool), False), structure=_CONN26)
    el = lbl[ijk]
    # the loads drawn on the grown part itself, one group per contact that touches on the node grid
    nijk = mesh.node_ijk
    ln = np.asarray(domain.load_nodes, bool)
    lg, n = ndimage.label(_full(nijk.max(axis=0) + 1, nijk[ln], np.ones(int(ln.sum()), bool), False), structure=_CONN26)
    on_load = lg[tuple(nijk.T)]
    loaded = [np.flatnonzero(on_load == k) for k in range(1, n + 1)]

    def pieces(nodes):
        on = np.zeros(mesh.n_nodes, bool)
        on[nodes] = True
        return set(np.unique(el[on[mesh.enode].any(axis=1)]).tolist()) - {0}

    held = set().union(*[pieces(g) for g in support_groups(domain)])
    return sum(1 for g in interface_groups(domain) + loaded if not pieces(g) & held)


class Mapped:
    """The previous design on a new domain: `start(vf)` gives the start design at a fraction, or None with
    `why` when the mapped start cannot stand (a load left on void)."""

    def __init__(self, old: dict, x_old: np.ndarray, domain):
        self.domain = domain
        self.changed, room = changed_cells(old, domain)
        # Room added disturbs nothing beside it: the old layout still carries what it did, and the new cells start
        # at the uniform fraction like any others. What moved, went or is held differently resets around itself.
        self.zone, self.patches = reset_zone(self.changed & ~room)
        self.zone |= room
        self.old = old
        self.x = resample(old, x_old, domain)
        ijk = tuple(domain.mesh.elem_ijk.T)
        self.reset = self.zone[ijk] | ~np.isfinite(self.x)
        self.why = None
        pres = np.asarray(domain.preserve, bool)
        self.loose = loose_loads(domain, (np.nan_to_num(self.x) > 0.5) | self.reset | pres)

    def start(self, vf: float) -> np.ndarray | None:
        d = self.domain
        pres = np.asarray(d.preserve, bool)
        x = np.where(self.reset, vf, np.nan_to_num(self.x))
        x = np.clip(x, 0.0, 1.0)
        x[pres] = 1.0
        x = _scale_to(x, ~pres, vf)
        x[pres] = 1.0
        if self.loose:
            self.why = (f"the mapped start leaves {self.loose} load(s) on void or on a piece no support holds")
            return None
        self.why = None
        return x

    def carried(self, *fields) -> tuple | None:
        """The previous part itself with the edit drawn into it: each of its finished fields (densities, the field it
        was meshed from) on the new cells, solid where the edit preserves. Room the previous part never had goes on
        from its nearest old cell: the hole that moved away is plugged where its wall was solid, a member that ended at
        the old envelope runs on to the new one. No optimizing: the part a designer would get by moving the hole and
        leaving the rest. None when a load then stands on no piece a support holds."""
        pres = np.asarray(self.domain.preserve, bool)
        ijk = self.domain.mesh.elem_ijk
        near = ndimage.distance_transform_edt(~_full(self.domain.dims, ijk, np.isfinite(self.x), False),
                                              return_distances=False, return_indices=True)

        def on_new(f):
            x = np.nan_to_num(_full(self.domain.dims, ijk, resample(self.old, f, self.domain), 0.0))
            return np.where(pres, 1.0, np.clip(x[tuple(near)][tuple(ijk.T)], 0, 1))
        out = [None if f is None else on_new(f) for f in fields]
        return None if loose_loads(self.domain, (out[-1] if out[-1] is not None else out[0]) > 0.5) else tuple(out)

    def summary(self) -> dict:
        n = int(self.reset.sum())
        return {"changedCells": int(self.changed.sum()), "patches": self.patches[:8],
                "resetCells": n, "resetShare": n / max(len(self.reset), 1)}
