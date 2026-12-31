"""Dead ends: struts the optimizer started and never joined, taken out.

A piece of the part that hangs on by one neck, with no support, load or drawn
shape on it, carries nothing: the forces on it have to balance across the
neck, and there are none. On a coarse grid the search leaves such pieces
behind as drips (a sensor mount had four, each on a neck that was the
thinnest place of the part).

`dead_ends` finds them on a grid: from every loose end of the
solid's skeleton back to where it joins, is there a place where a cut the
size of the member itself leaves a piece with nothing on it, longer than it is
thick? Shorter is a bump, and stays. A plate's corner is no dead end: a cut the
size of the plate's thickness does not part it.

Checked 2026-12-31 on the saved fields of six eval parts. Assumed: weight and
stiffness are what the material is for. A fin that sheds heat is a dead end
too, and so is ballast, so parts with a thermal or a balance target are left
alone.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

_ALL = np.ones((3, 3, 3), int)


def dead_ends(solid, held, rounds=3):
    """Bool grid: the cells of `solid` that are dead ends. `held`: cells a
    support, a load or a drawn shape is on."""
    from skimage.morphology import skeletonize

    from .members import skeleton_graph

    solid = np.pad(np.asarray(solid, bool), 1)
    held = np.pad(np.asarray(held, bool), 1) & solid
    gone = np.zeros_like(solid)
    for _ in range(rounds):          # a twig on a twig
        left = solid & ~gone
        skel = skeletonize(left).astype(bool)
        depth = ndimage.distance_transform_edt(left)
        branches, _ = skeleton_graph(skel)
        n = ndimage.convolve(skel.astype(int), _ALL, mode="constant") - 1
        found = np.zeros_like(solid)
        for path in branches:
            ends = [n[tuple(path[0])] == 1, n[tuple(path[-1])] == 1]
            if ends[0] == ends[1]:   # joined both ways, or a body of its own
                continue
            if ends[0]:
                path = path[::-1]    # from where it joins to its loose end
            piece = _beyond(left, held, depth, path)
            if piece is not None:
                found |= piece
        if not found.any():
            break
        gone |= found
    return gone[1:-1, 1:-1, 1:-1]


def _beyond(left, held, depth, path):
    """The dead piece past the first cut along `path` that leaves one, or None."""
    along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    root = depth[tuple(path[0])]
    reach = int(np.ceil(depth[tuple(path.T)].max())) + 2
    lo = np.maximum(path.min(0) - reach, 0)
    box = tuple(slice(a, b) for a, b in zip(lo, path.max(0) + reach + 1))
    here, on = left[box], held[box]
    if on[tuple((path[-1] - lo))]:
        return None
    grid = np.stack(np.meshgrid(*[np.arange(k) for k in here.shape], indexing="ij"), -1)
    for i, c in enumerate(path[:-1]):
        if along[i] < root:          # still inside the member it hangs on
            continue
        r = depth[tuple(c)]
        if along[-1] - along[i] + depth[tuple(path[-1])] < 2.0 * r + 1.0:
            return None              # no longer than it is thick from here on
        ball = ((grid - (c - lo)) ** 2).sum(-1) <= (r + 0.5) ** 2
        lab, _ = ndimage.label(here & ~ball, _ALL)
        k = lab[tuple(path[-1] - lo)]
        if not k:
            continue
        piece = lab == k
        inner = [(slice(None),) * a + (s,) for a in range(3) for s in (0, -1)]
        if (piece & on).any() or any(piece[s].any() for s in inner):
            continue                 # it goes on, or something is on it
        # and the cut's own cells on the far side of its middle
        away = (path[min(i + 1 + int(r), len(path) - 1)] - c).astype(float)
        piece |= ball & here & ~on & ((grid - (c - lo)) @ away > 0)
        out = np.zeros_like(left)
        out[box] = piece
        return out
    return None


def prune(domain, fine, level, pad, upsample):
    """reconstruct's fine field (the design cells, `pad` round them, `upsample`
    to a cell) with the dead ends emptied, and how many were found. On the fine
    field, not the design's cells: most start as grey the smoothing brings up."""
    if domain.thermal is not None or domain.center_of_mass is not None or domain.feeding is not None:
        return fine, 0
    ijk, en = domain.mesh.elem_ijk, domain.mesh.enode
    held = np.zeros(domain.dims, bool)
    held[tuple(ijk.T)] = domain.preserve | domain.support_nodes[en].any(axis=1) | domain.load_nodes[en].any(axis=1)
    held = np.pad(ndimage.binary_dilation(held, _ALL), pad)
    for a in range(3):
        held = np.repeat(held, upsample, axis=a)
    solid = fine >= level
    dead = dead_ends(solid, held)
    if not dead.any():
        return fine, 0
    # the skeleton is not mirrored to the cell, the part is
    for axis in (domain.mirror or {}):
        dead |= np.flip(dead, "xyz".index(axis) if isinstance(axis, str) else axis) & solid & ~held
    count = ndimage.label(dead, _ALL)[1]
    # the grey round it goes too, as far as the piece is the nearest solid
    near, at = ndimage.distance_transform_edt(~solid, return_indices=True)
    out = np.where(dead[tuple(at)] & (near < 3.0 * upsample), 0.0, fine)
    return out, count
