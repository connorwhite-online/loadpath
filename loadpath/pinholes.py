"""Holes worn through a thin web of grown material, closed before meshing.

The density field ends a web where it falls under the surface's level, so one near that level comes out pierced: a motor mount's two
side walls had openings 1.4 and 0.5 mm wide, torn where they met. A printer's bead or a powder's sinter shuts such a hole by itself
(`minHole`), badly, and what is checked is then not what is made.

A pinhole is what a ball `minHole` wide cannot pass: the solid is closed by that ball, and of what that adds the plugs are kept, the
pieces with open space on two sides that they part. A notch, a groove and a pit have one side and stay. One mostly inside
a keep-out is a drawn opening and stays. The web thins to nothing at the hole's edge, so a plug as thin as it finds it is a torn film: it is built out to
the thinnest member the part may have and blended into the web over as much again.

Checked 2027-01-02 on the saved fields of four eval parts: the motor mount's four holes are found, and nothing on the arm link, the bell
crank and the hook. Assumed: material added there harms no load case (it never raises compliance), and weighs what the verified mass
says.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

ACROSS = 8                        # readings across the hole: the field's step may be as wide as it is
ALL = np.ones((3, 3, 3), bool)    # cells that touch


def _added(solid, h, narrow):
    """What closing `solid`, cells of h mm, by a ball `narrow` across adds."""
    from .reconstruct import edt

    grown = (edt(~solid) - 0.5) * h < 0.5 * narrow
    return ((edt(grown) - 0.5) * h >= 0.5 * narrow) & ~solid


def plugs(fine, step, level, narrow):
    """[(points (n, 3), in steps of the field; how deep, mm)] of every hole through the solid narrower than `narrow` mm."""
    from .reconstruct import edt

    finer = max(1, int(round(ACROSS * step / narrow)))
    pad, found = int(np.ceil(narrow / step)) + 2, []
    maybe, _ = ndimage.label(_added(fine >= level, step, narrow + 2.0 * step), ALL)
    for which, sl in enumerate(ndimage.find_objects(maybe), 1):
        lo = np.array([max(s.start - pad, 0) for s in sl])
        box = fine[tuple(slice(a, s.stop + pad) for a, s in zip(lo, sl))]
        if min(box.shape) < 2 or (box < level).all():
            continue
        solid = ndimage.zoom(box, [((n - 1) * finer + 1) / n for n in box.shape], order=1) >= level
        lab, _ = ndimage.label(_added(solid, step / finer, narrow), ALL)
        wide = int(np.ceil(narrow * finer / step))
        size = np.bincount(lab.ravel())
        here = np.zeros(len(size), bool)          # a box reaches into its neighbours: each plug is its own region's
        c = np.argwhere(lab > 0)
        here[lab[tuple(c.T)][maybe[tuple((np.round(c / finer).astype(int) + lo).T)] == which]] = True
        for i, s in enumerate(ndimage.find_objects(lab), 1):
            if size[i] < finer ** 2 or not here[i]:               # (a crumb in a crease)
                continue
            if any(a.start == 0 or a.stop == n for a, n in zip(s, solid.shape)):
                continue                                          # a slot that runs on past the box, closed by the box's end
            at = tuple(slice(max(a.start - wide - 1, 0), a.stop + wide + 1) for a in s)
            own = lab[at] == i
            # the open space a hole's width round it: still one round a groove's lip, in two parts where it parts two sides
            ends, n = ndimage.label(~solid[at] & (lab[at] == 0) & (edt(~own) <= wide), ALL)
            ends[~np.isin(ends, np.unique(ends[ndimage.binary_dilation(own, ALL)]))] = 0
            ends = [ends == k for k in np.unique(ends) if k]
            if len(ends) > 1:
                near = np.sort([edt(~e)[own] for e in ends], axis=0)         # of each point, to the open at either end
                found.append((lo + (np.argwhere(own) + [a.start for a in at]) / finer,
                              float(np.median(near[0] + near[1]) - 1.0) * step / finer))
    return found


def close(fine, step, level, narrow, thick, drawn=None):
    """(`fine` with every hole narrower than `narrow` mm closed by a web `thick` mm thick, how many). `drawn` (points, in
    steps -> mm): how far outside what is kept clear they are; a hole mostly in there is a drawn one, and left."""
    from scipy.spatial import cKDTree

    from .reconstruct import _field_distance, _g2_union

    P = plugs(fine, step, level, narrow)
    if drawn is not None:
        out = [drawn(p) > 0.0 for p, _ in P]
        P = [(p[o], deep) for (p, deep), o in zip(P, out) if o.mean() > 0.5]
    if not P:
        return fine, 0
    reach = int(np.ceil(2.0 * thick / step)) + 2
    at = np.concatenate([p for p, _ in P])
    near = np.zeros(fine.shape, bool)
    near[tuple(np.clip(np.round(at).astype(int), 0, np.array(fine.shape) - 1).T)] = True
    near = np.argwhere(ndimage.binary_dilation(near, ALL, iterations=reach))
    d = np.min([cKDTree(p).query(near)[0] * step - max(0.5 * (thick - deep), 0.25 * step) for p, deep in P], axis=0)
    dm = _field_distance(fine, step, level)[tuple(near.T)]
    on = d - dm < thick                                       # (past the blend nothing is touched)
    near, du = tuple(near[on].T), _g2_union(dm[on], d[on], thick)
    out = fine.copy()
    out[near] = np.maximum(fine[near], np.clip(level - du / (4.0 * step), 0.0, 1.0))      # (as steep as the other blends)
    return out, len(P)
