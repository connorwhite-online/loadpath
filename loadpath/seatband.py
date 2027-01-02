"""A seat comes out whole: the plate behind a face that a body sits on.

Where a load comes through a stiff body (`loads[].mate`), the search decides which of the face's room is contact. On a ring round
a motor it takes nearly all of it, but the grid leaves the plate's edges where its cells happened to end: the plate reaches the bore
here and stops a millimetre short there, the exact cut then chips it, a screw boss stands out of the skin, and the plate's back is a
row of dimples round the bosses (a robot arm's elbow, 2026-12-31, drawn by hand for its picture; this is that, for any seat).

`complete` works on the field the surface is meshed from, before the surface is smoothed:

- room the contact leaves free is a gap only if a member fits in it. What is narrower than the minimum member (`study.min_member`), between
  two patches of contact or between the contact and the edge of the face, is the grid's doing, and is filled. A face held at a
  few spots stays held at them: nothing is drawn over the room between;
- what the body runs on past the face's edge is left where it grows into a member and taken back to the edge where it is a sliver;
- the filled face is carried down to the plate's own depth, the median of what the search put there (never short of a drawn boss
  behind it plus the wall the process needs), and its back is cut there, on a plane parallel to the face. Half the back was deeper and half less,
  so the plate weighs what it did;
- only if it is a plate: at least half of it ends within half a member of that depth. A rib or a strut standing on the back is left
  standing, and the plane eases off towards it and past the edge of the face;
- where a run-on leaves the edge, a hollow in the outline less than half a member deep is filled to the straight line over it (`_bridged`;
  that arm's ring had one each side of its tip, 1 mm deep, and it read as a pinch in the silhouette);
- the plate round a bore gets one even outer wall (`_even`): a radius at each angle, pulled tight from where a member leaves to the face's own
  edge and its corners eased. The grid had left that arm's ring a corner and two flat stretches;
- into a bore the plate runs on past the round of its back, so the exact cut leaves a whole wall.

A face that is no plate, held at a few feet, is left as the search made it but for one thing: where two feet are joined by a strand of
contact narrower than the minimum member, or than two of the grid's cells where those are larger, the strand is made that wide and that
deep (`_strands`): the grid cannot hold less, and the strand pulled the feet's edges in to meet it (a light's mount on a handlebar,
2027-01-02: 2.2 mm wide and 1.7 mm deep on cells of 2.4 mm).

A body held by tape or glue (`mateStrength`) gets one pad: the feet's outline is filled to its convex hull, corners rounded to a member, where
the feet already cover over half of that (`_pad`). The joint holds by its area, tape is cut as one piece, and it peels from the corners a
hollow makes. On that mount two scalloped feet became one clean flange with 1.3x the area for 2% of the weight. The pad is as deep as the
joint at its strength can bend it over the widest hollow, a strip held at both ends (t = s sqrt(q / 2S)), and no less than a member or a
cell. Assumed: feet further apart than that are meant to be apart; the strength is the material's, not its layer bond's.

`wrap` does the same for a mounting plate that was drawn. A flat piece thinner than the minimum member is no member by itself: the body
carries it. Where the body covers over half of its back, it stopped a hair short of the rim on one side and ran past it on the other, and
the bare disc stuck out of the skin with a sharp edge (that arm's shoulder hub, 4 mm thick, 5 mm members). There the body goes round the
whole rim, `cover` thick, up to the plane the plate is mounted on. Pieces a member or more thick, and plates mostly bare, stay as drawn.

Checked 2027-01-02 on that arm (eyelet on a 31 mm bore, six bosses): edge torn on 13% of its length before, 2% after; 65% of the back
over 0.3 mm off one surface before, none after (`seatread`). Assumed: no load through a ring asks for more than three lobes
in its rim (that arm with the even wall: 2% more deflection than without on the finer check); the plate the search made is as thick as it
should be in the middle of its range; the shoulder hub's rim stood bare on 45% of its length before `wrap`, nowhere after, for 1.5 g in 199. A wall
bracket's two drawn plates, which the body already covers, gain 0.3% of its weight; the run's own checks judge the part that comes out.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .edtops import edt


def _ease(t):
    """0 to 1 over 0..1 with no slope and no curvature at either end."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def _signed(mask, step):
    """Signed distance (mm, negative inside) to a mask's edge, its staircase smoothed over a cell."""
    d = (edt(~mask) - edt(mask)) * step + np.where(mask, 0.5 * step, -0.5 * step)
    return ndimage.gaussian_filter(d, 1.0)


def _seat(fine, origin, step, level, face, keep_out, preserve, member, cover, k, design=(), strand=None):
    """What `complete` draws behind one mated face, or None: a dict of maps over the face's own plane."""
    from .mate import _frame

    sh, top, way = face
    lo, hi = (np.asarray(v, float) for v in sh.bounds())
    a, b = _frame(way)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) - top
    edge = 3.0 * member
    u, v = (np.arange((corners @ e).min() - edge, (corners @ e).max() + edge + step, step) for e in (a, b))
    flat = top + u[:, None, None] * a + v[None, :, None] * b
    shape = flat.shape[:2]
    room = np.asarray(sh.sdf((flat - 1e-3 * way).reshape(-1, 3))).reshape(shape)
    down = np.arange(0.5 * step, 0.5 * np.linalg.norm(hi - lo) + 4.0 * member, 0.5 * step)
    solid = np.stack([ndimage.map_coordinates(fine, ((flat - h * way - origin) / step).reshape(-1, 3).T, order=1, mode="constant")
                      .reshape(shape) >= level for h in down], -1)
    inside = room < 0
    touch = solid[..., 1] & inside
    if touch.sum() * step * step < member * member:
        return None
    depth = np.where(solid.all(-1), down[-1], down[np.argmin(solid, -1)])
    # room a keep-out takes is no gap: the plate runs on through it, and the exact cut leaves a whole wall there
    out = np.zeros(shape, bool)
    for q in keep_out:
        out |= np.asarray(q.sdf((flat - 0.5 * step * way).reshape(-1, 3))).reshape(shape) < step
    free = inside & ~touch & ~out
    # a gap a member fits in: what is left of the free room after taking a disc of that size along its inside
    core = edt(free) * step > 0.5 * member
    gap = free & (edt(~core) * step <= 0.5 * member) if core.any() else np.zeros(shape, bool)
    whole = inside & ~gap
    lab, n = ndimage.label(whole)
    whole &= np.isin(lab, np.unique(lab[touch]))
    there = depth[touch]
    deep = float(np.median(there))
    plate = np.mean(np.abs(there - deep) < 0.5 * member) >= 0.5
    if not plate:
        joint = getattr(face, "joint", None)
        pad = _pad(touch, room, joint, member, strand or member, step) if joint else None
        if pad is not None:
            return {"pad": pad[0], "deep": pad[1], "u": u, "v": v, "a": a, "b": b, "top": top, "way": way}
        ties = _strands(touch, strand or member, step)
        return {"ties": [[top + (u[0] + i * step) * a + (v[0] + j * step) * b for i, j in t] for t in ties]} if ties else None
    # no boss drawn behind the face stands out of the plate, by its back or by its edge: `cover` over it. Past its edge the
    # whole plate goes that much further out, so a ring stays a ring
    past_edge = 0.0
    for p in preserve:
        h = (top - np.array(p.bounds(), float)) @ way
        at = np.asarray(p.sdf((flat - 1e-3 * way).reshape(-1, 3))).reshape(shape)
        if (whole & (at < 0)).any() and h.max() < deep + 0.5 * member:
            deep = max(deep, float(h.max()) + cover)
            over = float(room[at < 0].max()) + cover
            past_edge = max(past_edge, over) if over < member else past_edge
    # exact where the plate ends at the face's own edge; on into a bore it ends at, past the round of its back
    side = (room if not gap.any() else np.maximum(room, _signed(whole, step))) - past_edge
    face_area, filled = float(whole.sum()), float((whole & ~touch).sum())
    if past_edge > 0:
        whole = side < 0
    edge, on = side, whole
    if len(keep_out):
        ko = np.min([np.asarray(q.sdf((flat - 0.5 * deep * way).reshape(-1, 3))) for q in keep_out], axis=0).reshape(shape)
        on = whole | ((ko < step) & (side < 1.5 * k))
        edge = side + (_signed(on, step) - side) * _ease((2.0 * k - ko) / k)
    # how far the body runs on past the plate's edge, read halfway down. Where that grows into a member it stays as it is, from
    # where it leaves the edge. What nowhere gets a member wide is where the grid's cells ended, a row of chords round a ring,
    # and goes: what is left of a run-on of T is T c(T)
    slab = ndimage.map_coordinates(fine, ((flat - 0.5 * deep * way - origin) / step).reshape(-1, 3).T, order=1, mode="constant")
    slab = slab.reshape(shape) >= level
    past = edge - _signed(slab, step)
    run = np.maximum(past, 0.0)
    line = edge - run * _ease(run / member)
    lab, n = ndimage.label(slab & (edge > 0))
    if n:
        wide = np.concatenate([[False], ndimage.maximum(np.where(slab, edge, 0.0), lab, np.arange(1, n + 1)) >= member])
        line = np.where(wide[lab[tuple(ndimage.distance_transform_edt(lab == 0, return_distances=False, return_indices=True))]],
                        edge - run, line)
    bridge, near = _bridged(whole, slab, edge, line, past, member, step)
    stood = np.any([ndimage.map_coordinates(fine, ((flat + h * way - origin) / step).reshape(-1, 3).T, order=1, mode="constant")
                    .reshape(shape) >= level for h in (0.5 * member, member, 1.5 * member)], axis=0)
    even = _even(side, slab, stood, design, flat, way, keep_out, member, step)
    below = solid[..., min(np.searchsorted(down, deep + member), len(down) - 1)]
    below &= ~whole
    return {"past": past, "line": line, "bridge": bridge, "bridged": near, "even": even,
            "outer": edt(~below) * step if below.any() else np.full(shape, 1e3), "u": u, "v": v,
            "a": a, "b": b, "top": top, "way": way, "deep": deep, "whole": whole,
            "area": face_area * step * step, "filled": filled * step * step,
            "side": side, "edge": edge,
            # where a member stands on the back
            "member": whole & (depth > deep + member)}


def _strands(touch, member, step) -> list:
    """Where contact narrower than `member` joins two wider patches: [(cell on one patch, cell on the other)], nearest to each other."""
    r = 0.5 * member
    core = edt(touch) * step >= r
    if not core.any():
        return []
    feet, n = ndimage.label(touch & (edt(~core) * step <= r))
    thin, m = ndimage.label(touch & (feet == 0), structure=np.ones((3, 3)))
    out = []
    for t in range(1, m + 1) if n > 1 else ():
        ring = ndimage.binary_dilation(thin == t, np.ones((3, 3)), iterations=2)
        meets = [q for q in np.unique(feet[ring]) if q]
        for q in meets[1:]:
            one, other = (np.argwhere(ring & (feet == w)) for w in (meets[0], q))
            d = np.linalg.norm(one[:, None] - other[None], axis=-1)
            i, j = np.unravel_index(np.argmin(d), d.shape)
            out.append((one[i], other[j]))
    return out


def _pad(touch, room, joint, member, strand, step):
    """(signed distance to the convex outline of the feet over the face's plane, the pad's depth), or None."""
    from scipy.spatial import ConvexHull

    r = 0.5 * strand
    foot = edt(~(edt(touch) * step >= r)) * step <= r            # without whiskers of contact narrower than the grid can hold
    at = np.argwhere(foot & touch)
    if len(np.unique(at[:, 0])) < 3 or len(np.unique(at[:, 1])) < 3:
        return None
    eq = ConvexHull(at).equations
    grid = np.stack(np.indices(touch.shape), -1).reshape(-1, 2)
    hull = (grid @ eq[:, :2].T + eq[:, 2]).max(1).reshape(touch.shape)
    hull = _signed((hull < 0) & (room < 0), step)                # (a face is drawn 0.1 mm thick: `room` is no depth inside it)
    if touch[hull < 0].sum() * 2 < (hull < 0).sum():
        return None
    inner = hull < -strand                                       # in by a member and out again: round corners
    if not inner.any():
        return None
    hollow = (hull < 0) & ~touch
    span = 2.0 * float(edt(hollow).max()) * step if hollow.any() else 0.0
    return _signed(inner, step) - strand, max(member, 0.5 * strand, span * np.sqrt(0.5 * joint))


def _padded(out, pts, step, level, s, k):
    """The field with the pad of `s`, its back edge round, in a fillet to what stands on it."""
    from .reconstruct import _field_distance, _g2_union

    rel = pts - s["top"]
    h = -(rel @ s["way"])
    pu, pv = rel @ s["a"], rel @ s["b"]
    near = np.flatnonzero((h > -2.0 * step) & (h < s["deep"] + 3.0 * k) & (pu > s["u"][0]) & (pu < s["u"][-1])
                          & (pv > s["v"][0]) & (pv < s["v"][-1]))
    h, r = h[near], 0.5 * s["deep"]
    uv = np.stack([(pu[near] - s["u"][0]) / step, (pv[near] - s["v"][0]) / step])
    e = ndimage.map_coordinates(s["pad"], uv, order=1, mode="nearest") + r
    f = h - s["deep"] + r
    plate = np.hypot(np.maximum(e, 0.0), np.maximum(f, 0.0)) + np.minimum(np.maximum(e, f), 0.0) - r
    dist = _field_distance(out, step, level).ravel()[near]
    got = np.minimum(np.maximum(_g2_union(dist, plate, k), -h), dist)
    moved = got < dist - 1e-6
    flat = out.ravel().copy()
    flat[near[moved]] = np.clip(level - got[moved] / (4.0 * step), 0.0, 1.0)
    return flat.reshape(out.shape)


def _tie(out, pts, step, level, s, way, member, k):
    """The field with each strand of `s["ties"]` a member wide and deep, in a fillet to the feet it joins."""
    from .reconstruct import _field_distance, _g2_union

    r = 0.5 * member
    for a, b in s["ties"]:
        along = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        a, b = a - r * along, b + r * along                      # from well inside one foot to well inside the other
        rel = pts - a
        h = -(rel @ way)                                         # below the face
        near = np.flatnonzero((h > -2.0 * step) & (h < member + 3.0 * k) & (np.linalg.norm(pts - 0.5 * (a + b), axis=1)
                                                                          < 0.5 * np.linalg.norm(b - a) + 2.0 * member + 3.0 * k))
        rel, h = rel[near], h[near]
        t = np.clip(rel @ along, 0.0, np.linalg.norm(b - a))
        flat = rel - t[:, None] * along + h[:, None] * way
        # straight down from the face for half its depth, round at the back
        bar = np.hypot(np.linalg.norm(flat, axis=1), np.maximum(h - r, 0.0)) - r
        dist = _field_distance(out, step, level).ravel()[near]
        got = np.maximum(_g2_union(dist, bar, k), -h)
        got = np.minimum(got, dist)
        flat_out = out.ravel().copy()
        moved = got < dist - 1e-6
        flat_out[near[moved]] = np.clip(level - got[moved] / (4.0 * step), 0.0, 1.0)
        out = flat_out.reshape(out.shape)
    return out


def _bridged(whole, slab, edge, line, past, member, step):
    """(signed distance to the plate's outline with its shallow hollows straightened, 0 to 1 how much that is the outline).

    Where a run-on leaves the edge the outline turns in and out again. A hollow between the two, less than half a member deep under
    the straight line that touches both, is where the run-on happened to end, and is filled to that line. A deeper one is a shape."""
    from scipy.spatial import ConvexHull
    from skimage.measure import find_contours

    runs = _ease(past / member)
    got = np.minimum(edge, runs * _signed(slab, step) + (1.0 - runs) * line)
    ran = (got < 0) & (past > 0.5 * step) & (edge > 0.25 * member)
    none = edge, np.zeros(got.shape)
    if not ran.any():
        return none
    # (the field's own contour, not its cells: theirs is a staircase as deep as the hollows)
    sides = ConvexHull(np.concatenate(find_contours(np.pad(got, 1, constant_values=step), 0.0)) - 1.0).equations
    hull = np.full(got.shape, -np.inf)
    at = np.indices(got.shape)
    for a, b, c in np.unique(sides.round(9), axis=0):
        hull = np.maximum(hull, (a * at[0] + b * at[1] + c) * step)
    lab, n = ndimage.label((got > 0) & (hull < 0), np.ones((3, 3)))
    if not n:
        return none
    deep = -ndimage.minimum(hull, lab, np.arange(1, n + 1))
    shape = np.concatenate([[False], deep >= 0.5 * member])[lab]
    fill = np.concatenate([[False], (deep > 0.5 * step) & (deep < 0.5 * member)])[lab]
    lab, n = ndimage.label(fill, np.ones((3, 3)))
    for end in (edt(~ran) * step < member, np.abs(edge) < 0.5 * member):       # it lies between the two
        fill &= np.isin(lab, np.unique(lab[end]))
    if not fill.any():
        return none
    # faired over half a member, which takes 0.07 mm off a 43 mm arc and turns the line's two ends into it
    near = ndimage.gaussian_filter(1.0 - _ease(edt(~fill) * step / (2.0 * member)), 1.0)
    return ndimage.gaussian_filter(np.where((near > 0) & ~shape, np.minimum(got, np.maximum(hull, -2.0 * member)), got), 0.5 * member / step), near


TURNS = 3    # shapes that repeat this often round a ring are the grid's: a pull through it asks for one or two lobes


def _even(edge, slab, stood, design, flat, way, bores, member, step):
    """The outer wall of a plate round a bore as one even curve, or None: (signed distance to it, 0 to 1 where it is the wall).

    Measured from the bore's middle the wall is a radius at each angle: the face's own edge at least (`edge`), and as far out as the body runs
    on. What changes faster than TURNS times round is left out of it, so it goes from the one to the other over a good part of the
    turn and never falls inside the edge, nor inside what stands on past the face beside the seat (`stood`), which would leave a step there. Where the body runs on far enough to be a member leaving the ring, the member is the wall."""
    from .shapes import Cylinder

    n = 180
    for q in bores:
        if not isinstance(q, Cylinder) or abs(q.axis @ way) < 0.999:
            continue
        mid = q.p0 - ((q.p0 - flat[0, 0]) @ way) * way
        d = flat - mid
        r = np.linalg.norm(d, axis=-1)
        if r.min() > step or not (edge[r < 0.8 * q.r] > 0).all():
            continue
        e0 = flat[1, 0] - flat[0, 0], flat[0, 1] - flat[0, 0]
        e0 = [e / np.linalg.norm(e) for e in e0]
        o = [-(flat[0, 0] - mid) @ e / step for e in e0]
        t = 2.0 * np.pi * np.arange(n) / n
        reach = np.arange(q.r + step, r.max(), 0.25 * step)

        def along(m, order=1):
            at = [o[0] + np.outer(reach, np.cos(t)) / step, o[1] + np.outer(reach, np.sin(t)) / step]
            return ndimage.map_coordinates(m, at, order=order, mode="nearest")
        inside = along(edge) < 0
        if not inside.any(0).all():
            continue
        last = len(reach) - 1 - np.argmax(inside[::-1], 0)
        need = reach[last]
        if np.ptp(need) > member:                            # not a ring round this bore
            continue
        on = along(_signed(slab, step)) < 0
        on[np.arange(len(reach))[:, None] < last] = True
        ran = np.maximum(need, reach[np.where(on.all(0), len(reach) - 1, np.argmin(on, 0) - 1)])
        open_ = np.min([x.sdf((flat - 1e-3 * way).reshape(-1, 3)) for x in design], axis=0).reshape(r.shape) if len(design) else r * 0 - 1.0
        out = along(open_) > -0.5 * step
        room = np.maximum(need, np.where(out.any(0), reach[np.argmax(out, 0)], reach[-1]))
        over = (ran - need) / member
        own = 1.0 - _ease((over - 1.25) / 0.75)              # a member past the edge, and the room behind it: it leaves the ring
        free, m = ndimage.label(np.tile(own > 0.5, 3))
        size = np.bincount(free.ravel(), minlength=m + 1)
        own = own * (size[free[n:2 * n]] >= n // 4) * (free[n:2 * n] > 0)     # a side of it, not the gap between two members
        if not own.any():
            continue
        beside = along(_signed(stood, step)) < 0
        beside[np.arange(len(reach))[:, None] < last] = False
        ran = np.where(beside.any(0) & (ran > need), np.clip(reach[len(reach) - 1 - np.argmax(beside[::-1], 0)], ran, np.maximum(room, ran)), ran)
        return _curve(need, np.minimum(ran, need + 3.0 * member), np.maximum(room, ran), own, r, d @ e0[0], d @ e0[1], q.r, step)
    return None


def _curve(need, ran, room, own, r, x, y, bore, step):
    from scipy.optimize import lsq_linear
    from scipy.spatial import ConvexHull

    n = len(need)
    k = np.fft.rfftfreq(n, 1.0 / n)
    spread = np.fft.irfft((k / TURNS) ** 3, n)
    rough = np.stack([np.roll(spread, i) for i in range(n)])
    # the wall is pulled tight from where a member leaves to the ring: their hull, which has no hollow, and the curve is that with its corners eased
    way = 2.0 * np.pi * np.arange(n) / n
    way = np.stack([np.cos(way), np.sin(way)], 1)
    sides = ConvexHull(way * np.maximum(ran, need)[:, None]).equations
    turn = way @ sides[:, :2].T
    tight = np.min(np.where(turn > 1e-9, -sides[:, 2] / np.maximum(turn, 1e-9), np.inf), axis=1)
    ran = np.where(own > 0.5, np.minimum(tight, room), ran)
    # it runs out along the members over a twentieth of a turn
    w = 0.02 + 5.0 * ndimage.maximum_filter1d(own, 2 * (n // 20) + 1, mode="wrap")
    fit = lsq_linear(np.vstack([np.diag(w), rough]), np.concatenate([w * ran, np.zeros(n)]), (need - 1e-6, np.maximum(room, need) + 1e-6)).x
    a = np.fft.rfft(fit)
    t = np.arctan2(y, x) % (2.0 * np.pi) * n / (2.0 * np.pi)

    def at(v):
        return ndimage.map_coordinates(v, [t.ravel()], order=3, mode="grid-wrap").reshape(t.shape)
    R, lean = at(fit), at(np.fft.irfft(1j * k * a, n))
    own = ndimage.gaussian_filter1d(own, n / 60.0, mode="wrap")
    # the wall only: inside the middle of the plate it is the bore's side
    return (r - R) / np.sqrt(1.0 + (lean / R) ** 2), np.clip(at(own), 0.0, 1.0) * _ease((r - 0.5 * (bore + R)) / (4.0 * step) + 0.5)


def _walled(fine, pts, step, level, s, member, pitch, k):
    """The field with the plate's outer wall on the curve `_even` gave. A member's own top may stand on past the face, outside what sits on
    it: there the curve only trims, and lets go over three members."""
    from .reconstruct import _field_distance, _g2_union

    rel = pts - s["top"]
    h, pu, pv = -(rel @ s["way"]), rel @ s["a"], rel @ s["b"]
    high = 3.0 * member
    near = np.flatnonzero((h > -high) & (h < s["deep"] + 4.0 * member) & (pu > s["u"][0]) & (pu < s["u"][-1]) & (pv > s["v"][0])
                          & (pv < s["v"][-1]))
    h = h[near]
    uv = np.stack([(pu[near] - s["u"][0]) / step, (pv[near] - s["v"][0]) / step])

    def read(m):
        return ndimage.map_coordinates(m, uv, order=1, mode="nearest")
    dist = _field_distance(fine, step, level).ravel()[near]
    wall, own = (read(m) for m in s["even"])
    stands = _ease(1.5 - read(s["outer"]) / member)
    if s["member"].any():
        stands = np.maximum(stands, _ease(1.5 - read(edt(~s["member"]) * step) / member))
    front = np.minimum(-h - np.clip(-read(s["side"]), 0.0, pitch), dist)
    own = own * (1.0 - stands) * _ease(1.0 + h / high)
    got = dist + own * (-_g2_union(-np.maximum(wall, front), s["deep"] - h, k) - dist)
    moved = np.abs(got - dist) > 1e-6
    flat = fine.ravel().copy()
    flat[near[moved]] = np.clip(level - got[moved] / (4.0 * step), 0.0, 1.0)
    return flat.reshape(fine.shape)


def _cover_mm(wall, pitch):
    """mm of body over what is drawn: the process's wall, and what smoothing may still take off it."""
    from .fairform import BAND

    return wall + BAND * pitch


def carried(shapes, design, keep_out, member, step, solid):
    """(index, shape, a point of the mounting face, its normal, mm thick) of each drawn plate thinner than `member` that is mounted on one
    face and covered by the body over most of the other. Mounted: nothing can be past that face, over it or beside it. `solid(points)`
    says where the part is."""
    from .mate import _frame
    from .reconstruct import _flat_faces

    def room(p):
        ok = np.min([q.sdf(p) for q in design], axis=0) < 0 if len(design) else np.ones(len(p), bool)
        for q in keep_out:
            ok &= np.asarray(q.sdf(p)) > 0
        return ok

    for i, sh in enumerate(shapes):
        faces = [(np.asarray(at, float), np.asarray(n, float), lateral) for at, n, lateral in _flat_faces(sh)]
        for at, n, lateral in faces:
            thick = next(((at - b) @ n for b, m, _ in faces if m @ n < -0.999), 0.0)
            if not step < thick < member:
                continue
            a, b = _frame(n)
            lo, hi = (np.asarray(v, float) for v in sh.bounds())
            at = at + ((0.5 * (lo + hi) - at) @ a) * a + ((0.5 * (lo + hi) - at) @ b) * b
            w = np.arange(0.0, 0.5 * np.linalg.norm(hi - lo) + 2.0 * step, step)
            w = np.concatenate([-w[:0:-1], w])
            p = at + (w[:, None, None] * a + w[None, :, None] * b).reshape(-1, 3)
            lat = lateral(p)
            if room(p[lat < 2.0 * step] + step * n).mean() > 0.1:
                continue
            back = p[lat <= 0] - (thick + step) * n
            back = back[room(back)]
            if len(back) * step * step > member * member and np.mean(solid(back)) > 0.5:
                yield i, sh, at, n, float(thick)
                break


def wrap(fine, pts, origin, step, level, preserve, design=(), keep_out=(), member=None, wall=0.8, blend=3.0, pitch=None):
    """(the field with each drawn mounting plate the body carries wrapped to its rim, [what was wrapped])."""
    from .reconstruct import G2_SCALE, _field_distance, _g2_union
    from .shapes import Cylinder

    member = float(member or 2.0 * (pitch or 2.0 * step))
    cover, k, rows, out = _cover_mm(wall, pitch), blend / 1.2 * G2_SCALE, [], fine

    def solid(p):
        return ndimage.map_coordinates(fine, ((p - origin) / step).T, order=1, mode="constant") >= level

    for _, sh, at, n, thick in carried(preserve, design, keep_out, member, step, solid):
        lo, hi = (np.asarray(v, float) for v in sh.bounds())
        near = np.flatnonzero(((pts > lo - 3.0 * member) & (pts < hi + 3.0 * member)).all(1))
        p, dist = pts[near], _field_distance(out, step, level).ravel()
        q = p - np.maximum((p - at) @ n + 0.5 * thick, 0.0)[:, None] * n    # on past the mounting plane, for the exact cut to end it
        coat = np.asarray(sh.sdf(q)) - cover
        if isinstance(sh, Cylinder) and sh.r_inner:
            d = p - sh.p0
            coat = np.maximum(coat, sh.r_inner - np.linalg.norm(d - (d @ sh.axis)[:, None] * sh.axis, axis=1))    # round the rim, not the bore
        # the round where the two cross, and none where they run side by side: there it would only swell both
        whole = np.full(fine.size, cover + 3.0 * member)
        whole[near] = coat
        g, c = (np.stack(np.gradient(ndimage.gaussian_filter(w.reshape(fine.shape), 1.5))).reshape(3, -1)[:, near] for w in (dist, whole))
        cos = (g * c).sum(0) / np.maximum(np.linalg.norm(g, axis=0) * np.linalg.norm(c, axis=0), 1e-9)
        got = _g2_union(dist[near], coat, np.maximum(k * np.sqrt(np.clip(1.0 - cos * cos, 0.0, 1.0)), 0.5 * step))
        moved = got < dist[near] - 1e-6
        flat = out.ravel().copy()
        flat[near[moved]] = np.maximum(flat[near[moved]], np.clip(level - got[moved] / (4.0 * step), 0.0, 1.0))
        out = flat.reshape(fine.shape)
        rows.append({"at": np.round(at, 2).tolist(), "thickness": round(thick, 2), "cover": round(cover, 2)})
    return out, rows


def complete(fine, pts, origin, step, level, mates, keep_out=(), preserve=(), member=None, wall=0.8, blend=3.0, pitch=None, design=()):
    """(the field with each mated face's plate made whole, [what was drawn])."""
    from .reconstruct import G2_SCALE, _field_distance, _g2_union

    member = float(member or 2.0 * (pitch or 2.0 * step))
    cover = _cover_mm(wall, pitch)
    k, rows, out = blend / 1.2 * G2_SCALE, [], fine
    strand = max(member, 2.0 * (pitch or 2.0 * step))
    for face in mates:
        s = _seat(out, origin, step, level, face, keep_out, preserve, member, cover, k, design, strand)
        if s is None:
            continue
        if "pad" in s:
            out = _padded(out, pts, step, level, s, k)
            continue
        if "ties" in s:
            out = _tie(out, pts, step, level, s, face[2], strand, k)
            continue
        rel = pts - s["top"]
        h = -(rel @ s["way"])                                    # below the face
        pu, pv = rel @ s["a"], rel @ s["b"]
        near = np.flatnonzero((h > -2.0 * pitch) & (h < s["deep"] + 4.0 * member) & (pu > s["u"][0]) & (pu < s["u"][-1])
                              & (pv > s["v"][0]) & (pv < s["v"][-1]))
        h = h[near]
        uv = np.stack([(pu[near] - s["u"][0]) / step, (pv[near] - s["v"][0]) / step])

        def read(m, order=1):
            return ndimage.map_coordinates(m, uv, order=order, mode="nearest")
        side = read(s["side"])
        edge = read(s["edge"])
        under = h - s["deep"]
        whole = _field_distance(out, step, level)
        dist = whole.ravel()[near]
        up = np.maximum(h - 0.5 * s["deep"], 0.0)                # the outline halfway down, carried on to the back
        mid = ndimage.map_coordinates(whole, ((pts[near] + up[:, None] * s["way"] - origin) / step).T, order=1, mode="nearest")
        past = read(s["past"])
        # (inside the outline its distance is the outline's, not the plate's own half thickness, which would hollow the back)
        mid += _ease((past - edge) / (4.0 * step)) * (np.minimum(mid, edge - past) - mid)
        runs, line = _ease(past / member), read(s["line"])
        side_ = np.maximum(line, -h - np.clip(-side, 0.0, pitch))
        plate = runs * mid + (1.0 - runs) * side_
        plate = -_g2_union(-plate, -under, k)
        # that plate over the face, and what the search made past its edge or round a member that stands on its back
        keep = _ease(side / member) * np.maximum.reduce([runs, _ease(side / member - 2.0), _ease(1.5 - read(s["outer"]) / member)])
        if s["member"].any():
            keep = np.maximum(keep, _ease(1.5 - read(edt(~s["member"]) * step) / member))
        got = (1.0 - keep) * plate + keep * np.minimum(dist, np.where(side < 0, side_, dist))
        # the hollows a run-on left in the outline: only ever filled
        got += read(s["bridged"]) * (np.minimum(got, -_g2_union(-np.maximum(read(s["bridge"]), -h), -under, k)) - got)
        moved = np.abs(got - dist) > 1e-6
        flat = out.ravel().copy()
        flat[near[moved]] = np.clip(level - got[moved] / (4.0 * step), 0.0, 1.0)
        out = flat.reshape(fine.shape)
        if s["even"] is not None:
            out = _walled(out, pts, step, level, s, member, pitch, k)
        rows.append({"at": np.round(s["top"], 2).tolist(), "depth": round(s["deep"], 2), "area": round(s["area"], 1),
                     "filled": round(s["filled"], 1)})
    return out, rows
