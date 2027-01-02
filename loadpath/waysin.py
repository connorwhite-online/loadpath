"""
The way in: how a finished product comes apart, one body at a time
(interior.py's `assembly`; the standard is docs/FIT.md). What comes out along
a path goes in along it backwards, so an order that takes everything out is
one working order for the whole product; and taking a body away never closes
another's way, so taking out whatever comes finds such an order if there is one.

A path is found on columns with their outer ring left off (0.2 to 0.4 mm), so
a part drawn touching its seat can move at all. It is then read again on all
its columns, whose ends are exact: `_room` is how far the part could shift
across its way between what it passes on either side (closed form: the gap
less the part, tests/test_waysin.py), below zero when it overlaps. At the
worst sizes the part is larger by its tolerance and the gap smaller by the
accuracy and the bias of what it was made by: two sizes, so they add
(docs/FIT.md allows a root sum square from three). A way with less than that
but with what a seat may be drawn with warns, as a seat does: most products
go together. One with less fails.
"""
from __future__ import annotations

import math

import numpy as np

try:
    from numba import prange
except ImportError:
    prange = range

from .interior import _PIVOTS, TOUCH, Columns, _gaps, _held, _measure, _overlap, _Reading, _row, _Tri, njit, union

__all__ = ["assembly"]

_SEEN = 2                                                 # rings of columns the search leaves off, at most


@njit(cache=True)
def _depth(mask, along_i):
    """Cells from each one of `mask` to the nearest outside it along one way, itself counted."""
    a, b = mask.shape if along_i else mask.shape[::-1]
    out = np.zeros(mask.shape, np.int32)
    for q in range(b):
        for back in (False, True):
            n = 0
            for p in range(a):
                i, j = (a - 1 - p if back else p), q
                if not along_i:
                    i, j = j, i
                n = n + 1 if mask[i, j] else 0
                out[i, j] = min(out[i, j], n) if back else n
    return out


@njit(cache=True)
def _bounds(pi, pj, lo, hi, thin, first, ol, oh, othin, nu, nv, along_i, sign, most, up, dn, pu, pd):
    """How far a part can shift up (`up`) and down (`dn`) its columns at each
    cell it has gone sideways, before it meets the other body; `pu`, `pd` say
    which stretch would. What the two share is taken out the shorter way: up
    or down here, or across, which the look along that axis reads."""
    for p in range(len(pi)):
        for s in range(len(up)):
            i, j = (pi[p] + sign * s, pj[p]) if along_i else (pi[p], pj[p] + sign * s)
            if i < 0 or j < 0 or i >= nu or j >= nv:
                continue
            c = i * nv + j
            for q in range(first[c], first[c + 1]):
                u, d = ol[q] - hi[p], oh[q] - lo[p]
                if u < 0.0 < d:
                    e = min(-u, d)
                    if e > most or e >= min(thin[p], othin[q]):   # one the search has looked at, or a side skimmed
                        continue
                if u > -d:
                    if u < up[s]:
                        up[s], pu[s] = u, p
                elif d > dn[s]:
                    dn[s], pd[s] = d, p


def _side_room(c: Columns, o: Columns, k: int, sign: int, length: float, shift=0.0, n=(0, 0)):
    """(U, L, where U, where L) of `c` against `o`, both along one axis, at
    each cell as `c` goes `length` mm toward `sign` along axis `k`, from
    `shift` mm up its own columns and `n` cells across them."""
    steps = 1 + (max(c.nu, c.nv) if math.isinf(length) else int(length / c.h + 1e-6))
    up, dn = np.full(steps, np.inf), np.full(steps, -np.inf)
    pu, pd = np.full(steps, -1), np.full(steps, -1)
    if len(c.cell) and len(o.cell):
        along_i = k == (c.axis + 1) % 3
        thin = []
        for q in (c, o):                                  # mm to its own side along the third axis
            thin.append(_depth(q.mask(), not along_i).ravel()[q.cell] * c.h)
        first = np.searchsorted(o.cell, np.arange(o.nu * o.nv + 1))
        _bounds(c.cell // c.nv + n[0], c.cell % c.nv + n[1], c.lo + shift, c.hi + shift, thin[0], first, o.lo, o.hi, thin[1],
                o.nu, o.nv, along_i, sign, _SEEN * c.h + TOUCH, up, dn, pu, pd)
    return up, dn, pu, pd


def _need(r: _Reading, x, a, by) -> tuple[float, float]:
    """mm of play along axis `a` that `x` takes between the bodies `by` (one,
    or one a side): (the least a seat may be drawn with, `_Reading.fit`'s root
    sum square; with `x` at its largest and them at their nearest)."""
    from .interiorfits import _closes
    printed = {b.id: b for b in r.parts}

    def off(i):
        if i not in printed:
            return max(float(r.comps[q].d.get("tolerance", 0.2)) for q in r.groups[i])
        return r.accuracy_of(printed[i])[0]
    lo, hi = r.box(x)
    size = float((hi - lo)[a])
    # `_closes` is both faces of one gap; each body here has one face on each of two
    bias = [_closes(r, i, size, gap=a) / 2 for i in [*by, *by][:2] if i in printed]
    mine = [i for i in r.members(x) if i in printed]
    bias += [_closes(r, i, size, gap=a) for i in mine[:1]]
    own = max(off(i) if i in printed else float(r.comps[i].d.get("tolerance", 0.2)) for i in r.members(x))
    off_ = [own] + [off(i) for i in set(by)]
    return math.hypot(*off_), sum(off_) + sum(bias)


def _looks(r: _Reading, x, others, path):
    """Every look at `x` on its way out: (leg, axis, its columns, {other: _side_room})."""
    if any(isinstance(w, dict) and ("turn" in w or not isinstance(w["toward"], str)) for w in path):
        from .motion import legs_from_spec, poses
        pts = np.concatenate([np.array(r.mesh(i).triangles, float).reshape(-1, 3) for i in r.members(x)])
        for R, t, _ in poses(legs_from_spec(path), pts, r.lo, r.hi, step=0.5):
            tri = _Tri((pts @ R.T + t).reshape(-1, 3, 3))
            for a in range(3):
                c = Columns.of(tri, a, r.frame)
                yield 0, a, c, {o: _side_room(c, r.cols(o, a), (a + 1) % 3, 1, 0.0) for o in others}
        return
    at = np.zeros(3)
    for leg, w in enumerate(path):
        to, length = (w, math.inf) if isinstance(w, str) else (w["toward"], float(w["length"]))
        k, sign = "xyz".index(to[1]), 1 if to[0] == "+" else -1
        for a in range(3):
            if a == k:
                continue
            u, v = (a + 1) % 3, (a + 2) % 3
            n = np.rint(at / r.h).astype(int)
            on = np.abs(at - n * r.h)[[u, v]].max() < 1e-6
            c = r.cols(x, a) if on else union([Columns.of(r.mesh(i), a, r.frame, at) for i in r.members(x)])
            where = dict(shift=float(at[a]), n=(int(n[u]), int(n[v]))) if on else {}
            yield leg, a, c, {o: _side_room(c, r.cols(o, a), k, sign, length, **where) for o in others}
        if math.isfinite(length):
            at[k] += sign * length


def _room(r: _Reading, x, others, path) -> dict:
    """The way `path` at the worst sizes: {holds, play, need, seat, axis, leg,
    floor, by, at} of the look with the least to spare. The play is what is left
    across the way from one cell to the next, so the part may drift sideways
    as it goes. `holds` is "worst" when the play is never under the need,
    "seat" when it is under it only by as little as where the part sits anyway
    (that is the seat's row in `clearance`), "most" when the way is narrower
    than that and still has the floor of a seat, and None when it has not."""
    if "past" in path[0]:
        if "holds" in path[0]:                                     # its own hooks, bent at the worst sizes already (closing.py)
            return {"holds": path[0]["holds"], "play": path[0]["gives"], "need": path[0]["needs"], "gives": path[0]["gives"]}
        # half the play a side: the hook has that much more to pass
        k, side = "xyz".index(path[0]["toward"][1]), 1 if path[0]["toward"][0] == "+" else -1
        by = [o for o in others if np.isfinite(_gaps(r.cols(x, k).inner(), r.cols(o, k), side)).any()]
        gives, past = path[0]["gives"], path[0]["past"]
        floor, need = (past + v / 2 for v in max((_need(r, x, (k + 1) % 3, (o,)) for o in by), default=(0.0, 0.0)))
        return {"holds": "worst" if need <= gives else "most" if floor <= gives else None, "play": gives, "need": need, "gives": gives}

    def least(each):
        ids = list(each)
        up, dn = np.array([each[o][0] for o in ids]), np.array([each[o][1] for o in ids])
        return ids, up, dn, up.min(axis=0), dn.max(axis=0)
    seat = {}
    for a in range(3):
        *_, up, dn = least({o: _side_room(r.cols(x, a), r.cols(o, a), (a + 1) % 3, 1, 0.0) for o in others})
        seat[a] = float(up[0] - dn[0])
    needs, worst = {}, None
    for leg, a, c, each in _looks(r, x, others, path):
        ids, ups, dns, up, dn = least(each)
        f = np.r_[np.arange(1, len(up)), len(up) - 1]     # each cell with the next
        play = np.minimum(up, up[f]) - np.maximum(dn, dn[f])
        # the tightest place against each pair of bodies: the need differs between them
        found = {}
        for s in np.flatnonzero(np.isfinite(play)):
            su, sd = (s if up[s] <= up[f[s]] else f[s]), (s if dn[s] >= dn[f[s]] else f[s])
            iu, id_ = int(np.argmin(ups[:, su])), int(np.argmax(dns[:, sd]))
            by = tuple(sorted({ids[iu], ids[id_]}))
            if by not in found or play[s] < found[by][0]:
                q, w = (each[ids[iu]][2][su], c.hi) if up[su] < -dn[sd] else (each[ids[id_]][3][sd], c.lo)
                found[by] = float(play[s]), c.at(c.cell[q], w[q])
        for by, (p, at) in found.items():
            if (a, by) not in needs:
                needs[a, by] = _need(r, x, a, by)
            floor, need = needs[a, by]
            rank = 3 if p >= need - 1e-3 else 2 if p >= seat[a] - TOUCH else 1 if p >= floor - 1e-3 else 0
            if worst is None or (rank, p - need) < worst[0]:
                worst = (rank, p - need), {"play": p, "need": need, "floor": floor, "seat": seat[a], "axis": "xyz"[a], "leg": leg, "by": by, "at": at}
    if worst is None:
        return {"holds": "worst", "play": math.inf}
    return {"holds": (None, "most", "seat", "worst")[worst[0][0]], **worst[1]}


@njit(cache=True, parallel=True)
def _segment_free(ok, todo, cells, turns, out):
    """Of the cells `todo` (flat, in order): whether a rod of half length `cells`,
    its middle there, lies in `ok` some way round in each of the three planes
    through it. Only five stops a side are looked at, which can only let more
    by. The way that did last time is tried first."""
    n0, n1, n2 = ok.shape
    stop = np.empty((turns, 5, 2), np.int64)
    for t in range(turns):
        for m in range(5):
            f = cells * (5 - m) / 5.0
            stop[t, m, 0] = int(round(f * math.cos(math.pi * t / turns)))
            stop[t, m, 1] = int(round(f * math.sin(math.pi * t / turns)))
    parts = 64
    for w in prange(parts):
        last = np.zeros(3, np.int64)
        for q in range(len(todo) * w // parts, len(todo) * (w + 1) // parts):
            i, j, l_ = todo[q] // (n1 * n2), todo[q] // n2 % n1, todo[q] % n2
            every = True
            for k in range(3):
                some = False
                for t0 in range(turns):
                    t = (t0 + last[k]) % turns
                    fits = True
                    for m in range(5):
                        for sg in (-1, 1):
                            u, v = sg * stop[t, m, 0], sg * stop[t, m, 1]
                            a, b, c = i, j, l_
                            if k == 0:
                                b, c = b + u, c + v
                            elif k == 1:
                                c, a = c + u, a + v
                            else:
                                a, b = a + u, b + v
                            if 0 <= a < n0 and 0 <= b < n1 and 0 <= c < n2 and not ok[a, b, c]:
                                fits = False
                                break
                        if not fits:
                            break
                    if fits:
                        some = True
                        last[k] = t
                        break
                if not some:
                    every = False
                    break
            out[todo[q]] = every


@njit(cache=True)
def _flood(pts, depth, h, half, step, turn, reach, most):
    """Poses `x` can get to from its place, a step at a time along and about
    x, y, z, letting it overlap by `most`: their number, or -1 once one is
    `reach` steps off or there are too many to go through. `depth[p]` is how deep the point `pts[p]` (from the
    middle of `x`) stands in the walls on a grid of its own, `half` cells of `h`
    each way."""
    n = 2 * reach + 1
    mid = 0
    for _ in range(6):
        mid = mid * n + reach
    seen, todo, count = {mid}, [mid], 0
    e = np.empty(6, np.int64)
    while todo:
        at = todo.pop()
        count += 1
        if count > 6_000_000:
            return -1
        w = at
        for i in range(5, -1, -1):
            e[i] = w % n - reach
            w //= n
        for i in range(6):
            for d in (-1, 1):
                e[i] += d
                to = at + d * n ** (5 - i)
                if abs(e[i]) >= reach:
                    return -1
                if to not in seen:
                    seen.add(to)
                    rx, ry, rz = e[3] * turn, e[4] * turn, e[5] * turn
                    th = math.sqrt(rx * rx + ry * ry + rz * rz)
                    A = math.sin(th) / th if th > 1e-12 else 1.0
                    B = (1.0 - math.cos(th)) / (th * th) if th > 1e-12 else 0.5
                    clear = True
                    for p in range(len(pts)):
                        x, y, z = pts[p]
                        cx, cy, cz = ry * z - rz * y, rz * x - rx * z, rx * y - ry * x
                        u = (e[0] * step + A * cx + B * (ry * cz - rz * cy)) / h + half
                        v = (e[1] * step + A * cy + B * (rz * cx - rx * cz)) / h + half
                        w_ = (e[2] * step + A * cz + B * (rx * cy - ry * cx)) / h + half
                        a, b, c = int(u), int(v), int(w_)
                        if min(a, b, c) < 0 or max(a, b, c) >= 2 * half:
                            return -1
                        u, v, w_ = u - a, v - b, w_ - c
                        g = depth[p]
                        f = 0.0
                        for i0 in (0, 1):
                            for i1 in (0, 1):
                                for i2 in (0, 1):
                                    f += (u if i0 else 1 - u) * (v if i1 else 1 - v) * (w_ if i2 else 1 - w_) * g[a + i0, b + i1, c + i2]
                        if f > most:
                            clear = False
                            break
                    if clear:
                        todo.append(to)
                e[i] -= d
    return count


def _shut_in(r: _Reading, x, others) -> str | None:
    """Why no way out can exist, or None when that is not shown. What each
    reading could be wrong by is given to the part, so none is a guess:

    - the largest ball inside `x` cannot leave;
    - nor can the widest flat disc in it: when its middle is in the plane of a
      hole the disc cuts that plane in a rod as long as the disc is wide,
      however it is turned, so the hole has to take that rod;
    - every pose it can reach from its place, sliding and turning, is within
      a millimetre of it."""
    return _no_opening(r, x, others) or _no_play(r, x, others)


def _unshown() -> str:
    """What a row says where no way out was found and none was shown impossible: a missing package is named, or it reads as a fact about the part."""
    from importlib.util import find_spec
    return "which does not show there is none" + ("" if find_spec("igl") else
                                                  " (the proof that would needs libigl: pip install \"loadpath[exterior]\")")


def _no_opening(r: _Reading, x, others) -> str | None:
    from scipy import ndimage
    pad = 3
    cs = [r.cols(o, 2) for o in [x] + others]
    c0, nz = cs[0], int((r.hi[2] - r.lo[2]) / r.h) + 2 * pad
    z = r.lo[2] - pad * r.h + (np.arange(nz) + 0.5) * r.h

    def solid(c):
        d = np.zeros((c.nu * c.nv, nz + 1), np.int32)
        np.add.at(d, (c.cell, np.searchsorted(z, c.lo)), 1)
        np.add.at(d, (c.cell, np.searchsorted(z, c.hi)), -1)
        return np.pad(np.cumsum(d, axis=1)[:, :-1].reshape(c.nu, c.nv, nz) > 0, ((pad, pad), (pad, pad), (0, 0)))
    slack = math.sqrt(3) / 2 * r.h
    mine = ndimage.distance_transform_edt(solid(c0)) * r.h
    ball = float(mine.max()) - 2 * slack                 # the grid's nearest empty point may be past the true face
    if ball <= slack:
        return None
    room = ndimage.distance_transform_edt(~solid(union(cs[1:]))) * r.h
    rim = np.ones(room.shape, bool)
    rim[1:-1, 1:-1, 1:-1] = False

    def kept(free, at):
        """The free cells joined to `at`, or None when they reach outside or `at` is not one."""
        lab, _ = ndimage.label(free, np.ones((3, 3, 3)))
        return None if not lab[at] or (lab[rim] == lab[at]).any() else lab == lab[at]
    if kept(room >= ball - slack, np.unravel_index(int(mine.argmax()), mine.shape)) is not None:
        return f"no opening lets even a ball of {2 * ball:.1f} mm out, and it holds one that large"
    # ---- the disc: as thick as the ball or thinner, so its middle layer and what is round it stay inside
    turns = 180
    for deep in np.arange(3 * slack, mine.max(), 0.05):
        ball, (R, at) = deep - 2 * slack, _widest(mine >= deep, r.h)
        R -= 2 * slack
        # a rod turned to the nearest of `turns`, its stops to the nearest cell
        out = R * math.pi / turns / 2 + 2 * slack
        if ball > out - slack:
            break
    else:
        return None
    if R <= 2 * ball:
        return None
    ok = room >= max(ball - out, 1e-9)
    free = np.zeros(ok.size, bool)
    _segment_free(ok, np.flatnonzero(ok), R / r.h, turns, free)
    if kept(free.reshape(ok.shape), at) is not None:
        return f"no opening is {2 * R:.1f} mm across, and however it is turned it cuts one that wide"
    return None


def _widest(core, h):
    """(radius, middle cell) of the widest disc square to x, y or z in the cells `core`."""
    from scipy import ndimage
    best = 0.0, None
    for k in range(3):
        for q in np.flatnonzero(core.any(axis=tuple(a for a in range(3) if a != k))):
            e = ndimage.distance_transform_edt(np.take(core, q, axis=k)) * h
            if e.max() > best[0]:
                at = [int(i) for i in np.unravel_index(int(e.argmax()), e.shape)]
                best = float(e.max()), tuple(at[:k] + [int(q)] + at[k:])
    return best


def _no_play(r: _Reading, x, others) -> str | None:
    import trimesh
    try:
        import igl  # noqa: F401
    except ImportError:                                  # not shown, then
        return None
    lim, h, reach = 0.6, 0.1, 25
    me = trimesh.util.concatenate([r.mesh(i) for i in r.members(x)])
    # a part that slides further than that is not held in place
    for k in range(3):
        for side in (-1, 1):
            if min((_gaps(r.cols(x, k), r.cols(o, k), side).min(initial=math.inf) for o in others), default=math.inf) > lim:
                return None
    mid = me.bounds.mean(axis=0)
    # where it is stopped: points along its edges, as near the walls as it could come and spread over them
    ends = me.vertices[me.face_adjacency_edges[me.face_adjacency_angles > 0.3]]
    n = np.ceil(np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1) / (4 * h)).astype(int)
    pts = np.vstack([a + (b - a) * np.linspace(0, 1, m + 1)[:, None] for (a, b), m in zip(ends, n)] or [me.vertices])
    wall = [r.mesh(i) for o in others for i in r.members(o)]
    near = pts[np.abs(_signed(wall, pts)) < 2 * lim]
    if len(near) < 6:
        return None
    pick = [int(np.argmax(np.linalg.norm(near - mid, axis=1)))]
    far = np.linalg.norm(near - near[pick[0]], axis=1)
    while len(pick) < min(350, len(near)):
        pick.append(int(far.argmax()))
        far = np.minimum(far, np.linalg.norm(near - near[pick[-1]], axis=1))
    near = near[pick]
    half = 8                                             # 0.8 mm each way: past that it is on its way
    g = (np.arange(2 * half + 1) - half) * h
    G = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    deep = -_signed(wall, (near[:, None] + G[None]).reshape(-1, 3)).reshape(len(near), *[len(g)] * 3)
    # half a step off along and about all three axes at once moves no point of it further than `loose`
    R = float(np.linalg.norm(near - mid, axis=1).max())
    R, seat = float(np.linalg.norm(near - mid, axis=1).max()), float(deep[:, half, half, half].max())
    for loose in (0.1, 0.07):                            # the finer takes ten times as long
        step = loose / math.sqrt(3)
        # what it is drawn into its seat by is no wall; linear between the grid's points is good to 0.04
        most = loose + 0.04 + max(seat, 0.0)
        if _flood(near - mid, deep, h, half, step, step / R, reach, most) > 0:
            return f"no slide or turn takes any part of it {half * h:g} mm from its place, even let {most:.2f} into the walls"
    return None


def _signed(meshes, pts):
    """Exact signed distance to the nearest of `meshes`, below zero inside."""
    import igl
    return np.min([igl.signed_distance(np.asarray(pts, float), np.asarray(m.vertices, float), np.asarray(m.faces, np.int64),
                                       igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0] for m in meshes], axis=0)


def _carried(r: _Reading, keep):
    """What comes off as one: ([bodies but `keep`, a part with what is taped
    or glued to it as one], {part: its body's name}, {part: [components]},
    {component: (part, why)})."""
    left = r.solids(but=(keep,))
    load, said = {}, {}
    for g in r.groups:
        on, why = r.rides(g)
        if on and on != keep:
            load.setdefault(on, []).append(g)
            said[g] = (on, why)
    full = {}
    for on, gs in load.items():
        full[on] = f"{on} with {', '.join(gs)}"
        r.loaded[full[on]] = [on] + [i for g in gs for i in r.groups[g]]
        left = [full[on] if x == on else x for x in left if x not in gs]
    return left, full, load, said


def assembly(r: _Reading, travel) -> dict:
    """Taken apart one body at a time until only the largest printed part is
    left. What is taped or glued to a part comes away with it, then off it.
    Where something stays, the next largest is kept instead, and the reading with the least left stands: a watch's board
    lies between its front's ledges and the display, so the front comes off the heavier back with the board in it."""
    best = None
    for b in sorted(r.parts, key=lambda b: -abs(float(b.mesh.volume))):
        m, left = _apart(r, b.id)
        stuck = sum(q["verdict"] == "fail" for q in m["rows"]), left
        if best is None or stuck < best[0]:
            best = stuck, m
        if not left:
            break
    return best[1]


def _apart(r: _Reading, keep: str) -> tuple[dict, int]:
    """`assembly` down to the printed part `keep`, and how many bodies nothing took off it."""
    left, full, load, said = _carried(r, keep)
    bare = {v: k for k, v in full.items()}
    steps, closed, proven = [], {}, {}

    def shut(x, others):
        k = x, frozenset(others)
        if k not in proven:
            proven[k] = _shut_in(r, x, others)
        return proven[k]

    def take(turn, ext):
        rest = {x: [o for o in left if o != x] + [keep] for x in turn}
        drawn = {}                                          # {part: (way, room)}: out as drawn, not at the worst sizes

        def best(way, q):                                    # clear as drawn, then plain, then the most room
            return q["play"] >= -TOUCH, not any("turn" in w for w in way if isinstance(w, dict)), q["play"] - q["need"]

        def ok(x, way, seen):
            seen[x] = q = _room(r, x, rest[x], way)
            if not _sure(q) and (x not in drawn or best(way, q) > best(*drawn[x])):
                drawn[x] = way, q
            return _sure(q)

        def off(x, way, room):
            if room["play"] < -TOUCH:
                room = {**room, "shut": shut(x, rest[x])}
            # a printed part behind another is shut in by that one, which has its own row
            behind = isinstance(way[0], str) and len(way) == 1 and any(np.isfinite(_gaps(
                r.cols(x, "xyz".index(way[0][1])).inner(), r.cols(q["take"], "xyz".index(way[0][1])),
                1 if way[0][0] == "+" else -1)).any() for q in steps)
            if (x in ext or x not in r.groups) and not behind:
                closed[bare.get(x, x)] = way
            steps.append({"take": x, "way": way, "room": room})
            left.remove(x)
            return True
        def look(find, xs):
            for x in xs:
                if find in (_hinged_way, _tilted_way) and shut(x, rest[x]):
                    continue                                 # what cannot come out is not looked for
                seen = {}
                way = find(r, x, rest[x], lambda way: ok(x, way, seen))  # noqa: B023
                if way:
                    return off(x, way, seen[x])
            return False
        # the quick looks first. Turning while sliding takes seconds a part: first for what nearly comes out, and for the
        # rest only when nothing does even as drawn. A snap is meant
        # to go by its snap. What holds at no worst size goes as drawn, and its row says so
        return any(look(f, turn) for f in (_way_out, _written_way, _snap_way, _slid_way)) or \
            next((off(x, *drawn[x]) for x in turn if x in drawn and "gives" in drawn[x][1]), False) or \
            look(_hinged_way, [x for x in turn if x not in drawn]) or \
            look(_tilted_way, [x for x in turn if x in drawn]) or \
            next((off(x, *drawn[x]) for x in turn if x in drawn), False) or look(_tilted_way, turn)
    # closures first, then in the reverse of the assembly order
    order = list(r.p.get("assembly") or [])
    ext = [x for x in left if x in r.groups and r.comps[x].d.get("external")]
    while left and take(sorted(left, key=lambda q: (q not in ext, q in r.groups,
                                                    -order.index(q) if q in order else 0)), ext):
        pass
    rows = [_out_row(s["take"], bare.get(s["take"], s["take"]), s["way"], s["room"], "comes out", s["take"] in r.groups) for s in steps]
    for x in left:
        why = shut(x, [o for o in left if o != x] + [keep])
        rows.append(_row(x, None, "fail" if why else "unmeasured", f"no way out: {why}" if why else
                         "no way out found with nothing bent (three slides and a pull, or tilts up to 45 degrees), "
                         f"{_unshown()}: give the way in (`insertFrom`)", unit="moves",
                         fix="open the part, split it, or give the way in (`insertFrom`)", fit="in", part=bare.get(x, x), case="drawn"))
    for g, (on, why) in said.items():
        others, tried = [on] + [o for o in load[on] if o != g], []
        way = _way_out(r, g, others, lambda w: tried.append((w, _room(r, g, others, w))) or _sure(tried[-1][1]))  # noqa: B023
        if tried:
            way, room = next(((w, q) for w, q in tried if w == way), max(tried, key=lambda t: t[1]["play"] - t[1]["need"]))
            rows.append(_out_row(f"{g} off {on}", g, way, room, "comes off", True, rides=why))
        else:
            shown = shut(g, others)
            rows.append(_row(f"{g} off {on}", None, "fail" if shown else "unmeasured", f"shut in by {on}: {shown}" if shown else
                             f"no straight pull takes it off {on}, which does not show nothing does", unit="moves", fix=f"open {on} on one side of it",
                             rides=why, fit="in", part=g, case="drawn"))
    # what closes the product has to stay closed
    from . import fastened
    f, found = max(r.fit(g)[1] for g in r.groups), fastened.fastenings(r)
    for x in closed:
        d = _say_leg(closed[x][0])
        both = {b.id: _held(b) for b in r.parts}
        dec = fastened._by(r.comps[x].d) if x in r.groups else both[x] or both[keep]
        if dec == "snap" and x not in r.groups and both[x] == "snap":
            continue                                               # `seams` finds the snap itself, or says it is not there (closing.py)
        q = found.get(x) or (found.get(keep) if x not in r.groups else None)          # None: a snap, or nothing said
        rows.append(_row(f"{x}: stays shut", None, q["verdict"] if q else "pass" if dec else "fail",
                         f"held by {dec}: {q['why']}" if q else f"closed by {dec} (as declared)" if dec else
                         f"nothing stops it coming off toward {d}",
                         limit={"max": round(f, 3)}, fix="a screw, a snap or a lip across that way, declared with `held`",
                         **({"fit": "held" if x in r.groups else "closes", "part": x, "case": "worst"} if q else {})))
    rows += fastened.rows(r, steps, keep, closed, _row, _way_out)
    m = _measure("assembly", "It goes together, comes apart, and stays shut", rows, ("geometry", "fit"))
    m["order"] = [s["take"] for s in reversed(steps)]
    return m, len(left)


def _sure(room) -> bool:
    return room["holds"] in ("worst", "seat")


def _out_row(subject, part, way, room, verb, seated, **more):
    """The row of a part that comes out as drawn, by what `_room` read."""
    legs = ", then ".join(_say_leg(w) for w in way)
    # a component's seat has its own reading at the worst sizes (`clearance`); a made part's has none
    more.update(unit="moves", fit="in", part=part, case="drawn" if room["holds"] == "seat" and not seated else "worst")
    if "gives" in room:
        more["snap"] = {"gives": round(float(room["gives"]), 2), "needs": round(room["need"], 2)}
        if room["holds"] == "worst":
            return _row(subject, len(way), "pass", f"{verb}: {legs}", **more)
        return _row(subject, len(way), "warn" if room["holds"] else "fail", f"{verb} as drawn ({legs}) but not at the worst sizes: the snap would have to give "
                    f"{room['need']:.2f} mm and can give {room['gives']:.2f}", fix="a longer or thinner hook, or less undercut", **more)
    if math.isfinite(room["play"]):
        more["room"] = {"play": round(room["play"], 3), "need": round(room["need"], 3), "along": room["axis"], "by": list(room["by"])}
    if room["holds"] == "worst":
        return _row(subject, len(way), "pass", f"{verb}: {legs}", **more)
    tight = f"{room['play']:.2f} mm to spare along {room['axis']} between " + " and ".join(room["by"] if len(room["by"]) > 1 else
                                                                                       ["the two sides of " + room["by"][0]])
    if room["holds"] == "seat":
        return _row(subject, len(way), "pass", f"{verb}: {legs}; no tighter on the way than in its seat ({tight}, "
                    f"{room['need']:.2f} at the worst sizes, " + ("which `clearance` judges)" if seated else "which `seams` judges)"), **more)
    if room["play"] < -TOUCH and room.get("shut"):
        return _row(subject, len(way), "fail", f"no way out: {room['shut']}. The nearest ({legs}) runs {-room['play']:.2f} mm into "
                    f"{' and '.join(room['by'])} along {room['axis']}", at=room["at"],
                    fix=f"open the way by {room['need'] - room['play']:.2f} mm", **more)
    if room["play"] < -TOUCH:
        return _row(subject, len(way), "unmeasured", f"no way out found that touches nothing. The nearest ({legs}) runs "
                    f"{-room['play']:.2f} mm into {' and '.join(room['by'])} along {room['axis']}; slides, tilts and both at once were "
                    f"tried, {_unshown()}: open the way there or give another (`insertFrom`)", at=room["at"], **more)
    if any(isinstance(w, dict) and "turn" in w for w in way):
        return _row(subject, len(way), "unmeasured", f"{verb} as drawn ({legs}), but with {tight} where the worst sizes take "
                    f"{room['need']:.2f}; another way round may hold: give it (`insertFrom`) or open the part there", at=room["at"], **more)
    return _row(subject, len(way), "warn" if room["holds"] else "fail", f"{verb} as drawn ({legs}) but not at the worst sizes: "
                f"{tight} on the way, {room['need']:.2f} needed" + ("; most will go" if room["holds"] else ""), at=room["at"], fix=f"open the way by {room['need'] - room['play']:.2f} mm", **more)


def _turns(r, x):
    ins = r.comps[x].d.get("insertFrom") if x in r.groups else None
    return isinstance(ins, list) and any(isinstance(v, dict) and "turn" in v for v in ins)


def _way_out(r: _Reading, x, others, ok=lambda way: True):
    if not others:
        return ["+z"]
    for k in (2, 0, 1):
        c = r.cols(x, k).inner()
        for side in (-1, 1):
            way = [("+" if side > 0 else "-") + "xyz"[k]]
            if all(not np.isfinite(_gaps(c, r.cols(o, k), side)).any() for o in others) and ok(way):
                return way
    ins = r.comps[x].d.get("insertFrom") if x in r.groups else None
    legs = [ins] if isinstance(ins, str) else ins
    if not legs or _turns(r, x):
        return None
    at, done = np.zeros(3), []
    for j, lg in enumerate(legs):
        toward = lg if isinstance(lg, str) else lg.get("toward")
        if not isinstance(toward, str):
            return None
        k, side = "xyz".index(toward[1]), 1 if toward[0] == "+" else -1
        L = math.inf if isinstance(lg, str) else float(lg["length"])
        cs = [Columns.of(r.comps[i].mesh, k, r.frame, at) for i in r.members(x)]
        c = (union(cs) if len(cs) > 1 else cs[0]).inner()
        for o in others:
            # a written leg is rounded to 0.1 mm (enclosure's report), so it may read half of that long
            if _gaps(c, r.cols(o, k), side).min(initial=math.inf) < L - TOUCH - 0.05 - 1e-6:
                return None
        done.append(toward if not math.isfinite(L) else {"toward": toward, "length": L})
        at[k] += side * (L if math.isfinite(L) else 0.0)
    return done if ok(done) else None


def _written_way(r: _Reading, x, others, ok=lambda way: True):
    """The way in the design gives (`insertFrom`), where it turns or runs
    aslant: walked 0.5 mm at a time, clear when at no pose the part stands more
    than 2 x TOUCH deeper in `others` than where it sits. Depth is the least
    of the three axes', since a face sliding along a wall shares a long
    stretch with it along the wall and next to none across."""
    from .motion import legs_from_spec, legs_to_spec, poses
    ins = r.comps[x].d.get("insertFrom") if x in r.groups else None
    if ins is None or _way_out_reads(ins):
        return None
    legs = legs_from_spec(ins)
    tri = np.concatenate([np.array(r.mesh(i).triangles, float) for i in r.members(x)])
    m = int(max(r.hi - r.lo) / r.h / 2)
    wall = [union([r.cols(o, k) for o in others]).wide(m) for k in range(3)]
    frame = {k: (w.u0, w.v0, w.h, w.nu, w.nv) for k, w in enumerate(wall)}

    def depth(R, t, limit):
        """The least axis's deepest shared stretch, or the first under `limit`."""
        d, moved = math.inf, _Tri(tri @ R.T + t)
        for k in range(3):
            d = min(d, _overlap(Columns.of(moved, k, frame).inner(), wall[k])[0])
            if d <= limit:
                break
        return d

    limit = depth(np.eye(3), np.zeros(3), TOUCH) + 2 * TOUCH
    if any(depth(R, t, limit) > limit for R, t, _ in poses(legs, tri.reshape(-1, 3), r.lo, r.hi, step=0.5)):
        return None
    way = legs_to_spec(legs)
    return way if ok(way) else None


def _way_out_reads(ins) -> bool:
    """Is this way in slides along the axes only? `_way_out` reads those."""
    return isinstance(ins, str) or isinstance(ins, list) and all(
        isinstance(v, str) or isinstance(v, dict) and isinstance(v.get("toward"), str) for v in ins)


def _snap_way(r: _Reading, x, others, ok=lambda way: True):
    """The straight pull of a part declared as a snap past the shallowest
    undercut that catches it, when the part could flex that far: no more than a beam as
    long as the part is deep and as thin as the process allows would,
    y = 0.67 e L^2 / t (snapfit.cantilever's handbook form). That is the most
    any hook on it could give. A `held` that gives its hook's `length` and
    `thickness`, as an enclosure's split does, is read as that beam, and one
    that says how far it `gives` (a snap in a lip, solved on the half itself)
    is taken at that."""
    if x not in r.groups and any(b.id == x and _held(b) == "snap" for b in r.parts):
        from .closing import snap_way                              # its own hooks, as closing.py found and bent them
        way = snap_way(r, x)
        if way is not None:
            return way if way and ok(way) else None
    if x in r.groups and any(r.comps[i].d.get("clips") for i in r.members(x) if i in r.comps):
        return _clip_way(r, x, others, ok)
    from .dfm_reference import limits
    from .snapfit import allowable_strain
    printed = {b.id: b for b in r.parts}
    mine = [printed[i] for i in r.members(x) if i in printed]
    if not mine and x in r.groups and any(_held(r.comps[i]) == "snap" for i in r.members(x) if i in r.comps):
        return _rim_way(r, x, others, ok)
    if not mine or not any(_held(b) == "snap" for b in mine + [printed[o] for o in others if o in printed]):
        return None
    # the part itself gives, or if its process has no snap to it, what it snaps to: a resin frame in a milled cup
    give = []                                       # (strain / thinnest wall, extents) of each part that can
    near = [printed[o] for o in others if o in printed]
    if not any(_held(b) == "snap" for b in mine):                  # the hooks are the other's: that one bends, whichever is being taken off
        mine, near = [b for b in near if _held(b) == "snap"], mine
    both = mine + near
    # the hook between them says what it gives whichever of the two is being taken off
    said = [b for b in both if isinstance(h := b.d.get("held"), dict) and (h.get("gives") or h.get("length") and h.get("thickness"))]
    for b in said[:1] or both:
        pr, mat = b.d.get("process"), b.d.get("material")
        pr = pr.get("type") if isinstance(pr, dict) else pr
        mat = mat.get("name") if isinstance(mat, dict) else mat
        lim = limits(pr)
        if lim is not None and (b in mine or not give):
            e, h = allowable_strain(mat, pr)["strain"], b.d.get("held")
            if isinstance(h, dict) and h.get("gives"):
                give = [(h["gives"] / 0.67, np.ones(3))]
                break
            if isinstance(h, dict) and h.get("length") and h.get("thickness"):       # the hook as it was drawn
                give = [(e / h["thickness"], np.full(3, h["length"]))]
                break
            give.append((e / lim["minWall"], np.ptp(b.mesh.bounds, axis=0)))
    if not give:
        return None
    deep = _undercuts(r, x, others)
    way = min(deep, key=deep.get)
    far = max(0.67 * e * L["xyz".index(way[1])] ** 2 for e, L in give)
    out = [{"past": round(deep[way], 2), "toward": way, "gives": far}]
    return out if deep[way] <= far and ok(out) else None


RUBBER = 50.0           # % at break: a card that stretches this far is an elastomer. The printed plastics' end at 20, the TPUs' start at 130


def _rim_way(r, x, others, ok):
    """The straight pull of a bought part declared a snap out of a hole in a soft part, when its rim can stretch round it: a
    rigid back with a flange under the rim of a rubber sleeve. The rim is taken as a band laid round the part, so its strain is
    what the part's outline is longer than the hole's (both convex hulls, seen along the pull), over the hole's, against the
    strain a snap of its material may take; `past` and `gives` are that stretch as a round band's radius. Left out: that a
    corner stretches more than a side, that one end goes in first, which takes less, the rim's bending, the sizes the two are
    made to and the push it takes. Against a closed form in tests/test_waysin.py, not a print."""
    from scipy.spatial import ConvexHull

    from .material_library import LIBRARY
    from .snapfit import allowable_strain
    printed, body = {b.id: b for b in r.parts}, _joined([r.comps[i].mesh for i in r.members(x)])
    for k in (2, 0, 1):
        c = r.cols(x, k).inner()
        for side in (-1, 1):
            by = {o: np.unique(c.cell[np.isfinite(_gaps(c, r.cols(o, k), side))]) for o in others}
            by = {o: q for o, q in by.items() if len(q)}
            shut = np.unique(np.concatenate(list(by.values()))) if by else np.zeros(0, int)
            free = np.setdiff1d(c.cell, shut)
            if not by or len(free) < 0.5 * len(np.unique(c.cell)):
                continue
            e = []
            for o in by:
                mat = printed[o].d.get("material") if o in printed else None
                mat = mat.get("name") if isinstance(mat, dict) else mat
                card = ((LIBRARY.get(str(mat).lower()) or {}).get("values") or {}).get("elongation")
                if card and float(card[0]) >= RUBBER:
                    pr = printed[o].d.get("process")
                    e.append(allowable_strain(mat, pr.get("type") if isinstance(pr, dict) else pr)["strain"])
            if len(e) < len(by):
                continue
            hole = _narrowest([printed[o].mesh for o in by], body, k, side)
            if hole is None:
                continue
            whole = ConvexHull(np.delete(body.vertices, k, axis=1)).area
            if whole <= hole:
                continue
            past, gives = (whole - hole) / (2 * math.pi), min(e) * hole / (2 * math.pi)
            out = [{"past": round(past, 2), "toward": ("+" if side > 0 else "-") + "xyz"[k], "gives": gives}]
            if past <= gives and ok(out):
                return out
    return None


def _joined(meshes):
    import trimesh
    return meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)


def _narrowest(walls, mesh, k, side, planes=24):
    """mm round the narrowest hole of `walls` that `mesh` is pulled through along axis k, cut plane by plane from its middle
    out, or None where a wall closes it or none goes round it."""
    from scipy.spatial import ConvexHull

    from .shapes import manifold_from_trimesh
    a, b = (k + 1) % 3, (k + 2) % 3
    mid, least = mesh.bounds.mean(axis=0), None
    turn = np.zeros((3, 4))
    turn[[0, 1, 2], [a, b, k]] = 1.0
    for w in walls:
        end, man = w.bounds[int(side > 0)][k], manifold_from_trimesh(w).transform(turn)
        for z in mid[k] + (end - mid[k]) * (np.arange(planes) + 0.5) / planes:
            round_it, solid = None, 0
            for q in (np.asarray(loop) - mid[[a, b]] for loop in man.slice(float(z)).to_polygons()):
                e = np.roll(q, -1, axis=0)
                up = (q[:, 1] > 0) != (e[:, 1] > 0)                 # (its edges that cross the line to the right of the middle)
                at = q[up, 0] - q[up, 1] * (e[up, 0] - q[up, 0]) / (e[up, 1] - q[up, 1])
                if (at > 0).sum() % 2 == 0:
                    continue
                way = float(np.sum(q[:, 0] * e[:, 1] - q[:, 1] * e[:, 0]))
                solid += 1 if way > 0 else -1
                if way < 0:
                    n = ConvexHull(q).area                           # (in a plane: its length)
                    round_it = n if round_it is None else min(round_it, n)
            if solid > 0:
                return None
            if round_it is not None:
                least = round_it if least is None else min(least, round_it)
    return least


def _clip_way(r, x, others, ok):
    """The straight pull of a component past the clips its design planned (mounts.py), when nothing else of `others` stands
    over it that way: every blocked cell lies at a clip, within its width along the edge and its bend across it. What the
    clip that bends least gives is what there is to pass the deepest of them."""
    clips = [c for i in r.members(x) if i in r.comps for c in r.comps[i].d.get("clips") or []]
    for k in (2, 0, 1):
        c = r.cols(x, k).inner()
        for side in (-1, 1):
            cells = np.unique(np.concatenate([c.cell[np.isfinite(_gaps(c, r.cols(o, k), side))] for o in others]))
            uv, free, gives = np.stack(c.uv(cells), axis=1), np.ones(len(cells), bool), []
            for q in clips:
                d, n = uv - np.take(q["at"], [(k + 1) % 3, (k + 2) % 3]), np.take(q["faces"], [(k + 1) % 3, (k + 2) % 3])
                here = (np.abs(d @ n) <= q["gives"] + r.h) & (np.abs(d @ [-n[1], n[0]]) <= q["width"] / 2 + 2 * r.h)
                free &= ~here
                gives += [q["gives"]] if here.any() else []
            if not gives or free.any():
                continue
            way = ("+" if side > 0 else "-") + "xyz"[k]
            out = [{"past": round(_undercuts(r, x, others)[way], 2), "toward": way, "gives": min(gives)}]
            if out[0]["past"] <= min(gives) and ok(out):
                return out
    return None


def _undercuts(r, x, others) -> dict:
    """{way: mm} how deep what stands in the way of a straight pull reaches
    over `x`, each way: 0 where nothing does, a snap's undercut where it opens."""
    from scipy import ndimage
    out = {}
    for k in range(3):
        c = r.cols(x, k).inner()
        for side in (-1, 1):
            m = np.zeros(c.nu * c.nv, bool)
            for o in others:
                m[c.cell[np.isfinite(_gaps(c, r.cols(o, k), side))]] = True
            out[("+" if side > 0 else "-") + "xyz"[k]] = 2 * r.h * float(ndimage.distance_transform_edt(m.reshape(c.nu, c.nv)).max())
    return out


def _slides(cs, wall, most: int, states: int, ok=lambda way: True, tries=40):
    """Straight legs, `most` slides and then a pull that nothing stops, for
    a body whose columns are `cs` past `wall` (both by axis). A slide goes to
    its stop or half way there. A way `ok` turns down is passed over, `tries` times."""
    h = cs[0].h
    few = [c.take(slice(None, None, 1 + len(c.cell) // 300)) for c in cs]      # one blocked column is enough to say no
    front, seen = [((0, 0, 0), [])], {(0, 0, 0)}
    for depth in range(most + 1):
        after = []
        for n, path in front:
            for k in (2, 0, 1):
                c, f = None, few[k].moved(n)
                for side in (-1, 1):
                    if depth == most and np.isfinite(_gaps(f, wall[k], side)).any():
                        continue
                    c = c or cs[k].moved(n)
                    way = ("+" if side > 0 else "-") + "xyz"[k]
                    gap = float(_gaps(c, wall[k], side).min(initial=math.inf))
                    if math.isinf(gap):
                        if ok(path + [way]):
                            return path + [way]
                        tries -= 1
                        if not tries:
                            return None
                        continue
                    steps = int((gap + TOUCH) / h)
                    for j in {steps, steps // 2} - {0}:
                        to = tuple(n[i] + (side * j if i == k else 0) for i in range(3))
                        if to not in seen and len(seen) < states:
                            seen.add(to)
                            after.append((to, path + [{"toward": way, "length": round(j * h, 1)}]))
        front = after
    return None


def _slid_way(r: _Reading, x, others, ok=lambda way: True):
    """Up to three slides and a pull."""
    m = int(max(r.hi - r.lo) / r.h / 2)
    return _slides([r.cols(x, k).inner().wide(m) for k in range(3)],
                   [union([r.cols(o, k) for o in others]).wide(m) for k in range(3)], 3, 500, ok)


def _hinged_way(r: _Reading, x, others, ok=lambda way: True, most=45.0, tries=3):
    """Turned about one of 25 pivots a step at a time, clear of `others` all
    the way, until it pulls out, after one slide at most: a cover that hooks
    along one edge."""
    lo, hi = r.box(x)
    m = int(max(r.hi - r.lo) / r.h / 2)
    # its farthest point moves 1 mm a step, so it does not step over a wall
    step = min(2.5, math.degrees(1.0 / float(np.linalg.norm(hi - lo))))
    near = {(o, k): r.cols(o, k).wide(m) for k in range(3) for o in others}
    wall = [union([near[o, k] for o in others]) for k in range(3)]
    still = {(o, k): _overlap(r.cols(x, k).inner().wide(m), c)[0] for (o, k), c in near.items()}
    for axis in range(3):
        a, b = (axis + 1) % 3, (axis + 2) % 3
        live = [(np.array([0.5 * (lo + hi)[axis] if q == axis else pu if q == a else pv for q in range(3)]), sign)
                for pu in lo[a] + (hi[a] - lo[a]) * _PIVOTS for pv in lo[b] + (hi[b] - lo[b]) * _PIVOTS
                for sign in (-1, 1)]
        deg, look = 0.0, step
        while live and deg < most:
            deg += step
            on = []
            for piv, sign in live:
                cs = {}
                for k in (a, b, axis):
                    cs[k] = r.turned(x, k, axis, sign * math.radians(deg), piv, m).inner()
                    if any(_overlap(cs[k], near[o, k])[0] > still[o, k] + 2 * TOUCH for o in others):
                        break
                else:
                    on.append((piv, sign))
                    turn = [{"turn": round(deg, 1), "about": ("+" if sign > 0 else "-") + "xyz"[axis],
                             "at": [round(float(q), 2) for q in piv]}]
                    way = _slides([cs[q] for q in range(3)], wall, 1, 13) if deg >= look else None
                    if way:
                        if ok(turn + way):
                            return turn + way
                        tries -= 1
                        if not tries:
                            return None
            live = on
            look *= 1.5 if deg >= look else 1.0
    return None


def _tilted_way(r: _Reading, x, others, ok=lambda way: True):
    """Turning while it slides, up to 45 degrees about x, y or z: the search
    a design's own way in comes from (enclosure._tilt_in), its legs walked
    against the exact shapes."""
    import trimesh

    from .enclosure import _tilt_in
    from .shapes import MeshShape, Union
    me = trimesh.util.concatenate([r.mesh(i) for i in r.members(x)])
    wall = Union([MeshShape(r.mesh(i)) for o in others for i in r.members(o)])
    # points as close as the walls' own columns, up to what a walk takes in seconds
    n = int(min(me.area / (2 * r.h) ** 2, 6000))
    pts = np.vstack([me.vertices, trimesh.sample.sample_surface(me, n, seed=0)[0]])
    got = _tilt_in(MeshShape(me).sdf, me.bounds, pts, wall.sdf, (r.lo, r.hi), TOUCH, {"max": 45.0, "pitch": 2 * r.h})
    way = got and (got["insertFrom"] if isinstance(got["insertFrom"], list) else [got["insertFrom"]])
    if way and not isinstance(way[-1], (str, dict)):
        way = [{"toward": way}]                              # one straight pull aslant
    return way if way and ok(way) else None


def _say_leg(w) -> str:
    if isinstance(w, str):
        return w
    if "past" in w:
        return f"{w['toward']} past its snaps ({w['past']:g} mm of undercut" + ("" if "holds" in w else ", as declared; their strain is not read") + ")"
    if "turn" in w:
        return f"a {w['turn']:g} degree turn about {w['about']}"
    to = w["toward"] if isinstance(w["toward"], str) else "[" + ", ".join(f"{q:.2g}" for q in w["toward"]) + "]"
    return f"{w['length']:g} mm {to}" if w.get("length") is not None else to
