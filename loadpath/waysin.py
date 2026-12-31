"""
The way in: how a finished product comes apart, one body at a time
(interior.py's `assembly`; the standard is docs/FIT.md). What comes out along
a path goes in along it backwards.
"""
from __future__ import annotations

import math

import numpy as np

from .interior import _PIVOTS, TOUCH, Columns, _gaps, _held, _measure, _overlap, _Reading, _row, _Tri, union

__all__ = ["assembly"]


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
    left. What is taped or glued to a part comes away with it, then off it."""
    keep = max(r.parts, key=lambda b: abs(float(b.mesh.volume))).id
    left, full, load, said = _carried(r, keep)
    bare = {v: k for k, v in full.items()}
    steps, closed = [], {}

    def take(turn, ext):
        # the quick looks first; the search for a longer way is slow
        for find in (_way_out, _written_way, _snap_way, _slid_way, _hinged_way):
            for x in turn:
                way = find(r, x, [o for o in left if o != x] + [keep])
                if way:
                    # a printed part behind another is shut in by that one, which has its own row
                    behind = isinstance(way[0], str) and len(way) == 1 and any(np.isfinite(_gaps(
                        r.cols(x, "xyz".index(way[0][1])).inner(), r.cols(q["take"], "xyz".index(way[0][1])),
                        1 if way[0][0] == "+" else -1)).any() for q in steps)
                    if (x in ext or x not in r.groups) and not behind:
                        closed[bare.get(x, x)] = way
                    steps.append({"take": x, "way": way})
                    left.remove(x)
                    return True
        return False
    # closures first, then in the reverse of the assembly order
    order = list(r.p.get("assembly") or [])
    ext = [x for x in left if x in r.groups and r.comps[x].d.get("external")]
    while left and take(sorted(left, key=lambda q: (q not in ext, q in r.groups,
                                                    -order.index(q) if q in order else 0)), ext):
        pass
    out = {x: ", then ".join(_say_leg(w) for w in ws) for x, ws in ((s["take"], s["way"]) for s in steps)}
    rows = [_row(s["take"], len(s["way"]), "pass", "comes out: " + out[s["take"]], unit="moves") for s in steps]
    rows += [_row(x, None, "fail", "no way out found with nothing bent: up to three slides and a pull, or a tilt up to "
                                   "45 degrees and a slide", unit="moves",
                  fix="open the part, split it, or give the way in (`insertFrom`)") for x in left]
    for g, (on, why) in said.items():
        way = _way_out(r, g, [on] + [o for o in load[on] if o != g])
        rows.append(_row(f"{g} off {on}", len(way) if way else None, "pass" if way else "fail",
                         "comes off: " + ", then ".join(_say_leg(w) for w in way) if way else f"shut in by {on}",
                         unit="moves", fix=f"open {on} on one side of it", rides=why))
    # what closes the product has to stay closed
    from . import fastened
    f, found = max(r.fit(g)[1] for g in r.groups), fastened.fastenings(r)
    for x in closed:
        d = _say_leg(closed[x][0])
        both = {b.id: _held(b) for b in r.parts}
        dec = fastened._by(r.comps[x].d) if x in r.groups else both[x] or both[keep]
        q = found.get(x) or (found.get(keep) if x not in r.groups else None)          # None: a snap, or nothing said
        rows.append(_row(f"{x}: stays shut", None, q["verdict"] if q else "pass" if dec else "fail",
                         f"held by {dec}: {q['why']}" if q else f"closed by {dec} (as declared)" if dec else
                         f"nothing stops it coming off toward {d}",
                         limit={"max": round(f, 3)}, fix="a screw, a snap or a lip across that way, declared with `held`",
                         **({"fit": "held" if x in r.groups else "closes", "part": x, "case": "worst"} if q else {})))
    rows += fastened.rows(r, steps, keep, closed, _row, _way_out)
    m = _measure("assembly", "It goes together, comes apart, and stays shut", rows, ("geometry", "fit"))
    m["order"] = [s["take"] for s in reversed(steps)]
    return m


def _turns(r, x):
    ins = r.comps[x].d.get("insertFrom") if x in r.groups else None
    return isinstance(ins, list) and any(isinstance(v, dict) and "turn" in v for v in ins)


def _way_out(r: _Reading, x, others):
    if not others:
        return ["+z"]
    for k in (2, 0, 1):
        c = r.cols(x, k).inner()
        for side in (-1, 1):
            if all(not np.isfinite(_gaps(c, r.cols(o, k), side)).any() for o in others):
                return [("+" if side > 0 else "-") + "xyz"[k]]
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
    return done


def _written_way(r: _Reading, x, others):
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
    return legs_to_spec(legs)


def _way_out_reads(ins) -> bool:
    """Is this way in slides along the axes only? `_way_out` reads those."""
    return isinstance(ins, str) or isinstance(ins, list) and all(
        isinstance(v, str) or isinstance(v, dict) and isinstance(v.get("toward"), str) for v in ins)


def _snap_way(r: _Reading, x, others):
    """The straight pull of a part declared as a snap past the shallowest
    undercut that catches it, when the part could flex that far: no more than a beam as
    long as the part is deep and as thin as the process allows would,
    y = 0.67 e L^2 / t (snapfit.cantilever's handbook form). That is the most
    any hook on it could give. A `held` that gives its hook's `length` and
    `thickness`, as an enclosure's split does, is read as that beam, and one
    that says how far it `gives` (a snap in a lip, solved on the half itself)
    is taken at that."""
    from .dfm_reference import limits
    from .snapfit import allowable_strain
    printed = {b.id: b for b in r.parts}
    mine = [printed[i] for i in r.members(x) if i in printed]
    if not mine or not any(_held(b) == "snap" for b in mine + [printed[o] for o in others if o in printed]):
        return None
    # the part itself gives, or if its process has no snap to it, what it snaps to: a resin frame in a milled cup
    give = []                                       # (strain / thinnest wall, extents) of each part that can
    for b in mine + [printed[o] for o in others if o in printed]:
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
    return [{"past": round(deep[way], 2), "toward": way}] if deep[way] <= far else None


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


def _slides(cs, wall, most: int, states: int):
    """Straight legs, `most` slides and then a pull that nothing stops, for
    a body whose columns are `cs` past `wall` (both by axis). A slide goes to
    its stop or half way there."""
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
                        return path + [way]
                    steps = int((gap + TOUCH) / h)
                    for j in {steps, steps // 2} - {0}:
                        to = tuple(n[i] + (side * j if i == k else 0) for i in range(3))
                        if to not in seen and len(seen) < states:
                            seen.add(to)
                            after.append((to, path + [{"toward": way, "length": round(j * h, 1)}]))
        front = after
    return None


def _slid_way(r: _Reading, x, others):
    """Up to three slides and a pull."""
    m = int(max(r.hi - r.lo) / r.h / 2)
    return _slides([r.cols(x, k).inner().wide(m) for k in range(3)],
                   [union([r.cols(o, k) for o in others]).wide(m) for k in range(3)], 3, 500)


def _hinged_way(r: _Reading, x, others, most=45.0):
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
                    way = _slides([cs[q] for q in range(3)], wall, 1, 13) if deg >= look else None
                    if way:
                        return [{"turn": round(deg, 1), "about": ("+" if sign > 0 else "-") + "xyz"[axis],
                                 "at": [round(float(q), 2) for q in piv]}] + way
            live = on
            look *= 1.5 if deg >= look else 1.0
    return None


def _say_leg(w) -> str:
    if isinstance(w, str):
        return w
    if "past" in w:
        return f"{w['toward']} past its snaps ({w['past']:g} mm of undercut, as declared; their strain is not read)"
    if "turn" in w:
        return f"a {w['turn']:g} degree turn about {w['about']}"
    to = w["toward"] if isinstance(w["toward"], str) else "[" + ", ".join(f"{q:.2g}" for q in w["toward"]) + "]"
    return f"{w['length']:g} mm {to}" if w.get("length") is not None else to
