"""
Does one made part keep clear of every other (docs/FIT.md, `seats`)?

Read off the finished solids by `clearance` (interior.py), which read components only. For every two made parts:

- shared: the volume both have and how deep, from closing.py, whose SAG is the limit: none is meant to be there.
- gap: the least distance between them, and the ways one bears on the other. Faces drawn touching are a seat, not a rub.

Then for every ring of two or three parts that stop one another along an axis, the room that is left in it:

    a part goes this far before it meets the next, that one this far before it meets the third, and so back to the first.

Turned the worst way the three must still go round, so the sum is a chain (tolstack.py) of every part's accuracy, printed walls grown into
it. That reads what no pair shows: a bracket pinched between the floor and the lid, a rib that stands beside a boss the
screws hold it to. What a ring of two walls leaves across the way in is closing.py's `entry`, and is not read twice.

What holds two parts together is part of the ring. A sound screw lets them shift by its clearance hole (ISO 273, middle series) and
draws them onto each other along itself; a snap lets them open by its gap; glue sets where they are, so it stops nothing. A stack that a
screw or a snap draws shut closes with a gap at the seam when it is too tall: it warns, as it does for a component between two halves.

Not read: a part turned in its seat; a face at a slant, whose room is read along the axis and so up to 1.4 times too wide; rings of four
parts; and a soft part that is drawn squeezed. Checked in tests/test_madeclearance.py on gaps known by construction; nothing was printed.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

__all__ = ["made_rows"]


def _bears(r, x, o, X, O, bend, gap) -> list[str]:
    from .closing import SAG, _AXES, _goes
    return [d for d in _AXES if _goes(r, x, o, X, O, d, bend)[0] <= SAG] if gap <= SAG else []


def _bend(r, x, o):
    return [c["solid"] for b in (x, o) for c in r._catches.get(b.id, [])]


def _holds(r) -> list[dict]:
    """What keeps two made parts where they are: {pair, axis (of the screw or snap), play (mm across it, inf for none), along (mm), by}."""
    from .closing import _way
    from .fastened import fastenings
    from .interiorfits import _screw_play
    made, out = {b.id for b in r.parts}, []
    for f in fastenings(r).values():
        for s in f.get("screws") or ():
            if s["verdict"] in ("fail", "unmeasured") or s.get("into") not in made:
                continue
            play = _screw_play([{"screws": [s]}])
            for a in (s.get("from"), *(s.get("through") or ())):
                if a in made and a != s["into"]:
                    out.append({"pair": (a, s["into"]), "axis": int(np.argmax(np.abs(s["_a"]))), "play": math.inf if play is None else play,
                                "along": 0.0, "by": f"the {s['size']} screw's hole"})
    for x, cs in r._catches.items():
        for c in cs:
            for o in made - {x}:
                if c["solid"].min_gap(r._solids[o], 1.0) < 1.0:
                    out.append({"pair": (x, o), "axis": _way(c["way"])[0], "play": math.inf, "along": float(c["gap"]), "by": "its snap"})
    return out


def _rooms(r, k, near, holds) -> dict:
    """{(a, b): (mm a goes along +k before b stops it, what stops it, whether a fastening draws it shut)}"""
    from .closing import SAG, _goes
    out = {}
    for x, o in near:
        X, O, bend = r._solids[x.id], r._solids[o.id], _bend(r, x, o)
        for key, d in (((x.id, o.id), "+"), ((o.id, x.id), "-")):
            g, _ = _goes(r, x, o, X, O, d + "xyz"[k], bend)
            if math.isfinite(g):
                out[key] = (g, None, False)
    for h in holds:
        a, b = h["pair"]
        for key, back in (((a, b), (b, a)), ((b, a), (a, b))):
            if h["axis"] == k:                                         # only where the parts do lie on each other is it drawn shut
                g = h["along"] if out.get(back, (math.inf,))[0] <= SAG else math.inf
            else:
                g = h["play"]
            if g < out.get(key, (math.inf,))[0]:
                out[key] = (g, h["by"], h["axis"] == k)
    return out


def made_rows(r) -> list[dict]:
    """The rows of `clearance` about two and three made parts."""
    from .closing import SAG, _WORD, _few, closing_rows
    from .interior import _row
    from .interiorfits import _closes, _row as _judge, _shut, _wall
    if len(r.parts) < 2:
        return []
    seams = {q["subject"]: q for q in closing_rows(r)}
    rows = [_row(f"{i} by the others", None, "unmeasured", "its mesh does not close, so what it shares cannot be read", fit="seats",
                 part=i, case="drawn") for i, k in r._solids.items() if k is None]
    if rows:
        return rows
    order = sorted(r.parts, key=lambda b: r._solids[b.id].volume())
    near, clash, size = [], set(), {b.id: r._solids[b.id].volume() for b in order}
    for x, o in itertools.combinations(order, 2):
        X, O = r._solids[x.id], r._solids[o.id]
        gap, more = float(X.min_gap(O, 5.0)), {"fit": "seats", "part": x.id, "with": o.id, "made": [x.id, o.id]}
        q = seams.get(f"{x.id} in {o.id}")
        if gap < 5.0:
            near.append((x, o))
        v, vol = q["verdict"] if q else "pass", float((X ^ O).volume()) if q else 0.0
        if v != "pass":
            clash.add(frozenset((x.id, o.id)))
            why = q["why"] if v == "unmeasured" else f"shares {vol:.1f} mm^3 with {o.id}, {q['value']:.2f} mm thick"
        else:
            on = _bears(r, x, o, X, O, _bend(r, x, o), gap) if gap <= SAG else []
            why = (f"lies on {o.id} along {', '.join(on)} and shares nothing with it" if on else
                   f"touches {o.id} at an edge or a slant, which stops it along no axis, and shares nothing with it" if gap <= SAG else
                   f"{gap:.2f} mm from {o.id} at the nearest" if gap < 5.0 else f"over 5 mm from {o.id}")
        rows.append(_row(f"{x.id} by {o.id}", -q["value"] if v == "fail" else gap, v, why, limit={"min": 0.0}, case="worst",
                         fix=f"cut {o.id} back round {x.id} by what their processes need", shared=round(vol, 2), at=q.get("at") if q else None, **more))
    holds = _holds(r)
    for k in range(3):
        room = _rooms(r, k, near, holds)
        for n in (2, 3):
            for ids in itertools.combinations([b.id for b in order], n):
                best = None
                for ring in {ids, (ids[0], *ids[:0:-1])}:
                    legs = [room.get((a, b)) for a, b in zip(ring, (*ring[1:], ring[0]))]
                    if None in legs or any(frozenset(p) in clash for p in zip(ring, (*ring[1:], ring[0]))):
                        continue
                    walls = sum(q[1] is None for q in legs)
                    if not walls or n == 2 and (walls == 2 or any(q[2] for q in legs)):    # the fastening's own, or `entry`'s
                        continue
                    if best is None or sum(q[0] for q in legs) < best[0]:
                        best = sum(q[0] for q in legs), ring, legs
                if best is None:
                    continue
                total, ring, legs = best
                name = f"{ids[0]} along {'xyz'[k]} with {' and '.join(ids[1:])}"
                more = {"fit": "seats", "part": ids[0], "with": ids[1], "made": list(ids), "along": "xyz"[k], "case": "worst"}
                links, bad = [], None
                for i in ids:
                    a, src = _wall(r, i)
                    bad = bad or (f"{i}: {src}; give `accuracy` (+- mm)" if a is None else None)
                    # a wall that stops the smallest part is printed half a hole's bias nearer; nothing is published for an outside
                    met = i != ids[0] and any(ids[0] in p and i in p and q[1] is None for p, q in zip(zip(ring, (*ring[1:], ring[0])), legs))
                    if a is not None:
                        b = 0.5 * _closes(r, i, float(np.ptp(r.mesh(ids[0]).bounds, axis=0)[k]), gap=k) if met else 0.0
                        links.append({"id": i, "nominal": 0.0, "source": src, "tol": _shut(a, b)})
                if bad:
                    rows.append(_row(name, total, "unmeasured", bad, **more))
                    continue
                links[0]["nominal"] = total
                q = _judge(name, "room", links)
                v, drawn = _WORD[q["verdict"]], any(z[2] for z in legs)
                v = "warn" if v == "fail" and drawn else v
                parts = [f"{z[0]:.2f} {z[1] or 'to ' + b}" for z, b in zip(legs, (*ring[1:], ring[0]))]
                rows.append(_row(name, total, v, f"{total:.2f} mm of room in all ({', '.join(parts)}), " + (
                    f"{q['left']:.2f} at worst" if v == "pass" else
                    f"so {_few(q['short'])} {'do not close flush' if drawn else 'are made too tight to go together'}"),
                    limit={"min": round(total + q["add"], 3)}, share=q["short"], left=round(q["left"], 3), read=q["read"],
                    fix=f"{q['add']:.2f} mm more room between {' and '.join(sorted(ids, key=size.get))}", **more))
    return rows
