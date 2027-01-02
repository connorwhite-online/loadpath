"""
Room for plugs, cables and fingers inside a product (docs/FIT.md, question
`room`). `interiorstandard.wiring` runs it; its rows join that measure.

For each connector inside, from the product file's `mates` or a known family:

- **the plug in place**: the box it fills in front of its socket, with every
  other body there. Grown by the accuracy of a made part and the tolerance of
  a bought one, added, not root sum square: two dimensions are no chain.
- **it goes on and comes off**: the same box slid out by the depth it is
  engaged, at the moment the socket's own part has just gone in, with only
  what has to be there by then. If that is shut, it may go on outside and ride
  in: then the part has to have a way in with the plug on it, and its cable
  has to reach. How long the cable is has to be said; if not, undecided.
- **fingers**: two of them beside the plug, a straight reach from outside. A
  large finger passes; only a small one, or tweezers, warns; nothing fails.
- **the cable**: a route for its width and its bend.

**The route.** A lead is a line of straight runs joined by arcs of its least
bend radius R. A turn of angle t between two runs takes R tan(t / 2) of each,
so on a grid whose 26 headings turn by 35 to 55 degrees every step is a whole
number of cells and every arc is at least R: a route found exists. It is taken
from this grid only with a cell to spare. Nearer than that the surfaces
themselves are asked (passage.py): that nothing so wide gets through at any
bend is a fail that is shown, with the widest that could; a route on a grid an
eighth of the lead fine is a pass, with what it has to spare. Room for the lead
but no bend found is a fail where this grid can show it (a lead of 2.5 cells or
more, looked for again with width and bend eased by the grid's own error),
else `unmeasured`. The space is what the closed product leaves, less what the
last part to close sweeps through on its way: a lead that can only lie there is
caught. What lies behind a display in its window is inside, though `exterior`
is drawn with the window as a pocket (`_behind`).

Checked in tests/test_plugroom.py on boxes with gaps, shafts and bends known in
closed form, in tests/test_wiring_leads.py on slots and bores a twentieth of a
millimetre off the lead's width, and on two makers' products with Qwiic, flat
cable and U.FL sockets (evals/interiors/plugs.py). Families: SOURCES, read off
the makers' drawings.

Assumed: plugs and their travel lie along the axes and plugs are boxes; a bare
lead leaves its part anywhere on it; `cable` as a plain number is one round
lead with wires.py's own rule for the bend, 3 x its width; tweezers are 2 mm;
fingers hold the outer half of a plug and meet a lever at the height it stands
open, a nail doing the rest; the first width of a lead at a point its
file gives is where the file has it;
a plug on its own board is held to the drawn sizes. Not found: a way with a
sidestep under 0.6 of its bend radius (headings are 35 degrees or more apart),
which leaves a lead in a tight slot `unmeasured`. Not read: two leads in
each other's way, where the spare length of a lead goes, a hand behind the
fingers, the lever of a flat-cable socket opening against its own neighbours.
"""
from __future__ import annotations

import heapq
import math
import re
from contextlib import contextmanager

import numpy as np

try:
    from numba import njit
except ImportError:                                         # pragma: no cover
    def njit(*a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)

SOURCES = {
    "jst-ph": {"what": "housing PHR-n: 2n + 1.8 wide, 4.5 thick, 6.85 long, of which 2.0 stands out of the header; "
                       "AWG 32 to 24", "from": "JST ePH, pages 21 and 22, https://cdn.sparkfun.com/assets/0/e/f/7/2/ePH.pdf",
               "read": "2026-12-31"},
    "jst-sh": {"what": "housing SHR-nV-S-B: n + 3 wide, 2.8 thick, 5.0 long, of which 2.0 stands out (6.25 mated on a 4.25 "
                       "header); AWG 32 to 28. Qwiic is the 4-way one",
               "from": "JST eSH, https://cdn.sparkfun.com/assets/parts/1/2/2/8/9/Qwiic_Connector_Datasheet.pdf; header "
                       "depth from the drawing of SM04B-SRSS-TB (search extract)", "read": "2026-12-31"},
    "u.fl": {"what": "plug U.FL-LP-040 to 068: 3 wide, 1.93 tall, 4 from its axis to the end of its ferrule; 2.5 above the "
                     "board at most on a 1.25 receptacle; pulled straight up with the tool U.FL-LP-N-2, 5 wide",
             "from": "Hirose U.FL catalogue, Jul. 2023, pages 7, 9, 12, 32 and 33, https://www.farnell.com/datasheets/3993933.pdf",
             "read": "2026-12-31"},
    "ffc": {"what": "0.5 mm flat cable: (n + 1) / 2 wide, 0.3 thick, 4.4 into the socket; the lever is opened with a finger, "
                    "not a tool, and stands 2.8 above the socket",
            "from": "Hirose FH12 catalogue, pages 3, 11 and 17", "read": "2026-12-31"},
    "finger": {"what": "index finger breadth at its middle joint: 23 mm (men, 95th percentile), 16 mm (women, 5th). "
                       "MIL-STD-1472F figure 39 asks for 25 mm each side of an object two fingers turn",
               "from": "FAA Human Factors Design Standard, appendix B, item 13, "
                       "https://hf.tc.faa.gov/hfds/download-hfds/hfds_pdfs/App_B_Tech_Ops_Anthropometrics.pdf",
               "read": "2026-12-31"},
    "bend": {"what": "least bend of a fixed lead: 3 x a wire's width, 5 x a coax's, 10 x a flat's thickness, unless its "
                     "`minBendRadius` is given", "from": "wires.py's house rules, not a datasheet"},
}
FINGER = (23.0, 16.0)       # mm: SOURCES "finger"
TWEEZERS = 2.0              # mm: a choice
SLIT = 1.0                  # mm: a gap between a display and its window is no way out under twice this (a choice)
NAMES = ((r"qwiic|stemma", "qwiic"), (r"jst[-_ ]?ph", "jst-ph"), (r"jst[-_ ]?sh", "jst-sh"),
         (r"u\.?[-_]?fl(?![a-z])|ipex", "u.fl"), (r"(^|[-_ ])(ffc|fpc|fh12)", "ffc"))
SOCKET = r"(^|[-_ ])(jst|conn|connector|socket|header|receptacle)([-_ ]|\d|$)"


def _family(name, wide):
    """What the drawings say of a family's plug, given how wide its socket
    is: {out, wide, thin, travel, cable, contacts}."""
    f = str(name).lower().replace("_", "-")
    if f in ("qwiic", "stemma-qt"):
        f, n = "jst-sh", 4
    else:
        n = None
    if f == "jst-ph":
        n = n or max(2, round((wide - 1.9) / 2))
        return {"out": 2.0, "wide": 2 * n + 1.8, "thin": 4.5, "travel": 4.85, "contacts": n, "source": f,
                "cable": {"type": "bundle", "wires": n, "awg": 24}}
    if f == "jst-sh":
        n = n or max(2, round(wide - 2))
        return {"out": 2.0, "wide": n + 3.0, "thin": 2.8, "travel": 3.0, "contacts": n, "source": f,
                "cable": {"type": "bundle", "wires": n, "awg": 28, "od": 0.8 * (1.15 * math.sqrt(n))}}
    if f in ("u.fl", "ufl", "ipex"):
        return {"out": 1.25, "wide": 3.0, "thin": 5.5, "travel": 0.68, "contacts": 1, "source": "u.fl",
                "cable": "coax-1.13", "ahead": 4.0, "tool": 5.0}
    if f in ("ffc", "fpc"):
        n = n or max(4, round((wide - 3.1) / 0.5))
        return {"out": 0.0, "wide": 0.5 * (n + 1), "thin": 0.3, "travel": 4.4, "contacts": n, "source": "ffc",
                "cable": {"type": "ffc", "conductors": n, "pitch": 0.5}, "lever": 2.8}
    return None


def _dir(s):
    return "xyz".index(s[1]), 1 if s[0] == "+" else -1


class Plug:
    """One mated connector: its box in the product's frame and how it moves."""

    def __init__(self, r, i, m, fam):
        from .wires import cable
        self.id, self.m = i, m
        self.k, self.s = _dir(m["toward"])
        self.s = -self.s                                    # from here on: the way it comes off
        self.off = ("+" if self.s > 0 else "-") + "xyz"[self.k]
        self.outside = bool(r.comps[i].d.get("alignTo") or r.comps[i].d.get("external"))
        b = np.asarray(r.comps[i].mesh.bounds, float)
        at = np.asarray(m.get("at") if m.get("at") is not None else b.mean(axis=0), float).copy()
        if m.get("at") is None:
            at[self.k] = b[1 if self.s > 0 else 0][self.k]
        self.mouth, others = at, [a for a in range(3) if a != self.k]
        ext = np.ptp(b, axis=0)
        self.wide = max(others, key=lambda a: ext[a])
        self.thin = next(a for a in others if a != self.wide)
        size = m.get("size")
        self.leaves = m.get("leaves") or self.off
        lo, hi = at.copy(), at.copy()
        if size is not None:
            size = np.asarray(size, float)
            self.wide, self.thin = sorted(others, key=lambda a: -size[a])
            lo, hi = at - size / 2, at + size / 2
            out = float(size[self.k])
            self.travel = float(m.get("travel", out))
        else:
            out, self.travel = fam["out"], float(m.get("travel", fam["travel"]))
            if fam.get("ahead"):                             # it lies across the socket's mouth, toward its cable
                a, s = _dir(self.leaves)
                w = next(x for x in others if x != a)
                self.wide, self.thin = a, w
                lo[w], hi[w] = at[w] - fam["wide"] / 2, at[w] + fam["wide"] / 2
                lo[a], hi[a] = at[a] - fam["wide"] / 2, at[a] + fam["wide"] / 2
                (hi if s > 0 else lo)[a] = at[a] + s * fam["ahead"]
            else:
                for a, w in ((self.wide, fam["wide"]), (self.thin, fam["thin"])):
                    lo[a], hi[a] = at[a] - w / 2, at[a] + w / 2
        end = at[self.k] + self.s * out
        lo[self.k], hi[self.k] = min(at[self.k], end), max(at[self.k], end)
        self.box, self.out, self.fam = np.array([lo, hi]), out, fam or {}
        c = m.get("cable", self.fam.get("cable"))
        self.said = "" if fam is None or size is not None else f"a {fam['contacts']}-way {fam['source']} plug"
        self.cable = None if c is None else cable({"type": "wire", "awg": 28, "od": float(c)}
                                                  if isinstance(c, (int, float)) else c)
        if isinstance(c, (int, float)):
            self.cable.rmin_static = 3.0 * float(c)
        if m.get("minBendRadius") is not None and self.cable is not None:
            self.cable.rmin_static = float(m["minBendRadius"])

    def slid(self, d):
        q = self.box.copy()
        q[1 if self.s > 0 else 0, self.k] += self.s * d
        return q

    def back(self):
        """Where the cable leaves it, and the way it goes."""
        a, s = _dir(self.leaves)
        p = self.box.mean(axis=0) if self.out else self.mouth.copy()
        p[a] = self.box[1 if s > 0 else 0, a]
        d = np.zeros(3)
        d[a] = s
        return p, d


def plugs(r):
    """([Plug], [(id, what is missing)]) of the connectors inside."""
    out, need = [], []
    for i, b in r.comps.items():
        m, low = b.d.get("mates"), i.lower()
        name = (m or {}).get("family") or b.d.get("connector") or next((f for q, f in NAMES if re.search(q, low)), None)
        if m is None and (b.d.get("alignTo") or b.d.get("external")):
            continue                                        # its plug comes from outside: `openings`, unless `mates` says more
        if m is None and name is None and not re.search(SOCKET, low):
            continue
        m = m or {}
        ext = np.ptp(b.mesh.bounds, axis=0)
        k = _dir(m["toward"])[0] if m.get("toward") else None
        fam = _family(name, max(ext[a] for a in range(3) if a != k)) if name else None
        if fam is None and m.get("size") is None:
            need.append((i, "give `mates` with its size"))
        elif k is None:
            need.append((i, "give `mates` with `toward`, the way it goes on"))
        elif fam and fam.get("ahead") and m.get("size") is None and (not m.get("leaves") or _dir(m["leaves"])[0] == k):
            need.append((i, "give `mates` with `leaves`, the way its cable goes"))
        else:
            out.append(Plug(r, i, m, fam))
    return out, need


# ------------------------------------------------------------------ what is in the way
def _member(r, i, k):
    from .interior import Columns
    c = r.__dict__.setdefault("_one", {})
    if (i, k) not in c:
        c[i, k] = Columns.of(r.mesh(i), k, r.frame)
    return c[i, k]


def _accuracy(r, b):
    return r.accuracy_of(b)[0]


def _in(r, box, i, grow, toward=None):
    """Does body `i` stand in the box grown by `grow` all round (never back
    into the socket, which `toward` = (axis, side) says)? The place, or None."""
    from .interior import TOUCH
    lo, hi = box[0] - grow + TOUCH, box[1] + grow - TOUCH
    if toward:
        k, s = toward
        if s > 0:
            lo[k] = box[0, k] + TOUCH
        else:
            hi[k] = box[1, k] - TOUCH
    b = r.mesh(i).bounds
    if (b[0] >= hi).any() or (b[1] <= lo).any() or (hi <= lo).any():
        return None
    for k in range(3):
        c, a, d = _member(r, i, k), (k + 1) % 3, (k + 2) % 3
        u, v = c.uv(c.cell)
        q = np.flatnonzero((u > lo[a]) & (u < hi[a]) & (v > lo[d]) & (v < hi[d]) & (c.lo < hi[k]) & (c.hi > lo[k]))
        if len(q):
            q = q[len(q) // 2]
            return c.at(c.cell[q], 0.5 * (max(c.lo[q], lo[k]) + min(c.hi[q], hi[k])))
    return None


class _Scene:
    """Which bodies stand where, and by how much each may be out."""

    def __init__(self, r, plug):
        self.r = r
        self.group = next(g for g, ids in r.groups.items() if plug.id in ids)
        self.own = set(r.groups[self.group]) - {plug.id}
        self.made = {b.id: _accuracy(r, b) for b in r.parts}
        self.tol = {i: float(b.d.get("tolerance", 0.2)) for i, b in r.comps.items()}
        self.mine = max(self.tol[i] for i in r.groups[self.group])
        self.plug = plug

    def out(self, i):
        """mm `i` may stand nearer the plug than drawn."""
        if i in self.own:
            return 0.0
        return self.mine + (self.made[i] if i in self.made else self.tol[i])

    def hits(self, box, ids, soft=False, drawn=False):
        way = (self.plug.k, self.plug.s)
        got = {}
        for i in ids:
            if i == self.plug.id:
                continue
            at = _in(self.r, box, i, 0.0 if drawn else self.made.get(i, 0.0) if soft else self.out(i), None if soft else way)
            if at is not None:
                got[i] = at
        return got

    def sizes(self, box, ids):
        """Is it the sizes that shut it, or the drawing?"""
        return "" if self.hits(box, ids, drawn=True) else " at the worst sizes, though not as drawn"


def order_of(r):
    """The order the product goes together in, base first."""
    if getattr(r, "order", None) is None:
        from .waysin import assembly
        r.order = assembly(r, None)["order"]
    keep = max(r.parts, key=lambda b: abs(float(b.mesh.volume))).id
    return [keep] + list(r.order)


def _moment(r, g):
    """(bodies in when `g`'s own body has just gone in, that body); every
    body when no way in was found for it."""
    seq = order_of(r)
    j = next((n for n, x in enumerate(seq) if g in r.members(x) or x == g), None)
    if j is None:
        return seq + [x for x in r.solids() if not any(x in r.members(y) or x == y for y in seq)], g
    return seq[:j + 1], seq[j]


@contextmanager
def _with_plug(r, body, g, plug):
    """`body` moves with the plug on it."""
    import trimesh
    from .interior import _Body
    pid = f"the plug of {plug.id}"
    q = plug.box.copy()
    if (q[1] - q[0]).min() <= 0:
        yield
        return
    r.comps[pid] = _Body(pid, trimesh.creation.box(bounds=q), "component", {})
    old = r.groups[g]
    r.groups[g] = old + [pid]
    load = r.loaded.get(body)
    if load is not None:
        r.loaded[body] = load + [pid]
    kept = {x: r._c.pop(x) for x in [x for x in r._c if x[0] in (body, g)]}
    try:
        yield
    finally:
        del r.comps[pid]
        r.groups[g] = old
        if load is not None:
            r.loaded[body] = load
        for x in [x for x in r._c if x[0] in (body, g)]:
            del r._c[x]
        r._c.update(kept)


def _ways():
    from . import waysin
    return [waysin._way_out, waysin._written_way, waysin._slid_way, waysin._hinged_way]


def _name(r, ids):
    return " and ".join(sorted(ids)[:3])


# ------------------------------------------------------------------ rows
def _on(r, sc, g, plug, far):
    """The row for a plug's travel, and the bodies there while it moves."""
    from .interior import _row
    seq, body = _moment(r, g)
    subject, swept = f"{plug.id}: its plug goes on and off", plug.slid(plug.travel)
    need = round(plug.out + plug.travel, 2)
    more = {"unit": "mm of travel", "limit": {"min": need}, "fix": "move what stands there, or turn the connector"}
    there = [x for x in seq if x != body]
    ids = lambda xs: [i for x in xs for i in r.members(x)]                       # noqa: E731
    own = ids([body])
    way_out = _ways()[0]
    while True:
        hit = sc.hits(swept, own + ids(there))
        # what stands in the way and could as well go in later
        x = next((x for x in there[1:] if set(r.members(x)) & set(hit)
                  and way_out(r, x, [y for y in there if y != x] + [body])), None)
        if x is None:
            break
        there.remove(x)
    if not hit:
        return _row(subject, need, "pass", f"its plug has the {need:g} mm it needs once {body} is in", **more), own + ids(there)
    at = next(iter(hit.values()))
    alone = sc.hits(swept, own)
    if alone:
        return _row(subject, 0.0, "fail", f"{_name(r, alone)} stands within the {need:g} mm its plug needs{sc.sizes(swept, alone)}, in or out "
                    "of the product", at=next(iter(alone.values())), **more), None
    v, said, reach = _ride(r, g, plug, far, body, there)
    if reach:
        more.update(unit="mm of cable", limit={"min": round(reach[0], 1)}, fix="a longer cable")
    stands = f"{_name(r, hit)} stands in its way once {body} is in, so "
    return _row(subject, {"pass": need, "fail": 0.0}.get(v) if not reach else reach[1], v, stands + said,
                **({"at": at} if v == "fail" and not reach else {}), **more), own if v != "fail" or reach else None


def _ride(r, g, plug, far, body, there):
    """Can the plug go on before `body` goes in, and ride in with it? (verdict, words, (mm to reach, mm of cable) or None)"""
    with _with_plug(r, body, g, plug):
        way = next((w for w in (f(r, body, there) for f in _ways()) if w), None) if there else ["+z"]
    if way is None and not _ways()[0](r, body, there):
        return "unmeasured", f"it would have to go on before that; no straight way in was found for {body} even bare, so " \
            "whether it takes the plug along is not read", None
    if way is None:
        return "fail", f"it would have to go on before that, and {body} does not go in with the plug already on", None
    said = f"it goes on before that and {body} goes in with it"
    before = [i for x in there for i in r.members(x)]
    if far and all(f is not None and f not in before for f, _ in far):
        return "pass", said + f"; {_name(r, [f for f, _ in far])} comes later", None
    reach = _reach(r, body, there, plug, far, way)
    if reach is None:
        return "unmeasured", said + ": is its cable long enough for that? Say `wires` with its `length`", None
    return "pass" if reach[0] <= reach[1] else "fail", \
        said + f"; its cable is {reach[1]:g} mm and has to reach {reach[0]:.0f} mm", reach


def _worked(r, sc, g, plug, ids, far):
    """The fingers' row: where the plug sits, or where that is too tight, on it before its body goes in, or while its own
    board is off the boards it is plugged to."""
    row, on = _before(r, sc, g, plug, ids, far), r.comps[plug.id].d.get("installedOn")
    up = r.comps[on].d if on in r.comps else {}
    if row["verdict"] != "fail" or plug.outside or up.get("installedOn") not in r.comps or up.get("joint") != "plug":
        return row
    alone = _fingers(r, sc, plug, [on, *(i for i in r.groups[g] if r.comps[i].d.get("installedOn") == on)])
    if alone["verdict"] == "fail":
        return row
    return {**row, "value": None, "verdict": "unmeasured", "why": f"{row['why']}, with {on} on {up['installedOn']}; off it, {alone['why']}. Is "
            "its cable long enough to go on first? Say `wires` with its `length`"}


def _before(r, sc, g, plug, ids, far):
    """`_worked` but for the last."""
    row = _fingers(r, sc, plug, ids)
    if row["verdict"] == "pass" or plug.outside:
        return row
    seq, body = _moment(r, g)
    own = r.members(body)
    if set(ids) <= set(own):
        return row
    free = _fingers(r, sc, plug, own)
    if (free["value"] or 0) <= (row["value"] or 0):
        return row
    v, said, _ = _ride(r, g, plug, far, body, [x for x in seq if x != body and set(r.members(x)) & set(ids)])
    if v == "pass":
        return {**free, "why": free["why"] + f", before {body} goes in: " + said}
    if v == "unmeasured" and row["verdict"] == "fail":
        return {**row, "value": None, "verdict": v, "why": row["why"] + f" once {body} is in, so " + said}
    return row


def _outside(r, sc, plug, ids):
    """`_on` for a plug that goes on from outside, once the product is closed."""
    from .interior import _row
    need = round(plug.out + plug.travel, 2)
    hit = sc.hits(plug.slid(plug.travel), ids)
    return _row(f"{plug.id}: its plug goes on and off", 0.0 if hit else need, "fail" if hit else "pass",
                f"{_name(r, hit)} stands within the {need:g} mm its plug needs{sc.sizes(plug.slid(plug.travel), hit)}" if hit else
                f"its plug has the {need:g} mm it needs",
                unit="mm of travel", limit={"min": need}, fix="move what stands there",
                **({"at": next(iter(hit.values()))} if hit else {})), None if hit else ids


def _reach(r, body, there, plug, far, way):
    """(mm the cable has to span with `body` just clear of the product, its
    length), or None when nobody says."""
    got = [(f, L) for f, L in far if f is not None and L]
    if not got or len(got) < len(far) or not isinstance(way[-1], str):
        return None
    k, s = _dir(way[-1])
    b = np.array([r.mesh(i).bounds for i in r.members(body)])
    o = np.array([r.mesh(i).bounds for x in there for i in r.members(x)])
    d = np.zeros(3)
    d[k] = s * max(0.0, float(o[:, 1, k].max() - b[:, 0, k].min() if s > 0 else b[:, 1, k].max() - o[:, 0, k].min()))
    p = plug.back()[0] + d
    span = [(float(np.linalg.norm(np.maximum(np.maximum(q[0] - p, p - q[1]), 0.0))), L)
            for f, L in got for q in [np.asarray(r.mesh(f).bounds)]]
    return max(span, key=lambda q: q[0] - q[1])


def _fingers(r, sc, plug, ids):
    from .interior import _row
    subject = f"{plug.id}: fingers on its plug"
    far = float(np.ptp([r.lo, r.hi], axis=0).max()) + 50.0
    q = plug.box.copy()
    if plug.out == 0.0:                                     # a flat cable: it is its lever that is worked
        return _lever(r, sc, plug, ids, far)

    def clear(w):
        for a in (x for x in range(3) if x != plug.k):
            b = next(x for x in range(3) if x not in (a, plug.k))
            for g, side in ((b, 1), (b, -1), (plug.k, plug.s)):
                pair = []
                for s in (-1, 1):
                    f = np.zeros((2, 3))
                    f[:, a] = (q[1, a], q[1, a] + w) if s > 0 else (q[0, a] - w, q[0, a])
                    if g == plug.k:
                        c = 0.5 * (q[0, b] + q[1, b])
                        f[:, b] = c - w / 2, c + w / 2
                        f[:, g] = sorted((plug.mouth[g], plug.mouth[g] + side * far))
                    else:
                        c = 0.5 * (q[0, g] + q[1, g])
                        f[:, g] = sorted((c, c + side * far))
                        e = plug.mouth[plug.k] + plug.s * 0.5 * plug.out            # its outer half is held
                        f[:, plug.k] = sorted((e, e + plug.s * (max(w, 0.5 * plug.out) + plug.travel)))
                    pair.append(f)
                if not any(sc.hits(f, ids, soft=True) for f in pair):
                    return ("+" if side > 0 else "-") + "xyz"[g]
        return None
    tool = plug.fam.get("tool") if plug.m.get("size") is None else None
    if tool:
        c, f = plug.mouth, np.zeros((2, 3))
        for a in range(3):
            f[:, a] = c[a] - tool / 2, c[a] + tool / 2
        f[:, plug.k] = sorted((plug.box[1 if plug.s > 0 else 0, plug.k], c[plug.k] + plug.s * far))
        hit = sc.hits(f, ids, soft=True)
        return _row(subject, 0.0 if hit else tool, "fail" if hit else "pass", f"its maker's {tool:g} mm tool " + (
            f"is stopped by {_name(r, hit)}" if hit else f"reaches it from {plug.off}"),
            limit={"min": tool}, fix="keep the way to it open until it is on")
    for w, v, who in ((FINGER[0], "pass", "a large finger each side of it has room"),
                      (FINGER[1], "warn", "only small fingers fit each side of it"),
                      (TWEEZERS, "warn", "no finger fits each side of it; tweezers do")):
        side = clear(w)
        if side:
            return _row(subject, w, v, f"{who}, from {side}", limit={"min": FINGER[0], "tweezers": TWEEZERS},
                        fix="leave room beside it while it is plugged")
    return _row(subject, 0.0, "fail", "neither fingers nor tweezers reach both sides of it", limit={"min": TWEEZERS},
                fix="leave room beside it while it is plugged")


def _lever(r, sc, plug, ids, far):
    """The finger that opens a flat-cable socket, from the side away from its board."""
    from .interior import _row
    subject, a = f"{plug.id}: a finger on its lever", plug.thin
    b = np.asarray(r.comps[plug.id].mesh.bounds, float)
    on = r.comps[plug.id].d.get("installedOn")
    mid = b.mean(axis=0)
    s = 1 if on not in r.comps or mid[a] >= r.comps[on].mesh.bounds.mean(axis=0)[a] else -1
    for side in (1, -1) if on in r.comps else ():           # the board's own face tells better than the middle of all that is on it
        under = np.array([mid - 1.0, mid + 1.0])
        under[:, a] = sorted((b[0 if side > 0 else 1, a], b[0 if side > 0 else 1, a] - side * 0.5))
        over = under.copy()
        over[:, a] = sorted((b[1 if side > 0 else 0, a], b[1 if side > 0 else 0, a] + side * 0.5))
        if _in(r, under, on, 0.0) is not None and _in(r, over, on, 0.0) is None:
            s = side
    top, up = b[1 if s > 0 else 0, a], plug.fam["lever"]

    def shut(w, tall):
        """Round, in steps that hold the circle; below the open lever's tip only a nail goes, where it swings."""
        i, j = (x for x in range(3) if x != a)
        for p, q in ((1.0, 0.39), (0.93, 0.77), (0.64, 1.0)):
            f = np.array([mid, mid])
            f[:, i] += np.array([-0.5, 0.5]) * p * w
            f[:, j] += np.array([-0.5, 0.5]) * q * w
            f[:, a] = sorted((top + s * up, top + s * tall))
            if sc.hits(f, ids, soft=True):
                return True
        return False
    swing = b.copy()
    swing[:, a] = sorted((top, top + s * up))
    hit = sc.hits(swing, ids, soft=True)
    if hit:
        return _row(subject, 0.0, "fail", f"{_name(r, hit)} stands where the lever opens ({up:g} mm above the socket)",
                    limit={"min": up}, at=next(iter(hit.values())), fix="keep that clear until the cable is in")
    w = next((w for w in FINGER if not shut(w, far)), 0.0)
    return _row(subject, w, "pass" if w == FINGER[0] else "warn" if w else "fail",
                "a large finger reaches it" if w == FINGER[0] else "only a small finger reaches it" if w else
                "no finger reaches it, and its maker allows no tool", limit={"min": FINGER[1]},
                fix="keep the way to it open until the cable is in")


# ------------------------------------------------------------------ the route
_HEAD = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z], int)
_UNIT = _HEAD / np.linalg.norm(_HEAD, axis=1)[:, None]


def _moves(R, q, m):
    """Runs and turns on the grid of step q (m fine cells): (from, to,
    end offset in fine cells, length mm, fine cells passed through)."""
    out = []
    for a in range(26):
        A, L = _HEAD[a], np.linalg.norm(_HEAD[a]) * q
        n = max(1, int(np.ceil(np.linalg.norm(A) * m)))
        out.append((a, a, A * m, L, np.unique(np.rint(np.linspace(0, 1, n + 1)[1:, None] * A * m).astype(int), axis=0)))
        for b in range(26):
            t = math.acos(np.clip(_UNIT[a] @ _UNIT[b], -1, 1))
            if not 0.01 < t < math.radians(56):
                continue
            g = R * math.tan(t / 2)
            na, nb = (max(1, math.ceil(g / (np.linalg.norm(_HEAD[x]) * q) - 1e-6)) for x in (a, b))
            la, lb = na * np.linalg.norm(A) * q, nb * np.linalg.norm(_HEAD[b]) * q
            g = min(la, lb)                                 # the widest arc those runs hold
            rad = g / math.tan(t / 2)
            corner, u, w = A * na * q, _UNIT[a], _UNIT[b]
            nrm = w - (w @ u) * u
            nrm /= np.linalg.norm(nrm)
            c, k = corner - g * u + rad * nrm, max(4, int(rad * t / (q / m)) + 1)
            arc = [c + rad * (math.sin(x) * u - math.cos(x) * nrm) for x in np.linspace(0, t, k)]
            line = [np.linspace(np.zeros(3), corner - g * u, max(2, int((la - g) * m / q) + 1)), arc,
                    np.linspace(corner + g * w, corner + lb * w, max(2, int((lb - g) * m / q) + 1))]
            p = np.unique(np.rint(np.concatenate(line) / (q / m)).astype(int), axis=0)
            out.append((a, b, (A * na + _HEAD[b] * nb) * m, la + lb - 2 * g + rad * t, p))
    return out


@njit(cache=True)
def _walk(ok, m, ox, oy, oz, start, goal, mfrom, mto, mend, mlen, first, cells):
    """Dijkstra over (cell of the coarse grid, heading). `ok`: fine cells the
    centre line may pass. Returns the length to the goal, or -1."""
    nx, ny, nz = ok.shape
    gx, gy, gz = (nx - 1 - ox) // m + 1, (ny - 1 - oy) // m + 1, (nz - 1 - oz) // m + 1
    best = np.full(gx * gy * gz * 26, np.float32(np.inf), np.float32)
    heap = [(np.float32(0.0), np.int64(0))]
    heap.pop()
    for n in range(len(start)):
        best[start[n]] = 0.0
        heapq.heappush(heap, (np.float32(0.0), np.int64(start[n])))
    by = np.zeros(27, np.int64)
    for i in range(len(mfrom)):
        by[mfrom[i] + 1] = i + 1
    for h in range(1, 27):
        by[h] = max(by[h], by[h - 1])
    while heap:
        d, s = heapq.heappop(heap)
        if d > best[s]:
            continue
        c, h = s // 26, s % 26
        if goal[c] >> np.uint32(h) & np.uint32(1):
            return float(d)
        x, y, z = ox + (c // (gy * gz)) * m, oy + (c // gz % gy) * m, oz + (c % gz) * m
        for i in range(by[h], by[h + 1]):
            ex, ey, ez = x + mend[i, 0], y + mend[i, 1], z + mend[i, 2]
            if ex < 0 or ey < 0 or ez < 0 or ex >= nx or ey >= ny or ez >= nz or not ok[ex, ey, ez]:
                continue
            e = (((ex - ox) // m) * gy + (ey - oy) // m) * gz + (ez - oz) // m
            t, w = e * 26 + mto[i], np.float32(d + mlen[i])
            if w >= best[t]:
                continue
            free = True
            for j in range(first[i], first[i + 1]):
                px, py, pz = x + cells[j, 0], y + cells[j, 1], z + cells[j, 2]
                if px < 0 or py < 0 or pz < 0 or px >= nx or py >= ny or pz >= nz or not ok[px, py, pz]:
                    free = False
                    break
            if free:
                best[t] = w
                heapq.heappush(heap, (w, np.int64(t)))
    return -1.0


def _cells(c, step, z0, nz):
    """The columns `c` as a grid of cells `step` columns wide: those whose middle is in it, one at least for a thin one."""
    p = c.h * step
    i, j = c.cell // c.nv, c.cell % c.nv
    q = (i % step == 0) & (j % step == 0)
    a = np.ceil((c.lo[q] - z0) / p - 0.5).astype(int)
    b = np.floor((c.hi[q] - z0) / p - 0.5).astype(int) + 1
    thin = b <= a
    a[thin] = np.floor((0.5 * (c.lo[q] + c.hi[q])[thin] - z0) / p).astype(int)
    b[thin] = a[thin] + 1
    a, b = np.clip(a, 0, nz), np.clip(b, 0, nz)
    d = np.zeros(((c.nu + step - 1) // step, (c.nv + step - 1) // step, nz + 1), np.int32)
    np.add.at(d, (i[q] // step, j[q] // step, a), 1)
    np.add.at(d, (i[q] // step, j[q] // step, b), -1)
    return np.cumsum(d, axis=2)[:, :, :nz] > 0


class _Space:
    """The room a lead has in the closed product: mm from each cell to the
    nearest body, each body taken out by its tolerance."""

    def __init__(self, r, width, plugs_):
        from .interior import Columns, _mesh_of
        self.r = r
        span = float(np.ptp([r.lo, r.hi], axis=0).max())
        step = max(1, int(width / 5 / r.h), int(round(span / 250 / r.h)))
        self.p, self.z0 = r.h * step, r.lo[2] - 2 * r.h
        self.nz = int(math.ceil((r.hi[2] - self.z0) / self.p)) + 2
        self.o = np.array([r.frame[2][0], r.frame[2][1], self.z0 + 0.5 * self.p])
        self.fill = lambda c: _cells(c, step, self.z0, self.nz)
        self.assumed = None
        if r.p.get("exterior") is not None:
            ext = _mesh_of(r.p["exterior"], r.base)
        else:
            import trimesh
            ext = trimesh.util.concatenate([b.mesh for b in r.parts]).convex_hull
            self.assumed = "no `exterior`, so inside is what a sheet stretched round the parts would hold"
        self.exterior = ext
        self.shell = self.inside = self.fill(Columns.of(ext, 2, r.frame))
        self.made = {b.id: _accuracy(r, b) for b in r.parts}
        self.tol = {i: float(b.d.get("tolerance", 0.2)) for i, b in r.comps.items()}
        self.body = {i: self.fill(_member(r, i, 2)) for i in [*self.made, *r.comps]}
        self.behind = self._behind()
        if self.behind is not None:
            self.inside = self.inside | self.behind
        self.plugs = {q.id: q for q in plugs_}

    def _behind(self):
        """Cells of a pocket in `exterior` that a part closes: a window is drawn as the hole its display goes in, and what
        is behind the display is inside. None when nothing stands in one."""
        from scipy import ndimage
        every = np.logical_or.reduce(list(self.body.values()))
        if (every & ~self.inside).sum() * self.p ** 3 < SLIT ** 3:
            return None
        n = int(math.ceil(SLIT / self.p)) + 1

        def shut(f):
            """What a ball of radius SLIT rolled over f from outside does not reach."""
            open_ = ndimage.distance_transform_edt(~np.pad(f, n)) * self.p > SLIT
            lab, _ = ndimage.label(open_)
            out = lab == lab[0, 0, 0]
            return (ndimage.distance_transform_edt(~out) * self.p > SLIT)[n:-n, n:-n, n:-n]
        got = shut(self.inside | every) & ~self.inside
        lab, k = ndimage.label(got)                         # a groove no part closes is left out
        keep = np.zeros(k + 1, bool)
        keep[np.unique(lab[got & ~shut(self.inside)])] = True
        return keep[lab] if keep.any() else None

    def cell(self, p):
        return np.rint((np.asarray(p, float) - self.o) / self.p).astype(int)

    def boxed(self, box):
        m = np.zeros(self.inside.shape, bool)
        a, b = (np.clip(self.cell(q), 0, np.array(m.shape) - 1) for q in box)
        m[a[0]:b[0] + 1, a[1]:b[1] + 1, a[2]:b[2] + 1] = True
        return m

    def room(self, skip=(), ends=(), shut=None, drawn=False):
        """Clearance (mm). `skip`: connectors the lead starts at; `ends`:
        [(point, way, own bodies, mm)], where it may lie on its own board;
        `shut`: cells it may not use; `drawn`: with no tolerance taken off."""
        from scipy import ndimage
        out = np.full(self.inside.shape, np.inf, np.float32)
        near = {}
        for i, f in self.body.items():
            if i not in skip:
                near.setdefault(0.0 if drawn else round(self.made.get(i, self.tol.get(i, 0.0)), 3), []).append(i)
        for t, ids in near.items():
            f = np.zeros(self.inside.shape, bool)
            for i in ids:
                g = self.body[i]
                for p, d, own, w in ends:
                    if i in own:                            # its first width from the plug, on the drawn board
                        q = np.array([p, p + d * w])
                        g = g & ~self.boxed(np.array([q.min(axis=0) - w, q.max(axis=0) + w]))
                f |= g
            if f.any():
                out = np.minimum(out, ndimage.distance_transform_edt(~f).astype(np.float32) * self.p - t)
        f = np.zeros(self.inside.shape, bool)
        for i, q in self.plugs.items():
            if i not in skip and q.out:
                f |= self.boxed(q.box)
        if shut is not None:
            f |= shut
        if f.any():
            out = np.minimum(out, ndimage.distance_transform_edt(~f).astype(np.float32) * self.p)
        skin = ndimage.distance_transform_edt(np.pad(self.inside, 1))[1:-1, 1:-1, 1:-1] * self.p
        return np.minimum(out, skin.astype(np.float32)) - 0.5 * self.p

    def beside(self, g, w):
        """Cells a lead of width w lies in when it touches `g`."""
        from scipy import ndimage
        f = np.zeros(self.inside.shape, bool)
        for i in self.r.members(g):
            f |= self.body[i]
        t = max([self.made.get(i, self.tol.get(i, 0.0)) for i in self.r.members(g)])
        return ndimage.distance_transform_edt(~f) * self.p <= 0.5 * w + t + 2.5 * self.p

    def way(self, room, w, R, a, b, leave=None):
        """Length of the shortest route found for width w and bend R, or
        None. a, b: (point, way out) or a mask of cells; b None with
        `leave`: any place that far from a."""
        ok = room >= 0.5 * w
        dims = np.array(ok.shape)
        m = max(1, int(math.ceil((ok.size / 2e6) ** (1 / 3))))
        at = self.cell(a[0]) if isinstance(a, tuple) else np.zeros(3, int)
        o = at % m
        G = (dims - 1 - o) // m + 1
        ax = [o[i] + np.arange(G[i]) * m for i in range(3)]
        sub = lambda f: f[np.ix_(*ax)]                       # noqa: E731
        head = lambda d, wide=0.86: [h for h in range(26) if _UNIT[h] @ d > wide]         # noqa: E731
        if isinstance(a, tuple):
            if (at < 0).any() or (at >= dims).any():
                return None
            ok[tuple(at)] = True
            c = (at - o) // m
            s = [int(np.ravel_multi_index(c, G)) * 26 + h for h in head(a[1], 0.99)]
        else:
            c = np.flatnonzero(sub(a & ok).ravel())
            s = (c[:, None] * 26 + np.arange(26)).ravel()
        P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3) * self.p + self.o
        goal = np.zeros(len(P), np.uint32)
        if b is None:
            goal[np.linalg.norm(P - a[0], axis=1) >= leave] = 2 ** 26 - 1
        elif isinstance(b, tuple):
            goal[np.linalg.norm(P - b[0], axis=1) <= 1.01 * m * self.p] = sum(1 << h for h in head(-b[1]))
            q = self.cell(b[0])
            if (q >= 0).all() and (q < dims).all():
                ok[tuple(slice(max(0, x - m), x + m + 1) for x in q)] |= room[tuple(slice(max(0, x - m), x + m + 1) for x in q)] > 0
        else:
            goal[sub(b & ok).ravel()] = 2 ** 26 - 1
        if not len(s) or not goal.any():
            return None
        mv = sorted(_moves(R, m * self.p, m), key=lambda x: x[0])
        first = np.r_[0, np.cumsum([len(x[4]) for x in mv])]
        d = _walk(ok, m, *(int(x) for x in o), np.asarray(s, np.int64), goal, np.array([x[0] for x in mv]),
                  np.array([x[1] for x in mv]), np.array([x[2] for x in mv]), np.array([x[3] for x in mv]), first,
                  np.concatenate([x[4] for x in mv]))
        return None if d < 0 else d

    def through(self, room, w, a, b):
        """Does a lead of width w that bends as sharply as it likes get there?"""
        from scipy import ndimage
        lab, _ = ndimage.label(room >= 0.5 * w)

        def at(q):
            if not isinstance(q, tuple):
                return set(np.unique(lab[q]))
            c = np.clip(self.cell(q[0]), 1, np.array(lab.shape) - 2)
            return set(np.unique(lab[tuple(slice(x - 1, x + 2) for x in c)]))
        return bool((at(a) & at(b)) - {0})

    def widest(self, room, w, a, b):
        lo, hi = 0.0, w
        while hi - lo > 0.05:
            x = 0.5 * (lo + hi)
            lo, hi = (x, hi) if self.through(room, x, a, b) else (lo, x)
        return lo

    def judged(self, room, w, R, a, b, leave=None):
        """("pass" | "unmeasured" | "fail", length)."""
        d = self.way(room, w, R, a, b, leave)
        if d is not None:
            return "pass", d
        if w < 2.5 * self.p:                                # thinner than what the grid may be out by: it cannot say
            return "unmeasured", None
        d = self.way(room, w - 2 * self.p, 0.85 * R, a, b, leave)
        return ("fail", None) if d is None else ("unmeasured", d)

    def settled(self, skip, ends, shut, w, R, a, b):
        """{verdict, length, spare or widest or bend}: on this grid where it has a cell to spare, else asked of the surfaces
        themselves (passage.py)."""
        from .passage import Close, Passage
        room, past = self.room(skip, ends), None
        if shut is not None:
            from scipy import ndimage
            past = ndimage.distance_transform_edt(~shut).astype(np.float32) * self.p
        q = Passage(self, a, b, skip, ends, shut, room=room, past=past)
        if past is not None:
            room = np.minimum(room, past - 0.5 * self.p)
        if q.shut(w):                                       # a proof costs less than a search that finds nothing
            return {"verdict": "fail", "widest": q.widest(w)}
        path = q.path
        at = [x if isinstance(x, tuple) else self.beside(x, w) for x in (a, b)]
        if not q.shut(w + self.p):
            d = self.way(room, w + self.p, R, *at)
            if d is not None:
                return {"verdict": "pass", "length": d, "spare": None}
        for far in (R + w, 2 * R + w):                      # beside the way that ran: a bend, then a turn about at its end
            c = Close(q, path, w, far)
            e = [x if isinstance(x, tuple) else c.beside(x, w) for x in (a, b)]
            d = c.way(c.clear, w, R, *e)
            if d is not None:
                return {"verdict": "pass", "length": d, "spare": c.spare(w, R, *e)}
        # room for it, and no such bend found: shut by the bend alone where this grid, or the first of the way at either end, shows it
        v, d = self.judged(room, w, R, *at)
        if v != "fail" and all(isinstance(x, tuple) for x in (a, b)):
            leave = min(2 * R + w, 0.9 * float(np.linalg.norm(a[0] - b[0])))      # it has to get this far off either end
            if any(self.clears(skip, ends, w, R, x, leave) == "fail" for x in (a, b)):
                v = "fail"
        return {"verdict": "fail"} if v == "fail" else {"verdict": "unmeasured", "length": d, "bend": True}

    def clears(self, skip, ends, w, R, a, leave):
        """Does a lead get `leave` mm off the plug at a? ("pass" | "unmeasured" | "fail"). Everything that near is looked at on a
        finer grid, so finding no way there is a fail."""
        from .passage import Close, Passage
        room = self.room(skip, ends)
        if self.way(room, w + self.p, R, a, None, leave) is not None:
            return "pass"
        ease, q = min(0.8 * w, self.p), Passage(self, a, a, skip, ends, room=room)
        near = min(leave, R + 2 * w)                        # the first of the way: what has to get out of it has to get here
        c = Close(q, self.cell(a[0])[None], w, near, ease, per=4)
        if w >= 2.5 * c.p and c.way(c.clear, w - 2 * c.p, 0.85 * R, a, None, near) is None:
            return "fail"
        c = Close(q, self.cell(a[0])[None], w, leave, ease, per=4) if near < leave else c
        if c.way(c.clear, w, R, a, None, leave) is not None:
            return "pass"
        return "fail" if w >= 2.5 * c.p and c.way(c.clear, w - 2 * c.p, 0.85 * R, a, None, leave) is None else "unmeasured"

    def swept(self, ends):
        """(cells the last printed part to close passes through, its name)."""
        from .waysin import _way_out
        if len(self.made) < 2 or ends & set(self.made):
            return None, None
        seq = order_of(self.r)
        x = seq[-1]
        ids = self.r.members(x)
        if len(seq) < 2 or not set(ids) & set(self.made) or set(ids) & ends:
            return None, None
        way = _way_out(self.r, x, seq[:-1])
        if not way or len(way) != 1 or not isinstance(way[0], str):
            return None, None
        k, s = _dir(way[0])
        f = np.zeros(self.inside.shape, bool)
        for i in ids:
            f |= self.body[i]
        f = f if s > 0 else np.flip(f, k)
        f = np.logical_or.accumulate(f, axis=k)
        return (f if s > 0 else np.flip(f, k)), x


def _least(cab):
    """(mm across, least bend) of a cable; a flat is read by its thin side,
    which is the only way it bends."""
    return 2 * cab.radius, cab.rmin_static


def _lead_ends(r, w, root, plugs_):
    """[(group, plug or None, port or None)] of a wire, None for an end that
    is no body of the product."""
    out = []
    for key in ("from", "to"):
        e = w.get(key)
        n = (e.get("component") or e.get("part") or e.get("body")) if isinstance(e, dict) else e
        port = None
        if isinstance(e, dict) and e.get("at") is not None and e.get("direction") is not None:
            from .wires import _vec
            port = (np.asarray(e["at"], float), _vec(e["direction"]))
        out.append((n, root.get(n), next((q for q in plugs_ if q.id == n), None), port))
    return out


def rows(r, wires):
    """The rows of `wiring`: each connector's plug, fingers and cable, then
    each lead. wires: [(id, from, to or None, mm across, assumed)]."""
    from .interior import _row
    root = {i: g for g, ids in r.groups.items() for i in ids}
    have, need = plugs(r)
    out = [_row(f"{i}: its plug", None, "unmeasured", f"what plugs into it is not known: {n}", part=i, fit="room",
                case="worst") for i, n in need]
    raw = {w.get("id") or f"wire-{n}": w for n, w in enumerate(r.p.get("wires") or [])}
    ends = {n: _lead_ends(r, w, root, have) for n, w in raw.items()}
    width = [w[3] for w in wires] + [_least(q.cable)[0] for q in have if q.cable]
    space = _Space(r, min(width), have) if width else None
    everything = [*(b.id for b in r.parts), *r.comps]
    for q in have:
        g, sc = root[q.id], _Scene(r, q)
        said = {"part": q.id, "fit": "room", "case": "worst", **({"assumed": q.said} if q.said else {})}
        hit = sc.hits(q.box, everything) if q.out else {}
        out.append(_row(f"{q.id}: its plug in place", None, "fail" if hit else "pass",
                        f"{_name(r, hit)} stands within the {q.out:g} mm its plug takes{sc.sizes(q.box, hit)}" if hit else
                        f"nothing stands within the {q.out:g} mm its plug takes",
                        **({"at": next(iter(hit.values()))} if hit else {}), fix="move what stands there", **said))
        if hit:
            continue
        far = [(o[1], raw[n].get("length")) for n, e in ends.items() if q.id in (e[0][0], e[1][0])
               for o in e if o[0] != q.id]
        row, ids = _outside(r, sc, q, everything) if q.outside else _on(r, sc, g, q, far)
        out.append({**row, **said})
        if ids is not None:
            out.append({**_worked(r, sc, g, q, ids, far), **said})
        if any(q.id in (e[0][0], e[1][0]) for e in ends.values()):
            continue                                        # its lead has a row of its own
        if q.cable is None:
            out.append(_row(f"{q.id}: its cable", None, "unmeasured", "how thick its cable is was not said (`cable` in `mates`)", **said))
            continue
        w, R = _least(q.cable)
        p, d = q.back()
        if q.outside:
            a, s = _dir(q.leaves)
            clear = (p[a] - (r.hi if s > 0 else r.lo)[a]) * s >= 0
            out.append(_row(f"{q.id}: its cable", None, "pass" if clear else "unmeasured", "it starts outside the product" if clear
                            else "it starts between the outer parts, and a route from there to the open is not read", **said))
            continue
        v = space.clears({q.id}, [(p, d, sc.own, w)], w, R, (p, d), 2 * R + w)
        out.append(_row(f"{q.id}: its cable bends away", R, v,
                        f"{w:.3g} mm of cable bent no tighter than {R:.3g} mm " + {
                            "pass": "gets clear of the plug", "fail": "does not get clear of the plug",
                            "unmeasured": "may or may not get clear of the plug: too close for the grid"}[v],
                        unit="mm of bend", at=[round(float(x), 1) for x in p], fix="more room behind the plug", **said))
    for name, a, b, w, assumed in wires:
        out.append(_lead(r, space, root, name, a, b, w, assumed, raw.get(name), ends.get(name)))
    return out


def _lead(r, space, root, name, a, b, w, assumed, raw, ends):
    from .interior import _row
    from .wires import cable
    ga = root.get(a)
    gb = [root[b]] if b in root else sorted(
        (g for g in r.groups if g != ga and not r.comps[g].d.get("external")),
        key=lambda g: -abs(sum(float(r.comps[i].mesh.volume) for i in r.groups[g])))[:1] if b is None else []
    said = {"part": a, "fit": "room", "case": "worst"}
    if ga is None or not gb:
        return _row(name, None, "info" if b is None else "unmeasured", f"no parts called {a} and {b or 'another'}", **said)
    if gb == [ga] and not (ends and all(e[2] is not None or e[3] is not None for e in ends)):
        return _row(name, None, "info", f"both ends are on {ga}", **said)           # which way it starts was not said
    gb = gb[0]
    # a wire's own rule; a pair or a bundle bends as one of its wires
    R = 3.0 * w
    if raw is None:
        R = _least(cable("awg28-pvc"))[1]
    elif raw.get("cable") is not None:
        R = _least(cable(raw["cable"]))[1]
    if raw is not None and raw.get("minBendRadius") is not None:
        R = float(raw["minBendRadius"])
    at, skip, free = [], set(), []
    for (n, g, plug, port), h in zip(ends or [(a, ga, None, None), (gb, gb, None, None)], (ga, gb)):
        if plug is not None:
            port = plug.back()
            skip.add(plug.id)
        if port is not None:
            free.append((port[0], port[1], set(r.groups[h]), w))
        at.append(port if port is not None else h)
    if at[1] is not None and not isinstance(at[0], tuple) and isinstance(at[1], tuple):
        at = at[::-1]
    shut, last = space.swept({i for g in (ga, gb) for i in r.members(g)})
    got = space.settled(skip, free, shut, w, R, *at)
    v, d = got["verdict"], got.get("length")
    thick = f"{w:.1f}" if w >= 0.5 else f"{w:.2g}"
    why = f"{thick} mm of wire bent no tighter than {R:.1f} mm "
    fix = "open a channel past what is between them"
    more = {"assumed": "; ".join(filter(None, (assumed, space.assumed)))} if assumed or space.assumed else {}
    if v == "pass":
        why += f"gets from {ga} to {gb} in about {d:.0f} mm"
        if got["spare"] is not None:
            more["margin"] = got["spare"]
            why += f", with {got['spare']:g} mm to spare" if got["spare"] < 0.3 else ""      # 0.3: as far as was asked
        L = (raw or {}).get("length")
        if L is not None and L < d:
            # headings 35 to 55 degrees apart make a route at most 1 / cos(27.4 degrees) = 1.13 too long
            v = "fail" if L < d / 1.13 else "unmeasured"
            why, fix = f"{ga} to {gb} takes about {d:.0f} mm of it and it is {L:g} long", "a longer lead, or a shorter way"
    elif v == "unmeasured":
        why += f"may or may not get from {ga} to {gb}: there is room for it, but no way with that bend was found"
    else:
        # which of the two it is: caught, or bent, or shut
        if shut is not None and space.settled(skip, free, None, w, R, *at)["verdict"] == "pass":
            why, fix = f"{why}gets from {ga} to {gb} only where {last} passes as it closes: it is caught", \
                f"lead it round {last}'s way in"
        elif "widest" not in got:
            why += f"does not get from {ga} to {gb}; only a tighter bend would"
        else:
            from .passage import Passage
            best, p = got["widest"], Passage(space, *at, skip, free, None, True)
            drawn = p.widest(2 * w) if p.shut(2 * w) else None
            why += f"does not get from {ga} to {gb}: " + (
                f"{best:.2f} is the widest that could at the worst sizes, " if best else "nothing a twentieth as wide could at the worst sizes, ") + (
                f"{drawn:.2f} as drawn" if drawn else "nor as drawn" if drawn == 0 and not best else f"{2 * w:.1f} or more as drawn"
                if drawn is None else "nothing as drawn")
            return _row(name, round(float(best), 3), "fail", why, limit={"min": round(w, 2)}, fix=fix, **said, **more)
    return _row(name, w, v, why, limit={"min": round(w, 2), "bend": round(R, 2)}, fix=fix, **said, **more)
