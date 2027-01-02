"""
Do the made parts of a product close, and does each snap engage (docs/FIT.md, `closes`)?

Read off the finished solids, whoever drew them. For every two made parts:

- overlap: the volume they share closed. None is meant to be there.
- entry: a lip, tongue or post between the other part's walls has room both
  ways across the way it goes in. The room is a chain (tolstack.py): both
  parts out by their process, printed walls grown into the gap.

For every part declared `held: "snap"`:

- catch: the part is moved along the way it comes off, and what it then shares
  with the others is the undercut, seen along that way. Its narrow width is
  how far a hook must bend. No undercut: the snap is not there.
- bends: one of the two bodies at each catch can give that much, with free
  space behind it and within the strain its material allows (snapfit.py).

A catch need not look like a hook: a bead round a cap, a lip bar, a wall that
spreads and a leg in a window are all found, since nothing but the shared volume is
looked for. Strain is read on quadratic tetrahedra. First on what lies within
8 and 16 mm of the catch, its cut faces held still, which is stiffer than the
part and so reads high; what fails that is read on both whole bodies giving
together (wallsnap.Give). A long catch is read in stretches, each giving its own way.

Limits, and where each is from. SAG: surfaces meshed to a 0.04 mm chord (the
makers' files here) that are drawn touching share up to 2/3 of it. How far a
snap may let the product open: the two parts' accuracies added, the most that
play is needed for. A gap or a catch that is gone in more than one product in
six fails, a rarer one warns (interiorfits.ONE_SD). A hook passes when it bends
past its undercut grown by both parts' accuracies (root sum square) within what
snapfit.py allows, which for a plastic is 60% of what it yields at (OF_YIELD);
it fails when the undercut as drawn takes it past yield, and warns between.

- hook roots: a hook breaks at the corner it bends about, which the strain above smooths over. Its radius is read off the
  solid, and the notch it leaves counts on top (snaproot.py), by the limits of `bends`.
- push: the hook rides up the slope the two solids have on the way in, and the
  arm that pushes has to beat its spring and the friction (`push`, `RUBS`).
  It passes where one arm at home does it with the most friction the material may
  have and the card's own stiffness (HOME), and fails where two arms and a lean do
  not with the least and the stiffness left at that strain (`secant`, LEAN);
  between, it warns. Past LEAN at the most only, on a plastic with no friction of
  its own, it is undecided. A case of several hooks may go on one end
  first, so all at once only warns. With no slope a straight push jams: a
  warning where a hand can bend the hook aside, else undecided (it may go on tilted).
- left bent: a hook that has not room to come all the way back is held strained
  for good (`held_limit`), and needs a material whose creep was measured.

Not read: a part turned as it closes, how the hook's own turn steepens its slope
(snapfit.ride has it), a modulus that falls with strain where the card gives no strain at yield
(the push then reads high), a catch over 5 mm away or wide, soft (rubber) parts. Two bodies' own share of the
bending is only solved whole; the quick look asks one of them to do it all.
Checked in tests/test_closing.py on boxes with closed-form gaps, and the strain
against snapfit.solve_cantilever's; no printed closure was measured.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

__all__ = ["catches", "closing_rows", "held_limit", "push", "ramp", "rubbing", "secant"]

SAG = 0.03
REACH = 5.0                # mm a part is moved to look for what stops it: a choice, past any snap here (0.3 to 1)
STEPS = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)
OF_YIELD = 0.6             # shells.snap_allowable: what is allowed over the strain at yield
STRETCH = 4.0              # a catch longer than this many widths, and than 6 mm, is read in stretches
_AXES = ("-x", "+x", "-y", "+y", "-z", "+z")


def _solid(mesh):
    """The mesh as a manifold, or None where it does not close."""
    import manifold3d as m3
    for merge in (False, True):
        if merge:
            mesh = mesh.copy()
            mesh.merge_vertices()
        k = m3.Manifold(m3.Mesh(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.uint32)))
        if k.status() == m3.Error.NoError and k.volume() > 0:
            return k
    return None


def _all(ks):
    import manifold3d as m3
    return m3.Manifold.batch_boolean(list(ks), m3.OpType.Add)


def _bits(k, least=1e-4):
    return [q for q in k.decompose() if q.volume() > least]


def _box(k):
    b = np.array(k.bounding_box(), float)
    return b[:3], b[3:]


def _deep(q) -> float:
    """Mean thickness of a thin piece."""
    return 2.0 * q.volume() / max(q.surface_area(), 1e-9)


def _way(d):
    k, s = "xyz".index(d[1]), 1.0 if d[0] == "+" else -1.0
    return k, s * np.eye(3)[k]


def _shadow(k, axis):
    """A solid seen along `axis`, as polygons over the next two axes."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    turn = np.zeros((3, 4))
    turn[0, (axis + 1) % 3] = turn[1, (axis + 2) % 3] = turn[2, axis] = 1.0
    rings = [Polygon(p) for p in k.transform(turn).project().to_polygons() if len(p) > 2]
    out = Polygon()
    for p in sorted(rings, key=lambda p: -p.area):
        out = out.symmetric_difference(p.buffer(0))
    return [p for p in getattr(unary_union(out), "geoms", [out]) if p.area > 0.005]


def _wide(poly) -> float:
    """The narrow width of a strip, bent or closed on itself: w of a w x L one from its area and outline. A circle put in it
    reads a corner's diagonal instead, and is used for what is no such strip."""
    import shapely
    circle = 2.0 * float(shapely.maximum_inscribed_circle(poly).length)
    half, a = 0.5 * poly.length, poly.area
    if not len(poly.interiors) and a > 0.45 * poly.minimum_rotated_rectangle.area:
        return circle
    strip = a / half if len(poly.interiors) else 0.5 * (half - math.sqrt(max(half * half - 4.0 * a, 0.0)))
    return min(circle, strip)


def _stops(X, O, d) -> dict | None:
    """What is in the way of X going `d`: {gap: how far it goes first, solid:
    the shared volume where it stops, polys, wide}. None: nothing is."""
    k, v = _way(d)
    wide, first = 0.0, None
    for s in STEPS:
        ps = _shadow(X.translate(tuple(s * v)) ^ O, k)
        # a hair along a face that slides past another is not a stop
        ps = [p for p in ps if _wide(p) > SAG]
        if ps and first is None:
            first = s
        wide = max([wide] + [_wide(p) for p in ps])
    return None if first is None else {"way": d, "first": first, "wide": wide}


def _off(X, O) -> dict:
    """The way X comes off: the one with least across it, {way, first, wide}. Of ways no further apart than the mesh reads,
    the one it is stopped in soonest: a lid's teeth stood 0.64 mm under their straps lifted and 0.63 beside them slid."""
    ways = [_stops(X, O, d) or {"way": d, "first": math.inf, "wide": 0.0} for d in ("+z", "-z", "-x", "+x", "-y", "+y")]
    least = min(q["wide"] for q in ways)
    if least <= SAG:                                     # (free that way, not caught)
        return min(ways, key=lambda q: q["wide"])
    return min((q for q in ways if q["wide"] <= least + SAG), key=lambda q: q["first"])


def catches(X, O, d, first=None) -> list[dict]:
    """Each place X catches on O as it comes off along `d`: {at (closed, on
    X), undercut, gap, u (the way X's side must bend to pass), length, solid (moved back)}."""
    from shapely.geometry import Point
    k, v = _way(d)
    a, b = (k + 1) % 3, (k + 2) % 3
    seen = []
    for s in STEPS:
        if first is not None and s < first:
            continue
        I = X.translate(tuple(s * v)) ^ O
        for q in _bits(I):
            for p in _shadow(q, k):
                w = _wide(p)
                if w <= SAG:
                    continue
                old = next((c for c in seen if c["poly"].intersects(p)), None)
                if old is None:
                    old = {"poly": p, "wide": w, "gap": max(s - float(np.ptp(np.array(_box(q))[:, k])), 0.0), "s": s, "solid": q}
                    seen.append(old)
                elif w > old["wide"] * 1.02:                 # it deepens as a sloping hook comes up under its ledge
                    old.update(poly=p, wide=w, s=s, solid=q)
    out = []
    for n, c in enumerate(seen):
        for poly in _stretches(c["poly"], c["wide"]):
            piece = _over(c["solid"], poly, k) if poly is not c["poly"] else c["solid"]
            r = poly.minimum_rotated_rectangle
            xy = np.array(r.exterior.coords)[:4]
            e = [xy[1] - xy[0], xy[2] - xy[1]]
            e.sort(key=lambda q: np.hypot(*q))
            n2, L = e[0] / np.hypot(*e[0]), float(np.hypot(*e[1]))
            m = poly.representative_point() if not poly.contains(Point(poly.centroid)) else poly.centroid
            u = np.zeros(3)
            u[a], u[b] = n2
            lo, hi = _box(piece)
            at = np.zeros(3)
            at[a], at[b], at[k] = m.x, m.y, 0.5 * (lo[k] + hi[k])
            # what they share, moved its own width: out of the ledge the way that clears it, further in the other
            left = [(piece.translate(tuple((c["wide"] + 0.02) * way)) ^ O).volume() for way in (u, -u)]
            u = u if left[0] <= left[1] else -u
            out.append({"at": at - c["s"] * v, "undercut": c["wide"], "gap": c["gap"], "u": u, "length": L, "way": d,
                        "tall": float(hi[k] - lo[k]), "solid": piece.translate(tuple(-c["s"] * v)),
                        "ledge": at, "ledgeSolid": piece, "of": n})
    return out


def _over(q, poly, axis):
    """The part of `q` over `poly`."""
    import manifold3d as m3
    lo, hi = _box(q)
    prism = m3.Manifold.extrude(m3.CrossSection([np.array(poly.buffer(1e-3).exterior.coords)[:-1]], m3.FillRule.NonZero),
                                float(hi[axis] - lo[axis]) + 2.0)
    back = np.zeros((3, 4))
    back[(axis + 1) % 3, 0] = back[(axis + 2) % 3, 1] = back[axis, 2] = 1.0
    back[axis, 3] = lo[axis] - 1.0
    r = q ^ prism.transform(back)
    return r if r.volume() > 0 else q


def _stretches(poly, wide):
    """A long or bent catch in stretches each about straight."""
    import shapely
    size = max(STRETCH * wide, 6.0)
    lo, hi = np.array(poly.bounds[:2]), np.array(poly.bounds[2:])
    r = poly.minimum_rotated_rectangle
    e = np.array(r.exterior.coords)
    sides = sorted(np.hypot(*(e[1:3] - e[:2]).T))
    if sides[1] <= size and sides[0] <= 2.0 * wide:
        return [poly]
    n = [max(int(math.ceil(q / size)), 1) for q in hi - lo]
    out = []
    for i, j in itertools.product(range(n[0]), range(n[1])):
        c = lo + (hi - lo) * [i / n[0], j / n[1]]
        cell = shapely.box(*c, *(c + (hi - lo) / n))
        g = poly.intersection(cell)
        out += [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area > 0.5 * wide ** 2]
    return out or [poly]


def _block(at, u, long, tall, deep, v):
    """A box about `at`: `deep` each way along u, `long` across it, `tall` along v."""
    import manifold3d as m3
    t = np.zeros((3, 4))
    t[:, 0], t[:, 1], t[:, 2], t[:, 3] = u, np.cross(v, u), v, at
    return m3.Manifold.cube((2.0 * deep, long, tall), True).transform(t)


# --- between two parts ------------------------------------------------------

def _play(X, O, d, skip) -> tuple:
    """(mm X goes along `d` before it meets O, inf past REACH; where along it
    they meet). `skip`: solids that bend, whose touch does not count."""
    k, v = _way(d)

    def meets(s):
        """(how deep it stands in O by then, where)."""
        worst = 0.0, None
        for q in _bits(X.translate(tuple(s * v)) ^ O):
            seen = sum(p.area for p in _shadow(q, k))
            deep = q.volume() / seen if seen else 0.0
            # a skin two faces share as they slide past one another is long that way and thin all the same
            if deep > worst[0] and _deep(q) > min(SAG, 0.5 * s) and not any(q.min_gap(z, 1.0) < 0.9 for z in skip):
                worst = deep, float(_box(q)[0][k] + _box(q)[1][k]) / 2
        return worst
    hi = next((s for s in STEPS if meets(s)[1] is not None), None)
    if hi is None:
        return math.inf, None
    lo = STEPS[STEPS.index(hi) - 1] if hi > STEPS[0] else 0.0
    for _ in range(5):
        m = 0.5 * (lo + hi)
        lo, hi = (lo, m) if meets(m)[1] is not None else (m, hi)
    deep, at = meets(hi)
    return max(hi - deep, 0.0), at


def _goes(r, x, o, X, O, d, bend) -> tuple:
    """`_play` of one made part in another, read once: madeclearance.py asks for the same ones."""
    got = r.__dict__.setdefault("_going", {})
    if (x.id, o.id, d) not in got:
        got[x.id, o.id, d] = _play(X, O, d, bend)
    return got[x.id, o.id, d]


def _link(r, b, size, axis, round_it):
    """(accuracy, where from, chain link) of one part across `axis`. Only the part `round_it` closes on the
    other by its process's hole bias: that is measured on holes, and nothing is published for an outside."""
    from .interiorfits import _closes, _shut, _wall
    a, why = _wall(r, b)
    return a, why, None if a is None else {"id": b, "nominal": 0.0, "source": why,
                                           "tol": _shut(a, _closes(r, b, size, gap=axis) if round_it else 0.0)}


_WORD = {"holds": "pass", "tight": "warn", "fails": "fail"}


def _pulled(r, x, o) -> set:
    """The axes a screw between the two draws them together along."""
    from .fastened import fastenings
    f = fastenings(r)
    return {int(np.argmax(np.abs(s["_a"]))) for b in (x, o) for s in (f.get(b.id) or {}).get("screws", ())
            if s["verdict"] != "fail" and {x.id, o.id} & {s.get("from"), s.get("into")}}


def _pair(r, x, o, X, O, bend) -> list[dict]:
    """Rows of two made parts: overlap, and the room across the way x goes in."""
    from .interior import _row
    from .interiorfits import _row as _judge
    from .interiorstandard import SOFT
    rows, more = [], {"fit": "closes", "part": x.id, "with": o.id}
    bits = [(_deep(q), q) for q in _bits(X ^ O)]
    # faces drawn touching leave a sheet on the piece that halves its mean: 2 microns apart, it is gone
    bits += [(_deep(q), q) for d in _AXES if bits for q in _bits(X.translate(tuple(0.002 * _way(d)[1])) ^ O)]
    bits.sort(key=lambda q: -q[0])
    worst = bits[0][0] if bits else 0.0
    soft = [b.id for b in (x, o) if (_stiff(b) or math.inf) < SOFT]
    v0 = v = "pass" if worst <= SAG else "unmeasured" if soft else "fail"
    lo, hi = _box(bits[0][1]) if bits else (np.zeros(3),) * 2
    rows.append(_row(f"{x.id} in {o.id}", worst, v,
                     "they share no volume closed" if v == "pass" else
                     f"{soft[0]} is soft and drawn {worst:.2f} mm into the other; whether it squeezes that far is not read" if soft else
                     f"drawn {worst:.2f} mm into each other over {float(np.max(hi - lo)):.1f} mm: they do not close",
                     limit={"max": SAG}, at=(0.5 * (lo + hi)).round(2).tolist() if v == "fail" else None,
                     fix=f"cut {o.id} back round {x.id} by what their processes need", case="drawn", **more))
    off = _off(X, O)
    span = np.minimum(_box(X)[1], _box(O)[1]) - np.maximum(_box(X)[0], _box(O)[0])
    for k in range(3):
        if k == "xyz".index(off["way"][1]):
            continue
        ends, at = zip(*(_goes(r, x, o, X, O, s + "xyz"[k], bend) for s in "-+"))
        if not all(map(math.isfinite, ends)):
            continue
        name = f"{x.id} in {o.id} along {'xyz'[k]}"
        links, bad = [], None
        for b in (x, o):
            a, why, link = _link(r, b.id, float(span[k]), k, (b is x) == (at[1] < at[0]))
            bad = bad or (f"{b.id}: {why}; give `accuracy` (+- mm)" if a is None else None)
            links.append(link)
        if bad:
            rows.append(_row(name, None, "unmeasured", bad, case="worst", along="xyz"[k], **more))
            continue
        links[0]["nominal"] = sum(ends)
        q = _judge(name, "entry", links)
        v = _WORD[q["verdict"]]
        if v == "fail" and sum(ends) <= SAG and worst <= SAG and k in _pulled(r, x, o):
            v = "warn"                                          # drawn touching both ways, and a screw pulls it tight along there
        rows.append(_row(name, sum(ends), v, f"{sum(ends):.2f} mm of room in all, " + (
            f"{q['left']:.2f} at worst" if v == "pass" else f"{_few(q['short'])} of pairs jam ({'; '.join(dict.fromkeys(z['source'] for z in links))})"),
            limit={"min": round(sum(ends) + q["add"], 3)}, fix=f"{q['add']:.2f} mm more room between them", case="worst", along="xyz"[k], share=q["short"], **more))
    if len(rows) == 1 and v0 == "pass":
        rows.append(_row(f"{x.id} in {o.id}, entry", None, "pass", f"nothing of one has the other within {REACH:g} mm both ways across: no lip to jam",
                         case="worst", **more))
    return rows


def _few(x) -> str:
    return f"{100 * x:.0f}%" if x >= 0.01 else "under 1%"


def _stiff(b):
    from .materials import material_from_spec
    m = b.d.get("material")
    try:
        return float(material_from_spec(m).E)
    except Exception:  # noqa: BLE001  (a name with no card)
        return None


# --- a snap -----------------------------------------------------------------

class _Side:
    """One body at one catch: how far it can go, and what that strains."""

    def __init__(self, r, bid, solid, rest, c, sign):
        # the part that comes off meets the other where it has come to by then
        c = c if sign > 0 else {**c, "at": c["ledge"], "solid": c["ledgeSolid"]}
        self.r, self.id, self.solid, self.rest, self.c = r, bid, solid, rest, c
        self.m = sign * c["u"]                                  # the way it has to bend
        self.d = next(b for b in r.parts if b.id == bid)

    def head(self):
        """What stands at the catch, wall or hook, and its thickness the way it bends."""
        c, k = self.c, "xyz".index(self.c["way"][1])
        q = self.solid ^ _block(c["at"], self.m, max(0.8 * c["length"], 0.2), max(0.8 * c["tall"], 0.1), 12.0, np.eye(3)[k])
        near = [(p.min_gap(c["solid"], 2.0), p) for p in _bits(q)]
        if not near:
            return None, 0.0, None
        p = min(near, key=lambda z: z[0])[1]
        flat = _way_width(p, self.m)
        return p, max(flat - self.c["undercut"], 0.2), [z for _, z in near if z is not p]

    def room(self, p, own, by) -> float:
        """mm the head goes its way before something stands on it, up to `by`."""
        def hits(s):
            q = p.translate(tuple(s * self.m))
            return any(_deep(z) > min(SAG, 0.5 * s) for o in [self.rest, *own] if o is not None for z in _bits(q ^ o))
        if not hits(by):
            return by
        lo, hi = 0.0, by
        for _ in range(6):
            m = 0.5 * (lo + hi)
            lo, hi = (lo, m) if hits(m) else (m, hi)
        return lo

    def returns(self, by) -> tuple:
        """(mm the head is drawn into what stands before it, mm it has to come back by before it meets that, up to `by`)."""
        p = self.head()[0]
        if p is None or self.rest is None:
            return 0.0, by

        def into(s):
            return any(_deep(z) > SAG for z in _bits(p.translate(tuple(s * self.m)) ^ self.rest))
        if into(0.0):
            lo, hi = 0.0, by
            for _ in range(6):
                m = 0.5 * (lo + hi)
                lo, hi = (m, hi) if into(m) else (lo, m)
            return hi + SAG, 0.0
        back = object.__new__(_Side)
        back.solid, back.rest, back.m = self.solid, self.rest, -self.m
        return 0.0, back.room(p, [], by)

    def allow(self):
        from .snapfit import allowable_strain
        pr, mat = self.d.d.get("process"), self.d.d.get("material")
        pr = pr.get("type") if isinstance(pr, dict) else pr
        one, two = (allowable_strain(mat, pr, across_layers=q)["strain"] for q in (False, True))
        return one, two if self.d.d.get("build") is not None or pr == "fdm" else one

    def layers(self):
        b = self.d.d.get("build")
        if isinstance(b, str):
            return _way(b)[1]
        return np.asarray(b, float) / np.linalg.norm(b) if b is not None else np.eye(3)["xyz".index(self.c["way"][1])]

    def strain(self, thick, by, reach) -> tuple | None:
        """(strain, across the layers) `by` mm at the catch gives, what is
        `reach` mm away held still; None where no mesh of it can be made."""
        got = self.bent(thick, by, reach)
        return None if got is None else got[:2]

    def bent(self, thick, by, reach) -> tuple | None:
        """`strain`, and the N per mm and MPa of modulus the catch pushes back with."""
        from . import crosscheck as cc
        from .shapes import trimesh_from_manifold
        c = self.c
        if thick > 0.5 * reach:
            return None                                         # the cut would hold the hook by its own back
        q = self.solid ^ _block(c["at"], np.eye(3)[0], 2 * reach, 2 * reach, reach, np.eye(3)[2])
        near = [(p.min_gap(c["solid"], 2.0), p) for p in _bits(q)]
        if not near:
            return None
        q = min(near, key=lambda z: z[0])[1]
        size = max(min(max(0.45 * thick, 0.2), 1.0), _finest(q))
        if size > 0.8 * thick:
            return None
        for _ in range(3):
            pts, tets = cc._tet_mesh(trimesh_from_manifold(q), size)
            if np.abs(np.linalg.det(pts[tets[:, 1:]] - pts[tets[:, :1]])).sum() / 6.0 > 0.95 * q.volume():
                break
            size *= 0.75
        else:
            return None
        X, conn, edges = cc._p2_mesh(pts, tets)
        lo, hi = _box(self.solid)
        held = np.zeros(len(X), bool)
        for k in range(3):
            for s, end in ((-1, lo[k]), (1, hi[k])):
                cut = c["at"][k] + s * reach
                if (cut - end) * s < -SAG:                      # the cut is inside the body
                    held |= (X[:, k] - cut) * s > -1e-3
        if not held.any():
            return None                                         # the whole body: nothing to hold it by
        skin = np.unique(cc._boundary_faces(tets))
        patch = skin[_patch(X[skin], c, self.m, size)]
        patch = patch[~held[patch]]
        if not len(patch):
            return None
        f = np.zeros((len(X), 3))
        f[patch] = self.m / len(patch)
        nu = 0.38
        solver = cc._solver(X, conn, 1.0, nu, np.repeat(held, 3), None, len(pts), edges)
        try:
            u = np.asarray(solver.solve([("", f, None)])[0]).reshape(-1, 3)
        finally:
            solver.close()
        go = float((u[patch] @ self.m).mean())
        if go <= 0:
            return None
        rad = min(max(0.25 * thick, 0.5 * size), 0.5 * thick)
        s = cc._averaged_stress(X, conn, [u * (by / go)], 1.0, nu, len(pts), rad)[0] / _face(rad, thick)
        T = s[:, [0, 3, 5, 3, 1, 4, 5, 4, 2]].reshape(-1, 3, 3)
        # the pushed face itself is pressed, not bent
        far = np.linalg.norm(pts - c["at"], axis=1) > 0.5 * thick + c["undercut"]
        n = self.layers()
        return (float(np.linalg.eigvalsh(T[far])[:, 2].max(initial=0.0)),
                float(np.einsum("i,kij,j->k", n, T[far], n).max(initial=0.0)), 1.0 / go)


def _face(rad, thick) -> float:
    """What a ball of radius `rad` reads of the strain at the face of a bent wall: what is allowed is the face's own."""
    return 1.0 - 0.75 * rad / thick


def _finest(solid) -> float:
    """The smallest tetrahedra a body is solved with, mm: about 100,000 of them, six to a cube."""
    return (6.0 * solid.volume() / 1e5) ** (1 / 3)


def _way_width(p, m) -> float:
    q = np.asarray(p.to_mesh().vert_properties)[:, :3] @ m
    return float(np.ptp(q))


def _patch(P, c, m, size):
    """The nodes a catch pushes at: over its own box, the face it meets first."""
    v = _way(c["way"])[1]
    d = P - c["at"]
    k = np.flatnonzero((np.abs(d @ np.cross(v, m)) <= 0.5 * c["length"] + 0.5 * size) & (np.abs(d @ v) <= 0.5 * c["tall"] + 0.6 * size)
                       & (np.abs(d @ m) <= c["undercut"] + size))
    if not len(k):
        return k
    s = d[k] @ m
    return k[s < s.min() + 0.5 * size]


def _whole(sides, teeth, by) -> dict | None:
    """Both bodies whole, every catch passed at once: {body: (strain, across the layers)}."""
    from .wallsnap import Give
    out, A = [], []
    v = _way(teeth[0]["way"])[1]
    near = 0.5 * min(c["length"] for c in teeth)                     # nodes enough under the shortest catch, whatever stands behind it
    for S, thick in sides:
        try:
            g = Give(S.solid, S.layers(), thick, _stiff(S.d) or 2000.0, 0.38, max(min(0.6 * thick, near), _finest(S.solid)))
        except Exception:  # noqa: BLE001  (a wall too thin to mesh: undecided, said so by the caller)
            for o, _ in out:
                o.close()
            return None
        sign = 1.0 if S.m @ S.c["u"] > 0 else -1.0
        n = [(c["at" if sign > 0 else "ledge"], -sign * c["u"], c["length"], max(c["tall"], g.size)) for c in teeth]
        g.n = v                                                    # the teeth stand along the way off
        a = g.spread(n)
        g.n = S.layers()
        if a is None:
            for o, _ in out + [(g, n)]:
                o.close()
            return None
        out.append((g, n))
        A.append(a)
    f = np.linalg.solve(sum(A), np.asarray(by, float))
    for g in _hooks(teeth):                                         # N per mm of one hook passed with the others off theirs
        i = [next(n for n, c in enumerate(teeth) if c is z) for z in g[1:] or g]
        one = np.linalg.solve(sum(A)[np.ix_(i, i)], np.asarray(by, float)[i])
        for n in i:
            teeth[n]["first"] = max(float(one.sum()), 0.0) / max(by[j] for j in i)
    res = {}
    for c, q, y in zip(teeth, f, by):
        c["whole"] = max(float(q), 0.0) / y                         # N per mm, every catch passed at once and both parts giving
    for (S, _), (g, _) in zip(sides, out):
        q = _ridden(g, f)
        res[S.id] = q
        g.close()
    return res


def _ridden(g, f):
    u = sum(a * q for a, q in zip(f, g.opened))
    rad = min(max(0.25 * g.t, g._cc._RESOLVED * g.size), 0.5 * g.t)
    s = g._cc._averaged_stress(g.nodes, g.conn, [u], g.E, g.nu, g.nv, rad)[0] / _face(rad, g.t)
    T = s[:, [0, 3, 5, 3, 1, 4, 5, 4, 2]].reshape(-1, 3, 3)
    return float(np.linalg.eigvalsh(T)[:, 2].max()) / g.E, float(np.einsum("i,kij,j->k", g.n, T, g.n).max()) / g.E


def _snap(r, x, solids, comps) -> list[dict]:
    """Rows of one part declared a snap."""
    from .interior import _row
    from .interiorfits import _row as _judge
    from .interiorfits import _wall
    others = [b for b in r.parts if b.id != x.id]
    X, O = solids[x.id], _all(solids[b.id] for b in others)
    more = {"fit": "closes", "part": x.id}
    off = _off(X, O)
    if off["wide"] <= SAG:
        return [_row(f"{x.id}: snap", 0, "fail", f"declared a snap, and nothing catches it: it comes off {off['way']} free",
                     unit="catches", limit={"min": 1}, fix="a hook or a bead, and the undercut it sits under", case="worst", **more)], []
    if off["wide"] >= REACH:
        return [_row(f"{x.id}: snap", None, "unmeasured", f"what stops it is over {REACH:g} mm wide every way: no hook can be told "
                     "from the solid; give `held.hooks`", unit="catches", case="drawn", **more)], []
    cs = catches(X, O, off["way"], off["first"])
    if not cs:
        return [_row(f"{x.id}: snap", None, "unmeasured", "what stops it is no one hook or edge; give `held.hooks`", unit="catches",
                     case="drawn", **more)], []
    rows = _said(x, cs, more)
    # the parts' own faces
    acc, bad = {}, None
    for b in r.parts:
        a, why = _wall(r, b.id)
        acc[b.id] = a
        bad = bad or (f"{b.id}: {why}; give `accuracy` (+- mm)" if a is None else None)
    for c in cs:
        c["on"] = min(others, key=lambda b: solids[b.id].min_gap(c["solid"], 3.0)).id
    deep, loose = min(cs, key=lambda c: c["undercut"]), max(cs, key=lambda c: c["gap"])
    name = f"{x.id}: catch"
    if bad:
        rows.append(_row(name, deep["undercut"], "unmeasured", bad, case="worst", **more))
    else:
        links = [{"id": f"{x.id}'s hook", "nominal": deep["undercut"], "tol": acc[x.id], "source": x.id}, {"id": f"{deep['on']}'s undercut", "nominal": 0.0, "tol": acc[deep["on"]], "source": deep["on"]}]
        q = _judge(name, "catch", links)
        v = _WORD[q["verdict"]]
        most = acc[x.id] + acc[loose["on"]]
        rows.append(_row(name, deep["undercut"], v, f"{len(cs)} catches, the least {deep['undercut']:.2f} mm deep" + (
            "" if v == "pass" else f": nothing is left of it in {_few(q['short'])} of pairs"),
            limit={"min": round(deep["undercut"] + q["add"], 3)}, at=deep["at"].round(2).tolist(),
            fix=f"{q['add']:.2f} mm more undercut", case="worst", share=q["short"], **more))
        g = loose["gap"]
        rows.append(_row(f"{x.id}: play", g, "pass" if g <= most else "fail", f"it lifts {g:.2f} mm before the last hook catches",
                         limit={"max": round(most, 3)}, at=loose["at"].round(2).tolist(),
                         fix=f"move the hook or its undercut {g:.2f} mm", case="worst", **more))
    if all(q["verdict"] != "fail" for q in rows):                   # a hook that reaches nothing has nothing to pass
        rows.append(_bends(r, x, cs, solids, comps, acc, more))
        bends = rows[-1]["verdict"]
        rows += _roots(x, cs, more)
        if bends in ("pass", "warn"):                               # one that cannot be passed has no push to ask about
            rows += _push_rows(r, x, cs, solids, acc, more) + [_left_bent(r, x, cs, solids, acc, more)]
    return rows, cs


def _said(x, cs, more):
    """A row for each hook the product file gives, at its place."""
    from .interior import _row
    h = x.d.get("held")
    rows = []
    for n, q in enumerate((h.get("hooks") if isinstance(h, dict) else None) or []):
        far = min(max(float(np.linalg.norm(c["at"] - q["at"])) - 0.5 * c["length"], 0.0) for c in cs)
        near = 1.0 + float(q.get("undercut") or 0.0)
        rows.append(_row(f"{x.id}: hook {n + 1}", far, "pass" if far <= near else "fail",
                         "it catches where it is said to be" if far <= near else f"said to be here, and the nearest catch is {far:.1f} mm away",
                         limit={"max": near}, at=list(map(float, q["at"])), fix="draw the hook or its undercut", case="drawn", **more))
    return rows


def _bends(r, x, cs, solids, comps, acc, more) -> dict:
    """Can each catch be passed, at the undercut as made? By the part or by what it snaps to."""
    from .interior import _row
    name, seen, left = f"{x.id}: bends", {}, []
    extra = {o: math.hypot(acc[x.id], acc[o]) if acc[x.id] is not None and acc[o] is not None else 0.0 for o in {c["on"] for c in cs}}
    case = "worst" if all(extra.values()) else "drawn"
    for c in cs:
        c["most"], c["tried"], c["by"] = c["undercut"] + extra[c["on"]], [], None
        for bid, sign in ((x.id, 1.0), (c["on"], -1.0)):
            S = _Side(r, bid, solids[bid], _all([solids[b.id] for b in r.parts if b.id != bid] + comps), c, sign)
            p, thick, own = S.head()
            if p is None:
                continue
            q = {"side": S, "thick": thick, "room": S.room(p, own, c["most"]), "strain": None, "use": math.inf, "allow": S.allow()}
            c["tried"].append(q)
            if q["room"] < c["undercut"] - SAG:
                continue
            for reach in () if left else (8.0, 16.0):             # one that needs the whole parts solved gets them all solved
                if q["use"] > 4 and reach > 8.0 and q["strain"]:
                    break                                           # too far off for a wider look to save the whole one
                key = (bid, *(round(z, 1) for z in (c["undercut"], c["tall"], thick)), round(c["length"]), reach)
                if key not in seen:
                    seen[key] = S.bent(thick, c["undercut"], reach)
                if seen[key] is None:
                    continue
                q["strain"], q["spring"] = seen[key][:2], seen[key][2]
                q["use"] = max(z / a for z, a in zip(q["strain"], q["allow"])) * c["most"] / c["undercut"]
                if q["use"] <= 1:
                    break
            if q["use"] <= 1:
                c["by"] = q
                break
        if c["by"] is None:
            left.append(c)

    def said(q, c, e, both=""):
        return (f"passing {c['undercut']:.2f} mm ({c['most']:.2f} at worst) strains {q['side'].id} {100 * e[0]:.1f}% of {100 * q['allow'][0]:.1f}% "
                f"allowed, {100 * e[1]:.1f}% of {100 * q['allow'][1]:.1f}% across layers{both}")

    def tight(q, c):
        return q["room"] < c["most"] - SAG
    if not left:
        c = max(cs, key=lambda c: (tight(c["by"], c), c["by"]["use"]))
        q = c["by"]
        return _row(name, 100 * max(q["strain"]), "warn" if tight(q, c) else "pass", said(q, c, q["strain"]) + (
            f"; it has {q['room']:.2f} mm behind it" if tight(q, c) else ""), unit="%", limit={"max": round(100 * q["allow"][0], 2)},
            fix="clear the space behind the hook", case=case, gives=min(q["room"], c["most"] / q["use"]) if tight(q, c) else c["most"] / q["use"],
            needs=c["most"], **more)
    c = left[0]
    at, free = c["at"].round(2).tolist(), [q for q in c["tried"] if q["room"] >= c["undercut"] - SAG]
    if not c["tried"]:
        return _row(name, None, "unmeasured", "no wall or hook found at the catch; give `held.hooks`", at=at, case="drawn", **more)
    if not free:
        q = max(c["tried"], key=lambda q: q["room"])
        return _row(name, q["room"], "fail", f"no room to bend: {q['side'].id} has {q['room']:.2f} mm behind it and has to go {c['undercut']:.2f}",
                    limit={"min": round(c["most"], 3)}, at=at, fix="clear the space behind the hook", case=case, **more)
    q = min(free, key=lambda q: q["use"])
    got = _whole([(z["side"], z["thick"]) for z in free], cs, [z["undercut"] for z in cs]) if len(extra) == 1 else None
    if got is None and q["strain"] is None:
        return _row(name, None, "unmeasured", "neither the hook nor the whole parts could be meshed", at=at, case="drawn", **more)
    both = ", with nothing round it giving"
    if got is not None:                                        # both have to stand it
        for z in free:
            z["strain"] = got[z["side"].id]
            z["use"] = max(e / a for e, a in zip(z["strain"], z["allow"])) * c["most"] / c["undercut"]
        q, both = max(free, key=lambda z: z["use"]), ", both parts giving"
        # the worst of the whole solve, for a hook not asked alone. A part with no room behind this catch was held still in that solve
        # and has no strain in it, though it may be the one that bends at another (a dev board case's base)
        for z in (z for e in cs for z in e["tried"] if z["strain"] is None and z["side"].id in got):
            z["strain"] = got[z["side"].id]
            z["use"] = max(e / a for e, a in zip(z["strain"], z["allow"]))
        for e in cs:                                            # `_roots` asks of the one that does the bending
            e["gives"] = max((z for z in e["tried"] if z["strain"]), key=lambda z: z["use"], default=None)
    drawn = q["use"] * c["undercut"] / c["most"]
    v = "pass" if q["use"] <= 1 else "warn" if drawn <= 1 / OF_YIELD else "fail" if got is not None else "unmeasured"
    dumb = next((e for e in left if not any(z["strain"] is not None and z["room"] >= e["undercut"] - SAG for z in e["tried"])), None)
    if got is not None and v in ("pass", "warn") and dumb is not None:
        return _row(name, None, "unmeasured", f"{said(q, c, q['strain'], both)}; the catch at {dumb['at'].round(1).tolist()} was not read: "
                    "only a part held still here could bend there", at=dumb["at"].round(2).tolist(), case=case, **more)
    return _row(name, 100 * max(q["strain"]), v, said(q, c, q["strain"], both), unit="%", limit={"max": round(100 * q["allow"][0], 2)},
                at=at, fix="a longer or thinner hook, or less undercut", case=case, gives=c["most"] / q["use"], needs=c["most"], **more)


# --- the push, and what stays bent ------------------------------------------

# Bayer, Snap-Fit Joints for Plastics, table 3: a plastic on steel, and the factor on itself (1 where it gives none). "Friction
# between two different plastic materials gives values equal to or slightly below those shown."
RUBS = {"pp": (0.25, 0.30, 1.5), "pa12": (0.30, 0.40, 1.5), "pa11": (0.30, 0.40, 1.5), "pc": (0.45, 0.55, 1.2), "abs": (0.50, 0.65, 1.2)}
ANY = (0.20, 0.78)         # a rigid plastic the table does not have (PLA, PETG): its least, POM or rigid PE, to its most, ABS on itself
# What one arm presses down with, N, seated (EN 1005-3:2002+A1:2008, table 1): all but 1 in 100 at home, and all but 15 in 100
# at work. Standing, the whole body pushing: 119 at home.
HOME, WORK, BOTH = 44.0, 75.0, 119.0
LEAN = 200.0               # the same at work (table 1, pushing, standing): past it about one in seven cannot close it at all
HELD = 0.2                 # of the strain at yield, held for good: a first-design limit (Ticona, Designing with Plastics, 3.5.4)
CREPT = ("pla", "petg", "abs", "pa12")    # durability.py's creep laws that stand beside a published test (docs/VALIDATION.md)
RISE = 0.05                # mm between two looks at a hook riding up
TOGETHER = 25.0            # mm: a hook no wider than a finger (ISO 13854, the gap one fits in) is pushed as one, a longer one end first


def _name(d) -> str:
    from .thermal import _material_key
    m = d.get("material")
    return _material_key((m.get("name") or m.get("base") or "") if isinstance(m, dict) else m or "")


def rubbing(a, b) -> tuple | None:
    """(least, most, known) friction of two parts as the product file gives them. known: not for a plastic with no figure of
    its own, which gets what any rigid one may have. None: a soft part or a metal."""
    from .interiorstandard import SOFT
    from .materials import material_from_spec
    own = [d["material"]["friction"] for d in (a, b) if isinstance(d.get("material"), dict) and d["material"].get("friction")]
    if own:
        return float(min(own)), float(max(own)), True
    try:
        ms = [material_from_spec(d.get("material")) for d in (a, b)]
    except Exception:  # noqa: BLE001  (a name with no card)
        return None
    if any(m.E < SOFT for m in ms) or all(m.density > 2.0 for m in ms):
        return None
    p, q = (RUBS.get(_name(d)) for d in (a, b))
    for m, z in zip(ms, (q, p)):
        if m.density > 2.0:                                         # the table's own counterface is steel; another metal is taken alike
            return (*z[:2], True) if z else (*ANY, False)
    if p is None or q is None:
        return (*ANY, False)
    if _name(a) == _name(b):
        return p[0] * p[2], p[1] * p[2], True
    return min(p[0], q[0]), max(p[1], q[1]), True


def ramp(X, O, c) -> tuple:
    """(s, h): how far the two stand into each other across the catch, `s` mm before X is home. Read on the middle third."""
    k, v = _way(c["way"])
    both = np.array([_box(X), _box(O)])
    long = 2.0 * float(np.ptp(both[:, :, k])) + 2.0
    slab = _block(c["ledge"], c["u"], max(c["length"] / 3.0, 0.1), 2.0 * long, 3.0 * c["undercut"], v)
    A, B = X ^ slab, O ^ slab
    if A.is_empty() or B.is_empty():
        return np.zeros(1), np.zeros(1)
    sg = float(v[k])
    top, low = max(z[k] * sg for z in _box(B)), min(z[k] * sg for z in _box(A))
    s = np.arange(0.0, max(top - low, 0.0) + 2 * RISE, RISE)
    h = [max([_way_width(q, c["u"]) for q in _bits(A.translate(tuple(z * v)) ^ B, 1e-6)], default=0.0) for z in s]
    return s, np.array(h)


def push(k: float, s, h, mu: float, more: float = 0.0) -> float:
    """The most it takes along the way in, N, of a spring of `k` N/mm that rides over (s, h); inf where friction locks it. Each step
    is the makers' W = P (mu + tan a) / (1 - mu tan a), with the slope the two solids have there. `more`: mm deeper as made."""
    worst = 0.0
    for a, b, ds in zip(h[1:], h[:-1], np.diff(s)):                  # s falls as it goes in
        y, slope = float(max(a, b)), float(b - a) / float(ds)
        if y <= SAG or slope < 0:
            continue
        if mu * slope >= 1.0:
            return math.inf
        worst = max(worst, k * (y + more) * (mu + slope) / (1.0 - mu * slope))
    return worst


def secant(E, strength, at, strain) -> float:
    """Stress over strain, MPa, of a plastic that starts at `E` and yields at `strength` and the strain `at`: on the parabola through
    the three. The makers' guides take it at the hook's largest strain. Polycarbonate at 2% reads 1970 where Bayer's curve has 1815."""
    return E * (1.0 - max(1.0 - strength / (E * at), 0.0) * min(strain / at, 1.0))


def _softens(S, strain) -> float:
    """The share of its first stiffness a body has left at `strain`; 1 where its card does not say at what strain it yields."""
    from .material_library import LIBRARY
    from .materials import material_from_spec
    m = material_from_spec(S.d.d.get("material"))
    el = ((LIBRARY.get(_name(S.d.d)) or {}).get("values") or {}).get("elongation")
    if el is None or "yield" not in str(el[2]):
        return 1.0
    return secant(float(m.E), float(m.strength), 0.01 * float(el[0]), strain) / float(m.E)


def _hooks(cs) -> list:
    """The catches as they are pushed: the stretches of one straight hook as one."""
    out = []
    for n in dict.fromkeys(c["of"] for c in cs):
        g = [c for c in cs if c["of"] == n]
        t = np.cross(_way(g[0]["way"])[1], g[0]["u"])
        ends = [float(c["at"] @ t) + z * 0.5 * c["length"] for c in g for z in (-1, 1)]
        if len(g) == 1 or np.ptp(ends) > TOGETHER or any(c["u"] @ g[0]["u"] < 0.99 for c in g):
            out += [[c] for c in g]
            continue
        c = max(g, key=lambda c: c["undercut"])
        go = 0.5 * (min(ends) + max(ends)) - float(c["at"] @ t)
        out.append([{**c, "alone": False, "at": c["at"] + go * t, "ledge": c["ledge"] + go * t, "length": float(np.ptp(ends))}] + g)
    return out


def _spring(r, c, solids) -> float | None:
    """N per mm at one hook, by the part that bends there alone and held still near it: more than the true one."""
    q = c["by"]
    if "alone" not in c:                                            # solved already, for its strain
        return q["spring"] * (_stiff(q["side"].d) or math.nan)
    S = _Side(r, q["side"].id, q["side"].solid, q["side"].rest, c, 1.0 if q["side"].m @ c["u"] > 0 else -1.0)
    got = [S.bent(q["thick"], c["undercut"], z + max(0.5 * c["length"] - 4.0, 0.0)) for z in (8.0, 16.0)]
    got = [z[2] * (_stiff(S.d) or math.nan) for z in got if z is not None]
    return min(got) if got else None


def _roots(x, cs, more) -> list[dict]:
    """Is the corner each hook bends about round enough for what it is strained (snaproot.py)? The strain `_bends` read is
    smoothed over the arm's thickness, and a square corner does not show in it. Nothing where no hook has such a corner.
    Where both parts give, of the one that strains more: a room sensor's wall, 4% of the way to its limit, failed on a corner
    while the other half's bars did the bending."""
    from .interior import _row
    from .snaproot import needed, radius, rise
    seen = []
    for c in cs:
        q = c.get("by") or c.get("gives") or min((z for z in c["tried"] if z["strain"]), key=lambda z: z["use"], default=None)
        if not q or not q["strain"]:
            continue
        S, t = q["side"], q["thick"]
        v = _way(c["way"])[1] * (1.0 if S.id == x.id else -1.0)
        got = radius(S.solid, S.c["at"], S.m, v, t, c["tall"])
        if got is not None:
            rad, t = got
            k = rise(rad / t)
            seen.append((k * q["use"], k * q["use"] * c["undercut"] / c["most"], rad, t, k, q, c))
    if not seen:
        return []
    worst, drawn, rad, t, k, q, c = max(seen, key=lambda z: z[0])
    want = needed(q["use"])
    return [_row(f"{x.id}: hook roots", rad, "pass" if worst <= 1 else "warn" if drawn <= 1 / OF_YIELD else "fail",
                 f"{q['side'].id}'s hook meets its wall with a {rad:.2f} mm radius on the side that stretches, {rad / t:.2f} of its {t:.1f} mm: "
                 + (f"the strain there is {k:.1f} times the hook's own" if rad > 0.02 * t else "a square corner, where printed hooks break")
                 + f" ({len(seen)} read)", unit="mm", limit={"min": round(t * want, 2)} if want is not None else None,
                 at=c["at"].round(2).tolist(), fix="round the corner to 0.6 of the hook's thickness", case="worst", **more)]


def _push_rows(r, x, cs, solids, acc, more) -> list[dict]:
    """The push the worst single hook takes, and all of them at once. A case may go on one end first, so only the first can fail."""
    from .interior import _row
    one, every, by = f"{x.id}: push", f"{x.id}: push, all at once", {b.id: b for b in r.parts}
    hooks, got = _hooks(cs), []
    for g in hooks:
        c = g[0]
        mu = rubbing(x.d, by[c["on"]].d)
        if mu is None:
            return [_row(one, None, "unmeasured", f"no friction is known for {x.id} on {c['on']}; give `friction` in its material", unit="N",
                         case="drawn", **more)]
        s, h = ramp(solids[x.id], solids[c["on"]], c)
        extra = math.hypot(acc[x.id], acc[c["on"]]) if acc[x.id] is not None and acc[c["on"]] is not None else 0.0
        k = _spring(r, c, solids) if c.get("by") else None
        if "whole" in cs[0]:
            k = (g[1:] or g)[0]["first"]
        if h.max() < 0.5 * c["undercut"] or k is None:
            return [_row(one, None, "unmeasured", "the way in over the hook could not be read" if k is not None else
                         "the hook could not be meshed to read how hard it pushes back", unit="N", at=c["at"].round(2).tolist(), case="drawn", **more)]
        bent = [z for e in (g[1:] or g) for z in ([e["by"]] if e.get("by") else e["tried"]) if z["strain"]]
        soft = min((_softens(z["side"], max(z["strain"])) for z in bent), default=1.0)
        got.append({"c": c, "g": g[1:] or g, "mu": mu, "s": s, "h": h, "k": k, "extra": extra, "soft": soft})

    def most(q):
        return push(q["k"], q["s"], q["h"], q["mu"][1], q["extra"])

    def least(q):
        return push(q["k"] * q["soft"], q["s"], q["h"], q["mu"][0])

    def beyond(q):
        """Too hard for two arms and a lean, by the slope or, where that locks, by bending the hook aside."""
        return (least(q) if math.isfinite(least(q)) else aside(q)) > LEAN

    def aside(q):
        return q["k"] * q["soft"] * q["c"]["undercut"]

    def over(q):
        a = most(q)
        return beyond(q) or HOME < a < math.inf
    # a hook held still near by reads stiff: what fails that is solved on both whole bodies
    if any(map(over, got)) and len({q["c"]["on"] for q in got}) == 1 and not any("whole" in c for c in cs):
        sides = _sides(r, x, cs[0], solids)
        if sides and _whole(sides, cs, [c["undercut"] for c in cs]) is not None:
            for q, g in zip(got, hooks):
                q["k"] = (g[1:] or g)[0]["first"]
    q = max(got, key=lambda q: (beyond(q), most(q), least(q)))
    a, b, known, locks = least(q), most(q), all(z["mu"][2] for z in got), not math.isfinite(least(q))
    # square edged, and too hard to bend aside with one hand: whether it goes on tilted is not read
    v = "fail" if beyond(q) else ("warn" if aside(q) <= WORK else "unmeasured") if locks else "pass" if b <= HOME else "warn" if known or b <= LEAN else "unmeasured"
    case = "worst" if all(z["extra"] for z in got) else "drawn"
    rub = f"friction {q['mu'][0]:.2f} to {q['mu'][1]:.2f}" + ("" if known else ", what any rigid plastic may have: none is published for these")
    said = (f"no slope to ride up, so a push alone jams ({rub}); bent aside by hand it takes {aside(q):.0f} N"
            f"{'' if aside(q) <= WORK else ', and whether it goes on tilted is not read'}" if locks else
            f"{_newton(a)} as drawn to {_newton(b)} at worst for the stiffest of {len(got)} hooks ({rub})")
    rows = [_row(one, aside(q) if locks else b if math.isfinite(b) else a, v, said, unit="N", limit={"max": HOME}, at=q["c"]["at"].round(2).tolist(),
                 fix="a slope of 30 degrees or so to ride up on" if locks else "a longer or thinner hook, or a flatter slope to ride up on",
                 case=case, least=_finite(a), **more)]
    if len(got) > 1 and not any(math.isinf(least(z)) for z in got):
        for z in got:
            z["k"] = sum(c["whole"] for c in z["g"]) if "whole" in cs[0] else z["k"]
        a, b = sum(map(least, got)), sum(map(most, got))
        rows.append(_row(every, b if math.isfinite(b) else a, "pass" if b <= BOTH else "warn", f"{_newton(a)} as drawn to {_newton(b)} at worst pushed "
                         "straight down; one end first takes less", unit="N", limit={"max": BOTH}, fix="fewer or softer hooks", case=case, least=_finite(a), **more))
    return rows


def _finite(a):
    return round(a, 1) if math.isfinite(a) else None


def _newton(a) -> str:
    return f"{a:.0f} N" if math.isfinite(a) else "no push (the slope locks)"


def _sides(r, x, c, solids) -> list | None:
    """Both bodies of a catch, as `_whole` takes them."""
    out = []
    for bid, sign in ((x.id, 1.0), (c["on"], -1.0)):
        S = _Side(r, bid, solids[bid], None, c, sign)
        p, thick, _own = S.head()
        if p is None:
            return None
        out.append((S, thick))
    return out


def held_limit(d, across: float) -> float:
    """The strain a part may be left at for good: HELD of its strain at yield, or of strength over modulus where its card only
    says how far it goes before it breaks."""
    from .material_library import LIBRARY
    from .materials import material_from_spec
    m = material_from_spec(d.get("material"))
    el = ((LIBRARY.get(_name(d)) or {}).get("values") or {}).get("elongation")
    at = float(el[0]) / 100.0 if el is not None and "yield" in str(el[2]) else float(m.strength) / float(m.E)
    return HELD * at * across


def _share(e, lim) -> float:
    return max(a / b for a, b in zip(e, lim))


def _left_bent(r, x, cs, solids, acc, more) -> dict:
    """Does a hook stand free once it is home, or is it held bent, and for how long can it be?"""
    from .durability import clamp_retention
    from .interior import _row
    name, worst, whole = f"{x.id}: left bent", None, None
    for c in cs:
        q = c.get("by") or c.get("gives") or min((z for z in c["tried"] if z["strain"]), key=lambda z: z["use"], default=None)
        if q is None:
            return _row(name, None, "unmeasured", "which part bends could not be read", unit="%", case="drawn", **more)
        S = q["side"]
        extra = math.hypot(acc[x.id], acc[c["on"]]) if acc[x.id] is not None and acc[c["on"]] is not None else None
        drawn, back = S.returns(c["undercut"] + (extra or 0.0))
        held = drawn if extra is None else max(drawn + extra - back, 0.0) if drawn <= SAG else drawn + extra
        one, two = q["allow"]
        lim = held_limit(S.d.d, 1.0), held_limit(S.d.d, two / one)
        e, solved = q["strain"], "whole" in c
        if not solved and held > SAG and _share(e, lim) * held > c["undercut"]:         # a hook held still near by reads strained more than it is
            got = S.bent(q["thick"], c["undercut"], 16.0)
            e = min(e, got[:2], key=lambda z: _share(z, lim)) if got else e
            if _share(e, lim) * held > c["undercut"] and len({z["on"] for z in cs}) == 1:
                if whole is None:
                    sides = _sides(r, x, cs[0], solids)
                    whole = sides and _whole(sides, cs, [z["undercut"] for z in cs]) or {}
                e, solved = whole.get(S.id, e), S.id in whole
        per = _share(e, lim) / c["undercut"]
        row = {"use": per * held, "drawn": per * drawn if drawn > SAG else 0.0, "held": held, "S": S, "c": c, "lim": lim,
               "strain": max(e) / c["undercut"] * held, "known": extra is not None, "gap": back, "solved": solved}
        if worst is None or row["use"] > worst["use"]:
            worst = row
    w, d = worst, worst["S"].d.d
    case, at, lim = "worst" if w["known"] else "drawn", w["c"]["at"].round(2).tolist(), {"max": round(100 * w["lim"][0], 2)}
    if w["held"] <= SAG:                                            # no more than the meshes' own chord
        return _row(name, 0.0, "pass" if w["known"] else "unmeasured", "every hook stands free once it is home" if w["known"] else
                    "free as drawn; give `accuracy` (+- mm) to read it as made", unit="%", limit=lim, case=case, **more)
    said = f"{w['S'].id}'s hook is held {w['held']:.2f} mm out at worst ({w['gap']:.2f} drawn behind it): {100 * w['strain']:.2f}% strain for good"
    if _name(d) not in CREPT:
        return _row(name, 100 * w["strain"], "fail" if w["solved"] and w["drawn"] > 1 / HELD else "unmeasured", f"{said}, and no creep test of "
                    f"{_name(d) or 'its material'} is at hand", unit="%", limit=lim, at=at, fix="room for the hook to come back", case=case, **more)
    keep = clamp_retention(d.get("material"))
    v = "pass" if w["use"] <= 1 else "warn" if w["drawn"] <= 1 else "fail" if w["solved"] else "unmeasured"
    return _row(name, 100 * w["strain"], v, f"{said}, {100 * w['use']:.0f}% of what may be held; after a year it presses with {100 * keep:.0f}% "
                f"and, opened, comes back {w['held'] * (1 - keep):.2f} mm short", unit="%", limit=lim, at=at, fix="room for the hook to come back",
                case=case, keeps=round(keep, 2), **more)


def closing_rows(r) -> list[dict]:
    """Every row of a product (interior._Reading) with more than one made part."""
    from .interior import _held, _row
    if len(r.parts) < 2:
        return []
    if getattr(r, "_closing", None) is not None:
        return r._closing
    solids = r._solids = {b.id: _solid(b.mesh) for b in r.parts}
    rows = [_row(f"{i}: closes", None, "unmeasured", "its mesh does not close, so what it shares cannot be read", fix=None,
                 fit="closes", part=i, case="drawn") for i, k in solids.items() if k is None]
    if rows:
        r._closing = rows
        return rows
    comps = [k for k in (_solid(b.mesh) for b in r.comps.values()) if k is not None]
    order, bend = sorted(r.parts, key=lambda b: solids[b.id].volume()), {}
    snaps, r._catches = [], {}
    for x in order:
        if _held(x) == "snap":
            got, cs = _snap(r, x, solids, comps)
            snaps += got
            r._catches[x.id], bend[x.id] = cs, [c["solid"] for c in cs]
    for x, o in itertools.combinations(order, 2):
        if solids[x.id].min_gap(solids[o.id], 1.0) < 1.0:
            rows += _pair(r, x, o, solids[x.id], solids[o.id], bend.get(x.id, []) + bend.get(o.id, []))
    r._closing = rows + snaps
    return r._closing


def snap_way(r, x) -> list | None:
    """How part `x` comes off past its snaps, as waysin.py's legs: [] when they cannot be passed, None when that could
    not be read."""
    rows = {q["subject"]: q for q in closing_rows(r)}
    bends = rows.get(f"{x}: bends")
    if bends is None or bends["verdict"] == "unmeasured":           # nothing catches, or not read: waysin looks for itself
        return None
    if bends["verdict"] == "fail":
        return []
    return [{"past": round(max(c["undercut"] for c in r._catches[x]), 2), "toward": r._catches[x][0]["way"], "gives": bends["gives"],
             "needs": bends["needs"], "holds": "worst" if bends["verdict"] == "pass" else "most"}]
