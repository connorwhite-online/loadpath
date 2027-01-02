"""Does an exact feature arrive in the shape it was drawn?

A port, a bore, a button hole or a window is drawn for what goes in it. A square hole where a USB-C slot belongs is open
(interiorstandard.open_rows) and lacks under 2% of its region (drawncheck.drawn_check), so nothing failed on it, though its
corners stand 0.79 mm outside a 9.4 x 3.8 mm slot. Here the delivered part is cut across the feature's own way in, on the
exact meshes (manifold3d slices, as spec.drawn_aperture reads a drawn port), every 0.2 mm through the wall, and the outline of
the hole there is held against the intended one, both ways:

- `into`: how far the part's material stands inside the hole, from the intended outline inward (a rib across it, a hole too
  small, a hexagon's flats);
- `beyond`: how far the wall is missing outside the outline (a square's corners, a torn or chipped mouth).

What is intended, depth by depth, is `solid`: for an opening, the exterior less the cuts its openings make (spec.skin_openings),
so a rounded mouth or a chamfer the designer drew widens the intended outline where it is drawn; for a bore, the drawn regions
round it less what cuts them. Where a feature has no drawn wall round it (a bore through what the search grew) only `into` is
judged.

What is not a fault of the shape, and how it is told:

- behind an edge that is right, a hole may widen (a socket's pocket, the cavity): `beyond` counts what is missing as seen from
  outside, i.e. wall that no material of the part stands in front of;
- the seam of two halves crosses the hole: the space within the process's accuracy of both is their joint, not a missing wall;
- another part standing clear inside the hole (a button's cap) is that part, not wall; it is named in `stands`;
- an opening that runs over a corner into the next wall (a vent from the side into the roof) narrows, along its way in, by more than
  is looked at beside a hole: what lies behind its mouth there is the inside, not a wall round it;
- the corners of a milled hole have its cutter's radius;
- a face at a slant to the cut: wall and hole are read only where they have been there for the limit's own depth, or 0.01 mm of
  difference in height would read as millimetres across.

The limit (`limit`). The file is the master the part is made from, and the process adds its own error to it. A master is held to
a tenth of the tolerance it checks (the gauge makers' rule of thumb; a choice, not a standard read here), so a tenth of the whole zone,
+- the process's published accuracy (dfm_reference): 0.06 mm for the +-0.3 mm of nylon by SLS. Two bounds on it: above 0.05 mm,
never more than a twelve-sided hole is out of a round one of the feature's width (0.034 of the half width), so a coarse polygon
fails whatever the process; and never under 0.05 mm, what a delivered exterior is already held to (enclosure.exterior_check), about
the size of the facets a maker's STEP is meshed with (0.04). Read against it: a square hole for a 9.4 x 3.8 mm slot is 0.79 mm
out, a hexagon for a 3 mm bore 0.20 mm.

Checked against holes whose error is known in closed form (tests/test_featureshape.py): r (sqrt 2 - 1) for the square, r (1 - cos
30) for the hexagon, a rib of known depth, a drawn chamfer, a split hole; and, 2026-12-31, against two makers' own cases, neither
used to set the limit: the six openings of Near-DAP read under 0.001 mm; the Pi 3 case fails on 16 of 19 where its
brief draws a box round what its maker made otherwise (corners rounded, 0.20 to 0.32 mm out; a sill 0.25 mm higher; slots that run
on over the roof's edge), which is the brief's error. Its vents and sockets that turn a corner are where that rule above comes from.

What stands behind an opening (`behind`, read for a study, whose keep-outs say which openings nothing else stands in): a wall across
the whole of a port half a millimetre behind it leaves its outline exact. What goes through the part it covers has to get out round its
edge, by a gap as high as it stands off, and that gap is as large as what it covers from its area over its edge on (a poppet valve's
curtain, pi D h = pi D^2 / 4 at h = D / 4; half a long rib's width). Nearer, it shuts that much of the hole. Not seen: the turn itself costs
pressure too, whether the air finds its way on from there, and what is drawn behind a vent (a mount, a shelf), which is taken as meant.

A cut that only takes the skin's bead round an opening off (`rim`: the lining that follows a port's own walls, standing where the board
goes) is a tool, not a hole: it is drawn past the skin into the cavity, and a wall may stand there. Read as a hole it was 2.96 mm off in a
searched sensor puck with nothing in the bead's place, and failed both halves of the ribbed one. The search keeps the bead's own place
clear (spec._skin_and_rooms); what a part needs of it is that part's keep-out.

What it does not see: a vent over an edge that ends too far along the second wall (enclosure.exterior_check reads the outside there);
a hole of another shape behind an edge that is right, and, where no exterior is given, a torn mouth.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["bores", "limit", "openings", "read", "round_part"]

STEP = 0.2             # mm between sections through the wall (spec.drawn_aperture's own)
FILE = 0.05            # mm a delivered surface may be off its drawing (enclosure.exterior_check's `tol`)
POLYGON = 12           # a hole of this many sides or fewer is a polygon, not a round hole
REACH = (1.0, 3.0)     # mm beside the hole that is looked at; a wall missing farther out reads "at least" this
SPECK = 1e-3           # mm^2: a smaller piece of a section is rounding


def limit(accuracy: float | None, half_width: float) -> float:
    """mm the outline of a feature may be out in the delivered file (the module's docstring derives it)."""
    coarse = half_width * (1.0 - math.cos(math.pi / POLYGON))
    return max(FILE, min((accuracy or 0.0) * 2.0 / 10.0, coarse))


# ---------------------------------------------------------------- sections
def _polys(g):
    return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area > SPECK]


def _many(gs):
    from shapely.ops import unary_union
    return unary_union(list(gs))


def _cut(man, z):
    from .spec import _polygons
    from shapely.geometry import GeometryCollection
    if man is None or man.is_empty():
        return GeometryCollection()
    return _polygons(man.slice(float(z))).simplify(1e-4)        # a wall's two triangles leave a point between them


def _same(a, b) -> bool:
    return abs(a.area - b.area) < SPECK and a.symmetric_difference(b).area < SPECK


def _deepest(area, outline, middle=None) -> tuple[float, tuple | None]:
    """(the farthest any point of `area` lies from `outline`, there). Distance from a line has its peaks on the area's own edge,
    or, inside a hole, at its middle ((point, distance), `_middle`): the edge is read every 0.05 mm and again round the peak."""
    import shapely
    if area.is_empty:
        return 0.0, None
    if middle is not None and area.covers(middle[0]):
        return middle[1], (middle[0].x, middle[0].y)
    lines = shapely.get_parts(area.boundary)
    lines = [q for q in lines if q.length > 0]
    c = shapely.get_coordinates(shapely.segmentize(lines, 0.05))
    d = shapely.distance(shapely.points(c), outline)
    p, v = c[int(d.argmax())], float(d.max())
    near = shapely.intersection(area.boundary, shapely.Point(p).buffer(0.05))
    fine = shapely.get_coordinates(shapely.segmentize(near, 0.002))
    if len(fine):
        d = shapely.distance(shapely.points(fine), outline)
        if d.max() > v:
            p, v = fine[int(d.argmax())], float(d.max())
    return v, (float(p[0]), float(p[1]))


def _middle(g) -> tuple:
    """(centre, radius) of the largest circle in `g`."""
    import shapely
    line = max((shapely.maximum_inscribed_circle(q, tolerance=1e-3) for q in _polys(g)), key=lambda q: q.length)
    return shapely.Point(line.coords[0]), float(line.length)


def _clear(q, h, reach) -> bool:
    """Whether all of `q` near the hole `h` stands inside it, touching nothing."""
    near = [p for p in _polys(q) if p.distance(h) < reach]
    return bool(near) and all(p.within(h) and p.distance(h.boundary) > 1e-3 for p in near)


def _off(hole, wall, stands, gone) -> float:
    """Share of the outline of `hole` that has `wall` behind it and touches `stands` or `gone`."""
    import shapely
    line = hole.boundary
    p = np.concatenate([shapely.line_interpolate_point(q, np.arange(0.0, q.length, 0.05)) for q in getattr(line, "geoms", [line])])
    has = shapely.distance(p, wall) < 1e-2 if not wall.is_empty else np.ones(len(p), bool)
    if not has.any():
        return 0.0
    bad = np.zeros(len(p), bool)
    for g in (stands, gone):
        if not g.is_empty:
            bad |= shapely.distance(p, g) < 1e-2
    return float((bad & has).sum() / has.sum())


# ---------------------------------------------------------------- one feature
def read(parts: dict, hole, solid, inward, accuracy: float | None, seen=True, drawn=None, cutter: float = 0.0) -> dict:
    """The outline of one hole in the delivered `parts` ({id: Manifold}) against the intended one.

    `hole`: the space meant to be empty, a Manifold, longer than the wall is thick. `solid`: the material meant to stand round
    it (a Manifold), not to be read where None. `inward`: the way in, from outside. `seen`: count a missing wall only as seen
    from outside (an opening), not at every depth (a bore, whose drawn wall is known all along). `wall`: False reads `into` alone.

    {"ok", "worst" mm, "kind": "into" | "beyond", "limit", "at" [x, y, z], "depth" mm from where the wall begins, "share" of
    the outline that is off at the worst section, "into", "beyond", "sections", "stands": [part ids]}. "ok" is None where no
    section of the hole has any wall round it."""
    import manifold3d as m3d
    from shapely.geometry import GeometryCollection
    from .spec import _frame
    none = GeometryCollection()
    R = _frame(inward)
    T = np.hstack([R, np.zeros((3, 1))])
    H = hole.transform(T)
    lo, hi = np.asarray(H.bounding_box()[:3], float), np.asarray(H.bounding_box()[3:], float)
    mid = [_cut(H, lo[2] + q * (hi[2] - lo[2])) for q in (0.25, 0.5, 0.75)]
    half = min((_middle(g)[1] for g in mid if _polys(g)), default=0.0)
    if half <= 0:
        return {"ok": None, "why": "the feature has no section across its way in"}
    lim, reach = limit(accuracy, half), float(np.clip(half, *REACH))
    pad = reach + 1.0
    crop = m3d.Manifold.cube(tuple(hi - lo + 2 * pad)).translate(tuple(lo - pad))
    P = {i: m.transform(T) ^ crop for i, m in parts.items()}
    S = solid.transform(T) ^ crop if solid is not None else None

    def settled(m, both):
        """What of `m` has been there for the limit's own depth."""
        for s in ((1, -1) if both else (1,)):
            m = m ^ m.translate((0, 0, s * lim))
        return m
    W = settled(S, not seen) if S is not None and S.volume() > 0 else None
    E = settled(H, True)
    D = drawn.transform(T) if drawn is not None else None
    n = max(int(math.ceil((hi[2] - lo[2]) / STEP)), 5)
    zs = lo[2] + (np.arange(n) + 0.5) * (hi[2] - lo[2]) / n
    g = float(accuracy or 0.0)
    def made_by(h):
        """`h` with the corners its cutter leaves."""
        r = h.buffer(-cutter).buffer(cutter, quad_segs=32) if cutter > 0 and not h.is_empty else h
        return h if r.is_empty else r
    cuts = [(z, made_by(_cut(E, z)), _cut(W, z), {i: _cut(m, z) for i, m in P.items()}) for z in zs]
    # a part all of whose section stands clear inside the hole, where another makes the wall, is not wall at any depth
    stands = set()
    for _z, h, _w, own in cuts:
        there = {i for i, q in own.items() if q.intersects(h)} if len(own) > 1 and not h.is_empty else ()
        clear = {i for i in there if _clear(own[i], h, reach)}
        if clear and len(clear) < sum(not q.is_empty and q.distance(h) < reach for q in own.values()):
            stands |= clear
    front = _many([q for _z, _h, _w, own in cuts for i, q in own.items() if i not in stands]) if seen == "ever" else none
    best = {"into": (0.0, None, None, 0.0), "beyond": (0.0, None, None, 0.0)}
    begins, count, judged, last, ring, mouth = None, 0, 0, None, none, none
    for z, h, w, own in cuts:
        if not _polys(h):
            continue
        # a straight hole through a flat wall is one section, however often it is cut
        if last is not None and all(_same(a, b) for a, b in zip((h, w, *own.values()), last)):
            count += judged
            continue
        if last is None or not _same(h, last[0]):
            ring, middle = h.buffer(reach, quad_segs=8), _middle(h)
        last, judged = (h, w, *own.values()), 0
        got = [q.intersection(ring) for i, q in own.items() if i not in stands and q.intersects(ring)]
        made = _many(got) if got else none
        meant = w.intersection(ring) if not w.is_empty else none
        if D is not None:
            own_shape = _cut(D, z)
            on = h if own_shape.is_empty else own_shape         # past the opening's own end, what of it goes on through the skin
            behind = mouth.difference(on)
            if _deepest(_many(_polys(behind)), on)[0] > reach:
                meant = meant.difference(behind.buffer(lim, quad_segs=4))     # a mouth whose ends bulge a little leaves no line of wall
            mouth = _many([mouth, own_shape])
        if begins is None and (not meant.is_empty or not made.is_empty):
            begins = z
        inside = _many(_polys(made.intersection(h)))
        d, at = _deepest(inside, h.boundary, middle)
        gone, out, where = none, 0.0, None
        if not meant.is_empty:
            judged = 1
            whole = made
            if g > 0 and len(got) > 1:                 # the joint between two parts
                near = [q.buffer(g, quad_segs=4) for q in got]
                whole = _many([made, *(a.intersection(b) for k, a in enumerate(near) for b in near[:k])])
            front = _many([front, whole]) if seen else whole
            lost = [p for p in _polys(meant.difference(front)) if p.distance(h) < lim]
            gone = _many(lost) if lost else none
            out, where = _deepest(gone, h)
        elif not made.is_empty:
            judged = 1
        count += judged
        for kind, v, p in (("into", d, at), ("beyond", out, where)):
            if v <= max(best[kind][0] - 0.01, 1e-3):
                continue
            over = 0.0
            if v > lim:
                over = _off(h, meant, inside.difference(h.boundary.buffer(lim, quad_segs=4)).buffer(1.1 * lim),
                            gone.difference(h.buffer(lim, quad_segs=4)).buffer(1.1 * lim))
            # of sections as far out as each other, the one with the most of the outline off
            if v > best[kind][0] + 0.01 or over > best[kind][3] + 0.01 or best[kind][1] is None:
                best[kind] = (v, p, float(z), over)
    if not count:
        return {"ok": None, "why": "no wall stands round the feature"}
    kind = max(best, key=lambda k: best[k][0])
    v, p, z, over = best[kind]
    out = {"ok": bool(v <= lim), "worst": round(v, 3), "kind": kind, "limit": round(lim, 3), "share": round(over, 3),
           "into": round(best["into"][0], 3), "beyond": round(best["beyond"][0], 3), "sections": count, "reach": round(reach, 2),
           "halfWidth": round(half, 2)}
    if p is not None:
        out |= {"at": [round(float(x), 2) for x in R.T @ np.array([*p, z])], "depth": round(float(z - (z if begins is None else begins)), 2)}
    if stands:
        out["stands"] = sorted(stands)
    return out


def behind(part, cut, inward) -> dict:
    """What of `part` (a Manifold) stands so close behind the opening `cut` (a Manifold, as deep as it is drawn) that it shuts some of it:
    {"ok", "short" mm it stands too near, "off" mm it stands off, "shut": share of the opening it covers, "at"}."""
    from .spec import _frame, _polygons
    R = _frame(inward)
    T = np.hstack([R, np.zeros((3, 1))])
    P, best, every = part.transform(T), {"ok": True, "short": 0.0}, 0.0
    bodies = [b for b in cut.transform(T).decompose() if b.volume() > SPECK]
    for b in bodies:
        end = float(b.bounding_box()[5])
        hole = _many(_polys(_polygons(b.slice(end - 1e-3))))
        if hole.is_empty:
            continue
        every += hole.area
        far = max(q.area / q.length for q in _polys(hole))       # of a wall across the whole of it: nothing has to be farther
        seen = _many([])
        for off in np.arange(0.0, far, min(FILE, far / 4)):
            new = _polygons(P.slice(end + off + 1e-3)).intersection(hole)
            if new.is_empty or seen.covers(new):
                continue
            seen = _many([seen, new])
            for q in _polys(seen):
                short = min(q.area / q.length, far) - off
                if short > max(best["short"], FILE):             # what is under the file's own error is rounding
                    p = q.representative_point()
                    best = {"ok": False, "short": round(short, 2), "off": round(float(off), 2), "shut": q.area,
                            "at": [round(float(x), 2) for x in R.T @ np.array([p.x, p.y, end + off])]}
    if "shut" in best:
        best["shut"] = round(best["shut"] / every, 3)
    return best


ROUND_ENDED = ("usb-c",)       # connectors whose shell ends in half circles (USB-IF, Type-C specification), whatever box stands for them


def round_part(part, cut, inward, kind: str | None = None) -> float | None:
    """mm the corners of a square opening `cut` (a Manifold) stand off a round-ended `part` (a trimesh) behind it, beyond the gap its
    sides leave; None where the opening is no rectangle or the part is one. `kind`: its connector, if any (a part drawn as a box for
    a USB-C socket is still round-ended)."""
    import shapely
    from .shapes import manifold_from_trimesh
    from .spec import _frame, _polygons
    T = np.hstack([_frame(inward), np.zeros((3, 1))])
    C, c = manifold_from_trimesh(part).transform(T), cut.transform(T)
    z0, z1 = c.bounding_box()[2], c.bounding_box()[5]
    f = _polygons(C.slice(float(C.bounding_box()[2]) + 0.3)).convex_hull     # what stands within 0.3 mm of its front (placement.py)
    v = max(_polys(_polygons(c.slice(0.5 * (z0 + z1)))), key=lambda q: q.area, default=None)
    if v is None or f.area <= SPECK or v.area < 0.995 * v.minimum_rotated_rectangle.area:
        return None
    if kind in ROUND_ENDED:
        r = 0.499 * min(f.bounds[2] - f.bounds[0], f.bounds[3] - f.bounds[1])
        f = f.intersection(shapely.box(*f.bounds).buffer(-r).buffer(r, quad_segs=32))
    if f.area > 0.995 * f.minimum_rotated_rectangle.area:
        return None
    b = v.minimum_rotated_rectangle.exterior.coords
    side = max(shapely.LineString(b[i:i + 2]).distance(f) for i in range(4))
    return max(0.0, max(shapely.Point(q).distance(f) for q in b) - side)


# ---------------------------------------------------------------- the features of a part
def _exterior(ext):
    """The exterior as a MeshShape, or None where it is no mesh."""
    from .shapes import MeshShape
    if ext is None or isinstance(ext, MeshShape):
        return ext
    return MeshShape(ext) if hasattr(ext, "faces") else None


def openings(parts: dict, given: list, exterior, accuracy: float | None, within=None, cutter: float = 0.0,
             fittings=None) -> list[dict]:
    """Every opening of a skin, body by body: [{"id", "ok", "drawn", "bodies", "lost": [at, ..], "outline", **read()}], the worst
    body's reading. `given`: [{"id", "shape": a Shape or trimesh, "inward", "depth"}], and
    "behind": a Manifold of what lies behind a part that fills it, which nobody looks at, and "rim": no hole but a cut that takes the
    skin's bead round one off, so it is wall that may be missing and has no outline to read; `exterior`: the solid outside, a trimesh or MeshShape
    ("drawn": it draws the opening itself); None where it is not known: then the opening's own shape is what is meant and a torn
    mouth cannot be told from a curved face, so only what is missing at every depth counts. `within`: the half of it (a Manifold) that
    `parts` are to fill, where they are not the whole. `fittings`: what the study itself draws besides the skin (a rail's lip in an
    underside opening), which may stand in one."""
    import manifold3d as m3d
    from .shapes import MeshShape, manifold_from_trimesh, sweep, trimesh_from_manifold
    from .sharp import exact_manifold
    from .spec import _leg_direction, opening_cut
    E = _exterior(exterior)
    cuts, rows = [], []
    for o in given:
        d = _leg_direction(o.get("inward", "+z"), f"opening {o.get('id')}")
        depth = max(float(o.get("depth") or 0.0), 0.01)
        sh = o["shape"] if hasattr(o["shape"], "sdf") else MeshShape(o["shape"])
        own = []
        for b in exact_manifold(sh).decompose():
            if b.volume() <= 0:
                continue
            m = MeshShape(trimesh_from_manifold(b))
            c, drawn = opening_cut(E, m, d, depth) if E is not None else (sweep(m, d, depth), False)
            own.append((b, exact_manifold(c), drawn))
        cuts.append((o, d, own))
    every = m3d.Manifold.batch_boolean([c for _o, _d, own in cuts for _b, c, _w in own], m3d.OpType.Add) if cuts else None
    skin = manifold_from_trimesh(E.mesh) - every if E is not None and every is not None else None
    if skin is not None and within is not None:
        skin = skin ^ within
    for o, d, own in cuts:
        if o.get("rim"):
            continue
        got = []
        for b, c, drawn in own:
            hole = (b + c) - skin if skin is not None else c
            hole = hole - fittings if fittings is not None else hole
            hole = hole - o["behind"] if o.get("behind") is not None else hole
            solid = skin
            if skin is None:                              # all round the hole, as far as it is looked at
                lo, hi = np.asarray(c.bounding_box()[:3]), np.asarray(c.bounding_box()[3:])
                solid = m3d.Manifold.cube(tuple(hi - lo + 10.0)).translate(tuple(lo - 5.0)) - every
            got.append((read(parts, hole, solid, d, accuracy, seen=skin is not None or "ever", drawn=b, cutter=cutter), drawn, c))
        if not got:
            continue
        r, drawn, c = max(got, key=lambda g: (g[0]["ok"] is False, g[0].get("worst", 0.0) / g[0].get("limit", 1.0)))
        rows.append({"id": o.get("id"), "drawn": drawn, "bodies": len(got),
                     "lost": [g[0]["at"] for g in got if g[0]["ok"] is False and "at" in g[0]], "inward": [float(x) for x in d], "cut": c, **r})
    return rows


def _way(man, near) -> np.ndarray | None:
    """The way through a hole drawn as a plain prism (a cylinder, a slot, a box): the direction whose two ends meet the least
    of the material `near` it. None for any other shape."""
    from .shapes import trimesh_from_manifold
    m = trimesh_from_manifold(man)
    n, a = m.face_normals, m.area_faces
    best = None
    for k in np.argsort(-a)[:200]:
        d = n[k]
        if best is not None and any(abs(d @ q) > 0.9999 for q in best):
            continue
        along = np.abs(n @ d)
        ends, sides = along > 1 - 1e-6, along < 1e-4
        if (ends | sides | (a < 1e-9)).all() and len({round(float(x), 3) for x in m.triangles_center[ends] @ d}) == 2:
            best = [*(best or []), d]
    if not best:
        return None
    if len(best) == 1 or near is None:
        return best[0]
    return min(best, key=lambda d: max((man.translate(tuple(s * 0.2 * d)) ^ near).volume() for s in (1, -1)))


def bores(study, part, kept=None, accuracy: float | None = None, cutter: float = 0.0) -> list[dict]:
    """Every bore of a study (a keep-out that a screw, pin or button passes: `bore`, spec.Region) in the delivered `part` (a
    Manifold): [{"id", "ok", **read()}]. `kept`: the drawn material round them, less what cuts it (verify.drawn_kept)."""
    from .sharp import exact_manifold
    from .shapes import Cylinder
    members = {m.id for m in getattr(study, "stock", None) or []}
    asked = {f["id"]: f for f in getattr(study, "fits", None) or [] if f.get("bias") and f.get("p0") is not None}
    rows = []
    for k in study.keep_out:
        if not (k.bore and k.cuts) or k.body is not None or k.id in members:
            continue
        try:
            man = exact_manifold(k.shape)
            d = getattr(k.shape, "axis", None) if hasattr(k.shape, "r") else None
            d = d if d is not None else _way(man, kept)
        except Exception as exc:  # noqa: BLE001 - a shape with no exact solid is not read, and says so
            rows.append({"id": k.id, "ok": None, "why": f"{type(exc).__name__}: {exc}"})
            continue
        if d is None:
            rows.append({"id": k.id, "ok": None, "why": "no one way through it (not a prism)"})
            continue
        r = read({"part": part}, man, kept, d, accuracy, seen=False, cutter=cutter)
        if r["ok"] is False and r["kind"] == "into" and k.id in asked:
            # a study opens a bore by what the process closes it (fits.py: 0.09 mm a side on an 8 mm one in nylon); a part from
            # elsewhere with the bore as asked has it as drawn
            f = asked[k.id]
            r = read({"part": part}, exact_manifold(Cylinder(f["p0"], f["p1"], 0.5 * f["drawn"])), kept, d, accuracy, seen=False, cutter=cutter)
        rows.append({"id": k.id, **r})
    return rows


def of_study(study, part, kept=None, fittings=None) -> list[dict]:
    """The openings of a study's skin and its bores in the delivered `part` (a Manifold), for drawncheck.drawn_check. `kept`: all
    that is drawn (verify.drawn_kept); `fittings`: the same without the skin."""
    from .printtolerance import accuracy
    from .shapes import MeshShape, shape_from_spec
    from .profilemill import MARGIN
    acc, cutter = accuracy(study)[0], MARGIN * float(getattr(getattr(study, "access", None), "tool_radius", None) or 0.0)
    rows, sk = [], (getattr(study, "raw", None) or {}).get("skin")
    ds = study.design_space
    if isinstance(sk, dict) and sk.get("openings") and len(ds) == 1:
        from .shapes import Union, trimesh_from_manifold
        from .sharp import exact_manifold
        base = getattr(study, "base_dir", None)
        # a half's skin follows the whole exterior (`of`), and the half ends at the parting face
        of = sk.get("of")
        of = of if isinstance(of, list) else [of]
        whole = ds[0] if of == [None] else shape_from_spec(of[0], base) if len(of) == 1 else Union([shape_from_spec(q, base) for q in of])
        ext = whole if isinstance(whole, MeshShape) else MeshShape(trimesh_from_manifold(exact_manifold(whole)))
        given = [{"id": o.get("id") or f"opening-{i}", "inward": o.get("inward", "+z"), "depth": o.get("depth"), "rim": o.get("rim"),
                  "shape": shape_from_spec(o["shape"], base)} for i, o in enumerate(sk["openings"])]
        rows = openings({"part": part}, given, ext, acc, within=exact_manifold(ds[0]) if whole is not ds[0] else None, cutter=cutter,
                        fittings=fittings)
        for r in rows:
            r.pop("cut", None)
        behind_ = {k.id for k in study.keep_out if k.opening in ("air", "part", "plug")}
        # (read only where what was drawn is known: a designer's own shelf behind a vent is meant)
        cuts = {k.id.rsplit("-", 1)[1]: k.shape for k in study.keep_out
                if k.opening == "cut" and f"{k.id}-behind" in behind_ and kept is not None}
        grown = part - kept if cuts else part
        for i, o in enumerate(given):
            row = next((r for r in rows if r["id"] == o["id"]), None)
            if str(i) in cuts and row is not None and row["ok"] is not False:
                b = behind(grown, exact_manifold(cuts[str(i)]), row["inward"])
                if not b["ok"]:
                    row |= {"ok": False, "kind": "behind", "behind": b, "at": b["at"], "lost": [b["at"]]}
    return rows + bores(study, part, kept, acc, cutter)


def said(r: dict) -> str:
    """One reading as a sentence."""
    if r.get("ok") is None:
        return f"not read: {r.get('why')}"
    if r["ok"]:
        return f"within {max(r['worst'], 0.001):.3f} mm of the outline drawn, {r['sections']} sections"
    if r["kind"] == "behind":
        b = r["behind"]
        return f"open as drawn, but material stands {b['off']:.1f} mm behind it over {100 * b['shut']:.0f}% of it, {b['short']:.1f} mm too near to let by what comes through"
    n = f"{len(r['lost'])} of {r['bodies']}: " if r.get("bodies", 1) > 1 else ""
    least = "at least " if r["kind"] == "beyond" and r["worst"] >= r["reach"] - 0.01 else ""
    what = "material stands in the hole" if r["kind"] == "into" else "wall is missing beside the hole"
    return (f"{n}{what}, {least}{r['worst']:.2f} mm from the outline drawn, over {100 * r['share']:.0f}% of it there; "
            f"{r['depth']:.1f} mm into the wall")
