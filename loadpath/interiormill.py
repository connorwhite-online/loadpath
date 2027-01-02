"""
What of a milled part can no cutter reach, or only leave wrong?

    from loadpath.interiormill import read
    read(mesh, "6061-t6")["features"]
    python -m loadpath.interiormill base.stl --material 6061-t6

`dfm_process` asks this of a STEP file's exact faces. An enclosure half is a mesh, so here the same limits are read on exact
sections of it. From each of the six sides, and at each level the part has a floor on, whatever stands above throws a shadow. A
cutter's middle keeps its radius off that shadow. A plain cutter is taken: 2.5 mm wide or more, and as wide as it has to be to
stand out of its nut by REACH of its diameters (`manufacture`). What it leaves, and no other side clears, is one feature:

- **corner**: the radius drawn, and how much stays standing in it. A warning, since the part is made with the cutter's own radius there.
- **slot**, **hole**: width against the length the cutter stands out, or the bore's own depth. Past Hubs' feasible ratio, a fail.
- **undercut**: surface no side sees. A T-slot cutter takes it where the room beside it is 4 times its depth, a warning, and a
  fail where it isn't. Where one tilted line leaves from all of it, it needs a tilted set-up, a warning.
- **wall**: what is too thin for the metal (`interior.too_thin`, the reading of every other part).

A part a plain cutter makes as drawn has no features.

Checked in tests/test_interiormill.py on pockets, slots, bores, a ball-nosed slot, a snap groove and a T-slot of known size, and on the two
milled cups of the Omi pendant, which were made: what it finds there is in docs/INTERIOR.md. No shop has been asked.

Not read: draft (`manufacture.draft_report` has it for a cast study), a small fillet or groove between sloped faces (a ball's work), one
lower than a 13th of the part that stands on no flat floor (sections are 20 floors and 12 even levels a side), tall walls that chatter, and how the part is
held. A corner is graded by the cutter that fits it, not by Hubs' wider advice of a third of the depth (the fix says that one).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from .dfm_process import LIMITS as _SHOP
from .dfm_process import SOURCES
from .manufacture import AXIS_DIRECTIONS, CUTTERS, NUTS, REACH, _label, cut_height
from .profilemill import FILM

__all__ = ["read", "PLAIN", "UNDERCUT_ROOM"]

LIMITS = _SHOP["machining"]
PLAIN = LIMITS["hole-diameter"][2]     # mm: "most machine shops can accurately machine cavities and holes using tools down to 2.5 mm" (hubs-cnc)
SLIM = LIMITS["cavity-depth"][1]       # depth over cutter: "up to 30:1 is possible using specialized tooling" (hubs-cnc)
# "add space equal to at least four times the depth of the undercut between the machined wall and any other internal wall" (hubs-cnc). It agrees with
# the cutter: "the typical ratio between the cutting diameter and the diameter of the shaft is 2:1", so a cut u deep takes a head 4 u wide
UNDERCUT_ROOM = 4.0
TEE = 3.0                              # mm: "the width of an undercut can vary between 3mm and 40mm" (hubs-cnc)
NUT = 0.5 * NUTS[0][1]                 # mm: the smallest collet nut's radius
LEAN = math.tan(math.radians(20.0))    # a face this far off upright is a slope, a ball's or a chamfer's work
CLEAR = 0.25                           # mm: columns what another side clears is asked on
RISE = (FILM, 0.2)                     # mm up a wall that its lean is read over: the first for a wall lower than the second
FINE = 0.1 * FILM                      # sections are read to this
SAMPLES = 30000                        # points the undercuts are found with


class _Side:
    """The part seen from one side: u, v across it, w toward the tool."""

    def __init__(self, mesh, side, h):
        import manifold3d as m3

        from .interior import Columns
        a, s = self.side = side
        e = np.eye(3)
        self.R = np.array([e[(a + 1) % 3], e[(a + 2) % 3], e[a]] if s > 0 else [e[(a + 2) % 3], e[(a + 1) % 3], -e[a]])
        V = np.asarray(mesh.vertices) @ self.R.T
        self.lo, self.hi = V.min(0), V.max(0)
        self.solid = m3.Manifold(m3.Mesh(np.asarray(V, np.float32), np.asarray(mesh.faces, np.uint32))).simplify(FINE)
        N = np.asarray(mesh.face_normals) @ self.R[2]
        self.flat = N > 1 - 1e-6, V[np.asarray(mesh.faces)[:, 0], 2], np.asarray(mesh.area_faces)
        # how high each column stands, for the undercuts and for what a cutter has to stand out past
        n = np.ceil((self.hi - self.lo)[:2] / h).astype(int) + 4
        self.h, self.at0 = h, self.lo[:2] - np.array([1.5137, 1.5291]) * h       # off the part's own lines
        frame = {2: (*self.at0, h, *n)}
        c = Columns.of(_Turned(np.asarray(mesh.triangles) @ self.R.T), 2, frame)
        top = np.full(c.nu * c.nv, -np.inf)
        np.maximum.at(top, c.cell, c.hi)
        self.top = top.reshape(c.nu, c.nv)
        self._void, self._cut, self._low = {}, {}, None

    def levels(self):
        """Just over every floor the part has, and some between, highest first."""
        flat, w, area = self.flat
        key, k = np.unique(np.round(w[flat], 2), return_inverse=True)
        big = np.bincount(k, area[flat], len(key)) if len(key) else np.zeros(0)
        floors = key[np.argsort(-big)][: min(20, int((big > 0.2).sum()))]
        z = np.r_[floors + 4 * FINE, np.linspace(self.lo[2], self.hi[2], 14)[1:-1]]
        return np.unique(z[z < self.hi[2] - FILM])[::-1]

    def all_voids(self, levels):
        """`void` at each of these levels, highest first: each adds what stands between it and the last to one shadow."""
        import manifold3d as m3
        rest, over = self.solid, m3.CrossSection()
        for w in levels:
            slab, rest = rest.split_by_plane((0, 0, 1), float(w))
            over = over + slab.project()
            self._void[round(float(w), 3)] = self._clear_of(over)

    def _clear_of(self, shadow):
        import shapely
        m = 4 * NUT + self.hi[2] - self.lo[2]
        return shapely.box(*(self.lo[:2] - m), *(self.hi[:2] + m)).difference(_polygon(shadow)).simplify(FINE)

    def void(self, w):
        """Where a tool from this side is clear of everything above height w."""
        w = round(float(w), 3)
        if w not in self._void:
            self._void[w] = self._clear_of(self.solid.trim_by_plane((0, 0, 1), w).project())
        return self._void[w]

    def section(self, w):
        w = round(float(w), 3)
        if w not in self._cut:
            self._cut[w] = _polygon(self.solid.slice(w))
        return self._cut[w]

    def upright(self, points, w):
        """The share of these places that lie on a wall a cutter's side would touch at height w, not on a slope or a shadow's edge."""
        import shapely
        P = shapely.points(points)
        here, *over = (shapely.distance(P, self.section(z).boundary) for z in (w, *(w + r for r in RISE)))
        return float(((here < 2 * FINE) & np.any([d < r * LEAN + 2 * FINE for d, r in zip(over, RISE)], axis=0)).mean())

    def highest(self, uv, r):
        """The top of whatever stands within r of a place."""
        i, j = (np.asarray(uv) - self.at0) / self.h
        k = r / self.h + 1
        a, b = max(0, int(i - k)), max(0, int(j - k))
        g = self.top[a:int(i + k) + 1, b:int(j + k) + 1]
        u, v = np.ogrid[a:a + g.shape[0], b:b + g.shape[1]]
        return float(np.max(g, initial=-np.inf, where=(u - i) ** 2 + (v - j) ** 2 <= k * k))

    def needs(self, uv, w):
        """(the plain cutter that gets down to w here, how far it stands out of its nut)."""
        out = max(self.highest(uv, NUT) - w, 0.0)
        return max(PLAIN, out / REACH), out

    def clears(self, p):
        """Whether a plain cutter of the sizes on a shop's shelf takes out a point of the part's own frame, as `manufacture` has it cut."""
        k = max(1, int(CLEAR / self.h))
        h = k * self.h
        if self._low is None:
            top, tall = self.top[::k, ::k] / h, (self.hi[2] - self.lo[2])
            self._low = np.full(top.shape, np.inf)
            for d in (PLAIN, 0.5 * (PLAIN + CUTTERS[0]), *CUTTERS):
                long = REACH * d >= tall               # past this one a wider cutter only leaves more
                nut = 0.5 * next(n for c, n in NUTS if d <= c)
                self._low = np.minimum(self._low, h * cut_height(top, 0.5 * d / h, None if long else REACH * d / h, 0.0 if long else nut / h))
                if long:
                    break
        q = self.R @ p
        i, j = np.rint((q[:2] - self.at0) / h).astype(int)
        return not (0 <= i < self._low.shape[0] and 0 <= j < self._low.shape[1]) or bool(self._low[i, j] <= q[2])

    def world(self, u, v, w):
        return self.R.T @ np.array([u, v, w])


class _Turned:
    def __init__(self, triangles):
        self.triangles = triangles


def _polygon(section):
    """A manifold section as shapely has it: one polygon with its holes for each piece."""
    import shapely
    out = []
    for piece in section.decompose():
        rings = [q for q in piece.to_polygons() if len(q) > 2]
        if rings:
            size = [abs(shapely.Polygon(q).area) for q in rings]
            k = int(np.argmax(size))
            out.append(shapely.Polygon(rings[k], rings[:k] + rings[k + 1:]).buffer(0))
    return shapely.union_all(out)


def _open(void, r):
    """What a disc of radius r sweeps in `void`."""
    return void.buffer(-r, quad_segs=24).buffer(r, quad_segs=24)


def _off(g, p):
    """How far p is from g, and from nothing at all it is endlessly far."""
    return math.inf if g.is_empty else float(g.distance(p))


def _parts(g):
    return [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon" and q.area > FINE]


def _left(void, r):
    """Each place a cutter of radius r leaves in `void`: (kind, its own radius there, the spot, its middle, the region)."""
    import shapely
    from shapely.geometry import Point
    swept = _open(void, r)
    for q in _parts(void.difference(swept.buffer(FINE))):
        mid = shapely.maximum_inscribed_circle(q, FINE)
        c, s = Point(mid.coords[0]), mid.length
        # a slot is no wider than the disc that fits in its middle; in a corner a wider one still covers that place
        near = void.intersection(c.buffer(6 * s + 1.0))
        if s > FILM and _off(_open(near, 1.15 * s), c) > FINE:
            yield "slot", s, c, c, q
            continue
        ends = shapely.points(np.asarray(q.exterior.coords))
        far = ends[int(np.argmax(shapely.distance(ends, swept)))] if not swept.is_empty else c
        if _off(swept, far) <= FILM:
            continue
        near = void.intersection(far.buffer(6 * r))
        lo, hi = 0.0, r
        for _ in range(12):
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if _off(_open(near, m), far) <= 0.2 * FILM else (lo, m)
        yield "corner", lo, far, c, q


def _spots(side, others):
    """Corners, slots and holes that a plain cutter from `side` leaves, each at the lowest level it is found."""
    from shapely.geometry import Point
    found, levels = [], side.levels()
    side.all_voids(levels)
    for w in levels:
        void = side.void(w)
        top = side.hi[2] - w
        todo = [(void, 0.5 * max(PLAIN, top / REACH))]
        while todo:
            region, r = todo.pop()
            for kind, s, at, mid, q in _left(region, r):
                need, out = side.needs((mid.x, mid.y), w)
                if kind == "slot" and 2 * s >= need - 2 * FINE:
                    # wide enough: what is left are its own corners
                    todo.append((void.intersection(q.buffer(2 * s)), 0.98 * s))
                    continue
                swept = _open(void.intersection(q.buffer(3 * need)), 0.5 * need)
                left = _off(swept, at)
                if kind == "corner" and left <= FILM:
                    continue
                deep = side.highest((at.x, at.y), s + PLAIN if kind == "slot" else 1.0) - w
                # the walls that keep the cutter out: some of a slot's ends may slope, none of a corner's may
                edge = [p for p in np.asarray(q.exterior.segmentize(0.5 * s + FILM).coords) if _off(swept, Point(p)) > 2 * FINE]
                if deep < FILM or not edge or side.upright(edge[:: max(1, len(edge) // 24)], w) < (0.6 if kind == "slot" else 0.9):
                    continue
                here = side.world(mid.x, mid.y, w)
                up = side.world(mid.x, mid.y, w + 0.5 * deep)
                if any(o.clears(here if o.side[0] == side.side[0] else up) for o in others):
                    continue
                round_ = kind == "slot" and any(p.contains(mid) and p.area < 1.03 * math.pi * s * s for p in _parts(void))
                row = {"kind": "hole" if round_ else kind, "from": _label(side.side), "radius" if kind == "corner" else "width": s if kind == "corner" else 2 * s,
                       "depth": deep, "standsOut": out, "needs": need, "at": side.world(at.x, at.y, w), "_q": q}
                if kind == "corner":
                    row["left"] = left
                same = [f for f in found if f["_q"].distance(q) < FILM]
                if kind == "corner" and any(f["kind"] != "corner" for f in same):
                    continue                          # a corner of a slot that is too narrow as it is
                found = [f for f in found if f["_q"].distance(q) >= FILM] + [row]
    return found


def _once(up, down, axis):
    """What goes through from side to side is found from both, and is one feature: the deeper of the two."""
    def same(a, b):
        across = np.delete(a["at"] - b["at"], axis)
        gap = a["at"][axis] - b["at"][axis]            # from the floor one end reaches to the floor the other does
        return np.linalg.norm(across) < max(a.get("width", 0), b.get("width", 0), 2 * FILM) and -a["depth"] - b["depth"] - FILM < gap < FILM * 4
    both = [(a, b) for a in up for b in down if same(a, b)]
    drop = {id(a if a["depth"] < b["depth"] else b) for a, b in both}
    return [q for q in up + down if id(q) not in drop]


def _undercuts(mesh, sides):
    """Surface no side sees, in pieces: {area, depth (sideways, under what hides it), room beside it, height, from, tilt, at}."""
    import scipy.sparse as sp
    import trimesh
    from scipy.spatial import cKDTree
    P, f = trimesh.sample.sample_surface(mesh, SAMPLES, seed=0)[:2]
    N = mesh.face_normals[f]
    seen = np.zeros(len(P), bool)
    for t in sides:
        Q = (P + 2 * FILM * N) @ t.R.T
        low = ndimage.minimum_filter(t.top, 3)
        i, j = (np.rint((Q[:, k] - t.at0[k]) / t.h).astype(int).clip(0, low.shape[k] - 1) for k in (0, 1))
        seen |= (N @ t.R[2] >= -0.01) & (Q[:, 2] >= low[i, j] - FILM)
    P, N = P[~seen], N[~seen]
    if not len(P):
        return []
    each = float(mesh.area) / SAMPLES
    pairs = cKDTree(P).query_pairs(3 * math.sqrt(each), output_type="ndarray")
    g = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P)))
    tag = sp.csgraph.connected_components(g, directed=False)[1]
    out = []
    for k in np.flatnonzero(np.bincount(tag) >= 4):
        q, n = P[tag == k], N[tag == k]
        some = np.arange(0, len(q), max(1, len(q) // 40))
        tilt = _tilt(sides[0], q[some[::3]], n[some[::3]])
        if tilt is not None:
            k = int(np.argmax(np.abs(tilt)))
            if math.hypot(*np.delete(tilt, k)) / abs(tilt[k]) * np.ptp(q[:, k]) < FILM:
                continue                              # straight along a side, but for less than the part is milled to
        ways = [x for x in (_beside(t, q[some] @ t.R.T) for t in sides) if x]
        # the shallowest way in that has room, or the roomiest
        best = min(ways, key=lambda x: (0, x["depth"]) if x["room"] >= UNDERCUT_ROOM * x["depth"] else (1, -x["room"] / x["depth"]),
                   default={"from": None, "depth": None, "room": None, "height": None})
        out.append({**best, "kind": "undercut", "area": len(q) * each, "tilt": tilt, "at": q[len(q) // 2]})
    return out


def _beside(t, X):
    """How far points no side sees lie sideways under what hides them from side `t`, and how much room a cutter that comes down there has
    beside them. None where a wall is in the way."""
    import shapely
    from shapely.geometry import MultiPoint, Point
    far = [Point(x) for x in X[:, :2]]
    low, high = X[:, 2].min(), X[:, 2].max()
    mid = 0.5 * (low + high)
    even = round(4 * mid) / 4 + FINE                  # many pieces share such a level, and its section
    for w in (even if low < even < high else mid + FINE, float(np.median(X[:, 2])) + FINE):
        void, solid = t.void(w), t.section(w)
        ways = shapely.shortest_line(void, far)
        free = np.array([shapely.intersection(x, solid).length < 2 * FILM for x in ways])
        if free.mean() > 0.5:                         # (a few lie behind the corner of the opening)
            break
    else:
        return None
    far = [p for p, ok in zip(far, free) if ok]
    away = np.array([x.length for x in ways])[free]
    u = float(np.percentile(away, 95))
    if u < 2 * t.h:
        return None
    p = far[int(np.argmin(np.abs(away - u)))]
    near = void.intersection(MultiPoint(far).buffer(4 * UNDERCUT_ROOM * u))
    lo, hi = 0.0, 2 * UNDERCUT_ROOM * u
    for _ in range(10):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if _off(_open(near, m), p) <= u + FILM else (lo, m)
    return {"from": _label(t.side), "depth": u, "room": 2 * lo, "height": float(np.ptp(X[:, 2]))}


def _tilt(side, P, N, n=150):
    """A direction in which every one of these points leaves the part in a straight line, or None. The sides and a bore's own axis are tried first."""
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    t = math.pi * (1 + math.sqrt(5)) * k
    D = np.column_stack([np.sqrt(1 - z * z) * np.cos(t), np.sqrt(1 - z * z) * np.sin(t), z])
    axis = np.linalg.svd(N)[2][2]
    D = np.vstack([np.eye(3), -np.eye(3), axis, -axis, D])
    far = 2 * float(np.linalg.norm(side.hi - side.lo))
    for d in D[(N @ D.T > -0.01).all(0)]:
        A = (P + 2 * FILM * N) @ side.R.T
        if not any(len(side.solid.ray_cast(a, a + far * side.R @ d)) for a in A):
            return d
    return None


def _judge(q):
    """(verdict, why, fix, source) of one feature."""
    hubs = "hubs-cnc"
    if q["kind"] == "undercut":
        u, room = q["depth"], q["room"]
        if q["tilt"] is not None:
            return "warn", f"{q['area']:.3g} mm^2 is seen from no side, only along ({', '.join(f'{x:.2g}' for x in q['tilt'])}): it needs a tilted set-up", "turn it to face a side", "geometry"
        if u is None:
            return "fail", f"{q['area']:.3g} mm^2 no cutter reaches: no side sees it, and no opening is beside it", "open it to one side", "geometry"
        small = f", lower than the {TEE:g} mm of a standard one" if q["height"] < TEE else ""
        if room >= UNDERCUT_ROOM * u:
            return "warn", f"an undercut {u:.2g} mm deep: takes a T-slot cutter {max(q['height'], 0.1):.2g} mm high{small}", "open it to one side", hubs
        return ("fail", f"an undercut {u:.2g} mm deep with {room:.2g} mm of room beside it: a T-slot cutter needs {UNDERCUT_ROOM:g} times its depth",
                f"give it {UNDERCUT_ROOM * u:.2g} mm of room, or open it to one side", hubs)
    deep, out, need = q["depth"], q["standsOut"], q["needs"]
    if q["kind"] == "corner":
        what = "a sharp inside corner" if q["radius"] < FILM else f"an inside corner of R{q['radius']:.2g}"
        return ("warn", f"{what}, {deep:.3g} mm deep: a {need:.2g} mm cutter, which stands out {out:.3g} mm, leaves {q['left']:.2g} mm in it",
                f"draw it R{max(0.5 * need, deep / LIMITS['corner-radius'][2]):.2g}", "protolabs-milling" if q["radius"] < FILM else hubs)
    wide = q["width"]
    if q["kind"] == "hole":
        (_, hard, soft, _), (_, far, near, _) = LIMITS["hole-diameter"], LIMITS["hole-depth"]
        bad = wide < hard - 2 * FINE or deep / wide > far
        return ("fail" if bad else "warn", f"a bore {wide:.2g} mm wide, {deep:.3g} mm deep, {deep / wide:.2g} times its width: a shop drills from {hard:g} mm wide, best "
                f"from {soft:g}, and {near:g} widths deep, {far:g} at the most", f"open it to {max(hard if bad else soft, deep / near):.2g} mm, or make it shallower", hubs)
    bad = out / wide > SLIM
    return ("fail" if bad else "warn", f"a slot {wide:.2g} mm wide, {deep:.3g} mm deep: its cutter stands out {out / wide:.2g} times its width"
            + (f", past the {SLIM:g} that can be had" if bad else f", {REACH:g} is plain" if out / wide > REACH else f", and under {PLAIN:g} mm is micro-machining"),
            f"open it to {need:.2g} mm, or make it shallower", hubs)


def read(mesh, material=None, walls: bool = True) -> dict:
    """{ok, features: [{kind, verdict (fail or warn), why, fix, at, count, all (every place of the same feature), its figures in mm, source}], counts, sources}.
    `mesh`: one closed solid. `walls`: also read the walls too thin for the material (`interior` has a row of its own for them)."""
    if not mesh.is_volume:
        raise ValueError("a milled part is read as one closed solid, and this mesh is not one")
    h = float(np.clip(np.ptp(mesh.bounds, axis=0).max() / 400, FILM, 0.25))
    sides = [_Side(mesh, d, h) for d in AXIS_DIRECTIONS]

    found = []
    for k in range(0, 6, 2):
        found += _once(*(_spots(t, [o for o in sides if o is not t]) for t in sides[k:k + 2]), k // 2)
    found += _undercuts(mesh, sides)
    if walls:
        from .interior import too_thin, wall_limit
        need = wall_limit(material)
        for u in too_thin(mesh, need).get("unformed") or []:
            found.append({"kind": "wall", "width": float(u["wallMm"]), "at": np.array(u["at"], float), "verdict": "fail", "source": "hubs-cnc",
                          "why": f"a wall {u['wallMm']:.2g} mm thick, {need:g} at the least", "fix": f"thicken it to {need:g} mm"})
    rows = {}
    for q in found:
        if "why" not in q:
            q["verdict"], q["why"], q["fix"], q["source"] = _judge(q)
        at = [round(float(x), 2) + 0.0 for x in q["at"]]
        q = {k: round(v, 2) if isinstance(v, float) else v.round(3).tolist() if isinstance(v, np.ndarray) else v for k, v in q.items() if k[0] != "_" and v is not None}
        key = len(rows) if "tilt" in q else (q["kind"], q["verdict"], q.get("from"), *(round(q.get(k, 0), 1) for k in ("radius", "width", "depth")))
        if key in rows:
            rows[key]["all"].append(at)
        else:
            rows[key] = {**q, "at": at, "all": [at]}
    rows = sorted(({**q, "count": len(q["all"])} for q in rows.values()), key=lambda q: (q["verdict"], q["kind"], -q.get("depth", 0)))
    counts = {v: sum(q["count"] for q in rows if q["verdict"] == v) for v in ("fail", "warn")}
    return {"ok": not counts["fail"], "features": rows, "counts": counts, "sources": {q["source"]: SOURCES[q["source"]] for q in rows}}


def main(argv=None):
    import argparse
    import json

    import trimesh
    ap = argparse.ArgumentParser(prog="python -m loadpath.interiormill", description=__doc__.strip().splitlines()[0])
    ap.add_argument("mesh", help="one closed part, mm (STL, 3MF, OBJ...)")
    ap.add_argument("--material")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    r = read(trimesh.load(a.mesh, force="mesh"), a.material)
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        for q in r["features"]:
            print(f"{q['verdict']:5}{q['count']:3} x {q['kind']:9} at {q['at']}: {q['why']}. Fix: {q['fix']}")
        print(f"{r['counts']['fail']} past what a mill can do, {r['counts']['warn']} past a plain cutter")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
