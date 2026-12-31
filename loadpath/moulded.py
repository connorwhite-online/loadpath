"""Injection-moulded parts designed from their loads: one even wall, drafted ribs and bosses on it, a parting line.

    python -m loadpath.moulded study.json --resin nylon --pull z --out out      (docs/MOULDED.md)

Two families, both a `Tray` (a wall with a skirt, ribs and bosses, drawn as exact lines and arcs, then drafted
pockets cut from one solid):

- lever: loads sit in bores along the pull. The wall is at half height with the skirt on both sides of it, parted at
  its middle. With the wall at one face instead, the section is a channel whose shear centre is off the load, and it
  twists: the cast arm link bent 1.22 mm that way and 0.39 mm this way at the same mass (tetrahedra).
- cover: a load on the visible face, screws round it. Ribs are chosen from a net of candidates by the loads.

`Quick` reads mass, stress and deflection on `wallfem` with adjoint slopes; `design` then reads the exact solid on
tetrahedra (`crosscheck`), corrects, and searches again. Only the tetrahedra decide whether a part passes.

Figures and where they come from: rib root over wall 0.6, 0.5 degrees least draft and the wall range per resin are
`dfm_process.LIMITS` and `RESIN_WALLS`. Assumed here: 1 degree of draft on ribs and skirt; a rib's tip is no thinner
than the resin's least wall, so it fills; a root fillet of a quarter of the wall (no source; Ticona gives only a least
radius of 0.13 mm). A study's safety factor is on the datasheet's short-term strength: Ticona "Designing With Plastic"
table 7.01 (read 2026-12-31) allows 25 to 50 % of it for a load that is not critical and comes and goes, less for one
that stays. Fibre direction, weld lines, warp and creep are not modelled.

Checked against (tests/test_moulded.py): the mould rules of `dfm_process` on the written solid; tetrahedra for the
quick model; finite steps for its slopes; random rib layouts for the drawing.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Boss:
    """A post on the wall: `bore` through (or blind from the open side when `blind`), `od` outside at the wall."""
    x: float
    y: float
    bore: float
    od: float
    height: float | None = None      # above the visible face; None: as tall as the ribs there
    blind: bool = False


@dataclass
class Tray:
    """A wall with everything on one side of it, in its own frame: the visible face is z = 0, the mould opens
    along z, the parting line runs round the open rim."""
    outline: list                    # corner points of the visible face, mm
    wall: float
    depth: float
    web: float = 0.0                 # height of the wall's underside: > 0 puts ribs on both sides of it
    corner: float = 6.0              # outline corner radius, outside
    ribs: list = field(default_factory=list)      # ((x, y), (x, y)) centre lines
    bosses: list = field(default_factory=list)
    heights: list | None = None      # while searching: the share of the room each rib takes (build draws whole ones)
    ratio: float = 0.6               # rib root over wall
    draft: float = 1.0
    root: float | None = None        # fillet at the foot of every rib and wall; None: a quarter of the wall
    rim: tuple | None = None         # ((dx, dy), [(s, height), ...]): the rim's height along a direction, smooth


# ---- the plan, in exact lines and arcs ----------------------------------------------

@dataclass
class _Line:
    p: np.ndarray
    n: np.ndarray                    # unit, into the open side

    def f(self, x):
        return float((x - self.p) @ self.n), self.n

    def foot(self, x):
        return x - self.n * self.f(x)[0]


@dataclass
class _Arc:
    c: np.ndarray
    r: float
    s: float                         # +1: the open side is outside the circle, -1: inside

    def f(self, x):
        d = x - self.c
        q = float(np.linalg.norm(d))
        return self.s * (q - self.r), self.s * d / max(q, 1e-12)

    def foot(self, x):
        d = x - self.c
        return self.c + d * self.r / np.linalg.norm(d)


LEAST_DRAFT = 0.5                    # degrees (dfm_process.LIMITS)
SEGMENTS = 256                       # to a quarter circle, while the plan is found; what is drawn is exact


def _nest(a, b, x, r):
    """Centre of the circle of radius r on the open side of both, starting from x."""
    for _ in range(30):
        (fa, na), (fb, nb) = a.f(x), b.f(x)
        dx = np.linalg.lstsq(np.array([na, nb]), np.array([r - fa, r - fb]), rcond=None)[0]
        x = x + dx
        if np.abs(dx).max() < 1e-11:
            break
    return x


def _outline(points, corner, inset=0.0):
    """The outline moved in by `inset`: its lines, its corner arcs and the polygon they enclose."""
    from shapely.geometry import Polygon

    P = np.asarray(points, float)
    if Polygon(P).exterior.is_ccw is False:
        P = P[::-1]
    n = len(P)
    R = np.broadcast_to(np.asarray(corner, float), (n,)) if np.ndim(corner) == 0 else np.asarray(corner, float)
    lines = []
    for i in range(n):
        d = P[(i + 1) % n] - P[i]
        d = d / np.linalg.norm(d)
        lines.append(_Line(P[i], np.array([-d[1], d[0]])))
    arcs = []
    for i in range(n):
        a, c = lines[i - 1], lines[i]
        hollow = a.n[0] * c.n[1] - a.n[1] * c.n[0] < 0            # a corner that turns into the part
        k = -1.0 if hollow else 1.0
        centre = _nest(a, c, P[i] + (a.n + c.n) * k * R[i] / (1 + a.n @ c.n), k * R[i])
        arcs.append(_Arc(centre, R[i] + inset if hollow else R[i] - inset, 1.0 if hollow else -1.0))
    lines = [_Line(q.p + q.n * inset, q.n) for q in lines]
    pts = []
    for i in range(n):
        a, c, q = lines[i - 1], lines[i], arcs[i]
        if q.r <= 1e-9:
            pts.append(_nest(a, c, P[i], 0.0))
            continue
        u, v = a.foot(q.c), c.foot(q.c)
        t0, t1 = (math.atan2(*(w - q.c)[::-1]) for w in (u, v))
        t1 = t0 + (t1 - t0 + math.pi) % (2 * math.pi) - math.pi
        pts += [q.c + q.r * np.array([math.cos(t), math.sin(t)]) for t in np.linspace(t0, t1, SEGMENTS + 1)]
    # a round end is two corners on one circle with nothing straight between them
    lines = [q for i, q in enumerate(lines) if np.linalg.norm(q.foot(arcs[i].c) - q.foot(arcs[(i + 1) % n].c)) > 1e-6]
    round_ends = []
    for q in arcs:
        if q.r > 1e-9 and not any(np.linalg.norm(q.c - o.c) < 1e-6 and abs(q.r - o.r) < 1e-6 for o in round_ends):
            round_ends.append(q)
    return lines + round_ends, Polygon(pts)


def _cells(tray, w, inset, r, grow=0.0):
    """The open cells between skirt, ribs and bosses at the wall, every corner r round: [[(kind, ...), ...]] loops
    of ("line", p, q) and ("arc", p, mid, q)."""
    from shapely.geometry import LineString, Point

    prims, room = _outline(tray.outline, tray.corner, inset)
    solid = []
    for p, q in tray.ribs:
        p, q = np.asarray(p, float), np.asarray(q, float)
        d = (q - p) / np.linalg.norm(q - p)
        n = np.array([-d[1], d[0]])
        prims += [_Line(p + n * w / 2, n), _Line(p - n * w / 2, -n), _Line(p, -d), _Line(q, d)]
        solid.append(LineString([p, q]).buffer(w / 2, cap_style="flat"))
    for s in tray.bosses:
        c = np.array([s.x, s.y])
        prims.append(_Arc(c, s.od / 2, 1.0))
        solid.append(Point(c).buffer(s.od / 2, quad_segs=SEGMENTS))
    for g in solid:
        room = room.difference(g)
    room = room.buffer(-r, quad_segs=SEGMENTS).buffer(r, quad_segs=SEGMENTS)
    cells = []
    for g in getattr(room, "geoms", [room]):
        if g.is_empty or g.area < math.pi * r * r * 1.01:
            continue
        cells.append([_exact(ring, prims, r) for ring in (g.exterior, *g.interiors)])
    return cells, room


def _turn(pts):
    """Degrees a run turns through, end to end."""
    E = np.diff(pts, axis=0)
    E = E[np.linalg.norm(E, axis=1) > 1e-9]
    a, c = E[:-1], E[1:]
    return abs(math.degrees(np.arctan2(a[:, 0] * c[:, 1] - a[:, 1] * c[:, 0], (a * c).sum(axis=1)).sum()))


def _bend(E, reach):
    """Curvature of a closed polygon at each edge, over `reach` either way (0 on an edge longer than that)."""
    long = np.linalg.norm(E, axis=1)
    F = np.roll(E, -1, axis=0)
    turn = np.arctan2(E[:, 0] * F[:, 1] - E[:, 1] * F[:, 0], (E * F).sum(axis=1))      # at the end of each edge
    n, out = len(E), np.zeros(len(E))
    for i in range(n):
        if long[i] > reach:
            continue
        span, angle = long[i], 0.0
        for step in (1, -1):
            j, gone = i, long[i] / 2
            while gone < reach:
                k = (j + step) % n
                a = turn[j] if step == 1 else turn[k]
                if long[k] > reach or abs(a) > 0.5 or k == i:
                    break
                angle, gone, span, j = angle + a, gone + long[k], span + long[k], k
        out[i] = angle / span
    return out


def _centre(pts):
    """Of the circle these points lie on."""
    p0, p1, p2 = pts[0], pts[len(pts) // 2], pts[-1]
    return np.linalg.solve(2 * np.array([p1 - p0, p2 - p0]), np.array([p1 @ p1 - p0 @ p0, p2 @ p2 - p0 @ p0]))


def _exact(ring, prims, r):
    X = np.asarray(ring.coords)[:-1]
    M = 0.5 * (X + np.roll(X, -1, axis=0))
    tag = np.full(len(M), -1)
    best = np.full(len(M), 0.015 * r)            # (GEOS simplifies a buffer by a hundredth of its width)
    E = np.roll(X, -1, axis=0) - X
    bend = _bend(E, 0.15 * r)
    E /= np.maximum(np.linalg.norm(E, axis=1), 1e-12)[:, None]
    for k, q in enumerate(prims):                               # on it, and along it
        if isinstance(q, _Line):
            d, across = np.abs((M - q.p) @ q.n), np.abs(E @ q.n)
        else:
            u = M - q.c
            d, across = np.abs(np.linalg.norm(u, axis=1) - q.r), np.abs((E * u).sum(axis=1)) / q.r
        d = np.where(across < 0.1, d, np.inf)
        hit = d < best
        tag[hit], best[hit] = k, d[hit]
    tag[np.abs(bend * r - 1.0) < 0.25] = -1                     # bends like a corner: it only brushes past a side
    # runs of one label round the loop
    if (tag == tag[0]).all():
        q = prims[tag[0]] if tag[0] >= 0 else None
        c, rad = (q.c, q.r) if q is not None else (X.mean(axis=0), r)
        return [("circle", c, rad)]
    s0 = next(i for i in range(len(tag)) if tag[i] != tag[i - 1])
    X, M, tag = (np.roll(a, -s0, axis=0) for a in (X, M, tag))
    cut = [0] + [i for i in range(1, len(tag)) if tag[i] != tag[i - 1]] + [len(tag)]
    Y = np.vstack([X, X[:1]])
    runs = []                                                   # [label, points along it]
    for i, k in zip(range(len(cut) - 1), (int(tag[a]) for a in cut)):
        pts = Y[cut[i]:cut[i + 1] + 1]
        if k < 0 and (len(pts) < 3 or _turn(pts) < 2.0):
            continue                                            # a stray edge where two labels meet
        if runs and runs[-1][0] == k:
            runs[-1][1] = np.vstack([runs[-1][1], pts])
        else:
            runs.append([k, pts])
    if len(runs) > 1 and runs[0][0] == runs[-1][0]:
        runs[0][1] = np.vstack([runs.pop()[1], runs[0][1]])
    i = 0
    while len(runs) > 3 and i < len(runs):                      # one corner, brushing past a side it does not touch
        a, c = runs[i - 1], runs[(i + 1) % len(runs)]
        if runs[i][0] >= 0 and a[0] < 0 and c[0] < 0 and np.linalg.norm(_centre(a[1]) - _centre(c[1])) < 0.1 * r:
            runs[i - 1] = [-1, np.vstack([a[1], runs[i][1], c[1]])]
            for j in sorted((i, (i + 1) % len(runs)), reverse=True):
                runs.pop(j)
            i = 0
        else:
            i += 1
    while True:
        n = len(runs)
        joints, arcs = _joints(runs, prims, r)
        # a side too short for two corners to leave any of it: the ball rests on its neighbours instead
        slack = []
        for i, (k, pts) in enumerate(runs):
            beside = (runs[i - 1][0] < 0) + (runs[(i + 1) % n][0] < 0)
            along = (joints[i] - joints[i - 1]) @ _unit(pts[-1] - pts[0])
            if k >= 0 and beside and _turn(pts) < 120.0 and along < 0.1 * r:
                slack.append((along, i, beside))
        if not slack or n < 5:
            break
        _, i, beside = min(slack)
        if beside == 2:
            j = (i + 1) % n
            runs[i - 1] = [-1, np.vstack([runs[i - 1][1], runs[i][1], runs[j][1]])]
            runs = [q for m, q in enumerate(runs) if m not in (i, j)]
        else:
            runs.pop(i)
    out = []
    for i, (k, pts) in enumerate(runs):
        u, v = joints[i - 1], joints[i]
        if np.linalg.norm(u - v) < 1e-3 * r and _turn(pts) < 120.0:    # a stray edge of another side, no length to it
            joints[i] = u
            continue
        if k < 0:
            out.append(("arc", u, arcs[i], v))
        elif isinstance(prims[k], _Line):
            out.append(("line", u, v))
        else:
            out.append(("arc", u, prims[k].foot((u + v) / 2 if _turn(pts) < 120.0 else pts[len(pts) // 2]), v))
    return out


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _joints(runs, prims, r):
    """Where each run ends, and the middle of each corner, from the exact sides."""
    n = len(runs)
    joints, arcs = [None] * n, {}
    for i, (k, pts) in enumerate(runs):
        if k >= 0:
            continue
        if runs[i - 1][0] < 0 or runs[(i + 1) % n][0] < 0:
            raise ValueError(f"no straight between two corners near {pts[0].round(2).tolist()}: the cell is too small")
        a, c = prims[runs[i - 1][0]], prims[runs[(i + 1) % n][0]]
        o = _nest(a, c, _centre(pts), r)
        joints[i - 1], joints[i] = a.foot(o), c.foot(o)
        arcs[i] = o + r * _unit((joints[i - 1] + joints[i]) / 2 - o if _turn(pts) < 120.0 else pts[len(pts) // 2] - o)
    for i, (k, pts) in enumerate(runs):
        if joints[i] is None:                                   # tangent already: a skirt's side into its corner
            joints[i] = prims[k].foot(pts[-1])
    return joints, arcs


def _wire(b, loop):
    z = lambda p: (float(p[0]), float(p[1]))
    if loop[0][0] == "circle":
        _, c, r = loop[0]
        return b.Wire([b.Edge.make_circle(r, b.Plane(origin=(*z(c), 0)))])
    edges = [b.Edge.make_line(z(e[1]), z(e[2])) if e[0] == "line" else
             b.Edge.make_three_point_arc(z(e[1]), z(e[2]), z(e[3])) for e in loop]
    return b.Wire(edges)


def _face(b, loops):
    f = b.Face(_wire(b, loops[0]), [_wire(b, q) for q in loops[1:]])
    return -f if f.normal_at().Z < 0 else f


# ---- the solid ----------------------------------------------------------------------

def build(t: Tray):
    """The tray as a build123d solid. A plan can hit a size at which a corner's arc has no length and the kernel gives
    up (1 in 24 wall sizes of the cover in docs/MOULDED.md); unless the study set the foot fillet, one up to a fifth
    smaller is then drawn."""
    root = t.root if t.root is not None else 0.25 * t.wall
    for less in (1.0, 0.95, 0.9, 0.8):
        try:
            return _solid(t, less * root)
        except Exception:                                       # OpenCascade's errors share no other class
            if t.root is not None or less == 0.8:
                raise


def _solid(t: Tray, root):
    import build123d as b

    tan = math.tan(math.radians(t.draft))
    prims, room = _outline(t.outline, t.corner)
    base = _face(b, [_exact(room.exterior, prims, 1.0)])
    two = t.web > 0
    part = t.web + t.wall / 2 if two else 0.0                   # height of the parting plane round the outside
    if two:
        solid = b.Pos(0, 0, part) * (b.extrude(base, t.depth - part, taper=t.draft)
                                     + b.extrude(base, -part, taper=t.draft))
        inset = t.wall + t.wall / 2 * tan
    else:                                                       # the skirt leans out with the draft: even all the way
        solid = b.extrude(base, t.depth, taper=-t.draft)
        inset = t.wall / math.cos(math.radians(t.draft)) - t.wall * tan
    cells, _ = _cells(t, t.ratio * t.wall, inset, 1.05 * root)
    pockets = []
    for c in cells:
        f = _face(b, c)
        sides = [(t.web + t.wall, t.depth - t.web - t.wall)] + ([(-t.web, t.web)] if two else [])
        for z, h in sides:
            p = b.Pos(0, 0, abs(z)) * b.extrude(f, h + 1.0, taper=-t.draft)
            p = b.fillet(p.edges().group_by(b.Axis.Z)[0], root)
            if z < 0:
                p = b.mirror(p, b.Plane.XY.offset(abs(z)))
            pockets.append(p)
    solid = solid - pockets
    if not two:
        solid = b.fillet(solid.edges().group_by(b.Axis.Z)[0], min(root + t.wall, 0.9 * float(np.min(t.corner))))
    up = (b.Align.CENTER, b.Align.CENTER, b.Align.MIN)
    pin = math.tan(math.radians(LEAST_DRAFT))                   # a bore is as near its size as the mould allows
    for s in t.bosses:
        top = s.height if s.height is not None else t.depth
        for z, h in ([(part, t.depth - part), (-part, part)] if two else
                     [(t.wall if s.blind else 0.0, t.depth - (t.wall if s.blind else 0.0))]):
            cone = b.Cone(s.bore / 2, s.bore / 2 + h * pin, h, align=up)
            solid = solid - b.Pos(s.x, s.y, abs(z)) * (b.mirror(cone, b.Plane.XY) if z < 0 else cone)
        if top < t.depth:
            solid = solid - b.Pos(s.x, s.y, top) * b.Cylinder(s.od / 2, t.depth, align=up)
    if t.rim is not None:
        above = _above(b, t)
        solid = solid - above
        if two and t.web > 0:                                   # the same on the other side of the web
            solid = solid - b.mirror(above, b.Plane.XY.offset(part))
    return solid


def _above(b, t):
    """Everything over the rim's profile."""
    d = _unit(np.asarray(t.rim[0], float))
    P = np.asarray(t.outline, float)
    s, n = P @ d, P @ np.array([-d[1], d[0]])
    far = t.depth                                               # clear of the walls' lean
    q = np.asarray(t.rim[1], float)
    q = np.vstack([[s.min() - far, q[0, 1]], q, [s.max() + far, q[-1, 1]]])
    q = q[np.concatenate([[True], np.diff(q[:, 0]) > 1e-6])]
    curve = b.Spline(*[(float(u), float(v)) for u, v in q], tangents=[(1, 0), (1, 0)])
    top = 2 * t.depth + far
    f = b.make_face(curve + b.Polyline((float(q[-1, 0]), float(q[-1, 1])), (float(q[-1, 0]), top),
                                       (float(q[0, 0]), top), (float(q[0, 0]), float(q[0, 1]))))
    side = b.Plane(origin=tuple(np.array([-d[1], d[0]]) * (n.max() + far)) + (0.0,), x_dir=(*d, 0.0),
                   z_dir=(d[1], -d[0], 0.0))
    return b.extrude(side * f, float(n.max() - n.min() + 2 * far))


# ---- from a study -------------------------------------------------------------------

AXES = {"+x": ((0, 1, 0), (0, 0, 1), (1, 0, 0)), "+y": ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
        "+z": ((1, 0, 0), (0, 1, 0), (0, 0, 1)), "-x": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
        "-y": ((1, 0, 0), (0, 0, 1), (0, -1, 0)), "-z": ((0, 1, 0), (1, 0, 0), (0, 0, -1))}


@dataclass
class Brief:
    """What the part has to join, in the tray's frame: `R @ x + at` takes a tray point into the study."""
    study: dict
    R: np.ndarray
    at: np.ndarray
    room: tuple                      # (x0, y0, x1, y1, height) of the design space
    bores: list                      # (id, x, y, radius)


def brief(study: dict, pull="+z") -> Brief:
    """Read a study's box design space and the pins through it. `pull` is the way the ribs open: the visible face
    looks the other way."""
    e = np.array(AXES[pull if pull[0] in "+-" else "+" + pull], float)          # rows: the tray's axes in the study
    boxes = [s for s in study["designSpace"] if s["type"] == "box"]
    if len(boxes) != 1 or len(study["designSpace"]) != 1:
        raise ValueError("a moulded part is drawn in one box design space")
    c = np.array([boxes[0]["min"], boxes[0]["max"]], float) @ e.T
    lo, hi = c.min(axis=0), c.max(axis=0)
    bores = []
    for k in study.get("keepOut", ()):
        s = k["shape"]
        if s["type"] == "cylinder":
            if "p0" in s:
                p0, p1 = np.array(s["p0"], float), np.array(s["p1"], float)
            else:
                a = np.array(AXES["+" + s.get("axis", "z")][2], float) * s["length"] / 2
                p0, p1 = np.array(s["center"], float) - a, np.array(s["center"], float) + a
            p0, p1 = e @ p0 - lo, e @ p1 - lo
            if np.linalg.norm((p1 - p0)[:2]) < 1e-6 * abs(p1[2] - p0[2]):
                if min(p0[2], p1[2]) > 1e-6 or max(p0[2], p1[2]) < hi[2] - lo[2] - 1e-6:
                    raise ValueError(f"keep-out {k['id']!r} stops inside the part: only bores right through are drawn")
                bores.append((k["id"], float(p0[0]), float(p0[1]), float(s["r"])))
                continue
        raise ValueError(f"keep-out {k['id']!r} is not a bore along the pull: a straight-pull mould cannot leave it")
    return Brief(study, e.T, e.T @ lo, (0.0, 0.0, *(hi - lo)), bores)


def hull(circles, offsets=()):
    """Corners and corner radii of the tightest band round these circles [(x, y, r), ...], going round them
    anticlockwise. `offsets` moves the middle of each side out (+) or in (-), the band still touching every circle."""
    from shapely.geometry import Point
    from shapely.ops import unary_union

    ring = unary_union([Point(x, y).buffer(r, quad_segs=64) for x, y, r in circles]).convex_hull
    M = np.asarray(ring.exterior.coords)[:-1]
    if ring.exterior.is_ccw is False:
        M = M[::-1]
    C = np.array([c[:2] for c in circles], float)
    rad = np.array([c[2] for c in circles], float)
    order = []
    for m in M:
        k = int(np.argmin(np.abs(np.linalg.norm(C - m, axis=1) - rad)))
        if not order or order[-1] != k:
            order.append(k)
    if order[0] == order[-1] and len(order) > 1:
        order.pop()

    def tangent(p, rp, q, rq):                                  # n points out: n.p + rp = n.q + rq
        u = _unit(q - p)
        s = (rp - rq) / np.linalg.norm(q - p)
        n = u * s + np.array([u[1], -u[0]]) * math.sqrt(1 - s * s)
        return n, float(n @ p + rp)
    stops = []                                                  # (centre, radius, corner radius)
    for i, k in enumerate(order):
        j = order[(i + 1) % len(order)]
        stops.append((C[k], rad[k], rad[k]))
        off = offsets[i] if i < len(offsets) else 0.0
        if abs(off) > 0.05:
            n, c = tangent(C[k], rad[k], C[j], rad[j])
            a, z = C[k] + n * rad[k], C[j] + n * rad[j]
            L = float(np.linalg.norm(z - a))
            stops.append(((a + z) / 2 + n * off, 0.0, 0.18 * L * L / abs(off)))
    N = len(stops)
    lines = [tangent(*stops[i][:2], *stops[(i + 1) % N][:2]) for i in range(N)]
    corners, radii = [], []
    for i, (p, r, fillet) in enumerate(stops):
        (n0, c0), (n1, c1) = lines[i - 1], lines[i]
        if r == 0.0:
            corners.append(p), radii.append(fillet)
        elif n0 @ n1 < math.cos(math.radians(150.0)):           # an end that nearly doubles back: two corners
            m = _unit(np.array([n0[1], -n0[0]]) * -1 + np.array([n1[1], -n1[0]]))
            corners += [np.linalg.solve([n0, m], [c0, m @ p + r]), np.linalg.solve([m, n1], [m @ p + r, c1])]
            radii += [fillet] * 2
        else:
            corners.append(np.linalg.solve([n0, n1], [c0, c1])), radii.append(fillet)
    return [tuple(map(float, p)) for p in corners], [float(r) for r in radii]


def mesh_of(solid, b: Brief, tolerance=0.02):
    """The solid as a trimesh where the study has it."""
    import trimesh

    v, f = solid.tessellate(tolerance, 0.2)
    v = np.array([tuple(p) for p in v]) @ b.R.T + b.at
    if np.linalg.det(b.R) < 0:
        f = [q[::-1] for q in f]
    return trimesh.Trimesh(v, f, process=True)


# ---- read on the exact solid --------------------------------------------------------

def element(t: Tray, volume: float) -> float:
    """Tetrahedron size that holds the tray's thinnest rib or boss wall at its tip, or the finest that fits in memory.
    A cover with 1.45 mm rib tips read 1.42 times the deflection and 1.6 times the stress at 1.4 mm that it does at
    1.0 mm, where it agrees with the wall model (1.4 mm cells) to a hundredth in deflection."""
    from .crosscheck import fit_size

    tall = max(t.depth - t.web - t.wall, t.web)
    slope = math.tan(math.radians(t.draft))
    ribs = t.ratio * t.wall - 2 * slope * tall if t.ribs else np.inf
    boss = t.ratio * t.wall - (slope + math.tan(math.radians(LEAST_DRAFT))) * tall if t.bosses else np.inf
    return fit_size(volume, 0.7 * min(ribs, boss, t.wall - slope * tall))


def measure(tray, b: Brief, size=None):
    """(grams, {constraint: value over what is allowed}, the check) on tetrahedra of the exact solid."""
    from .crosscheck import crosscheck
    from .spec import study_from_dict

    st = study_from_dict(b.study)
    solid = build(tray)
    size = size or element(tray, solid.volume)
    c = {**crosscheck(st, mesh_of(solid, b), size=size), "element": size}
    goal = b.study.get("goal", {})
    use = {}
    for k in c["cases"]:
        use["strength " + k["name"]] = goal.get("safetyFactor", 2.0) / k["safetyFactor"]
        if goal.get("maxDeflection"):
            use["deflection " + k["name"]] = k["deflection"] / goal["maxDeflection"]
    return solid.volume * st.material.density * 1e-3, use, c


# ---- searched on the wall model -----------------------------------------------------

SLIVER = 0.35                        # share of a cell under which its stress is not read: a cell the wall only brushes
                                     # is all but free (one 0.16 full read 2.9 times the wall beside it)
POWER = 10.0                         # of the norm that stands for the highest stress, while searching


class Quick:
    """The trays of one brief on the wall model (wallfem.py): deflections, stress and how each moves with the
    design, seconds a solve. Search only: `measure` reads the result."""

    def __init__(self, b: Brief, cell=2.0, sub=4):
        from .crosscheck import STRESS_ALLOWANCE, element_size
        from .failure import material_length
        from .spec import study_from_dict
        from .wallfem import WallModel

        self.b, self.study = b, study_from_dict(b.study)
        mat = self.mat = self.study.material
        X, Y, H = b.room[2:]
        n = np.ceil(np.array([X, Y, H]) / cell - 1e-6).astype(int)
        self.h, self.w, self.sub = float(cell), cell / sub, sub
        lo = -0.5 * (n * cell - np.array([X, Y, H]))
        lo[2] = 0.0 if n[2] * cell - H < 1e-6 else lo[2]
        self.lo = lo
        cells = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
        self.all_cells, self.n = cells, n
        self.E = mat.E
        self._WallModel = WallModel
        self.radius = material_length(mat)[0]
        self.band = 2.0 * element_size(self.study)              # left out round loads and supports, as crosscheck does
        self.limit = mat.strength / (b.study.get("goal", {}).get("safetyFactor", 2.0) * STRESS_ALLOWANCE)
        self.most = b.study.get("goal", {}).get("maxDeflection")
        self.model, self._away = None, {}
        self.xy = [lo[a] + (np.arange(n[a] * sub) + 0.5) * self.w for a in range(2)]
        self.z = lo[2] + (np.arange(n[2] * sub) + 0.5) * self.w

    # ---- the tray as material

    def depth(self, t: Tray):
        """How far inside the tray each sub-cell centre of the lattice is, mm (negative outside)."""
        import shapely
        from shapely.geometry import LineString, Point

        gx, gy = np.meshgrid(*self.xy, indexing="ij")
        pts = shapely.points(gx.ravel(), gy.ravel())
        z = self.z
        tan = math.tan(math.radians(t.draft))
        _, room = _outline(t.outline, t.corner)
        edge = shapely.distance(room.exterior, pts) * np.where(shapely.contains(room, pts), 1, -1)
        edge = edge.reshape(gx.shape)[..., None]
        two = t.web > 0
        part = t.web + t.wall / 2 if two else 0.0
        out = edge - tan * np.abs(z - part) if two else edge + tan * z
        # above or below the wall: how far, the ribs' and skirt's sides lean with it
        up = np.maximum(np.maximum(z - (t.web + t.wall), t.web - z), 0.0)
        wall = np.minimum(z - t.web, t.web + t.wall - z)[None, None, :]
        skirt = t.wall - tan * up * (1.0 if two else 0.0) - (out if not two else edge - tan * t.wall / 2)
        body = np.maximum(wall, skirt)
        rim = self._rim(t, gx, gy)
        half = t.ratio * t.wall / 2 - tan * up
        lids = t.heights if t.heights is not None else [None] * len(t.ribs)
        for (p, q), tall in zip(t.ribs, lids):
            key = (*map(float, p), *map(float, q))
            if key not in self._away:
                self._away[key] = shapely.distance(LineString([p, q]), pts).reshape(gx.shape)[..., None]
            r = half - self._away[key]
            if tall is not None:                                # a rib still being weighed: this share of the room
                r = np.minimum(r, tall * (rim[..., None] - t.web - t.wall) + t.web + t.wall - z)
            body = np.maximum(body, r)
        bore = np.full((*gx.shape, 1), 1e3)
        for s in t.bosses:
            d = shapely.distance(Point(s.x, s.y), pts).reshape(gx.shape)
            body = np.maximum(body, (s.od / 2 - d)[..., None] - tan * up)
            hole = (d - s.bore / 2)[..., None]
            bore = np.minimum(bore, np.maximum(hole, t.web + t.wall - z) if s.blind else hole)
        top = rim[..., None] - z
        if two:
            top = np.minimum(top, z - (2 * part - rim[..., None]))
        self._room = np.minimum(np.minimum(out, bore), top)
        self._rib = (half, (rim[..., None] - t.web - t.wall), t.web + t.wall)
        return np.minimum(body, self._room)

    def raised(self, d, rib, tall):
        """`d`, the depth last drawn, with one of its ribs taken up to `tall` of the room."""
        half, room, foot = self._rib
        r = np.minimum(half - self._away[(*map(float, rib[0]), *map(float, rib[1]))], tall * room + foot - self.z)
        return np.maximum(d, np.minimum(r, self._room))

    def _rim(self, t, gx, gy):
        if t.rim is None:
            return np.full(gx.shape, float(t.depth))
        from scipy.interpolate import CubicSpline

        d = _unit(np.asarray(t.rim[0], float))
        q = np.asarray(t.rim[1], float)
        f = CubicSpline(q[:, 0], q[:, 1], bc_type="clamped")
        return f(np.clip(gx * d[0] + gy * d[1], q[0, 0], q[-1, 0]))
    def grid(self, reach):
        """Cells for every tray whose lattice depth is in `reach` (a list): the model they are all solved on."""
        n, s = self.n, self.sub
        can = np.zeros(tuple(n * s), bool)
        for d in reach:
            can |= d > -0.5 * self.w
        block = can.reshape(n[0], s, n[1], s, n[2], s).any(axis=(1, 3, 5))
        cells = np.argwhere(block)
        self.model = self._WallModel(self.lo, self.h, cells, self.E, self.mat.nu, s)
        i = cells[:, None, :] * s + np.stack(np.meshgrid(*[np.arange(s)] * 3, indexing="ij"), -1).reshape(1, -1, 3)
        self.shape = can.shape
        self.flat = (i[..., 0] * can.shape[1] + i[..., 1]) * can.shape[2] + i[..., 2]
        self.P = self.model.points().reshape(-1, 3)
        self.X = self.P @ self.b.R.T + self.b.at                # where the study has them
        self._sdf = {}

    def on(self, a):
        return a.reshape(-1, *a.shape[3:])[self.flat]

    def share(self, d):
        return np.clip(0.5 + d / self.w, 0.0, 1.0)

    def _near(self, shape):
        if id(shape) not in self._sdf:
            self._sdf[id(shape)] = shape.sdf(self.X).reshape(self.flat.shape)
        return self._sdf[id(shape)]

    def _where(self, shape, solid):
        d = self._near(shape)
        w = (d <= 0) & solid
        # a pin's region is the empty bore: what touches it is the first material round it
        return (w if w.any() else (d <= d[solid].min() + self.w) & solid).astype(float)

    def _regions(self, solid):
        """Loads, springs, and what is far enough from both to be read, for this material."""
        m, st, Rt = self.model, self.study, self.b.R.T
        shape = lambda q: q.shape if q.shape is not None else st.region_shape(q.region)[0]
        F, seat, held = [], [], np.full(solid.shape, np.inf)
        for case in st.load_cases:
            f, on = np.zeros(m.n), np.zeros(solid.shape)
            for ld in case.loads:
                w = self._where(shape(ld), solid)
                f += m.load(w, Rt @ np.asarray(ld.force, float),
                            None if ld.moment is None else Rt @ np.asarray(ld.moment, float))
                on += w
                held = np.minimum(held, self._near(shape(ld)))
            F.append(f), seat.append(on)
        springs = np.zeros(m.n)
        for sup in st.supports:
            k = m.hold(self._where(shape(sup), solid), self.E * 1e2)
            free = np.abs(Rt) @ np.asarray(sup.fix, float)      # the study's axes are the tray's, reordered
            for a in range(3):
                if free[a] > 0.5:
                    springs[a::3] += k[a::3]
            held = np.minimum(held, self._near(shape(sup)))
        return np.stack(F, 1), springs, held > self.band, seat

    def averaged(self, sig, phi):
        """Stress over the material's own length, as crosscheck reads it (after skinribs.Interior.averaged)."""
        spread = (self.radius / self.w) ** 2 / 5.0 - 1.0 / 12.0
        if spread <= 0.02:
            return sig
        passes = int(np.ceil(spread / 0.5))
        den = np.maximum(self._smooth(phi, passes, 0.5 * spread / passes), 1e-6)
        return np.stack([self._smooth(sig[..., c] * phi, passes, 0.5 * spread / passes) / den for c in range(6)], -1)

    def _smooth(self, v, passes, q):
        from scipy.ndimage import convolve1d

        g = np.zeros(int(np.prod(self.shape)), np.float32)
        g[self.flat.ravel()] = v.ravel()
        g = g.reshape(self.shape)
        for _ in range(passes):
            for a in range(3):
                g = convolve1d(g, [q, 1 - 2 * q, q], axis=a, mode="constant")
        return g.ravel()[self.flat]

    def read(self, d, moved=()):
        """(mm3, {constraint: use}, d mm3 / dx, {constraint: d use / dx}) of the tray whose lattice depth is `d`;
        `moved` holds (depth, dx) of the same tray with one variable changed."""
        from .failure import compression_ratio, equivalent_stress

        m, ratio = self.model, compression_ratio(self.mat)[0]
        phi = self.share(self.on(d))
        # where in its sub-cell the material of a cut one sits
        g = np.stack([self.on(q) for q in np.gradient(d, self.w)], -1)
        g /= np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-9)
        off = np.clip(g, -1, 1) * (0.5 * (1 - phi) * self.w * (phi > 0))[..., None]
        solid = phi > 0.45
        F, springs, far, seat = self._regions(solid)
        u, again = m.solve(phi, F, springs, off)
        counted = far & (phi.mean(1) > SLIVER)[:, None]
        names = [c.name for c in self.study.load_cases]
        use, rhs, direct = {}, [], []
        for c, name in enumerate(names):
            uc = u[:, c].reshape(-1, 3)
            if self.most:
                w = seat[c] / seat[c].sum()
                mean = np.einsum("es,sa,eak->k", w, m.N, uc[m.conn])
                use["deflection " + name] = float(np.linalg.norm(mean)) / self.most
                rhs.append(m.load(seat[c], mean / max(np.linalg.norm(mean), 1e-12)) / self.most)
                direct.append(None)
            sig = m.stress(m.strain(u[:, c]))
            read = equivalent_stress(self.averaged(sig, phi).reshape(-1, 6), ratio).reshape(phi.shape)
            peak = float(np.where(counted & solid, read, 0.0).max()) / self.limit
            use["strength " + name] = peak
            wt = (phi * counted).ravel()
            q = sig.reshape(-1, 6)
            dev = q.copy()
            dev[:, :3] -= q[:, :3].mean(1, keepdims=True)
            vm = np.sqrt(np.maximum(1.5 * ((dev[:, :3] ** 2).sum(1) + 2 * (dev[:, 3:] ** 2).sum(1)), 1e-12))
            top = max(float(vm[wt > 0.45].max()), 1e-9)
            y = (vm / top) ** (POWER - 1)
            tot = float((wt * y * vm / top).sum())
            dv = (peak / top / tot * wt * y / vm)[:, None] * 1.5 * dev      # of the norm, scaled to the peak read
            dv[:, 3:] *= 2.0
            fe = (dv @ m.C).reshape(len(phi), -1) @ m.B.reshape(-1, 60)
            rhs.append(np.bincount(m.edof.ravel(), weights=fe.ravel(), minlength=m.n))
            direct.append((peak / tot / POWER * y * vm / top * counted.ravel()).reshape(phi.shape))
        order = [k for name in names for k in ((["deflection " + name] if self.most else []) + ["strength " + name])]
        vol = float(phi.sum() * m.dv)
        if not moved:
            return vol, use
        lam = again(np.stack(rhs, 1))
        per = 2 if self.most else 1
        slope = []
        for c in range(len(names)):
            work = m.energy(u[:, c], lam[:, per * c:per * c + per])
            slope += [(0 if a is None else a) - w for a, w in zip(direct[per * c:], work)]
        # a moving face adds or takes material strained as the face is: read from the material beside it, since a
        # cell all but empty strains as it likes
        sound = ((phi > 0.5) & (phi.mean(1) > SLIVER)[:, None]).astype(float)
        den = np.maximum(self._smooth(sound, 2, 0.3), 1e-3)
        slope = [np.where(sound > 0, w, self._smooth(w * sound, 2, 0.3) / den) for w in slope]
        dvol, duse = np.zeros(len(moved)), {k: np.zeros(len(moved)) for k in order}
        for i, (e, dx) in enumerate(moved):
            dphi = (self.share(self.on(e)) - phi) / dx
            dvol[i] = dphi.sum() * m.dv
            for k, w in zip(order, slope):
                duse[k][i] = float((dphi * w).sum())
        return vol, use, dvol, duse


DIFFERENCED = 8                      # up to this many variables are each tried; more are read off one adjoint solve


def search(make, x0, lo, hi, b: Brief, cell=2.0, rounds=12, move=0.2, scale=None, tol=0.004, log=None):
    """Lightest `make(x)` on the wall model with every goal met: sequential linear steps in log mass and log use.
    `scale` {constraint: factor} corrects each reading to what tetrahedra said of the last design."""
    from scipy.optimize import linprog

    q = Quick(b, cell)
    x, lo, hi = (np.array(v, float) for v in (x0, lo, hi))
    scale = scale or {}
    n = len(x)
    at = None                                                   # the design steps are taken from, and its slopes
    for k in range(rounds):
        d = q.depth(make(x))
        if n > DIFFERENCED:
            dx = np.where(x * 1.03 + 1e-3 > hi, -1, 1) * np.maximum(0.03 * x, 1e-2)
            moved = [(q.depth(make(np.where(np.arange(n) == i, x + dx, x))), dx[i]) for i in range(n)]
            q.grid([d] + [m[0] for m in moved])
        else:
            moved = ()
            q.grid([d])
        v, use, *slopes = q.read(d, moved)
        names = sorted(use)
        c = np.array([scale.get(i, 1.0) for i in names])
        u = np.array([use[i] for i in names]) * c
        merit = v * (1 + 3 * max(0.0, u.max() - 1.0))      # a hundredth over costs more than the mass it saves
        if log:
            log(f"  {k}: {v * q.mat.density * 1e-3:.2f} g, " + ", ".join(f"{i} {w:.2f}" for i, w in zip(names, u))
                + f", x {np.round(x, 2).tolist()}" + ("" if at is None or merit < at["merit"] else ", not taken"))
        if at is not None and merit >= at["merit"]:
            move *= 0.4                                         # too far: from the same place, a shorter step
            if move < 0.01:
                break
        else:
            gain = 1.0 if at is None else 1 - merit / at["merit"]
            if at is not None and gain < tol:
                at.update(x=x, merit=merit)
                break
            if n <= DIFFERENCED:
                dx = np.where(x * 1.03 + 1e-3 > hi, -1, 1) * np.maximum(0.03 * x, 1e-2)
                side = []
                for i in range(n):
                    e = q.depth(make(np.where(np.arange(n) == i, x + dx, x)))
                    q.grid([e])
                    side.append(q.read(e))
                dv = np.array([(s[0] - v) / h for s, h in zip(side, dx)])
                J = np.array([[(s[1][i] - use[i]) / h for s, h in zip(side, dx)] for i in names])
            else:
                dv, J = slopes[0], np.array([slopes[1][i] for i in names])
            at = {"x": x, "merit": merit, "v": v, "u": u, "dv": dv, "J": J * c[:, None]}
        step = move * np.maximum(np.abs(at["x"]), 0.1 * (hi - lo))
        box = [(max(a - w, -s), min(h - w, s)) for a, w, h, s in zip(lo, at["x"], hi, step)]
        worst = np.maximum(at["u"], 0.02)
        sol = linprog(np.append(at["dv"] / at["v"], 50.0),
                      A_ub=np.c_[at["J"] / worst[:, None], -np.ones(len(names))], b_ub=-np.log(worst),
                      bounds=box + [(0, None)])
        if not sol.success:
            break
        x = np.clip(at["x"] + sol.x[:n], lo, hi)
        if np.abs(x - at["x"]).max() < 1e-3:
            break
    return at["x"]


def design(make, x0, lo, hi, b: Brief, size=None, cell=2.0, rounds=5, log=None, **kw):
    """Search on the wall model, read the exact solid on tetrahedra, correct, and search again until it passes.
    Returns {tray, x, grams, use, check}: the lightest that passes, or the nearest miss with `passes` False."""
    scale, best, x = {}, None, np.array(x0, float)
    for k in range(rounds):
        x = search(make, x, lo, hi, b, cell=cell, scale=scale, log=log, rounds=12 if k == 0 else 5,
                   move=0.2 if k == 0 else 0.08, **kw)
        t = make(x)
        grams, use, c = measure(t, b, size)
        if log:
            log(f"tetrahedra of {c['element']:.2f} mm: {grams:.2f} g, " + ", ".join(f"{n} {w:.3f}" for n, w in sorted(use.items())))
        over = max(use.values())
        row = {"tray": t, "x": x, "grams": grams, "use": use, "check": c, "passes": over <= 1.0}
        if best is None or (row["passes"], -(grams if row["passes"] else over)) > (
                best["passes"], -(best["grams"] if best["passes"] else max(best["use"].values()))):
            best = row
        if row["passes"] and over > 0.97:
            break
        q = Quick(b, cell)
        d = q.depth(t)
        q.grid([d])
        quick = q.read(d)[1]
        # a hundredth over for each miss: the wall moves a little more than the next mesh's own scatter
        scale = {n: (1.01 + 0.01 * k) * use[n] / quick[n] for n in quick}
    return best


def lay(make, b: Brief, wall, ribs, orbits, cell=2.0, rounds=30, start=0.5, scale=None, log=None):
    """Which ribs the loads ask for. `make(wall, ribs)` draws the tray; `orbits` lists the ribs that share one height
    (a symmetric brief's mirror images); `wall` is the range to search. Half a rib's height is an eighth of its
    stiffness for half its weight, so the method of moving asymptotes leaves ribs mostly whole or gone.
    Returns (wall, height of each orbit as a share of the room, grams)."""
    from .mma import MMA

    q, scale, n = Quick(b, cell), scale or {}, len(orbits)
    x = np.r_[0.5, np.full(n, start)]                           # the wall's place in its range, then the heights
    size = lambda x: wall[0] + x[0] * (wall[1] - wall[0])

    def draw(x):
        t = make(size(x), ribs)
        t.heights = [0.0] * len(ribs)
        for v, o in zip(x[1:], orbits):
            for i in o:
                t.heights[i] = float(v)
        return t
    mma = best = v0 = None
    chosen = []
    for k in range(rounds):
        step = -0.02 if x[0] > 0.97 else 0.02
        thick = q.depth(draw(np.r_[x[0] + step, x[1:]]))
        d = q.depth(draw(x))
        moved = [(thick, step)]
        for v, o in zip(x[1:], orbits):
            e = d
            for i in o:
                e = q.raised(e, ribs[i], v + 0.04)
            moved.append((e, 0.04))
        q.grid([m[0] for m in moved] + [d])
        v, use, dv, du = q.read(d, moved)
        names = sorted(use)
        c = np.array([scale.get(i, 1.0) for i in names])
        u = np.array([use[i] for i in names]) * c
        v0 = v0 or v
        if log:
            log(f"  {k}: {v * q.mat.density * 1e-3:.2f} g, " + ", ".join(f"{i} {w:.2f}" for i, w in zip(names, u))
                + f", wall {size(x):.2f}, heights {np.round(x[1:], 2).tolist()}")
        if u.max() < 1.02 and (best is None or v < best[2]):
            best = (size(x), x[1:].copy(), v)
        chosen.append(tuple(np.r_[x[1:] > 0.3, x[1:] > 0.6]))
        if best is not None and k >= 8 and len(set(chosen[-5:])) == 1:
            break                                               # five steps with the same ribs kept
        mma = mma or MMA(n + 1, len(names), move=0.2, c=50.0)
        mma.move = max(0.04, 0.2 * 0.93 ** k)
        dv[1:] = np.maximum(dv[1:], 0.002 * v0 / n)             # a rib nothing shows of still costs a little
        x = mma.update(x, 10 * v / v0, 10 * dv / v0, u - 1.0,
                       np.array([du[i] for i in names]) * c[:, None])
    if best is None:
        best = (size(x), x[1:], v)
    return best[0], best[1], best[2] * q.mat.density * 1e-3


def least_wall(resin, height, ratio=0.6, draft=1.0):
    """The thinnest wall whose ribs, `ratio` of it at the root, still fill at a tip `height` up: the resin's least
    wall (dfm_process.RESIN_WALLS) plus what the draft takes off both sides."""
    from .dfm_process import RESIN_NAMES, RESIN_WALLS

    return (RESIN_WALLS[RESIN_NAMES.get(resin, resin)][0] + 2 * height * math.tan(math.radians(draft))) / ratio


def lever(b: Brief, wall, depth=None, two=False, outline=None, corner=None, **kw) -> Tray:
    """A tray round the brief's bores: the tightest outline whose skirt is `wall` thick round every bore, the wall
    at the foot (`two` False) or at half height with everything on both sides of it."""
    H = b.room[4]
    depth = depth or H
    lean = 0.0 if two else depth * math.tan(math.radians(kw.get("draft", 1.0)))
    ratio = kw.get("ratio", 0.6)
    if outline is None:
        outline, corner = hull([(x, y, r + wall) for _, x, y, r in b.bores])
    got = np.array(_outline(outline, corner)[1].bounds)
    over = np.maximum((np.array(b.room[:2]) + lean) - got[:2], got[2:] - (np.array(b.room[2:4]) - lean)).max()
    if over > 1e-6:
        raise ValueError(f"the outline {got.round(2).tolist()} is {over:.2f} mm outside the design space")
    return Tray(outline, wall, depth, web=(H - wall) / 2 if two else 0.0, corner=corner,
                bosses=[Boss(x, y, 2 * r, 2 * (r + ratio * wall)) for _, x, y, r in b.bores], **kw)


# ---- the two families, from a study to a part ----------------------------------------

def lever_family(b: Brief, resin, two=True, draft=1.0, ratio=0.6):
    """(make, x0, lo, hi) of a tray round the bores: wall, rim height each side of the wall's middle (two-sided) or
    above the foot, and how far the middle of each side stands off the straight band."""
    from .dfm_process import RESIN_NAMES, RESIN_WALLS

    H = b.room[4]
    tall = H / 2 if two else H
    sides = max(2, len(hull([(x, y, r + 2.0) for _, x, y, r in b.bores])[0])) if len(b.bores) > 2 else 2
    reach = 0.1 * max(b.room[2:4])                              # of the sides: a search range, not a rule
    least = least_wall(resin, tall - 1.0, ratio, draft)
    most = RESIN_WALLS[RESIN_NAMES.get(resin, resin)][1]
    if least > most:
        raise ValueError(f"ribs {tall:.3g} mm tall want a {least:.2f} mm wall in {resin}, over its {most:g} mm")

    def make(x):
        w, h, off = float(x[0]), float(x[1]), [v - reach for v in x[2:]]
        o, c = hull([(p, q, r + w) for _, p, q, r in b.bores], off)
        t = lever(b, w, two=two, outline=o, corner=c, draft=draft, ratio=ratio)
        if h < tall - 0.05:
            P = np.array(o)
            t.rim = ((1.0, 0.0), [(float(P[:, 0].min()), H - tall + h), (float(P[:, 0].max()), H - tall + h)])
        return t
    x0 = [min(1.05 * least, most), tall] + [reach] * sides
    lo = [least, 0.5 * tall] + [0.5 * reach] * sides
    hi = [most, tall] + [1.4 * reach] * sides
    return make, x0, lo, hi


def cores(ribs, width, posts=(), gap=1.0) -> list:
    """A cored ring for each point where ribs pile up more material than a plain square crossing does: such a lump
    cools last and sinks on the visible face. The ring is as wide as leaves `gap` of mould steel between the ribs
    that end on it. `posts`: (x, y) that have a bore already."""
    from collections import defaultdict

    import shapely

    ends = defaultdict(list)
    for p, q in ribs:
        for a, c in ((p, q), (q, p)):
            ends[tuple(np.round(a, 3))].append(math.atan2(c[1] - a[1], c[0] - a[0]))
    out = []
    for (x, y), way in ends.items():
        if len(way) < 3 or any(math.hypot(x - u, y - v) < 1e-2 for u, v in posts):
            continue
        near = shapely.union_all([shapely.LineString([(x, y), (x + 9 * width * math.cos(a), y + 9 * width * math.sin(a))])
                                  .buffer(width / 2, cap_style="flat") for a in way])
        if 2 * shapely.maximum_inscribed_circle(near, 0.01).length <= 1.02 * math.sqrt(2) * width:
            continue
        way = np.sort(way)
        least = float(np.diff(np.r_[way, way[0] + 2 * math.pi]).min())
        r = max((width + gap) / (2 * math.sin(min(least, math.pi) / 2)), 1.5 * width)
        out.append(Boss(x, y, 2 * (r - width), 2 * r, blind=True))
    return out


def joined(ribs, width) -> list:
    """The ribs with pieces in one line made one rib, and the two that make a corner run on to its outside: pieces cut
    square at a shared point leave a notch there that no fillet can turn."""
    from collections import defaultdict

    import shapely

    ribs = [[np.asarray(p, float), np.asarray(q, float)] for p, q in ribs]
    while True:
        at = defaultdict(list)
        for i, r in enumerate(ribs):
            for e in range(2):
                at[tuple(np.round(r[e], 3))].append((i, e))
        way = lambda i, e: _unit(ribs[i][1 - e] - ribs[i][e])   # from the shared point along the rib
        pair = next(((m, n) for g in at.values() for k, m in enumerate(g) for n in g[k + 1:]
                     if way(*m) @ way(*n) < -1 + 1e-9), None)
        if pair is None:
            break
        (i, e), (j, f) = pair
        ribs[i][e] = ribs[j][1 - f]
        ribs.pop(j)
    out = [[p.copy(), q.copy()] for p, q in ribs]
    for g in at.values():
        if len(g) == 2 and abs(way(*g[0]) @ way(*g[1])) < 1e-6:
            c, own = shapely.Point(ribs[g[0][0]][g[0][1]]), (g[0][0], g[1][0])
            on = any(shapely.LineString(r).distance(c) < 1e-3 for k, r in enumerate(ribs) if k not in own)
            if not on:
                for i, e in g:
                    out[i][e] = out[i][e] - way(i, e) * width / 2
    return [(tuple(map(float, p)), tuple(map(float, q))) for p, q in out]


def cover(b: Brief, wall, ribs=(), corner=8.0, cored=True, **kw) -> Tray:
    """A tray that fills the design space, its visible face at the foot and its rim the parting line."""
    x0, y0, x1, y1, H = b.room
    m = H * math.tan(math.radians(kw.get("draft", 1.0)))        # the rim leans out to the design space's edge
    ratio = kw.get("ratio", 0.6)
    rings = cores(ribs, ratio * wall, [c[1:3] for c in b.bores], gap=2.2 * kw.get("root", 0.25 * wall)) if cored else []
    return Tray([(x0 + m, y0 + m), (x1 - m, y0 + m), (x1 - m, y1 - m), (x0 + m, y1 - m)], wall, H, corner=corner,
                ribs=joined(ribs, ratio * wall) if cored else list(ribs), bosses=[Boss(x, y, 2 * r, 2 * (r + ratio * wall)) for _, x, y, r in b.bores] + rings, **kw)


def candidates(b: Brief, across=8):
    """(ribs, orbits): the pieces of a square net over the cover, `across` cells on its short side, each piece free to
    be a rib or not. Ribs then only ever meet in plain square crossings. A net with diagonals piled eight ribs on one
    point, 1.3 times the wall, and was heavier too: 51 g for the cover in docs/MOULDED.md against 47 g on the wall
    model. The study's symmetry planes tie mirror images into one orbit."""
    x0, y0, x1, y1 = b.room[:4]
    inset = 1.5                                                 # inside the skirt, so a rib runs into it
    side = min(x1 - x0, y1 - y0) / across
    n = [max(2, 2 * round((hi - lo) / side / 2)) for lo, hi in ((x0, x1), (y0, y1))]     # even: one line at the middle
    X, Y = (np.linspace(lo + inset, hi - inset, m + 1) for lo, hi, m in ((x0, x1, n[0]), (y0, y1, n[1])))
    tied = [any("xyz".index(s) == int(np.argmax(np.abs(b.R[:, a]))) for s in b.study.get("symmetry", ()))
            for a in range(2)]
    ribs, orbits = [], {}
    for way in range(2):
        for i in range(n[0] + (way == 1)):
            for j in range(n[1] + (way == 0)):
                p, last = (i, j), (n[0] - (way == 0), n[1] - (way == 1))
                if p[1 - way] in (0, n[1 - way]):
                    continue                                    # along the skirt
                key = (way, *(min(p[a], last[a] - p[a]) if tied[a] else p[a] for a in range(2)))
                orbits.setdefault(key, []).append(len(ribs))
                q = (i + (way == 0), j + (way == 1))
                ribs.append(((float(X[i]), float(Y[j])), (float(X[q[0]]), float(Y[q[1]]))))
    return ribs, list(orbits.values())


def mould(study: dict, resin: str, pull="+z", size=None, across=8, two=None, log=None) -> dict:
    """Design one moulded part from its study. Loads that all sit in the bores make a lever, a wall at half height
    with a skirt both sides; a load on the visible face makes a cover, whose ribs are chosen from a net. Returns
    `design`'s row with the family, the resin and the ribs' orbits."""
    from .dfm_process import RESIN_NAMES, RESIN_WALLS

    b = brief(study, pull)
    names = {n for n, *_ in b.bores}
    loads = [v for c in study["loadCases"] for v in c["loads"]]
    if all(v.get("region") in names for v in loads) and all(v.get("region") in names for v in study["supports"]):
        make, x0, lo, hi = lever_family(b, resin, two=two is not False)
        row = design(make, x0, lo, hi, b, size, log=log)
        return {**row, "family": "lever", "resin": resin, "brief": b}
    wall = (least_wall(resin, 0.6 * b.room[4]), RESIN_WALLS[RESIN_NAMES.get(resin, resin)][1])
    ribs, orbits = candidates(b, across)
    x, h, _ = lay(lambda w, r: cover(b, w, r, cored=False), b, wall, ribs, orbits, log=log)
    tried = {}
    for cut in (0.15, 0.3, 0.5):                                # ribs left part way: kept, or not
        kept = tuple(sorted(i for v, o in zip(h, orbits) if v > cut for i in o))
        if kept not in tried:
            make = lambda q, kept=kept: cover(b, q[0], [ribs[i] for i in kept])
            y = search(make, [x], [wall[0]], [wall[1]], b, log=log)
            q = Quick(b)
            d = q.depth(make(y))
            q.grid([d])
            v, use = q.read(d)[:2]
            tried[kept] = (max(use.values()) > 1.02, v, y, make)
    _, _, y, make = min(tried.values(), key=lambda r: r[:2])
    row = design(make, y, [wall[0]], [wall[1]], b, size, log=log)
    return {**row, "family": "cover", "resin": resin, "brief": b}


def write(row: dict, out: str) -> dict:
    """part.step in the study's own frame and report.json: strength, deflection and the moulding rules."""
    import build123d as bd

    from .dfm_process import check

    os.makedirs(out, exist_ok=True)
    b, t = row["brief"], row["tray"]
    solid = build(t)
    path = os.path.join(out, "part.step")
    bd.export_step(solid.moved(bd.Location(bd.Plane(tuple(b.at), x_dir=tuple(b.R[:, 0]), z_dir=tuple(b.R[:, 2])))), path)
    rules = check(path, "moulding", material=row["resin"], pull=tuple(float(v) for v in b.R[:, 2]))
    report = {"ok": bool(row["passes"] and not any(f["severity"] == "limit" for f in rules["findings"])),
              "family": row["family"], "grams": round(row["grams"], 2), "wall": round(t.wall, 3),
              "ribs": len(t.ribs), "use": {k: round(v, 3) for k, v in row["use"].items()},
              "element": round(row["check"]["element"], 3),
              "partingAt": round(t.web + t.wall / 2 if t.web else t.depth, 3), "moulding": rules}
    with open(os.path.join(out, "report.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=float)
    return report


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="python -m loadpath.moulded", description=__doc__.strip().splitlines()[0])
    ap.add_argument("study", help="study JSON: one box design space, bores as keep-outs, loads, a resin's material card")
    ap.add_argument("--resin", required=True, help="the resin family the moulding figures are read for (abs, nylon, pc...)")
    ap.add_argument("--pull", default="+z", choices=sorted(AXES), help="the way the ribs open; the visible face looks "
                                                                       "the other way")
    ap.add_argument("--one-sided", action="store_true", help="a lever with its wall on the visible face, not at half height")
    ap.add_argument("--size", type=float, help="tetrahedron size of the strength check, mm (default: set by the "
                                                 "thinnest rib or wall)")
    ap.add_argument("--out", default="loadpath-moulded")
    a = ap.parse_args(argv)
    with open(a.study) as fh:
        study = json.load(fh)
    row = mould(study, a.resin, a.pull, size=a.size, two=not a.one_sided, log=print)
    rep = write(row, a.out)
    print(json.dumps({k: v for k, v in rep.items() if k != "moulding"}, indent=1))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
