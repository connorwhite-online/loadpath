"""
How good is the inside of a product? A measured report on a finished enclosure.

An interior can pass every strength check and still be one no engineer would
sign: a board held on one edge, a battery that slides, a door nothing
fastens. This reads the finished product, the printed parts and the bodies
of what goes in them, and reports one row per thing measured, each with its
value, its limit, where the limit comes from and what would fix it.

    python -m loadpath interior puck-out/enclosure            (what `enclosure --run` wrote)
    python -m loadpath interior product.json --out report/    (any product: docs/INTERIOR.md)

    from loadpath.interior import grade
    rep = grade(product, base_dir)       # {"ok", "summary", "measures": [...], "pictures": [...]}

**How it measures.** Every body is cut into columns along x, y and z
(`Columns`): on a fine lateral grid, the exact heights where each column
enters and leaves the body. How far a part can slide in a direction before
it meets something is then the shortest gap from where it ends in a column
to where the next body begins, exact along the direction and to a column's
width across it. The same reading answers holding, clearance, the way out,
port openings and wall thickness, so they cannot disagree with each other.
A part's outermost ring of columns is left out, so a wall it slides along,
touching, does not count as one it runs into.

**Limits.** None is a taste. A part has to go in after both it and its seat
come out at their tolerances, so the play across a seat (both sides
together) must be at least

    floor = sqrt(process accuracy^2 + component tolerance^2)

(root sum square, as tolstack.py). A seat drawn with that play comes out
with up to twice it; past `ceiling = 2 floor` (plus a cell's declared
growth) the play has no tolerance left to explain it, and the part is loose,
not located. Play under the floor means some pairs jam: with a tolerance
read as three standard deviations (tolstack.py) the share is Phi(-3 play /
floor), and it is reported. A real product ships at one in a hundred or so
(TinyWATCH's button caps, 0.15 to 0.3 mm against a floor of 0.36: eased by
hand), so that warns; under one standard deviation (floor / 3, one pair in
six) it fails. That last line is a choice, not a law. SOURCES says where each number was read and when.

A stop only counts if it is a stop: a printed part, or a component that is
itself held that way or declared fastened. A pouch cell never is one: its compartment must
protect it from mechanical stress (SOURCES "pouch").

**Turning.** A part gripped at one end is stopped six ways and still swings
at the other: play p in a grip of length s lets a point at reach R move
about p R / s. So each part is also turned about each axis, both ways, about
25 pivots across it (its middle, quarters, edges and corners: it turns about
whichever is easiest), its farthest point moving `ceiling`, then twice that, and so on
to 45 degrees. It is stopped once something it can rest on is in its way by
more than floor / 2, the most a seat's face can be off, for every pivot. A
part stopped within `ceiling` is held; one stopped later has some swing (a
warning, with how much); one nothing stops is free to turn and fails.

A measure that could not be read says `unmeasured` and why; it never passes.
A figure with no sourced or derived limit is reported as `info`, with no
verdict. Checked in tests/test_interior.py against boxes whose play, offset,
wall and way out are known in closed form. Support and pull checks use
printcheck and dfm_process. Checked the shared study on identical beams.

Assumed: slides along the product's axes and turns about them, one at a time;
a way out is straight pulls, the way given, up to three slides and a pull, or
a tilt up to 45 degrees and a slide, with nothing bent except a declared snap;
"no way" means none of these was found, not that none exists.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

from .interiorstandard import SOURCES as STANDARD

__all__ = ["SOURCES", "FORMAT", "Columns", "grade", "load_product", "product_from_enclosure", "run_interior"]

FORMAT = "loadpath.interior/1"
AXES = ("-x", "+x", "-y", "+y", "-z", "+z")
BED_SKIN = 0.5           # mm: SOURCES "bed"
TOUCH = 0.05             # mm, enclosure.py's tolerance for one body in another
_HELD_BY = "joint", "plug", "pad", "maxPull", "maxSide"        # what a wire's end says of its joint (leadset.py reads them)

SOURCES = {
    "making": {"what": "support volume (zero if supportFree requested), support, powder and resin that cannot leave, panels that "
                       "warp, suction cups, or mould release limits by finish",
               "from": "loadpath.printcheck, processcheck.RULES, dfm_process.LIMITS and TEXTURE_DRAFT"},
    "strength": {"what": "no more material than the reference with both meeting the study safety factor",
                 "from": "product.conventional and loadpath.verify.verify_part on the same study"},
    "process": {"what": "a printed face is where it was drawn to within the process's accuracy (+- mm)",
                "from": "loadpath.dfm_reference (Materialize, per material and process)"},
    "component": {"what": "a routed board outline is +-0.2 mm; taken for any component whose `tolerance` is not given",
                  "from": "https://jlcpcb.com/capabilities/pcb-capabilities", "read": "2026-12-31"},
    "fit": {"what": "play across a seat between floor = rss(process, component) and 2 floor. Formlabs' own figure for "
                    "SLS parts that mate after printing is 0.2 mm (faces under 20 mm^2) and 0.4 mm (over)",
            "from": "derived (tolstack.py); https://formlabs.com/support/Design-specifications-for-3D-models-Fuse-1/",
            "read": "2026-12-31"},
    "pouch": {"what": "a pouch cell's compartment must allow for some expansion, protect it from mechanical stress and "
                      "have no sharp edges; it gets up to 10% thicker over its life, taken where `growth` is not given. "
                      "Parts, solder joints and board edges can press into or rub a cell",
              "from": "https://batteryuniversity.com/article/pouch-cell-small-but-not-trouble-free; 10%: Jauch, Guide to the "
                      "Design of Lithium Polymer Batteries, 02-2019 (interiorlayout.py); parts on a cell: "
                      "https://www.ufinebattery.com/blog/lipo-battery-and-pcb-design/ (search extract)",
              "read": "2026-12-31"},
    "statics": {"what": "a push-only support holds a body still only if the body's centre of mass lies over the "
                        "contacts' convex hull", "from": "statics"},
    "usb-c": {"what": "a plug's overmould is up to 12.35 x 6.5 mm and stands 6.65 mm behind its tip (rev 1.2, table on "
                      "page 46); continuity is tested with that face 6.20 +-0.20 mm from the socket's datum A (page 59), "
                      "which is 6.20 mm behind its mouth. So a mouth up to 0.2 mm inside the wall is as tested, up to "
                      "0.45 mm still lets the plug home on nominal sizes, and past that the opening has to take the overmould",
              "from": "https://www.usb.org/sites/default/files/USB_Type-C_Compliance_Document_rev_1_2.pdf; datum A to "
                      "mouth from https://github.com/dudgeon/count-fidget/issues/4 citing the specification's figure 3-1",
              "read": "2026-12-31"},
    "wall": {"what": "minimum wall of the process and material",
             "from": "loadpath.processcheck.RULES, dfm_reference.limits; milled: dfm_process.LIMITS (Hubs, feasible)"},
    "bed": {"what": "a filament skin laid flat on the bed is formed from 0.5 mm, the least bottom shell of Prusa's 0.4 mm "
                    "nozzle profiles (bottom_solid_min_thickness); only where `build` says which face is down",
            "from": "https://files.prusa3d.com/wp-content/uploads/repository/PrusaSlicer-settings-master/live/PrusaResearch/"
                    "1.4.0.ini", "read": "2026-12-31"},
    **STANDARD,
    "vents": {"what": "air passes a vent when 2% of it or more is open and leads to the air the heat is made in; how much, from the "
                      "difference in weight of the air inside and out. A part that makes heat is held to its own `maxTemp`",
              "from": "loadpath.interiorvents: Linden, Lane-Serff & Smeed 1990; Brown & Solvason 1962; Sampson 1891 and Dagan, "
                      "Weinbaum & Pfeffer 1982 for small holes; the 2% is a choice (the grid's own error)"},
    "geometry": {"what": "a part goes in or comes out only along a path it fits through", "from": "geometry"},
}


_PIVOTS = np.array([0.5, 0.25, 0.75, 0.0, 1.0])
# mm: a plug's largest overmould (wide, thin); how far the socket's mouth may sit inside a wall the overmould cannot
# enter, as tested and at the most; how far the plug's tip stands out of its overmould (SOURCES "usb-c")
PLUGS = {"usb-c": {"overmould": (12.35, 6.5), "recess": (0.2, 0.45), "tip": 6.65}}


# ------------------------------------------------------------------ columns
try:
    from numba import njit
except ImportError:                                   # slower, same answer
    def njit(*a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)


@njit(cache=True)
def _cross(tri, u0, v0, h, nu, nv, cell, height, sign, fill):
    n = 0
    for t in range(tri.shape[0]):
        ax, ay, az = tri[t, 0]
        bx, by, bz = tri[t, 1]
        cx, cy, cz = tri[t, 2]
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if area == 0.0:
            continue
        i0 = max(0, int(math.ceil((min(ax, bx, cx) - u0) / h)))
        i1 = min(nu - 1, int(math.floor((max(ax, bx, cx) - u0) / h)))
        j0 = max(0, int(math.ceil((min(ay, by, cy) - v0) / h)))
        j1 = min(nv - 1, int(math.floor((max(ay, by, cy) - v0) / h)))
        for i in range(i0, i1 + 1):
            x = u0 + i * h
            for j in range(j0, j1 + 1):
                y = v0 + j * h
                w0 = ((bx - x) * (cy - y) - (by - y) * (cx - x)) / area
                w1 = ((cx - x) * (ay - y) - (cy - y) * (ax - x)) / area
                w2 = 1.0 - w0 - w1
                if w0 < 0.0 or w1 < 0.0 or w2 < 0.0:
                    continue
                if fill:
                    cell[n] = i * nv + j
                    height[n] = w0 * az + w1 * bz + w2 * cz
                    sign[n] = 1 if area < 0 else -1    # a face looking down is where the column enters
                n += 1
    return n


@dataclass
class Columns:
    """A body along one axis: `cell` (column index), `lo`, `hi`, one row per
    stretch of material, sorted by column then height."""
    axis: int
    u0: float
    v0: float
    h: float
    nu: int
    nv: int
    cell: np.ndarray
    lo: np.ndarray
    hi: np.ndarray

    @staticmethod
    def of(mesh, axis: int, frame, shift=(0.0, 0.0, 0.0)) -> "Columns":
        u0, v0, h, nu, nv = frame[axis]
        a, b = (axis + 1) % 3, (axis + 2) % 3
        tri = np.asarray(mesh.triangles, float) + np.asarray(shift, float)
        tri = np.ascontiguousarray(tri[:, :, [a, b, axis]])
        e = np.zeros(0)
        n = _cross(tri, u0, v0, h, nu, nv, e.astype(np.int64), e, e.astype(np.int64), False)
        cell, height, sign = np.empty(n, np.int64), np.empty(n), np.empty(n, np.int64)
        _cross(tri, u0, v0, h, nu, nv, cell, height, sign, True)
        # an entry sorts before an exit at one height, so stretches that touch are one
        o = np.lexsort((-sign, height, cell))
        cell, height, sign = cell[o], height[o], sign[o]
        first = np.r_[True, cell[1:] != cell[:-1]] if n else np.zeros(0, bool)
        run = np.cumsum(sign)
        start = np.maximum.accumulate(np.where(first, np.arange(n), 0)) if n else np.zeros(0, int)
        depth = run - (run[start] - sign[start]) if n else run
        inn = (depth == 1) & (sign == 1)
        out = (depth == 0) & (sign == -1)
        # a column that does not close (a hairline crack in the mesh) is dropped, not guessed
        if n:
            last = np.r_[first[1:], True]
            bad = np.unique(cell[(last & (depth != 0)) | (depth < 0)])
            if len(bad):
                keep = ~np.isin(cell, bad)
                inn &= keep
                out &= keep
        return Columns(axis, u0, v0, h, nu, nv, cell[inn], height[inn], height[out])

    def mask(self) -> np.ndarray:
        m = np.zeros(self.nu * self.nv, bool)
        m[self.cell] = True
        return m.reshape(self.nu, self.nv)

    def take(self, keep) -> "Columns":
        return Columns(self.axis, self.u0, self.v0, self.h, self.nu, self.nv, self.cell[keep], self.lo[keep],
                       self.hi[keep])

    def inner(self) -> "Columns":
        """Without the outermost ring of columns."""
        from scipy import ndimage
        if not len(self.cell):
            return self
        i, j = self.cell // self.nv, self.cell % self.nv
        i, j = i - i.min(), j - j.min()
        m = np.zeros((i.max() + 1, j.max() + 1), bool)          # only its own patch of the grid: this runs often
        m[i, j] = True
        return self.take(ndimage.binary_erosion(m, np.ones((3, 3), bool))[i, j])

    def uv(self, cell):
        return self.u0 + (cell // self.nv) * self.h, self.v0 + (cell % self.nv) * self.h

    def at(self, cell, w) -> list:
        u, v = self.uv(cell)
        p = [0.0, 0.0, 0.0]
        p[self.axis], p[(self.axis + 1) % 3], p[(self.axis + 2) % 3] = float(w), float(u), float(v)
        return [round(x, 2) for x in p]

    def moved(self, n) -> "Columns":
        """Shifted by whole grid steps `n` along x, y, z; nothing is cut again."""
        a, b = (self.axis + 1) % 3, (self.axis + 2) % 3
        i, j = self.cell // self.nv + n[a], self.cell % self.nv + n[b]
        q = (i >= 0) & (i < self.nu) & (j >= 0) & (j < self.nv)
        d = n[self.axis] * self.h
        return Columns(self.axis, self.u0, self.v0, self.h, self.nu, self.nv, (i * self.nv + j)[q], self.lo[q] + d,
                       self.hi[q] + d)

    def across(self, cell, w):
        """(lo, hi) of the stretch in column `cell` nearest height `w`."""
        lo, hi = np.zeros(len(cell)), np.zeros(len(cell))
        for n in range(len(cell)):
            i, j = np.searchsorted(self.cell, [cell[n], cell[n] + 1])
            if i < j:
                q = i + int(np.argmin(np.maximum(self.lo[i:j] - w[n], w[n] - self.hi[i:j])))
                lo[n], hi[n] = self.lo[q], self.hi[q]
        return lo, hi

    def wide(self, m: int) -> "Columns":
        """The same columns on a grid `m` steps wider all round."""
        return Columns(self.axis, self.u0 - m * self.h, self.v0 - m * self.h, self.h, self.nu + 2 * m, self.nv + 2 * m,
                       (self.cell // self.nv + m) * (self.nv + 2 * m) + self.cell % self.nv + m, self.lo, self.hi)

    def volume(self) -> float:
        return float((self.hi - self.lo).sum() * self.h ** 2)


def union(cols: list[Columns]) -> Columns:
    """The columns of several bodies together, overlaps merged."""
    c0 = cols[0]
    cell = np.concatenate([c.cell for c in cols])
    lo, hi = np.concatenate([c.lo for c in cols]), np.concatenate([c.hi for c in cols])
    o = np.lexsort((lo, cell))
    cell, lo, hi = cell[o], lo[o], hi[o]
    if len(cell):
        span = float(hi.max() - lo.min()) + 1.0            # columns laid end to end, so one running maximum does
        top = np.maximum.accumulate(hi + cell * span)
        new = np.r_[True, (lo + cell * span)[1:] > top[:-1]]
        i = np.flatnonzero(new)
        hi = np.maximum.reduceat(hi, i)
        cell, lo = cell[i], lo[i]
    return Columns(c0.axis, c0.u0, c0.v0, c0.h, c0.nu, c0.nv, cell, lo, hi)


@njit(cache=True)
def _next(cell, lo, hi, oc, ol, oh, up, slack, out):
    """Both sorted by column then height; the work goes with the part's columns, not the other's."""
    for i in range(len(cell)):
        out[i] = np.inf
        a, b = 0, len(oc)
        while a < b:                                        # the other's first stretch in this column
            m = (a + b) // 2
            if oc[m] < cell[i]:
                a = m + 1
            else:
                b = m
        while a < len(oc) and oc[a] == cell[i]:
            if up and oh[a] > hi[i] - slack:
                out[i] = max(ol[a] - hi[i], 0.0)
                break
            if not up and ol[a] < lo[i] + slack:
                out[i] = max(lo[i] - oh[a], 0.0)            # the last one below is the nearest
            a += 1


def _gaps(part: Columns, other: Columns, side: int):
    """Per stretch of `part`: the free length from its end on `side` (+1 the
    top) to where `other` next begins, inf when nothing is there; 0 when
    `other` already stands on that end."""
    out = np.empty(len(part.cell))
    _next(part.cell, part.lo, part.hi, other.cell, other.lo, other.hi, side > 0, TOUCH, out)
    return out


def _overlap(a: Columns, b: Columns) -> tuple[float, float]:
    """(deepest shared stretch, shared volume) of two bodies."""
    d, vol = _shared(a, b)
    return float(d.max(initial=0.0)), vol


def _shared(a: Columns, b: Columns):
    """Per stretch of `a` the longest length it shares with `b`; the volume."""
    worst, vol = np.zeros(len(a.cell)), 0.0
    if not len(a.cell) or not len(b.cell):
        return worst, vol
    first = np.searchsorted(b.cell, a.cell, side="left")
    last = np.searchsorted(b.cell, a.cell, side="right")
    for k in range(int((last - first).max(initial=0))):
        i = first + k
        ok = i < last
        j = np.minimum(i, len(b.cell) - 1)
        d = np.where(ok, np.minimum(a.hi, b.hi[j]) - np.maximum(a.lo, b.lo[j]), 0.0)
        d = np.maximum(d, 0.0)
        worst = np.maximum(worst, d)
        vol += float(d.sum())
    return worst, vol * a.h ** 2


# ------------------------------------------------------------------ product
class _Tri:
    """Bare triangles where a mesh is asked for."""
    def __init__(self, triangles):
        self.triangles = triangles


@dataclass
class _Body:
    id: str
    mesh: object
    role: str                                             # "part" | "component"
    d: dict
    ids: list = field(default_factory=list)               # the components that move as one


def _mesh_of(shape, base_dir):
    import trimesh
    if hasattr(shape, "triangles"):
        return shape
    if isinstance(shape, str):
        shape = {"type": "mesh", "path": shape}
    if shape.get("type") == "mesh" and str(shape.get("path", "")).lower().endswith((".stl", ".obj", ".ply", ".3mf")):
        p = shape["path"] if os.path.isabs(shape["path"]) else os.path.join(base_dir or ".", shape["path"])
        return trimesh.load(p, force="mesh")
    from .enclosure import _shape_spec
    from .handoff import _fine_mesh_shape
    from .shapes import trimesh_from_manifold
    from .sharp import exact_manifold
    sh = _fine_mesh_shape(_shape_spec(shape, base_dir), base_dir)
    return sh.mesh if getattr(sh, "mesh", None) is not None else trimesh_from_manifold(exact_manifold(sh))


def _main_body(mesh):
    """(the largest body with its hollows, [(mm^3, centre) of the pieces not
    joined to it]). A shell drawn into the largest one is joined to it."""
    import trimesh
    if not mesh.is_watertight:
        return mesh, []
    bits = sorted(mesh.split(only_watertight=False), key=lambda q: -float(q.volume))
    if len(bits) < 2 or bits[1].volume <= 0:
        return mesh, []
    keep, loose = [bits[0]] + [q for q in bits if q.volume <= 0], []
    main = trimesh.util.concatenate(keep) if len(keep) > 1 else keep[0]
    for q in bits[1:]:
        if q.volume <= 0:
            continue
        if not main.contains(q.vertices[:: max(1, len(q.vertices) // 200)]).any():
            loose.append((float(q.volume), [round(float(x), 1) for x in q.bounds.mean(axis=0)]))
        else:
            keep.append(q)
    return trimesh.util.concatenate(keep) if len(keep) > 1 else main, loose


def load_product(path: str) -> tuple[dict, str]:
    """A product file, or the folder `loadpath enclosure --run` wrote."""
    if os.path.isdir(path):
        return product_from_enclosure(path), os.path.abspath(path)
    with open(path) as fh:
        return json.load(fh), os.path.dirname(os.path.abspath(path))


def product_from_enclosure(out_dir: str, parts: dict | None = None) -> dict:
    """The product an enclosure folder holds: the delivered part of each
    half (or `parts`, {id: mesh path}), the placed components and what the
    brief said of them (<out>/brief.json)."""
    from .enclosure import _delivered
    studies = sorted(f for f in os.listdir(out_dir) if f.endswith(".study.json"))
    if not studies:
        raise ValueError(f"{out_dir}: no <name>.study.json (run `loadpath enclosure` first)")
    bp = os.path.join(out_dir, "brief.json")
    brief = json.load(open(bp)) if os.path.exists(bp) else {}
    name = brief.get("name")
    whole = f"{name}.study.json" if name and f"{name}.study.json" in studies else min(studies, key=len)
    study = json.load(open(os.path.join(out_dir, whole)))
    said = {c.get("id"): c for c in brief.get("components") or []}
    found = []
    if parts is None:
        parts = {}
        for half in ("", "-base", "-cover"):
            d = os.path.join(out_dir, "design" + half)
            if os.path.isdir(d):
                stl, _ = _delivered(d, study["name"] + half)
                if stl and os.path.exists(stl):
                    parts["shell" + half] = stl
    for pid, p in parts.items():
        # the plain shell skinribs.py sized for this half, if one was written
        plain = os.path.join(out_dir, pid.replace("shell", "conventional", 1), "conventional.json")
        found.append({"id": pid, "shape": os.path.abspath(p), "process": study.get("process") or ("milling" if study.get("milling") else None),
                      "material": study.get("material"),
                      **({"baseline": json.load(open(plain))} if os.path.exists(plain) else {})})
    if not found:
        raise ValueError(f"{out_dir}: no delivered part (run `loadpath enclosure ... --run`)")
    how, part = _joint(out_dir), _joined(out_dir)
    for q in found:
        if q["id"].endswith(part) and how:
            q["held"] = how
    plugs = (brief.get("loads") or {}).get("connector") or []
    plugs = {c.get("component"): c.get("type") for c in (plugs if isinstance(plugs, list) else [plugs])}
    comps, plans, clips = [], _planned(out_dir), _clips(out_dir)
    for k in study.get("keepOut") or []:
        c = said.get(k.get("id"), {} if not said else None)
        if c is None or not k.get("body"):
            continue
        plan = plans.get(k["id"]) or {}
        if plan.get("tape"):                     # the design's own, where the brief says nothing
            c = {"held": plan["tape"].get("by", "tape"), **c}
        pads = _pads(plan)
        comps.append({"id": k["id"], "shape": k["shape"],
                      **{a: c[a] for a in ("mass", "installedOn", "external", "alignTo", "held", "mount", "kind",
                                           "tolerance", "growth", "joint", "watts", "maxTemp", "role") if a in c},
                      **({"pads": pads} if pads else {}),
                      **({"clips": clips[k["id"]]} if k["id"] in clips else {}),
                      **({"connector": said_} if (said_ := plugs.get(k["id"]) or (c.get("connector") if c.get("alignTo") else None)) else {}),
                      **({"insertFrom": k["insertFrom"]} if k.get("insertFrom") is not None else {})})
    for q in comps:
        # ribs it presses flat going in, drawn a little into it: each half says which (shells.apply_split)
        got = [k["crushes"] for f in studies if f != whole for k in json.load(open(os.path.join(out_dir, f))).get("keepOut") or [] if k.get("id") == q["id"] and k.get("crushes")]
        if got:
            q["crushes"] = got[0] if len(got) == 1 else {"type": "union", "shapes": got}
    sk = study.get("skin") if isinstance(study.get("skin"), dict) else {}
    given = brief.get("openings") or []
    ops = [{"id": (given[i].get("id") if i < len(given) and isinstance(given[i], dict) else None) or f"opening-{i}",
            **{a: o[a] for a in ("shape", "inward", "depth") if a in o}} for i, o in enumerate(sk.get("openings") or [])]
    _stand_in(comps, ops, plugs, out_dir)
    pushes = (brief.get("loads") or {}).get("press") or []
    placed = _placed(out_dir) if brief.get("wires") else {}
    laid = _laid(out_dir) if brief.get("wires") else {}
    wires = [{**w, **{k: _wire_end(w.get(k), said, placed) for k in ("from", "to")},
              **({"length": laid[i], "sources": {**(w.get("sources") or {}), "length": "as laid (wires.py)"}} if w.get("length") is None and (i := w.get("id") or f"wire-{n}") in laid else {})}
             for n, w in enumerate(brief.get("wires") or [])]
    return {"name": study["name"], "exterior": study.get("designSpace"), "parts": found, "components": comps,
            "openings": ops, "assembly": brief.get("assembly"), "rest": brief.get("rest"), "wires": wires, **_lip(out_dir),
            **({"wall": brief["skin"]} if isinstance(brief.get("skin"), (int, float)) and brief["skin"] else {}),
            "press": [{"face": q.get("face", "+z"), "force": q["force"]}
                      for q in (pushes if isinstance(pushes, list) else [pushes])]}


def _stand_in(comps, ops, plugs, out_dir):
    """A socket that no `alignTo` lines up, but a cable goes in from outside (a load of its plug): the opening its middle is in front of, the
    smallest. A board from a parts list is lined up by one port alone, and its others were read by nothing."""
    from .shapes import shape_from_spec
    for c in comps:
        if c.get("alignTo") or c["id"] not in plugs:
            continue
        mid, held = np.mean(shape_from_spec(c["shape"], out_dir).bounds(), axis=0), []
        for o in ops:
            if o.get("inward") is None:
                continue
            k, lo, hi = "xyz".index(o["inward"][-1]), *(np.asarray(v, float) for v in shape_from_spec(o["shape"], out_dir).bounds())
            s = -1.0 if o["inward"][0] == "-" else 1.0
            across = [a for a in range(3) if a != k]
            if s * mid[k] > s * (lo if s > 0 else hi)[k] and (lo[across] < mid[across]).all() and (mid[across] < hi[across]).all():
                # (of two in line, one on each side of the product, the nearer)
                held.append((abs(mid[k] - 0.5 * (lo + hi)[k]), float(np.prod((hi - lo)[across])), o["id"]))
        if held:
            c["alignTo"] = {"opening": min(held)[2]}


def _joined(out_dir) -> str:
    """The half the joint holds: the cover, or the base where its screws run on into nuts on a board the cover carries (a
    smartwatch's cover has no hole at all)."""
    p = os.path.join(out_dir, "enclosure.json")
    ss = ((json.load(open(p)).get("split") or {}) if os.path.exists(p) else {}).get("screws") or []
    return "-base" if ss and all(q.get("threadIn") not in (None, "cover") for q in ss) else "-cover"


def _joint(out_dir) -> dict | None:
    """What the split drew to close the halves, as a part's `held`."""
    p = os.path.join(out_dir, "enclosure.json")
    sp = (json.load(open(p)).get("split") or {}) if os.path.exists(p) else {}
    if sp.get("screws"):
        # each head's seat and way in, as drawn in the base (shells.py)
        ss = [{"size": q["size"], "head": q["base"]["seat"], "toward": q["base"]["direction"],
               **({"insert": q["cover"]["insert"]} if (q.get("cover") or {}).get("insert") else {}),
               **({"into": "nut"} if q.get("threadIn") not in (None, "cover") else {})}
              for q in sp["screws"] if q.get("size") and q.get("base")]
        return {"by": "screw", **({"screws": ss} if len(ss) == len(sp["screws"]) else {})}
    sn = sp.get("snaps") or {}
    if not sn.get("count"):
        return None
    if sn.get("form") in ("lip", "ring") and sn.get("strain") and sn.get("deflection"):
        # a bar held at both ends, or the outer wall spreading: no cantilever. Linear, so what the split solved
        # scales to the strain the material allows, in the plane and across the layers
        g = sn.get("gives") or {}
        most = min(a / e for a, e in ((sn.get("allowable"), sn["strain"]), ((g or sn).get("allowableAcross"), (g or sn).get("strainAcross"))) if a and e)
        return {"by": "snap", "gives": round(sn["deflection"] * most, 2), **({"stuck": True} if _stuck(sn) else {})}
    return {"by": "snap", **{k: sn[k] for k in ("length", "thickness") if sn.get(k)}, **({"stuck": True} if _stuck(sn) else {})}


def _stuck(sn) -> bool:
    """Whether a split's own snaps hold until one breaks: square backs, or sloped ones that friction may lock."""
    return float(sn.get("returnAngle") or 0.0) >= 89.0 or (sn.get("opening") or {}).get("ok") is False


def _lip(out_dir) -> dict:
    """The lip the split drew, {"lip": {height, width}}."""
    p = os.path.join(out_dir, "enclosure.json")
    lip = ((json.load(open(p)).get("split") or {}).get("lip") or {}) if os.path.exists(p) else {}
    return {"lip": {k: lip[k] for k in ("height", "width")}} if lip.get("height") else {}


def _planned(out_dir) -> dict:
    """What mounts.py planned to hold each component with: {id: record}."""
    p = os.path.join(out_dir, "enclosure.json")
    r = json.load(open(p)) if os.path.exists(p) else {}
    h = r.get("holding") or (r.get("split") or {}).get("holding") or {}
    return h.get("parts") or {}


def _clips(out_dir) -> dict:
    """{component: its planned clips over an edge, [{"in", "at", "faces", "width", "gives"}]}. `gives` is the bend mounts.py
    sized the arm for, times what its strain has to spare: linear, as that strain is."""
    p = os.path.join(out_dir, "enclosure.json")
    r = json.load(open(p)) if os.path.exists(p) else {}
    out = {}
    for f in ((r.get("holding") or (r.get("split") or {}).get("holding") or {}).get("features") or []):
        sf = [c["sf"] / c["target"] for c in f.get("checks") or [] if c["id"] == "strain"]
        if f.get("kind") == "clip" and f.get("width") and f.get("at") and sf:
            out.setdefault(f["part"], []).append({**{k: f[k] for k in ("in", "at", "faces", "width")}, "gives": round(f["bends"] * min(sf), 2)})
    return out


def _pads(plan: dict) -> dict:
    """{direction: pad} of the foam pads a component's plan stops it with."""
    return {d: {"on": q["by"][4:], "free": q["freeThickness"], "area": q["area"], "kPa": q["kPaAtQuarterSqueeze"]}
            for d, v in (plan.get("stops") or {}).items() for q in v if str(q.get("by")).startswith("pad:")}


def _placed(out_dir) -> dict:
    """{component: (rotation, translation)} the placement gave it."""
    p = os.path.join(out_dir, "enclosure.json")
    got = ((json.load(open(p)).get("placement") or {}).get("components") or {}) if os.path.exists(p) else {}
    m = {i: np.asarray(c["matrix"], float) for i, c in got.items() if c.get("matrix")}
    return {i: (q[:3, :3], q[:3, 3]) for i, q in m.items()}


def _laid(out_dir) -> dict:
    """{wire: mm} of the leads that were laid with no length said: what to cut them to."""
    p = os.path.join(out_dir, "enclosure.json")
    got = (json.load(open(p)).get("wires") or {}) if os.path.exists(p) else {}
    return {i: q["length"] for i, q in got.items() if isinstance(q, dict) and q.get("length")}


def _wire_end(e, comps, placed):
    """A brief's wire end ("board.J1", or a port in the product's frame) as {component?, at, direction}: where the lead leaves
    in the placed product. Only the component when its port or its place is not known: the lead may then leave it anywhere."""
    from .wires import _port_world
    if isinstance(e, dict):
        name = e.get("component") or e.get("part") or e.get("body")
        return {**({"component": name} if name else {}), **{k: e[k] for k in ("at", "direction", *_HELD_BY) if k in e}}
    name, _, port = str(e).partition(".")
    port = next((q for q in (comps.get(name) or {}).get("ports") or [] if q.get("id") == port), {})
    try:
        q = _port_world(e, comps, placed)
    except ValueError:
        q = None
    return {"component": name, **({k: [float(x) for x in q[k]] for k in ("at", "direction")} if q else {}), **{k: port[k] for k in _HELD_BY if k in port}}


def _kind(c: dict) -> tuple[str | None, str | None]:
    """(kind, what was assumed)."""
    if c.get("kind"):
        return c["kind"], None
    words = str(c.get("id", "")).lower()
    if any(w in words for w in ("lipo", "battery", "pouch")) and not any(w in words for w in ("holder", "door", "clip")):
        return "pouch-cell", "read as a pouch cell from its name; say `kind` to change that"
    return None, None


# ------------------------------------------------------------------ measures
def _row(subject, value, verdict, why, *, unit="mm", limit=None, at=None, fix=None, **more) -> dict:
    v = None if value is None or (isinstance(value, float) and not math.isfinite(value)) else value
    return {"subject": subject, "value": round(v, 3) if isinstance(v, float) else v, "unit": unit,
            "limit": limit, "verdict": verdict, "why": why, **({"at": at} if at is not None else {}),
            **({"fix": fix} if fix and verdict in ("fail", "warn") else {}), **more}


def _measure(mid, title, rows, sources) -> dict:
    order = ("fail", "unmeasured", "warn", "pass", "info")
    v = next((o for o in order if any(r["verdict"] == o for r in rows)), "unmeasured")
    judged = [r for r in rows if r["verdict"] in ("fail", "warn", "pass")]
    return {"id": mid, "title": title, "verdict": v, "passed": sum(r["verdict"] != "fail" for r in judged),
            "judged": len(judged), "sources": list(sources), "rows": rows}


def _off_ribs(mesh, ribs) -> tuple:
    """(a printed part less the ribs a component presses flat on it, the share of them it has): what a seat can jam on is the face behind them."""
    from .shapes import manifold_from_trimesh, trimesh_from_manifold
    m, rib = manifold_from_trimesh(mesh), ribs.to_manifold()
    there = float((m ^ rib).volume()) / max(float(rib.volume()), 1e-9)
    if there <= 0.01:
        return mesh, 0.0
    for q in rib.decompose():
        # (0.02 mm more all round: cut along its own faces, films of it were left, and read as a wall 0.01 mm off the socket)
        lo, hi = np.reshape(q.bounding_box(), (2, 3))
        by, mid = 1.0 + 0.04 / (hi - lo), 0.5 * (lo + hi)
        m = m - q.translate(tuple(-mid)).scale(tuple(by)).translate(tuple(mid))
    return trimesh_from_manifold(m), there


class _Reading:
    def __init__(self, product: dict, base_dir, h: float = 0.2):
        self.p = product
        self.base = base_dir
        self.parts = [_Body(x["id"], _mesh_of(x["shape"], base_dir), "part", x) for x in product.get("parts") or []]
        self.loose = {}                                   # {part: [(mm^3, where)]}: what is not joined to it
        for b in self.parts:
            b.mesh, self.loose[b.id] = _main_body(b.mesh)
        comps = {x["id"]: _Body(x["id"], _mesh_of(x["shape"], base_dir), "component", x)
                 for x in product.get("components") or []}
        if not self.parts or not comps:
            raise ValueError("a product needs at least one entry in `parts` and one in `components`")
        self.ribs = {}                                    # {component: the share of its crush ribs that is there}
        for i, c in comps.items():
            if c.d.get("crushes"):
                from .shapes import shape_from_spec
                got = []
                for b in self.parts:
                    b.mesh, there = _off_ribs(b.mesh, shape_from_spec(c.d["crushes"], base_dir))
                    got.append(there)
                self.ribs[i] = max(got)

        def root(i):
            seen = set()
            while comps[i].d.get("installedOn") in comps and i not in seen:
                seen.add(i)
                i = comps[i].d["installedOn"]
            return i
        self.comps = comps
        self.groups = {}
        for i, b in comps.items():
            self.groups.setdefault(root(i), []).append(i)
        lo = np.min([b.mesh.bounds[0] for b in self.bodies()], axis=0)
        hi = np.max([b.mesh.bounds[1] for b in self.bodies()], axis=0)
        self.lo, self.hi = lo, hi
        # off the drawing's round numbers, so no column runs along an edge
        self.frame = {}
        for k in range(3):
            a, b = (k + 1) % 3, (k + 2) % 3
            self.frame[k] = (lo[a] - 1.0137 * h, lo[b] - 1.0291 * h, h, int((hi[a] - lo[a]) / h) + 4,
                             int((hi[b] - lo[b]) / h) + 4)
        self._c, self._made, self.loaded, self.h = {}, {}, {}, h
        kinds = {i: _kind(b.d) for i, b in comps.items()}
        self.kind = {g: next((kinds[i][0] for i in ids if kinds[i][0]), None) for g, ids in self.groups.items()}
        self.assumed = {g: next((kinds[i][1] for i in ids if kinds[i][1]), None) for g, ids in self.groups.items()}

    def bodies(self):
        return self.parts + list(self.comps.values())

    def members(self, x) -> list[str]:
        """The bodies that move together as `x`."""
        return self.groups.get(x) or self.loaded.get(x) or [x]

    def rides(self, g):
        """The printed part a taped or glued component comes away with, and
        whether that was said (`installedOn`) or read (the part it lies on)."""
        on = self.comps[g].d.get("installedOn")
        if on in [b.id for b in self.parts]:
            return on, "as said"
        if _declared(self, g) not in ("tape", "glue", "foam"):
            return None, None
        near = []
        for b in self.parts:
            faced = 0.0
            for k in range(3):
                c, o = self.cols(g, k), self.cols(b.id, k)
                deep, vol = _overlap(c, o)
                faced = max([faced, vol / max(deep, TOUCH)] + [
                    float((_gaps(c, o, side) <= self.fit(g)[1]).sum()) * c.h ** 2 for side in (-1, 1)])
            near.append((faced, b.id))
        faced, b = max(near)
        return (b, "the part it lies on") if faced > 0 else (None, None)

    def mesh(self, i):
        return self.comps[i].mesh if i in self.comps else next(b.mesh for b in self.parts if b.id == i)

    def cols(self, bid, axis) -> Columns:
        if (bid, axis) not in self._c:
            m = [Columns.of(self.mesh(i), axis, self.frame) for i in self.members(bid)]
            self._c[bid, axis] = union(m) if len(m) > 1 else m[0]
        return self._c[bid, axis]

    def solids(self, but=()):
        return [x for x in [b.id for b in self.parts] + list(self.groups) if x not in but]

    def making(self, b) -> dict:
        """processcheck's read of a powder or resin part, once."""
        if b.id not in self._made:
            from .processcheck import check_process
            pr, mat = b.d.get("process"), b.d.get("material")
            self._made[b.id] = check_process(b.mesh, pr.get("type") if isinstance(pr, dict) else pr,
                                             build=b.d.get("build"), slicer=False,
                                             material=mat.get("name") if isinstance(mat, dict) else mat)
        return self._made[b.id]

    def accuracy_of(self, b) -> tuple[float, str]:
        from .interiorfits import _wall
        a, src = _wall(self, b.id)
        if a is None:
            raise ValueError(f"part {b.id}: {src}; give `accuracy` (+- mm)")
        return a, src if b.d.get("accuracy") is None else f"{b.id}: {src}"

    def accuracy(self) -> tuple[float, str]:
        """The least accurate part's."""
        return max((self.accuracy_of(b) for b in self.parts), key=lambda q: q[0])

    def fit(self, g) -> tuple[float, float]:
        tol = max(float(self.comps[i].d.get("tolerance", 0.2)) for i in self.groups[g])
        f = math.hypot(self.accuracy()[0], tol)
        return f, 2 * f

    def growth(self, g):
        """mm a cell grows along its thinnest way over its life: as given,
        or the share interiorlayout.py reserves for a pouch cell."""
        from .interiorlayout import swelling
        b = self.comps[g]
        got = swelling({**b.d, "kind": self.kind.get(g)}, np.ptp(b.mesh.bounds, axis=0))
        return got[1] if got else None

    def mass(self, g):
        """(kg or None, mm3) of a group."""
        m = [self.comps[i].d.get("mass") for i in self.groups[g]]
        return sum(map(float, filter(None, m))) or None, sum(abs(float(self.comps[i].mesh.volume)) for i in self.groups[g])

    def leans(self, g, o) -> str | None:
        """Why component `o` may not be what stops `g`, or None if it may. A
        door or cover given as a component is housing."""
        if self.comps[o].d.get("external"):
            return None
        if self.kind.get(o) == "pouch-cell":
            return f"the pouch cell {o}, which nothing may press on"
        if (self.kind.get(g) or "").endswith("cell"):
            return f"{o}, whose parts a cell may not stand on"
        (mg, vg), (mo, vo) = self.mass(g), self.mass(o)
        if (mg > mo) if mg and mo else vg > vo:
            return f"{o}, which is lighter: its parts would carry {g} in a drop"
        return None

    def travel(self, g) -> dict:
        """{direction: {gap, by, at, contacts}} of one group: how far it
        slides before it meets each other body."""
        out = {}
        for k in range(3):
            c = self.cols(g, k).inner()
            others = {o: self.cols(o, k) for o in self.solids(but=(g,))}
            for side in (-1, 1):
                best = {"gap": math.inf, "by": None, "at": None}
                rows = {}
                for o, oc in others.items():
                    gp = _gaps(c, oc, side)
                    if not len(gp):
                        continue
                    gp[self._skin(g, o, c, oc, gp)] = np.inf
                    i = int(np.argmin(gp))
                    rows[o] = (float(gp[i]), gp)
                    if gp[i] < best["gap"]:
                        best = {"gap": float(gp[i]), "by": o,
                                "at": c.at(c.cell[i], c.hi[i] if side > 0 else c.lo[i])}
                best["each"] = {o: r[0] for o, r in rows.items()}
                best["_touch"] = {o: c.cell[r[1] <= best["gap"] + TOUCH] for o, r in rows.items()}
                best["_cols"] = c
                out[("+" if side > 0 else "-") + "xyz"[k]] = best
        return out

    def _skin(self, g, o, c, oc, gp):
        """The stretches of `c` that a skin thinner than TOUCH would stop:
        drawn a hair into the face it rests on, a body still slides along it."""
        k, at = c.axis, np.flatnonzero(gp <= 0.0)
        at = at[_shared(c.take(at), oc)[0] > TOUCH]
        if not len(at):
            return at
        # the middle of what they share, looked at along the other two axes
        i = np.searchsorted(oc.cell, c.cell[at], side="left")
        lo, hi = np.zeros(len(at)), np.full(len(at), -np.inf)
        for _ in range(int(np.bincount(oc.cell).max(initial=0))):
            j = np.minimum(i, len(oc.cell) - 1)
            ok = oc.cell[j] == c.cell[at]
            a, b = np.maximum(c.lo[at], oc.lo[j]), np.minimum(c.hi[at], oc.hi[j])
            new = ok & (b - a > hi - lo)
            lo, hi = np.where(new, a, lo), np.where(new, b, hi)
            i = i + 1
        p = np.zeros((len(at), 3))
        p[:, k], (p[:, (k + 1) % 3], p[:, (k + 2) % 3]) = 0.5 * (lo + hi), c.uv(c.cell[at])
        thin = np.zeros(len(at), bool)
        for a in ((k + 1) % 3, (k + 2) % 3):
            u0, v0, h, nu, nv = self.frame[a]
            cell = np.rint((p[:, (a + 1) % 3] - u0) / h).astype(int) * nv + np.rint((p[:, (a + 2) % 3] - v0) / h).astype(int)
            mine, its = self.cols(g, a).across(cell, p[:, a]), self.cols(o, a).across(cell, p[:, a])
            both = np.minimum(mine[1], its[1]) - np.maximum(mine[0], its[0])
            thin |= (both > 0.0) & (both <= TOUCH)
        return at[thin]

    def turned(self, g, k, axis, angle, pivot, wider=0) -> Columns:
        """The group's columns along `k` once turned about `axis` through
        `pivot`, on a grid `wider` steps past the product all round."""
        u0, v0, h, nu, nv = self.frame[k]
        frame = {k: (u0 - wider * h, v0 - wider * h, h, nu + 2 * wider, nv + 2 * wider)}
        a, b = (axis + 1) % 3, (axis + 2) % 3
        c, s = math.cos(angle), math.sin(angle)
        cs = []
        for i in self.members(g):
            m = self.mesh(i)
            t = np.array(m.triangles, float) - pivot
            u, v = t[:, :, a].copy(), t[:, :, b].copy()
            t[:, :, a], t[:, :, b] = c * u - s * v, s * u + c * v
            cs.append(Columns.of(_Tri(t + pivot), k, frame))
        return union(cs) if len(cs) > 1 else cs[0]

    def box(self, x):
        b = np.array([self.mesh(i).bounds for i in self.members(x)])
        return b[:, 0].min(axis=0), b[:, 1].max(axis=0)

    def swing(self, g) -> dict:
        """{turn: how far its farthest point has moved (mm) when it is
        stopped, inf if nothing stops it; None for a turn that changes
        nothing (a round part about its own axis)}."""
        floor, top = self.fit(g)
        lo = np.min([self.comps[i].mesh.bounds[0] for i in self.groups[g]], axis=0)
        hi = np.max([self.comps[i].mesh.bounds[1] for i in self.groups[g]], axis=0)
        stops = [b.id for b in self.parts] + [o for o in self.groups if o != g and _declared(self, o)
                                              and self.leans(g, o) is None]
        out = {}
        for axis in range(3):
            a, b = (axis + 1) % 3, (axis + 2) % 3
            still = {(o, k): _overlap(self.cols(g, k).inner(), self.cols(o, k))[0] for k in (a, b) for o in stops}
            mid = 0.5 * (lo + hi)
            near = self.cols(g, a)
            odd = _overlap(self.turned(g, a, axis, 0.65, mid), near)[1]      # 37 degrees: no polygon's symmetry
            if odd > 0.98 * near.volume():
                out["-" + "xyz"[axis]] = out["+" + "xyz"[axis]] = None
                continue
            for sign in (-1, 1):
                live = []
                for pu in lo[a] + (hi[a] - lo[a]) * _PIVOTS:
                    for pv in lo[b] + (hi[b] - lo[b]) * _PIVOTS:
                        q = mid.copy()
                        q[a], q[b] = pu, pv
                        live.append((q, math.hypot(max(hi[a] - pu, pu - lo[a]), max(hi[b] - pv, pv - lo[b]))))
                move, stopped = top, math.inf
                while live:
                    # a pivot that has been stopped stays stopped; one past 45 degrees is free
                    ang = {id(x): move / x[1] for x in live}
                    if any(v > math.pi / 4 for v in ang.values()):
                        break
                    live = [x for x in live if not any(
                        _overlap(c, self.cols(o, k))[0] > still[o, k] + max(0.5 * floor, TOUCH)
                        for k in (a, b) for c in [self.turned(g, k, axis, sign * ang[id(x)], x[0]).inner()]
                        for o in stops)]
                    if not live:
                        stopped = move
                    move *= 2
                out[("+" if sign > 0 else "-") + "xyz"[axis]] = stopped
        return out

    def centre(self, g):
        m, s = 0.0, np.zeros(3)
        for i in self.groups[g]:
            b = self.comps[i]
            w = float(b.d.get("mass") or 0.0) or 1e-6 * abs(float(b.mesh.volume))
            c = b.mesh.center_mass if b.mesh.is_watertight else b.mesh.bounds.mean(axis=0)
            m, s = m + w, s + w * np.asarray(c)
        return s / m


def _declared(r: _Reading, g):
    """What `g` is said to be held by, unless the geometry shows it is not there (fastened.py)."""
    from .fastened import _by, refuted
    by = _by(r.comps[g].d)
    return None if by and refuted(r, g) else by


def _held(b):
    h = b.d.get("held")
    return h.get("by") if isinstance(h, dict) else h


def _over(centre, c: Columns, cells) -> bool | None:
    """Is the centre of mass over the contacts' hull (seen along the axis)?"""
    u, v = c.uv(cells)
    a, b = centre[(c.axis + 1) % 3], centre[(c.axis + 2) % 3]
    q = np.unique(np.c_[u, v], axis=0) - [a, b]
    if len(q) < 3:
        return False
    # inside the hull unless some line through the point has every contact on one side: the largest empty
    # angle seen from the point is then a half turn or more
    if (np.abs(q) <= c.h).all(axis=1).any():
        return True
    t = np.sort(np.arctan2(q[:, 1], q[:, 0]))
    return bool(np.diff(np.r_[t, t[0] + 2 * math.pi]).max() < math.pi)


def _hung(r: _Reading) -> list:
    """A component on a lighter one (`installedOn`) with no stop of its own some way: the joint between them, not the housing,
    stops it in a drop. The group moves as one piece everywhere else here, so nothing else would say so (a 3 g cell on two
    0.4 mm pins of a 1 g board). `leans`' rule for what may be a stop; how strong the joint is is not read, so it warns."""
    rows = []
    for g, ids in r.groups.items():
        for i in ids:
            d = r.comps[i].d
            on = r.comps.get(d.get("installedOn"))
            if i == g or on is None or d.get("held") or not (d.get("mass") and on.d.get("mass")) or d["mass"] <= on.d["mass"]:
                continue
            top, bare = r.fit(g)[1], []
            for k in range(3):
                c = Columns.of(r.comps[i].mesh, k, r.frame).inner()
                for side in (-1, 1):
                    if min((_gaps(c, r.cols(b.id, k), side).min(initial=math.inf) for b in r.parts), default=math.inf) > top:
                        bare.append(("+" if side > 0 else "-") + "xyz"[k])
            if bare:
                rows.append(_row(i, 6 - len(bare), "warn", f"{1000 * d['mass']:.1f} g on {on.id}, which weighs {1000 * on.d['mass']:.1f}: "
                                 f"toward {', '.join(bare)} only the joint between them stops it", unit="directions",
                                 limit={"min": 6, "within": round(top, 3)}, fix="give it stops of its own, or name what joins them (`held`)"))
    return rows


def _holding(r: _Reading, travel) -> dict:
    held, how = {(g, d) for g in r.groups if _declared(r, g) for d in AXES}, {}
    parts = {b.id for b in r.parts}

    def limit(g, d):
        f, top = r.fit(g)
        gr = r.growth(g)
        thin = int(np.argmin(np.ptp(r.comps[g].mesh.bounds, axis=0)))
        return top + (float(gr) if gr and "xyz".index(d[1]) == thin else 0.0)

    def pad(g, d):
        """The foam pad the design plans there, if it can work: it is squeezed, to no less than a third of its free
        thickness, between a hard part and one that is held that way. A pouch cell has no hard face to press."""
        q = (r.comps[g].d.get("pads") or {}).get(d)
        o = next((x for x, ids in r.groups.items() if q and q["on"] in ids), None)
        if o is None or "pouch-cell" in (r.kind.get(g), r.kind.get(o)) or (o, d) not in held:
            return None
        gap = travel[g][d]["each"].get(o, math.inf)
        return (o, gap, q) if q["free"] / 3 <= gap < q["free"] else None
    padded = {}
    more = True
    while more:                      # a component is a stop once it is stopped that way itself
        more = False
        for g in r.groups:
            for d in AXES:
                if (g, d) in how:
                    continue
                for o, gap in sorted(travel[g][d]["each"].items(), key=lambda x: x[1]):
                    solid = o in parts or ((o, d) in held and r.leans(g, o) is None)
                    if solid and gap <= limit(g, d):
                        held.add((g, d))
                        how[g, d] = (o, gap)
                        more = True
                        break
                else:
                    if (q := pad(g, d)):
                        held.add((g, d))
                        how[g, d], padded[g, d] = q[:2], q[2]
                        more = True
    rows = []
    for g in r.groups:
        dec = _declared(r, g)
        c = r.centre(g)
        dirs = {}
        for d in AXES:
            t = travel[g][d]
            if (g, d) in how:
                o, gap = how[g, d]
                dirs[d] = {"state": "held", "by": o, "gap": round(gap, 3)}
                if (g, d) in padded:
                    dirs[d]["pad"] = padded[g, d]
                elif not _over(c, t["_cols"], t["_touch"].get(o, np.zeros(0, int))):
                    dirs[d]["offCentre"] = True
            elif not math.isfinite(t["gap"]):
                dirs[d] = {"state": "open", "by": None, "gap": None}
            else:
                near = t["gap"] <= limit(g, d)
                lean = r.leans(g, t["by"]) if near and t["by"] not in parts else None
                state = "loose" if not near else "on-loose" if not lean else \
                    "on-cell" if r.kind.get(t["by"]) == "pouch-cell" else "on-part"
                dirs[d] = {"state": state, "by": t["by"], "gap": round(t["gap"], 3), **({"lean": lean} if lean else {})}
        bad = [d for d in AXES if dirs[d]["state"] != "held"]
        say = {"open": "nothing there at all", "loose": "slides {gap:.1f} mm to {by}",
               "on-cell": "stopped only by {lean}", "on-part": "stopped only by {lean}", "on-loose": "stopped only by {by}, itself not held"}
        txt = "; ".join(f"{d} {say[dirs[d]['state']].format(gap=dirs[d]['gap'] or 0, by=dirs[d]['by'], lean=dirs[d].get('lean'))}" for d in bad)
        off = [d for d in AXES if dirs[d].get("offCentre")]
        why = (f"held {6 - len(bad)} of 6 ways" + (f": {txt}" if bad else "")
               + (f"; pushed {', '.join(off)} it bears to one side of its centre of mass" if off else ""))
        turns = r.swing(g)
        top = r.fit(g)[1]
        free = [t for t, q in turns.items() if q == math.inf]
        loose = [t for t, q in turns.items() if q is not None and top < q < math.inf]
        if free:
            why += f"; free to turn about {', '.join(free)}"
        if loose:
            why += (f"; swings about {', '.join(loose)}: its far edge moves up to "
                    f"{max(turns[t] for t in loose):.1f} mm before a seat at its tolerance stops it")
        foam = [d for d in AXES if (g, d) in padded]
        for d in foam:
            q = padded[g, d]
            why += (f"; {d} only by a foam pad on {q['on']}, a part to buy: {q['free']:g} mm free, squeezed to "
                    f"{how[g, d][1]:.1f}, {q['kPa']:g} kPa at a quarter squeeze over {q['area']:g} mm^2")
        if dec and (bad or loose or free):
            why += f". The brief says it is held by {dec}, which is taken as said"
        verdict = "pass" if dec or not (bad or loose or free) else "fail" if bad or free else "warn"
        verdict = "warn" if foam and verdict == "pass" else verdict      # it holds, but a printed ledge needs no buying
        rows.append(_row(g, 6 - len(bad), verdict, why, unit="directions", limit={"min": 6, "within": round(r.fit(g)[1], 3)},
                         fix="add a stop (ledge, rib, boss, clip) or a declared fastening for: " + ", ".join(bad)
                         if bad else "a printed ledge or rib in place of the pad" if foam and not (free or loose)
                         else "hold it at both ends: seats farther apart, against its turning about "
                         + ", ".join(free + loose), directions=dirs,
                         turns={t: "round" if q is None else "free" if q == math.inf else round(q, 2)
                                for t, q in turns.items()}, **({"declared": dec} if dec else {})))
    rows += _hung(r)
    return _measure("holding", "Every component located and held in all six directions", rows,
                    ("fit", "process", "component", "pouch", "statics"))


def _clearance(r: _Reading, travel) -> dict:
    from .interiorfits import _closes, _seats
    rows = []
    printed = [b.id for b in r.parts]
    for g in r.groups:
        floor, _ = r.fit(g)
        worst, vol, who = 0.0, 0.0, None
        for o in r.solids(but=(g,)):
            d = min((_overlap(r.cols(g, k).inner(), r.cols(o, k)) for k in range(3)), key=lambda x: x[0])
            if d[0] > worst:
                worst, vol, who = d[0], d[1], o
        if worst > TOUCH:
            rows.append(_row(g, -worst, "fail", f"stands {worst:.2f} mm inside {who} ({vol:.1f} mm^3)",
                             limit={"min": 0.0}, fix=f"move it or cut {who} back"))
        thin = int(np.argmin(np.ptp(r.comps[g].mesh.bounds, axis=0)))
        size = np.ptp(np.asarray(r.box(g)), axis=0)
        dec = _declared(r, g)
        chain = {q["axis"]: q for q in _seats(r, travel, g)}
        for k in range(3):
            lo, hi = travel[g]["-" + "xyz"[k]], travel[g]["+" + "xyz"[k]]
            play = lo["gap"] + hi["gap"]
            name = f"{g} along {'xyz'[k]}"
            sides = {"-": None if not math.isfinite(lo["gap"]) else round(lo["gap"], 3),
                     "+": None if not math.isfinite(hi["gap"]) else round(hi["gap"], 3)}
            need, why = floor, "tolerances of the seat and the part"
            pouch = r.kind.get(g) == "pouch-cell" and k == thin
            if pouch:
                need, why = floor + float(r.growth(g)), "tolerances plus the cell's growth over its life"
            if not math.isfinite(play):
                rows.append(_row(name, None, "info", "open on one side, so nothing can pinch it", sides=sides))
                continue
            jam = 0.5 * math.erfc(3 * (play - (need - floor)) / floor / math.sqrt(2))
            # tape or a clamp takes up a seat's tolerance, not a cell that grows
            v = "pass" if play >= need - 0.005 else "warn" if (dec and not pouch) or play - (need - floor) > floor / 3 else "fail"
            # what printing closes in a drawn gap warns, and never fails: two makers' printed seats that work would
            shut = sum(0.5 * _closes(r, q["by"], float(size[k]), gap=k) for q in (lo, hi) if q["by"] in printed)
            v = "warn" if v == "pass" and play - shut < need - 0.005 else v
            two = {b.id: _held(b) for b in r.parts if b.id in (lo["by"], hi["by"])}
            clamp = v == "fail" and not pouch and len(two) == 2 and any(two.values())
            v = "warn" if clamp else v
            txt = f"{play:.2f} mm of play between {lo['by']} and {hi['by']}; {need:.2f} needed ({why})"
            if shut > 0.005:
                txt += f"; printed, the walls take about {shut:.2f} of it"
            if clamp:
                txt += f"; {next(filter(None, two.values()))} pulls them onto it, so about {100 * jam:.0f}% do not close flush"
            elif play < need - 0.005:
                txt += f"; about {100 * jam:.0f}% of pairs jam as drawn"
            if pouch and r.comps[g].d.get("growth") is None:
                txt += ". `growth` (mm) is not given: 10% of its thickness is taken"
            q = chain[k]
            more = {"part": g, "fit": "seats", "case": "drawn"}
            if q["verdict"] == "unmeasured":
                v = v if v == "fail" else "unmeasured"
                txt += f"; not read at its worst size: {q['why']}"
            else:
                # drawn wide enough is not made wide enough: a pass is one at the worst sizes
                v = "warn" if v == "pass" and q["verdict"] != "holds" else v
                txt += (f"; at its worst size {q['left']:.2f} mm is left" if q["left"] >= 0 else
                        f"; at its worst size {-q['left']:.2f} mm short") + f" ({q['read']}), {q['most']['id']} using {q['most']['uses']:.2f}"
                more.update(case="worst", left=round(q["left"], 3), read=q["read"], share=q["short"], most=q["most"])
            rows.append(_row(name, play, v, txt, limit={"min": round(need, 3)}, sides=sides, **more,
                             jam=round(jam, 4), closes=round(shut, 3),
                             fix=f"open the seat to {need + shut:.2f} mm of play, or take the slack with a compliant rib",
                             **({"assumed": r.assumed[g]} if r.assumed[g] else {})))
    for i, there in r.ribs.items():
        rows.append(_row(f"{i}: crush ribs", round(there, 2), "pass" if there > 0.9 else "fail", f"{100 * there:.0f}% of the ribs that take up its play are there",
                         limit={"min": 0.9}, part=i, fit="seats", case="drawn", fix="a cutout, a fillet or a clean-up took them off"))
    from .madeclearance import made_rows
    return _measure("clearance", "Room round each part for tolerances and swelling", rows + made_rows(r),
                    ("fit", "process", "component", "pouch"))


def _share(x: float) -> str:
    return "under 0.01%" if x < 1e-4 else f"about {100 * x:.2g}%"


def _at_worst(q) -> dict:
    """A row of interiorfits.py in this report's words."""
    name = f"{q['subject']}: at its worst size"
    if q["verdict"] == "unmeasured":
        return _row(name, None, "unmeasured", q["why"], part=q["part"], fit="linesUp", case="worst")
    v = {"holds": "pass", "tight": "warn", "fails": "fail"}[q["verdict"]]
    why = f"{q['drawn']:.2f} mm drawn, {max(q['left'], 0.0):.2f} left" if q["left"] >= 0 else \
        f"{q['drawn']:.2f} mm drawn, {-q['left']:.2f} short"
    why += f" ({q['read']}); {q['most']['id']} uses {q['most']['uses']:.2f}"
    if v != "pass":
        why += f"; the two meet in {_share(q['short'])} of products"
    return _row(name, round(q["left"], 3), v, why, limit={"min": 0.0}, part=q["part"], fit="linesUp", case="worst",
                read=q["read"], share=q["short"], most=q["most"], fix=f"{q['add']:.2f} mm more room on that side, or less play")


def _clear_ahead(r, k, s, face, m):
    """(cells with no printed part further out along axis `k` than `face`, the piece of them most of the port `m` looks
    into, or None)."""
    from scipy import ndimage
    f = r.frame[k]
    free = np.ones((f[3], f[4]), bool)
    for p in r.parts:
        pc = r.cols(p.id, k)
        free.ravel()[pc.cell[(pc.hi if s > 0 else -pc.lo) > s * face + TOUCH]] = False
    lab, _ = ndimage.label(free)
    seen = lab[m & free]
    return free, (lab == np.bincount(seen)[1:].argmax() + 1 if len(seen) else None)


def _runs_out(win) -> bool:
    """Whether a space on the grid reaches the grid's edge: open to the side."""
    return bool(win[0].any() or win[-1].any() or win[:, 0].any() or win[:, -1].any())


def _openings(r: _Reading, travel=None) -> dict:
    """`travel` given, each port is also read at its worst case."""
    from scipy import ndimage

    from .interiorfits import edges, grip_room, plug_of, port_rows
    from .portshape import connector_of
    rows = []
    ops = {o.get("id"): o for o in r.p.get("openings") or []}
    for i, b in r.comps.items():
        a = b.d.get("alignTo") or {}
        if not a.get("opening"):
            continue
        name = f"{i} in {a['opening']}"
        inward = (ops.get(a["opening"]) or {}).get("inward")
        out = {"+": "-", "-": "+"}[inward[0]] + inward[1] if isinstance(inward, str) and len(inward) == 2 else None
        if out is None:
            rows.append(_row(name, None, "unmeasured", "the opening has no axis direction (`inward`)"))
            continue
        k, s = "xyz".index(out[1]), 1 if out[0] == "+" else -1
        f = r.frame[k]
        c = Columns.of(b.mesh, k, r.frame)
        face = c.hi.max() if s > 0 else c.lo.min()
        front = c.take(np.abs((c.hi if s > 0 else c.lo) - face) < 0.3)       # its mating face, as placement.py
        outer = inner = -math.inf
        m = front.mask()
        free, win = _clear_ahead(r, k, s, face, m)
        # a part that stands out of its opening (a button, a charging contact) has nothing ahead of it: its opening is
        # read where the wall first closes round it, going back along the part, and its outline there
        at = face
        if win is not None and _runs_out(win):
            back = c.lo.min() if s > 0 else c.hi.max()
            for z in np.arange(s * face - 0.1, s * back, -0.1):
                there = c.take((c.lo <= s * z) & (c.hi >= s * z)).mask()
                free_, win_ = _clear_ahead(r, k, s, s * z, there) if there.any() else (None, None)
                if win_ is not None and not _runs_out(win_):
                    at, m, free, win = s * z, there, free_, win_
                    break
        blocked = float((m & ~free).sum()) / max(1, int(m.sum()))
        if win is None:
            rows.append(_row(name, 1.0, "fail", "the port is wholly behind material", unit="share covered",
                             limit={"max": 0.0}, fix="move the part or the opening"))
            continue
        if _runs_out(win):
            rows.append(_row(name, None, "unmeasured", "the space in front of the port runs past the product's side, "
                                                       "so there is no closed opening to line up with"))
            continue
        # the edge of the opening nearest the port, along the port's axis
        ring = ndimage.binary_dilation(win, iterations=2) & ~win
        for p in r.parts:
            pc = r.cols(p.id, k)
            q = ring.ravel()[pc.cell]
            if q.any():
                top = (pc.hi if s > 0 else -pc.lo)[q]
                if top.max() > outer:
                    outer, inner = float(top.max()), float((pc.lo if s > 0 else -pc.hi)[q][top.argmax()])
        # a port that stands wholly behind the wall only has to let the plug by, and that is no bigger than its mouth
        mouth = ndimage.binary_fill_holes(m) & ~m
        behind = bool(s * face <= inner + TOUCH and mouth.any())
        iu, iv = np.nonzero(win)
        fu, fv = np.nonzero(mouth if behind else m)
        h = f[2]
        edge = np.array([[fu.min() - iu.min(), iu.max() - fu.max()], [fv.min() - iv.min(), iv.max() - fv.max()]]) * h
        # on the shapes themselves where every line finds its edge; the cells are good to 0.2 mm
        wall = sorted((s * outer - s * 1e-6, s * max(inner, outer - 3.0)))
        mid = np.zeros(3)
        mid[(k + 1) % 3], mid[(k + 2) % 3] = f[0] + 0.5 * (fu.min() + fu.max()) * h, f[1] + 0.5 * (fv.min() + fv.max()) * h
        plug = plug_of(b)
        if plug and s * face < outer:
            wall = sorted((s * outer - s * 1e-6, s * max(inner, s * face)))      # what the plug passes on its way in
            fine = edges(r, i, k, s, face, wall, mid, plug=plug)
        else:
            fine = edges(r, i, k, s, at, wall, mid, behind)
        if fine:
            edge = np.array([[fine[q + "xyz"[(k + j) % 3]] for q in "-+"] for j in (1, 2)])
        off = np.abs(edge[:, 1] - edge[:, 0]) / 2
        floor = r.fit(next(g for g, ids_ in r.groups.items() if i in ids_))[0]
        an = "xyz"[(k + 1) % 3], "xyz"[(k + 2) % 3]
        margins = {f"-{an[0]}": edge[0, 0], f"+{an[0]}": edge[0, 1], f"-{an[1]}": edge[1, 0], f"+{an[1]}": edge[1, 1]}
        margins = {q: round(float(x), 3) for q, x in margins.items()}
        lo_m = min(margins.values())
        recess = outer - s * face
        o = float(off.max())
        rows.append(_row(f"{name}: centring", o, "pass" if o <= floor + h / 2 else "fail",
                         f"centre {o:.2f} mm off the opening's; the parts' tolerances explain {floor:.2f}",
                         limit={"max": round(floor, 3)}, fit="linesUp", part=i, case="drawn", margins=margins, fix="line the part up with the opening"))
        if at != face and next(g for g, ids_ in r.groups.items() if i in ids_) == i:
            # (one on a board is put where the board is, and is read as any port below.) Its opening is its own seat: the
            # room there is `clearance`'s to judge, and touching the edge is how the hole guides it. What is left to ask
            # here is that nothing covers it (`across`: whose worst sizes answer for the hole, fitreport.py)
            out_by = f"{-recess:.2f} mm proud" if recess < 0 else f"its face {recess:.2f} mm inside the opening's edge"
            rows.append(_row(f"{name}: stands out of it", -float(recess), "pass" if blocked < 0.01 else "fail",
                             f"{out_by}, nearest edge {lo_m:.2f} mm away" + (f", {100 * blocked:.0f}% of it covered" if blocked >= 0.01 else ""),
                             fit="linesUp", part=i, case="drawn", across=list(an), margins=margins, fix="open the hole to the part's outline"))
            continue
        rows.append(_row(f"{name}: room round the port", lo_m, "pass" if lo_m >= floor - h / 2 and blocked < 0.01
                         else "fail", f"nearest edge {lo_m:.2f} mm from the " + ("port's mouth, which stands behind the wall"
                                                                              if behind else "port") + (f", {100 * blocked:.0f}% of the port covered"
                                                                         if blocked >= 0.01 else ""),
                         limit={"min": round(floor, 3)}, fit="linesUp", part=i, case="drawn", margins=margins, fix="widen the opening on its near side"))
        kind = connector_of({"id": i, **b.d})
        room = need = None
        if kind in PLUGS and recess > PLUGS[kind]["recess"][0]:
            # the overmould has to go in: its own room on each side, where the port stands
            m = dict(zip(("wide", "thin"), PLUGS[kind]["overmould"]), round=True)
            room = edges(r, i, k, s, face, sorted((s * outer - s * 1e-6, s * max(inner, s * face))), mid, plug=m)
            need = grip_room(r, k, b)
        beside = _beside(r, i, k, s, outer, mid, [np.ptp(fu), np.ptp(fv)], PLUGS[kind]["overmould"]) if kind in PLUGS else None
        rows.append(_plug(f"{name}: plug reach", b, float(recess), sorted((np.ptp(iu) + 1) * h for iu in (iu, iv)),
                          r.accuracy()[0], room and min(room.values()), need, beside and (beside[0] - s * face, beside[1])))
        for q in port_rows(r, travel, i, a["opening"], k, margins) if travel else ():
            rows.append(_at_worst(q))
    from .interiorstandard import open_rows
    rows += open_rows(r)
    if not rows:
        need = [o for o in ops]
        rows = [_row(o, None, "unmeasured", "no component says it lines up with this opening (`alignTo`)")
                for o in need] or [_row("openings", None, "info", "the product declares none")]
    return _measure("openings", "Openings line up with their ports", rows, ("fit", "process", "component", "usb-c"))


def _beside(r, i, k, s, edge, mid, span, mould):
    """(how far out, along the way a plug leaves port `i`, and the id of) the outermost body that stands farther out than the opening's own
    `edge` under the plug's overmould, or None: a raised rim, a ledge over the port, a button next to it. The overmould is round-ended, as
    portshape has it, on the port's middle `mid`, along its longer side `span`; it is read a cell inside its outline, the grid's own error."""
    u0, v0, h, nu, nv = r.frame[k]
    u, v = u0 + np.arange(nu) * h - mid[(k + 1) % 3], v0 + np.arange(nv) * h - mid[(k + 2) % 3]
    a, c = np.meshgrid(u, v, indexing="ij")
    if span[0] < span[1]:
        a, c = c, a
    under = (np.hypot(np.maximum(np.abs(a) - (mould[0] - mould[1]) / 2, 0.0), c) < mould[1] / 2 - h).ravel()
    best = None
    for q in [p.id for p in r.parts] + [q for q in r.comps if q != i]:
        x = r.cols(q, k)
        top = (x.hi if s > 0 else -x.lo)[under[x.cell]]
        if len(top) and top.max() > max(edge + TOUCH, best[0] if best else -math.inf):
            best = float(top.max()), q
    return best


def _plug(name, b, recess, window, acc, room=None, need=None, beside=None) -> dict:
    """Can the plug go home? Its overmould either stays outside or goes into the opening: `room` mm a side as drawn, `need` with the wall's edge
    and the socket's place on its board at their limits (portshape.grip_gap). `beside`: (mm in front of the port, id) of what the overmould
    meets farther out than the opening's edge (_beside): it stops there, whatever room the opening has."""
    kind, said = b.d.get("connector"), None
    if not kind and any(w in b.id.lower().replace("-", "").replace("_", "") for w in ("usbc", "typec")):
        kind, said = "usb-c", "read as USB-C from its name; say `connector` to change that"
    p = PLUGS.get(kind)
    at = f"the port's face is {recess:.2f} mm inside the outer surface"
    if p is None:
        return _row(name, recess, "info", at + "; no limit is known for this plug")
    (wide, thin), (tested, most) = p["overmould"], p["recess"]
    need = acc if need is None else need
    size = f"the opening is {window[1]:.1f} x {window[0]:.1f} mm and the largest overmould {wide:g} x {thin:g}"
    goes = room is not None and room >= 0.0
    if beside is not None:
        recess, goes = beside[0], False
        at += f"; {beside[1]} stands {beside[0]:.2f} mm in front of it beside the opening, under the overmould"
    v = "pass" if recess <= tested or goes and room >= need - TOUCH else "warn" if recess <= most or goes else "fail"
    why = "" if recess <= tested else f", {room:.2f} mm of room at its nearest edge and {need:.2f} needed" if goes else ", so it stops at the wall"
    return _row(name, recess, v, f"{at}; {size}" + why,
                limit={"max": tested, "most": most, "or opening": [round(wide + 2 * need, 2), round(thin + 2 * need, 2)]},
                fix=f"keep {wide:g} x {thin:g} mm round the port clear of {beside[1]}" if beside is not None else
                f"bring the port within {tested:g} mm of the surface, or let the overmould in (a brief's opening: `plug: \"enters\"`)",
                **({"assumed": said} if said else {}))


def _on_the_bed(r: _Reading, b, pts) -> bool:
    """Is this piece skin printed flat on the bed? The minimum wall is lines
    side by side; such a skin is layers, one on another (SOURCES "bed")."""
    said = b.d.get("build")
    if said not in AXES:
        return False
    k, up = "xyz".index(said[1]), said[0] == "+"
    c = r.cols(b.id, k)
    u0, v0, h, nu, nv = r.frame[k]
    i = np.rint((pts[:, (k + 1) % 3] - u0) / h).astype(int) * nv + np.rint((pts[:, (k + 2) % 3] - v0) / h).astype(int)
    lo, hi = c.across(i, pts[:, k])
    foot = lo - c.lo.min() if up else c.hi.max() - hi
    return float(((foot <= TOUCH) & (hi - lo >= BED_SKIN - 1e-3)).mean()) > 0.9


def _flat(c: Columns):
    """Thickness of each stretch of `c` that is flat on both ends (its
    neighbours' faces are at the same height to 14 degrees), else NaN."""
    n, t = np.full(c.nu * c.nv, np.nan), c.hi - c.lo
    for end in (c.lo, c.hi):
        n[:] = np.nan
        n[c.cell] = end
        g = n.reshape(c.nu, c.nv)
        s = np.maximum(np.abs(np.roll(g, 1, 0) - g), np.abs(np.roll(g, 1, 1) - g)).ravel()[c.cell]
        t = np.where(s <= 0.25 * c.h, t, np.nan)
    return t


def _thin_flats(r: _Reading, b, need: float) -> list[tuple]:
    """[(mm thick, mm^2, at)] of the flat walls square to an axis that are
    drawn under the minimum `need`, thinnest first: wider than `need` both
    ways, so not an edge. Their thickness is the drawn one (to TOUCH), where
    the ball on the grid allows them a cell. A filament printer's minimum is
    lines side by side, so a flat across its build is layers and is left to
    the ball, as all are where `build` is not said."""
    from scipy import ndimage
    out, said = [], b.d.get("build")
    if _process(b) == "fdm" and said not in AXES:
        return out
    for k in range(3):
        if _process(b) == "fdm" and k == "xyz".index(said[1]):
            continue
        c = r.cols(b.id, k)
        t = _flat(c)
        i = np.flatnonzero(t < need - TOUCH)
        m = np.zeros(c.nu * c.nv, bool)
        m[c.cell[i]] = True
        m = m.reshape(c.nu, c.nv)
        lab, _ = ndimage.label(m)
        wide = np.unique(lab[ndimage.distance_transform_edt(m) * c.h > 0.5 * need + c.h])
        own = lab.ravel()[c.cell[i]]
        for q in wide:
            j = i[own == q]
            pts = np.array([c.at(a, 0.5 * (lo + hi)) for a, lo, hi in zip(c.cell[j], c.lo[j], c.hi[j])])
            out.append((float(np.median(t[j])), len(j) * c.h ** 2, pts[len(pts) // 2].tolist()))
    return sorted(out)


def _process(b):
    pr = b.d.get("process")
    return pr.get("type") if isinstance(pr, dict) else pr


MILLED = ("machining", "milling", "cnc")


def wall_limit(material) -> float:
    """The thinnest wall a mill leaves in this material, mm (Hubs' feasible figure)."""
    from .dfm_process import LIMITS, RESIN_WALLS
    return LIMITS["machining"]["wall-plastic" if str(material).lower() in RESIN_WALLS else "wall-metal"][1]


def too_thin(mesh, need: float) -> dict:
    """Where a part is thinner than `need` mm, as `processcheck` reads a wall: `unformed` lists the pieces."""
    from .processcheck import _choose_pitch, _grid, _walls as forming_ball
    from .shapes import MeshShape
    pitch = _choose_pitch(mesh.extents, need)
    grid, origin = _grid(mesh, np.eye(3), None, pitch)
    return forming_ball(grid, pitch, origin, need, keep_points=True, sdf=MeshShape(mesh).exact_sdf if mesh.is_watertight else None)


def _walls(r: _Reading) -> dict:
    """Thickness where a wall faces an axis squarely, by surface area."""
    from .processcheck import RULES, rules_for
    from .dfm_reference import limits
    rows = []
    for b in r.parts:
        ts, ws, ats = [], [], []
        for k in range(3):
            c = r.cols(b.id, k)
            t = _flat(c)
            q = np.isfinite(t)
            ts.append(t[q])
            ws.append(np.full(int(q.sum()), c.h ** 2))
            ats.append(np.array([c.at(a, 0.5 * (l + u)) for a, l, u in
                                 zip(c.cell[q][:: max(1, q.sum() // 4000)], c.lo[q][:: max(1, q.sum() // 4000)],
                                     c.hi[q][:: max(1, q.sum() // 4000)])]) if q.any() else np.zeros((0, 3)))
        t = np.concatenate(ts)
        if not len(t):
            rows.append(_row(b.id, None, "unmeasured", "no wall faces an axis squarely"))
            continue
        q10, q50, q90 = (float(x) for x in np.percentile(t, [10, 50, 90]))
        rows.append(_row(f"{b.id}: spread of thickness", q90 / q50, "info",
                         f"half the flat wall area is under {q50:.2f} mm, a tenth over {q90:.2f} and a tenth under "
                         f"{q10:.2f}", unit="90th / 50th percentile", percentiles={"10": round(q10, 2),
                                                                                  "50": round(q50, 2),
                                                                                  "90": round(q90, 2)}))
        pr = b.d.get("process")
        pr = pr.get("type") if isinstance(pr, dict) else pr
        mat = b.d.get("material")
        mat = mat.get("name") if isinstance(mat, dict) else mat
        ref = limits(pr, mat) if pr else None
        if pr in MILLED:
            ref = {"minWall": wall_limit(mat)}
        skin = False
        if pr in RULES or ref:
            if pr in RULES:
                w = r.making(b)["walls"]
                need = rules_for(pr, mat)["minWall"]
            else:
                need = ref["minWall"]
                w = too_thin(b.mesh, need)
                bad = w.get("unformed") or []
                left = [u for u in bad if not (pr == "fdm" and _on_the_bed(r, b, u["_points"]))]
                if len(left) < len(bad):
                    w.update(unformed=left, ok=not left, unformedVolumeMm3=sum(u["volumeMm3"] for u in left))
                    w["judgedWallMm"], skin = min((u["wallMm"] for u in left), default=need), True
            if w["ok"] is None:
                rows.append(_row(f"{b.id}: thinnest wall", None, "unmeasured", "the grid could not resolve the minimum"))
            elif w["ok"] and (flat := _thin_flats(r, b, need)):
                rows.append(_row(f"{b.id}: thinnest wall", flat[0][0], "fail",
                                 f"{sum(q[1] for q in flat):.0f} mm^2 of flat wall drawn under the {need:g} mm {pr} forms, "
                                 f"the thinnest {flat[0][0]:.2f} mm", at=flat[0][2], limit={"min": need},
                                 fix="thicken it to the minimum"))
            else:
                rows.append(_row(f"{b.id}: thinnest wall", w.get("judgedWallMm"), "pass" if w["ok"] else "fail",
                                 f"{pr} forms walls from {need:g} mm" + (
                                     f"; skin flat on the bed is layers, formed from {BED_SKIN:g}" if skin else "")
                                 if w["ok"] else
                                 f"{w['unformedVolumeMm3']:.1f} mm^3 too thin to form, "
                                 f"the largest piece at {w['unformed'][0]['at']}", limit={"min": need},
                                 fix="thicken it to the minimum"))
        else:
            rows.append(_row(f"{b.id}: thinnest wall", None, "unmeasured", f"no wall reading for {pr} here yet"))
    return _measure("walls", "Walls the process can make, and how even they are", rows, ("wall", "process", "bed"))


def _making(r: _Reading) -> dict:
    """What the process does to the part as it stands: supports at the stated
    orientation, trapped powder or resin, warp, and pull and draft on exact CAD."""
    from .am import parse_build_direction
    from .printcheck import check_print
    from .processcheck import POWDER, RULES, rules_for
    rows = []
    for b in r.parts:
        pr, mat = b.d.get("process"), b.d.get("material")
        pr = pr.get("type") if isinstance(pr, dict) else pr
        mat = mat.get("name") if isinstance(mat, dict) else mat
        path = b.d.get("step") or b.d.get("shape")
        path = path.get("path") if isinstance(path, dict) else path
        exact = isinstance(path, str) and path.lower().endswith((".step", ".stp"))
        if pr in POWDER:
            rows.append(_row(b.id, 0., "info", rules_for(pr, mat)["note"], unit="mm^3"))
        elif pr in ("fdm", "sla", "dlp", "lpbf"):
            build = b.d.get("build", "+z")
            result = check_print(b.mesh, parse_build_direction(build), process=pr, material=mat, hidden=True)
            required = b.d.get("supportFree", False)
            rows.append(_row(b.id, result["supportVolume"], ("pass" if result["supportFree"] else "fail") if required
                             else "info", f"support volume building along {build}", unit="mm^3",
                             limit={"max": 0} if required else None, fix="reorient the part or split the overhang"))
            # which way it is printed is the maker's to choose until `build` says
            v, way = result["supportHidden"], build
            for d in AXES if "build" not in b.d else ():
                if v < 1.0:
                    break
                q = check_print(b.mesh, parse_build_direction(d), process=pr, material=mat, hidden=True)["supportHidden"]
                v, way = min((v, way), (q, d))
            rows.append(_row(f"{b.id}: support out of reach", v, "pass" if v < 1.0 else "fail",
                             f"{v:.0f} mm^3 of support that no straight tool reaches from outside, building along {way}"
                             + ("" if "build" in b.d else ", the best way") if v >= 1.0 else
                             f"building along {way}, a straight tool reaches every support", unit="mm^3", limit={"max": 1.0},
                             fix="open the space under it, or slope its underside to 45 degrees"))
        elif pr in MILLED and not (pr == "machining" and exact):
            from .interiormill import read
            if not b.mesh.is_volume:
                rows.append(_row(b.id, None, "unmeasured", "a milled part is read as one closed solid, and this mesh is not one"))
                continue
            got = read(b.mesh, mat, walls=False)                     # its walls have a row of their own, in `walls`
            found, n = got["features"], got["counts"]
            first = {"at": found[0]["at"], "fix": found[0]["fix"]} if found else {}
            rows.append(_row(b.id, n["fail"], "fail" if n["fail"] else "warn" if found else "pass",
                             f"{n['fail']} places past what a mill can do, {n['warn']} past a plain cutter; {found[0]['why']}" if found else
                             "a plain cutter makes all of it as drawn", unit="places", limit={"max": 0}, findings=found,
                             sources=got["sources"], **first))
        elif pr in ("moulding", "machining", "sheet"):
            from .dfm_process import check
            if not exact:
                rows.append(_row(b.id, None, "unmeasured", "supply a STEP solid" + (" to measure draft" if
                                 pr == "moulding" else "")))
                continue
            more = {"finish": b.d.get("finish", "smooth"), "pull": b.d.get("pull")} if pr == "moulding" else {}
            report = check(os.path.join(r.base or ".", path), pr, mat, **more)
            found = [f for f in report["findings"]
                     if pr != "moulding" or f["rule"] in ("draft", "draft-per-depth", "undercut")]
            count = sum(f["severity"] == "limit" for f in found)
            rows.append(_row(b.id, count, "fail" if count else "warn" if found else "pass",
                             "mould release along the pull" if pr == "moulding" else f"{pr} limits",
                             unit="limit violations", limit={"max": 0}, findings=found, sources=report["sources"],
                             pull=report.get("pull"), fix="draft the walls or change the pull" if pr == "moulding" else
                             "change the faces named in `findings`"))
        else:
            rows.append(_row(b.id, None, "unmeasured", f"no support or draft model for {pr}"))
        if pr not in RULES:
            continue
        pc = r.making(b)
        what = "powder" if pr in POWDER else "resin"
        v = float(pc["trappedVolumeMm3"])
        rows.append(_row(f"{b.id}: trapped {what}", v, "pass" if v < 1.0 else "fail",
                         f"{v:.0f} mm^3 of {what} cannot leave" if v >= 1.0 else f"every space lets its {what} out",
                         unit="mm^3", limit={"max": 1.0, "exit": pc["rules"]["escapeHole"]},
                         fix=f"open an exit of {pc['rules']['escapeHole']:g} mm into it"))
        w = pc.get("warp")
        if w and w.get("ok") is not None:
            q = (w.get("panels") or [{}])[0]
            rows.append(_row(f"{b.id}: warp", q.get("span"), "pass" if w["ok"] else "fail",
                             "no long flat panel thin enough to bow" if w["ok"] else
                             f"a panel {q.get('span', 0):.0f} mm long and {q.get('thickness', 0):.1f} mm thick bows",
                             limit={"max": pc["rules"].get("warpSpan"), "under": pc["rules"].get("warpThickness")},
                             fix="rib it or break it up"))
        if pc.get("cups"):
            c = pc["cups"]
            rows.append(_row(f"{b.id}: suction cup", c["maxArea"], "pass" if c["maxArea"] <= pc["rules"]["cupArea"]
                             else "fail", "the largest void sealed toward the plate", unit="mm^2",
                             limit={"max": pc["rules"]["cupArea"]}, fix="vent it near the plate"))
    return _measure("making", "Supports, trapped powder, warp or mould release", rows, ("making",))


def _material(r: _Reading) -> dict:
    """Require the same verified strength target before crediting a volume saving."""
    from .interiorstandard import spread
    volume = sum(abs(float(b.mesh.volume)) for b in r.parts)
    ref = r.p.get("conventional")
    title = "Housing material at the required strength"
    over = spread(r)
    if not ref:
        return _measure("material", title, over + [_row(
            "housing", volume, "info", "printed volume; give `conventional`, a shell and a common study, to compare at "
                                       "equal strength", unit="mm^3")], ("shell", "ribs"))
    if len(r.parts) != 1:
        return _measure("material", title, over + [_row("housing", None, "unmeasured",
                                                "the study must apply to one solid per design", unit="mm^3")],
                        ("shell", "ribs", "strength"))
    from .domain import choose_pitch
    from .spec import study_from_dict
    from .study import contact_band
    from .verify import verify_part

    path = os.path.join(r.base or ".", ref["study"])
    with open(path) as fh:
        study = study_from_dict(json.load(fh), base_dir=os.path.dirname(os.path.abspath(path)))
    target = study.goal.safety_factor if study.goal else None
    if not study.load_cases or not target:
        raise ValueError("a material comparison needs load cases and a safety factor goal")
    other = _mesh_of(ref["shape"], r.base)
    baseline = abs(float(other.volume))
    if not baseline or not other.is_volume or not r.parts[0].mesh.is_volume:
        raise ValueError("compare closed, outward-facing housing solids")
    band = contact_band(study, choose_pitch(study))
    factors = [verify_part(study, mesh, contact_band=band).get("safetyFactor") for mesh in (r.parts[0].mesh, other)]
    matched = all(x is not None and x >= target for x in factors)
    row = _row("housing", volume, "pass" if matched and volume <= baseline else "fail",
               "both meet the strength target" if matched else "strength target missed; ratio withheld",
               unit="mm^3", limit={"max": baseline, "minSafetyFactor": target},
               safetyFactors=dict(zip(("housing", "conventional"), factors)),
               ratio=volume / baseline if matched else None,
               fix="reduce housing volume" if matched else "meet the same strength goal on both designs")
    if row["verdict"] == "pass":
        # a plain shell of the same strength needs as much: the loads ask for it, not the drawing
        for q in over:
            if q["verdict"] == "fail":
                q["verdict"], q["why"] = "warn", q["why"] + "; a plain shell as strong needs as much"
    return _measure("material", title, over + [row], ("shell", "ribs", "strength"))


def _space(r: _Reading) -> dict:
    """How the volume is spent. The exterior is the designer's, so empty
    space has no limit of its own; it is what a tighter layout could give."""
    ext = r.p.get("exterior")
    if ext is None:
        return _measure("space", "How the volume inside is spent",
                        [_row("product", None, "info", "no `exterior` given, so the inside has no edge to fill from")], ())
    e = Columns.of(_mesh_of(ext, r.base), 2, r.frame)
    solid = union([r.cols(b.id, 2) for b in r.parts])
    # (what rides on a back put on from outside is inside all the same: a button's whole core does)
    inside = [x for g, ids in r.groups.items() for x in ([i for i in ids if i != g] if r.comps[g].d.get("external") else [g])]
    if not inside:
        return _measure("space", "How the volume inside is spent", [_row("product", None, "info", "nothing is drawn inside it")], ())
    comp = union([r.cols(x, 2) for x in inside])
    ve, vs, vc = e.volume(), solid.volume(), comp.volume()
    ctr = np.array([0.0, 0.0])
    if len(comp.cell):
        u, v = comp.uv(comp.cell)
        w = comp.hi - comp.lo
        eu, ev = e.uv(e.cell)
        ew = e.hi - e.lo
        ctr = np.array([np.average(u, weights=w) - np.average(eu, weights=ew),
                        np.average(v, weights=w) - np.average(ev, weights=ew)])
    cav = ve - vs
    if vc > cav:
        return _measure("space", "How the volume inside is spent",
                        [_row("exterior", ve / 1000, "info", "smaller than what is in it: it is not the product's "
                                                             "closed outside, so no share is read", unit="cm^3")], ())
    return _measure("space", "How the volume inside is spent", [
        _row("cavity filled by components", vc / cav if cav > 0 else 0.0, "info",
             f"{vc / 1000:.1f} of {cav / 1000:.1f} cm^3; {(cav - vc) / 1000:.1f} cm^3 is empty", unit="share"),
        _row("contents off centre", float(np.hypot(*ctr)), "info",
             f"their middle is {ctr[0]:+.1f} mm in x, {ctr[1]:+.1f} mm in y from the exterior's"),
        _row("exterior filled by plastic", vs / ve, "info", f"{vs / 1000:.1f} of {ve / 1000:.1f} cm^3", unit="share"),
    ], ())


# ------------------------------------------------------------------ report
# What makes it a product at all: each part held, no crumb loose inside, the halves located, and it goes together, comes
# apart and stays shut. No count of other passes offsets one of these.
MUST = {"holding": "not held", "pieces": "in loose pieces", "seams": "not located by the other part", "assembly": "does not go "
        "together or stay shut"}


def _said(short) -> str:
    by = {}
    for f in short:
        by.setdefault(f["measure"], []).append(str(f["subject"] or "").split(": stays shut")[0])
    return "; ".join(f"{', '.join(dict.fromkeys(filter(None, v))) or k} {MUST[k]}" for k, v in by.items())


def _verdict(short) -> str:
    """What the summary opens with. A reading that could not be taken says so, not that the product fails it: a room sensor whose
    only open question was a declared clamp read "does not go together or stay shut"."""
    bad, un = ([f for f in short if (f["why"] == "not measured") == q] for q in (False, True))
    return (f"NOT A WORKING PRODUCT: {_said(bad)}. " if bad else "") + "".join(
        f"{'Not' if bad else 'NOT SHOWN TO WORK: not'} checked: {', '.join(f['measure'] for f in un)}. " if un else "")


def _mechanism(product, base_dir, ask=None) -> dict:
    """What turns or sits in a bore (mechfit.py), as a measure. In a product with components the other questions are the older measures'."""
    from .mechfit import grade as mechanism
    p = {**product, "parts": [*product["parts"], *(product.get("components") or [])]}
    got = mechanism(p, base_dir, ask=ask)
    return {**_measure("mechanism", "Shafts, bearings and joints fit and move", got["rows"], ()), "order": got["order"], "fit": got["fit"]}


def _mechanism_report(product, base_dir) -> dict:
    """The report of an assembly with no electronics in it. It is `ok` when every question has an answer and none is `fail`."""
    m = _mechanism(product, base_dir)
    fit = m.pop("fit")
    fails = [{"measure": "mechanism", "subject": q["subject"], "why": q["why"]} for q in m["rows"] if q["verdict"] == "fail"]
    return {"format": FORMAT, "name": product.get("name"), "ok": fit["verdict"] in ("pass", "marginal"), "fit": fit,
            "mustPass": {"ok": not fails, "measures": ["mechanism"], "fails": fails},
            "summary": f"fit and assembly: {fit['verdict']}; {m['passed']} of {m['judged']} readings pass"
                       + "".join(f"; {q['subject']}: {q['why']}" for q in fails[:3]),
            "passed": m["passed"], "judged": m["judged"], "measures": [m], "sources": {}, "pictures": []}


def grade(product: dict, base_dir: str | None = None, pictures: str | None = None, h: float = 0.2,
          on_progress=None, fit_only: bool = False) -> dict:
    """The report (docs/INTERIOR.md). `pictures`: a folder for the section
    pictures; `h`: the columns' spacing, mm; `fit_only`: just the measures that
    answer docs/FIT.md's six questions."""
    say = on_progress or (lambda *a: None)
    if (product.get("fits") or product.get("moves")) and not product.get("components"):
        return _mechanism_report(product, base_dir)
    r = _Reading(product, base_dir, h)
    acc = r.accuracy()
    say({"stage": "interior", "message": "how far each component can move"}, None)
    travel = {g: r.travel(g) for g in r.groups}
    from .waysin import assembly
    ms = [_holding(r, travel), _clearance(r, travel), _openings(r, travel), assembly(r, travel)]
    r.order = ms[3]["order"]                        # plugroom.py: what is there when a plug goes on
    from . import interiorstandard as std
    from .fitreport import block, tag
    ms += [std.pieces(r), std.seams(r), std.wiring(r)]
    if not fit_only:
        from .interiorvents import vents
        say({"stage": "interior", "message": "walls"}, None)
        ms += [_walls(r), std.lumps(r), std.smooth(r), std.shelves(r), std.slots(r), std.teeth(r), std.sags(r), std.ribs(r), std.press(r, travel), std.posts(r), std.service(r), _space(r), vents(r),
               _making(r), _material(r)]
    if product.get("fits") or product.get("moves"):
        m = _mechanism(product, base_dir, ("linesUp", "moves"))
        m.pop("fit")
        ms.append(m)
    printed = [b.id for b in r.parts]
    for m in ms:
        tag(m, printed, [*printed, *r.comps])
    fit = block(ms, printed, list(r.groups), {i: b.d for i, b in r.comps.items()})
    pics = []
    if pictures:
        from .interiorsections import section_pictures
        say({"stage": "interior", "message": "sections"}, None)
        pics = section_pictures(r, travel, pictures, ms[0], ms[1])
    fails = [(m["id"], q) for m in ms for q in m["rows"] if q["verdict"] == "fail"]
    short = [{"measure": m, "subject": q["subject"], "why": q["why"]} for m, q in fails if m in MUST]
    short += [{"measure": m["id"], "subject": None, "why": "not measured"} for m in ms if m["id"] in MUST and m["verdict"] == "unmeasured"]
    un = [m["id"] for m in ms if m["verdict"] == "unmeasured"]
    judged = sum(m["judged"] for m in ms)
    return {"format": FORMAT, "name": product.get("name"), "ok": not fails and not un and fit["verdict"] in ("pass", "marginal"),
            "fit": fit, "mustPass": {"ok": not short, "measures": list(MUST), "fails": short},
            "summary": (_verdict(short) + f"{judged - len(fails)} of {judged} readings pass"
                        + (f"; {len(fails)} fail in {', '.join(dict.fromkeys(f[0] for f in fails))}" if fails else "")
                        + (f"; not measured: {', '.join(un)}" if un else "")
                        + (f"; fit not decided: {'; '.join(fit['needs'])}" if fit["needs"] else "")),
            "passed": judged - len(fails), "judged": judged, "accuracy": {"value": acc[0], "from": acc[1]},
            "columns": h, "measures": ms, "sources": {k: SOURCES[k] for k in SOURCES if any(k in m["sources"] for m in ms)},
            "pictures": pics}


def run_interior(path: str, out: str | None = None, pictures: bool = True, on_progress=None) -> dict:
    """Grade a product file or an enclosure folder; writes
    <out>/interior.json and <out>/sections/*.png."""
    product, base = load_product(path)
    out = out or (path if os.path.isdir(path) else os.path.join(base, "interior"))
    os.makedirs(out, exist_ok=True)
    rep = grade(product, base, os.path.join(out, "sections") if pictures else None, on_progress=on_progress)
    with open(os.path.join(out, "interior.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    return rep
