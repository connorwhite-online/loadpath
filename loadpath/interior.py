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
not located. SOURCES says where each number was read and when.

A stop only counts if it is a stop: a printed part, or a component that is
itself held that way. A pouch cell never is one: its compartment must
protect it from mechanical stress (SOURCES "pouch").

A measure that could not be read says `unmeasured` and why; it never passes.
A figure with no sourced or derived limit is reported as `info`, with no
verdict. Checked in tests/test_interior.py against boxes whose play, offset,
wall and way out are known in closed form. Support and pull checks use
printcheck and dfm_process. Checked the shared study on identical beams.

Assumed: straight slides along the product's axes; turning is not read yet.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

__all__ = ["SOURCES", "FORMAT", "Columns", "grade", "load_product", "product_from_enclosure", "run_interior"]

FORMAT = "loadpath.interior/1"
AXES = ("-x", "+x", "-y", "+y", "-z", "+z")
TOUCH = 0.05             # mm, enclosure.py's tolerance for one body in another

SOURCES = {
    "making": {"what": "support volume (zero if supportFree requested), or mould release limits by finish",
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
                      "have no sharp edges (no percentage is given, so none is assumed: `growth` declares it)",
              "from": "https://batteryuniversity.com/article/pouch-cell-small-but-not-trouble-free",
              "read": "2026-12-31"},
    "statics": {"what": "a push-only support holds a body still only if the body's centre of mass lies over the "
                        "contacts' convex hull", "from": "statics"},
    "wall": {"what": "minimum wall of the process and material", "from": "loadpath.processcheck.RULES"},
    "geometry": {"what": "a part goes in or comes out only along a path it fits through", "from": "geometry"},
}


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
        m = ndimage.binary_erosion(self.mask(), np.ones((3, 3), bool)).ravel()
        return self.take(m[self.cell])

    def uv(self, cell):
        return self.u0 + (cell // self.nv) * self.h, self.v0 + (cell % self.nv) * self.h

    def at(self, cell, w) -> list:
        u, v = self.uv(cell)
        p = [0.0, 0.0, 0.0]
        p[self.axis], p[(self.axis + 1) % 3], p[(self.axis + 2) % 3] = float(w), float(u), float(v)
        return [round(x, 2) for x in p]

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


def _gaps(part: Columns, other: Columns, side: int):
    """Per stretch of `part`: the free length from its end on `side` (+1 the
    top) to where `other` next begins, inf when nothing is there; 0 when
    `other` already stands on that end."""
    n = len(part.cell)
    if not n or not len(other.cell):
        return np.full(n, np.inf)
    end = part.hi if side > 0 else -part.lo
    lo, hi = (other.lo, other.hi) if side > 0 else (-other.hi, -other.lo)
    oc = other.cell
    if side < 0:
        o = np.lexsort((lo, oc))
        lo, hi, oc = lo[o], hi[o], oc[o]
    span = float(max(np.abs(lo).max(), np.abs(hi).max(), np.abs(end).max())) * 4 + 10.0
    # the first stretch that is not wholly behind the end
    k = np.searchsorted(hi + oc * span, end - TOUCH + part.cell * span, side="right")
    ok = k < len(oc)
    kk = np.minimum(k, len(oc) - 1)
    ok &= oc[kk] == part.cell
    return np.where(ok, np.maximum(lo[kk] - end, 0.0), np.inf)


def _overlap(a: Columns, b: Columns) -> tuple[float, float]:
    """(deepest shared stretch, shared volume) of two bodies."""
    if not len(a.cell) or not len(b.cell):
        return 0.0, 0.0
    worst, vol = 0.0, 0.0
    first = np.searchsorted(b.cell, a.cell, side="left")
    last = np.searchsorted(b.cell, a.cell, side="right")
    for k in range(int((last - first).max(initial=0))):
        i = first + k
        ok = i < last
        j = np.minimum(i, len(b.cell) - 1)
        d = np.where(ok, np.minimum(a.hi, b.hi[j]) - np.maximum(a.lo, b.lo[j]), 0.0)
        d = np.maximum(d, 0.0)
        worst = max(worst, float(d.max(initial=0.0)))
        vol += float(d.sum())
    return worst, vol * a.h ** 2


# ------------------------------------------------------------------ product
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
        found.append({"id": pid, "shape": os.path.abspath(p), "process": study.get("process"),
                      "material": study.get("material")})
    if not found:
        raise ValueError(f"{out_dir}: no delivered part (run `loadpath enclosure ... --run`)")
    comps = []
    for k in study.get("keepOut") or []:
        c = said.get(k.get("id"), {} if not said else None)
        if c is None or not k.get("body"):
            continue
        comps.append({"id": k["id"], "shape": k["shape"],
                      **{a: c[a] for a in ("mass", "installedOn", "external", "alignTo", "held", "mount", "kind",
                                           "tolerance", "growth") if a in c},
                      **({"insertFrom": k["insertFrom"]} if k.get("insertFrom") is not None else {})})
    sk = study.get("skin") if isinstance(study.get("skin"), dict) else {}
    given = brief.get("openings") or []
    ops = [{"id": (given[i].get("id") if i < len(given) and isinstance(given[i], dict) else None) or f"opening-{i}",
            **{a: o[a] for a in ("shape", "inward") if a in o}} for i, o in enumerate(sk.get("openings") or [])]
    return {"name": study["name"], "exterior": study.get("designSpace"), "parts": found, "components": comps,
            "openings": ops, "assembly": brief.get("assembly")}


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


class _Reading:
    def __init__(self, product: dict, base_dir, h: float = 0.2):
        self.p = product
        self.base = base_dir
        self.parts = [_Body(x["id"], _mesh_of(x["shape"], base_dir), "part", x) for x in product.get("parts") or []]
        comps = {x["id"]: _Body(x["id"], _mesh_of(x["shape"], base_dir), "component", x)
                 for x in product.get("components") or []}
        if not self.parts or not comps:
            raise ValueError("a product needs at least one entry in `parts` and one in `components`")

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
        self._c = {}
        kinds = {i: _kind(b.d) for i, b in comps.items()}
        self.kind = {g: next((kinds[i][0] for i in ids if kinds[i][0]), None) for g, ids in self.groups.items()}
        self.assumed = {g: next((kinds[i][1] for i in ids if kinds[i][1]), None) for g, ids in self.groups.items()}

    def bodies(self):
        return self.parts + list(self.comps.values())

    def cols(self, bid, axis) -> Columns:
        if (bid, axis) not in self._c:
            if bid in self.groups:
                m = [Columns.of(self.comps[i].mesh, axis, self.frame) for i in self.groups[bid]]
                self._c[bid, axis] = union(m) if len(m) > 1 else m[0]
            else:
                b = next(b for b in self.parts if b.id == bid)
                self._c[bid, axis] = Columns.of(b.mesh, axis, self.frame)
        return self._c[bid, axis]

    def solids(self, but=()):
        return [x for x in [b.id for b in self.parts] + list(self.groups) if x not in but]

    def accuracy(self) -> tuple[float, str]:
        from .dfm_reference import material_entry
        worst = None
        for b in self.parts:
            pr, mat = b.d.get("process"), b.d.get("material")
            pr = pr.get("type") if isinstance(pr, dict) else pr
            mat = mat.get("name") if isinstance(mat, dict) else mat
            if b.d.get("accuracy") is not None:
                a, w = float(b.d["accuracy"]), f"{b.id}: +-{b.d['accuracy']} mm, given"
            else:
                e = material_entry(mat, pr)
                if e is None:
                    raise ValueError(f"part {b.id}: no published accuracy for {mat} by {pr}; give `accuracy` (+- mm)")
                a, w = float(e["accuracy"]), f"{mat} by {pr}: +-{e['accuracy']} mm"
            if worst is None or a > worst[0]:
                worst = (a, w)
        return worst

    def fit(self, g) -> tuple[float, float]:
        tol = max(float(self.comps[i].d.get("tolerance", 0.2)) for i in self.groups[g])
        f = math.hypot(self.accuracy()[0], tol)
        return f, 2 * f

    def growth(self, g):
        return self.comps[g].d.get("growth")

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

    def centre(self, g):
        m, s = 0.0, np.zeros(3)
        for i in self.groups[g]:
            b = self.comps[i]
            w = float(b.d.get("mass") or 0.0) or 1e-6 * abs(float(b.mesh.volume))
            c = b.mesh.center_mass if b.mesh.is_watertight else b.mesh.bounds.mean(axis=0)
            m, s = m + w, s + w * np.asarray(c)
        return s / m


def _declared(r: _Reading, g):
    c = r.comps[g].d
    h = c.get("held")
    if h:
        return h if isinstance(h, str) else h.get("by")
    m = c.get("mount")
    return "screw" if m == "holes" or (isinstance(m, dict) and m.get("type") == "holes") else None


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


def _holding(r: _Reading, travel) -> dict:
    held, how = set(), {}
    parts = {b.id for b in r.parts}

    def limit(g, d):
        f, top = r.fit(g)
        gr = r.growth(g)
        thin = int(np.argmin(np.ptp(r.comps[g].mesh.bounds, axis=0)))
        return top + (float(gr) if gr and "xyz".index(d[1]) == thin else 0.0)
    more = True
    while more:                      # a component is a stop once it is stopped that way itself
        more = False
        for g in r.groups:
            for d in AXES:
                if (g, d) in held:
                    continue
                for o, gap in sorted(travel[g][d]["each"].items(), key=lambda x: x[1]):
                    solid = o in parts or ((o, d) in held and r.kind.get(o) != "pouch-cell")
                    if solid and gap <= limit(g, d):
                        held.add((g, d))
                        how[g, d] = (o, gap)
                        more = True
                        break
    rows = []
    for g in r.groups:
        dec = _declared(r, g)
        c = r.centre(g)
        dirs = {}
        for d in AXES:
            t = travel[g][d]
            if (g, d) in held:
                o, gap = how[g, d]
                dirs[d] = {"state": "held", "by": o, "gap": round(gap, 3)}
                if not _over(c, t["_cols"], t["_touch"].get(o, np.zeros(0, int))):
                    dirs[d]["offCentre"] = True
            elif not math.isfinite(t["gap"]):
                dirs[d] = {"state": "open", "by": None, "gap": None}
            else:
                pouch = r.kind.get(t["by"]) == "pouch-cell"
                near = t["gap"] <= limit(g, d)
                dirs[d] = {"state": "on-cell" if pouch and near else "on-loose" if near else "loose", "by": t["by"],
                           "gap": round(t["gap"], 3)}
        bad = [d for d in AXES if dirs[d]["state"] != "held"]
        say = {"open": "nothing there at all", "loose": "slides {gap:.1f} mm to {by}",
               "on-cell": "stopped only by the pouch cell {by}", "on-loose": "stopped only by {by}, itself not held"}
        txt = "; ".join(f"{d} {say[dirs[d]['state']].format(gap=dirs[d]['gap'] or 0, by=dirs[d]['by'])}" for d in bad)
        off = [d for d in AXES if dirs[d].get("offCentre")]
        why = (f"held {6 - len(bad)} of 6 ways" + (f": {txt}" if bad else "")
               + (f"; pushed {', '.join(off)} it bears to one side of its centre of mass, so only its other seats "
                  "stop it tipping" if off else ""))
        if dec and bad:
            why += f". The brief says it is held by {dec}, which is taken as said"
        verdict = "pass" if not bad or dec else "fail"
        if verdict == "pass" and off and not dec:
            verdict = "warn"
        rows.append(_row(g, 6 - len(bad), verdict, why, unit="directions", limit={"min": 6, "within": round(r.fit(g)[1], 3)},
                         fix="add a stop (ledge, rib, boss, clip) or a declared fastening for: " + ", ".join(bad or off),
                         directions=dirs, **({"declared": dec} if dec else {})))
    return _measure("holding", "Every component located and held in all six directions", rows,
                    ("fit", "process", "component", "pouch", "statics"))


def _clearance(r: _Reading, travel) -> dict:
    rows = []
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
        dec = _declared(r, g)
        for k in range(3):
            lo, hi = travel[g]["-" + "xyz"[k]], travel[g]["+" + "xyz"[k]]
            play = lo["gap"] + hi["gap"]
            name = f"{g} along {'xyz'[k]}"
            sides = {"-": None if not math.isfinite(lo["gap"]) else round(lo["gap"], 3),
                     "+": None if not math.isfinite(hi["gap"]) else round(hi["gap"], 3)}
            need, why = floor, "tolerances of the seat and the part"
            pouch = r.kind.get(g) == "pouch-cell" and k == thin
            if pouch and r.growth(g):
                need, why = floor + float(r.growth(g)), "tolerances plus the cell's growth"
            if not math.isfinite(play):
                rows.append(_row(name, None, "info", "open on one side, so nothing can pinch it", sides=sides))
                continue
            ok = play >= need - 1e-6
            v = "pass" if ok else ("warn" if dec else "fail")
            txt = f"{play:.2f} mm of play between {lo['by']} and {hi['by']}; {need:.2f} needed ({why})"
            if pouch and not r.growth(g):
                txt += ". A pouch cell must be left room to swell; `growth` (mm) is not given, so only the fit is judged"
                v = "warn" if v == "pass" and play < 2 * floor else v
            rows.append(_row(name, play, v, txt, limit={"min": round(need, 3)}, sides=sides,
                             fix=f"open the seat to {need:.2f} mm of play, or take the slack with a compliant rib",
                             **({"assumed": r.assumed[g]} if r.assumed[g] else {})))
    return _measure("clearance", "Room round each component for tolerances and swelling", rows,
                    ("fit", "process", "component", "pouch"))


def _openings(r: _Reading) -> dict:
    from scipy import ndimage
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
        free = np.ones((f[3], f[4]), bool)
        outer = -math.inf
        for p in r.parts:
            pc = r.cols(p.id, k)
            ahead = (pc.hi if s > 0 else -pc.lo) > s * face + TOUCH
            free.ravel()[pc.cell[ahead]] = False
        m = front.mask()
        blocked = float((m & ~free).sum()) / max(1, int(m.sum()))
        lab, _ = ndimage.label(free)
        ids = np.unique(lab[m & free])
        ids = ids[ids > 0]
        if not len(ids):
            rows.append(_row(name, 1.0, "fail", "the port is wholly behind material", unit="share covered",
                             limit={"max": 0.0}, fix="move the part or the opening"))
            continue
        win = lab == np.bincount(lab[m & free])[1:].argmax() + 1
        if win[0].any() or win[-1].any() or win[:, 0].any() or win[:, -1].any():
            rows.append(_row(name, None, "unmeasured", "the space in front of the port runs past the product's side, "
                                                       "so there is no closed opening to line up with"))
            continue
        iu, iv = np.nonzero(win)
        fu, fv = np.nonzero(m)
        h = f[2]
        edge = np.array([[fu.min() - iu.min(), iu.max() - fu.max()], [fv.min() - iv.min(), iv.max() - fv.max()]]) * h
        off = np.abs(edge[:, 1] - edge[:, 0]) / 2
        floor = r.fit(next(g for g, ids_ in r.groups.items() if i in ids_))[0]
        an = "xyz"[(k + 1) % 3], "xyz"[(k + 2) % 3]
        margins = {f"-{an[0]}": edge[0, 0], f"+{an[0]}": edge[0, 1], f"-{an[1]}": edge[1, 0], f"+{an[1]}": edge[1, 1]}
        margins = {q: round(float(x), 2) for q, x in margins.items()}
        lo_m = min(margins.values())
        # the edge of the opening nearest the port, along the port's axis
        ring = ndimage.binary_dilation(win, iterations=2) & ~win
        for p in r.parts:
            pc = r.cols(p.id, k)
            q = ring.ravel()[pc.cell]
            if q.any():
                outer = max(outer, float((pc.hi if s > 0 else -pc.lo)[q].max()))
        recess = outer - s * face
        o = float(off.max())
        rows.append(_row(f"{name}: centring", o, "pass" if o <= floor + h / 2 else "fail",
                         f"centre {o:.2f} mm off the opening's; the parts' tolerances explain {floor:.2f}",
                         limit={"max": round(floor, 3)}, margins=margins, fix="line the part up with the opening"))
        rows.append(_row(f"{name}: room round the port", lo_m, "pass" if lo_m >= floor - h / 2 and blocked < 0.01
                         else "fail", f"nearest edge {lo_m:.2f} mm away" + (f", {100 * blocked:.0f}% of the port covered"
                                                                         if blocked >= 0.01 else ""),
                         limit={"min": round(floor, 3)}, margins=margins, fix="widen the opening on its near side"))
        rows.append(_row(f"{name}: depth", float(recess), "info", f"the port's face is {recess:.2f} mm inside the outer "
                                                                 "surface; no limit is set until the plug is named"))
    if not rows:
        need = [o for o in ops]
        rows = [_row(o, None, "unmeasured", "no component says it lines up with this opening (`alignTo`)")
                for o in need] or [_row("openings", None, "info", "the product declares none")]
    return _measure("openings", "Openings line up with their ports", rows, ("fit", "process", "component"))


def _assembly(r: _Reading, travel) -> dict:
    """Taken apart by straight pulls: whichever body is free goes, until
    only the largest printed part is left."""
    keep = max(r.parts, key=lambda b: abs(float(b.mesh.volume))).id
    left = r.solids(but=(keep,))
    steps, closed = [], {}
    moved = True
    while left and moved:
        moved = False
        # closures first, then in the reverse of the assembly order
        order = list(r.p.get("assembly") or [])
        ext = [x for x in left if x in r.groups and r.comps[x].d.get("external")]
        for x in sorted(left, key=lambda q: (q not in ext, q in r.groups, -order.index(q) if q in order else 0)):
            way = _way_out(r, x, [o for o in left if o != x] + [keep])
            if way:
                if x in ext or x not in r.groups:
                    closed[x] = way
                steps.append({"take": x, "way": way})
                left.remove(x)
                moved = True
                break
    rows = [_row(s["take"], len(s["way"]), "pass", "comes out: " + ", then ".join(
        w if isinstance(w, str) else f"{w['length']:g} mm {w['toward']}" for w in s["way"]), unit="moves")
        for s in steps]
    rows += [_row(x, None, "unmeasured" if _turns(r, x) else "fail",
                  "its given way in turns, which this does not walk yet" if _turns(r, x) else
                  "no straight way out past what is round it", unit="moves",
                  fix="open the part, split it, or give the way in (`insertFrom`)") for x in left]
    # what closes the product has to stay closed
    f = max(r.fit(g)[1] for g in r.groups)
    for x in closed:
        d = closed[x][0] if isinstance(closed[x][0], str) else closed[x][0]["toward"]
        dec = _declared(r, x) if x in r.groups else next(b for b in r.parts if b.id == x).d.get("held")
        rows.append(_row(f"{x}: stays shut", None, "pass" if dec else "fail",
                         f"closed by {dec} (as declared)" if dec else f"nothing stops it coming off toward {d}",
                         limit={"max": round(f, 3)}, fix="a screw, a snap or a lip across that way, declared with `held`"))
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
        cs = [Columns.of(r.comps[i].mesh, k, r.frame, at) for i in r.groups[x]]
        c = (union(cs) if len(cs) > 1 else cs[0]).inner()
        for o in others:
            # a written leg is rounded to 0.1 mm (enclosure's report), so it may read half of that long
            if _gaps(c, r.cols(o, k), side).min(initial=math.inf) < L - TOUCH - 0.05 - 1e-6:
                return None
        done.append(toward if not math.isfinite(L) else {"toward": toward, "length": L})
        at[k] += side * (L if math.isfinite(L) else 0.0)
    return done


def _walls(r: _Reading) -> dict:
    """Thickness where a wall faces an axis squarely, by surface area."""
    from .processcheck import RULES, rules_for, _choose_pitch, _grid, _walls as forming_ball
    from .dfm_reference import limits
    rows = []
    for b in r.parts:
        ts, ws, ats = [], [], []
        for k in range(3):
            c = r.cols(b.id, k)
            n = np.full(c.nu * c.nv, np.nan)
            one = np.bincount(c.cell, minlength=len(n))
            # flat on both ends: the neighbours' faces are at the same height to 14 degrees
            t = c.hi - c.lo
            for end in (c.lo, c.hi):
                n[:] = np.nan
                n[c.cell] = end
                g = n.reshape(c.nu, c.nv)
                s = np.maximum(np.abs(np.roll(g, 1, 0) - g), np.abs(np.roll(g, 1, 1) - g)).ravel()[c.cell]
                t = np.where((s <= 0.25 * c.h) & (one[c.cell] >= 1), t, np.nan)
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
        if pr in RULES or ref:
            if pr in RULES:
                from .processcheck import check_process
                w = check_process(b.mesh, pr, material=mat, slicer=False)["walls"]
                need = rules_for(pr, mat)["minWall"]
            else:
                need = ref["minWall"]
                pitch = _choose_pitch(b.mesh.extents, need)
                grid, origin = _grid(b.mesh, np.eye(3), None, pitch)
                w = forming_ball(grid, pitch, origin, need)
            if w["ok"] is None:
                rows.append(_row(f"{b.id}: thinnest wall", None, "unmeasured", "the grid could not resolve the minimum"))
            else:
                rows.append(_row(f"{b.id}: thinnest wall", w.get("judgedWallMm"), "pass" if w["ok"] else "fail",
                                 f"{pr} forms walls from {need:g} mm" if w["ok"] else
                                 f"{w['unformedVolumeMm3']:.1f} mm^3 too thin to form", limit={"min": need},
                                 fix="thicken it to the minimum"))
        else:
            rows.append(_row(f"{b.id}: thinnest wall", None, "unmeasured", f"no wall reading for {pr} here yet"))
    return _measure("walls", "Walls the process can make, and how even they are", rows, ("wall", "process"))


def _making(r: _Reading) -> dict:
    """Support demand at the stated orientation, or pull and draft on exact CAD."""
    from .am import parse_build_direction
    from .printcheck import check_print
    from .processcheck import POWDER, rules_for

    rows = []
    for b in r.parts:
        pr, mat = b.d.get("process"), b.d.get("material")
        pr = pr.get("type") if isinstance(pr, dict) else pr
        mat = mat.get("name") if isinstance(mat, dict) else mat
        if pr in POWDER:
            rows.append(_row(b.id, 0., "info", rules_for(pr, mat)["note"], unit="mm^3"))
        elif pr in ("fdm", "sla", "dlp", "lpbf"):
            build = b.d.get("build", "+z")
            result = check_print(b.mesh, parse_build_direction(build), process=pr, material=mat)
            required = b.d.get("supportFree", False)
            verdict = ("pass" if result["supportFree"] else "fail") if required else "info"
            rows.append(_row(b.id, result["supportVolume"], verdict, f"support volume building along {build}",
                             unit="mm^3", limit={"max": 0} if required else None,
                             fix="reorient the part or split the overhang"))
        elif pr == "moulding":
            from .dfm_process import check
            path = b.d["shape"]
            if isinstance(path, dict):
                path = path.get("path")
            if not isinstance(path, str) or not path.lower().endswith((".step", ".stp")):
                rows.append(_row(b.id, None, "unmeasured", "supply a STEP solid to measure draft"))
                continue
            report = check(os.path.join(r.base or ".", path), pr, mat, pull=b.d.get("pull"),
                           finish=b.d.get("finish", "smooth"))
            findings = [f for f in report["findings"] if f["rule"] in ("draft", "draft-per-depth", "undercut")]
            count = sum(f["severity"] == "limit" for f in findings)
            rows.append(_row(b.id, count, "fail" if count else "warn" if findings else "pass",
                             "mould release along the pull", unit="limit violations", limit={"max": 0},
                             findings=findings, sources=report["sources"], pull=report["pull"], fix="draft the walls or change the pull"))
        else:
            rows.append(_row(b.id, None, "unmeasured", f"no support or draft model for {pr}"))
    return _measure("making", "Supports or mould release", rows, ("making",))


def _material(r: _Reading) -> dict:
    """Require the same verified strength target before crediting a volume saving."""
    volume = sum(abs(float(b.mesh.volume)) for b in r.parts)
    ref = r.p.get("conventional")
    title = "Housing material at the required strength"
    if not ref:
        return _measure("material", title, [_row("housing", volume, "info", "printed volume only; supply a "
                                                "conventional shell and a common study to compare", unit="mm^3")],
                        ("strength",))
    if len(r.parts) != 1:
        return _measure("material", title, [_row("housing", None, "unmeasured",
                                                "the study must apply to one solid per design", unit="mm^3")],
                        ("strength",))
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
    return _measure("material", title, [row], ("strength",))


def _space(r: _Reading) -> dict:
    """How the volume is spent. The exterior is the designer's, so empty
    space has no limit of its own; it is what a tighter layout could give."""
    ext = r.p.get("exterior")
    if ext is None:
        return _measure("space", "How the volume inside is spent",
                        [_row("product", None, "info", "no `exterior` given, so the inside has no edge to fill from")], ())
    e = Columns.of(_mesh_of(ext, r.base), 2, r.frame)
    solid = union([r.cols(b.id, 2) for b in r.parts])
    inside = [g for g in r.groups if not r.comps[g].d.get("external")]
    comp = union([r.cols(g, 2) for g in inside])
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
    return _measure("space", "How the volume inside is spent", [
        _row("cavity filled by components", vc / cav if cav > 0 else 0.0, "info",
             f"{vc / 1000:.1f} of {cav / 1000:.1f} cm^3; {(cav - vc) / 1000:.1f} cm^3 is empty", unit="share"),
        _row("contents off centre", float(np.hypot(*ctr)), "info",
             f"their middle is {ctr[0]:+.1f} mm in x, {ctr[1]:+.1f} mm in y from the exterior's"),
        _row("exterior filled by plastic", vs / ve, "info", f"{vs / 1000:.1f} of {ve / 1000:.1f} cm^3", unit="share"),
    ], ())


# ------------------------------------------------------------------ report
def grade(product: dict, base_dir: str | None = None, pictures: str | None = None, h: float = 0.2,
          on_progress=None) -> dict:
    """The report (docs/INTERIOR.md). `pictures`: a folder for the section
    pictures; `h`: the columns' spacing, mm."""
    say = on_progress or (lambda *a: None)
    r = _Reading(product, base_dir, h)
    acc = r.accuracy()
    say({"stage": "interior", "message": "how far each component can move"}, None)
    travel = {g: r.travel(g) for g in r.groups}
    ms = [_holding(r, travel), _clearance(r, travel), _openings(r), _assembly(r, travel)]
    say({"stage": "interior", "message": "walls"}, None)
    ms += [_walls(r), _space(r), _making(r), _material(r)]
    pics = []
    if pictures:
        from .interiorsections import section_pictures
        say({"stage": "interior", "message": "sections"}, None)
        pics = section_pictures(r, travel, pictures)
    fails = [(m["id"], q) for m in ms for q in m["rows"] if q["verdict"] == "fail"]
    un = [m["id"] for m in ms if m["verdict"] == "unmeasured"]
    judged = sum(m["judged"] for m in ms)
    return {"format": FORMAT, "name": product.get("name"), "ok": not fails and not un,
            "summary": (f"{judged - len(fails)} of {judged} readings pass"
                        + (f"; {len(fails)} fail in {', '.join(dict.fromkeys(f[0] for f in fails))}" if fails else "")
                        + (f"; not measured: {', '.join(un)}" if un else "")),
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
