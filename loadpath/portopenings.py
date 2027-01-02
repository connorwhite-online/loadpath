"""Which hole of a form a part shows through, and what shape that hole should be.

    loop, figure = outline("usb-c")             # the connector's own shell, a smooth closed loop, and where its size is from
    holes = read_openings("form.stl")           # the holes a finished form already has
    match(parts, holes)                         # each mouth to a hole; a mouth with none is proposed, never cut

A port comes out square when whoever writes the brief draws it as a box. Three things here keep it from being guessed:

`outline`. Each connector's shell from a standard or a maker's drawing (`data/ports.json`, every figure with its document and address).
The loop is the shell's OUTSIDE where it meets the case, about its middle, u along its wide side; the gap round it is the opening's
business, not the connector's. `plug_room` is the hole a cable's overmould needs, where a source gives one.

`read_openings`. A form is looked at along each axis as a height map. Pour water on it: what stays is a hole, whatever stands inside it and
whichever way the face curves, and what runs off (a notch in an edge, a groove round the body, the gap under a lid) is not. That is
morphological filling by reconstruction (Vincent 1993, IEEE Trans. Image Processing 2(2)), and needs no size given. The map only finds a hole; its
outline is cut from the exact mesh, across the axis at several depths, and is the section that most of the depth agrees on (so a chamfer
or a floor's fillet does not count). A form may be solid with pockets, a hollow shell, or the pieces of a housing. What is found is named, and
`sure` is False with a reason (`why`) for what may not be an opening: lettering, a groove, a gap round something, an open side.

`match`. Parts on one board keep their distances, so a board is tried in its 24 square turns and laid by each pair of a mouth and a hole that
may go together; the place that seats the most mouths wins, and two places as good as each other are `unsure`, not a choice.
Faces are along the axes. A hole in a slanted face is read along the nearest axis and says how far it leans.

Checked on 2026-12-31 against five published products whose makers' housings and parts are both open (loadpath/evals/interiors), with the limits
below set in view of them: 124 of the 127 holes their briefs cut were read, each within 0.004 mm of its cutter (two that overlap are one hole, and one
runs out over a rounded corner); the USB-C shell is within 0.03 mm of two makers' own CAD of the part, and with one gap round it within 0.02 mm of two
makers' ports; of 26 mouths, 25 went to their hole in the makers' housings (three alike buttons to any of their three holes) and one with no hole was
proposed where it lies, and in the briefs' forms 22 did, three buttons were unsure because two screw recesses fit as well, and one window was not read, so
proposed. None went to a wrong hole. A sixth product, first read after the limits were set (pi3case; two were tightened since, on other parts): four of seven right, one unsure and two proposed
where three holes run into each other over an edge. The Ethernet and USB-A mouths there are boxes, not real shells. Not checked: a printed part.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, replace
from functools import lru_cache

import numpy as np

from .partrecord import Figure

__all__ = ["CHORD", "Opening", "connectors", "connector_key", "outline", "plug_room", "mouth_from", "read_openings", "match"]

CHORD = 0.005           # mm a loop's flats may stand off its arcs
LEAST = 0.25            # mm: a dip shallower than this is not read at all (a layer line, a mesh's facets)
SHALLOW = 0.95          # mm: a single recess less deep than this may be a label's or a logo's (0.8 mm on one product read); a port is drawn a millimetre deep or more
SLIT = 0.8              # mm: no plug, key, light or card goes through a hole narrower than this; a seam or a groove is one
MOST = 0.5              # a hole over more than this share of a face may be the open side of a half shell, or a screen's window
WINDOW = 0.15           # a blind recess over most of a face is a window when it is no deeper than this share of the form; the open side of a half goes deeper
SOLID = 0.75            # a blind recess that fills less of its own hull than this is a logo's: an HDMI shell, the least solid plug, fills 0.99
ROW = 4                 # this many holes of one size on a face are a grille, unless a row of switches, lights or keys stands behind them (`match`)
SEAL = 4.0              # mm: a wide window whose rim has gaps no wider than this is read as if it had none (a square corner that cuts a rounded edge leaves one)
WIDE = 12.0             # mm: the least width of such a window; anything narrower with an open end is a groove


# ------------------------------------------------------------------ connectors
@lru_cache(maxsize=1)
def _table() -> dict:
    with open(os.path.join(os.path.dirname(__file__), "data", "ports.json")) as f:
        return json.load(f)


def connectors() -> list:
    """The connectors `outline` knows."""
    return list(_table()["connectors"])


def _named(name, table) -> str | None:
    plain = lambda s: "".join(c for c in str(s).lower() if c.isalnum())
    return next((k for k, c in table.items() if plain(name) in {plain(a) for a in (k, *c.get("aliases", []))}), None)


def connector_key(name) -> str | None:
    """`USB_C`, `Type-C`, `mini HDMI` ... to the table's own key; None when no name fits exactly."""
    return _named(name, _table()["connectors"])


def _connector(name) -> dict:
    k = connector_key(name)
    if k is None:
        out = _named(name, _table()["unsourced"])
        why = f": {_table()['unsourced'][out]['why']}" if out else ""
        raise KeyError(f"no sourced outline for {name!r}{why}; known: {', '.join(connectors())}")
    return _table()["connectors"][k]


def _arc(c, r, a0, a1):
    """Points of an arc, its flats within CHORD of it."""
    n = max(int(math.ceil(abs(a1 - a0) / (2 * math.acos(max(1 - CHORD / r, 0.0))))), 1) if r > 0 else 0
    a = np.linspace(a0, a1, n + 1)
    return np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])


def _rounded(corners, radii):
    """A polygon (counterclockwise) with each corner, in or out, rounded to its own radius: a closed loop, first point not repeated."""
    P, out = np.asarray(corners, float), []
    for i, r in enumerate(radii):
        a, p, b = P[i - 1], P[i], P[(i + 1) % len(P)]
        if r <= 0:
            out.append(p[None])
            continue
        u, v = (a - p) / np.linalg.norm(a - p), (b - p) / np.linalg.norm(b - p)
        half = math.acos(np.clip(u @ v, -1, 1)) / 2
        c = p + (u + v) / np.linalg.norm(u + v) * r / math.sin(half)
        t0, t1 = p + u * r / math.tan(half) - c, p + v * r / math.tan(half) - c
        a0 = math.atan2(t0[1], t0[0])
        turn = (math.atan2(t1[1], t1[0]) - a0 + math.pi) % (2 * math.pi) - math.pi
        out.append(_arc(c, r, a0, a0 + turn))
    return _clean(np.vstack(out))


def _clean(q, tol=1e-6):
    keep = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1) > tol
    return q[keep]


def _loop(s: dict) -> np.ndarray:
    """A shape of the table as a closed loop about its middle."""
    kind = s["kind"]
    if kind == "circle":
        q = _arc((0.0, 0.0), s["diameter"] / 2, 0.0, 2 * math.pi)[:-1]
    elif kind in ("slot", "rect"):
        w, h = s["width"] / 2, s["height"] / 2
        r = min(w, h) if kind == "slot" else s.get("radius", 0.0)
        q = _rounded([(-w, -h), (w, -h), (w, h), (-w, h)], [r] * 4)
    else:                                                        # "polygon": corners [u, v, radius], counterclockwise
        c = np.asarray(s["corners"], float)
        q = _rounded(c[:, :2], c[:, 2])
    q = _grown(q, s.get("wall", 0.0) + s.get("lip", 0.0))
    return q - (q.min(0) + q.max(0)) / 2


def _grown(q, d):
    """A loop moved out by d, its corners round, its flats within CHORD of the arcs."""
    if not d:
        return q
    from shapely.geometry import Polygon
    quad = max(int(math.ceil(math.pi / 4 / math.acos(max(1 - CHORD / abs(d), 0.0)))), 2)
    q = _clean(np.asarray(Polygon(q).buffer(d, quad_segs=quad).exterior.coords)[:-1])
    return q if _area(q) > 0 else q[::-1]


def _figure(c: dict, s: dict) -> Figure:
    src = [_table()["sources"][k] for k in s["from"]]
    value = {k: v for k, v in s.items() if k not in ("from", "kind", "corners", "kindOfSource", "assumed")}
    ref = "; ".join(f"{x['what']}, {x['at']} (read {x['read']})" for x in src)
    if s.get("assumed"):
        ref += f"; assumed: {s['assumed']}"
    return Figure({"shape": s["kind"], **value}, s["kindOfSource"], ref)


def outline(connector, grow: float = 0.0, nominal: bool = False):
    """(loop, Figure): the outside of a connector's shell at its mouth, [[u, v], ...] mm about its middle, counterclockwise, u along the wide
    side and v up from the board as the part is usually mounted, no flat more than CHORD off its arc. `grow` moves it out by a gap. Where a standard allows a range it is the largest shell allowed, which
    every maker's fits inside (USB-C's ends may be 0.7 mm flat); `nominal` gives the drawn one (USB-C's full round ends)."""
    c = _connector(connector)
    shell = c.get("nominal", c["shell"]) if nominal else c["shell"]
    q, f = _loop(shell), _figure(c, shell)
    f.value["size"] = np.ptp(q, axis=0).round(3).tolist()
    return _grown(q, grow).tolist(), f


def plug_room(connector):
    """(loop, Figure) of the hole the plug's overmould needs round the mouth, or None where no source gives it. A mouth less than the
    table's `recess` inside the wall does not need it."""
    c = _connector(connector)
    s = c.get("overmould")
    return (_loop(s).tolist(), _figure(c, s)) if s else None


def _area(q):
    q = np.asarray(q, float)
    x, y = q[:, 0], q[:, 1]
    return float((x * np.roll(y, -1) - y * np.roll(x, -1)).sum() / 2)


# ------------------------------------------------------------------ the holes a form has
FACES = ("+x", "-x", "+y", "-y", "+z", "-z")


@dataclass
class Opening:
    """One hole of a form, as drawn. `outline` is [u, v] mm about `centre` along the form's two other axes in x, y, z order, as
    `partrecord.Mouth` has it; `centre` is on the outside surface."""
    id: str
    face: str
    centre: list
    outline: list
    depth: float                    # mm from the surface to its floor, or to whatever is seen through it
    kind: str = "opening"           # opening | grille | recess | screw | gap | lettering | slit | groove | passage | open side
    sure: bool = True               # False: may not be an opening; `why` says what else it may be
    why: str = ""
    through: bool = False           # goes through the wall of a hollow form
    group: str | None = None        # holes of one grille share it
    within: str | None = None       # the recess it sits in
    rim: list | None = None         # the hole's outline at the surface where that is wider (a chamfer, a step for an overmould)
    lean: float = 0.0               # degrees between `face` and the surface's own normal there
    row: str | None = None          # the group of like holes it was read in; `match` takes it out of `group` when a part of its own shows in it

    @property
    def size(self) -> list:
        return np.ptp(np.asarray(self.outline, float), axis=0).tolist()

    def as_dict(self) -> dict:
        return asdict(self)


def _pieces(form) -> list:
    """The form's pieces as trimeshes: a path (STEP, STL, 3MF, OBJ), a mesh, a manifold, or a list of any of them."""
    import trimesh
    if isinstance(form, (list, tuple)):
        return [m for f in form for m in _pieces(f)]
    if isinstance(form, trimesh.Trimesh):
        return [form]
    if hasattr(form, "to_mesh"):
        from .shapes import trimesh_from_manifold
        return [trimesh_from_manifold(form)]
    if hasattr(form, "mesh"):
        return [form.mesh]
    path = os.fspath(form)
    if os.path.splitext(path)[1].lower() in (".step", ".stp"):
        from .cadimport import load_part
        return [load_part(path, 0.01).mesh]
    m = trimesh.load(path, force="mesh")
    if m.is_watertight and m.volume < 0:
        m.invert()
    return [m]


def _njit(f):
    try:
        from numba import njit
    except ImportError:                                          # slower, same answer
        return f
    return njit(cache=True)(f)


@_njit
def _heights(T, u0, v0, h, nu, nv):
    """The highest surface over each node of a grid."""
    H = np.full((nu, nv), -np.inf)
    for t in range(len(T)):
        ax, ay, az = T[t, 0]
        bx, by, bz = T[t, 1]
        cx, cy, cz = T[t, 2]
        d = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(d) <= 1e-12:
            continue
        for i in range(max(0, int(math.ceil((min(ax, bx, cx) - u0) / h))), min(nu - 1, int((max(ax, bx, cx) - u0) / h)) + 1):
            x = u0 + i * h
            for j in range(max(0, int(math.ceil((min(ay, by, cy) - v0) / h))), min(nv - 1, int((max(ay, by, cy) - v0) / h)) + 1):
                y = v0 + j * h
                a = ((bx - x) * (cy - y) - (by - y) * (cx - x)) / d
                b = ((cx - x) * (ay - y) - (cy - y) * (ax - x)) / d
                if a < -1e-9 or b < -1e-9 or a + b > 1 + 1e-9:
                    continue
                z = a * az + b * bz + (1 - a - b) * cz
                if z > H[i, j]:
                    H[i, j] = z
    return H


class _View:
    """The form seen along one axis: `k` the axis, `s` the side looked at. In-plane axes are the other two in x, y, z order, height is out."""

    def __init__(self, pieces, face):
        self.face, self.k, self.s = face, "xyz".index(face[1]), 1 if face[0] == "+" else -1
        self.flat = [q for q in range(3) if q != self.k]
        self.pieces, self._cuts, self._solids = pieces, {}, None
        T = np.concatenate([m.triangles[m.face_normals[:, self.k] * self.s > 1e-9] for m in pieces])
        T = np.stack([T[..., self.flat[0]], T[..., self.flat[1]], T[..., self.k] * self.s], axis=-1)
        lo, hi = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0)
        self.h = h = float(np.clip((hi - lo)[:2].max() / 600, 0.08, 0.3))
        self.u0, self.v0 = lo[0] - 1.63 * h, lo[1] - 1.59 * h    # off the model's own round numbers, so no node lies along a wall
        self.H = _heights(np.ascontiguousarray(T), self.u0, self.v0, h, int((hi[0] - self.u0) / h) + 3, int((hi[1] - self.v0) / h) + 3)
        self.low = float(lo[2])

    def basins(self, at=None, cells=None):
        """(water level, heights, [(window, cells of a hole in it)]) of the map, or of the `cells` of its window `at` with all round them drained."""
        from scipy import ndimage as ndi
        from skimage.morphology import reconstruction
        sea = self.low - 10.0
        base = np.where(np.isfinite(self.H), self.H, sea)
        if at is not None:
            base = np.where(cells, base[at], sea - 1.0)
        seed = np.full_like(base, base.max())
        edge = np.ones(base.shape, bool)
        edge[1:-1, 1:-1] = False
        if at is not None:
            edge |= ~cells
        seed[edge] = base[edge]
        level = reconstruction(seed, base, method="erosion")
        lab, n = ndi.label(level - base > LEAST)
        out = []
        for i, w in enumerate(ndi.find_objects(lab), 1):
            if (lab[w] == i).sum() * self.h ** 2 < 0.3:          # mm^2: a needle's hole; less is a pit of the mesh
                continue
            w = tuple(slice(max(q.start - 6, 0), min(q.stop + 6, n)) for q, n in zip(w, base.shape))
            out.append((w, lab[w] == i))
        return level, base, out

    def cut(self, z):
        """The holes in the form's section at height z: [(loop in the view's axes, its area, its box)]."""
        z = round(float(z), 4)
        if z not in self._cuts:
            if self._solids is None:
                self._solids = [self._solid(m) for m in self.pieces]
            got = [f(z) for f in self._solids]
            g = got[0]
            for q in got[1:]:
                g = g + q
            if len(got) > 1:                                     # two halves that meet in a plane leave no slit between them
                g = _offset(_offset(g, 0.02), -0.02)
            loops = [np.asarray(q, float)[:, :2] for q in g.to_polygons()]
            self._cuts[z] = [(q[::-1], -a, np.array([q.min(0), q.max(0)])) for q in loops if (a := _area(q)) < 0]
        return self._cuts[z]

    def _solid(self, m):
        import manifold3d as m3d

        from .shapes import manifold_from_trimesh
        E = np.zeros((3, 4))
        E[0, self.flat[0]] = E[1, self.flat[1]] = 1.0
        E[2, self.k] = self.s
        try:
            man = manifold_from_trimesh(m).transform(E)
            if man.volume() > 0:
                return man.slice
        except ValueError:
            pass

        def torn(z):                                             # not a closed solid: the loops its section does have, in and out by turns
            cut = m.section(np.eye(3)[self.k], np.eye(3)[self.k] * z * self.s)
            loops = [] if cut is None else [q[:-1, self.flat] for q in cut.discrete if len(q) > 3 and np.allclose(q[0], q[-1])]
            return m3d.CrossSection(loops, m3d.FillRule.EvenOdd)
        return torn


def _offset(g, d):
    import manifold3d as m3d
    return g.offset(d, m3d.JoinType.Miter, 2.0)


def _rings(view, at, cells, top, deep):
    """([(z, polygon)], whether the wall ends) of the hole over `cells` of the window `at`: the hole of the form's section that goes round
    them, from `top` down to `deep` mm below."""
    import shapely
    ij = np.argwhere(cells) + [at[0].start, at[1].start]
    uv = ij * view.h + [view.u0, view.v0]
    size, some = len(ij) * view.h ** 2, uv[:: max(len(uv) // 60, 1)]
    lo, hi, out = uv.min(0), uv.max(0), []
    first = math.floor((top - 0.03) / 0.1) * 0.1 + 0.0137        # one ladder for a face, so its holes share their sections; off round numbers
    first -= 0.1 if first > top - 0.02 else 0.0
    down = np.concatenate([np.arange(0, min(deep, 4.0), 0.1), np.arange(4.0, min(deep, 40.0), 1.0)])
    for z in first - down:
        if z < top - deep + 0.02:
            break
        best = None
        for loop, area, box in view.cut(z):
            if area < 0.5 * size or (best is not None and area >= best.area) or (box[0] > hi).any() or (box[1] < lo).any():
                continue
            q = shapely.Polygon(loop)
            if shapely.contains_xy(q, some).mean() > 0.6:
                best = q
        if best is None or best.area > 2.0 * size + 1.0:         # past the wall: the hole has opened into the inside
            if out:
                return out, True
            continue
        out.append((float(z), best))
    return out, False


def _agreed(rings):
    """The section most of the depth agrees on (areas within 2%), the smaller of two that tie: (z, polygon)."""
    a = np.array([q.area for _, q in rings])
    votes = (np.abs(a[:, None] - a[None]) <= 0.02 * a[:, None]).sum(1)
    top = np.flatnonzero(votes >= votes.max())
    i = min(top, key=lambda q: a[q])
    same = np.flatnonzero(np.abs(a - a[i]) <= 0.02 * a[i])
    return rings[same[len(same) // 2]]


def _width(poly):
    """The widest ball that goes through a polygon, mm."""
    from shapely.algorithms.polylabel import polylabel
    q = poly.simplify(0.01)
    return 2 * q.exterior.distance(polylabel(q, 0.02))


def read_openings(form, faces=FACES) -> list:
    """The holes a finished form already has: [Opening]. `form` is a STEP, STL, 3MF or OBJ file, a mesh, or a list of a housing's pieces."""
    pieces, found = _pieces(form), []
    for face in faces:
        found += _read(_View(pieces, face))
    found = _once(found)
    for face in faces:
        for n, o in enumerate(sorted((o for o in found if o.face == face), key=lambda o: (o.kind != "opening", -abs(_area(o.outline)))), 1):
            o.id = f"{face}{n}"
    for o in found:
        o.within = o.within.id if isinstance(o.within, Opening) else None
    return sorted(found, key=lambda o: (FACES.index(o.face), int(o.id[2:])))


def _read(view):
    level, base, holes = view.basins()
    whole = float(np.isfinite(view.H).sum()) * view.h ** 2
    out, crowd = [], np.zeros(base.shape, bool)
    for at, c in holes:
        crowd[at] |= c
    for at, cells in holes:
        o, rings = _one(view, level, base, at, cells, crowd, whole)
        if o is not None:
            out.append(o)
            out += _inner(view, at, cells, whole, o, rings)
    return _lettering(_grilles(out + _windows(view, crowd, whole)))


class _Sealed(_View):
    """A view whose sections have their holes read as if no gap up to SEAL mm wide led out of them: what stands is drawn SEAL / 2 wider, so that the
    two sides of a gap meet, be they as sharp as knives, and each hole found so is drawn as much wider again and trimmed by what stands."""

    def __init__(self, view):
        self.__dict__.update(view.__dict__, _cuts={})
        self.open = view

    def cut(self, z):
        import manifold3d as m3d
        z = round(float(z), 4)
        if z not in self._cuts:
            self.open.cut(z)                                     # makes its solids
            solids = [f(z) for f in self.open._solids]
            g = solids[0]
            for q in solids[1:]:
                g = g + q
            self._cuts[z] = []
            for loop in _offset(g, SEAL / 2).to_polygons():
                if _area(loop) < 0:
                    hole = _offset(m3d.CrossSection([np.asarray(loop)[::-1]], m3d.FillRule.Positive), SEAL / 2) - g
                    q = max((np.asarray(p, float)[:, :2] for p in hole.to_polygons()), key=_area, default=None)
                    if q is not None and _area(q) > 0:
                        self._cuts[z].append((q, _area(q), np.array([q.min(0), q.max(0)])))
        return self._cuts[z]


def _windows(view, crowd, whole):
    """Wide windows whose rim has a narrow gap in it, so that the water ran off: a square corner that just cuts the form's rounded edge, a
    slot for a ribbon."""
    import copy

    from scipy import ndimage as ndi
    n, base = int(math.ceil(SEAL / 2 / view.h)), np.where(np.isfinite(view.H), view.H, view.low - 10.0)
    fat, shut, out = copy.copy(view), _Sealed(view), []
    fat.H = ndi.maximum_filter(base, 2 * n + 1)
    level, _, holes = fat.basins()
    none = np.zeros(base.shape, bool)
    for w, cells in holes:
        if 2 * view.h * ndi.distance_transform_edt(np.pad(cells, 1)).max() < WIDE - SEAL:
            continue
        c, top = none.copy(), float(level[w][cells].max())
        c[w] = cells
        c = ndi.maximum_filter(c, 2 * n + 1) & (base < top - LEAST)                         # the same hole out to its own rim,
        lab, _ = ndi.label(ndi.minimum_filter(c, 2 * n + 1))                                 # without the tails that run out through its gaps
        if not lab.any():
            continue
        c &= ndi.maximum_filter(lab == np.bincount(lab.ravel())[1:].argmax() + 1, 2 * n + 1)
        if crowd[c].mean() > 0.3:                                                            # read already, as it is
            continue
        at = tuple(slice(max(q.start - 6, 0), min(q.stop + 6, k)) for q, k in zip(ndi.find_objects(c.astype(int))[0], base.shape))
        o, rings = _one(shut, np.where(c, top, base), base, at, c[at], none, whole)
        if o is None or not rings or o.kind not in ("opening", "open side") or o.lean > 10:
            continue
        o.why = o.why or f"a wide window; its rim has a gap of up to {SEAL:g} mm, read as closed"
        out.append(o)
    return out


def _one(view, level, base, at, cells, crowd, whole):
    """The hole over `cells` of the window `at`: (Opening, its sections), or (None, []) where the exact mesh has no hole there."""
    from scipy import ndimage as ndi
    level, base, crowd, seen = level[at], base[at], crowd[at], np.isfinite(view.H[at])
    full = ndi.binary_fill_holes(cells)
    island, thick = 1 - cells.sum() / full.sum(), float(np.ptp([m.bounds[:, view.k] for m in view.pieces]))
    ring = ndi.binary_dilation(full, iterations=4) & ~ndi.binary_dilation(full, iterations=1) & ~crowd & seen
    if not ring.any():
        return None, []
    top, surface = float(level[cells].max()), float(np.median(base[ring]))
    deep = float(np.percentile((level - base)[cells], 60))
    rings, ends = _rings(view, at, full, top, deep)
    drawn = _agreed(rings)[1] if rings else _off_map(view, at, full)
    if drawn is None:
        return None, []
    poly = drawn
    lo, hi = np.reshape(poly.bounds, (2, 2))
    mid = (lo + hi) / 2
    loop = _clean(np.asarray(poly.exterior.coords)[:-1])
    centre = np.zeros(3)
    centre[view.flat] = mid
    centre[view.k] = surface * view.s
    o = Opening("", view.face, centre.round(4).tolist(), (loop - mid).round(5).tolist(), round(deep + max(surface - top, 0.0), 3))
    o.through = bool(ends and deep > top - rings[-1][0] + 0.35)
    wide = max((q for _, q in rings), key=lambda q: q.area, default=poly)
    if wide.area > 1.05 * poly.area:
        o.rim = (_clean(np.asarray(wide.exterior.coords)[:-1]) - mid).round(5).tolist()
    # the surface round it: how far it leans, and whether the hole is really in the floor of a groove (then the ring steps up and down)
    gu, gv = np.gradient(np.where(seen, base, np.nan), view.h)
    slope = np.hypot(*(np.nan_to_num(np.nanmedian(g[ring])) if np.isfinite(g[ring]).any() else 0.0 for g in (gu, gv)))
    o.lean = round(math.degrees(math.atan(slope)), 1)
    du, dv = np.abs(np.diff(base, axis=0)), np.abs(np.diff(base, axis=1))
    steps = (du > 0.5 + 2 * slope * view.h) & ring[1:] & ring[:-1], (dv > 0.5 + 2 * slope * view.h) & ring[:, 1:] & ring[:, :-1]
    width, empty = _width(poly), float((~seen[full]).mean())
    if o.lean > 10:                                              # its walls may lean with the face, and then a section across the axis is not the hole's own
        d = np.array([np.reshape(q.bounds, (2, 2)).mean(0) for _, q in rings])
        runs = math.degrees(math.atan2(np.linalg.norm(d[-1] - d[0]), rings[0][0] - rings[-1][0])) if len(rings) > 2 else o.lean
        if runs > 5:
            o.sure, o.why = False, f"it runs {runs:.0f} degrees off {view.face}: its outline is read across that axis, not along the hole"
    if not rings:
        o.sure, o.why = False, f"no level section goes round it (its rim leans {o.lean:.0f} degrees, or it runs over an edge): outline read off the map, to {view.h:.1f} mm"
    if island > 0.25:
        o.kind, o.sure, o.why = "gap", False, f"a gap round something that fills {100 * island:.0f}% of it: a part drawn in its hole, or a groove"
    elif sum(int(s.sum()) for s in steps) >= (0.05 * ring.sum() if isinstance(view, _Sealed) else 6):               # a gap in a window's rim is a step or two
        o.kind, o.sure, o.why = "groove", False, "the surface round it steps up and down: it lies in a groove or across a seam"
    elif width < SLIT:
        o.kind, o.sure, o.why = "slit", False, f"{width:.2f} mm wide: a seam, a groove or a snap's gap; nothing plugs into it"
    elif empty > 0.5 and not ends:
        o.kind, o.sure, o.why = "passage", False, "one wall all the way through the form: a handle's or a strap's eye, more likely than a port"
    elif poly.area > MOST * whole and (o.through or o.depth > WINDOW * thick):
        o.kind, o.sure, o.why = "open side", False, f"{100 * poly.area / whole:.0f}% of the {view.face} face: a screen's window, or the open side of a part of the housing"
    elif o.depth < SHALLOW:
        o.kind, o.sure, o.why = "recess", False, f"{o.depth:.2f} mm deep: a label's or a logo's recess more likely than a port"
    elif not o.through and poly.area < SOLID * poly.convex_hull.area:
        o.kind, o.sure, o.why = "recess", False, "a blind recess of a shape nothing plugs into: a logo more likely than a port"
    return o, rings


def _off_map(view, at, cells):
    """A hole's outline from the map's own cells, for a hole no section goes round."""
    from scipy import ndimage as ndi
    from shapely.geometry import Polygon
    from skimage.measure import find_contours
    loops = find_contours(ndi.gaussian_filter(np.pad(cells, 2).astype(float), 0.7), 0.5)
    if not loops:
        return None
    q = max(loops, key=len)[:-1] - 2 + [at[0].start, at[1].start]
    q = q * view.h + [view.u0, view.v0]
    return Polygon(q if _area(q) > 0 else q[::-1]).buffer(0)


def _inner(view, at, cells, whole, o, rings):
    """Holes in the floor of a recess: a port at the bottom of a step cut for its overmould, or a row of them in a sunk panel. Only where
    the recess has a floor inside the wall; what is seen through a hole in a shell is not the form's outside."""
    if o.kind not in ("opening", "open side") or not rings:
        return []
    level, base, holes = view.basins(at, cells)
    out, last = [], rings[-1][0]
    outer = np.reshape(rings[len(rings) // 2][1].bounds, (2, 2))
    crowd = np.zeros(cells.shape, bool)
    for w, c in holes:
        crowd[w] |= c
    whole_level, whole_base, whole_crowd = (np.zeros(view.H.shape, a.dtype) for a in (level, base, crowd))
    whole_level[at], whole_base[at], whole_crowd[at] = level, base, crowd | ~cells
    for w, c in holes:
        if float(level[w][c].max()) < last - 0.15 or c.sum() > 0.9 * cells.sum():        # its rim is past the wall, or it is the same hole again
            continue
        there = tuple(slice(a.start + b.start, a.start + b.stop) for a, b in zip(at, w))
        q, _ = _one(view, whole_level, whole_base, there, c, whole_crowd, whole)
        if q is None or q.kind != "opening" or q.lean > 30:       # a cone's wall is no floor
            continue
        # a floor, not a ledge along one wall: the recess goes all the way round the hole
        lo, hi = (f(np.asarray(q.outline), axis=0) + np.array(q.centre)[view.flat] for f in (np.min, np.max))
        if (lo - outer[0] < -0.05).any() or (outer[1] - hi < -0.05).any():
            continue
        if _area(q.outline) > 0.9 * _area(o.outline):            # the same hole below its own chamfer
            continue
        q.within = o
        floor = float(level[w][c].max())
        out.append(q)
    if out:
        o.depth, o.through = round(o.centre[view.k] * view.s - floor, 3), False
        same = len(out) == 1 and all(_round(q) for q in (o, out[0])) and np.linalg.norm(np.subtract(o.centre, out[0].centre)[view.flat]) < 0.2
        o.kind, o.why = "recess", "a screw's: a round hole in the middle of a round recess" if same else f"a recess with {len(out)} hole{'s' * (len(out) > 1)} in its floor"
        if same:
            out[0].kind, out[0].why = "screw", o.why
    return out


def _round(o):
    q = np.linalg.norm(np.asarray(o.outline), axis=1)
    return len(q) > 7 and np.ptp(q) < 0.04 * q.mean()


def _grilles(out):
    """Holes of one size close together on a face are a grille's, not ports."""
    left, n = [o for o in out if o.kind == "opening" and o.within is None], 0
    while left:
        a = left.pop(0)
        same = [a] + [b for b in left if np.abs(np.subtract(a.size, b.size)).max() < 0.15 and abs(_area(a.outline) - _area(b.outline)) < 0.05 * _area(a.outline) + 0.1]
        if len(same) >= ROW:
            c = np.array([b.centre for b in same])
            d = np.linalg.norm(c[:, None] - c[None], axis=-1) + 1e9 * np.eye(len(c))
            if np.median(d.min(1)) < 4 * min(a.size):            # further apart they are screw holes or feet
                n += 1
                _group(same, f"{a.face} grille {n}")
        left = [b for b in left if not any(b is q for q in same)]
    return out


def _group(holes, name):
    for b in holes:
        b.kind, b.group, b.row, b.why = "grille", name, b.row or name, f"one of {len(holes)} holes of one size"


def _clusters(holes):
    """Like holes in the runs and fields a person would see: two are of one when they stand no further apart than half as much again as
    either does from its next. So a speaker's holes are not one with the row of buttons beside them, though they are of one size."""
    c = np.array([o.centre for o in holes])
    d = np.linalg.norm(c[:, None] - c[None], axis=-1) + 1e9 * np.eye(len(c))
    near = d.min(1)
    from scipy.sparse.csgraph import connected_components
    _, lab = connected_components(d <= 1.5 * np.maximum(near[:, None], near[None]) + 1e-9)
    return [[o for o, q in zip(holes, lab) if q == i] for i in range(lab.max() + 1)]


def _lettering(out):
    """A face's marks as one, since nobody wants a line per letter: its shallow recesses, and small blind ones of many shapes that all end at
    one depth."""
    from shapely.geometry import MultiPoint
    marks = [o for o in out if o.kind == "recess" and not o.sure]
    blind = [o for o in out if o.kind in ("opening", "slit") and not o.through and o.within is None and o.depth < 1.5 and max(o.size) < 12]
    for a in blind:
        level = [b for b in blind if abs(a.depth - b.depth) < 0.05]
        if len(level) > 5 and np.ptp([_area(b.outline) for b in level]) > 0.2 * _area(a.outline):
            marks += [b for b in level if not any(b is q for q in marks)]
    if len(marks) < 2:
        return out
    a = marks[0]
    k = "xyz".index(a.face[1])
    flat = [q for q in range(3) if q != k]
    pts = np.vstack([np.asarray(o.outline) + np.array(o.centre)[flat] for o in marks])
    mid = (pts.min(0) + pts.max(0)) / 2
    hull = np.asarray(MultiPoint(pts).convex_hull.exterior.coords)[:-1]
    centre, deep = np.median([o.centre for o in marks], axis=0), max(o.depth for o in marks)
    centre[flat] = mid
    return [o for o in out if not any(o is q for q in marks)] + [
        Opening("", a.face, centre.tolist(), (hull - mid)[::1 if _area(hull) > 0 else -1].tolist(), deep, "lettering", False,
                f"{len(marks)} marks up to {deep:.2f} mm deep: lettering or a logo more likely than ports")]


def _once(found):
    """A hole in a slanted or rounded wall is seen from two sides: the one that looks at it more squarely keeps it."""
    out = []
    for o in sorted(found, key=lambda o: (o.lean, not o.sure)):
        c, r = np.array(o.centre), max(o.size) / 2
        if o.lean > 20 and any(p.face[1] != o.face[1] and np.linalg.norm(np.array(p.centre) - c) < (r + max(p.size) / 2) / 2 for p in out):
            continue
        out.append(o)
    return out


# ------------------------------------------------------------------ which part shows in which hole
SHOWS = ("opening", "recess", "grille", "gap", "open side")      # kinds of hole a part may show in; the rest are listed apart
FREE = {"plug": 2.0}    # mm a side: a hole up to this much bigger than a socket is as good as a close one (USB-C's largest overmould takes 1.7)
CLOSE = 0.8             # mm a side, for a cap, a lens or a pad, which has no plug to let in
SURE = 0.45             # the most a fit may cost a part that nothing else of its board places: a round cap in a square hole costs 0.33
LOOSE = 5.0             # mm a side: bigger than that and the part does not say which hole it is
OFF = 0.6               # mm a part may sit off its hole's middle beyond the gap round it: the products read are within 0.35
PROUD = {"plug": 3.0}    # mm a mouth may stand out of the face it shows in; a dome, a cap or a row of pins stands further
STANDS, DEEP = 12.0, 6.0  # mm, for every other use; mm a mouth may lie behind the face
HIDDEN = 0.12           # share of its width a socket with no entry in the table may lose each side behind the wall: only its bore has to show
LAMP = 3.0              # mm a side: a hole for a board's light, which its light pipe or lens goes in, is no wider than that round it
SHINES = 15.0           # mm a light may lie behind the face it is seen through
WEIGHT = {"plug": 1.0, "reach": 0.9, "press": 0.8, "look": 0.8, "sound": 0.6, "air": 0.6}
BLOWS = ("sound", "air")  # what comes out through many holes as well as through one


def mouth_from(solid, face, id="mouth", *, at=None, use="plug", connector=None, deep=0.3):
    """The Mouth of a part from its own shape: its section `deep` mm behind its front on `face`, the largest loop round `at` (a point on that
    front), the nearest where none goes round it, or the largest of all with no `at`. A socket has a bore there: its outside is taken."""
    from .partrecord import Mouth
    m = _pieces(solid)[0]
    v = _View([m], face)
    top = float(m.bounds[int(v.s > 0)][v.k]) if at is None else float(np.asarray(at, float)[v.k])
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union
    cut = unary_union([Polygon(q).buffer(0) for q in (np.asarray(p, float)[:, :2] for p in v._solid(m)(top * v.s - deep).to_polygons()) if _area(q) > 0])
    cut = cut.buffer(0.1, join_style=2).buffer(-0.1, join_style=2)                              # the seam of a folded shell is not its mouth
    loops = [_clean(np.asarray(q.exterior.coords)[:-1]) for q in getattr(cut, "geoms", [cut]) if q.area > 0.05]
    if not loops:
        raise ValueError(f"{id}: nothing of the part stands {deep} mm behind its {face} front")
    loops = [q if _area(q) > 0 else q[::-1] for q in loops]
    mids = np.array([(q.min(0) + q.max(0)) / 2 for q in loops])
    off = np.zeros(len(loops)) if at is None else np.array([Polygon(q).distance(Point(np.asarray(at, float)[v.flat])) for q in loops])
    i = max(np.flatnonzero(off <= off.min() + 1e-6), key=lambda q: _area(loops[q]))
    c = np.zeros(3)
    c[v.flat], c[v.k] = mids[i], top
    return Mouth(id, face, c.round(4).tolist(), (loops[i] - mids[i]).round(5).tolist(), connector, use, Figure("section", "cad", "the part's own shape"))


def _turns():
    """The 24 square turns, no mirror images."""
    from itertools import permutations, product
    out = []
    for p in permutations(range(3)):
        for s in product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            R[range(3), p] = s
            if np.linalg.det(R) > 0:
                out.append(R)
    return sorted(out, key=lambda R: -np.trace(R))               # as given first, so a tie keeps the part as it was drawn


def _face(d):
    k = int(np.argmax(np.abs(d)))
    return ("+" if d[k] > 0 else "-") + "xyz"[k]


def _axis(face):
    d = np.zeros(3)
    d["xyz".index(face[1])] = 1.0 if face[0] == "+" else -1.0
    return d


def _turned(mouth, R):
    """(face, centre, outline) of a mouth after a turn, the outline along the new face's own two axes."""
    flat = [q for q in range(3) if q != "xyz".index(mouth.face[1])]
    o = np.zeros((len(mouth.outline), 3))
    o[:, flat] = np.asarray(mouth.outline, float)
    face = _face(R @ _axis(mouth.face))
    new = [q for q in range(3) if q != "xyz".index(face[1])]
    q = (o @ R.T)[:, new]
    return face, R @ np.asarray(mouth.centre, float), q if _area(q) > 0 else q[::-1]


def _least(mouth, size):
    """mm a side the hole may be smaller than the mouth: a socket behind the wall needs only its inside, a lamp or a switch only a pinhole."""
    if mouth.use in ("look", "sound", "press"):
        return np.full(2, -math.inf)
    k = connector_key(mouth.connector) if mouth.connector else None
    if k is None:
        return -np.maximum(HIDDEN * size, 0.3)
    s = _table()["connectors"][k]["shell"]
    return np.full(2, -(s.get("wall", 0.0) + s.get("lip", 0.0) + 0.1))


@lru_cache(maxsize=4096)
def _unlike(a, b):
    """How unlike two outlines are, drawn to one size: 0.21 for a round part in a square hole."""
    from shapely.geometry import Polygon
    a, b = (Polygon((p - (p.min(0) + p.max(0)) / 2) / np.ptp(p, axis=0)).buffer(0) for p in (np.frombuffer(q).reshape(-1, 2) for q in (a, b)))
    return 1 - a.intersection(b).area / a.union(b).area


def _fit(mouth, q, o):
    """(cost, gap a side along the face's two axes) of a mouth's turned outline in an opening, or None where it cannot be its hole. 0 is a hole
    of the part's own shape with no more than FREE round it."""
    q, h = np.asarray(q, float), np.asarray(o.outline, float)
    size, hole = np.ptp(q, axis=0), np.ptp(h, axis=0)
    gap = (hole - size) / 2
    if o.kind not in SHOWS or gap.max() > (LAMP if _lamp(mouth) else LOOSE) or o.kind == "grille" and mouth.use not in BLOWS or (gap < _least(mouth, size) - 1e-9).any():
        return None
    shape = _unlike(q.round(4).tobytes(), h.round(4).tobytes())
    cost = 1.5 * shape + 0.25 * abs(gap[0] - gap[1]) + max(gap.max() - FREE.get(mouth.use, CLOSE), 0.0) / 3
    if gap.min() < -0.15:
        if mouth.use in ("look", "sound", "press"):              # a pinhole over a lamp says little by its size
            cost = 0.4 + (0.3 if hole.max() < 0.3 * size.max() else 0.0)
        else:
            cost += 0.3 * float(max(-gap.min() - 0.3, 0.0))
    if o.kind in ("recess", "gap") or (not o.sure and o.kind == "opening"):
        cost += 0.3
    return (float(cost), gap) if cost < 1.1 else None


def _weak(cost, gap):
    """Whether a fit alone does not say that this is the hole: a poor one, or a hole smaller than the part."""
    return bool(cost > SURE or min(gap) < -0.45)


def _as_one(openings, made):
    """Each grille as one hole, its outline the hull of its slots; `made` keeps those drawn, so that one hole is one object."""
    from shapely.geometry import MultiPoint
    out, by = [], {}
    for o in openings:
        by.setdefault(o.group, []).append(o) if o.group else out.append(o)
    for g, os_ in by.items():
        key = (g, *(o.id for o in os_))
        if key in made:
            out.append(made[key])
            continue
        k = "xyz".index(os_[0].face[1])
        flat = [q for q in range(3) if q != k]
        p = np.vstack([np.asarray(o.outline) + np.array(o.centre)[flat] for o in os_])
        mid = (p.min(0) + p.max(0)) / 2
        hull = np.asarray(MultiPoint(p).convex_hull.exterior.coords)[:-1]
        c = np.mean([o.centre for o in os_], axis=0)
        c[flat] = mid
        out.append(Opening(g, os_[0].face, c.tolist(), ((hull if _area(hull) > 0 else hull[::-1]) - mid).tolist(), os_[0].depth, "grille", True, os_[0].why, os_[0].through, g))
        made[key] = out[-1]
    return out


def _rows(mouths, holes):
    """The runs of like holes that a row of one board's switches, lights, keys or sockets stands behind: [(holes, how many must be taken one by
    one)]. Each way round and every shift that lays a mouth in a hole is tried; a run is a row when half its holes, and three at the least,
    get a mouth of their own at once, in the middle as a row drawn to its holes is, and no more of the board's lie beside the holes than in
    them. Less may be chance: a lamp under a grille lands in one of its slots as often as not."""
    out, by = [], {}
    for o in holes:
        if o.group:
            by.setdefault(o.group, []).append(o)
    mouths = [m for m in mouths if m.use not in BLOWS]
    for run in (c for h in by.values() for c in _clusters(h)):
        need = max(3, (len(run) + 1) // 2)
        if len(run) < 3 or len(mouths) < need:
            continue
        flat = [q for q in range(3) if q != "xyz".index(run[0].face[1])]
        one, best = replace(run[0], kind="opening"), 0
        H = np.array([o.centre for o in run])[:, flat]
        apart = np.linalg.norm(H[:, None] - H[None], axis=-1)
        pitch = np.sort(apart, axis=1)[:, 1].min()
        near = apart <= 1.5 * pitch
        for R in _turns():
            M = np.array([c[flat] for m in mouths for face, c, q in [_turned(m, R)] if face == one.face and _fit(m, q, one)])
            if len(M) < need:
                continue
            for t in (H[:, None] - M[None]).reshape(-1, 2):
                hit = (np.abs(H[:, None] - M[None] - t) <= min(OFF, pitch / 6)).all(-1)
                over = ((M + t >= H.min(0) - OFF) & (M + t <= H.max(0) + OFF)).all(1)           # those under the run, in a hole or not
                if 2 * hit.any(0).sum() >= over.sum():
                    best = max(best, min(_side_by_side(near[np.ix_(hit.any(1), hit.any(1))]), int(hit.any(0).sum())))
        if best >= need:
            out.append((run, need))
    return out


def _side_by_side(near):
    """How many of some holes lie next to each other: switches twice as far apart as the holes, in every second one, are no row of theirs."""
    from scipy.sparse.csgraph import connected_components
    return int(np.bincount(connected_components(near)[1]).max()) if len(near) else 0


def _opened(rows, holes):
    """Takes the holes of `rows` out of their grilles, each a hole of its own; what is left of a grille stays one where there is enough of it."""
    mine = {id(o) for run, _ in rows for o in run}
    for g in {run[0].group for run, _ in rows}:
        _regroup([o for o in holes if o.group == g and id(o) not in mine], holes)
    for run, _ in rows:
        for o in run:
            o.kind, o.group, o.why = "opening", None, f"one of a row of {len(run)} like holes"


def _regroup(rest, holes):
    for c in _clusters(rest) if rest else []:
        for o in c:
            o.kind, o.group, o.why = "opening", None, "one of a few like holes"
        if len(c) >= ROW:
            taken = {o.group for o in holes}
            _group(c, next(n for n in (f"{c[0].row}{'' if i == 0 else f' part {i + 1}'}" for i in range(99)) if n not in taken))


class _Form:
    """What a place has to respect: the outside's hull, where the form is known."""

    def __init__(self, pieces):
        import trimesh
        self.planes = None
        if pieces:
            hull = trimesh.util.concatenate(pieces).convex_hull
            n, first = np.unique(hull.face_normals.round(4), axis=0, return_index=True)
            self.planes = n, np.einsum("ij,ij->i", n, hull.triangles_center[first])
            self.bounds = hull.bounds

    def out(self, pts):
        """How far the farthest of the points stands out of the form's hull, mm."""
        n, d = self.planes
        return float(((pts @ n.T) - d).max())


def _body(parts):
    """Points of a rigid group's solids, in its frame."""
    pts = [np.asarray(m.vertices) for p in parts if p.solid is not None for m in _pieces(p.solid)]
    if not pts:
        return None
    pts = np.vstack(pts)
    from scipy.spatial import ConvexHull, QhullError
    try:
        return pts[ConvexHull(pts).vertices]
    except QhullError:
        return pts


def _places(group, mouths, openings, form):
    """Every way a rigid group can sit with at least one mouth in a hole, best first: [(score, {mouth index: (opening, cost, gap)}, turn, move, give)].

    Each pair of a mouth and a hole leaves the group a box of moves; pairs agree when their boxes meet (for boxes, meeting two by two is
    meeting all together), so a place is a set of pairs whose boxes share a point."""
    pts, out, floor, tries = _body([p for p, _ in group]), [], [0.0], []
    for R in _turns():
        turned = [_turned(m, R) for m in mouths]
        pairs = []
        for i, (m, (face, c, q)) in enumerate(zip(mouths, turned)):
            k, s = "xyz".index(face[1]), 1 if face[0] == "+" else -1
            flat = [x for x in range(3) if x != k]
            for o in openings:
                f = _fit(m, q, o) if o.face == face else None
                if f is None:
                    continue
                t, room = np.array(o.centre) - c, np.zeros(3)
                room[flat] = OFF if o.row or _lamp(m) else np.abs(f[1]) + OFF
                lo, hi = t - room, t + room
                lo[k], hi[k] = sorted((t[k] + s * PROUD.get(m.use, STANDS), t[k] - s * (SHINES if _lamp(m) else DEEP)))
                pairs.append((i, o, f[0], f[1], lo, hi, t, k))
        if pairs:                                                # the most any place with this turn can score: what agrees with one pair, each mouth's best
            lo, hi, own = np.array([p[4] for p in pairs]), np.array([p[5] for p in pairs]), np.array([p[0] for p in pairs])
            w = np.array([max(_worth(mouths, p), 0.0) for p in pairs])
            meets = np.where(((lo[:, None] <= hi[None] + 1e-9) & (hi[:, None] >= lo[None] - 1e-9)).all(-1), w, 0.0)
            tries.append((-sum(meets[:, own == i].max(1) for i in np.unique(own)).max(), len(tries), pairs, R))
    for most, _, pairs, R in sorted(tries, key=lambda t: t[:2]):                                 # the likeliest first, so that the rest is soon left
        if -most >= floor[0] - 0.2:
            out += _agree(pairs, mouths, R, pts, form, floor)
    return sorted(out, key=lambda p: -p[0])


def _lamp(m):
    """A light or an eye told by its name alone: every board has some that nobody is meant to see, so it says little of where the board sits."""
    return m.use == "look" and m.source is not None and m.source.kind == "code"


def _worth(mouths, pair):
    if _lamp(mouths[pair[0]]):
        return 0.05 * (1.2 - pair[2])
    return WEIGHT.get(mouths[pair[0]].use, 0.8) * (1.2 - pair[2])


def _agree(pairs, mouths, R, pts, form, floor, most=20000):
    """The best sets of pairs that agree, for one turn; `floor` holds the best score of any turn so far, and what cannot come near it is left."""
    by = {}
    for p in pairs:
        by.setdefault(p[0], []).append(p)
    can = lambda p: _worth(mouths, p)
    order, best, n = sorted(by, key=lambda i: (len(by[i]), i)), [], [0]
    stands = max(PROUD.get(m.use, STANDS) for m in mouths)
    rows = [p for i in order for p in sorted(by[i], key=can, reverse=True)]                      # by mouth, and each mouth's best first
    first = np.cumsum([0] + [len(by[i]) for i in order])
    planes = form.planes if pts is not None else None
    far = ((pts @ R.T) @ planes[0].T).max(0) - planes[1] if planes is not None else None       # how far the group stands out of each side of the form, unmoved
    L, H, W = np.array([p[4] for p in rows]), np.array([p[5] for p in rows]), np.array([max(can(p), 0.0) for p in rows])

    def go(at, lo, hi, took, score):
        n[0] += 1
        if n[0] > most or took and far is not None and (far + np.minimum(planes[0] * lo, planes[0] * hi).sum(1)).max() > stands:
            return                                                # wherever in its room it goes, it stands out of the form
        meets = ((L[first[at]:] <= hi + 1e-9) & (H[first[at]:] >= lo - 1e-9)).all(1)             # what may still go in from here
        if at < len(order) and score + np.maximum.reduceat(np.where(meets, W[first[at]:], 0.0), first[at:-1] - first[at]).sum() < floor[0] - 0.2:
            return
        if at == len(order):
            move = _aim(took, lo, hi) if took else None
            if took and (form.planes is None or pts is None or form.out(pts @ R.T + move) <= stands):
                best.append((score, {p[0]: (p[1], p[2], p[3]) for p in took}, R, move, np.maximum(hi - move, move - lo)))
                floor[0] = max(floor[0], score)
            return
        for j in np.flatnonzero(meets[:len(by[order[at]])]):
            p = rows[first[at] + j]
            if any(q[1] is p[1] and not _beside(q, p, mouths, R) for q in took):
                continue
            go(at + 1, np.maximum(lo, p[4]), np.minimum(hi, p[5]), took + [p], score + can(p))
        go(at + 1, lo, hi, took, score)
    go(0, np.full(3, -1e9), np.full(3, 1e9), [], 0.0)
    best.sort(key=lambda b: -b[0])
    return best if len(mouths) == 1 else best[:6]


def _aim(took, lo, hi):
    """The move that puts each mouth in the middle of its hole, the closest fits first, and flush with the face where nothing else says how deep."""
    out = np.zeros(3)
    for k in range(3):
        across = [(p[6][k], 1 / (0.1 + abs(p[3]).max())) for p in took if p[7] != k]
        v, w = np.array(across or [(p[6][k], 1.0) for p in took]).T
        out[k] = np.clip((v * w).sum() / w.sum(), lo[k], hi[k])
    return out


def _beside(a, b, mouths, R):
    """Whether two mouths can share a hole: they stand side by side in it."""
    fa, ca, qa = _turned(mouths[a[0]], R)
    _, cb, qb = _turned(mouths[b[0]], R)
    flat = [x for x in range(3) if x != "xyz".index(fa[1])]
    apart = np.abs((ca - cb)[flat]) - (np.ptp(qa, axis=0) + np.ptp(qb, axis=0)) / 2
    return bool(apart.max() > -0.05)


def match(parts, form, openings=None) -> dict:
    """Which part shows in which hole of a form: {"matched", "proposed", "idle", "ignored", "places"}.

    `parts` are `partrecord.Part`s; those with `on` move with that board. `form` is the form, or its `read_openings`.
    matched: {part, mouth, opening, sure, gap, why}; `sure` is False where another hole or another way round is as good.
    proposed: {part, mouth, outline, plugRoom, faces, why} of a mouth with no hole: for the person to accept, never cut here. `faces` are
    where it could go, one with its centre where the board's other mouths settle it.
    inside: the lights and sensors a board's file names that no hole lies in front of; every board has some.
    idle: holes nothing shows in. ignored: lettering, screw holes, slits and grooves, with why.
    places: {board: {turn, move, give}} of each group its mouths settle, `give` the mm each way it may still move."""
    holes = openings
    pieces = []
    if holes is None:
        if isinstance(form, (list, tuple)) and all(isinstance(o, Opening) for o in form):
            holes = list(form)
        else:
            pieces = _pieces(form)
            holes = read_openings(pieces)
    elif form is not None:
        pieces = _pieces(form)
    raw, made, gone, shape = list(holes), {}, set(), _Form(pieces)
    for o in raw:                                                # as they were read, whatever an earlier match made of them
        if o.row:
            o.kind, o.group = "grille", o.row
    groups = {}
    ids = {p.id for p in parts}
    for p in parts:                                              # a part on a board belongs to the board, in the board's own frame
        groups.setdefault(p.on if p.on in ids else p.id, []).extend((p, m) for m in (p.mouths or [None]))
    out = {"matched": [], "proposed": [], "idle": [], "ignored": [], "inside": [], "places": {}}

    def now():
        """(the form's holes, each grille as one; those a part may show in)."""
        holes = _as_one(raw, made)
        return holes, [o for o in holes if o.kind in SHOWS and not (o.kind == "recess" and any(q.within == o.id and q.kind == "screw" for q in holes))]
    many = {k: g for k, g in groups.items() if sum(m is not None for _, m in g) > 1}
    alone = {k: g for k, g in groups.items() if k not in many and any(m is not None for _, m in g)}
    for k, g in sorted(many.items(), key=lambda kv: -len(kv[1])):
        rows, was = _rows([m for _, m in g if m is not None], [o for o in raw if id(o) not in gone]), [(o, o.kind, o.group, o.why) for o in raw]
        while True:
            _opened(rows, raw)
            holes, free = now()
            free = [o for o in free if id(o) not in gone]
            left, got = list(free), {x: list(v) if isinstance(v, list) else dict(v) for x, v in out.items()}
            _board(k, g, left, holes, shape, got, [run for run, _ in rows])
            took = {id(r["opening"]) for r in got["matched"]}
            short = [run for run, need in rows if sum(id(o) in took for o in run) < need]
            if not short:
                break
            for o, *w in was:                                    # the board does not sit so after all: those holes stay one
                o.kind, o.group, o.why = w
            rows = [r for r in rows if not any(r[0] is q for q in short)]
        out, gone = got, gone | {id(o) for o in free} - {id(o) for o in left}
    took = {id(r["opening"]) for r in out["matched"]}
    _opened(_alike([next(m for _, m in g if m is not None) for g in alone.values()], [o for o in raw if id(o) not in took | gone]), raw)
    holes, free = now()
    _single(alone, [o for o in free if id(o) not in gone], shape, out)
    taken = {id(r["opening"]) for r in out["matched"]}
    _regroup([o for o in raw if o.row and o.group is None and id(o) not in taken], raw)
    holes, free = now()
    kids = {o.within for o in holes if id(o) in taken}
    out["idle"] = [o for o in free if id(o) not in taken and o.id not in kids]
    out["ignored"] = [{"opening": o, "why": o.why} for o in holes if id(o) not in taken and not any(o is f for f in free)]
    return out


def _alike(mouths, holes):
    """The runs of like holes that parts of their own, each with one mouth, go to one by one: no fewer parts that fit well than holes, since nothing
    but their number says which grille is theirs."""
    out, by = [], {}
    for o in holes:
        if o.group:
            by.setdefault(o.group, []).append(o)
    for run in (c for h in by.values() for c in _clusters(h)):
        one, n = replace(run[0], kind="opening"), 0
        for m in mouths if len(run) > 2 else ():
            fits = [f for face, _, q in (_turned(m, R) for R in _turns()) if face == one.face and m.use not in BLOWS and (f := _fit(m, q, one))]
            n += any(not _weak(*f) for f in fits)
        if n >= len(run):
            out.append((run, n))
    return out


def _row(p, m, o, gap, sure, why):
    return {"part": p.id, "mouth": m.id, "opening": o, "sure": sure, "gap": [round(float(g), 2) for g in gap], "why": why}


def _board(key, g, free, holes, shape, out, runs=()):
    rows = [(p, m) for p, m in g if m is not None]
    mouths = [m for _, m in rows]
    found = _places(g, mouths, free, shape)
    if not found:
        for p, m in rows:
            _unseen(p, m, out) if _lamp(m) else out["proposed"].append(_propose(p, m, shape, None, "no hole of the form fits it"))
        return
    score, took, R, move, give = found[0]
    # a lamp and a switch that happen on two holes place nothing while the board's sockets have none: a socket's own hole does, or half the board
    told = [i in took for i, m in enumerate(mouths) if not _lamp(m)]                            # and a light known by its name alone says nothing of it
    settled = any(told) and 2 * sum(told) >= len(told) or any(mouths[i].use in ("plug", "reach") and not _weak(c, gap) for i, (_, c, gap) in took.items())
    settled = settled or any(2 * len(got := {id(o) for o, _, _ in took.values()} & {id(o) for o in run}) >= len(run) and len(got) > 2 for run in runs)
    clear = lambda t: [_worth(mouths, (i, None, c)) for i, (_, c, _) in t.items() if not _lamp(mouths[i])]
    near = [f for f in found[1:] if sum(clear(f[1])) > sum(clear(took)) - 0.12 and len(clear(f[1])) >= len(clear(took))]
    others_of = {i: sorted({f[1][i][0].id for f in near if i in f[1] and f[1][i][0] is not o}) for i, (o, _, _) in took.items()}
    one_way = settled and not any(v for i, v in others_of.items() if not _lamp(mouths[i]))                           # the board sits one way
    for i, (p, m) in enumerate(rows):
        if i not in took:
            continue
        if _lamp(m) and not one_way:
            _unseen(p, m, out)
            continue
        (o, cost, gap), others = took[i], others_of[i]
        weak = len(took) == 1 and _weak(cost, gap)
        why = f"fits as well in {', '.join(others)}" if others else "only a loose fit, and nothing else of its board to check it by" if weak else \
            "most of its board's mouths find no hole with it there" if not settled else \
            f"with {len(took) - 1} more of the board's" if len(took) > 1 else "the only hole it fits"
        out["matched"].append(_row(p, m, o, gap, settled and not (others or weak), why))
    if one_way and all(r["sure"] for r in out["matched"] if any(r["part"] == p.id for p, _ in rows)):
        out["places"][key] = {"turn": R.astype(int).tolist(), "move": move.round(3).tolist(), "give": give.round(3).tolist()}
        known = (R, move, give)
    else:
        known = None
    for i, (p, m) in enumerate(rows):
        if i in took:
            continue
        if _lamp(m):
            o = _round_an_eye(m, known, free, took) if known and m.source.value == "eye" else None
            if o is None:
                _unseen(p, m, out)
            else:
                out["matched"].append(_row(p, m, o, (np.array(o.size) - np.ptp(_turned(m, R)[2], axis=0)) / 2, True, "the hole is round its middle, where the board's other mouths put it"))
                took[i] = (o, 0.0, (0.0, 0.0))
            continue
        o = _stands_in(m, known, free) if known else None        # one hole for two of the board's: read by where it lies, not by its size
        if o is not None:
            gap = (np.array(o.size) - np.ptp(_turned(m, R)[2], axis=0)) / 2
            out["matched"].append(_row(p, m, o, gap, True, "stands in a hole wider than itself, where the board's other mouths put it"))
            took[i] = (o, 0.0, gap)
            continue
        o = _stands_in(m, known, holes, ("gap", "groove", "passage", "slit")) if known else None
        if o is not None:
            gap = (np.array(o.size) - np.ptp(_turned(m, R)[2], axis=0)) / 2
            out["matched"].append(_row(p, m, o, gap, False, f"it comes to lie there, and what is there may not be a hole of its own: {o.why}"))
            continue
        out["proposed"].append(_propose(p, m, shape, known, "the form has no hole where it comes to lie" if known else "no hole of the form fits it"))
    gone = {id(took[i][0]) for i in took if mouths[i].use in ("plug", "reach")}
    free[:] = [o for o in free if id(o) not in gone]


def _unseen(p, m, out):
    out["inside"].append({"part": p.id, "mouth": m.id, "why": "a light or a sensor on the board with no hole that is certainly its own"})


def _round_an_eye(m, known, free, took):
    """The hole round the middle of a sensor that looks out: its lens is wider than what is drawn of it on the board, so size says nothing."""
    R, move, give = known
    face, c, _ = _turned(m, R)
    k = "xyz".index(face[1])
    used = {id(t[0]) for t in took.values()}
    for o in free:
        off = np.abs(c + move - o.centre)
        if o.face == face and o.kind == "opening" and id(o) not in used and np.delete(off, k).max() <= OFF and off[k] <= SHINES:
            return o
    return None


def _stands_in(m, known, free, kinds=("opening", "open side")):
    """The hole a mouth lies in when its board is where the others put it: nine tenths of it inside, give or take what the place may still move."""
    from shapely.geometry import Polygon
    R, move, give = known
    face, c, q = _turned(m, R)
    k = "xyz".index(face[1])
    flat = [x for x in range(3) if x != k]
    here = Polygon(q + (c + move)[flat])
    for o in free:
        if o.face == face and o.kind in kinds and -DEEP <= (c + move - o.centre)[k] * _axis(face)[k] <= PROUD.get(m.use, STANDS):
            hole = Polygon(np.asarray(o.outline) + np.array(o.centre)[flat]).buffer(min(float(give[flat].max()), 0.6))
            if here.intersection(hole).area > 0.9 * here.area:
                return o
    return None


def _single(alone, free, shape, out):
    """Parts with one mouth, all at once: each hole to one part, the least cost over all."""
    from scipy.optimize import linear_sum_assignment
    used = {id(r["opening"]) for r in out["matched"]}
    left = [o for o in free if id(o) not in used]
    rows = [(k, g, *next((p, m) for p, m in g if m is not None)) for k, g in alone.items()]
    for _, _, p, m in rows:
        if _lamp(m):
            _unseen(p, m, out)
    rows = [r for r in rows if not _lamp(r[3])]
    if not rows:
        return
    best = [[None] * len(left) for _ in rows]
    for i, (_, g, _, m) in enumerate(rows):
        for _, took, R, move, give in _places(g, [m], left, shape):
            o, cost, gap = took[0]
            j = next(j for j, q in enumerate(left) if q is o)
            if best[i][j] is None or cost < best[i][j][0] - 1e-9:
                best[i][j] = (cost, gap, R, move, give)
    C = np.array([[2.0 if b is None else b[0] for b in r] + [1.3] * len(rows) for r in best])        # 1.3: better none than that
    pick = dict(zip(*linear_sum_assignment(C)))
    alike = lambda a, b: a.use == b.use and np.allclose(np.sort(np.ptp(a.outline, axis=0)), np.sort(np.ptp(b.outline, axis=0)), atol=0.1)
    for i, (key, g, p, m) in enumerate(rows):
        j = pick[i]
        if j >= len(left) or best[i][j] is None:
            out["proposed"].append(_propose(p, m, shape, None, "no hole of the form fits it" if all(b is None for b in best[i]) else "the holes it fits have a better part"))
            continue
        cost, gap, R, move, give = best[i][j]
        rival = [q for q in range(len(left)) if q != j and best[i][q] is not None and best[i][q][0] < cost + 0.12]
        same = [q for q in rival if any(pick[r] == q and alike(m, rows[r][3]) for r in range(len(rows)) if r != i)]
        rival = [left[q].id for q in rival if q not in same]
        why = f"fits as well in {', '.join(rival)}" if rival else "only a loose fit, and nothing else of its board to check it by" if _weak(cost, gap) else \
            f"the same part fits {', '.join(left[q].id for q in same)}: either way round" if same else "the hole it fits best"
        out["matched"].append(_row(p, m, left[j], gap, not rival and not _weak(cost, gap), why))
        if not rival and not _weak(cost, gap) and not same:
            out["places"][key] = {"turn": R.astype(int).tolist(), "move": move.round(3).tolist(), "give": give.round(3).tolist()}


def _propose(p, m, shape, known, why):
    """A mouth with no hole, for the person to accept: its outline and the faces it could go on."""
    room = None
    if m.connector and connector_key(m.connector):
        got = plug_room(m.connector)
        room = {"outline": got[0], "from": got[1].ref} if got else None
    row = {"part": p.id, "mouth": m.id, "outline": np.asarray(m.outline, float).tolist(), "plugRoom": room, "faces": [], "why": why}
    if known is not None:
        R, move, give = known
        face, c, q = _turned(m, R)
        k = "xyz".index(face[1])
        c = c + move
        if shape.planes is not None:                             # out along the face to the hull's own surface there
            n, d = shape.planes
            s = _axis(face)
            up = n @ s > 1e-6
            c = c + s * float(((d - n @ c)[up] / (n @ s)[up]).min())
        row["outline"] = q.tolist()
        row["faces"] = [{"face": face, "centre": c.round(3).tolist(), "give": [round(float(give[x]), 2) for x in range(3) if x != k], "why": "where the board's other mouths put it"}]
        return row
    size = np.sort(np.ptp(np.asarray(m.outline, float), axis=0))
    for face in FACES:
        k = "xyz".index(face[1])
        if shape.planes is None:
            row["faces"].append({"face": face, "why": "nothing is known of the form's size"})
            continue
        side = np.delete(np.ptp(shape.bounds, axis=0), k)
        if (np.sort(side) > size + 2.0).all():                   # a millimetre of wall each side of it, the least any print makes
            row["faces"].append({"face": face, "room": side.round(1).tolist(), "why": "big enough; nothing says which face"})
    return row
