"""
Where the parts inside go: component placement inside a fixed exterior.

A designer draws the outside of a product and lists what has to go in it: a
battery, a board with its connector, a haptic motor, a speaker. Where each
one sits is engineering, not styling, and it is the first thing an agent has
to decide before anything inside can be designed. `place` decides it.

Each component (or a group: a board with the connector fitted to it, which
move as one) is tried in every allowed orientation (90-degree turns: all 24,
the four about one axis, or none) at every position on a grid through the
cavity. The cavity is the exterior less its skin, plus any opening a part
may reach into (a connector's mouth in its port). For one orientation every
position is checked at once: the blocked cells (the skin, fixed geometry,
the parts already placed, each grown by the margin) cross-correlated with
the part's own cells by FFT give, per position, how many cells overlap;
zero is a fit. Among the fits the rules pick:

- `against`: push it to that side of the cavity (a battery on the floor);
- `alignTo`: a face of it (or of a part on it) out through an opening, on
  the opening's axis, as far out as it goes (a USB-C receptacle in its
  port, set back by `recess`);
- `under`: a face of it on a line, as close to the skin as `gap` allows (a
  switch under the spot a finger presses);
- `near`: close to other components (short wires, a motor near the hand);
- no rule: where the interior has least to carry (interiorlayout.py): on or
  near the skin that holds it, in the middle of the room it has across
  that, the product's centre of mass by its middle;
- the whole layout's centre of mass toward a target, or low along an axis
  (`placement.centerOfMass`).

A part no quarter turn fits is tried at the turns the form gives
(formturns.py): flat to its own large faces, along its cavity, and a little
off those on exact distances.

Groups go in one at a time, the most constrained first, as a small beam
search (the best few layouts kept at each step), so an early greedy choice
that boxes a later part in can be undone. Every position found on the grid
is then pushed the rest of the way along its rule, and checked with exact
distances on dense samples of the part: the clearance reported is measured,
not the grid's. A part with less play than a cell has no zero on the grid:
there the grid proposes and exact distances decide (`_ease`), and a refusal
says what is short, against what, and by how much. A part short of a little
room that those already in have to spare is let in by moving them all together
(`_ease_all`). When some part still finds no place, all of them are fitted at
once (`jointfit.layouts`), and what that finds is held to the same clearances,
ways in, openings and `against` and `near` as any layout. Where it finds none,
or cables, heat or a centre of mass have a say, the parts are put in again
(`_search_again`), at most `tries` times: snug, each where it leaves the room
there is in one piece (`Costs.open`), and with what found no place earlier.
What all went in the first way is never searched again. Checked on the drawn
layouts of evals/packing.py. The best layouts are then settled between the solids: each
part, with all the others in, slid along the axes no rule holds to where
those costs are least (parts go in one at a time, so the first ones were
placed before what they share the room with).

A rule that lines a part up with an opening or a press point outranks the
others: `against` used to push a board sideways off the window its LED looks
out of (a remote's sat 1.1 mm off it). The clearance each part keeps comes
from the process and the part (interiorfits.side_gap) unless the brief
gives one, and a pouch cell's swelling is reserved.

Nothing here changes the exterior. A part that fits nowhere is reported
with the closest it came, which is the designer's (or the agent's) to
resolve: a smaller part, a different orientation, or a change to the
exterior. Group alignment checked on the board and socket in tests/test_enclosure.py.
"""
from __future__ import annotations

import itertools
import time
from itertools import chain

import numpy as np

__all__ = ["place", "rotations", "component_mesh"]

_AX = {"x": 0, "y": 1, "z": 2}


# mm an aligned part keeps off its own opening's walls (alignTo): the
# opening is drawn for it, so the margin parts keep off everything else
# does not apply there
_OPENING_FIT = 0.05
# mm of layout cost per mm between parts that asked to be `near` each other
_NEAR = 0.2
# a mm between a part and an opening it is said to come out of outweighs any seat or balance: that is what was asked, those are taste
_AT_HOLE = 10.0


def _axis_vec(side) -> np.ndarray:
    if isinstance(side, str):
        s = side.strip().lower()
        sg = -1.0 if s.startswith("-") else 1.0
        d = np.zeros(3)
        d[_AX[s.lstrip("+-")]] = sg
        return d
    d = np.asarray(side, float)
    return d / np.linalg.norm(d)


def _axis_name(d) -> str:
    k = int(np.argmax(np.abs(d)))
    return ("+" if d[k] > 0 else "-") + "xyz"[k]


def _all24() -> list:
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            for i in range(3):
                R[i, perm[i]] = signs[i]
            if np.linalg.det(R) > 0:
                out.append(R)
    # identity first: an unturned part wins ties
    out.sort(key=lambda R: -np.trace(R))
    return out


_R24 = _all24()


def rotations(spec) -> list:
    """The orientations a component may take: 'any' (all 24 quarter turns),
    an axis ('z': the four turns about it), 'none' (as drawn), or a list of
    3x3 matrices."""
    if spec is None or spec is False or spec == "none":
        return [np.eye(3)]
    if spec is True or spec == "any":
        return list(_R24)
    if isinstance(spec, str) and spec.lstrip("+-") in _AX:
        a = _AX[spec.lstrip("+-")]
        return [R for R in _R24 if abs(R[a, a] - 1.0) < 1e-9]
    if isinstance(spec, list):
        return [np.asarray(R, float) for R in spec]
    raise ValueError(f"rotate is 'any', 'none', an axis ('x', 'y', 'z') or a list of matrices, got {spec!r}")


def _form_turns(g, spec, orientations, exterior, cavity, op_shapes, h) -> tuple:
    """(turns the form's faces give beyond the quarter turns in `orientations`, those its cavity gives, the axes the
    part may be turned a little about or None): formturns.turns, or about one line only where the brief or a rule
    holds the part on one."""
    from . import formturns as F
    tried, m = [R for _, R, _ in orientations], getattr(exterior, "mesh", None)
    # what looks out of an opening with no line of its own would be turned away from it
    if g.through or not (spec is True or isinstance(spec, str) and spec != "none"):
        return [], [], None
    solids = [g.meshes[x] for x in g.members]
    line = next((lr for _, _, lr in orientations if lr is not None), None)
    one = _AX.get(spec.lstrip("+-")) if isinstance(spec, str) else None
    if line is None and one is None:
        return (*F.turns(m, cavity, g.verts, solids, h, tried), np.eye(3))
    axis = np.eye(3)[one] if one is not None else line["axis"]
    if line is not None and abs(axis @ line["axis"]) < 1.0 - 1e-6:
        return [], [], None
    # a socket is square to its own opening's walls first, and to the form only in a round one
    o = getattr(op_shapes[line["opening"]]["shape"], "mesh", None) if line is not None and line["kind"] == "alignTo" else None
    dirs = F.walls(o, axis, h) if o is not None else []
    if not dirs:
        dirs = [f for f in F.flats(m, 0.5 * h) if f[0] >= F.rest(g.verts)] if m is not None else []
    return F.about(axis, dirs, g.verts, solids, h, tried), [], axis[None] if line is None else None


def component_mesh(c: dict, base_dir=None):
    """A component's geometry as a closed trimesh, in its own (kit)
    coordinates: a mesh path, a shape dict, or `size` (a box centred on the
    origin)."""
    import trimesh

    from .shapes import shape_from_spec, trimesh_from_manifold
    if c.get("size") is not None:
        s = np.asarray(c["size"], float)
        m = trimesh.creation.box(extents=s)
        if c.get("center") is not None:
            m.apply_translation(np.asarray(c["center"], float))
        return m
    spec = c["shape"]
    if isinstance(spec, str):
        spec = {"type": "mesh", "path": spec}
    sh = shape_from_spec(spec, base_dir)
    if hasattr(sh, "mesh"):
        return sh.mesh.copy()
    return trimesh_from_manifold(sh.to_manifold())


class _Grid:
    """Cell centres through the exterior's bounds, at pitch h."""

    def __init__(self, lo, hi, h):
        self.h = float(h)
        self.lo = np.asarray(lo, float) - 2 * h
        n = np.ceil((np.asarray(hi, float) + 2 * h - self.lo) / h).astype(int)
        self.n = tuple(int(v) for v in n)
        self.axes = [self.lo[i] + (np.arange(self.n[i]) + 0.5) * h for i in range(3)]

    def points(self):
        return np.stack(np.meshgrid(*self.axes, indexing="ij"), -1).reshape(-1, 3)


def _face_point(verts: np.ndarray, normal: np.ndarray, depth: float = 0.3) -> np.ndarray:
    """The centre of a part's face that looks along `normal` (in the same
    frame as verts): the centre of what stands within `depth` mm of its
    front, on the front plane. A connector's front is its mating face (a
    USB-C socket's stadium shell): its solder tabs and legs, behind it and
    off to one side on many sockets, no longer pull it off its port the
    way the whole bounding box's centre did."""
    k = int(np.argmax(np.abs(normal)))
    x = verts[:, k] * (1.0 if normal[k] > 0 else -1.0)
    front = verts[x >= x.max() - depth]
    if len(front) < 3:
        front = verts
    lo, hi = front.min(axis=0), front.max(axis=0)
    c = 0.5 * (lo + hi)
    c[k] = verts[:, k].max() if normal[k] > 0 else verts[:, k].min()
    return c


def _dense(mesh, step: float, cap: int = 6000) -> np.ndarray:
    """Points standing for a part: surface samples plus the vertices."""
    import trimesh
    n = int(min(cap, max(400, mesh.area / max(step, 0.05) ** 2)))
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=0)
    return np.vstack([np.asarray(pts), np.asarray(mesh.vertices)])


class _Overlap:
    """How much of `field` (a value per grid cell) a part's cells cover, at every place the part has in the grid.

    One transform of the field serves every turn. A part that stays inside the grid never wraps round it, so the
    transforms are the grid's own size and not the grid's plus the part's."""

    def __init__(self, field):
        from scipy.fft import next_fast_len
        self.field, self.n, self.hat = field, np.asarray(field.shape), None
        self.size = [next_fast_len(int(v), real=True) for v in field.shape]

    def of(self, cells):
        from scipy.fft import irfftn, rfftn
        if self.hat is None:
            self.hat, self.field = rfftn(self.field.astype(np.float64), self.size), None
        c = irfftn(self.hat * np.conj(rfftn(cells.astype(np.float64), self.size)), self.size, overwrite_x=True)
        return c[tuple(slice(v) for v in self.n - cells.shape + 1)]


# what a brief may say of a part without giving it a front and a back: what it is, and rules in the product's own axes (`face`
# of alignTo and under is the part's: line_rule turns it, and `same` compares where it lands). Anything not named here, a
# cable's port, a board's antenna or screw holes or a field added later, may lie in the part's own frame
_NO_FRONT = {"id", "shape", "size", "center", "mass", "watts", "maxTemp", "conductivity", "place", "rotate", "against", "near",
             "through", "margin", "installedOn", "kind", "tolerance", "growth", "external", "tilt", "pathTolerance",
             "alignTo", "alignTo.opening", "alignTo.face", "alignTo.recess", "under", "under.at", "under.direction", "under.face",
             "under.gap", "held", "held.by", "held.note", "mount", "mount.type", "mount.side", "mount.thickness"}


def _has_front(c: dict) -> bool:
    """Whether a part's brief says, or may say, something in the part's own frame."""
    said = set(c) | {f"{k}.{q}" for k, v in c.items() if isinstance(v, dict) and k != "shape" for q in v}
    m = c.get("mount")
    return bool(said - _NO_FRONT) or (m.get("type") if isinstance(m, dict) else m) not in (None, True, False, "ribs", "cradle")


class _Group:
    def __init__(self, gid, members, meshes, masses, rules, rot, margin):
        self.id = gid
        self.members = members                 # ids, root first
        self.meshes = meshes                   # id -> trimesh, kit frame
        V = np.vstack([np.asarray(meshes[m].vertices) for m in members])
        root = np.asarray(meshes[members[0]].vertices)
        self.pivot = 0.5 * (root.min(axis=0) + root.max(axis=0))
        self.verts = V - self.pivot            # pivot frame
        self.masses = masses
        w = np.array([max(masses.get(m) or 0.0, 1e-9) for m in members])
        cs = np.array([np.asarray(meshes[m].bounds).mean(axis=0) for m in members])
        self.com = (w[:, None] * cs).sum(axis=0) / w.sum() - self.pivot
        self.mass = float(sum(masses.get(m) or 0.0 for m in members))
        self.rules = rules                     # list of (member id, rule dict)
        self.rots = rot
        self.margin = margin
        self.through = sorted({o for _, c in rules for o in c.get("through") or []})   # openings it stands out of
        self.more = None                       # mm of clearance over `margin` along each kit axis, or None
        self.swellAsked = None                 # mm of room to swell it could not have in full
        self.fine = None                       # mm: room under this is read off the exterior's faces
        self.rim = None                        # a _Rim when it needs the room of an opening's bead
        self.swell = None                      # (kit axis, mm, the way it is held) or None
        self.volume = float(sum(abs(meshes[m].volume) for m in members))
        self.posts = None                      # the room its screws need beside it, (R, t) -> [(from, to, radius)], or None
        self._shapes = None
        self._same = {}

    def same(self, a, b) -> bool:
        """Whether the turns a and b, each (R, its line rule), are one: every solid in the same place on exact distances, to
        the micron a clearance is read to (`_refine`), at the points it is read at (`_dense`) and the middle of each edge; the
        same room kept round it and the same point on its line; and nothing said of a part in its own frame."""
        (R, lr), (S, ls) = a, b
        if any(_has_front(c) for _, c in self.rules):
            return False
        if (lr is None) != (ls is None) or lr is not None and (
                any(lr[k] != ls[k] for k in ("member", "kind")) or np.abs(lr["fp"] - ls["fp"]).max() > 1e-3):
            return False
        Q = np.asarray(S).T @ np.asarray(R)
        key = tuple(np.round(Q, 9).ravel() + 0.0)
        if key not in self._same:
            self._same[key] = all(self._onto(sh, Q) for sh in self.shapes())
        A, B = np.array(self.kept(R)), np.array(self.kept(S))
        off = np.abs(A[:, None] - B[None]).max(axis=2)
        return self._same[key] and max(off.min(axis=0).max(), off.min(axis=1).max()) <= 1e-3

    def once(self, orientations) -> list:
        """The turns less those that are one with a turn before them (`same`)."""
        out = []
        for x in orientations:
            if not any(self.same(x[1:], y[1:]) for y in out):
                out.append(x)
        return out

    @staticmethod
    def _onto(sh, Q) -> bool:
        """Whether the solid turned by Q lies on itself, each way round."""
        V = np.asarray(sh.mesh.vertices)
        if any(np.abs(f(V @ Q.T) - f(V)).max() > 1e-3 for f in (lambda v: v.min(axis=0), lambda v: v.max(axis=0))):
            return False
        p = np.vstack([_dense(sh.mesh, 0.6), V[sh.mesh.edges_unique].mean(axis=1)])
        return all(np.abs(sh.exact_sdf(q @ T)).max() <= 1e-3
                   for q in (p[::max(len(p) // 200, 1)], p) for T in (Q.T, Q))

    def shapes(self):
        if self._shapes is None:
            out = []
            for m in self.members:
                mm = self.meshes[m].copy()
                mm.apply_translation(-self.pivot)
                sh = _body(mm)
                sh._GRID_CELLS = 160
                out.append(sh)
            self._shapes = out
        return self._shapes

    def sdf(self, R, t, p):
        """Signed distance to the group placed by (R, t), at world points p."""
        q = (np.asarray(p, float) - t) @ R          # R^T (p - t), row-wise
        out = None
        for sh in self.shapes():
            d = sh.sdf(q)
            out = d if out is None else np.minimum(out, d)
        return out

    def swollen(self, R):
        """The shifts whose copies cover the group with its cell grown: away
        from the side it is held on, or half each way."""
        if self.swell is None:
            return [np.zeros(3)]
        k, s, held = self.swell
        u = np.asarray(R)[:, k]
        if held is not None and abs(u @ held) > 0.9:
            return [np.zeros(3), -s * np.asarray(held)]
        return [0.5 * s * u, -0.5 * s * u]

    def kept(self, R):
        """The shifts whose copies cover the room kept for the group: its cell
        grown, and on the axes that need more clearance than `margin`, more."""
        out = self.swollen(R)
        if self.more is not None:
            U = np.asarray(R)
            out = out + [sg * m * U[:, a] for a, m in enumerate(self.more) if m > 0 for sg in (1.0, -1.0)]
        return out

    def room_sdf(self, R, t, p):
        """sdf, with the room kept for it."""
        return np.minimum.reduce([self.sdf(R, t + s, p) for s in self.kept(R)])

    def held_sdf(self, R, t, p):
        """room_sdf, and the room its screws need: what every other part keeps off."""
        d = self.room_sdf(R, t, p)
        return d if self.posts is None else np.minimum(d, _posts_sdf(self.posts(R, t), p))

    def member_verts(self, m):
        return np.asarray(self.meshes[m].vertices) - self.pivot


def place(exterior, components: list, *, skin: float = 1.0, openings=None, fixed=None, rules: dict | None = None,
          base_dir=None, pitch: float | None = None, beam: int = 3, margin: float | None = None,
          on_progress=None, access=None, judge=None, material=None, process=None, seats="worst",
          tries: int = 6, screws=None) -> dict:
    """Place components inside an exterior. See the module docstring.

    exterior: a Shape (closed). components: [{id, shape | size, mass?,
    installedOn?, place ('auto' | 'given'), rotate, against, alignTo:
    {opening, face, recess}, under: {at, direction, face, gap}, near: [ids],
    margin}]. openings: [{id?, shape (Shape), inward?, depth?}]. fixed:
    [(id, Shape)] the designer's own internal geometry. rules:
    {centerOfMass: {target | low, weight}}. access: optional callable
    (group id, sdf, bounds, placed {id: (sdf, bounds)}) -> bool, asked of
    each position kept: whether the part can still get there (enclosure
    passes its assembly-path search), so a layout no one can assemble is
    dropped while there are others. It may answer with the way itself (as a
    keep-out's insertFrom, the part leaving) and carry `straight` (group id,
    points, sdf, bounds, placed, direction, mm of room to keep) -> bool:
    then a part that slides sideways on its way in is settled where it goes
    straight in too, and the better kept (`_straighten`). judge: optional callable ({transforms:
    {component id: (R, T)}, new: [ids just placed], room, origin, pitch})
    -> extra cost, or None to refuse the position: what joins the parts
    (wires.placement_judge lays each cable between the parts placed so far,
    so a layout that cannot be wired is dropped, and a shorter, easier
    harness is preferred). rules.heat: see `_heat_cost`. margin: mm every
    part keeps, or None: from `material`, `process` and each part's size,
    for `seats` that fit at the "worst" sizes or by "rss" (interiorfits.side_gap).
    tries: how many more times the parts are put in, in other orders and each
    against what is in already, when the first time leaves some out. screws:
    {board id: what its screws need beside it at a place (shells.screw_ways)},
    and the mm a part keeps off that: no other part is put there.

    Returns {placements: {id: {rotation, translation, matrix, ...}},
    groups, layout cost, clearance per component, blocked, found (which of
    its tries has the best layout), seconds}. The
    matrix maps a component's own (kit) coordinates into the product's."""
    from .interiorfits import side_gap
    from .interiorlayout import Costs, _runs, swelling
    from .shapes import Cylinder

    t0 = time.time()
    rules = rules or {}
    openings = list(openings or [])
    fixed = list(fixed or [])
    byid = {}
    for i, c in enumerate(components):
        cid = c.get("id") or f"component-{i}"
        if cid in byid:
            raise ValueError(f"duplicate component id {cid!r}")
        byid[cid] = {**c, "id": cid}
    meshes = {cid: component_mesh(c, base_dir) for cid, c in byid.items()}
    masses = {cid: float(c.get("mass") or 0.0) for cid, c in byid.items()}
    kids = {}
    for cid, c in byid.items():
        p = c.get("installedOn")
        if p:
            if p not in byid:
                raise ValueError(f"component {cid!r} is installedOn {p!r}, which is not a component")
            kids.setdefault(p, []).append(cid)

    def members(cid):
        out = [cid]
        for k in kids.get(cid, []):
            out += members(k)
        return out

    def is_auto(c, mem):
        v = c.get("place")
        if v is not None:
            return v == "auto"
        # A socket's port locates the board too. A child's size alone
        # describes geometry and must not move an as-drawn assembly.
        return c.get("size") is not None or c.get("rotate") is not None or any(
            byid[m].get(k) is not None for m in mem for k in ("against", "alignTo", "under", "near"))

    lo, hi = exterior.bounds()
    ext_len = np.asarray(hi) - np.asarray(lo)
    if pitch is None:
        pitch = float(np.clip((np.prod(ext_len) / 1.2e6) ** (1 / 3), 0.3, 2.0))
    glo, ghi = np.array(lo, float), np.array(hi, float)
    for cid, c in byid.items():
        # a part that stands out of an opening may reach past the exterior there
        for o in openings:
            if o.get("id") in (c.get("through") or []):
                olo, ohi = (np.asarray(v, float) for v in o["shape"].bounds())
                a = -_axis_vec(o["inward"]) if o.get("inward") else _snap(0.5 * (olo + ohi) - 0.5 * (glo + ghi))
                far = float(max(np.ptp(np.asarray(meshes[m].bounds), axis=0).max() for m in meshes))
                glo, ghi = np.minimum(glo, lo + far * np.minimum(a, 0)), np.maximum(ghi, hi + far * np.maximum(a, 0))
    G = _Grid(glo, ghi, pitch)
    P = G.points()
    if on_progress:
        on_progress({"stage": "placement", "message": f"cavity grid {G.n} at {pitch:.2f} mm"})
    e = exterior.sdf(P)
    cav = e + float(skin)                                 # < 0 inside the cavity
    op_shapes = {}
    for j, o in enumerate(openings):
        oid = o.get("id") or f"opening-{j}"
        op_shapes[oid] = o
    # room: distance to the nearest thing a part must keep off (approximate
    # where an opening joins, exact enough for the grid search; the final
    # check is exact)
    room_base = -cav
    cav_c0 = P[cav < 0].mean(axis=0) if (cav < 0).any() else 0.5 * (np.asarray(lo) + np.asarray(hi))
    for o in op_shapes.values():
        # the room runs on past the skin behind the mouth, so a part near it
        # is not held off the mouth's own end as if it were a wall
        o.setdefault("reach", float(skin) + 1.0)
        _mouth(o, exterior, cav_c0)
        # an opening is room: a part may reach into it (a cap into its
        # hole, a battery down onto its door), short of the exterior
        room_base = np.maximum(room_base, _opening_room(o, P, e, 0.3))
    obst = np.full(len(P), np.inf)
    for _, sh in fixed:
        obst = np.minimum(obst, sh.sdf(P))
    room_base = np.minimum(room_base, obst)
    room_base = room_base.reshape(G.n)

    def opening_room(oid, recess):
        """Room inside an opening, up to `recess` short of the exterior."""
        return _opening_room(op_shapes[oid], P, e, recess).reshape(G.n)

    # the groups: roots of installedOn chains
    groups = []
    given = []
    needs = {}
    for cid, c in byid.items():
        if c.get("installedOn"):
            continue
        mem = members(cid)
        rl = [(m, byid[m]) for m in mem]
        if not is_auto(c, mem):
            given.append(cid)
            continue
        rot = rotations(c.get("rotate", "any"))
        sides = None
        if c.get("margin") is not None:
            needs[cid] = (float(c["margin"]), f"{cid}.margin in the brief")
        elif margin is not None:
            needs[cid] = (float(margin), "placement.margin in the brief")
        else:
            tol = max((byid[m]["tolerance"] for m in mem if byid[m].get("tolerance") is not None), default=None)
            sides, src = side_gap({**c, **({"tolerance": tol} if tol is not None else {})},
                                  np.ptp(np.asarray(meshes[cid].bounds), axis=0), material, process, goal=seats)
            needs[cid] = (max(sides), src)
        g = _Group(cid, mem, meshes, masses, rl, rot, needs[cid][0])
        if sides is not None and max(sides) - min(sides) > 0.02 and not any(
                rc.get(rr) is not None for _, rc in rl for rr in ("alignTo", "under")):
            # a pouch cell's length varies more than its thickness: the least
            # all round, and the rest along the axes that need it (a part on
            # a line keeps the most all round: a shift would take it off its line)
            g.margin = min(sides)
            g.more = np.asarray(sides) - g.margin
            needs[cid] = (g.margin, src, [round(v, 3) for v in sides])
        sw = swelling(c, np.ptp(np.asarray(meshes[cid].bounds), axis=0))
        if sw is not None:
            g.swell = (*sw, _axis_vec(c["against"]) if c.get("against") is not None else None)
        groups.append(g)
    # given parts are obstacles as drawn
    occ0 = np.full(len(P), np.inf)
    given_shapes = {}
    for cid in given:
        for m in members(cid):
            sh = _body(meshes[m])
            given_shapes[m] = sh
            occ0 = np.minimum(occ0, sh.sdf(P))
    occ0 = occ0.reshape(G.n)
    for cid, ways in (screws[0] if screws else {}).items():
        pad = max(screws[1] - min((x.margin for x in groups if x.id != cid), default=0.0), 0.0)
        if cid in given:
            own = [given_shapes[m] for m in members(cid)]
            for a, b, r in _free_posts(ways(np.eye(3), np.zeros(3)), lambda q, own=own: np.min([sh.sdf(q) for sh in own], axis=0),
                                       [sh for m, sh in given_shapes.items() if m not in members(cid)], pad):
                fixed.append((f"way of a screw through {cid}", Cylinder(a, b, r)))
                occ0 = np.minimum(occ0, fixed[-1][1].sdf(P).reshape(G.n))
        for g in groups:
            if g.id == cid:
                g.posts = _posts_of(g, ways, list(given_shapes.values()), pad)
    cav_centre = P[cav < 0].mean(axis=0) if (cav < 0).any() else 0.5 * (np.asarray(lo) + np.asarray(hi))

    # most constrained first: line rules, then against, then by volume
    def rank(g):
        r = [rr for _, c in g.rules for rr in ("alignTo", "under") if c.get(rr) is not None]
        a = any(c.get("against") is not None for _, c in g.rules)
        return (-len(r), -int(a), -g.volume)

    groups.sort(key=rank)
    # near targets placed before the parts that want to be near them
    order = []
    pending = list(groups)
    while pending:
        for g in pending:
            wants = {n for _, c in g.rules for n in (c.get("near") or [])}
            roots = {_root(n, byid) for n in wants}
            if not (roots & {x.id for x in pending if x is not g}):
                order.append(g)
                pending.remove(g)
                break
        else:
            order.append(pending.pop(0))

    com_rule = rules.get("centerOfMass") or {}
    w_com = float(com_rule.get("weight", 1.0)) if com_rule else 0.0
    # a pull to the middle of the cavity only when asked for: evenness and the
    # centre of mass (Costs) place what no rule does
    w_center = float(rules.get("centreWeight", rules.get("centerWeight", 0.0)))
    gm = {m: masses[m] for r in given for m in members(r)}
    gmass = sum(gm.values())
    gcom = sum(gm[m] * np.asarray(meshes[m].bounds).mean(axis=0) for m in gm) / gmass if gmass > 0 else None
    costs = Costs(exterior, skin, groups, gmass, gcom, cav_centre, spin=not com_rule)
    wall_runs = _runs(room_base <= 0, G.h)
    heat = rules.get("heat")
    if heat is None or heat is True:
        heat = {} if any(c.get("watts") for c in byid.values()) else None
    elif heat is False:
        heat = None
    if heat is not None:
        heat = {"weight": 30.0, "ambient": 25.0, "conductivity": 0.1, **heat}
        heat["up"] = _axis_vec(heat["up"]) if heat.get("up") is not None else None

    quick = getattr(judge, "quick", None)

    def line_rule(g, R):
        """(member, face point in the pivot frame rotated, axis, line point,
        tolerance) or None, and why R is excluded if it is."""
        for m, c in g.rules:
            if c.get("alignTo") is not None:
                a = c["alignTo"]
                oid = a.get("opening")
                if oid not in op_shapes:
                    raise ValueError(f"{m}.alignTo.opening {oid!r} is not an opening ({list(op_shapes)})")
                o = op_shapes[oid]
                olo, ohi = o["shape"].bounds()
                oc = 0.5 * (np.asarray(olo) + np.asarray(ohi))
                out = -_axis_vec(o["inward"]) if o.get("inward") else _snap(oc - cav_centre)
                face = _axis_vec(a.get("face", "+x"))
                if np.linalg.norm(R @ face - out) > 1e-6:
                    return None, (f"{m}.alignTo: no allowed rotation of {g.id} points face "
                                  f"{_axis_name(face)} out of opening {oid}")
                fp = R @ _face_point(g.member_verts(m), face)
                return {"member": m, "kind": "alignTo", "fp": fp, "axis": out, "p0": oc, "opening": oid,
                        "recess": float(a.get("recess", 0.3)),
                        "fit": min(_OPENING_FIT, float(c["margin"])) if c.get("margin") is not None else _OPENING_FIT}, None
            if c.get("under") is not None:
                u = c["under"]
                d = _axis_vec(u.get("direction", "-z"))
                face = _axis_vec(u.get("face", _axis_name(-d)))
                if np.linalg.norm(R @ face + d) > 1e-6:
                    return None, (f"{m}.under: no allowed rotation of {g.id} points face "
                                  f"{_axis_name(face)} toward {_axis_name(-d)}")
                fp = R @ _face_point(g.member_verts(m), face)
                return {"member": m, "kind": "under", "fp": fp, "axis": -d, "p0": np.asarray(u["at"], float),
                        "gap": float(u.get("gap", g.margin))}, None
        return None, None

    def held_axes(g):
        """Axes a rule already sets, and whether the part's own seat is one."""
        ax, seat = set(), False
        for m, c in g.rules:
            if c.get("alignTo") is not None or c.get("under") is not None:
                return {0, 1, 2}, True
            if c.get("against") is not None:
                ax.add(int(np.argmax(np.abs(_axis_vec(c["against"])))))
                seat = True
        return ax, seat

    cells = {}                    # the group being placed: (its cells, their low corner, its bounds) per turn
    reach_ = int(1.0 / G.h) + 1
    apart = int((np.linalg.norm(G.h * np.indices((2 * reach_ + 1,) * 3).reshape(3, -1).T - G.h * reach_, axis=1)
                 <= 1.0 + 1e-9).sum())         # positions within the 1 mm that picks stand apart

    def own_cells(g, ri, R):
        """The cells of the group turned by R, on a grid aligned with the
        cavity's: (cells, low corner, (2, 3) bounds, the turn before it with
        the very same cells or its own), or None when it is longer than the
        grid or has none."""
        key = (ri, g.swell and g.swell[1], bool(shared.get("fine")))
        if key not in cells:
            cells[key] = None
            V = g.verts @ R.T
            V = np.vstack([V + s for s in g.kept(R)])
            vlo, vhi = V.min(axis=0), V.max(axis=0)
            na = np.ceil((vhi - vlo) / G.h).astype(int) + 2
            if not np.any(na > np.asarray(G.n)):
                o_c = vlo - G.h
                ax = [o_c[i] + (np.arange(na[i]) + 0.5) * G.h for i in range(3)]
                Q = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
                A = (g.room_sdf(R, np.zeros(3), Q) <= 0.15 * G.h).reshape(tuple(na))
                if A.any():
                    as_ = next((k for k, v in cells.items() if v is not None and k[1:] == key[1:] and v[3] == k
                                and np.array_equal(v[0], A)), key)
                    cells[key] = (A if as_ == key else cells[as_][0], o_c, np.array([vlo, vhi]), as_)
        return cells[key]

    def candidates(g, orientations, occ_state, placed, K, per_rot=4, slack=0.0, ranked=None, snug=None):
        """Up to K (cost, R, t, info) for group g given the room left, at most
        per_rot of them in any one orientation. slack: mm short of its
        clearance a cell may read and still be proposed, those least short
        first: a part with less play than a cell is found by the exact room
        (`_ease`), not by the grid. ranked: a dict to keep each turn's
        positions in, for the next call with the same state and slack and a
        K of at most `most`: that asks only for more of them. snug: by how much
        of its surface lies on what is there already (`Costs.open`), not by
        the middle of its room; the number is the mm a gap must be for
        anything still to come to go into it."""
        ranked = {} if ranked is None else ranked
        if judge is None:                # (cables and antennas know one end from the other)
            orientations = g.once(orientations)
        others = []
        if not ranked:
            rank_positions(g, orientations, occ_state, placed, slack, max(K, most), ranked, snug)
        out = []
        for ri, R, lr in orientations:
            T, cost, live, took, _ = ranked[ri]
            # best few for this orientation, spread apart
            while len(took) < K:
                i = int(np.argmax(live)) if len(live) else 0
                if not len(live) or not live[i]:
                    break
                took.append(i)
                live &= np.linalg.norm(T - T[i], axis=1) > 1.0
            for i in took[:K]:
                out.append((float(cost[i]), ri, R, T[i].copy(), lr))
            others += [(float(cost[i]), ri, R, T[i].copy(), lr) for i in (elsewhere(ranked[ri]) if took and not snug else ())]
        out.sort(key=lambda x: x[0])
        # spread over orientations too
        res, seen, others = [], {}, sorted(others, key=lambda x: x[0])[:K]
        for x in out:
            if seen.get(x[1], 0) >= per_rot:
                continue
            seen[x[1]] = seen.get(x[1], 0) + 1
            res.append(x)
            if len(res) >= K:
                break
        return sorted(res + others, key=lambda x: x[0])

    def elsewhere(rank):
        """The cheapest position of a turn in each pocket but that of its cheapest: places it cannot slide to from there."""
        from scipy.ndimage import label
        T, _, _, _, (goes, o_c) = rank
        at = np.round((T - G.lo + o_c) / G.h).astype(int)
        first = np.unique(label(goes)[0][tuple(at.T)], return_index=True)[1]
        return np.sort(first)[1:]

    most = max(3 * beam, 6) * 64

    def rank_positions(g, orientations, occ_state, placed, slack, K, ranked, snug):
        """Each turn's fits on the grid, cheapest first: (positions, costs,
        which are still to pick from, those picked), as many as K picks 1 mm
        apart can need."""
        rooms, fits = {}, {}
        held, seated = held_axes(g)
        all_runs = _runs(np.minimum(room_base, occ_state) <= 0, G.h) if len(held) < 3 and not snug else None
        for ri, R, lr in orientations:
            ranked[ri] = (np.zeros((0, 3)), np.zeros(0), np.zeros(0, bool), [], None)
            own = own_cells(g, ri, R)
            if own is None:
                continue
            A, o_c, V, as_ = own
            mg = g.margin
            where = (lr["opening"], lr["recess"], lr["fit"]) if lr is not None and lr["kind"] == "alignTo" else None
            if where in rooms:
                room = rooms[where][0]
            elif where is not None:
                # the recess is the face's own stand-off from the exterior,
                # not on top of the margin the rest of the part keeps
                # and inside its own opening it keeps only _OPENING_FIT off
                # the opening's walls, not the margin: the opening is drawn
                # for it (a USB-C socket in its slot has ~0.1 mm a side), so
                # held a margin off them it never got in (a scanner's socket
                # sat 11.75 mm behind its port, 0.3 asked). Half a cell more
                # on the grid; the exact refine holds the fit.
                sl = mg - lr["fit"] + 0.5 * G.h
                room = np.minimum(np.maximum(room_base, opening_room(lr["opening"], lr["recess"] - mg + sl) + sl),
                                  occ_state)
            else:
                room = np.minimum(room_base, occ_state)
            if where not in rooms:
                if g.rim is not None:
                    if "rim" not in shared:
                        shared["rim"] = np.minimum(g.rim.room(P, e), obst).reshape(G.n)
                    room = np.maximum(room, np.minimum(shared["rim"], occ_state))
                if g.through:
                    # the same for every state and orientation, until the openings' ways are read finer
                    key = ("through", *g.through, bool(shared.get("fine")))
                    if key not in shared:
                        # (short by 4 cells is as short as `slack` counts)
                        shared[key] = np.minimum(_through_room(op_shapes, g.through, P, e, 5.0 * G.h), obst).reshape(G.n)
                    room = np.maximum(room, np.minimum(shared[key], occ_state))
                rooms[where] = (room, {})
            if lr is not None and lr["kind"] == "under":
                # the switch's actuator keeps `gap` off the skin; the rest of it the margin
                mg = min(mg, lr["gap"])
            if (where, mg, as_) not in fits:
                # turns with the same cells fit in the same places: asked once
                seen = rooms[where][1]
                if mg not in seen:
                    shut = room < mg - slack
                    near = costs.closed(room - mg, G.h, snug) if snug else np.clip(mg - room, 0.0, 4.0 * G.h)
                    seen[mg] = (_Overlap(shut), _Overlap(near) if slack else None,
                                shut.size - np.count_nonzero(shut))
                on, short_, free_ = seen[mg]
                # more part than room left: nowhere
                goes = on.of(A) < 0.5 if np.count_nonzero(A) <= free_ else np.zeros((0, 0, 0), bool)
                ks = np.argwhere(goes)
                # (to a millionth: the transforms' own rounding is not to say which of two like positions comes first)
                by = 0.0
                if slack and len(ks):
                    by = np.round(costs.open(g, short_.of, A)[tuple(ks.T)] if snug
                                  else np.maximum(short_.of(A)[tuple(ks.T)], 0.0), 6)
                fits[where, mg, as_] = [ks, by, None, None, goes]
            fit = fits[where, mg, as_]
            ks, short = fit[:2]
            if len(ks) == 0:
                continue
            # pivot position for offset k: cell j=0 of A on cavity cell k
            T = (G.lo + 0.5 * G.h) + ks * G.h - (o_c + 0.5 * G.h)
            com = T + R @ g.com
            cost = w_center * np.linalg.norm(com - cav_centre, axis=1) + short
            if all_runs is not None:
                if fit[2] is None or not np.allclose(V, fit[2], rtol=0, atol=1e-9):
                    fit[2:4] = V, costs.grid(g, V, T, G.lo, G.h, wall_runs, all_runs, held, not seated)
                cost = cost + fit[3]
                before = placed["__moment__"]
                cost = cost + costs.spin(before + costs.mass[g.id] * (com - costs.centre)) - costs.spin(before)
            for m, c in g.rules:
                if c.get("against") is not None:
                    d = _axis_vec(c["against"])
                    ext = float((g.member_verts(m) @ R.T @ d).max())
                    cost = cost - (T @ d + ext)
                if c.get("near"):
                    for n in c["near"]:
                        pc = placed.get(n)
                        if pc is not None:
                            cost = cost + _NEAR * np.linalg.norm(com - pc, axis=1)
            if lr is not None:
                fpw = T + lr["fp"]
                rel = fpw - lr["p0"]
                lat = np.linalg.norm(rel - np.outer(rel @ lr["axis"], lr["axis"]), axis=1)
                keep = lat <= 0.75 * G.h + 1e-9
                if not keep.any():
                    continue
                T, com, cost, fpw = T[keep], com[keep], cost[keep], fpw[keep]
                cost = cost - fpw @ lr["axis"]
            if heat is not None:
                cost = cost + _heat_cost(heat, g, R, T, byid, meshes, placed)
            if g.through:
                # the room out there is for what stands out of the opening, not
                # for the part: a Raspberry Pi whose sockets look out of seven
                # openings went beside its case. The enclosure carries what it
                # holds only with the part's weight inside it, and an opening
                # is of use only to a part that comes up to it
                ci = np.clip(np.round((com - G.lo) / G.h - 0.5).astype(int), 0, np.asarray(G.n) - 1)
                keep = np.asarray(e).reshape(G.n)[tuple(ci.T)] < 0
                if not keep.any():
                    continue
                T, com, cost = T[keep], com[keep], cost[keep]
                cost = cost + _AT_HOLE * _off_holes(g, R, T, op_shapes)
            if quick is not None:
                # the cables' straight runs: a pigtail that cannot reach rules a position out here
                cost = cost + quick(g.members, R, T - R @ g.pivot, placed.get("__tf__") or {})
                keep = np.isfinite(cost)
                if not keep.any():
                    continue
                T, com, cost = T[keep], com[keep], cost[keep]
            if w_com:
                pm = placed.get("__mass__", 0.0)
                pcm = placed.get("__com__", np.zeros(3))
                cm = (pm * pcm + g.mass * com) / max(pm + g.mass, 1e-12)
                if com_rule.get("target") is not None:
                    cost = cost + w_com * np.linalg.norm(cm - np.asarray(com_rule["target"], float), axis=1)
                elif com_rule.get("low") is not None:
                    d = _axis_vec(com_rule["low"])
                    cost = cost - w_com * (cm @ d)
            idx = np.argsort(cost)[:K * apart]
            ranked[ri] = (T[idx], cost[idx], np.ones(len(idx), bool), [], (fit[4], o_c))

    def one_place(pocket, a, b) -> bool:
        """Whether a part goes straight from a to b with its clearance, so both lie in the one pocket and `_settle` moves it
        to the one place from either. pocket: where its turn fits on the grid (`rank_positions`). A point on the way is
        shut when every cell round it is: a place is off the grid by up to a cell."""
        goes, o_c = pocket
        ka, kb = ((x - G.lo + o_c) / G.h for x in (a, b))
        n = int(np.ceil(np.abs(kb - ka).max())) + 1
        at = np.floor(ka + np.linspace(0.0, 1.0, n)[:, None] * (kb - ka)).astype(int)
        at = at[:, None] + np.indices((2, 2, 2)).reshape(3, -1).T
        on = ((at >= 0) & (at < goes.shape)).all(axis=2)
        at = np.clip(at, 0, np.array(goes.shape) - 1)
        return bool((on & goes[tuple(np.moveaxis(at, 2, 0))]).any(axis=1).all())

    def stamp(occ, g, R, t):
        return np.minimum(occ, g.held_sdf(R, t, P).reshape(G.n))

    def beside(g, s):
        """The room left in state s for g: what its margin is read against, a part that asks for more standing that much nearer."""
        read = s.setdefault("beside", {})
        if g.margin not in read:
            occ = s["occ"]
            for k, RT in s["poses"].items():
                if gb_all[k].margin > g.margin + 1e-6:
                    occ = np.minimum(occ, _off(gb_all[k], g, RT)(P).reshape(G.n))
            read[g.margin] = occ
        return read[g.margin]

    gb_all = {x.id: x for x in groups}
    shared = {}
    rim = _Rim(exterior, skin, op_shapes) if op_shapes and groups else None
    for g in groups:
        # a part at its own opening may use the bead round it from the start
        if rim is not None and rim.near and (g.through or any(c.get("alignTo") is not None for _, c in g.rules)):
            g.rim = rim

    def closest(g, orientations, s):
        """Why g fits nowhere: from the positions least short of room, the
        one that comes nearest, which part of it is short there, by how
        much, and against what."""
        placed = {**s["centres"], "__mass__": s["mass"], "__com__": s["com"], "__moment__": s["moment"],
                  "__half__": s["halves"]}
        if quick is not None:
            placed["__tf__"] = _member_tf(s["poses"], gb_all, given_shapes)
        best = None
        tries = [(R, t, lr) for _, _, R, t, lr in candidates(g, orientations, beside(g, s), placed, 6, 2, np.inf)]
        if not tries:
            # lined up, it reaches off the grid: read it where its line puts it
            tries = [(R, lr["p0"] - lr["fp"], lr) for _, R, lr in orientations if lr is not None]
        for R, t, lr in tries:
            t, w = _refine(g, R, t, lr, G, exterior, skin, op_shapes, fixed, given_shapes, s["poses"], gb_all, g.rules,
                           measure=True)
            if best is None or w > best[0]:
                best = (w, R, t, lr)
        if best is None:
            return {"reason": f"{g.id} is longer than the exterior in every rotation allowed"
                    if orientations else "no rotation allowed", "volume": round(g.volume, 1)}
        w, R, t, lr = best
        rows = []
        opening = lr["opening"] if lr is not None and lr["kind"] == "alignTo" else None
        sl = g.margin - lr["fit"] if opening is not None else 0.0
        things = {**{f"the {k} (fixed)": sh.sdf for k, sh in fixed}, **{k: sh.sdf for k, sh in given_shapes.items()},
                  **{k: _off(gb_all[k], g, RT) for k, RT in s["poses"].items()}}
        if opening is not None and len(g.members) > 1:
            # what it carries is short of room up at the opening, where it belongs, not at the depth where it all but fits: a
            # pendant's magnets were read 4.5 mm down, under the lid they sit in. No further out than it was asked to sit: past that
            # the room it finds in the hole is not its place (a room sensor's socket went 0.8 mm on, and its board, 0.02 mm
            # short, was said to be 0.84 mm into the corner beside the port)
            own = (_dense(g.meshes[lr["member"]], 0.6) - g.pivot) @ R.T
            fits = lambda tt: float(_exact_room(own + tt, exterior, skin, op_shapes, [], {}, [], opening, lr["recess"] - g.margin,
                                                sl, g.through, g.rim, g.fine).min()) >= g.margin - 1e-6
            mouth = op_shapes[opening].get("plane")
            out = np.inf if mouth is None else float(mouth) - lr["recess"] - float((own @ lr["axis"]).max())
            step = 4 * G.h if fits(t) else 0.0
            while step > 0.02:
                if (t + step * lr["axis"]) @ lr["axis"] <= out + 1e-6 and fits(t + step * lr["axis"]) and (t + lr["fp"] - lr["p0"]) @ lr["axis"] < 30 * G.h:
                    t = t + step * lr["axis"]
                else:
                    step *= 0.5
        for m in g.members:
            p = (_dense(g.meshes[m], 0.6) - g.pivot) @ R.T
            p = np.vstack([p + v for v in g.kept(R)]) + t
            skin_room = _exact_room(p, exterior, skin, op_shapes, [], {}, [], opening,
                                    (lr["recess"] if opening is not None else 0.3) - g.margin, sl, g.through, g.rim, g.fine)
            i = int(np.argmin(skin_room))
            e_ = float(exterior.sdf(p[i:i + 1])[0])
            where = "the skin"
            for oid, o in op_shapes.items():
                if o["region"].sdf(p[i:i + 1])[0] <= 0 or o["throat"].sdf(p[i:i + 1])[0] <= 0:
                    where = f"the mouth of opening {oid}" + (
                        "" if oid == opening or oid in g.through else
                        f" (it stands {max(e_, 0.0):.1f} mm out there; if that is meant, give {m} \"through\": [\"{oid}\"])")
            rows.append((float(skin_room[i]), m, where, p[i]))
            for k, f in things.items():
                r = f(p)
                rows.append((float(r.min()), m, k, p[int(np.argmin(r))]))
        rows = sorted((r for r in rows if r[0] < g.margin - 1e-3), key=lambda r: r[0])[:3]
        short = [{"part": m, "against": k, "short": round(g.margin - r, 2), "at": np.round(q, 1).tolist()}
                 for r, m, k, q in rows]
        return {"reason": f"{g.id} does not fit: where it comes closest, " + "; ".join(
                    f"{x['part']} is {x['short']:.2f} mm short of its {g.margin:g} mm clearance to {x['against']} at {x['at']}"
                    for x in short), "short": short, "closest": np.round(t - R @ g.pivot, 3).tolist(),
                "volume": round(g.volume, 1)}

    def read_faces():
        """A fit this tight is under the error of a mesh's distance grid (half a cell): read it off the faces from here on."""
        if shared.get("fine"):
            return
        shared["fine"] = True
        for sh in [*given_shapes.values(), *(x for y in groups for x in y.shapes())]:
            _faces_exact(sh)
        _faces_exact(exterior, float(skin) + 1.0)
        from .shapes import Sweep
        for o in op_shapes.values():
            _faces_exact(o["shape"])
            for end in ("region", "throat"):
                if isinstance(o[end], Sweep):
                    o[end]._grid = None          # read again off the exact one

    def give(together, spots, n):
        """Up to n layouts with the group at one of these spots, each a little short of room, and the rest moved up."""
        got = []
        for x in spots:
            if len(got) >= n:
                break
            st = together(*x)
            if st is not None:
                got.append(st)
        return got

    def fill(order, snug=False, beam=beam, out=None, slant=None):
        """The groups put in one after another in this order: (the best few layouts, {what found no place: why}).
        snug: each against what is already in, not in the middle of its room; out: stop once this many have found
        none (the layouts are None then: a try that can no longer beat what there is). slant: {part: the turns the
        form gives it (`_form_turns`)} for those no quarter turn has a place for: flat to the form's faces first, then
        along its cavity, then the nearest of them all turned a little."""
        denied = []
        moved_up.clear()
        for g in groups:
            g.rim, g.swell, g.swellAsked = asked[g.id]
        states = [{"cost": 0.0, "occ": occ0, "poses": {}, "centres": {}, "halves": {}, "mass": 0.0, "com": np.zeros(3),
                   "moment": costs.given, "lines": {}, "ways": {}}]
        blocked = {}
        for gi, g in enumerate(order):
            if on_progress:
                on_progress({"stage": "placement", "message": f"placing {g.id} ({gi + 1}/{len(order)})"})
            # A conflict between the member's face and the group's allowed
            # rotations is independent of translations and assembly paths.
            orientations = []
            cells.clear()
            ranked = {}
            for ri, R in enumerate(g.rots):
                lr, reason = line_rule(g, R)
                if reason is None:
                    orientations.append((ri, R, lr))
            if g.rots and not orientations:
                blocked[g.id] = {"reason": reason, "volume": round(g.volume, 1), "orientationConflict": True}
                continue
            thin = min(float(np.ptp(x.verts, axis=0).min()) for x in order[gi + 1:] or [g])
            # the cheapest few positions first; when none of them holds up (on
            # exact distances, or for its way in), eight times as many: a strong
            # cost term (heat) ranks the tight corners first, and those are the
            # ones that fail the exact check
            # and last, positions the grid reads as up to a cell too tight (the
            # nearest cell to where a part fits is at most half a cell's
            # diagonal off it, and counts points 0.15 of a cell outside it)
            unwired, tight = 0, None
            # put in snug, parts have no play left for the grid to see: from the start those a cell too tight
            rounds = (*(((4, 1.02 * G.h, 0, 0),) if snug else ((1, 0.0, 0, 0), (8, 0.0, 0, 0), (64, 0.0, 0, 0))),
                      *((4, 1.02 * G.h, k, 0) for k in range(1 if snug else 0, 4)))
            quarter, about = orientations, None
            if slant and g.id in slant:
                *extra, about = slant[g.id]
                flat, along = ([(len(g.rots) + 1000 * j + i, R, line_rule(g, R)[0]) for i, R in enumerate(x)] for j, x in enumerate(extra))
                rounds = (*((w, sl, 0, k) for k in (1, 2) for w, sl in ((1, 0.0), (8, 0.0), (4, 1.02 * G.h))), (4, 1.02 * G.h, 0, 3))
            for widen, slack, rimmed, turned in rounds:
                if slack and g.id in denied:
                    continue            # it fits; what it lacks is a way in
                if turned:
                    orientations = (flat, along, quarter + flat + along if about is not None else [])[turned - 1]
                    if not orientations:
                        new_states = []
                        continue
                if slack:
                    g.fine = g.margin + 0.02
                if slack:
                    read_faces()
                if rimmed > 1:
                    # the room to swell was assumed, not given: rather less of it,
                    # said in the report, than no place for the cell at all
                    if g.swell is None or byid[g.id].get("growth") is not None:
                        break
                    k, sw, held = g.swell
                    short = max((x["short"] for x in closest(g, orientations, states[0]).get("short") or []), default=sw)
                    left = round(sw - 2.0 * short - 0.02, 3) if rimmed == 2 else 0.0
                    if rimmed == 2 and left <= 0:
                        continue
                    g.swellAsked = max(sw, g.swellAsked or 0.0)
                    g.swell = (k, left, held) if left > 0 else None
                if rimmed == 1:
                    # and then into the bead the skin has round each opening,
                    # which the enclosure takes away where a part needs it
                    if rim is None or g.rim is not None or not rim.near:
                        continue
                    g.rim = rim
                nxt, pockets = [], {}
                for si, s in enumerate(states):
                    placed = dict(s["centres"])
                    placed["__mass__"] = s["mass"]
                    placed["__com__"] = s["com"]
                    placed["__moment__"] = s["moment"]
                    placed["__half__"] = s["halves"]
                    if quick is not None:
                        placed["__tf__"] = _member_tf(s["poses"], gb_all, given_shapes)
                    cands = candidates(g, orientations, beside(g, s), placed, max(3 * beam, 6) * widen,
                                       1 if turned == 3 else 4 * widen, slack,
                                       ranked.setdefault((si, slack, turned, g.rim is not None, g.swell and g.swell[1]), {}),
                                       thin if snug else None)
                    kept_ = ranked[si, slack, turned, g.rim is not None, g.swell and g.swell[1]]
                    pockets.update({(id(s), R.tobytes()): kept_[ri][4] for ri, R, _ in orientations if ri in kept_})
                    # and the very place it is asked to sit, which the grid rules out where it has less play than half a cell
                    cands += [(cands[0][0] if cands else 0.0, ri, R, t, lr) for ri, R, lr in orientations if (t := _asked(lr, op_shapes)) is not None]
                    if not cands:
                        continue
                    for cost, ri, R, t, lr in cands:
                        nxt.append((s, cost, R, t, lr))
                if not nxt:
                    new_states = []
                    continue
                nxt.sort(key=lambda x: x[0]["cost"] + x[1])
                if turned == 3:
                    nxt = [(s, cost, *_turned_in(g, R, t, G, exterior, skin, op_shapes, fixed, given_shapes, s["poses"], gb_all,
                                                 about), lr) for s, cost, R, t, lr in nxt[:4 * beam]]
                new_states = []
                gbid = {x.id: x for x in groups}

                def admit(s, cost, R, t, lr, occ=None, poses=None):
                    """The state with g at (R, t), or None when it cannot be assembled into."""
                    way = None
                    if g.posts is not None and not _posts_clear(g, R, t, s["poses"], gb_all):
                        return None                         # what is in already stands where a screw goes
                    if access is not None:
                        others = {k: (lambda p, gg=gb_all[k], RR=RT[0], tt=RT[1]: gg.sdf(RR, tt, p), _pbounds(gb_all[k], *RT))
                                  for k, RT in s["poses"].items()}
                        way = access(g.id, lambda p, RR=R, tt=t: g.sdf(RR, tt, p), _pbounds(g, R, t), others)
                        if not way:
                            denied.append(g.id)
                            return None
                    if poses is None:
                        poses = dict(s["poses"])
                        poses[g.id] = (R, t)
                    com = t + R @ g.com
                    m_new = s["mass"] + g.mass
                    com_tot = (s["mass"] * s["com"] + g.mass * com) / max(m_new, 1e-12)
                    centres = dict(s["centres"])
                    halves = dict(s["halves"])
                    for m in g.members:
                        centres[m] = t + R @ (np.asarray(meshes[m].bounds).mean(axis=0) - g.pivot)
                        halves[m] = np.abs(R) @ (0.5 * np.ptp(np.asarray(meshes[m].bounds), axis=0))
                    return {"cost": s["cost"] + cost, "occ": stamp(s["occ"], g, R, t) if occ is None else occ, "poses": poses,
                            "centres": centres, "halves": halves, "mass": m_new, "com": com_tot,
                            "lines": {**s["lines"], g.id: lr}, "ways": {**s["ways"], g.id: way},
                            "moment": s["moment"] + costs.mass[g.id] * (com - costs.centre)}

                def together(s, cost, R, t, lr):
                    """The state with g near (R, t) and the parts already in moved up for it, or None."""
                    ways = {k: np.eye(3)[free[k]] for k in s["poses"]}
                    ways[g.id] = np.eye(3) if lr is None else np.atleast_2d(lr["axis"])
                    poses = _ease_all({**s["poses"], g.id: (R, t)}, gbid, ways, {**s["lines"], g.id: lr}, G, exterior, skin,
                                      op_shapes, fixed, given_shapes)
                    if poses is None:
                        return None
                    occ = occ0
                    for k, RT in poses.items():
                        occ = stamp(occ, gbid[k], *RT)
                    if judge is not None:
                        extra = judge({"transforms": _member_tf(poses, gb_all, given_shapes),
                                       "new": [m for k in poses for m in gbid[k].members],
                                       "room": np.minimum(room_base, occ), "origin": G.lo + 0.5 * G.h, "pitch": G.h})
                        if extra is None:
                            return None
                        cost = cost + float(extra)
                    into = _settled_holds(poses, poses, gbid, access, None, given_shapes, room_base, stamp, occ0, G)
                    if into is None:
                        denied.append(g.id)
                        return None
                    at = lambda k, c: poses[k][1] + poses[k][0] @ (c - gbid[k].pivot)          # noqa: E731
                    box = {m: (k, np.asarray(meshes[m].bounds)) for k in poses for m in gbid[k].members}
                    com = {k: RT[1] + RT[0] @ gbid[k].com for k, RT in poses.items()}
                    mass = s["mass"] + g.mass
                    return {"cost": s["cost"] + cost, "occ": occ, "poses": poses, "lines": {**s["lines"], g.id: lr}, "ways": into,
                            "centres": {m: at(k, b.mean(axis=0)) for m, (k, b) in box.items()},
                            "halves": {m: np.abs(poses[k][0]) @ (0.5 * np.ptp(b, axis=0)) for m, (k, b) in box.items()},
                            "mass": mass, "com": sum(gbid[k].mass * c for k, c in com.items()) / max(mass, 1e-12),
                            "moment": costs.given + sum(costs.mass[k] * (c - costs.centre) for k, c in com.items())}

                def taken(s, R, t):
                    """Whether the beam has the layout this one settles into (snug, each stays in the corner it was put in)."""
                    pocket = None if snug else pockets.get((id(s), R.tobytes()))
                    return pocket is not None and any(
                        s is s2 and R is R2 and one_place(pocket, t, x["poses"][g.id][1]) for s2, R2, x in held_by)

                def keep(x, *more):
                    st = admit(*x, *more)
                    if st is not None:
                        new_states.append(st)
                        held_by.append((x[0], x[2], st))

                pend, later, held_by = [], [], []
                tried_at = []
                seen_, twins, short_ = [], [], []
                for late, (s, cost, R, t, lr) in chain(((False, x) for x in nxt), ((True, x) for x in later)):
                    if len(new_states) >= beam or len(pend) >= 2 * beam:
                        break
                    if not late and taken(s, R, t):
                        later.append((s, cost, R, t, lr))       # only when nothing else fills the beam
                        continue
                    t, fits = _refine(g, R, t, lr, G, exterior, skin, op_shapes, fixed, given_shapes,
                                      s["poses"], groups_by_id=gbid, rules_g=g.rules)
                    if not fits:
                        # the grid's fit does not hold on exact distances
                        if slack and not any(s is s2 and np.allclose(R, R2) and np.linalg.norm(t - t2) < 0.5
                                             for s2, _, R2, t2, _ in short_):
                            short_.append((s, cost, R, t, lr))
                        continue
                    if snug and lr is None:
                        t = _snug(g, R, t, free[g.id], G, exterior, skin, op_shapes, fixed, given_shapes, s["poses"], gbid)
                    # grid positions a cell apart are pushed to the same place: one
                    # layout, not three of a beam of three (and one path search)
                    if any(s is s2 and np.allclose(R, R2) and np.linalg.norm(t - t2) < 0.5 for s2, R2, t2 in tried_at):
                        continue
                    tried_at.append((s, R, t))
                    if snug and judge is None:
                        # its mirror image in an even room is no other layout: only when nothing else fills the beam
                        half = 0.5 * np.ptp(g.verts @ R.T, axis=0)
                        off = np.abs(t + 0.5 * ((g.verts @ R.T).max(axis=0) + (g.verts @ R.T).min(axis=0)) - cav_centre)
                        if any(s is s2 and np.allclose(half, h2, atol=0.1) and np.allclose(off, o2, atol=G.h)
                               and abs(cost - c2) < 0.05 * abs(c2) for s2, h2, o2, c2 in seen_):
                            twins.append((s, cost, R, t, lr))
                            continue
                        seen_.append((s, half, off, cost))
                    if judge is None:
                        keep((s, cost, R, t, lr))
                        continue
                    # with a judge, a few more than the beam are judged (cables laid),
                    # ranked with its cost in, and only then asked whether they can be assembled
                    occ = stamp(s["occ"], g, R, t)
                    poses = dict(s["poses"])
                    poses[g.id] = (R, t)
                    extra = judge({"transforms": _member_tf(poses, gb_all, given_shapes), "new": list(g.members),
                                   "room": np.minimum(room_base, occ), "origin": G.lo + 0.5 * G.h, "pitch": G.h})
                    if extra is None:
                        unwired += 1
                        continue
                    pend.append((s["cost"] + cost + float(extra), s, cost + float(extra), R, t, lr, occ, poses))
                for x in twins:
                    if len(new_states) >= beam:
                        break
                    keep(x)
                pend.sort(key=lambda x: x[0])
                later = []
                for late, (_, *x, occ, poses) in chain(((False, x) for x in pend), ((True, x) for x in later)):
                    if len(new_states) >= beam:
                        break
                    if not late and taken(x[0], x[2], x[3]):
                        later.append((0.0, *x, occ, poses))
                        continue
                    keep(x, occ, poses)
                if slack and not rimmed:
                    tight = (together, short_)
                    if snug:
                        # it is short of room by itself: the parts already in may have some to give
                        new_states += give(*tight, beam - len(new_states))
                new_states.sort(key=lambda x: x["cost"])
                new_states = new_states[:beam]
                if new_states:
                    break
            if slant and g.id in slant and not new_states:
                orientations = quarter + flat + along
            if not new_states and tight and not snug:
                # before it is left out: the others moved up for it, with all the room it asks for
                kept = (g.rim, g.swell, g.swellAsked)
                g.rim, g.swell, g.swellAsked = asked[g.id]
                new_states = give(*tight, 1)
                if new_states:
                    moved_up.append(g.id)
                if not new_states:
                    g.rim, g.swell, g.swellAsked = kept
            if not new_states and out is not None and len(blocked) + 1 >= out:
                return None, {**blocked, g.id: None}
            if not new_states and unwired and g.id not in denied:
                blocked[g.id] = {"reason": "fits, but its cables cannot be laid from any position tried (too short, "
                                           "or bent past their radius)", "volume": round(g.volume, 1)}
                continue
            if not new_states:
                blocked[g.id] = {"reason": "no position it fits that it can also be assembled into",
                                 "volume": round(g.volume, 1)} if g.id in denied else closest(g, orientations, states[0])
                continue
            states = new_states
        for s in states:
            s["took"] = {g.id: (g.rim, g.swell, g.swellAsked) for g in groups}
        return states, blocked

    def alone(g):
        """Whether g has a place with nothing else in."""
        cells.clear()
        g.rim, g.swell, g.swellAsked = rim if rim is not None and rim.near else None, None, None
        turns = [(ri, R, lr) for ri, R in enumerate(g.rots) for lr, why in [line_rule(g, R)] if why is None]
        none = {"__mass__": 0.0, "__com__": np.zeros(3), "__moment__": costs.given, "__half__": {}, "__tf__": {}}
        spots = candidates(g, turns, occ0, none, 12 * beam, 4, 1.02 * G.h, None, min(np.ptp(g.verts, axis=0)))
        return any(_refine(g, R, t, lr, G, exterior, skin, op_shapes, fixed, given_shapes, {}, {}, g.rules)[1]
                   for _, _, R, t, lr in spots)

    asked = {g.id: (g.rim, g.swell, g.swellAsked) for g in groups}       # what each may use and wants, before any gives way
    free = {g.id: [a for a in range(3) if a not in held_axes(g)[0]] for g in groups}

    def at_once(s, base, seconds, asked_for=True):
        """All of `base` moved into the room there is together (`jointfit.layouts`), those on a line held where layout s
        has them: the first layout to pass what every layout has to pass, or None. asked_for: only one with each part
        on the side it is to be `against` and next to those it is to be `near` (`_as_asked`)."""
        from .formgrowth import Grown, _mesh
        from .jointfit import cover, layouts
        t1 = time.time()
        held = {g.id for g in base if g.through or any(line_rule(g, R) != (None, None) for R in g.rots)}
        if not held <= set(s["poses"]):
            return None
        read_faces()
        for g in groups:
            g.rim, g.swell, g.swellAsked = s["took"][g.id] if g.id in held else asked[g.id]
            g.fine = g.margin + 0.02
        if on_progress:
            on_progress({"stage": "placement", "message": f"fitting all {len(base)} parts at once"})
        form, gbid = np.asarray(_mesh(exterior).vertices, float), {g.id: g for g in base}
        middle = 0.5 * (form.min(axis=0) + form.max(axis=0))
        far = Grown(dict(enumerate(middle)), 1.0).far
        stand = [*fixed, *given_shapes.items()]
        boxes = [(lo, hi, far(lo), far(hi)) for _, sh in stand for lo, hi in zip(*cover(
            sh if hasattr(sh, "exact_sdf") else _body(_mesh(sh)))[:2], strict=True)]
        lines = {g.id: s["lines"].get(g.id) if g.id in held else None for g in base}
        ways = {k: np.eye(3)[free[k]] if lr is None else np.atleast_2d(lr["axis"]) for k, lr in lines.items()}
        # a form let out by as much as the parts left out are long has room for them all
        let_out = sum(float(np.ptp(g.verts, axis=0).max()) + 2.0 * g.margin for g in base if g.id not in s["poses"])
        near_skin = max(g.fine for g in base)
        env = (G, exterior, skin, op_shapes, fixed, given_shapes)
        sides, pairs = _asks(gbid, held) if asked_for else ((), ())
        found = []

        def take(poses):
            """None: it does not fit; False: it fits and is no use as it lies; True: this one."""
            poses = _ease_all({g.id: poses[g.id] for g in base}, gbid, ways, lines, *env)
            if poses is None:
                return None
            there = _as_asked(poses, gbid, held, *env)      # moves each as near to where it is asked to be as it gets, either way
            if asked_for and not there:
                return False
            laid = 0.0
            if judge is not None:
                occ = occ0
                for k, RT in poses.items():
                    occ = stamp(occ, gbid[k], *RT)
                laid = judge({"transforms": _member_tf(poses, gb_all, given_shapes), "new": [m for g in base for m in g.members],
                              "room": np.minimum(room_base, occ), "origin": G.lo + 0.5 * G.h, "pitch": G.h})
                if laid is None:
                    return False
            into = _settled_holds(poses, poses, gbid, access, None, given_shapes, room_base, stamp, occ0, G)
            if into is None:
                return False
            cost = laid + sum(_upkeep(k, poses, 0.0, gbid, free, costs, meshes, env[1:]) for k in poses)
            found.append({"poses": poses, "lines": lines, "ways": into, "cost": cost,
                          "took": {g.id: (g.rim, g.swell, g.swellAsked) for g in groups}})
            return True
        layouts(base, {k: (*s["poses"][k], far(s["poses"][k][1])) for k in held}, stand, boxes,
                lambda p: _exact_room(p, exterior, skin, op_shapes, [], {}, [], exact=near_skin), skin,
                [o["axis"] for o in op_shapes.values()], form, middle, let_out, lambda: seconds - (time.time() - t1), take,
                [(k, int(np.argmax(np.abs(d))), float(d.sum())) for k, d in sides if np.count_nonzero(d) == 1],
                [(k, of, gap) for k, of, _, gap in pairs if of in gbid])
        return found or None

    moved_up = []                 # let in by moving up those already in, in the fill that ran last
    states, blocked = fill(order)
    found = f"others moved up for {', '.join(moved_up)}" if moved_up else "one at a time"
    if tries and len(blocked) and states[0]["poses"]:
        again = [k for k, v in blocked.items() if not v.get("orientationConflict") and alone(gb_all[k])]
        if again:
            free_mm3 = float(np.count_nonzero(np.minimum(room_base, occ0) > 0)) * G.h ** 3 if not any(g.through for g in groups) else np.inf
            short = len(blocked)
            others = {k: v for k, v in blocked.items() if k not in again}
            base, first = [g for g in order if g.id not in others], states[0]
            # no longer than it took to get here, which is less than the tries it may spare; and what cables, heat and the
            # centre of mass cost it does not know: with those, and for a layout with a part not where it was asked to be,
            # it is turned to only when the tries leave a part out too
            told = judge is None and heat is None and not w_com and not w_center
            fits, so_far = sum(g.volume for g in base) <= free_mm3, time.time() - t0
            once = at_once(first, base, so_far) if told and fits else None
            if once is None:
                states, blocked = _search_again(fill, order, states, blocked, again, tries, beam, free_mm3, on_progress)
                found = "put in again" if len(blocked) < short else found
                if fits and len(blocked) > len(others) and (not told or any(_asks(gb_all, ()))):
                    once = at_once(first, base, so_far, False)
            if once is not None:
                states, blocked, found = once, others, "all at once"
    left_out = [k for k, v in blocked.items() if not v.get("orientationConflict") and "cables" not in v["reason"]]
    if left_out:
        # no quarter turn has a place for them, in any order tried: the turns the form gives
        slant = {}
        for k in left_out:
            g = gb_all[k]
            quarter = [(ri, R, lr) for ri, R in enumerate(g.rots) for lr, why in [line_rule(g, R)] if why is None]
            x = _form_turns(g, byid[k].get("rotate", "any"), quarter, exterior, P[cav < 0], op_shapes, G.h)
            if len(x[0]) or len(x[1]):
                slant[k] = x
        if slant:
            if on_progress:
                on_progress({"stage": "placement", "message": f"{', '.join(slant)}: no quarter turn fits, trying the form's own directions"})
            got, left = fill(order, slant=slant)
            if len(left) < len(blocked):
                states, blocked, found = got, left, "turned to the form"
    if states[0].get("took"):
        for g in groups:
            g.rim, g.swell, g.swellAsked = states[0]["took"][g.id]

    if on_progress:
        # say it now: the run goes on without these parts, and the only other
        # word of it is a warning in enclosure.json at the very end
        for k, v in blocked.items():
            on_progress({"stage": "placement", "message": f"NOT PLACED {k}: {v.get('reason', v)}"})

    gb = {g.id: g for g in groups}
    layouts = []
    env = (exterior, skin, op_shapes, fixed, given_shapes)
    holds = (gb, access, judge, given_shapes, room_base, stamp, occ0, G)

    def as_one(a, b) -> bool:
        """Whether two settled layouts have every part in one place: no further apart than the cell places are told apart by."""
        return a.keys() == b.keys() and all(
            np.abs(a[k][1] - b[k][1]).max() < G.h and (np.allclose(a[k][0], b[k][0]) or judge is None and gb[k].same(
                (a[k][0], None), (b[k][0], None))) for k in a)

    settled, been = [], []
    for s in states:
        before = {k: (R, t.copy()) for k, (R, t) in s["poses"].items()}
        _settle(s, gb, free, costs, heat, byid, meshes, env)
        if any(as_one(s["poses"], x) for x in been):
            continue                # before its way in is asked again: 4 s to the 0.1 of settling, for a speaker
        moved = [k for k, (R, t) in s["poses"].items() if np.linalg.norm(t - before[k][1]) > 0.02]
        if moved:
            ways = _settled_holds(s["poses"], before, *holds)
            if ways is None:
                s["poses"] = before
            else:
                s["ways"] = ways
        been.append(dict(s["poses"]))
        if getattr(access, "straight", None) is not None:
            _straighten(s, gb, free, costs, heat, byid, meshes, env, access.straight, holds)
        if any(as_one(s["poses"], x["poses"]) for x in settled):
            continue
        settled.append(s)
        if len(settled) >= max(2, beam - 1):
            break
    states = settled
    if groups:
        read_faces()
    for s in states:
        # settled on distances read between a grid's nodes, parts came out up to 0.13 mm short of their clearance: what
        # the faces themselves say is short is made up, all parts moving together, or left and reported
        ways = {k: np.eye(3)[free[k]] if s["lines"].get(k) is None else np.atleast_2d(s["lines"][k]["axis"]) for k in s["poses"]}
        poses = _ease_all(s["poses"], gb, ways, s["lines"], G, *env) if s["poses"] else None
        if poses is None and s["poses"]:
            # a part asked to be against a side is the one that stands too near it, and that way is the only one that helps
            poses = _ease_all(s["poses"], gb, {k: np.eye(3) if s["lines"].get(k) is None else ways[k] for k in ways}, s["lines"], G, *env)
        if poses is not None and any(np.linalg.norm(poses[k][1] - s["poses"][k][1]) > 1e-6 for k in poses):
            into = _settled_holds(poses, s["poses"], *holds)
            if into is not None:
                s["poses"], s["ways"] = poses, into
    for s in states:
        layouts.append(_layout(s, gb, byid, meshes, given, exterior, skin, op_shapes, fixed, given_shapes,
                               members))
        _report(layouts[-1], gb, byid, op_shapes, exterior, skin, needs, costs, room_base, cav.reshape(G.n) < 0,
                G, stamp, s["poses"], occ0, s["why"])
    for lay in layouts:
        del lay["bodies"]
    return {"layouts": layouts, "best": layouts[0] if layouts else None, "blocked": blocked, "found": found,
            "order": [g.id for g in order], "given": given, "pitch": G.h, "seconds": round(time.time() - t0, 1)}


def _off_holes(g, R, T, op_shapes):
    """mm from each opening the part is said to come out of to the part, over the whole of the hole, summed, for each position T.
    To the part itself, not the box round it: a computer whose nine sockets were 7 mm off their holes had them all in its box.
    From the hole's middle alone a socket half off its hole read as in it. A mm counts by what it is of the hole's smaller
    side, in full at the smallest hole: the same computer gave up its sockets to bring its screen 5 mm up a 92 mm window."""
    out = np.zeros(len(T))
    holes = [_hole_points(op_shapes[o]) for o in g.through]
    least = min((size for _, size in holes), default=1.0)
    for p, size in holes:
        for q in p:
            out += least / size / len(p) * np.maximum(g.room_sdf(R, np.zeros(3), q - T), 0.0)
    return out


def _hole_points(o, n: int = 5) -> tuple[np.ndarray, float]:
    """(points over an opening half way through it, its smaller side in mm)."""
    if "__points__" not in o:
        lo, hi = (np.asarray(b, float) for b in o["shape"].bounds())
        mid = 0.5 * (lo + hi)
        axis = o.get("axis")
        axis = np.eye(3)[int(np.argmin(hi - lo))] if axis is None else _axis_vec(axis)
        across = np.linalg.svd(axis[None])[2][1:]
        half = np.abs(across) @ (0.5 * (hi - lo))
        k = (np.arange(n) + 0.5) / n * 2.0 - 1.0
        q = np.stack(np.meshgrid(k * half[0], k * half[1]), -1).reshape(-1, 2) @ across + mid
        q = q[np.asarray(o["shape"].sdf(q)) <= 0.0]
        o["__points__"] = (q if len(q) else mid[None]), 2.0 * float(half.min())
    return o["__points__"]


def _search_again(fill, order, states, blocked, again, tries, beam, room, on_progress=None):
    """Other ways to put the parts in after one that left `again` out:
    (layouts, blocked) of the best, the first way's where none has more in.

    Each part goes snug against the skin or the parts already in, which
    leaves the room there is in one piece (the first way puts each in the
    middle of its room). First in the same order; then what found no place
    goes to the front, the last to fail first; an order that comes up a second
    time is given twice the beam. Only for parts that have a place on their own
    (`again`), and while one more of them than are in, the smallest there are,
    would fill no more than the `room` (mm3)."""
    out = {k: v for k, v in blocked.items() if k not in again}
    base = [g for g in order if g.id not in out]
    byid, now, seen, wide = {g.id: g for g in base}, base, set(), beam
    for n in range(tries):
        if sum(sorted(g.volume for g in base)[:len(base) - len(again) + 1]) > room:
            break
        if tuple(g.id for g in now) in seen:
            seen.clear()
            wide, now = 2 * wide, base
        seen.add(tuple(g.id for g in now))
        if on_progress:
            on_progress({"stage": "placement", "message": f"{len(again)} part(s) found no place: putting them in again, snug "
                         f"({n + 1}/{tries}: {', '.join(g.id for g in now)})"})
        got, left = fill(now, True, wide, len(again))
        if got is not None and len(left) < len(again):
            states, blocked, again = got, {**out, **left}, list(left)
            if not left:
                break
        front = [byid[k] for k in reversed(list(left))]
        now = front + [g for g in now if g not in front]
    return states, blocked


def _around(k, poses, gb, costs, meshes, env) -> tuple:
    """What part k sits among: the room at points with all the others in, the
    room off the walls alone, the others' centres and half sizes, and their
    moment about the exterior's centre."""
    g = gb[k]
    exterior, skin, op_shapes, fixed, given_shapes = env
    others = [_off(gb[j], g, RT) for j, RT in poses.items() if j != k]

    def room(p):
        return _exact_room(p, exterior, skin, op_shapes, fixed, given_shapes, others, through=g.through, rim=g.rim, pad=2.0)

    def wall(p):
        return _exact_room(p, exterior, skin, op_shapes, fixed, {}, [], through=g.through, rim=g.rim, pad=2.0)
    centres, halves = {}, {}
    for j, (Rj, tj) in poses.items():
        if j != k:
            for m in gb[j].members:
                b = np.asarray(meshes[m].bounds)
                centres[m] = tj + Rj @ (b.mean(axis=0) - gb[j].pivot)
                halves[m] = np.abs(Rj) @ (0.5 * np.ptp(b, axis=0))
    rest = costs.given + sum((costs.mass[j] * (tj + Rj @ gb[j].com - costs.centre)
                              for j, (Rj, tj) in poses.items() if j != k), np.zeros(3))
    return room, wall, centres, halves, rest


def _settle(s, gb, free, costs, heat, byid, meshes, env, sweeps=3, only=None, way=None):
    """Slide each part, with all the others in, along the axes no rule holds
    to where its costs (interiorlayout.Costs, heat) are least. In place.
    only: just this part. way: callable (position) -> bool, asked of every
    move: whether its way in is still what it has to be."""
    from .interiorlayout import facing, travel
    exterior, _, op_shapes = env[:3]
    poses = s["poses"]
    if only is None:
        s["why"] = {k: {} for k in poses}
    why = s["why"]
    order = sorted((k for k in poses if free.get(k) and only in (None, k)), key=lambda k: -costs.mass[k])
    pts = {k: facing([gb[k].meshes[m] for m in gb[k].members]) for k in order}
    span = float(np.max(np.ptp(np.asarray(exterior.bounds()), axis=0)))
    for _ in range(sweeps):
        most = 0.0
        for k in order:
            g = gb[k]
            R, t = poses[k]
            room, wall, centres, halves, rest = _around(k, poses, gb, costs, meshes, env)
            full = np.vstack([_dense(g.meshes[m], 0.6) - g.pivot for m in g.members]) @ R.T
            full = np.vstack([full + sh for sh in g.kept(R)])

            def screwed(was, t, g=g, R=R, k=k):
                """Whether the part's own screws still go in from t, as many as from where it was."""
                return g.posts is None or len(g.posts(R, t)) >= len(g.posts(R, was)) and _posts_clear(g, R, t, poses, gb)

            # a part that rests on a slant gives up some clearance with every slide along an axis: there, none is let go
            slant = _askew(R)[0] > 0.05

            def _clear(t, move, room=room, full=full, need=g.margin, slant=slant):
                """As much of the move as keeps every point its clearance."""
                need = min(need - (0.0 if slant else 0.02), float(room(full + t).min()) - (1e-6 if slant else 1e-3))
                while np.linalg.norm(move) > 0.02 and (float(room(full + t + move).min()) < need
                                                       or (way is not None and not way(t + move)) or not screwed(t, t + move)):
                    move = 0.8 * move
                if np.linalg.norm(move) <= 0.02 and not screwed(t, t + move):
                    return 0.0 * move
                if way is not None and np.linalg.norm(move) <= 0.02 or slant and float(room(full + t + move).min()) < need:
                    return 0.0 * move
                return move
            q0, n0 = (pts[k][0] - g.pivot) @ R.T, pts[k][1] @ R.T
            seat = None
            near = [n_ for _, rc in g.rules for n_ in rc.get("near") or [] if n_ in centres]

            def slide(d, sh=(0.0, 0.0, 0.0), room=room, q0=q0, n0=n0, need=g.margin):
                """mm the part can move along d and keep its clearance: to
                contact, less the clearance (what it already rests by, square
                to d, is no stop)."""
                q = q0[n0 @ d > 0.05] + poses[k][1]
                return min(max(travel(q + s_, room, d, 0.02, span)[0] - need, 0.0) for s_ in sh)
            still = [np.zeros(3)]
            if len(free[k]) == 3 and not g.through:
                # no seat asked for: the nearest wall is what holds it
                walls = {(a, sg): slide(sg * np.eye(3)[a], still, wall) for a in range(3) for sg in (-1.0, 1.0)}
                if way is None:
                    a, sg = min(walls, key=walls.get)
                else:
                    # of the walls it can be brought to without giving up its way in
                    left = {w: v - float(np.linalg.norm(_clear(t, v * w[1] * np.eye(3)[w[0]]))) for w, v in walls.items()}
                    a, sg = min(walls, key=lambda w: (max(left[w] - 0.05, 0.0), walls[w]))
                step = slide(sg * np.eye(3)[a], g.kept(R))
                if not near or step >= walls[a, sg] - 0.05:
                    seat = a
                    why[k] = {"xyz"[a]: f"toward the nearest wall ({_axis_name(sg * np.eye(3)[a])}), which holds it"}
                    if step > 0.02:
                        t = t + _clear(t, step * sg * np.eye(3)[a])
                        poses[k] = (R, t)
            for a in free[k]:
                if a == seat:
                    continue
                e = np.eye(3)[a]
                lo, hi = slide(-e, g.kept(R)), slide(e, g.kept(R))
                if lo + hi < 0.05:
                    continue
                x = np.unique(np.concatenate([np.linspace(-lo, hi, 81), [0.0, 0.5 * (hi - lo)]]))
                T = t + x[:, None] * e
                pull = {"the product's centre of mass by its middle":
                        costs.spin(rest + costs.mass[k] * (T + R @ g.com - costs.centre))}
                if near:
                    pull[f"close to {', '.join(near)}, as asked"] = sum(
                        _NEAR * np.linalg.norm(T + R @ g.com - centres[n_], axis=1) for n_ in near)
                if g.through:
                    pull["at the openings it comes out of"] = _AT_HOLE * _off_holes(g, R, T, op_shapes)
                if heat is not None:
                    pull["clear of the heat of what is near it"] = _heat_cost(
                        heat, g, R, T, byid, meshes, {**centres, "__half__": halves})
                c = costs.share(g) * costs.even(lo + x, hi - x) + sum(pull.values())
                i0 = int(np.argmin(np.abs(x)))
                i = int(np.argmin(c))
                # what holds it off the middle of its room: whichever of them would lose most by going there
                mid = int(np.argmin(np.abs(x - 0.5 * (hi - lo))))
                most_of = max(pull, key=lambda n_: pull[n_][mid] - pull[n_][i])
                why[k]["xyz"[a]] = "evenly between what is each side" if abs(x[i] - x[mid]) < 0.25 or \
                    pull[most_of][mid] <= pull[most_of][i] else most_of
                if c[i0] - c[i] < 1e-4:
                    continue
                move = _clear(t, x[i] * e)
                if np.linalg.norm(move) > 0.02:
                    t = t + move
                    poses[k] = (R, t)
                    most = max(most, float(np.linalg.norm(move)))
        if most < 0.05:
            break


def _upkeep(k, poses, side, gb, free, costs, meshes, env) -> float:
    """What the interior carries for part k where it sits, mm: Costs' carry,
    even and spin between the solids, `near`, and the `side` mm it slides
    sideways on its way in (Costs.open_side)."""
    from .interiorlayout import facing, travel
    g = gb[k]
    R, t = poses[k]
    room, wall, centres, _, rest = _around(k, poses, gb, costs, meshes, env)
    q, n = facing([g.meshes[m] for m in g.members])
    q, n = (q - g.pivot) @ R.T + t, n @ R.T
    reach = float(np.max(np.ptp(np.asarray(env[0].bounds()), axis=0)))
    walls, gaps = np.zeros((1, 3, 2)), np.zeros((1, 3, 2))
    for a in range(3):
        for i, d in enumerate((-np.eye(3)[a], np.eye(3)[a])):
            f = q[n @ d > 0.05]
            walls[0, a, i] = max(travel(f, wall, d, 0.02, reach)[0] - g.margin, 0.0)
            gaps[0, a, i] = min(max(travel(f + v, room, d, 0.02, reach)[0] - g.margin, 0.0) for v in g.kept(R))
    held = set(range(3)) - set(free[k])
    com = t + R @ g.com
    near = [n_ for _, rc in g.rules for n_ in rc.get("near") or [] if n_ in centres]
    return float(costs.of_gaps(g, walls, gaps, held, not held)[0] + costs.spin(rest + costs.mass[k] * (com - costs.centre))
                 + sum(_NEAR * np.linalg.norm(com - centres[n_]) for n_ in near) + costs.open_side(g, side)
                 + _AT_HOLE * float(_off_holes(g, R, t[None], env[2])[0]))


def _sideways(way) -> tuple | None:
    """(the way out, the slides square to it as one move, their length) of a
    way in that ends in a straight pull (insertFrom, the part leaving), or
    None: it needs no slide, or it turns."""
    if not isinstance(way, list) or any("turn" in x for x in way if isinstance(x, dict)):
        return None
    *legs, last = [(_axis_vec(x["toward"]), x.get("length")) if isinstance(x, dict) else (_axis_vec(x), None) for x in way]
    d = last[0]
    legs = [L * (v - (v @ d) * d) for v, L in legs]
    side = float(sum(np.linalg.norm(v) for v in legs))
    return (d, sum(legs), side) if side > 0.02 else None


def _straighten(s, gb, free, costs, heat, byid, meshes, env, straight, holds) -> None:
    """A part that slides sideways on its way in, from under an opening to
    under its rim, is also settled where it came in, its way out kept
    straight, and stays there unless the other place earns its open side.
    Both are priced in the same millimetres (`_upkeep`). Heat has no length:
    it is a limit, so it earns the other place only when, by the search's own
    estimate, the part's budget holds there and not here. In place."""
    for k in sorted((k for k in s["poses"] if len(free.get(k) or [])), key=lambda k: -costs.mass[k]):
        got = _sideways(s["ways"].get(k))
        if got is None:
            continue
        d, move, side = got
        g, (R, t) = gb[k], s["poses"][k]
        u = move / max(np.linalg.norm(move), 1e-9)
        if any(abs(u[a]) > 1e-6 for a in range(3) if a not in free[k]):
            continue                # a rule put it there
        room = _around(k, s["poses"], gb, costs, meshes, env)[0]
        full = _group_points(g, R)
        shell = (np.vstack([_dense(g.meshes[m], 0.6) for m in g.members]) - g.pivot) @ R.T
        shell = shell[::max(len(shell) // 2500, 1)]
        at = {j: (lambda p, gg=gb[j], RT=RT: gg.sdf(*RT, p), _pbounds(gb[j], *RT)) for j, RT in s["poses"].items() if j != k}

        def way(tt, need, k=k, g=g, R=R, d=d, shell=shell, at=at):
            return straight(k, shell + tt, lambda p: g.sdf(R, tt, p), _pbounds(g, R, tt), at, d, need)
        # the path stops as soon as the grid has it free, by as much as a cell too soon; the clearance is a little further on
        near = [(need, x) for need in (g.margin, 0.0) for x in (0.0, g.margin, 2.0 * g.margin)]
        past = [(need, x) for x in np.arange(2.0 * g.margin, 2.0 * g.margin + 2.0 * holds[-1].h, 0.5 * g.margin)[1:]
                for need in (g.margin, 0.0)]
        start = next(((t + move + x * u, need) for need, x in near + past
                      if float(room(full + t + move + x * u).min()) >= g.margin - 0.02 and way(t + move + x * u, need)), None)
        if start is None:
            continue
        trial = {"poses": {**s["poses"], k: (R, start[0])}, "why": {**s["why"], k: {}}}
        _settle(trial, gb, free, costs, heat, byid, meshes, env, only=k, way=lambda tt: way(tt, start[1]))
        if heat is not None:
            _, _, centres, halves, _ = _around(k, s["poses"], gb, costs, meshes, env)
            used = [float(_heat_cost(heat, g, R, P[k][1][None], byid, meshes, {**centres, "__half__": halves})[0])
                    / float(heat["weight"]) for P in (s["poses"], trial["poses"])]
            if used[0] <= 1.0 < used[1]:
                continue
        if _upkeep(k, trial["poses"], 0.0, gb, free, costs, meshes, env) > \
                _upkeep(k, s["poses"], side, gb, free, costs, meshes, env):
            continue
        ways = _settled_holds(trial["poses"], s["poses"], *holds)
        if ways is not None:
            s.update(poses=trial["poses"], why=trial["why"], ways=ways)


def _settled_holds(poses, before, gb, access, judge, given_shapes, room_base, stamp, occ0, G) -> dict | None:
    """Each part's way in if the settled layout still goes together and its
    cables and antennas are no worse than before it was settled, else None."""
    if judge is not None:
        price = []
        for P in (before, poses):
            occ = occ0
            for k, (R, t) in P.items():
                occ = stamp(occ, gb[k], R, t)
            price.append(judge({"transforms": _member_tf(P, gb, given_shapes),
                                "new": [m for k in P for m in gb[k].members],
                                "room": np.minimum(room_base, occ), "origin": G.lo + 0.5 * G.h, "pitch": G.h}))
        if price[1] is None or (price[0] is not None and float(price[1]) > float(price[0]) + 0.5):
            return None
    ways = {}
    if access is not None:
        at = {k: (lambda p, gg=gb[k], RR=RT[0], tt=RT[1]: gg.sdf(RR, tt, p), _pbounds(gb[k], *RT))
              for k, RT in poses.items()}
        for k in poses:
            ways[k] = access(k, *at[k], {j: v for j, v in at.items() if j != k})
            if not ways[k]:
                return None
    return ways


def _report(lay, gb, byid, op_shapes, exterior, skin, needs, costs, room_base, cavity, G, stamp, poses,
            occ0, why) -> None:
    """Why each part sits where it does, and what of the exterior is spare."""
    from .interiorlayout import explain, spare
    settled, ports = {}, set()
    lay_c = lay["components"]
    for gid in poses:
        by = dict(why.get(gid) or {})
        for m, c in gb[gid].rules:
            if c.get("alignTo") is not None:
                o = c["alignTo"]["opening"]
                k = int(np.argmax(np.abs(op_shapes[o]["axis"])))
                ports.add(_axis_name(op_shapes[o]["axis"]))
                by = {x: f"{m} centred on opening {o}" for x in _AX}
                r = lay_c[m].get("recess")
                asked = lay_c[m].get("recessAsked")
                by["xyz"[k]] = f"{m} {r:.2f} mm behind the mouth of opening {o}" + (
                    f" ({asked:g} asked; as far out as it fits)" if r - asked > 0.05 else ", as asked") \
                    if r is not None else f"{m} out through opening {o}"
                break
            if c.get("under") is not None:
                by = {x: f"{m} on the press line at {c['under']['at']}" for x in _AX}
                break
        else:
            for m, c in gb[gid].rules:
                if c.get("against") is not None:
                    by["xyz"[int(np.argmax(np.abs(_axis_vec(c["against"]))))]] = f"pushed to {c['against']}, as asked"
        settled[gid] = by
    room_of = {m: v.sdf for m, v in lay["bodies"].items()}
    ops = list(op_shapes.values())
    through = sorted({o for k in poses for o in gb[k].through})
    rims = [gb[k].rim for k in poses if gb[k].rim is not None][:1]      # one exterior, one rim

    def wall(p):
        e = exterior.sdf(p)
        r = -(e + skin)
        for o in ops:
            r = np.maximum(r, -o["region"].sdf(p))
        if through:
            r = np.maximum(r, _through_room(op_shapes, through, p, e))
        for rim in rims:
            r = np.maximum(r, rim.room(p, e))
        return r
    span = float(np.max(np.ptp(np.asarray(exterior.bounds()), axis=0)))
    explain(lay, byid, {"skin": wall, **room_of}, needs, settled, span)
    occ = occ0
    for k, (R, t) in poses.items():
        occ = stamp(occ, gb[k], R, t)
        if gb[k].swellAsked:
            lay["components"][k]["growthAsked"] = round(gb[k].swellAsked, 3)
        if gb[k].swell is not None:
            lay["components"][k]["growth"] = round(gb[k].swell[1], 3)
            lay["components"][k]["growthShifts"] = [np.round(v, 3).tolist() for v in gb[k].swollen(R) if np.any(v)]
    grid = G.points()
    lay["spare"] = spare(lay, cavity, np.minimum(room_base, occ), np.asarray(exterior.sdf(grid)).reshape(G.n) < 0,
                         {o: (np.asarray(v["region"].sdf(grid)).reshape(G.n) < 0, int(np.argmax(np.abs(v["axis"]))))
                          for o, v in op_shapes.items()}, skin, G.lo, G.h, needs, ports)
    com = np.asarray(lay["centerOfMass"]) if lay["centerOfMass"] is not None else None
    if com is not None:
        lay["balance"] = {"offset": np.round(com - costs.centre, 2).tolist(),
                          "intoSpin": round(float(costs.spin((com - costs.centre) * costs.parts) / costs.k), 4)}


def _member_tf(poses, groups, given):
    """{component id: (R, T)} of its own frame, from the groups' poses."""
    tf = {m: (RR, tt - RR @ groups[k].pivot) for k, (RR, tt) in poses.items() for m in groups[k].members}
    tf.update({m: (np.eye(3), np.zeros(3)) for m in given})
    return tf


def _heat_r(d, h_src, h_rcv):
    """The source-to-receiver distance a heat source's rise is read at (mm):
    the gap between the two parts' boxes (centres d apart, half-extents
    h_src, h_rcv) plus the radius of the sphere with the source's own
    surface area. A sphere of radius a in a uniform medium is W / (4 pi k
    a) above the far field at its surface and W / (4 pi k r) at r from its
    centre: a part a few mm off a hot board's face sees the board's own
    surface temperature, not the point source's singularity, and one across
    the room sees the point source."""
    hs = np.zeros(3) if h_src is None else np.asarray(h_src, float)
    hr = np.zeros(3) if h_rcv is None else np.asarray(h_rcv, float)
    gap = np.linalg.norm(np.maximum(np.abs(d) - hs - hr, 0.0), axis=1)
    area = 8.0 * (hs[0] * hs[1] + hs[1] * hs[2] + hs[2] * hs[0])
    return np.maximum(gap + np.sqrt(area / (4.0 * np.pi)), 1.0)


def _heat_cost(heat, g, R, T, byid, meshes, placed):
    """Heat in the search, per candidate position T (n, 3): each pair of a
    part being placed and a part already in costs the share of the cooler
    one's temperature budget the other's heat would use up, by a point
    source in a uniform medium, dT = W / (4 pi k r), read at the nearest
    face of the part it heats and from a source as big as the part's own
    surface (_heat_r): a hot chip a few mm off a cell's face heats that
    face, however far the cell's centre is, and no more than its own
    surface runs; half as much again
    when the heat rises into it (the hot part below, `up` known). A rough
    ranking (the skin, vents and conduction paths are not in it): it keeps
    a hot chip off a cell and two hot parts apart; the cooling block
    (cooling.py) is the check."""
    k = float(heat["conductivity"])
    amb = float(heat["ambient"])
    up = heat.get("up")
    cost = np.zeros(len(T))

    def budget(c):
        if c.get("maxTemp") is not None:
            return max(float(c["maxTemp"]) - amb, 1.0)
        return 60.0 if c.get("watts") else None
    for m in g.members:
        ci = byid[m]
        wi, bi = float(ci.get("watts") or 0.0), budget(ci)
        if not wi and bi is None:
            continue
        pm = T + R @ (np.asarray(meshes[m].bounds).mean(axis=0) - g.pivot)
        hm = np.abs(R) @ (0.5 * np.ptp(np.asarray(meshes[m].bounds), axis=0))
        halves = placed.get("__half__") or {}
        for n, pc in placed.items():
            if n.startswith("__") or n in g.members:
                continue
            cj = byid.get(n) or {}
            wj, bj = float(cj.get("watts") or 0.0), budget(cj)
            d = pc[None, :] - pm
            dist = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
            cu = (d @ np.asarray(up, float)) / dist if up is not None else np.zeros(len(T))
            if wi and bj is not None:          # this part heats that one (above it: worse)
                r = _heat_r(d, hm, halves.get(n))
                cost += wi / bj / (4 * np.pi * k * r * 1e-3) * (1.0 + 0.5 * np.maximum(cu, 0.0))
            if wj and bi is not None:
                r = _heat_r(d, halves.get(n), hm)
                cost += wj / bi / (4 * np.pi * k * r * 1e-3) * (1.0 + 0.5 * np.maximum(-cu, 0.0))
    return float(heat["weight"]) * cost


def _root(cid, byid):
    c = byid.get(cid)
    while c is not None and c.get("installedOn"):
        c = byid[c["installedOn"]]
    return c["id"] if c is not None else cid


def _snap(v):
    k = int(np.argmax(np.abs(v)))
    d = np.zeros(3)
    d[k] = 1.0 if v[k] > 0 else -1.0
    return d


def _pbounds(g, R, t):
    V = g.verts @ R.T + t
    return V.min(axis=0), V.max(axis=0)


def _mouth(o: dict, exterior, centre) -> None:
    """An opening's outward axis and where the exterior's surface would be
    across it (the opening is cut out of the exterior, so it has none
    there): the surface just round its rim, along the axis."""
    from .shapes import sweep
    sh = o["shape"]
    olo, ohi = sh.bounds()
    oc = 0.5 * (np.asarray(olo) + np.asarray(ohi))
    a = -_axis_vec(o["inward"]) if o.get("inward") else _snap(oc - centre)
    o["axis"] = a
    # the room an opening gives runs on through the skin behind it, as the
    # study's skin.openings do (swept `depth` inward)
    depth = float(o.get("depth") or 0.0) + float(o.get("reach") or 0.0)
    o["region"] = sweep(sh, -a, depth) if depth > 0 else sh
    # ... and on out of it, for a part that stands out there (`through`)
    o["throat"] = sweep(sh, a, float(np.linalg.norm(ohi - olo) + np.ptp(np.asarray(exterior.bounds()), axis=0).max()))
    o["plane"] = None
    m = getattr(exterior, "mesh", None)
    if m is None:
        return
    import trimesh
    pts, _ = trimesh.sample.sample_surface(m, 60_000, seed=3)
    d = sh.sdf(pts)
    rim = pts[(d > 0.2) & (d < 3.0)]
    # the rim on the outside of the exterior, facing the way the opening does
    if len(rim):
        h = rim @ a
        rim = rim[h >= np.percentile(h, 50)]
        o["plane"] = float(np.percentile(rim @ a, 90))


def _opening_room(o: dict, pts, e, recess: float):
    """Room inside an opening, up to `recess` short of the exterior's
    surface across it."""
    r = -o.get("region", o["shape"]).sdf(pts)
    if o.get("plane") is not None:
        return np.minimum(r, o["plane"] - float(recess) - pts @ o["axis"])
    return np.minimum(r, -(e + float(recess)))


def _body(mesh):
    """A part's mesh as a shape whose distance holds just outside its grid
    too. Past the four cells round its box a MeshShape answers with the
    distance to the box, at least those four cells: 0.07 mm at the corner
    of a 3 mm magnet that is 0.26 mm away. The grid's own value at its edge,
    less the way from there, bounds it closer."""
    from . import trilerp
    from .shapes import MeshShape

    class _Body(MeshShape):
        def bounds(self):
            # asked at every read, and trimesh checks its whole mesh for changes each time
            if self._box is None:
                self._box = MeshShape.bounds(self)
            return self._box

        def sdf(self, p):
            p = np.asarray(p, float).reshape(-1, 3)
            d = np.asarray(MeshShape.sdf(self, p))
            dist, origin, pitch = self._grid
            if trilerp.many(p, dist, 1) and len(p) < trilerp.MANY:
                return trilerp.past_grid(d, dist, p, origin, pitch, 0.5, *self.bounds(), 4 * pitch, 1.0, 1e-6)
            lo, hi = origin + 0.5 * pitch, origin + (np.asarray(dist.shape) - 0.5) * pitch
            i = np.flatnonzero(((p < lo + 1e-6) | (p > hi - 1e-6)).any(axis=1))
            q = np.clip(p[i], lo + 1e-6, hi - 1e-6)
            w = np.linalg.norm(p[i] - q, axis=1)
            k = np.flatnonzero((w > 0) & (w < 1.0))
            if len(k):
                d = d.copy()
                d[i[k]] = np.maximum(d[i[k]], np.asarray(MeshShape.sdf(self, q[k])) - w[k] - 1e-6)
            return d
    _Body._box = None
    return _Body(mesh)


def _faces_exact(sh, width: float | None = None) -> None:
    """A mesh's distances exact within three of its grid's cells (or `width` mm). Read
    between the grid's nodes a point in a corner still comes out up to a
    third of a cell too near, never too far (`_exact_room`, `exact`)."""
    if getattr(sh, "mesh", None) is not None:
        sh.exact_band(width or 3.0 * float(np.max(sh.mesh.extents)) / sh._GRID_CELLS)


class _Rim:
    """The bead inside the skin round each opening, as room.

    The skin follows every face of the exterior, an opening's cut walls
    included, so it stands a skin thickness proud of the cavity wall all
    round the hole. No maker's case has it (a room sensor's board sits
    0.2 mm inside where it would be), and it is not the wall: the wall is
    what lies within a skin thickness of the exterior's outer faces. `room`
    measures from those alone, near openings no deeper than the skin; a
    longer passage keeps the lining it needs as its wall, beside another
    opening's bead too (a board case's USB port took half the lining of the
    two button holes next to it, and left it torn)."""

    def __init__(self, exterior, skin, op_shapes):
        from .shapes import MeshShape
        self.skin, self.near, self.mesh, self.tree, self.lined = float(skin), [], None, None, None
        m = getattr(exterior, "mesh", None)
        if m is None or not isinstance(exterior, MeshShape):
            return
        F = np.asarray(m.faces)
        drop = np.zeros(len(F), bool)
        cut = {}
        for o, v in op_shapes.items():
            # exact: half a cell of a 41 mm row of air slots' distance grid is 0.13 mm, which took half the cut
            # walls for the exterior's own and refused a board that fits (the room sensor's). The centre too: a face
            # between two slots has its corners on both
            exact = v["shape"].exact_sdf if isinstance(v["shape"], MeshShape) else v["shape"].sdf
            f = (exact(np.asarray(m.vertices, float)) < 0.02)[F].all(axis=1)
            f[f] = exact(np.asarray(m.triangles_center, float)[f]) < 0.02
            cut[o] = f
            drop |= cut[o]
        if not drop.any() or drop.all():
            return
        self.mesh = (np.asarray(m.vertices, float), F[~drop].astype(np.int64))
        lined = np.zeros(len(F), bool)
        for o, f in cut.items():
            if f.any() and self.outer(m.vertices[np.unique(F[f])]).max() <= self.skin + 0.5:
                self.near.append(op_shapes[o]["region"])
            else:
                lined |= f
        if lined.any():
            self.lined = _Rim.__new__(_Rim)
            self.lined.mesh, self.lined.tree = (self.mesh[0], F[lined].astype(np.int64)), None

    def walls(self, p):
        """mm to the faces that keep their skin: the exterior's outer ones and the long passages'."""
        d = self.outer(p)
        return d if self.lined is None else np.minimum(d, self.lined.outer(p))

    def outer(self, p):
        """mm to the exterior's outer faces."""
        try:
            import igl
            p = np.asarray(p, float)
            if not hasattr(igl, "AABB"):
                return np.sqrt(np.maximum(igl.point_mesh_squared_distance(p, *self.mesh)[0], 0.0))
            if self.tree is None:
                # once: the report asks a few points at a time, hundreds of times, and each built the tree again
                self.tree = igl.AABB()
                self.tree.init(*self.mesh)
            return np.sqrt(np.maximum(self.tree.squared_distance(*self.mesh, np.ascontiguousarray(p))[0], 0.0))
        except ImportError:
            import trimesh
            m, p = trimesh.Trimesh(*self.mesh, process=False), np.asarray(p, float).reshape(-1, 3)
            # (a few at a time: trimesh refuses a question with more than 50 million faces to look at)
            return np.concatenate([np.zeros(0)] + [trimesh.proximity.closest_point(m, p[i:i + 2000])[1] for i in range(0, len(p), 2000)])

    def room(self, pts, e):
        out = np.full(len(pts), -np.inf)
        for g in self.near:
            i = np.flatnonzero((np.asarray(e) < 0) & (np.asarray(e) > -2.0 * self.skin - 1.0) & (out == -np.inf))
            i = i[g.sdf(pts[i]) < self.skin + 1.0]
            if len(i):
                out[i] = self.walls(pts[i]) - self.skin
        return out


    def bead(self, exterior, step=0.25):
        """The beads themselves, one closed mesh an opening: what of the skin is further than its thickness from the
        exterior's outer faces. Drawn on a `step` mm grid of exact distances, so it leaves the wall whole to a few
        hundredths of a millimetre. It runs two steps out into the opening, where there is nothing to cut: ended on the
        opening's own wall, the corner the grid rounds was the rim (a pendant's, ragged by 0.07 mm)."""
        import trimesh
        from skimage import measure
        out = []
        for g in self.near:
            lo, hi = (np.asarray(v, float) + a * (self.skin + 1.0) for v, a in zip(g.bounds(), (-1.0, 1.0)))
            elo, ehi = exterior.bounds()
            lo, hi = np.maximum(lo, elo - 1.0), np.minimum(hi, ehi + 1.0)
            n = np.ceil((hi - lo) / step).astype(int) + 1
            ax = [lo[i] + np.arange(n[i]) * step for i in range(3)]
            P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
            e = exterior.sdf(P)
            v = np.full(len(P), 1.0)
            i = np.flatnonzero((e < 4 * step) & (e > -self.skin - 2 * step) & (g.sdf(P) < self.skin + 1.0))
            if not len(i):
                continue
            v[i] = np.maximum(self.skin + 0.02 - self.walls(P[i]), e[i] - 2 * step)
            # past the skin's own depth it is cavity: cut there too, or a film of it stays
            j = np.flatnonzero((e <= -self.skin - 2 * step) & (g.sdf(P) < self.skin + 1.0))
            v[j] = -step
            v = v.reshape(n)
            v[[0, -1]] = v[:, [0, -1]] = v[:, :, [0, -1]] = step
            if v.min() >= 0:
                continue
            # a node on the surface itself gives triangles of no area, which open the mesh when its corners are merged
            v = np.where(np.abs(v) < 0.02 * step, 0.02 * step, v)
            V, F, _, _ = measure.marching_cubes(v, level=0.0, spacing=(step,) * 3)
            m = trimesh.Trimesh(V + lo, F[:, ::-1], process=True)
            if m.volume < 0:
                m.invert()
            out.append(m)
        return out


def _through_room(op_shapes: dict, through, pts, e, pad: float | None = None):
    """Room for a part that looks or stands out of the openings `through`:
    in them, on out along them, and outside the exterior past their mouths
    (not in another opening's pocket, which is outside it too). `pad`: a point
    that many mm or more outside an opening's way reads as -pad there, unasked:
    a cavity's ten million cells, of which ten sockets' ways hold a few in a hundred."""
    e = np.asarray(e, float)
    r = np.full(len(pts), -np.inf)
    for o in through:
        v = op_shapes[o]
        r = np.maximum(r, e if v.get("plane") is None else np.minimum(e, pts @ v["axis"] - v["plane"]))
        for way in (v["region"], v["throat"]):
            if pad is None:
                r = np.maximum(r, -way.sdf(pts))
                continue
            lo, hi = way.bounds()
            near = np.ones(len(pts), bool)
            for k in range(3):
                near &= (pts[:, k] > lo[k] - pad) & (pts[:, k] < hi[k] + pad)
            r = np.maximum(r, -float(pad))
            r[near] = np.maximum(r[near], -way.sdf(pts[near]))
    return r


def _ease(room, pts, t, need: float, B, reach: float):
    """The pose near `t` with the most room, stopping at `need`: (t, its
    room). A grid can only propose where a part goes when the part has less
    play than a cell. `room(points)` is exact; B's rows are the directions the part
    may slide. Each step is the small move that raises the least room most,
    from the gradients at the nearest points (a linear programme), kept
    only when the exact room of every point says so. Where that ends a little short, it goes on from a step to either side:
    a socket's rim just inside the edge of its hole had to lose 0.02 mm on its way out of it, to where the whole board had 0.26."""
    t0 = np.asarray(t, float)
    t, w = _climb(room, pts, t0, t0, need, B, reach)
    if need - 0.25 * reach < w < need:
        near = pts[room(pts + t) < reach]               # (no step below takes the others to the wall)
        asides = [t + s * 0.25 * reach * b for b in B for s in (-1.0, 1.0)]
        asides = [a for a in asides if np.abs((a - t0) @ B.T).max() <= reach]
        for _, _, a in sorted((-float(room(near + a).min()), n, a) for n, a in enumerate(asides))[:2]:
            t1, w1 = _climb(room, pts, a, t0, need, B, reach)
            if w1 > w:
                t, w = t1, w1
            if w >= need:
                break
    return t, w


def _climb(room, pts, t, t0, need: float, B, reach: float):
    """`_ease` from `t`, no further than `reach` from `t0`, until no small move makes more room."""
    from scipy.optimize import linprog
    r = room(pts + t)
    w, trust, k = float(r.min()), 0.5 * reach, len(B)
    for _ in range(40):
        if w >= need or trust < 0.004:
            break
        i = np.flatnonzero(r < min(w, need) + 2.0 * trust)
        if len(i) > 500:
            i = i[np.argpartition(r[i], 500)[:500]]
        q = pts[i] + t
        J = np.column_stack([(room(q + 0.01 * b) - room(q - 0.01 * b)) / 0.02 for b in B])
        off = (t - t0) @ B.T
        # (each slide as its way forth less its way back: the shortest of all the moves that make as much room, as in
        # `_ease_all`. A part short of room one way went 0.5 mm along the other two as well, for nothing)
        lim = [(max(-trust, -reach - o), min(trust, reach - o)) for o in off]
        lp = linprog(np.r_[np.full(2 * k, 1e-3), -1.0], A_ub=np.column_stack([-J, J, np.ones(len(i))]), b_ub=r[i],
                     bounds=[(max(a, 0.0), max(z, 0.0)) for a, z in lim] + [(max(-z, 0.0), max(-a, 0.0)) for a, z in lim]
                     + [(None, need + 0.02)])
        if lp.status != 0:
            break
        t1 = t + (lp.x[:k] - lp.x[k:2 * k]) @ B
        r1 = room(pts + t1)
        if float(r1.min()) > w + 1e-4:
            gain = float(r1.min()) - w
            t, r, w = t1, r1, float(r1.min())
            trust *= 1.5 if gain > 0.5 * trust else 1.0
        else:
            trust *= 0.4
    return t, w


def _exact_room(pts, exterior, skin, op_shapes, fixed, given_shapes, others, opening=None, recess=0.3, slack=0.0,
                through=(), rim=None, exact=None, pad=None):
    """Exact room (mm) at points: off the cavity wall, fixed geometry, given
    parts and other placed parts; an opening adds room inside it (`opening`,
    the part's own, `slack` mm more: what it may come closer to its walls
    than to anything else; `through`, those it may stand out of; rim: a _Rim, the bead round
    each opening counted as room; pad: as _through_room; exact: mm of room under which the skin's
    distance is read off the exterior's faces, not its grid, which in a
    corner between nodes comes out up to a third of a cell too near)."""
    e = exterior.sdf(pts)
    if exact is not None and getattr(exterior, "mesh", None) is not None:
        cell = float(np.max(exterior.mesh.extents)) / exterior._GRID_CELLS
        i = np.flatnonzero((-(e + skin) < exact) & (-(e + skin) > exact - cell))
        if len(i):
            e = np.array(e, float)
            e[i] = exterior.exact_sdf(np.asarray(pts, float)[i], grid_sign=e[i])
    r = -(e + skin)
    for o in op_shapes.values():
        r = np.maximum(r, _opening_room(o, pts, e, 0.3))
    if opening is not None:
        r = np.maximum(r, _opening_room(op_shapes[opening], pts, e, recess + slack) + slack)
    if through:
        r = np.maximum(r, _through_room(op_shapes, through, pts, e, pad))
    if rim is not None:
        r = np.maximum(r, rim.room(pts, e))
    for _, sh in fixed:
        r = np.minimum(r, sh.sdf(pts))
    for sh in given_shapes.values():
        r = np.minimum(r, sh.sdf(pts))
    for fn in others:
        r = np.minimum(r, fn(pts))
    return r


def _off(o, g, RT):
    """The room group g has off group o placed by RT, less what o asks for over g's own margin: each keeps its clearance,
    whichever went in first (a cell that asked for 1.8 mm had a motor put 0.97 mm from it, which asked for 0.5)."""
    more = max(o.margin - g.margin, 0.0)
    return lambda p: o.held_sdf(*RT, p) - more


def _posts_sdf(posts, p):
    """Distance from points to the nearest of some capped cylinders, [(from, to, radius)]; inf for none."""
    p, out = np.asarray(p, float), np.full(len(p), np.inf)
    for a, b, r in posts:
        ax = b - a
        long = np.linalg.norm(ax)
        ax = ax / long
        z = (p - a) @ ax
        side, end = np.linalg.norm((p - a) - z[:, None] * ax, axis=1) - r, np.abs(z - 0.5 * long) - 0.5 * long
        out = np.minimum(out, np.hypot(np.maximum(side, 0.0), np.maximum(end, 0.0)) + np.minimum(np.maximum(side, end), 0.0))
    return out


def _free_posts(holes, own, given, pad: float) -> list:
    """Of each hole's posts (shells.screw_ways) those where no given part and nothing of its own board (`own`, a distance)
    stands in the way, for one that does leaves the hole without its screw whatever goes in later. pad: mm a screw's post
    keeps to a part over what the parts keep to each other."""
    out = []
    for hole in holes:
        free = True
        for a, b, r in hole:
            n = (b - a) / np.linalg.norm(b - a)
            x = np.cross(n, np.eye(3)[int(np.argmin(np.abs(n)))])
            x, y = x / np.linalg.norm(x), np.cross(n, x / np.linalg.norm(x))
            q = np.vstack([a + s * (b - a) + 0.5 * k * r * (np.cos(w) * x + np.sin(w) * y)
                           for s in np.linspace(0.05, 0.95, 20) for k in (1, 2) for w in np.arange(16) * np.pi / 8])
            free &= bool((own(q) > 0.05).all()) and all(bool((sh.sdf(q) > pad).all()) for sh in given)
        if free:
            out += [(a, b, r + pad) for a, b, r in hole]
    return out


def _posts_clear(g, R, t, poses, gb) -> bool:
    """Whether every other part keeps its clearance off what g's screws need with g at (R, t)."""
    posts = g.posts(R, t)
    return not posts or all(_posts_sdf(posts, _group_points(gb[k], RT[0]) + RT[1]).min() >= gb[k].margin - 0.021
                            for k, RT in poses.items() if k != g.id)


def _posts_of(g, ways, given, pad: float):
    """g's `posts`: what its screws need where it stands."""
    known = {}

    def posts(R, t):
        key = (*np.round(np.asarray(R), 6).ravel(), *np.round(t, 3))
        if key not in known:
            known[key] = _free_posts(ways(R, t - R @ g.pivot), lambda q: g.sdf(R, t, q), given, pad)
        return known[key]
    return posts


def _group_points(g, R):
    """Dense points of the group turned by R, its cell's room to swell included."""
    v = np.vstack([_dense(g.meshes[m], 0.6) for m in g.members]) - g.pivot
    return np.vstack([v @ R.T + s for s in g.kept(R)])


def _turned_in(g, R, t, G, exterior, skin, op_shapes, fixed, given_shapes, poses, groups_by_id, about):
    """The pose near (R, t) with the most room when the part may also turn a little about the rows of `about`."""
    from .formturns import fit
    others = [_off(groups_by_id[k], g, RT) for k, RT in poses.items()]

    def room(p):
        return _exact_room(p, exterior, skin, op_shapes, fixed, given_shapes, others, None, 0.3 - g.margin, 0.0, g.through,
                           g.rim, g.fine)
    return fit(room, _group_points(g, R), R, t, g.margin, 2.0 * G.h, about)[:2]


def _asked(lr, op_shapes):
    """Where a part lined up with an opening goes: on the opening's middle line, at the depth it is asked to sit. None for any other rule."""
    mouth = op_shapes[lr["opening"]].get("plane") if lr is not None and lr["kind"] == "alignTo" else None
    return None if mouth is None else lr["p0"] - lr["fp"] + (float(mouth) - lr["recess"] - float(lr["p0"] @ lr["axis"])) * lr["axis"]


def _refine(g, R, t, lr, G, exterior, skin, op_shapes, fixed, given_shapes, poses, groups_by_id, rules_g, measure=False):
    """Snap a line rule's face onto its line, then push along the rule's
    direction as far as the exact room allows (up to a grid cell)."""
    pts0 = _group_points(g, R)
    others = [_off(groups_by_id[k], g, RT) for k, RT in poses.items()]
    opening = lr["opening"] if lr is not None and lr["kind"] == "alignTo" else None
    recess = lr["recess"] if lr is not None and lr["kind"] == "alignTo" else 0.3
    mg = g.margin

    sl = mg - lr["fit"] if opening is not None else 0.0

    def room(p):
        return _exact_room(p, exterior, skin, op_shapes, fixed, given_shapes, others, opening, recess - mg, sl, g.through, g.rim,
                           g.fine, pad=2.0)

    few = pts0[::max(len(pts0) // 1500, 1)]

    def ok(tt):
        # most poses asked about are out, and a few points already say so
        # (to a micron, as everywhere below: a light pipe in its hole with 0.020 mm a side read 0.0191, and stayed where it first fitted)
        return float(room(few + tt).min()) >= mg - 1e-3 and float(room(pts0 + tt).min()) >= mg - 1e-3

    t = np.asarray(t, float)
    mouth = op_shapes[opening].get("plane") if opening is not None else None
    short = (lambda tt: np.inf) if mouth is None else lambda tt: float(mouth) - recess - float((tt + lr["fp"]) @ lr["axis"])
    if short(t) < 0:
        # no further out than it is asked to sit: a watch's socket, asked 1.9 mm in, went out to 0.4, and its board into the buttons' places
        t = t + short(t) * lr["axis"]
    if lr is not None:
        fpw = t + lr["fp"]
        rel = fpw - lr["p0"]
        lat = rel - (rel @ lr["axis"]) * lr["axis"]
        # on the line first, and back along it as far as that takes: a socket
        # off its opening's middle is wrong at any depth
        for back in G.h * np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0]):
            if ok(t - lat - back * lr["axis"]):
                t = t - lat - back * lr["axis"]
                break
        else:
            t = t - lat
    if G.h < short(t) < np.inf and not measure:
        # where it is asked to sit, a hair off the opening's middle, before it stays more than a cell back: a watch's button, its hole
        # told 0.06 mm too near the display, went 17 mm back into the middle of the watch for want of it
        at, w = _ease(room, pts0, t + short(t) * lr["axis"], mg, np.eye(3), 0.75 * G.h)
        if w >= mg - 1e-3:
            return at, True
    pushes = []
    if lr is not None:
        pushes.append(lr["axis"])
    for _, c in rules_g:
        # a part lined up with an opening or a press point stays on its line
        if c.get("against") is not None and lr is None:
            pushes.append(_axis_vec(c["against"]))
    if not ok(t):
        # the grid is about a cell out: the exact room says which way, for a
        # part a rule lines up along its line, and off it (reported, and
        # warned of) only when that finds nothing
        w = -np.inf
        if lr is not None:
            t, w = _ease(room, pts0, t, mg, np.atleast_2d(lr["axis"]), 2.0 * G.h)
        if w < mg - 1e-3 and not (measure and lr is not None):
            t, w = _ease(room, pts0, t, mg, np.eye(3), 2.0 * G.h if lr is None else 0.75 * G.h)
        if measure:
            return t, w
        if w < mg - 1e-3:
            return t, False
        mg = min(mg, w)
    if measure:
        return t, mg
    for i, d in enumerate(pushes):
        # into its opening as far as the exact room allows: the recess
        # stops it (the grid may have left it short of the opening's mouth)
        reach = 3 * G.h if not (i == 0 and opening is not None) else min(30 * G.h, max(short(t), 0.0))
        # (to a few microns: a stack from one opening to the other, a light, a board, its cell and the charger's contacts, has
        # 0.1 mm in all to spare)
        step, moved = 0.5 * G.h, 0.0
        while step > 0.004 and moved < reach:
            if moved + step <= reach and ok(t + step * d):
                t = t + step * d
                moved += step
            else:
                step *= 0.5
    return t, True


def _ease_all(poses, gb, ways, lines, G, exterior, skin, op_shapes, fixed, given_shapes):
    """The parts at `poses` moved together until each has its clearance, or None. `_ease` for all of them at once: the
    last part in may lack a tenth of a millimetre that the one before it has to spare. ways: {part: the directions it
    may slide}; lines: {part: its line rule or None}. No part goes further than the two cells the grid can be out by."""
    from scipy.optimize import linprog
    ids, reach = list(poses), 2.0 * G.h
    at = {k: np.asarray(t, float).copy() for k, (_, t) in poses.items()}
    start = {k: v.copy() for k, v in at.items()}
    pts = {k: _group_points(gb[k], poses[k][0]) for k in ids}
    first, n = {}, 0
    for k in ids:
        first[k] = n
        n += len(ways[k])

    def off_wall(k, p):
        g, lr = gb[k], lines[k]
        o = lr["opening"] if lr is not None and lr["kind"] == "alignTo" else None
        return _exact_room(p, exterior, skin, op_shapes, fixed, given_shapes, [], o, lr["recess"] - g.margin if o else 0.3,
                           g.margin - lr["fit"] if o else 0.0, g.through, g.rim, g.margin + 0.02) - g.margin

    def off_part(k, j, p):
        return gb[j].held_sdf(poses[j][0], at[j], p) - max(gb[k].margin, gb[j].margin)

    def read(keep=None):
        """{(part, against): (room past the clearance, points)}, of the points that can matter."""
        out = {}
        for k in ids:
            for j in [None, *(j for j in ids if j != k)]:
                q = pts[k] if keep is None else keep.get((k, j))
                if q is None or not len(q):
                    continue
                r = off_wall(k, q + at[k]) if j is None else off_part(k, j, q + at[k])
                out[k, j] = (r, q)
        return out
    now = read()
    if min(float(r.min()) for r, _ in now.values()) < -reach:
        return None
    keep = {kj: q[r < 4.0 * reach] for kj, (r, q) in now.items()}
    now = read(keep)
    w, trust = min(float(r.min()) for r, _ in now.values()), 0.5 * reach
    for _ in range(60):
        if w >= 0.0 or trust < 0.004:
            break
        A, b = [], []
        for (k, j), (r, q) in now.items():
            i = np.flatnonzero(r < min(w, 0.0) + 4.0 * trust)
            if len(i) > 200:
                i = i[np.argpartition(r[i], 200)[:200]]
            if not len(i):
                continue
            p = q[i] + at[k]
            f = (lambda x, k=k: off_wall(k, x)) if j is None else (lambda x, k=k, j=j: off_part(k, j, x))
            grad = np.column_stack([(f(p + 0.01 * e) - f(p - 0.01 * e)) / 0.02 for e in np.eye(3)])
            row = np.zeros((len(i), n + 1))
            row[:, -1] = 1.0
            row[:, first[k]:first[k] + len(ways[k])] = -grad @ ways[k].T
            if j is not None:
                row[:, first[j]:first[j] + len(ways[j])] = grad @ ways[j].T
            A.append(row)
            b.append(r[i])
        lim = [(max(-trust, -reach - o), min(trust, reach - o)) for k in ids for o in (at[k] - start[k]) @ ways[k].T]
        # each slide as its way forth less its way back: of all the moves that make as much room, the shortest, so a part
        # that is in nobody's way stays where it is (a cell went 1 mm for nothing at a corner of the programme)
        A = np.vstack(A)
        lp = linprog(np.r_[np.full(2 * n, 1e-3), -1.0], A_ub=np.hstack([A[:, :n], -A[:, :n], A[:, n:]]), b_ub=np.concatenate(b),
                     bounds=[(max(a, 0.0), max(z, 0.0)) for a, z in lim] + [(max(-z, 0.0), max(-a, 0.0)) for a, z in lim] + [(None, 0.01)])
        if lp.status != 0:
            break
        was, dx = dict(at), lp.x[:n] - lp.x[n:2 * n]
        at = {k: at[k] + dx[first[k]:first[k] + len(ways[k])] @ ways[k] for k in ids}
        new = read(keep)
        w1 = min(float(r.min()) for r, _ in new.values())
        if w1 > w + 1e-4:
            trust *= 1.5 if w1 - w > 0.5 * trust else 1.0
            now, w = new, w1
        else:
            at = was
            trust *= 0.4
    if w < -1e-3 or min(float(r.min()) for r, _ in read().values()) < -1e-3:
        return None
    return {k: (poses[k][0], at[k]) for k in ids}


def _asks(gb, held) -> tuple:
    """What the parts ask of the form's sides and of each other: ([(id, direction)] of those to be `against` it, [(id,
    the group the other part is in or "", the other part, mm)] of those to be `near`, with the gap between the two under
    which no part of the list could go between them). held: ids a rule keeps on a line, which nothing moves off it."""
    group = {m: k for k in gb for m in gb[k].members}
    sides = [(k, _axis_vec(c["against"])) for k in gb if k not in held for _, c in gb[k].rules if c.get("against") is not None]
    thin = min(float(np.ptp(g.verts, axis=0).min()) for g in gb.values())
    pairs = {(k, group.get(n, ""), n, thin + 2.0 * gb[k].margin) for k in gb for _, c in gb[k].rules for n in c.get("near") or []}
    return sides, sorted(p for p in pairs if p[1] != p[0] and not (p[0] in held and p[1] in held))


def _as_asked(poses, gb, held, G, exterior, skin, op_shapes, fixed, given_shapes) -> bool:
    """Each part pushed to the side it is asked to be `against` (in place), and whether all are as `_asks` has it:
    stopped there by the skin or by what stands in the form, not by another part, and next to those it is to be `near`."""
    sides, pairs = _asks(gb, held)
    for _ in sides:                             # one may wait for the next to make way
        most = 0.0
        for k, _ in sides:
            R, t = poses[k]
            to, fits = _refine(gb[k], R, t, None, G, exterior, skin, op_shapes, fixed, given_shapes,
                               {j: RT for j, RT in poses.items() if j != k}, gb, gb[k].rules)
            if fits:
                poses[k], most = (R, to), max(most, float(np.linalg.norm(to - t)))
        if most < 0.02:
            break
    for k, d in sides:
        g, (R, t) = gb[k], poses[k]
        if float(_exact_room(_group_points(g, R) + t + 0.02 * d, exterior, skin, op_shapes, fixed, given_shapes, [], None, 0.3,
                             0.0, g.through, g.rim, g.fine).min()) >= g.margin:
            return False
    for k, of, n, gap in pairs:
        p = _group_points(gb[k], poses[k][0]) + poses[k][1]
        if of:
            sh, p = gb[of].shapes()[gb[of].members.index(n)], (p - poses[of][1]) @ poses[of][0]
        elif n in given_shapes:
            sh = given_shapes[n]
        else:
            continue
        if float(sh.sdf(p).min()) >= gap:
            return False
    return True


def _snug(g, R, t, free, G, exterior, skin, op_shapes, fixed, given_shapes, poses, groups_by_id):
    """The group slid along each free axis onto the nearer of what is each side of it there, where that is within the
    two cells the grid can be out by: to its clearance, by exact distances."""
    pts = _group_points(g, R)
    few = pts[::max(len(pts) // 1500, 1)]
    others = [_off(groups_by_id[k], g, RT) for k, RT in poses.items()]

    def least(p):
        return float(_exact_room(p, exterior, skin, op_shapes, fixed, given_shapes, others, None, 0.3, 0.0, g.through, g.rim,
                                 g.fine).min())
    need = min(g.margin, least(pts + t)) - 1e-6
    for a in free:
        ways = []
        for sg in (-1.0, 1.0):
            d, s, step = sg * np.eye(3)[a], 0.0, 0.5 * G.h
            while step > 0.01 and s < 2.0 * G.h:
                if least(few + t + (s + step) * d) >= need and least(pts + t + (s + step) * d) >= need:
                    s += step
                else:
                    step *= 0.5
            if s < 2.0 * G.h:
                ways.append((s, d))
        if ways:
            s, d = min(ways, key=lambda w: w[0])
            t = t + s * d
    return t


def _least(sh, pts, d, most: float = 2.0) -> float:
    """The least of distances d (sh.sdf at pts), read off the mesh's own
    faces at the points a cell of its grid could have misjudged: between
    nodes the grid reads up to a third of a cell too near at an edge, enough
    to report a gap under the clearance the part really has. Gaps over
    `most` mm stay as the grid reads them."""
    low = float(d.min())
    if low > most or getattr(sh, "mesh", None) is None:
        return low
    i = np.flatnonzero(d < low + float(np.max(sh.mesh.extents)) / sh._GRID_CELLS)
    if len(i) > 2000:
        i = i[np.argpartition(d[i], 2000)[:2000]]
    return float(sh.exact_sdf(pts[i], grid_sign=d[i]).min())


def _askew(R) -> tuple:
    """(degrees a part is turned from the nearest quarter turn, what about: an axis by name, or a direction)."""
    Q = np.asarray(R) @ max(_R24, key=lambda K: float(np.sum(R * K))).T
    a = float(np.degrees(np.arccos(np.clip(0.5 * (np.trace(Q) - 1.0), -1.0, 1.0))))
    v = np.array([Q[2, 1] - Q[1, 2], Q[0, 2] - Q[2, 0], Q[1, 0] - Q[0, 1]])
    v = v / max(float(np.linalg.norm(v)), 1e-12)
    k = int(np.argmax(np.abs(v)))
    return a, "xyz"[k] if np.degrees(np.arccos(min(abs(float(v[k])), 1.0))) * np.sin(np.radians(a)) < 0.05 else np.round(v, 4).tolist()


def _layout(s, gb, byid, meshes, given, exterior, skin, op_shapes, fixed, given_shapes, members):
    """A finished layout: each component's matrix, and its measured room."""
    out = {}
    for gid, (R, t) in s["poses"].items():
        g = gb[gid]
        M = np.eye(4)
        M[:3, :3] = R
        M[:3, 3] = t - R @ g.pivot
        for m in g.members:
            out[m] = {"group": gid, "rotation": np.round(R, 9).tolist(), "translation": np.round(t - R @ g.pivot, 4)
                      .tolist(), "matrix": np.round(M, 9).tolist(), "auto": True}      # 6 places left a slant no rotation
            off, about = _askew(R)
            if off > 0.05:
                out[m]["askew"] = {"degrees": round(off, 2), "about": about}
    for gid in given:
        for m in members(gid):
            out[m] = {"group": gid, "rotation": np.eye(3).tolist(), "translation": [0.0, 0.0, 0.0],
                      "matrix": np.eye(4).tolist(), "auto": False}
    # measured room per component: to the cavity wall and to every other part
    placed = {}
    for m, rec in out.items():
        mm = meshes[m].copy()
        mm.apply_transform(np.asarray(rec["matrix"]))
        placed[m] = mm
    shapes = {m: _body(mm) for m, mm in placed.items()}
    for m, rec in out.items():
        pts = _dense(placed[m], 0.5)
        wall = -(exterior.sdf(pts) + skin)
        # into an opening is not a clash with the wall
        inside_op = np.zeros(len(pts), bool)
        for o in op_shapes.values():
            inside_op |= o.get("region", o["shape"]).sdf(pts) <= 0
        # a part placed by hand stands out of its openings as a placed one does
        thr = (gb[rec["group"]].through if gb.get(rec["group"]) is not None
               else sorted({o for k in members(rec["group"]) for o in byid[k].get("through") or []}))
        if thr:
            inside_op |= _through_room(op_shapes, thr, pts, exterior.sdf(pts)) >= 0
        g_ = rec["group"]
        rim, clear_ = (gb[g_].rim, gb[g_].margin) if gb.get(g_) is not None else (None, 0.0)
        if gb.get(g_) is None and (wall[~inside_op] < 0).any():
            # placed by hand into the bead round an opening: that room is taken off the skin for it too
            rim = _Rim(exterior, skin, op_shapes)
            rim = rim if rim.near else None
        if rim is not None:
            w_ = rim.room(pts, exterior.sdf(pts))
            # where the bead stands nearer than the part's clearance: what
            # the enclosure takes off it, and the box that happens in
            i = np.flatnonzero(~inside_op & (wall < clear_) & (w_ > wall + 0.02))
            if len(i):
                rec["intoRim"] = {"mm": round(float(clear_ - wall[i].min()), 3), "clearance": clear_,
                                  "box": [np.round(pts[i].min(axis=0), 3).tolist(), np.round(pts[i].max(axis=0), 3).tolist()]}
            wall = np.maximum(wall, w_)
        wall_room = float(wall[~inside_op].min()) if (~inside_op).any() else float("inf")
        if wall_room < 2.0 and getattr(exterior, "mesh", None) is not None:
            # as _least, for the skin, less what the bead gives
            i = np.flatnonzero(~inside_op & (wall < wall_room + float(np.max(exterior.mesh.extents))
                                             / exterior._GRID_CELLS))
            i = i if len(i) <= 2000 else i[np.argpartition(wall[i], 2000)[:2000]]
            w_ = -(exterior.exact_sdf(pts[i]) + skin)
            wall_room = float((w_ if rim is None else np.maximum(w_, rim.room(pts[i], -(w_ + skin)))).min())
        outside = float(exterior.sdf(pts).max())
        nb = {}
        g = rec["group"]
        for n, sh in shapes.items():
            if n == m or out[n]["group"] == g:
                continue
            nb[n] = _least(sh, pts, sh.sdf(pts))
        fx = {fid: float(sh.sdf(pts).min()) for fid, sh in fixed}
        lo, hi = placed[m].bounds
        rec.update({"bounds": [np.round(lo, 3).tolist(), np.round(hi, 3).tolist()],
                    "centre": np.round(0.5 * (lo + hi), 3).tolist(),
                    "roomToSkin": round(wall_room, 3), "beyondExterior": round(max(outside, 0.0), 3),
                    "roomToParts": {k: round(v, 3) for k, v in sorted(nb.items(), key=lambda kv: kv[1])[:4]},
                    **({"roomToFixed": {k: round(v, 3) for k, v in fx.items()}} if fx else {})})
        al = byid[m].get("alignTo") if isinstance(byid[m].get("alignTo"), dict) else None
        o = op_shapes.get(al.get("opening")) if al else None
        if o is not None and o.get("plane") is not None:
            # measured: how far the part's outermost point stands back from
            # the exterior across the opening (the brief's `recess`)
            rec["recess"] = round(float(o["plane"] - (pts @ o["axis"]).max()), 3)
            rec["recessAsked"] = float(al.get("recess", 0.3))
            # and how far its face is off the opening's middle, and the room
            # each side of it there (less than nothing: wider than its opening)
            olo, ohi = (np.asarray(v, float) for v in o["shape"].bounds())
            f = _face_point(np.asarray(placed[m].vertices), o["axis"])
            k = int(np.argmax(np.abs(o["axis"])))
            v = np.asarray(placed[m].vertices)
            fr = v[(v @ o["axis"]) >= (v @ o["axis"]).max() - 0.3]
            half = 0.5 * np.ptp(fr, axis=0)
            rec["port"] = {"opening": al["opening"],
                           "offset": {"xyz"[a]: round(float(f[a] - 0.5 * (olo[a] + ohi[a])), 3) for a in range(3) if a != k},
                           "gapEachSide": {"xyz"[a]: round(float(0.5 * (ohi[a] - olo[a]) - half[a]), 2)
                                           for a in range(3) if a != k}}
    mass = sum(float(byid[m].get("mass") or 0.0) for m in out)
    com = None
    if mass > 0:
        com = sum(float(byid[m].get("mass") or 0.0) * np.asarray(out[m]["centre"]) for m in out) / mass
    return {"cost": round(float(s["cost"]), 3), "components": out, "mass": round(mass, 5),
            "centerOfMass": None if com is None else np.round(com, 3).tolist(), "meshes": placed,
            # their distance grids, for the report and the next layout (a part placed the same is not gridded again)
            "bodies": shapes}


# --- assembly paths in configuration space ---------------------------------

_DIRS = [np.array(v, float) for v in ([0, 0, -1], [0, 0, 1], [-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0])]


# most cells insertion_path's grid may have (the exterior and the part's
# size round it); past it the pitch grows
_PATH_CELLS = 12_000_000


def insertion_path(part_sdf, part_bounds, obstacles_sdf, exit_bounds, *, pitch: float = 0.4, tol: float = 0.25,
                   max_legs: int = 4, hint=None) -> dict | None:
    """The way a part gets from where it sits to outside the exterior's
    bounds, in at most `max_legs` straight axis-aligned legs, or None.

    Every translation of the part is tested at once on a grid (the part's
    cells cross-correlated with the blocked cells by FFT: zero overlap is a
    free position), then the free positions are flooded outward from where
    the part sits, one straight leg per round, so the first path found has
    the fewest legs. part_sdf / obstacles_sdf: callables on (n, 3) points;
    obstacles_sdf already less the part's own place. The legs come back as
    the part leaves: [(axis name, mm or None for 'on out')]."""
    from scipy.signal import fftconvolve

    plo, phi = np.asarray(part_bounds[0], float), np.asarray(part_bounds[1], float)
    elo, ehi = np.asarray(exit_bounds[0], float), np.asarray(exit_bounds[1], float)
    ext = phi - plo
    h = float(pitch)
    # the world grid spans the exterior and the part's own size round it:
    # past _PATH_CELLS cells the pitch grows (a 72 x 96 mm speaker with a
    # 44 mm driver came to 84M cells at 0.4 mm, past 15 GB); the exact
    # check along the legs (enclosure._way_in) does not depend on it
    span = (ehi - elo) + 2.0 * (ext + 2.0 * h + 1.0)
    cells = float(np.prod(span / h))
    if cells > _PATH_CELLS:
        h *= (cells / _PATH_CELLS) ** (1.0 / 3.0)
    # the part's own cells; the world grid is aligned to them
    na = np.ceil(ext / h).astype(int) + 1
    o_c = plo - 0.5 * h * (na * h - ext) / h
    axa = [o_c[i] + (np.arange(na[i]) + 0.5) * h for i in range(3)]
    Q = np.stack(np.meshgrid(*axa, indexing="ij"), -1).reshape(-1, 3)
    A = (part_sdf(Q) <= 0.15 * h).reshape(tuple(na))
    pad = ext + 2.0 * h + 1.0
    m_lo = np.ceil((o_c - (elo - pad)) / h).astype(int)
    m_hi = np.ceil(((ehi + pad) - (o_c + na * h)) / h).astype(int)
    g0 = o_c - m_lo * h
    n = m_lo + na + m_hi
    ax = [g0[i] + (np.arange(n[i]) + 0.5) * h for i in range(3)]
    # blocked cells: the obstacles only inside the exterior's box, a slab
    # at a time
    B = np.zeros(tuple(n), np.float32)
    solid = getattr(obstacles_sdf, "solid", obstacles_sdf)
    ins = [np.nonzero((a >= elo[i] - 0.5) & (a <= ehi[i] + 0.5))[0] for i, a in enumerate(ax)]
    if all(len(v) for v in ins):
        yz = np.stack(np.meshgrid(ax[1][ins[1]], ax[2][ins[2]], indexing="ij"), -1).reshape(-1, 2)
        for i in ins[0]:
            P = np.column_stack([np.full(len(yz), ax[0][i]), yz])
            B[i, ins[1][0]:ins[1][-1] + 1, ins[2][0]:ins[2][-1] + 1] = \
                (-solid(P) > tol).reshape(len(ins[1]), len(ins[2]))
    C = fftconvolve(B, A[::-1, ::-1, ::-1].astype(np.float32), mode="valid")
    del B
    free = C < 0.5
    del C
    k0 = tuple(int(v) for v in m_lo)
    if not free[k0]:
        # where it sits already reads as blocked on the grid: let it start
        free[k0] = True
    # an offset is out when the part's box is clear of the exterior's box
    # (per axis, broadcast: no array of every offset's corners)
    out = np.zeros(free.shape, bool)
    for a in range(3):
        sh = (np.arange(free.shape[a]) - m_lo[a]) * h
        o = (phi[a] + sh < elo[a]) | (plo[a] + sh > ehi[a])
        out |= o.reshape([-1 if j == a else 1 for j in range(3)])
    order = list(range(6))
    if hint is not None:
        hv = _axis_vec(hint) if isinstance(hint, str) else None
        if hv is not None:
            order.sort(key=lambda i: -float(_DIRS[i] @ hv))
    reached = [np.zeros(free.shape, bool)]
    reached[0][k0] = True
    for level in range(1, max_legs + 1):
        prev = reached[-1]
        cur = np.zeros(free.shape, bool)
        per_dir = []
        for i in order:
            d = _DIRS[i]
            a = int(np.argmax(np.abs(d)))
            sgn = int(d[a])
            r = prev.copy()
            L = free.shape[a]
            rng = range(1, L) if sgn > 0 else range(L - 2, -1, -1)
            sl = [slice(None)] * 3
            for j in rng:
                sl[a] = j
                sp = list(sl)
                sp[a] = j - sgn
                r[tuple(sl)] |= r[tuple(sp)] & free[tuple(sl)]
            per_dir.append((i, r))
            cur |= r
        reached.append(cur)
        hit = cur & out
        if hit.any():
            # the exit closest to where the part sits, in the first direction that gets there
            for i, r in per_dir:
                hk = np.argwhere(r & out)
                if len(hk):
                    k = hk[np.argmin(np.abs(hk - np.asarray(k0)).sum(axis=1))]
                    break
            legs = _trace(k, i, reached, per_dir_levels=None, free=free, k0=np.asarray(k0), level=level)
            if legs is None:
                continue
            return {"legs": legs, "pitch": h}
    return None


def _trace(k, i_last, reached, per_dir_levels, free, k0, level):
    """Back from an exit offset to the start: one straight leg per level."""
    legs = []
    cur = np.asarray(k)
    d = _DIRS[i_last]
    for lv in range(level, 0, -1):
        prev = reached[lv - 1]
        found = None
        dirs = [d] if lv == level else _DIRS
        for dd in dirs:
            step = -dd.astype(int)
            p = cur.copy()
            steps = 0
            while True:
                if np.any(p < 0) or np.any(p >= np.asarray(free.shape)):
                    break
                if prev[tuple(p)] and (lv > 1 or np.array_equal(p, k0)):
                    found = (dd, steps, p)
                    break
                if not free[tuple(p)]:
                    break
                p = p + step
                steps += 1
            if found is not None:
                break
        if found is None:
            return None
        dd, steps, p = found
        legs.append((dd, steps))
        cur = p
        if lv > 1:
            # the leg before must end here: pick any direction reaching it next round
            pass
    legs.reverse()
    return legs


# --- assembly paths with a tilt ---------------------------------------------

def _route(mask, src, dst):
    """The shortest way through the True cells of `mask` (6-connected) from
    cell `src` to the nearest True cell of `dst`: the cells in order, or
    None. A breadth-first front, kept as index arrays."""
    shape = np.asarray(mask.shape)
    src = tuple(int(v) for v in src)
    if dst[src]:
        return [np.asarray(src)]
    seen = np.full(mask.shape, -1, np.int32)
    seen[src] = 0
    front = np.asarray([src])
    steps = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    level, hit = 0, None
    while len(front) and hit is None:
        level += 1
        nb = (front[:, None, :] + steps[None]).reshape(-1, 3)
        nb = nb[np.all((nb >= 0) & (nb < shape), axis=1)]
        nb = nb[mask[nb[:, 0], nb[:, 1], nb[:, 2]] & (seen[nb[:, 0], nb[:, 1], nb[:, 2]] < 0)]
        if not len(nb):
            return None
        nb = np.unique(nb, axis=0)
        seen[nb[:, 0], nb[:, 1], nb[:, 2]] = level
        at = dst[nb[:, 0], nb[:, 1], nb[:, 2]]
        if at.any():
            hit = nb[at][np.argmin(np.abs(nb[at] - np.asarray(src)).sum(axis=1))]
        front = nb
    if hit is None:
        return None
    path = [hit]
    cur = hit
    for lv in range(level - 1, -1, -1):
        nb = cur + steps
        nb = nb[np.all((nb >= 0) & (nb < shape), axis=1)]
        nb = nb[seen[nb[:, 0], nb[:, 1], nb[:, 2]] == lv]
        # keep going the way it was going: fewer corners for the same length
        if len(path) > 1:
            going = path[-2] - path[-1]
            straight = [q for q in nb if np.array_equal(cur - q, going)]
            cur = straight[0] if straight else nb[0]
        else:
            cur = nb[0]
        path.append(cur)
    return path[::-1]


class _TiltSearch:
    """insertion_motion about one axis: the grid, its layers of free
    positions (one per tilt step, computed when reached) and the breadth-
    first search over the layers' connected regions, a depth at a time."""

    def __init__(self, a, part_sdf, plo, phi, obstacles_sdf, elo, ehi, pitch, tol, max_tilt, cells, min_step,
                 max_nodes, thin, snug, room):
        from scipy import fft as sfft

        from .motion import rotation
        self.a, self.part_sdf, self.plo, self.phi, self.elo, self.ehi = a, part_sdf, plo, phi, elo, ehi
        self.rot = lambda deg: rotation(np.eye(3)[a], deg)
        self.c = 0.5 * (plo + phi)
        self.corners = np.array([[x, y, z] for x in (plo[0], phi[0]) for y in (plo[1], phi[1])
                                 for z in (plo[2], phi[2])])
        # the box the part stays in however it is tilted about this axis
        vlo, vhi = plo.copy(), phi.copy()
        for deg in np.linspace(-max_tilt, max_tilt, 31):
            lo_, hi_ = self.turned_box(deg)
            vlo, vhi = np.minimum(vlo, lo_), np.maximum(vhi, hi_)
        ext = vhi - vlo
        h = float(pitch)
        # one cell per position the part can be at: the exterior's box and
        # the tilted part's size once round it (the blocked cells' array
        # wraps: past the box it is empty either way)
        span = (ehi - elo) + ext + 2.0 * (2.0 * h + 1.0)
        n_cells = float(np.prod(span / h))
        if n_cells > cells:
            h *= (n_cells / cells) ** (1.0 / 3.0)
        self.h = h
        # which cells are the part. snug: those whose centre is in it (a
        # hair over), so it passes any gap it truly passes, and on a coarse
        # grid some it does not: a thin board's edge can sit in a thin lip
        # with no cell centre in both. Not snug: every cell within half a
        # cell of it (and `room` mm more), which no wall slips through and
        # a gap under about half a cell stops: the route found has that
        # much room to spare. A part thinner than a cell is never snug
        self.thr = 0.15 * h if snug and h <= 0.6 * float((phi - plo).min()) else 0.5 * h + room
        self.na = na = np.ceil(ext / h).astype(int) + 1
        o_c = vlo - 0.5 * (na * h - ext)
        self.Q = np.stack(np.meshgrid(*[o_c[i] + (np.arange(na[i]) + 0.5) * h for i in range(3)], indexing="ij"),
                          -1).reshape(-1, 3)
        pad = ext + 2.0 * h + 1.0
        self.m_lo = m_lo = np.ceil((o_c - (elo - pad)) / h).astype(int)
        m_hi = np.ceil(((ehi + pad) - (o_c + na * h)) / h).astype(int)
        g0 = o_c - m_lo * h
        n = m_lo + m_hi + 1
        ax = [g0[i] + (np.arange(n[i]) + 0.5) * h for i in range(3)]
        B = np.zeros(tuple(n), np.float32)
        solid = getattr(obstacles_sdf, "solid", obstacles_sdf)
        # a wall counts where a cell centre is deeper in it than the
        # tolerance: a wall thinner than a cell plus twice that has no such
        # centre in some rows and the part steps through it (a 1 mm skin on
        # 0.9 mm cells). The depth asked for shrinks so the thinnest wall
        # always shows
        btol = min(tol, 0.5 * (thin - h))
        ins = [np.nonzero((a_ >= elo[i] - 0.5) & (a_ <= ehi[i] + 0.5))[0] for i, a_ in enumerate(ax)]
        if all(len(v) for v in ins):
            yz = np.stack(np.meshgrid(ax[1][ins[1]], ax[2][ins[2]], indexing="ij"), -1).reshape(-1, 2)
            for i in ins[0]:
                P = np.column_stack([np.full(len(yz), ax[0][i]), yz])
                B[i, ins[1][0]:ins[1][-1] + 1, ins[2][0]:ins[2][-1] + 1] = \
                    (-solid(P) > btol).reshape(len(ins[1]), len(ins[2]))
        self.fshape = [sfft.next_fast_len(int(v), real=True) for v in n]
        self.FB = sfft.rfftn(B, self.fshape, workers=-1)
        del B
        self.valid = tuple(slice(0, int(n[i])) for i in range(3))
        self.k0 = tuple(int(v) for v in m_lo)
        # the tilt step: the part's farthest point moves about a cell
        reach = float(np.linalg.norm(0.5 * (phi - plo)))
        self.dstep = float(np.clip(np.degrees(h / max(reach, 1e-9)), min_step, 6.0))
        self.K = int(np.floor(max_tilt / self.dstep + 1e-9))
        self.shifts = [(np.arange(self.valid[i].stop) - m_lo[i]) * h for i in range(3)]
        self.layers = {}
        self.max_nodes = max_nodes
        L0 = self.layer(0)
        start = (0, int(L0["lab"][self.k0]))
        self.parent = {start: None}
        self.entry = {start: np.asarray(self.k0)}
        self.leave = {}
        self.front = [start]
        self.goal = None

    def turned_box(self, deg):
        q = (self.corners - self.c) @ self.rot(deg).T + self.c
        return q.min(axis=0), q.max(axis=0)

    def layer(self, k):
        from scipy import fft as sfft
        from scipy import ndimage
        if k in self.layers:
            return self.layers[k]
        R = self.rot(k * self.dstep) if k else np.eye(3)
        A = (self.part_sdf((self.Q - self.c) @ R + self.c) <= self.thr).reshape(tuple(self.na)).astype(np.float32)
        C = sfft.irfftn(self.FB * np.conj(sfft.rfftn(A, self.fshape, workers=-1)), self.fshape,
                        workers=-1)[self.valid]
        free = C < 0.5
        del C
        if not k:
            free[self.k0] = True          # where it sits may read as blocked on the grid: let it start
        lo_, hi_ = self.turned_box(k * self.dstep) if k else (self.plo, self.phi)
        out = np.zeros(free.shape, bool)
        for i in range(3):
            o = (hi_[i] + self.shifts[i] < self.elo[i]) | (lo_[i] + self.shifts[i] > self.ehi[i])
            out |= o.reshape([-1 if j == i else 1 for j in range(3)])
        lab, _ = ndimage.label(free)
        self.layers[k] = {"lab": lab, "obj": ndimage.find_objects(lab), "out": out,
                          "outs": set(np.unique(lab[out]).tolist()) - {0}}
        return self.layers[k]

    def advance(self) -> bool:
        """One depth of the search (one more tilt step from where it sits).
        True while there is more to search and no way out yet."""
        from scipy import ndimage
        ball = np.ones((3, 3, 3), bool)
        nxt = []
        for node in self.front:
            k, l = node
            L = self.layers[k]
            if l in L["outs"]:
                self.goal = node
                return False
            if len(self.parent) > self.max_nodes:
                continue
            sl = tuple(slice(max(s.start - 1, 0), min(s.stop + 1, L["lab"].shape[i]))
                       for i, s in enumerate(L["obj"][l - 1]))
            off = np.array([s.start for s in sl])
            mine = L["lab"][sl] == l
            near = ndimage.binary_dilation(mine, ball)
            mine_idx = None
            for k2 in (k + 1, k - 1):
                if abs(k2) > self.K:
                    continue
                lab2 = self.layer(k2)["lab"][sl]
                for l2 in np.unique(lab2[near & (lab2 > 0)]).tolist():
                    node2 = (k2, int(l2))
                    if node2 in self.parent:
                        continue
                    # in at the cell nearest where this region was entered;
                    # out of this region at the cell beside it
                    cand = np.argwhere(near & (lab2 == l2)) + off
                    e2 = cand[np.argmin(np.abs(cand - self.entry[node]).sum(axis=1))]
                    if mine_idx is None:
                        mine_idx = np.argwhere(mine) + off
                    x = mine_idx[np.abs(mine_idx - e2).max(axis=1) <= 1]
                    x = x[np.argmin(np.abs(x - e2).sum(axis=1))]
                    self.parent[node2] = node
                    self.entry[node2] = e2
                    self.leave[node2] = x
                    nxt.append(node2)
        self.front = nxt
        return bool(nxt)

    def way(self):
        """The route to the goal: [(degrees, t)] a cell or a tilt step apart."""
        chain = [self.goal]
        while self.parent[chain[-1]] is not None:
            chain.append(self.parent[chain[-1]])
        chain.reverse()
        way = []
        for i, node in enumerate(chain):
            k, l = node
            L = self.layers[k]
            mask = L["lab"] == l
            if i + 1 < len(chain):
                dst = np.zeros(mask.shape, bool)
                dst[tuple(self.leave[chain[i + 1]])] = True
            else:
                dst = L["out"] & mask
            cells_ = _route(mask, self.entry[node], dst)
            if cells_ is None:
                return None
            way += [(k * self.dstep, (np.asarray(q) - self.m_lo) * self.h) for q in cells_]
        return way


def insertion_motion(part_sdf, part_bounds, obstacles_sdf, exit_bounds, *, pitch: float = 0.5, tol: float = 0.25,
                     max_tilt: float = 45.0, cells: int = 2_000_000, min_step: float = 1.5, max_nodes: int = 400,
                     axes=(0, 1, 2), thin: float = 1.0, snug: bool = True, room: float = 0.0) -> dict | None:
    """A way out for a part that has to turn: where it sits to outside the
    exterior's bounds through positions and tilts together, or None.

    insertion_path tests every translation of the part as it sits. Here
    the same test (the part's cells against the blocked cells, by FFT) is
    made for the part tilted about an axis through its centre, a step at a
    time up to `max_tilt` degrees, each tilt a layer of free positions.
    Within a layer the part slides; between neighbouring layers it turns a
    step where it is (a cell's slack either way, so a pivot about an edge
    is a staircase of small turns and slides). The layers' connected
    regions are searched breadth first from where the part sits, the three
    axes a tilt step in turn, so the way out found has the least tilting,
    and a layer is only computed when the search reaches it: a part that
    cannot begin to turn costs three layers per axis.

    The grid has at most `cells` cells per axis searched (it spans the
    exterior and the tilted part's size round it; past that the pitch
    grows); `thin` is the thinnest wall in the way (mm), which a coarse
    grid must still see. `snug` false counts every cell the part
    touches as the part, grown by `room` mm: a route found that way has
    about half a cell and `room` to spare everywhere, and a gap tighter
    than that reads as shut. Returns {"axis": unit vector, "centre", "pitch", "step", "way":
    [(degrees, t)]}: the part's pose at each cell or tilt step is x =
    R(degrees)(p - centre) + centre + t. The route is a staircase on a
    grid; motion.simplify reduces it to a few slides and pivots, each
    checked exactly."""
    plo, phi = np.asarray(part_bounds[0], float), np.asarray(part_bounds[1], float)
    elo, ehi = np.asarray(exit_bounds[0], float), np.asarray(exit_bounds[1], float)
    live = [_TiltSearch(int(a), part_sdf, plo, phi, obstacles_sdf, elo, ehi, pitch, tol, max_tilt, cells, min_step,
                        max_nodes, thin, snug, room) for a in axes]
    done = None
    while live and done is None:
        for sr in list(live):
            if not sr.advance():
                live.remove(sr)
                if sr.goal is not None:
                    done = sr
                    break
    if done is None:
        return None
    way = done.way()
    if way is None:
        return None
    return {"axis": np.eye(3)[done.a], "centre": done.c, "pitch": done.h, "step": done.dstep, "way": way,
            "tilt": max(abs(w[0]) for w in way)}
