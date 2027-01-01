"""
When a parts list does not fit: the least the form would have to grow.

`placement.place` refuses a part by name, with what it meets and how much is
missing. What a designer can do about it is another number: how much longer,
wider or taller the outside has to be. `least_growth` finds it along each
axis alone and evenly, by placing every part again in forms that much
larger. It answers in millimetres and changes nothing: the exterior handed
in is never touched, and the grown one is never handed back as a design.

**How a form is grown.** Scaling would move every corner radius and port, so
the form is cut across the axis and a straight length is let in, the
section at the cut drawn out (`stretch`). Both ends stay the drawn surfaces
to the last digit; the only new surface is the straight length. The cut goes,
in this order:

1. through no opening and none of the designer's fixed parts, so a port
   stays its own size (where one runs the whole way it gets longer, and the
   answer names it);
2. where the wall runs along the axis, so the length let in carries on from
   it with no crease. On a form that swells and narrows that is its widest
   section. What angle is left is given, `crease` in degrees;
3. where the outline is shortest, which passes by a pocket nobody declared;
4. nearest the middle.

**What it assumes.** Openings, fixed parts, parts placed as drawn and press
points beyond the cut move with the far end, the rest stay with the near
one, and each keeps its size and its place on its own end. The skin,
clearances and rules are the brief's own. "Evenly" lets the same length in
across all three axes.

**The search** (`jointfit.py`) puts all the parts in at once with the
growth as one of the unknowns, and does not depend on where `place` had put
the others. A part a rule lines up with an opening or a press point stays
where `place` put it there; no other rule (`against`, `near`, the costs)
decides the growth, and cables are not laid. A growth reported is one where
every part was put into that form and every clearance read off the faces of
the solids, there and at the next tenth of a millimetre up, which is the
number said; `growth.layout` says where. `atLeast` is there when the parts
are boxes and nothing else is in the form: no layout in the turns allowed
needs less than that. No way is tried beyond the length at which the
parts left out could lie in the new length end to end. `place` can miss a
layout that exists, and then the answer is that everything fits the form as
drawn.

Measured on a rounded box cut down by a known length: tests/test_formgrowth.py.
"""
from __future__ import annotations

import time

import numpy as np

__all__ = ["stretch", "Grown", "best_cut", "least_growth", "enclosure_growth", "say"]

_WAYS = {"x": "x", "y": "y", "z": "z", "evenly": "xyz"}
_WORD = {"x": "along x", "y": "along y", "z": "along z", "evenly": "along x, y and z each"}
# how long a whole answer may take, about: four ways, each a few layouts
SECONDS = 120.0


def _clear_of(levels, c: float) -> float:
    """c, or the middle of the nearest gap between the levels where one lies on it."""
    v = np.unique(np.round(levels, 9))
    if np.abs(v - c).min() > 1e-6 or len(v) < 2:
        return float(c)
    mid = 0.5 * (v[1:] + v[:-1])[np.diff(v) > 4e-6]
    return float(mid[np.argmin(np.abs(mid - c))])


def stretch(mesh, axis: int, at: float, length: float):
    """The closed mesh cut across `axis` at `at`, the far side moved `length`
    mm out and the section between them drawn straight. Every vertex it had
    is kept or moved, none is changed."""
    import trimesh
    V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
    step = np.zeros(3)
    step[axis] = float(length)
    at = _clear_of(V[:, axis], at)
    far = V[:, axis] > at
    n = far[F].sum(axis=1)
    whole = F[(n == 0) | (n == 3)]
    X = F[(n == 1) | (n == 2)]
    out = V + far[:, None] * step
    if not len(X):
        return trimesh.Trimesh(out, whole, process=False)
    # each cut triangle turned so its first corner is the one alone on its side
    lone = np.where(far[X].sum(axis=1) == 1, far[X].argmax(axis=1), (~far[X]).argmax(axis=1))
    a, b, c = (X[np.arange(len(X)), (lone + i) % 3] for i in range(3))
    E = np.sort(np.vstack([np.column_stack([a, b]), np.column_stack([a, c])]), axis=1)
    U, inv = np.unique(E, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    w = (at - V[U[:, 0], axis]) / (V[U[:, 1], axis] - V[U[:, 0], axis])
    cut = V[U[:, 0]] + w[:, None] * (V[U[:, 1]] - V[U[:, 0]])
    cut[:, axis] = at
    near_, far_ = len(V), len(V) + len(U)
    p, q = inv[:len(X)], inv[len(X):]
    mine, other = np.where(far[a], far_, near_), np.where(far[a], near_, far_)
    P, Q, P2, Q2 = p + mine, q + mine, p + other, q + other
    return trimesh.Trimesh(np.vstack([out, cut, cut + step]), np.vstack([
        whole, np.column_stack([a, P, Q]), np.column_stack([b, c, Q2]), np.column_stack([b, Q2, P2]),
        np.column_stack([Q, P, P2]), np.column_stack([Q, P2, Q2])]), process=False)


def _mesh(shape):
    from .shapes import trimesh_from_manifold
    m = getattr(shape, "mesh", None)
    return m if m is not None and not callable(m) else trimesh_from_manifold(shape.to_manifold())


def best_cut(mesh, axis: int, keep_off=(), skin: float = 0.0) -> dict:
    """Where to let a length into the form across `axis`: {at, crease
    (degrees, the wall's angle to the axis there), through (names of
    keep_off's (name, lo, hi) spans it runs through)}. See the docstring."""
    V, T = np.asarray(mesh.vertices, float), np.asarray(mesh.triangles, float)
    nk = np.asarray(mesh.face_normals, float)[:, axis]
    lv = np.unique(np.round(V[:, axis], 6))
    lo, hi = lv[0] + skin, lv[-1] - skin
    # between the mesh's own levels, and beside each thing to keep off
    mid = 0.5 * (lv[1:] + lv[:-1])
    ends = np.array([x for _, a, b in keep_off for x in (a, b)], float)
    gaps = np.unique(np.concatenate([[lo, hi, 0.5 * (lo + hi)], ends]))
    C = np.concatenate([mid, 0.5 * (gaps[1:] + gaps[:-1]), [0.5 * (lo + hi)]])
    C = np.unique(C[(C > lo) & (C < hi)])
    if len(C) > 400:
        C = C[np.linspace(0, len(C) - 1, 400).astype(int)]
    z = T[:, :, axis]
    zlo, zhi = z.min(axis=1), z.max(axis=1)
    rows = []
    for c in (_clear_of(lv, c) for c in C):
        i = np.flatnonzero((zlo < c) & (zhi > c))
        if not len(i):
            continue
        t, zt = T[i], z[i]
        ends_ = []
        for j in range(3):
            k = (j + 1) % 3
            on = (zt[:, j] > c) != (zt[:, k] > c)
            w = np.where(on, c - zt[:, j], 0.0) / np.where(on, zt[:, k] - zt[:, j], 1.0)
            ends_.append(np.where(on[:, None], t[:, j] + w[:, None] * (t[:, k] - t[:, j]), np.nan))
        ends_ = np.stack(ends_, 1)
        seg = np.linalg.norm(np.nanmax(ends_, axis=1) - np.nanmin(ends_, axis=1), axis=1)
        crease = float(np.degrees(np.arcsin(min(1.0, np.sqrt((seg * nk[i] ** 2).sum() / max(seg.sum(), 1e-12))))))
        through = [n for n, a, b in keep_off if a - 1e-6 < c < b + 1e-6]
        rows.append((len(through), round(crease, 1), round(float(seg.sum()), 1), abs(c - 0.5 * (lo + hi)), float(c), crease,
                     through))
    if not rows:
        return {"at": float(0.5 * (lo + hi)), "crease": 90.0, "through": []}
    r = min(rows, key=lambda r: r[:5])
    return {"at": r[4], "crease": round(r[5], 1), "through": r[6]}


class Grown:
    """A form with `length` mm let in at each of `cuts` ({axis: at}), and
    what stands in or on it moved to match."""

    def __init__(self, cuts: dict, length: float):
        self.cuts, self.length = dict(cuts), float(length)

    def far(self, p) -> np.ndarray:
        """How far each point (or a thing by its middle) moves."""
        p = np.asarray(p, float)
        out = np.zeros(p.shape)
        for k, at in self.cuts.items():
            out[..., k] = np.where(p[..., k] > at, self.length, 0.0)
        return out

    def back(self, p) -> np.ndarray:
        """Points of the grown form taken back to the drawn one. A distance
        read there is never more than the grown form's own (nothing is
        further apart before a length is let in than after), so what is
        clear by it is clear."""
        p = np.array(p, float)
        for k, at in self.cuts.items():
            p[..., k] -= np.clip(p[..., k] - at, 0.0, self.length)
        return p

    def shape(self, sh, whole: bool = False):
        """A shape of the drawn form in the grown one: moved, or lengthened
        where a cut runs through it (`whole`: never lengthened)."""
        from .shapes import MeshShape, Moved
        lo, hi = (np.asarray(v, float) for v in sh.bounds())
        cut = [] if whole else [k for k, at in self.cuts.items() if lo[k] < at < hi[k]]
        by = self.far(0.5 * (lo + hi))
        by[cut] = 0.0
        if not cut and not by.any():
            return sh
        if not cut and getattr(sh, "mesh", None) is None:
            return Moved(sh, by)
        m = _mesh(sh).copy()
        m.apply_translation(by)
        for k in cut:
            m = stretch(m, k, self.cuts[k], self.length)
        out = MeshShape(m)
        if "_GRID_CELLS" in vars(sh):
            out._GRID_CELLS = sh._GRID_CELLS          # as finely read as the drawn one
        return out

    def openings(self, ops) -> list:
        return [{**{k: v for k, v in o.items() if k in ("id", "inward", "depth")}, "shape": self.shape(o["shape"])}
                for o in ops or []]

    def components(self, comps, base_dir=None) -> list:
        """The parts list for the grown form: as given, but for a part placed as drawn and a press point, which
        move with the end they are on."""
        from .placement import _root, component_mesh
        from .shapes import MeshShape
        byid = {c["id"]: c for c in comps}
        meshes = {i: component_mesh(c, base_dir) for i, c in byid.items()}
        out = []
        for i, c in byid.items():
            c = dict(c)
            if (c.get("under") or {}).get("at") is not None:
                at = np.asarray(c["under"]["at"], float)
                c["under"] = {**c["under"], "at": (at + self.far(at)).tolist()}
            by = self.far(np.asarray(meshes[_root(i, byid)].bounds).mean(axis=0))
            if byid[_root(i, byid)].get("place") == "given" and by.any():
                m = meshes[i].copy()
                m.apply_translation(by)
                c = {**{k: v for k, v in c.items() if k not in ("size", "center")}, "shape": MeshShape(m)}
            out.append(c)
        return out


def _groups(comps, base_dir, margin, material, process) -> list:
    """The parts as `place` moves them (a board with what is fitted to it is one), with the room each keeps."""
    from .interiorfits import side_gap
    from .interiorlayout import swelling
    from .placement import _axis_vec, _Group, _root, component_mesh, rotations
    byid = {c["id"]: c for c in comps}
    meshes = {i: component_mesh(c, base_dir) for i, c in byid.items()}
    out = []
    for i, c in byid.items():
        if c.get("installedOn"):
            continue
        mem = [i] + [j for j in byid if j != i and _root(j, byid) == i]
        size = np.ptp(np.asarray(meshes[i].bounds), axis=0)
        sides = None
        if c.get("margin") is not None or margin is not None:
            keep = float(c["margin"] if c.get("margin") is not None else margin)
        else:
            tol = max((byid[m]["tolerance"] for m in mem if byid[m].get("tolerance") is not None), default=None)
            sides = side_gap({**c, **({"tolerance": tol} if tol is not None else {})}, size, material, process)[0]
            keep = min(sides)
        g = _Group(i, mem, meshes, {m: float(byid[m].get("mass") or 0.0) for m in mem}, [(m, byid[m]) for m in mem],
                   rotations(c.get("rotate", "any")), keep)
        if sides is not None and max(sides) - keep > 0.02:
            g.more = np.asarray(sides) - keep
        sw = swelling(c, size)
        if sw is not None:
            g.swell = (*sw, _axis_vec(c["against"]) if c.get("against") is not None else None)
        out.append(g)
    return out


def _lined_up(g) -> bool:
    return bool(g.through) or any(c.get(r) is not None for _, c in g.rules for r in ("alignTo", "under"))


def least_growth(exterior, components: list, *, blocked: dict, layout: dict | None = None, openings=None, fixed=None,
                 skin: float = 1.0, margin=None, ways=("x", "y", "z", "evenly"), step: float | None = None,
                 limit: float | None = None, seconds: float = SECONDS, access=None, on_progress=None, base_dir=None,
                 material=None, process=None, **_) -> dict:
    """The least growth of the exterior, along each axis alone and evenly, at
    which every part has a place. Takes what `place` takes, with `blocked`
    and its best `layout` from its answer. access: a callable (Grown) ->
    place's `access` in that form. seconds: about how long it may take.

    Returns {ways: {way: {growth: mm | None, atLeast?: mm, limit, cut: {axis: {at, crease, through}}, layout: {component:
    {rotation, translation}}, tries, stopped?}}, step, seconds, say} or, when no part list this module can
    move is given, {ways: {}, say: why}."""
    from . import jointfit
    from .placement import _body, _faces_exact, _group_points, _mouth, _opening_room, _pbounds
    t0 = time.time()
    comps = [{**c, "id": c.get("id") or f"component-{i}"} for i, c in enumerate(components)]
    byid = {c["id"]: c for c in comps}
    fixed = list(fixed or [])
    groups = _groups(comps, base_dir, margin, material, process)
    placed = (layout or {}).get("components") or {}
    blocked = {i: v for i, v in blocked.items() if i in byid}
    given = [g for g in groups if g.id in placed and not placed[g.id].get("auto", True)]
    groups = [g for g in groups if g not in given]
    stuck = [g.id for g in groups if _lined_up(g) and (g.id in blocked or g.id not in placed)]
    if stuck:
        return {"ways": {}, "seconds": round(time.time() - t0, 1),
                "say": f"How much larger the form would have to be was not worked out: {', '.join(stuck)} has no place on "
                       "its own opening or press point, and what is in its way there comes first."}
    step = float(step or min(g.margin for g in groups))
    size = {g.id: float(np.ptp(np.vstack([np.asarray(g.meshes[m].bounds) for m in g.members]), axis=0).max()) for g in groups}
    limit = float(limit or sum(size[i] + 2.0 * next(g.margin for g in groups if g.id == i) for i in blocked if i in size))
    form = _mesh(exterior)
    V = np.asarray(form.vertices, float)
    ops, mouths = {}, []
    for j, o in enumerate(openings or []):
        ops[o.get("id") or f"opening-{j}"] = o["shape"]
        if "region" not in o:                   # as `place` leaves it
            o = {**o, "reach": float(skin) + 1.0}
            _mouth(o, exterior, 0.5 * (V.min(axis=0) + V.max(axis=0)))
        mouths.append(o)

    def cavity(p, e=None):
        """Room off the skin at points of the drawn form, an opening being room too, as for `place`."""
        e = exterior.sdf(p) if e is None else e
        return np.maximum.reduce([-(e + skin)] + [_opening_room(o, p, e, 0.3) for o in mouths])
    stand = [(i, sh) for i, sh in fixed] + [(m, _body(g.meshes[m])) for g in given for m in g.members]
    _faces_exact(exterior, float(skin) + 1.0)
    for sh in [s for _, s in stand] + [s for g in groups for s in g.shapes()]:
        _faces_exact(sh)
    solid_boxes = [b for _, sh in stand for b in zip(*jointfit.cover(
        sh if hasattr(sh, "exact_sdf") else _body(_mesh(sh)))[:2], strict=True)]
    keep_off = [(i, *sh.bounds()) for i, sh in [*ops.items(), *fixed]]
    pose = {}
    for g in groups:
        if _lined_up(g):
            M = np.asarray(placed[g.id]["matrix"], float)
            pose[g.id] = (M[:3, :3], M[:3, 3] + M[:3, :3] @ g.pivot)
    out = {}
    for n, way in enumerate(ways):
        axes = ["xyz".index(a) for a in _WAYS[way]]
        cuts = {k: best_cut(form, k, [(i, lo[k], hi[k]) for i, lo, hi in keep_off], skin) for k in axes}
        at = {k: c["at"] for k, c in cuts.items()}
        used = time.time() - t0
        stop = used + (seconds - used) / (len(ways) - n)

        def left(stop=stop):
            return max(stop - (time.time() - t0), 0.0)

        def grown(d, at=at):
            return Grown(at, d)
        held = {}
        for g in groups:
            if g.id in pose:
                held[g.id] = (*pose[g.id], grown(1.0).far(_anchor(g, ops, pose[g.id][1])))
        boxes = [(lo, hi, grown(1.0).far(lo), grown(1.0).far(hi)) for lo, hi in solid_boxes]
        drawn = {}

        def missing(poses, d, drawn=drawn):
            """mm the worst part is short of its clearance in the form grown by d, on the faces of the solids."""
            G = grown(d)
            if d not in drawn:
                drawn.clear()
                drawn[d] = (G.shape(exterior), [(i, G.shape(sh, whole=i in byid)) for i, sh in stand])
            ext, things = drawn[d]
            worst = 0.0
            for g in groups:
                R, t = poses[g.id]
                p = _group_points(g, R) + t
                room = []
                if g.id not in held:
                    room.append(-np.maximum(-(ext.exact_sdf(p) + skin), cavity(G.back(p)) if mouths else -np.inf))
                room += [-sh.sdf(p) for _, sh in things] if g.id not in held else []
                for o in groups:
                    if o is not g and not (g.id in held and o.id in held):
                        room.append(-o.room_sdf(*poses[o.id], p) + max(o.margin - g.margin, 0.0))
                if room:
                    worst = max(worst, g.margin + max(float(r.max()) for r in room))
            return worst

        def shut(poses, d):
            """The parts that cannot get to where they are, going in as the brief has them assembled."""
            ask = access(grown(d))
            no = [g.id for g in groups if not ask(
                g.id, lambda p, g=g: g.sdf(*poses[g.id], p), _pbounds(g, *poses[g.id]),
                {o.id: (lambda p, o=o: o.sdf(*poses[o.id], p), _pbounds(o, *poses[o.id])) for o in groups if o is not g})]
            return {"noWayIn": no} if no else None
        r = jointfit.least(groups, held, stand, boxes, cavity, skin, [o["axis"] for o in mouths], V, grown, axes, limit, step,
                           lambda left=left: left() <= 0.0, left, missing, shut if access is not None else None)
        d, poses = r["d"], r["poses"]
        row = out[way] = {"growth": None if d is None else round(d, 3), "limit": round(limit, 2), "tries": r["tries"],
                          "cut": {"xyz"[k]: {**c, "at": round(c["at"], 3)} for k, c in cuts.items()}}
        if r.get("atLeast") is not None:
            row["atLeast"] = round(min(r["atLeast"], limit), 3)
        if left() <= 0.0:
            row["stopped"] = True
        if d is not None:
            # to the tenth up: a form drawn to the number said has to hold them, so that one is read too
            up = float(np.ceil(d * 10.0 - 1e-6) / 10.0)
            at_up = {**poses, **{k: (R, t + far * up) for k, (R, t, far) in held.items()}}
            row["rounded"] = up if missing(at_up, up) <= 1e-3 else round(d, 3)
            row["layout"] = {m: {"rotation": np.round(poses[g.id][0], 6).tolist(),
                                 "translation": np.round(poses[g.id][1] - poses[g.id][0] @ g.pivot, 4).tolist()}
                             for g in groups for m in g.members}
        if on_progress:
            on_progress({"stage": "growth", "message": f"{_WORD[way]}: " + (
                f"every part has a place with {d:.1f} mm more" if d is not None else "nothing found")})
        if d is not None and d < 1e-3:
            break                               # it fits the form as drawn: no way needs any
    res = {"ways": out, "step": round(step, 3), "seconds": round(time.time() - t0, 1)}
    res["say"] = say(res)
    return res


def enclosure_growth(pr, exterior, comps, opts, brief, openings, fixed, skin, access, on_progress) -> dict:
    """`least_growth` for a brief whose placement `pr` left parts out. It is a help beside the refusal: if it cannot
    be worked out, it says so and the refusal stands."""
    try:
        s = opts.get("growth", True)
        r = least_growth(exterior, comps, blocked=pr["blocked"], layout=pr["best"], openings=openings, fixed=fixed,
                         skin=skin, margin=opts.get("margin"), seconds=SECONDS if s is True else float(s), access=access,
                         on_progress=on_progress, material=brief.get("material", "pa12"), process=brief.get("process"))
    except Exception as e:                  # noqa: BLE001  never in place of the refusal it goes with
        return {"ways": {}, "say": f"How much larger the form would have to be could not be worked out ({type(e).__name__}: {e})."}
    if brief.get("wires"):
        r["say"] += " The cables were not laid in it."
    if on_progress:
        on_progress({"stage": "growth", "message": r["say"]})
    return r


def _anchor(g, ops, t):
    """The point of the form a lined-up part keeps to: its opening, its press point, or itself."""
    for _, c in g.rules:
        o = (c.get("alignTo") or {}).get("opening") or next(iter(c.get("through") or []), None)
        if o in ops:
            return 0.5 * np.sum(np.asarray(ops[o].bounds(), float), axis=0)
        if (c.get("under") or {}).get("at") is not None:
            return np.asarray(c["under"]["at"], float)
    return t


def say(r: dict) -> str:
    """The answer in a sentence or two, for a report or an error message."""
    ways = r["ways"]
    ok = {k: v for k, v in ways.items() if v["growth"] is not None}
    if any(v["growth"] < 1e-3 for v in ok.values()):
        return ("There is a place for every part in the form as drawn, which the search one part at a time missed: "
                "placement.growth has the layout.")
    if not ok:
        shut = sorted({p for v in ways.values() for t in v["tries"] for p in t.get("noWayIn") or []})
        late = any(v.get("stopped") for v in ways.values())
        return "No larger form was found that holds every part" + (
            f": there is room, but no way in for {', '.join(shut)}" if shut else " in the time given" if late else
            f", with up to {max(v['limit'] for v in ways.values()):.0f} mm more") + "."
    up = {k: v["rounded"] for k, v in sorted(
        ok.items(), key=lambda x: (x[0] == "evenly", x[1]["growth"]))}
    first, *rest = up
    s = f"{up[first]:g} mm more {_WORD[first]} would fit every part"
    if rest:
        s += " (or " + ", ".join(f"{up[k]:g} {_WORD[k]}" for k in rest) + ")"
    none = [k for k, v in ways.items() if k not in ok]
    long = sorted({o for v in ok.values() for c in v["cut"].values() for o in c["through"]})
    bend = max(c["crease"] for c in ways[first]["cut"].values())
    return s + "; checked by placing them all in that form. " + (
        f"Nothing was found {', '.join(_WORD[k] for k in none)}, up to {max(ways[k]['limit'] for k in none):.0f} mm. "
        if none else "") + (
        f"{', '.join(long)} would get longer with it. " if long else "") + (
        f"The form curves where the length goes in: {bend:.0f} degrees to blend at the join. " if bend >= 1 else "") + \
        "The exterior is unchanged."
