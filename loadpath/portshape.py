"""An opening is the shape of the part that shows in it.

A brief gives an opening as a box, because a box is the short way to say where it is and how big. Cut as given, a USB-C port came out
with four square corners round a socket and a plug that are round-ended slots everywhere. So where the exterior draws no
port and the brief's opening is a plain box, the hole is the outline of the part standing in it, with the gap its fit needs all round.

What is never changed:

- an opening the exterior already draws, square included (`drawn`): it is the designer's. A round connector behind a square one is said;
- an opening given its own shape (a slot, a cylinder, a mesh that is no box);
- one that several parts share, or a door or cover closes, or that stands in front of the part and not round it (a display's window).

The outline is the part's own section where it goes through the wall. A connector whose model is a plain block gets the shell its standard draws
(portopenings.outline); a part that carries its outline (`mouth`, partrecord.Mouth) gives that. A socket too
far in for its plug's overmould to stop outside gets the overmould's slot instead (interior.PLUGS again, the rule `loadpath interior` reads by).

The gap is what the parts are off by, never a chosen number. A part in a seat of its own needs interiorfits.side_gap. A socket sits on a
board that sits in a seat, so its opening adds up the wall's error, the board's play and the socket's place on the board (`port_gap`), the
same chain interiorfits reads on the finished product; both are drawn wider by what the process closes a hole by.

Checked in tests/test_portshape.py: a socket drawn round, one drawn as a block, a turned one, a drawn port left alone, a deep socket, and the hole cut
in a wall against its intended outline.

Assumed: a socket's shell is on its board to +-0.2 mm, a routed board's edge to its copper (interiorfits.TOLERANCES).
"""
from __future__ import annotations

import os

import numpy as np

__all__ = ["connector_of", "corners", "drawn", "follow_parts", "part_outline", "port_gap", "shape_spec"]

QUAD = 32                                    # segments a quarter turn of an outline's round ends: under 3 degrees each
READ = 0.05                                  # mm a recess read off a mesh's wall may be out by
_EYE = np.eye(3)


def connector_of(c: dict) -> str | None:
    """The connector a component is: what it says, in portopenings' word for it, or USB-C by its name."""
    from .portopenings import connector_key

    name = c.get("id", "").lower().replace("-", "").replace("_", "")
    said = c.get("connector") or (c.get("mouth") or {}).get("connector")
    return (connector_key(said) or said) if said else "usb-c" if any(w in name for w in ("usbc", "typec")) else None


def _standard(kind, block, up=1.0):
    """The shell a connector's standard draws (portopenings.outline, the nominal one), where a plain block of a part stands for it: the same
    way round and about the same middle, its top on the side `up` of the thin axis. None where there is none, or it is a block itself."""
    from shapely.geometry import Polygon

    from .portopenings import connector_key, outline

    if kind is None or connector_key(kind) is None:
        return None
    q = np.array(outline(kind, nominal=True)[0]) * [1.0, np.sign(up) or 1.0]
    if corners(Polygon(q)) < 0.05:
        return None
    lo, hi = np.array(block.bounds[:2]), np.array(block.bounds[2:])
    return Polygon((q if hi[0] - lo[0] >= hi[1] - lo[1] else q[:, ::-1]) + (lo + hi) / 2)


def corners(shape) -> float:
    """How round an outline's corners are: 0 a rectangle's, 1 a slot's (or a circle's)."""
    w, h = np.subtract(shape.bounds[2:], shape.bounds[:2])
    return float((w * h - shape.area) / ((1.0 - np.pi / 4.0) * min(w, h) ** 2))


def _slot(centre, size):
    """The round-ended slot `size` [u, v] mm about `centre`, as a polygon."""
    from shapely.geometry import LineString, Point

    size = np.asarray(size, float)
    r, half = size.min() / 2, np.maximum(size - size.min(), 0.0) / 2
    return (LineString([centre - half, centre + half]) if half.max() > 0 else Point(centre)).buffer(r, quad_segs=QUAD)


def _loops(mesh, k, at, flat):
    from shapely.geometry import Polygon

    cut = mesh.section(_EYE[k], _EYE[k] * at)
    return [Polygon(q[:, flat]).buffer(0) for q in (cut.discrete if cut is not None else []) if len(q) > 3]


def part_outline(mesh, face: str, flat, depths, kind: str | None = None, up=1.0):
    """(outline, where it is from) of a part in the plane across `face` ("+x"), along axes `flat`: a shapely Polygon in the part's
    coordinates, or None where it has no one outline there (several stems). `depths`: mm in from its own front, the stretch that
    is in the wall. A connector with a plug in interior.PLUGS is read just behind its front, tongue and all. One drawn as a plain block
    is its standard's shell (`_standard`, `up`: which side its board is not on)."""
    from shapely.ops import unary_union

    from .interior import PLUGS

    k, side = "xyz".index(face[1]), int(face[0] == "+")
    front, into = mesh.bounds[side][k], -1.0 if side else 1.0
    if kind in PLUGS:
        some = _loops(mesh, k, front + into * 0.5, flat)
        if not some:
            return None, "nothing just behind its face"
        shell = max(some, key=lambda q: np.prod(np.subtract(q.bounds[2:], q.bounds[:2]))).convex_hull
        if corners(shell) >= 0.5:                            # its ends are rounded; else a block stands for it
            return shell, "the part's own shell"
        return _standard(kind, shell, up), f"the shell {kind}'s standard draws: the part is drawn as a box"
    shape = unary_union([q for d in depths for q in _loops(mesh, k, front + into * d, flat)])
    if shape.geom_type != "Polygon" or shape.is_empty:
        return None, "it has no one outline in the wall"
    std = _standard(kind, shape, up) if corners(shape) < 0.05 else None
    return (shape, "the part's own outline") if std is None else (std, f"the shell {kind}'s standard draws: the part is drawn as a box")


def _closing(material, process, axis, size) -> float:
    """mm a hole through a wall along `axis` comes out smaller than drawn, a side."""
    from .fits import _process_of
    from .shells import joint_tolerance

    pr = dict(process) if isinstance(process, dict) else {"type": process} if process else None
    _, build, holes = _process_of({"process": pr, "material": material})
    return 0.5 * joint_tolerance(holes, build, axis, size)["bias"]


def port_gap(c: dict, size, board: dict | None = None, board_size=None, material=None, process=None, axis=None) -> tuple[float, str]:
    """(mm to draw all round a part in its opening, why). `size`: its extents; `board` (`board_size`): what it is soldered to, where it is."""
    from .interiorfits import TOLERANCES, _shut, side_gap, wall_accuracy
    from .tolstack import stack_up

    axis = _EYE[2] if axis is None else np.asarray(axis, float)
    flat = [k for k in range(3) if abs(axis[k]) < 0.5]
    a, src = wall_accuracy(material, process)
    if board is None or a is None:
        g, why = side_gap(c, size, material, process)
        shut = _closing(material, process, axis, float(np.max(size))) if a is not None else 0.0
        return float(max(g[k] for k in flat)) + shut, why + (f"; and {shut:.3g} mm the process closes a hole by" if shut else "")
    shut = _closing(material, process, axis, float(np.max(size)))
    play = max(side_gap(board, board_size, material, process)[0][k] for k in flat)
    on = float(c["tolerance"]) if c.get("tolerance") is not None else TOLERANCES["board"]["across"]
    rep = stack_up({"gap": {"min": 0.0}, "links": [
        {"id": "the opening's edge", "nominal": 0.0, "tol": _shut(a, shut)},
        {"id": "the board's play", "nominal": 0.0, "direction": -1, "tol": play, "distribution": "uniform"},
        {"id": "the socket on its board", "nominal": 0.0, "tol": on}]})
    return float(rep["moveNominal"]["rss"]), (f"by RSS: the opening's edge {src}, closed in {shut:.3g} mm by the process; "
                                              f"{board.get('id', 'its board')}'s play +-{play:.2f} mm; the part on it +-{on:g} mm")


def shape_spec(rim, k: int, flat, lo: float, hi: float, path: str) -> dict:
    """An outline along axes `flat`, from `lo` to `hi` along axis k, as a shape: a `slot` where it is one, else a closed mesh written to `path`."""
    import trimesh

    a, b = np.array(rim.bounds[:2]), np.array(rim.bounds[2:])
    centre, size = (a + b) / 2, b - a
    if rim.hausdorff_distance(_slot(centre, size)) < 0.01:
        c, w = np.zeros(3), int(np.argmax(size))
        c[flat], c[k] = centre, (lo + hi) / 2
        return {"type": "slot", "center": (np.round(c, 4) + 0.0).tolist(), "axis": "xyz"[k], "long": "xyz"[flat[w]],
                "size": np.round([size[w], size[1 - w]], 4).tolist(), "length": round(hi - lo, 4)}
    m = trimesh.creation.extrude_polygon(rim, hi - lo)
    T = np.zeros((4, 4))
    T[flat[0], 0] = T[flat[1], 1] = T[k, 2] = T[3, 3] = 1.0
    T[k, 3] = lo
    m.apply_transform(T)
    if m.volume < 0:
        m.invert()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    m.export(path)
    return {"type": "mesh", "path": os.path.abspath(path)}


def _turned(man, k):
    """A manifold with axis k up, the two axes after it (cyclic) across."""
    T = np.zeros((3, 4))
    T[0, (k + 1) % 3] = T[1, (k + 2) % 3] = T[2, k] = 1.0
    return man.transform(T)


def drawn(exterior, opening, k: int, step: float = 0.2) -> str | None:
    """How the exterior already draws this opening (shapes, or the exterior as a solid; k: the axis it runs along), or None where its wall runs on across it.

    "edge": the exterior steps down along the opening's own edge, wall just outside it and air just inside: cut through, or let in
    part of the way. "open": there is no wall in it at all. On a bare wall, flat or curved, both sides of the edge are alike at
    every depth."""
    import manifold3d as m3d
    import shapely

    from .sharp import exact_manifold
    from .spec import _polygons

    O = _turned(exact_manifold(opening), k)
    box = O.bounding_box()
    near = m3d.Manifold.cube(tuple(np.subtract(box[3:], box[:3]) + 1.0)).translate(tuple(np.array(box[:3]) - 0.5))
    E = _turned(exterior if isinstance(exterior, m3d.Manifold) else exact_manifold(exterior), k) ^ near
    z0, z1 = box[2], box[5]
    for z in np.arange(z0 + step / 2, z1, step):
        so = _polygons(O.slice(float(z)))
        if so.is_empty:
            continue
        E_ = _polygons(E.slice(float(z)))
        rings = [so.buffer(d).boundary for d in (0.1, -0.1)]
        if rings[1].is_empty:
            continue
        s = np.linspace(0.0, 1.0, 200, endpoint=False)
        out, in_ = (shapely.contains(E_, shapely.line_interpolate_point(r, s, normalized=True)) for r in rings)
        if out.mean() - in_.mean() > 0.5:
            return "edge"
    return "open" if (E ^ O).volume() < 1e-6 * O.volume() else None


class _Openings:
    """The parts, the exterior and what is drawn inside, as `follow_parts` reads them."""

    def __init__(self, comps, exterior, skin, base_dir, fixed, split, material, process):
        from .placement import component_mesh

        self.by, self.ext, self.skin = {c["id"]: c for c in comps}, exterior, float(skin)
        self._solid = None
        self.fixed, self.split, self.material, self.process = fixed, bool(split), material, process
        self.meshes = {i: component_mesh(c, base_dir) for i, c in self.by.items() if c.get("shape") is not None or c.get("size") is not None}

    def solid(self):
        from .sharp import exact_manifold

        if self._solid is None:
            self._solid = exact_manifold(self.ext)
        return self._solid

    def root(self, i):
        while self.by[i].get("installedOn"):
            i = self.by[i]["installedOn"]
        return i

    def given(self, i):
        c = self.by[self.root(i)]
        return c.get("place") == "given" or bool(c.get("external") or c.get("fixed"))

    def shows(self, o):
        """(the ids of what shows in opening `o`, what closes it): parts that say so, and given ones that stand in the wall there."""
        import manifold3d as m3d

        from .placement import _axis_vec
        from .shapes import manifold_from_trimesh
        from .sharp import exact_manifold

        said = [i for i, c in self.by.items() if (c.get("alignTo") or {}).get("opening") == o["id"]]
        said += [i for i, c in self.by.items() if o["id"] in (c.get("through") or []) and i not in said]
        out = -_axis_vec(o["inward"])
        O = exact_manifold(o["shape"]).trim_by_plane(tuple(out), _plane(self, o["shape"], o["inward"], out) - self.skin)
        closes = []
        least = 1e-3 * O.volume()
        for name, sh in self.fixed:
            if (exact_manifold(sh) ^ O).volume() > least:
                closes.append(name)
        lo, hi = np.reshape(O.bounding_box(), (2, 3))
        for i, m in self.meshes.items():
            if i in said or not self.given(i) or (m.bounds[0] >= hi).any() or (m.bounds[1] <= lo).any():
                continue
            try:
                body = manifold_from_trimesh(m)
            except ValueError:
                body = m3d.Manifold.cube(tuple(m.extents)).translate(tuple(m.bounds[0]))
            if (body ^ O).volume() > least:
                (closes if self.by[i].get("external") else said).append(i)
        return [i for i in said if not any(j != i and self.root(j) == i for j in said)], closes      # a board and the socket on it: the socket

    def turned(self, i, face, out):
        """A part's group turned so `face` looks along `out`, each allowed way: rotations."""
        from .placement import _axis_vec, rotations

        return [R for R in rotations(self.by[self.root(i)].get("rotate", "any")) if np.allclose(R @ _axis_vec(face), out)]

    def laid(self, i, shapes):
        """Where a placed part will be, (R, t), when another opening settles it: its group is lined up with that one and may
        not turn. None where only placing it says."""
        from .placement import _axis_name, _axis_vec, _face_point, _mouth

        crew = [j for j in self.by if self.root(j) == self.root(i)]
        lead = next((j for j in crew if (self.by[j].get("alignTo") or {}).get("opening") in shapes), None)
        if lead is None:
            return None
        al = self.by[lead]["alignTo"]
        o = {**shapes[al["opening"]], "depth": 0.0}
        out = -_axis_vec(o["inward"])
        turns = self.turned(lead, al.get("face", "+x"), out)
        if len(turns) != 1:
            return None
        _mouth(o, self.ext, None)
        if o["plane"] is None:
            return None
        R = turns[0]
        k = "xyz".index(_axis_name(out)[1])
        fp = R @ _face_point(np.asarray(self.meshes[lead].vertices), _axis_vec(al.get("face", "+x")))
        t = np.mean(o["shape"].bounds(), axis=0) - fp
        t[k] = out[k] * (o["plane"] - float(al.get("recess", 0.3))) - fp[k]
        return R, t


def _moved(mesh, R, t=None):
    T = np.eye(4)
    T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return mesh.copy().apply_transform(T)


def follow_parts(ops: list, comps: list, exterior, skin: float, cad: str, *, base_dir=None, fixed=(), split=False, material=None,
                 process=None) -> tuple[list, list]:
    """Openings given as boxes made the shape of the part in each. `ops`: [{"id", "shape": spec, "inward", "depth"}], changed in place
    (`shape`); `cad`: where an outline that is no slot is written. Returns (one row an opening for enclosure.json: "drawn", "given" or
    "part" as `shape`, and what it followed, asked and got; warnings).
    `split`: the product opens; a one-piece shell's parts come in through its openings, which then keep the room asked for."""
    from .shapes import shape_from_spec

    shapes = {o["id"]: {"shape": shape_from_spec(o["shape"], base_dir), "inward": o["inward"]} for o in ops}
    r = _Openings(comps, exterior, skin, base_dir, fixed, split, material, process)
    rows, warnings = {}, []
    # what is lined up first: a part that also stands out of another opening is laid by it
    aligned = {(c.get("alignTo") or {}).get("opening") for c in comps}
    for o in sorted(ops, key=lambda o: o["id"] not in aligned):
        row, warn = _follow(r, o, shapes, os.path.join(cad, f"opening-{o['id']}.stl"))
        rows[o["id"]] = row
        warnings += [f"opening {o['id']}: {w}" for w in warn]
        shapes[o["id"]]["shape"] = shape_from_spec(o["shape"], base_dir)
    return [rows[o["id"]] for o in ops], warnings


def _follow(r: _Openings, o: dict, shapes: dict, path: str):
    from shapely.affinity import translate

    from .interior import PLUGS
    from .interiorfits import wall_accuracy
    from .placement import _axis_name, _axis_vec, _face_point
    from .sharp import exact_manifold
    from .spec import _polygons, drawn_aperture

    asked = shapes[o["id"]]["shape"]
    out = -_axis_vec(o["inward"])
    row = {"id": o["id"], "shape": "given"}

    def left(why, *warn):
        return {**row, "why": why}, list(warn)

    if np.abs(out).max() < 1.0 - 1e-9:
        return left("it does not run along x, y or z")
    face = _axis_name(out)
    k = "xyz".index(face[1])
    flat = [(k + 1) % 3, (k + 2) % 3]                       # cyclic, as `_turned` has them
    lo, hi = (np.asarray(v, float) for v in asked.bounds())
    centre = 0.5 * (lo + hi)
    names = "".join("xyz"[q] for q in sorted(flat))
    size = lambda s: {a: round(float(s[flat.index("xyz".index(a))]), 2) for a in names}
    row["asked"] = size((hi - lo)[flat])
    ids, closes = r.shows({**o, "shape": asked})
    one = ids[0] if len(ids) == 1 and not closes else None
    c = r.by.get(one) or {}
    kind = connector_of(c) if one else None
    section = _polygons(_turned(exact_manifold(asked), k).slice(float(centre[k])))

    port = drawn_aperture(r.ext, asked, -out, float(o["depth"]))
    how = "port" if port is not None else drawn(r.solid(), asked, k)
    if how is not None:
        row["shape"] = "drawn"
        shape = section if how != "port" else _polygons(_turned(exact_manifold(port), k).slice(float(centre[k])))
        square = how != "open" and shape.geom_type == "Polygon" and corners(shape) < 0.5
        if square and kind in PLUGS:
            return left("the exterior draws it", f"{one} is a {kind}, which is round-ended, and the exterior draws a square port for it: left as "
                                                 "drawn. Draw it as a slot, or leave the wall whole there and it is cut round the part")
        return left("the exterior draws it")
    if section.geom_type != "Polygon" or corners(section) > 0.01:
        return left("it was given its own shape")
    if closes or len(ids) != 1:
        return left(f"{' and '.join(closes)} closes it" if closes else f"{' and '.join(ids)} share it" if ids else "no part says it shows in it")
    if not r.split and (kind is None or len(shapes) == 1) and np.prod((hi - lo)[flat]) >= max(
            _area(s["shape"], s["inward"]) for s in shapes.values()) - 1e-6:
        return left("it is the way in for the parts of a one-piece shell")

    # where the part is: on the opening's own middle where it is lined up with it, else where it was put
    al = c.get("alignTo") or {}
    here = al.get("opening") == o["id"] and not r.given(one)
    if here:
        own, recess, turns = al.get("face", "+x"), float(al.get("recess", 0.3)), r.turned(one, al.get("face", "+x"), out)
        own = own if isinstance(own, str) and len(own) == 2 else _axis_name(_axis_vec(own))
        if not turns:
            return left(f"{one} cannot be turned to face out of it")
    else:
        where = (np.eye(3), np.zeros(3)) if r.given(one) else r.laid(one, shapes)
        if where is None:
            return left(f"only placing {one} says where in it it stands")
        turns, recess, own = [where[0]], None, None
    best, base = None, r.root(one)
    tall = r.meshes[one].bounds.mean(0) - r.meshes[base].bounds.mean(0)        # from its board to it
    for R in turns:
        body = _moved(r.meshes[one], R, None if here else where[1])
        if here:
            fp = _face_point(np.asarray(body.vertices), out)
        else:
            fp = None
            recess = _plane(r, asked, o["inward"], out) - float((body.bounds[int(face[0] == "+")] * out)[k])
        if recess >= r.skin and kind not in PLUGS:
            return left(f"{one} stands behind the wall, not in it")
        deep = np.linspace(max(recess, 0.0), r.skin, 6)[:-1] + 0.05 - recess       # where the part is in the wall
        if c.get("mouth"):
            shape, src = _mouth_outline(c["mouth"], R, flat), "the part's own outline (mouth)"
            shape = translate(shape, *(fp[flat] if here else (R @ np.asarray(c["mouth"]["centre"], float) + where[1])[flat]))
        else:
            shape, src = part_outline(body, face, flat, deep, kind, _up(body, flat, R @ tall))
        if shape is None:
            return left(f"{one}: {src}")
        mid = 0.5 * (np.array(shape.bounds[:2]) + np.array(shape.bounds[2:]))
        if here:
            if np.abs(mid - fp[flat]).max() > 0.05:
                return left(f"{one} is wider to one side behind its face, and is lined up by its face")
            shape = translate(shape, *(centre[flat] - mid))
        fits = section.buffer(1e-3).contains(shape)
        if best is None or (fits and not best[1]):
            best = (shape, fits, src, body)
    shape, fits, src, body = best
    if kind not in PLUGS and corners(shape) < 0.05:
        return left(f"{one} is square there too")
    if not fits and kind not in PLUGS:
        return left(f"{one} is bigger than it, so it stands behind it")
    if not fits and not here:
        return left(f"{one} does not stand inside it", f"{one}'s {kind} does not stand inside what was asked: move one of them")

    board = r.by[base] if base != one else None
    gap, why = port_gap(c, body.extents, board, r.meshes[base].extents if board else None, r.material, r.process, _EYE[k])
    row.update(shape="part", follows={"part": one, **({"connector": kind} if kind else {}), "from": src})
    warn = []
    if kind in PLUGS and recess > PLUGS[kind]["recess"][0] + READ:
        # the overmould stops at the wall before the plug is home, unless the wall lets it in
        acc = wall_accuracy(r.material, r.process)[0] or 0.0
        a, b = shape.bounds[2] - shape.bounds[0], shape.bounds[3] - shape.bounds[1]
        mould = np.array(PLUGS[kind]["overmould"])[::1 if a >= b else -1] + acc
        if recess > PLUGS[kind]["recess"][1] + READ or (mould <= (hi - lo)[flat] + 1e-6).all():
            m = 0.5 * (np.array(shape.bounds[:2]) + np.array(shape.bounds[2:]))
            shape, gap = _slot(m, mould), acc / 2
            row["follows"]["from"] = f"its plug's largest overmould: the socket stands {recess:.2g} mm in, too deep for that to stay outside"
            why = "the wall's accuracy (interior.PLUGS)"
        else:
            warn.append(f"{one} stands {recess:.2g} mm in, past the {PLUGS[kind]['recess'][0]:g} mm a {kind} plug with the largest overmould is "
                        "tested to; bring it nearer the surface, or ask for an opening the overmould goes into")
    if row["follows"]["from"].startswith("its plug"):
        rim = shape
    else:
        if not r.split:                                     # a board may have to tilt in through it: the room asked for stays
            s = np.subtract(shape.bounds[2:], shape.bounds[:2])
            gap = max(gap, float(((hi - lo)[flat] - s).min() / 2))
        rim = shape.buffer(gap, quad_segs=QUAD)
    row["follows"].update(gapMm=round(gap, 3), gapFrom=why)
    got = np.subtract(rim.bounds[2:], rim.bounds[:2])
    row["cut"] = size(got)
    if (got > (hi - lo)[flat] + 0.02).any():
        across = lambda s: " x ".join(f"{v:g}" for v in size(s).values())
        warn.append(f"{across((hi - lo)[flat])} mm was asked and it is cut {across(got)} mm (along {', '.join(names)}): "
                    + (f"{one} does not fit in what was asked" if not fits else "its plug does not go home in what was asked"
                       if row["follows"]["from"].startswith("its plug") else f"{one} fits, but not with the {gap:.2f} mm a side it needs"))
    o["shape"] = shape_spec(rim, k, flat, float(lo[k]), float(hi[k]), path)
    return row, warn


def _up(body, flat, tall) -> float:
    """Which way up a part is in its opening: the side of its thin axis its board is not on."""
    size = np.ptp(body.bounds, axis=0)[flat]
    return float(tall[flat[int(np.argmin(size))]]) or 1.0


def _area(shape, inward):
    from .placement import _axis_vec

    lo, hi = shape.bounds()
    return float(np.prod((np.asarray(hi) - np.asarray(lo))[np.abs(_axis_vec(inward)) < 0.5]))


def _plane(r, asked, inward, out) -> float:
    """How far out along `out` the exterior's surface is round an opening."""
    from .placement import _mouth

    o = {"shape": asked, "inward": inward, "depth": 0.0}
    _mouth(o, r.ext, None)
    return o["plane"] if o["plane"] is not None else float(max(np.asarray(b) @ out for b in r.ext.bounds()))


def _mouth_outline(mouth, R, flat):
    """A partrecord.Mouth's outline (as its dict), turned by R, about its centre, along axes `flat`."""
    from shapely.geometry import Polygon

    k = "xyz".index(mouth["face"][1])
    P = np.zeros((len(mouth["outline"]), 3))
    P[:, [q for q in range(3) if q != k]] = np.asarray(mouth["outline"], float)
    return Polygon((P @ np.asarray(R).T)[:, flat]).buffer(0)
