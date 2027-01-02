"""
What the case would like of a board, and what the board would like of its case.

An enclosure takes its board as given. When one tall part holds the roof up,
a socket sits beside its opening or a lead has to cross the product, nobody
is told, and the board's designer has no way to learn what the case would
like. `advise` says it, with the numbers:

    python -m loadpath board-advice brief.json [--board ID] [--fixed J1,U3] --out out/

It only suggests. The board file is read and never written, not even a copy:
a change is made to the board in memory (kicad.read_board's record), and the
answer is a short list and a picture.

**Every suggestion is priced by doing it.** What limits the form now is read
off the layout (how far each part of the board can travel each way before its
clearance meets the skin or another part, and how far the next one can), and
that names the few moves worth trying. Each is then made and the same
`placement.place` run again with the same openings, clearances, ways in and
cables as `loadpath enclosure` uses. `predicted` is what the reading said,
`measured` what the new layout gave; a move that does not deliver is not
suggested, and one that cannot be tried says `unmeasured`.

| what is wrong | how it is found | the move | the gain |
|---|---|---|---|
| a socket off its opening, or facing another way | the board has a place without that socket and none with it | along its edge, or to the edge the opening is on, onto the opening's middle | the board fits; the mm it was off |
| a socket further behind its opening than asked | what of the board meets the wall before it | out over its edge by that much | mm of reach for the plug |
| a part too tall for where it is | the board has a place without that part and none with it | to the nearest place on either face with the room for it | the board fits; mm and mm3 the form would otherwise have to grow |
| a part that alone sets the size of a form that fits | it touches first, both ways between them there is less to spare than its move gives | the same | mm and mm3 the form can come in, tried in a form that much shorter |
| a lead that crosses the product | its cable is laid with the socket where it is and where its lead comes from | to a free edge nearer the lead's other end | mm of cable, its tightest bend |
| a screw hole with no room for its sleeve, head or driver | the enclosure's own hole mount (enclosure._hole_mount), one hole at a time | to the nearest place that has it | the board is screwed down |

**A well-made board gets none.** A part that stands in an opening is where
its opening is and is never called too tall; nor is one that shares its height
with others, since moving it gains nothing. A shorter form has to save more
than the process's own error on both its walls (interiorfits.wall_accuracy)
and more than the form had to spare anyway. A shorter cable has to save more
than the 12 mm a hand needs to plug it in (docs/WIRES.md). A hole another part is
screwed through too is that part's. What the maker says is fixed stays (`fixed`, and
a footprint locked in KiCad). A part whose size is only assumed is asked about
(`questions`), never advised on.

**What it costs on the board** is read off the file, for the new place: parts
whose courtyards it overlaps, tracks and vias under it and those its pads would
meet, keep-out areas, screw holes, the board's edge, and how many of its pads have
to be connected again. That is what stands in the way, not a routed board: no
track is laid and no net is judged for length or noise.

**The other way round** (`case`): the opening moved to where the socket is, the
form grown where the part stands (or, where no opening holds the board,
`placement.growth`), each tried the same way.

What it does not know: why a part is where it is (a regulator by its coil, an
antenna's clear edge that no keep-out draws, a sensor away from heat). It says
so by listing the nets that would get longer, and leaves the choice.

Checked on planted flaws of a known size and on the board as it was before them
(tests/test_boardadvice.py), and on the board and housing of a room sensor (ESPHome indoor multi-sensor,
Mike Lawrence, CERN-OHL-P-2.0): docs/KICAD.md has the readings. All simulated.
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
import time

import numpy as np

from . import kicad

__all__ = ["advise", "picture", "say"]

# mm of board kept between a part's body and the laminate's edge or another part's: KiCad's default courtyard round a body (IPC-7351 nominal)
COURTYARD = 0.25
# mm between copper of two nets: KiCad's default net class
COPPER = 0.2
# mm of cable a hand needs to mate a plug with the part still outside (wires.enclosure_wires' `reach`)
HAND = 12.0
# more parts than this in the way at once: the form is too small, not a part too tall
FEW = 3
_DIRS = {"+x": (0, 1.0), "-x": (0, -1.0), "+y": (1, 1.0), "-y": (1, -1.0), "+z": (2, 1.0), "-z": (2, -1.0)}


def _unit(d):
    k, s = _DIRS[d]
    v = np.zeros(3)
    v[k] = s
    return v


# --- the board, and changes to it in memory --------------------------------------------

def _rigid(at, to, turn=0.0, flip=None):
    """A part's move on the board as a 4x4 matrix in the board's frame: turned `turn` degrees about `at` (counter-clockwise
    from above), turned over (flip: the board's thickness; about the y axis, so a body stays itself and not its mirror), and set
    down at `to`."""
    a = math.radians(turn)
    R = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    up = 0.0
    if flip is not None:
        R = np.diag([-1.0, 1.0, -1.0]) @ R
        up = float(flip)
    M = np.eye(4)
    M[:3, :3] = np.round(R, 12)
    M[:3, 3] = np.array([*to, up]) - M[:3, :3] @ np.array([*at, 0.0])
    return M


def _tf(M, p):
    return np.asarray(p, float) @ M[:3, :3].T + M[:3, 3]


def _flat(M, p):
    p = np.atleast_2d(np.asarray(p, float))
    return _tf(M, np.column_stack([p, np.zeros(len(p))]))[:, :2]


def _moved_part(p, M):
    """kicad.read_board's record of a part, moved by M."""
    q = dict(p)
    over = M[2, 2] < 0
    q["at"] = _flat(M, [p["at"]])[0].tolist()
    plan = _flat(M, p["plan"])
    q["plan"] = (plan[::-1] if over else plan).tolist()
    z = sorted(_tf(M, [[0, 0, p["z"][0]], [0, 0, p["z"][1]]])[:, 2].tolist())
    q["z"], q["side"] = z, ({"top": "bottom", "bottom": "top"}[p["side"]] if over else p["side"])
    if p.get("_hull") is not None:
        q["_hull"] = _tf(M, p["_hull"])
    if p.get("_body") is not None:
        q["_body"] = (_tf(M, p["_body"][0]), p["_body"][1])
    if p.get("leads"):
        lp = _flat(M, p["leads"]["plan"])
        q["leads"] = {"plan": (lp[::-1] if over else lp).tolist(),
                      "z": sorted(_tf(M, [[0, 0, v] for v in p["leads"]["z"]])[:, 2].tolist())}
    q["pads"] = [{**d, "at": _flat(M, [d["at"]])[0].tolist()} for d in p["pads"]]
    c = p.get("connector")
    if c and c.get("out") is not None:
        out = M[:3, :3] @ _vec(c["out"])
        q["connector"] = {**c, "out": kicad._axis_str(out), "mouth": _tf(M, [c["mouth"]])[0].tolist()}
    return q


def _vec(v):
    from .handoff import _axis_vec
    return np.asarray(_axis_vec(v), float)


def _poly(p):
    from shapely.geometry import MultiPoint, Polygon
    p = np.asarray(p, float)
    g = Polygon(p) if len(p) >= 3 else MultiPoint(p).convex_hull
    return g if g.is_valid else g.buffer(0)


def read_copper(path, origin) -> dict:
    """What else is on the board, in the frame of kicad.read_board: {tracks: [{net, layer, a, b, width}], vias: [{net, at,
    size}], keepouts: [{layers, area, no}], locked: refs that are locked in KiCad, courtyards: {ref: [[x, y]]}, pads: {ref:
    [{at, size, net, through}]}}."""
    root = kicad.parse_sexpr(open(path, encoding="utf-8", errors="ignore").read())
    o = np.asarray(origin, float)
    at = lambda p: (np.atleast_2d(np.asarray(p, float)) - o) * [1.0, -1.0]
    names = {str(n[1]): str(n[2]) for n in kicad._all(root, "net") if len(n) > 2}

    def net(node):
        n = kicad._one(node, "net")
        return "" if n is None else names.get(str(n[-1]), str(n[-1]))
    tracks, vias, areas = [], [], []
    for k in ("segment", "arc"):
        for s in kicad._all(root, k):
            w = kicad._f((kicad._one(s, "width") or [0, 0.2])[1], 0.2)
            pts = [kicad._xy(s, n) for n in ("start", "mid", "end") if kicad._one(s, n) is not None]
            pts = at(pts)
            for a, b in zip(pts[:-1], pts[1:], strict=True):
                tracks.append({"net": net(s), "layer": str(kicad._layer(s)), "a": a.tolist(), "b": b.tolist(), "width": w})
    for v in kicad._all(root, "via"):
        vias.append({"net": net(v), "at": at(kicad._xy(v, "at"))[0].tolist(), "size": kicad._f(kicad._one(v, "size")[1], 0.6)})

    def zones(node, put):
        for z in kicad._all(node, "zone"):
            ko = kicad._one(z, "keepout")
            poly = kicad._one(z, "polygon")
            if ko is None or poly is None:
                continue
            ly = kicad._one(z, "layers") or kicad._one(z, "layer") or []
            no = [str(r[0]) for r in ko[1:] if isinstance(r, list) and len(r) > 1 and str(r[1]) == "not_allowed"]
            areas.append({"layers": [str(x) for x in ly[1:]], "no": no, "area": put(kicad._graphic(["gr_poly", *poly[1:]])[1]).tolist()})
    zones(root, at)
    locked, yards, pads = set(), {}, {}
    for fp in kicad._all(root, "footprint") + kicad._all(root, "module"):
        a = kicad._one(fp, "at")
        X, Y, A = kicad._f(a[1]), kicad._f(a[2]), kicad._f(a[3]) if len(a) > 3 else 0.0
        put = lambda p, X=X, Y=Y, A=A: at(kicad._fp_to_kicad(p, X, Y, A))
        ref = str(kicad._props(fp).get("Reference", "?"))
        if kicad._flag(fp, "locked"):
            locked.add(ref)
        zones(fp, at)                       # KiCad keeps a footprint's areas in the board's own coordinates
        its = [kicad._graphic(g) for g in fp[1:] if isinstance(g, list) and g and str(g[0]).startswith("fp_")
               and str(kicad._layer(g) or "").endswith("CrtYd")]
        its = [i for i in its if i[0]]
        if its:
            lp, stray = kicad._loops(its)
            big = max(lp, key=lambda q: abs(kicad._area(q))) if lp and not stray else kicad._hull2(np.concatenate([p for _, p in its]))
            if len(big) >= 3:
                yards[ref] = put(big).tolist()
        for pd in kicad._all(fp, "pad"):
            sz = kicad._one(pd, "size")
            if sz is not None:
                pads.setdefault(ref, []).append({"at": put(kicad._xy(pd, "at")[:2])[0].tolist(), "net": net(pd), "through": str(pd[2]) == "thru_hole",
                                                 "size": [kicad._f(sz[1]), kicad._f(sz[2])]})
    return {"tracks": tracks, "vias": vias, "keepouts": areas, "locked": locked, "courtyards": yards, "pads": pads}


# --- the form, and the board in it ---------------------------------------------------------

class _Shorter:
    """formgrowth.Grown the other way: a form with the slab from `at` to `at + length` taken out across `axis`, the two ends
    brought together, and what stands in or on it moved to match. Said with `step`, the most the outline changes across the cut."""

    def __init__(self, axis, at, length):
        self.axis, self.at, self.length = int(axis), float(at), float(length)

    def far(self, p):
        p = np.asarray(p, float)
        out = np.zeros(p.shape)
        out[..., self.axis] = -np.clip(p[..., self.axis] - self.at, 0.0, self.length)
        return out

    def shape(self, sh, whole=False):
        from .formgrowth import _mesh
        from .shapes import MeshShape, manifold_from_trimesh, trimesh_from_manifold
        lo, hi = (np.asarray(v, float) for v in sh.bounds())
        k, n = self.axis, np.eye(3)[self.axis]
        m = _mesh(sh).copy()
        if whole or hi[k] <= self.at or lo[k] >= self.at + self.length:
            by = self.far(0.5 * (lo + hi))
            return sh if not by.any() else MeshShape(m.apply_translation(by))
        man = manifold_from_trimesh(m)
        near = man.trim_by_plane((-n).tolist(), -self.at)
        # (a hair of overlap: two faces that only touch leave a film between them, and the inside of the form would read as a wall)
        far = man.trim_by_plane(n.tolist(), self.at + self.length).translate((-(self.length + 2e-3) * n).tolist())
        return MeshShape(trimesh_from_manifold(near + far))

    def openings(self, ops):
        from .formgrowth import Grown
        return Grown.openings(self, ops)

    def components(self, comps, base_dir=None):
        from .formgrowth import Grown
        return Grown.components(self, comps, base_dir)


class _Scene:
    """A brief's form with its parts, and the board among them that is asked about."""

    def __init__(self, brief, base_dir, board, fixed, tmp, on_progress=None):
        from .handoff import _fine_mesh_shape, _shape_spec
        from .interiorfits import wall_accuracy
        from .placement import _axis_name, component_mesh
        from .shapes import shape_from_spec
        from .spec import _leg_direction, drawn_aperture
        self.say = on_progress or (lambda *_: None)
        self.brief, self.base = brief, base_dir
        given = [dict(c, id=c.get("id") or f"component-{i}") for i, c in enumerate(brief.get("components") or [])]
        kids = {c.get("installedOn") for c in given}
        ask = [c for c in given if c.get("kicad")] or [c for c in given if c["id"] in kids]
        if board is not None:
            ask = [c for c in given if c["id"] == board]
        if not ask:
            raise ValueError("board advice: no board in the brief" + (f" called {board!r}" if board else
                             " (a component with `kicad`, or one that others are installedOn)"))
        self.id, self.record, self.copper = ask[0]["id"], None, None
        comps = []
        for c in given:
            if not c.get("kicad"):
                comps.append({**c, **({"shape": _shape_spec(c["shape"], base_dir)} if isinstance(c.get("shape"), str) else {})})
                continue
            import trimesh
            # (what the brief says of the board beside `kicad` stays: an opening it looks out of was dropped on the way, kicad._COMPONENT_KEYS)
            said = {k: v for k, v in c.items() if k not in ("kicad", "shape", "size", "center")}
            comps += [{**(said if x["id"] == c["id"] else {}), **x, "shape": _shape(trimesh.load(x["shape"]["path"], force="mesh"))}
                      for x in kicad.enclosure_components(c, base_dir, tmp)[0]]
            if c["id"] == self.id:
                self.record = kicad.load_board(c, base_dir)
                self.copper = read_copper(self.record["file"], self.record["origin"])
        self.comps = self._ports(comps)
        byid = self.byid = {c["id"]: c for c in self.comps}
        b = brief
        from .enclosure import _as_surface
        self.exterior = _as_surface(_fine_mesh_shape(_shape_spec(b["exterior"], base_dir, one=True), None))
        sk = b.get("skin", 1.0)
        self.skin = float(sk["thickness"] if isinstance(sk, dict) else sk)
        lo, hi = (np.asarray(v, float) for v in self.exterior.bounds())
        self.openings = []
        for j, o in enumerate(b.get("openings") or []):
            o = dict(o) if isinstance(o, dict) and "shape" in o else {"shape": o}
            sh = shape_from_spec(_shape_spec(o["shape"], base_dir))
            inward = o.get("inward") or _axis_name(0.5 * (lo + hi) - 0.5 * np.sum(np.asarray(sh.bounds(), float), axis=0))
            depth = float(o.get("depth") or round(self.skin + 0.2, 3))
            ap = drawn_aperture(self.exterior, sh, _leg_direction(inward, f"openings[{j}].inward"), depth)
            self.openings.append({"id": o.get("id") or f"opening-{j}", "shape": ap if ap is not None else sh, "whole": sh,
                                  "inward": inward, "depth": depth})
        self.fixed = [(f.get("id") or f"fixed-{i}", _fine_mesh_shape(_shape_spec(f["shape"], base_dir), None)) for i, f in enumerate(b.get("fixed") or [])]
        from .enclosure import _abs_paths
        self.fixed += [(k.get("id") or f"keepOut-{i}", shape_from_spec(_abs_paths(k["shape"], base_dir), None))
                       for i, k in enumerate(b.get("keepOut") or []) if isinstance(k, dict) and k.get("partsOut")]
        self.accuracy, self.accuracyFrom = wall_accuracy(b.get("material", "pa12"), b.get("process"))
        self.locked = (self.copper or {}).get("locked") or set()
        self.fixedRefs = set(fixed or ()) | self.locked
        self.meshes = {i: component_mesh(c, base_dir) for i, c in byid.items()}
        self._items()
        self._forms, self.tries = {}, 0

    def _ports(self, comps):
        """The parts list with every wire end that is given as a point of a component made a port of it."""
        out = [dict(c) for c in comps]
        byid = {c["id"]: c for c in out}
        self.wires = []
        for i, w in enumerate(self.brief.get("wires") or []):
            w = {**w, "id": w.get("id") or f"wire-{i}"}
            for end in ("from", "to"):
                e = w[end]
                if isinstance(e, dict) and e.get("component") in byid and e.get("at") is not None:
                    c = byid[e["component"]]
                    pid = f"{w['id']}-{end}"
                    c["ports"] = list(c.get("ports") or []) + [{**{k: e[k] for k in ("at", "direction", "up", "relief") if k in e}, "id": pid}]
                    w[end] = f"{e['component']}.{pid}"
            self.wires.append(w)
        return out

    # what is on the board, each thing that can move or touch by itself
    def _items(self):
        self.items = {}
        rec = self.record
        on = [c for c in self.comps if c.get("installedOn") == self.id]
        if rec is not None:
            for p in rec["parts"]:
                cid = f"{self.id}-{p['ref']}"
                self.items[p["ref"]] = {"comp": cid if cid in self.byid else None, "part": p, "mesh": _tri(kicad.part_manifold(p)),
                                        "movable": p["ref"] not in self.fixedRefs}
        mine = {v["comp"] for v in self.items.values()}
        for c in on:
            if c["id"] in mine:
                continue
            m = self.meshes[c["id"]]
            hull = _hull(np.asarray(m.vertices)[:, :2])
            z = np.asarray(m.bounds)[:, 2]
            conn = None
            if c.get("alignTo") or c.get("ports"):
                out = (c.get("alignTo") or {}).get("face") or c["ports"][0]["direction"]
                from .placement import _face_point
                conn = {"out": out, "mouth": (c["ports"][0]["at"] if c.get("ports") else _face_point(np.asarray(m.vertices), _vec(out)).tolist())}
            mid = 0.5 * (np.asarray(m.bounds)[0] + np.asarray(m.bounds)[1])
            face = np.array([0.0, rec["thickness"]]) if rec is not None else np.asarray(self.meshes[self.id].bounds)[:, 2]
            self.items[c["id"]] = {"comp": c["id"], "mesh": m, "movable": conn is not None and rec is None and c["id"] not in self.fixedRefs,
                                   "part": {"ref": c["id"], "at": mid[:2].tolist(), "plan": hull.tolist(), "z": z.tolist(), "pads": [],
                                            "side": "top" if mid[2] > 0.5 * face.sum() else "bottom", "height": float(z[1] - z[0]),
                                            **({"connector": conn} if conn else {})}}
        for r, it in self.items.items():
            al = (self.byid.get(it["comp"]) or {}).get("alignTo") if it["comp"] else None
            it["opening"] = (al or {}).get("opening")
            it["points"] = _points(it["mesh"])
            p = it["part"]
            it["assumed"] = {"height": p.get("heightFrom") == "assumed", "plan": p.get("heightFrom") == "assumed" and p.get("planFrom") in ("courtyard", "pads")}
        if rec is not None:
            self.bare = _tri(kicad.board_manifold(rec, with_parts=False))
            self.outline, self.cutouts, self.thick = _poly(rec["outline"]), [_poly(c) for c in rec["cutouts"]], rec["thickness"]
        else:
            m = self.bare = self.meshes[self.id]
            self.outline, self.cutouts, self.thick = _poly(_hull(np.asarray(m.vertices)[:, :2])), [], float(np.ptp(np.asarray(m.bounds)[:, 2]))
        self.holes = {h["ref"] if [x["ref"] for x in rec["holes"]].count(h["ref"]) == 1 else f"{h['ref']}@{h['at'][0]:g},{h['at'][1]:g}": h
                      for h in rec["holes"]} if rec is not None else {}
        self.barePoints = _points(self.bare, 0.8, 6000)
        # openings a part of the board is said to stand in: what stands there is where its opening is
        self.through = sorted({o for c in [self.byid[self.id], *on] for o in c.get("through") or []})

    def board_with(self, moves=None, skip=(), free=(), holes=None):
        """The parts list with the board changed in memory: moves {ref: 4x4}, skip: refs left off it, free: refs whose opening
        is let go, holes {hole: [x, y]}."""
        moves, holes = moves or {}, holes or {}
        skip = set(skip)
        gone = {self.items[r]["comp"] for r in skip} - {None}
        out = []
        for c in self.comps:
            if c["id"] in gone:
                continue
            if c["id"] == self.id and self.record is not None:
                rec = dict(self.record)
                rec["parts"] = [_moved_part(p, moves[p["ref"]]) if p["ref"] in moves else p for p in rec["parts"] if p["ref"] not in skip]
                rec["holes"] = [{**h, "at": list(holes.get(k, h["at"]))} for k, h in self.holes.items()]
                own = {r for r, it in self.items.items() if it["comp"]}
                c = {**c, "shape": _shape(kicad.board_manifold(rec, skip=own))}
                if isinstance(c.get("mount"), dict) and c["mount"].get("holes") and "mount" not in self.byid[self.id].get("kicad", {}):
                    byref = {(round(h["at"][0], 4), round(h["at"][1], 4)): k for k, h in self.holes.items()}
                    c["mount"] = {**c["mount"], "holes": [
                        {**h, "at": list(holes.get(byref.get((round(h["at"][0], 4), round(h["at"][1], 4))), h["at"]))} for h in c["mount"]["holes"]]}
            ref = next((r for r, it in self.items.items() if it["comp"] == c["id"]), None)
            if ref in moves:
                M = moves[ref]
                m = self.meshes[c["id"]].copy()
                m.apply_transform(M)
                c = {k: v for k, v in c.items() if k not in ("size", "center")} | {"shape": _shape(m)}
                if c.get("ports"):
                    c["ports"] = [{**p, "at": _tf(M, [p["at"]])[0].tolist(), "direction": (M[:3, :3] @ _vec(p["direction"])).tolist(),
                                   **({"up": (M[:3, :3] @ _vec(p["up"])).tolist()} if p.get("up") is not None else {})} for p in c["ports"]]
                if c.get("alignTo"):
                    c["alignTo"] = {**c["alignTo"], "face": kicad._axis_str(M[:3, :3] @ _vec(c["alignTo"].get("face", "+x")))}
            if ref in free:
                c = {k: v for k, v in c.items() if k != "alignTo"}
            out.append(c)
        return out

    # --- the same placement as `loadpath enclosure`
    def place(self, comps, form=None, openings=None, exterior=None, cables=True):
        """placement.place with the clearances, ways in and cables enclosure.enclosure gives it: by the worst sizes, else by
        root sum square. form: a Grown or _Shorter to put them in."""
        from .placement import place
        b = self.brief
        self.tries += 1
        ext, ops, fixed = exterior or self.exterior, [dict(o) for o in openings or self.openings], self.fixed
        if form is not None:
            ext, ops, comps = form.shape(ext), form.openings(ops), form.components(comps)
            fixed = [(i, form.shape(sh)) for i, sh in fixed]
        rules = dict(b.get("placement") or {})
        rules.pop("growth", None)
        ids = {c["id"] for c in comps}
        judge = None
        wires = [w for w in self.wires if all(not isinstance(w[e], str) or w[e].split(".")[0] in ids for e in ("from", "to"))]
        wo = rules.pop("wires", None) or {}
        if wires and cables:
            from .wires import placement_judge
            judge = placement_judge(wires, comps, weight=float(wo.get("weight", 0.15)), physics=bool(wo.get("physics", True)))
        aware = rules.get("assemblyAware", True) and not b.get("split")
        access = self._access(comps, ext, ops, fixed) if aware else None
        r = None
        # (a board with a clearance of its own, and nothing else to place: the second question is the first one again)
        said = rules.get("margin") is not None or all(
            c.get("margin") is not None for c in comps if not c.get("installedOn") and c.get("place") != "given" and not c.get("external"))
        for seats in ("worst",) if said else ("worst", "rss"):
            x = place(ext, comps, skin=self.skin, openings=[dict(o) for o in ops], fixed=fixed, rules=rules, judge=judge, pitch=rules.get("pitch"),
                      beam=int(rules.get("beam", 3)), margin=rules.get("margin"), access=access, material=b.get("material", "pa12"),
                      process=b.get("process"), seats=seats)
            if r is None or (x["best"] is not None and (r["best"] is None or len(x["blocked"]) < len(r["blocked"]))):
                r = x
            if r["best"] is not None and not r["blocked"]:
                break
        return r

    def _access(self, comps, ext, ops, fixed):
        """The way in enclosure.enclosure asks of each position of a product in one piece."""
        from .enclosure import _GridShape, _Obstacles, _way_in
        from .spec import _skin
        b = self.brief
        key = (id(ext), len(ops))
        if key not in self._forms:
            sk = dict(b["skin"]) if isinstance(b.get("skin"), dict) else {"thickness": self.skin}
            sk["openings"] = list(sk.get("openings") or []) + [{"shape": o["shape"], "inward": o["inward"], "depth": o["depth"]} for o in ops]
            self._forms[key] = (_GridShape(_skin(sk, [ext])[1]), [_GridShape(sh) for _, sh in fixed], ext)
        skin, stand, _ = self._forms[key]
        byid = {c["id"]: c for c in comps}
        order = list(b.get("assembly") or []) + [c["id"] for c in comps]
        rank = {g: i for i, g in reversed(list(enumerate(order)))}
        lo, hi = (np.asarray(v, float) for v in ext.bounds())
        tol = float(b.get("pathTolerance", 0.25))

        def access(gid, sdf, bounds, placed):
            if byid[gid].get("external") or (byid[gid].get("fixed") and byid[gid].get("insertFrom")):
                return True
            earlier = [v for k, v in placed.items() if rank.get(k, 1e9) < rank.get(gid, 1e9)]
            walls = _Obstacles([skin.sdf] + [s.sdf for s in stand], [(sdf, bounds), *placed.values()], earlier)
            hint = byid[gid].get("insertFrom") if isinstance(byid[gid].get("insertFrom"), str) else None
            return _way_in(sdf, bounds, None, walls, (lo, hi), float(byid[gid].get("pathTolerance", tol)), hint, None)["insertFrom"]
        return access

    def fits(self, form=None, cables=True, **change):
        """A changed board put in: {ok, why, R, T (the board's pose), layout}. cables False: whether or not its cables can be laid."""
        r = self.place(self.board_with(**change), form, cables=cables)
        at = ((r["best"] or {}).get("components") or {}).get(self.id)
        why = "; ".join(f"{k}: {v.get('reason')}" for k, v in r["blocked"].items()) if r["blocked"] else None
        out = {"ok": r["best"] is not None and not r["blocked"], "why": why, "layout": r["best"], "blocked": r["blocked"]}
        if at is not None:
            M = np.asarray(at["matrix"], float)
            out["R"], out["T"] = M[:3, :3], M[:3, 3]
        return out

    # --- room round the board as it lies
    def room(self, lay):
        """A function: mm of room at points of the product, off the skin (an opening being room), the fixed parts and the
        other parts of the layout."""
        from .placement import _body, _faces_exact, _mouth, _opening_room, _Rim, _through_room
        lo, hi = (np.asarray(v, float) for v in self.exterior.bounds())
        _faces_exact(self.exterior, self.skin + 1.0)
        ops = {}
        for o in self.openings:
            o = {**o, "reach": self.skin + 1.0}
            _mouth(o, self.exterior, 0.5 * (lo + hi))
            ops[o["id"]] = o
        self.mouths = ops
        mine = {self.id, *(c["id"] for c in self.comps if c.get("installedOn") == self.id)}
        others = {i: _body(m) for i, m in lay["meshes"].items() if i not in mine}
        for sh in others.values():
            _faces_exact(sh)
        ports = [it["opening"] for it in self.items.values() if it["opening"]]
        need = self.margin()
        rec = {it["opening"]: float((self.byid[it["comp"]].get("alignTo") or {}).get("recess", 0.3)) - need for it in self.items.values() if it["opening"]}
        rim = _Rim(self.exterior, self.skin, ops) if ops else None        # the skin's bead round a hole is no wall, here as in `place`

        def wall(p):
            e = self.exterior.sdf(p)
            r = -(e + self.skin)
            for i, o in ops.items():
                r = np.maximum(r, _opening_room(o, p, e, rec.get(i, 0.3)))
            if self.through:
                r = np.maximum(r, _through_room(ops, self.through, p, e))
            return r if rim is None else np.maximum(r, rim.room(p, e))

        def f(p, who=False):
            rows = [wall(p)] + [sh.sdf(p) for _, sh in self.fixed] + [sh.sdf(p) for sh in others.values()]
            if who:
                return rows, ["the skin", *(i for i, _ in self.fixed), *others]
            return np.minimum.reduce(rows)
        f.ports = ports
        return f

    def margin(self):
        """mm of clearance the board keeps, as placement gives it."""
        from .interiorfits import side_gap
        c = self.byid[self.id]
        if c.get("margin") is not None:
            return float(c["margin"])
        m = (self.brief.get("placement") or {}).get("margin")
        if m is not None:
            return float(m)
        return float(min(side_gap(c, np.ptp(np.asarray(self.meshes[self.id].bounds), axis=0), self.brief.get("material", "pa12"),
                                  self.brief.get("process"))[0]))


def _tri(man):
    from .shapes import trimesh_from_manifold
    return trimesh_from_manifold(man)


def _shape(m):
    from .shapes import MeshShape
    return MeshShape(m if hasattr(m, "vertices") else _tri(m))


def _hull(p):
    return kicad._hull2(np.asarray(p, float))


def _points(mesh, step=0.8, cap=2500):
    from .placement import _dense
    n = int(np.clip(mesh.area / step ** 2, 60, cap))
    p = _dense(mesh, math.sqrt(max(mesh.area, 1e-6) / n), n)
    return p if len(p) <= 4 * cap else p[np.linspace(0, len(p) - 1, 4 * cap).astype(int)]


# --- what limits the form --------------------------------------------------------------------

_SLACK = 0.05


def _shortfall(room, p, need):
    """mm the worst of the points is short of its clearance (negative: to spare)."""
    return float(need - room(p).min())


def _travel(room, p, d, need, far, step=0.25):
    """mm the points can go along d before one comes nearer than `need` to anything (nearer than it is already, for one that slides
    along a wall it is close to), and what it meets there."""
    r0 = room(p)
    lim = np.minimum(need, r0) - _SLACK
    n = int(math.ceil(far / step))
    lo = 0.0
    for a in range(1, n + 1, 16):
        s = np.arange(a, min(a + 16, n + 1)) * step
        q = (p[None] + s[:, None, None] * d).reshape(-1, 3)
        hit = (room(q).reshape(len(s), -1) < lim).any(axis=1)
        if hit.any():
            i = int(np.argmax(hit))
            lo, hi = s[i] - step, s[i]
            for _ in range(7):
                mid = 0.5 * (lo + hi)
                if (room(p + mid * d) < lim).any():
                    hi = mid
                else:
                    lo = mid
            q = p + hi * d
            rows, names = room(q, who=True)
            j = int(np.argmin(np.minimum.reduce(rows) - lim))
            return max(lo - _SLACK, 0.0), names[int(np.argmin([r[j] for r in rows]))]
    return float(far), None


def _limits(sc, at, room, need, moves=None):
    """For each way in the product, how far each thing on the board can go: {way: [(mm, ref or None for the laminate, what it
    meets)] nearest first}."""
    far = 0.5 * float(np.min(np.ptp(np.asarray(sc.exterior.bounds(), float), axis=0)))
    out = {}
    for w in _DIRS:
        d, rows = _unit(w), []
        for ref, it in [(None, None), *sc.items.items()]:
            p = sc.barePoints if ref is None else (_tf(moves[ref], it["points"]) if moves and ref in moves else it["points"])
            q = p @ at["R"].T + at["T"]
            mm, hits = _travel(room, q, d, need, far)
            rows.append((round(float(mm), 3), ref, hits))
        out[w] = sorted(rows, key=lambda r: r[0])
    return out


# --- where on the board a part could go ----------------------------------------------------------

def _silhouette(mesh):
    """A body seen from above, its hollows filled."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from .shapes import manifold_from_trimesh
    return unary_union([Polygon(p).buffer(0) for p in manifold_from_trimesh(mesh).project().to_polygons() if len(p) >= 3])


def _yard(sc, ref, M=None):
    """A part's courtyard, moved."""
    y = ((sc.copper or {}).get("courtyards") or {}).get(ref)
    p = sc.items[ref]["part"]
    g = _poly(y if y is not None else p["plan"])
    g = g if y is not None else g.buffer(COURTYARD, join_style=2)
    if M is None:
        return g
    from shapely.affinity import affine_transform
    return affine_transform(g, [M[0, 0], M[0, 1], M[1, 0], M[1, 1], M[0, 3], M[1, 3]])


def _side(sc, ref, M=None):
    s = sc.items[ref]["part"]["side"]
    return s if M is None or M[2, 2] > 0 else {"top": "bottom", "bottom": "top"}[s]


def _screw_ring(h):
    """mm round a hole's middle that its screw's head and its sleeve take (kicad.read_board's own rule)."""
    from .fasteners import METRIC
    if h.get("screw") not in METRIC:
        return 0.5 * h["drill"] + COURTYARD
    nom = float(h["screw"][1:])
    return max(0.5 * METRIC[h["screw"]][1] + 0.5, 0.5 * nom + max(1.5, 0.35 * nom), 0.5 * h["pad"])


def _in_the_way(sc, ref, M) -> dict:
    """What stands on the board where the part would go, as the file shows it."""
    from shapely.geometry import LineString, Point
    from shapely.strtree import STRtree
    if sc.copper is None:
        return {"unmeasured": "no board file: what stands on the board there is not known"}
    if not hasattr(sc, "_board"):
        c = sc.copper
        sc._board = {
            "yards": {r: _yard(sc, r) for r in sc.items if sc.items[r]["part"].get("footprint")},
            "leads": {r: _poly(it["part"]["leads"]["plan"]) for r, it in sc.items.items() if it["part"].get("leads")},
            "tracks": [LineString([t["a"], t["b"]]).buffer(0.5 * t["width"]) if t["a"] != t["b"] else Point(t["a"]).buffer(0.5 * t["width"]) for t in c["tracks"]],
            "vias": [Point(v["at"]).buffer(0.5 * v["size"]) for v in c["vias"]],
            "keep": [_poly(k["area"]) for k in c["keepouts"]]}
        sc._board["tree"] = STRtree(sc._board["tracks"])
    bd, cu = sc._board, sc.copper
    body = _yard(sc, ref, M)
    side = _side(sc, ref, M)
    face = "F" if side == "top" else "B"
    it = sc.items[ref]
    parts = [r for r, y in bd["yards"].items() if r != ref and sc.items[r]["part"]["side"] == side and y.intersection(body).area > 1e-3]
    parts += [f"{r} (its leads)" for r, y in bd["leads"].items() if r != ref and sc.items[r]["part"]["side"] != side and y.intersection(body).area > 1e-3]
    if it["part"].get("leads"):
        mine = _poly(_flat(M, it["part"]["leads"]["plan"]))
        parts += [f"{r} (under its leads)" for r, y in bd["yards"].items()
                  if r != ref and sc.items[r]["part"]["side"] != side and y.intersection(mine).area > 1e-3]
    # what the brief puts on the board and its file does not have (a speaker box, a module on a header) has the board under it to itself:
    # the room inside a speaker's box is the speaker's
    bodies = []
    for r, other in sc.items.items():
        if not other["part"].get("footprint") and r != ref and other["part"]["side"] == side:
            if "stands" not in other:
                other["stands"] = _silhouette(other["mesh"])
            if other["stands"].intersection(body).area > 1e-3:
                bodies.append(r)
    pads = cu["pads"].get(ref) or []
    own = {p["net"] for p in pads if p["net"]}
    a = abs(math.degrees(math.atan2(M[1, 0], M[0, 0]))) % 180.0
    from shapely.geometry import box
    lands = []
    turn = math.radians(float(it["part"].get("angle") or 0.0))
    for p in pads:
        x, y = _flat(M, [p["at"]])[0]
        w, h = p["size"]
        # a pad turned with its part and with the move: a box round it as it lies
        t = abs(turn) + math.radians(a)
        w, h = abs(w * math.cos(t)) + abs(h * math.sin(t)), abs(w * math.sin(t)) + abs(h * math.cos(t))
        lands.append((box(x - 0.5 * w - COPPER, y - 0.5 * h - COPPER, x + 0.5 * w + COPPER, y + 0.5 * h + COPPER), p))
    under = [i for i in bd["tree"].query(body) if cu["tracks"][i]["layer"].startswith(face) and bd["tracks"][i].intersects(body)]
    meet = sorted({int(i) for g, p in lands for i in bd["tree"].query(g) if bd["tracks"][i].intersects(g) and cu["tracks"][i]["net"] != p["net"]
                   and (p["through"] or cu["tracks"][i]["layer"].startswith(face))})
    v_under = [i for i, v in enumerate(bd["vias"]) if v.intersects(body)]
    v_meet = sorted({i for g, p in lands for i, v in enumerate(bd["vias"]) if v.intersects(g) and cu["vias"][i]["net"] != p["net"]})
    keep = [k for k, g in zip(cu["keepouts"], bd["keep"], strict=True) if g.intersects(body) and
            ("footprints" in k["no"] or "pads" in k["no"] or ("tracks" in k["no"] and own)) and
            any(ly.startswith((face, "*", "F&B")) for ly in k["layers"])]
    screws = [n for n, h in sc.holes.items() if Point(h["at"]).distance(body) < _screw_ring(h) - 1e-6]
    off = body.difference(sc.outline).area + sum(c.intersection(body).area for c in sc.cutouts)
    return {"parts": sorted(parts), **({"bodies": sorted(bodies)} if bodies else {}), "holes": screws, "keepouts": len(keep),
            "tracks": {"under": len(under), "nets": len({cu["tracks"][i]["net"] for i in under}), "meetItsPads": len(meet)},
            "vias": {"under": len(v_under), "meetItsPads": len(v_meet)},
            "offBoard": round(off, 1), "reconnect": {"pads": sum(1 for p in pads if p["net"]), "nets": sorted(own)}}


def _free(way):
    return not way.get("unmeasured") and not (way["parts"] or way.get("bodies") or way["holes"] or way["keepouts"])


def _spots(sc, ref, at, room, need, extra=(), over=True, most=4000):
    """Places on the board where the part would have its room in the product: [(M, in the way)], those with nothing in the
    way first, then the nearest. extra: further shifts (product frame) it must have room at too."""
    from shapely.geometry import Point
    it = sc.items[ref]
    here = np.asarray(it["part"]["at"], float)
    pts = it["points"]
    pts = pts if len(pts) <= 400 else np.vstack([pts[np.linspace(0, len(pts) - 1, 300).astype(int)], _corners(it["mesh"])])
    lo, hi = np.array(sc.outline.bounds[:2]), np.array(sc.outline.bounds[2:])
    h = max(1.0, math.sqrt(float(np.prod(hi - lo)) / most))
    X, Y = np.meshgrid(np.arange(lo[0], hi[0] + h, h), np.arange(lo[1], hi[1] + h, h), indexing="ij")
    # from where it is, so that a short move is a round number along one edge
    X, Y = X - X.flat[0] + here[0] - h * round((here[0] - lo[0]) / h), Y - Y.flat[0] + here[1] - h * round((here[1] - lo[1]) / h)
    to = np.column_stack([X.ravel(), Y.ravel()])
    to = to[[sc.outline.contains(Point(p)) for p in to]]
    to = to[np.argsort(np.linalg.norm(to - here, axis=1), kind="stable")]
    out, n = [], 0
    shifts = [np.zeros(3), *extra]
    cand = []
    yard = _yard(sc, ref)
    for flip in ([None, sc.thick] if over else [None]):
        for turn in (0.0, 90.0):
            M0 = _rigid(here, here, turn, flip)
            q0 = _tf(M0, pts)
            for i in range(0, len(to), 200):
                t = to[i:i + 200] - here
                q = (q0[None] + np.column_stack([t, np.zeros(len(t))])[:, None]).reshape(-1, 3) @ at["R"].T + at["T"]
                ok = np.ones(len(t), bool)
                for s in shifts:
                    ok &= room(q + s).reshape(len(t), -1).min(axis=1) >= need - _SLACK
                for j in np.flatnonzero(ok):
                    M = M0.copy()
                    M[:2, 3] += t[j]
                    cand.append((float(np.linalg.norm(t[j])) + (3.0 if turn else 0.0) + (10.0 if flip is not None else 0.0), M))
    cand.sort(key=lambda c: c[0])
    for d, M in cand:
        if n >= 1500:
            break
        n += 1
        way = _in_the_way(sc, ref, M)
        if way.get("offBoard", 0) > 0.01 * yard.area + 0.05 or way.get("bodies"):
            continue                                # (a resistor can make way for it, a speaker box cannot)
        clear = _free(way)
        out.append((0 if clear else 1 + len(way.get("parts") or []) + 2 * len(way.get("holes") or []) + 3 * (way.get("keepouts") or 0), d, M, way))
        if clear:
            break
    out.sort(key=lambda r: (r[0], r[1]))
    return [(M, way) for _, _, M, way in out]


def _corners(mesh):
    lo, hi = np.asarray(mesh.bounds, float)
    v = np.asarray(mesh.vertices, float)
    ext = [v[np.argmax(v @ d)] for d in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).reshape(3, -1).T if d.any()]
    return np.array(ext)


def _edge(poly, out, along):
    """Where the outline ends that way, on the line `along` mm across it."""
    from shapely.geometry import LineString
    u = np.array([-out[1], out[0]])
    c = u * along
    cut = poly.intersection(LineString([c - 1e3 * out, c + 1e3 * out]))
    return None if cut.is_empty else float(max((np.asarray(g.coords) @ out).max() for g in getattr(cut, "geoms", [cut])))


def _facing(sc, ref, out, along, over=None):
    """The socket's move to the edge its `out` (board frame, 2D unit) points over, its mouth `along` mm across it and as far past the
    edge as it stands now (or `over` mm)."""
    p = sc.items[ref]["part"]
    c = p["connector"]
    o0, m0 = _vec(c["out"])[:2], np.asarray(c["mouth"], float)[:2]
    e0 = _edge(sc.outline, o0, float(m0 @ [-o0[1], o0[0]]))
    past = float(m0 @ o0 - e0) if e0 is not None else 0.0
    e1 = _edge(sc.outline, np.asarray(out, float), along)
    if e1 is None:
        return None
    turn = math.degrees(math.atan2(o0[0] * out[1] - o0[1] * out[0], o0 @ out))
    M = _rigid(p["at"], p["at"], turn)
    want = np.asarray(out) * (e1 + (past if over is None else over)) + np.array([-out[1], out[0]]) * along
    M[:2, 3] += want - _flat(M, [m0])[0]
    return M


def _move(sc, ref, M) -> dict:
    p = sc.items[ref]["part"]
    a, b = np.asarray(p["at"], float), _flat(M, [p["at"]])[0]
    turn = round(math.degrees(math.atan2(M[1, 0] * (1 if M[2, 2] > 0 else -1), M[0, 0] * (1 if M[2, 2] > 0 else -1))), 1) % 360.0
    d = b - a
    return {"by": np.round(d, 2).tolist(), "mm": round(float(np.linalg.norm(d)), 2), "from": np.round(a, 2).tolist(), "to": np.round(b, 2).tolist(),
            **({"turn": turn} if turn else {}), **({"over": f"to the {_side(sc, ref, M)} face"} if M[2, 2] < 0 else {})}


def _words(m) -> str:
    x, y = m["by"]
    bits = [f"{abs(v):.1f} mm {'+' if v > 0 else '-'}{a}" for v, a in ((x, "x"), (y, "y")) if abs(v) >= 0.05]
    return ", ".join([*([" and ".join(bits)] if bits else []), *([f"turned {m['turn']:g} degrees"] if m.get("turn") else []),
                      *([m["over"] + ("" if bits else ", under where it is")] if m.get("over") else [])])


# --- the form longer or shorter, tried --------------------------------------------------------------

def _keep_off(sc, k):
    """Spans along an axis a cut should not run through: openings and the designer's fixed parts."""
    return [(i, float(sh.bounds()[0][k]), float(sh.bounds()[1][k])) for i, sh in [*((o["id"], o["shape"]) for o in sc.openings), *sc.fixed]]


def _grown(sc, way, length, wall, anchored):
    """The form `length` mm longer on the board's `way` side, cut between the board's own opening and `wall`, where the part meets it."""
    from .formgrowth import Grown, _mesh, best_cut
    k, s = _DIRS[way]
    off = _keep_off(sc, k)
    lo, hi = (np.asarray(v, float)[k] for v in sc.exterior.bounds())
    if anchored:
        # the other side of the opening that holds the board does nothing for what stands on this one
        a, b = next((a, b) for i, a, b in off if i == anchored)
        off += 4 * [("the wrong side of the opening", *((lo, b) if s > 0 else (a, hi)))]
    # nor does a length let in past the wall it meets: under a stepped roof only the high part would rise
    off += 4 * [("the wrong side of the wall", *((wall, hi) if s > 0 else (lo, wall)))]
    c = best_cut(_mesh(sc.exterior), k, off, sc.skin)
    return Grown({k: c["at"]}, length), {**c, "through": [t for t in c["through"] if not t.startswith("the wrong")],
                                         "wrong": any(t.startswith("the wrong") for t in c["through"])}


def _shorter(sc, way, length, anchored):
    """The form that much shorter on that side: the slab taken out where the outline changes least. None where there is none."""
    from .formgrowth import _mesh
    from .shapes import manifold_from_trimesh
    k, s = _DIRS[way]
    lo, hi = (np.asarray(v, float)[k] for v in sc.exterior.bounds())
    off = {i: (a, b) for i, a, b in _keep_off(sc, k)}
    # whole things a slab may not run through: the opening that holds the board, and parts placed as drawn
    whole = [off[anchored]] if anchored else []
    whole += [tuple(np.asarray(sc.meshes[c["id"]].bounds, float)[:, k]) for c in sc.comps if c.get("place") == "given" and not c.get("external")]
    a, b = (off[anchored][1], hi - sc.skin) if anchored and s > 0 else (lo + sc.skin, off[anchored][0]) if anchored else (lo + sc.skin, hi - sc.skin)
    turn = {0: [0, -90, 0], 1: [90, 0, 0], 2: [0, 0, 0]}[k]
    man = manifold_from_trimesh(_mesh(sc.exterior)).rotate(turn)
    sg = 1.0 if abs(man.bounding_box()[5] - hi) < 1e-3 else -1.0          # the axis turned onto z, or onto -z
    best = None
    for c in np.linspace(a + 0.02, b - length - 0.02, 24) if b - a > length + 0.1 else []:
        if any(c < q and c + length > p for p, q in whole):
            continue
        A, B = man.slice(sg * float(c)), man.slice(sg * float(c + length))
        change = (A - B).area() + (B - A).area()
        cut = sum(p < c + length and q > c for i, (p, q) in off.items())
        row = (cut, round(change, 1), float(c), A.area())
        if best is None or row[:2] < best[:2]:
            best = row
    if best is None:
        return None, "no straight length to take out there"
    return _Shorter(k, best[2], length), {"at": round(best[2], 2), "area": best[3], "change": best[1],
                                          "through": [i for i, (p, q) in off.items() if p < best[2] + length and q > best[2]]}


def _section(sc, way) -> float:
    """mm2 of the form across that axis, its largest: what a millimetre of it is worth."""
    from .formgrowth import _mesh
    k = _DIRS[way][0]
    m = _mesh(sc.exterior)
    # the outline seen along the axis
    from .shapes import manifold_from_trimesh
    turn = {0: (0, -90, 0), 1: (90, 0, 0), 2: (0, 0, 0)}[k]
    return float(manifold_from_trimesh(m).rotate(turn).project().area())


# --- the advice ------------------------------------------------------------------------------------

def _anchor(sc, skip=()):
    return next((it["opening"] for r, it in sc.items.items() if it["opening"] and r not in skip), None)


def _stays(sc, ref):
    return "locked in KiCad" if ref in sc.locked else "fixed"


def _takes(sc, f, **change):
    """Whether the board goes in with the change, its cables laid too. One that goes in and only its cables do not is taken, and says so."""
    t = sc.fits(cables=False, **change)                       # most changes that fail, fail on room alone, which is the quick question
    if t["ok"] and sc.wires:
        laid = sc.fits(**change)
        if laid["ok"]:
            return laid
        f["cables"] = "its cables cannot all be laid then: see to them next"
    return t


def _name(sc, ref):
    p = sc.items[ref]["part"]
    v = p.get("value") or ""
    return f"{ref} ({v})" if v and v != ref and len(v) < 32 else ref


def _question(sc, ref, way, rest):
    """A part whose size nobody gave: what is in its way is asked, not advised on. way: along the board's normal, its height counts;
    across it, its plan, which is assumed only where the footprint draws no body."""
    it = sc.items[ref]
    if not it["assumed"]["height" if way == "up" else "plan"]:
        return None
    p = it["part"]
    what = f"{p['height']:g} mm is assumed for its height" + (", and its courtyard for its body" if it["assumed"]["plan"] else "")
    return {"kind": "question", "ref": ref, "ask": f"How large is {_name(sc, ref)}{' (' + p['part'] + ')' if p.get('part') else ''}? The board file does not say: {what}. {rest}"}


def _too_tall(sc, ref, at, room, need, out, skip):
    """The board fits without this part and not with it: where else on the board it would go in, and what the form would need."""
    it = sc.items[ref]
    q = it["points"] @ at["R"].T + at["T"]
    short = {}
    bad = q[room(q) < need - _SLACK]            # what of it is in the way: that much has to come back, not the whole part
    bad = bad if len(bad) <= 400 else bad[np.linspace(0, len(bad) - 1, 400).astype(int)]
    far = np.arange(0.0, 12.01, 0.1)
    back = {}                                   # mm each of those points would have to come back from that way
    for w in _DIRS:
        ok = room((bad[None] - far[:, None, None] * _unit(w)).reshape(-1, 3)).reshape(len(far), -1) >= need - _SLACK
        back[w] = np.where(ok.any(axis=0), far[np.argmax(ok, axis=0)], np.inf)
    for w in _DIRS:
        # short at both ends (a roof over its body, a floor under its leads): both count
        other = back[("-" if w[0] == "+" else "+") + w[1]]
        mine = back[w] <= other
        mm = float(back[w][mine].max(initial=0.0) + other[~mine].max(initial=0.0))
        if np.isfinite(mm) and mine.any():
            short[w] = mm
    N = at["R"][:, 2] * (1.0 if it["part"]["side"] == "top" else -1.0)
    up = kicad._axis_str(N) if isinstance(kicad._axis_str(N), str) else None
    way = up if up in short else min(short, key=short.get) if short else None
    rows, names = room(q, who=True)
    worst = [float(r.min()) for r in rows]
    meets = names[int(np.argmin(worst))]
    f = {"kind": "part", "ref": ref, "why": f"{_name(sc, ref)} ({it['part'].get('height', 0):.1f} mm tall) does not go in where it is: it is "
         f"{need - min(worst):.1f} mm short of its {need:.2f} mm clearance to {meets}"
         + (f", {short[way]:.1f} mm too far {way}" if way else "") + ". Without it the board has its place."}
    ask = _question(sc, ref, "up" if way == up else "across", "As assumed it does not go in"
                    + (f"; it does if it stands no more than {it['part']['height'] - short[way]:.1f} mm" if way == up and way in short else "") + ".")
    if ask is not None:
        out["questions"].append(ask)
        return
    case = {}
    if way is not None:
        k, sg = _DIRS[way]
        case = _grow_for(sc, way, short[way], sg * float((sg * q[:, k]).max()) - sg * (short[way] - need), ref, skip)
    if not it["movable"]:
        f["fixed"] = _stays(sc, ref)
    else:
        spots = _spots(sc, ref, at, room, need)
        for M, onboard in spots[:3]:
            t = _takes(sc, f, moves={ref: M}, skip=[s for s in skip if s != ref])
            if t["ok"]:
                f.update({"move": _move(sc, ref, M), "_M": M, "board": onboard})
                f["gain"] = {"fits": {"before": False, "after": True}}
                if way is not None:
                    f["gain"]["form"] = {"along": way, "predicted": round(short[way], 2), "measured": case.get("mm"),
                                         "mm3": round(case["mm"] * _section(sc, way)) if case.get("mm") else None}
                break
        else:
            f["none"] = "no place on either face has the room for it" if not spots else "no place tried let the board in"
    out["findings"].append(f)
    if case:
        out["case"].append(case)


def _grow_for(sc, way, mm, wall, ref, skip) -> dict:
    """The form grown on that side until the board as it is goes in: the least that did, and the most that did not."""
    anchored = _anchor(sc)
    k = _DIRS[way][0]
    c = {"kind": "form", "for": ref, "along": way, "predicted": round(mm, 2)}
    lo, hi, fit = 0.0, None, None
    d = math.ceil(mm * 10.0 - 1e-6) / 10.0
    info = None
    for _ in range(4):
        form, info = _grown(sc, way, d, wall, anchored)
        if info["wrong"]:
            break
        r = sc.fits(form=form, cables=False, skip=[s for s in skip if s != ref])
        if r["ok"]:
            hi, fit = d, r
        else:
            lo = d
        if hi is not None and hi - lo <= 0.3 + 1e-9:
            break
        d = round(max(hi - 0.3, lo + 0.1) if hi is not None and lo == 0.0 else 0.5 * (lo + hi) if hi is not None else lo + 0.3, 2)
        if d <= 0:
            break
    if fit is None:
        c["unmeasured"] = "no cut beside the opening on that side" if info and info["wrong"] else "the board did not go in with the form grown either"
        c["say"] = f"the form about {mm:.1f} mm larger along {way} (not measured: {c['unmeasured']})"
        return c
    c.update({"mm": round(hi, 2), "notAt": round(lo, 2), "mm3": round(hi * _section(sc, way)),
              **({"through": info["through"]} if info["through"] else {})})
    c["say"] = f"leave {ref} where it is and make the form {hi:.1f} mm larger along {'xyz'[k]} on its {way} side ({c['mm3'] / 1000:.1f} cm3)"
    return c


def _to_opening(sc, ref, at, room, need, lay, others, out):
    """A socket that keeps its board out: onto the middle of its opening."""
    from .placement import _face_point
    it = sc.items[ref]
    oid = it["opening"]
    o = sc.mouths[oid]
    a = o["axis"]
    olo, ohi = (np.asarray(v, float) for v in o["shape"].bounds())
    oc = 0.5 * (olo + ohi)
    R, T = at["R"], np.array(at["T"], float)
    nb = R.T @ a
    face = _vec((sc.byid[it["comp"]]["alignTo"]).get("face", "+x"))
    now = R @ face
    f = {"kind": "socket", "ref": ref, "opening": oid}
    turned = float(now @ a) < 0.999
    f["why"] = (f"{_name(sc, ref)} faces {_ax(now)}, its opening {oid} is on the {_ax(a)} side" if turned else
                f"{_name(sc, ref)} is not in line with its opening {oid}") + ". Without it the board has its place."
    if abs(nb[2]) > 0.05:
        f["none"] = "its opening faces the flat of the board: no place on an edge faces it"
        out["findings"].append(f)
        return
    m = _face_point(np.asarray(it["mesh"].vertices), face)
    N, u = R[:, 2], np.cross(R[:, 2], a)
    rest = np.vstack([sc.barePoints, *(sc.items[r]["points"] for r in sc.items if r != ref and r not in others)]) @ R.T

    def slide(d, want):
        got = _travel(room, rest + T, d * np.sign(want), need, abs(want) + 0.3)[0] if abs(want) > 1e-3 else 0.0
        return float(np.sign(want) * min(got, abs(want)))
    # level first: the board comes up or down to its opening
    held = _anchor(sc, skip=(ref,)) is not None
    dz = float((oc - (R @ m + T)) @ N)
    z = slide(N, dz) if not held else 0.0
    T = T + z * N
    for _ in range(0 if held else 3):
        if abs(dz - z) <= 0.05:
            break
        # it catches on something beside it on the way: into the middle of its play across, and on
        for v in (u, a):
            T = T + 0.5 * (_travel(room, rest + T, v, need, 8.0)[0] - _travel(room, rest + T, -v, need, 8.0)[0]) * v
        more = slide(N, dz - z)
        z, T = z + more, T + more * N
    if abs(dz - z) > 0.05:
        f["off"] = {"up": round(dz - z, 2)}
        f["none"] = (f"the board can come only {abs(z):.1f} of the {abs(dz):.1f} mm {'up' if dz > 0 else 'down'} its opening is from it: "
                     "no place on the board changes a socket's height")
        _shift_opening(sc, ref, -(dz - z) * N, out, f)
        out["findings"].append(f)
        return
    out2 = (nb[:2] / np.linalg.norm(nb[:2]))
    ub = np.array([-out2[1], out2[0]])
    if not turned:
        # with the board in the middle of its room, where the least play is left on both sides; what its play could give is said beside it
        if not held:
            T = T + 0.5 * (_travel(room, rest + T, u, need, 8.0)[0] - _travel(room, rest + T, -u, need, 8.0)[0]) * u
        d0 = float((oc - (R @ m + T)) @ u)
        give = slide(u, d0) if not held else 0.0
        f["off"] = {"across": round(abs(d0), 2), "boardCanGive": round(abs(give), 2)}
    want = float((R.T @ (oc - T))[:2] @ ub)                 # across the edge, in the board's frame
    M = _facing(sc, ref, out2, want)
    if M is None:
        f["none"] = "the board has no edge in line with the opening"
        out["findings"].append(f)
        return
    if not it["movable"]:
        f["fixed"] = _stays(sc, ref)
        _shift_opening(sc, ref, -d0 * u, out, f) if not turned else None
        out["findings"].append(f)
        return
    t = _takes(sc, f, moves={ref: M}, skip=others)
    if not t["ok"]:
        f["none"] = f"in line with its opening the board still has no place ({t['why']})"
    else:
        rec = t["layout"]["components"][it["comp"]]
        f.update({"move": _move(sc, ref, M), "_M": M, "board": _in_the_way(sc, ref, M)})
        f["gain"] = {"fits": {"before": False, "after": True}, "port": {"offset": rec.get("port", {}).get("offset"), "recess": rec.get("recess"),
                                                                     "recessAsked": rec.get("recessAsked")}}
        shift = f["move"]["mm"] if not turned else None
        if shift is not None:
            f["gain"]["port"]["offBefore"] = {"predicted": round(abs(d0), 2), "measured": shift, "leastThatDoes": round(abs(d0) - abs(give), 2)}
    if not turned:
        _shift_opening(sc, ref, -d0 * u, out, f)
    else:
        k = kicad._axis_str(now)
        out["case"].append({"kind": "opening", "for": ref, "opening": oid, "unmeasured": "an opening on another side changes the outside",
                            "say": f"put opening {oid} on the {k} side, where {ref} faces (not measured: it changes the outside)"})
    out["findings"].append(f)


def _ax(v):
    s = kicad._axis_str(np.asarray(v, float))
    return s if isinstance(s, str) else str(np.round(v, 2).tolist())


def _shift_opening(sc, ref, by, out, f):
    """The other way round: the opening moved to the socket, tried in the form with the old hole filled."""
    from .shapes import MeshShape, Moved, manifold_from_trimesh, trimesh_from_manifold
    from .formgrowth import _mesh
    oid = sc.items[ref]["opening"]
    o = next(x for x in sc.openings if x["id"] == oid)
    d = float(np.linalg.norm(by))
    side = np.asarray(by) / max(d, 1e-9)
    c = {"kind": "opening", "for": ref, "opening": oid, "by": np.round(by, 2).tolist(), "mm": round(d, 2)}
    c["say"] = f"leave {ref} where it is and move opening {oid} {d:.1f} mm {_ax(side)}"
    ext, hole = manifold_from_trimesh(_mesh(sc.exterior)), manifold_from_trimesh(_mesh(o["whole"]))
    w = float(np.ptp(np.asarray(o["whole"].bounds(), float), axis=0) @ np.abs(side)) + 0.5
    # (the plug a hair larger than its hole, or a film of the old hole's wall is left between them)
    mid = np.array(hole.bounding_box()).reshape(2, 3).mean(axis=0)
    plug = hole.translate((-mid).tolist()).scale([1.01] * 3).translate(mid.tolist())
    filled = ext + (plug ^ ext.translate((side * w).tolist())) + (plug ^ ext.translate((-side * w).tolist()))
    new = trimesh_from_manifold(filled - hole.translate(np.asarray(by, float).tolist()))
    if abs(abs(new.volume) - abs(_mesh(sc.exterior).volume)) > 0.02 * abs(hole.volume()) + 1.0:
        c["unmeasured"] = "the wall there is not the same as where the opening is now"
    else:
        ops = [{**x, "shape": Moved(x["shape"], by) if getattr(x["shape"], "mesh", None) is None else MeshShape(x["shape"].mesh.copy().apply_translation(by))}
               if x["id"] == oid else x for x in sc.openings]
        r = sc.place(sc.board_with(), openings=ops, exterior=MeshShape(new), cables=False)
        c["fits"] = r["best"] is not None and not r["blocked"]
        if not c["fits"]:
            return                                 # it does not do: nothing to offer
    if c.get("unmeasured"):
        c["say"] += f" (not measured: {c['unmeasured']})"
    out["case"].append(c)


def _smaller(sc, base, room, need, out):
    """The board fits. Whether one part of it alone sets how small the form can be."""
    lim = out["limits"] = _limits(sc, base, room, need)
    least = 2.0 * (sc.accuracy or 0.0)
    out["least"] = {"mm": round(least, 2), "from": f"both walls' own error, {sc.accuracyFrom}"}
    pairs = {0: ("+x", "-x"), 1: ("+y", "-y"), 2: ("+z", "-z")}
    for way, rows in lim.items():
        k = _DIRS[way][0]
        other = pairs[k][1 - pairs[k].index(way)]
        # (a socket in its opening meets the opening, which goes with the board: the wall beyond it is what the rest meets)
        rows = [r for r in rows if r[1] is None or not sc.items[r[1]]["opening"]]
        spare = rows[0][0] + lim[other][0][0]
        first = rows[0][1]
        if first is None or not sc.items[first]["movable"]:
            continue
        it = sc.items[first]
        # what stands in an opening is where its opening is
        q = it["points"] @ base["R"].T + base["T"]
        if it["opening"] or any((sc.mouths[o]["region"].sdf(q) < 0).any() or (sc.mouths[o]["throat"].sdf(q) < 0).any() for o in sc.through):
            continue
        rest = next((r for r in rows if r[1] != first), None)
        if rest is None:
            continue
        gain = rest[0] - rows[0][0]
        row = {"way": way, "first": first, "next": rest[1] or "the board itself", "gain": round(gain, 2), "spare": round(spare, 2)}
        if gain <= least or spare >= gain:
            row["left"] = "less than the walls' own error" if gain <= least else "the form has more than that to spare already"
            out["looked"].append(row)
            continue
        along_normal = abs(float((base["R"][:, 2]) @ _unit(way))) > 0.7
        ask = _question(sc, first, "up" if along_normal else "across", f"As assumed it alone sets how far the {way} side is out, by {gain:.1f} mm more than {row['next']}.")
        if ask is not None:
            row["left"] = "its size is only assumed: asked"
            out["questions"].append(ask)
            out["looked"].append(row)
            continue
        out["looked"].append(row)
        cut = spare + gain
        anchored = _anchor(sc)
        spots = _spots(sc, first, base, room, need, extra=[_unit(way) * rest[0]])
        f = {"kind": "part", "ref": first, "why": f"{_name(sc, first)} alone sets how far the {way} side is out: it has {rows[0][0]:.1f} mm to "
             f"{rows[0][2] or 'nothing'} that way, the next ({row['next']}) {rest[0]:.1f}"}
        # the board fits as it is: worth a word only where there is free board for it
        if not spots or not (_free(spots[0][1]) or spots[0][1].get("unmeasured")):
            row["left"] = "no free place on either face has the room for it in the shorter form"
            continue
        M, onboard = spots[0]
        f.update({"move": _move(sc, first, M), "_M": M, "board": onboard, "gain": {"form": {"along": way, "predicted": round(gain, 2), "measured": None}}})
        got, why, tried = None, "no straight length of the form to take out there", 0
        for part in (1.0, 0.8, 0.6, 0.4):
            d = spare + part * gain - 0.1
            if d - spare <= least or tried == 2:
                break
            form, info = _shorter(sc, way, d, anchored)
            if form is None:
                f["gain"]["form"]["stoppedBy"] = info
                continue                                       # not that much to take out in one piece: less of it
            tried, why = tried + 1, "tried, and the shorter form did not take the changed board"
            if _takes(sc, f, form=form, moves={first: M})["ok"]:
                got = d
                break
        if got is not None and sc.fits(form=form, cables=False)["ok"]:
            f["none"] = "the form can come in as far with the board as it is"
        if f.get("none"):
            out["looked"][-1]["left"] = f["none"]
            continue
        if got is not None:
            f["gain"]["form"].update({"measured": round(got - spare, 2), "mm3": round((got - spare) * _section(sc, way)), "shorterBy": round(got, 2)})
        else:
            # read, and not shown by doing it: no advice
            out["looked"][-1]["left"] = f"unmeasured: {why}"
            continue
        out["findings"].append(f)


def _lay_wires(sc, comps, layout) -> dict:
    """Every cable of the brief laid in this layout, alone: {id: wires.Laid.report}, or why not."""
    from .placement import _body
    from .wires import _port_world, _resample, _Room, _round, cable, lay, route
    byid = {c["id"]: c for c in comps}
    tf = {i: (np.asarray(v["matrix"])[:3, :3], np.asarray(v["matrix"])[:3, 3]) for i, v in layout["components"].items()}
    lo, hi = (np.asarray(v, float) for v in sc.exterior.bounds())
    bodies = {i: _body(m) for i, m in layout["meshes"].items()}
    out, grids = {}, {}
    for w in sc.wires:
        cab = cable(w["cable"])
        a, b = _port_world(w["from"], byid, tf), _port_world(w["to"], byid, tf)
        if a is None or b is None:
            continue
        h = float(np.clip(cab.radius, 0.6, 1.2))
        if h not in grids:
            n = np.ceil((hi - lo) / h).astype(int) + 1
            P = np.stack(np.meshgrid(*[lo[i] + np.arange(n[i]) * h for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
            v = -(sc.exterior.sdf(P) + sc.skin)
            for sh in [*bodies.values(), *(s for _, s in sc.fixed)]:
                v = np.minimum(v, sh.sdf(P))
            grids[h] = _Room(v.reshape(tuple(n)), lo, h)
        room = grids[h]
        path = route(room, a["at"], a["direction"], b["at"], b["direction"], cab.radius, max(1.5 * h, 0.8 * cab.rmin_static), prefer=cab.half_width)
        if path is None:
            out[w["id"]] = {"ok": False, "problems": ["no way from one end to the other"]}
            continue
        L = _resample(path, 4)[1]
        fine, _ = _resample(path, max(8, int(L / max(0.5 * h, 0.3))))
        lw = lay(cab, a, b, [room.as_field()], path=_round(fine, room, cab.radius), length=w.get("length"), slack=float(w.get("slack", 0.08)),
                 roll=w.get("roll"), segments=int(np.clip(L / max(cab.rmin_static / 2.0, 1.0), 16, 60)), tol=1e-5)
        r = lw.report()
        r["problems"] = [p for p in r["problems"] if not p.startswith("pinched")]        # the coarse grid over-reads pinching
        out[w["id"]] = {k: r[k] for k in ("length", "minBendRadius", "allowedBendRadius", "problems")} | {
            "ok": not r["problems"], "way": round(float(L), 1), "points": np.round(lw.rod.x, 2).tolist()}
    return out


def _cables(sc, base, room, need, out):
    """Whether a cable's socket is on the side its lead comes from."""
    comps = sc.board_with()
    now = out["cables"] = _lay_wires(sc, comps, base["layout"])
    byid = {c["id"]: c for c in comps}
    from .wires import _port_world, cable
    tf = {i: (np.asarray(v["matrix"])[:3, :3], np.asarray(v["matrix"])[:3, 3]) for i, v in base["layout"]["components"].items()}
    own = {it["comp"]: r for r, it in sc.items.items() if it["comp"]}
    for w in sc.wires:
        ends = {e: own.get(w[e].split(".")[0]) if isinstance(w[e], str) else None for e in ("from", "to")}
        mine = [e for e, r in ends.items() if r]
        if len(mine) != 1 or w["id"] not in now:
            continue                                # neither end on this board, or both
        ref = ends[mine[0]]
        it, r0 = sc.items[ref], now[w["id"]]
        if not it["movable"] or it["opening"] or not (it["part"].get("connector") or {}).get("out"):
            continue
        far = _port_world(w["to" if mine[0] == "from" else "from"], byid, tf)
        launch = 0.8 * cable(w["cable"]).rmin_static
        goal = base["R"].T @ (np.asarray(far["at"]) + launch * np.asarray(far["direction"]) - base["T"])     # board frame
        c = it["part"]["connector"]
        cand = []
        if abs(_vec(c["out"])[2]) < 0.5:
            # on an edge: along each side of the board, as near to where the lead comes from as the side goes
            xy = np.asarray(sc.outline.simplify(0.05).exterior.coords)
            half = 0.5 * float(np.ptp(np.asarray(it["part"]["plan"]) @ np.array([-_vec(c["out"])[1], _vec(c["out"])[0]]))) + 1.0
            for p, q in zip(xy[:-1], xy[1:], strict=True):
                L = float(np.linalg.norm(q - p))
                if L < 2.0 * half:
                    continue
                t = (q - p) / L
                n = np.array([t[1], -t[0]]) if sc.outline.exterior.is_ccw else np.array([-t[1], t[0]])
                if max(abs(n)) < 0.999:
                    continue                        # a slanted edge: its lead would leave off the board's axes
                s = np.clip((goal[:2] - p) @ t, half, L - half)
                along0 = float((p + s * t) @ [-n[1], n[0]])
                for step in (0.0, 3.0, -3.0, 6.0, -6.0, 10.0, -10.0):
                    if not half <= s + step <= L - half:
                        continue
                    M = _facing(sc, ref, np.round(n), along0 + step * float(t @ [-n[1], n[0]]))
                    if M is not None and _room_at(sc, ref, M, base, room, need):
                        cand.append(M)
        else:
            cand = [M for M, _ in _near_goal(sc, ref, base, room, need, goal)]
        rows = []
        for M in cand:
            m = _tf(M, [c["mouth"]])[0] + launch * (M[:3, :3] @ _vec(c["out"]))
            way = _in_the_way(sc, ref, M)
            if way.get("bodies") or (r0["ok"] and not (_free(way) or way.get("unmeasured"))):
                continue                            # a cable that can be laid as it is moves its socket to free board or not at all
            rows.append((0 if _free(way) or way.get("unmeasured") else 1 + len(way["parts"]), float(np.linalg.norm(goal - m)), M, way))
        straight = float(np.linalg.norm(goal - np.asarray(c["mouth"]) - launch * _vec(c["out"])))
        rows = [r for r in rows if straight - r[1] > 0.5 * HAND or not r0["ok"]]
        best = None
        for _, d, M, way in sorted(rows, key=lambda r: (min(r[0], 1), r[1]))[:3]:
            t = sc.fits(moves={ref: M})
            if not t["ok"]:
                continue
            r1 = _lay_wires(sc, sc.board_with(moves={ref: M}), t["layout"]).get(w["id"])
            if r1 is None or not r1["ok"]:
                continue
            save = (r0["way"] - r1["way"]) if r0.get("way") else None
            if (r0["ok"] and save is not None and save > HAND) or not r0["ok"]:
                # one with nothing in its way on the board before a shorter one that has
                if best is None or (not _free(way), r1["way"]) < (not _free(best[2]), best[1]["way"]):
                    best = (M, r1, way, straight - d, t)
        if best is None:
            out["looked"].append({"cable": w["id"], "ref": ref, "left": "no place on the board saves it more than a hand's length"})
            continue
        M, r1, way, guess, _ = best
        f = {"kind": "cable", "ref": ref, "cable": w["id"], "move": _move(sc, ref, M), "_M": M, "board": way,
             "why": f"the lead {w['id']} comes to {_name(sc, ref)} from the other side" + (
                 f": {r0['way']:.0f} mm of way" if r0.get("way") else "") + ("" if r0["ok"] else f" ({'; '.join(r0['problems'])})")}
        f["gain"] = {"cable": {"id": w["id"], "way": {"before": r0.get("way"), "after": r1["way"]}, "length": {"before": r0.get("length"), "after": r1["length"]},
                               "tightestBend": {"before": r0.get("minBendRadius"), "after": r1["minBendRadius"], "allowed": r1["allowedBendRadius"]},
                               "predicted": round(guess, 1), "measured": None if not r0.get("way") else round(r0["way"] - r1["way"], 1)}}
        flat = lambda pts, at: ((np.asarray(pts) - at["T"]) @ at["R"])[:, :2]
        f["_lines"] = ([(flat(r0["points"], base), "#c62828")] if r0.get("points") else []) + [(flat(r1["points"], best[4]), "#1b5e20")]
        out["findings"].append(f)


def _room_at(sc, ref, M, at, room, need):
    q = _tf(M, sc.items[ref]["points"]) @ at["R"].T + at["T"]
    return float(room(q).min()) >= need - _SLACK


def _near_goal(sc, ref, at, room, need, goal):
    """Places for a socket that faces off the board, nearest to where its lead comes from."""
    here = np.asarray(sc.items[ref]["part"]["at"], float)
    rows = []
    b = sc.outline.bounds
    for x in np.arange(b[0] + 1.0, b[2], 2.0):
        for y in np.arange(b[1] + 1.0, b[3], 2.0):
            M = _rigid(here, [x, y])
            rows.append((float(np.linalg.norm([x - goal[0], y - goal[1]])), M))
    rows.sort(key=lambda r: r[0])
    out = []
    for _, M in rows[:600]:
        way = _in_the_way(sc, ref, M)
        if way.get("unmeasured") or (_free(way) and way["offBoard"] < 0.05 and _room_at(sc, ref, M, at, room, need)):
            out.append((M, way))
            if len(out) >= 2:
                break
    return out


def _screws(sc, base, out):
    """Each hole the board is held by, mounted alone as the enclosure mounts it."""
    c = next(x for x in sc.board_with() if x["id"] == sc.id)
    mt = c.get("mount")
    if not isinstance(mt, dict) or mt.get("type") != "holes" or not sc.holes:
        return
    from shapely.geometry import Point

    from .enclosure import _GridShape, _hole_mount
    from .fasteners import METRIC
    from .placement import _body
    lay = base["layout"]
    mine = {sc.id, *(x["id"] for x in sc.comps if x.get("installedOn") == sc.id)}
    groups = {}
    for i in lay["meshes"]:
        groups.setdefault(sc.id if i in mine else i, []).append(i)
    shapes = {i: _GridShape(_body(m)) for i, m in lay["meshes"].items()}
    plans = {r: _poly(it["part"]["plan"]) for r, it in sc.items.items()}
    at = {(round(h["at"][0], 4), round(h["at"][1], 4)): k for k, h in sc.holes.items()}

    by = []

    def shared(h):
        """What else on the board has its own hole on this one's axis: the same screw holds it, and how is that part's business (a room
        sensor's speaker box, screwed through the board)."""
        nom = float(h.get("diameter") or h["screw"][1:])
        for r, it in sc.items.items():
            if not it["part"].get("footprint"):
                v = it["points"][:, :2] - np.asarray(h["at"], float)
                d = np.linalg.norm(v, axis=1)
                turn = np.degrees(np.arctan2(v[:, 1], v[:, 0]))[d < 0.75 * nom] + 180.0
                if d.min(initial=np.inf) > 0.4 * nom and len(set((turn // 30.0).tolist())) >= 9:
                    return r
        return None

    def own(h, xy, sleeve):
        """What of the board itself is in the sleeve (on the `sleeve` face, 1 top or -1 bottom) or the head (on the other)."""
        nom = float(h.get("diameter") or h["screw"][1:])
        r_head = 0.5 * METRIC.get(h.get("screw"), (0, 1.8 * nom))[1] + 0.5
        r_sl = max(0.5 * nom + max(1.5, 0.35 * nom), 0.5 * float(h.get("pad") or 0.0))
        rows = []
        for r, it in sc.items.items():
            for face, rad, tall, what in ((sleeve, r_sl, float(mt.get("threadLength", 2.0 * nom)), "sleeve"), (-sleeve, r_head, nom, "head")):
                z0, z1 = (sc.thick, sc.thick + tall) if face > 0 else (-tall, 0.0)
                lo, hi = it["part"]["z"]
                if min(hi, z1) - max(lo, z0) < 0.05:
                    continue
                if it["part"].get("footprint"):
                    d = plans[r].distance(Point(xy))
                else:                       # what stands on the board but is not in its file: its own surface, not the hull of its plan
                    p = it["points"]
                    p = p[(p[:, 2] > z0) & (p[:, 2] < z1)]
                    d = float(np.linalg.norm(p[:, :2] - np.asarray(xy), axis=1).min()) if len(p) else np.inf
                if d < rad - 1e-6:
                    rows.append((rad - d, r, f"{r} is {d:.1f} mm from its middle, inside the {rad:.1f} mm its {what} takes"))
        return sorted(rows, reverse=True)

    def trouble(h, xy):
        by.clear()
        first = None
        sides = [own(h, xy, s) for s in (1.0, -1.0)]         # the board's own parts first: neither way round, and no need to ask the rest
        if all(sides):
            first, by[:] = sides[1][0][2], [q for _, q, _ in sides[1]]
            return first
        for side in (None, 1.0, -1.0):                       # as the enclosure would, else from the other face
            spec = {**mt, "holes": [{**h, "at": list(xy)}]}
            if side is not None:
                spec["side"] = (side * base["R"][:, 2]).tolist()
            got, why = _hole_mount(c, spec, lay, groups, {}, shapes, sc.exterior, sc.skin)
            if got is None:
                return why
            rows = own(h, xy, 1.0 if float(_vec(got["side"]) @ base["R"][:, 2]) > 0 else -1.0)
            if not rows:
                by.clear()
                return None
            if first is None:
                first, by[:] = rows[0][2], [q for _, q, _ in rows]
        return first
    for h in mt["holes"]:
        k = at.get((round(h["at"][0], 4), round(h["at"][1], 4)), h.get("ref"))
        with_ = shared(h)
        if with_ is not None:
            out["looked"].append({"hole": k, "left": f"{with_} is screwed through it too"})
            continue
        why = trouble(h, h["at"])
        if why is None:
            continue
        ask = [q for r in by if (q := _question(sc, r, "across", f"As assumed it is inside the {_screw_ring(h):.1f} mm round screw hole {k} that a screw's head and sleeve take."))]
        if ask and len(ask) == len(by):
            out["questions"] += ask
            continue
        f = {"kind": "hole", "ref": k, "why": f"screw hole {k} cannot be used: {why}"}
        ring = _screw_ring(h)
        inner = sc.outline.buffer(-ring)
        rows = [np.array([x, y]) + h["at"] for x in np.arange(-15, 15.01, 0.5) for y in np.arange(-15, 15.01, 0.5) if x or y]
        rows = sorted((p for p in rows if inner.contains(Point(p)) and not any(q.distance(Point(p)) < ring for q in sc.cutouts)),
                      key=lambda p: np.linalg.norm(p - h["at"]))
        for p in rows[:900]:
            if trouble(h, p) is None:
                d = p - h["at"]
                nets = {t["net"] for t in (sc.copper or {}).get("tracks") or [] if _seg(t, p) < 0.5 * h["pad"] + COPPER or _seg(t, p) < 0.5 * h["drill"] + COPPER}
                f["move"] = {"by": np.round(d, 2).tolist(), "mm": round(float(np.linalg.norm(d)), 2), "from": np.round(h["at"], 2).tolist(), "to": np.round(p, 2).tolist()}
                f["board"] = {"parts": [], "holes": [], "keepouts": 0, "tracks": {"meetIt": len(nets), "nets": len(nets)}}
                f["gain"] = {"screw": {"before": why, "after": "its sleeve, head and driver have their room"}}
                t = sc.fits(holes={k: p.tolist()})
                if not t["ok"]:
                    f.pop("gain"), f.pop("move")
                    f["none"] = "the board has no place with it moved"
                break
        else:
            f["none"] = "no place within 15 mm has the room"
        out["findings"].append(f)


def _seg(t, p):
    a, b = np.asarray(t["a"], float), np.asarray(t["b"], float)
    ab = b - a
    s = np.clip((p - a) @ ab / max(float(ab @ ab), 1e-12), 0, 1)
    return float(np.linalg.norm(a + s * ab - p)) - 0.5 * t["width"]


def advise(brief: dict, base_dir=None, *, board: str | None = None, fixed=(), on_progress=None) -> dict:
    """What a change of the brief's board would gain its enclosure, and what a change of the case would gain the board. See the
    module docstring.

    brief: an enclosure brief (`loadpath schema enclosure`). board: the component asked about, where there are several. fixed: refs that
    may not move (a footprint locked in KiCad never does).

    Returns {board, fits, questions: [what only the board's designer knows, {ref, ask}], suggestions: [{kind, ref, why, move {by, from, to, turn?, over?} in the board's frame, gain {fits?, form?, port?,
    cable?, screw?}, board: what stands in the way}], case: [the other way round], notMoved: [found, and nothing to suggest, with why],
    looked: [read and left alone], tries, seconds, say}. Nothing is written."""
    t0 = time.time()
    if not brief.get("components") or brief.get("exterior") is None:
        raise ValueError("board advice: an enclosure brief with its exterior and its components is needed")
    with tempfile.TemporaryDirectory(prefix="loadpath-boardadvice-") as tmp:
        sc = _Scene(brief, base_dir, board, fixed, tmp, on_progress)
        out = {"board": sc.id, "file": os.path.basename(sc.record["file"]) if sc.record else None, "findings": [], "case": [], "looked": [], "questions": []}
        log = (lambda m: on_progress({"stage": "board-advice", "message": m})) if on_progress else (lambda m: None)
        need = sc.margin()
        log("placing the board as it is")
        base = sc.fits()
        out["fits"] = base["ok"]
        pose = base
        if not base["ok"]:
            out["whyNot"] = base["why"]
            bare = sc.fits(cables=False) if sc.wires else base
            if bare["ok"]:
                pose = bare
                log("it is the cables that have no place")
                _cables(sc, bare, sc.room(bare["layout"]), need, out)
                for i, c in out["cables"].items():
                    if not c["ok"] and not any(f.get("cable") == i for f in out["findings"]):
                        out["findings"].append({"kind": "cable", "cable": i, "ref": i, "why": f"cable {i} cannot be laid: {'; '.join(c['problems'])}.",
                                                "none": "No other place for its socket on the board lays it"})
            else:
                pose = _why_not(sc, need, out, log)
        else:
            room = sc.room(base["layout"])
            log("what limits the form")
            _smaller(sc, base, room, need, out)
            _ports_read(sc, base, room, need, out)
            if sc.wires:
                log("the cables")
                _cables(sc, base, room, need, out)
            log("the screws")
            _screws(sc, base, out)
        out["suggestions"] = []
        for f in sorted((f for f in out["findings"] if f.get("gain")), key=_rank):
            if f["kind"] == "hole" or f["ref"] not in {g["ref"] for g in out["suggestions"]}:        # one part, one move: the one that gains most
                out["suggestions"].append(f)
        out["notMoved"] = [f for f in out.pop("findings") if not f.get("gain")]
        # the case's side is worth saying where something is wrong, not where a shorter form or cable is on offer
        out["tries"], out["seconds"] = sc.tries, round(time.time() - t0, 1)
        out["clearance"] = round(need, 3)
        out["_scene"], out["_pose"] = sc, pose
        out["say"] = say(out)
        return out


def _rank(f):
    g = f["gain"]
    n = len((f.get("board") or {}).get("parts") or [])
    order = 0 if g.get("fits") else 1 if g.get("screw") else 2
    size = -float(((g.get("form") or {}).get("measured") or 0.0)) - float(((g.get("cable") or {}).get("measured") or 0.0)) / 10.0
    return order, min(n, 1), size


def _why_not(sc, need, out, log):
    """The board has no place as it is: which one thing on it, moved, gives it one."""
    ports = [r for r, it in sc.items.items() if it["opening"]]
    loose = [r for r, it in sc.items.items() if not it["opening"]]
    log("the board without its parts")
    core = sc.fits(cables=False, skip=loose)
    if core["ok"] or (core.get("R") is not None and sc.id not in core["blocked"]):
        if not core["ok"]:
            out["also"] = core["why"]                    # another part has no place either: not this board's doing
        room = sc.room(core["layout"])
        core["T"], rows = _least_short(sc, core, room, need, loose)
        if not rows:
            out["unmeasured"] = "the bare board has a place, and no one part of it reads as in the way there"
            return core
        if len(rows) > FEW:
            out["crowded"] = [r for _, r in rows]
            _form_too_small(sc, out, f"{len(rows)} parts of the board are in the way at once: the form is too small for it")
            return core
        for s, r in rows:
            log(f"{r} is {s:.1f} mm short")
            _too_tall(sc, r, core, room, need, out, [x for _, x in rows])
        if len(rows) > 1:
            # each was tried with the others off the board: the board goes in only with all of them seen to
            mine = [f for f in out["findings"] if f["ref"] in {x for _, x in rows}]
            moved = {f["ref"]: f["_M"] for f in mine if "_M" in f}
            forms = {}
            for c in [c for c in out["case"] if c["kind"] == "form" and c.get("mm")]:
                forms.setdefault(c["along"], []).append(c)
            for its in forms.values():                       # one form holds them all: the largest asked
                top = max(its, key=lambda c: c["mm"])
                out["case"] = [c for c in out["case"] if c is top or c not in its]
                if len(its) > 1:
                    top["for"] = [c["for"] for c in its]
                    top["say"] = top["say"].split(" and make ", 1)[1].join([f"leave {' and '.join(top['for'])} where they are and make ", ""])
            whole = len(moved) == len(rows) and sc.fits(cables=False, moves=moved)["ok"]
            for f in mine:
                if f.get("gain"):
                    f["with"] = [x for _, x in rows if x != f["ref"]]
                    f["gain"]["fits"]["after"] = whole
        return core
    for r in ports:
        log(f"the board held at its opening, {r} slid along its edge")
        held = _along_edge(sc, r, core, need)
        if held is not None:
            room = sc.room(held["layout"])
            _to_opening(sc, r, held, room, need, held["layout"], [], out)
            if out["findings"][-1].get("gain") or out["findings"][-1].get("fixed"):
                return held
            out["findings"].pop()
            out["case"].clear()
        log(f"the board without {r}")
        t = sc.fits(cables=False, skip=[r])
        others = []
        if not t["ok"]:
            t = sc.fits(cables=False, skip=[r, *loose])
            others = loose
        if t["ok"] and t.get("R") is not None:
            room = sc.room(t["layout"])
            _to_opening(sc, r, t, room, need, t["layout"], others, out)
            return t
    _form_too_small(sc, out, "the bare board has no place either")
    return core


def _along_edge(sc, ref, core, need):
    """A socket in the height and depth its opening asks, and the board slid past it: the pose nearest the one it was drawn for at which
    all the rest of the board has its room ({R, T, layout}), or None."""
    from .placement import _face_point, rotations
    it = sc.items[ref]
    lay = core.get("layout") or {"components": {}, "meshes": {c["id"]: sc.meshes[c["id"]] for c in sc.comps if c.get("place") == "given"}}
    room = sc.room(lay)
    o = sc.mouths[it["opening"]]
    al = sc.byid[it["comp"]]["alignTo"]
    a, face = np.asarray(o["axis"], float), _vec(al.get("face", "+x"))
    if o.get("plane") is None:
        return None
    oc = 0.5 * np.sum(np.asarray(o["shape"].bounds(), float), axis=0)
    m = _face_point(np.asarray(it["mesh"].vertices), face)
    rest = np.vstack([sc.barePoints, *(x["points"] for r, x in sc.items.items() if r != ref)])
    few = rest[np.linspace(0, len(rest) - 1, min(len(rest), 500)).astype(int)]
    steps = np.array(sorted(np.arange(-20.0, 20.01, 0.25), key=abs))
    best = None
    for R in rotations(sc.byid[sc.id].get("rotate", "any")):
        R = np.asarray(R, float)
        if float((R @ face) @ a) < 0.999:
            continue
        u = np.cross(R[:, 2], a)
        T0 = oc - R @ m
        T0 = T0 + (float(o["plane"]) - float(al.get("recess", 0.3)) - float((T0 + R @ m) @ a)) * a
        p, across = few @ R.T + T0, (sc.barePoints @ R.T + T0) @ u
        ends = np.sort(np.asarray(sc.exterior.bounds(), float) @ u)
        for s in steps:
            if best is not None and abs(s) >= best[0]:
                break
            if across.min() + s < ends[0] or across.max() + s > ends[1]:
                continue                                        # out past the form: no need to read it
            if float(room(p + s * u).min()) >= need - _SLACK and float(room(rest @ R.T + T0 + s * u).min()) >= need - _SLACK:
                best = (abs(s), R, T0 + s * u)
                break
    return None if best is None else {"ok": True, "why": None, "R": best[1], "T": best[2], "layout": lay, "blocked": {}}


def _least_short(sc, at, room, need, loose):
    """Where the bare board can slide to (it was put in with nothing on it, so it lies anywhere in its play) for the fewest of its
    parts to be short of room, and by the least: (T, [(mm short, ref)] worst first)."""
    R, T = at["R"], np.array(at["T"], float)
    core = np.vstack([sc.barePoints, *(it["points"] for r, it in sc.items.items() if r not in loose)]) @ R.T
    pts = {r: (sc.items[r]["points"] @ R.T) for r in loose}
    play = {w: min(_travel(room, core + T, _unit(w), need, 4.0)[0], 4.0) for w in _DIRS}
    far = float(np.linalg.norm([max(play["+" + a], play["-" + a]) for a in "xyz"]))
    near = {}
    for r, p in pts.items():
        v = room(p + T)
        if v.min() < need + far:
            near[r] = p[v < need + far]                       # the rest cannot come short within the play

    def read(t):
        rows = sorted(((s, r) for r, p in near.items() if (s := _shortfall(room, p + t, need)) > _SLACK), reverse=True)
        return rows, (len(rows), round(sum(s for s, _ in rows), 2), round(float(np.linalg.norm(t - T)), 2))
    best = (T, *read(T))
    for step in (1.0, 0.25):                                  # down each axis in turn, in quarters of the play and then finer
        for _ in range(3):
            was = best[2]
            for k, a in enumerate("xyz"):
                lo, hi = -play["-" + a] - (best[0][k] - T[k]), play["+" + a] - (best[0][k] - T[k])
                for d in np.linspace(lo, hi, 9) * step:
                    t = best[0] + d * np.eye(3)[k]
                    if abs(d) < 0.02 or room(core + t).min() < min(need, float(room(core + T).min())) - _SLACK:
                        continue
                    rows, key = read(t)
                    if key < best[2]:
                        best = (t, rows, key)
            if best[2] == was or not best[1]:
                break
    return best[0], best[1]


def _form_too_small(sc, out, why):
    from .formgrowth import least_growth
    b = sc.brief
    comps = sc.board_with()
    r = sc.place(comps)
    try:
        g = least_growth(sc.exterior, comps, blocked=r["blocked"], layout=r["best"], openings=[dict(o) for o in sc.openings], fixed=sc.fixed, skin=sc.skin,
                         margin=(b.get("placement") or {}).get("margin"), seconds=60.0, material=b.get("material", "pa12"), process=b.get("process"))
        words = g["say"]
    except Exception as e:                      # noqa: BLE001  a help beside the finding, never in place of it
        g, words = {}, f"how much larger could not be worked out ({type(e).__name__}: {e})"
    out["case"].append({"kind": "form", "why": why, "growth": g.get("ways"), "say": f"{why}. {words}"})


def _ports_read(sc, base, room, need, out):
    """A socket that is in, but further back than asked: what holds the board off that wall."""
    for ref, it in sc.items.items():
        if not it["opening"]:
            continue
        rec = base["layout"]["components"].get(it["comp"]) or {}
        back = (rec.get("recess") or 0.0) - (rec.get("recessAsked") or 0.0)
        row = {"socket": ref, "recess": rec.get("recess"), "asked": rec.get("recessAsked"), "offset": (rec.get("port") or {}).get("offset")}
        out["looked"].append(row)
        if back <= 2.0 * (sc.accuracy or 0.0) or not it["movable"]:
            continue
        a = _ax(sc.mouths[it["opening"]]["axis"])
        if a not in _DIRS:
            continue
        lim = [r for r in out["limits"][a] if r[1] != ref]
        first = lim[0]
        f = {"kind": "socket", "ref": ref, "opening": it["opening"], "why": f"{_name(sc, ref)} sits {rec['recess']:.1f} mm behind its opening, {rec['recessAsked']:g} asked: "
             f"{_name(sc, first[1]) if first[1] else 'the board edge'} meets {first[2] or 'nothing'} first"}
        c = it["part"]["connector"]
        o2 = _vec(c["out"])[:2]
        mv = np.array([*(back * o2)])
        M = _rigid(it["part"]["at"], np.asarray(it["part"]["at"]) + mv)
        t = sc.fits(moves={ref: M})
        if t["ok"]:
            r2 = t["layout"]["components"][it["comp"]]
            if (rec["recess"] - r2["recess"]) > 0.5 * back:
                f.update({"move": _move(sc, ref, M), "_M": M, "board": _in_the_way(sc, ref, M),
                          "gain": {"port": {"recess": {"before": rec["recess"], "after": r2["recess"], "asked": rec["recessAsked"]},
                                            "predicted": round(back, 2), "measured": round(rec["recess"] - r2["recess"], 2)}}})
        if not f.get("gain"):
            f["none"] = "moved out over the edge it is no nearer"
        out["findings"].append(f)


# --- in words, and in a picture ----------------------------------------------------------------------

def _cap(t) -> str:
    return t[:1].upper() + t[1:] + ("" if t.endswith(".") or not t else ".")


def _onboard(b) -> str:
    if not b:
        return ""
    if b.get("unmeasured"):
        return " What is on the board there: not known without its file."
    bits = [f"{len(b['parts'])} part{'s' if len(b['parts']) > 1 else ''} ({', '.join(b['parts'][:6])}{', ...' if len(b['parts']) > 6 else ''})"] if b.get("parts") else []
    bits += [f"screw hole {h}" for h in b.get("holes") or []]
    bits += [f"{b['keepouts']} keep-out areas"] if b.get("keepouts") else []
    t, v = b.get("tracks") or {}, b.get("vias") or {}
    if t.get("under") or v.get("under"):
        bits.append(f"{t.get('under', 0)} track pieces and {v.get('under', 0)} vias under it"
                    + (f", {t.get('meetItsPads', 0)} and {v.get('meetItsPads', 0)} of them where its pads land" if t.get("meetItsPads") or v.get("meetItsPads") else ""))
    if t.get("meetIt"):
        bits.append(f"tracks of {t['meetIt']} nets")
    n = (b.get("reconnect") or {}).get("pads")
    return (" In the way on the board: " + "; ".join(bits) + "." if bits else " Nothing stands there on the board.") + (f" {n} pads to connect again." if n else "")


def _gained(g, others=()) -> str:
    bits = []
    if g.get("fits"):
        bits.append("the board fits, where it had no place" if not others else
                    f"with {' and '.join(others)} moved too the board fits, where it had no place" if g["fits"]["after"] else
                    f"it is out of the way, and {' and '.join(others)} still has to be before the board fits")
    f = g.get("form")
    if f:
        word = "the form would otherwise have to grow" if g.get("fits") else "the form can come in"
        v = f.get("measured")
        bits.append(f"{word} {v:.1f} mm along {f['along']} ({(f.get('mm3') or 0) / 1000:.1f} cm3; {f['predicted']:.1f} predicted{', ' + f['stoppedBy'] + ' for the rest' if f.get('stoppedBy') else ''})" if v is not None else
                    f"{word} about {f['predicted']:.1f} mm along {f['along']} (unmeasured: {f.get('unmeasured') or 'no larger form took it'})")
    p = g.get("port")
    if p and isinstance(p.get("recess"), dict):
        bits.append(f"the socket stands {p['recess']['after']:.1f} mm behind its opening, not {p['recess']['before']:.1f}")
    c = g.get("cable")
    if c:
        w, b = c["way"], c["tightestBend"]
        bits.append(f"cable {c['id']}: {w['after']:.0f} mm of way" + (f", not {w['before']:.0f}" if w.get("before") else "") +
                    f", tightest bend {b['after']:.1f} mm" + (f" (was {b['before']:.1f})" if b.get("before") else "") + f", {b['allowed']:.1f} allowed")
    if g.get("screw"):
        bits.append("the screw has its room")
    return "; ".join(bits)


def say(out) -> str:
    """The advice in words."""
    L = [f"Board {out['board']}" + (f" ({out['file']})" if out.get("file") else "") + (": it fits." if out["fits"] else ": it does not fit as it is.")]
    if not out["suggestions"]:
        L.append("Nothing to suggest on the board." if out["fits"] and not out["notMoved"] else "No change of the board that was tried helps.")
    for i, f in enumerate(out["suggestions"], 1):
        verb = "screw hole " if f["kind"] == "hole" else ""
        L.append(f"{i}. Move {verb}{f['ref']} {_words(f['move'])}. Why: {f['why']}. Gain: {_gained(f['gain'], f.get('with') or ())}.".replace("..", ".") + _onboard(f.get("board"))
                 + (f" But {f['cables']}." if f.get("cables") else ""))
    for f in out["notMoved"]:
        L.append(f"Found, not moved: {f['why'].rstrip('.')}. {'It is ' + f['fixed'] + '.' if f.get('fixed') else _cap(f.get('none', ''))}".replace("..", "."))
    for q in out["questions"]:
        L.append("Asked: " + q["ask"])
    for c in out["case"]:
        L.append("Or the case: " + c["say"] + ".")
    if out.get("unmeasured"):
        L.append("unmeasured: " + out["unmeasured"])
    if out.get("also"):
        L.append("Not this board's doing: " + out["also"])
    L.append("Suggestions only: the board file is not touched. Moves are in the board's own frame (mm, x right and y up from above).")
    return "\n".join(L)


def public(out) -> dict:
    """The answer without what only the picture needs."""
    clean = lambda f: {k: v for k, v in f.items() if not k.startswith("_")}
    r = {k: v for k, v in out.items() if not k.startswith("_")}
    r["suggestions"], r["notMoved"] = [clean(f) for f in out["suggestions"]], [clean(f) for f in out["notMoved"]]
    if r.get("cables"):
        r["cables"] = {k: {a: b for a, b in v.items() if a != "points"} for k, v in r["cables"].items()}
    if r.get("limits"):
        r["limits"] = {w: [{"mm": a, "what": b or "the board itself", "meets": c} for a, b, c in rows[:3]] for w, rows in r["limits"].items()}
    return r


def picture(out, path: str) -> str:
    """The board from above with each suggestion on it: where a thing is, where it would go, and what stands there."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as Patch
    sc = out["_scene"]
    top = out["suggestions"][:4]
    shown = top or [None]
    fig, axs = plt.subplots(1, len(shown), figsize=(6.4 * len(shown), 6.6), squeeze=False)

    def opening(ax, oid, by=(0.0, 0.0, 0.0), fc="#ffcc80", ec="#e65100"):
        """Where an opening is, seen from the board."""
        at = out["_pose"]
        b = np.array(np.meshgrid(*np.asarray(sc.mouths[oid]["shape"].bounds(), float).T)).reshape(3, -1).T + by
        b = ((b - at["T"]) @ at["R"])[:, :2]
        ax.add_patch(Patch(_hull(b), fc=fc, ec=ec, lw=1.4, alpha=0.8, zorder=3))
        ax.annotate(oid, b.max(axis=0), fontsize=7, color=ec, zorder=7)
    for i, (ax, f) in enumerate(zip(axs[0], shown, strict=True), 1):
        ax.add_patch(Patch(np.asarray(sc.outline.exterior.coords), fc="#e9f0e6", ec="#33691e", lw=1.4))
        for c in sc.cutouts:
            ax.add_patch(Patch(np.asarray(c.exterior.coords), fc="white", ec="#33691e", lw=1.0))
        side = _side(sc, f["ref"], f["_M"]) if f and "_M" in f else "top"
        for t in (sc.copper or {}).get("tracks") or []:
            if t["layer"].startswith("F" if side == "top" else "B"):
                ax.plot(*zip(t["a"], t["b"], strict=True), color="#c9b48a", lw=0.7, zorder=1)
        for r, it in sc.items.items():
            p = it["part"]
            ax.add_patch(Patch(np.asarray(p["plan"]), fc="#b0bec5" if p["side"] == side else "none", ec="#607d8b", lw=0.6, ls="-" if p["side"] == side else ":", zorder=2))
            if p.get("height", 0) >= 2.0 or it["opening"] or (f and r == f["ref"]):
                ax.annotate(r, np.mean(np.asarray(p["plan"]), axis=0), ha="center", va="center", fontsize=7, zorder=6)
        for k, h in sc.holes.items():
            ax.add_patch(plt.Circle(h["at"], 0.5 * h["drill"], fc="white", ec="#455a64", lw=1.0, zorder=3))
        if f and "_M" in f:
            old, new = np.asarray(sc.items[f["ref"]]["part"]["plan"]), _flat(f["_M"], sc.items[f["ref"]]["part"]["plan"])
        elif f:
            a = np.linspace(0, 2 * np.pi, 40)
            ring = 0.5 * next(h for k, h in sc.holes.items() if k == f["ref"])["drill"] * np.column_stack([np.cos(a), np.sin(a)])
            old, new = ring + f["move"]["from"], ring + f["move"]["to"]
        if f:
            ax.add_patch(Patch(old, fc="#ef9a9a", ec="#c62828", lw=1.6, alpha=0.85, zorder=4))
            ax.add_patch(Patch(new, fc="#a5d6a7", ec="#1b5e20", lw=1.8, alpha=0.75, zorder=5))
            for pts, col in f.get("_lines") or []:
                ax.plot(*np.asarray(pts).T, color=col, lw=2.2, alpha=0.7, zorder=5)
            if f.get("opening"):
                opening(ax, f["opening"])
            ax.annotate("", new.mean(axis=0), old.mean(axis=0), arrowprops={"arrowstyle": "->", "color": "#1b5e20", "lw": 1.8}, zorder=7)
            import textwrap
            ax.set_title("\n".join(textwrap.wrap(f"{i}. {'hole ' if f['kind'] == 'hole' else ''}{f['ref']}: {_words(f['move'])}. Gain: " + _gained(f["gain"], f.get("with") or ()), 62)), fontsize=8.5, loc="left")
        else:
            import textwrap
            case = next((c for c in out["case"] if c.get("by")), None)
            if case:
                opening(ax, case["opening"])
                opening(ax, case["opening"], case["by"], "#a5d6a7", "#1b5e20")
            ax.set_title("Nothing to suggest" if out["fits"] else "No change of the board helps" if not out["case"] else
                         "\n".join(textwrap.wrap("The board stays as it is. The case: " + out["case"][0]["say"], 62)), fontsize=9, loc="left")
        ax.set_aspect("equal")
        ax.autoscale_view()
        ax.margins(0.06)
        ax.set_xlabel(f"mm, board seen from above; filled parts are on the {side} face", fontsize=7)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def run(brief_path: str, out_dir: str, *, board=None, fixed=(), on_progress=None) -> dict:
    """`advise` on a brief's file, its answer and picture written to out_dir (the board file never is)."""
    with open(brief_path) as fh:
        brief = json.load(fh)
    out = advise(brief, os.path.dirname(os.path.abspath(brief_path)), board=board, fixed=fixed, on_progress=on_progress)
    os.makedirs(out_dir, exist_ok=True)
    res = public(out)
    try:
        res["picture"] = os.path.basename(picture(out, os.path.join(out_dir, "board-advice.png")))
    except ImportError as e:
        res["picture"] = None
        res["pictureNote"] = f"no picture: {e}"
    with open(os.path.join(out_dir, "board-advice.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))
    return res


def refs(text) -> list:
    """"J1, U3" as a list."""
    return [r for r in re.split(r"[,\s]+", text or "") if r]
