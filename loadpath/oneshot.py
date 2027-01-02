"""One product picture and a list of real components to a finished product, and an honest account of it.

    from loadpath.oneshot import oneshot
    report = oneshot("brief.json", "out/", quick=True)

The brief is an enclosure brief (docs/ENCLOSURE.md) with a picture where the exterior goes:

    {"name": "puck", "picture": "render.png", "scale": {"size": 84}, "view": [30, -55],
     "marks": [{"id": "usb-port", "corners": [[443, 708], [602, 771], [604, 842], [446, 780]]}],
     "components": [...], "loads": {...}, "material": "pa12", "process": "sls", "skin": 1.6, "split": {}}

`marks` are the openings, four corners each in the picture's pixels, clockwise or not: what an agent that can see points at (loadpath
has no vision model). A mark may say which `face` it is on ("+x"): a product looks the same from behind, so without it
the front is a guess, and parts that may not turn (`rotate: none`) need it right. `seam` is a line the picture shows round the product, some
pixels along it: a designer put the joint there, so the halves part there too,
in a groove as wide as the picture shows. `round` is the corner radius as a share of the short side (1 for a slot).
A mark with `holes` is the area of a grille: its slots are read from the picture. Small openings nobody marked are read too, unless the brief says `"holes": false`. `unseen` lists openings the
product has and the picture does not show. One that is described, {"id", "face": "-z", "size": [w, h], "at": [from the face's middle], "round"} (mm, along the
face's two axes in x, y, z order), is cut as told (wider where the part that stands in it would not go in with
the process's tolerance) and counted as told, and `like` names a set of holes on the opposite face that it repeats; one that is only named is missing from the result and counts against it. `view` is optional. The rest is
passed on as it stands.

What happens: the picture becomes a surfaced exterior (`oneview`), each mark becomes an opening through the skin, `loadpath enclosure`
places the parts, picks the closure and designs the inside, and the graders that already exist read the result. Nothing is
corrected by hand on the way: `corrections` in the brief lists what a person had to change after the first try, and is counted.
"""
from __future__ import annotations

import contextlib
import itertools
import json
import os
import subprocess
import sys
import time

import numpy as np

__all__ = ["oneshot", "exterior_from_picture", "score"]

OWN = ("picture", "scale", "marks", "view", "seam", "corrections", "truth", "mask", "unseen", "holes")


def _plugs(brief, base, marks):
    """An opening a known connector shows in is drawn round that connector, not as the picture has it: a render often blocks a port in as a
    rectangle, and a plug's shell and the socket's are the same round-ended slot everywhere. The outline is the socket's own just inside its
    face, moved out by one gap all round: the least the picture leaves beside it, and no less than half a millimetre (a printed wall and a
    placed board are each off by a few tenths). Written on the opening as `outline` and, for the reader, `follows`."""
    import trimesh

    from .interior import PLUGS
    from .portshape import QUAD, connector_of, part_outline

    by = {m["id"]: m for m in marks if "lost" not in m and not m.get("holes")}
    for c in brief["components"]:
        kind = connector_of(c)
        o = by.get((c.get("alignTo") or {}).get("opening")) or next((by[t] for t in c.get("through", []) if t in by), None)
        if kind not in PLUGS or o is None or not isinstance(c.get("shape"), str):
            continue
        m = trimesh.load(os.path.join(base, c["shape"]), force="mesh")
        face = (c.get("alignTo") or {}).get("face", o["face"])
        shell, how = part_outline(m, face, [k for k in range(3) if k != "xyz".index(face[1])], (), kind)
        lo, hi = np.array(shell.bounds[:2]), np.array(shell.bounds[2:])
        gap = max(0.5, float((np.sort(o["size"]) - np.sort(hi - lo)).min() / 2))
        rim = np.array(shell.buffer(gap, quad_segs=QUAD).exterior.coords) - (lo + hi) / 2
        o.update(outline=rim.tolist(), size=np.ptp(rim, 0).tolist(),
                 follows={"part": c["id"], "connector": kind, "gapMm": round(gap, 2), "from": how})


def _shown(brief, base, marks):
    """An opening read from the picture that a part stands in (a watch's glass, a button) is that part's own outline with the fit's gap round
    it. The picture gives the opening to about a millimetre and the glass its corners exactly; one read 1.3 mm short of its glass
    pushed the glass under the skin and left no room for anything below it. Taken where the part is too big for the reading, which cannot be since
    it is there, or fills it as closely as the picture can tell (3 sigma a side); a part well inside its opening leaves the reading as it is."""
    import trimesh

    from .interiorfits import side_gap
    from .portshape import part_outline

    by, skin = {m["id"]: m for m in marks if not {"lost", "holes", "follows"} & set(m)}, brief.get("skin", 1.6)
    for c in brief["components"]:
        to = c.get("alignTo") or {}
        o, deep = by.get(to.get("opening")), to.get("recess", 0.3)
        if o is None or not isinstance(c.get("shape"), str) or c.get("rotate", "none") != "none" or to.get("face", o["face"]) != o["face"] or deep >= skin:
            continue
        m = trimesh.load(os.path.join(base, c["shape"]), force="mesh")
        flat = [k for k in range(3) if k != "xyz".index(o["face"][1])]
        shape, _ = part_outline(m, o["face"], flat, np.linspace(max(deep, 0.0), skin, 6)[:-1] + 0.05 - deep)     # below its own face, through the skin
        if shape is None:                                        # several stems: no one outline
            continue
        _round(o, c, shape, max(side_gap(c, np.ptp(m.bounds, 0), brief.get("material"), brief.get("process"))[0][k] for k in flat))


def _round(o, c, shape, gap):
    """Opening `o` as `shape`, the outline of the part `c` standing in it, with `gap` round it; left as read where the part is well inside it."""
    lo, hi = np.array(shape.bounds[:2]), np.array(shape.bounds[2:])
    slack = (np.array(o["size"]) - (hi - lo)) / 2 - gap
    if o.get("told"):                                            # no picture shows it: it keeps its form, and opens to the fit the process can hold
        if slack.min() < -0.005:
            o["opened"] = {"part": c["id"], "gapMm": round(gap, 2), "told": list(o["size"])}
            o["size"] = [round(v - 2 * float(slack.min()), 3) for v in o["size"]]
        return
    if slack.min() >= 0 and slack.max() > 3 * o["sigma"]:
        return
    rim = np.array(shape.buffer(gap, quad_segs=24).exterior.coords) - (lo + hi) / 2
    o.update(outline=rim.tolist(), follows={"part": c["id"], "gapMm": round(gap, 2), "from": "the part's own outline", "read": np.round(o["size"], 2).tolist()},
             size=np.ptp(rim, 0).tolist())


def _flat_top(brief, base):
    """Whether a flat part is let into most of the top (a watch's glass): then the top is flat there, which an outline tells badly from a slight crown
    on a softer rim. A false crown put a watch's glass 0.5 mm lower than it sits, onto the board."""
    import trimesh

    for c in brief["components"]:
        to = c.get("alignTo") or {}
        if to.get("face") != "+z" or to.get("recess", 0.3) >= brief.get("skin", 1.6) or not isinstance(c.get("shape"), str):
            continue
        m = trimesh.load(os.path.join(base, c["shape"]), force="mesh")
        front = m.area_faces[(m.face_normals[:, 2] > 0.999) & (m.triangles_center[:, 2] > m.bounds[1][2] - 0.05)].sum()
        if front > 0.5 * brief["scale"].get("size", np.inf) * brief["scale"].get("width", brief["scale"].get("size", np.inf)):
            return True
    return False


def _prism(patch, skin, half_extent, round_=0.0):
    """The cutter of a marked opening: its rectangle, corners rounded, or the outline it was given, from outside the body to just through the skin."""
    import trimesh
    from shapely.geometry import Polygon, box

    ax = "xyz".index(patch["face"][1])
    side = 1 if patch["face"][0] == "+" else -1
    a, b = patch["size"]
    r = round_ * min(a, b) / 2 * 0.999
    shape = box(-a / 2 + r, -b / 2 + r, a / 2 - r, b / 2 - r).buffer(r, quad_segs=12) if r > 0 else box(-a / 2, -b / 2, a / 2, b / 2)
    if patch.get("outline"):
        shape = Polygon(patch["outline"])
    depth = skin + 0.2 + 4.0
    m = trimesh.creation.extrude_polygon(shape, depth)
    flat = [k for k in range(3) if k != ax]
    T = np.zeros((4, 4))
    T[flat[0], 0] = T[flat[1], 1] = T[3, 3] = 1
    T[ax, 2] = side
    c = np.array(patch["centre"])
    T[flat, 3] = c[flat]
    T[ax, 3] = c[ax] - side * (skin + 0.2)
    m.apply_transform(T)
    if m.volume < 0:
        m.invert()
    return m


def _follow(brief, base, marks):
    """Openings that one part looks out of are where the part puts them. A picture gives each opening to a pixel or two, about a
    millimetre on a room sensor; the part gives the distance between them exactly. So the part is laid at the opening it is aligned to, and every other one
    it stands `through` moves onto it, by no more than three of its sigmas (else the picture and the part disagree, which is said)."""
    import trimesh

    by, parts = {m["id"]: m for m in marks if "lost" not in m}, {c["id"]: c for c in brief["components"]}
    for c in parts.values():
        to = c.get("alignTo")
        if not to or to["opening"] not in by:
            continue
        root = c
        while root.get("installedOn"):
            root = parts[root["installedOn"]]
        crew = [k for k in parts.values() if k is root or k.get("installedOn") == root["id"]]
        wanted = [(k, o) for k in crew for o in k.get("through", []) if o in by]
        if root.get("rotate", "none") != "none" or not wanted:
            continue                                             # a part that may turn has its place found first
        load = lambda k: trimesh.load(os.path.join(base, k["shape"]), force="mesh")
        a, face = by[to["opening"]], to.get("face", by[to["opening"]]["face"])
        ax, up = "xyz".index(face[1]), int(face[0] == "+")
        box = load(c).bounds
        t = np.array(a["centre"]) - box.mean(0)
        t[ax] = a["centre"][ax] - (1 if up else -1) * to.get("recess", 0.3) - box[up][ax]
        _onto(wanted, by, load, t, brief)


def _apart(brief, base, marks):
    """Two parts laid at their openings cannot be in one place. Where they are, one of the openings was misread, and the one that clears them with the
    least share of its own sigma moves, along its face and by no more than three: a watch's button hole was read 0.6 mm high, the button pushed the
    display out of its window, and the cell had no height left. What moved is kept in the opening's `apart`."""
    import manifold3d as m3
    import trimesh

    by, parts, crews = {m["id"]: m for m in marks if "lost" not in m}, {c["id"]: c for c in brief["components"]}, {}
    root = lambda c: root(parts[c["installedOn"]]) if c.get("installedOn") else c
    for c in parts.values():
        to, r = c.get("alignTo") or {}, root(c)
        if to.get("opening") not in by or r["id"] in crews or r.get("rotate", "none") != "none" or not isinstance(c.get("shape"), str):
            continue
        a, face = by[to["opening"]], to.get("face", by[to["opening"]]["face"])
        ax, up = "xyz".index(face[1]), int(face[0] == "+")
        crew = [k for k in parts.values() if root(k) is r and isinstance(k.get("shape"), str)]
        mesh = {k["id"]: trimesh.load(os.path.join(base, k["shape"]), force="mesh") for k in crew}
        t = np.array(a["centre"]) - mesh[c["id"]].bounds.mean(0)
        t[ax] = a["centre"][ax] - (1 if up else -1) * to.get("recess", 0.3) - mesh[c["id"]].bounds[up][ax]
        solid = m3.Manifold.batch_boolean([m3.Manifold(m3.Mesh(np.asarray(m.vertices + t, np.float32), np.asarray(m.faces, np.uint32))) for m in mesh.values()], m3.OpType.Add)
        if solid.is_empty():
            continue
        crews[r["id"]] = {"solid": solid, "opening": a, "who": set(mesh), "margin": max(k.get("margin", 0.0) for k in crew)}
    clear = lambda A, B, need: (A ^ B).volume() < 1e-6 and A.min_gap(B, need + 1.0) >= need
    for _ in range(len(crews)):
        moved = False
        for p, q in itertools.combinations(crews, 2):
            A, B = crews[p], crews[q]
            need, ways = min(A["margin"], B["margin"]), []
            if A["opening"] is B["opening"] or clear(A["solid"], B["solid"], need):
                continue
            for me, other in ((A, B), (B, A)):
                o = me["opening"]
                # another part put it there; its own, laid at this very opening, says nothing of where that is (a watch's right button, 2027-01-02)
                fixed = o.get("moved") and o["moved"].get("onto") not in me["who"]
                for k in range(3) if not o.get("told") and o["sigma"] > 0 and not fixed else ():
                    for way in (-1, 1) if k != "xyz".index(o["face"][1]) and "xyz"[k] not in o["centredOn"] else ():
                        gone = o.get("apart", [0.0, 0.0, 0.0])[k]
                        at = lambda v: me["solid"].translate(tuple(way * v * np.eye(3)[k]))
                        lo, hi = 0.0, 3 * o["sigma"] - way * gone
                        if hi <= 0 or not clear(at(hi), other["solid"], need):
                            continue
                        while hi - lo > 0.005:
                            mid = (lo + hi) / 2
                            lo, hi = (lo, mid) if clear(at(mid), other["solid"], need) else (mid, hi)
                        ways.append(((abs(gone + way * hi)) / o["sigma"], k, way * hi, me, at(hi)))
            if not ways:
                continue                                         # the layout says so, with both parts in hand
            _, k, by_, me, solid = min(ways, key=lambda w: w[0])
            me["solid"], moved = solid, True
            me["opening"]["centre"][k] += float(by_)
            gone = np.array(me["opening"].get("apart", [0.0, 0.0, 0.0]))
            gone[k] += by_
            me["opening"]["apart"] = gone.round(3).tolist()
        if not moved:
            break


def _onto(wanted, by, load, t, brief):
    """Each opening in `wanted` onto the part (k, laid at t) that stands out of it, and round it where that fills it (`_round`): a room sensor's
    lens hole, read 0.03 mm too narrow, kept its whole board out."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from .interiorfits import side_gap

    for k, o in wanted:
        m = by[o]
        bx, side = "xyz".index(m["face"][1]), 1 if m["face"][0] == "+" else -1
        flat = [q for q in range(3) if q != bx]
        here, solid = np.array(m["centre"])[flat], load(k)
        ways = []
        for deep in np.linspace(0.1, brief.get("skin", 1.6), 5):          # a lens may stop short of the outside, but not of the skin's inside
            cut = solid.section(np.eye(3)[bx], np.eye(3)[bx] * (m["centre"][bx] - deep * side - t[bx]))
            near = [q for q in (cut.discrete if cut is not None else [])      # one part may stand out of several openings at once
                    if (np.abs((q.min(0) + q.max(0))[flat] / 2 + t[flat] - here) <= np.array(m["size"]) / 2 + 3 * m["sigma"]).all()]
            ways.append(near)
        near = next((n for n in ways if n), None)
        if near is None:
            continue                                         # it looks out through it from further in: the picture's reading stands
        at = np.vstack(near)
        move = (at.min(0) + at.max(0))[flat] / 2 + t[flat] - here
        # a told opening has no reading error, and a mesh's vertices still miss its middle by rounding: two of a watch's button holes, 0.00 mm off, failed
        m["moved"] = {"by": move.round(2).tolist(), "onto": k["id"], "ok": bool((np.abs(move) <= max(3 * m["sigma"], 0.005)).all())}
        if m["moved"]["ok"]:
            for q, v in zip(flat, move):
                m["centre"][q] += float(v)
            shape = unary_union([Polygon(q[:, flat]).buffer(0) for n in ways for q in n if len(q) > 3])
            if shape.geom_type == "Polygon" and not shape.is_empty and not {"follows", "holes", "told"} & set(m):
                _round(m, k, shape, max(side_gap(k, np.ptp(solid.bounds, 0), brief.get("material"), brief.get("process"))[0][q] for q in flat))


def cut_openings(body, brief, found, out):
    """The openings through the body: exterior.stl and one STL each. Returns the enclosure brief's `openings`."""
    import manifold3d as m3
    import trimesh

    solid = lambda t: m3.Manifold(m3.Mesh(np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint32)))
    rounds = {m["id"]: m.get("round", 0.0) for m in brief.get("marks", []) + brief.get("unseen", []) if isinstance(m, dict)}
    whole, openings = solid(body), []
    for p in found:
        if "lost" in p:
            continue
        skin, tool = brief.get("skin", 1.6), None
        for h in p.get("holes") or [{"off": [0, 0, 0], "size": p["size"], "round": rounds[p["id"]]}]:
            one = solid(_prism({**p, "centre": np.add(p["centre"], h["off"]), "size": h["size"]}, skin, None, h["round"]))
            tool = one if tool is None else tool + one
        whole, r = whole - tool, tool.to_mesh()
        tool = trimesh.Trimesh(r.vert_properties[:, :3], r.tri_verts)
        tool.export(os.path.join(out, p["id"] + ".stl"))
        openings.append({"id": p["id"], "shape": p["id"] + ".stl", "inward": ("-" if p["face"][0] == "+" else "+") + p["face"][1]})
    r = whole.to_mesh()
    trimesh.Trimesh(r.vert_properties[:, :3], r.tri_verts).export(os.path.join(out, "exterior.stl"))
    return openings


def _give(brief, found, log, mid):
    """When a part does not fit behind the opening it shows in, the picture's reading of that opening is what gives: it moves away
    from the skin the part is short of, by what it is short, along its face and within three sigmas in all. Returns what moved."""
    import re
    parts, by = {c["id"]: c for c in brief["components"]}, {m["id"]: m for m in found if "lost" not in m and not m.get("told")}
    root = lambda c: root(parts[c["installedOn"]]) if c.get("installedOn") else c["id"]
    for name, why in re.findall(r"NOT PLACED ([^\s:]+): (.*?)\"", log):
        a = next((by[c["alignTo"]["opening"]] for c in parts.values() if root(c) == name and (c.get("alignTo") or {}).get("opening") in by), None)
        misses = [(float(d), [float(v) for v in at.split(",")]) for d, at in
                  re.findall(r"is ([\d.]+) mm short of its [\d.]+ mm clearance to the skin at \[([^]]+)\]", why)]
        if a is None or not misses:
            continue
        free = [k for k in range(3) if k != "xyz".index(a["face"][1]) and "xyz"[k] not in a["centredOn"]]
        if not free:
            continue
        gone = np.array(a.get("gave", [0.0, 0.0, 0.0]))
        short, at = max(misses)
        k = max(free, key=lambda k: abs(at[k] - mid[k]))
        step = -np.sign(at[k] - mid[k]) * (short + 0.05)
        if abs(gone[k] + step) > 3 * a["sigma"]:
            continue
        gone[k] += step
        a["centre"][k] += float(step)
        a["gave"] = gone.round(3).tolist()
        return {a["id"]: a["gave"]}


def _give_corner(fit, ext, log):
    """When a part is short of the skin in one of the body's four upright corners, the picture's reading of how round they are is what gives: a corner's
    radius is read to half a millimetre, 0.2 mm at its middle, and a room sensor's board has 0.1 mm there. They get sharper by what the part is short, within three
    sigmas in all. True when `fit` changed."""
    import re

    slab, at = fit.slab, None
    if slab.turned:
        return False
    legs, half = slab._legs()[0], np.array([1.0, slab.q["b"]])
    for d, spot in re.findall(r"is ([\d.]+) mm short of its [\d.]+ mm clearance to the skin at \[([^]]+)\]", " ".join(re.findall(r"NOT PLACED [^\s:]+: (.*?)\"", log))):
        x = np.array([float(v) for v in spot.split(",")][:2]) / slab.half
        i = {(1, 1): 0, (-1, 1): 1, (-1, -1): 2, (1, -1): 3}[tuple(np.where(x >= 0, 1, -1))]
        if (np.abs(x) > half - legs[i]).all() and (at is None or float(d) > at[0]):
            at = float(d), i
    if at is None:
        return False
    out = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])[at[1]] / np.sqrt(2)

    def reach(c):
        slab.q["corner"] = c
        return float((slab.grid(24, 24)[0][:, :2] @ out).max())

    was, sigma = slab.q["corner"], float(fit.sigma["corner"])
    first = ext.get("cornerGave", {}).get("read", was)
    rate = (reach(was - sigma) - reach(was)) / sigma
    now = was - (at[0] + 0.05) / rate if rate > 0 else -np.inf
    slab.q["corner"] = float(now) if first - now <= 3 * sigma and now > 0.01 else was
    if slab.q["corner"] == was:
        return False
    ext["cornerGave"] = {"read": float(first), "now": float(now), "sigmas": round((first - now) / sigma, 2)}
    ext["form"]["corner"][0] = float(now)
    return True


def _leave_rim(fit, body, brief, told):
    """An opening that is told, not shown, in the face the picture does not see says something about the edge round that face: it is no rounder than leaves a
    rim. The fit takes that edge to be like the top's, and an Ubo's front came out with no rim at its corners, the outside torn there. So where the
    opening leaves less than the thinnest wall, that far down the edge, the edge gets sharper, within three sigmas. Returns the body."""
    import trimesh
    from shapely import Point, Polygon

    from .dfm_reference import limits

    least = brief.get("minMember") or (limits(brief.get("process")) or {}).get("minWall", 0.0)
    rounds = {m["id"]: m.get("round", 0.0) for m in brief.get("unseen", []) if isinstance(m, dict)}
    holes = [_prism(m, brief.get("skin", 1.6), None, rounds[m["id"]]).vertices[:, :2] for m in told if m["face"] == "-z" and not m.get("holes")]
    if not holes or not least or fit.slab.turned:
        return body
    P = [Point(p) for p in np.vstack(holes)]

    def rim(b):
        cut = b.section([0, 0, 1], [0, 0, b.bounds[0][2] + least])
        whole = max((Polygon(q[:, :2]) for q in cut.discrete), key=lambda q: q.area)
        return min(whole.exterior.distance(p) * (1 if whole.contains(p) else -1) for p in P)

    was = fit.slab.q["bottom"]
    if rim(body) >= least:
        return body
    lo, hi = max(was - 3 * float(fit.sigma["bottom"]), 0.02), was
    for _ in range(8):
        fit.slab.q["bottom"] = mid = (lo + hi) / 2
        lo, hi = (mid, hi) if rim(fit.slab.faired().mesh(16)) >= least else (lo, mid)
    fit.slab.q["bottom"] = lo
    return fit.slab.faired().mesh(32)


def _write_body(fit, body, out):
    body.export(os.path.join(out, "body.stl"))
    fit.write_step(os.path.join(out, "exterior.step"))
    V, F, seen, sd = fit.skin()
    np.savez(os.path.join(out, "skin.npz"), V=V, F=F, seen=seen, sd=sd)


def seam_split(fit, body, pixels):
    """The parting line a picture shows: the level, across the body axis they vary least along, that marked skin points lie on.
    Returns the split's `seam` (points all round at that level) and what was read. The far side is taken to be the same."""
    P, _ = fit.on_skin(pixels)
    spread = P.std(0)
    ax = int(np.argmin(spread))
    at = float(np.median(P[:, ax]))
    rim = np.vstack(body.section(np.eye(3)[ax], np.eye(3)[ax] * at).discrete)
    a = np.arctan2(*(rim - rim.mean(0))[:, [k for k in range(3) if k != ax]].T)
    ring = rim[[int(np.argmin(np.abs(a - q))) for q in np.linspace(-np.pi, np.pi, 24, endpoint=False)]]
    return {"points": ring.round(3).tolist()}, {"axis": "xyz"[ax], "at": round(at, 2), "sigma": round(float(spread[ax]), 2)}


def _groove(fit, body, image, pixels, read):
    """The body with the groove its joint line sits in, and what was read of it. The picture gives the width. It does not give the depth, which is
    taken equal to the width: a shadow line as deep as it is wide. The wall behind follows it inward, and the parts are fitted behind that."""
    from PIL import Image

    from .picturedetail import groove

    ax = "xyz".index(read["axis"])
    got = groove(fit, Image.open(image).convert("RGB"), pixels, ax, read["at"])
    if got is None:
        return body, {}
    lo, hi = got
    return _ringed(body, ax, lo, hi, hi - lo), {"groove": {"from": round(lo, 2), "to": round(hi, 2), "depth": round(hi - lo, 2),
                                                           "depthIs": "assumed equal to the width"}}


def _cut_at(seam, edge):
    """Cut the body at one `edge` of its groove, not in the groove's middle: there the wall stands further out by the groove's depth on one side, and
    what joins the halves has that room. In the middle a pendant had no place for a snap; at the edge it has two. (0.002 mm off the edge, so that
    the cut and the groove's side are not one face.)"""
    ax = "xyz".index(seam["axis"])
    seam["cutAt"] = edge
    for p in seam["points"]:
        p[ax] = seam["groove"][edge] + (0.002 if edge == "to" else -0.002)


def _ringed(body, ax, lo, hi, deep):
    """`body` with a groove all round it, square to axis `ax`."""
    import trimesh
    from shapely.geometry import box

    n = np.eye(3)[ax]
    plan, T = body.section(n, n * (lo + hi) / 2).to_2D()
    rim = max(plan.polygons_full, key=lambda p: p.area)
    ring = trimesh.creation.extrude_polygon(box(*rim.buffer(2 * (hi - lo)).bounds).difference(rim.buffer(-deep)), hi - lo)
    ring.apply_translation([0, 0, (lo - hi) / 2])
    ring.apply_transform(T)
    return trimesh.boolean.difference([body, ring], engine="manifold")


def _give_groove(ext, log, skin, least):
    """How deep a groove is, no picture says: it was assumed. When a part is short of the skin beside it, the groove gets shallower by that much, down to
    `least`, the smallest detail the process makes. A pendant's magnets stand 1.5 mm in from its side. True when it changed."""
    import re

    line = (ext.get("seam") or {}).get("groove")
    if not line:
        return False
    ax, short = "xyz".index(ext["seam"]["axis"]), 0.0
    for d, need, spot in re.findall(r"is ([\d.]+) mm short of its ([\d.]+) mm clearance to the skin at \[([^]]+)\]", " ".join(re.findall(r"NOT PLACED [^\s:]+: (.*?)\"", log))):
        at, near = float(spot.split(",")[ax]), skin + float(need)
        if line["from"] - near < at < line["to"] + near:
            short = max(short, float(d))
    now = line["depth"] - short - 0.02
    if not short or now < least:
        return False
    line.update(depth=round(now, 2), depthIs=f"{line['to'] - line['from']:.2f} assumed, then what the parts behind it leave")
    return True


def _holes(fit, image, marks):
    """The small openings nobody marked, one opening a face (`holes+z`), and those inside a mark that says it is a set of `holes` (a grille),
    under the mark's id. Every one is cut through the skin: a picture does not tell a screw's recess from a hole."""
    from PIL import Image, ImageDraw

    from .picturedetail import holes

    im = Image.open(image).convert("RGB")

    def area(some, wide):
        m = Image.new("L", im.size)
        for q in some:
            ImageDraw.Draw(m).polygon([tuple(p) for p in q["corners"]], fill=255, outline=255, width=wide)
        return np.asarray(m) > 0

    sets = {m["id"]: holes(fit, im, within=area([m], 9), skip=area([q for q in marks if not q.get("holes")], 9)) for m in marks if m.get("holes")}
    for h in holes(fit, im, skip=area(marks, 9)):
        sets.setdefault("holes" + h["face"], []).append(h)
    out = {}
    for k, hs in sets.items():
        if hs:
            face = max({h["face"] for h in hs}, key=lambda f: sum(h["face"] == f for h in hs))
            hs = [h for h in hs if h["face"] == face]
            flat = [q for q in range(3) if q != "xyz".index(face[1])]
            C, S = np.array([h["centre"] for h in hs]), np.array([h["size"] for h in hs])
            lo, hi = (C[:, flat] - S / 2).min(0), (C[:, flat] + S / 2).max(0)
            c = C.mean(0)
            c[flat] = (lo + hi) / 2
            out[k] = {"id": k, "face": face, "centre": c.tolist(), "size": (hi - lo).tolist(), "sigma": float(np.median([h["sigma"] for h in hs])), "centredOn": [],
                      "holes": [{"off": (np.array(h["centre"]) - c).tolist(), "size": h["size"], "round": h["round"]} for h in hs]}
    return out


def exterior_from_picture(brief, base, out):
    """Writes exterior.step, exterior.stl (openings cut) and one STL per opening. Returns (fit, openings, report)."""
    from .oneview import fit_picture

    image = os.path.join(base, brief["picture"])
    mask = None
    skip = None
    if brief.get("mask"):
        from PIL import Image
        mask = np.asarray(Image.open(os.path.join(base, brief["mask"])).convert("L")) > 127
    marks = brief.get("marks", [])
    if marks:                                                    # a port is dark for reasons the light does not explain
        from PIL import Image, ImageDraw
        im = Image.new("L", Image.open(image).size)
        for m in marks:
            ImageDraw.Draw(im).polygon([tuple(p) for p in m["corners"]], fill=255, outline=255, width=9)
        skip = np.asarray(im) > 0
    fit = fit_picture(image, scale=brief["scale"], mask=mask, skip=skip, view=brief.get("view"), flat=_flat_top(brief, base))
    found = []
    for m in sorted((m for m in marks if m.get("face")), key=lambda m: m["face"][1] == "z")[:1]:
        fit.face(m["corners"], m["face"])
    body = fit.slab.faired().mesh(32)
    holes = _holes(fit, image, marks) if brief.get("holes", True) else {}
    for m in marks:
        if m["id"] in holes:
            found.append(holes.pop(m["id"]))
            continue
        try:
            p = fit.patch(m["corners"])
        except ValueError as exc:                                # said and scored, not guessed at
            found.append({"id": m["id"], "lost": str(exc)})
            continue
        ax = "xyz".index(p["face"][1])
        snapped = []
        for k in range(2):                                       # the middle of a symmetric face, when the mark cannot tell it from there
            if k != ax and abs(p["centre"][k]) <= 2 * p["sigma"]:
                p["centre"][k], _ = 0.0, snapped.append("xy"[k])
        found.append({"id": m["id"], **p, "centredOn": snapped})
    found += holes.values()
    told = [m for m in brief.get("unseen", []) if isinstance(m, dict)]
    for m in told:
        ax, side = "xyz".index(m["face"][1]), int(m["face"][0] == "+")
        c = body.bounds.mean(0)
        c[[k for k in range(3) if k != ax]] += m.get("at", [0.0, 0.0])
        c[ax] = body.bounds[side][ax]
        found.append({"id": m["id"], "face": m["face"], "centre": c.tolist(), "size": list(m["size"]), "sigma": 0.0, "centredOn": [], "told": True})
        twin = next((f for f in found if f["id"] == m.get("like") and f.get("holes") and f["face"][1] == m["face"][1]), None)
        if twin:                                                 # the same set of holes on the other side, seen through the body
            found[-1]["holes"] = [{**h, "off": [0.0 if k == ax else v for k, v in enumerate(h["off"])]} for h in twin["holes"]]
    body = _leave_rim(fit, body, brief, [f for f in found if f.get("told")])
    _follow(brief, base, found)
    _apart(brief, base, found)
    _plugs(brief, base, found)
    _shown(brief, base, found)
    seam, fit.plain = {}, body                                   # `plain`: before its groove
    if brief.get("seam"):
        ring, read = seam_split(fit, body, brief["seam"])
        body, drawn = _groove(fit, body, image, brief["seam"], read)
        seam = {"seam": {**read, **ring, **drawn}}
        if drawn:
            _cut_at(seam["seam"], "to")
    openings = cut_openings(body, brief, found, out)
    _write_body(fit, body, out)
    return fit, openings, {**fit.report(), "openings": found, **seam}


def _json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _wait(proc, layout, brief, t0, gives=False, said=None):
    """Wait for `proc`, unless its layout finds nothing that holds the halves together. A screw needs a hole in the outside, which `enclosure`
    leaves to a designer. The underside is never in the picture, so a hole there goes against nothing the picture shows: then the run is
    stopped before the long part and the screws to ask for are returned. With `gives` it is also stopped when a part has no place ("blocked"),
    for the outside to give where the picture leaves it open; its log (`said`) tells first, with the words on how much bigger the form would have to
    be, minutes before the closure is worked out round what was placed. A brief that says anything about `screws` is left as it is."""
    import signal

    free = "screws" not in (brief.get("split") or {"screws": 0})
    look = free or gives
    while proc.poll() is None:
        try:
            proc.wait(2)
        except subprocess.TimeoutExpired:
            pass
        if look and gives and said and os.path.exists(said):
            with open(said) as fh:
                refused = '"stage": "growth"' in fh.read()
            if refused:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
                proc.wait()
                return "blocked"
        if not look or not os.path.exists(layout) or os.path.getmtime(layout) < t0:
            continue
        try:
            with open(layout) as fh:
                made = json.load(fh)
        except ValueError:                                       # still being written
            continue
        look, cut = False, made.get("split")
        out = gives and bool((made.get("placement") or {}).get("blocked"))
        if out or free and cut and not cut.get("screws") and not (cut.get("snaps") or {}).get("count"):
            with contextlib.suppress(ProcessLookupError):        # it may have ended by itself in the meantime
                os.killpg(proc.pid, signal.SIGTERM)              # the run and the solvers it started
            proc.wait()
            return "blocked" if out else {"from": "-z", "why": "screws from the underside, which the picture does not show"}
    return None


def oneshot(brief_path, out, quick=False, run=True, log=print):
    import trimesh

    from .dfm_reference import limits

    base = os.path.dirname(os.path.abspath(brief_path))
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    brief, t0, clock = _json(brief_path), time.time(), {}
    fit, openings, ext = exterior_from_picture(brief, base, out)
    clock["exterior"] = time.time() - t0
    for o in (o for o in ext["openings"] if o.get("opened")):
        log(f"{o['id']}: opened from {o['opened']['told']} to {o['size']} mm, for {o['opened']['part']} to go in as {brief.get('process')} makes it")
    log(f"exterior {np.round(ext['sizeMm'], 1).tolist()} mm in {clock['exterior']:.0f} s")
    with open(os.path.join(out, "exterior.json"), "w") as fh:
        json.dump(ext, fh, indent=1, default=float)
    inner = {k: v for k, v in brief.items() if k not in OWN}
    inner.update(exterior="exterior.stl", openings=openings + inner.get("openings", []))
    if inner.get("split") == {}:                                 # `enclosure` reads an empty split as none
        inner["split"] = {"normal": "auto"}
    if ext.get("seam"):
        inner["split"] = {**(inner.get("split") or {"normal": "auto"}), "seam": {"points": ext["seam"]["points"]}}
    lost = {o["id"] for o in ext["openings"] if o.get("lost")}
    for c in inner["components"]:
        if (c.get("alignTo") or {}).get("opening") in lost:
            del c["alignTo"]
        if isinstance(c.get("shape"), str):
            c["shape"] = os.path.join(base, c["shape"])
    path = os.path.join(out, brief["name"] + ".brief.json")
    with open(path, "w") as fh:
        json.dump(inner, fh, indent=1)
    if run:
        t = time.time()
        cmd = [sys.executable, "-m", "loadpath", "enclosure", path, "--out", os.path.join(out, "product"), "--run"] + (["--quick"] if quick else [])
        body = trimesh.load(os.path.join(out, "body.stl"), force="mesh")
        gives = True
        while True:
            with open(os.path.join(out, "enclosure.log"), "w") as fh:
                proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
                screws = _wait(proc, os.path.join(out, "product", "enclosure.json"), inner, time.time(), gives, os.path.join(out, "enclosure.log"))
                code = proc.returncode
            if isinstance(screws, dict) and (ext.get("seam") or {}).get("cutAt") == "to":
                _cut_at(ext["seam"], "from")
                inner["split"]["seam"] = {"points": ext["seam"]["points"]}
                log("nothing holds the halves together cut at the groove's upper edge; now at its lower one")
                for p, what in ((path, inner), (os.path.join(out, "exterior.json"), ext)):
                    with open(p, "w") as fh:
                        json.dump(what, fh, indent=1, default=float)
                continue
            if isinstance(screws, dict):
                ext["screws"] = screws
                log(f"nothing else holds the halves together: {screws['why']}")
                inner["split"] = {**inner["split"], "normal": "z", "screws": {"from": screws["from"]}}
                for p, what in ((path, inner), (os.path.join(out, "exterior.json"), ext)):
                    with open(p, "w") as fh:
                        json.dump(what, fh, indent=1, default=float)
                continue
            with open(os.path.join(out, "enclosure.log")) as fh:
                said = fh.read()
            if not brief.get("seam") and _give_corner(fit, ext, said):          # a groove is cut into the body it was read on
                body = fit.slab.faired().mesh(32)
                fit.plain = body
                _write_body(fit, body, out)
                log(f"a part does not fit in the body's corner; its radius, within the picture's error: {ext['cornerGave']}")
            elif _give_groove(ext, said, brief.get("skin", 1.6), (limits(brief.get("process")) or {}).get("minDetail", np.inf)):
                line = ext["seam"]["groove"]
                body = _ringed(fit.plain, "xyz".index(ext["seam"]["axis"]), line["from"], line["to"], line["depth"])
                _write_body(fit, body, out)
                log(f"a part does not fit behind the groove, whose depth no picture shows; now {line['depth']} mm deep")
            else:
                gave = _give(brief, ext["openings"], said, body.bounds.mean(0))
                if not gave and gives and screws == "blocked":              # nothing left to give: design it as it is, and say so
                    gives = False
                    continue
                if not gave:
                    break
                log(f"a part does not fit behind its opening; moved, within the picture's error: {gave}")
            _follow(brief, base, ext["openings"])
            cut_openings(body, brief, ext["openings"], out)
            with open(os.path.join(out, "exterior.json"), "w") as fh:
                json.dump(ext, fh, indent=1, default=float)
        clock["interior"] = time.time() - t
        log(f"enclosure exit {code} in {clock['interior']:.0f} s")
    clock["total"] = time.time() - t0
    rep = score(out, brief, clock, base)
    log(table(rep))
    return rep


def _distance(body, truth, seen, V, F):
    """Two-way distance to the maker's own outside, mm, by what the picture showed. Both are moved together by their boxes:
    a picture does not say where the product's origin is."""
    import trimesh

    t = truth.copy()
    t.apply_translation(body.bounds.mean(0) - t.bounds.mean(0))
    n = len(V)
    _, d, _ = trimesh.proximity.closest_point(t, V)
    back, _ = trimesh.sample.sample_surface_even(t, 4000, seed=0)
    _, db, _ = trimesh.proximity.closest_point(body, back)
    row = lambda x: {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(np.max(x))}
    return {"seen": row(d[seen]), "hidden": row(d[~seen]), "fromTruth": row(db), "sizeMm": t.extents.tolist(), "samples": n}


def _edges(out, prod, stl, enc):
    """The openings' rims, on the halves put together, and the snap pockets' mouths, each in the half they are cut in (`rimcheck`)."""
    import glob

    import trimesh

    from .rimcheck import lip_ends, rims
    from .shapes import shape_from_spec

    if not stl:
        return {"ok": False, "missing": True, "value": "not read"}
    halves = {k: trimesh.load(p, force="mesh") for k, p in stl.items()}
    body, own = trimesh.load(os.path.join(out, "exterior.stl"), force="mesh"), _json(glob.glob(os.path.join(out, "*.brief.json"))[0])
    holes = [{"id": o["id"], "tool": trimesh.load(os.path.join(out, o["shape"]), force="mesh"), "inward": o["inward"],
              "at": body.bounds[int(o["inward"][0] == "-")]["xyz".index(o["inward"][1])]} for o in own["openings"]]
    found = rims(trimesh.util.concatenate(list(halves.values())), holes, skin=own.get("skin", 1.6))["rims"]
    split = enc.get("split") or {}
    at, n = {s["id"]: s for s in (split.get("snaps") or {}).get("sites", [])}, (split.get("cut") or {}).get("normal", "+z")
    for s in split.get("snapsGeometry") or []:
        if "room" not in s or s["id"] not in at:
            continue
        home = "base" if at[s["id"]]["hookOn"] == "cover" else "cover"
        if home in halves:
            m = shape_from_spec(s["room"], prod).to_manifold().to_mesh()
            into = ("+" if (n[0] == "-") == (home == "base") else "-") + n[-1]
            found += rims(halves[home], [], [{"id": s["id"], "tool": trimesh.Trimesh(m.vert_properties[:, :3], m.tri_verts), "inward": into,
                                              "at": at[s["id"]]["at"]["xyz".index(n[-1])]}])["rims"]
    snaps, lip = split.get("snaps") or {}, split.get("lip") or {}
    if "base" in halves and lip.get("clearance") and snaps.get("width") and snaps.get("form") not in ("lip", "wall"):      # (bars in the lip have ends of their own)
        ends, up = [{"id": f"lip end {i}", **e} for i, e in enumerate(lip.get("ends") or [], 1)], np.eye(3)["xyz".index(n[-1])] * (-1 if n[0] == "-" else 1)
        for s in at.values() if not ends else ():                 # (a split from before the lip told its own)
            u, half = np.asarray(s["inward"], float), 0.5 * snaps["width"] + lip["clearance"] + 0.5      # where `shells` ends the lip
            w = np.cross(up, u)
            ends += [{"id": f"lip by {s['id']}, {'one' if sg > 0 else 'other'} side", "at": np.asarray(s["at"]) + sg * half * w, "along": sg * w,
                      "inward": u, "into": -up} for sg in (1, -1)]
        found += lip_ends(halves["base"], ends)
    bad = sorted((r for r in found if not r["ok"]), key=lambda r: -r["ragged"])
    return {"ok": not bad, "rims": found, "value": f"{len(found) - len(bad)} of {len(found)} openings, pockets and lip ends have clean edges"
            + (f"; ragged: {', '.join('%s %.0f%%' % (r['id'], 100 * r['ragged']) for r in bad)}" if bad else "")}


def _layers(mesh, process, material=None) -> dict:
    """A filament or metal part is makeable when it can be laid some way up that leaves no support out of a straight tool's reach (under 1 mm^3,
    as the interior standard has it)."""
    from .am import parse_build_direction
    from .printcheck import check_print

    least = np.inf
    for up in ("-z", "+z", "-y", "+y", "-x", "+x"):
        v = check_print(mesh, parse_build_direction(up), process=process, material=material, hidden=True)["supportHidden"]
        least = min(least, v)
        if v < 1.0:
            return {"ok": True, "warnings": [], "build": up}
    return {"ok": False, "warnings": [f"{least:.0f} mm^3 of support that no straight tool reaches, laid the best way"]}


def score(out, brief, clock=None, base="."):
    """The scorecard, `score.json`: one row per question, each answered by the grader that already answers it.

    A row passes, fails or is `missing` (nothing was delivered to read), and `finished` needs all of them. Limits: the
    picture's are `reference`'s own (85% of the outline on an edge, silhouettes 95% alike); no line of the picture
    left out (`picturedetail`); a Class A grade; no safety factor under the
    goal; `loadpath interior` without a failure; every half formed by its process; the halves joined; no
    ragged edge on an opening or a snap's pocket (`rimcheck`)."""
    import trimesh

    from . import classa, reference
    from .picturedetail import missing
    from .step import read_step

    ext, rows = _json(os.path.join(out, "exterior.json")), {}
    prod = os.path.join(out, "product")
    chk, enc = _json(os.path.join(prod, "checks.json")) or {}, _json(os.path.join(prod, "enclosure.json")) or {}
    halves = chk.get("parts") or {}
    stl = {k: h["part"] for k, h in halves.items() if h.get("part") and os.path.exists(h["part"])}

    shown = trimesh.util.concatenate([trimesh.load(p, force="mesh") for p in stl.values()]) if stl else trimesh.load(os.path.join(out, "exterior.stl"), force="mesh")
    cam = dict(ext["camera"])
    cam["lookAt"] = cam.pop("look_at")
    pic = reference.score_image(shown, os.path.join(base, brief["picture"]), cam, out=os.path.join(out, "against-picture.png"), min_iou=reference.IOU)
    rows["picture"] = {"ok": pic["ok"], "value": f"{100 * pic['match']:.0f}% of the outline on the picture's edges, {pic['outline95']:.2f} mm p95"
                       + (f", silhouettes {100 * pic['iou']:.1f}% alike" if "iou" in pic else ""), "of": "delivered halves" if stl else "exterior only"}
    cad = [os.path.join(prod, "cad", c["id"] + ".stl") for c in brief["components"]]
    lines = missing([shown] + [trimesh.load(p, force="mesh") for p in cad if os.path.exists(p)], os.path.join(base, brief["picture"]), cam,
                    out=os.path.join(out, "missing-lines.png"), grilles={m["id"]: m["corners"] for m in brief.get("marks", []) if m.get("holes")})
    rows["detail"] = {"ok": lines["ok"], "value": f"{lines['missingMm']:.0f} mm of the picture's lines are not on the result, longest {lines['longestMm']:.0f}"
                      + "".join(f"; a hole in {k} is not the picture's" for k in lines["wrongHoles"]) if "missingMm" in lines else lines["error"]}
    q = classa.check(read_step(os.path.join(out, "exterior.step")))
    rows["surface"] = {"ok": q["class"] in ("A", "A+") and q["counts"]["openEdges"] == 0, "value": f"class {q['class']}, {q['counts']['faces']} faces"}
    ports = ext.get("openings", [])
    named = [m for m in brief.get("unseen", []) if isinstance(m, str)]
    gone, told = [o["id"] for o in ports if o.get("lost")] + named, sum(bool(o.get("told")) for o in ports)
    apart = [o["id"] for o in ports if not (o.get("moved") or {}).get("ok", True)]
    rows["openings"] = {"ok": not gone and not apart, "value": f"{len(ports) + len(named) - len(gone)} of {len(ports) + len(named)} openings"
                        + (f", {told} of them told" if told else "")
                        + "".join(f", {o['id']} drawn round the {o['follows'].get('connector') or o['follows']['part']}{' socket' if 'connector' in o['follows'] else ''}" for o in ports if o.get("follows")) + (f"; not in the picture or not on a face: {', '.join(gone)}" if gone else "")
                        + (f"; not where the part that shows in it would be: {', '.join(apart)}" if apart else "")}
    n = len(brief["components"])
    at = ((enc.get("placement") or {}).get("components") or {})
    placed = [k for k, c in at.items() if c.get("placed", True)]
    rows["placed"] = {"ok": bool(placed) and len(placed) >= n, "value": f"{len(placed)} of {n} parts placed"}
    ret = chk.get("retention") or {}
    inside = _json(os.path.join(prod, "interior.json")) or {}
    # retention asks what stops each part; the interior standard also asks what it leans on (a cell may not rest on chips)
    loose = [r["subject"] for m in inside.get("measures", []) if m["id"] == "holding" for r in m["rows"] if r["verdict"] == "fail"]
    loose += [str(k) for k in ret.get("failed") or [] if str(k) not in loose]
    rows["held"] = {"ok": bool(ret.get("ok")) and not loose, "value": ret.get("error") or ("not read" if "ok" not in ret else "loose: " + ", ".join(loose) if loose else "every part and half")}
    rows["edges"] = _edges(out, prod, stl, enc)
    cut = enc.get("split") or {}
    many = lambda v: v.get("count", 0) if isinstance(v, dict) else len(v or [])                 # noqa: E731
    joints = {k: many(cut.get(k)) for k in ("snaps", "screws", "posts") if many(cut.get(k))}
    # joints that no motion can bring together close nothing
    stuck = [r["subject"] for m in inside.get("measures", []) if m["id"] == "assembly" for r in m["rows"] if r["verdict"] == "fail"]
    rows["closure"] = {"ok": any(joints.values()) and not any(str(k).startswith("shell-") for k in stuck),
                       "value": (", ".join(f"{v} {k}" for k, v in joints.items()) or "nothing joins the halves")
                       + (f"; the way in fails for {', '.join(map(str, stuck))} (see interior)" if stuck else "")}
    goal = (brief.get("goal") or {}).get("safetyFactor", 1.0)
    sf = {k: (h.get("verify") or {}).get("safetyFactor") for k, h in halves.items()}
    rows["strength"] = {"ok": bool(sf) and all(v is not None and v >= 0.98 * goal for v in sf.values()),
                        "value": ", ".join(f"{k} {v:.2f}" if v is not None else f"{k} not read" for k, v in sf.items()) or "not read", "goal": goal}
    if rows["strength"]["ok"] and min(sf.values()) < goal:                     # (the 2 % the enclosure's own verdict allows)
        rows["strength"]["value"] += ", short of the goal by under 2 %"
    rows["interior"] = {"ok": bool(inside.get("ok")), "value": f"{inside.get('passed', 0)} of {inside.get('judged', 0)}",
                        "fails": [f"{m['id']}: {r['subject']}: {r.get('why', '')}" for m in inside.get("measures", []) for r in m["rows"] if r["verdict"] == "fail"]}
    making = {}
    for k, p in stl.items():
        from .processcheck import RULES, check_process
        try:
            c = (check_process if brief["process"] in RULES else _layers)(trimesh.load(p, force="mesh"), brief["process"], material=brief["material"])
            making[k] = {"ok": bool(c["ok"]), "problems": [str(x)[:200] for x in (c.get("warnings") or [])]}
        except Exception as exc:                                 # noqa: BLE001 - a process with no such check is said, not passed
            making[k] = {"ok": False, "problems": [f"{type(exc).__name__}: {exc}"]}
    rows["makeable"] = {"ok": bool(making) and all(c["ok"] for c in making.values()), "value": f"{sum(c['ok'] for c in making.values())} of {len(making)} halves", "halves": making}
    if not halves:
        for k in ("placed", "held", "closure", "strength", "interior", "makeable"):
            rows[k]["missing"] = True
    rep = {"format": "loadpath.oneshot/1", "name": brief["name"], "finished": all(r["ok"] for r in rows.values()),
           "passed": sum(r["ok"] for r in rows.values()), "rows": rows, "corrections": brief.get("corrections", []),
           "seconds": clock or {}, "inferred": {"seenShare": ext["seenShare"], "sigmaMm": ext["sigmaMm"], "sizeMm": ext["sizeMm"], "assumed": ext["assumed"]},
           "files": {"exterior": "exterior.step", **{k: os.path.relpath(p, out) for k, p in stl.items()}}}
    if brief.get("truth"):
        body = trimesh.load(os.path.join(out, "body.stl"), force="mesh")
        f = np.load(os.path.join(out, "skin.npz"))
        rep["truth"] = _distance(body, trimesh.load(os.path.join(base, brief["truth"]), force="mesh").convex_hull, f["seen"], f["V"], f["F"])
    with open(os.path.join(out, "score.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    return rep


def table(rep):
    out = [f"{rep['name']}: {rep['passed']} of {len(rep['rows'])}, {'finished' if rep['finished'] else 'NOT finished'}, "
           f"{rep['seconds'].get('total', 0) / 60:.0f} min, {len(rep['corrections'])} corrections"]
    out += [f"  {'pass' if r['ok'] else 'missing' if r.get('missing') else 'FAIL':8}{k:10}{r['value']}" for k, r in rep["rows"].items()]
    if "truth" in rep:
        t = rep["truth"]
        out.append(f"  against the maker's outside: seen {t['seen']['median']:.2f} mm (p95 {t['seen']['p95']:.2f}), hidden {t['hidden']['median']:.2f} mm (p95 {t['hidden']['p95']:.2f})")
    return "\n".join(out)
