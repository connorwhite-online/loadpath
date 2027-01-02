"""A finished body looked at from fixed cameras: `python bench/bodylook.py ENCLOSURE_OUT PICTURES [--halves base,cover]`.

Beside the close-ups `python -m loadpath.evals.bodies` draws (openings, snap pockets, seats), what #250 asks to be looked at and they leave out:
the outside from four corners, the whole inside of each half straight on and from two corners, the seam's rim from inside and outside at eight places
round it, zebra stripes on both, and each half cut through its middle. Every camera follows the exterior and the seam, never the part that came out, so
two runs of one form are seen from the same places.

It also reads each opening a connector shows in at every tenth of the wall: how far the hole in the delivered part is from a slot with full round ends of the
same size (`evals.bodies.corners` reads the cut that was meant, in the middle of its depth, not what was delivered). Checked on the sensor puck
(2026-12-31) only."""
import json
import os
import sys

import numpy as np
import trimesh

from loadpath import interior
from loadpath.evals.bodies import _look, _openings, draw
from loadpath.raster import Camera
from loadpath.surfacequality import zebra_image


def ends(parts, tool, inward, at, skin):
    """[{"depth", "width", "height", "offRound", "worst", "open"}], mm: the hole left in the `parts` together inside a window 3 mm round the cut, at depths through the wall."""
    from shapely.geometry import LineString, Point, Polygon, box
    from shapely.ops import unary_union
    ax, sign = "xyz".index(inward[1]), 1.0 if inward[0] == "+" else -1.0
    flat = [k for k in range(3) if k != ax]
    lo, hi = tool.bounds[0][flat] - 3.0, tool.bounds[1][flat] + 3.0
    mid, out = (lo + hi) / 2, []
    for f in np.linspace(0.05, 0.95, 10):
        z = at + sign * f * skin
        solid = []
        for m in parts:
            sec = m.section(np.eye(3)[ax], np.eye(3)[ax] * z)
            if sec is not None:
                # (even-odd over the loops, each half by itself: the two halves' rims lie on each other)
                loops = [Polygon(q[:, flat]).buffer(0) for q in sec.discrete if len(q) > 3]
                one = Polygon()
                for g in loops:
                    one = one.symmetric_difference(g)
                solid.append(one.buffer(1e-3))
        row = {"depth": round(float(f * skin), 2)}
        out.append(row)
        if not solid:
            continue
        solid = unary_union(solid)
        hole = box(*lo, *hi).difference(solid)
        hole = [g for g in getattr(hole, "geoms", [hole]) if g.contains(Point(mid))]
        if not hole:
            row["open"] = "closed at its middle"
            continue
        h = hole[0]
        x0, y0, x1, y1 = h.bounds
        if x0 < lo[0] + 1e-3 or x1 > hi[0] - 1e-3 or y0 < lo[1] + 1e-3 or y1 > hi[1] - 1e-3:
            row["open"] = "no wall round all of it here"
            continue
        w, t = x1 - x0, y1 - y0
        r, a = min(w, t) / 2, abs(w - t) / 2
        c = [(x0 + x1) / 2, (y0 + y1) / 2]
        d = [a, 0] if w > t else [0, a]
        slot = LineString([np.subtract(c, d), np.add(c, d) + 1e-6]).buffer(r, quad_segs=64)
        row.update(width=round(w, 2), height=round(t, 2), offRound=round(float(h.exterior.hausdorff_distance(slot.exterior)), 3))
    return out


def cameras(ext, seam):
    """[{"id", "camera", "parts", "trim"}]. `seam`: (axis, at, {half: which way it looks open}) or None."""
    c, size = ext.bounds.mean(0), float(np.linalg.norm(np.ptp(ext.bounds, axis=0)))
    out = [{"id": f"outside {n}", "camera": _look(c, 0.8 * size, d), "parts": None, "trim": None}
           for n, d in (("front-left", [-1, -1, 0.7]), ("front-right", [1, -1, 0.7]), ("back", [1, 1, 0.7]), ("below", [-1, -1, -0.9]))]
    if seam is None:
        return out
    ax, at, opens = seam
    flat = [k for k in range(3) if k != ax]
    m = np.eye(3)
    for half, way in opens.items():
        for n, d in (("straight", way), ("corner a", way + 0.55 * (m[flat[0]] + m[flat[1]])), ("corner b", way - 0.55 * (m[flat[0]] + m[flat[1]]))):
            out.append({"id": f"inside {half} {n}", "camera": _look(c, 0.8 * size, d, up=None if n != "straight" else m[flat[1]]), "parts": [half], "trim": None})
        sec = ext.section(m[ax], m[ax] * (at - 0.01 * way[ax]))
        loop = max(sec.discrete, key=len)
        for k in range(8):
            a = 2 * np.pi * (k + 0.5) / 8
            want = np.zeros(3)
            want[flat[0]], want[flat[1]] = np.cos(a), np.sin(a)
            p = loop[int(((loop - c) / np.ptp(ext.bounds, axis=0) @ want).argmax())]
            out.append({"id": f"rim {half} {k}", "camera": _look(p - 2 * want, 14.0, 0.8 * way - 0.8 * want), "parts": [half], "trim": None})
    for k in flat:
        out.append({"id": f"cut {'xyz'[k]}", "camera": _look(c, 0.75 * size, -m[k] * (1 if k != 1 else -1) + 0.15 * m[flat[0] if k != flat[0] else flat[1]]), "parts": None,
                    "trim": [k, float(c[k]) + 0.01, 1.0 if k != 1 else -1.0]})
    return out


def main(d, out, halves=None):
    os.makedirs(out, exist_ok=True)
    enc, product = json.load(open(os.path.join(d, "enclosure.json"))), interior.product_from_enclosure(d)
    brief = json.load(open(os.path.join(d, "brief.json")))
    parts = {p["id"].replace("shell-", "").replace("shell", "whole"): trimesh.load(p["shape"], force="mesh") for p in product["parts"]}
    parts = {k: v for k, v in parts.items() if halves is None or k in halves}
    ext = interior._mesh_of(product["exterior"], d)
    cut, seam = (enc.get("split") or {}).get("cut"), None
    if cut and cut.get("kind") == "plane" and len(cut["normal"]) == 2:
        ax, s = "xyz".index(cut["normal"][1]), 1.0 if cut["normal"][0] == "+" else -1.0
        seam = ax, float(cut["at"]), {h: np.eye(3)[ax] * s * (1 if h == "base" else -1) for h in parts}
    todo = cameras(ext, seam)
    print(draw(todo, parts, out))
    from PIL import Image
    for s in todo:
        if s["trim"] is None and not s["id"].startswith("rim"):
            m = trimesh.util.concatenate([v for k, v in parts.items() if s["parts"] is None or k in s["parts"]])
            eye, target, up = s["camera"]
            z = zebra_image(m, Camera(position=eye, look_at=target, up=up, fov=40, width=900, height=700), smooth=0)
            Image.fromarray(z).save(os.path.join(out, "zebra-" + s["id"].replace(" ", "-") + ".png"))
    study = json.load(open(os.path.join(d, min((f for f in os.listdir(d) if f.endswith(".study.json")), key=len))))
    rows = {}
    skin = brief.get("skin", 1.0)
    for o in _openings(study, d, ext, product, brief):
        if o["tool"] is not None and o["for"]:
            rows[o["id"]] = ends(list(parts.values()), o["tool"], o["inward"], o["at"], float(skin["thickness"] if isinstance(skin, dict) else skin))
            print(o["id"], "for", o["for"], "at", round(o["at"], 2))
            for r in rows[o["id"]]:
                print("  ", r)
    json.dump(rows, open(os.path.join(out, "ends.json"), "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[a.index("--halves") + 1].split(",") if "--halves" in a else None)
