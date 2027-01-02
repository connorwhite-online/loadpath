"""One render in, finished product out, on real products: `python -m loadpath.evals.oneshot NAME OUT`.

The products are those of `loadpath.evals.interiors`: openly licensed designs whose maker published the housing and the exact
components. The maker's own housing, with the parts that show, is rendered once from a three-quarter view. The brief then holds only
what a designer would hand over: that picture, one known length, the corners of each opening the picture shows, the components
and the loads. `loadpath.oneshot` does the rest, and is scored against the maker's outside, which it never sees.

What is taken away from the interior brief, on purpose:

- the exterior, and where the maker put anything (`place: given`): nothing in a picture gives those. Which part shows in which opening
  is kept (`alignTo`): a designer knows the button from the glass;
- an opening the picture does not show, and with it the wish to line a part up there. It is listed in `unseen` and counts against the
  result: a product whose port is on the far side is not finished, however good the rest is.

The corners are the true ones, seen through the render's camera; a person pointing at them would be a few px off.
Held out, never tuned on: `python -m loadpath.evals.heldout.oneshot`.
"""
from __future__ import annotations

import importlib
import json
import os

import numpy as np

from .. import interiors

PRODUCTS = interiors.PRODUCTS + ("puck",)            # the puck is our own drawing: puck.py
VIEW = {"tinywatch": (38, -60), "multisensor": (30, -58), "omi": (35, -60)}              # (elevation, azimuth), chosen once so that a port or a lens shows
SEAM = {"omi": 6.0}                                  # mm up, the middle of the maker's 1 mm groove (lower cup ends at 5.5, upper starts at 6.5)
SIZE, FOV = (1200, 900), 20.0
TURN = np.array([[0.0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])                # a quarter turn, x to y


def _turned(name):
    """An axis name ("-y", "z") after the quarter turn."""
    sign, ax = name[:-1], name[-1]
    if ax == "x":
        return sign + "y"
    return {"": "", "+": "-", "-": "+"}[sign] + "x" if ax == "y" else name


def _camera(lo, hi, view):
    """(eye, target, up) that holds the box, and the function from points to pixels."""
    el, az = np.radians(view)
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    r = np.array([-np.sin(az), np.cos(az), 0.0])
    u = np.cross(d, r)
    mid, t, (W, H) = (lo + hi) / 2, np.tan(np.radians(FOV / 2)), SIZE
    P = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) - mid
    dist = max(np.max(1.1 * np.abs(P @ r) * H / W / t + P @ d), np.max(1.1 * np.abs(P @ u) / t + P @ d))

    def px(X):
        X = np.asarray(X, float) - mid
        z = (dist - X @ d) * t
        return np.column_stack([W / 2 + H / 2 * (X @ r) / z, H / 2 - H / 2 * (X @ u) / z])

    return (mid + dist * d, mid, u), d, px


def _plug(end, T):
    """A cable's end, {at, direction}, turned with the part it is on."""
    way = end.get("direction")
    if "at" in end:
        end["at"] = (T[:3, :3] @ end["at"]).round(4).tolist()
    if isinstance(way, str):
        end["direction"] = _turned(way)
    elif way is not None:
        end["direction"] = (T[:3, :3] @ way).round(6).tolist()


def _mouth(cutter, face, box):
    """Four corners of an opening on the outside, and how round it is (`marks.round`)."""
    ax, side = "xyz".index(face[1]), face[0] == "+"
    at = box[int(side)][ax]
    flat = [k for k in range(3) if k != ax]
    n = np.eye(3)[ax]
    lo, hi = cutter.bounds
    s = cutter.section(n, [0, 0, 0] + n * np.clip(at - (0.05 if side else -0.05), lo[ax] + 1e-3, hi[ax] - 1e-3))
    P = np.asarray(s.vertices)[:, flat]
    a, b = np.ptp(P, 0)
    from scipy.spatial import ConvexHull
    r = np.sqrt(max(a * b - ConvexHull(P).volume, 0) / (4 - np.pi))
    X = np.empty((4, 3))
    (x0, y0), (x1, y1) = P.min(0), P.max(0)
    X[:, ax], X[:, flat] = at, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    return X, float(np.clip(2 * r / min(a, b), 0, 1))


def _shows(box, mouths, outside):
    """The opening a part is seen in, and how far short of the outside it stops (negative: it stands out). A designer knows which part
    is the button and that the glass sits flush; where they are is left for loadpath to work out."""
    for k, (o, m) in mouths.items():
        ax, up = "xyz".index(o["inward"][1]), o["inward"][0] == "-"
        flat = [a for a in range(3) if a != ax]
        mid = m.bounds.mean(0)[flat]
        gap = float(outside[1][ax] - box[1][ax] if up else box[0][ax] - outside[0][ax])
        if gap < np.ptp(m.bounds[:, ax]) and (box[0][flat] < mid).all() and (mid < box[1][flat]).all():
            return {"opening": k, "face": ("+" if up else "-") + o["inward"][1], "recess": round(gap, 2)}


def _inset(part, outside) -> float:
    """How far below the outside a part's nearest point lies, mm."""
    import igl
    P = np.vstack([part.vertices, part.triangles_center])
    return float(-igl.signed_distance(P, outside.vertices, outside.faces.astype(int))[0].max())


def write(name: str, out: str, build=None, view=None, dims=False) -> str:
    """Write the picture, the components and the brief of `name` into `out`; returns the brief's path. `dims`: give the overall width and height too."""
    import trimesh

    from ...fastrender import render

    src = os.path.join(out, "maker")
    with open(interiors.write(name, src, build=build)) as fh:
        b = json.load(fh)
    with open(os.path.join(src, "original", "product.json")) as fh:
        product = json.load(fh)
    load = lambda p: trimesh.load(p, force="mesh")
    truth = load(os.path.join(src, b["exterior"]))
    quarter = truth.extents[1] > 1.01 * truth.extents[0]                 # a picture's product is read with its length along x
    T = TURN if quarter else np.eye(4)
    name_of = _turned if quarter else (lambda n: n)
    truth.apply_transform(T)
    truth.export(os.path.join(out, "truth.stl"))
    shown = []
    for p, colour in [(p, (.42, .50, .56)) for p in product["parts"]] + [(p, (.08, .08, .09)) for p in product["components"]]:
        shown.append((load(os.path.join(src, "original", p["shape"])).apply_transform(T), colour))
    whole = np.array([m.bounds for m, _ in shown])
    el, az = view or VIEW.get(name, (32, -58))
    camera, d, px = _camera(whole[:, 0].min(0), whole[:, 1].max(0), (el, az + 90 * quarter))
    render(shown, os.path.join(out, "render.png"), size=SIZE, fov=FOV, camera=camera, background=(.93, .93, .92))

    marks, unseen = [], []
    openings = b.pop("openings")
    for o in openings:
        inward = name_of(o["inward"])
        face = ("-" if inward[0] == "+" else "+") + inward[1]
        n = np.eye(3)["xyz".index(face[1])] * (1 if face[0] == "+" else -1)
        if n @ d < 0.2:                                                  # more than about 78 degrees off the view: a sliver
            X, r = _mouth(load(os.path.join(src, o["shape"])).apply_transform(T), face, truth.bounds)      # told: no picture has it
            flat = [k for k in range(3) if k != "xyz".index(face[1])]
            unseen.append({"id": o["id"], "face": face, "size": np.ptp(X, 0)[flat].round(2).tolist(),
                           "at": (X.mean(0) - truth.bounds.mean(0))[flat].round(2).tolist(), "round": round(r, 2)})
            continue
        X, r = _mouth(load(os.path.join(src, o["shape"])).apply_transform(T), face, truth.bounds)
        marks.append({"id": o["id"], "face": face, "corners": px(X).round(1).tolist(), "round": round(r, 2)})
        if load(os.path.join(src, o["shape"])).body_count > 1:           # a grille: the person marks its area, the picture has the slots
            marks[-1]["holes"] = True
    for u in unseen:                                                     # "the same grille on the other side", as a person would say it
        over = [m["id"] for m in marks if m.get("holes") and m["face"] == ("-" if u["face"][0] == "+" else "+") + u["face"][1]]
        if over and load(os.path.join(src, next(o["shape"] for o in openings if o["id"] == u["id"]))).body_count > 1:
            u["like"] = over[0]
    mouths = {o["id"]: (o, load(os.path.join(src, o["shape"]))) for o in openings}
    outside = load(os.path.join(src, b["exterior"])).bounds
    from ...shapes import manifold_from_trimesh
    solid = {c["id"]: manifold_from_trimesh(load(os.path.join(src, c["shape"]))) for c in b["components"] if isinstance(c.get("shape"), str)}
    heavy = {c["id"]: c.get("mass", 0.0) for c in b["components"]}
    far, given = [], [c for c in b["components"] if c.get("place") == "given" and isinstance(c.get("shape"), str)]
    for c in b["components"]:
        # a gap the maker drew closer than the brief's own or loadpath's is told, not
        # guessed, to the lighter of the two: the pendant's motor stands in its board's notch with 0.04 mm
        if c["id"] in solid and (c.get("place") == "given" or "margin" in c):
            near = min((solid[c["id"]].min_gap(m, 1.0) for k, m in solid.items() if k != c["id"] and (heavy[k], k) > (heavy[c["id"]], c["id"])), default=1.0)
            # (two that touch in the maker's CAD, the charger's contacts on the cell, are told as 0.01)
            if (0.01 if c.get("installedOn") else 0.0) <= near < c.get("margin", 0.1):
                c["margin"] = max(np.floor(near * 100) / 100, 0.01)
        c.pop("external", None)
        if c.pop("place", None) == "given" and "alignTo" not in c:
            to = _shows(load(os.path.join(src, c["shape"])).bounds, mouths, outside)
            first = to and not any(q is not c and (r := _shows(load(os.path.join(src, q["shape"])).bounds, {to["opening"]: mouths[to["opening"]]}, outside))
                                   and r["recess"] < to["recess"] for q in given)
            if to and not first:                                         # behind another: the pendant's board over its light looks through that hole,
                c.setdefault("through", []).append(to["opening"])        # and its own face has no place in it
            elif to:
                c["alignTo"] = to
            elif c.get("held") == "glue":
                far.append(c)
        if not c.get("installedOn"):
            c["place"] = "auto"                                          # without it a part stays where its CAD has it, which is the maker's place
        if isinstance(c.get("shape"), str):
            m = load(os.path.join(src, c["shape"])).apply_transform(T)
            c["shape"] = f"{c['id']}.stl"
            m.export(os.path.join(out, c["shape"]))
        if quarter and c.get("size"):
            c["size"] = [c["size"][k] for k in (1, 0, 2)]
        for k in ("against", "insertFrom"):
            if isinstance(c.get(k), str):
                c[k] = name_of(c[k])
        for end in c.get("ports", []) if quarter else []:
            _plug(end, T)
        to = c.get("alignTo")
        if to:
            to["face"] = name_of(to["face"])
    shows = [c for c in b["components"] if c.get("alignTo") and c.get("held") == "glue" and not c.get("installedOn")]
    if shows and far:                                                    # glued parts that meet something outside with the one that shows
        whole = lambda cs: np.mean([solid[c["id"]].bounding_box() for c in cs], 0).reshape(2, 3).mean(0)
        to_ = min(shows, key=lambda c: np.linalg.norm(whole([c]) - whole(far)))      # (the pendant's charger magnets round its contacts, not its light)
        for c in far:                                                    # their pattern is the charger's, so it is told, not placed
            c["installedOn"] = to_["id"]
            c.pop("place", None)
        to_wall = min(_inset(load(os.path.join(src, f"{c['id']}.stl")), load(os.path.join(src, "exterior.stl"))) for c in far) - b["skin"]
        if 0.01 <= to_wall < to_.get("margin", 0.18):                    # and so is the gap they leave to the wall, where it is the closer one
            to_["margin"] = np.floor(to_wall * 100) / 100
    drop = b["loads"].get("drop")
    if drop:
        drop["faces"] = [name_of(f) for f in drop["faces"]]
    b.pop("exterior")
    b.pop("split", None)
    b.update(picture="render.png", scale={"size": round(float(max(truth.extents[:2])), 2)}, marks=marks, unseen=unseen, truth="truth.stl", split={})
    if name in SEAM:                                                     # what of the ring at that level faces the camera
        z = truth.bounds[0][2] + SEAM[name]
        ring = np.vstack(truth.convex_hull.section([0, 0, 1], [0, 0, z]).discrete)
        out_ = (ring - truth.bounds.mean(0))[:, :2]
        near = ring[out_ @ d[:2] / np.linalg.norm(d[:2]) > 0.5 * np.linalg.norm(out_, axis=1)]
        b["seam"] = px(near[:: max(1, len(near) // 9)]).round(1).tolist()
    if dims:
        b["scale"].update(width=round(float(min(truth.extents[:2])), 2), height=round(float(truth.extents[2]), 2))
    path = os.path.join(out, name + ".oneshot.json")
    with open(path, "w") as fh:
        json.dump(b, fh, indent=1)
    return path


def main(argv, products=PRODUCTS, package="loadpath.evals.interiors", me="loadpath.evals.oneshot"):
    import argparse

    from ...oneshot import oneshot

    ap = argparse.ArgumentParser(prog=f"python -m {me}", description="One render to a finished product, scored against the maker's.")
    ap.add_argument("name", choices=products)
    ap.add_argument("out")
    ap.add_argument("--exterior", action="store_true", help="stop once the outside is read (about 2 minutes)")
    ap.add_argument("--dims", action="store_true", help="the brief gives the overall width and height as well as the length")
    ap.add_argument("--full", action="store_true", help="the interior at full resolution instead of --quick")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    path = write(a.name, a.out, importlib.import_module(f"{__name__ if a.name == 'puck' else package}.{a.name}").build, dims=a.dims)
    oneshot(path, os.path.join(a.out, "result"), quick=not a.full, run=not a.exterior)
    if not a.exterior:
        from .look import edges, look

        look(path, os.path.join(a.out, "result"), os.path.join(a.out, "result", "look.png"))
        edges(os.path.join(a.out, "result"), os.path.join(a.out, "result", "edges.png"))
