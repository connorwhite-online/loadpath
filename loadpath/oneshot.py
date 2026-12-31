"""One product picture and a list of real components to a finished product, and an honest account of it.

    from loadpath.oneshot import oneshot
    report = oneshot("brief.json", "out/", quick=True)

The brief is an enclosure brief (docs/ENCLOSURE.md) with a picture where the exterior goes:

    {"name": "puck", "picture": "render.png", "scale": {"size": 84}, "view": [30, -55],
     "marks": [{"id": "usb-port", "corners": [[443, 708], [602, 771], [604, 842], [446, 780]]}],
     "components": [...], "loads": {...}, "material": "pa12", "process": "sls", "skin": 1.6, "split": {}}

`marks` are the openings, four corners each in the picture's pixels, clockwise or not: what an agent that can see points at (loadpath
has no vision model). `round` is the corner radius as a share of the short side (1 for a slot). `view` is optional. The rest is
passed on as it stands.

What happens: the picture becomes a surfaced exterior (`oneview`), each mark becomes an opening through the skin, `loadpath enclosure`
places the parts, picks the closure and designs the inside, and the graders that already exist read the result. Nothing is
corrected by hand on the way: `corrections` in the brief lists what a person had to change after the first try, and is counted.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np

__all__ = ["oneshot", "exterior_from_picture"]

OWN = ("picture", "scale", "marks", "view", "corrections", "truth", "mask")


def _prism(patch, skin, half_extent, round_=0.0):
    """The cutter of a marked opening: its rectangle, corners rounded, from outside the body to just through the skin."""
    import trimesh
    from shapely.geometry import box

    ax = "xyz".index(patch["face"][1])
    side = 1 if patch["face"][0] == "+" else -1
    a, b = patch["size"]
    r = round_ * min(a, b) / 2 * 0.999
    shape = box(-a / 2 + r, -b / 2 + r, a / 2 - r, b / 2 - r).buffer(r, quad_segs=12) if r > 0 else box(-a / 2, -b / 2, a / 2, b / 2)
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


def exterior_from_picture(brief, base, out):
    """Writes exterior.step, exterior.stl (openings cut) and one STL per opening. Returns (fit, openings, report)."""
    import manifold3d as m3
    import trimesh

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
    fit = fit_picture(image, scale=brief["scale"], mask=mask, skip=skip, view=brief.get("view"))
    body = fit.slab.faired().mesh(32)
    skin = brief.get("skin", 1.6)
    solid = lambda t: m3.Manifold(m3.Mesh(np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint32)))
    whole, openings, found = solid(body), [], []
    for m in marks:
        p = fit.patch(m["corners"])
        ax = "xyz".index(p["face"][1])
        snapped = []
        for k in range(2):                                       # the middle of a symmetric face, when the mark cannot tell it from there
            if k != ax and abs(p["centre"][k]) <= 2 * p["sigma"]:
                p["centre"][k], _ = 0.0, snapped.append("xy"[k])
        tool = _prism(p, skin, None, m.get("round", 0.0))
        whole = whole - solid(tool)
        tool.export(os.path.join(out, m["id"] + ".stl"))
        openings.append({"id": m["id"], "shape": m["id"] + ".stl", "inward": ("-" if p["face"][0] == "+" else "+") + p["face"][1]})
        found.append({"id": m["id"], **p, "centredOn": snapped})
    r = whole.to_mesh()
    trimesh.Trimesh(r.vert_properties[:, :3], r.tri_verts).export(os.path.join(out, "exterior.stl"))
    body.export(os.path.join(out, "body.stl"))
    fit.write_step(os.path.join(out, "exterior.step"))
    return fit, openings, {**fit.report(), "openings": found}


def _json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def oneshot(brief_path, out, quick=False, run=True, log=print):
    base = os.path.dirname(os.path.abspath(brief_path))
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    brief, t0, clock = _json(brief_path), time.time(), {}
    fit, openings, ext = exterior_from_picture(brief, base, out)
    clock["exterior"] = time.time() - t0
    log(f"exterior {np.round(ext['sizeMm'], 1).tolist()} mm in {clock['exterior']:.0f} s")
    with open(os.path.join(out, "exterior.json"), "w") as fh:
        json.dump(ext, fh, indent=1, default=float)
    inner = {k: v for k, v in brief.items() if k not in OWN}
    inner.update(exterior="exterior.stl", openings=openings + inner.get("openings", []))
    for c in inner["components"]:
        if isinstance(c.get("shape"), str):
            c["shape"] = os.path.join(base, c["shape"])
    path = os.path.join(out, brief["name"] + ".brief.json")
    with open(path, "w") as fh:
        json.dump(inner, fh, indent=1)
    if run:
        t = time.time()
        cmd = [sys.executable, "-m", "loadpath", "enclosure", path, "--out", os.path.join(out, "product"), "--run"] + (["--quick"] if quick else [])
        with open(os.path.join(out, "enclosure.log"), "w") as fh:
            code = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
        clock["interior"] = time.time() - t
        log(f"enclosure exit {code} in {clock['interior']:.0f} s")
    return fit, ext, clock
