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

__all__ = ["oneshot", "exterior_from_picture", "score"]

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
    V, F, seen, sd = fit.skin()
    np.savez(os.path.join(out, "skin.npz"), V=V, F=F, seen=seen, sd=sd)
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
    if inner.get("split") == {}:                                 # `enclosure` reads an empty split as none
        inner["split"] = {"normal": "auto"}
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


def score(out, brief, clock=None, base="."):
    """The scorecard, `score.json`: one row per question, each answered by the grader that already answers it.

    A row passes, fails or is `missing` (nothing was delivered to read), and `finished` needs all of them. Limits: the
    picture's are `reference`'s own (85% of the outline on an edge, silhouettes 95% alike); a Class A grade; no safety factor under the
    goal; `loadpath interior` without a failure; every half formed by its process; the halves joined."""
    import trimesh

    from . import classa, reference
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
    q = classa.check(read_step(os.path.join(out, "exterior.step")))
    rows["surface"] = {"ok": q["class"] in ("A", "A+") and q["counts"]["openEdges"] == 0, "value": f"class {q['class']}, {q['counts']['faces']} faces"}
    n = len(brief["components"])
    at = ((enc.get("placement") or {}).get("components") or {})
    placed = [k for k, c in at.items() if c.get("placed", True)]
    rows["placed"] = {"ok": bool(placed) and len(placed) >= n, "value": f"{len(placed)} of {n} parts placed"}
    ret = chk.get("retention") or {}
    rows["held"] = {"ok": bool(ret.get("ok")), "value": ret.get("error") or ("not read" if "ok" not in ret else "every part and half" if ret["ok"] else "loose: " + ", ".join(map(str, ret.get("failed") or [])))}
    cut = enc.get("split") or {}
    many = lambda v: v.get("count", 0) if isinstance(v, dict) else len(v or [])                 # noqa: E731
    joints = {k: many(cut.get(k)) for k in ("snaps", "screws", "posts") if many(cut.get(k))}
    inside = _json(os.path.join(prod, "interior.json")) or {}
    # joints that no motion can bring together close nothing
    stuck = [r["subject"] for m in inside.get("measures", []) if m["id"] == "assembly" for r in m["rows"] if r["verdict"] == "fail"]
    rows["closure"] = {"ok": any(joints.values()) and not any(str(k).startswith("shell-") for k in stuck),
                       "value": (", ".join(f"{v} {k}" for k, v in joints.items()) or "nothing joins the halves")
                       + (f"; no way found to assemble {', '.join(map(str, stuck))}" if stuck else "")}
    goal = (brief.get("goal") or {}).get("safetyFactor", 1.0)
    sf = {k: (h.get("verify") or {}).get("safetyFactor") for k, h in halves.items()}
    rows["strength"] = {"ok": bool(sf) and all(v is not None and v >= 0.98 * goal for v in sf.values()),
                        "value": ", ".join(f"{k} {v:.2f}" if v is not None else f"{k} not read" for k, v in sf.items()) or "not read", "goal": goal}
    rows["interior"] = {"ok": bool(inside.get("ok")), "value": f"{inside.get('passed', 0)} of {inside.get('judged', 0)}",
                        "fails": [f"{m['id']}: {r['subject']}: {r.get('why', '')}" for m in inside.get("measures", []) for r in m["rows"] if r["verdict"] == "fail"]}
    making = {}
    for k, p in stl.items():
        from .processcheck import check_process
        try:
            c = check_process(trimesh.load(p, force="mesh"), brief["process"], material=brief["material"])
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
