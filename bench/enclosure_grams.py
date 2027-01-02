"""
Where the plastic of an enclosure's half goes, by what it is there for (#234).

    python bench/enclosure_grams.py size  HALF.study.json --out DIR       # size it (skinribs) and keep the solid
    python bench/enclosure_grams.py split HALF.study.json DIR [--stress]  # grams by function; margins on tetrahedra
    python bench/enclosure_grams.py maker OUTSIDE.stl PART.stl ... --density 1.27 --wall 1.2   # the maker's own parts

`split` reads a delivered solid (skinribs.write's STL and report) on a grid of a sixth of its wall and gives every cell
one function, the first that claims it:

- wall     within the wall's thickness of the outside (the report's `wall`);
- lip, closure (snap hooks, ledges, bars), screws, socket (the faces and ring that hold a port), mounts: the shapes the
  study draws, by id, where they stand clear of the wall;
- ribs     within a rib's width of one of the design's planes, up to the height the loads asked for;
- webs     the same planes above that, up to the web that carries a mount;
- filler   the rest: root fillets, a slot joined up, what is solid because nothing could get it out.

The grams of a function are its share of the cells times the solid's own mass, so they add up to it exactly.

With `--stress` the solid is read once more on tetrahedra (crosscheck, as skinribs confirms it) and each function gets the
case that works it hardest (a hard floor's push where the shell is stiff, as in the design), the stress there over what the goal allows (1 = at the limit), and `idle`: the share of its
plastic no load case takes past a tenth of that. What the strength check leaves out beside a load or a support is left out. Vertices are given the function of the cell they lie in.

`maker` has no study to read, so its parts are held to our wall: what lies within `--wall` of the same outside, and what
lies deeper (a thicker wall, a lip, ribs, posts), piece by piece with its place, for a person to name. `thickness` is
the quartiles of the wall as rays read it straight in.

Checked: on a box with a drawn rib and boss the grams come out within 1% of the drawn volumes (tests/test_enclosure_grams.py).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

FUNCTIONS = ("wall", "lip", "closure", "screws", "socket", "mounts", "ribs", "webs", "filler")


def function_of(rid: str) -> str:
    """The function of a shape the study draws, by its id (shells.py, mounts.py and capture.py name them)."""
    if rid == "lip":
        return "lip"
    if rid.startswith("capture-"):
        return "socket"
    if rid.startswith("mount-"):
        return "mounts"
    if rid.startswith(("snap", "bar", "catch", "bead", "groove", "closure")):
        return "closure"
    if any(w in rid for w in ("screw", "boss", "tube", "thread", "seat", "-face", "insert")):
        return "screws"
    return "mounts"


def cells(mesh, step: float):
    """Which cells of a grid of `step` have their middle inside a closed mesh: (corner, bool array)."""
    from PIL import Image, ImageDraw

    from loadpath.shapes import manifold_from_trimesh
    man = manifold_from_trimesh(mesh)
    box = np.array(man.bounding_box())
    lo = box[:3] - step
    n = np.ceil((box[3:] - lo) / step).astype(int) + 1
    full = np.zeros(n, bool)
    up = 4                                          # a polygon's edge is drawn on a finer raster, so no cell is lost to it
    for k in range(n[2]):
        for ring in man.slice(lo[2] + (k + 0.5) * step).to_polygons():
            im = Image.new("1", (int(n[1]) * up, int(n[0]) * up))
            q = (np.asarray(ring) - lo[:2]) / step * up - 0.5
            ImageDraw.Draw(im).polygon([(y, x) for x, y in q], fill=1)
            full[:, :, k] ^= np.asarray(im)[up // 2::up, up // 2::up]
    return lo, full


def _planes(report: dict) -> list:
    """The design's planes: {axis, at, height the loads asked for (None: sized freely), holds: it stands taller to carry a mount}."""
    h = report["ribHeight"]
    return [{"axis": int(a), "at": float(c), "height": h, "holds": h is not None and float(z) > h + 0.05}
            for a, c, z in report["ribPlanes"]]


def classify(study, report: dict, P, step: float = 0.0):
    """The function (an index in FUNCTIONS) of each point P of a delivered solid. `step`: the size of the cells P are the middles of."""
    from loadpath.shapes import shape_from_spec
    raw = study.raw["skin"] if isinstance(study.raw.get("skin"), dict) else {}
    ext = shape_from_spec(raw["of"], study.base_dir) if raw.get("of") else study.design_space[0]
    out = np.full(len(P), FUNCTIONS.index("filler"), np.int8)
    left = np.ones(len(P), bool)
    depth = np.concatenate([-np.asarray(ext.sdf(P[i:i + 200000])) for i in range(0, len(P), 200000)])

    def claim(what, on):
        out[left & on] = FUNCTIONS.index(what)
        left[on] = False
    claim("wall", depth < report["wall"] + 0.02)
    drawn = sorted((r for r in study.preserve if r.id != "skin"), key=lambda r: FUNCTIONS.index(function_of(r.id)))
    for r in drawn:
        lo, hi = (np.asarray(v, float) for v in r.shape.bounds())
        q = np.nonzero(left & np.all((P > lo - 0.02) & (P < hi + 0.02), 1))[0]
        if len(q):
            on = np.zeros(len(P), bool)
            on[q] = np.asarray(r.shape.sdf(P[q])) < 0.02
            claim(function_of(r.id), on)
    b = report["ribWidth"]
    for q in _planes(report):
        a, c, h = int(q["axis"]), float(q["at"]), q["height"]
        near = left & (np.abs(P[:, a] - c) < 0.5 * b + 0.03)
        if h:
            claim("ribs", near & (depth < report["wall"] + h + 0.1))
        if q["holds"]:
            claim("webs", near)
        elif h is None:
            claim("ribs", near)
    # (the wall's own last layer: a cell is in the solid by its middle, which may lie up to half a cell past the wall's face.
    # Left to the filler, it made an eighth of a cover that has no rib)
    claim("wall", depth < report["wall"] + 0.5 * step + 0.02)
    return out, depth


def size(study_path: str, out: str, design: str = "baseline", rounds: int = 5) -> dict:
    """`skinribs.write`; its report says where the ribs stand (`ribPlanes`)."""
    from loadpath.skinribs import write
    return write(study_path, out, design, rounds=rounds, on_progress=lambda e: print(
        {k: round(v, 3) if isinstance(v, float) else v for k, v in e.items()}, file=sys.stderr, flush=True))


def landed(study, report: dict):
    """The study with a hard floor's push where the shell is stiff behind the face, as `skinribs` confirms a design: spread
    evenly it bends a cover's middle as nothing does (near-DAP's read 0.51 so and 1.57 as it was designed)."""
    from loadpath import skinribs
    make, w = skinribs.making(study), report["wall"]
    it = skinribs.Interior(study, make["wall"], make["width"], cell=2.0 * make["wall"], pull=make["pull"], side=make["side"],
                           draft=make["draft"], apart=make["apart"], exit=make["exit"], cutter=make["cutter"])
    it.prepare([(int(a), float(c)) for a, c, _ in report["ribPlanes"]])
    r = it.read(w, [np.full(b["n"], float(report["ribHeight"] or 0.0)) for b in it.bases], it.bases, grads=False)
    return it.landed(r["floor"])


def stresses(study, mesh, size: float):
    """The averaged stress over what the goal allows, per case, at every vertex of the tetrahedra crosscheck reads, and
    which of them count: (points, volume share, {case: values}, counted, crosscheck's own result)."""
    from loadpath import crosscheck as cc
    from loadpath.verify import STRESS_ALLOWANCE
    kept = {}
    real = cc._read_stress

    def listen(nodes, conn, us, E, el, n, *a, **k):
        r = real(nodes, conn, us, E, el, n, *a, **k)
        kept.update(pts=np.asarray(nodes[:n]), tets=np.asarray(conn)[:, :4], res=[(x[1], x[2] if len(x) > 2 else None) for x in r])
        return r
    band = cc._band_section

    def read(nodes, conn, n, inside, *a, **k):
        # what the check leaves out of its peaks: beside a load or a support, where no section could be read either
        r = band(nodes, conn, n, inside, *a, **k)
        kept["counted"] = ~np.isin(np.arange(n), inside) | np.asarray(r.has)
        return r
    cc._read_stress, cc._band_section = listen, read
    try:
        r = cc.crosscheck(study, mesh, size=size)
    finally:
        cc._read_stress, cc._band_section = real, band
    pts, tets = kept["pts"], kept["tets"]
    v = np.abs(np.linalg.det(pts[tets[:, 1:]] - pts[tets[:, :1]])) / 6.0
    vol = np.bincount(tets.ravel(), weights=np.repeat(v / 4.0, 4), minlength=len(pts))
    limit = study.material.strength / (study.goal.safety_factor * STRESS_ALLOWANCE)
    names = [c.name for c in study.load_cases]
    inter = float(study.process.interlayer) if study.process is not None and study.process.build not in (None, "auto") else 1.0
    use = {}
    for nm, (vm, sn) in zip(names, kept["res"]):
        u = np.asarray(vm) / limit
        if sn is not None and inter < 1.0:
            u = np.maximum(u, np.maximum(np.asarray(sn), 0.0) / (inter * limit))
        use[nm] = u
    return pts, vol, use, kept["counted"], r


def split(study_path: str, folder: str, stress: bool = False, step: float | None = None) -> dict:
    """Grams (and with `stress` the margins) by function of one delivered half."""
    import trimesh

    from loadpath.spec import study_from_dict
    raw = json.load(open(study_path))
    study = study_from_dict(raw, base_dir=os.path.dirname(os.path.abspath(study_path)))
    rp = next(p for n in ("report.json", "conventional.json", "structure.json") if os.path.exists(p := os.path.join(folder, n)))
    report = json.load(open(rp))
    mesh = trimesh.load(os.path.join(folder, report["stl"]), force="mesh")
    mass = float(mesh.volume) * study.material.density * 1e-3
    s = step or report["wall"] / 6.0
    lo, full = cells(mesh, s)
    P = lo + (np.argwhere(full) + 0.5) * s
    of, _ = classify(study, report, P, s)
    share = np.bincount(of, minlength=len(FUNCTIONS)) / len(of)
    rows = {f: {"g": round(float(share[i] * mass), 3), "share": round(float(share[i]), 4)} for i, f in enumerate(FUNCTIONS) if share[i] > 0}
    out = {"study": raw.get("name"), "mass": round(mass, 3), "wall": report["wall"], "least": report["atLeastWall"], "wallFrom": report["wallFrom"],
           "ribWidth": report["ribWidth"], "ribHeight": report["ribHeight"], "safetyFactor": report["safetyFactor"],
           "cells": round(len(P) * s ** 3 / float(mesh.volume), 4), "functions": rows}
    if stress:
        pts, vol, use, counted, r = stresses(landed(study, report), mesh, 0.75 * min(report["wall"], report["ribWidth"]))
        of, _ = classify(study, report, pts, s)
        names, U = list(use), np.stack(list(use.values()))
        top = U.max(0)
        out["read"] = {"safetyFactor": round(study.goal.safety_factor / float(max(u[counted].max() for u in U)), 3), "elements": r["elements"]}
        for i, f in enumerate(FUNCTIONS):
            q = np.nonzero((of == i) & counted)[0]
            if f not in rows or not len(q):
                continue
            c, k = np.unravel_index(int(U[:, q].argmax()), (len(names), len(q)))
            on = of == i
            rows[f].update(case=names[c], used=round(float(U[c, q[k]]), 3), at=np.round(pts[q[k]], 1).tolist(),
                           idle=round(float(vol[on & (top < 0.1)].sum() / vol[on].sum()), 3))
    return out


def maker(exterior: str, parts: list, density: float, wall: float, step: float = 0.2) -> dict:
    """The maker's own parts against the same outside: what they spend within `wall` mm of it and what lies deeper."""
    import trimesh
    from scipy.ndimage import center_of_mass, find_objects, label

    from loadpath.shapes import shape_from_spec
    ext = shape_from_spec({"type": "mesh", "path": os.path.abspath(exterior)}, None)
    ext_mesh, rows = trimesh.load(exterior, force="mesh"), []
    for path in parts:
        m = trimesh.load(path, force="mesh")
        mass = float(m.volume) * density * 1e-3
        # thickness straight in from the outside: the middle half of what rays say
        p, f = trimesh.sample.sample_surface(ext_mesh, 4000, seed=1)
        n = -ext_mesh.face_normals[f]
        on = m.contains(p + 0.05 * n)
        p, n = p[on], n[on]
        ray, thick = [], None                              # (a frame inside the others has no outside)
        if len(p):
            hit, ray, _ = m.ray.intersects_location(p + 0.05 * n, n, multiple_hits=False)
            thick = np.round(np.percentile(np.linalg.norm(hit - p[ray], axis=1), [25, 50, 75]), 2).tolist()
        lo, full = cells(m, step)
        ix = np.argwhere(full)
        P = lo + (ix + 0.5) * step
        d = np.concatenate([-np.asarray(ext.sdf(P[i:i + 200000])) for i in range(0, len(P), 200000)])
        inner = d >= wall
        rest = np.zeros(full.shape, bool)
        rest[tuple(ix[inner].T)] = True
        lab, count = label(rest)
        g_cell = mass / len(P)
        sizes = np.bincount(lab.ravel(), minlength=count + 1)
        pieces = []
        for i in np.argsort(-sizes[1:])[:14] + 1:
            if sizes[i] * g_cell < 0.005:
                break
            sl = find_objects((lab == i).astype(int))[0]
            pieces.append({"g": round(float(sizes[i] * g_cell), 3),
                           "at": np.round(lo + (np.array(center_of_mass(lab == i)) + 0.5) * step, 1).tolist(),
                           "size": [round((q.stop - q.start) * step, 1) for q in sl]})
        rows.append({"part": os.path.basename(path), "mass": round(mass, 3), "thickness": thick, "behind": len(ray) / 4000.0,
                     "wall": round(float((~inner).sum() * g_cell), 3), "standing": round(float(inner.sum() * g_cell), 3), "pieces": pieces})
    return {"parts": rows, "mass": round(sum(r["mass"] for r in rows), 3)}


def table(r: dict) -> str:
    """One half as text."""
    head = (f"{r['study']}: {r['mass']:.2f} g, wall {r['wall']:.2f} mm" + (f" ({r['wallFrom']})" if r["least"] else " (a load)")
            + f", safety factor {r['safetyFactor']:.2f}")
    rows = [f"  {f:8s} {v['g']:6.2f} g {100 * v['share']:5.1f}%" + (f"   {v['used']:.2f} of its limit in {v['case']} at {v['at']}, idle {100 * v['idle']:.0f}%"
                                                                    if "used" in v else "") for f, v in r["functions"].items()]
    return "\n".join([head] + rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python bench/enclosure_grams.py")
    sub = ap.add_subparsers(dest="do", required=True)
    a = sub.add_parser("size")
    a.add_argument("study")
    a.add_argument("--out", required=True)
    a.add_argument("--design", default="baseline")
    a.add_argument("--rounds", type=int, default=5, help="1: the first solid, whether it holds or not")
    a = sub.add_parser("split")
    a.add_argument("study")
    a.add_argument("folder")
    a.add_argument("--stress", action="store_true")
    a.add_argument("--json")
    a = sub.add_parser("maker")
    a.add_argument("exterior")
    a.add_argument("parts", nargs="+")
    a.add_argument("--density", type=float, required=True, help="g/cm^3")
    a.add_argument("--wall", type=float, required=True, help="mm of our wall")
    o = ap.parse_args(argv)
    if o.do == "size":
        r = size(o.study, o.out, o.design, o.rounds)
        print(f"{r['mass']:.2f} g, wall {r['wall']:.2f}, safety factor {r['safetyFactor']:.2f}")
    elif o.do == "split":
        r = split(o.study, o.folder, o.stress)
        print(table(r))
        if o.json:
            json.dump(r, open(o.json, "w"), indent=1)
    else:
        print(json.dumps(maker(o.exterior, o.parts, o.density, o.wall), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
