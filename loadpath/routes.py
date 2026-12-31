"""
Two ways of making a part that `explore` cannot get by constraining the optimizer: injection moulding, designed by
moulded.py, and bent sheet, designed by sheetmetal.py. Each has its own drawing, its own search and its own strength
check; this module reads one study for both, says why when a study cannot be made that way, and writes what `explore`
reads: the mass, the least safety factor, the part, and what the part asks of a shop (`costing`).

    python -m loadpath.routes study.json --method moulded --out out/
    python -m loadpath.routes study.json --method sheet --out out/

Moulding. The mould opens along the study's casting draw, or the thinnest axis. A load that pushes on a face makes that
the visible one, with the ribs behind it.

Bent sheet. sheetmetal.py designs from screws: a hole, the face it is bolted against, and what pulls on it. Every bore
the study holds or loads is read as one. The face is found in this order: where a support bears on an end of the bore's
pad, where another body in the way (a keep-out that is not a bore) touches an end, or the one side of the design space
the bore comes out of. A bore that runs through from side to side with none of these is a pin or a bearing seat, which
one thickness of sheet does not hold, and the study is refused. So is a load that acts on no hole. The washer is as wide
as the pad the study keeps round the bore. Every other keep-out is a hole in the sheet where it crosses the mounting
face, or else the box round it stays clear. The part stays inside the design space. `explore.sheet` overrides any of it
(sheetmetal.py's own fields).

Assumed: screws into one keep-out body (a motor) are held square to each other by it; any other screw stands alone,
which errs heavy. A load acts at the hole on the mounting face.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

__all__ = ["RESINS", "SHEETS", "card", "moulding", "sheet", "why_not", "run"]

# what moulding is designed in when the study names no resin of its own: conditioned (humid) datasheet values
RESINS = {
    "pa66-gf30": {"name": "pa66-gf30", "E": 7200, "nu": 0.35, "strength": 130, "density": 1.36,
                  "note": "PA66, 30% glass, conditioned: BASF Ultramid A3WG6 datasheet, 01/2024 (read 2026-12-31)"},
    "abs-mg47": {"name": "abs-mg47", "E": 2370, "nu": 0.35, "strength": 47, "density": 1.04,
                 "note": "ABS, Cycolac MG47 datasheet, yield (read 2026-12-31)"},
}
SHEETS = ("5052-h32", "crs")


def card(material, method):
    """The material as `method` designs in it: a resin's card, or sheetmetal.py's name for a metal. None: not made so."""
    if method == "sheet":
        from .sheetmetal import _NAMES, METALS
        name = str(material if isinstance(material, str) else material.get("name", "")).strip().lower()
        name = _NAMES.get(name, name)
        return name if name in METALS else None
    if isinstance(material, dict):
        return material if _resin(material.get("name", "")) else None
    return RESINS.get(str(material).strip().lower())


def _resin(name):
    """The family the moulding rules know a resin by: 'pa66-gf30' is nylon."""
    from .dfm_process import RESIN_NAMES, RESIN_WALLS
    head = str(name).lower().split("-")[0]
    head = RESIN_NAMES.get(head, head)
    return head if head in RESIN_WALLS else None


def _box(shape, base=None):
    from .shapes import shape_from_spec
    lo, hi = shape_from_spec(shape, base).bounds()
    return np.asarray(lo, float), np.asarray(hi, float)


def _room(study, base=None):
    d = study["designSpace"]
    b = [_box(s, base) for s in (d if isinstance(d, list) else [d])]
    return np.min([q[0] for q in b], axis=0), np.max([q[1] for q in b], axis=0)


# ---- moulding -----------------------------------------------------------------------

def moulding(study, draw=None, base=None):
    """(study as moulded.py reads it, pull). Raises ValueError where a straight-pull mould cannot make the study."""
    from .moulded import brief
    lo, hi = _room(study, base)
    cast = study.get("casting")
    draw = draw or (cast if isinstance(cast, str) else (cast or {}).get("draw")) or "xyz"[int(np.argmin(hi - lo))]
    k = "xyz".index(draw[-1])
    d = study["designSpace"]
    s = {**study, "designSpace": d if isinstance(d, list) else [d], "supports": study.get("supports") or []}
    bores = {q.get("id") for q in study.get("keepOut", ())}
    faces = [q for c in study["loadCases"] for q in c["loads"] if q.get("region") not in bores]
    if faces:
        kept = {q.get("id"): q["shape"] for q in study.get("preserve", ())}
        at = [np.mean(_box(q.get("shape") or kept[q["region"]], base), axis=0)[k] for q in faces]
        ends = {bool(v > (lo[k] + hi[k]) / 2) for v in at}
        if len(ends) > 1:
            raise ValueError("loads push on both faces: a moulded cover has its ribs on one side")
        pull = ("-" if ends.pop() else "+") + "xyz"[k]
    else:
        pull = (draw if len(draw) == 2 else "+" + draw)
    brief(s, pull)
    return s, pull


def _moulded(study, out, opts, base):
    from . import moulded
    s, pull = moulding(study, opts.get("draw"), base)
    resin = _resin(s["material"]["name"])
    row = moulded.mould(s, resin, pull, two=False if int(opts.get("castSides", 2)) == 1 else None, log=_say)
    rep = moulded.write(row, out)
    t, cases = row["tray"], row["check"]["cases"]
    mesh = _stl(os.path.join(out, "part.step"), out)
    n = np.zeros(3)
    n["xyz".index(pull[-1])] = 1.0
    return {"passes": rep["ok"], "mass": rep["grams"], "safetyFactor": round(min(c["safetyFactor"] for c in cases), 3),
            "maxDeflection": round(max(c["deflection"] for c in cases), 4),
            "governedBy": max(row["use"], key=row["use"].get),
            "warnings": [f"{f['rule']}: {f['severity']}" for f in rep["moulding"]["findings"]],
            "costing": {"moulding": {
                "wall": round(max([t.wall] + [(b.od - b.bore) / 2 for b in t.bosses]), 3),
                "projectedCm2": round(_shadow(mesh, n) / 100, 2),
                "envelopeCm3": round(float(np.prod(mesh.extents)) / 1000, 2), "slides": 0}}}


def _shadow(mesh, n):
    """Area the part covers seen along `n`, mm^2: what the mould is held shut against."""
    import trimesh

    from .shapes import manifold_from_trimesh
    m = mesh.copy()
    m.apply_transform(trimesh.geometry.align_vectors(n, [0, 0, 1]))
    return float(manifold_from_trimesh(m).project().area())


# ---- bent sheet ---------------------------------------------------------------------

_LOAD_KEYS = {"region", "force", "moment", "at"}


def _bore(shape):
    """(end, end, radius) of a cylinder."""
    if shape["type"] != "cylinder" or shape.get("rInner"):
        return None
    if "p0" in shape:
        return np.array(shape["p0"], float), np.array(shape["p1"], float), float(shape["r"])
    ax = shape.get("axis", "z")
    a = (np.eye(3)["xyz".index(ax[-1])] if isinstance(ax, str) else np.array(ax, float) / np.linalg.norm(ax))
    c = np.array(shape["center"], float)
    return c - a * shape["length"] / 2, c + a * shape["length"] / 2, float(shape["r"])


def _pads(study, p0, u):
    """The pieces kept round a bore's axis: (from, to) along it and the widest radius."""
    out = []
    for q in study.get("preserve", ()):
        b = _bore({**q["shape"], "rInner": 0}) if q["shape"]["type"] == "cylinder" else None
        if b is None:
            continue
        v = _unit(b[1] - b[0])
        off = b[0] - p0
        if abs(abs(v @ u) - 1) < 1e-6 and np.linalg.norm(off - (off @ u) * u) < 1e-3:
            s = sorted(((b[0] - p0) @ u, (b[1] - p0) @ u))
            out.append((s[0], s[1], b[2]))
    return out


def _unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def _seat(study, name, bore, bodies, base):
    """Where a screw's joint is: (hole centre on the mounting face, normal out of the part, washer or None, the body it
    is bolted to or None). `bodies`: {keep-out id: box}."""
    p0, p1, r = bore
    u = _unit(p1 - p0)
    lo, hi = _room(study, base)
    pads = _pads(study, p0, u)
    ends = [(s, side) for a, b, _ in pads for s, side in ((a, -1.0), (b, 1.0))]
    washer = 2 * max((w for *_, w in pads), default=0) or None
    axis = int(np.argmax(np.abs(u)))
    square = abs(abs(u[axis]) - 1) < 1e-6
    if square:                                                       # a face of the study lies along an axis
        def touches(box, s, side):
            """Does the box lie just past the end `s` of the bore's pad, over the pad?"""
            at = (p0 + s * u)
            out = side * u[axis] > 0
            face = box[0][axis] if out else box[1][axis]
            across = [i for i in range(3) if i != axis]
            return abs(face - at[axis]) < 0.5 and all(box[0][i] <= at[i] + r and box[1][i] >= at[i] - r for i in across)
        rests = [_box(q["shape"], base) for q in study["supports"] if "shape" in q]
        for boxes, slack in ((dict(enumerate(rests)), True), (bodies, False)):
            hit = {}
            for s, side in ends:
                for who, b in boxes.items():
                    # a support's contact patch straddles the face it bears on
                    grown = (b[0], b[1])
                    if slack:
                        at = (p0 + s * u)[axis]
                        if b[0][axis] - 1e-6 <= at <= b[1][axis] + 1e-6 and b[1][axis] - b[0][axis] < 0.5 * (hi - lo)[axis]:
                            cut = [np.array(b[0]), np.array(b[1])]
                            cut[0 if side * u[axis] > 0 else 1][axis] = at
                            grown = tuple(cut)
                    if touches(grown, s, side):
                        hit[(s, side)] = who
            if len(hit) == 1:
                ((s, side), who), = hit.items()
                return p0 + s * u, side * u, washer, None if slack else who
        out = []
        for side in (-1.0, 1.0):
            end = p0 if side < 0 else p1
            face = hi[axis] if side * u[axis] > 0 else lo[axis]
            if (end[axis] - face) * np.sign(side * u[axis]) > -1e-6:
                out.append(((face - p0[axis]) / u[axis], side))
        if len(out) == 1:
            return p0 + out[0][0] * u, out[0][1] * u, washer, None
    raise ValueError(f"{name!r} runs right through with nothing bolted against either end: it seats a pin or a bearing "
                     "along its length, and a bent sheet has one thickness to give it")


def sheet(study, material="5052-h32", opts=None, base=None):
    """The study as a sheetmetal.py spec. Raises ValueError where bent sheet cannot make it."""
    opts = opts or {}
    lo, hi = _room(study, base)
    given = {m["id"] for m in opts.get("mounts", ())}
    bores = {k["id"]: b for k in study.get("keepOut", ()) if (b := _bore(k["shape"])) is not None}
    used, held = [], []
    for q in study["supports"]:
        if "region" in q:
            if q["region"] not in bores and q["region"] not in given:
                raise ValueError(f"support {q['region']!r} is not a bore: bent sheet is held by its screws")
            held.append(q["region"])
    if not held:
        raise ValueError("nothing holds the part at a bore: bent sheet is held by its screws")
    cases = []
    for c in study["loadCases"]:
        odd = set(c) - {"name", "loads"}
        rows = []
        for q in c["loads"]:
            if q.get("region") not in bores and q.get("region") not in given:
                raise ValueError(f"load case {c.get('name')!r} acts on a face, not at a hole: bent sheet is designed from "
                                 "its screws")
            odd |= set(q) - _LOAD_KEYS
            rows.append({"on": q["region"], **{k: q[k] for k in ("force", "moment", "at") if k in q}})
            used.append(q["region"])
        if odd:
            raise ValueError(f"load case {c.get('name')!r} uses {', '.join(sorted(odd))}, which the bent sheet check does not read")
        cases.append({"name": c.get("name", f"case {len(cases) + 1}"), "loads": rows})
    both = sorted(set(held) & set(used))
    if both:
        raise ValueError(f"{', '.join(both)}: held and loaded at once")
    names = list(dict.fromkeys(held + used))
    others = [k for k in study.get("keepOut", ()) if k["id"] not in names]
    bodies = {k["id"]: _box(k["shape"], base) for k in others if _bore(k["shape"]) is None}
    mounts, stiff = list(opts.get("mounts", ())), {}
    for n in names:
        if n in given:
            continue
        at, normal, washer, who = _seat(study, n, bores[n], bodies, base)
        hole = 2 * bores[n][2]
        mounts.append({"id": n, "at": at.round(4).tolist(), "normal": (normal.round(9) + 0.0).tolist(), "hole": hole,
                       **({"washer": washer} if washer and washer > hole else {})})
        if who is not None and n not in held:
            stiff.setdefault(who, []).append(n)
    where = {m["id"]: m["at"] for m in mounts}
    on = {n: b for b, ns in stiff.items() for n in ns}
    for c in cases:                                                  # a push at one screw of a stiff body
        c["loads"] = [{"at": where[q["on"]], **q, "on": on[q["on"]]} if q["on"] in on else q for q in c["loads"]]
    cutouts, clear = [], []
    for k in others:
        b = _bore(k["shape"])
        for m in mounts if b is not None else ():
            n, at = np.array(m["normal"]), np.array(m["at"])
            along = _unit(b[1] - b[0])
            s = [(e - at) @ n for e in b[:2]]
            if abs(abs(along @ n) - 1) < 1e-6 and min(s) < -0.1 and max(s) > -0.1:
                cutouts.append({"at": (b[0] - s[0] * n).round(4).tolist(), "diameter": 2 * b[2]})
                break
        else:
            q = _box(k["shape"], base)
            clear.append([np.round(q[0], 3).tolist(), np.round(q[1], 3).tolist()])
    far = 10 * float((hi - lo).max())
    for i in range(3):                                               # and nothing outside the design space
        for side in (0, 1):
            a, b = lo - far, hi + far
            if side:
                a[i] = hi[i] + 0.05
            else:
                b[i] = lo[i] - 0.05
            clear.append([a.round(3).tolist(), b.round(3).tolist()])
    goal = study.get("goal") or {}
    spec = {"material": material, "mounts": mounts, "supports": sorted(set(held)), "loadCases": cases,
            "safetyFactor": float(goal.get("safetyFactor", 2.0)), "cutouts": cutouts, "clear": clear,
            "bodies": [{"id": b, "mounts": ns} for b, ns in stiff.items()]}
    if goal.get("maxDeflection"):
        spec["maxDeflection"] = float(goal["maxDeflection"])
    spec.update({k: v for k, v in opts.items() if k != "mounts"})
    from .sheetmetal import _read
    _read(spec)
    return spec


def _bent(study, material, out, opts, base):
    from . import sheetmetal
    spec = sheet(study, material, opts.get("sheet"), base)
    with open(os.path.join(out, "spec.json"), "w") as fh:
        json.dump(spec, fh, indent=1)
    rep = sheetmetal.design(spec, out, "part", _say)
    mesh = _stl(rep["files"]["step"], out)
    sf = min(v for c in rep["cases"] for v in (c["safetyFactor"], c["buckling"]) if v is not None)
    if not rep["governs"].startswith("deflection"):                  # the screw holes are in the margin alone
        sf = rep["margin"] * spec["safetyFactor"]
    s = sheetmetal._read(spec)
    blank = sheetmetal.build(s, rep["layout"])
    edge = blank.outline()
    openings = [cut for p in blank.panels for cut in p.opens]
    cut = _length(edge) + sum(map(_length, openings)) + sum(math.pi * h["d"] for h in blank.holes)
    return {"passes": rep["passes"], "mass": rep["mass"],
            "safetyFactor": round(sf, 3), "maxDeflection": max(c["deflection"] for c in rep["cases"]), "governedBy": rep["governs"], "thickness": rep["thickness"], "layout": rep["layout"]["type"],
            "warnings": [f"{f['rule']}: {f['severity']}" for f in rep["shop"]["findings"]],
            "costing": {"blank": {"areaCm2": round(rep["blank"][0] * rep["blank"][1] / 100, 2), "cutMm": round(cut, 1),
                                  "insideCuts": len(openings) + len(blank.holes), "bends": len(rep["bends"]),
                                  "beads": len(rep["beads"]), "thickness": rep["thickness"]}}}


def _length(path):
    """Length of a closed path of (point, bulge); a bulge is the tangent of a quarter of the arc."""
    out = 0.0
    for (p, k), (q, _) in zip(path, path[1:] + path[:1]):
        d = float(np.linalg.norm(np.subtract(q, p)))
        out += d if abs(k) < 1e-9 else d * math.atan(abs(k)) * (1 + k * k) / abs(k)
    return out


# ---- both ---------------------------------------------------------------------------

def _say(text):
    print(text, file=sys.stderr, flush=True)


def _stl(step, out):
    """The delivered solid as part.stl, and its mesh."""
    import build123d as bd
    import trimesh
    path = os.path.join(out, "part.stl")
    bd.export_stl(bd.import_step(step), path, tolerance=0.02, angular_tolerance=0.2)
    return trimesh.load(path, force="mesh")


def why_not(study, method, material, opts=None, base=None):
    """Why this study cannot be made this way, or None."""
    opts = opts or {}
    try:
        if method == "sheet":
            sheet(study, material, opts.get("sheet"), base)
        else:
            moulding(study, opts.get("draw"), base)
    except ValueError as e:
        return str(e)
    return None


def run(study, method, out, opts=None, base=None):
    """Design the study by `method` ('moulded' or 'sheet') in its own material; `explore`'s report, also in
    out/report.json."""
    opts = {**(study.get("explore") or {}), **(opts or {})}
    os.makedirs(out, exist_ok=True)
    made = card(study["material"], method)
    if made is None:
        raise ValueError(f"{study['material']!r} is not made by {method}")
    if method == "sheet":
        d = _bent(study, made, out, opts, base)
    else:
        d = _moulded({**study, "material": made}, out, opts, base)
    rep = {"name": study.get("name"), "method": method, "deliver": {**d, "stl": "part.stl", "step": "part.step"}}
    with open(os.path.join(out, "report.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    return rep


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m loadpath.routes", description="Design one study as an injection "
                                 "moulding or as bent sheet metal.")
    ap.add_argument("study")
    ap.add_argument("--method", required=True, choices=["moulded", "sheet"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-dir")
    a = ap.parse_args(argv)
    with open(a.study) as fh:
        study = json.load(fh)
    try:
        rep = run(study, a.method, a.out, base=a.base_dir or os.path.dirname(os.path.abspath(a.study)))
    except ValueError as e:
        _say(str(e))
        return 2
    print(json.dumps(rep["deliver"], indent=1, default=float))
    return 0 if rep["deliver"]["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
