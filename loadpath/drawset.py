"""
The drawings of a STEP that holds several bodies: one sheet for each part that
has to be made, and an assembly sheet that says how many of each and where.

    loadpath drawing assembly.step --out set/drawing.svg --spec order.json

A sheet is per piece of material, so a product of several solids is drawn
solid by solid ("stand/2" is its second, as stepparts.choose names it).
Solids of one product that are the same shape moved (never mirrored) are one
part with a count, as are a product's repeated placements. Which are bought is
not in the file: name them (`buy`), and they stay in the parts list without a
sheet.

The assembly sheet has three views, the section that cuts the most different
parts, the overall size, and one numbered balloon per item, put where most of
the item shows. A part nothing shows is listed as such.

`grade_set` counts the bodies in the file's own text against the parts list,
finds every item number on the sheet, grades every part's sheet
(drawing.grade) and runs every tolerance chain again on what all the sheets
print together.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
from dataclasses import dataclass

import numpy as np

from . import drawing as D
from . import drawspec
from .stepparts import StepPart, parts_in, solids_of

__all__ = ["pieces", "draw_set", "grade_set"]


@dataclass
class Piece(StepPart):
    moves: tuple = ()                # 4 x 4 from each placement (the first too) to where `shape` stands


def _facts(solid):
    """Volume, area, centroid, principal axes (rows) and corners of a solid."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_VERTEX
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    g, s = GProp_GProps(), GProp_GProps()
    BRepGProp.VolumeProperties_s(solid, g)
    BRepGProp.SurfaceProperties_s(solid, s)
    m = g.MatrixOfInertia()
    w, V = np.linalg.eigh(np.array([[m.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)]))
    A = V.T
    if np.linalg.det(A) < 0:
        A[2] = -A[2]
    P, ex = [], TopExp_Explorer(solid, TopAbs_VERTEX)
    while ex.More():
        P.append(D._v(BRep_Tool.Pnt_s(TopoDS.Vertex(ex.Current()))))
        ex.Next()
    return {"v": g.Mass(), "a": s.Mass(), "w": w, "A": A, "c": D._v(g.CentreOfMass()), "P": np.array(P)}


def _same(a, b):
    """The 4 x 4 that lays solid b on solid a, or None when they are not one shape moved. A solid with two equal
    principal moments has no axes of its own to line up, so it is matched only where it was not turned."""
    from scipy.spatial import cKDTree
    if len(a["P"]) != len(b["P"]) or abs(a["v"] - b["v"]) > 1e-5 * abs(a["v"]) or abs(a["a"] - b["a"]) > 1e-5 * a["a"] \
            or np.abs(a["w"] - b["w"]).max() > 1e-4 * a["w"].max():
        return None
    P, Q = a["P"] - a["c"], b["P"] - b["c"]
    for R in [np.eye(3)] + [a["A"].T @ np.diag(q) @ b["A"] for q in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]:
        W = Q @ R.T
        if max(cKDTree(P).query(W)[0].max(), cKDTree(W).query(P)[0].max()) < 1e-3:
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = R, a["c"] - R @ b["c"]
            return M
    return None


def pieces(path):
    """Every different part of the file, in file order, each a Piece."""
    out = []
    for p in parts_in(path):
        rows = [solids_of(s) for s in (p.shape, *p.others)]
        if len(rows[0]) <= 1:
            out.append(Piece(p.name, p.shape, p.count, p.others, tuple(D._moved(o, p.shape) for o in (p.shape, *p.others))))
            continue
        place = [D._moved(o, p.shape) for o in (p.shape, *p.others)]
        kinds = []
        for i, s in enumerate(rows[0]):
            f = _facts(s)
            hit = next(((k, M) for k in kinds if (M := _same(k["facts"], f)) is not None), None)
            if hit is None:
                kinds.append({"i": i, "facts": f, "moves": [], "shapes": []})
                hit = (kinds[-1], np.eye(4))
            k, M = hit
            for r, T in zip(rows, place):
                k["shapes"].append(r[i])
                k["moves"].append(M @ T)
        out += [Piece(f"{p.name}/{k['i'] + 1}", k["shapes"][0], len(k["shapes"]), tuple(k["shapes"][1:]), tuple(k["moves"])) for k in kinds]
    return out


def _slug(name):
    return re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()[:40] or "part"


def _balloons(views, sec, bodies):
    """Where each item shows most: gives every view its balloons and returns the items nothing shows."""
    import trimesh
    whole = trimesh.util.concatenate([m for _, m in bodies])
    rng, lost = np.random.default_rng(0), []
    eps = 1e-3 * float(np.linalg.norm(whole.extents))
    for item in sorted({i for i, _ in bodies}):
        best = None
        for v in views:
            for i, m in bodies:
                if i != item:
                    continue
                up = m.face_normals @ v.z
                tris = np.flatnonzero(up > 0.1)
                a = m.area_faces[tris] * up[tris]
                if not len(tris):
                    continue
                pick = rng.choice(tris, 200, p=a / a.sum())
                u = np.sort(rng.random((200, 2)), axis=1)
                T = m.triangles[pick]
                P = T[:, 0] * u[:, :1] + T[:, 1] * (u[:, 1:] - u[:, :1]) + T[:, 2] * (1 - u[:, 1:])
                seen = P[~whole.ray.intersects_any(P + eps * v.z, np.tile(v.z, (200, 1)))]
                if len(seen):
                    Q = v.to2(seen)
                    score = a.sum() * len(seen) / 200
                    if best is None or score > best[0]:
                        best = (score, v, Q[np.argmin(np.linalg.norm(Q - np.median(Q, 0), axis=1))])
        for i, tris in (sec.sets if sec is not None else []):
            if i == item and len(tris):
                T = np.array(tris)
                E = T[:, 1:] - T[:, :1]
                a = 0.5 * np.abs(E[:, 0, 0] * E[:, 1, 1] - E[:, 0, 1] * E[:, 1, 0])
                if best is None or a.sum() > best[0]:
                    best = (a.sum(), sec, T[np.argmax(a)].mean(0))
        if best is None:
            lost.append(item)
        else:
            best[1].balloons.append((str(item), best[2]))
    return lost


def _assembly(path, items, out, title, projection, sheet, scale):
    """The assembly's own sheet. `items`: [{item, piece, name, material, sheet}]."""
    import hashlib

    placed = [(q["item"], s) for q in items for s in (q["piece"].shape, *q["piece"].others)]
    whole = D._compound([s for _, s in placed])
    views, ext, size = D._plan({"frame": np.eye(3), "holes": [], "shape": whole})
    bodies = []
    for q in items:
        from .cadimport import load_part
        m = load_part(str(path), 0.05, StepPart(q["name"], q["piece"].shape)).mesh
        for M in q["piece"].moves:
            c = m.copy()
            c.apply_transform(np.linalg.inv(M))
            bodies.append((q["item"], c))
    for v in views:
        v.edge, v.soft = D._project(whole, v.x, v.z)
        # the plane that cuts the most different parts, nearest the middle of the assembly
    cuts = [(len({i for i, m in bodies if m.bounds[0][k] + 0.05 < c < m.bounds[1][k] - 0.05}), -abs(c - ext[k].mean()) / size[k], k, float(c))
            for k in range(3) for c in {round(float(m.bounds[:, k].mean()), 3) for _, m in bodies} | {round(float(ext[k].mean()), 3)}]
    _, _, k, at = max(cuts)
    base = next(v for v in views if abs(v.z[k]) > 0.5)
    s = 1 if base.z[k] > 0 else -1
    sec = D.View("section-A", "SECTION A-A", base.x, base.y, base.z, cut=s * at)
    far, halves = 2.0 * float(np.linalg.norm(size)) + float(np.abs(ext).max()), []
    for (i, shape), (_, m) in zip(placed, bodies):
        lo, hi = m.bounds[:, k]
        if (lo if s > 0 else -hi) >= sec.cut:        # all of it in front of the plane
            continue
        if (hi if s > 0 else -lo) <= sec.cut:
            halves.append(shape)
            continue
        want = m.slice_plane(sec.z * sec.cut, -sec.z, cap=True).volume
        for off in (0.0, 1e-3, -1e-3, 4e-3, -4e-3):  # as drawing._section: step off a seam the kernel loses
            try:
                half, tris, vol = D._cut(shape, sec.z, sec.cut + off, far, m)
            except RuntimeError:
                continue
            if abs(vol - want) < 0.01 * want + 1.0:
                halves.append(half)
                sec.sets.append((i, [sec.to2(t) for t in tris]))
                break
        else:
            raise RuntimeError(f"the kernel could not cut item {i} for section A-A; draw the parts one at a time with --part")
    secs = []
    if halves:
        sec.edge, sec.soft = D._project(D._compound(halves), sec.x, sec.z)
        secs = [sec]
        for v in views:
            for vertical, paper in ((True, v.x), (False, v.y)):
                if abs(sec.z @ paper) > 0.5:
                    t = 1 if sec.z @ paper > 0 else -1
                    v.planes.append((vertical, t * sec.cut, "A", -t))
    lost = _balloons(views, sec if secs else None, bodies)
    dims = []
    for k in range(3):
        for v in views:
            side = "x" if abs(v.x[k]) > 0.5 else "y" if abs(v.y[k]) > 0.5 else None
            if side:
                s = 1 if (v.x if side == "x" else v.y)[k] > 0 else -1
                a, b = sorted((s * ext[k][0], s * ext[k][1]))
                v.overall[side] = (a, b, D._n(b - a))
                dims.append({"kind": "overall", "view": v.name, "axis": "XYZ"[k], "value": b - a, "printed": D._n(b - a), "of": ["overall"]})
                break
    cols = (0, 10, 20, 95, 140)
    rows = [("ITEM", "QTY", "PART", "MATERIAL", "SHEET")] + \
        [(str(q["item"]), str(q["piece"].count), q["name"][:42], str(q["material"] or "NOT GIVEN")[:24], q["sheet"][:44]) for q in items]
    notes = ["PARTS LIST"] + [list(zip(cols, r)) for r in rows] + \
        ["", "DIMENSIONS IN MM. EACH PART IS MADE TO ITS OWN SHEET; THIS ONE SAYS WHERE IT GOES."]
    if lost:
        notes.append("NOT VISIBLE HERE: ITEM " + ", ".join(map(str, lost)))
    with open(path, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    base = os.path.basename(str(path))
    info = {"name": f"{title} ASSEMBLY", "material": "SEE PARTS LIST", "process": "ASSEMBLY", "finish": "SEE EACH SHEET",
            "tolerance": "SEE EACH SHEET", "source": f"{base}  {sha[:12]}"}
    # its longest side at least 100 mm on paper, or a larger sheet
    page, sname, W, H, s, where = D._compose(views, secs, info, notes, {}, D.MIN_DRAWN * float(size.max()) / 100.0, projection == "third", sheet, scale)
    root = os.path.splitext(out)[0]
    with open(root + ".svg", "w", encoding="utf-8") as fh:
        fh.write(D._svg(page, W, H, info["name"]))
    D._dxf(page, s, root + ".dxf")
    return {"svg": root + ".svg", "dxf": root + ".dxf", "sheet": sname, "scale": s, "size": size.tolist(), "dimensions": dims,
            "notVisible": lost, "items": [{"item": q["item"], "name": q["name"], "count": q["piece"].count, "material": q["material"],
                                           "sheet": q["sheet"]} for q in items]}


def order_for(whole, p, base=None, study=None):
    """What the spec `whole` says of piece `p`: the file's common keys, then what `parts` has under its product's or
    its own name. It keeps the chains, and what they share out, in common with the other parts."""
    own = whole.spec.get("parts") or {}
    mine = {**{k: v for k, v in whole.spec.items() if k not in ("parts", "buy", "chains")},
            **own.get(p.name.rpartition("/")[0], {}), **own.get(p.name, {})}
    order = drawspec.load(mine, study, None, None, base)
    order.chains, order.shared = whole.chains, whole.shared
    return order


def draw_set(path, out="drawing.svg", *, name=None, material=None, tolerance=None, projection="third", sheet=None, scale=None,
             spec=None, buy=()):
    """Draw every part of the STEP at `path` and the assembly: `out`'s name
    with `-assembly` and `-01-<part>` added. Returns {"assembly", "parts",
    "json", "bought"}; `spec` as drawspec.load, with `parts` ({name: spec})
    for what differs from part to part."""
    base = os.path.dirname(os.path.abspath(spec)) if isinstance(spec, str) else None
    whole = drawspec.load(spec, None, material, tolerance)
    only = {"holes", "mount", "study"} & set(whole.spec)
    if only:
        raise ValueError(f"the file holds several parts: say {', '.join(sorted(only))} under parts, by name")
    found, own = pieces(path), whole.spec.get("parts") or {}
    names = {p.name for p in found} | {p.name.rpartition("/")[0] for p in found} - {""}
    if set(own) - names:
        raise ValueError(f"no part {', '.join(map(repr, sorted(set(own) - names)))}; the file has {', '.join(repr(p.name) for p in found[:30])}")
    wanted = [*(whole.spec.get("buy") or []), *buy]
    title = name or os.path.splitext(os.path.basename(str(path)))[0]
    root = os.path.splitext(str(out))[0]
    os.makedirs(os.path.dirname(os.path.abspath(root)), exist_ok=True)
    items, reps = [], []
    for i, p in enumerate(found, 1):
        product = p.name.rpartition("/")[0]
        if any(fnmatch.fnmatchcase(p.name, q) or fnmatch.fnmatchcase(product, q) for q in wanted):
            items.append({"item": i, "piece": p, "name": p.name, "material": "-", "sheet": "BOUGHT"})
            continue
        order = order_for(whole, p, base)
        rep = D.draw(path, f"{root}-{i:02d}-{_slug(p.name)}.svg", projection=projection, sheet=sheet, scale=scale, spec=order, part=p)
        rep["item"] = i
        reps.append(rep)
        items.append({"item": i, "piece": p, "name": p.name, "material": order.material, "sheet": os.path.basename(rep["svg"])[:-4]})
    asm = _assembly(path, items, f"{root}-assembly.svg", title, projection, sheet, scale)
    rep = {"source": str(path), "assembly": asm, "parts": reps, "bought": [q["name"] for q in items if q["sheet"] == "BOUGHT"],
           "json": f"{root}-assembly.json"}
    with open(rep["json"], "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    rep["order"] = whole
    return rep


def grade_set(rep):
    """Hold a set to its STEP: {"pass", "sheets": {name: grade}, "wrong"}."""
    import ezdxf

    asm, wrong = rep["assembly"], []
    key = D._Key(rep["source"])
    n = sum(q["count"] for q in asm["items"])
    if n != len(key.bodies):
        wrong.append(f"the parts list has {n} pieces, the file {len(key.bodies)}")
    doc = ezdxf.readfile(asm["dxf"])
    page = [t.dxf.text for t in doc.modelspace().query("TEXT")]
    for q in asm["items"]:
        if q["item"] not in asm["notVisible"] and page.count(str(q["item"])) < 2:
            wrong.append(f"item {q['item']} is not both listed and pointed at")
        if q["name"][:42] not in page:
            wrong.append(f"{q['name']} is not in the parts list")
    P = np.concatenate([pts for pts, _ in key.bodies if len(pts)])
    sizes = [float(e.dxf.text) for e in doc.modelspace().query("DIMENSION")]
    for k in range(3):                               # the corners cannot reach past the overall size
        if max(sizes, default=0.0) + 0.01 < np.ptp(P[:, k]) or min(abs(s - asm["size"][k]) for s in sizes) >= 0.01:
            wrong.append(f"overall {'XYZ'[k]} is not the assembly's")
    sheets = {r["part"]: D.grade(r) for r in rep["parts"]}
    if rep.get("order") is not None:
        wrong += drawspec.check_chains(rep["order"], rep["parts"])
    return {"pass": not wrong and all(g["pass"] for g in sheets.values()), "wrong": wrong, "sheets": sheets}
