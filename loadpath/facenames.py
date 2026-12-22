"""
Stable face names for an exported part, derived from the study's own ids.

A STEP face has no identity across a rebuild: the kernel's index shifts when
the geometry changes, so a reference held by a downstream agent ("the bore the
bearing sits in") breaks. The study already names what matters, so a face of
the delivered solid takes the name of the region whose surface it lies on:

    preserve/<id>    a preserved shape's curved wall (or the faces not along a
                     coordinate axis); its flat ends are preserve/<id>:top...
    keepOut/<id>     the wall a keep-out leaves in the part (a bore)
    near/<id>        every other face (the organic body, the envelope's planes)
                     pooled by the nearest region: one aggregate per region,
                     for it is the facets that come and go, not the region

Faces on one region are told apart by what they are (`wall`, `top`, `bottom`...)
and pooled per role into one entry (area summed, centre area-weighted), so a
bore wall the kernel splits in halves, or a faceted one, is still `:wall`; the
STEP file gives each of its faces that name. A region a
support or a load names also answers to `support/<id>` and `load/<id>`
(`aliases` in the sidecar; an inline shape has no id and gets none).

`name_faces(shape, study)` gives the table; `step.export_step(..., study=)`
writes the names as the ADVANCED_FACE names in the STEP file and the table as
`<part>.faces.json`; `diff(a, b)` (`loadpath faces-diff`) matches two tables by
name; `rebuild_record` is the rebuild.json hook.

Checked against: a bell crank's bosses and bore pins (tests/test_facenames.py).
Assumed, in one line: a face belongs to a region when every sample point of it
(the centroids of its triangles) is within twice the tessellation tolerance of the
region's surface, so a face merged across a region's edge is `near`, not named;
a role (`top`...) under that same sliver joins the wall's pool; two exports are the same when centres agree within that tolerance and an area
within the sliver an edge shifted by it would add (4 * tol * sqrt(area)).
Not stable: `near/` entries (their area and centre move with the optimizer's
body) and a split of one region's wall into more or fewer faces.
"""
from __future__ import annotations

import json
import os

import numpy as np

__all__ = ["diff", "name_faces", "rebuild_record", "sidecar_path", "write_sidecar"]

SAMPLES = 24          # sample points per face (6 past 2000 faces, where organic facets dominate)
_FACING = [("right", 0, 1), ("left", 0, -1), ("back", 1, 1), ("front", 1, -1), ("top", 2, 1), ("bottom", 2, -1)]


def sidecar_path(step_path: str) -> str:
    return os.path.splitext(str(step_path))[0] + ".faces.json"


def _regions(study) -> list:
    """[{kind, id, shape, aliases}] of the study's preserve and keep-out regions, the roles a support or a
    load gives them as aliases."""
    out = []
    for kind, items in (("preserve", study.preserve), ("keepOut", study.keep_out)):
        for r in items:
            out.append({"kind": kind, "id": r.id, "shape": r.shape, "aliases": []})
    byid = {}
    for r in out:
        byid.setdefault(r["id"], r)
    for s in study.supports:
        if s.region in byid:
            byid[s.region]["aliases"].append(f"support/{s.region}")
    for c in study.load_cases:
        for ld in c.loads:
            if ld.region in byid and f"load/{ld.region}" not in byid[ld.region]["aliases"]:
                byid[ld.region]["aliases"].append(f"load/{ld.region}")
    return out


def _facing(n) -> str:
    k = int(np.argmax(np.abs(n)))
    return next(w for w, ax, sg in _FACING if ax == k and sg == (1 if n[k] >= 0 else -1))


def name_faces(shape, study) -> dict:
    """{"tolerance", "faces": {name: row}, "aliases": {alias: [names]}, "byFace": [(face, name)]}. A row:
    kind (preserve | keepOut | near), region, type, area, center, normal, axis, radius, faces (count)."""
    from .brepio import Brep
    from .breptess import tessellate
    from .select import face_table

    # not load_brep: the exported shape may be an unclosed or invalid solid (a faceted organic body), and
    # its faces are still what is written to the file
    mesh, owner, faces_occ = tessellate(shape, 0.005, 0.1)
    brep = Brep(mesh, shape=shape, owner=owner, occ_faces=faces_occ, tolerance=0.005)
    rows = face_table(brep)
    tol = 2.0 * float(brep.tolerance)
    regs = _regions(study)
    V, F, owner = np.asarray(brep.mesh.vertices), np.asarray(brep.mesh.faces), np.asarray(brep.owner)
    n_samples = SAMPLES if len(rows) <= 2000 else 6
    order = np.argsort(owner, kind="stable")
    bounds = np.searchsorted(owner[order], np.arange(len(rows) + 1))
    pts = []
    for i in range(len(rows)):
        tri = order[bounds[i]:bounds[i + 1]]
        # triangle centroids, not vertices: a rim vertex lies on the neighbouring face's surface too
        tri = tri[np.linspace(0, len(tri) - 1, min(len(tri), n_samples)).astype(int)] if len(tri) else tri
        pts.append(V[F[tri]].mean(axis=1) if len(tri) else np.asarray([rows[i]["center"]], float))
    owner_reg = [None] * len(rows)
    near_reg = [None] * len(rows)
    if regs:
        allp = np.concatenate(pts)
        cut = np.cumsum([len(p) for p in pts])[:-1]
        d = np.stack([np.abs(np.asarray(r["shape"].sdf(allp), float)) for r in regs])     # regions x points
        for i, dd in enumerate(np.split(d, cut, axis=1)):
            worst, mean = dd.max(axis=1), dd.mean(axis=1)
            j = int(np.argmin(worst))
            if worst[j] <= tol:
                owner_reg[i] = j
            near_reg[i] = int(np.argmin(mean))
    faces, by_face, groups = {}, [], {}
    for i, r in enumerate(rows):
        if owner_reg[i] is not None:
            reg = regs[owner_reg[i]]
            groups.setdefault((reg["kind"], reg["id"], _role(r, tol)), []).append(i)
    # one entry per region and role, pooled: a bore wall split in halves, or written as facets, is one name
    # a role smaller than the sliver an edge moved by `tol` adds (the diff's own measure) is the wall's
    for kr in {g[:2] for g in groups}:
        mine = {g: v for g, v in groups.items() if g[:2] == kr}
        total = sum(rows[k]["area"] for v in mine.values() for k in v)
        for g, v in mine.items():
            if g[2] != "wall" and sum(rows[k]["area"] for k in v) < 4.0 * tol * total ** 0.5:
                groups.setdefault((*kr, "wall"), []).extend(groups.pop(g))
    for (kind, rid, role), idx in sorted(groups.items()):
        nm = f"{kind}/{rid}" if role == "wall" else f"{kind}/{rid}:{role}"
        faces[nm] = _pool(kind, rid, [rows[k] for k in idx])
        by_face += [(brep.occ_faces[k], nm) for k in idx]
    near = {}
    for i, r in enumerate(rows):
        if owner_reg[i] is not None:
            continue
        rid = regs[near_reg[i]]["id"] if near_reg[i] is not None else "part"
        near.setdefault(rid, []).append(i)
    for rid, idx in sorted(near.items()):
        nm = f"near/{rid}"
        a = np.array([rows[k]["area"] for k in idx])
        c = (np.array([rows[k]["center"] for k in idx]) * a[:, None]).sum(axis=0) / a.sum()
        n = (np.array([rows[k]["normal"] for k in idx]) * a[:, None]).sum(axis=0)
        n = n / np.linalg.norm(n) if np.linalg.norm(n) > 1e-12 else np.zeros(3)
        faces[nm] = {"kind": "near", "region": rid, "type": "organic" if len(idx) > 1 else rows[idx[0]]["type"],
                     "area": round(float(a.sum()), 4), "center": [round(float(x), 4) for x in c],
                     "normal": [round(float(x), 4) for x in n], "axis": None, "radius": None, "faces": len(idx)}
        by_face += [(brep.occ_faces[k], nm) for k in idx]
    aliases = {}
    for reg in regs:
        mine = sorted(n for n, r in faces.items() if r["kind"] == reg["kind"] and r["region"] == reg["id"])
        for al in reg["aliases"]:
            if mine:
                aliases[al] = mine
    return {"tolerance": tol, "faces": dict(sorted(faces.items())), "aliases": dict(sorted(aliases.items())),
            "byFace": by_face}


def _role(r, tol) -> str:
    """`top`/`bottom`/... for a plane whose normal lies along a coordinate axis to within what `tol` can resolve
    over the face's extent; `wall` for the rest (a cylinder, or the facets of a faceted bore)."""
    n = np.asarray(r["normal"])
    if r["type"] == "plane" and np.abs(n).max() >= np.cos(np.arctan(tol / max(float(r["area"]) ** 0.5, 1e-9))):
        return _facing(n)
    return "wall"


def _pool(kind, rid, rs) -> dict:
    a = np.array([r["area"] for r in rs])
    big = rs[int(np.argmax(a))]
    c = (np.array([r["center"] for r in rs]) * a[:, None]).sum(axis=0) / a.sum()
    n = (np.array([r["normal"] for r in rs]) * a[:, None]).sum(axis=0)
    n = n / np.linalg.norm(n) if np.linalg.norm(n) > 1e-9 else np.zeros(3)
    rd = lambda v: [round(float(x), 4) for x in v]
    one = len({r["type"] for r in rs}) == 1
    return {"kind": kind, "region": rid, "type": big["type"] if one else "mixed", "area": round(float(a.sum()), 4),
            "center": rd(c), "normal": rd(n),
            "axis": rd(big["axis"]) if big["axis"] is not None and one else None,
            "radius": round(float(big["radius"]), 4) if big["radius"] is not None and one else None,
            "faces": len(rs)}


def write_sidecar(step_path: str, table: dict) -> str:
    """`<part>.faces.json` beside the STEP file; returns its path."""
    path = sidecar_path(step_path)
    doc = {"step": os.path.basename(str(step_path)), "tolerance": table["tolerance"],
           "stable": "preserve/ and keepOut/ names follow their region; near/ entries pool the organic body "
                     "and move with it",
           "faces": table["faces"], "aliases": table["aliases"]}
    with open(path, "w") as fh:
        json.dump(doc, fh, indent=1)
    return path


def diff(a: dict, b: dict) -> dict:
    """What a rebuild did to each named face: moved (centre delta, mm), resized (area, radius), gone, new, same.
    `references` says whether each alias (support/<id>, load/<id>) still resolves to all its faces."""
    tol = max(float(a.get("tolerance", 0)), float(b.get("tolerance", 0)))
    fa, fb = a["faces"], b["faces"]
    out = {"moved": [], "resized": [], "same": [], "gone": sorted(set(fa) - set(fb)),
           "new": sorted(set(fb) - set(fa)), "tolerance": tol}
    for nm in sorted(set(fa) & set(fb)):
        x, y = fa[nm], fb[nm]
        d = float(np.linalg.norm(np.asarray(y["center"]) - np.asarray(x["center"])))
        da = y["area"] - x["area"]
        dr = None if x.get("radius") is None or y.get("radius") is None else y["radius"] - x["radius"]
        item = {"name": nm, "kind": x["kind"], "stable": x["kind"] != "near"}
        sized = abs(da) > 4.0 * tol * max(x["area"], y["area"]) ** 0.5 or (dr is not None and abs(dr) > tol)
        if sized:
            out["resized"].append({**item, "area": [x["area"], y["area"]], "dArea": round(da, 4),
                                   **({"dRadius": round(dr, 4)} if dr is not None else {})})
        if d > tol:
            out["moved"].append({**item, "delta": round(d, 4), "dCenter": [round(float(p - q), 4) for p, q in
                                                                           zip(y["center"], x["center"])]})
        if not sized and d <= tol:
            out["same"].append(nm)
    gone, new = set(out["gone"]), set(out["new"])
    out["references"] = {al: ("gone" if any(n in gone for n in ns) else "survives")
                         for al, ns in sorted(a.get("aliases", {}).items())}
    out["survive"] = {"named": sum(1 for n in fa if n in fb and fa[n]["kind"] != "near"),
                      "namedTotal": sum(1 for n in fa if fa[n]["kind"] != "near"),
                      "nearRegions": sum(1 for n in fa if n in fb and fa[n]["kind"] == "near"),
                      "nearTotal": sum(1 for n in fa if fa[n]["kind"] == "near")}
    out["newNames"] = len(new)
    return out


def _best_sidecar(out: str) -> str | None:
    if not os.path.isdir(out):
        return None
    found = sorted(f for f in os.listdir(out) if f.endswith(".faces.json"))
    best = [f for f in found if f.startswith("best")]
    pick = (best or found or [None])[0]
    return os.path.join(out, pick) if pick else None


def rebuild_record(out: str, prev_out: str | None) -> dict | None:
    """The faces entry of rebuild.json: the diff of the previous part's `.faces.json` against this one's,
    or why there is none (neither written: the run had no --step or the study has no exact regions)."""
    new, old = _best_sidecar(out), _best_sidecar(prev_out) if prev_out else None
    if new is None:
        return None if old is None else {"available": False, "why": "this part has no .faces.json (run with --step)"}
    if old is None:
        return {"available": False, "why": "the previous part has no .faces.json to compare with"}
    try:
        with open(old) as fa, open(new) as fb:
            d = diff(json.load(fa), json.load(fb))
    except (OSError, ValueError, KeyError) as exc:
        return {"available": False, "why": f"{type(exc).__name__}: {exc}"}
    d.pop("same")
    return {"available": True, "previous": old, "now": new, **d}
