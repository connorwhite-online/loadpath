"""
Stable face names for an exported part, derived from the study's own ids.

A STEP face has no identity across a rebuild: the kernel's index shifts when
the geometry changes, so a reference held by a downstream agent ("the bore the
bearing sits in") breaks. The study already names what matters, so a face of
the delivered solid takes the name of the region whose surface it lies on:

    preserve/<id>    a preserved shape's curved wall (or the faces not along a
                     coordinate axis); its flat ends are preserve/<id>:top...
    keepOut/<id>     the wall a keep-out leaves in the part (a bore)
    envelope:<role>  a face on the design space's own surface (the plate's top, the
                     wall it bolts against); envelope[1]:... when it has several shapes
    near/<id>        every other face (the organic body) pooled by the nearest
                     region: one aggregate per region, for it is the facets that
                     come and go, not the region

A region drawn as a union (four screw holes under one id) names each of its
shapes: `keepOut/screws[1]`, the index being the study's own
(keepOut[screws].shape.shapes[1], as studydiff.py writes it). Pooled, two holes
had one name and one centre, so moving one hole moved "both" by half.

Faces on one region are told apart by what they are (`wall`, `top`, `bottom`...)
and pooled per role into one entry (area summed, centre area-weighted), so a
bore wall the kernel splits in halves, or a faceted one, is still `:wall`; the
STEP file gives each of its faces that name. `aliases` in the sidecar holds the
other names a face answers to: `support/<id>` and `load/<id>` for a region a
support or a load names, the whole union's name (`keepOut/screws`), and a flat of
a preserved shape that lies in a wider face (the shelf's top, flush with the
envelope's: `preserve/shelf:top` -> `envelope:top`; and back, `envelope:top` is
every named face on that side), so whether the body happens
to grow flush with a flat does not change what the flat is called.

`name_faces(shape, study)` gives the table; `step.export_step(..., study=)`
writes the names as the ADVANCED_FACE names in the STEP file and the table as
`<part>.faces.json`; `diff(a, b)` (`loadpath faces-diff`) matches two tables by
name; `rebuild_record` is the rebuild.json hook.

Checked against: a bell crank's bosses and bore pins (tests/test_facenames.py).
Assumed, in one line: a face belongs to a region when every sample point of it
(the centroids of its triangles) is within twice the tessellation tolerance of the
region's surface; a flat one that runs on past a drawn flat is the flat's while it touches no other
and is mostly on it, or no larger than it (else it is found through `aliases`);
a role (`top`...) under that same sliver joins the wall's pool; two exports are the same when centres agree within that tolerance and an area
within the sliver an edge shifted by it would add (4 * tol * sqrt(area)).
Not stable: `near/` entries (their area and centre move with the optimizer's
body), a split of one region's wall into more or fewer faces, and the index of a
union's shape when one is inserted before it (append instead).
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


def leaves(shape, name: str, at: str = "") -> list:
    """[(name, shape)]: a union's shapes one by one, `name[i]` (`name[i.j]` nested), else the shape itself. A
    subtraction from a union (four holes less the pads they end on) is each of them less the rest: `name[0.i]`."""
    from .shapes import Boolean, Union

    if isinstance(shape, Boolean) and shape.kind == "subtract" and isinstance(shape.parts[0], Union):
        return [(nm, Boolean("subtract", [sub, *shape.parts[1:]]))
                for nm, sub in leaves(shape.parts[0], name, f"{at}.0" if at else "0")]
    if not isinstance(shape, Union):
        return [(f"{name}[{at}]" if at else name, shape)]
    return [x for i, sub in enumerate(shape.shapes) for x in leaves(sub, name, f"{at}.{i}" if at else str(i))]


def _regions(study) -> list:
    """[{kind, id, name, shape, aliases}], one per shape of the study's preserve and keep-out regions, with the
    roles a support or a load gives the region as aliases."""
    out = []
    for kind, items in (("preserve", study.preserve), ("keepOut", study.keep_out)):
        for r in items:
            whole = f"{kind}/{r.id}"
            for nm, shape in leaves(r.shape, whole):
                out.append({"kind": kind, "id": r.id, "name": nm, "shape": shape, "aliases": [whole] if nm != whole else []})
    first = {}      # a role names an id; when both a preserve and a keep-out carry it, the preserve
    for r in out:
        first.setdefault(r["id"], r["kind"])
    roles = [f"support/{s.region}" for s in study.supports] + [f"load/{ld.region}" for c in study.load_cases for ld in c.loads]
    for al in dict.fromkeys(roles):
        rid = al.split("/", 1)[1]
        for r in out:
            if r["id"] == rid and r["kind"] == first[rid]:
                r["aliases"].append(al)
    return out


def _envelope(study) -> list:
    shapes = list(study.design_space)
    return [{"kind": "envelope", "id": "envelope", "name": nm, "shape": sh, "aliases": []}
            for i, s in enumerate(shapes) for nm, sh in leaves(s, "envelope" if len(shapes) == 1 else f"envelope[{i}]")]


def _facing(n) -> str:
    k = int(np.argmax(np.abs(n)))
    return next(w for w, ax, sg in _FACING if ax == k and sg == (1 if n[k] >= 0 else -1))


def name_faces(shape, study) -> dict:
    """{"tolerance", "faces": {name: row}, "aliases": {alias: [names]}, "byFace": [(face, name)]}. A row:
    kind (preserve | keepOut | envelope | near), region, type, area, center, normal, axis, radius, faces (count)."""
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
    n_own = len(regs)              # the envelope's faces come after: a region's face keeps the region's name
    regs += _envelope(study)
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
    on_env = [None] * len(rows)    # the envelope's face each lies on, whoever it is named after
    near_reg = [None] * len(rows)
    if regs:
        allp = np.concatenate(pts)
        cut = np.cumsum([len(p) for p in pts])[:-1]
        d = np.stack([np.abs(np.asarray(r["shape"].sdf(allp), float)) for r in regs])     # regions x points
        for i, dd in enumerate(np.split(d, cut, axis=1)):
            worst, mean = dd.max(axis=1), dd.mean(axis=1)
            for part in (slice(0, n_own), slice(n_own, None)):
                if owner_reg[i] is None and len(worst[part]):
                    j = int(np.argmin(worst[part])) + (part.start or 0)
                    owner_reg[i] = j if worst[j] <= tol else None
            if len(worst) > n_own and worst[n_own:].min() <= tol:
                on_env[i] = n_own + int(np.argmin(worst[n_own:]))
            near_reg[i] = int(np.argmin(mean[:n_own])) if n_own else None
    # a face that runs on past a drawn flat (a boss whose top the body grew round, flush) is still that flat's
    # while it lies on no other and either mostly on it or is no larger (a flat the kernel left in pieces); a face
    # two flats share, or the plate's whole top round a boss, keeps the envelope's name
    flats = _flats(regs[:n_own], rows, brep, tol)
    over = {}
    for (j, _), hit in flats.items():
        for i, (on, drawn) in hit.items():
            over.setdefault(i, []).append((j, max(on / 0.5, drawn)))     # the largest face this flat can name
    for i, on in over.items():
        if (owner_reg[i] is None or owner_reg[i] >= n_own) and len(on) == 1 and rows[i]["area"] <= on[0][1]:
            owner_reg[i] = on[0][0]
    faces, by_face, groups = {}, [], {}
    for i, r in enumerate(rows):
        if owner_reg[i] is not None:
            reg = regs[owner_reg[i]]
            groups.setdefault((reg["name"], _role(r, tol)), []).append(i)
    # one entry per region and role, pooled: a bore wall split in halves, or written as facets, is one name
    # a role smaller than the sliver an edge moved by `tol` adds (the diff's own measure) is the wall's
    for kr in {g[0] for g in groups}:
        mine = {g: v for g, v in groups.items() if g[0] == kr}
        total = sum(rows[k]["area"] for v in mine.values() for k in v)
        for g, v in mine.items():
            if g[1] != "wall" and sum(rows[k]["area"] for k in v) < 4.0 * tol * total ** 0.5:
                groups.setdefault((kr, "wall"), []).extend(groups.pop(g))
        # and a wall that is itself no more than that sliver is not one (a box has none): it joins the body
        wall = groups.get((kr, "wall"), [])
        if sum(rows[k]["area"] for k in wall) < 4.0 * tol * total ** 0.5:
            for k in groups.pop((kr, "wall"), []):
                owner_reg[k] = None
    byname = {r["name"]: r for r in regs}
    for (rname, role), idx in sorted(groups.items()):
        nm = rname if role == "wall" else f"{rname}:{role}"
        faces[nm] = _pool(byname[rname]["kind"], byname[rname]["id"], [rows[k] for k in idx])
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
        mine = [n for n in faces if n.split(":")[0] == reg["name"]]
        for al in reg["aliases"] if mine else []:
            aliases[al] = sorted(set(aliases.get(al, [])) | set(mine))
    called = {id(f): nm for f, nm in by_face}
    for i, j in enumerate(on_env):
        if j is not None and not called[id(brep.occ_faces[i])].startswith("near/"):
            role = _role(rows[i], tol)
            al = regs[j]["name"] if role == "wall" else f"{regs[j]['name']}:{role}"
            aliases[al] = sorted(set(aliases.get(al, [])) | {called[id(brep.occ_faces[i])]})
    for (j, word), hit in flats.items():
        aliases[f"{regs[j]['name']}:{word}"] = sorted({called[id(brep.occ_faces[i])] for i in hit})
    # an alias that says no more than the face's own name is not one
    aliases = {al: names for al, names in aliases.items() if names != [al]}
    return {"tolerance": tol, "faces": dict(sorted(faces.items())), "aliases": dict(sorted(aliases.items())),
            "byFace": by_face}


def _flats(regs, rows, brep, tol) -> dict:
    """{(region index, role): {row: (overlap, the flat's area) mm^2}} for each flat of a preserved shape: the planar faces of the part
    that lie in its plane and over it, by more than the sliver an edge moved by `tol` adds."""
    import shapely

    from .shapes import trimesh_from_manifold

    planes = [i for i, r in enumerate(rows) if r["type"] == "plane"]
    N = np.array([rows[i]["normal"] for i in planes]).reshape(-1, 3)
    C = np.array([rows[i]["center"] for i in planes]).reshape(-1, 3)
    tris, owner = np.asarray(brep.mesh.triangles), np.asarray(brep.owner)
    outline = lambda t, ax: shapely.unary_union(shapely.make_valid(
        shapely.polygons(t[:, :, [k for k in range(3) if k != ax]])))
    seen, out = {}, {}
    for j, reg in enumerate(regs):
        if reg["kind"] != "preserve" or not len(planes):
            continue
        try:
            m = trimesh_from_manifold(reg["shape"].to_manifold())
        except Exception:  # noqa: BLE001 - a shape with no solid has no flats
            continue
        for word, ax, sg in _FACING:
            flat = np.flatnonzero(m.face_normals[:, ax] * sg > 1.0 - 1e-6)
            if not len(flat):
                continue
            t = m.triangles[flat]
            here = np.flatnonzero((N[:, ax] * sg > 1.0 - 1e-6) & (np.abs(C[:, ax] - t[:, :, ax].mean()) <= tol))
            drawn = outline(t, ax) if len(here) else None
            for i in (planes[k] for k in here):
                if i not in seen:
                    seen[i] = outline(tris[owner == i], ax)
                over = float(seen[i].intersection(drawn).area)
                if over > min(4.0 * tol * drawn.area ** 0.5, 0.5 * seen[i].area):
                    out.setdefault((j, word), {})[i] = (over, float(drawn.area))
    return out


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
           "stable": "preserve/, keepOut/ and envelope names follow the study; near/ entries pool the organic body "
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
    # a name also survives as an alias: a flat that became part of a wider flush face, or left one
    ab = b.get("aliases", {})
    held = lambda n: n in fb or n in ab
    out["gone"] = sorted(n for n in gone if n not in ab)
    out["new"] = sorted(n for n in new if n not in a.get("aliases", {}))
    out["renamed"] = {n: ab[n] for n in sorted(gone) if n in ab}
    # a flat (`:top`) is found by its own name; a whole union or a role needs every face it had
    out["references"] = {al: ("survives" if (held(al) if ":" in al else all(held(n) for n in ns)) else "gone")
                         for al, ns in sorted(a.get("aliases", {}).items())}
    out["survive"] = {"named": sum(1 for n in fa if held(n) and fa[n]["kind"] != "near"),
                      "namedTotal": sum(1 for n in fa if fa[n]["kind"] != "near"),
                      "nearRegions": sum(1 for n in fa if n in fb and fa[n]["kind"] == "near"),
                      "nearTotal": sum(1 for n in fa if fa[n]["kind"] == "near")}
    out["newNames"] = len(out["new"])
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
