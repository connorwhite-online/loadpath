"""
Build documentation from the real assembly: BOM, step-by-step guide, wiring
diagram, close-ups and a hero-render script.

A printed hardware project ships with more than STLs. This reads one
manifest (JSON: the parts with their meshes and placements, the build steps,
the wiring) and writes what a builder needs, every number from the data:

    m = load("arm.docs.json")
    check(m)                       # holes in the manifest, before anything is drawn
    bom(m)                         # printed / purchased / fasteners / electronics, mass and cost
    steps(m)                       # what is built, what is new, exploded offsets, fastener counts
    wiring_svg(m)                  # connection diagram + wire table + rail checks
    guide_html(m, "out/")          # illustrated step guide (self-contained HTML, optional PDF)
    blender_script(m, "out/")       # Cycles 16:9 hero render, run with `blender -b -P`

Nothing is guessed. A printed part's mass is the study report's (`report`
or `mass_g`) or, failing that, its mesh volume times the material density,
labelled as a solid upper bound. A fastener count comes from the steps that
use it and is checked against what the BOM says to buy. An explode direction
is the step's `axis` (the way the part travels into place) and only when none
is given is it derived from where the part sits, and then it is marked
derived. `check` reports every part no step uses, every step that fastens
into a part not yet built, and a power link between ports of different
voltage (the leader on 5 V wired to the follower's 12 V).

Manifest (mm; every path relative to the manifest's folder):

    {"name": "Arm", "version": "v1",
     "parts": [{"id": "base", "name": "Base", "kind": "printed",      # printed | purchased | fastener | electronic
                "mesh": "base.stl", "material": "PETG", "report": "runs/base/report.json",
                "qty": 1,                                            # copies in the build
                "placement": {"R": [[1,0,0],[0,1,0],[0,0,1]], "T": [0,0,0]}},   # default: mesh is already in place
               {"id": "servo", "name": "STS3215", "kind": "purchased", "mesh": "servo.stl", "qty": 6,
                "sourceUrl": "...", "unitCostCents": 673},
               {"id": "m3x8", "name": "M3x8 socket cap screw", "kind": "fastener", "diameter": 3, "length": 8}],
     "steps": [{"title": "Fit the servo", "parts": ["servo"], "axis": [0, 0, -1], "distance": 30,
                "fasteners": [{"id": "m3x8", "qty": 4, "into": "base"}], "tools": ["2.0 mm hex"], "note": ""}],
     "wiring": {"nodes": [{"id": "psu", "label": "12 V supply", "ports": [{"id": "out", "volts": 12, "kind": "power"}]}],
                "links": [{"a": "psu.out", "b": "adapter.dc", "kind": "power", "wire": "18 AWG", "length_mm": 300}],
                "root": "psu"},
     "closeups": [{"part": "base", "name": "Servo pocket", "at": [x, y, z], "normal": [0, 0, 1], "span": 40}],
     "mates": [{"a": "servo", "b": "base", "kind": "seat", "minArea": 150}]}      # optional; `loadpath contacts` lints them
"""
from __future__ import annotations

import base64
import csv
import html
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

__all__ = ["load", "check", "bom", "steps", "wiring_svg", "wiring_table", "guide_html", "guide_pdf", "closeups",
           "blender_script", "hero_render", "overlay_stats", "from_kicad_netlist", "parts_from_index", "write_all"]

KINDS = ("printed", "purchased", "fastener", "electronic")
LINK_KINDS = {"power": "#d6402c", "gnd": "#222222", "bus": "#2a6fdb", "data": "#2e9d57", "signal": "#e0a020"}
PALETTE = ["#e8762b", "#2a8fd6", "#3fb26a", "#c4478e", "#8c6ad8", "#d8b32a", "#27b3b0", "#d6402c"]
CLAY = (0.78, 0.78, 0.80)
PURCHASED = (0.36, 0.38, 0.42)


# ---------------------------------------------------------------- loading ----

def load(path_or_dict, base_dir: str | None = None) -> dict:
    """A manifest from a JSON path or a dict; adds `_base` (its folder) and
    fills defaults (qty 1, identity placement). Meshes load on demand."""
    if isinstance(path_or_dict, dict):
        m, base = json.loads(json.dumps(path_or_dict)), base_dir or os.getcwd()
    else:
        with open(path_or_dict) as fh:
            m = json.load(fh)
        base = base_dir or os.path.dirname(os.path.abspath(path_or_dict))
    m["_base"] = base
    ids = set()
    for p in m.get("parts", []):
        if "id" not in p:
            raise ValueError(f"a part has no id: {p.get('name')!r}")
        if p["id"] in ids:
            raise ValueError(f"duplicate part id {p['id']!r}")
        ids.add(p["id"])
        p.setdefault("name", p["id"])
        p.setdefault("qty", None)
    m.setdefault("steps", [])
    return m


def _part(m, pid):
    for p in m["parts"]:
        if p["id"] == pid:
            return p
    return None


_MESH_CACHE: dict = {}


def mesh_of(m, p):
    """The part's mesh in assembly coordinates (placement applied), or None."""
    if not p.get("mesh"):
        return None
    path = p["mesh"] if os.path.isabs(p["mesh"]) else os.path.join(m["_base"], p["mesh"])
    key = (path, json.dumps(p.get("placement"), sort_keys=True))
    if key not in _MESH_CACHE:
        import trimesh

        mesh = trimesh.load(path, force="mesh", process=False)
        pl = p.get("placement")
        if pl:
            T = np.eye(4)
            T[:3, :3] = np.asarray(pl.get("R", np.eye(3)), float)
            T[:3, 3] = np.asarray(pl.get("T", [0, 0, 0]), float)
            mesh = mesh.copy()
            mesh.apply_transform(T)
        _MESH_CACHE[key] = mesh
    return _MESH_CACHE[key]


def parts_from_index(index, mesh_dir: str, kinds: dict | None = None) -> list:
    """Parts from an assembly dump (a list of {file, name, R, T}, as the XDE
    extraction of a STEP assembly writes it): the meshes are already in one
    frame, so the placement is kept as `source` and not applied again.
    `kinds` maps a regex on the part name to a kind; a part no pattern
    matches is "unclassified" and `check` flags it (never guessed)."""
    if isinstance(index, str):
        with open(index) as fh:
            index = json.load(fh)
    kinds = kinds or {}
    out = []
    for it in index:
        kind = "unclassified"
        for pat, k in kinds.items():
            if re.search(pat, it["name"], re.I):
                kind = k
                break
        pid = re.sub(r"[^a-z0-9]+", "-", os.path.splitext(it["file"])[0].lower()).strip("-")
        out.append({"id": pid, "name": it["name"], "kind": kind, "mesh": os.path.join(mesh_dir, it["file"]),
                    "source": {"R": it.get("R"), "T": it.get("T"), "path": it.get("path")}})
    return out


# ------------------------------------------------------------------ check ----

def check(m) -> dict:
    """Problems in the manifest. {"errors": [...], "warnings": [...]}; build
    nothing from a manifest with errors."""
    err, warn = [], []
    ids = {p["id"] for p in m["parts"]}
    used = set()
    built = set()
    for i, p in enumerate(m["parts"]):
        if p.get("kind") not in KINDS:
            err.append(f"part {p['id']}: kind {p.get('kind')!r} is not one of {KINDS}")
        if p.get("kind") == "printed" and not (p.get("mass_g") or p.get("report") or (p.get("material") and p.get("mesh"))):
            err.append(f"part {p['id']}: printed, but no mass_g, report, or material with a mesh to weigh")
        if p.get("mesh"):
            path = p["mesh"] if os.path.isabs(p["mesh"]) else os.path.join(m["_base"], p["mesh"])
            if not os.path.exists(path):
                err.append(f"part {p['id']}: mesh {p['mesh']} not found")
    for k, st in enumerate(m["steps"], 1):
        for pid in st.get("parts", []):
            if pid not in ids:
                err.append(f"step {k}: unknown part {pid!r}")
            used.add(pid)
        for f in st.get("fasteners", []):
            if f["id"] not in ids:
                err.append(f"step {k}: unknown fastener {f['id']!r}")
            used.add(f["id"])
            into = f.get("into")
            if into and into not in ids:
                err.append(f"step {k}: fastener {f['id']} goes into unknown part {into!r}")
            elif into and into not in built and into not in st.get("parts", []):
                err.append(f"step {k}: {f['id']} fastens into {into}, which is not built yet")
        built |= set(st.get("parts", []))
    for p in m["parts"]:
        if m["steps"] and p["id"] not in used:
            warn.append(f"part {p['id']} ({p['name']}) is in no step")
    # fastener counts: the steps' total against the declared quantity
    for row in _fastener_use(m).values():
        if row["declared"] is not None and row["declared"] != row["used"]:
            err.append(f"fastener {row['id']}: BOM says {row['declared']}, steps use {row['used']}")
    if m.get("mates") is not None:     # a manifest that declares its mates is held to them (contacts.py)
        from . import contacts

        rep = contacts.lint(m)
        err += rep["errors"]
        warn += rep["warnings"]
    w = m.get("wiring")
    if w:
        wr = wiring_report(w)
        err += wr["errors"]
        warn += wr["warnings"]
    return {"errors": err, "warnings": warn}


# -------------------------------------------------------------------- BOM ----

def _fastener_use(m) -> dict:
    use = {}
    for p in m["parts"]:
        if p.get("kind") == "fastener":
            use[p["id"]] = {"id": p["id"], "declared": p.get("qty"), "used": 0}
    for st in m["steps"]:
        for f in st.get("fasteners", []):
            if f["id"] in use:
                use[f["id"]]["used"] += int(f.get("qty", 1))
    return use


def _density(mat):
    from .materials import material_from_spec

    try:
        return float(material_from_spec(mat).density)
    except Exception:  # noqa: BLE001 - an unknown shop material: the caller must give density_g_cm3
        return None


def _printed_mass(m, p) -> dict:
    """{"mass_g", "source", "safety_factor"?}: the study's number first."""
    out = {}
    if p.get("report"):
        path = p["report"] if os.path.isabs(p["report"]) else os.path.join(m["_base"], p["report"])
        with open(path) as fh:
            rep = json.load(fh)
        mass = rep.get("massG") or rep.get("mass_g") or (rep.get("result") or {}).get("massG") or rep.get("mass")
        if mass:
            out = {"mass_g": float(mass), "source": f"report {p['report']}"}
            sf = rep.get("safetyFactor") or rep.get("minSafetyFactor") or (rep.get("result") or {}).get("safetyFactor")
            if sf:
                out["safety_factor"] = float(sf)
            return out
    if p.get("mass_g"):
        return {"mass_g": float(p["mass_g"]), "source": "given"}
    mesh = mesh_of(m, p)
    dens = p.get("density_g_cm3") or _density(p.get("material", ""))
    if mesh is not None and dens:
        vol = abs(float(mesh.volume)) / 1000.0     # mm^3 -> cm^3
        return {"mass_g": round(vol * dens, 2), "source": "solid mesh volume x density (upper bound: no infill model)",
                "watertight": bool(mesh.is_watertight)}
    return {"mass_g": None, "source": "unknown"}


def bom(m) -> dict:
    """{"sections": {kind: [rows]}, "totals": {...}}. Rows: id, name, qty, and
    per kind: mass (printed), cost and source (purchased), spec (fastener)."""
    use = _fastener_use(m)
    sections = {k: [] for k in KINDS}
    cost = 0
    mass = 0.0
    n_print = 0
    for p in m["parts"]:
        kind = p.get("kind", "purchased")
        if kind not in sections:
            sections.setdefault(kind, [])
        qty = p.get("qty") or (use[p["id"]]["used"] if kind == "fastener" else 1) or 1
        row = {"id": p["id"], "name": p["name"], "qty": qty, "notes": p.get("notes", "")}
        if kind == "printed":
            pm = _printed_mass(m, p)
            row.update({"material": p.get("material", ""), "mass_g": pm.get("mass_g"), "massSource": pm["source"],
                        "totalMass_g": round(pm["mass_g"] * qty, 2) if pm.get("mass_g") else None})
            if "safety_factor" in pm:
                row["safetyFactor"] = pm["safety_factor"]
            if pm.get("mass_g"):
                mass += pm["mass_g"] * qty
            n_print += qty
        else:
            for k in ("sourceUrl", "unitCostCents", "supplier", "spec", "diameter", "length"):
                if k in p:
                    row[k] = p[k]
            if p.get("unitCostCents") is not None:
                cost += int(p["unitCostCents"]) * qty
        sections[kind].append(row)
    return {"name": m.get("name", ""), "sections": sections,
            "totals": {"printedParts": n_print, "printedMass_g": round(mass, 1), "purchasedCostCents": cost,
                       "lines": sum(len(v) for v in sections.values())}}


def bom_markdown(b) -> str:
    out = [f"# Bill of materials: {b['name']}", ""]
    titles = {"printed": "Printed parts", "purchased": "Purchased parts", "fastener": "Fasteners",
              "electronic": "Electronics", "unclassified": "Unclassified (set a kind)"}
    for kind, rows in b["sections"].items():
        if not rows:
            continue
        out += [f"## {titles.get(kind, kind)}", ""]
        if kind == "printed":
            out += ["| Part | Qty | Material | Mass each | Mass source |", "|---|--:|---|--:|---|"]
            for r in rows:
                out.append(f"| {r['name']} | {r['qty']} | {r['material']} | "
                           f"{'' if r['mass_g'] is None else str(r['mass_g']) + ' g'} | {r['massSource']} |")
        else:
            out += ["| Item | Qty | Unit price | Source / notes |", "|---|--:|--:|---|"]
            for r in rows:
                price = "" if r.get("unitCostCents") is None else f"${r['unitCostCents'] / 100:.2f}"
                src = r.get("sourceUrl") or r.get("notes") or ""
                out.append(f"| {r['name']} | {r['qty']} | {price} | {src} |")
        out.append("")
    t = b["totals"]
    out.append(f"Printed: {t['printedParts']} parts, {t['printedMass_g']} g. "
               f"Purchased components: ${t['purchasedCostCents'] / 100:.2f} (reference prices).")
    return "\n".join(out) + "\n"


def bom_csv(b) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["kind", "id", "name", "qty", "material", "mass_g_each", "unit_cost_cents", "source", "notes"])
    for kind, rows in b["sections"].items():
        for r in rows:
            w.writerow([kind, r["id"], r["name"], r["qty"], r.get("material", ""), r.get("mass_g", ""),
                        r.get("unitCostCents", ""), r.get("sourceUrl", ""), r.get("notes", "")])
    return buf.getvalue()


def bom_lines(b) -> list:
    """The purchased, fastener and electronic rows as plain
    {name, quantity, notes, sourceUrl, unitCostCents} dicts, for any store
    or listing that takes a BOM."""
    out = []
    for kind in ("purchased", "electronic", "fastener"):
        for r in b["sections"].get(kind, []):
            line = {"name": r["name"], "quantity": r["qty"], "notes": r.get("notes", "")}
            if r.get("sourceUrl"):
                line["sourceUrl"] = r["sourceUrl"]
            if r.get("unitCostCents") is not None:
                line["unitCostCents"] = int(r["unitCostCents"])
            out.append(line)
    return out


# ------------------------------------------------------------------ steps ----

def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def steps(m) -> list:
    """Per step: parts built before (`before`), new parts with the offset that
    explodes them (`explode`, mm), how that offset was decided, the
    fasteners and their counts, tools and the cumulative counts."""
    built, out = [], []
    cum = {}
    for k, st in enumerate(m["steps"], 1):
        new = list(st.get("parts", []))
        meshes = {pid: mesh_of(m, _part(m, pid)) for pid in new if _part(m, pid)}
        solid = [pid for pid in built if mesh_of(m, _part(m, pid)) is not None]
        centre = (np.mean([mesh_of(m, _part(m, p)).bounds.mean(axis=0) for p in solid], axis=0)
                  if solid else None)
        exp, how = {}, {}
        dist_all = st.get("distance")
        for pid in new:
            mesh = meshes.get(pid)
            if mesh is None:
                continue
            size = float(np.ptp(mesh.bounds, axis=0).max())
            dist = float(dist_all if dist_all is not None else max(15.0, 0.8 * size))
            ov = (st.get("explode") or {}).get(pid)
            if ov is not None:
                exp[pid], how[pid] = np.asarray(ov, float).tolist(), "given"
            elif st.get("axis") is not None:
                exp[pid], how[pid] = (-_unit(st["axis"]) * dist).tolist(), "axis"
            elif centre is not None:
                d = mesh.bounds.mean(axis=0) - centre
                a = int(np.argmax(np.abs(d)))
                v = np.zeros(3)
                v[a] = np.sign(d[a]) or 1.0
                exp[pid], how[pid] = (v * dist).tolist(), "derived"
            else:
                exp[pid], how[pid] = [0.0, 0.0, 0.0], "first"
        fast = [{"id": f["id"], "name": (_part(m, f["id"]) or {}).get("name", f["id"]), "qty": int(f.get("qty", 1)),
                 "into": f.get("into")} for f in st.get("fasteners", [])]
        for f in fast:
            cum[f["id"]] = cum.get(f["id"], 0) + f["qty"]
        out.append({"n": k, "title": st.get("title", f"Step {k}"), "note": st.get("note", ""),
                    "tools": st.get("tools", []), "before": list(built), "new": new, "explode": exp,
                    "explodeBy": how, "fasteners": fast, "cumulativeFasteners": dict(cum)})
        built += [p for p in new if p not in built]
    return out


# --------------------------------------------------------------- rendering ----

def _three_backend():
    """docs/render3d.py (three.js in headless Chromium) when this is a repo
    checkout with node and Chromium, else None."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "..", "docs", "render3d.py")
    if not os.path.exists(path) or not shutil.which("node"):
        return None
    import importlib.util

    spec = importlib.util.spec_from_file_location("loadpath_render3d", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["loadpath_render3d"] = mod
    spec.loader.exec_module(mod)
    return mod


def _rgb(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _shift(mesh, off):
    mm = mesh.copy()
    mm.apply_translation(off)
    return mm


def _role(col):
    return "built" if tuple(col) == CLAY else "purchased" if tuple(col) == PURCHASED else "new"


def _decimated(mesh, limit):
    if len(mesh.faces) <= limit:
        return mesh
    try:
        return mesh.simplify_quadric_decimation(face_count=limit)
    except Exception:  # noqa: BLE001 - no fast_simplification: the shape matters more than the count
        return mesh


def _mpl_line_panel(ax, items, view, crease_deg=35.0):
    """Black-and-white line art with hidden lines removed: every triangle is
    filled white (new parts light grey, purchased parts a lighter grey) and
    the feature edges (creases, boundaries, silhouettes) are drawn in depth
    order with the fills, so a nearer face covers the lines behind it. New
    parts get a heavier line."""
    from matplotlib.collections import PolyCollection

    e, a = np.radians(view[0]), np.radians(view[1])
    fwd = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = _unit(np.cross(fwd, [0, 0, 1.0]))
    up = np.cross(right, fwd)
    elems, face_c, edge_c, lw, depth, pts_all = [], [], [], [], [], []
    for mesh, col, op in items:
        role = _role(col)
        mesh = mesh.copy()
        mesh.merge_vertices()       # STL corners are unshared: without this every edge reads as a boundary
        mesh = _decimated(mesh, 40000)
        V = np.asarray(mesh.vertices)
        F = np.asarray(mesh.faces)
        fill = {"new": 0.80, "built": 1.0, "purchased": 0.90}[role]
        width = {"new": 1.5, "built": 0.6, "purchased": 0.5}[role]
        tri = V[F]
        xy = np.stack([tri @ right, tri @ up], axis=-1)
        elems += list(xy)
        face_c += [(fill,) * 3 + (1.0,)] * len(F)
        edge_c += [(fill,) * 3 + (1.0,)] * len(F)
        lw += [0.4] * len(F)
        depth += list(tri.mean(axis=1) @ fwd)
        pts_all.append(xy.reshape(-1, 2))
        adj, ang = mesh.face_adjacency, mesh.face_adjacency_angles
        ed = mesh.face_adjacency_edges
        fn = np.asarray(mesh.face_normals) @ fwd
        sil = (fn[adj[:, 0]] * fn[adj[:, 1]]) < 0
        keep = (ang > np.radians(crease_deg)) | sil
        # boundary edges: edges used by one face
        import collections

        cnt = collections.Counter(map(tuple, np.sort(mesh.edges, axis=1).tolist()))
        bnd = np.array([k for k, c in cnt.items() if c == 1], int).reshape(-1, 2)
        segs = np.concatenate([V[ed[keep]], V[bnd]]) if len(bnd) else V[ed[keep]]
        if len(segs):
            p2 = np.stack([segs @ right, segs @ up], axis=-1)
            elems += list(p2)
            face_c += [(0, 0, 0, 0.0)] * len(p2)
            edge_c += [(0.05, 0.05, 0.05, 1.0)] * len(p2)
            lw += [width] * len(p2)
            depth += list(segs.mean(axis=1) @ fwd - 0.02 * max(1.0, np.ptp(V, axis=0).max()))
    if not elems:
        return
    o = np.argsort(-np.asarray(depth))
    ax.add_collection(PolyCollection([elems[i] for i in o], facecolors=[face_c[i] for i in o],
                                     edgecolors=[edge_c[i] for i in o], linewidths=[lw[i] for i in o],
                                     joinstyle="round", capstyle="round"))
    pts = np.concatenate(pts_all)
    lo, hi = pts.min(0), pts.max(0)
    c, r = (lo + hi) / 2, max(hi - lo) / 2 * 1.08
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_aspect("equal")
    ax.axis("off")


def _mpl_panel(ax, items, view):
    """Painter's-algorithm shaded triangles: the fallback when there is no
    three.js stack (CI, a bare install)."""
    from matplotlib.collections import PolyCollection

    e, a = np.radians(view[0]), np.radians(view[1])
    fwd = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = _unit(np.cross(fwd, [0, 0, 1.0]))
    up = np.cross(right, fwd)
    polys, cols, depth = [], [], []
    light = _unit([0.4, -0.5, 0.8])
    allp = []
    for mesh, col, op in items:
        f = np.asarray(mesh.faces)
        if len(f) > 6000:
            f = f[np.linspace(0, len(f) - 1, 6000).astype(int)]
        tri = np.asarray(mesh.vertices)[f]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        sh = 0.45 + 0.55 * np.abs(n @ light)
        xy = np.stack([tri @ right, tri @ up], axis=-1)
        polys.append(xy)
        cols.append(np.clip(np.outer(sh, col), 0, 1))
        depth.append(tri.mean(axis=1) @ fwd)
        allp.append(xy.reshape(-1, 2))
    if not polys:
        return
    polys, cols, depth = np.concatenate(polys), np.concatenate(cols), np.concatenate(depth)
    o = np.argsort(-depth)
    ax.add_collection(PolyCollection(polys[o], facecolors=cols[o], edgecolors="none"))
    pts = np.concatenate(allp)
    lo, hi = pts.min(0), pts.max(0)
    c, r = (lo + hi) / 2, max(hi - lo) / 2 * 1.08
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_aspect("equal")
    ax.axis("off")


def _render(panels, path, labels=None, size=(560, 480), backend="auto", style="line"):
    """panels: list of (view, [(mesh, rgb, opacity)], {center, span}). One image,
    side by side. style "line": black-and-white line art (the guide default);
    "render": shaded colour (three.js when available)."""
    r3 = _three_backend() if (backend in ("auto", "three") and style == "render") else None
    if r3 is not None:
        try:
            sc = r3.Scene(None, panel_size=size)
            for i, (view, items, box) in enumerate(panels):
                p = sc.panel((labels or [None] * len(panels))[i], view=view, **box)
                for mesh, col, op in items:
                    p.mesh(mesh, color=col, opacity=op)
            sc.render(path)
            return path
        except Exception as exc:  # noqa: BLE001 - no Chromium here: fall back and say so
            sys.stderr.write(f"three.js render failed ({exc}); using the plain renderer\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(size[0] * len(panels) / 100, size[1] / 100), dpi=100)
    axes = np.atleast_1d(axes)
    for i, (ax, (view, items, box)) in enumerate(zip(axes, panels)):
        (_mpl_line_panel if style == "line" else _mpl_panel)(ax, items, view)
        if labels and labels[i]:
            ax.set_title(labels[i], fontsize=11)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def render_steps(m, out_dir: str, backend="auto", view=(24, -58), style="line") -> list:
    """steps/NN.png per step in black-and-white line art (hidden lines removed;
    new parts pulled out along their explode offsets, heavier lines on a light
    grey fill, earlier parts white, purchased parts pale grey) and
    steps/NN-parts.png, one panel per new part labelled with its quantity.
    style="render" draws them shaded in colour instead. Steps with
    `"render": true` also get steps/NN-render.png, the assembly so far as a
    shaded render (sub-assemblies), and overview.png / finished.png are
    shaded renders of the whole build."""
    sl = steps(m)
    os.makedirs(os.path.join(out_dir, "steps"), exist_ok=True)
    paths = []
    # one camera for the whole guide: the box of the built assembly plus the pulled-out parts
    allm = [mesh_of(m, p) for p in m["parts"] if mesh_of(m, p) is not None and p.get("kind") != "fastener"]
    lo = np.min([x.bounds[0] for x in allm], axis=0)
    hi = np.max([x.bounds[1] for x in allm], axis=0)
    pad = max(s.get("distance", 0) or 0 for s in m["steps"]) if m["steps"] else 0
    centre, span = ((lo + hi) / 2).tolist(), float(np.ptp(np.stack([lo, hi]), axis=0).max() + 2.2 * pad + 20)
    for s in sl:
        items = []
        for pid in s["before"]:
            p = _part(m, pid)
            mesh = mesh_of(m, p)
            if mesh is not None:
                items.append((mesh, PURCHASED if p.get("kind") in ("purchased", "electronic") else CLAY, 1.0))
        for j, pid in enumerate(s["new"]):
            mesh = mesh_of(m, _part(m, pid))
            if mesh is not None:
                items.append((_shift(mesh, s["explode"].get(pid, [0, 0, 0])), _rgb(PALETTE[j % len(PALETTE)]), 1.0))
        img = os.path.join(out_dir, "steps", f"{s['n']:02d}.png")
        _render([(view, items, {"center": centre, "span": span})], img, backend=backend, style=style)
        paths.append(img)
        if m["steps"][s["n"] - 1].get("render"):
            done = [(mesh_of(m, _part(m, pid)), PURCHASED if _part(m, pid).get("kind") in ("purchased", "electronic") else CLAY, 1.0)
                    for pid in s["before"] + s["new"] if mesh_of(m, _part(m, pid)) is not None]
            _render([(view, done, {"center": centre, "span": span - 2.2 * pad})],
                    os.path.join(out_dir, "steps", f"{s['n']:02d}-render.png"), backend=backend, style="render")
        thumbs, labels = [], []
        for j, pid in enumerate(s["new"]):
            p = _part(m, pid)
            mesh = mesh_of(m, p)
            if mesh is None:
                continue
            lo2, hi2 = mesh.bounds
            thumbs.append((view, [(mesh, _rgb(PALETTE[j % len(PALETTE)]), 1.0)],
                           {"center": ((lo2 + hi2) / 2).tolist(), "span": float(np.ptp(mesh.bounds, axis=0).max() * 1.1 + 1)}))
            labels.append(f"{p.get('qty') or 1}x {p['name']}" if (p.get("qty") or 1) > 1 else p["name"])
        if thumbs:
            _render(thumbs, os.path.join(out_dir, "steps", f"{s['n']:02d}-parts.png"), labels, size=(260, 220),
                    backend=backend, style=style)
    whole = [(mesh_of(m, p), PURCHASED if p.get("kind") in ("purchased", "electronic") else CLAY, 1.0)
             for p in m["parts"] if mesh_of(m, p) is not None and p.get("kind") != "fastener"]
    if whole:
        for name, v in (("overview", view), ("finished", (18, 125))):
            _render([(v, whole, {"center": centre, "span": span - 2.2 * pad})], os.path.join(out_dir, name + ".png"),
                    backend=backend, style="render", size=(760, 520))
    return paths


def view_for_normal(normal, up_tilt=18.0):
    """(elevation, azimuth) in degrees for a camera looking down on `normal`
    (the side the feature faces), tilted a little so relief reads."""
    n = _unit(normal)
    el = float(np.degrees(np.arcsin(np.clip(n[2], -1, 1))))
    az = float(np.degrees(np.arctan2(n[1], n[0])))
    return (float(np.clip(el + up_tilt * (1 if el < 70 else 0), -85, 85)), az)


def closeups(m, out_dir: str, backend="auto") -> list:
    """A close-up of every mount and opening in the manifest's `closeups`
    (part, name, at, normal, span): the camera looks at the feature along
    its own normal, the rest of the assembly in grey for place."""
    res = []
    os.makedirs(os.path.join(out_dir, "closeups"), exist_ok=True)
    for i, c in enumerate(m.get("closeups", []), 1):
        part = _part(m, c["part"])
        mesh = mesh_of(m, part)
        items = [(mesh, CLAY, 1.0)]
        for q in m["parts"]:
            if q["id"] != c["part"] and q.get("kind") in ("purchased", "electronic", "printed") and mesh_of(m, q) is not None \
                    and np.linalg.norm(mesh_of(m, q).bounds.mean(axis=0) - np.asarray(c["at"])) < 4 * c.get("span", 40):
                items.append((mesh_of(m, q), PURCHASED, 0.35))
        slug = re.sub(r"[^a-z0-9]+", "-", c.get("name", f"closeup-{i}").lower()).strip("-")
        path = os.path.join(out_dir, "closeups", f"{i:02d}-{slug}.png")
        _render([(view_for_normal(c.get("normal", [0, 0, 1])), items, {"center": c["at"], "span": c.get("span", 40)})],
                path, [c.get("name")], size=(640, 480), backend=backend)
        res.append(path)
    return res


# ----------------------------------------------------------------- wiring ----

def _ports(w):
    ports = {}
    for n in w.get("nodes", []):
        for p in n.get("ports", []):
            ports[f"{n['id']}.{p['id']}"] = {"node": n["id"], **p}
    return ports


def wiring_report(w) -> dict:
    err, warn = [], []
    ports = _ports(w)
    nodes = {n["id"] for n in w.get("nodes", [])}
    used = {}
    for i, l in enumerate(w.get("links", []), 1):
        for end in ("a", "b"):
            if l[end] not in ports:
                err.append(f"link {i}: unknown port {l[end]!r}")
            else:
                used.setdefault(l[end], []).append(i)
        if l["a"] in ports and l["b"] in ports and l.get("kind") == "power":
            va, vb = ports[l["a"]].get("volts"), ports[l["b"]].get("volts")
            if va is not None and vb is not None and abs(va - vb) > 0.01:
                err.append(f"link {i}: power link {l['a']} ({va} V) to {l['b']} ({vb} V): rails differ")
    for pid, ls in used.items():
        if len(ls) > 1 and not ports.get(pid, {}).get("multi"):
            warn.append(f"port {pid} is on {len(ls)} links ({ls}); mark it `multi` if that is a splice or bus")
    for pid, p in ports.items():
        if pid not in used and not p.get("optional"):
            warn.append(f"port {pid} is not connected")
    if w.get("root") and w["root"] not in nodes:
        err.append(f"wiring root {w['root']!r} is not a node")
    return {"errors": err, "warnings": warn}


def wiring_table(w) -> list:
    out = []
    for l in w.get("links", []):
        out.append({"from": l["a"], "to": l["b"], "kind": l.get("kind", "signal"), "net": l.get("net", ""),
                    "wire": l.get("wire", ""), "length_mm": l.get("length_mm"), "connector": l.get("connector", "")})
    return out


def _layers(w):
    nodes = [n["id"] for n in w.get("nodes", [])]
    adj = {n: set() for n in nodes}
    for l in w.get("links", []):
        a, b = l["a"].split(".")[0], l["b"].split(".")[0]
        if a in adj and b in adj:
            adj[a].add(b)
            adj[b].add(a)
    root = w.get("root") or (nodes[0] if nodes else None)
    depth, q = {root: 0}, [root]
    while q:
        x = q.pop(0)
        for y in sorted(adj.get(x, ())):
            if y not in depth:
                depth[y] = depth[x] + 1
                q.append(y)
    for n in nodes:
        depth.setdefault(n, max(depth.values(), default=0) + 1)
    return depth


def wiring_svg(m_or_w) -> str:
    """A connection diagram as an SVG: components in columns by hops from the
    root, ports down each side, wires as elbows coloured by kind (power red,
    ground black, bus blue, data green, signal amber), the wire label on each,
    the rail voltage on power ports."""
    w = m_or_w.get("wiring", m_or_w)
    nodes = {n["id"]: n for n in w.get("nodes", [])}
    depth = _layers(w)
    cols = {}
    for n in w["nodes"]:
        cols.setdefault(depth[n["id"]], []).append(n["id"])
    W_BOX, GAP_X, ROW_H, HEAD = 190, 120, 22, 30
    pos, ports_xy = {}, {}
    x0, ymax = 40, 0
    for c in sorted(cols):
        y = 60
        for nid in cols[c]:
            n = nodes[nid]
            ps = n.get("ports", [])
            h = HEAD + ROW_H * max(len(ps), 1) + 10
            x = x0 + c * (W_BOX + GAP_X)
            pos[nid] = (x, y, h)
            for i, p in enumerate(ps):
                py = y + HEAD + ROW_H * i + ROW_H / 2
                # a port faces the neighbour it links toward: right if that is further along, else left
                ports_xy[f"{nid}.{p['id']}"] = (x, x + W_BOX, py)
            y += h + 30
        ymax = max(ymax, y)
    width = x0 * 2 + (max(cols) + 1) * W_BOX + max(cols) * GAP_X
    legend_y = ymax + 10
    height = legend_y + 40
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           f'font-family="Helvetica, Arial, sans-serif" font-size="12">',
           f'<rect width="{width}" height="{height}" fill="#fff"/>',
           f'<text x="{x0}" y="30" font-size="18" font-weight="bold">{html.escape(w.get("title", "Wiring"))}</text>']
    lanes = {}
    for i, l in enumerate(w.get("links", [])):
        if l["a"] not in ports_xy or l["b"] not in ports_xy:
            continue
        ax0, ax1, ay = ports_xy[l["a"]]
        bx0, bx1, by = ports_xy[l["b"]]
        na, nb = l["a"].split(".")[0], l["b"].split(".")[0]
        if depth[na] <= depth[nb]:
            sx, sy, ex, ey = ax1, ay, bx0, by
        else:
            sx, sy, ex, ey = ax0, ay, bx1, by
        if depth[na] == depth[nb]:
            sx, ex = ax1, bx1
        lane = lanes.setdefault((min(depth[na], depth[nb]), max(depth[na], depth[nb])), [0])
        mx = (sx + ex) / 2 + (lane[0] - 2) * 7 if depth[na] != depth[nb] else max(sx, ex) + 14 + lane[0] * 8
        lane[0] += 1
        col = LINK_KINDS.get(l.get("kind", "signal"), "#888")
        out.append(f'<path d="M{sx:.1f},{sy:.1f} H{mx:.1f} V{ey:.1f} H{ex:.1f}" fill="none" stroke="{col}" '
                   f'stroke-width="2.2" stroke-linejoin="round"/>')
        lab = " ".join(str(x) for x in (l.get("net"), l.get("wire")) if x)
        if lab:
            out.append(f'<text x="{(sx + mx) / 2:.1f}" y="{sy - 4:.1f}" font-size="10" fill="#444" '
                       f'text-anchor="middle">{html.escape(lab)}</text>')
    for nid, (x, y, h) in pos.items():
        n = nodes[nid]
        out.append(f'<rect x="{x}" y="{y}" width="{W_BOX}" height="{h}" rx="6" fill="#f4f5f7" stroke="#333" stroke-width="1.4"/>')
        out.append(f'<text x="{x + 10}" y="{y + 20}" font-weight="bold" font-size="13">{html.escape(n.get("label", nid))}</text>')
        for i, p in enumerate(n.get("ports", [])):
            py = y + HEAD + ROW_H * i + ROW_H / 2
            label = p.get("label", p["id"]) + (f" {p['volts']:g} V" if p.get("volts") is not None else "")
            out.append(f'<circle cx="{x}" cy="{py}" r="3.5" fill="#333"/><circle cx="{x + W_BOX}" cy="{py}" r="3.5" fill="#333"/>')
            out.append(f'<text x="{x + W_BOX / 2}" y="{py + 4}" text-anchor="middle" fill="#222">{html.escape(label)}</text>')
    lx = x0
    for k, c in LINK_KINDS.items():
        out.append(f'<line x1="{lx}" y1="{legend_y + 14}" x2="{lx + 26}" y2="{legend_y + 14}" stroke="{c}" stroke-width="3"/>'
                   f'<text x="{lx + 32}" y="{legend_y + 18}">{k}</text>')
        lx += 100
    out.append("</svg>")
    return "\n".join(out)


def from_kicad_netlist(path: str) -> dict:
    """A wiring spec from a KiCad netlist (.net, the s-expression export):
    one node per component, one port per pin, one link between consecutive
    pins of a net (a daisy chain along the net's own pin order; a net of
    N pins gives N-1 links). Net names containing GND, VCC, +5V, +12V ... are
    kinded power / gnd; others signal."""
    from .kicad import parse_sexpr

    with open(path) as fh:
        tree = parse_sexpr(fh.read())

    def find(node, key):
        return [c for c in node if isinstance(c, list) and c and c[0] == key]

    comps = find(find(tree, "components")[0], "comp") if find(tree, "components") else []
    nodes = {}
    for c in comps:
        ref = str(find(c, "ref")[0][1])
        val = find(c, "value")
        nodes[ref] = {"id": ref, "label": f"{ref} {val[0][1] if val else ''}".strip(), "ports": []}
    links = []
    for net in find(find(tree, "nets")[0], "net") if find(tree, "nets") else []:
        name = str(find(net, "name")[0][1])
        pins = [(str(find(n, "ref")[0][1]), str(find(n, "pin")[0][1])) for n in find(net, "node")]
        low = name.upper()
        kind = "gnd" if "GND" in low else "power" if re.search(r"VCC|VDD|VBUS|[+]?\d+V\d*|VIN", low) else "signal"
        volts = None
        mv = re.search(r"([0-9]+(?:\.[0-9]+)?)V", low.replace("V", "V"))
        if kind == "power" and mv:
            volts = float(mv.group(1))
        for ref, pin in pins:
            if ref in nodes and not any(p["id"] == pin for p in nodes[ref]["ports"]):
                port = {"id": pin, "multi": len(pins) > 2}
                if volts is not None:
                    port["volts"] = volts
                nodes[ref]["ports"].append(port)
        for (ra, pa), (rb, pb) in zip(pins, pins[1:]):
            if ra in nodes and rb in nodes:
                links.append({"a": f"{ra}.{pa}", "b": f"{rb}.{pb}", "kind": kind, "net": name})
    return {"title": os.path.basename(path), "nodes": list(nodes.values()), "links": links}


# ------------------------------------------------------------------ guide ----

def fastener_svg(spec: dict, scale: float = 5.0) -> str:
    """A screw icon at the spec's real proportions: head 1.7 d wide and 0.6 d
    high, shank `length` long, `diameter` thick (mm, drawn at `scale` px/mm)."""
    d = float(spec.get("diameter") or 3)
    L = float(spec.get("length") or 8)
    hw, hh = 1.7 * d * scale, 0.6 * d * scale
    sw, sl = d * scale, L * scale
    W, H = max(hw, sw) + 8, hh + sl + 8
    cx = W / 2
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.0f}" height="{H:.0f}" viewBox="0 0 {W:.0f} {H:.0f}">'
            f'<rect x="{cx - hw / 2:.1f}" y="4" width="{hw:.1f}" height="{hh:.1f}" rx="2" fill="#555"/>'
            f'<rect x="{cx - sw / 2:.1f}" y="{4 + hh:.1f}" width="{sw:.1f}" height="{sl:.1f}" fill="#999" stroke="#555"/></svg>')


def _img(path, cls=""):
    return f'<img class="{cls}" src="{_b64png(path)}">' if os.path.exists(path) else ""


def _b64png(path):
    with open(path, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode()


CSS = """
@page { size: A4 landscape; margin: 10mm }
body { font-family: Helvetica, Arial, sans-serif; margin: 0; color: #111; background: #fff }
.page { page-break-after: always; padding: 14px 24px; max-width: 1100px; margin: 0 auto; }
h1 { font-size: 30px; margin: 0 0 6px } h2 { font-size: 20px }
.step { display: grid; grid-template-columns: 90px 1fr 260px; gap: 18px; align-items: start; min-height: 520px }
.num { font-size: 84px; font-weight: 800; line-height: 1 }
.main img { width: 100%; border: 2px solid #111; border-radius: 6px }
.side img { width: 100%; } .side .box { border: 2px solid #111; border-radius: 6px; padding: 8px; margin-bottom: 10px }
.fast { display: flex; align-items: center; gap: 10px; margin: 6px 0 } .fast b { font-size: 22px }
.inset { width: 55%; margin-top: 8px; border: 1px solid #bbb } .note { font-size: 14px; color: #333 } .tool { display: inline-block; border: 1px solid #111; border-radius: 4px; padding: 1px 6px; margin: 2px; font-size: 12px }
table { border-collapse: collapse; width: 100% } td, th { border-bottom: 1px solid #ccc; padding: 4px 8px; text-align: left; font-size: 13px }
.warn { color: #a33 }
"""


def guide_html(m, out_dir: str, render: bool = True, backend="auto") -> str:
    """out_dir/guide.html: cover, parts and fasteners overview, one page per
    step (the picture, the new parts with quantities, the fasteners with icon
    and count, tools), wiring, BOM. Self-contained; images embedded."""
    os.makedirs(out_dir, exist_ok=True)
    sl = steps(m)
    b = bom(m)
    if render:
        render_steps(m, out_dir, backend=backend)
    pages = [f'<div class="page"><h1>{html.escape(m.get("name", "Assembly"))}</h1>'
             f'<p>{html.escape(m.get("version", ""))} &middot; {len(sl)} steps &middot; '
             f'{b["totals"]["printedParts"]} printed parts, {b["totals"]["printedMass_g"]} g</p>'
             f'{_overview_table(m)}</div>']
    ov = os.path.join(out_dir, "overview.png")
    if os.path.exists(ov):
        pages.insert(0, f'<div class="page"><h1>{html.escape(m.get("name", "Assembly"))}</h1>'
                        f'<img src="{_b64png(ov)}" style="width:100%"></div>')
    for s in sl:
        img = os.path.join(out_dir, "steps", f"{s['n']:02d}.png")
        thumbs = os.path.join(out_dir, "steps", f"{s['n']:02d}-parts.png")
        fast = "".join(
            f'<div class="fast">{fastener_svg(_part(m, f["id"]) or {})}<b>{f["qty"]}x</b>'
            f'<span>{html.escape(f["name"])}{" into " + html.escape((_part(m, f["into"]) or {}).get("name", f["into"])) if f["into"] else ""}</span></div>'
            for f in s["fasteners"])
        rimg = _img(os.path.join(out_dir, "steps", f"{s['n']:02d}-render.png"), "inset")
        tools = "".join(f'<span class="tool">{html.escape(t)}</span>' for t in s["tools"])
        pages.append(
            f'<div class="page"><div class="step"><div class="num">{s["n"]}</div>'
            f'<div class="main">{f"<img src={chr(34)}{_b64png(img)}{chr(34)}>" if os.path.exists(img) else ""}'
            f'{rimg}'
            f'<p class="note"><b>{html.escape(s["title"])}</b> {html.escape(s["note"])}</p></div>'
            f'<div class="side">{f"<div class={chr(34)}box{chr(34)}><img src={chr(34)}{_b64png(thumbs)}{chr(34)}></div>" if os.path.exists(thumbs) else ""}'
            f'{f"<div class={chr(34)}box{chr(34)}>{fast}</div>" if fast else ""}{tools}</div></div></div>')
    fin = os.path.join(out_dir, "finished.png")
    if os.path.exists(fin):
        pages.append(f'<div class="page"><h2>Done</h2><img src="{_b64png(fin)}" style="width:100%"></div>')
    w = m.get("wiring")
    if w:
        rows = "".join(f'<tr><td>{html.escape(r["from"])}</td><td>{html.escape(r["to"])}</td><td>{r["kind"]}</td>'
                       f'<td>{html.escape(str(r["wire"]))}</td><td>{r["length_mm"] or ""}</td></tr>' for r in wiring_table(w))
        pages.append(f'<div class="page"><h2>Wiring</h2>{wiring_svg(m)}<table><tr><th>From</th><th>To</th><th>Kind</th>'
                     f'<th>Wire</th><th>mm</th></tr>{rows}</table></div>')
    pages.append(f'<div class="page"><h2>Bill of materials</h2>{_bom_table(b)}</div>')
    doc = (f'<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(m.get("name", "Guide"))}</title>'
           f'<style>{CSS}</style></head><body>{"".join(pages)}</body></html>')
    path = os.path.join(out_dir, "guide.html")
    with open(path, "w") as fh:
        fh.write(doc)
    return path


def _overview_table(m):
    rows = []
    for p in m["parts"]:
        if p.get("kind") == "fastener":
            continue
        rows.append(f'<tr><td>{html.escape(p["name"])}</td><td>{p.get("kind")}</td><td>{p.get("qty") or 1}</td></tr>')
    fs = "".join(f'<tr><td>{html.escape(_part(m, r["id"])["name"])}</td><td>fastener</td><td>{r["used"]}</td></tr>'
                 for r in _fastener_use(m).values())
    return f'<h2>Before you start</h2><table><tr><th>Part</th><th>Kind</th><th>Qty</th></tr>{"".join(rows)}{fs}</table>'


def _bom_table(b):
    out = []
    for kind, rows in b["sections"].items():
        if not rows:
            continue
        out.append(f"<h3>{kind}</h3><table><tr><th>Item</th><th>Qty</th><th>Detail</th></tr>")
        for r in rows:
            det = (f'{r.get("material", "")} {r["mass_g"]} g' if kind == "printed" and r.get("mass_g") is not None
                   else html.escape(str(r.get("notes") or r.get("sourceUrl") or "")))
            out.append(f'<tr><td>{html.escape(r["name"])}</td><td>{r["qty"]}</td><td>{det}</td></tr>')
        out.append("</table>")
    return "".join(out)


def guide_pdf(html_path: str) -> str | None:
    """guide.pdf next to the HTML, printed by headless Chromium through Node's
    Playwright; None when that stack is not there."""
    if not shutil.which("node"):
        return None
    pdf = os.path.splitext(html_path)[0] + ".pdf"
    js = ("const {chromium}=require('playwright');(async()=>{const b=await chromium.launch();const p=await b.newPage();"
          "await p.goto('file://'+process.argv[1]);await p.pdf({path:process.argv[2],landscape:true,format:'A4',"
          "printBackground:true});await b.close()})()")
    r = subprocess.run(["node", "-e", js, os.path.abspath(html_path), os.path.abspath(pdf)], capture_output=True, text=True)
    return pdf if r.returncode == 0 and os.path.exists(pdf) else None


# ------------------------------------------------------------------- hero ----

_BLENDER = '''# Run: blender -b -P hero.py   (Blender 3.6+ / 4.x). Writes OUT as a 1920x1080 Cycles render.
import bpy, math, os
from mathutils import Vector

OUT = {out!r}
PARTS = {parts!r}          # [(stl path, (r, g, b), roughness, metallic)]
SAMPLES = {samples}

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = SAMPLES
sc.cycles.use_denoising = True
sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
sc.render.film_transparent = False
sc.view_settings.view_transform = "Filmic" if "Filmic" in bpy.types.ColorManagedViewSettings.bl_rna.properties["view_transform"].enum_items.keys() else "Standard"

lo = Vector((1e9,) * 3); hi = Vector((-1e9,) * 3)
for path, rgb, rough, metal in PARTS:
    if hasattr(bpy.ops.wm, "stl_import"):
        bpy.ops.wm.stl_import(filepath=path)
    else:
        bpy.ops.import_mesh.stl(filepath=path)
    ob = bpy.context.selected_objects[0]
    mat = bpy.data.materials.new(os.path.basename(path)); mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
    ob.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    for c in ob.bound_box:
        w = ob.matrix_world @ Vector(c)
        lo = Vector(min(a, b_) for a, b_ in zip(lo, w)); hi = Vector(max(a, b_) for a, b_ in zip(hi, w))

centre = (lo + hi) / 2; size = (hi - lo).length
# ground that only catches the shadow
bpy.ops.mesh.primitive_plane_add(size=size * 8, location=(centre.x, centre.y, lo.z - 0.2))
gr = bpy.context.object; gr.is_shadow_catcher = True
# world and key / fill / rim lights
world = bpy.data.worlds.new("w"); sc.world = world; world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.93, 0.94, 0.96, 1); world.node_tree.nodes["Background"].inputs[1].default_value = 0.9
def area(loc, energy, sz):
    bpy.ops.object.light_add(type="AREA", location=loc); l = bpy.context.object
    l.data.energy = energy; l.data.size = sz
    d = centre - l.location; l.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
area(centre + Vector((size * 1.2, -size * 1.4, size * 1.4)), 2.2e5 * (size / 300) ** 2, size * 0.9)
area(centre + Vector((-size * 1.6, -size * 0.6, size * 0.7)), 0.8e5 * (size / 300) ** 2, size * 1.1)
area(centre + Vector((-size * 0.3, size * 1.6, size * 0.9)), 1.2e5 * (size / 300) ** 2, size * 0.8)
# camera: 3/4 view, 16:9, the box fits with margin
bpy.ops.object.camera_add(location=centre + Vector((size * 1.05, -size * 1.25, size * 0.75))); cam = bpy.context.object
cam.data.lens = 70
cam.rotation_euler = (centre - cam.location).to_track_quat("-Z", "Y").to_euler()
sc.camera = cam
dist = (cam.location - centre).length
cam.data.lens = 36 * dist / (size * 1.25)   # sensor 36 mm: frame the bounding diagonal with margin
sc.render.filepath = OUT
bpy.ops.render.render(write_still=True)
'''


def blender_script(m, out_dir: str, samples: int = 96, only: list | None = None) -> str:
    """out_dir/hero.py: a Blender Cycles script that imports every part's mesh
    (placement applied; printed parts in the clay colour, purchased dark, one
    scene) and renders 1920x1080 to out_dir/hero-raw.png with a shadow-catcher
    ground and three area lights. Run `blender -b -P hero.py`, then
    `overlay_stats` writes the stats lower right (hero.png). The script is not
    run here; Blender is not a dependency."""
    os.makedirs(os.path.join(out_dir, "hero-meshes"), exist_ok=True)
    parts = []
    for p in m["parts"]:
        mesh = mesh_of(m, p)
        if mesh is None or p.get("kind") == "fastener" or (only and p["id"] not in only):
            continue
        f = os.path.abspath(os.path.join(out_dir, "hero-meshes", p["id"] + ".stl"))
        mesh.export(f)
        printed = p.get("kind") == "printed"
        parts.append((f, CLAY if printed else PURCHASED, 0.55 if printed else 0.35, 0.0 if printed else 0.6))
    path = os.path.join(out_dir, "hero.py")
    with open(path, "w") as fh:
        fh.write(_BLENDER.format(out=os.path.abspath(os.path.join(out_dir, "hero-raw.png")), parts=parts, samples=samples))
    compile(open(path).read(), path, "exec")
    return path


def hero_render(m, out_dir: str, stats: list | None = None, size=(3840, 2160), only: list | None = None,
                quality: str = "final", view=(24, -58)) -> str | None:
    """out_dir/hero.png: the whole assembly (printed parts clay, purchased dark, fasteners left out as in
    blender_script) rendered in process by loadpath.fastrender (Embree: ambient occlusion, soft shadow,
    ground shadow; ~3 s at 4K, no Blender or browser), stats lower right when `stats` is given
    (overlay_stats). None when embreex is not installed (`pip install loadpath[raytrace]`) or there is no mesh.
    Not the Cycles look: a white studio, not Blender's grey world."""
    from . import fastrender

    if not fastrender.available():
        return None
    items = []
    for p in m["parts"]:
        mesh = mesh_of(m, p)
        if mesh is None or p.get("kind") == "fastener" or (only and p["id"] not in only):
            continue
        items.append((mesh, CLAY if p.get("kind") == "printed" else PURCHASED))
    if not items:
        return None
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "hero.png")
    fastrender.render(items, out, size=size, view=view, quality=quality)
    return overlay_stats(out, stats, out) if stats else out


def overlay_stats(png: str, lines: list, out: str | None = None) -> str:
    """Stats lower right on a render (right-aligned, white text over a soft dark
    plate), e.g. ["9.0 g", "SF 2.95", "PET-CF"]."""
    from PIL import Image, ImageDraw, ImageFont

    im = Image.open(png).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    sz = max(18, im.height // 32)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", sz)
    except OSError:
        font = ImageFont.load_default()
    pad = sz
    widths = [d.textlength(t, font=font) for t in lines]
    w, h = max(widths, default=0) + 2 * pad, len(lines) * int(sz * 1.35) + pad
    x1, y1 = im.width - pad, im.height - pad
    d.rounded_rectangle([x1 - w, y1 - h, x1, y1], radius=pad // 2, fill=(15, 18, 24, 170))
    for i, t in enumerate(lines):
        d.text((x1 - pad - widths[i], y1 - h + pad // 2 + i * int(sz * 1.35)), t, font=font, fill=(255, 255, 255, 255))
    res = Image.alpha_composite(im, ov).convert("RGB")
    out = out or png.replace("-raw", "")
    res.save(out)
    return out


# -------------------------------------------------------------------- all ----

def write_all(m, out_dir: str, render: bool = True, backend="auto", pdf: bool = True) -> dict:
    """Everything the manifest supports into out_dir; refuses (raises) when
    `check` finds errors. Returns what was written."""
    rep = check(m)
    if rep["errors"]:
        raise ValueError("manifest has errors:\n  " + "\n  ".join(rep["errors"]))
    os.makedirs(out_dir, exist_ok=True)
    wrote = {"warnings": rep["warnings"]}
    b = bom(m)
    for name, text in (("bom.md", bom_markdown(b)), ("bom.csv", bom_csv(b)), ("bom.json", json.dumps({"bom": b, "lines": bom_lines(b)}, indent=1))):
        with open(os.path.join(out_dir, name), "w") as fh:
            fh.write(text)
        wrote[name] = os.path.join(out_dir, name)
    with open(os.path.join(out_dir, "steps.json"), "w") as fh:
        json.dump(steps(m), fh, indent=1)
    if m.get("wiring"):
        with open(os.path.join(out_dir, "wiring.svg"), "w") as fh:
            fh.write(wiring_svg(m))
        with open(os.path.join(out_dir, "wiring.json"), "w") as fh:
            json.dump(wiring_table(m["wiring"]), fh, indent=1)
        wrote["wiring.svg"] = os.path.join(out_dir, "wiring.svg")
    if m["steps"]:
        wrote["guide.html"] = guide_html(m, out_dir, render=render, backend=backend)
        if pdf and render:
            wrote["guide.pdf"] = guide_pdf(wrote["guide.html"])
    if render and m.get("closeups"):
        wrote["closeups"] = closeups(m, out_dir, backend=backend)
    if any(mesh_of(m, p) is not None for p in m["parts"]):
        wrote["hero.py"] = blender_script(m, out_dir)
        if render and hero_render(m, out_dir, quality="preview"):
            wrote["hero.png"] = os.path.join(out_dir, "hero.png")
    return wrote
