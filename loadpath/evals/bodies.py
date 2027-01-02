"""How good are the bodies `loadpath enclosure` made from a form and a parts list? One row a product, nothing designed here.

    python -m loadpath.evals.bodies OUT_DIR... [--json all.json] [--no-pictures] [--like BEFORE/bodies/body.json]

OUT_DIR is what `loadpath enclosure --run` wrote, or a folder with such folders in it. The table goes to stdout, so a CI log
carries it. `OUT_DIR/bodies/` gets `body.json` and a close-up of every opening, snap pocket and seat, with one sheet of them
all. The cameras follow the brief (the opening's own cut, each component's box), not the part that came out; `--like` takes
them from an earlier `body.json`, for the same view where a component has moved.

The columns stand in the order they are read (issue 232). A product is finished when all seven pass, and the first that does not is
what to fix, whatever comes after it:

1. ragged: one body a part (`interior`, pieces); clean rims round openings and snap pockets and no torn edge or chips
   round a kept region (`enclosure.delivered_surface`: `rimcheck`, `transitions`)
2. joints: no bare plate past what it can carry (`transitions`)
3. surface: the delivered STEP against Class A, flat faces and G2 (`surfaceread`, with what `loadpath surface-check` runs)
   Every finding counts, not the worst eight of a kind. An edge where the exterior, as it was given, has a plain round run from arc to flat is
   the designer's own: it is counted under the table and fails nothing (`surfaceread.as_given`, read from the given form; decided by the
   project's owner, 2027-01-02). That is all it covers. Every surface loadpath makes has to be smooth, the inner wall's corners included,
   also where they are the exact offset of those rounds; a gap or a break in tangent fails wherever it is
4. drawn: the exterior (`enclosure.exterior_check`, as the run recorded it), every kept region (`drawncheck`), and how far each
   delivered opening's outline is from the one meant, in mm (`outline`, here)
5. inside: `interior.grade`, what must pass first, and `retention` as the run recorded it. The process limits are in it (`processcheck`),
   and a fit it leaves undecided (docs/FIT.md) is not read
6. strength: the safety factor the run read, or a switch's or grip's own targets, against the goal
7. wiring: room for every plug, finger and lead (`interior`, wiring). A brief that lists no wire has not said how its parts are
   connected, so it is unmeasured, also where a pair of leads was assumed for its cell and they fit. The one exception is a product
   that needs no lead: `wiringneeds` has read every part, asks about none, and finds all that take current joined already by solder or
   their own contacts. It passes, and the table says so in words

A second table gives docs/FIT.md's six answers: for each question, the worst any part got and how many got it.

Then plastic against a plain ribbed shell for the same loads (`skinribs`, where the run sized one) and the maker's own (where
`original/product.json` is beside the folder), the empty part of the cavity, time and memory (from a log of `/usr/bin/time -v`
beside the folder). They compare finished bodies; on an unfinished one they stand in brackets. Nothing is weighed or added up. A
reading that cannot be made says "unmeasured", never pass.

`outline`: walk the edge of the cut the opening was meant to make (`spec.skin_openings`: the port the exterior has drawn, else the
opening's own shape), at depths through the skin, and see how far along its normal the delivered edge is. Where the exterior itself has no
wall behind the edge (a flared mouth, a curved side) nothing is read. The limit is TOLERANCE of `exterior_check`, since a drawn port
is part of the exterior. A USB-C plug is a slot with round ends, so an opening for one is also read against such a slot of the same size
(`cornersMm`): that fails where loadpath chose the shape, and is only said where the exterior has a square port drawn. Issue 225
brings the library's own reading of this, which replaces it.

Checked on 2026-12-31 on a wall with exact, square-for-round, wide and part-closed holes (tests/test_bodies.py), and
on 23 openings of four makers' own housings (evals/interiors): 17 read under 0.03 mm; the other six are where the maker's hole is rounder or
smaller than our brief draws it. By eye against the close-ups of the baseline on issue 232.
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np

STEP = 0.1               # mm between readings along an outline
TOLERANCE = 0.05         # mm: enclosure.exterior_check's, the same promise about the same surface
REACH = 3.0              # mm out from the drawn edge the delivered one is looked for
RUN = 9                  # readings side by side (0.9 mm): fewer than half of them over 1 mm from the rest look into the seam of two halves
GATES = ("ragged", "joints", "surface", "drawn", "inside", "strength", "wiring")


def _json(path):
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        return json.load(fh)


def folders(path: str) -> list[str]:
    """The enclosure folders at or below `path`: a brief and the study made from it."""
    found = [os.path.dirname(p) for p in glob.glob(os.path.join(glob.escape(path), "**", "brief.json"), recursive=True)]
    return sorted(d for d in found if glob.glob(os.path.join(glob.escape(d), "*.study.json")))


def _gate(rows, unread=()):
    """One column from its readings, [(ok, what)]: any fail fails it, then anything not read leaves it unmeasured."""
    bad = [w for ok, w in rows if not ok]
    v = "fail" if bad else "unmeasured" if unread or not rows else "pass"
    return {"verdict": v, "fails": bad, "unmeasured": list(unread) or ([] if rows else ["nothing to read"])}


def _wiring(product, measure):
    """The wiring column (module docstring), from interior's own measure of it."""
    rows = measure.get("rows", [])
    none = next((q["noLead"] for q in rows if q.get("noLead")), None)               # wiringneeds.no_lead: every part read, and one set already
    said = product.get("wires") or any(c.get("mates") for c in product["components"]) or none
    g = _gate([(q["verdict"] != "fail", f"{q['subject']}: {q['why']}") for q in rows if q["verdict"] in ("pass", "warn", "fail")],
              ([] if said else ["no wires listed (`wires`, docs/WIRES.md)"]) + [f"{q['subject']}: {q['why']}" for q in rows if q["verdict"] == "unmeasured"])
    return {**g, "says": none} if none and g["verdict"] == "pass" else g


def outline(part, cut, exterior, inward: str, skin: float) -> dict | None:
    """How far the hole in `part` is from `cut` (both meshes), mm: {"worst", "wide", "into", "at", "points"}; None where no edge can
    be read. `wide`: the part's edge stands back from the cut's; `into`: it stands in it."""
    from scipy.ndimage import maximum_filter1d, median_filter
    from shapely.geometry import Polygon

    from ..transitions import _Rays

    ax, sign = "xyz".index(inward[1]), 1.0 if inward[0] == "+" else -1.0
    flat, into = [k for k in range(3) if k != ax], np.eye(3)[ax] * sign
    rays, outside, rows = _Rays(part), _Rays(exterior), []
    lo, hi = cut.bounds[:, ax]
    start = (lo if sign > 0 else hi) - 0.5 * sign
    for z in np.arange(lo + 0.1 * skin, hi, 0.2 * skin):
        sec = cut.section(np.eye(3)[ax], np.eye(3)[ax] * z)
        for loop in (sec.discrete if sec is not None else []):
            p = Polygon(np.asarray(loop)[:, flat])
            if not p.is_valid or p.area < 0.1:
                continue
            ring = p.exterior
            s = np.arange(0, ring.length, STEP)
            a, b = (np.array([ring.interpolate((q + d) % ring.length).coords[0] for q in s]) for d in (-1e-3, 1e-3))
            t = (b - a) / np.maximum(np.linalg.norm(b - a, axis=1), 1e-9)[:, None]
            n = np.stack([t[:, 1], -t[:, 0]], 1) * (1 if ring.is_ccw else -1)
            back = min(1.0, 0.8 * p.area / ring.length)                         # never past the middle of a slot
            P, N = np.full((len(s), 3), z), np.zeros((len(s), 3))
            P[:, flat], N[:, flat] = (a + b) / 2, n
            Q = P + 0.15 * N
            Q[:, ax] = start
            under = np.abs(z - start) - outside(Q, np.tile(into, (len(Q), 1)))[0]
            real = (under > 0.05) & (under < 0.9 * skin)                          # the wall under the exterior is here
            far, inside = rays(P - back * N, N)
            v = np.where(inside, -back, np.minimum(far - back, REACH))
            level = median_filter(v, RUN, mode="wrap")
            seam = maximum_filter1d((np.abs(v - level) > 1.0).astype(int), 5, mode="wrap") > 0         # a corner peaks, a seam jumps
            v = np.where(real, np.where(seam, level, v), np.nan)
            rows.append(np.column_stack([P, v]))
    R = np.concatenate(rows) if rows else np.zeros((0, 4))
    R = R[np.isfinite(R[:, 3])]
    if len(R) < RUN:
        return None
    k = int(np.abs(R[:, 3]).argmax())
    return {"worst": round(float(abs(R[k, 3])), 3), "wide": round(float(max(R[:, 3].max(), 0)), 3), "into": round(float(max(-R[:, 3].min(), 0)), 3),
            "at": R[k, :3].round(2).tolist(), "points": len(R)}


def corners(cut, inward: str) -> float:
    """How far a cut's outline is from a slot with round ends of the same width and height, mm."""
    from shapely.geometry import LineString, Polygon

    ax = "xyz".index(inward[1])
    sec = cut.section(np.eye(3)[ax], cut.bounds.mean(0))
    p = Polygon(max(sec.discrete, key=len)[:, [k for k in range(3) if k != ax]])
    x0, y0, x1, y1 = p.bounds
    w, h, cx, cy = x1 - x0, y1 - y0, (x0 + x1) / 2, (y0 + y1) / 2
    r, along = min(w, h) / 2, max(w, h) / 2 - min(w, h) / 2
    slot = LineString([(cx - along * (w > h), cy - along * (h >= w)), (cx + along * (w > h) + 1e-6, cy + along * (h >= w) + 1e-6)]).buffer(r, quad_segs=32)
    return round(float(p.exterior.hausdorff_distance(slot.exterior)), 2)


def _openings(raw, base, exterior, product, brief):
    """[{"id", "tool", "inward", "at", "drawn", "for"}]: each opening of the brief as the cut it was meant to make, the level of the
    outside round it, whether the exterior has it drawn, and the kind of connector that shows in it."""
    from ..shapes import shape_from_spec
    from ..spec import drawn_aperture, skin_openings
    from ..surfaceread import _level, _tool

    said, out, shows = raw.get("skin"), [], {}
    given = (said.get("openings") or []) if isinstance(said, dict) else []
    first = len((brief.get("skin") or {}).get("openings") or []) if isinstance(brief.get("skin"), dict) else 0
    given = given[first:first + len(brief.get("openings") or [])]                # as enclosure.delivered_surface takes them
    if not given:
        return out
    ds = raw["designSpace"]
    ext = shape_from_spec(ds[0] if isinstance(ds, list) else ds, base)
    for c in product["components"]:
        kind = c.get("connector") or ("usb-c" if any(w in re.sub("[-_ ]", "", c["id"].lower()) for w in ("usbc", "typec")) else None)
        if kind and (c.get("alignTo") or {}).get("opening"):
            shows[c["alignTo"]["opening"]] = kind
    for i, (o, d, cut) in enumerate(zip(given, brief["openings"], skin_openings(given, ext, base))):
        row, way = {"id": (isinstance(d, dict) and d.get("id")) or f"opening-{i}", "tool": None}, o.get("inward", "+z")
        if isinstance(way, str) and len(way) == 2:
            tool, ax, sign = _tool(cut), "xyz".index(way[1]), 1.0 if way[0] == "+" else -1.0
            at = _level(exterior, tool, ax, sign)
            row.update(tool=tool, inward=way, at=float(tool.bounds[0 if sign > 0 else 1, ax]) if at is None else at)
            row["drawn"] = o.get("depth") is not None and drawn_aperture(ext, shape_from_spec(o["shape"], base), np.eye(3)[ax] * sign, float(o["depth"])) is not None
            row["for"] = shows.get(row["id"])
        out.append(row)
    return out


def _pockets(enc, halves, base):
    """[(half, {"id", "tool", "inward", "at"})]: the room each snap hook drops into, in the half it is cut in."""
    import trimesh

    from ..shapes import shape_from_spec
    split, out = enc.get("split") or {}, []
    at, n = {s["id"]: s for s in (split.get("snaps") or {}).get("sites", [])}, (split.get("cut") or {}).get("normal", "+z")
    for s in split.get("snapsGeometry") or []:
        home = "base" if at.get(s["id"], {}).get("hookOn") == "cover" else "cover"
        if "room" in s and s["id"] in at and home in halves:
            m = shape_from_spec(s["room"], base).to_manifold().to_mesh()
            out.append((home, {"id": s["id"], "tool": trimesh.Trimesh(m.vert_properties[:, :3], m.tri_verts), "at": at[s["id"]]["at"]["xyz".index(n[-1])],
                               "inward": ("+" if (n[0] == "-") == (home == "base") else "-") + n[-1]}))
    return out


def _cost(d):
    """(seconds, GB) of the run, from the output of `/usr/bin/time -v` (or bin/time's own words) in the folder or the two above it."""
    for up in (d, os.path.dirname(d), os.path.dirname(os.path.dirname(d))):
        for p in sorted(glob.glob(os.path.join(glob.escape(up), "*.time")) + glob.glob(os.path.join(glob.escape(up), "*.err"))):
            with open(p, errors="replace") as fh:
                text = fh.read()
            rss = re.search(r"(?:Maximum resident set size|Tree peak RSS) \(kbytes\): (\d+)", text)
            if rss:
                wall = re.search(r"Elapsed .*?: ([\d:.]+)\s*$", text, re.MULTILINE)
                s = 0.0
                for q in wall.group(1).split(":") if wall else []:
                    s = 60 * s + float(q)
                return round(s) or None, round(int(rss.group(1)) / 2 ** 20, 1)
    return None, None


def _maker(d):
    """The maker's own plastic, cm3, where its housing was written beside the brief (evals/interiors)."""
    import trimesh
    own = os.path.join(os.path.dirname(d), "original", "product.json")
    return sum(abs(trimesh.load(os.path.join(os.path.dirname(own), p["shape"]), force="mesh").volume) for p in _json(own)["parts"]) / 1000 \
        if os.path.exists(own) else None


# ------------------------------------------------------------------ close-ups

def _look(target, size, toward, up=None):
    """A camera `toward` the target from outside it, far enough to see `size` mm (fastrender's 20 degrees)."""
    toward = np.asarray(toward, float) / np.linalg.norm(toward)
    up = np.asarray(up if up is not None else ((0, 0, 1) if abs(toward[2]) < 0.9 else (0, 1, 0)), float)
    return [(np.asarray(target) + toward * size / np.tan(np.radians(20)) * 1.25).round(3).tolist(), np.round(target, 3).tolist(), up.tolist()]


def shots(ops, pockets, comps, opens, exterior) -> list[dict]:
    """[{"id", "camera", "parts": which halves, "trim": (axis, at, side kept) or None}] from the brief's own geometry. `opens`: the
    way each half looks open, {half: unit vector}; a body in one piece is cut through the seat instead."""
    out = []
    for o in ops:
        if o["tool"] is None:
            continue
        ax, sign = "xyz".index(o["inward"][1]), 1.0 if o["inward"][0] == "+" else -1.0
        c, into = o["tool"].bounds.mean(0), np.eye(3)[ax] * sign
        c[ax], size = o["at"], 1.3 * float(np.delete(np.ptp(o["tool"].bounds, axis=0), ax).max()) + 3
        side = np.eye(3)[(ax + 1) % 3] * 0.35 + np.eye(3)[(ax + 2) % 3] * 0.35
        out.append({"id": f"{o['id']} from outside", "camera": _look(c, size, -into + side), "parts": None, "trim": None})
        out.append({"id": f"{o['id']} from inside", "camera": _look(c + 2 * into, size, into + side), "parts": None, "trim": [ax, float(o["at"] + 8 * sign), -sign]})
    for half, p in pockets:
        ax = "xyz".index(p["inward"][1])
        away = -np.eye(3)[ax] * (1 if p["inward"][0] == "+" else -1)
        c = p["tool"].bounds.mean(0)
        middle = exterior.bounds.mean(0) - c
        middle[ax] = 0
        out.append({"id": f"pocket {p['id']} in {half}", "camera": _look(c, 1.5 * float(np.ptp(p["tool"].bounds, axis=0).max()) + 3, away + 0.8 * middle / max(np.linalg.norm(middle), 1e-6)),
                    "parts": [half], "trim": None})
    long = np.argsort(np.ptp(exterior.bounds, axis=0))
    for name, m in comps.items():
        c, size = m.bounds.mean(0), 1.3 * float(np.ptp(m.bounds, axis=0).max()) + 6
        for half, way in opens.items():
            if way is None:                                    # one piece: cut it through the seat, across its second longest side
                ax = int(long[1])
                out.append({"id": f"seat of {name}", "camera": _look(c, size, -np.eye(3)[ax] + 0.35), "parts": [half], "trim": [ax, float(c[ax]), 1.0]})
            else:
                k = int(np.abs(way).argmax())
                out.append({"id": f"seat of {name} in {half}", "camera": _look(c, size, np.asarray(way) + 0.45 * np.eye(3)[(k + 1) % 3] + 0.25 * np.eye(3)[(k + 2) % 3]),
                            "parts": [half], "trim": None})
    return out


def _lit(mesh, camera):
    """The mesh and camera turned together until the camera looks from above the front: fastrender lights the world from there, and an
    opening in an underside came out black."""
    def frame(eye, target, up):
        d = np.subtract(eye, target) / np.linalg.norm(np.subtract(eye, target))
        r = np.cross(up, d) / np.linalg.norm(np.cross(up, d))
        return np.stack([r, np.cross(d, r), d])
    eye, target, up = (np.asarray(x, float) for x in camera)
    R = frame([0.45, -0.75, 0.6], [0, 0, 0], [0, 0, 1]).T @ frame(eye, target, up)
    m = mesh.copy()
    m.vertices = (mesh.vertices - target) @ R.T
    return m, (R @ (eye - target), np.zeros(3), R @ (np.cross(eye - target, np.cross(up, eye - target)) / np.linalg.norm(eye - target) ** 2))


def draw(todo, parts, out, size=(900, 700)) -> str:
    """Every shot as <out>/<id>.png, and the lot on one sheet."""
    import trimesh
    from PIL import Image, ImageDraw, ImageFont

    from ..fastrender import render
    from ..shapes import manifold_from_trimesh, trimesh_from_manifold
    ims = []
    for s in todo:
        ms = [m for h, m in parts.items() if s["parts"] is None or h in s["parts"]]
        if s["trim"] is not None:
            ax, at, keep = s["trim"]
            n = [0.0, 0.0, 0.0]
            n[ax] = keep
            ms = [trimesh_from_manifold(manifold_from_trimesh(m).trim_by_plane(n, keep * at)) for m in ms]
        ms = [m for m in ms if len(m.faces)]
        p = os.path.join(out, re.sub(r"[^\w.-]+", "-", s["id"]) + ".png")
        if ms:
            m, camera = _lit(trimesh.util.concatenate(ms), s["camera"])
            render(m, p, size=size, camera=camera, ground=False)
            ims.append((s["id"], Image.open(p).convert("RGB")))
    cols, (w, h) = 4, (size[0] * 2 // 3, size[1] * 2 // 3)
    sheet = Image.new("RGB", (cols * w, max(1, -(-len(ims) // cols)) * h), "white")
    for i, (name, im) in enumerate(ims):
        im = im.resize((w, h))
        ImageDraw.Draw(im).text((10, 6), name, fill=(150, 0, 0), font=ImageFont.load_default(20))
        sheet.paste(im, (i % cols * w, i // cols * h))
    sheet.save(os.path.join(out, "sheet.png"))
    return os.path.join(out, "sheet.png")


# ------------------------------------------------------------------ one product

def _regions(study, part, h) -> list[dict]:
    """What `drawncheck` reads of every kept region; one that cannot be read at all is one unread line, and the row goes on."""
    from shapely.errors import GEOSException

    from ..drawncheck import drawn_check
    try:
        return drawn_check(study, part)["regions"]
    except (ValueError, GEOSException) as exc:
        return [{"id": "drawn regions", "error": str(exc).splitlines()[0]}]


def score(d: str, pictures: bool = True, like: dict | None = None) -> dict:
    """The row of one enclosure folder (module docstring), written to <d>/bodies/body.json too."""
    import trimesh

    from .. import interior
    from ..enclosure import delivered_surface
    from ..spec import study_from_dict
    from ..surfaceread import _step, facets

    d = os.path.abspath(d)
    brief, enc, chk = (_json(os.path.join(d, f)) for f in ("brief.json", "enclosure.json", "checks.json"))
    out = os.path.join(d, "bodies")
    os.makedirs(out, exist_ok=True)
    row = {"format": "loadpath.body/1", "product": brief.get("name") or os.path.basename(d), "folder": d}
    row["seconds"], row["peakGB"] = _cost(d)
    halves = chk.get("parts") or {}
    try:
        product = interior.product_from_enclosure(d)
    except ValueError as exc:
        no = "; ".join(f"{k}: {v['error']}" for k, v in halves.items() if v.get("error")) or str(exc)
        row.update(finished=False, first="nothing delivered", gates={}, why=no, delivered=[])
        return _keep(row, out)
    stl = {p["id"].replace("shell-", "").replace("shell", "whole"): p["shape"] for p in product["parts"]}
    parts = {h: trimesh.load(p, force="mesh") for h, p in stl.items()}
    want = ["base", "cover"] if brief.get("split") else ["whole"]
    name = min((os.path.basename(f) for f in glob.glob(os.path.join(glob.escape(d), "*.study.json"))), key=len)[: -len(".study.json")]
    path = lambda h: os.path.join(d, f"{name}{'' if h == 'whole' else '-' + h}.study.json")
    raw = {h: _json(path(h)) for h in ("whole", *parts)}
    study = {h: study_from_dict(raw[h], base_dir=d) for h in parts}
    exterior, both = interior._mesh_of(product["exterior"], d), trimesh.util.concatenate(list(parts.values()))
    skin = brief.get("skin", 1.0)
    skin = float(skin.get("thickness", 1.0)) if isinstance(skin, dict) else float(skin)
    ops, pockets = _openings(raw["whole"], d, exterior, product, brief), _pockets(enc, parts, d)
    missing = [f"no {h} was delivered" for h in want if h not in parts]
    row.update(delivered=sorted(parts), gates={}, detail={})
    g, seen = row["gates"], row["detail"]

    try:
        ins, no = interior.grade(product, d), []
    except ValueError as exc:                                  # an inside that cannot be read leaves the rest of the row to be read
        ins, no = {"measures": [], "mustPass": {"measures": [], "fails": []}, "passed": 0, "judged": 0}, [f"the interior ({exc})"]
    of = {m["id"]: m for m in ins["measures"]}
    pieces = [(q["verdict"] != "fail", f"{q['subject']}: {q['why']}") for q in of["pieces"]["rows"]] if "pieces" in of else \
        [(m.body_count == 1, f"{h}: {m.body_count} bodies") for h, m in parts.items()]

    top = delivered_surface({h: path(h) for h in parts}, path("whole"), d)
    say = lambda f: (False, f"{f.get('part', '') + ' ' if f.get('part') else ''}{f['where']}: {f['what']}, {f['why']}")
    bare, torn = ([say(f) for f in top["findings"] if (f["what"] == "bare plate") is k] for k in (True, False))
    unread = missing + [f"{k} ({v})" for k, v in top["checks"].items() if v.startswith("not read")]
    g["ragged"] = _gate(pieces + torn, unread)
    g["joints"] = _gate(bare + [(True, "")] * any(v == "clean" or v.endswith("found") for k, v in top["checks"].items() if k.startswith("joints")),
                        [u for u in unread if not u.startswith(("opening", "snap"))])
    seen["surface"] = {k: top[k] for k in ("checks", "findings")}

    steps, rows, unread = {h: glob.glob(os.path.join(glob.escape(os.path.dirname(p)), "*.st*p")) for h, p in stl.items()}, [], list(missing)
    own = {}
    for h, found in steps.items():
        if not found:
            unread.append(f"no STEP of the {h} was delivered" + (f": {halves[h]['step'].get('why')}" if halves.get(h, {}).get("step") else ""))
            continue
        try:
            found, some = _step(found[0], exterior)
        except ValueError as exc:                            # (one face of 5,000 with no curvature to read ended the whole row)
            unread.append(f"the {h}'s STEP cannot be graded: {exc}")
            continue
        own[h], found = [f for f in found if f.get("asGiven")], [f for f in found if not f.get("asGiven")]
        rows += [(False, f"{h} {f['where']}: {f['what']} {f['why']}") for f in found] or [(True, "")] * some
        if not some:
            unread.append(f"the {h}'s STEP: {facets(halves[h]['step'])}" if halves.get(h, {}).get("step") else
                          f"the {h}'s STEP is facets, with no face to grade")
    g["surface"] = _gate(rows, unread)
    g["surface"]["asGiven"] = {h: [{k: f[k] for k in ("where", "at", "why")} for f in fs] for h, fs in own.items() if fs}

    rows, unread, seen["outlines"] = [], list(missing), []
    for h in parts:
        ex = halves.get(h, {}).get("exterior")
        if ex:
            rows.append((ex["untouched"], f"{h}: exterior changed, {ex['maxProud']} mm proud, {100 * (1 - ex['coverage']):.2f}% missing"))
        else:
            unread.append(f"the {h}'s exterior")
        for r in _regions(study[h], parts[h], h):
            if "error" in r:
                unread.append(f"{h} {r['id']}: {r['error']}")
            else:
                rows.append((r["ok"] or r["missing"] <= 1.0, f"{h} {r['id']} lost {100 * r['missingShare']:.0f}% of itself"))
    for o in ops:
        r = outline(both, o["tool"], exterior, o["inward"], skin) if o["tool"] is not None else None
        if r is None:
            unread.append(f"outline of {o['id']}")
            continue
        rows.append((r["worst"] <= TOLERANCE, f"{o['id']} is {r['worst']:.2f} mm off its outline"))
        if o["for"] == "usb-c":
            r["cornersMm"], r["drawnBy"] = corners(o["tool"], o["inward"]), "the exterior" if o["drawn"] else "loadpath"
            rows.append((o["drawn"] or r["cornersMm"] <= TOLERANCE, f"{o['id']}: a USB-C port with corners, {r['cornersMm']:.2f} mm off round ends"))
        seen["outlines"].append({"id": o["id"], **r})
    g["drawn"] = _gate(rows, unread)

    fails = [(m["id"], q) for m in ins["measures"] for q in m["rows"] if q["verdict"] == "fail" and m["id"] not in ("pieces", "wiring")]
    fails.sort(key=lambda x: x[0] not in ins["mustPass"]["measures"])
    ret = chk.get("retention") or {}
    wired, fit = of.get("wiring", {}), ins.get("fit") or {}
    open_ = [f"{i}: {', '.join(k for k, a in p.items() if a == 'undecided')}" for i, p in fit.get("parts", {}).items() if "undecided" in p.values()]
    judged, passed = ins["judged"] - wired.get("judged", 0), ins["passed"] - wired.get("passed", 0)
    rows = [(False, f"{k}: {q['subject']}: {q['why']}") for k, q in fails] + [(True, "")] * (judged - len(fails))
    if "ok" in ret:
        rows.append((ret["ok"], ret.get("error") or f"falls out: {', '.join(map(str, ret.get('failed') or []))}"))
    g["inside"] = _gate(rows, missing + no + [m["id"] for m in ins["measures"] if m["verdict"] == "unmeasured" and m["id"] != "wiring"]
                        + ([f"fit ({'; '.join(open_)})"] if open_ else []) + ([] if "ok" in ret else ["retention"]))
    g["inside"].update(must=[f"{q['subject']} {interior.MUST[q['measure']]}" for q in ins["mustPass"]["fails"]], passed=passed, judged=judged)
    seen["interior"] = {m["id"]: [m["passed"], m["judged"]] for m in ins["measures"]}
    row["fit"] = fit or None
    g["wiring"] = _wiring(product, wired)
    if missing and g["wiring"]["verdict"] == "pass":
        g["wiring"] = _gate([], missing)

    def where(c):
        q = (c.get("verify") or {}).get("worst") or {}
        return f" ({q['name']}{' across the layers' * bool(q.get('acrossLayers'))}, at {q.get('peakAt')})" if q.get("name") else ""
    rows, unread, row["safety"] = [], list(missing), {}
    for h in parts:
        c, goal = halves.get(h, {}), (raw[h].get("goal") or {}).get("safetyFactor")
        sf, own = (c.get("verify") or {}).get("safetyFactor"), (c.get("designReport") or {}).get("passes")
        row["safety"][h] = {"read": sf, "goal": goal, "ownTargets": own}
        if goal is not None and sf is not None:
            rows.append((sf >= goal, f"{h}: safety factor {sf:.2f} of {goal:g}{where(c)}"))
        elif own is not None and any(raw[h].get(k) for k in ("switch", "feel", "cooling")):
            rows.append((bool(own), f"{h}: its press, grip or cooling targets"))
        else:
            unread.append(f"{h}'s safety factor")
        row["safety"][h]["searched"] = c.get("notRibs")
        if goal is not None and any(raw[h].get(k) for k in ("switch", "feel", "cooling")) and own is not None:
            rows.append((bool(own), f"{h}: its press, grip or cooling targets"))
    g["strength"] = _gate(rows, unread)

    row["finished"] = all(x["verdict"] == "pass" for x in g.values())
    row["first"] = next((k for k in GATES if g[k]["verdict"] != "pass"), None)
    cm3 = sum(abs(m.volume) for m in parts.values()) / 1000
    row["plasticCm3"], row["plasticGrams"] = round(cm3, 2), round(sum(abs(m.volume) / 1000 * study[h].material.density for h, m in parts.items()), 2)
    plain = [p.get("baseline") for p in product["parts"]]
    row["overPlain"] = round(row["plasticGrams"] / sum(p["mass"] for p in plain), 2) if not missing and all(p and p.get("ok") for p in plain) else None
    own = _maker(d)
    row["overMaker"] = round(cm3 / own, 2) if own and not missing else None
    full = next((q["value"] for q in of.get("space", {"rows": []})["rows"] if q["subject"] == "cavity filled by components"), None)
    whole = abs(exterior.volume) / 1000
    row["emptyCm3"], row["cavityCm3"] = (None, None) if full is None or missing else (round((1 - full) * (whole - cm3), 1), round(whole - cm3, 1))

    if pictures:
        n = ((enc.get("split") or {}).get("cut") or {}).get("normal", "+z")
        n = np.eye(3)["xyz".index(n[-1])] * (-1 if n[0] == "-" else 1)
        opens = {h: None if h == "whole" else n if h == "base" else -n for h in parts}
        comps = {c["id"]: interior._mesh_of(c["shape"], d) for c in product["components"] if not c.get("external") and not c.get("installedOn")}
        row["shots"] = (like or {}).get("shots") or shots(ops, pockets, comps, opens, exterior)
        row["sheet"] = draw(row["shots"], parts, out)
    return _keep(row, out)


def _keep(row, out):
    with open(os.path.join(out, "body.json"), "w") as fh:
        json.dump(row, fh, indent=1, default=float)
    return row


# ------------------------------------------------------------------ the table

def _num(v, f, off):
    return "-" if v is None else f"({format(v, f)})" if off else format(v, f)


def _fits(rows) -> list[str]:
    """docs/FIT.md's six questions, a row a product: the worst answer any of its parts got, and how many of those it was asked of got it."""
    from ..fitreport import QUESTIONS
    lines = ["", "| Fit | " + " | ".join(QUESTIONS) + " | all |", "|" + " --- |" * (len(QUESTIONS) + 2)]
    for r in rows:
        fit, cells = r.get("fit") or {}, []
        for q in QUESTIONS:
            got = [p[q] for p in (fit.get("parts") or {}).values() if p[q] != "n/a"]
            a = next((a for a in ("fail", "undecided", "marginal", "pass") if a in got), None)
            cells.append("-" if a is None else a if a == "pass" else f"{'FAIL' if a == 'fail' else a} {got.count(a)} of {len(got)}")
        lines.append(f"| {r['product']} | " + " | ".join(cells) + f" | {fit.get('verdict', 'unmeasured').replace('fail', 'FAIL')} |")
    return lines


def table(rows) -> str:
    """Finished products first; then what each of the others fails, first things first."""
    rows = sorted(rows, key=lambda r: (not r["finished"], r["product"]))
    lines = [f"{sum(r['finished'] for r in rows)} of {len(rows)} products finished. A number in brackets is of a body that is not.", "",
             "| Product | Finished | " + " | ".join(f"{i}. {k}" for i, k in enumerate(GATES, 1)) + " | Plastic g | / plain shell | / maker's | Empty cm3 | s | GB |",
             "|" + " --- |" * (len(GATES) + 8)]
    for r in rows:
        off, cells = not r["finished"], []
        for k in GATES:
            x = r["gates"].get(k)
            if x is None:
                cells.append("-")
                continue
            word = {"pass": "pass", "fail": f"FAIL {len(x['fails'])}", "unmeasured": "unmeasured"}[x["verdict"]]
            if k == "inside":
                word += f" ({x['passed']}/{x['judged']})"
            if k == "strength" and r.get("safety"):
                sf = [s["read"] for s in r["safety"].values() if s["read"] is not None]
                word += f" (SF {min(sf):.2f})" if sf else ""
            if k == "wiring" and x.get("says"):
                word += " (no lead needed)"
            if k == "drawn" and r["detail"]["outlines"]:
                word += f" ({max(o['worst'] for o in r['detail']['outlines']):.2f} mm)"
            cells.append(word)
        lines.append(f"| {r['product']} | {'yes' if r['finished'] else 'no: ' + str(r['first'])} | " + " | ".join(cells)
                     + f" | {_num(r.get('plasticGrams'), '.1f', off)} | {_num(r.get('overPlain'), '.2f', off)} | {_num(r.get('overMaker'), '.2f', off)} | "
                     f"{_num(r.get('emptyCm3'), '.1f', off)} | {_num(r.get('seconds'), '.0f', False)} | {_num(r.get('peakGB'), '.1f', False)} |")
    lines += _fits(rows)
    lines += [""] * any(x.get("says") for r in rows for x in r["gates"].values())
    lines += [f"{r['product']}: {k}: {x['says']}." for r in rows for k, x in r["gates"].items() if x.get("says")]
    for r in rows:
        n = sum(map(len, (r["gates"].get("surface") or {}).get("asGiven", {}).values()))
        if n:
            lines += ["", (f"{r['product']}: surface: {n} edges where the exterior, as it was given, has a round run from arc to flat: "
                           "the designer's own, told and not failed.")]
    for r in rows:
        if not r["finished"]:
            lines += ["", f"{r['product']}:" + (f" {r['first']}: {r['why']}" if not r["gates"] else "")]
            for i, k in enumerate(GATES, 1):
                x = r["gates"].get(k) or {"fails": [], "unmeasured": []}
                lines += [f"- {i}. {k}: {w}" for w in x["fails"][:8]] + ([f"- {i}. {k}: and {len(x['fails']) - 8} more"] if len(x["fails"]) > 8 else [])
                lines += [f"- {i}. {k}: unmeasured: {'; '.join(x['unmeasured'][:8])}"
                          + (f"; and {len(x['unmeasured']) - 8} more" if len(x["unmeasured"]) > 8 else "")] if x["unmeasured"] else []
            lines += [f"- said, not failed: {h} was made by the general search, because {s['searched']}"
                      for h, s in (r.get("safety") or {}).items() if s.get("searched")]
            lines += [f"- said, not failed: {o['id']} is a USB-C port the exterior draws with corners, {o['cornersMm']:.2f} mm off round ends"
                      for o in (r.get("detail") or {}).get("outlines", []) if o.get("drawnBy") == "the exterior" and o["cornersMm"] > TOLERANCE]
    return "\n".join(lines)


def main(argv=None) -> int:
    import argparse
    import sys

    a = argparse.ArgumentParser(prog="python -m loadpath.evals.bodies", description=__doc__.splitlines()[0])
    a.add_argument("folders", nargs="+", help="what `loadpath enclosure --run` wrote, or folders holding such folders")
    a.add_argument("--json", help="all the rows in one file")
    a.add_argument("--no-pictures", action="store_true")
    a.add_argument("--like", action="append", default=[], help="an earlier body.json, whose cameras the product of the same name takes")
    a = a.parse_args(argv)
    like = {r["product"]: r for r in map(_json, a.like) if r}
    rows = []
    for d in dict.fromkeys(x for f in a.folders for x in folders(f)):
        try:
            rows.append(score(d, not a.no_pictures, like.get(_json(os.path.join(d, "brief.json")).get("name"))))
        except Exception as exc:  # noqa: BLE001 - one body that cannot be read is a row that says so, not the end of the table
            import traceback
            traceback.print_exc()
            rows.append({"product": _json(os.path.join(d, "brief.json")).get("name") or os.path.basename(d), "folder": d, "finished": False, "first": "not read", "gates": {},
                         "why": f"{type(exc).__name__}: {exc}"})
        print(f"read {rows[-1]['product']}", file=sys.stderr, flush=True)
    if not rows:
        print("no enclosure folder found: nothing was scored")
        return 2
    print(table(rows))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rows, fh, indent=1, default=float)
    return 0 if all(r["finished"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
