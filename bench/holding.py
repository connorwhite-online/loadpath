"""
What holds each real part in a finished plan, beside what its maker's housing does at the same part (#277).

    python -m loadpath.evals.interiors NAME OUT && python -m loadpath enclosure OUT/NAME.brief.json --out OUT/enc
    python bench/holding.py OUT [OUT2 ...] [--pictures DIR] [--json FILE]

`OUT/enc` is a plan, no `--run`: each half is taken as its plain wall with the plan's drawn features (the study's
`preserve`), before anything is designed. `OUT/original` is the maker's product where there is one. Both are read by the
same code from the same CAD (`loadpath.interior`'s columns and limits), per component:

- ways: of the six, those in which a stop stands within twice the floor (a seat at its tolerance); foam the plan buys counts apart;
- base: where it leans each way, the share of its own width and length that the stops under it span, and whether its centre of
  mass is over them (a board 44 mm long on one end reads 1.0 x 0.1);
- margin: the plan's own least safety over its target (its rows' `checks`); the maker's parts carry none, so none is given;
- plastic: mm^3 of the plan's features for it; and, read the same way for both, the plastic inside the wall that is nearer to
  this part than to any other, within REACH (this counts a lip or a snap that passes near it);
- play: mm it can slide along x, y and z between the stops nearest to it each way, as drawn (a rattle; a maker's screwed board has 0.05);
- touched: mm^2 of it with plastic within a stop's reach, by what that surface is (`zones`), and the share on a surface that
  an engineer keeps off: glass, a pouch cell's sealed edge, a board's chips, a cone, a shaft. A chip counts only where it meets the
  plastic before the board's own stops that way do, or within FLEX of them: 0.4 mm over a wall the board never reaches is clearance.

A zone is read off the shape: a board's plate is its two largest parallel faces under 2.1 mm apart, its bare rim 1.5 mm of
them (`mounts.BEAR`). A merged board mesh does not say which body is a chip and which a connector: what faces away from the plate
on any of them is `tops`, the rest of them `parts` (a stop beside a header strip is what makers do too). Which zones are to be kept off is a choice, with its reason in KEEP_OFF.
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from loadpath import interior, mounts  # noqa: E402

FLEX = 0.1             # mm a part may bend or tilt past its nearest stop (assumed)
REACH = 6.0            # mm round a part within which plastic inside the wall is put down to it
FACES = ("-x", "+x", "-y", "+y", "-z", "+z")
KEEP_OFF = {           # {kind: {zone: why}}
    "board": {"tops": "solder joints carry what is pressed on a chip"},
    "battery": {"edge": "a pouch's sealed edge and tabs; a hard corner there starts a short", "face": "it swells against a hard face"},
    "display": {"glass": "glass takes no point load", "back": "the panel behind the glass"},
    "motor": {"shaft": "it turns"},
    "speaker": {"cone": "it moves"},
}

MAKER = {              # what the maker's housing does, from each product's module in loadpath/evals/interiors and its pictures here
    "omi": {"board": "its bare rim clamped under the frame, three screws", "battery": "a cradle round it, a ledge over and under its rim",
            "motor": "a bore in the frame", "magnet": "a pocket each, glued", "light": "glued in its hole", "contact": "glued in its recess"},
    "neardap": {"board": "a rail under each long edge, a stop behind, a pad over the radio's shield"},
    "tinywatch": {"board": "two M2 screws into nuts on it, its edge on a ledge of the front", "battery": "lies between the two screw posts (tape assumed)",
                  "button": "a flange behind its hole, the switch behind that"},
    "pi3case": {"pi": "four posts at its own holes, M2.5 screws"},
    "multisensor": {"board": "a quarter-round post in each corner, one in each half", "air-sensor": "two ribs in the back, the wall plate over it"},
    "ubo": {"pi": "card slots along the boards' edges in the frame"},
}
USUAL = {              # no maker's housing: what those who make the part ask for
    "speaker": "the frame on the enclosure all round, screwed or glued, sealed so front and back air stay apart, 1 to 2 mm for the "
               "cone (sameskydevices.com/blog/speaker-mounting-guidelines-and-best-practices, read 2026-12-31)",
    "motor": "on its face or round the outside of its can, nothing that bends the can or bears near the middle of the end bell "
             "(mabuchi-motor.com/product/knowledge/instructions/usage.html, read 2026-12-31)",
}


# ---------------------------------------------------------------- the two builds

def plan_bodies(enc: str) -> dict:
    """{half: mesh} of a plan: the wall at its skin with the openings cut, and every feature drawn into that half."""
    from loadpath.shapes import MeshShape, Offset, shape_from_spec, trimesh_from_manifold
    from loadpath.sharp import exact_manifold
    from loadpath.spec import skin_openings
    studies = sorted(f for f in os.listdir(enc) if f.endswith(".study.json"))
    halves = [f for f in studies if f.endswith(("-base.study.json", "-cover.study.json"))] or studies[:1]
    hollow, out = {}, {}
    for f in halves:
        with open(os.path.join(enc, f)) as fh:
            s = json.load(fh)
        sk = s["skin"]
        space = exact_manifold(shape_from_spec(s["designSpace"], enc))
        whole = exact_manifold(shape_from_spec(sk.get("of") or s["designSpace"], enc))
        t = float(sk["thickness"])
        if t not in hollow:
            hollow[t] = Offset(MeshShape(trimesh_from_manifold(whole)), -t).to_manifold()
        body = space - hollow[t]
        for o in sk.get("openings") or []:
            try:                                      # cut as the library cuts it: on through the wall behind it
                body = body - skin_openings([o], shape_from_spec(sk.get("of") or s["designSpace"], enc), enc)[0].to_manifold()
            except ValueError as e:
                print(f"  {f}: an opening left closed ({e})", file=sys.stderr)
        for p in s.get("preserve") or []:
            body = body + exact_manifold(shape_from_spec(p["shape"], enc))
        half = f[:-len(".study.json")].rsplit("-", 1)[-1] if f.endswith(("-base.study.json", "-cover.study.json")) else "shell"
        out[half] = trimesh_from_manifold(body)
    return out


def read_plan(enc: str):
    """(reading, {component: plan record}, feature rows, {component: mm^3 drawn for it})."""
    import trimesh
    bodies = plan_bodies(enc)
    p = interior.product_from_enclosure(enc, parts={k: k for k in bodies})
    for x in p["parts"]:                              # (as made: one that goes through an STL comes back with edges that no longer close)
        x["shape"] = bodies[x["id"]]
    r = interior._Reading(p, enc)
    with open(os.path.join(enc, "enclosure.json")) as fh:
        e = json.load(fh)
    h = e.get("holding") or (e.get("split") or {}).get("holding") or {}
    vol = {}
    for f in os.listdir(os.path.join(enc, "cad")):
        for c in h.get("parts") or {}:
            if f in (f"mount-{c}.stl", f"mount-{c}-press.stl"):
                vol[c] = vol.get(c, 0.0) + abs(float(trimesh.load(os.path.join(enc, "cad", f), force="mesh").volume))
    return r, h.get("parts") or {}, h.get("features") or [], vol


# ---------------------------------------------------------------- what surface is touched

def _plate(mesh):
    """(axis, low, high) of a board's plate: the two largest parallel faces under 2.1 mm apart, or None."""
    best = None
    for k in range(3):
        n = mesh.face_normals[:, k]
        z = mesh.triangles_center[:, k]
        got = {}
        for s in (-1, 1):
            at = np.flatnonzero(n * s > 0.999)
            lv, inv = np.unique(np.round(z[at], 2), return_inverse=True)
            a = np.bincount(inv, weights=mesh.area_faces[at]) if len(at) else np.zeros(0)
            got[s] = [(float(a[i]), float(lv[i])) for i in np.argsort(a)[::-1][:6]]
        for al, lo in got[-1]:
            for ah, hi in got[1]:
                if 0.3 < hi - lo < 2.1 and (best is None or al + ah > best[0]):
                    best = (al + ah, k, lo, hi)
    return best[1:] if best else None


def zones(kind: str, cid: str, mesh, P, N) -> np.ndarray:
    """What surface each point (N, 3) of a component lies on."""
    import shapely
    from shapely.ops import unary_union
    lo, hi = mesh.bounds
    size = hi - lo
    out = np.full(len(P), "body", dtype=object)
    thin = int(np.argmin(size))
    if kind == "board" and (q := _plate(mesh)):
        k, a, b = q
        i, j = [x for x in range(3) if x != k]
        cut = mesh.section(plane_origin=np.eye(3)[k] * (0.5 * (a + b)), plane_normal=np.eye(3)[k])
        rings = [shapely.Polygon(np.asarray(d)[:, [i, j]]) for d in cut.discrete if len(d) > 3]
        whole = unary_union([x.buffer(0) for x in rings])
        whole = max(getattr(whole, "geoms", [whole]), key=lambda g: g.area)
        deep = shapely.contains_xy(shapely.Polygon(whole.exterior).buffer(-mounts.BEAR), P[:, i], P[:, j])
        on = (P[:, k] > a - 0.02) & (P[:, k] < b + 0.02)
        flat = on & (np.abs(N[:, k]) > 0.9)
        out[:] = np.where(np.abs(N[:, k]) > 0.7, "tops", "parts")
        out[on] = "edge"
        out[flat] = np.where(deep[flat], "middle", "rim")
    elif kind == "battery":
        out[:] = np.where(np.abs(N[:, thin]) > 0.7, "face", "edge")
    elif kind == "display":
        out[:] = np.where(N[:, thin] > 0.7, "glass", np.where(N[:, thin] < -0.7, "back", "edge"))
    elif kind == "motor":
        # a shaft is what is slender next to the body, along its long way
        k = int(np.argmax(size))
        i, j = [x for x in range(3) if x != k]
        c = mesh.bounds.mean(axis=0)
        far = np.hypot(P[:, i] - c[i], P[:, j] - c[j])
        if size[k] > 1.2 * max(size[i], size[j]):
            t = np.round(P[:, k])
            wide = {x: far[t == x].max() for x in np.unique(t)}
            slim = np.array([wide[x] for x in t]) < 0.5 * far.max()
            out[:] = np.where(slim, "shaft", np.where(np.abs(N[:, k]) > 0.7, "face", "can"))
        else:
            out[:] = np.where(np.abs(N[:, thin]) > 0.7, "face", "rim")
    elif kind == "speaker":
        c = mesh.bounds.mean(axis=0)
        r = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
        R = float(r.max())
        front = P[:, 2] > hi[2] - 0.5
        out[:] = np.where(front & (r < 0.85 * R), "cone", np.where(r > 0.6 * R, "frame", "magnet"))
    elif kind in ("coin-cell", "can"):
        k = thin if kind == "coin-cell" else int(np.argmax(size))
        out[:] = np.where(np.abs(N[:, k]) > 0.7, "end", "side")
    return out


def kind_of(d: dict, mesh) -> str:
    c = dict(d)
    if str(c.get("id")) in ("display", "driver"):
        return {"display": "display", "driver": "speaker"}[c["id"]]
    k = mounts.part_kind(c)
    size = np.sort(np.ptp(mesh.bounds, axis=0))
    if k == "battery" and size[2] > 2.5 * size[1] and abs(size[0] - size[1]) < 0.1:
        return "can"                                  # a cylinder cell given as a mesh
    if k == "battery" and abs(mesh.volume) < 0.7 * np.prod(np.ptp(mesh.bounds, axis=0)):
        return "holder"                               # cells in a holder: no pouch, whose block is nearly full
    return k


def stuck(d: dict, zone: str) -> bool:
    """Whether that surface is one the part is glued or taped by: nothing hard rubs or strikes there."""
    return interior._held(interior._Body("", None, "component", d)) in mounts.GLUED and zone != "edge"


def touched(mesh, plastic: list, reach: float, n: int = 12000):
    """(points, normals, mm^2 of each, mm to the plastic it faces; inf past `reach`)."""
    import trimesh
    n = int(np.clip(mesh.area / 0.05, 2000, n))
    P, f = trimesh.sample.sample_surface(mesh, n, seed=0)
    N = mesh.face_normals[f]
    far = np.full(n, np.inf)
    back = 0.1                                        # a seat drawn a hair into the part is a seat
    for b in plastic:
        loc, ray, _t = b.ray.intersects_location(P - back * N, N, multiple_hits=False)
        if len(ray):
            g = np.linalg.norm(loc - P[ray], axis=1) * np.where(((loc - P[ray]) * N[ray]).sum(1) < 0, -1.0, 1.0)
            ok = g <= reach
            far[ray[ok]] = np.minimum(far[ray[ok]], g[ok])
    return P, N, mesh.area / n, far


def nearest(N, far) -> dict:
    """{way: mm to the nearest plastic a part faces that way}: where it stops (the 2nd percentile, past a ray that grazes an edge)."""
    out = {}
    for d in FACES:
        on = (N[:, "xyz".index(d[1])] * (1 if d[0] == "+" else -1) > 0.7) & np.isfinite(far)
        if on.sum() >= 3:
            out[d] = float(np.percentile(far[on], 2))
    return out


def bears(N, far, first: dict) -> np.ndarray:
    """Which points meet plastic as the part comes to rest on its nearest stop that way, or FLEX later."""
    out = np.zeros(len(N), bool)
    for d, g in first.items():
        out |= (N[:, "xyz".index(d[1])] * (1 if d[0] == "+" else -1) > 0.7) & (far <= g + FLEX)
    return out


def patches(P, d: float = 1.0) -> int:
    """How many separate places a set of points makes."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    if not len(P):
        return 0
    ij = cKDTree(P).query_pairs(d, output_type="ndarray")
    return int(connected_components(coo_matrix((np.ones(len(ij)), (ij[:, 0], ij[:, 1])), shape=(len(P),) * 2))[0])


# ---------------------------------------------------------------- one build, read

def near_plastic(r, wall: float) -> dict:
    """{component group: mm^3 of plastic inside the wall nearer to it than to another, within REACH}."""
    from loadpath.shapes import MeshShape
    h = 0.5
    outside = MeshShape(r.outside)
    lo, hi = r.lo, r.hi
    ax = [np.arange(lo[i] + h / 2, hi[i], h) for i in range(3)]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    P = P[outside.sdf(P) < -(wall + 0.3)]
    inside = np.zeros(len(P), bool)
    for b in r.parts:
        inside |= MeshShape(b.mesh).sdf(P) < 0
    P = P[inside]
    best, who = np.full(len(P), REACH), np.full(len(P), None, dtype=object)
    for g, ids in r.groups.items():
        for i in ids:
            d = MeshShape(r.comps[i].mesh).sdf(P) if len(P) else np.zeros(0)
            win = d < best
            best[win], who[win] = d[win], g
    return {g: float((who == g).sum()) * h ** 3 for g in r.groups}


def read(r, wall: float, plan=None, feats=(), vol=None) -> dict:
    """{component: row} of one build."""
    hold = {q["subject"]: q for q in interior._holding(r, {g: r.travel(g) for g in r.groups})["rows"] if "directions" in q}
    plastic = near_plastic(r, wall)
    out = {}
    for g, ids in r.groups.items():
        top = r.fit(g)[1]
        q = hold[g]
        com = r.centre(g)
        base, zone, off, spots = {}, {}, 0.0, {}
        allP, allN, every = [], [], 0.0
        hits = {i: touched(r.comps[i].mesh, [b.mesh for b in r.parts], top) for i in ids}
        first = nearest(np.vstack([h[1] for h in hits.values()]), np.concatenate([h[3] for h in hits.values()]))
        for i in ids:
            m = r.comps[i].mesh
            kind = kind_of(r.comps[i].d, m)
            P, N, each, far = hits[i]
            at = np.isfinite(far)
            hit = at if kind == "battery" else bears(N, far, first)       # (a cell swells into what is only near it)
            z = zones(kind, i, m, P, N)
            for name in np.unique(z[at]):
                on = at & (z == name)
                key = name if i == g else f"{i}:{name}"
                zone[key] = round(float(on.sum() * each), 1)
                on &= hit
                if name in KEEP_OFF.get(kind, {}) and not stuck(r.comps[i].d, name) and on.any():
                    off += float(on.sum() * each)
                    spots[key] = {"why": KEEP_OFF[kind][name], "places": patches(P[on]), "at": np.round(P[on].mean(axis=0), 1).tolist()}
            every += float(at.sum() * each)
            allP.append(P[at])
            allN.append(N[at])
        P, N = np.vstack(allP), np.vstack(allN)
        lo, hi = r.box(g)
        for d in FACES:
            k = "xyz".index(d[1])
            a, b = [x for x in range(3) if x != k]
            on = N[:, k] * (1 if d[0] == "+" else -1) > 0.7
            if on.sum() < 3:
                continue
            s = np.ptp(P[on], axis=0) / np.maximum(hi - lo, 1e-6)
            base[d] = [round(float(s[a]), 2), round(float(s[b]), 2)]
        row = {"kind": kind_of(r.comps[g].d, r.comps[g].mesh), "with": [i for i in ids if i != g], "ways": q["value"],
               "open": [d for d in FACES if q["directions"][d]["state"] != "held"], "declared": q.get("declared"),
               "offCentre": [d for d in FACES if q["directions"][d].get("offCentre")],
               "swings": max([v for v in (q.get("turns") or {}).values() if isinstance(v, float)], default=None),
               "turnsFree": [k for k, v in (q.get("turns") or {}).items() if v == "free"],
               "play": {a: round(max(first["-" + a] + first["+" + a], 0.0), 2) for a in "xyz" if {"-" + a, "+" + a} <= set(first)},
               "base": base, "touched": zone, "area": round(every, 1), "keepOff": round(off, 1), "keepOffAt": spots,
               "plastic": round(plastic[g], 0), "partVolume": round(sum(abs(float(r.comps[i].mesh.volume)) for i in ids), 0),
               "centre": np.round(com, 2).tolist()}
        if plan is not None and g in plan:
            p = plan[g]
            mine = [f for f in feats if f["part"] == g]
            sf = [(c["sf"] / c["target"], f["id"], c["id"]) for f in mine for c in f.get("checks", []) if c.get("target")]
            row.update(by={d: sorted({x["by"] for x in v}) for d, v in p["stops"].items()}, planOpen=p["open"],
                       unbalanced=p["unbalanced"], drawn=round((vol or {}).get(g, 0.0), 0), features=len(mine),
                       tape=p.get("tape"), margin=round(min(sf)[0], 2) if sf else None, weakest=list(min(sf)[1:]) if sf else None)
        out[g] = row
    return out


# ---------------------------------------------------------------- pictures

CUT, PLASTIC, PART, OTHER, GOOD, BAD = (0.93, 0.45, 0.20), (0.82, 0.82, 0.84), (0.30, 0.45, 0.70), (0.60, 0.62, 0.50), (0.02, 0.35, 0.10), (0.75, 0.02, 0.02)


def _marked(r, g, top):
    """The component's meshes, and the spots where plastic stops it, green, or red on a surface to keep off."""
    import trimesh
    body, good, bad = [], [], []
    hits = {i: touched(r.comps[i].mesh, [b.mesh for b in r.parts], top, 8000) for i in r.groups[g]}
    first = nearest(np.vstack([h[1] for h in hits.values()]), np.concatenate([h[3] for h in hits.values()]))
    for i in r.groups[g]:
        m, d = r.comps[i].mesh, r.comps[i].d
        kind = kind_of(d, m)
        P, N, each, far = hits[i]
        z = zones(kind, i, m, P, N)
        at = np.isfinite(far)
        red = (at if kind == "battery" else bears(N, far, first)) & np.isin(z, [q for q in KEEP_OFF.get(kind, {}) if not stuck(d, q)])
        body.append((m, PART))
        for on, where in ((at & ~red, good), (red, bad)):
            s = 0.5 * np.sqrt(each) * 1.3
            for p, n in zip(P[on], N[on]):
                a = np.cross(n, np.eye(3)[int(np.argmin(np.abs(n)))])
                a /= np.linalg.norm(a)
                b = np.cross(n, a)
                q = p + 0.06 * n + s * np.array([a + b, b - a, -a - b, a - b])
                where.append(q)
    for where, c in ((good, GOOD), (bad, BAD)):
        if where:
            V = np.vstack(where)
            k = 4 * np.arange(len(where))[:, None]
            F = np.vstack([k + [0, 1, 2], k + [0, 2, 3], k + [2, 1, 0], k + [3, 2, 0]])
            body.append((trimesh.Trimesh(V, F, process=False), c))
    return body


def picture(path: str, g: str, builds: list, size=(640, 480)):
    """One sheet for a component: a row per build (title, reading, mm a stop may stand off), the product cut open through the
    part across x and across y, and the part alone from above and below with what plastic touches painted on it."""
    import trimesh
    from PIL import Image, ImageDraw, ImageFont

    from loadpath.evals.interiors.cutaway import half
    from loadpath.fastrender import render
    sheet = Image.new("RGB", (4 * size[0], len(builds) * (size[1] + 60)), "white")
    for row, (title, r, top) in enumerate(builds):
        c = np.mean(r.box(g), axis=0)
        lo, hi = r.box(g)
        tiles = []
        for axis, sign, view in ((1, 1.0, (22, -68)), (0, -1.0, (18, 28))):
            bodies = []
            pad = np.maximum(0.35 * (hi - lo), 6.0)
            for meshes, colours in (([b.mesh for b in r.parts], (CUT, PLASTIC)),
                                    ([r.comps[i].mesh for i in r.groups[g]], (PART, PART)),
                                    ([r.comps[i].mesh for o, ids in r.groups.items() if o != g for i in ids], (OTHER, OTHER))):
                for m in meshes:
                    try:
                        m2 = trimesh.boolean.intersection([m, trimesh.creation.box(bounds=[lo - pad, hi + pad])], engine="manifold")
                        if not len(m2.faces):
                            continue
                        bodies += [(q, col) for q, col in zip(half(m2, axis, float(c[axis]), sign), colours) if len(q.faces)]
                    except ValueError:
                        continue
            tiles.append((bodies, view))
        alone = _marked(r, g, top)
        over = []                                     # turned over: from below the ground would hide it
        for q, col in alone:
            q = q.copy()
            q.vertices = q.vertices * [1, -1, -1]
            over.append((q, col))
        tiles += [(alone, (40, -60)), (over, (40, -60))]
        for k, (bodies, view) in enumerate(tiles):
            with tempfile.TemporaryDirectory() as d:
                f = os.path.join(d, "v.png")
                render(bodies, f, size=size, view=view)
                sheet.paste(Image.open(f).convert("RGB"), (k * size[0], row * (size[1] + 60) + 60))
        ImageDraw.Draw(sheet).text((20, row * (size[1] + 60) + 14), title, fill=(20, 20, 20), font=ImageFont.load_default(24))
    sheet.save(path)


def _title(name, g, who, row) -> str:
    return (f"{name} / {g}   {who}: {row['ways']} of 6 ways" + (f" + {row['declared']}" if row.get("declared") else "")
            + (f", open {' '.join(row['open'])}" if row["open"] else "") + "; slides " + ", ".join(f"{a} {v:g}" for a, v in row["play"].items()) + f" mm; plastic by it {row['plastic']:.0f} mm3"
            + (f" (drawn for it {row['drawn']:.0f}, {row['features']} features, margin {row['margin']})" if "drawn" in row else "")
            + f"; touched {row['area']:.0f} mm2" + (f", RED {row['keepOff']:.0f}" if row["keepOff"] >= 0.5 else ""))


def audit(folder: str, pictures: str | None = None, only=None) -> dict:
    import trimesh
    name = next(f for f in os.listdir(folder) if f.endswith(".brief.json"))[:-len(".brief.json")]
    with open(os.path.join(folder, name + ".brief.json")) as fh:
        brief = json.load(fh)
    enc = os.path.join(folder, "enc")
    wall = float(brief["skin"])
    out, reads = {"name": name}, []
    if os.path.exists(os.path.join(enc, "enclosure.json")):
        r, plan, feats, vol = read_plan(enc)
        with open(os.path.join(enc, "enclosure.json")) as fh:
            e = json.load(fh)
        out["holds"] = e.get("holds")
        r.outside = trimesh.load(next(p for p in (os.path.join(enc, "cad", name + ".stl"), os.path.join(folder, "exterior.stl")) if os.path.exists(p)), force="mesh")
        out["plan"] = read(r, wall, plan, feats, vol)
        reads.append(("loadpath's plan", r, out["plan"]))
    orig = os.path.join(folder, "original", "product.json")
    if os.path.exists(orig):
        p, base = interior.load_product(orig)
        m = interior._Reading(p, base)
        m.outside = trimesh.load(os.path.join(folder, "exterior.stl"), force="mesh")
        out["maker"] = read(m, wall, None)
        reads.insert(0, ("the maker's", m, out["maker"]))
    if pictures:
        os.makedirs(pictures, exist_ok=True)
        for g in out.get("plan") or out["maker"]:
            if only and g not in only:
                continue
            has = [(f"{_title(name, g, who, rows[g])}", rr, rr.fit(g)[1]) for who, rr, rows in reads if g in rows]
            picture(os.path.join(pictures, f"{name}-{g}.png"), g, has)
    return out


def table(a: dict) -> str:
    """The rows of one product as text."""
    say = []
    for g in a.get("plan") or a["maker"]:
        p, m = ((a.get(k) or {}).get(g) for k in ("plan", "maker"))
        does = next((v for k, v in MAKER.get(a["name"], {}).items() if g.startswith(k)), None) or USUAL.get((p or m)["kind"])
        if does:
            say.append(f"{a['name']:12s} {g:14s} maker: {does}")
        for who, q in (("maker", m), ("plan", p)):
            if q is None:
                continue
            say.append(f"{a['name']:12s} {g:14s} {who:5s} {q['ways']}/6{'+' + str(q['declared']) if q['declared'] else '':7s} "
                       f"open {','.join(q['open']) or '-':12s} off {','.join(q['offCentre']) or '-':9s} swing {q['swings'] or 0:4.1f}"
                       f"{' free ' + ','.join(q['turnsFree']) if q['turnsFree'] else ''} play {','.join(f'{a}{v:g}' for a, v in q['play'].items())} plastic {q['plastic']:5.0f}"
                       + (f" drawn {q['drawn']:5.0f} n {q['features']:2d} margin {q['margin']}" if 'drawn' in q else "")
                       + f" part {q['partVolume']:.0f} | touched " + ", ".join(f"{k} {v:g}" for k, v in sorted(q["touched"].items(), key=lambda x: -x[1]))
                       + (f" | KEEP OFF {q['keepOff']:g}" if q["keepOff"] >= 0.5 else ""))
    return "\n".join(say)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--pictures")
    ap.add_argument("--json")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    got = []
    for f in a.folders:
        got.append(audit(f, a.pictures, a.only))
        print(table(got[-1]), flush=True)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(got, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
