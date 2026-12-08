"""
Assembly contact graph and lint: do the parts touch, seat and clear where they should?

An assembly of correct parts is still wrong when two of them occupy the
same space, when a part that should rest on another hangs a fraction of a
millimetre off it, when a pin that should turn has no room, or when the
guide's step puts a part where nothing built so far touches it. None of that
shows in a render. This measures it on the placed meshes of a docpack
manifest (docpack.py: `parts` with meshes and placements, `steps`) and
reports it by name and number:

    python -m loadpath contacts manifest.json [--json]

    {"parts": [...], "steps": [...],
     "mates": [{"a": "base", "b": "servo", "kind": "seat", "minArea": 150},
               {"a": "arm", "b": "pin", "kind": "clear", "min": 0.15},
               {"a": "bearing", "b": "housing", "kind": "press", "fit": "press", "diameter": 22}],
     "contactTolerance": 0.05}

The graph. Every pair of parts with meshes gets its least gap (manifold3d's
exact minimum distance between the two solids, searched out to `reach`), the
volume they share and, where they touch, the area they touch over (surface
samples of one part within the tolerance of the other). A pair is
`overlap` when the shared volume is thicker than the tolerance (its mean
thickness, 2 V / S of the shared solid, is the interference depth: a sheet
of area A overlapped by d has V = A d and S = 2 A), `contact` when the gap is
within the tolerance, `near` when it is inside `reach`, else apart.

The rules (`lint`):

    interference   two parts share volume and no `press` mate says they may
    mate           a declared mate is not met: `contact`/`seat` must touch
                   (a `seat` over at least `minArea` mm2, since a seat
                   carries load), `clear` must keep `min` mm, `press` must
                   interfere by what its fit allows
    floating       a part with a mesh that no chain of contacts, mates and
                   fasteners joins to the first step's parts
    unsupported    a part no load path holds: its touching parts cannot (as
                   unilateral contacts, plus fasteners and press fits as
                   bilateral ties) balance its own weight, `gravity` (default
                   -z) in the manifest, or any force or torque at all (`held`
                   below); a part held in some directions only is a warning
    order          the guide adds a part to nothing built so far
    path           a step's part, travelling in along its `axis` from
                   `distance` mm out, hits a part built earlier before it
                   reaches its seat

Connection is a load path, not proximity. A ring that touches its neighbour
along an edge, or that sits against a part which is itself loose, is within
the tolerance of everything and carries nothing. `held` takes every contact
patch as points (surface samples within the tolerance of the neighbour, each
pushing along the inward normal, `friction` mu in the manifest, default 0:
frictionless is the safe side) and asks, for each of the twelve unit forces
and torques, whether non-negative contact forces balance it (a linear
programme; all twelve balanced is force closure). A fastener into a part and
a `press` mate are bilateral and hold all twelve. A part only counts as held
through neighbours that are held, so a chain of loose parts resting on each
other fails at its first link. `contacts` reports each part's `held` flag and
the directions it cannot resist.

Where the numbers come from. A `fit` names an ISO/process fit and the
mating `diameter`; the radial gap it allows is half the diameter clearance
fits.fit_window gives (negative is interference), so a bearing's press and a
pin's slip are judged by the same table the part was drawn from. `family` is
"plastic" or "metal". The contact tolerance is the one build checks use for a
tessellated solid (buildcheck.INTRUDE, 0.05 mm: a mesh stands off its true
surface by about that much), or the manifest's `contactTolerance`. A path
is sampled every half of the thinnest extent of the part moving (a part
thinner than the step could tunnel through a thin one), at most 400 steps.

Assumed: a mate is on the pair of parts, whole; overlap thickness is a mean,
not the deepest point; a mesh that is not a closed solid is skipped with a
warning, never guessed.
"""
from __future__ import annotations

import numpy as np

__all__ = ["contact_graph", "lint", "TOUCH"]

TOUCH = 0.05            # mm: buildcheck.INTRUDE, a tessellated solid's stand-off from its true surface
SAMPLES = 20000         # surface samples for a contact area
MAX_STEPS = 400         # path samples
MATE_KINDS = ("contact", "seat", "clear", "press")


def _manifold(mesh):
    from .shapes import manifold_from_trimesh

    m = mesh
    if not m.is_watertight:
        m = m.copy()
        m.merge_vertices()
        m.fill_holes()
    if not m.is_watertight:
        raise ValueError("not a closed solid")
    if m.volume < 0:
        m = m.copy()
        m.invert()
    return manifold_from_trimesh(m)


def _distances(mesh, P, chunk: int = 1500):
    """Distance from each point of P to `mesh`, in chunks (trimesh's candidate-face table for
    thousands of points on a fine mesh outgrows memory)."""
    import trimesh

    out = np.empty(len(P))
    for i in range(0, len(P), chunk):
        out[i:i + chunk] = trimesh.proximity.closest_point(mesh, P[i:i + chunk])[1]
    return out


def _boxes_gap(a, b) -> float:
    lo = np.maximum(a.bounds[0] - b.bounds[1], b.bounds[0] - a.bounds[1])
    return float(np.linalg.norm(np.maximum(lo, 0.0)))


def _thickness(man) -> float:
    s = man.surface_area()
    return 2.0 * man.volume() / s if s > 0 else 0.0


def _touch_area(a, b, tol: float) -> float:
    """mm2 of a's surface within `tol` of b's (area-weighted samples)."""
    import trimesh

    rng = np.random.default_rng(0)
    area = np.asarray(a.area_faces)
    n = int(SAMPLES)
    t = rng.choice(len(area), size=n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    V = np.asarray(a.vertices)[np.asarray(a.faces)[t]]
    P = (1 - r1)[:, None] * V[:, 0] + (r1 * (1 - r2))[:, None] * V[:, 1] + (r1 * r2)[:, None] * V[:, 2]
    d = _distances(b, P)
    return float((d <= tol).mean() * area.sum())


def _touch_points(a, b, tol: float, n: int = 400, want: int = 120):
    """Points on a's surface within `tol` of b, with a's outward face normal there, and the
    area each stands for (mm2). A small patch on a big part is found by sampling more, up to
    `want` points or 200 000 samples."""
    import trimesh

    rng = np.random.default_rng(0)
    area = np.asarray(a.area_faces)
    out_p, out_n = [], []
    drawn = 0
    while True:
        t = rng.choice(len(area), size=n, p=area / area.sum())
        r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
        V = np.asarray(a.vertices)[np.asarray(a.faces)[t]]
        P = (1 - r1)[:, None] * V[:, 0] + (r1 * (1 - r2))[:, None] * V[:, 1] + (r1 * r2)[:, None] * V[:, 2]
        d = _distances(b, P)
        hit = d <= tol
        out_p.append(P[hit])
        out_n.append(np.asarray(a.face_normals)[t][hit])
        drawn += n
        if sum(len(x) for x in out_p) >= want or drawn >= 200_000:
            break
        n = min(n * 4, 50_000)
    P, N = np.concatenate(out_p), np.concatenate(out_n)
    return P, N, area.sum() / max(drawn, 1)


def _wrenches(points, normals, centre, scale, mu: float = 0.0):
    cols = []
    for p, n in zip(points, normals):
        n = -np.asarray(n, float)                    # the neighbour pushes into the surface
        t1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        dirs = [n] if mu <= 0 else [n + mu * s for s in (t1, -t1, t2, -t2)]
        r = (np.asarray(p, float) - centre) / scale
        cols += [np.concatenate([f, np.cross(r, f)]) for f in dirs]
    return np.array(cols).T if cols else np.zeros((6, 0))


def _closure(points, normals, centre, scale, mu: float = 0.0):
    """Which of the twelve unit wrenches (+-fx, fy, fz, +-mx, my, mz) the contacts can balance:
    forces along the inward normals (and a mu-pyramid of friction), non-negative."""
    from scipy.optimize import linprog

    W = _wrenches(points, normals, centre, scale, mu)
    free = []
    for i in range(6):
        for sg in (1.0, -1.0):
            if W.shape[1] == 0:
                free.append((i, sg))
                continue
            w = np.zeros(6)
            w[i] = sg
            res = linprog(np.zeros(W.shape[1]), A_eq=W, b_eq=w, bounds=(0, None), method="highs")
            if res.status != 0:
                free.append((i, sg))
    return free


def _rests(W, g, eps: float):
    """True when contact forces balance the weight `g` (unit force) and still balance it with a
    torque of eps (weight times part size) about either way of every axis across g. eps is twice the
    mesh's stand-off over the part's size: a contact narrower than the stand-off is a line, which
    balances a weight exactly and falls at the first nudge."""
    from scipy.optimize import linprog

    if W.shape[1] == 0:
        return False
    g = np.asarray(g, float)
    base = np.concatenate([-g, np.zeros(3)])     # the contacts push against the weight
    tests = [base]
    for ax in np.eye(3):
        if abs(np.dot(ax, g)) < 0.5:
            for sg in (1.0, -1.0):
                tests.append(base + eps * sg * np.concatenate([np.zeros(3), ax]))
    for w in tests:
        res = linprog(np.zeros(W.shape[1]), A_eq=W, b_eq=w, bounds=(0, None), method="highs")
        if res.status != 0:
            return False
    return True


def _dir_name(i, sg):
    return ("+" if sg > 0 else "-") + ("force " if i < 3 else "torque ") + "xyz"[i % 3]


def held(meshes: dict, pairs, ground, bilateral=(), gravity=((0.0, 0.0, -1.0),), tol: float = TOUCH, mu: float = 0.0):
    """{id: {"held", "free", "bilateral"}}: whether a chain of contacts from `ground` carries each part.
    `free` lists the unit forces and torques its held neighbours cannot resist; `held` is true when the
    part resists its own weight along each `gravity` direction. `bilateral` pairs (fasteners, press fits) hold all twelve."""
    ids = list(meshes)
    contact = {}
    for r in pairs:
        if r["relation"] in ("contact", "overlap"):
            contact.setdefault(r["a"], set()).add(r["b"])
            contact.setdefault(r["b"], set()).add(r["a"])
    tie = {k: set() for k in ids}
    for a, b in bilateral:
        if a in tie and b in tie:
            tie[a].add(b)
            tie[b].add(a)
    out = {k: {"held": k in ground, "free": [], "bilateral": False} for k in ids}
    holders = set(ground)
    cache = {}
    seen_nb = {}                        # part -> the holders it was last judged against
    changed = True
    while changed:
        changed = False
        for k in ids:
            if k in ground:
                continue
            if k in holders and out[k]["bilateral"]:
                continue
            if tie[k] & holders and not out[k]["bilateral"]:
                out[k].update(held=True, free=[], bilateral=True)
                holders.add(k)
                changed = True
                continue
            nb = sorted(contact.get(k, set()) & holders)
            if not nb or seen_nb.get(k) == nb:
                continue
            seen_nb[k] = nb
            pts, nrm = [], []
            for q in nb:
                if (k, q) not in cache:
                    cache[(k, q)] = _touch_points(meshes[k], meshes[q], tol)[:2]
                P, N = cache[(k, q)]
                pts += list(P)
                nrm += list(N)
            if not pts:
                continue
            m = meshes[k]
            scale = max(float(np.max(m.extents)), 1.0)
            free = _closure(np.array(pts), np.array(nrm), np.asarray(m.bounds).mean(0), scale, mu)
            names = [_dir_name(i, -s) for i, s in free]       # the load is minus what the contacts must supply
            W = _wrenches(np.array(pts), np.array(nrm), np.asarray(m.bounds).mean(0), scale, mu)
            g_free = [g for g in gravity if not _rests(W, g, 2.0 * tol / scale)]
            out[k].update(held=not g_free, free=names)
            if len(free) < 12:          # it resists something, so it can be a neighbour's holder
                if k not in holders:
                    holders.add(k)
                changed = True
    return out


def contact_graph(meshes: dict, tol: float = TOUCH, reach: float | None = None, areas: bool = True):
    """(pairs, skipped): for every pair in `meshes` ({id: trimesh in one frame}) within `reach`
    mm (default: 10 x tol), {a, b, gap, overlapVolume, overlapDepth, area, relation}. `skipped` maps
    the ids that are not closed solids to why."""
    reach = 10.0 * tol if reach is None else float(reach)
    mans, skipped = {}, {}
    for k, m in meshes.items():
        try:
            mans[k] = _manifold(m)
        except ValueError as exc:
            skipped[k] = str(exc)
    ids = sorted(mans)
    pairs = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if _boxes_gap(meshes[a], meshes[b]) > reach:
                continue
            inter = mans[a] ^ mans[b]
            vol = float(inter.volume()) if not inter.is_empty() else 0.0
            depth = _thickness(inter) if vol > 0 else 0.0
            gap = 0.0 if vol > 0 else float(mans[a].min_gap(mans[b], reach))
            if depth > tol:
                rel = "overlap"
            elif gap <= tol:
                rel = "contact"
            elif gap < reach:
                rel = "near"
            else:
                continue
            area = None
            if areas and rel == "contact":
                area = min(_touch_area(meshes[a], meshes[b], tol), _touch_area(meshes[b], meshes[a], tol))
            pairs.append({"a": a, "b": b, "gap": round(gap, 4), "overlapVolume": round(vol, 4),
                          "overlapDepth": round(depth, 4), "area": None if area is None else round(area, 2),
                          "relation": rel})
    return pairs, skipped


def _signed_gap(row) -> float:
    """Positive: clear by this much; negative: interfering to this depth."""
    return -row["overlapDepth"] if row["relation"] == "overlap" else row["gap"]


def _fit_gap(mate) -> tuple[float, float]:
    """The radial gap window (lo, hi) mm a mate's fit allows (negative: interference)."""
    from .fits import fit_window

    w = fit_window(mate["fit"], float(mate["diameter"]), mate.get("family", "plastic"), mate.get("size"))
    if not w.get("clearance"):
        raise ValueError(f"fit {mate['fit']!r} gives no clearance window")
    lo, hi = w["clearance"]
    return lo / 2.0, hi / 2.0


def _mates(doc, by_pair, errors, tol):
    out = []
    for j, mt in enumerate(doc.get("mates") or []):
        a, b, kind = mt.get("a"), mt.get("b"), mt.get("kind", "contact")
        if kind not in MATE_KINDS:
            errors.append(f"mate {j + 1}: kind {kind!r} is not one of {MATE_KINDS}")
            continue
        row = by_pair.get(frozenset((a, b)))
        res = {"a": a, "b": b, "kind": kind, "ok": True, "detail": None}
        g = _signed_gap(row) if row else None
        res["gap"] = g
        if row is None:
            # nothing within reach: apart. Fine for a clearance, a failure for a mate that must touch
            ok = kind == "clear"
            why = None if ok else f"{a} and {b} are apart (more than the search reach), or a mesh is missing"
        elif kind in ("contact", "seat"):
            ok = row["relation"] == "contact"
            why = None if ok else (f"{a} and {b} overlap by {row['overlapDepth']:.3f} mm" if row["relation"] == "overlap"
                                   else f"{a} is {row['gap']:.3f} mm off {b} (touch is within {tol:g} mm)")
            if ok and kind == "seat" and mt.get("minArea") is not None and (row["area"] or 0.0) < float(mt["minArea"]):
                ok, why = False, f"the seat of {a} on {b} is {row['area']:.1f} mm2, the mate needs {mt['minArea']} mm2"
            res["area"] = row["area"]
        elif kind == "clear":
            if "fit" in mt:
                lo, hi = _fit_gap(mt)
                want = lo
            else:
                want = float(mt.get("min", 0.0))
            ok = g >= want - 1e-9
            why = None if ok else f"{a} keeps {g:.3f} mm from {b}, the mate needs {want:.3f} mm"
            res["limit"] = want
        else:      # press: the fit decides how deep
            lo, hi = _fit_gap(mt) if "fit" in mt else (-float(mt.get("max", 0.0)), -float(mt.get("min", 0.0)))
            ok = lo - tol <= g <= hi + tol
            why = None if ok else (f"{a} and {b} sit at {g:+.3f} mm (negative is interference), "
                                   f"the fit allows {lo:+.3f} to {hi:+.3f}")
            res["limit"] = [lo, hi]
        res["ok"], res["detail"] = bool(ok), why
        if not ok:
            errors.append(f"mate {a} / {b} ({kind}): {why}")
        out.append(res)
    return out


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _path_blocked(mesh, built_man, axis, distance, tol):
    """The distance (mm out from the seat) at which `mesh`, moving in along `axis`, first
    shares more than `tol` of thickness with `built_man`, or None."""
    ext = float(np.min(mesh.extents))
    step = max(0.5 * ext, distance / MAX_STEPS)
    n = int(np.ceil(distance / step))
    mover = _manifold(mesh)
    d = _unit(axis)
    for k in range(1, n + 1):          # k = 0 is the seat itself, which the mates judge
        s = min(k * step, distance)
        moved = mover.translate(tuple(-d * s))
        inter = moved ^ built_man
        if not inter.is_empty() and _thickness(inter) > tol:
            return s
    return None


def lint(m, tol: float | None = None) -> dict:
    """The contact graph of a docpack manifest (`docpack.load`) and what is wrong with it:
    {"errors", "warnings", "pairs", "mates", "islands"}."""
    from . import docpack

    tol = float(m.get("contactTolerance", TOUCH if tol is None else tol))
    errors, warnings = [], []
    meshes = {}
    for p in m["parts"]:
        mesh = docpack.mesh_of(m, p)
        if mesh is not None:
            meshes[p["id"]] = mesh
    # search far enough to see every clearance a mate asks for
    need = [float(x["min"]) for x in (m.get("mates") or []) if x.get("kind") == "clear" and "min" in x]
    reach = m.get("reach", max([10.0 * tol] + [2.0 * v for v in need]))
    pairs, skipped = contact_graph(meshes, tol, reach=reach)
    for k, why in skipped.items():
        warnings.append(f"part {k}: mesh is {why}; its contacts are not checked")
    by_pair = {frozenset((r["a"], r["b"])): r for r in pairs}
    mates = _mates(m, by_pair, errors, tol)
    allowed = {frozenset((x["a"], x["b"])) for x in (m.get("mates") or []) if x.get("kind") == "press"}
    for r in pairs:
        if r["relation"] == "overlap" and frozenset((r["a"], r["b"])) not in allowed:
            errors.append(f"interference: {r['a']} and {r['b']} share {r['overlapVolume']:.2f} mm3, "
                          f"{r['overlapDepth']:.3f} mm thick (tolerance {tol:g}); declare a `press` mate if intended")
    # connectivity: contacts, declared mates, and fasteners from step parts into their part
    steps = m.get("steps") or []
    adj = {k: set() for k in meshes}
    for r in pairs:
        if r["relation"] in ("contact", "overlap"):
            adj[r["a"]].add(r["b"])
            adj[r["b"]].add(r["a"])
    for st in steps:
        for f in st.get("fasteners", []):
            into = f.get("into")
            for pid in st.get("parts", []):
                if into in adj and pid in adj and into != pid:
                    adj[pid].add(into)
                    adj[into].add(pid)
    islands = []
    heldmap = {}
    if steps and steps[0].get("parts"):
        ground = [p for p in steps[0]["parts"] if p in adj]
        seen = set(ground)
        todo = list(ground)
        while todo:
            for q in adj[todo.pop()]:
                if q not in seen:
                    seen.add(q)
                    todo.append(q)
        islands = sorted(set(adj) - seen)
        for k in islands:
            errors.append(f"floating: {k} touches nothing that joins it to {', '.join(ground) or 'the first step'}")
        press = [(x["a"], x["b"]) for x in (m.get("mates") or []) if x.get("kind") == "press"]
        ties = press + [(pid, f["into"]) for st in steps for f in st.get("fasteners", []) for pid in st.get("parts", [])
                        if f.get("into") in meshes and pid != f.get("into")]
        grav = [tuple(float(c) for c in g) for g in m.get("gravity", [[0, 0, -1]])]
        grav = [tuple(np.asarray(g) / np.linalg.norm(g)) for g in grav]
        heldmap = held(meshes, pairs, set(ground), ties, grav, tol, float(m.get("friction", 0.0)))
        for k, h in heldmap.items():
            if k in islands:
                continue
            if not h["held"]:
                if len(h["free"]) == 12:
                    errors.append(f"unsupported: {k} touches only parts that are loose themselves, or only along lines: no load path holds it")
                else:
                    errors.append(f"unsupported: {k} rests on its neighbours but they cannot hold its weight ({', '.join(h['free'][:6])} unresisted)")
            elif h["free"]:
                warnings.append(f"loose: {k} is held against its weight but free to move under {', '.join(h['free'][:6])}")
    # order and path, step by step
    built = set()
    for n, st in enumerate(steps, 1):
        new = [p for p in st.get("parts", []) if p in meshes]
        if built:
            for pid in new:
                joined = any(q in built for q in adj[pid])
                if not joined:
                    warnings.append(f"step {n}: {pid} is added to nothing built so far (no contact, no fastener into one)")
        if st.get("axis") is not None and st.get("distance") and built:
            try:
                man = _manifold_union([meshes[q] for q in built])
            except ValueError:
                man = None
            for pid in new:
                if man is None:
                    break
                s = _path_blocked(meshes[pid], man, st["axis"], float(st["distance"]), tol)
                if s is not None:
                    errors.append(f"step {n}: {pid} is blocked {s:.2f} mm from its seat travelling along "
                                  f"{[round(x, 3) for x in _unit(st['axis'])]} by what is already built")
        built |= set(new)
    return {"errors": errors, "warnings": warnings, "pairs": pairs, "mates": mates, "islands": islands,
            "held": {k: {"held": v["held"], "free": v["free"]} for k, v in heldmap.items()}, "tolerance": tol}


def _manifold_union(meshes):
    import manifold3d as m3d

    return m3d.Manifold.batch_boolean([_manifold(x) for x in meshes], m3d.OpType.Add)
