"""
Why a part changed: every feature that differs between two delivered parts,
each with the check that fails without it.

`explain(old, new, mesh_old, mesh_new, read=...)` (`loadpath explain OLD_OUT
NEW_OUT`; rebuild.json's `explained`) lists the features and, for each, takes
the change back and reads the new study's own checks. An explanation is the
check that then fails, with its value without the feature, its value now and
its limit, and the study inputs that changed and reach that check. It is not
prose, and a change no check asks for says so (`required: false`).

Features, named as facenames.py names faces:

- `preserve/<id>`, `keepOut/<id>`, `envelope`: a drawn shape the study moved,
  resized, added or dropped. Taken back: the old part's material there
  (for a hole, also the new bosses left undrilled). The
  check is geometric (the preserve's missing volume, the keep-out's filled
  volume, material outside the envelope).
- `near/<id>`: the body between them, split by the nearest drawn shape.
  `grown`: the new part less what it added there is analysed under the new
  study; what fails (a case's safety factor, a deflection, buckling, or the
  load no longer being joined to a support) is why the material is there.
  `thinned`: putting material back can only break a geometric check, so either
  one does, or the reason is the mass it saves.

`grown` zones that can each go alone but not together carry their joint failure,
with `jointly` naming the others: the load is shared.

`leaner`: when the part passes with every `grown` zone taken back at once, what it
weighs and reads then. The search left that much on the table.

`inputs` are the changed study paths that can reach the check (studydiff.impact),
not a finding of which of several did it: with one edit it is that edit.

Resolution: both meshes are voxelized on one grid at half of geomdiff's pitch
(four voxels in the smallest member the study allows). A body surface counts as
moved when it went further than half that member (geomdiff.diff_pitch), over at
least the volume of a ball that member wide; less is summed in `belowResolution`, not explained. Drawn shapes are compared exactly.

Assumed: a zone is a feature (two struts that meet at one boss are one entry);
adding material does not weaken the part, so a `thinned` zone gets no analysis
(untrue under gravity, a thermal block or vibration: it then says so in `note`).
Checked against: a bar with a pin load and a hole, where the answer is known by
hand (tests/test_studydiff.py), and quick runs of the four change parts of
loadpath/evals/survive.
"""
from __future__ import annotations

import numpy as np

from .studydiff import diff_studies, impact

__all__ = ["checks", "explain", "summary"]

_BUDGET = 20_000_000                  # voxels in the shared grid (a distance field each way: about 0.5 GB)
_SKIN = 0.01                          # mm of surface position two exact solids may differ by (facenames' tolerance)
_BODY_FORCES = ("gravity", "thermal", "vibration", "inertiaRelief", "durability")


# --- the checks a part is held to ---------------------------------------------

def checks(study, rep: dict) -> list[dict]:
    """study._margin's terms one by one: [{check, case?, value, limit, margin}], margin >= 1 passes. A term this
    list does not know shows up as `margin` when it governs."""
    from .study import _margin

    g, out = study.goal, []

    def add(check, value, limit, margin, **more):
        out.append({"check": check, **more, "value": _r(value), "limit": _r(limit), "margin": _r(margin)})

    for c in rep.get("cases") or []:
        if g.safety_factor is not None and c.get("safetyFactor") is not None:
            add("safetyFactor", c["safetyFactor"], g.safety_factor, c["safetyFactor"] / g.safety_factor, case=c["name"])
        if g.max_deflection is not None and c.get("deflection"):
            add("maxDeflection", c["deflection"], g.max_deflection, g.max_deflection / c["deflection"], case=c["name"])
        for r in c.get("clearances") or []:
            if r.get("travel"):
                add("clearance", r["travel"], r["maxTravel"], r["maxTravel"] / r["travel"], case=c["name"])
    if g.safety_factor is not None and g.buckling and rep.get("bucklingFactor") is not None:
        add("buckling", rep["bucklingFactor"], g.safety_factor, rep["bucklingFactor"] / g.safety_factor)
    m = _margin(study, rep)
    if m is not None and m < 0.999 * min([c["margin"] for c in out], default=np.inf):
        add("margin", m, 1.0, m)
    return out


def _r(x):
    return None if x is None else float(f"{float(x):.4g}")


# --- names and shapes ----------------------------------------------------------

def _shapes(study) -> dict:
    """{name: (kind, region or None, shape)} of what the study draws."""
    from .facenames import _envelope, _regions

    byid = {("preserve", r.id): r for r in study.preserve} | {("keepOut", r.id): r for r in study.keep_out}
    return {r["name"]: (r["kind"], byid.get((r["kind"], r["id"])), r["shape"]) for r in _regions(study) + _envelope(study)}


def _solid(shape):
    from .sharp import exact_manifold

    return exact_manifold(shape)


def _box(man):
    b = np.asarray(man.bounding_box(), float)
    return b[:3], b[3:]


def _drawn_changes(sa: dict, sb: dict) -> list[dict]:
    """The drawn shapes that differ, exactly: [{feature, status, ...}]."""
    out = []
    for name in list(sa) + [n for n in sb if n not in sa]:
        a, b = (_solid(s[name][2]) if name in s else None for s in (sa, sb))
        if a is None or b is None:
            out.append({"feature": name, "status": "new" if a is None else "gone"})
            continue
        # a shift of the whole surface by _SKIN is the same shape
        if float((a - b).volume() + (b - a).volume()) <= _SKIN * float(b.surface_area()):
            continue
        (la, ha), (lb, hb) = _box(a), _box(b)
        size, move = (hb - lb) - (ha - la), 0.5 * (lb + hb - la - ha)
        row = {"feature": name, "status": "moved" if np.abs(size).max() <= _SKIN else "resized"}
        if np.abs(move).max() > _SKIN:
            row["moved"] = [_r(round(v, 4)) for v in move]
        if np.abs(size).max() > _SKIN:
            row["resized"] = [_r(round(v, 4)) for v in size]
        out.append(row if len(row) > 2 else {**row, "status": "reshaped"})
    return out


def _path_of(name: str) -> str:
    """studydiff's path of a drawn shape: `keepOut/screws[0.1]` -> `keepOut[screws].shape.shapes[0].shapes[1]`."""
    if name.startswith("envelope"):
        return "designSpace"
    head, _, at = name.partition("[")
    kind, rid = head.split("/", 1)
    return f"{kind}[{rid}]" + (".shape" + "".join(f".shapes[{i}]" for i in at[:-1].split(".")) if at else "")


def _inputs(changes, name: str | None = None, case: str | None = None) -> list[str]:
    """The study paths that changed and reach a drawn shape (`name`) or a check (of load case `case`)."""
    if name is not None:
        p = _path_of(name)
        hit = [c.path for c in changes if c.path == p or (c.path.startswith(p) and c.path[len(p)] in ".[")
               or p.startswith(c.path)]
        if hit:
            return hit
        # a shape the spec expanded (a fastener's pad and bore) has no path of its own
        return [c.path for c in changes if "domain" in impact(c)]
    other = lambda p: case is not None and p.startswith("loadCases[") and not p.startswith(f"loadCases[{case}]")
    return [c.path for c in changes if impact(c) and not other(c.path)]


# --- the comparison ------------------------------------------------------------

def explain(old: dict, new: dict, mesh_old, mesh_new, read=None, base_old=None, base_new=None,
            budget: int = _BUDGET, seconds: float | None = None) -> dict:
    """`old`, `new`: the study dicts; the meshes: the delivered parts (trimesh). `read(mesh) -> (study, report)`
    analyses a mesh under the new study (rebuild.verify_under: the reading the part was delivered on);
    without it the `grown` zones are named but not tested (`because: null`). `seconds`: start no further analysis
    after this long; the zones left (the smallest) are not tested either."""
    import time

    from scipy import ndimage

    from .geomdiff import diff_pitch
    from .shapes import manifold_from_trimesh, trimesh_from_manifold
    from .spec import study_from_dict
    from .voxels import choose_pitch, mesh_solid

    t0 = time.time()
    st_a, st_b = study_from_dict(old, base_dir=base_old), study_from_dict(new, base_dir=base_new)
    changes = diff_studies(old, new)
    A, B = manifold_from_trimesh(mesh_old), manifold_from_trimesh(mesh_new)
    sa, sb = _shapes(st_a), _shapes(st_b)
    rho = st_b.material.density / 1000.0                       # g / mm^3
    drawn = _drawn_changes(sa, sb)
    features = [_explain_drawn(row, st_b, sb, A, B, changes) for row in drawn]

    member = diff_pitch(st_a, st_b)
    lo = np.minimum(mesh_old.bounds[0], mesh_new.bounds[0])
    hi = np.maximum(mesh_old.bounds[1], mesh_new.bounds[1])
    p = choose_pitch(hi - lo, 0.5 * member, budget)
    ga, org, _ = mesh_solid(mesh_old, p, bounds=(lo, hi))
    gb, _, _ = mesh_solid(mesh_new, p, bounds=(lo, hi))
    far = max(member, 2.0 * p)
    zones, below = [], 0.0
    # a changed drawn shape owns the change inside it; the rest goes to the nearest drawn shape of the new study
    mine = [s[r["feature"]][2] for r in drawn for s in (sa, sb) if r["feature"] in s and not r["feature"].startswith("envelope")]
    near = [(n, v[2]) for n, v in sb.items() if v[0] != "envelope"]
    for sign, here, there in (("grown", gb, ga), ("thinned", ga, gb)):
        mask = here & ~there
        if not mask.any():
            continue
        depth = ndimage.distance_transform_edt(~there) * p if there.any() else np.full(there.shape, np.inf)
        idx = np.argwhere(mask)
        pts = org + idx * p
        keep = np.ones(len(idx), bool)
        for shape in mine:
            keep &= np.asarray(shape.sdf(pts), float) > p
        idx, pts = idx[keep], pts[keep]
        if not len(idx):
            continue
        d = depth[tuple(idx.T)]
        own = np.argmin(np.stack([np.abs(np.asarray(s.sdf(pts), float)) for _, s in near]), axis=0) if near \
            else np.zeros(len(idx), int)
        for k in np.unique(own):
            sel = own == k
            lab = np.zeros(mask.shape, bool)
            lab[tuple(idx[sel].T)] = True
            comp, _ = ndimage.label(lab, structure=np.ones((3, 3, 3), bool))
            at = comp[tuple(idx[sel].T)]
            real = np.isin(at, np.unique(at[d[sel] > far]))     # the pieces with somewhere a real move
            below += float((~real).sum()) * p ** 3
            if not real.any():
                continue
            q = idx[sel][real]
            name = "near/" + (near[k][0].split("/", 1)[1] if near else "part")
            twin = next((z for z in zones if z["feature"] == name and z["status"] == sign), None)
            if twin:                                            # a boss and its bore: one place, one name
                twin["_idx"] = np.concatenate([twin["_idx"], q])
            else:
                zones.append({"feature": name, "status": sign, "_idx": q})
    # a zone smaller than a ball of the smallest member is the voxels round a moved wall, not a feature
    least = np.pi / 6.0 * (2.0 * member) ** 3
    below += sum(len(z["_idx"]) for z in zones if len(z["_idx"]) * p ** 3 < least) * p ** 3
    zones = [z for z in zones if len(z["_idx"]) * p ** 3 >= least]
    for z in zones:
        q = z["_idx"]
        z["volume"] = _r(len(q) * p ** 3)
        z["center"] = [_r(round(v, 2)) for v in org + q.mean(axis=0) * p]
        z["_man"] = _blocks(q, org, p)
    zones.sort(key=lambda z: -z["volume"])

    keep_b = _join([_solid(v[2]) for v in sb.values() if v[0] == "keepOut"])
    design = _join([_solid(v[2]) for v in sb.values() if v[0] != "keepOut"])
    for z in (z for z in zones if z["status"] == "thinned"):
        back = (A - B) ^ z["_man"]
        z["because"] = _blocked(back, keep_b, design, sb, changes) or [
            {"check": "mass", "without": _r((float(B.volume()) + float(back.volume())) * rho), "now": _r(float(B.volume()) * rho),
             "inputs": _inputs(changes)}]
        z["required"] = z["because"][0]["check"] != "mass"
        if any(k in new for k in _BODY_FORCES):
            z["note"] = "not analysed with the material back: this study's loads or limits depend on mass"
    grown = [z for z in zones if z["status"] == "grown"]
    out = {"inputsChanged": [c.path for c in changes], "pitch": _r(p), "resolves": _r(far),
           "belowResolution": _r(below), "mass": {"before": _r(float(A.volume()) * st_a.material.density / 1000.0),
                                                  "after": _r(float(B.volume()) * rho)}}
    if grown and read is not None:
        now = _reading(read, B, st_b, trimesh_from_manifold, p)
        extra = B - A
        less = lambda zs: B - (extra ^ _join([z["_man"] for z in zs]))
        without = lambda zs: _reading(read, less(zs), st_b, trimesh_from_manifold, p)
        bare = without(grown)
        every = _failing(bare, now, changes)
        if all(c["margin"] >= 1.0 for c in bare):
            # none of it is needed, not even together: a lighter part that holds the loads is already known
            out["leaner"] = {"mass": _r(float(less(grown).volume()) * rho), "checks": bare}
        n, late = 2, lambda: seconds is not None and time.time() - t0 > seconds
        for z in grown:
            z["because"] = every
            if every and len(grown) > 1:
                z["because"], n = (None, n) if late() else (_failing(without([z]), now, changes), n + 1)
        rest = [z for z in grown if not z["because"]]
        if every and len(rest) > 1 and not late():
            # each can go alone: do they hold the load between them?
            shared, n = _failing(without(rest), now, changes) if len(rest) < len(grown) else every, n + (len(rest) < len(grown))
            for z in rest if shared else []:
                z["because"], z["jointly"] = shared, [o["feature"] for o in rest if o is not z]
        for z in grown:
            z["required"] = None if z["because"] is None else bool(z["because"])
        out["analyses"] = n
        out["checks"] = now
    else:
        for z in grown:
            z["because"], z["required"] = None, None
    out["features"] = features + [{k: v for k, v in z.items() if not k.startswith("_")} for z in zones]
    return out


def _join(mans):
    import manifold3d as m3d

    return m3d.Manifold.batch_boolean(mans, m3d.OpType.Add) if len(mans) > 1 else (mans[0] if mans else None)


def _blocks(idx, org, p):
    """The voxels as one solid: runs along z as boxes, grown by a hair so neighbours overlap instead of touching."""
    import manifold3d as m3d

    q = idx[np.lexsort((idx[:, 2], idx[:, 1], idx[:, 0]))]
    cut = np.flatnonzero((np.diff(q[:, 0]) != 0) | (np.diff(q[:, 1]) != 0) | (np.diff(q[:, 2]) != 1)) + 1
    a, b = np.r_[0, cut], np.r_[cut, len(q)] - 1
    # half a voxel out plus one more: the changed skin's own surface is up to a voxel outside the centres
    lo, hi = org + (q[a] - 1.0) * p, org + (q[b] + 1.0) * p
    return _join([m3d.Manifold.cube(list(map(float, h - l))).translate(list(map(float, l))) for l, h in zip(lo, hi)])


def _explain_drawn(row, st_b, sb, A, B, changes) -> dict:
    from .spec import cuts_of
    from .verify import drawn_kept

    name, out = row["feature"], dict(row)
    inputs = _inputs(changes, name=name)
    if row["status"] == "gone":
        # the new study asks for nothing here, so no check of it can fail
        return {**out, "because": [{"check": "study", "inputs": inputs}], "required": False}
    kind, region, shape = sb[name]
    solid = _solid(shape)
    if kind == "envelope":
        design = _join([_solid(v[2]) for v in sb.values() if v[0] != "keepOut"])
        val, limit, check = (lambda m: float((m - design).volume())), _SKIN * float(design.surface_area()), "outsideDesignSpace"
    elif kind == "preserve":
        cut = _join([_solid(k.shape) for k in cuts_of(st_b, region)])
        want = solid - cut if cut is not None else solid
        from .drawncheck import MISSING_SHARE
        val, limit, check = (lambda m: float((want - m).volume())), MISSING_SHARE * float(want.volume()), "preserveMissing"
    else:
        kept = drawn_kept(st_b)
        from .drawncheck import MISSING_SHARE
        val = lambda m: float(((m - kept if kept is not None else m) ^ solid).volume())
        limit, check = MISSING_SHARE * float(solid.volume()), "keepOutIntrusion"
        # without it: the old material and the new drawn shapes, undrilled there (a boss that moved with its hole)
        A = _join([A] + [_solid(v[2]) for v in sb.values() if v[0] == "preserve"])
    was, now = val(A), val(B)
    out["required"] = bool(was > limit and now <= limit)
    out["because"] = [{"check": check, "region": name, "without": _r(was), "now": _r(now), "limit": _r(limit),
                       "inputs": inputs}] if out["required"] else []
    if not out["required"]:
        out["note"] = "the old part already meets it" if was <= limit else "the new part does not meet it either"
    return out


def _blocked(back, keep, design, sb, changes) -> list:
    """The geometric checks the old material would break under the new study, by the shape it breaks."""
    out = []
    v = float(back.volume())
    # a zone's old material counts as blocked when most of it cannot come back
    inside = float((back ^ keep).volume()) if keep is not None else 0.0
    outside = float((back - design).volume()) if design is not None else 0.0
    if v <= 0 or inside + outside <= 0.5 * v:
        return out
    if inside > 0:
        worst = max((n for n, s in sb.items() if s[0] == "keepOut"), key=lambda n: float((back ^ _solid(sb[n][2])).volume()))
        out.append({"check": "keepOutIntrusion", "region": worst, "without": _r(inside), "now": 0.0, "limit": 0.0,
                    "inputs": _inputs(changes, name=worst)})
    if outside > inside:
        out.insert(0, {"check": "outsideDesignSpace", "region": "envelope", "without": _r(outside), "now": 0.0, "limit": 0.0,
                       "inputs": _inputs(changes, name="envelope")})
    return out


def _reading(read, man, study, to_mesh, reach) -> list:
    """The checks of a solid. In pieces it is not analysed: the check is `onePiece`, with the load that no
    longer reaches a support, else the support that came off. `reach`: mm within which the piece touches a load's or support's shape."""
    byid = {r.id: r.shape for r in study.keep_out + study.preserve}
    where = lambda x: x.shape if x.shape is not None else byid.get(x.region)
    pieces = [m for m in man.decompose() if m.volume() > 0]
    # (load case, None for a support; its name): shape
    places = {(None, f"support/{sp.region or i}"): where(sp) for i, sp in enumerate(study.supports)}
    places |= {(c.name, f"load/{ld.region or i}"): where(ld) for c in study.load_cases for i, ld in enumerate(c.loads)}

    def touched(m):
        v = np.asarray(m.to_mesh().vert_properties[:, :3], float)
        return {k for k, s in places.items()
                # a bore is touched at its wall (no shared volume), a pad or a clamp by being filled
                if s is not None and (float(np.min(s.sdf(v))) <= reach or float((m ^ _solid(s)).volume()) > 0.0)}

    on = [touched(m) for m in pieces]
    if not any(on):
        return [{"check": "onePiece", "value": 0, "limit": 1, "margin": 0.0}]
    # the piece that holds the most; one that touches nothing it does not (a scrap on the wall the part bolts to)
    # falls away, and what is left is analysed
    main = max(range(len(on)), key=lambda i: (len(on[i]), pieces[i].volume()))
    held = [main] + [i for i, t in enumerate(on) if i != main and not t <= on[main]]
    if len(held) > 1:
        # the loads no support holds any more; when every load is still held, the supports that came off
        fixed = {x for i in held for x in on[i] if any(c is None for c, _ in on[i])}
        lost = sorted({x for i in held for x in on[i] if x[0] is not None and x not in fixed}) or \
            sorted({x for i in held for x in on[i] if x not in on[main]}, key=str)
        return [{"check": "onePiece", **({"case": c} if c else {}), "region": r, "value": len(held), "limit": 1, "margin": 0.0}
                for c, r in lost]
    st, rep = read(to_mesh(pieces[main]))
    return checks(st, rep)


def _failing(without: list, now: list, changes) -> list:
    """The checks that fail without the feature and read better with it, worst first."""
    key = lambda c: (c["check"], c.get("case"))
    have = {key(c): c for c in now}
    out = []
    for c in sorted(without, key=lambda c: c["margin"]):
        n = have.get(key(c)) or ({"value": 1, "margin": 1.0} if c["check"] == "onePiece" else None)
        if c["margin"] < 1.0 and (n is None or n["margin"] > c["margin"]):
            out.append({"check": c["check"], **{k: c[k] for k in ("case", "region") if k in c}, "without": c["value"],
                        "now": n and n["value"], "limit": c["limit"], "inputs": _inputs(changes, case=c.get("case"))})
    return out


def summary(d: dict) -> list[str]:
    """One line or two per feature, for the terminal."""
    out = [f"edited: {', '.join(d['inputsChanged']) or 'nothing'}"]
    for f in d["features"]:
        size = ", ".join(str(v) for v in (f.get("moved") and f"by {f['moved']} mm", f.get("resized") and f"by {f['resized']} mm in size",
                                          f.get("volume") and f"{f['volume']} mm3") if v)
        b = (f.get("because") or [None])[0]
        if b is None:
            why = "not tested" if f.get("required") is None else f.get("note", "no check needs it")
        elif b["check"] == "study":
            why = "the study dropped it"
        elif b["check"] == "mass":
            why = f"no check needs the material back; saves {b['without'] - b['now']:.2g} g"
        else:
            where = ", ".join(b[k] for k in ("case", "region") if b.get(k))
            why = f"{b['check']}" + (f" ({where})" if where else "") + f": {b['without']} without it, {b['now']} now, limit {b['limit']}"
            if f.get("jointly"):
                why += f"; only together with {', '.join(f['jointly'])}"
            if b["inputs"] != d["inputsChanged"]:
                why += f"; from {', '.join(b['inputs'])}"
        out.append(f"{f['status']:<8} {f['feature']} {size}\n         {why}")
    if d.get("leaner"):
        out.append(f"leaner   with all of the growth taken back the part still holds its loads: {d['leaner']['mass']} g "
                   f"against {d['mass']['after']} g")
    return out
