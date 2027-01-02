"""
What a hand asks of a split product (`feel`, `switch`), put on the half that carries it. shells.apply_split calls this.

The targets are written for the closed product. One half is designed at a time, so each target goes where its force goes:

- **squeeze**: both halves between the same two hands move together, so their stiffnesses add: each gets the share of the
  force its part of the pressed face takes, and the same travel. Two halves inside their shares add up to a product inside
  the whole, whatever the joint carries beside them (a stiff joint only adds to it).
- **drop**, **isolate**: the half the part is mounted on.
- **touch**: the half its zone is on.
- **switch**: the half under the finger; the press comes back into the half the switch is seated on, as a load there.

Where a half does not reach what the target is held by (a cell on the base, landing on the cover) it is held on its rim,
where the other half bears: that half is taken as stiff, and `assumes` in the report says so. A target no half can carry
is refused in words.
"""

from __future__ import annotations

import copy

import numpy as np

OTHER = {"base": "cover", "cover": "base"}
LEAST = 0.02                    # of a pressed face: less than this is the edge of it, and no half's target
SEAT_GIVES = 0.1                # of the switch's own travel: what its seat on the other half may add to the click


def _facing(ext, halves, face, shape) -> dict:
    """{half: how much of the exterior that faces `face` is its}, by the area seen from there."""
    import trimesh

    from .feel import _axis
    a, sg = _axis(face)
    out = {}
    m = ext.to_manifold()
    for sd, h in halves.items():
        g = (m ^ h.to_manifold()).to_mesh()
        tm = trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts), process=False)
        if not len(tm.faces):
            out[sd] = 0.0
            continue
        P, f = trimesh.sample.sample_surface(tm, 20000, seed=0)
        w = np.maximum(sg * tm.face_normals[f][:, a], 0.0) * (np.abs(ext.sdf(np.asarray(P))) < 0.05)
        if shape is not None:
            w = w * (shape.sdf(np.asarray(P)) <= 0)
        out[sd] = float(w.mean() * tm.area)
    return out


def shares(spec, study, halves, ext, held_in, side_of, base_dir=None) -> dict:
    """{half: its part of a location (feel.py's region, shape or face)}, adding up to 1; empty where no half has any."""
    from .shapes import shape_from_spec
    from .shells import _samples
    if isinstance(spec, (list, tuple)):
        got = [shares(s, study, halves, ext, held_in, side_of, base_dir) for s in spec]
        return _whole({sd: sum(g.get(sd, 0.0) for g in got) for sd in halves})
    spec = {"region": spec} if isinstance(spec, str) else spec
    shape = shape_from_spec(spec["shape"], base_dir) if spec.get("shape") is not None else None
    if "face" in spec:
        return _whole(_facing(ext, halves, spec["face"], shape))
    rid = spec.get("region")
    if rid is not None and rid != "skin":
        region = next((p for p in study.get("preserve") or [] if p.get("id") == rid), None)
        sd = held_in.get(rid) or (side_of(region["shape"]) if region else None)
        return {} if sd is None else {sd: 1.0} if sd in halves else {"base": 0.5, "cover": 0.5}
    sk = study.get("skin")
    t = float(sk["thickness"] if isinstance(sk, dict) else sk or 1.0)
    P = _samples(shape if shape is not None else ext, 0.6, 40000)
    e = ext.sdf(P)
    near = float(spec.get("within") or 0.0) + 0.3
    P = P[(e <= 0) & (e >= -t)] if rid == "skin" else P[e <= near]
    return _whole({sd: float((h.sdf(P) <= 0).sum()) if len(P) else 0.0 for sd, h in halves.items()})


def _under_finger(points, direction, halves, ext) -> dict:
    """{half: share} of the presses at `points` (2 coordinates across `direction`, or 3) that come down on it."""
    from .feel import _axis
    a, sg = _axis(direction)
    lo, hi = (np.asarray(v, float) for v in ext.bounds())
    s = np.arange(0.0, hi[a] - lo[a] + 0.1, 0.1)
    others, out = [k for k in range(3) if k != a], dict.fromkeys(halves, 0.0)
    for p in points:
        at = np.asarray(p, float)
        P = np.zeros((len(s), 3))
        P[:, others] = at if len(at) == 2 else at[others]
        P[:, a] = (hi[a] - s) if sg < 0 else (lo[a] + s)
        inside = np.flatnonzero(ext.sdf(P) <= -0.05)
        if len(inside):
            out[min(halves, key=lambda sd: float(halves[sd].sdf(P[inside[:1]])[0]))] += 1.0  # noqa: B023
    return _whole(out)


def _whole(v: dict) -> dict:
    total = sum(v.values())
    v = {k: x / total for k, x in v.items() if total > 0 and x / total >= LEAST}
    return {k: x / sum(v.values()) for k, x in v.items()}


def _scaled(t: dict, p: float) -> dict:
    """A squeeze at the share `p` of its force, the travel as it is."""
    t = copy.deepcopy(t)
    if t.get("force") is not None:
        t["force"] = round(float(t["force"]) * p, 6)
    if t.get("stiffness") is not None:
        k = t["stiffness"]
        t["stiffness"] = {q: round(x * p, 6) for q, x in k.items()} if isinstance(k, dict) else \
            [round(x * p, 6) for x in k] if isinstance(k, (list, tuple)) else round(float(k) * p, 6)
    return t


def feel_of_halves(study, halves, ext, held_in, side_of, rim, base_dir=None) -> tuple[dict, list]:
    """({half: its `feel` block}, what went where) of study["feel"]. rim: {half: the location of its rim}."""
    block = study["feel"]
    targets, rows = {"base": [], "cover": []}, []
    for i, t in enumerate(block.get("targets") or []):
        kind, name = t.get("kind"), t.get("name") or f"{t.get('kind')}-{i}"
        on, by = {"squeeze": ("press", "hold"), "drop": ("mass", "lands"), "isolate": ("mount", "hold"),
                  "touch": ("zone", "hold")}.get(kind, (None, None))
        if on is None:
            raise ValueError(f"feel.targets[{i}]: kind must be squeeze, drop, isolate or touch, got {kind!r}")
        where, hold = t.get(on), t.get(by)
        if kind == "touch":
            from .feel import _axis
            a, sg = _axis(t.get("direction", "-z"))
            hold = hold or {"face": ("-" if sg < 0 else "+") + "xyz"[a]}         # as feel.py holds it
            where = {"region": "skin", "shape": t["zone"]} if t.get("zone") is not None else None
        got = _under_finger(t["points"], t.get("direction", "-z"), halves, ext) if kind == "touch" and t.get("points") else \
            shares(where, study, halves, ext, held_in, side_of, base_dir) if where is not None else {}
        if not got:
            raise ValueError(f"split: no half carries the {kind} target '{name}': its `{on}` ({where}) is on neither the base nor "
                             "the cover. Give it a place on one of them")
        if len(got) > 1 and kind != "squeeze":
            raise ValueError(f"split: the {kind} target '{name}' is on both halves ({', '.join(f'{k} {v:.0%}' for k, v in got.items())} "
                             f"of its `{on}`), and only a squeeze can be shared. Give one target to each half, or move the cut (split.at)")
        held = shares(hold, study, halves, ext, held_in, side_of, base_dir) if hold is not None else {}
        for sd, p in got.items():
            mine = _scaled(t, p) if p < 1 else copy.deepcopy(t)
            row = {"name": name, "kind": kind, "half": sd, "share": round(p, 3)}
            if kind == "squeeze" and p < 1:
                row["assumes"] = "both halves are pressed the same distance, so their stiffnesses add"
            if sd not in held:
                if kind == "drop" and "direction" not in mine and isinstance(mine["lands"], dict) and "face" in mine["lands"]:
                    mine["direction"] = mine["lands"]["face"]
                mine[by] = copy.deepcopy(rim[sd])
                row["heldBy"] = "its rim"
                row["assumes"] = f"the {OTHER[sd]} it bears on is stiff"
            mine["name"] = name
            targets[sd].append(mine)
            rows.append(row)
    out = {}
    for sd, ts in targets.items():
        if not ts:
            continue
        b = {k: copy.deepcopy(v) for k, v in block.items() if k not in ("targets", "contrast")}
        b["targets"] = ts
        out[sd] = b
    for j, c in enumerate(block.get("contrast") or []):
        zones = {c["softer"], c["firmer"]}
        sd = next((s for s in out if zones <= {t["name"] for t in out[s]["targets"]}), None)
        if sd is None:
            raise ValueError(f"split: feel.contrast[{j}] compares {sorted(zones)}, which are not on one half: each is designed alone")
        out[sd].setdefault("contrast", []).append(copy.deepcopy(c))
    return out, rows


def _most(b) -> list:
    """The hardest press each place of a switch block allows, in its own unit."""
    vals = [p.get("max") or p.get("min") or 0.0 for p in b.get("presses") or []]
    top = (b.get("field") or {}).get("max") or 0.0
    return [float(v) for v in vals + (list(top) if isinstance(top, (list, tuple)) else [top])]


def switch_of_halves(study, halves, ext, held_in, side_of, seat=None) -> tuple[dict, dict | None, list]:
    """({half: its `switch` block}, the load on the other half, what went where) of study["switch"]. seat: the region that
    holds the switch (its board's mount). The load: {"half", "case", "limit"}, the hardest press on the seat and how far it may give
    at the click, which the pressed half's block counts as the seat's own give."""
    from .feel import _axis
    b = copy.deepcopy(study["switch"])
    press = [p["at"] for p in b.get("presses") or []]
    if b.get("field"):
        c, r = np.asarray(b["field"].get("center") or [0.0, 0.0], float), float(b["field"].get("radius") or 0.0)
        press += [list(c + r * np.array(d)) for d in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]
    face = set(_under_finger(press, b.get("pressDirection", "-z"), halves, ext))
    plunger = next((p for p in study.get("preserve") or [] if p.get("id") == (b.get("output") or {}).get("region")), None)
    if plunger is not None:
        sd = held_in.get(plunger["id"]) or side_of(plunger["shape"])
        face |= {sd} if sd in halves else set(halves)
    if len(face) != 1:
        raise ValueError("split: the switch's presses and the plunger they move are not on one half"
                         + ("" if face else " (no press is over the part)") + ": move the cut (split.at) below the plunger's tip")
    top = face.pop()
    bears = (b.get("output") or {}).get("bearsOn") or {}
    if bears.get("part") or bears.get("compliance") is not None:
        return {top: b}, None, [{"name": "press", "kind": "switch", "half": top, "share": 1.0}]      # a plate of its own, not a half
    seat = bears.get("region") or seat
    under = held_in.get(seat) or next((side_of(p["shape"]) for p in study.get("preserve") or [] if p.get("id") == seat), None)
    if under not in halves:
        raise ValueError("split: the press has nothing to come back into: no half holds the switch or the board it is on "
                         f"({'no mount for it' if seat is None else repr(seat) + ' is on neither half'}). Give the switch, or its board, a mount")
    rows = [{"name": "press", "kind": "switch", "half": top, "share": 1.0}]
    if under == top:
        b["output"]["bearsOn"] = {"region": seat}
        rows[0]["seat"] = {"region": seat, "half": top}
        return {top: b}, None, rows
    unit = 0.00980665 if b.get("unit") == "gf" else 1.0
    click = unit * float(b["output"].get("trigger") or 0.0)
    most = unit * max(_most(b) + [float(b["output"].get("trigger") or 0.0)])
    a, sg = _axis(b.get("pressDirection", "-z"))
    F = [0.0, 0.0, 0.0]
    F[a] = round(sg * most, 6)
    case = {"name": "press-on-the-seat", "loads": [{"region": seat, "force": F}]}
    limit, gives = None, SEAT_GIVES * float(b["output"].get("travel") or 0.0)
    if click > 0 and gives > 0:
        b["output"]["bearsOn"] = {"compliance": round(gives / click, 6)}
        limit = {"name": "switch-seat", "region": seat, "maxTravel": round(gives * most / click, 4), "cases": [case["name"]]}
    rows.append({"name": "press", "kind": "switch's seat", "half": under, "share": 1.0, "region": seat, "force": round(most, 3),
                 **({"givesAtTheClick": round(gives, 4), "assumes": "the seat gives all it may, a tenth of the switch's travel"} if limit else {})})
    return {top: b}, {"half": under, "case": case, "limit": limit}, rows


def wall_alone(raw: dict, ext, thickness: float, base_dir=None, pitch: float = 1.0) -> list:
    """The squeezes a closed product's bare wall is already too stiff for, before anything is drawn in it: [{"name", "stiffness",
    "most", "gives" (mm at the force), "wall" (mm that would be inside, or None), "say"}]. raw: the whole product's study. Nothing
    added inside can soften a wall, so a search for such a target only ever ends with the least it may draw, and misses."""
    import trimesh
    from skimage.measure import marching_cubes

    from .feel import feel_readings_cut
    from .spec import study_from_dict
    ask = [t for t in (raw.get("feel") or {}).get("targets") or [] if t.get("kind") == "squeeze"]
    if not ask:
        return []
    st = study_from_dict({**{k: v for k, v in raw.items() if k not in ("fasteners", "switch")}, "feel": {"targets": ask}}, base_dir)
    lo, hi = (np.asarray(v, float) for v in ext.bounds())
    h = min(0.25, thickness / 3.0)
    ax = [np.arange(lo[i] - 2 * h, hi[i] + 2.5 * h, h) for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    d = ext.sdf(G).reshape([len(a) for a in ax])

    def read(t):
        v, f, _n, _c = marching_cubes(np.maximum(d, -t - d), 0.0, spacing=(h,) * 3, gradient_direction="ascent")
        rows, _info = feel_readings_cut(st, trimesh.Trimesh(v + lo - 2 * h, f), max(pitch, 0.5))
        return {r["name"]: (float(r["directions"][0]["stiffness"]), r["maxStiffness"]) for r in rows}

    now = read(thickness)
    over = {n: v for n, v in now.items() if v[1] is not None and v[0] > 1.1 * v[1]}       # (read on a 1 mm grid: 78 and 85 on one wall)
    if not over:
        return []
    k = max(v[0] / v[1] for v in over.values())
    t1 = thickness * k ** (-1 / 2.5)             # between a wall's stretching (t) and its bending (t^3); read, then set right
    then = read(t1) if t1 > 1.2 * h else {}
    out = []
    for n, (got, most) in over.items():
        wall = None
        if n in then and then[n][0] < got:
            p = float(np.log(got / then[n][0]) / np.log(thickness / t1))
            wall = round(thickness * (most / got) ** (1 / max(p, 1.0)), 2)
        F = next((float(t["force"]) for t in ask if (t.get("name") or "") == n and t.get("force") is not None), None)
        gives = None if F is None else F / got
        out.append({"name": n, "stiffness": round(got, 1), "most": round(most, 1), "gives": gives and round(gives, 3), "wall": wall,
                    "say": f"{n}: the {thickness:g} mm wall alone, closed and with nothing in it, is {got:.0f} N/mm where at most {most:.0f} is asked"
                           + (f" ({gives:.2g} mm at {F:g} N)" if gives else "") + ". Nothing drawn inside makes it softer: "
                           + (f"it takes a wall of about {wall:g} mm, " if wall else "it takes a thinner wall, ")
                           + "a softer material, or a target that lets it give less"})
    return out


def read_closed(study, halves: dict, apart: dict, pitch: float | None = None) -> list:
    """The squeezes of a split product read on its two halves together. study: the whole product's, with its `feel` block; halves:
    {half: delivered mesh}; apart: {target: [N/mm of each half by itself]}. A lip and snaps with a gap between them carry
    something between nothing (`apart`: the halves side by side, their stiffnesses added) and all there is (`joined`: one piece), so
    a squeeze is right only where both ends of that are in its window."""
    import dataclasses

    from .feel import feel_readings_cut
    from .shapes import manifold_from_trimesh, trimesh_from_manifold
    block = study.raw["feel"]
    mine = [t for t in block.get("targets") or [] if t.get("kind") == "squeeze"]
    if not mine:
        return []
    st = dataclasses.replace(study, raw={**study.raw, "feel": {**{k: v for k, v in block.items() if k != "contrast"}, "targets": mine}})
    st.base_dir = getattr(study, "base_dir", None)
    whole = None
    for m in halves.values():
        m = manifold_from_trimesh(m)
        whole = m if whole is None else whole + m
    rows, _info = feel_readings_cut(st, trimesh_from_manifold(whole), float(pitch or max(0.5 * (study.pitch or 1.0), 0.5)))
    out = []
    for r in rows:
        joined, loose = float(r["directions"][0]["stiffness"]), float(sum(apart.get(r["name"]) or [0.0]))
        lo, hi = r["minStiffness"] or 0.0, r["maxStiffness"] or float("inf")
        out.append({"name": r["name"], "window": [r["minStiffness"], r["maxStiffness"]], "apart": loose, "joined": joined,
                    "ok": bool(lo <= loose <= hi and lo <= joined <= hi)})
    return out
