"""
Whether air passes a product's vents, and how hot its parts run for it (docs/INTERIOR.md, `vents`).

Three readings, each on the delivered parts with the components in place:

- what of a vent is open (`passage`). Going in from the wall's outer face, air has left a hole's prism by its sides and has the rest
  of its end still ahead; what both come to, at the depth where that is least, is the area the vent passes. A rib across it takes
  its width; a wall across all of it at a distance h leaves edge x h (a poppet valve's curtain).
- whether the air behind it reaches the part that makes heat (`_rooms`): the free space of the product on a 0.4 mm grid, where a wall
  counts for every cell it touches, so a way through under about 0.8 mm is not seen.
- the air and heat that go through (`rise`): the room inside at one temperature, each vent driven by the difference in weight of the
  air inside and out at its own height (the level where the two are equal comes from what goes in having to come out), its wall
  losing heat to the room by `convection.natural_h`, and the part losing its own to the air inside by the same.

A vent's resistance (`flow`) is the sum of what holds at each end: sharp-edged, rho/2 (v/Cd)^2 with cooling.CD; slow, creeping flow
through a hole of radius r, mu Q 3 / r^3, and its depth L, mu Q 8 L / (pi r^4) (Sampson 1891; Dagan, Weinbaum & Pfeffer 1982), for a
slot of width w and length l, 32 mu Q / (pi w^2 l) and 12 mu Q L / (w^3 l). Small products need both: two slots of 30 mm2, one
20 mm over the other, pass 0.70 of what the sharp-edged rule alone says with the air inside 10 K warmer.

Checked against closed forms (tests/test_interiorvents.py): two vents of one size, H apart, pass Cd A sqrt(g' H) (Linden,
Lane-Serff & Smeed 1990); one tall opening trades Cd A/3 sqrt(g' H) with the room (Brown & Solvason 1962). And against the
repo's own solver of the moving air (airflow.solve, itself checked on de Vahl Davis' cavity; radiation left out of both) on a slice of
a 60 x 40 mm box, a 30 x 8 mm block in it: 5 W a metre sealed, the block 22.0 K over the room for the solver's 24.4; with slots 4 mm
high low and high on both sides 17.7 for 17.7, 8 mm high 15.7 for 16.3; 15 W and 4 mm, 41.6 for 40.4. Simulation only: nobody has
measured a whole product here.

A product is stood on its `rest`, which for one that hangs on a wall is the wall: the row says what the other ways up read.

Not seen: what a part loses by conduction through what holds it, so it runs cooler than read where a wide seat carries it; a hot spot on
it (the reading is its mean); what a hole in the roof alone trades with the room; a fan; the sun; a room warmer than 25 C.
"""
from __future__ import annotations

import math

import numpy as np

from .convection import air_properties, natural_h
from .cooling import CD, G

AMBIENT = 25.0                                         # C
CELL = 0.4                                             # mm, the grid the free space is read on
MOST = 1.2e7                                           # cells of it; a larger product is read on a coarser one
WORDS = ("vent", "vents", "air", "louvre", "louver")       # an opening is a vent by its name (a grille may be there for sound)
BANDS = 12                                             # a tall vent is this many, one over another


def resistance(area: float, edge: float, depth: float, t: float = 30.0) -> tuple[float, float]:
    """(a, b) of  pressure = a Q + b Q^2  (Pa, m^3/s) through a hole of `area` mm^2 and `edge` mm round it, `depth` mm deep."""
    rho, _cp, _k, mu = (float(x) for x in air_properties(t))
    A, P, L = area * 1e-6, edge * 1e-3, max(depth, 0.0) * 1e-3
    if P * P < 1.5 * 4 * math.pi * A:                  # about as round as a circle (which has P^2 = 4 pi A)
        r = math.sqrt(A / math.pi)
        a = mu * (3.0 / r ** 3 + 8.0 * L / (math.pi * r ** 4))
    else:                                              # a slot: w l = A, w + l = P / 2
        w = P / 4 - math.sqrt(max((P / 4) ** 2 - A, 0.0))
        a = mu / (A / w) * (32.0 / (math.pi * w ** 2) + 12.0 * L / w ** 3)
    return a, 0.5 * rho / (CD * A) ** 2


def flow(vents, inside: float, outside: float = AMBIENT) -> tuple[float, list[float]]:
    """(m^3/s that come in, m^3/s out through each vent (negative: in)) with the air inside at `inside` C. `vents`: [{"area", "edge",
    "depth" mm, "z": (low, high) mm up}]. The pressure inside is the one that lets in what goes out."""
    from scipy.optimize import brentq
    if inside <= outside + 1e-9 or not vents:
        return 0.0, [0.0] * len(vents)
    ro, ri = (float(air_properties(t)[0]) for t in (outside, inside))
    bands = []
    for i, v in enumerate(vents):
        lo, hi = v["z"]
        n = BANDS if hi - lo > 1.0 else 1
        a, b = resistance(v["area"], v["edge"], v["depth"], 0.5 * (inside + outside))
        for k in range(n):                             # (a band passes its share of the whole hole's flow at the same pressure)
            bands.append((i, lo + (k + 0.5) * (hi - lo) / n, a * n, b * n * n))
    z, a, b = (np.array([q[j] for q in bands]) for j in (1, 2, 3))
    push = (ro - ri) * G * z * 1e-3

    def through(p):
        d = push - p
        return np.sign(d) * (np.sqrt(a * a + 4 * b * np.abs(d)) - a) / (2 * b)
    if np.ptp(push) < 1e-12:
        return 0.0, [0.0] * len(vents)
    q = through(brentq(lambda p: float(through(p).sum()), push.min(), push.max(), xtol=1e-12))
    return float(-q[q < 0].sum()), [float(q[[j for j, c in enumerate(bands) if c[0] == i]].sum()) for i in range(len(vents))]


def _box_h(size, t, ambient, emissivity=0.9):
    """(W/(m^2 K) over a box's six faces, m^2) as it stands, `size` (x, y, up) mm."""
    x, y, z = (float(q) for q in size)
    a = np.array([x * y, x * y, 2 * (x + y) * z]) * 1e-6
    h = natural_h(np.full(3, t), ambient, np.array([1.0, -1.0, 0.0]), z, x * y / (2 * (x + y)), emissivity=emissivity)
    return float((h * a).sum() / a.sum()), float(a.sum())


def rise(watts: float, part, box, vents, wall: float = 2.0, k: float = 0.2, ambient: float = AMBIENT,
         emissivity: float = 0.9, own: float | None = None) -> dict:
    """How hot a part of `part` mm (x, y, up) giving off `own` W (None: all of `watts`) gets in a product of `box` mm where `watts` are
    made, with walls `wall` mm thick of `k` W/(m K): {"air", "part" C, "flow" l/s, "carried": share of the heat the air takes out}."""
    from scipy.optimize import brentq

    def out(t):                                        # W the room inside loses at t
        _q = flow(vents, t, ambient)[0]
        rho, cp, *_ = air_properties(t)
        gone = float(rho) * float(cp) * _q * (t - ambient)
        # the wall's own temperature: what the air gives it, it gives the room
        def short(tw):
            hi, a = _box_h(box, t, tw, emissivity)
            ho, _ = _box_h(box, tw, ambient, emissivity)
            g = a * (t - tw) / (1 / hi + wall * 1e-3 / k)
            return g - ho * a * (tw - ambient), g
        tw = brentq(lambda x: short(x)[0], ambient, t) if t > ambient + 1e-6 else ambient
        return gone + short(tw)[1], gone, _q
    top = ambient + 1.0
    while out(top)[0] < watts and top < 1500:
        top = ambient + 2 * (top - ambient)
    air = brentq(lambda t: out(t)[0] - watts, ambient + 1e-6, top, xtol=1e-3)
    _all, gone, q = out(air)

    own = watts if own is None else float(own)
    if own <= 0:
        return {"air": air, "part": air, "flow": 1e3 * q, "carried": gone / watts}

    def given(t):
        h, a = _box_h(part, t, air, emissivity)
        return h * a * (t - air) - own
    hot = air + 1.0
    while given(hot) < 0 and hot < 3000:
        hot = air + 2 * (hot - air)
    return {"air": air, "part": brentq(given, air + 1e-6, hot, xtol=1e-3), "flow": 1e3 * q, "carried": gone / watts}


# ------------------------------------------------------------------ the product

def passage(solids: dict, hole, inward, step: float = 0.2) -> dict | None:
    """What of one hole lets air by. `solids`: {id: Manifold}, parts and components; `hole`: a Manifold, the hole's own shape,
    through the wall. {"area", "edge" of the hole, "open" mm^2 that passes, "depth" of wall, "by": the body that takes most where it is
    least, "at": that place, "end": mm inward (its frame's z) where the wall ends}; None where no wall stands round it."""
    import manifold3d as m3d
    import shapely

    from .spec import _frame, _polygons
    R = _frame(inward)
    T = np.hstack([R, np.zeros((3, 1))])
    H = hole.transform(T)
    shadow = H.project()
    S = _polygons(shadow)
    if S.is_empty:
        return None
    lo, hi = float(H.bounding_box()[2]), float(H.bounding_box()[5])
    far = hi + S.area / S.length + 1.0                 # (a wall across all of it farther in than area / edge takes nothing)
    near = m3d.Manifold.extrude(shadow.offset(1.0), far - lo + 2.0).translate((0.0, 0.0, lo - 1.0))
    solids = {i: m.transform(T) ^ near for i, m in solids.items()}
    solids = {i: m for i, m in solids.items() if not m.is_empty()}
    ring = shapely.segmentize(S.buffer(0.15).boundary, 0.3)
    pts = shapely.get_coordinates(ring)
    wall, best, side, end = None, None, 0.0, lo
    for z in np.arange(lo + 0.5 * step, far, step):
        cuts = {i: _polygons(m.slice(z)) for i, m in solids.items()}
        if not cuts:
            return None
        shut = np.zeros(len(pts), bool)
        for q in cuts.values():
            shapely.prepare(q)
            shut |= shapely.contains_xy(q, pts[:, 0], pts[:, 1])
        if wall is None:
            if shut.mean() < 0.5:
                continue
            wall = z
        if shut.mean() >= 0.5 and z <= hi + step:
            end = z + 0.5 * step
        taken = {i: q.intersection(S) for i, q in cuts.items()}
        over = shapely.union_all(list(taken.values()))
        left = S.area - over.area + side
        if best is None or left < best["open"] - 1e-9:
            by = max(taken, key=lambda i: taken[i].area)
            at = (over.representative_point() if not over.is_empty else S.representative_point())
            best = {"open": left, "by": by if taken[by].area > 0.01 * S.area else None,
                    "at": [round(float(x), 2) for x in R.T @ np.array([at.x, at.y, z])]}
        side += step * S.length * float(1.0 - shut.mean())
        if side >= S.area:
            break
    if wall is None:
        return None
    return {"area": float(S.area), "edge": float(S.length), **best, "open": max(min(best["open"], float(S.area)), 0.0),
            "depth": max(end - wall + 0.5 * step, 0.0), "end": end, "outline": S, "frame": R}


def _rooms(r):
    """(labels of the free space inside, their grid's origin, CELL): 0 is matter, or outside. Outside is what a 6 mm ball rolls into."""
    from scipy import ndimage
    from scipy.ndimage import distance_transform_edt as edt
    c0 = r.cols(r.parts[0].id, 2)
    fine = max(CELL, float((np.prod(r.hi - r.lo + 14.0) / MOST) ** (1 / 3)))
    m = max(int(math.ceil(fine / r.h - 1e-6)), 1)
    cell, pad = m * c0.h, int(math.ceil(7.0 / (m * c0.h)))
    z0 = float(r.lo[2]) - 0.37 * cell
    nu, nv, nz = c0.nu // m + 1, c0.nv // m + 1, int((r.hi[2] - z0) / cell) + 2
    edge = np.zeros((nu * nv, nz + 1), np.int32)
    for i in r.solids():
        c = r.cols(i, 2)
        at = (c.cell // c.nv // m) * nv + (c.cell % c.nv) // m
        np.add.at(edge, (at, np.clip(((c.lo - z0) / cell).astype(int), 0, nz)), 1)
        np.add.at(edge, (at, np.clip(((c.hi - z0) / cell).astype(int) + 1, 0, nz)), -1)
    solid = np.pad((np.cumsum(edge, 1)[:, :nz] > 0).reshape(nu, nv, nz), pad)
    ball = 3.0 / cell
    roomy = edt(~solid) > ball
    lab, _ = ndimage.label(roomy)
    out = np.zeros_like(solid)
    out[lab == lab[0, 0, 0]] = True
    out = edt(~out) <= ball
    lab, _ = ndimage.label(~solid & ~out)
    return lab, np.array([c0.u0, c0.v0, z0]) - pad * cell + 0.5 * np.array([(m - 1) * c0.h, (m - 1) * c0.h, cell]), cell


def _conducts(material) -> float:
    """W/(m K) of a part's material; a plastic's 0.2 where nobody says."""
    from .materials import material_from_spec
    from .thermal import conductivity
    try:
        return float(conductivity(material_from_spec(material)))
    except (ValueError, TypeError, KeyError):
        return 0.2


def _is_vent(o) -> bool:
    import re
    return any(w in WORDS for w in re.split(r"[^a-z]+", str(o.get("id", "")).lower()))


def read(r) -> dict:
    """{"vents": [..], "heat": [..]} of an interior._Reading."""
    import shapely

    from .interior import _mesh_of
    from .shapes import manifold_from_trimesh
    from .spec import _leg_direction
    solids, left = {}, []
    for b in r.bodies():
        try:
            solids[b.id] = manifold_from_trimesh(b.mesh)
        except Exception:  # noqa: BLE001 - a mesh that is not closed stands in no section, and is named
            left.append(b.id)
    lab, origin, cell = _rooms(r)

    def room(X):
        ijk = np.round((X - origin) / cell).astype(int)
        ok = ((ijk >= 0) & (ijk < lab.shape)).all(1)
        ids = lab[tuple(ijk[ok].T)]
        return set(np.unique(ids[ids > 0]).tolist())
    hot = {i: room(np.vstack([b.mesh.triangles_center + d * cell * b.mesh.face_normals for d in (1.0, 2.0)]))
           for i, b in r.comps.items() if b.d.get("watts") or b.d.get("maxTemp") is not None}
    total = sum(float(b.d.get("watts") or 0.0) for b in r.comps.values())
    rest = r.p.get("rest") or "-z"
    vents, used = [], {str(x) for b in r.comps.values() for x in [(b.d.get("alignTo") or {}).get("opening"), *(b.d.get("through") or [])]}
    for n, o in enumerate(r.p.get("openings") or []):
        if o.get("shape") is None or o.get("inward") is None:
            continue
        way = _leg_direction(o["inward"], f"opening {o.get('id')}")
        bodies = []
        try:
            hole = manifold_from_trimesh(_mesh_of(o["shape"], r.base))
        except Exception:  # noqa: BLE001 - an opening whose shape is not closed is no hole that can be read
            vents.append({"id": str(o.get("id") or f"opening-{n}"), "vent": _is_vent(o) and str(o.get("id")) not in used, "holes": []})
            continue
        for h in hole.decompose():
            q = passage(solids, h, way) if h.volume() > 1e-3 else None
            if q is None:
                continue
            S, R = q.pop("outline"), q.pop("frame")
            x0, y0, x1, y1 = S.bounds
            g = np.stack(np.meshgrid(np.arange(x0, x1, cell), np.arange(y0, y1, cell), [q["end"] + cell * j for j in range(1, 5)]), -1).reshape(-1, 3)
            g = g[shapely.contains_xy(S, g[:, 0], g[:, 1])] @ R
            far = (np.array([[x, y, q["end"]] for x, y in S.exterior.coords]) if S.geom_type == "Polygon" else
                   np.array([[x, y, q["end"]] for x in (x0, x1) for y in (y0, y1)])) @ R
            bodies.append({**q, "rooms": room(g), "rim": far})
        vents.append({"id": str(o.get("id") or f"opening-{n}"), "vent": _is_vent(o) and str(o.get("id")) not in used, "holes": bodies})
    heat = []
    k = min(_conducts(p.d.get("material")) for p in r.parts)              # (the least of them)
    t = 2 * sum(float(p.mesh.volume) for p in r.parts) / max(sum(float(p.mesh.area) for p in r.parts), 1e-9)

    def stood(i, side, sealed=False):
        """Component `i` with the product on that side of it: rise(), and the vents that are in it."""
        up, b = -_leg_direction(side, "rest"), r.comps[i]
        axes = [a for a in range(3) if abs(up[a]) < 0.5] + [int(np.argmax(np.abs(up)))]
        by = [{"area": h["open"], "edge": h["edge"] * h["open"] / h["area"], "depth": h["depth"], "id": v["id"],
               "z": (float((h["rim"] @ up).min()), float((h["rim"] @ up).max()))}
              for v in vents for h in v["holes"] if h["rooms"] & hot[i] and h["open"] > 0.02 * h["area"]]
        return {**rise(total, np.ptp(b.mesh.bounds, axis=0)[axes], (r.hi - r.lo)[axes], [] if sealed else by, t, k,
                       own=float(b.d.get("watts") or 0.0)), "through": sorted({v["id"] for v in by})}
    for i in hot if total > 0 else ():
        ways = [stood(i, side)["part"] for side in ("-x", "+x", "-y", "+y", "-z", "+z")]
        heat.append({"id": i, "watts": float(r.comps[i].d.get("watts") or 0.0), "limit": r.comps[i].d.get("maxTemp"), **stood(i, rest),
                     "sealed": stood(i, rest, True), "on": rest, "ways": (min(ways), max(ways))})
    return {"watts": total, "vents": vents, "heat": heat, "hot": {i: q for i, q in hot.items() if r.comps[i].d.get("watts")}, "notRead": left}


def vents(r) -> dict:
    """The interior report's measure (interior.grade): each vent, and each part that makes heat."""
    from .interior import _measure, _row
    got, rows = read(r), []
    for v in got["vents"]:
        h = v["holes"]
        if not h:
            if v["vent"]:
                rows.append(_row(f"{v['id']}: air", None, "unmeasured", "its shape is not closed, or no wall stands round it", unit="share open"))
            continue
        a, free = sum(q["area"] for q in h), sum(q["open"] for q in h)
        least = min(h, key=lambda q: q["open"] / q["area"])
        met = [q for q in h if not got["hot"] or any(q["rooms"] & s for s in got["hot"].values())]
        passes = sum(q["open"] for q in met)
        said = f"{100 * free / a:.0f}% of its {a:.0f} mm2 open" + (
            f" ({least['by']} stands in it)" if least["by"] and free < 0.99 * a else "")
        if got["hot"] and len(met) < len(h):
            said += (f"; {len(h) - len(met)} of {len(h)} holes lead" if len(h) > 1 else "; it leads") + " to no air that the "\
                + " or the ".join(got["hot"]) + " stands in"
        if not v["vent"]:
            verdict = "info"
        else:
            verdict = "fail" if passes < 0.02 * a else "pass"
        rows.append(_row(f"{v['id']}: air", passes / a, verdict, said, unit="share open", at=least["at"], area=round(a, 1),
                         open=round(free, 1), by=least["by"], limit={"above": 0.0} if v["vent"] else None,
                         fix="clear what stands behind it, or leave the vent out"))
    for q in got["heat"]:
        lim = q["limit"]
        cool = q["sealed"]["part"] - q["part"]
        rows.append(_row(f"{q['id']}: heat", q["part"] - AMBIENT, "info" if lim is None else "pass" if q["part"] <= float(lim) else "fail",
                         f"{q['watts']:g} of the product's {got['watts']:g} W: about {q['part']:.0f} C in a room at {AMBIENT:g} stood on {q['on']} "
                         f"({q['ways'][0]:.0f} to {q['ways'][1]:.0f} on its other sides), the air round it {q['air']:.0f}; "
                         + (f"its openings ({', '.join(q['through'])}) pass {60 * q['flow']:.2f} l/min, take out {100 * q['carried']:.0f}% of the heat and make it "
                            f"{cool:.1f} K cooler than sealed" if q["through"] and q["flow"] > 0 else "no air goes through, the walls take it all")
                         + ("" if lim is not None else "; no `maxTemp` given to hold it to"), unit="K over the room",
                         limit=None if lim is None else {"max": float(lim) - AMBIENT}, flow=round(60 * q["flow"], 3),
                         carried=round(q["carried"], 3), sealed=round(q["sealed"]["part"] - AMBIENT, 1),
                         fix="larger vents low and high, a bigger box, or a path for the heat into the case"))
    if not rows:
        rows = [_row("vents", None, "info", "no vent, and no component that says it makes heat (`watts`)")]
    return _measure("vents", "Air passes the vents", rows, ("vents",))
