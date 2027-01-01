"""Are the edges of the openings clean? A torn hole passes a strength check, a clearance check and a look at the whole part.

Every opening (and every pocket a snap hook drops into) has a drawn outline. Just outside it stands the material that makes its edge. Walk round
the outline and read, along the opening's axis, how thick that material is (an opening) or how far under the joint it starts (a pocket).
On a drawn edge the reading is level, or level but for a few steps where a rib or a lip begins. On a torn one it wanders. So a point is
clean when the reading stays within the finest detail the process makes over a millimetre of the outline, and the check is the
share of the outline that is not. A plain step costs nothing.

A pocket's sides are read too: just inside its drawn faces (OFF) nothing may stand. Cut on a coarse grid, a puck's six pockets had
material over 5 to 8% of their faces while their edges read as little as 1%; cut as drawn, 0.0%.

A hole drawn deeper than the wall (`depth`) has a lining, and that has to stand all the way round: where the material beside the outline ends
short of the hole's drawn floor, that length is not as drawn, step or no step. On 2026-12-31 the room made for a board case's USB port had
taken half the lining of the two button holes beside it. Its ends were clean steps, so the edge alone read 0%; now both read 50 to 60%.

The lip that stands beside a hook's pocket ends half a millimetre past it, where neither reading goes (`lip_ends`): just inside that end, going out
from the lip's inner face, nothing may be missing before the wall. On 2027-01-01 a puck scored 11 of 11 with four of its eight ends bitten into and a
0.3 mm post left standing; those four read 11 to 43%, the others 0.

Checked on 2026-12-31 by eye against close-ups. Drawn edges read 0: every opening of the makers' room sensor and pendant, and of our pendant.
A puck whose base the general optimizer had filled read 3% at its port and 5 to 28% at its six pockets. One false alarm is known: TinyWATCH's own
USB port reads 11%, because its slot runs through a wall that curves away, where thickness changes on a clean edge too.
"""
from __future__ import annotations

import numpy as np

SPAN = 1.0               # mm of outline a level is judged over
DETAIL = 0.1             # mm: one SLS or MJF layer
OFF = 0.15               # mm outside the outline: past the fillet of a meshed edge, inside any wall that can be printed
RAGGED = 0.03            # share of the outline allowed to wander. A choice, just under the least torn port seen (3.2%)


def _outline(tool, axis, at):
    """The drawn outlines of `tool` across `axis` at `at`, each grown by OFF: closed lists of points and outward sense, 3D."""
    from shapely.geometry import Polygon

    cut = tool.section(np.eye(3)[axis], np.eye(3)[axis] * at)
    if cut is None:
        return []
    flat = [k for k in range(3) if k != axis]
    out = []
    for loop in cut.discrete:
        p = Polygon(np.asarray(loop)[:, flat])
        p = p if p.is_valid else p.buffer(0)
        if p.area < 0.1:
            continue
        ring = p.buffer(OFF, quad_segs=8).exterior
        s = np.arange(0, ring.length, 0.1)
        xy = np.array([ring.interpolate(q).coords[0] for q in s])
        P = np.full((len(s), 3), float(at))
        P[:, flat] = xy
        out.append(P)
    return out


def _read(part, P, into, start, reach, thick):
    """Along `into` from `start` mm before P: how thick the first material is (`thick`) or how far on it starts; `reach` where there is none."""
    from embreex import mesh_construction as mc
    from embreex import rtcore_scene as rs

    sc = rs.EmbreeScene()
    mc.TriangleMesh(sc, part.vertices.astype(np.float32), part.faces.astype(np.int32))
    O, D = P - start * into, np.tile(into, (len(P), 1))
    first = sc.run(O.astype(np.float32), D.astype(np.float32), query="DISTANCE").astype(float)
    if not thick:
        return np.where(first < start + reach, first - start, reach)
    then = sc.run((O + (np.minimum(first, 1e3) + 1e-3)[:, None] * into).astype(np.float32), D.astype(np.float32), query="DISTANCE").astype(float)
    return np.where(first < start + reach, np.minimum(then, reach), np.nan)


def _wander(v, slopes=False):
    """Millimetres of a closed reading (every 0.1 mm) that are neither level nor a plain step. With `slopes`, a stretch that only ever goes one way is where the drawn
    side runs into a curved wall, no tear: that comes back (the sides of a puck's pockets, down its rounded floor, read 5% ragged)."""
    from scipy import ndimage as ndi

    n = max(3, int(round(SPAN / 0.1)))
    w = np.where(np.isfinite(v), v, 1e3)
    off = ndi.maximum_filter1d(w, n, mode="wrap") - ndi.minimum_filter1d(w, n, mode="wrap") > DETAIL
    if off.all():
        return 0.1 * len(v)
    start = int(np.argmin(off))
    off = np.roll(off, -start)                                   # start on a clean point, so no run crosses the end
    w = np.roll(w, -start)
    lab, k = ndi.label(off)
    for i in range(1, k + 1 if slopes else 1):
        d = np.diff(w[lab == i])
        if np.abs(d).sum() - abs(d.sum()) < DETAIL:
            lab[lab == i] = 0
    return 0.1 * sum(max(0, c - n - 2) for c in np.bincount(lab)[1:])        # a step is off level for just the window that sees it


def _short(part, P, into, start, depth):
    """Millimetres of the outline where the hole's lining ends above the floor the hole is drawn to."""
    top, thick = (_read(part, P, into, start, depth + 1.0, t) for t in (False, True))
    return 0.1 * int((np.nan_to_num(top + thick, nan=0.0) < depth - DETAIL).sum())


def _left(part, tool, axis, sign, at):
    """The share of a pocket's drawn faces, below the joint, with material standing OFF inside them."""
    import trimesh

    P, f = trimesh.sample.sample_surface_even(tool, 2000, seed=0)
    keep = sign * (P[:, axis] - at) > OFF
    return float(part.contains((P - OFF * tool.face_normals[f])[keep]).mean()) if keep.any() else 0.0


def lip_ends(part, ends, deep=1.2):
    """`ends`: [{"id", "at": where the lip's end meets the wall's inner face at the joint, "along": into the lip, "inward": off the wall, "into": into
    the half}], all unit vectors. The share of each end's foot, `deep` mm down from the joint, that is missing between its inner face and the wall.
    An end with no lip at it is not reported."""
    rows = []
    U, S = np.arange(4.0, -0.25, -0.02), np.arange(0.15, deep + 1e-9, 0.15)
    for e in ends:
        at, along, out, into = (np.asarray(e[k], float) for k in ("at", "along", "inward", "into"))
        P = at + OFF * along + U[None, :, None] * out + S[:, None, None] * into
        there = part.contains(P.reshape(-1, 3)).reshape(len(S), len(U))
        seen = np.maximum.accumulate(there, axis=1)              # from the first material on, out to the wall
        if not there.any() or not (there & (U > 0.5)).any():
            continue
        share = float((seen & ~there).sum() / seen.sum())
        rows.append({"id": e["id"], "kind": "lip end", "ragged": round(share, 3), "ok": bool(share <= RAGGED)})
    return rows


def rims(part, openings, pockets=(), skin=1.6) -> dict:
    """`part`: the delivered halves as one mesh, or one half. `openings`: [{"id", "tool": mesh, "inward": "-z", "at": level of the outside,
    "depth": mm from there to the floor the hole is drawn to, where it is drawn deeper than the wall}];
    `pockets`: [{"id", "tool": mesh, "inward", "at": level of the joint}]. Returns {"ok", "rims": [{"id", "ragged", "ok"}], "worst"}."""
    rows = []
    for kind, some in (("opening", openings), ("pocket", pockets)):
        for o in some:
            ax, sign = "xyz".index(o["inward"][1]), 1.0 if o["inward"][0] == "+" else -1.0
            into = np.eye(3)[ax] * sign
            deep = o["at"] + sign * (0.5 * skin if kind == "opening" else 0.5)
            loops = _outline(o["tool"], ax, deep)
            size = sum(len(P) for P in loops)
            if not size:
                continue
            bad = 0.0
            for P in loops:
                P = P.copy()
                P[:, ax] = o["at"]
                before = 4.0 if kind == "opening" else 0.05
                deep_ = 2.5 * skin if kind == "opening" else float(np.ptp(o["tool"].bounds[:, ax]))
                v = _read(part, P, into, before, deep_, True)
                if kind == "pocket":                             # its sides start at the joint, or lower, and end somewhere: both edges show
                    top = _read(part, P, into, before, deep_, False)
                    bad += max(_wander(top, True), _wander(np.minimum(top + np.nan_to_num(v, nan=0.0), deep_), True))
                else:
                    bad += max(_wander(v), _short(part, P, into, before, o["depth"]) if o.get("depth") else 0.0)
            share = bad / (0.1 * size)
            if kind == "pocket":
                share = max(share, _left(part, o["tool"], ax, sign, o["at"]))
            rows.append({"id": o["id"], "kind": kind, "outlineMm": round(0.1 * size, 1), "raggedMm": round(bad, 1),
                         "ragged": round(float(share), 3), "ok": bool(share <= RAGGED)})
    rows.sort(key=lambda r: -r["ragged"])
    return {"ok": all(r["ok"] for r in rows), "rims": rows, "worst": rows[0] if rows else None, "limit": RAGGED}
