"""
What a good interior layout is, in millimetres: the needs and costs
placement.py places by, and the reasons it gives.

**Clearance has a source** (interiorfits.side_gap): each side of a part gets
half the play its seat needs to take it with both at their tolerances. A pouch cell also grows: "up to 10%
thicker" over its life, and the compartment has to allow for it (Jauch,
White Paper: Guide to the Design of Lithium Polymer Batteries, 02-2019,
checked 2026-12-31). That growth is reserved on the side away from the face
the cell is held by, and kept clear of other parts.

**Where a part goes when no rule says** (`Costs`). Four lengths, each one a
lever arm the interior has to carry in a landing, so they add without
weights of their own:

  carry   the gap from the part to the nearest skin that can hold it, times
          its share of the mass. The moment at the root of whatever holds it
          is m G times that gap.
  even    across the axes it is not held on, d^2 / g: d how far it is off the
          middle of its room, g half the room. Two ribs reaching a and b mm
          bend as 1/a^3 and 1/b^3; for the same room the longer one costs
          more than the shorter one saves, so equal gaps are the least.
  spin    e^2 / k for the whole product: e the centre of mass's offset from
          the exterior's centre, k the exterior's radius of gyration. A
          landing's share that goes into spin is e^2 / (k^2 + e^2), so a
          small offset is nearly free and a large one is not.

  open    a part slid sideways on its way in is open that way: nothing
          printed can stand in the room it came through, so what stops it
          sliding back is at least the length of that slide away, or reaches
          that far. Its lever arm is the slide's length, times the part's
          share, as for carry. It is asked once a layout is found
          (placement._straighten): the part's best place with a straight way
          in against the place the search gave it.

Assumed: parts with no mass given count 2 g/cm^3 (between a cell and a
populated board) for the ranking only. Checked in tests/test_placement.py on
closed cases (a box in a box, a heavy part with a light one, a seated cell).

`explain` and `spare` read the finished layout: per part and axis, what set
it and the gap each way, and how much of a fixed exterior nothing uses. The
exterior is only ever reported on, never changed.
"""
from __future__ import annotations

import numpy as np

__all__ = ["swelling", "Costs", "explain", "spare", "travel"]

POUCH_SWELL = 0.10          # of thickness over life (Jauch 02-2019, above)
_DENSITY = 2.0e-6           # kg/mm3 where no mass is given, ranking only
_XYZ = "xyz"


def swelling(c: dict, size) -> tuple[int, float] | None:
    """(kit axis, mm) a component grows by over its life, or None: its
    `growth`, or for a pouch cell without one POUCH_SWELL of its thickness."""
    from .interior import _kind
    k = int(np.argmin(size))
    if c.get("growth") is not None:
        return k, float(c["growth"])
    if _kind(c)[0] == "pouch-cell":
        return k, round(POUCH_SWELL * float(size[k]), 3)
    return None


def _runs(blocked: np.ndarray, h: float) -> list:
    """Six arrays, [axis][0: toward -, 1: toward +]: mm a point in each free
    cell can go that way before a blocked one (or the grid's end)."""
    out = []
    for a in range(3):
        B = np.moveaxis(blocked, a, 0)
        n = B.shape[0]
        lo, hi = np.empty(B.shape, np.float32), np.empty(B.shape, np.float32)
        run = np.zeros(B.shape[1:], np.float32)
        for i in range(n):
            run = np.where(B[i], 0.0, run + 1.0).astype(np.float32)
            lo[i] = run
        run = np.zeros(B.shape[1:], np.float32)
        for i in range(n - 1, -1, -1):
            run = np.where(B[i], 0.0, run + 1.0).astype(np.float32)
            hi[i] = run
        out.append([np.ascontiguousarray(np.moveaxis(v, 0, a) * h - 0.5 * h) for v in (lo, hi)])
    return out


def _face_points(V: np.ndarray, a: int, s: int, f: float = 0.6) -> np.ndarray:
    """Five points on the part's face square to axis a, side s (0 low, 1 high)."""
    lo, hi = V.min(axis=0), V.max(axis=0)
    c, e = 0.5 * (lo + hi), 0.5 * f * (hi - lo)
    b, d = [j for j in range(3) if j != a]
    q = np.tile(c, (5, 1))
    q[:, a] = hi[a] if s else lo[a]
    for i, (u, v) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        q[i + 1, b] += u * e[b]
        q[i + 1, d] += v * e[d]
    return q


class Costs:
    """The lengths above, for many positions at once (on the grid) and
    for one (between solids)."""

    def __init__(self, exterior, skin: float, groups, given_mass: float, given_com, centre, spin: bool = True):
        self.mass = {g.id: (g.mass if g.mass > 0 else g.volume * _DENSITY) for g in groups}
        self.centre = np.asarray(centre, float)
        shell, k = 0.0, None
        m = getattr(exterior, "mesh", None)
        if m is not None:
            w, p = m.area_faces / m.area, m.triangles
            self.centre = (w[:, None] * p.mean(axis=1)).sum(axis=0)
            # exact over a triangle: mean |x|^2 = (sum |v|^2 + |sum v|^2) / 12
            q = p - self.centre
            k = float(np.sqrt((w * ((q ** 2).sum(axis=(1, 2)) + (q.sum(axis=1) ** 2).sum(axis=1)) / 12.0).sum()))
            shell = float(m.area) * float(skin) * 1.0e-6       # about 1 g/cm3 of plastic
        if k is None:
            lo, hi = exterior.bounds()
            k = 0.5 * float(np.linalg.norm(np.asarray(hi) - np.asarray(lo)))
        self.k = max(k, 1e-6)
        self.parts = max(sum(self.mass.values()) + given_mass, 1e-12)
        self.total = self.parts + shell
        area = {g.id: float(sum(g.meshes[m].area for m in g.members)) for g in groups}
        self.surface = {k: a / max(sum(area.values()), 1e-9) for k, a in area.items()}
        self.given = given_mass * (np.asarray(given_com, float) - self.centre) if given_mass else np.zeros(3)
        self.on = bool(spin)

    def share(self, g) -> float:
        # never quite nothing: a 1 g motor still sits in the middle of its room
        return max(self.mass[g.id] / self.parts, 0.02)

    def open_side(self, g, slide: float) -> float:
        return self.share(g) * float(slide)

    def spin(self, moment: np.ndarray) -> np.ndarray:
        """moment: sum of m (centre - exterior's centre), (..., 3)."""
        if not self.on:
            return np.zeros(np.shape(moment)[:-1])
        e2 = (np.asarray(moment) ** 2).sum(axis=-1) / self.total ** 2
        return (2.0 / 3.0) * e2 / self.k      # the two axes across each landing, of three

    @staticmethod
    def even(lo, hi):
        lo, hi = np.maximum(lo, 0.0), np.maximum(hi, 0.0)
        return (0.5 * (hi - lo)) ** 2 / np.maximum(0.5 * (hi + lo), 0.5)

    def grid(self, g, V, T, lo0, h, wall_runs, all_runs, held: set, carry: bool) -> np.ndarray:
        """carry + even for the group's turned vertices V at each of T.
        held: axes something else already sets."""
        n = np.asarray(wall_runs[0][0].shape)
        gaps_w, gaps_a = np.zeros((len(T), 3, 2)), np.zeros((len(T), 3, 2))
        step, cells = (n[1] * n[2], n[2], 1), {}

        def cell(b, v):
            """Along axis b, how far into the grid's cells the point v mm off each of T lies. The points of the
            part's six faces share five of each axis between them."""
            if (b, v) not in cells:
                cells[b, v] = np.clip(np.floor((T[:, b] + v - lo0[b]) / h).astype(np.intp), 0, n[b] - 1) * step[b]
            return cells[b, v]
        for a in range(3):
            if a in held and not carry:
                continue
            for s in (0, 1):
                w, r = [], []
                for q in _face_points(V, a, s):
                    ix = cell(0, q[0]) + cell(1, q[1]) + cell(2, q[2])
                    w.append(wall_runs[a][s].reshape(-1)[ix])
                    r.append(all_runs[a][s].reshape(-1)[ix])
                gaps_w[:, a, s] = np.mean(w, axis=0)
                gaps_a[:, a, s] = np.min(r, axis=0)
        return self.of_gaps(g, gaps_w, gaps_a, held, carry)

    @staticmethod
    def closed(room, h, thin) -> np.ndarray:
        """0 to 1 at each cell: how far the gap there is shut to every part still to come. room: mm past the clearance
        to the nearest thing; thin: the thinnest of them. A gap is shut by as much as it falls short of that."""
        return np.clip(1.0 - (np.abs(room) - 0.5 * h) / max(float(thin), h), 0.0, 1.0)

    def open(self, g, over, A) -> np.ndarray:
        """For the group's cells A at every place in the grid: the share of its surface that looks on open room, times
        the share of all the parts' surface that is its own, in lengths of the exterior's radius of gyration. What is
        least here leaves the room there is in one piece. over(cells): the sum of `closed` under them, per place."""
        from scipy import ndimage
        S = A & ~ndimage.binary_erosion(A)
        return self.k * self.surface[g.id] * (1.0 - over(S) / max(int(S.sum()), 1))

    def of_gaps(self, g, wall, allg, held, carry):
        c = np.zeros(len(wall))
        seat = np.full(len(wall), -1)
        if carry:
            seat = np.argmin(wall.min(axis=2), axis=1)
            c = c + np.maximum(wall.min(axis=(1, 2)), 0.0)
        for a in range(3):
            if a in held:
                continue
            c = c + np.where(seat == a, 0.0, self.even(allg[:, a, 0], allg[:, a, 1]))
        return self.share(g) * c


def travel(pts, room, d, need: float = 0.0, reach: float = 400.0, h: float = 0.05):
    """(mm the points can move along d together before any has less than
    `need` of room, the index of the point that stops them). room: distance
    to the nearest thing, on (n, 3) points; a step is never longer than the
    room left, so nothing thin is stepped over."""
    d = np.asarray(d, float)
    s = 0.0
    while s < reach:
        r = room(pts + s * d) - need
        i = int(np.argmin(r))
        if r[i] <= 1e-3:
            return s, i
        s += max(float(r[i]), h)
    return reach, 0


def _toward(pts, obstacles, d, reach):
    """(gap mm, id) of the first thing the points meet going along d. Points
    whose way is out through an opening meet nothing."""
    d = np.asarray(d, float)
    live, s, best = np.ones(len(pts), bool), np.zeros(len(pts)), (reach, None)
    names = list(obstacles)
    for _ in range(400):
        ix = np.nonzero(live)[0]
        if not len(ix):
            break
        R = np.stack([obstacles[n](pts[ix] + s[ix, None] * d) for n in names])
        j = np.argmin(R, axis=0)
        r = R[j, np.arange(len(ix))]
        hit = r <= 0.02
        for i in np.nonzero(hit)[0]:
            if s[ix[i]] < best[0]:
                best = (float(s[ix[i]]), names[j[i]])
        live[ix[hit]] = False
        s[ix[~hit]] += np.maximum(r[~hit], 0.02)
        live[s >= best[0]] = False
    return best


def facing(meshes, n: int = 700):
    """Points on the parts' surfaces and the way each faces: what can touch
    first when the part moves along d is what faces d."""
    import trimesh
    P, N = [], []
    for m in meshes:
        p, f = trimesh.sample.sample_surface(m, n, seed=0)
        # a face's corners too, drawn a hair into it: small faces get few samples
        c = m.triangles[: 4 * n]
        q = (0.98 * c + 0.02 * c.mean(axis=1, keepdims=True)).reshape(-1, 3)
        P += [np.asarray(p), q]
        N += [m.face_normals[f], np.repeat(m.face_normals[: 4 * n], 3, axis=0)]
    return np.vstack(P), np.vstack(N)


def explain(lay: dict, byid: dict, room_of: dict, needs: dict, settled: dict, reach: float) -> None:
    """Write `why` on every placed component: per axis what set it, and the
    gap each way with what stands there. room_of: {obstacle id: callable}
    (the skin and every component); needs: {group: (mm, source[, mm along each
    of its own axes, where they differ])}."""
    comps = lay["components"]
    for cid, rec in comps.items():
        g = rec["group"]
        if not rec["auto"]:
            rec["why"] = {"set": "placed by the designer"}
            continue
        if cid != g:
            continue
        mem = [m for m in comps if comps[m]["group"] == g]
        obs = {n: f for n, f in room_of.items() if n == "skin" or comps.get(n, {}).get("group") != g}
        pts, nrm = facing([lay["meshes"][m] for m in mem])
        why = {}
        for a in range(3):
            row = {}
            for s, sg in ((0, -1.0), (1, 1.0)):
                d = np.zeros(3)
                d[a] = sg
                gap, who = _toward(pts[nrm @ d > 0.3], obs, d, reach)
                row["-+"[s]] = {"gap": round(gap, 2), "to": who} if who else {"gap": None, "to": "open"}
            row["set"] = settled.get(g, {}).get(_XYZ[a], "evenly between what is each side")
            why[_XYZ[a]] = row
        rec["why"] = why
        rec["clearance"] = {"need": round(needs[g][0], 3), "source": needs[g][1],
                            **({"alongOwnAxes": needs[g][2]} if len(needs[g]) > 2 else {})}


def spare(lay: dict, cavity: np.ndarray, room: np.ndarray, outer: np.ndarray, openings: dict, skin: float, lo0, h: float,
          needs: dict, ports: set) -> dict:
    """How much of a fixed exterior nothing uses: the cavity's volume and the
    parts' share, how far each side could come in as it is shaped before its
    wall meets a part's clearance (`sidesCouldComeIn`), or first cuts into an
    opening on a side next to it (`stoppedByOpening`), and the largest ball
    of empty space. For the designer to act on or not.

    outer: the grid's cells inside the exterior; openings: {id: (cells in
    it, the axis it opens along)}; ports: sides ('-y') a part looks out of,
    which stay put. To about a cell."""
    vol = float(cavity.sum()) * h ** 3
    used = float(sum(m.volume for m in lay["meshes"].values()))
    n = np.asarray(cavity.shape)
    runs = _runs(~outer, h)
    pts = []
    for cid, m in lay["meshes"].items():
        mid = tuple(np.clip(np.floor((m.bounds.mean(axis=0) - lo0) / h).astype(int), 0, n - 1))
        if not cavity[mid]:
            continue                    # a door: it lies in its opening
        p = np.vstack([m.vertices, m.triangles_center])
        ix = np.floor((p - lo0) / h).astype(int)
        ix = ix[np.all((ix >= 0) & (ix < n), axis=1)]
        ix = ix[outer[ix[:, 0], ix[:, 1], ix[:, 2]]]
        if len(ix):
            n_ = needs.get(lay["components"][cid]["group"], (0.5, ""))
            pts.append((tuple(ix.T), skin + (max(n_[2]) if len(n_) > 2 else n_[0])))
    inward, stops = {}, {}
    for a in range(3):
        for s, sg in ((0, "-"), (1, "+")):
            side = sg + _XYZ[a]
            best = 0.0 if side in ports else min((float(runs[a][s][i].min()) - need for i, need in pts), default=0.0)
            inward[side] = round(max(best, 0.0), 1)
            for o, (cells, k) in openings.items():
                if k == a:
                    continue
                beside = np.roll(cells, -1 if s == 0 else 1, axis=a) & ~cells & outer & ~cavity     # its rim, in the skin
                if beside.any():
                    r = round(float(runs[a][s][beside].min()) + 0.5 * h, 1)
                    if r < min(inward[side], stops.get(side, {"at": np.inf})["at"]):
                        stops[side] = {"opening": o, "at": r}
    k = np.unravel_index(int(np.argmax(np.where(cavity, room, -np.inf))), room.shape)
    return {"cavityMm3": round(vol), "partsMm3": round(used), "used": round(used / max(vol, 1e-9), 3),
            "sidesCouldComeIn": inward, **({"stoppedByOpening": stops} if stops else {}),
            "largestEmptyBall": {"diameter": round(2.0 * float(room[k]), 1),
                                 "center": [round(float(lo0[i] + (k[i] + 0.5) * h), 1) for i in range(3)]},
            "note": "the exterior is kept as drawn; this is what it could give back or hold more of"}
