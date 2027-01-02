"""
All leads of a finished product at once, as they lie in it (docs/FIT.md, question `room`). plugroom.py asks first whether each lead
by itself has a way; its space, order and closing sweep are used here, and the rods of rods.py. For each lead that says its length:

- **its length**: laid along its shortest way and let out to its full length between the walls. If it comes to rest clear of everything and
  no tighter than its least bend, pass: the place exists. If not, it starts again as a round coil in the widest room, then along a way of
  its full length on plugroom.py's grid: a place a hand can lay it in, and where the lead let go there bends tighter, warn. None
  found is no proof (`unmeasured`), unless the most the space could hold is less than the lead (`most`, `holds`): fail.
- **together**: the leads solved as one (rods.RodSet), so none is laid first. A doorway both must take and only one fits: fail (`cut`).
- **closing**: the last printed part comes off, the leads spring up, and it comes home on them. Home with nothing squeezed or bent: pass.
  Something squeezed: warn, with how far from home; the lead has to be held down there. A lead clipped (`via`) into the part's path: fail.
- **the joints**: what each lead pulls along and across its joint as it lies, against a limit with a source (SOURCES, or the end's own
  `maxPull` and `maxSide`, N). No limit: the force, `unmeasured`. A pass is on every strand springing back in full and, where the stiffness is
  wires.py's estimate, on twice that (ROUGH, assumed); a fail is on what is left once soft copper has taken a set. Laid another way
  a lead may pull less.

Checked in tests/test_leadset.py against lengths, doorways and forces known in closed form, and by faults planted in a product
(evals/fits/leads.py). Simulated, never against a built product.

Assumed: a lead is straight at rest, elastic, without friction, so one let go springs up farther than stranded copper does: the warning to hold it
errs that way. An end nobody gave leaves its part where the shortest way does; nothing fails on that. Not read: a lead's own weight (0.1 g
against newtons), a lead bent to shape before it goes in, sleeves and ties, heat of what it touches, the order a hand tucks them in, and a last
part that turns or slides home in more than one line.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from .plugroom import _UNIT, _dir, _lead_ends, _moves, _name, _Space, njit, order_of, plugs
from .rods import Blend, GridField, MovingField, RodSet

EASE = 0.98                 # wires.py's own: a bend 2% under its least is read as at it
CELLS = 6e6                 # of the grid the rooms are read on
SOLVE = {"max_iter": 200, "tol": 1e-5, "stall": 25}
SOURCES = {
    "picoblade": {"what": "Molex PicoBlade 1.25: the plug comes off at 1.8 N or more for 2 circuits to 4.8 for 10, after 30 matings; a crimp "
                          "holds 19.6 N at AWG 26, 9.8 at 28, 4.9 at 30, 3.4 at 32, and its terminal 4.9 in the housing",
                  "from": "Molex PS-51021-009 rev. J, 2022-03-11, https://extranet.mandieselturbo.com/electronics/datasheets/Molex/51021%20Series/PS-51021-009-001.pdf",
                  "read": "2026-12-31"},
    "u.fl pull": {"what": "no more than 1 N on the cable of a mated U.FL-LP-040 or 062, 2 N on the others, in the worst of the three directions drawn",
                  "from": "Hirose U.FL catalogue, Jul. 2023, page 33, https://www.farnell.com/datasheets/3993933.pdf", "read": "2026-12-31"},
    "crimp": {"what": "a crimped terminal holds 3 lbf at AWG 26, 5 at 24, 8 at 22 (UL 486A); 3.2 at 28, 2.1 at 30, 1.4 at 32 (DIN 41611-3)",
              "from": "the makers of a pull tester, for reference only, https://cirris.com/crimp-pull-testers-pullout-force-per-wire-size/", "read": "2026-12-31"},
    "pad": {"what": "copper peels off FR4 at 1.0 to 1.4 N per mm of its width, 0.7 after solder heat; so a pad lifts at 0.7 x its width",
            "from": "https://jlcpcb.com/blog/pcb-copper-peel-strength, typical values, not a standard's least", "read": "2026-12-31"},
    "copper": {"what": "soft copper strip gives at 69 MPa (temper OS050, 0.5 % under load), so a strand takes a set once bent past 69 / E of strain",
               "from": "https://alloys.copper.org/alloy/C11000, typical", "read": "2026-12-31"},
}
CRIMP = {22: 35.6, 24: 22.2, 26: 13.3, 28: 14.2, 30: 9.3, 32: 6.2}      # N: SOURCES "crimp"
CRIMP[28] = min(CRIMP[28], CRIMP[26])                                       # two standards: a thinner wire holds no more
PICO, PICO_CRIMP = [1.8, 2.0, 2.3, 2.8, 3.3, 3.8, 4.3, 4.5, 4.8], {26: 4.9, 28: 4.9, 30: 4.9, 32: 3.4}      # 2 to 10 circuits; the least of crimp and terminal
PEEL = 0.7                  # N/mm: SOURCES "pad"
SOFT = 69.0                 # MPa: SOURCES "copper"
ROUGH = 2.0                 # assumed: what wires.py's estimate of a stiffness may be short by; a pass holds at that too. Not asked of a measured one


def _least(raw, cab):
    m = (raw or {}).get("minBendRadius")
    m = m.get("static") if isinstance(m, dict) else m
    return float(m) if m is not None else cab.rmin_static


class _Lead:
    def __init__(self, name, raw, ends, wide):
        from .wires import Cable, cable
        self.id, self.raw = name, raw
        if raw.get("cable") is not None:
            self.cab, self.stiff = cable(raw["cable"]), True
        else:
            # its rest shape is that of any round wire of its width: only what it pushes with is not known
            self.cab, self.stiff = Cable("lead", "round", wide, wide, wide, 1.0, 1.0, 1 / 1.3, 1.0, 3 * wide, 10 * wide), False
        if raw.get("diameter") is not None and self.cab.kind == "round":
            self.cab.od = self.cab.width = self.cab.thickness = float(raw["diameter"])
        self.cab.rmin_static = _least(raw, self.cab)
        self.of, self.groups = [e[0] for e in ends], [e[1] for e in ends]
        self.skip = {e[2].id for e in ends if e[2] is not None}
        self.ports = [e[2].back() if e[2] is not None else e[3] for e in ends]
        self.fams = [e[2].fam.get("source") if e[2] is not None else None for e in ends]
        self.given = all(p is not None for p in self.ports)
        self.measured = isinstance(raw.get("cable"), dict) and raw["cable"].get("bendStiffness") is not None
        self.length = None if raw.get("length") is None else float(raw["length"])
        self.r = self.cab.radius
        self.pinch = max(0.1, 0.25 * self.r)                # wires.py's: deeper into what it touches is squeezed


class _Field(GridField):
    """A grid of distances that grow on outside it, where a lead let go may hang."""

    def eval(self, p):
        p = np.asarray(p, float)
        q = np.clip(p, self.o + self.h, self.o + (self.shape - 2.002) * self.h)
        d, g = super().eval(q)
        out = p - q
        far = np.linalg.norm(out, axis=1)
        if far.any():
            g = np.where(out != 0, 0.0, g) + out / np.maximum(far, 1e-12)[:, None]
        return d + far, g


class Rooms:
    """The product on one grid, as signed room: mm to the nearest body, below zero inside one."""

    def __init__(self, r, have):
        n = np.prod((r.hi - r.lo) / r.h + 4)
        step = max(1, math.ceil((n / CELLS) ** (1 / 3)))
        self.space = s = _Space(r, 5 * r.h * step + 1e-6, have)
        self.r, self.p, self.o = r, s.p, s.o
        self._kept = {}
        self.plug = {f"the plug of {q.id}": s.boxed(q.box) for q in have if q.out}
        self.last, self.way = self._closes()
        self.swept = self._sweep() if self.way else None
        self.past = self.field(self._edt(self.swept)) if self.way else None
        self.inside = self._edt(~np.pad(s.inside, 1))[1:-1, 1:-1, 1:-1]

    def _closes(self):
        """(the last part of the outside to go on, the straight way it comes off or None), or (None, None)."""
        from .waysin import _snap_way, _way_out
        r, seq = self.r, order_of(self.r)
        outer = set(self.space.made) | {i for i, c in r.comps.items() if c.d.get("external")}
        j = next((j for j in range(len(seq) - 1, 0, -1) if outer & set(r.members(seq[j]))), None)
        if j is None:
            return None, None
        for f in (_way_out, _snap_way):
            way = f(r, seq[j], seq[:j])
            if way and len(way) == 1:
                w = way[0] if isinstance(way[0], str) else way[0].get("toward") if "past" in way[0] and "turn" not in way[0] else None
                if isinstance(w, str):                      # a snap bends past its own undercut, and no lead's place with it
                    return seq[j], w
        return seq[j], None

    def _sweep(self):
        """The cells the last part passes through on its straight way home."""
        k, s = _dir(self.way)
        f = np.zeros(self.space.inside.shape, bool)
        for i in self.r.members(self.last):
            f |= self.space.body[i]
        f = np.logical_or.accumulate(f if s > 0 else np.flip(f, k), axis=k)
        return f if s > 0 else np.flip(f, k)

    def _edt(self, f):
        from scipy import ndimage
        if not f.any():
            return np.full(f.shape, 1e3, np.float32)
        a, b = (ndimage.distance_transform_edt(q).astype(np.float32) - 0.5 for q in (~f, f))
        return np.where(f, -b, a) * self.p

    def room(self, ids, tol=None):
        """`ids`, each out by its own tolerance or all by `tol`."""
        by = {}
        for i in ids:
            t = tol if tol is not None else self.space.made.get(i, self.space.tol.get(i, 0.0))
            by.setdefault(round(float(t), 3), []).append(i)
        out = np.full(self.space.inside.shape, 1e3, np.float32)
        for t, names in by.items():
            key = tuple(sorted(names))
            if key not in self._kept:
                f = np.zeros(self.space.inside.shape, bool)
                for i in names:
                    f |= self.plug[i] if i in self.plug else self.space.body[i]
                self._kept[key] = self._edt(f)
            out = np.minimum(out, self._kept[key] - t)
        return out

    def field(self, v):
        return _Field(np.asarray(v, float), self.o, self.p)

    def paths(self, v, need):
        """A `wires._Room` of `v` to look for ways in, coarser where the lead is thick enough for it."""
        from .wires import _Room
        m = max(1, min(math.ceil((v.size / 6e5) ** (1 / 3)), int(need / self.p)))
        return _Room(v[::m, ::m, ::m], self.o, self.p * m)


class Together:
    """The leads of one product, each a rod of its own length, solved as one (rods.RodSet): none goes first."""

    def __init__(self, r, leads, rooms, tol=None):
        self.r, self.rooms, self.tol = r, rooms, tol
        self.leads = sorted(leads, key=lambda x: x.id)      # nobody's place in the list counts
        rm = rooms
        self.x = set(r.members(rm.last)) if rm.last else set()
        self.all = [*rm.space.body, *rm.plug]
        self.closed = {q.id: np.minimum(self._round(q, ()), rm.inside) for q in self.leads}
        self.shut = {q.id: rm.field(self.closed[q.id]) for q in self.leads}
        self._open = None
        self.free = {q.id: self.closed[q.id] if rm.swept is None or (set(q.of) | set(q.groups)) & self.x else
                     np.where(rm.swept, np.minimum(self.closed[q.id], 0.0), self.closed[q.id]) for q in self.leads}

    def _round(self, q, but):
        """What is round a lead: other bodies at their worst, what its ends are fixed to as drawn."""
        r = self.r
        off = set(but) | q.skip | {f"the plug of {i}" for i in q.skip}
        own = {i for g in q.groups if g in r.groups for i in r.members(g)}
        on = [i for i in self.all if i not in off]
        mine = [i for i in on if i.replace("the plug of ", "") in own]
        return np.minimum(self.rooms.room([i for i in on if i not in mine], self.tol), self.rooms.room(mine, 0.0))

    def opened(self):
        """What is round each lead with the last part off."""
        if self._open is None:
            self._open = {q.id: self.rooms.field(self._round(q, self.x)) for q in self.leads}
        return self._open

    # --- starts ----------------------------------------------------------------------
    def ends(self, q):
        """Its two ports. An end nobody gave is where the shortest way leaves its body, along that way."""
        if q.given:
            return q.ports
        from skimage.graph import MCP_Geometric
        rm = self.rooms
        room = rm.paths(self.free[q.id], q.r)
        m, ok, cells = int(round(room.h / rm.p)), room.v >= q.r, []
        for g, p in zip(q.groups, q.ports):
            if p is not None:
                f = np.zeros(ok.shape, bool)
                f[room.cell(p[0] + p[1] * max(q.r, 1.5 * room.h))] = True
            else:
                f = ok & rm.space.beside(g, 2 * q.r)[::m, ::m, ::m]
            cells.append(np.argwhere(f))
        if not len(cells[0]) or not len(cells[1]):
            return None
        cost = np.where(ok, 1.0 + np.clip(2 * q.r / np.maximum(room.v, 1e-3), 0, 1), -1.0)
        for c in cells:
            cost[tuple(c.T)] = np.abs(cost[tuple(c.T)])
        mcp = MCP_Geometric(cost, fully_connected=True)
        d = mcp.find_costs(cells[0])[0][tuple(cells[1].T)]
        if not np.isfinite(d).any():
            return None
        way = room.point(np.array(mcp.traceback(tuple(cells[1][int(np.argmin(d))])), float))
        if len(way) < 2:
            return None                                     # its two parts touch: where on them it goes was not said
        i = min(len(way) - 1, max(1, int(q.cab.rmin_static / room.h)))
        unit = lambda v: v / max(np.linalg.norm(v), 1e-9)                                   # noqa: E731
        return [p if p is not None else e for p, e in zip(q.ports, ((way[0], unit(way[i] - way[0])), (way[-1], unit(way[-1 - i] - way[-1]))))]

    def way(self, q, avoid=None, via=None, off=False):
        """A way through the closed product, clear of what the last part sweeps where there is one; `off`: with that part off."""
        from .wires import _resample, _round, route, via_route
        a, b = q.at
        if off:
            v = self._round(q, self.x)
            look = (v,)
        else:
            look = (self.free[q.id], self.closed[q.id])
        for v in look:
            room = self.rooms.paths(v, q.r)
            launch = max(1.5 * room.h, 0.8 * q.cab.rmin_static)
            a_, b_ = ({"at": p, "direction": d} for p, d in (a, b))
            p = via_route(room, a_, b_, via, q.r, launch, avoid=avoid) if via else \
                route(room, a[0], a[1], b[0], b[1], q.r, launch, avoid=avoid, prefer=q.cab.half_width)
            if p is not None:
                fine = _resample(p, max(8, int(_resample(p, 4)[1] / max(0.5 * room.h, 0.3))))[0]
                return _round(fine, room, q.r)
        return None

    def loops(self, q, short, many=2):
        """Ways with the spare length in a round coil where the room for one is widest: each a number of whole turns no tighter
        than its bend, flat across one of the axes, joined to its ends by the shortest way."""
        from .wires import _resample, route
        spare = (q.length or 0.0) - _resample(short, 8)[1]
        R = q.cab.rmin_static
        if spare < 2 * np.pi * R:
            return []
        rm, v = self.rooms, self.free[q.id]
        room, f, got = rm.paths(v, q.r), rm.field(v), []
        m = max(1, int(1.5 / rm.p))
        at = np.argwhere(v[::m, ::m, ::m] >= q.r) * m * rm.p + rm.o
        t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        for n in range(3):
            for turns in {max(1, int(spare / (2 * np.pi * R))), max(1, int(spare / (3 * np.pi * R))), 1}:
                rho = spare / (2 * np.pi * turns)
                u, w = np.eye(3)[(n + 1) % 3], np.eye(3)[(n + 2) % 3]
                ring = rho * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * w)
                high = 0.5 * (turns - 1) * 2 * q.r * np.eye(3)[n]
                Y = at[:, None] + np.concatenate([ring - high, ring + high])[None] if len(at) else np.zeros((0, 48, 3))
                inside = ((Y >= rm.o) & (Y <= rm.o + (np.array(v.shape) - 1) * rm.p)).all(axis=(1, 2))
                Y, C = Y[inside], at[inside]
                if len(Y):
                    d = f.eval(Y.reshape(-1, 3))[0].reshape(len(Y), -1).min(axis=1)
                    i = int(np.argmax(np.minimum(d, 1.5 * q.r) - 1e-3 * np.linalg.norm(C - short.mean(axis=0), axis=1)))
                    got.append((min(float(d[i]), 1.5 * q.r), -turns, n, C[i], rho, u, w))
        out = []
        for d, turns, n, c, rho, u, w in sorted(got, key=lambda g: g[:3], reverse=True):
            if d < 0.3 * q.r or len(out) == many:
                break
            (a, da), (b, db) = q.at
            best = None
            for way in (1, -1):
                for a0 in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                    k = np.linspace(0, -turns, 24 * -turns + 1)
                    ph = a0 + way * 2 * np.pi * k
                    P = c + rho * (np.cos(ph)[:, None] * u + np.sin(ph)[:, None] * w) + (k + 0.5 * turns)[:, None] * 2 * q.r * np.eye(3)[n]
                    e = [(P[1] - P[0]) / np.linalg.norm(P[1] - P[0]), (P[-1] - P[-2]) / np.linalg.norm(P[-1] - P[-2])]
                    # near its ends, and leaving them the way the ring runs
                    far = np.linalg.norm(P[0] - a) - R * (e[0] @ da) + np.linalg.norm(P[-1] - b) + R * (e[1] @ db)
                    if best is None or far < best[0]:
                        best = far, P, e
            _, P, e = best
            on = route(room, a, da, P[0], -e[0], q.r, max(1.5 * room.h, 0.8 * R))
            off = route(room, P[-1], e[1], b, db, q.r, max(1.5 * room.h, 0.8 * R))
            if on is not None and off is not None:
                out.append(_resample(np.vstack([on, P[1:-1], off]), 300)[0])
        return out

    def rods(self, paths, off=False):
        """The leads along `paths`, each as long as its way (or as it is, where that is shorter)."""
        from .wires import _resample, _segments, lay
        out = []
        for q, p in zip(self.leads, paths):
            L = 1.05 * _resample(p, 8)[1]
            q.start = L if q.length is None else min(L, q.length)
            (a, da), (b, db) = q.at
            w = lay(q.cab, {"at": a, "direction": da}, {"at": b, "direction": db}, [self.opened()[q.id] if off else self.shut[q.id]], path=p, length=q.start,
                    segments=_segments(q.cab, q.length or L), wid=q.id, tol=1e-5, via=q.raw.get("via"))
            out.append(w)
        return out

    # --- readings --------------------------------------------------------------------
    def wrong(self, S, fields=None, leads=None):
        """[(lead, what, how much, where, by what)] of the leads as they lie."""
        out = []
        for q, k in zip(self.leads, S.rods):
            rad = k.bend_radius()
            i = int(np.argmin(rad))
            if rad[i] < EASE * q.cab.rmin_static:
                out.append((q, "bent", float(rad[i]), k.x[i + 1], None))
            c = k.contact_state()
            i = int(np.argmax(c["penetration"]))
            if c["penetration"][i] > q.pinch:
                at = 0.5 * (k.x[i] + k.x[i + 1])
                out.append((q, "squeezed", float(c["penetration"][i]), at, self.beside(q, at)))
            s = float(np.max(np.linalg.norm(np.diff(k.x, axis=0), axis=1) / k.l - 1.0))
            if s > 3e-3:
                out.append((q, "taut", s, k.x[k.n // 2], None))
        t = S.touching
        if t is not None:
            i = int(np.argmax(t["pen"]))
            a, b = (self.leads[j] for j in t["rods"][i])
            if t["pen"][i] > min(a.pinch, b.pinch):
                out.append((a, "crossed", float(t["pen"][i]), t["at"][i], [b.id]))
        return out

    def beside(self, q, at):
        """The two bodies nearest a point."""
        i = tuple(np.clip(self.rooms.space.cell(at), 0, np.array(self.rooms.space.inside.shape) - 1))
        d = {j: float(self.rooms.room([j], 0.0)[i]) for j in self.all if j not in q.skip}
        return sorted(d, key=d.get)[:2]

    # --- lying, and closing ------------------------------------------------------------
    def settle(self, paths, off=False):
        """The leads along `paths` in the closed product, moved off each other, then let out together to their own lengths.
        Returns (RodSet, the share of that length up to which they last lay cleanly or None, whether they came to rest at full length)."""
        S = RodSet([w.rod for w in self.rods(paths, off)])
        if not S.part(steps=2, **SOLVE)["converged"]:
            S.fat = 1.0
            if not S.solve(**{**SOLVE, "max_iter": 300})["converged"]:
                return S, None, False
        l0 = S.l.copy()
        more = np.concatenate([np.full(k.n, (q.length or q.start) / q.start - 1.0) for q, k in zip(self.leads, S.rods)])
        clean = None if self.wrong(S) else 0.0
        if more.max() < 1e-6:
            return S, None if clean is None else 1.0, True
        s, step = 0.0, 0.03 / more.max()
        ds = step
        while s < 1.0 - 1e-9:
            keep, s2 = (S.x.copy(), S.q.copy()), min(1.0, s + ds)
            S.l = l0 * (1.0 + s2 * more)
            ok = S.solve(**SOLVE)["converged"]
            if not ok and ds > step / 6:
                S.x, S.q = keep
                ds /= 2
                continue
            if not ok and not S.solve(**{**SOLVE, "max_iter": 400})["converged"]:        # it jumps to another shape, or nothing holds it
                S.x, S.q = keep
                S.l = l0 * (1.0 + s * more)
                S.solve(**SOLVE)
                return S, clean, False
            s, ds = s2, min(step, 1.5 * ds)
            if not self.wrong(S):
                clean = s
        return S, clean, True

    def clear(self, S):
        """Do the leads as they lie leave the way of the last part free? The first place where one does not, or None."""
        if self.rooms.swept is None:
            return None
        d = self.rooms.past
        for q, rod in zip(self.leads, S.rods):
            if (set(q.of) | set(q.groups)) & self.x:
                continue
            mid = 0.5 * (rod.x[1:] + rod.x[:-1])
            v = d.eval(mid)[0] - q.r
            if rod.exempt is not None:
                v[rod.exempt] = 9.0
            if v.min() < -q.pinch - 0.5 * self.rooms.p:
                return q, mid[int(np.argmin(v))]
        return None

    def close(self, S):
        """The last part off, the leads let go, and the part brought home on them: {short: mm it stops from home, wrong: what is wrong
        with the leads then, sprung: mm they rose above where they lay, over: how far they stood in its way, at, by}."""
        rm = self.rooms
        k, s = _dir(rm.way)
        up = np.zeros(3)
        up[k] = s
        opened, lid = self.opened(), MovingField(rm.field(rm.room(self.x, self.tol)))
        ends = [(rod, e, rod.x[e].copy()) for q, rod in zip(self.leads, S.rods) for e, g in ((0, 0), (-1, 1))
                if q.groups[g] in self.x or q.of[g] in self.x]

        def bring(up_):
            lid.t = up * up_
            for rod, e, home in ends:                       # a lead of the last part's own goes with it
                rod.set_end(e, home + lid.t)
        lay = S.x.copy()
        low = min((self.r.mesh(i).bounds[:, k] * s).min() for i in self.x)
        if ends:
            T = self._pulled_out(S, bring, opened, lid)
        else:
            for q, rod in zip(self.leads, S.rods):
                rod.obstacles = [opened[q.id]]
            if not S.solve(**{**SOLVE, "max_iter": 400})["converged"]:
                return None
            top = max((rod.x[:, k] * s).max() + q.r for q, rod in zip(self.leads, S.rods))
            T = max(0.0, float(top - low)) + rm.p + max(rm.space.made.get(i, 0.0) for i in self.x)
            bring(T)
            for q, rod in zip(self.leads, S.rods):
                rod.obstacles = [Blend([opened[q.id], lid])]
        self.rest = S.x.copy()
        out = {"sprung": float(((S.x - lay)[:, k] * s).max()), "over": T, "at": self.rest[int(np.argmax(self.rest[:, k] * s))]}
        S.solve(**SOLVE)
        u, n = 0.0, 0
        while u < 1.0:
            got = S.drive(lambda f, u=u: bring(T * (1.0 - u) * (1.0 - f)), steps=int(np.ceil(T * (1.0 - u) / 0.5)), min_step=0.1 / max(T, 0.2),
                          **{**SOLVE, "max_iter": 100})
            u += (1.0 - u) * got["reached"]
            if got["converged"] or n == 12:
                break
            # nothing near gives: does it jump aside, or is it caught?
            n, keep, v = n + 1, (S.x.copy(), S.q.copy()), min(1.0, u + 0.2 / T)
            bring(T * (1.0 - v))
            if not S.solve(**{**SOLVE, "max_iter": 300})["converged"]:
                S.x, S.q = keep
                bring(T * (1.0 - u))
                S.energy()
                break
            u = v
        out.update(short=T * (1.0 - u), wrong=self.wrong(S))
        if out["short"] > 0:                                # what the part comes down on, where it is pressed most
            f = [(k_.contact_state()["force"], k_, q) for q, k_ in zip(self.leads, S.rods)]
            c, rod, q = max(f, key=lambda v: v[0].max())
            i = int(np.argmax(c))
            out["at"] = 0.5 * (rod.x[i] + rod.x[i + 1])
            out["lead"] = q.id
        else:
            out["lead"] = out["wrong"][0][0].id if out["wrong"] else None
        return out

    def _pulled_out(self, S, bring, opened, lid):
        """mm the last part can be off with its own leads on: out from home until one is taut."""
        for q, rod in zip(self.leads, S.rods):
            rod.obstacles = [Blend([opened[q.id], lid])]
        bring(0.0)
        S.solve(**SOLVE)
        T, step = 0.0, 1.0
        while T < 30.0:
            keep = S.x.copy(), S.q.copy()
            bring(T + step)
            ok = S.solve(**SOLVE)["converged"] and not any(w[1] in ("taut", "bent") for w in self.wrong(S))
            if not ok:
                S.x, S.q = keep
                bring(T)
                S.solve(**SOLVE)
                break
            T += step
        return T


# ------------------------------------------------------------------ what no way of laying them could mend
def cut(T, a, b, lie) -> tuple | None:
    """A doorway leads `a` and `b` both have to go through that does not hold the two, as (the place, mm between the farthest two
    centre lines it holds), or None. `lie`: {lead: points along any way of it}, since all of them go through it. In a slice across that way are the cells the centre of each lead
    may pass; where taking them out parts each lead from its other end, both go through, and where the farthest two of them are
    nearer than the two radii the leads would share space. Each lead is taken thinner by the grid's cell either side."""
    from scipy import ndimage
    from scipy.spatial.distance import cdist
    from .wires import _resample
    rm, p = T.rooms, T.rooms.p
    F = {q.id: T.free[q.id] >= q.r - p for q in (a, b)}
    need = a.r + b.r - 2 * p
    if need <= 0:
        return None
    dims = np.array(rm.inside.shape)
    end = {}                                                # where each comes clear of its joint, from either end
    for q in (a, b):
        c = np.clip(rm.space.cell(lie[q.id]), 1, dims - 2)
        c = c[F[q.id][tuple(c.T)]]
        if not len(c):
            return None
        end[q.id] = tuple(c[0]), tuple(c[-1])

    def parted(q, S):
        f = F[q.id].copy()
        f[tuple(S.T)] = False
        lab, _ = ndimage.label(f, np.ones((3, 3, 3)))
        i, j = (int(lab[e]) for e in end[q.id])
        return i > 0 and j > 0 and i != j
    pts = lie[a.id]
    pts = _resample(pts, max(4, int(_resample(pts, 4)[1] / (2 * p))))[0]
    R = int(np.ceil((need + 2 * p) / p)) + 1
    g = np.stack(np.meshgrid(*[np.arange(-R, R + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    for i in range(1, len(pts) - 1):
        t = pts[i + 1] - pts[i - 1]
        t /= max(np.linalg.norm(t), 1e-9)
        c = rm.space.cell(pts[i])
        d = (g + c - (pts[i] - rm.o) / p) * p
        near = np.linalg.norm(d, axis=1) <= need + 2 * p
        for n in (t, *np.eye(3)[np.abs(t) > 0.5]):          # across the way, and across the axes: most walls stand on those
            S = (g + c)[(np.abs(d @ n) <= 0.9 * p) & near]
            S = S[((S >= 0) & (S < dims)).all(axis=1)]
            A, B = (S[F[q.id][tuple(S.T)]] for q in (a, b))
            if not len(A) or not len(B):
                continue
            far = float(cdist(A, B).max()) * p
            if far < need and parted(a, A) and parted(b, B):
                return pts[i], far + 2 * p
    return None


@njit(cache=True)
def _longest(ok, m, ox, oy, oz, start, goal, mfrom, mto, mend, mlen, by, first, cells):
    """The longest way over (cell, heading) from `start` to `goal`, or inf where a way can come round to where it was: there
    another turn always fits, as far as the grid can tell. -1: no way at all."""
    nx, ny, nz = ok.shape
    gx, gy, gz = (nx - 1 - ox) // m + 1, (ny - 1 - oy) // m + 1, (nz - 1 - oz) // m + 1
    N = gx * gy * gz * 26
    seen = np.zeros(N, np.uint8)                            # 1: reached, 2: also reaches the goal
    into = np.zeros(N, np.int32)
    best = np.full(N, np.float32(-1.0), np.float32)
    todo = np.empty(N, np.int64)
    n = 0
    for s in start:
        if seen[s] == 0:
            seen[s], todo[n] = 1, s
            n += 1
    src, dst, ln = [np.int64(0)], [np.int64(0)], [np.float32(0.0)]
    j = 0
    while j < n:
        s = todo[j]
        j += 1
        c, h = s // 26, s % 26
        x, y, z = ox + (c // (gy * gz)) * m, oy + (c // gz % gy) * m, oz + (c % gz) * m
        for i in range(by[h], by[h + 1]):
            ex, ey, ez = x + mend[i, 0], y + mend[i, 1], z + mend[i, 2]
            if ex < 0 or ey < 0 or ez < 0 or ex >= nx or ey >= ny or ez >= nz or not ok[ex, ey, ez]:
                continue
            free = True
            for q in range(first[i], first[i + 1]):
                px, py, pz = x + cells[q, 0], y + cells[q, 1], z + cells[q, 2]
                if px < 0 or py < 0 or pz < 0 or px >= nx or py >= ny or pz >= nz or not ok[px, py, pz]:
                    free = False
                    break
            if not free:
                continue
            t = ((((ex - ox) // m) * gy + (ey - oy) // m) * gz + (ez - oz) // m) * 26 + mto[i]
            src.append(s)
            dst.append(t)
            ln.append(mlen[i])
            if seen[t] == 0:
                seen[t], todo[n] = 1, t
                n += 1
    # which of them still get to the goal: back along the steps, until nothing is added
    m_ = len(src)
    A, B, W = np.empty(m_ - 1, np.int64), np.empty(m_ - 1, np.int64), np.empty(m_ - 1, np.float32)
    for i in range(1, m_):
        A[i - 1], B[i - 1], W[i - 1] = src[i], dst[i], ln[i]
    order = np.argsort(B)
    head = np.searchsorted(B[order], todo[:n])
    k, back = 0, np.empty(n, np.int64)
    place = {np.int64(-1): np.int64(-1)}
    for i in range(n):
        place[todo[i]] = head[i]
        s = todo[i]
        if goal[s // 26] >> np.uint32(s % 26) & np.uint32(1):
            seen[s], back[k] = 2, s
            k += 1
    if k == 0:
        return -1.0
    j = 0
    while j < k:
        t = back[j]
        j += 1
        i = place[t]
        while i < len(order) and B[order[i]] == t:
            s = A[order[i]]
            if seen[s] == 1:
                seen[s], back[k] = 2, s
                k += 1
            i += 1
    for i in range(len(A)):
        if seen[A[i]] == 2 and seen[B[i]] == 2:
            into[B[i]] += 1
    # taken off from the front: what is never freed lies on a ring
    out = np.argsort(A)
    head = np.searchsorted(A[out], back[:k])
    for i in range(k):
        place[back[i]] = head[i]
    n, done, far = 0, 0, np.float32(0.0)
    for i in range(k):
        if into[back[i]] == 0:
            todo[n], best[back[i]] = back[i], 0.0
            n += 1
    for s in start:
        if seen[s] == 2 and best[s] < 0:
            best[s] = 0.0
    j = 0
    while j < n:
        s = todo[j]
        j += 1
        done += 1
        if goal[s // 26] >> np.uint32(s % 26) & np.uint32(1) and best[s] > far:
            far = best[s]
        i = place[s]
        while i < len(out) and A[out[i]] == s:
            t = B[out[i]]
            if seen[t] == 2:
                best[t] = max(best[t], best[s] + W[out[i]])
                into[t] -= 1
                if into[t] == 0:
                    todo[n] = t
                    n += 1
            i += 1
    return float(far) if done == k else np.inf


class _Steps:
    """The grid plugroom.py's ways run on, for one lead: runs and arcs no tighter than `R`, its centre where `need` mm are free."""

    def __init__(self, T, q, need, R, cells):
        rm = T.rooms
        self.ok = ok = T.free[q.id] >= need
        dims = np.array(ok.shape)
        self.p, self.m = rm.p, max(1, int(math.ceil((ok.size / cells) ** (1 / 3))))
        m = self.m
        self.o = o = rm.space.cell(q.at[0][0]) % m
        self.G = G = (dims - 1 - o) // m + 1
        self.P = np.stack(np.meshgrid(*[o[i] + np.arange(G[i]) * m for i in range(3)], indexing="ij"), -1).reshape(-1, 3) * rm.p + rm.o
        for e in q.at:                                      # the first of it is in its joint
            c = rm.space.cell(e[0])
            ok[tuple(slice(max(0, x - m), x + m + 1) for x in c)] = True
        self.near = [np.flatnonzero(np.linalg.norm(self.P - e[0], axis=1) <= 1.01 * m * rm.p) for e in q.at]
        self.heads = [[h for h in range(26) if _UNIT[h] @ e[1] > 0.86] for e in q.at]
        mv = sorted(_moves(R, m * rm.p, m), key=lambda x: x[0])
        self.mv = (*(np.array([x[i] for x in mv]) for i in range(3)), np.array([x[3] for x in mv], np.float32),
                   np.searchsorted([x[0] for x in mv], np.arange(27)), np.r_[0, np.cumsum([len(x[4]) for x in mv])],
                   np.concatenate([x[4][np.argsort(x[4] @ x[2], kind="stable")] for x in mv]))      # in order along it: none turns by 90 degrees

    def states(self, e, back=False):
        """(cell, heading) at end e, leaving it, or with `back` coming in."""
        h = [25 - x for x in self.heads[e]] if back else self.heads[e]
        return np.array([c * 26 + x for c in self.near[e] for x in h], np.int64)


def most(T, q) -> float:
    """mm of lead `q` the closed product can hold at the very most: the longest way at its bend where it has nowhere to turn
    round (width, bend and grid eased as plugroom.py does before it calls a way shut), inf where it has."""
    g = _Steps(T, q, max(q.r - T.rooms.p, 0.2 * q.r), 0.85 * q.cab.rmin_static, 4e5)
    goal = np.zeros(len(g.P), np.uint32)
    for s in g.states(1, True):
        goal[s // 26] |= np.uint32(1 << int(s % 26))
    if not len(g.states(0)) or not goal.any():
        return math.inf
    d = _longest(g.ok, g.m, *(int(x) for x in g.o), g.states(0), goal, *g.mv)
    return math.inf if d < 0 else float(d)


@njit(cache=True)
def _back(ok, m, ox, oy, oz, start, far, mfrom, mto, mend, mlen, by, first, cells):
    """mm from `start` to each (cell, heading) it gets to within `far` (Dijkstra, as plugroom._walk)."""
    nx, ny, nz = ok.shape
    gx, gy, gz = (nx - 1 - ox) // m + 1, (ny - 1 - oy) // m + 1, (nz - 1 - oz) // m + 1
    best = np.full(gx * gy * gz * 26, np.float32(np.inf), np.float32)
    heap = [(np.float32(0.0), np.int64(0))]
    heap.pop()
    for s in start:
        best[s] = 0.0
        heapq.heappush(heap, (np.float32(0.0), np.int64(s)))
    while heap:
        d, s = heapq.heappop(heap)
        if d > best[s]:
            continue
        c, h = s // 26, s % 26
        x, y, z = ox + (c // (gy * gz)) * m, oy + (c // gz % gy) * m, oz + (c % gz) * m
        for i in range(by[h], by[h + 1]):
            w = np.float32(d + mlen[i])
            ex, ey, ez = x + mend[i, 0], y + mend[i, 1], z + mend[i, 2]
            if w > far or ex < 0 or ey < 0 or ez < 0 or ex >= nx or ey >= ny or ez >= nz or not ok[ex, ey, ez]:
                continue
            t = ((((ex - ox) // m) * gy + (ey - oy) // m) * gz + (ez - oz) // m) * 26 + mto[i]
            if w >= best[t] or not _free(ok, x, y, z, cells, first[i], first[i + 1]):
                continue
            best[t] = w
            heapq.heappush(heap, (w, np.int64(t)))
    return best


@njit(cache=True)
def _free(ok, x, y, z, cells, a, b):
    for j in range(a, b):
        px, py, pz = x + cells[j, 0], y + cells[j, 1], z + cells[j, 2]
        if px < 0 or py < 0 or pz < 0 or px >= ok.shape[0] or py >= ok.shape[1] or pz >= ok.shape[2] or not ok[px, py, pz]:
            return False
    return True


@njit(cache=True)
def _wander(ok, m, ox, oy, oz, start, left, L, slack, apart, p, tries, mfrom, mto, mend, mlen, by, first, cells):
    """(fine cells of a way from `start` home as near to L long as `tries` strolls find, its length): each takes any step that
    still leaves enough to get home (`left`, by reversed heading) and comes no nearer than `apart` cells to where it has been."""
    np.random.seed(0)
    nx, ny, nz = ok.shape
    gy, gz = (ny - 1 - oy) // m + 1, (nz - 1 - oz) // m + 1
    far, out = -1.0, np.zeros((0, 3), np.int64)
    P, at, pick = np.zeros((20000, 3), np.int64), np.zeros(20000), np.zeros(len(mfrom), np.int64)
    for _ in range(tries):
        s, used, n = start[np.random.randint(len(start))], 0.0, 0
        if not left[s // 26 * 26 + 25 - s % 26] <= L:
            continue
        while True:
            c, h = s // 26, s % 26
            x, y, z = ox + (c // (gy * gz)) * m, oy + (c // gz % gy) * m, oz + (c % gz) * m
            if left[c * 26 + 25 - h] == 0.0 and used > far:
                far, out = used, P[:n].copy()
                if L - used <= slack:
                    return out, far
            k = 0
            for i in range(by[h], by[h + 1]):
                ex, ey, ez = x + mend[i, 0], y + mend[i, 1], z + mend[i, 2]
                if ex < 0 or ey < 0 or ez < 0 or ex >= nx or ey >= ny or ez >= nz or not ok[ex, ey, ez]:
                    continue
                t = (((ex - ox) // m) * gy + (ey - oy) // m) * gz + (ez - oz) // m
                if used + mlen[i] + left[t * 26 + 25 - mto[i]] <= L:
                    pick[k] = i
                    k += 1
            went = False
            while k > 0 and not went:
                j = np.random.randint(k)
                i = pick[j]
                pick[j] = pick[k - 1]
                k -= 1
                a, b = first[i], first[i + 1]
                if n + b - a > len(P) or not _free(ok, x, y, z, cells, a, b):
                    continue
                went = True
                each = mlen[i] / (b - a)
                for q in range(n):
                    for v in range(a, b):
                        if used + (v - a + 1) * each - at[q] < 1.6 * apart * p:      # 1.6 widths along or less: the same bend
                            continue
                        dx, dy, dz = P[q, 0] - x - cells[v, 0], P[q, 1] - y - cells[v, 1], P[q, 2] - z - cells[v, 2]
                        if dx * dx + dy * dy + dz * dz < apart * apart:
                            went = False
                            break
                    if not went:
                        break
                if went:
                    for v in range(a, b):
                        P[n, 0], P[n, 1], P[n, 2] = x + cells[v, 0], y + cells[v, 1], z + cells[v, 2]
                        at[n] = used + (v - a + 1) * each
                        n += 1
                    e = ((((x + mend[i, 0] - ox) // m) * gy + (y + mend[i, 1] - oy) // m) * gz + (z + mend[i, 2] - oz) // m)
                    used += mlen[i]
                    s = e * 26 + mto[i]
            if not went:
                break
    return out, far


def stroll(T, q):
    """A way for the whole of lead `q` in the closed product, clear of everything, of itself and of the last part's way, no tighter than its
    bend anywhere: (points, mm), or None. It is where a hand can lay it, not where it stays by itself."""
    best, m = None, None
    for cells in (1.5e5, 1.2e6):                            # finer where that finds none: a turn takes whole steps of the grid
        g = _Steps(T, q, q.r, q.cab.rmin_static, cells)
        a, home = g.states(0), g.states(1)
        if g.m == m or not len(a) or not len(home):
            continue
        m, o = g.m, [int(x) for x in g.o]
        left = _back(g.ok, m, *o, home, q.length, *g.mv)
        c, L = _wander(g.ok, m, *o, a, left, q.length, 0.03 * q.length, 2 * q.r / g.p, g.p, 20000, *g.mv)
        if L > 0 and (best is None or L > best[1]):
            best = np.vstack([q.at[0][0], c * g.p + T.rooms.o, q.at[1][0]]), float(L)
        if L >= 0.97 * q.length:
            break
    return best


def holds(T, q) -> float:
    """mm of lead `q` that the space it can get to has the volume for, packed solid."""
    from scipy import ndimage
    rm = T.rooms
    f = T.free[q.id] >= max(q.r - rm.p, 0.2 * q.r)
    lab, _ = ndimage.label(f, np.ones((3, 3, 3)))
    c = np.clip(rm.space.cell(q.at[0][0]), 1, np.array(f.shape) - 2)
    ids = set(np.unique(lab[tuple(slice(x - 1, x + 2) for x in c)])) - {0}
    if not ids:
        return math.inf
    f = np.isin(lab, list(ids))
    n = np.count_nonzero(ndimage.distance_transform_edt(~f) * rm.p <= q.r + rm.p)
    return n * rm.p ** 3 / (q.cab.width * q.cab.thickness * (math.pi / 4 if q.cab.kind == "round" else 1.0))


# ------------------------------------------------------------------ the rows
def _at(p):
    return [round(float(v), 1) for v in p]


def _said(T, w):
    """One thing that is wrong, in words."""
    q, what, how, at, by = w
    on = " and ".join(by or [])
    return {"bent": f"it bends to {how:.1f} mm and may to {q.cab.rmin_static:.1f}",
            "squeezed": f"it is {how:.1f} mm too thick for the gap by {on}",
            "taut": f"it is stretched by {100 * how:.1f} %",
            "crossed": f"it and {on} overlap by {how:.1f} mm"}[what]


def _alone(T, q):
    """{rod: it, lying clear, or None; loose: whether only a hand keeps it at its bend; L: mm of it that found a place; wrong: at full length;
    cap: the most the room holds of it, where that is less; way: the shortest it has}, or None when there is no way for it at all."""
    from .wires import _resample
    short = T.way(q, via=q.raw.get("via"))
    if short is None or len(short) < 2 or not np.linalg.norm(np.diff(short, axis=0), axis=1).sum() > 0:
        return None
    one = Together.__new__(Together)
    one.__dict__.update(T.__dict__)
    one.leads = [q]
    got = {"rod": None, "loose": False, "L": 0.0, "wrong": None, "cap": None, "way": short}

    def lies(p, held=False):
        S, clean, rest = one.settle([p])
        wrong, full = one.wrong(S), rest and one.clear(S) is None
        if full and (not wrong or held and all(w[1] == "bent" for w in wrong)):
            got.update(rod=S.release()[0], loose=bool(wrong), L=q.length, wrong=wrong, deep=S._deepest())
            return True
        got["L"] = max(got["L"], 0.0 if clean is None else q.start + clean * (q.length - q.start))
        got["wrong"] = wrong if got["wrong"] is None else got["wrong"]
        return False
    if lies(short) or q.raw.get("via"):                     # its clips say how it lies
        return got
    cap = min(1.13 * most(T, q), holds(T, q))               # headings 35 to 55 degrees apart: a way on the grid is 1 / cos(27.4) too long or short
    if cap < q.length:
        return {**got, "cap": cap}
    if q.cab.kind == "flat":                                # neither coil nor stroll knows which way its flat face turns
        return got
    if any(lies(p) for p in T.loops(q, short)):
        return got
    way = stroll(T, q)
    if way is not None:
        got["L"] = max(got["L"], way[1])
        if way[1] >= 0.97 * q.length:
            lies(_resample(way[0], 300)[0], True)
    return got


def _led(T, q):
    """The first of its clips (`via`) that leaves it no room in the closed product: (where, mm across there, what stands there), or None."""
    for v in q.raw.get("via") or []:
        if v.get("at") is None:
            continue
        at = np.asarray(v["at"], float)
        d = float(T.shut[q.id].eval(at[None])[0][0])
        if d < q.r - q.pinch - 0.5 * T.rooms.p:
            return at, max(0.0, d + q.r), T.beside(q, at)
        if T.rooms.past is not None and (d := float(T.rooms.past.eval(at[None])[0][0])) < q.r - q.pinch - 0.5 * T.rooms.p:
            return at, max(0.0, d + q.r), [T.rooms.last + " on its way home"]
    return None


def rows(r, wires=None) -> list:
    """The rows of `wiring` on the leads as they lie. wires: the product's, each end {"component", "at", "direction", "joint"}."""
    from .interior import _row
    wires = (r.p.get("wires") or []) if wires is None else wires
    root = {i: g for g, ids in r.groups.items() for i in ids}
    have, _ = plugs(r)
    out, leads, lost = [], [], []                           # lost: what nothing below can count in. What was not said wiringneeds.py asks for
    for n, w in enumerate(wires):
        name, ends = w.get("id") or f"wire-{n}", _lead_ends(r, w, root, have)
        said = {"part": ends[0][0], "fit": "room", "case": "worst"}
        if ends[0][1] is not None and ends[0][1] == ends[1][1] and any(e[2] is None and e[3] is None for e in ends):
            out.append(_row(f"{name}: its length", None, "info", f"both ends are on {ends[0][1]}, which goes in as one, and where on it was not said", **said))
        elif any(e[1] is None for e in ends):
            out.append(_row(f"{name}: its length", None, "unmeasured", "an end of it is on no part of the product", **said))
            lost.append(name)
        elif w.get("length") is None:
            out.append(_row(f"{name}: its length", None, "info", "how long it is was not said (`length`), so neither is where its spare length goes", **said))
            lost.append(name)
        elif w.get("cable") is None and w.get("diameter") is None:
            out.append(_row(f"{name}: its length", None, "info", "how thick it is was not said (`cable`)", **said))
            lost.append(name)
        else:
            leads.append(_Lead(name, w, ends, float(w.get("diameter") or 1.0)))
            leads[-1].said = said
    if not leads:
        return out
    rooms = Rooms(r, have)
    T = Together(r, leads, rooms)
    lie, ways = {}, {}
    for q in T.leads:
        q.at = T.ends(q)
        subject = f"{q.id}: its length"
        if rooms.space.assumed:
            q.said = {**q.said, "assumed": rooms.space.assumed}
        no = "fail" if q.given else "unmeasured"            # other ends, another answer
        if not q.given:
            q.said = {**q.said, "assumed": "; ".join(filter(None, (q.said.get("assumed"), "where its ends are was not said (`at`, `direction`): taken where the shortest way leaves its parts")))}
        if q.at is not None:
            chord = float(np.linalg.norm(q.at[0][0] - q.at[1][0]))
            if q.length < chord:
                out.append(_row(subject, q.length, no, f"its ends are {chord:.1f} mm apart and it is {q.length:g} long: it pulls on both", limit={"min": round(chord, 1)},
                                at=_at(q.at[0][0]), fix="a longer lead", **q.said))
                continue
            led = _led(T, q)
            if led is not None:
                at, wide, by = led
                out.append(_row(subject, wide, "fail", f"it is led through {_at(at)}, where {' and '.join(by)} leave{'s' if len(by) == 1 else ''} {wide:.1f} mm for its "
                                f"{2 * q.r:.1f}: it is squeezed as the product closes", limit={"min": round(2 * q.r, 2)}, at=_at(at), fix="lead it round", **q.said))
                continue
        got = None if q.at is None else _alone(T, q)
        if got is None:
            out.append(_row(subject, None, "unmeasured", "no way for it was found in the closed product" if q.given else
                            "no way for it was found in the closed product from any place of its parts, or they touch: say where its ends are (`at`, `direction`)", **q.said))
            continue
        ways[q.id] = got["way"] if got["rod"] is None else got["rod"].x
        say, wrong, L = {"limit": {"min": q.length}, "at": _at((got["wrong"] or [[q.at[0][0]] * 4])[0][3]), **q.said}, got["wrong"], got["L"]
        if got["rod"] is not None:
            lie[q.id] = got["rod"]
            why = f"all {q.length:g} mm of it have a clear place in the closed product, bent no tighter than {q.cab.rmin_static:.1f} mm"
            out.append(_row(subject, q.length, "warn" if got["loose"] else "pass", why + (f"; let go there, {_said(T, wrong[0])}" if got["loose"] else ""),
                            fix="tie or tape it where it is laid, or cut it to another length", squeeze=round(got["deep"], 2), **say))
            continue
        why = f"{L:.0f} of its {q.length:g} mm found a place"
        if got["cap"] is not None:
            out.append(_row(subject, L, no, f"{why}, and the room it can get to holds {got['cap']:.0f} at the very most", fix="a shorter lead, or room for a loop of it", **say))
        else:
            out.append(_row(subject, L, "unmeasured", why + "".join("; at full length " + _said(T, w) for w in wrong[:1]), **say))
    # a doorway for one is shut to two whether or not a place was found for the whole of each
    shut = [(a, b, c) for i, a in enumerate(T.leads) for b in T.leads[i + 1:] if a.id in ways and b.id in ways and (c := cut(T, a, b, ways)) is not None]
    for a, b, (at, far) in shut:
        out.append(_row(f"{a.id} with {b.id}", far, "fail", f"both have to go through one place, where their middles get no farther apart than {far:.1f} mm and "
                        f"they are {a.r + b.r:.1f} together", limit={"min": round(a.r + b.r, 2)}, at=_at(at), fix="a wider way, or a second one", **a.said))
    if shut:
        return out
    T.lost = [q.id for q in T.leads if q.id not in lie] + lost
    T.leads = [q for q in T.leads if q.id in lie]
    if T.leads:
        out += _lying(T, lie)
    return out


def _lying(T, lie):
    """The rows on the leads that each have a place: whether they have it at once, as the product closes, and what they pull."""
    from .interior import _row
    out = []
    S = RodSet([lie[q.id] for q in T.leads])
    rest = S.solve(**SOLVE)["converged"] if len(T.leads) == 1 else S.part(**SOLVE)["converged"]
    wrong = T.wrong(S)
    loose = {w[0].id for w in wrong if w[1] == "bent"} if all(w[1] == "bent" for w in wrong) else set()
    if loose:                                               # said in its own row
        wrong = []
    if len(T.leads) > 1:
        ok = rest and not wrong
        out.append(_row("the leads together", len(T.leads), "pass" if ok and not T.lost else "unmeasured", f"{len(T.leads)} lie at once, clear of each other" + (f"; not counted in: {', '.join(T.lost)}, with no place known" if T.lost else "") if ok else
                        "each has a place by itself and together none was found: " + (f"{wrong[0][0].id}: {_said(T, wrong[0])}" if wrong else "they do not come to rest"),
                        unit="leads", **({} if ok or not wrong else {"at": _at(wrong[0][3])}), **T.leads[0].said))
        if not ok:
            return out
    pulled = lambda: [(q, e, k.end_load(e)[0], q.at[e][1], _set(q, k)) for q, k in zip(T.leads, S.rods) for e in (0, -1)]      # noqa: E731
    pulls = pulled()
    out += _closing(T, S)
    if out[-1]["verdict"] == "pass":                        # the last part is home on them: what they pull then, if more
        pulls = [max(both, key=lambda v: float(np.linalg.norm(v[2]))) for both in zip(pulls, pulled())]
    return out + _pulls(pulls)


def _closing(T, S):
    from .interior import _row
    rm = T.rooms
    subject = f"closing {rm.last} on the leads" if rm.last else "closing on the leads"
    said = T.leads[0].said
    if rm.last is None:
        return [_row(subject, None, "info", "no part of the outside goes on after them", **said)]
    if rm.way is None:
        return [_row(subject, None, "unmeasured", f"{rm.last} does not go on in one straight line", **said)]
    seq = order_of(T.r)
    after = next((q for q in T.leads for g in q.groups if g in seq and g != rm.last and seq.index(g) > seq.index(rm.last)), None)
    if after is not None:
        return [_row(subject, None, "unmeasured", f"{after.id} is joined to a part that goes in after {rm.last}", **said)]
    hit = T.clear(S)
    c = T.close(S) if hit is None else None
    if hit is not None:
        q, at = hit
        return [_row(subject, None, "fail" if q.raw.get("via") else "unmeasured", f"{q.id} lies where {rm.last} passes on its way home" +
                     ("" if q.raw.get("via") else ", and no other place was found for it"), at=_at(at), fix="lead it round", **said)]
    if c is None:
        return [_row(subject, None, "unmeasured", "how the leads stand before it goes on was not found: they do not come to rest", **said)]
    if c["short"] <= 1e-6 and not c["wrong"]:
        home = f"{rm.last} comes home on the leads as they spring, none squeezed or bent too tight"
        if T.lost:
            return [_row(subject, None, "unmeasured", f"{home}; not counted in: {', '.join(T.lost)}, with no place known", **said)]
        return [_row(subject, 0.0, "pass", home, limit={"max": 0.0}, **said)]
    if not c["wrong"]:
        return [_row(subject, c["short"], "unmeasured", f"{rm.last} was followed to {c['short']:.1f} mm from home and no farther, with nothing squeezed there", limit={"max": 0.0},
                     at=_at(c["at"]), **said)]
    how = f"{rm.last} comes down on {c['lead']} {c['short']:.1f} mm from home" if c["short"] > 1e-6 else \
        f"{rm.last} gets home and {c['lead']} is caught: {_said(T, c['wrong'][0])}"
    return [_row(subject, c["short"], "warn", f"let go, the leads spring up {max(c['sprung'], 0):.1f} mm and {how}; tucked in there is a clear place for them",
                 limit={"max": 0.0}, at=_at(c["at"] if c["short"] > 1e-6 else c["wrong"][0][3]), fix=f"hold {c['lead']} down before {rm.last} goes on: a clip, a tie or tape, or a shorter lead", **said)]


def _limit(q, end):
    """(N its joint takes at that end, what sets it, its source in SOURCES), or (None, why it is not known, None)."""
    e = q.raw.get("to" if end else "from")
    e = e if isinstance(e, dict) else {}
    if e.get("maxPull") is not None:
        return float(e["maxPull"]), "as the product file says", None
    joint, plug = e.get("joint"), str(e.get("plug") or "").lower()
    spec = q.raw.get("cable")
    awg = spec.get("awg") if isinstance(spec, dict) else None
    wires = int(spec.get("wires", 1)) if isinstance(spec, dict) else 1
    if plug.startswith(("u.fl", "ufl")) or q.fams[end] == "u.fl":
        return (2.0 if any(k in plug for k in ("066", "068", "088")) else 1.0), "what its maker allows on a mated cable", "u.fl pull"
    if "picoblade" in plug:
        n = plug.rsplit("-", 1)[-1]
        n = int(n) if n.isdigit() else wires
        if 2 <= n <= 10:
            return min(PICO[n - 2], n * PICO_CRIMP.get(awg, 3.4)), "before it comes off", "picoblade"
    if joint == "crimp" and awg in CRIMP:
        return CRIMP[awg] * wires, f"{CRIMP[awg]:g} a crimp at AWG {awg}", "crimp"
    if joint == "solder" and e.get("pad") is not None:
        return PEEL * float(e["pad"]), f"{PEEL:g} for each of the {float(e['pad']):g} mm its pad is wide", "pad"
    return None, {None: "what joins it there was not said (`joint`)", "solder": "how wide its pad is was not said (`pad`, mm)"}.get(
        joint, f"no source for what {plug or 'a ' + str(joint)} holds (`maxPull`, N)"), None


def _set(q, rod) -> float:
    """The share of its elastic push a lead keeps at least where its strands have taken a set: a round strand's moment stops at
    16 / (3 pi) of the one it first gives at."""
    from .wires import _E_CU
    spec = q.raw.get("cable")
    if not q.cab.fibre > 0 or isinstance(spec, dict) and spec.get("bendStiffness") is not None:
        return 1.0                                          # measured, set and all
    return min(1.0, 16 / (3 * math.pi) * SOFT / _E_CU / q.cab.fibre * float(rod.bend_radius().min()))


def _pulls(pulls) -> list:
    """A row a joint: what the lead does to it as it lies, in newtons, against what the joint takes. pulls: [(lead, end, N, way, _set)]."""
    from .interior import _row
    out = []
    for q, e, F, way, keeps in pulls:
        part = q.of[1 if e else 0]
        subject, said = f"{q.id}: its joint at {part}", {**q.said, "part": part, "at": _at(q.at[e][0])}
        if not q.stiff:
            out.append(_row(subject, None, "unmeasured", "how stiff it is was not said (`cable`), so neither is its pull", unit="N", **said))
            continue
        f = float(np.linalg.norm(F))
        along = abs(float(F @ way))
        across = math.sqrt(max(f * f - along * along, 0))
        end_ = q.raw.get("to" if e else "from")
        # F is what the joint does to the lead, so along its way out is the lead pressing a plug home (wires.end_loads)
        home = " pressing the plug home" if float(F @ way) > 0 and isinstance(end_, dict) and end_.get("joint") == "plug" else " along"
        how = f"as it lies it pulls with {f:.2f} N ({along:.2f}{home}, {across:.2f} across" + (f"; {f * keeps:.2f} once its strands have set)" if keeps < 0.995 else ")")
        most_, why, src = _limit(q, 1 if e else 0)
        if most_ is None:
            out.append(_row(subject, f, "unmeasured", f"{how}; {why}", unit="N", **said))
            continue
        end = q.raw.get("to" if e else "from")
        end = end if isinstance(end, dict) else {}
        side = end.get("maxSide") if end.get("maxPull") is not None else None
        part_ = f / most_ if side is None else max(along / most_, across / float(side))      # with nothing said of across, the whole of it counts as along
        sure = along / most_ if end.get("maxPull") is not None and side is None else part_
        v = "pass" if part_ * (1.0 if q.measured else ROUGH) <= 1 else "fail" if sure * keeps > 1 else "unmeasured"
        out.append(_row(subject, f, v, f"{how}, the joint takes {most_:.2g}" + (f" along and {float(side):.2g} across" if side is not None else "") + f" ({why})" +
                        ("; too near to say" + ("" if q.measured else ": its stiffness is an estimate (`bendStiffness`, N mm2)") if v == "unmeasured" else ""),
                        unit="N", limit={"max": round(most_, 2)}, **({"sources": [src]} if src else {}), fix="a longer or softer lead, or hold it beside the joint", **said))
    return out
