"""
All the parts of a parts list placed at once, in a form whose size is one of
the unknowns.

`placement.place` puts parts in one at a time and never moves one again to
let the next in; where the room is tight that misses layouts, and it cannot
say how much larger a form would do. Here every part moves together and the
length `d` let into the form (`formgrowth.Grown`) is what is made least. Two
steps, taken in turn until the first can promise nothing better than what the
second has reached:

1. **Boxes** (`_Boxes`). Each part is a few boxes that cover it, the form
   the planes that touch it from 50 directions. Which way each part is
   turned, on which side of which other part it lies, and the least `d` are
   one mixed-integer linear programme (HiGHS), solved outright. The planes
   leave out nothing the form has room for, so where the boxes are the parts
   exactly (`exact`), no layout in the allowed turns needs less `d`: a bound.
2. **Solids** (`_together`). From there all parts and `d` move at once, a
   small step at a time, each a linear programme over the distances from
   dense points of every part to the skin and to every other solid, until
   the clearances hold with the least `d`. The distances are the solids'
   own, so a rounded corner or a part that is no box counts as it is.

What comes out is checked once more against the faces themselves in the
grown form (`formgrowth`). A part a rule lines up with an opening or a press
point is held where placement put it, on its own end of the form.

`layouts` asks the same two steps for the form as drawn, `d` zero: what
`placement.place` tries when one part after another left some out. It knows
the turns a part is allowed, the clearances and what is held, and nothing of
costs, cables or ways in: those are asked of what it finds.

Checked in tests/test_formgrowth.py and tests/test_placement.py.
"""
from __future__ import annotations

import itertools
import time

import numpy as np

__all__ = ["layouts", "least"]

_DIRS = np.array([v for v in itertools.product((-1, 0, 1), repeat=3) if any(v)]
                 + [p for a, b in itertools.product((-1, 1), (-1, 1)) for q in ((a, 2 * b, 0), (2 * a, b, 0))
                    for p in (q, (q[0], 0, q[1]), (0, q[0], q[1]))], float)
_DIRS /= np.linalg.norm(_DIRS, axis=1)[:, None]


def cover(shape, most: int = 4) -> tuple[np.ndarray, np.ndarray, bool]:
    """(lo, hi, exact): at most `most` boxes, square to the axes, that cover
    a mesh shape; exact when they are it. Cut at the mesh's own levels where
    it has few of them, else at even ones, as fine as `most` boxes allow."""
    from .placement import _dense
    m = shape.mesh
    V = np.asarray(m.vertices, float)
    lo, hi = V.min(axis=0), V.max(axis=0)
    own = [np.unique(np.round(V[:, k], 3)) for k in range(3)]
    tries = [own] if max(map(len, own)) <= 9 else []
    tries += [[np.linspace(lo[k], hi[k], n + 1) for k in range(3)] for n in (5, 4, 3, 2)]
    pts = None
    for lv in tries:
        mid = np.stack(np.meshgrid(*[0.5 * (v[1:] + v[:-1]) for v in lv], indexing="ij"), -1)
        n = mid.shape[:3]
        full = (shape.exact_sdf(mid.reshape(-1, 3)) < 0).reshape(n)
        if lv is not own:
            pts = _dense(m, 0.6) if pts is None else pts
            ix = [np.clip(np.searchsorted(v, pts[:, k], side="right") - 1, 0, n[k] - 1) for k, v in enumerate(lv)]
            full[tuple(ix)] = True
        out, left = [], full.copy()
        while left.any() and len(out) <= most:
            # the box of filled cells that covers most of what is left
            best = None
            for a in itertools.product(*[range(k) for k in n]):
                for b in itertools.product(*[range(a[k], n[k]) for k in range(3)]) if left[a] else ():
                    s = tuple(slice(i, j + 1) for i, j in zip(a, b, strict=True))
                    if full[s].all():
                        v = float((left[s] * _cells(lv, s)).sum())
                        if best is None or v > best[0]:
                            best = (v, s)
            if best is None:
                break
            out.append(best[1])
            left[best[1]] = False
        if left.any() or len(out) > most:
            continue
        L = np.array([[lv[k][s[k].start] for k in range(3)] for s in out])
        H = np.array([[lv[k][s[k].stop] for k in range(3)] for s in out])
        vol = float((full * _cells(lv, (slice(None),) * 3)).sum())
        return L, H, abs(vol - abs(m.volume)) < 1e-3 * vol
    return lo[None], hi[None], False


def _cells(lv, s):
    d = [np.diff(v)[s[k]] for k, v in enumerate(lv)]
    return d[0][:, None, None] * d[1][None, :, None] * d[2][None, None, :]


class _Boxes:
    """The parts as boxes and the form as planes: which way round, which side of which, and the least growth."""

    def __init__(self, groups, held, solids, V, skin, mouths, cuts, limit, against=(), near=()):
        from scipy.sparse import coo_matrix
        self.groups, self.held, self.cuts, self.limit = groups, held, cuts, float(limit)
        # how far a part may reach into an opening is left to the solids, and what stands in the form is only covered
        self.exact = not (mouths or held or solids)
        self.turns = {}
        half_of = {}
        for g in groups:
            bx = [cover(s) for s in g.shapes()]
            self.exact &= all(b[2] for b in bx)
            L, H = np.vstack([b[0] for b in bx]), np.vstack([b[1] for b in bx])
            seen = {}
            for R in ([held[g.id][0]] if g.id in held else g.rots):
                # the box round the turned box, which it is itself only at a quarter turn
                a, b = 0.5 * (L + H) @ R.T, 0.5 * (H - L) @ np.abs(R).T
                a, b = a - b, a + b
                self.exact &= bool(np.allclose(np.abs(R).max(axis=0), 1.0, atol=1e-6))
                S = np.array(g.kept(R))
                a, b = a + S.min(axis=0), b + S.max(axis=0)
                key = tuple(np.round(np.sort(np.hstack([a, b]).round(3), axis=0), 2).ravel())
                seen.setdefault(key, (R, 0.5 * (a + b), 0.5 * (b - a)))
            self.turns[g.id] = list(seen.values())
            half_of[g.id] = len(L)
        # columns: d, then per group its place (3) and its turns, then the sides
        n = 1
        self.at, self.pick = {}, {}
        for g in groups:
            if g.id not in held:
                self.at[g.id], self.pick[g.id] = n, n + 3
                n += 3 + len(self.turns[g.id])
        rows, lo_, hi_ = [], [], []

        def row(d, lo=-np.inf, hi=np.inf):
            rows.append(d)
            lo_.append(lo)
            hi_.append(hi)

        def add(d, k, v):
            d[k] = d.get(k, 0.0) + v

        def edge(g, b, k, sg):
            """({column: factor}, constant): the face of box b of group g on side sg of axis k."""
            d = {}
            if g.id in held:
                _, t, far = held[g.id]
                _, q, h = self.turns[g.id][0]
                add(d, 0, float(far[k]))
                return d, float(t[k] + q[b, k] + sg * h[b, k])
            add(d, self.at[g.id] + k, 1.0)
            for r, (_, q, h) in enumerate(self.turns[g.id]):
                add(d, self.pick[g.id] + r, float(q[b, k] + sg * h[b, k]))
            return d, 0.0
        for g in groups:
            if g.id in held:
                continue
            row({self.pick[g.id] + r: 1.0 for r in range(len(self.turns[g.id]))}, 1.0, 1.0)
            for u in _DIRS:
                up = sum(max(float(u[k]), 0.0) for k in cuts)
                for b in range(half_of[g.id]):
                    d = {self.at[g.id] + k: float(u[k]) for k in range(3) if u[k]}
                    d[0] = -up
                    for r, (_, q, h) in enumerate(self.turns[g.id]):
                        d[self.pick[g.id] + r] = float(q[b] @ u + h[b] @ np.abs(u))
                    row(d, hi=float((V @ u).max()) - (0.0 if any(u @ a > 0 for a in mouths) else skin + g.margin))
        span = float(np.linalg.norm(np.ptp(V, axis=0))) + 2.0 * self.limit
        stand = [(g, b) for g in groups for b in range(half_of[g.id])]
        self.sides, self.span = [], span        # per pair of boxes: its first column and its first row
        self.shut = []                          # sides a part may not lie on: beyond one that is against that side
        for i, (g, a) in enumerate(stand):
            for j, (o, b) in enumerate(stand[i + 1:]):
                if o.id == g.id or (g.id in held and o.id in held):
                    continue
                self.sides.append((n, len(rows) + 1))
                self.shut += [n + 2 * k + int((w == g.id) != (sg > 0)) for w, k, sg in against if w in (g.id, o.id)]
                n = self._apart(row, add, n, span, max(g.margin, o.margin),
                                lambda k, s, g=g, a=a: edge(g, a, k, s), lambda k, s, o=o, b=b: edge(o, b, k, s))
            for lo, hi, at_lo, at_hi in solids:
                if g.id in held:
                    continue
                self.sides.append((n, len(rows) + 1))
                n = self._apart(row, add, n, span, g.margin, lambda k, s, g=g, a=a: edge(g, a, k, s),
                                lambda k, s, lo=lo, hi=hi, at_lo=at_lo, at_hi=at_hi: (
                                    {0: float((at_hi if s > 0 else at_lo)[k])}, float((hi if s > 0 else lo)[k])))
        for one, two, gap in near:
            for k, (p, q) in itertools.product(range(3), ((one, two), (two, one))):
                # the box round p begins no more than the gap past the end of the one round q
                d, c = {}, gap
                for g, sg in ((p, -1.0), (q, 1.0)):
                    ends = [float((sg * b[:, k] + h[:, k]).max()) for _, b, h in self.turns[g]]
                    if g in held:
                        c += sg * float(held[g][1][k]) + ends[0]
                        add(d, 0, -sg * float(held[g][2][k]))
                    else:
                        add(d, self.at[g] + k, -sg)
                        for i, v in enumerate(ends):
                            add(d, self.pick[g] + i, -v)
                row(d, hi=c)
        self.n = n
        I, J, X = [], [], []
        for r, d in enumerate(rows):
            for k, v in d.items():
                I.append(r), J.append(k), X.append(v)
        self.A = coo_matrix((X, (I, J)), shape=(len(rows), n)).tocsr()
        self.lo, self.hi = np.array(lo_), np.array(hi_)
        self.used = []
        self.V = V

    @staticmethod
    def _apart(row, add, n, span, gap, one, two):
        """Six more columns, at least one of them 1: one lies clear of two on that side."""
        row({n + s: 1.0 for s in range(6)}, lo=1.0)
        for k in range(3):
            for s, (p, q) in enumerate(((one, two), (two, one))):
                (a, ca), (b, cb) = p(k, 1.0), q(k, -1.0)
                d = dict(a)
                for c, v in b.items():
                    add(d, c, -v)
                add(d, n + 2 * k + s, span)
                row(d, hi=cb - ca - gap + span)
        return n + 6

    def next(self, seconds: float):
        """(d, {group: (R, t)}, the least d any layout can have as far as the
        search got) of the best layout with a set of turns not given before.
        None: there is none; no poses: none found in the time."""
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csr_matrix, vstack
        A, lo, hi = self.A, self.lo, self.hi
        for cols, most in self.used:
            A = vstack([A, csr_matrix((np.ones(len(cols)), (np.zeros(len(cols), int), cols)), shape=(1, self.n))])
            lo, hi = np.r_[lo, -np.inf], np.r_[hi, float(most)]
        whole = np.ones(self.n)
        whole[0] = 0
        lb, ub = np.zeros(self.n), np.ones(self.n)
        ub[0] = self.limit
        ub[self.shut] = 0.0
        for g, k in self.at.items():
            whole[k:k + 3] = 0
            lb[k:k + 3], ub[k:k + 3] = self.V.min(axis=0) - self.limit, self.V.max(axis=0) + self.limit
        c = np.zeros(self.n)
        c[0] = 1.0
        r = milp(c, integrality=whole, bounds=Bounds(lb, ub), constraints=LinearConstraint(A, lo, hi),
                 options={"time_limit": max(float(seconds), 0.1)})
        if r.x is None:
            return None if r.status == 2 else (self.limit, None, float(r.mip_dual_bound or 0.0))
        poses, cols = {}, []
        for g in self.groups:
            if g.id in self.held:
                continue
            k = self.pick[g.id]
            i = int(np.argmax(r.x[k:k + len(self.turns[g.id])]))
            cols.append(k + i)
            poses[g.id] = (self.turns[g.id][i][0], r.x[self.at[g.id]:self.at[g.id] + 3].copy())
        self.used.append((cols, len(cols) - 1))
        self.x = r.x
        return float(r.x[0]), poses, (float(r.mip_dual_bound) if r.mip_dual_bound is not None else 0.0)

    def other_sides(self):
        """The turns of the last answer may come again, with some part on a side of another it is not on now."""
        cols, _ = self.used[-1]
        room = self.hi - self.A @ self.x
        clear = [n + i for n, r in self.sides for i in range(6) if room[r + i] >= self.span * (1.0 - self.x[n + i]) - 1e-6]
        # every pair has at least one of its sides chosen, and while it lies as it does now that is one of these
        self.used[-1] = (cols + clear, len(cols) + len(self.sides) - 1)


def _together(poses, d, groups, held, solids, cavity, grown, limit, late, spare=0.01, rounds=80):
    """All free parts and the growth d moved at once to the least d their
    clearances allow: ({group: (R, t)}, d, mm still missing). solids:
    [(name, shape)] of the drawn form. cavity: room off its skin at points."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    from .placement import _group_points
    free = [g for g in groups if g.id not in held]
    by = {g.id: g for g in groups}
    col = {g.id: 1 + 3 * i for i, g in enumerate(free)}
    n = 1 + 3 * len(free)
    turn = {k: R for k, (R, _) in poses.items()} | {k: held[k][0] for k in held}
    pts = {g.id: _group_points(g, turn[g.id]) for g in groups}
    x = np.r_[d, np.concatenate([poses[g.id][1] for g in free])]

    def where(k, x):
        return held[k][1] + held[k][2] * x[0] if k in held else x[col[k]:col[k] + 3]
    pairs = [(g.id, "skin") for g in free] + [(g.id, s) for g in free for s in solids] + \
            [(g.id, o.id) for g in groups for o in groups if g is not o and not (g.id in held and o.id in held)]

    def room(k, j, p, x):
        """Room over what is asked, at points p of part k, off j."""
        need = by[k].margin + spare
        if j == "skin":
            return cavity(grown(x[0]).back(p)) - need
        if isinstance(j, str):
            return by[j].room_sdf(turn[j], where(j, x), p) - max(need, by[j].margin + spare)
        return j[1].sdf(grown(x[0]).back(p)) - need

    def read(x):
        return [room(k, j, pts[k] + where(k, x), x) for k, j in pairs]

    def merit(rs, x):
        return x[0] + 10.0 * max(0.0, -min(float(r.min()) for r in rs))
    rs = read(x)
    at, trust = merit(rs, x), 2.0
    for _ in range(rounds):
        if trust < 0.01 or late():
            break
        I, J, X, b = [], [], [], []
        m = 0
        for (k, j), r in zip(pairs, rs, strict=True):
            i = np.flatnonzero(r < 4.0 * trust)
            if len(i) > 250:
                i = i[np.argpartition(r[i], 250)[:250]]
            if not len(i):
                continue
            p = pts[k][i] + where(k, x)
            g = np.column_stack([(room(k, j, p + 0.01 * v, x) - room(k, j, p - 0.01 * v, x)) / 0.02 for v in np.eye(3)])
            y = x + np.r_[0.02, np.zeros(n - 1)]
            dd = (room(k, j, p + (where(k, y) - where(k, x)), y) - r[i]) / 0.02
            rows = m + np.arange(len(i))
            I.append(rows), J.append(np.zeros(len(i), int)), X.append(dd)
            for who, sg in ((k, 1.0), (j if isinstance(j, str) else None, -1.0)):
                if who in col:
                    for a in range(3):
                        I.append(rows), J.append(np.full(len(i), col[who] + a)), X.append(sg * g[:, a])
            b.append(r[i])
            m += len(i)
        if not m:
            break
        I.append(np.arange(m)), J.append(np.full(m, n)), X.append(np.ones(m))
        A = coo_matrix((-np.concatenate(X), (np.concatenate(I), np.concatenate(J))), shape=(m, n + 1)).tocsr()
        c = np.zeros(n + 1)
        c[0], c[n] = 1.0, 10.0
        lp = linprog(c, A_ub=A, b_ub=np.concatenate(b), method="highs",
                     bounds=[(max(-trust, -x[0]), min(trust, max(limit - x[0], 0.0)))] + [(-trust, trust)] * (n - 1) + [(0, None)])
        if lp.status != 0:
            break
        y = x + lp.x[:n]
        ry = read(y)
        new = merit(ry, y)
        if new < at - 1e-4:
            gain = at - new
            x, rs, at = y, ry, new
            trust *= 1.5 if gain > 0.5 * trust else 1.0
        else:
            trust *= 0.4
    short = max(0.0, -min(float(r.min()) for r in rs) - spare)
    return {k: (turn[k], where(k, x).copy()) for k in turn}, float(x[0]), short


def least(groups, held, solids, boxes, cavity, skin, mouths, V, grown, cuts, limit, step, late, left, check, usable=None):
    """The least growth found: {"d": mm | None, "poses", "atLeast" (only
    where the boxes are the parts), "tries"}. groups: placement._Group; held
    {id: (R, t, how far its place moves per mm)}; solids [(name, shape)] and
    boxes [(lo, hi, near, far)] of what else stands in the drawn form;
    cavity: points -> room off its skin; mouths: the ways its openings face;
    grown(d) -> formgrowth.Grown; late() -> bool and left() -> seconds;
    check(poses, d) -> mm missing on the solids of the grown form;
    usable(poses, d) -> why a layout that fits is no use, or None."""
    P = _Boxes(groups, held, boxes, V, skin, mouths, cuts, limit)
    best, tries, floor = None, [], None
    while not late() and not (best is not None and best[0] < 1e-3):
        t0 = time.time()
        r = P.next(left() / 3.0)
        if floor is None and P.exact:
            floor = np.inf if r is None else r[2]      # over every set of turns: the first answer's own bound
        if r is None or r[1] is None or (best is not None and r[0] > best[0] - step and not (
                r[0] < 1e-3 and len(tries) < 4)):   # that it fits as drawn is worth a few more tries
            break
        t1, (low, poses, _) = time.time(), r
        d, spare, miss = low, 0.01, np.inf
        for _ in range(4):
            poses, d, short = _together(poses, d, groups, held, solids, cavity, grown, limit, late, spare)
            miss = max(short, check(poses, d)) if short <= step else short
            if miss <= 1e-3 or short > step:
                break
            spare += miss                       # what the faces themselves say is still missing
        ok = miss <= 1e-3
        no = usable(poses, d) if ok and usable is not None and (best is None or d < best[0]) else None
        tries.append({"boxes": round(low, 2), "growth": round(d, 3), "fits": ok, "short": round(miss, 3), **(no or {}),
                      "seconds": [round(t1 - t0, 1), round(time.time() - t1, 1)]})
        if ok and not no and (best is None or d < best[0]):
            best = (d, poses)
    out = {"tries": tries, "d": best[0] if best else None, "poses": best[1] if best else None}
    if floor is not None:
        out["atLeast"] = float(floor)
    return out


def layouts(groups, held, solids, boxes, cavity, skin, mouths, V, middle, limit, left, take, against=(), near=()) -> None:
    """Layouts of all the parts in the form as drawn, {group id: (R, t)},
    near to fitting, handed to `take` one after another until it says True,
    the boxes have no more or the time is up. take says None of one that
    does not fit: the next has other turns; and False of one that fits and is
    no use (no way in): the next may have the same turns the other way about.
    against: [(group id, axis, 1.0 | -1.0)]: no other part lies further that
    way than it does, so it can go up to that side. near: [(id, id, mm)]: the
    boxes round the two are no further apart than that, along any axis.
    The rest is what `least` takes. Where the parts are not boxes their covers
    may lap over what the solids have room for: the sides are then chosen in a
    form let out by the least up to `limit` mm at `middle`, and the solids
    taken back into the drawn one."""
    from .formgrowth import Grown
    P = _Boxes(groups, held, boxes, V, skin, mouths, (0, 1, 2), limit, against, near)
    if P.exact:
        P.limit = 0.0                       # the boxes are the parts: they fit as they are or not at all
    as_drawn = Grown({}, 0.0)
    while left() > 0.0:
        r = P.next(left())
        if r is None or r[1] is None:
            return
        let_in = Grown(dict(enumerate(middle)), r[0])
        said = take(_together({k: (R, let_in.back(t)) for k, (R, t) in r[1].items()}, 0.0, groups, held, solids, cavity,
                              lambda d: as_drawn, 0.0, lambda: left() <= 0.0)[0])
        if said:
            return
        if said is False:
            P.other_sides()
