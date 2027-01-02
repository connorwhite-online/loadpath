"""
A ring snap: a bead all round the lip that clicks past a bead all round the wall.

The closure of a pen cap, and of most small round cases people can buy. Nothing
is cut out of the lip and nothing stands inward of it: the two beads lie in the
gap the lip has to the wall, made as wide as they need. Closing stretches the
outer wall and squeezes the lip, all round at once or, pressed shut from one
side as a hand does it, a little at a time. Sloped backs let it open again at a
force that is stated.

What decides whether one closes is rarely the strain. 0.2 mm a side round a
25 mm nylon case strains it 1%, of 5% allowed, and takes 290 N pushed on evenly
(snapfit.annular), where a thumb gives 50. So three things are read, with both
parts at the sizes that make each worst:

- the strain of both halves as the beads pass (the tightest pair);
- the push to close it, even and from one side (the tightest pair);
- what it holds, pulled evenly and prised open from any side by a pull at the
  lighter half's centre of mass (the loosest pair).

No ring formula is used for these: on an oval the long sides bend where the ends
stretch, and a lip broken beside a motor hardly stretches at all. Each half is
solved as a thin shell (shell.py) for how far each place round the seam goes
when another is pushed, and the beads are laid on each other through that: they
push, never pull, and the halves slide sideways to where the pushes balance
(`Seat`). snapfit.annular, a round tube's closed form, is what the solve is
checked against (tests/test_ringsnap.py).

Limits: the two beads meet as frictional slopes, the halves tilt as stiff bodies
and no more than a few degrees, small strains, flat cuts, outlines without a
corner sharper than the gap is wide. The beads' own stiffness is left out (the
push reads low by what they stiffen the wall, a few percent). Not read: creep of
a pair made tight where the beads' crests rest, wear of a ring opened often. No
printed ring has been measured.

Units: mm, N, MPa; angles in degrees, from the way the lid comes off.
"""
from __future__ import annotations

import math

import numpy as np

from .joints import FRICTION, FRICTION_MIN, HAND_PUSH

__all__ = ["Cup", "Pair", "profile", "ride", "Seat"]

LAND = 0.2              # mm of flat crest: a bead drawn to a point comes out as one 0.2 to 0.3 wide (dfm_reference "minDetail")


def profile(gap: float, rest: float, lead: float = 30.0, ret: float = 45.0, land: float = LAND, play: float = 0.05,
            bulge=None) -> dict:
    """The two beads in the gap between the lip's outer face (x = 0) and the wall, as drawn. gap: that gap at the cut; bulge:
    (heights, mm) how much wider the wall stands above it. rest: mm each crest stays clear of the face it stands at. lead,
    ret: the slopes that meet going in and coming out.

    {"lip", "wall": the beads' outlines as (x, height over the cut) points, "undercut": mm a side the crests overlap, "top":
    where the lip ends}. A wall that leans out from the cut is an undercut of its own: the lip's bead stands out to it."""
    gap, rest = float(gap), float(rest)
    zs, bs = (np.zeros(2), np.zeros(2)) if bulge is None else (np.asarray(q, float) for q in bulge)
    a, b = math.tan(math.radians(lead)), math.tan(math.radians(ret))
    low = (gap - rest) / a                             # the wall bead runs out at the cut's own edge
    # the lip's back stands over the wall bead's by the play, along the lift
    s1, h = low + land - rest / b + play, gap - rest
    for _ in range(6):
        h = gap + float(np.interp(np.linspace(s1 + h / b, s1 + h / b + land, 5), zs, bs).min()) - rest
    wide = gap + float(bs.max()) + 0.1
    wall = [(gap, 0.0), (rest, low), (rest, low + land), (wide, low + land + (wide - rest) / b)]
    lip = [(0.0, s1), (h, s1 + h / b), (h, s1 + h / b + land), (0.0, s1 + h / b + land + h / a)]
    lip, wall, h = [tuple(map(float, q)) for q in lip], [tuple(map(float, q)) for q in wall], float(h)
    return {"lip": lip, "wall": wall, "undercut": h - rest, "height": h, "gap": gap, "rest": rest, "lead": lead, "return": ret,
            "land": land, "play": play, "top": lip[-1][1], "bulge": (zs.tolist(), bs.tolist()),
            "crest": {"wall": low + 0.5 * land, "lip": s1 + h / b + 0.5 * land}}


def _ramps(P: dict, more: float = 0.0, n: int = 200) -> tuple:
    """(lift, overlap, slope): mm the beads overlap a side with the lid `lift` off its seat, and how fast that grows with the
    lift. more: what the sizes as made add to each side."""
    s = np.linspace(0.0, P["top"], 4 * n)
    q, far = np.array(P["lip"], float), np.array(P["wall"], float)
    lip, lift = np.interp(s, q[:, 1], q[:, 0]), np.linspace(0.0, P["top"] + 0.05, n)
    zs, bs = P["bulge"]

    def wall(z):
        """The wall with its bead at the heights z over its own edge; nothing below that."""
        x = np.minimum(P["gap"] + np.interp(z, zs, bs), np.interp(z, far[:, 1], far[:, 0], right=np.inf))
        return np.where(z < -1e-9, np.inf, x)
    over = np.maximum([float((lip - wall(s - x)).max()) for x in lift], -P["gap"])
    return lift, over + more, np.gradient(over, lift)


def _axial(slope, mu: float):
    """Force along the lift over the radial push where the overlap grows by `slope` per mm moved (negative: it runs down, and
    the faces help)."""
    return (mu + slope) / np.maximum(1.0 - mu * slope, 0.05)


class Seat:
    """What each place round the ring pushes with, N, when the beads overlap there by so many mm: pushes only, balanced across
    the lift (the halves are free to shift sideways), each place opened by at least its overlap. A: (n, n), how far apart place
    i goes for 1 N between the halves at j; ways: outward normals across the lift. The least of f A f / 2 - f over, f >= 0.
    tips: (n, n), how far apart place i goes for 1 N at j that pulls the halves apart along the lift: it passes beside both walls'
    middles and tips their mouths off each other, or with the sign turned, as they are pushed shut, onto each other."""

    def __init__(self, A, ways, tips=None):
        self.tips = tips
        w, V = np.linalg.eigh(0.5 * (A + A.T))
        self.w = np.sqrt(np.maximum(w, 1e-9 * w.max()))
        self.V, U = V, np.asarray(ways, float)
        self.U = U[:, np.linalg.norm(U, axis=0) > 1e-9]
        self.M = np.vstack([self.w[:, None] * V.T, 1e3 * self.w.max() * self.U.T])

    def __call__(self, over, along=None) -> np.ndarray:
        """along: N along the lift for each N across it, positive where it pulls the halves apart."""
        from scipy.optimize import nnls
        over = np.asarray(over, float)
        f = np.zeros(len(over))
        for _ in range(1 if along is None or self.tips is None else 5):      # (each pass leaves about a fifth of the last one's change)
            left = over - self.tips @ (along * f) if f.any() else over
            if not (left > 0).any():
                return np.zeros(len(over))
            f = nnls(self.M, np.r_[(self.V.T @ left) / self.w, np.zeros(self.U.shape[1])], maxiter=50 * len(over))[0]
        return f


class Cup:
    """One half as a thin shell (shell.py) with the ring's places on it: its wall's middle surface, met by rays from the
    middle of the cut, and for the half that carries it the lip on its root. ext: the product's outside; n: the way out of the
    cut into this half; at: a point on the cut in its middle; turn: unit vectors across n, one a place round; levels: heights
    over the cut that get a row of nodes of their own, the first the cut's; lip: {"line": its middle line (a point a place, on
    the cut), "width", "levels": heights into the OTHER half, "root"}. openings: shapes cut out of the wall."""

    def __init__(self, ext, n, at, turn, t: float, E: float, nu: float, levels, lip=None, openings=(), broken=()):
        from .shell import Shell
        self.n, self.t, self.turn = np.asarray(n, float), t, np.asarray(turn, float)
        self.rows, X, F, T = {}, [], [], []
        N, at = len(self.turn), np.asarray(at, float)

        def add(P):
            X.extend(P)
            return np.arange(len(X) - len(P), len(X))

        def strip(a, b, thick, skip=()):
            """Two rows of nodes joined, every other diagonal the other way."""
            j = np.arange(N)
            k = (j + 1) % N
            keep = ~np.isin(j, list(skip))
            odd = (j % 2 == 1)[:, None]
            F.extend(np.where(odd, np.c_[a[j], a[k], b[j]], np.c_[a[j], a[k], b[k]])[keep])
            F.extend(np.where(odd, np.c_[a[k], b[k], b[j]], np.c_[a[j], b[k], b[j]])[keep])
            T.extend([thick] * (2 * int(keep.sum())))
        # the wall: level rows by the cut, then rows that fan out from the cut's middle up to the top
        levels = np.unique(np.round(levels, 4))
        rows = [add(_wall(ext, at + s * self.n, self.turn, 0.5 * t)) for s in levels]
        self.rows.update({("wall", float(s)): r for s, r in zip(levels, rows)})
        P = np.array(X)[rows[-1]] - at
        first = np.arctan2(P @ self.n, np.einsum("ij,ij->i", P, self.turn))
        step = float(np.median(np.linalg.norm(np.diff(P, axis=0), axis=1)))
        far = float(np.linalg.norm(P, axis=1).max())
        fan = max(int(math.ceil(0.5 * math.pi * far / max(step, 0.03 * far))), 6)
        for q in np.linspace(0.0, 1.0, fan + 1)[1:-1]:
            a = first + q * (0.5 * math.pi - first)
            rows.append(add(_wall(ext, at, np.cos(a)[:, None] * self.turn + np.sin(a)[:, None] * self.n, 0.5 * t)))
        for a, b in zip(rows, rows[1:]):
            strip(a, b, t)
        top = add(_wall(ext, at, self.n[None], 0.5 * t))[0]
        last = rows[-1]
        F.extend(np.c_[last, np.roll(last, -1), np.full(N, top)])
        T.extend([t] * N)
        if lip:
            # the lip stands on a ring as thick as its root is deep, off the wall's row at the root's middle
            line, mid = np.asarray(lip["line"], float), float(0.5 * lip["root"])
            row = self.rows[("wall", round(mid, 4))]
            foot = add(line + mid * self.n)
            strip(row, foot, lip["root"])
            for h in lip["levels"]:
                up = add(line - h * self.n)
                strip(foot, up, lip["width"], skip=broken if h > 0 else ())
                self.rows[("lip", round(float(h), 4))] = foot = up
        X, F, T = np.array(X), np.array(F), np.array(T)
        mid = X[F].mean(1)
        out = np.zeros(len(F), bool)
        for q in openings:
            out |= np.asarray(q.sdf(mid)) < 0
        F, T = F[~out], T[~out]
        used = np.unique(F)
        new = np.full(len(X), -1)
        new[used] = np.arange(len(used))
        self.rows = {k: new[r] for k, r in self.rows.items()}
        hold = new[top] if new[top] >= 0 else 0
        # (held at one node: the pushes round a ring balance, so nothing comes into it)
        self.shell, self.E = Shell(X[used], new[F], T, E, nu, pinned=6 * hold + np.arange(6)), E

    def close(self):
        self.shell.close()

    def give(self, row, at, ways, arm: float) -> tuple:
        """Two of (places, places): how far along its own way each goes for 1 N along the way of another, and for 1 N along n
        on its bead, `arm` mm off the wall's middle. row: a key of `rows`; at: the places wanted of it."""
        k, N = self.rows[row][at], len(at)
        W, sh, j = np.asarray(ways, float), self.shell, np.arange(len(at))[:, None]
        f = np.zeros((6 * len(sh.X), 2 * N))
        f[6 * k[:, None] + np.arange(3), j] = W
        f[6 * k[:, None] + np.arange(3), N + j] = -self.n
        f[6 * k[:, None] + 3 + np.arange(3), N + j] = np.cross(-arm * W, -self.n)
        # what a load has over is taken up by the half's own mass (wallsnap.Give does the same), not by the node it is held at
        m = np.bincount(sh.F.ravel(), np.repeat(sh.A * sh.t / 3.0, 3), minlength=len(sh.X))
        d = sh.X - m @ sh.X / m.sum()
        ride = np.concatenate([np.tile(np.eye(3), (len(d), 1, 1)), np.stack([np.cross(e, d) for e in np.eye(3)], axis=2)], axis=2)
        F = f.reshape(len(d), 6, 2 * N)
        over = np.einsum("nij,nik->jk", ride, F[:, :3])
        over[3:] += F[:, 3:].sum(0)
        F[:, :3] -= m[:, None, None] * (ride @ np.linalg.solve(np.einsum("nij,n,nik->jk", ride, m, ride), over))
        self.pushed = np.asarray(sh.T @ sh._solve(np.asfortranarray(sh.T.T @ f))).reshape(len(sh.X), 6, 2 * N)
        got = np.einsum("ikj,ik->ij", self.pushed[k, :3], W)
        return got[:, :N], got[:, N:]

    def strain(self, f) -> tuple:
        """(the largest pull on a face, across the layers, which lie along the cut) under pushes f on the places, or (pushes
        across the lift, pulls along it)."""
        f = np.asarray(f, float)
        u = self.pushed[..., :f.size] @ f.ravel()
        sm, sb = self.shell.resultants(u)
        R, top, along = self.shell.R, 0.0, 0.0
        nn = np.einsum("mij,j->mi", R[:, :2], self.n)
        for s in (sm + sb, sm - sb):
            s = s.mean(1)                              # (a facet's own, a wall's thickness across: a point load's spike is no reading)
            c, r = 0.5 * (s[:, 0] + s[:, 1]), np.hypot(0.5 * (s[:, 0] - s[:, 1]), s[:, 2])
            top = max(top, float((c + r).max()))
            along = max(along, float((nn[:, 0] ** 2 * s[:, 0] + nn[:, 1] ** 2 * s[:, 1] + 2 * nn[:, 0] * nn[:, 1] * s[:, 2]).max()))
        return top / self.E, along / self.E


def _wall(ext, at, ways, deep: float) -> np.ndarray:
    """Where rays from `at` come within `deep` of the outside of `ext`."""
    at, ways = np.broadcast_arrays(np.asarray(at, float), np.asarray(ways, float))
    lo, hi = (np.asarray(q, float) for q in ext.bounds())
    far = float(np.linalg.norm(hi - lo))
    x = np.linspace(0.0, far, 80)
    d = np.asarray(ext.sdf((at[:, None] + x[:, None] * ways[:, None]).reshape(-1, 3))).reshape(len(at), -1) + deep
    if (d[:, 0] >= 0).any():
        raise ValueError("the middle of the cut is not inside the wall all round")
    k = np.argmax(d >= 0, axis=1)
    a, b = x[k - 1], x[k]
    for _ in range(30):
        m = 0.5 * (a + b)
        inside = np.asarray(ext.sdf(at + m[:, None] * ways)) + deep < 0
        a, b = np.where(inside, m, a), np.where(inside, b, m)
    return at + 0.5 * (a + b)[:, None] * ways


class Pair:
    """The two halves round the ring. outer, inner: the `Cup` with the wall bead and the one with the lip; rows: their rows at
    the beads' crests; at: which places round carry beads; ways: outward normals of the lip there; step: mm between places; arms:
    mm from each one's middle to where the beads meet."""

    def __init__(self, outer: Cup, inner: Cup, rows, at, ways, step: float, arms):
        self.outer, self.inner, self.U = outer, inner, np.asarray(ways, float)
        k = inner.rows[rows[1]][at]
        self.P = inner.shell.X[k]
        # (a shell is not squashed where it is pushed: what a line load presses into a wall about as thick as the load is from its
        # far face, 1.5 q / E a side by Boussinesq's half plane. Small, and it is what keeps next-door places from taking turns)
        squash = np.eye(len(at)) * 1.5 * (1.0 / outer.E + 1.0 / inner.E) / step
        (a, tip), (b, tap) = outer.give(rows[0], at, self.U, arms[0]), inner.give(rows[1], at, -self.U, arms[1])
        self.seat = Seat(a + b + squash, self.U, tip + tap)

    def strain(self, f) -> dict:
        return {"outer": self.outer.strain(f), "inner": self.inner.strain(f)}


def ride(pair: Pair, P: dict, more: float, n, at=None, opening: bool = False, mu: float | None = None, steps: int = 40,
         sides: int = 8, full=None) -> dict:
    """The beads carried over each other, `more` mm a side tighter than drawn. n: the lift. at: where the pull acts (the
    lighter half's centre of mass); by default a hand's, at the edge. full: how much of their height the beads have at each of
    the pair's places (all of it): they run out to nothing at the ends of a stretch.

    {"even": N all round at once, "side": N when it goes over from one side, hinged on the other, the easiest way round,
    "f": (N across the lift, N along it, positive where it pulls the halves apart) at each one's hardest moment, "met": which
    places push then, from whichever side it goes}."""
    mu = (FRICTION_MIN if opening else FRICTION) if mu is None else mu
    lift, over, slope = _ramps(P, more)
    sg = 1.0 if opening else -1.0

    low = 0.0 if full is None else (1.0 - np.asarray(full, float)) * (P["height"] + P["gap"] - P["rest"])

    def force(x, lever, tip=True):
        # (where there is no bead, or not yet, the halves are clear of each other by so much: a ring that goes oval may close that)
        o = np.maximum(np.interp(x, lift, over) - low, more - P["gap"])
        ax = _axial(sg * np.interp(x, lift, slope), mu)
        f = pair.seat(o, sg * ax if tip else None)
        return float(np.sum(f * ax * lever)), np.stack([f, sg * ax * f])

    def hardest(x_of, lever, grid):
        # every third step, then each one round the hardest of those
        rows = {k: force(x_of(grid[k]), lever, False) for k in range(0, len(grid), 3)}
        top = max(rows, key=lambda k: rows[k][0])
        rows = {k: force(x_of(grid[k]), lever) for k in range(max(top - 2, 0), min(top + 3, len(grid)))}
        top = max(rows, key=lambda k: rows[k][0])
        return max(rows[top][0], 0.0), rows[top][1]
    N = len(pair.P)
    on = np.linspace(0.0, lift[-1], steps)
    even = hardest(lambda g: np.full(N, g), np.ones(N), on)
    n = np.asarray(n, float)
    e1 = np.cross(n, np.eye(3)[int(np.argmin(np.abs(n)))])
    e1 /= np.linalg.norm(e1)
    e2, side, met = np.cross(n, e1), None, even[1][0] > 0.02 * even[1][0].max()
    for a in np.arange(sides) * 2.0 * math.pi / sides:
        q = pair.P @ (math.cos(a) * e1 + math.sin(a) * e2)
        arm = (q - q.min()) / np.ptp(q)
        hold = 1.0 if at is None else max((float(np.asarray(at, float) @ (math.cos(a) * e1 + math.sin(a) * e2)) - q.min()) / np.ptp(q), 0.05)
        # hinged on the near edge, the far one comes past all of its ramp
        got = hardest(lambda g, arm=arm: g * arm, arm, np.linspace(0.0, 1.6 * lift[-1], int(1.6 * steps)))
        got = (got[0] / hold, got[1])
        met = met | (got[1][0] > 0.02 * got[1][0].max())
        if side is None or got[0] < side[0]:
            side = got
    return {"even": even[0], "side": side[0], "f": {"even": even[1], "side": side[1]}, "met": met}


# ---------------------------------------------------------------------------
# sizing one on a product


class Line:
    """The seam's inner line, which the ring follows: the narrowest the wall stands over the heights the lip reaches, as rays
    from the middle of the cut meet it. W: points on the cut; m: inward there; s: mm along; bulge: (heights, how much farther
    out the wall stands there, the least of it round the seam)."""

    def __init__(self, ext, cut, t: float, tall: float, step: float = 0.15):
        self.ext, self.cut, self.t, self.n = ext, cut, t, np.asarray(cut.n, float)
        (u0, u1), (v0, v1), _ = cut.footprint(ext, 0.0)
        self.at = cut.point(0.5 * (u0 + u1), 0.5 * (v0 + v1))
        self.zs = np.linspace(0.0, tall, 15)
        a = np.linspace(0.0, 2.0 * math.pi, 361)
        W = self._rays(a[:-1])
        W = np.vstack([W, W[:1]])
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(W, axis=0), axis=1))]
        self.total = float(s[-1])
        # the places the solve has: three to the length a wall's give dies out over (72 round a 25 mm case: 48 to 240 read within 3%)
        self.places = 24 * min(max(int(math.ceil(self.total / (0.35 * math.sqrt(self.total / (2.0 * math.pi) * t)) / 24)), 2), 6)
        self.count = self.places * max(int(math.ceil(self.total / step / self.places)), 1)
        self.a = np.interp(np.linspace(0.0, s[-1], self.count, endpoint=False), s, a)
        self.W, out = self._rays(self.a, True)
        along = np.roll(self.W, -1, axis=0) - np.roll(self.W, 1, axis=0)
        self.m = np.cross(self.n, along / np.linalg.norm(along, axis=1, keepdims=True))
        self.turn = self._way(self.a)
        if float((self.m * self.turn).sum(1).mean()) > 0:
            self.m = -self.m
        self.bulge = self.zs, (out * np.abs((self.m * self.turn).sum(1))).min(axis=1)

    def _way(self, a):
        return np.cos(a)[:, None] * self.cut.e1 + np.sin(a)[:, None] * self.cut.e2

    def _rays(self, a, out: bool = False):
        w = self._way(a)
        r = np.array([np.linalg.norm(_wall(self.ext, self.at + z * self.n, w, self.t) - self.at - z * self.n, axis=1) for z in self.zs])
        W = self.at + r.min(0)[:, None] * w
        return (W, r - r.min(0)) if out else W

    def off(self, x, z=0.0):
        """Points `x` mm inward of the line at the height z."""
        return self.W + np.multiply.outer(np.broadcast_to(x, len(self.W)), np.ones(3)) * self.m + z * self.n

    def folds(self, x) -> bool:
        """Whether the line comes back on itself `x` mm further in: a corner sharper than that."""
        q = self.off(x)
        d, e = np.roll(q, -1, axis=0) - q, np.roll(self.W, -1, axis=0) - self.W
        return bool((np.einsum("ij,ij->i", d, e) <= 0).any())


def _clear(line: Line, P: dict, w: float, comps, holes, margin: float, passing: float) -> tuple:
    """(which of the line's points have room for the lip and its beads, {part: (mm it is short of room at the worst, over what share of the ring)}): each part
    `margin` from the lip as it stands and `passing` as it goes in past it. One with "room" is the clearance itself."""
    n, low, ok, short = line.n, line.ext.bounds(), np.ones(line.count, bool), {}
    run = np.arange(1.0, float(np.ptp(np.array(low) @ np.abs(n))), 1.0)
    z = np.linspace(0.0, P["top"], 7)
    lip = np.stack([line.off(P["gap"] + q * w, h) for q in (0.0, 0.5, 1.0) for h in z], axis=1)
    bead = np.stack([line.off(P["gap"] - P["rest"], h) for h in np.linspace(0.0, P["wall"][2][1], 4)], axis=1)
    for c in comps:
        sh = c["shape"]
        still, past = (-0.1, -0.1) if c.get("room") else (margin, passing)      # (nor is the lip cut by less, drawn on a 0.15 mm grid)
        d = np.asarray(sh.sdf(lip.reshape(-1, 3))).reshape(line.count, -1).min(1) - still
        for pts, way in ((lip, -1.0), (bead, 1.0)):
            for r in run:
                d = np.minimum(d, np.asarray(sh.sdf((pts + way * r * n).reshape(-1, 3))).reshape(line.count, -1).min(1) - past)
        ok &= d >= 0
        if (d < 0).any():
            now = round(float(-d.min()), 2), round(float((d < 0).mean()), 2)
            short[str(c.get("id"))] = max(now, short.get(str(c.get("id")), now), key=lambda q: q[1])
    wall = np.stack([line.off(-0.5 * line.t, h) for h in np.linspace(0.0, P["top"], 5)], axis=1).reshape(-1, 3)
    for q in holes:
        ok &= (np.asarray(q.sdf(wall)).reshape(line.count, -1) > 0.5).all(1)
    return ok, short


def _runs(ok, ds: float, least: float):
    """The stretches of a ring that are free, without those shorter than `least` mm."""
    if ok.all() or not ok.any():
        return ok.copy()
    k = int(np.flatnonzero(~ok)[0])
    q = np.roll(ok, -k)
    edge = np.flatnonzero(np.diff(np.r_[False, q, False].astype(int)))
    out = np.zeros(len(q), bool)
    for a, b in zip(edge[::2], edge[1::2]):
        out[a:b] = (b - a) * ds >= least
    return np.roll(out, k)


def _levels(first, to: float, step: float):
    """Rows of nodes at the heights `first` and on to `to`."""
    last = max(first)
    return np.r_[0.0, first, np.linspace(last, max(to, last + 0.5), max(int((to - last) / step), 1) + 1)]


def _pair(line: Line, P: dict, w: float, root: float, on, E: float, nu: float, depth, holes) -> tuple:
    """(Pair, which of the line's points its places are, which of those carry beads). on: the line's points with a lip."""
    N = line.places
    k = np.arange(N) * (line.count // N)
    there = on[k]
    row = float(round(P["crest"]["wall"], 4)), float(round(P["crest"]["lip"], 4))
    step = line.total / N
    outer = Cup(line.ext, line.n, line.at, line.turn[k], line.t, E, nu, _levels([row[0]], min(3.0 * step, 0.6 * depth[1]), step), openings=holes)
    inner = Cup(line.ext, -line.n, line.at, line.turn[k], line.t, E, nu, _levels([0.5 * root], min(3.0 * step, 0.6 * depth[0]), step),
                lip={"line": line.off(P["gap"] + 0.5 * w)[k], "width": w, "root": root, "levels": [0.0, 0.5 * row[1], row[1], P["top"]]},
                openings=holes, broken=np.flatnonzero(~there | ~np.roll(there, -1)))
    at = np.flatnonzero(there)
    return Pair(outer, inner, (("wall", row[0]), ("lip", row[1])), at, -line.m[k][at], step,
                (0.5 * (line.t + P["gap"]), 0.5 * (w + P["gap"]))), k, at


def size(ext, cut, t: float, comps, study: dict, seam: dict, *, clearance: float, bias: float, face: float, worst: bool, width: float,
         margin: float, passing: float, E: float, nu: float, allow: float, across: float, holes=(), lead=None, ret=None, root: float = 1.5,
         push: float = HAND_PUSH) -> dict:
    """The ring that holds `seam` and closes by hand, or why there is none.

    clearance: the lip's gap as drawn; bias: what a gap drawn closes by as made; face: +- mm of each face; worst: both faces at
    their limits at once, not their root sum square. width: the lip's; margin, passing: mm from a part at rest and going past;
    allow, across: the strain allowed in the layers and across them; holes: openings in the wall; push: N a hand gives.

    The overlap is the least that holds the seam's pull with the goal on the loosest pair, from whichever side it goes first.
    That sets the tightest pair's, and so its push and strain. Gentler leads come next, steeper backs, then a bead in
    stretches, which lets the wall go out of round."""
    if not cut.planar:
        return {"why": "the cut is not flat"}
    goal = float((study.get("goal") or {}).get("safetyFactor") or 2.0)
    need, band = goal * float(seam["force"]), (2.0 if worst else math.sqrt(2.0)) * face
    from .capture import _exact
    from .shells import _depths
    depth = _depths(ext, cut)
    _exact(getattr(ext, "ext", ext), t + clearance + width + 0.5)           # (read off a grid the wall is 0.02 to 0.05 mm out, and a board may be nearer than that)
    try:
        line = Line(ext, cut, t, 3.5 if depth[1] > 5.0 else max(depth[1] - t - 1.0, 1.0))
    except ValueError as e:
        return {"why": str(e)}
    line.most = depth[1] - t - clearance - 0.05        # how tall the lip may be: as clear of the lid's roof as of its wall, plainly cut flat
    if line.folds(clearance + 0.5 + width):
        return {"why": f"the seam has a corner sharper than {clearance + 0.5 + width:.1f} mm inside: a ring there neither stretches nor bends"}
    out, n, ds = {"tried": []}, line.n, line.total / line.count
    loose = 0.06                                       # as made, a first guess: it is what the loosest pair overlaps
    got = None
    for a, b in ((x, y) for y in ([ret] if ret else (45.0, 60.0)) for x in ([lead] if lead else (30.0, 25.0, 20.0))):
        P = _drawn(line, clearance, bias, band, loose, 0.0, a, b)          # (as narrow as it can be: `_settle` makes it roomier)
        if P["top"] > line.most:
            out["tried"].append(f"lead {a:g}, back {b:g}: the lip would be {P['top']:.1f} mm tall, the lid is {depth[1] - t:.1f} deep inside")
            continue
        ok, short = _clear(line, P, width, comps, holes, margin, passing)
        on = _runs(ok, ds, 3.0)
        if on.mean() < 0.5:
            who = max(short, key=lambda q: short[q][1]) if short else "an opening"
            return {**out, "why": f"room for the ring on {100 * on.mean():.0f}% of the seam: {who} is {short.get(who, (0, 0))[0]:.2f} mm short of the "
                                  f"{P['gap'] + width + passing:.2f} mm it needs beside the wall", "short": short}
        try:
            pair, k, at = _pair(line, P, width, root, on, E, nu, depth, holes)
        except ValueError as e:
            return {**out, "why": str(e)}
        try:
            for arcs in _ARCS:
                full = _full(arcs, on, ds)[k][at]
                if (full > 0.9).sum() < 3:
                    continue

                def holds(e):
                    r = ride(pair, P, e - P["undercut"], n, seam["at"], opening=True, full=full)   # noqa: B023
                    return min(r["even"], r["side"])
                # (drawn, the beads overlap by what the two faces may miss: a process said to close its gaps may not have, and the bias is holes' own)
                lo, hi = bias + 0.005, 0.5 + bias
                if holds(hi) < need:
                    out["tried"].append(f"lead {a:g}, back {b:g}, {_said(arcs)}: {hi:g} mm a side holds {holds(hi):.0f} N of {need:.0f}")
                    continue
                hi = lo if holds(lo) >= need else hi
                for _ in range(6 if hi > lo else 0):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if holds(mid) < need else (lo, mid)
                tight = ride(pair, P, hi + 2.0 * band - P["undercut"], n, full=full)
                e = _worst(pair.strain(f) for f in tight["f"].values())
                by = min(tight["even"], tight["side"])
                row = {"lead": a, "ret": b, "arcs": arcs, "loose": hi, "push": by, "strain": e[0], "across": e[1]}
                row["over"] = max(by / push, e[0] / allow, e[1] / across)
                out["tried"].append(f"lead {a:g}, back {b:g}, {_said(arcs)}: {hi:.2f} to {hi + 2 * band:.2f} mm a side, {by:.0f} N to close, "
                                    f"{100 * e[0]:.1f}% strain")
                if got is None or row["over"] < got["over"]:
                    got = row
                if row["over"] <= 1.0:
                    break
        finally:
            pair.outer.close()
            pair.inner.close()
        if got and (got["over"] <= 1.0 or got["over"] > 1.25):
            break                                      # (another slope moves the push and the strain by a tenth at most)
    if got is None:
        return {**out, "why": "; ".join(out["tried"][-2:])}
    if got["over"] > 1.0:
        say = (f"the tightest pair takes {got['push']:.0f} N to close, a hand gives {push:g}" if got["push"] > push else
               f"the tightest pair strains {100 * max(got['strain'], got['across']):.1f}% of {100 * allow:.1f}% allowed in the layers, "
               f"{100 * across:.1f}% across them")
        return {**out, "why": say + f" (each face is made to +-{face:.2f} mm)", "closest": got}
    return {**out, **_settle(line, got, clearance, bias, band, face, width, comps, holes, margin, passing, root, E, nu, allow, across, seam, goal,
                             push, depth, ds)}


_ARCS = (None, (4, 0.6), (3, 0.5), (2, 0.5), (3, 0.3), (2, 0.3))      # the bead whole, or so many stretches over that share of the ring


def _said(arcs) -> str:
    return "all round" if arcs is None else f"{arcs[0]} stretches over {100 * arcs[1]:.0f}% of the ring"


RUN_OUT = 3.0           # mm over which a bead's end runs down to nothing, its slope and its curvature with it: cut square, the end took all the load


def _full(arcs, on, ds: float):
    """How much of its height the bead has at each point of the line: 1, less towards the ends of its stretches, 0 where the
    lip is broken. on: the points with a lip, ds mm apart."""
    there = on.copy()
    if arcs is not None:
        q = np.abs((np.arange(len(on)) / len(on) * arcs[0] + 0.5) % 1.0 - 0.5)
        there &= q <= 0.5 * arcs[1] + 1e-9
    if there.all() or not there.any():
        return there.astype(float)
    k = int(np.flatnonzero(~there)[0])
    q, N = np.roll(there, -k), len(there)
    i = np.arange(N)
    last = np.maximum.accumulate(np.where(~q, i, 0))
    nxt = np.minimum.accumulate(np.where(~q, i, N)[::-1])[::-1]
    x = np.clip(np.minimum(i - last, nxt - i) * ds / RUN_OUT, 0.0, 1.0)
    return np.roll(x ** 3 * (x * (6.0 * x - 15.0) + 10.0), k)


def _worst(rows) -> tuple:
    rows = [q for r in rows for q in r.values()]
    return max(q[0] for q in rows), max(q[1] for q in rows)


def _drawn(line: Line, c: float, bias: float, band: float, loose: float, free: float, lead: float, ret: float) -> dict:
    """The profile whose loosest pair overlaps `loose` mm, its crests `free` mm off the faces they rest at, as made. Where the
    wall leans out by more than that asks, the crests stand that much freer."""
    e, rest = loose + band - bias, free + bias
    gap = c
    for _ in range(20):
        P = profile(gap, rest, lead, ret, bulge=line.bulge)
        off = e - P["undercut"]                        # (short of it by this: first from the crests' room, then from a wider gap)
        give = max(-0.5 * off, free + bias - rest) if gap < c + 1e-9 else 0.0
        rest += give
        gap = max(gap + off + 2.0 * give, c)
    return P


def _settle(line, got, c, bias, band, face, w, comps, holes, margin, passing, root, E, nu, allow, across, seam, goal, push, depth, ds) -> dict:
    """The ring `size` chose, its crests as free of the faces they rest at as the parts beside it let them be, read again as it
    is drawn: what the loosest pair holds, what the tightest takes and strains."""
    best, most = None, 0.0
    for free in (band, 0.5 * band, 0.0):               # clear at rest on every pair but one in six or so, or as the room allows
        P, now = _drawn(line, c, bias, band, got["loose"], free, got["lead"], got["ret"]), got
        if P["top"] > line.most:
            continue                                   # (taller than the lid is deep: nearer crests are shorter)
        ok, short = _clear(line, P, w, comps, holes, margin, passing)
        on = _runs(ok, ds, 3.0)
        if best is not None and on.mean() < most + 0.02:
            continue
        for _ in range(6):
            r = _read(line, now, P, on, short, w, root, bias, face, band, holes, depth, E, nu, goal, seam, allow, across, push)
            if "why" in r or r["row"]["safetyFactor"] >= goal or not r["row"]["safetyFactor"] > 0:
                break
            # (sized on the narrowest gap: what a wider one or a lip broken elsewhere took is made up by a little more overlap,
            # which counts more than in step)
            now = {**now, "loose": now["loose"] * min(max((goal / r["row"]["safetyFactor"]) ** 0.5, 1.03), 1.3)}
            P = _drawn(line, c, bias, band, now["loose"], max(P["rest"] - bias - 0.01, 0.0), now["lead"], now["ret"])
            if P["top"] > line.most:
                break
        if best is None or (r.get("row", {}).get("ok") and not (best.get("row", {}).get("ok") and on.mean() < most + 0.1)):
            best, most = r, on.mean()
        if best.get("row", {}).get("ok") and on.all():
            break
        if not best.get("row", {}).get("ok"):
            most = 0.0
    return best or {"why": f"the lid is {depth[1] - line.t:.1f} mm deep inside, and the lip of a ring that holds is {P['top']:.1f} mm tall"}


def _read(line, got, P, on, short, w, root, bias, face, band, holes, depth, E, nu, goal, seam, allow, across, push) -> dict:
    R = {"profile": P, "on": on, "arcs": got["arcs"], "line": line, "width": w, "root": root, "short": short, "bias": bias, "face": face,
         "holes": holes, "depth": depth, "E": E, "nu": nu, "band": band, "goal": goal, "seam": seam, "allow": allow, "across": across,
         "push": push, "tall": min(P["top"] + 0.12, line.most)}
    return read(R)


def read(R: dict, on=None) -> dict:
    """The ring as it stands: {"ring": R, "row": the seam's, "summary": for split.snaps} or {"why"}. on: which of the line's
    points still have their lip (something else may have cut it)."""
    line, P, n = R["line"], R["profile"], R["line"].n
    on = R["on"] if on is None else R["on"] & np.asarray(on, bool)
    try:
        pair, k, at = _pair(line, P, R["width"], R["root"], on, R["E"], R["nu"], R["depth"], R["holes"])
    except ValueError as e:
        return {"why": str(e)}
    full = _full(R["arcs"], on, line.total / line.count)
    there = full[k][at]
    seam, goal = R["seam"], R["goal"]

    def both(more, opening=False, com=None):
        r = ride(pair, P, more, n, com, opening=opening, full=there)
        return min(r["even"], r["side"]), r
    made, worst = P["undercut"] + R["bias"], 2.0 * R["face"]
    try:
        hold, pulled = both(R["bias"] - R["band"], True, seam["at"])
        shut, pressed = both(R["bias"] + R["band"])
        e = _worst(pair.strain(f) for f in pressed["f"].values())
        ends = {"holds": round(float(both(R["bias"] - worst, True, seam["at"])[0]), 1), "push": round(float(both(R["bias"] + worst)[0]), 1)}
        usual = both(R["bias"])[0]
        opens = [both(R["bias"] + q * R["band"], True)[0] for q in (-1.0, 0.0, 1.0)]
        # tight crests hold the ring open at rest
        rest = P["rest"] - R["bias"] - R["band"]
        kept = max(pair.strain(pair.seat(np.maximum(-rest - (1.0 - there) * P["height"], -P["gap"])))["outer"]) if rest < 0 else 0.0
    finally:
        pair.outer.close()
        pair.inner.close()
    # what the finished halves are read again at (`check_delivered`): a third of a whole ring's places will do, each as wide as
    # three; of a ring in stretches those that push and their neighbours, for the ends of a stretch carry it nearly all
    if there.all():
        pick, span = np.arange(0, len(at), 3), 3.0
    else:
        met = np.zeros(line.places, bool)
        met[at] = pulled["met"] | pressed["met"]
        pick, span = np.flatnonzero((met | np.roll(met, 1) | np.roll(met, -1))[at]), 1.0
    q = k[at][pick]
    wall, lip = line.off((P["gap"] - P["rest"]) * full, P["crest"]["wall"]), line.off(P["gap"] - P["height"] * full, P["crest"]["lip"])
    places = [{"wall": np.round(wall[i], 3).tolist(), "lip": np.round(lip[i], 3).tolist(),
               "way": np.round(-line.m[i], 4).tolist(), "full": round(float(full[i]), 3)} for i in q]
    sf = hold / max(float(seam["force"]), 1e-9)
    ok = sf >= 0.995 * goal and shut <= 1.01 * R["push"] and e[0] <= 1.005 * R["allow"] and e[1] <= 1.005 * R["across"]
    row = {"force": seam["force"], "at": seam["at"], "basis": seam["basis"], "joints": 1, "target": goal, "most": seam["force"], "opensAt": round(float(hold), 1),
           "safetyFactor": round(float(min(sf, 999.0)), 2), "ok": bool(ok)}
    if not ok:
        row["why"] = (f"the ring lets go at {hold:.0f} N and a drop pulls with {seam['force']:.0f} N (safety {sf:.2f}, {goal:g} asked)" if sf < 0.995 * goal
                      else f"the ring takes {shut:.0f} N to close" if shut > R["push"] else f"the ring strains {100 * e[0]:.1f}%")
    share = float(full.mean())
    return {"ring": {**R, "on": on, "full": full}, "row": row, "summary": {
        "form": "ring", "count": 1, "hookOn": "base", "beads": _said(R["arcs"]), "share": round(share, 2), "width": round(R["width"], 2), "height": round(P["top"], 2),
        "gap": round(P["gap"], 3), "undercut": round(P["undercut"], 3), "undercutMade": [round(made - R["band"], 3), round(made, 3), round(made + R["band"], 3)],
        "leadAngle": P["lead"], "returnAngle": P["return"], "deflection": round(made + R["band"], 3), "deflectionWorst": round(made + worst, 3),
        "strainWorst": round(e[0] * (made + worst) / (made + R["band"]), 5),
        "strain": round(e[0], 5), "strainAcross": round(e[1], 5), "allowable": R["allow"], "allowableAcross": R["across"], "acrossLayers": False, "ok": bool(ok),
        "push": round(shut, 1), "pushUsual": round(usual, 1), "pushEven": round(pressed["even"], 1), "pushAllowed": R["push"],
        "pull": round(opens[1], 1), "pullRange": [round(opens[0], 1), round(opens[2], 1)], "letsGoAt": round(float(hold), 1), "letsGoEvenly": round(pulled["even"], 1),
        "ring": {"profile": P, "places": places, "step": round(span * line.total / line.places, 4), "n": n.tolist(), "com": [float(v) for v in seam["at"]], "wall": line.t,
                 "E": R["E"], "nu": R["nu"], "bias": R["bias"], "band": R["band"]},
        "atWorst": ends, "strainAtRest": round(kept, 5),
        "holds": f"the lid comes off at {hold:.0f} N at its middle on the loosest pair, {opens[1]:.0f} N at its edge on a usual one"}}


# ---------------------------------------------------------------------------
# drawing it


def _bead(line: Line, outline, full, runs: bool) -> object:
    """A bead as a closed solid, swept along the line itself: its outline at every point, `outline(height share) -> (points,
    K, 3)`; full: how much of its height it has at each. No grid is laid over it, so its crest and slopes are as true as the
    seam's own line."""
    import manifold3d as m3
    Q = outline(full)                                  # (M, K, 3)
    M, K = Q.shape[:2]
    stretches = [np.arange(M)]
    if runs:
        k = int(np.flatnonzero(full <= 0)[0])
        i = np.roll(np.arange(M), -k)
        q = full[i] > 0
        edge = np.flatnonzero(np.diff(np.r_[False, q, False].astype(int)))
        stretches = [i[max(a - 1, 0):b + 1] for a, b in zip(edge[::2], edge[1::2])]
    solids = []
    for j in stretches:
        V, L = Q[j].reshape(-1, 3), len(j)
        a = np.arange(L if not runs else L - 1)
        b = (a + 1) % L
        F = []
        for k in range(K):
            h = (k + 1) % K
            F += [np.c_[a * K + k, b * K + k, b * K + h], np.c_[a * K + k, b * K + h, a * K + h]]
        if runs:
            fan = np.c_[np.zeros(K - 2, int), np.arange(1, K - 1), np.arange(2, K)]
            F += [fan, fan[:, ::-1] + (L - 1) * K]
        F = np.vstack(F)
        if np.einsum("ij,ij->", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])) < 0:
            F = F[:, ::-1]
        m = m3.Manifold(m3.Mesh(V.astype(np.float32), F.astype(np.uint32)))
        if m.status() != m3.Error.NoError or m.volume() <= 0:
            raise ValueError(f"the ring's bead does not close ({m.status()})")
        solids.append(m)
    return m3.Manifold.batch_boolean(solids, m3.OpType.Add)


def draw(R: dict, lip, room) -> dict:
    """{"hook": the lip's bead, "ledge": the wall's, "lip": the lip with its bead, "room": the room the cover keeps, less the
    wall's bead}, as manifolds. lip, room: the plain lip and its room as shells.py draws them, `gap` off the wall."""
    line, P, full = R["line"], R["profile"], R["full"]
    runs = not (full > 0).all()
    gap, sunk = P["gap"], 0.35 * R["width"]

    def sweep(x, z):
        """(M, K, 3): points `x` outward of the lip's face at the heights z."""
        return line.W[:, None] + (gap - x)[:, :, None] * line.m[:, None] + z[:, :, None] * line.n

    def hook(f):
        a, z = np.array(P["lip"]).T
        x = np.r_[-sunk, a, -sunk]
        zz = np.r_[z[0], z, z[-1]]
        # (an end runs down into the lip's face, a hair under it at the last)
        X = np.where(x > -sunk, x * f[:, None] - 0.02 * (1.0 - f[:, None]), x)
        return sweep(X, np.broadcast_to(zz, X.shape))

    def ledge(f):
        pts = np.array(P["wall"])
        low, top = pts[1, 1], pts[2, 1]
        # its back runs out to the wall wherever that stands
        z = np.r_[0.0, low, top, pts[3, 1]]
        x = np.r_[gap, P["rest"], P["rest"], pts[3, 0]]
        X = np.broadcast_to(x, (len(f), 4)).copy()
        X[:, 1:3] = gap + 0.02 - (gap + 0.02 - P["rest"]) * f[:, None]
        # its outer side lies in the wall, 0.3 mm deep (the lip's root does the same)
        zo = np.r_[pts[3, 1], 0.5 * pts[3, 1], 0.0]
        out = np.array([[(w_ - p) @ m for w_, p, m in zip(_wall(line.ext, line.off(gap, h), -line.m, line.t - 0.3), line.off(gap, h), -line.m)]
                        for h in zo]).T + 0.0
        X[:, 3] = np.minimum(X[:, 3], out[:, 0] - 0.02)
        return sweep(np.c_[X, out], np.broadcast_to(np.r_[z, zo], (len(f), 7)))
    a, b = _bead(line, hook, full, runs), _bead(line, ledge, full, runs)
    # (a hair over the cut, where the lip widens into the base's wall)
    a, b = a ^ _slab(line, 0.0, R["tall"]), b ^ _slab(line, 0.02, 50.0)
    return {"hook": a, "ledge": b, "lip": lip + a, "room": room - b}


def _slab(line, lo: float, hi: float):
    """Everything between two heights over the cut."""
    import manifold3d as m3
    far, c = 1e3, line.cut
    o = line.at + lo * line.n
    return m3.Manifold.cube((far, far, hi - lo)).translate((-0.5 * far, -0.5 * far, 0.0)).transform(np.column_stack([c.e1, c.e2 if
        float(np.cross(c.e1, c.e2) @ line.n) > 0 else -c.e2, line.n, o]))


def standing(R: dict, lip) -> np.ndarray:
    """Which of the line's points still have the lip behind the bead: read on the lip as it is in the end (trimesh), after
    ribs and stops have cut their way through it."""
    line, P = R["line"], R["profile"]
    return np.asarray(lip.contains(line.off(P["gap"] + 0.5 * R["width"], 0.6 * P["top"])), bool)


def for_split(ext, cut, t: float, comps, study: dict, seam: dict, split: dict, openings, *, clearance: float, target: float, bias: float, face: float,
              worst: bool, widths, margin: float, process, build) -> dict:
    """`size` from what shells.apply_split has in hand. widths: the lip's, the one wanted first."""
    from .joints import _material
    from .shells import snap_allowable
    mat = study.get("material", "pa12")
    own, lip = (split.get(k) if isinstance(split.get(k), dict) else {} for k in ("snaps", "lip"))
    again = bool(own.get("repeated", False))
    lying = build is not None and abs(float(np.asarray(build, float) @ cut.n)) < 0.7
    a, b = (snap_allowable(mat, process, across_layers=q, repeated=again) for q in (False, True))
    nu = float(getattr(_material(mat[0] if isinstance(mat, list) else mat), "nu", 0.35) or 0.35)
    got = None
    for w in [float(lip["width"])] if lip.get("width") else dict.fromkeys(widths):
        now = size(ext, cut, t, comps, study, seam, clearance=clearance, bias=bias, face=face, worst=worst, width=w,
                   margin=margin if split.get("margin") is not None else min(margin, target), passing=0.5 * target, E=a["E"], nu=nu,
                   # (stretched along the seam, which crosses the layers of a half built on its side)
                   allow=(b if lying else a)["strain"], across=(a if lying else b)["strain"], holes=[q for _id, q in openings],
                   lead=own.get("leadAngle"), ret=own.get("returnAngle"), root=float(lip.get("root", 1.5)), push=float(own.get("push") or HAND_PUSH))
        if got is None or now.get("row", {}).get("ok"):
            got = now
        if got.get("row", {}).get("ok"):
            break
    if "summary" in got:
        got["summary"]["allowableBasis"] = a["basis"]
        got["ring"]["basis"] = a["basis"]
    return got


def drawn(R: dict, out_dir: str) -> dict:
    """The ring on the lip that is left in <out_dir>/cad/lip.stl once ribs and stops have had their way through it: read there,
    made up for with a little more overlap where it has to be, and written: ring-hook.stl (the lip's bead, and into lip.stl),
    ring-ledge.stl (the wall's, and out of lip-room.stl)."""
    import os

    import trimesh

    from .shapes import manifold_from_trimesh, trimesh_from_manifold
    from .shells import _write_closed
    cad = os.path.join(out_dir, "cad")
    lip, room = (trimesh.load(os.path.join(cad, f"{k}.stl"), force="mesh") for k in ("lip", "lip-room"))
    there, got = standing(R, lip) & R["on"], None
    there = _runs(there, R["line"].total / R["line"].count, 3.0)
    P, lead, ret = R["profile"], R["profile"]["lead"], R["profile"]["return"]
    for more in np.arange(0.0, 0.05, 0.01):
        rest = P["rest"] - 0.5 * more
        if more and rest < R["bias"]:
            break
        Q = profile(P["gap"], rest, lead, ret, P["land"], P["play"], R["line"].bulge)
        if more and Q["top"] > R["tall"] + 1e-6:
            break
        now = read({**R, "profile": Q}, there)
        if "why" in now:
            return now
        if got is None or now["row"]["safetyFactor"] > got["row"]["safetyFactor"]:
            got = now
        if now["row"]["safetyFactor"] >= got["row"]["target"]:
            break
    got["summary"]["allowableBasis"] = R.get("basis", "")
    if "why" in got["row"] and there.mean() < R["on"].mean() - 0.02:
        got["row"]["why"] += (f": it was sized on a lip round {100 * R['on'].mean():.0f}% of the seam, and ribs and stops leave "
                              f"{100 * there.mean():.0f}% of it standing")
    d = draw(got["ring"], manifold_from_trimesh(lip), manifold_from_trimesh(room))
    for k, what in (("hook", "the ring's bead on the lip"), ("ledge", "the ring's bead on the wall"), ("lip", "the lip"), ("room", "the room the cover keeps round the lip")):
        _write_closed(trimesh_from_manifold(d[k]), os.path.join(cad, {"lip": "lip.stl", "room": "lip-room.stl"}.get(k, f"ring-{k}.stl")), what)
    return got


def check_delivered(base_mesh, cover_mesh, snaps: dict, seam: dict) -> dict:
    """The ring read again on the finished halves, whose ribs stiffen them: both solved on tetrahedra (wallsnap.Give) at the
    places `read` picked. snaps, seam: enclosure.json's split.snaps and split.seam."""
    from .closing import _ridden
    from .shapes import manifold_from_trimesh
    from .wallsnap import Give
    g, halves = snaps["ring"], []
    n, P, step = np.asarray(g["n"], float), g["profile"], g["step"]
    places = g["places"]                               # (some with no bead: a ring that goes oval may touch there)
    ways, full = np.array([q["way"] for q in places]), np.array([q["full"] for q in places])
    try:
        for mesh, key, sg in ((cover_mesh, "wall", -1.0), (base_mesh, "lip", 1.0)):
            h = Give(manifold_from_trimesh(mesh), n, g["wall"], g["E"], g["nu"])
            halves.append(h)
            h.ring = h.spread([(np.array(q[key]), sg * np.array(q["way"]), step, P["land"]) for q in places])
            if h.ring is None:
                return {"ok": False, "why": f"a place of the ring is not on the finished {'cover' if key == 'wall' else 'base'}"}

        # (by the swap of loads and moves: what 1 N along the lift on j opens i by is what 1 N across at i moves j along it)
        tips = sum(np.array([[float((u[k] @ d).mean()) for k in h.patches] for u in h.opened]) for h, d in zip(halves, (-n, n)))

        class _P:
            P = np.array([q["lip"] for q in places])
            seat = Seat(halves[0].ring + halves[1].ring, ways, tips)

        def strained(h, d, rows):
            """What h strains at each of `rows`, (N across, N along) at the places."""
            loads = np.zeros((len(rows), *h.nodes.shape))
            for load, f in zip(loads, rows):
                for k, q in zip(h.patches, f[1]):
                    load[k] += q * d / len(k)
            own, pulled = h.opened, h._solve(loads)
            try:
                for f, u in zip(rows, pulled):
                    h.opened = [*own, u]
                    yield _ridden(h, np.r_[f[0], 1.0])
            finally:
                h.opened = own
        both = lambda r: min(r["even"], r["side"])
        hold = both(ride(_P, P, g["bias"] - g["band"], n, g["com"], opening=True, full=full))
        r = ride(_P, P, g["bias"] + g["band"], n, full=full)
        strain = _worst(dict(enumerate(strained(h, d, list(r["f"].values())))) for h, d in zip(halves, (-n, n)))
    finally:
        for h in halves:
            h.close()
    sf, push = float(hold) / max(float(seam["force"]), 1e-9), float(both(r))
    why = [f"it lets go at {hold:.0f} N (safety {sf:.2f}, {seam['target']:g} asked)"] * (sf < 0.995 * seam["target"])
    why += [f"it takes {push:.0f} N to close, {snaps['pushAllowed']:g} allowed"] * (push > 1.01 * snaps["pushAllowed"])
    why += [f"it strains {100 * strain[0]:.1f}% of {100 * snaps['allowable']:.1f}%, {100 * strain[1]:.1f}% of {100 * snaps['allowableAcross']:.1f}% across the layers"] \
        * (strain[0] > 1.005 * snaps["allowable"] or strain[1] > 1.005 * snaps["allowableAcross"])
    return {"ok": not why, "why": "; ".join(why), "holds": round(float(hold), 1), "safetyFactor": round(sf, 2), "push": round(push, 1), "pushEven": round(r["even"], 1),
            "strain": round(strain[0], 5), "strainAcross": round(strain[1], 5)}
