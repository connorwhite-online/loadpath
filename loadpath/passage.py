"""
How wide a lead gets from one place to another inside a product, to a few
hundredths of a millimetre (docs/FIT.md, `room`).

plugroom.py routes a lead on a grid of 0.2 mm cells. A passage whose width is
within a cell or two of the lead's is too close for it, and that is where the
real ones are: a flat is folded into a gap it just fills. Here the surfaces
themselves are asked, where it matters and nowhere else, for two answers:

- **shown shut** (`Passage.shut`). A cell of half diagonal r whose centre X
  has the clearance c can hold no point with more than c + r. Between two faces
  that look at each other that is far too kind, so a second bound is used: to
  any two points p and q of the surface, half of |X' - p| + |X' - q| is never
  less than the clearance at X', and when p and q lie on opposite sides of X
  it hardly changes within the cell. A cell is shut when either bound is under
  half the lead, or when that is so for each of the eight (64, 512) cells it
  splits in. When the cells that are not shut do not join the two ends, no lead
  that wide gets there, however sharply it may bend. Cells are looked at only
  where a way still runs (the way with the fewest cells not yet looked at).
- **a way found** (`Close.way`). The place that way ran through, on a finer grid (an eighth of the lead, 0.05 mm
  at the least), with the clearance of every cell near the limit read
  exactly: plugroom.py's own search for runs and arcs of the least bend radius.

Between the two an answer stays open, and says how narrow that is.

Taken off each body, as in plugroom.py: how far it may stand from where it is
drawn. A lead starts and ends touching its part, or at its socket, where the
first width of it may lie on its own board.

Checked in tests/test_wiring_leads.py on slots and bores of known width, off
the grid and at a slant. Not read here: the width of a flat cable, and a
surface thinner than the product file's own grid (interior.py's columns) where
the coarse grid calls a cell wide open.
"""
from __future__ import annotations

import math

import numpy as np

from .plugroom import _Space, njit

R3 = 0.5 * math.sqrt(3.0)
DEEP = 3                    # times a cell is halved: 0.2 mm to 0.025
MOST = 200                  # looks at a way before it gives up


@njit(cache=True)
def _thread(up, seen, half, start, goal):
    """The way from `start` to `goal` over cells whose upper bound is `half` or more, with the fewest not yet looked at:
    (that number, its cells), or (-1, none)."""
    nx, ny, nz = up.shape
    n = nx * ny * nz
    cost = np.full(n, np.int32(2 ** 30), np.int32)
    back = np.full(n, np.int32(-1), np.int32)
    now, nxt = [np.int32(0)], [np.int32(0)]
    now.pop()
    nxt.pop()
    for i in start:
        if up.flat[i] >= half:
            cost[i] = 0
            now.append(np.int32(i))
    d, end = 0, -1
    while len(now) or len(nxt):
        if not len(now):
            now, nxt = nxt, now
            d += 1
        q = 0
        while q < len(now):                                 # breadth first among those of one cost: a short way
            c = now[q]
            q += 1
            if cost[c] != d or back[c] == -2:
                continue
            if goal[c]:
                end = c
                break
            x, y, z = c // (ny * nz), c // nz % ny, c % nz
            for k in range(6):
                a, b, e = x + (k == 0) - (k == 1), y + (k == 2) - (k == 3), z + (k == 4) - (k == 5)
                if a < 0 or b < 0 or e < 0 or a >= nx or b >= ny or e >= nz or up[a, b, e] < half:
                    continue
                t = (a * ny + b) * nz + e
                w = d + (0 if seen[a, b, e] else 1)
                if w < cost[t]:
                    cost[t] = w
                    back[t] = c
                    (now if w == d else nxt).append(np.int32(t))
        if end >= 0:
            break
        now.clear()
    if end < 0:
        return -1, np.zeros(0, np.int64)
    out = [end]
    while back[out[-1]] >= 0:
        out.append(back[out[-1]])
    return d, np.array(out, np.int64)


class Surfaces:
    """Exact distances to the bodies of `space`, less how far each may be out."""

    def __init__(self, space, skip=(), ends=(), drawn=False):
        self.s, self.ends = space, list(ends)
        r = space.r
        self.ids = [i for i in space.body if i not in set(skip)]
        self.off = {i: 0.0 if drawn else space.made.get(i, space.tol.get(i, 0.0)) for i in self.ids}
        self.mesh = {i: r.mesh(i) for i in self.ids}
        self.skin = None
        if space.behind is not None:                        # its outside is known to a cell only, behind a display
            from scipy import ndimage
            self.skin = [ndimage.distance_transform_edt(f) * space.p for f in (np.pad(space.inside, 1), np.pad(~space.behind, 1))]
        self.plugs = [q.box for i, q in space.plugs.items() if i not in set(skip) and q.out]

    def _to(self, i, X, cap):
        """(signed mm from X to body i, or to `exterior` for None, its closest points), exact up to cap; past it only the side
        is right, and inf."""
        from . import closestjit
        from .enclosure import _closest
        cap = max(cap, self.s.p)
        m = self.s.exterior if i is None else self.mesh[i]
        out, c, near = np.full(len(X), np.inf), np.full((len(X), 3), np.nan), np.ones(len(X), bool)
        tid = np.zeros(len(X), np.int64)
        try:
            import igl
        except ImportError:                                 # pragma: no cover
            igl = None
        if closestjit.available():
            g = m.__dict__.get("_passage_grid")
            if g is None:
                g = m._passage_grid = closestjit.Grid(np.asarray(m.triangles, float), 0.5, adapt_cell=True)
            rings = int(math.ceil((cap + float(np.max(g._reach))) / float(np.min(g.cell)))) + 1
            c0, t0, near = g.closest(X, max_ring=rings)
            c[near], tid[near] = c0[near], t0[near]
        else:                                               # pragma: no cover
            c, _, tid = _closest(m, X, igl)
        v = X[near] - c[near]
        d = np.linalg.norm(v, axis=1)
        dot = np.einsum("ij,ij->i", v, m.face_normals[tid[near]])
        sign = np.where(dot > 0, 1.0, -1.0)
        odd = (np.abs(dot) < 0.7 * d) & (d > 1e-9)
        if odd.any():
            q = X[near][odd]
            within = m.contains(q) if igl is None else np.abs(igl.fast_winding_number(
                np.asarray(m.vertices, float), np.asarray(m.faces, np.int64), q)) > 0.5
            sign[odd] = np.where(within, -1.0, 1.0)
        out[near] = sign * d
        far = np.flatnonzero(~near)
        if len(far):                                        # farther off than its cell is wide: the grid knows the side
            full = self.s.shell if i is None else self.s.body[i]
            k = self.s.cell(X[far])
            ok = ((k >= 0) & (k < np.array(full.shape))).all(axis=1)
            within = np.zeros(len(far), bool)
            within[ok] = full[tuple(k[ok].T)]
            out[far[within]] = -np.inf
        return out, c

    def _skin(self, X, cap):
        """(at least, at most) mm from X to the outside of the product; negative out of it."""
        d = -self._to(None, X, cap)[0]
        if self.skin is None:
            return d, d
        c = tuple((np.clip(self.s.cell(X), 0, np.array(self.s.inside.shape) - 1) + 1).T)
        edge, behind = (f[c] for f in self.skin)
        e = 2.0 * self.s.p
        near = behind <= np.maximum(edge, 0.0) + e          # what bounds it may be open to there
        return np.where(near, np.maximum(d, edge - e), d), np.where(near, np.maximum(d, edge + e), d)

    def _own(self, i, X):
        """mm from X to the edge of the box where a lead's first width may lie on body i; negative outside of it."""
        out = np.full(len(X), -np.inf)
        for p, way, own, wide in self.ends:
            if i in own:
                q = np.array([p, p + way * wide])
                lo, hi = q.min(axis=0) - wide, q.max(axis=0) + wide
                out = np.maximum(out, np.minimum(X - lo, hi - X).min(axis=1))
        return out

    def least(self, X, cap):
        """At least this much room at each X (exact, up to cap, but where a lead lies on its own board)."""
        out = np.full(len(X), np.inf)
        for i in self.ids:
            m, o = self.mesh[i], self.off[i]
            near = np.linalg.norm(np.maximum(np.maximum(m.bounds[0] - X, X - m.bounds[1]), 0.0), axis=1) <= cap + o
            if near.any():
                out[near] = np.minimum(out[near], np.maximum(self._to(i, X[near], cap + o)[0] - o, self._own(i, X[near])))
        for b in self.plugs:
            out = np.minimum(out, np.linalg.norm(np.maximum(np.maximum(b[0] - X, X - b[1]), 0.0), axis=1))
        return np.minimum(out, self._skin(X, cap)[0])

    def most(self, X, r, half):
        """(no point within r of X has more room than this, the room at X)."""
        cap = 2 * half + r                                  # past that neither bound can close it
        up = np.full(len(X), np.inf)
        d1, d2 = np.full(len(X), np.inf), np.full(len(X), np.inf)       # the two nearest faces: room, and the way off them
        v1, v2 = np.zeros_like(X), np.zeros_like(X)
        own1 = np.full(len(X), -1)

        def add(k, d, v, i):
            nonlocal d1, d2, v1, v2
            first = d < d1[k]
            a, b = k[first], k[~first]
            d2[a], v2[a] = d1[a], v1[a]
            d1[a], v1[a], own1[a] = d[first], v[first], i
            less = d[~first] < d2[b]
            d2[b[less]], v2[b[less]] = d[~first][less], v[~first][less]
        every = [(self.mesh[i], self.off[i], i, 1.0) for i in self.ids] + [(self.s.exterior, 0.0, None, -1.0)]
        for n, (m, o, i, side) in enumerate(every):
            near = np.linalg.norm(np.maximum(np.maximum(m.bounds[0] - X, X - m.bounds[1]), 0.0), axis=1) <= cap + o
            if i is not None:
                near &= self._own(i, X) < -(half + r)
            k = np.flatnonzero(near)
            if not len(k):
                continue
            d, c = self._to(i, X[k], cap + o)
            d = side * d - o
            if i is None and self.skin is not None:
                top = self._skin(X[k], cap)[1]
                up[k] = np.minimum(up[k], top + r)
                k, d, c = (q[top <= d + 1e-9] for q in (k, d, c))
            up[k] = np.minimum(up[k], d + r)
            good = np.isfinite(d) & (d + o > 1e-6)                             # outside of it: |X - c| is a bound to either side
            add(k[good], d[good], X[k][good] - c[good], n)
        for b in self.plugs:
            up = np.minimum(up, np.linalg.norm(np.maximum(np.maximum(b[0] - X, X - b[1]), 0.0), axis=1) + r)
        at = up - r
        # across from the nearest face, on the same body
        for n, (m, o, i, _) in enumerate(every):
            k = np.flatnonzero((own1 == n) & (up >= half))
            if not len(k):
                continue
            L = np.linalg.norm(v1[k], axis=1)
            y = X[k] + v1[k] / L[:, None] * np.maximum(2 * (half + o) - L, 0.5 * r)[:, None]
            c = self._to(i, y, 2 * (half + o) + r)[1]
            fine = np.isfinite(c[:, 0]) & (True if i is None else self._own(i, c) < 0)
            k, c = k[fine], c[fine]
            v = X[k] - c
            up[k] = np.minimum(up[k], _pair(d1[k], v1[k], np.linalg.norm(v, axis=1) - o, v, r))
        k = np.flatnonzero(np.isfinite(d2))
        up[k] = np.minimum(up[k], _pair(d1[k], v1[k], d2[k], v2[k], r))
        return up, at


def _pair(d1, v1, d2, v2, r):
    """The most that half of d1 + d2 comes to within r, d = |X - p| - off: |v + e| <= |v| + e.v / |v| + |e|^2 / 2 |v|."""
    a, b = (np.maximum(np.linalg.norm(v, axis=1), 1e-9) for v in (v1, v2))
    turn = np.linalg.norm(v1 / a[:, None] + v2 / b[:, None], axis=1)
    return 0.5 * (d1 + d2 + r * turn + 0.5 * r * r * (1 / a + 1 / b))


class Passage:
    """The room between two ends of `space` (plugroom._Space) for a lead. a, b: (point, way out), or the group it touches."""

    def __init__(self, space, a, b, skip=(), ends=(), shut=None, drawn=False, room=None, past=None):
        from scipy import ndimage
        self.s, self.at = space, (a, b)
        self.faces = Surfaces(space, skip, ends, drawn)
        p = space.p
        # the grid's own reading is out by a cell at most, and a cell's corner lies 0.87 of one from its middle
        self.up = ((space.room(skip, ends, None, drawn) if room is None else room) + 2.0 * p).astype(np.float32)
        if shut is not None and shut.any():
            past = ndimage.distance_transform_edt(~shut) * p if past is None else past
            self.up = np.minimum(self.up, np.where(shut, R3 * p, past + 2.0 * p)).astype(np.float32)
        else:
            past = None
        self.past = past                                    # mm to what closes last, as it goes by: known to a cell
        self.deep = np.zeros(self.up.shape, np.int8)        # times halved; 0: the grid's word only

    def _ends(self, w):
        out = []
        for e in self.at:
            if isinstance(e, tuple):
                f = np.zeros(self.up.shape, bool)
                c, k = self.s.cell(e[0]), int(math.ceil(w / self.s.p))
                f[tuple(slice(max(0, x - k), x + k + 1) for x in c)] = True
                self.up[f] = np.inf                         # what the socket itself leaves it
            else:
                f = self.s.beside(e, w)
            out.append(f)
        return out

    def _look(self, c, deep, half):
        """(bounds of cells c (n, 3), each halved `deep` times; whether a point with the room was met in it)."""
        s, n = self.s, 2 ** deep
        sub = np.stack(np.meshgrid(*[(np.arange(n) + 0.5) / n - 0.5] * 3, indexing="ij"), -1).reshape(-1, 3) * s.p
        X = (s.o + c * s.p)[:, None] + sub
        up, at = (np.full((len(c), len(sub)), -np.inf) for _ in range(2))
        for a in range(0, len(c), max(1, 200_000 // len(sub))):
            b = slice(a, a + max(1, 200_000 // len(sub)))
            up[b], at[b] = (q.reshape(-1, len(sub)) for q in self.faces.most(X[b].reshape(-1, 3), R3 * s.p / n, half))
        return up.max(axis=1), at.max(axis=1) >= half

    def shut(self, w, deepest=DEEP):
        """True: shown that nothing w wide gets there. Else False, and `self.path` holds the cells of a way not shown shut."""
        self.path = None
        half = np.float32(0.5 * w)
        a, b = self._ends(w)
        start, goal = np.flatnonzero(a), b.ravel()
        dims = np.array(self.up.shape)
        self.deep[:] = 0
        free = self.up >= half + 3.0 * self.s.p             # nothing near it: no need to look
        want = 1
        for turn in range(MOST):
            n, way = _thread(self.up, free | (self.deep >= want), half, start, goal)
            if n < 0:
                return True
            way = np.stack(np.unravel_index(way, dims), 1)
            if n == 0:
                if want == deepest + 1:
                    self.path = way
                    return False
                want += 1
                continue
            new = way[~(free | (self.deep >= want))[tuple(way.T)]]
            # with its neighbours: they are asked next, and the more of them the longer it goes on
            k = min(2 + turn, (30, 20, 12, 6)[min(want, 4) - 1])
            near = np.zeros(self.up.shape, bool)
            for x in new:
                near[tuple(slice(max(0, i - k), i + k + 1) for i in x)] = True
            c = np.argwhere(near & (self.up >= half) & ~free & (self.deep < want))
            t = tuple(c.T)
            up, met = self._look(c, want - 1, float(half))
            self.up[t] = np.minimum(self.up[t], up)
            self.deep[t] = np.where(met, 100, want)         # one that has room stays open however often it is halved
        self.path = way
        return False

    def widest(self, w):
        """No lead wider than this gets there (w does not); 0 when nothing a twentieth as wide does."""
        step = max(0.02, 0.05 * w)
        lo, hi = 0.0, w
        while hi - lo > step:
            x = 0.5 * (lo + hi)
            lo, hi = (lo, x) if self.shut(x) else (x, hi)
        return 0.0 if hi <= step else hi


class Close(_Space):
    """A finer grid round a way that Passage could not shut: what `way` passes here is read to the surface."""

    def __init__(self, passage, path, w, far, ease=0.0, per=8, most=6e6):
        s, half = passage.s, 0.5 * (w - ease)
        far = far + 2 * s.p
        c0 = np.maximum(path.min(axis=0) - int(math.ceil(far / s.p)), 0)
        c1 = np.minimum(path.max(axis=0) + int(math.ceil(far / s.p)) + 1, np.array(passage.up.shape))
        parts = max(1, min(math.ceil(s.p / 0.05 - 1e-6), math.ceil(per * s.p / w)))      # a cell is this part of the lead, 0.05 mm at the least
        while parts > 1 and np.prod((c1 - c0) * parts, dtype=float) > most:
            parts -= 1
        self.p = s.p / parts
        self.o = s.o + (c0 - 0.5) * s.p + 0.5 * self.p
        self.r, self.passage = s.r, passage
        from scipy import ndimage
        passage._ends(w)
        up = passage.up[tuple(slice(a, b) for a, b in zip(c0, c1))]
        on = np.ones(up.shape, bool)
        on[tuple((path - c0).T)] = False
        on = (ndimage.distance_transform_edt(on) * s.p <= far) & (up >= half)
        each = lambda f: f.repeat(parts, 0).repeat(parts, 1).repeat(parts, 2)                   # noqa: E731
        self.inside = each(on)
        look = self.inside & ~each(up >= half + 3.0 * s.p)
        self.clear = np.where(self.inside, np.float32(half + s.p), np.float32(-1.0))
        c = np.argwhere(look)
        for a in range(0, len(c), 200_000):
            b = c[a:a + 200_000]
            self.clear[tuple(b.T)] = passage.faces.least(self.o + b * self.p, half + self.p)
        if passage.past is not None:
            self.clear = np.minimum(self.clear, each(passage.past[tuple(slice(a, b) for a, b in zip(c0, c1))]) - s.p).astype(np.float32)
        for e in passage.at:
            if isinstance(e, tuple):                        # its first width is where its maker has it
                X = np.ogrid[tuple(slice(0, n) for n in self.clear.shape)]
                near = sum((self.o[k] + X[k] * self.p - e[0][k]) ** 2 for k in range(3)) <= w * w
                self.clear[near & self.inside] = np.maximum(self.clear[near & self.inside], half)

    def beside(self, g, w):
        """Cells of the window a lead w wide lies in when it touches `g`."""
        c = np.argwhere(self.clear >= 0.5 * w)
        d = np.full(len(c), np.inf)
        f = self.passage.faces
        for i in (x for x in self.r.members(g) if x in f.mesh):
            d = np.minimum(d, f._to(i, self.o + c * self.p, 0.5 * w + 1.5 * self.p + f.off[i])[0] - f.off[i])
        f = np.zeros(self.clear.shape, bool)
        f[tuple(c[d <= 0.5 * w + 1.5 * self.p].T)] = True
        return f

    def spare(self, w, R, a, b, leave=None):
        """mm wider than w a lead still gets there, in steps; 0 when w only just does."""
        return next((x for x in (0.3, 0.2, 0.1, 0.05, 0.02) if not self.passage.shut(w + x)
                     and self.way(self.clear, w + x, R, a, b, leave) is not None), 0.0)
