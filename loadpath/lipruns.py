"""
What a split shell's lip comes down to once every joint, rib, socket and part beside it has had its room: its pieces.

A lip lines the halves up, shuts the seam to light and dust, and stops one half sliding off the other when the product
lands on an edge. `finish` walks round it and leaves it in as few pieces as it can stand in, each ended square across
the wall: whatever cut it came from, a break ends where the lip is whole again over its thickness and its height.
`read` says what is left: the pieces, the share of the seam they cover, and the lip's stress in that drop.

The shortest piece worth drawing (`shortest`) follows from its root. A push at one place on the free edge of a long
cantilever plate bends its root by 0.509 of the push, per mm of root, however tall it is (Jaramillo, J. Appl. Mech.
17, 1950; Roark's table for very wide beams). A piece of length L takes the whole push over that length, P h / L. So
under h / 0.509 a piece is weaker than the lip it stands in for, and past it no stronger. Nor is one kept that is
shorter than it is thick: it would bend as easily along the wall.

`read`'s drop: the lighter half is thrown sideways with the force the joints are sized for and leans on the lip where
the lip stands in its way, as a stiff ring on springs of equal stiffness per mm that only push: the lip's own bending.
It may slide and turn until they balance it. The stress is each place's share over a cantilever h tall and w thick,
worst over 24 directions. On one whole straight side this is F h 6 / (L w^2), the formula the lip is sized by.

`around` reads the same off two finished parts, whoever drew them: where, going in through the outside, one part's wall
has the other's behind it within REACH. A hook, a tongue, a rib and a lip all count there. The makers' own (2026-12-31):
a room sensor and a pendant overlap all round; a development board's case round 24% of its seam, at its four snap legs
and two corners; a watch round 12%, one hook 17 mm long and a catch, so a seam need not be covered to be a product.

Checked in tests/test_lipruns.py: against that formula, against statics for a push past a lip's end, and the 0.509
against loadpath's own plate-free solve of a short and a long lip. Not read: what the joints and the parts inside take
of the push, so a lip that fails here may still be held; friction; how the wall behind the lip gives.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["HELD", "Line", "around", "ends", "finish", "lines", "read", "shortest", "straight"]

HELD = 0.509           # the root's bending, mm N per mm, for 1 N on the free edge of a long plate (see above)
STEP = 0.1             # mm between the places the lip is looked at


def shortest(h: float, w: float) -> float:
    """mm: the shortest piece of a lip `h` tall and `w` thick that carries a push at one place as well as a long one."""
    return max(h / HELD, w)


class Line:
    """The middle of the lip's thickness, seen along the lift: points P (u, v) every STEP round a closed line, the way
    out of the product N at each, and its length."""

    def __init__(self, P):
        P = np.asarray(P, float)
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(s[-1])
        n = max(int(round(self.length / STEP)), 8)
        at = np.linspace(0.0, s[-1], n, endpoint=False)
        self.P = np.stack([np.interp(at, s, P[:, k]) for k in (0, 1)], axis=1)
        self.ds = self.length / n
        T = np.roll(self.P, -2, axis=0) - np.roll(self.P, 2, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
        x, y = self.P.T
        turn = 1.0 if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0 else -1.0
        self.N = turn * np.stack([T[:, 1], -T[:, 0]], axis=1)

    @staticmethod
    def runs(on) -> list:
        """[(first, count)] of the stretches of places where `on`, round a closed line."""
        on = np.asarray(on, bool)
        if on.all():
            return [(0, len(on))]
        out, first = [], np.flatnonzero(on & ~np.roll(on, 1))
        for i in first:
            out.append((int(i), int(np.argmin(np.roll(on, -i)))))
        return out


def lines(across, U, V, w: float) -> list:
    """The lip's `Line`s from the field of `shells._across` (mm in from its outer face, inside negative)."""
    from skimage import measure
    F, step = np.asarray(across, float), float(U[1] - U[0])
    if not F.min() < -0.5 * w < F.max():
        return []
    out = []
    for q in measure.find_contours(F, -0.5 * w):
        q = np.column_stack([U[0] + q[:, 0] * step, V[0] + q[:, 1] * step])
        if np.linalg.norm(q[0] - q[-1]) < 2 * step and len(q) > 8:
            L = Line(q)
            if L.length > 4 * w:
                out.append(L)
    return out


def _plans(solid, cut, h: float, at=(0.1, 0.5, 0.9)) -> list:
    """Sections of a manifold across the lift, `at` these shares of `h` above the cut, as shapely areas in (u, v): every one of
    them has to be full for the lip to stand there."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    flat = solid.transform(np.column_stack([np.array([cut.e1, cut.e2, cut.n]), np.zeros(3)]))
    flat = flat.translate((0.0, 0.0, -cut.h0)) if cut.planar else flat.warp_batch(
        lambda V: np.column_stack([V[:, :2], V[:, 2] - cut.h(V[:, :1] * cut.e1 + V[:, 1:2] * cut.e2)]))
    out = []
    for z in np.multiply(at, h):
        area = Polygon()
        for p in sorted((Polygon(q) for q in flat.slice(float(z)).to_polygons() if len(q) > 2), key=lambda p: -p.area):
            area = area.symmetric_difference(p.buffer(0))
        out.append(unary_union(area).buffer(0.02))
    return out


def _whole(line, plans, w: float, foot=()) -> np.ndarray:
    """At which places of the line the plans hold the lip's thickness: nine tenths of it (a grid draws a round wall's that much
    thinner), and at a stretch's ends all of it, or as much as there is 0.4 mm in: a break's own corner is no end. Nor is where the
    `foot`, sections below the cut, is not yet as wide as 0.4 mm in (a break rounds it: a notch 0.3 x 0.2 mm beside a puck's port)."""
    import shapely

    def there(plans, a):
        q = (line.P[:, None, :] + a[None, :, None] * line.N[:, None, :]).reshape(-1, 2)
        return [shapely.contains_xy(p, q).reshape(len(line.P), -1) for p in plans]

    def full(share):
        return np.all([p.all(axis=1) for p in there(plans, np.linspace(-share, share, 5) * w)], axis=0)
    # (round a sharp corner the way out is its diagonal, and the corner comes off the grid rounded: a circle is what stands there)
    near = int(0.5 * w / line.ds)
    corner = np.any([(line.N * np.roll(line.N, k, axis=0)).sum(axis=1) < 0.95 for k in (-near, near)], axis=0)
    on, all_ = full(0.45) | (corner & full(0.36)), full(0.5)
    under = there(foot, np.arange(-0.45 * w, 0.5 * w + 1.0, 0.1))
    for i, n in line.runs(on) if not on.all() else []:
        k = np.arange(i, i + n) % len(on)
        for side in (k, k[::-1]):
            most = side[:int(0.4 / line.ds) + 1]
            good = np.all([all_[most]] + [(p[most] | ~p[most[-1]]).all(axis=1) for p in under], axis=0)
            on[most[:int(np.argmax(good if good.any() else all_[most]))]] = False
    return on


def _stretch(line, cut, i: int, n: int, out: float, into: float, lo: float, hi: float):
    """The room over `n` places of the line from the i-th, its ends square across it: `out` mm to the outside of its
    middle, `into` mm to the inside, from `lo` to `hi` along the lift."""
    import manifold3d as m3d
    k = np.arange(i, i + n) % len(line.P)
    P, N = line.P[k], line.N[k]
    A, B, quads = P + out * N, P - into * N, []
    for j in range(len(k) - 1):
        pts = [A[j], A[j + 1], B[j + 1], B[j]]
        if N[j] @ N[j + 1] < 0.999:                 # a corner: out to where its two outer faces meet
            m = N[j] + N[j + 1]
            tip = min(out * math.sqrt(2.0 / max(1.0 + float(N[j] @ N[j + 1]), 1e-3)), 3.0 * out)
            pts.append(0.5 * (P[j] + P[j + 1]) + tip * m / max(np.linalg.norm(m), 1e-9))
        quads.append(m3d.CrossSection.hull_points(np.asarray(pts, float)))
    plan = m3d.CrossSection.batch_boolean(quads, m3d.OpType.Add).simplify(1e-3)
    M = np.column_stack([cut.e1, cut.e2, cut.n])
    if np.linalg.det(M) < 0:                        # (an axis cut's u, v may be left-handed)
        plan = plan.mirror((1.0, 0.0))
        M[:, 0] *= -1.0
    return plan.extrude(hi - lo).translate((0.0, 0.0, lo)).transform(np.column_stack([M, np.zeros(3)]))


def _square(line, on, w: float) -> None:
    """Take back from `on` each stretch's end that lies in a corner of the line, a hole's or the outside's (a turn of over 20 degrees in
    the lip's own thickness), until it runs straight to 3. Cut across the line there, a watch's lip ended in points 1.3 mm long."""
    m = max(int(round(w / line.ds)), 1)
    for i, n in line.runs(on) if not on.all() else []:
        k = np.arange(i, i + n) % len(on)
        for side in (k, k[::-1]):
            first = np.arange(min(3 * m, n))
            turn = np.clip((line.N[side[first]] * line.N[side[np.minimum(first + m, n - 1)]]).sum(axis=1), -1.0, 1.0)
            if (turn[:m] < math.cos(math.radians(20.0))).any():
                bent = np.flatnonzero(turn < math.cos(math.radians(3.0)))
                on[side[:bent[-1] + 1 if bent[-1] < len(first) - 1 else m]] = False


def _off_curve(line, on, before, w: float, gap: float) -> None:
    """Take back from `on` each stretch's end that stands where the inner wall already turns into a corner, to where that wall is flat.
    `gap`: mm from the lip to the wall; `before`: the places before an opening. The wall's corner is a curve that begins EASE - 1 of its
    radius before the round would (halfcad.Room): a desk hub's lip ended 0.2 mm into it, and its foot met the wall in a crease of 6 degrees."""
    from .halfcad import EASE
    a = math.radians(20.0)
    for i, n in line.runs(on) if not on.all() else []:
        k = np.arange(i, i + n) % len(on)
        for side, way in ((k, -1), (k[::-1], 1)):
            inner = line.N[side[min(int(2 * w / line.ds), n - 1)]]             # (the way out of the flat it stands along)
            out = (side[0] + way * np.arange(int(8 * w / line.ds))) % len(on)
            turn = np.maximum.accumulate(np.arccos(np.clip(line.N[out] @ inner, -1.0, 1.0)))
            b = min(0.75 * float(turn[-1]), math.radians(70.0))                # (over most of the corner: a grid's line turns in steps)
            there = out[int(np.argmax(turn > b))]
            if b < 2 * a or before[there] or (line.P[there] - line.P[out[0]]) @ inner > 0:          # (none ahead, an opening's side, or a turn outward)
                continue
            s = np.interp([a, b], turn, np.arange(len(out)) * line.ds)
            r = float(s[1] - s[0]) / (b - a)                                   # the line's own radius there, and where it begins to turn
            back = (EASE - 1.0) * (r + 0.5 * w + gap) + 0.1 - (s[0] - r * a)   # (0.1: two places of the line)
            if back > 0 and r < 6 * w:
                on[side[:int(math.ceil(back / line.ds))]] = False


def _faces(line, mouths, cut, w: float, h: float, wall: float) -> np.ndarray:
    """At which places of the line what lies out of it is no wall but one of the `mouths` (the openings, as shapes): in its middle,
    or just past the face it is drawn off. Beside a hole that face is the hole's own side, and the line turns in along it."""
    out = np.zeros(len(line.P), bool)
    for deep in (0.5 * wall, wall + 0.1):
        q = line.P + (0.5 * w + deep) * line.N
        for z in (0.1 * h, 0.5 * h, 0.9 * h):
            at = cut.point(q[:, 0], q[:, 1], np.full(len(q), -z))
            for m in mouths:
                out |= m.sdf(at) < 0.0
    return out


def finish(lip, others, rows, cut, w: float, h: float, wall: float, joined=None, mouths=(), gap: float = 0.0):
    """The lip (a manifold) and `others` (its room) with every break ended square and no piece under `shortest`.
    `joined`: what the lip runs into (the bars of its snaps, a manifold), which makes a piece longer. `mouths`: the openings (shapes),
    which it does not stand before. `gap`: mm between it and the wall. Returns (lip, others, [the places that stand, for each line])."""
    import manifold3d as m3d
    b = np.array(lip.bounding_box()).reshape(2, 3)
    z = np.array([[x, y, q] for x in b[:, 0] for y in b[:, 1] for q in b[:, 2]]) @ cut.n
    lo, hi = float(z.min()) - 20.0, float(z.max()) + 20.0
    plans, took, stands = _plans(lip, cut, h), [], []
    with_ = [p.union(q) for p, q in zip(plans, _plans(joined, cut, h))] if joined is not None else plans
    foot = _plans(lip, cut, 1.0, (-0.1, -0.7))
    for line in rows:
        before = _faces(line, mouths, cut, w, h, wall) if mouths else np.zeros(len(line.P), bool)
        on = _whole(line, plans, w, foot) & ~before
        _square(line, on, w)
        _off_curve(line, on, before, w, gap)
        near = on | (_whole(line, with_, w) & ~before) if joined is not None else on
        for i, n in line.runs(near):
            if n < len(near) and n * line.ds < shortest(h, w) - 1e-6:
                on[np.arange(i, i + n) % len(on)] = False
        stands.append(on)
        if on.any():
            off = [_stretch(line, cut, i - 1, n + 2, wall + 0.5 * w, 0.5 * w + 0.3, lo, hi) for i, n in line.runs(~on)]
            # (round a corner the sections of a break cross on the inside and reach back past its end, into what stands)
            m = int(1.5 * w / line.ds)
            ends = [_stretch(line, cut, a, min(m, n), wall + 0.5 * w, 0.5 * w, lo, hi) for i, n in line.runs(on) if not on.all() and n > 2
                    for a in (i, i + n - min(m, n))]
            took += [c - m3d.Manifold.batch_boolean(ends, m3d.OpType.Add) for c in off] if ends else off
        else:
            took.append(_stretch(line, cut, 0, len(on) + 1, wall + 0.5 * w, 0.5 * w + 0.3, lo, hi))
    for c in took:
        lip, others = lip - c, [q - c for q in others]
    # (a crumb no longer than it is thick guides nothing, as in shells._lip_mesh)
    left = [q for q in lip.decompose() if q.volume() > w ** 3]
    if not left:
        return None, others, stands
    # (a square end within a hundredth of the cut that made the break left the corner in slivers, the lip's whole height: a desk hub's.
    # They go only at the precision its file has, where corners a rounding apart are one)
    from .shapes import manifold_from_trimesh, trimesh_from_manifold
    left, drawn = straight(left, cut)
    mesh = trimesh_from_manifold(sum(left[1:], left[0]))
    mesh.vertices = np.asarray(mesh.vertices, np.float32).astype(float)
    mesh.merge_vertices()
    lip, n = manifold_from_trimesh(mesh), 0
    while lip.num_tri() != n:                                # (one pass leaves some it could take)
        n, lip = lip.num_tri(), lip.simplify(1e-3 if drawn else 5e-3)
    return lip, others, stands


CHIP = 0.3              # mm: what a grid of 0.15 cuts off a corner, and two cuts that nearly meet leave of one
ROW = 0.006             # mm the ends of a side may be off the line it is meant on (halfcad's `SNAP`)
SAG = 0.008             # mm a round's chords may be off it: under half of what its grid's mesh is thinned by
TILT = 0.02             # mm a side may be out of its line, all the way up: a grid's mesh has its faces that true


def _sides(P, like=()):
    """A closed outline (n, 2) as it was meant: its long sides each on one line, those that meet near square square to each other, what is
    bitten off a corner between two put back; a round keeps its points. `like`: lines (point, way) of the storey under it, which a side
    on one of them takes over. Returns (the points, its lines)."""
    from shapely.geometry import LineString
    d = np.roll(P, -1, 0) - P
    a = np.arctan2(d[:, 1], d[:, 0])
    P = np.roll(P, -int(np.argmax(np.abs(np.angle(np.exp(1j * (a - np.roll(a, 1))))))), 0)
    Q = np.asarray(LineString(np.r_[P, P[:1]]).simplify(SAG).coords)[:-1]
    for i in range(len(Q) - 1, -1, -1):                       # (one side in two lengths is one; not a round's, whose points stand further off it)
        a, b = Q[i - 1], Q[(i + 1) % len(Q)]
        t = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        if len(Q) > 3 and min(np.linalg.norm(Q[i] - a), np.linalg.norm(Q[i] - b)) > CHIP and abs((Q[i] - a) @ np.array([-t[1], t[0]])) < ROW:
            Q = np.delete(Q, i, 0)
    n = len(Q)
    L = np.linalg.norm(np.roll(Q, -1, 0) - Q, axis=1)
    long_ = [i for i in range(n) if L[i] > 2 * CHIP]
    if len(long_) < 2:
        return Q, []
    rows = {}
    for i in long_:
        a, b = Q[i], Q[(i + 1) % n]
        t = (b - a) / L[i]
        s, off = (P - a) @ t, (P - a) @ np.array([-t[1], t[0]])
        on = (s > -1e-9) & (s < L[i] + 1e-9) & (np.abs(off) < SAG)
        if on.sum() > 4:                                     # (through all its points; they stand nearer than the ends alone)
            k, c = np.polyfit(s[on], off[on], 1)
            a, t = a + c * np.array([-t[1], t[0]]), np.array([t[0] - k * t[1], t[1] + k * t[0]]) / math.hypot(1.0, k)
        k = int(np.argmax(np.abs(t)))
        if 0.5 * L[i] * abs(t[1 - k]) < ROW:                 # (as good as along an axis of the cut)
            t = np.where(np.arange(2) == k, np.sign(t[k]), 0.0)
        rows[i] = [a + ((0.5 * (Q[i] + b)) - a) @ t * t, t]
    for i in long_:
        for p, t in like:
            if abs(rows[i][1] @ t) > math.cos(math.radians(0.6)) and abs((rows[i][0] - p) @ np.array([-t[1], t[0]])) < 0.6 * TILT:
                rows[i] = [p + ((rows[i][0] - p) @ t) * t, t if t @ rows[i][1] > 0 else -t]
                break
    after = {i: long_[(k + 1) % len(long_)] for k, i in enumerate(long_)}
    for i in sorted(long_, key=lambda i: L[i]):              # the short ones square to the long
        for j in sorted((after[i], next(k for k in long_ if after[k] == i)), key=lambda j: -L[j]):
            (p, t), u = rows[i], rows[j][1]
            if L[j] >= L[i] and abs(t @ u) < math.sin(math.radians(3.0)):
                v = np.array([-u[1], u[0]])
                rows[i] = [p, v if v @ t > 0 else -v]
                break
    out = []
    for i in long_:
        j = after[i]
        (p, t), (q, u) = rows[i], rows[j]
        end, start, turn = Q[(i + 1) % n], Q[j], t[0] * u[1] - t[1] * u[0]
        between = [Q[k % n] for k in range(i + 1, (j if j > i else j + n) + 1)]
        if abs(turn) > math.sin(math.radians(3.0)):
            x = p + ((q - p)[0] * u[1] - (q - p)[1] * u[0]) / turn * t
            # (and the nicks that two cuts left of an end: as deep as half a chip at most, and no round, which turns one way)
            e = np.diff([p, *between, q], axis=0)
            e = e[np.linalg.norm(e, axis=1) > 1e-6]
            turns = np.sign(turn) * (e[:-1, 0] * e[1:, 1] - e[:-1, 1] * e[1:, 0])
            nicked = (turns < -1e-6).any() and all(min(abs((z - p) @ [-t[1], t[0]]), abs((z - q) @ [-u[1], u[0]])) < 0.5 * CHIP for z in between)
            if nicked or max(np.linalg.norm(x - end), np.linalg.norm(x - start)) < CHIP:
                out.append(x)
                continue
        between[0], between[-1] = p + ((end - p) @ t) * t, q + ((start - q) @ u) * u
        out += between if len(between) > 1 else [between[0]]
    return np.array(out), list(rows.values())


def straight(pieces, cut):
    """The `pieces` of a lip (manifolds), each that is two outlines carried straight along the lift, over a flat cut and under it, drawn as
    those (`_sides`). Off a grid and through a dozen cuts a desk hub's stood with its faces up to 0.02 mm out of plane, its foot 0.3 mm
    from its head at the corners, and slivers up its ends: 20 creases in the base's STEP. Any other stays as it is.
    Returns (pieces, whether all are so drawn)."""
    import manifold3d as m3d
    if not cut.planar:
        return pieces, False
    M = np.column_stack([np.array([cut.e1, cut.e2, cut.n]), np.zeros(3)])
    back = np.column_stack([np.linalg.inv(M[:, :3]), np.zeros(3)])
    out = []
    for piece in pieces:
        flat = piece.transform(M).translate((0.0, 0.0, -cut.h0))
        lo, hi = flat.bounding_box()[2], flat.bounding_box()[5]
        made, like, foot = None, [], None
        for a, b in ((lo, min(0.0, hi)), (max(lo, 0.0), hi)):
            if b - a < 0.05:
                continue
            at = [flat.slice(a + k * (b - a)) for k in (0.1, 0.5, 0.9)]
            rings = at[1].to_polygons()
            if not rings or any((s - q).area() + (q - s).area() > TILT * sum(np.linalg.norm(np.roll(r, -1, 0) - r, axis=1).sum() for r in rings)
                                for s, q in ((at[0], at[1]), (at[2], at[1]))):
                made = None
                break
            new = []
            for r in rings:
                got, lines_ = _sides(np.asarray(r, float), like)
                new.append(got)
                like = like + lines_
            plan = m3d.CrossSection(new, m3d.FillRule.Positive if len(new) > 1 else m3d.FillRule.NonZero)
            # (one that stands on the foot all over goes down through it: no face between the two)
            low = lo if foot is not None and (plan - foot).area() < 1e-4 else a
            s = plan.extrude(b - low).translate((0.0, 0.0, low))
            made, foot = s if made is None else made + s, plan
        if made is None or len(made.decompose()) != 1 or (made - flat).volume() + (flat - made).volume() > TILT * flat.surface_area():
            out.append(piece)
        else:
            out.append(made.translate((0.0, 0.0, cut.h0)).transform(back))
    return out, all(p is not q for p, q in zip(pieces, out))


def read(rows, stands, cut, w: float, h: float, load=None, at=None, strength=None) -> dict:
    """What is left of the lip: {pieces, runs (mm each), cover (share of the line), shortest, shortestUseful}, and under
    `load` N thrown sideways through `at`: {safetyFactor, toward, pushMm (N/mm there), open: [ways nothing of the lip
    stands in]}."""
    runs = [n * L.ds for L, on in zip(rows, stands) for _i, n in L.runs(on)]
    total = sum(L.length for L in rows)
    out = {"pieces": len(runs), "runs": sorted(round(float(r), 1) for r in runs), "cover": round(float(sum(runs) / total), 3) if total else 0.0,
           "shortest": round(float(min(runs)), 1) if runs else None, "shortestUseful": round(shortest(h, w), 2)}
    if not (load and strength and runs):
        return out
    P = np.vstack([L.P[on] for L, on in zip(rows, stands)])
    N = np.vstack([L.N[on] for L, on in zip(rows, stands)])
    ds = np.concatenate([np.full(int(on.sum()), L.ds) for L, on in zip(rows, stands)])
    c = np.array([np.asarray(at, float) @ cut.e1, np.asarray(at, float) @ cut.e2])
    worst, way, free = 0.0, None, []
    for a in np.arange(0.0, 360.0, 15.0):
        d = np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
        p = _leans(P - c, N, ds, d)
        if p is None:
            free.append(d)
        elif p.max() > worst:
            worst, way = float(p.max()), d
    say = lambda d: np.round(d[0] * cut.e1 + d[1] * cut.e2, 2).tolist()  # noqa: E731
    if free:
        out["open"] = [say(d) for d in free]
    if way is not None:
        out.update(safetyFactor=round(strength * w * w / (6.0 * h * worst * load), 2), toward=say(way), pushMm=round(worst * load, 2))
    return out


def ends(rows, stands, cut, w: float, c: float) -> list:
    """Every end of the lip as `rimcheck.lip_ends` takes it: where it meets the wall's inner face at the joint (`c` off the lip), the
    way into the lip, off the wall, and down into the half it stands on."""
    out = []
    for L, on in zip(rows, stands):
        for i, n in L.runs(on) if not on.all() else []:
            k = np.arange(i, i + n) % len(on)
            for side in (k, k[::-1]):
                N, along = L.N[side[0]], L.P[side[min(3, n - 1)]] - L.P[side[0]]
                along = along - (along @ N) * N
                q = L.P[side[0]] + (0.5 * w + c) * N
                vec = lambda v: np.round(v[0] * cut.e1 + v[1] * cut.e2, 4)  # noqa: E731
                out.append({"at": np.round(cut.point(q[:1], q[1:], np.zeros(1))[0], 3).tolist(), "along": vec(along / max(np.linalg.norm(along), 1e-9)).tolist(),
                            "inward": vec(-N).tolist(), "into": np.round(-np.asarray(cut.n, float), 4).tolist()})
    return out


def _leans(P, N, ds, d):
    """N/mm at each place for 1 N along d at the origin on a stiff ring, whose wall pushes inward only (-N) on springs
    of one stiffness per mm; None where nothing balances it."""
    G = np.column_stack([N, P[:, 0] * N[:, 1] - P[:, 1] * N[:, 0]])         # force and moment of 1 N of the lip on the ring round it
    size = max(float(np.abs(P).max()), 1.0)
    G[:, 2] /= size
    F = np.array([-d[0], -d[1], 0.0])
    x = F / ds.sum()
    for _ in range(200):
        on = G @ x > 0
        K = (G[on] * ds[on, None]).T @ G[on]
        nx = np.linalg.lstsq(K, F, rcond=1e-9)[0] if on.any() else x
        if np.linalg.norm(nx - x) < 1e-9 * max(np.linalg.norm(nx), 1e-12):
            break
        x = 0.5 * (x + nx)
    p = np.maximum(G @ x, 0.0)
    back = (G * (p * ds)[:, None]).sum(axis=0)
    return p if np.linalg.norm(back - F) < 0.02 else None


REACH = 1.0            # mm of air between two walls that still line each other up: a choice, past any clearance a lip is drawn with (0.45)
LEAST = 0.4            # mm they have to overlap along the lift: a choice, two layers


def around(A, B, axis: int, step: float = 0.2, deep: float = 6.0) -> dict | None:
    """Two finished parts (manifolds) that come apart along `axis`: {around: mm of outline, cover: the share of it where one
    stands behind the other's wall, pieces: [{length, tall, thick, at, of: 0 or 1, which of them stands behind}]}. None where they share no level."""
    import shapely
    from shapely.geometry import Polygon
    a, b = (np.array(m.bounding_box()).reshape(2, 3)[:, axis] for m in (A, B))
    turn = np.zeros((3, 4))
    turn[0, (axis + 1) % 3] = turn[1, (axis + 2) % 3] = turn[2, axis] = 1.0
    A, B = A.transform(turn), B.transform(turn)

    def plan(m, z):
        area = Polygon()
        for p in sorted((Polygon(q) for q in m.slice(float(z)).to_polygons() if len(q) > 2), key=lambda p: -p.area):
            area = area.symmetric_difference(p.buffer(0))
        return area
    levels = [(plan(A, z), plan(B, z)) for z in np.arange(max(a[0], b[0]) + 0.5 * step, min(a[1], b[1]), step)]
    levels = [q for q in levels if q[0].area > 0 and q[1].area > 0]
    if not levels:
        return None
    filled = shapely.unary_union([Polygon(g.exterior) for q in levels for p in q for g in getattr(p, "geoms", [p])])
    ring = max(getattr(filled, "geoms", [filled]), key=lambda p: p.area).exterior
    line = Line(shapely.get_coordinates(ring))
    P, N = line.P[::2], line.N[::2]
    t = np.arange(0.05, deep, 0.05)
    q = (P[:, None, :] - t[None, :, None] * N[:, None, :]).reshape(-1, 2)
    tall, thick, along, whose = np.zeros(len(P)), np.zeros(len(P)), np.ones(len(P), bool), np.zeros(len(P))
    for one, two in levels:
        x = np.stack([shapely.contains_xy(p, q).reshape(len(P), -1) for p in (one, two)])
        first = np.where(x.any(2), x.argmax(2), len(t))
        out = np.where(first[0] <= first[1], 0, 1)                   # which of them is the outer one there
        i = np.arange(len(P))
        outer, inner = x[out, i], x[1 - out, i]
        start = first[1 - out, i]
        ok = (start < len(t)) & (first[out, i] < start)
        before = outer & (np.arange(len(t))[None] < start[:, None])
        gap = (start - (len(t) - 1 - before[:, ::-1].argmax(1))) * 0.05
        ok &= gap <= REACH
        along &= outer.all(axis=1)
        tall += step * ok
        whose += np.where(ok, 1 - 2 * out, 0)                        # more of the second behind the first, or the other way
        run = np.cumsum(~inner & (np.arange(len(t))[None] >= start[:, None]), axis=1) == 0
        thick = np.where(ok, np.maximum(thick, (inner & run).sum(1) * 0.05), thick)
    on, ds, n = tall >= LEAST - 1e-9, line.length / len(P), len(P)
    # beside a square corner the way in runs along the next wall, or along the gap inside it, and meets nothing
    for i, c in Line.runs(~on) if on.any() and not on.all() else []:
        k = np.arange(i, i + c) % n
        if along[k].any() and (~along[k]).sum() * ds <= 2 * REACH:
            on[k] = True
    rows = [{"length": round(c * ds, 1), "tall": round(float(np.median(tall[np.arange(i, i + c) % n])), 1),
             "thick": round(float(np.median(thick[np.arange(i, i + c) % n])), 1),
             "at": np.round(P[(i + c // 2) % n], 1).tolist(), "of": int(whose[np.arange(i, i + c) % n].sum() > 0)} for i, c in line.runs(on)] if on.any() else []
    return {"around": round(line.length, 1), "cover": round(float(on.mean()), 3), "pieces": rows}
