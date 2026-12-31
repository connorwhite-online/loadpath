"""One orthographic view as a designer draws it: ink, outline, corners, inner lines.

    from loadpath.drawingview import read
    v = read("side.png")
    v.pieces       # lines and arcs round the outline, in order
    v.joints       # what happens between them: sharp, rounded (with a radius) or smooth

A line drawing is told from a shaded picture by how little of its own outline
is ink. The outline is then the middle of the outer stroke, and everything
measured here is held to `error`, half a stroke (at least `UNCERT_PX`): a corner
rounder than that is a radius, one tighter is sharp, because the pen cannot show
the difference.

Corners come from the shortest description of the outline: dynamic
programming over all splits into lines and arcs, each piece charged the log of
the number of samples per parameter (BIC) against its squared miss over
the outline's own scatter. No angle or window is chosen.

Hand-set sheets are skew. `level` turns a view about the picture's normal: top
and front onto their mirror axis, the side view onto its underside.

Checked on drawn polygons with known corners and radii (tests/test_drawingview.py)
and on US design patent sheets (docs/RESURFACE.md).
"""
from dataclasses import dataclass, field

import numpy as np

from .softedge import SHARP_DEGREES
from .viewlines import UNCERT_PX, segment_image

__all__ = ["View", "Piece", "Joint", "read", "level", "drop_details"]


TIP = 120.               # degrees a corner turns before the end of a pen line stops visibly short of it
DETAIL = 0.05            # share of a view's longer side under which feet, buttons and grooves are left out; a convention, reported


@dataclass
class Piece:
    """A line (radius inf) or an arc from a to b; points are the outline's own."""
    points: np.ndarray
    centre: np.ndarray = None
    radius: float = np.inf                       # signed: > 0 turns left (outward bulge on a counter-clockwise outline)
    direction: np.ndarray = None

    @property
    def length(self):
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum())

    def tangent(self, p):
        if self.centre is None:
            return self.direction
        r = p - self.centre
        return np.sign(self.radius) * np.array([-r[1], r[0]]) / np.linalg.norm(r)

    def distance(self, P):
        if self.centre is None:
            d = P - self.points.mean(0)
            return d[..., 0] * -self.direction[1] + d[..., 1] * self.direction[0]
        return np.linalg.norm(P - self.centre, axis=-1) - abs(self.radius)


@dataclass
class Joint:
    """Between piece i-1 and piece i. `radius` is 0 for a sharp corner, None for a smooth join."""
    at: np.ndarray
    turn: float                                  # degrees, > 0 on a corner that sticks out
    radius: float = None


@dataclass
class View:
    outline: np.ndarray                          # closed without repeat, right and up, counter-clockwise, px
    ink: np.ndarray = None                       # line art only: mask, rows down
    origin: np.ndarray = None                    # picture (column, row) of the outline's (0, 0)
    stroke: float = 0.
    tilt: float = 0.                             # degrees the view was turned to level it
    details: list = field(default_factory=list)
    pieces: list = None
    joints: list = None
    lopsided: float = 0.                         # px, how far the drawn outline is from its own mirror image (p99)
    shift: np.ndarray = field(default_factory=lambda: np.zeros(2))

    @property
    def error(self):
        return max(UNCERT_PX, self.stroke / 2)

    @property
    def tips(self):
        """(joint, piece before, piece after) where two long sides meet at a narrow point; the lips of a groove are no tip."""
        n = len(self.pieces or ())
        return [(j, self.pieces[i - 1], self.pieces[i]) for i, j in enumerate(self.joints or ()) if n > 2 and j.radius == 0 and j.turn > TIP
                and min(self.pieces[i - 1].length, self.pieces[i].length) > 20 * self.error]

    @property
    def box(self):
        """Lowest and highest corner of what is drawn. The middle of a pen line stops short of an acute corner, so
        there the crossing of the two sides counts."""
        P = np.vstack([self.outline] + [t[0].at for t in self.tips])
        return np.array([P.min(0), P.max(0)])

    def turned(self, P, back=False):
        a = np.radians(-self.tilt if back else self.tilt)
        return P @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])

    def near_ink(self, P):
        """Distance in px from points (in the levelled frame) to the nearest ink."""
        from scipy import ndimage as ndi
        if not hasattr(self, "_far"):
            self._far = ndi.distance_transform_edt(~self.ink)
        uv = self.turned(np.asarray(P, float) + self.shift, back=True) * [1, -1] + self.origin
        return ndi.map_coordinates(self._far, uv[:, ::-1].T, order=1, mode="nearest")


# ---------------------------------------------------------------- picture to outline

def _pixels(image):
    if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
        from PIL import Image
        image = np.asarray(Image.open(image).convert("RGBA"))
    return np.asarray(image)


def _ink(a):
    """The dark strokes of a line drawing, or None for a shaded picture or a mask."""
    if a.ndim != 3 or (a.shape[2] == 4 and (a[..., 3] < 128).mean() > 0.001):
        return None
    from skimage.filters import threshold_otsu
    grey = a[..., :3].astype(float).mean(2)
    if np.ptp(grey) == 0:
        return None
    ink = grey < threshold_otsu(grey)
    whole = segment_image(a)
    # a drawing is mostly paper inside its own outline, or its outline leaks and nothing is filled at all
    if (_not_paper(a) & whole).sum() > 0.5 * _closed(ink)[0].sum():
        return None
    return ink


def _not_paper(a):
    """Everything that is not background, holes left open."""
    rgb = a[..., :3].astype(float)
    edge = np.concatenate([rgb[:2].reshape(-1, 3), rgb[-2:].reshape(-1, 3), rgb[:, :2].reshape(-1, 3), rgb[:, -2:].reshape(-1, 3)])
    bg = np.median(edge, axis=0)
    far = np.linalg.norm(edge - bg, axis=1)
    return np.linalg.norm(rgb - bg, axis=2) > 6 * max(1.4826 * np.median(np.abs(far - np.median(far))), 1.)


def _biggest(m):
    from scipy import ndimage as ndi
    lab, n = ndi.label(m)
    return m if n < 2 else lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:]))


def _stroke(ink, solid):
    """Width of the outline's own stroke, px: how far ink runs inward from the edge."""
    from scipy import ndimage as ndi
    depth = ndi.distance_transform_edt(np.pad(solid, 1))[1:-1, 1:-1]
    share = [ink[(depth > d) & (depth <= d + 1)].mean() for d in range(int(min(60, depth.max())))]
    under = np.flatnonzero(np.asarray(share) < 0.5)
    return float(under[0]) if len(under) else float(len(share))


def _closed(ink):
    """The filled outline of line art. Pen gaps are bridged by the smallest
    closing after which twice as much changes nothing but the rim."""
    from scipy import ndimage as ndi

    def fill(r):
        if r == 0:
            return _biggest(ndi.binary_fill_holes(ink))
        pad = np.pad(ink, 2 * r)
        far = ndi.distance_transform_edt(~pad)
        m = ndi.binary_fill_holes(far <= r)
        m = ndi.distance_transform_edt(m) > r
        return _biggest((m | pad)[2 * r:-2 * r, 2 * r:-2 * r])

    r, now = 0, fill(0)
    while True:
        wider = max(1, 2 * r)
        then = fill(wider)
        rim = (now ^ ndi.binary_erosion(now)).sum()
        if then.sum() - now.sum() <= rim * wider or wider > min(ink.shape) / 8:
            return now, r
        r, now = wider, then


def _outline(solid, inset):
    """The outline of a mask, moved in by `inset`, counter-clockwise."""
    from shapely.geometry import Polygon
    from skimage.measure import find_contours

    loops = find_contours(np.pad(solid, 1).astype(float), 0.5)
    P = Polygon(max(loops, key=len)[:, ::-1] - 1).simplify(0.3)
    if inset:
        P = P.buffer(-inset, join_style="mitre")
        P = max(getattr(P, "geoms", [P]), key=lambda g: g.area)
    xy = np.asarray(P.exterior.coords)[:-1] * [1, -1]
    area = np.dot(xy[:, 0], np.roll(xy[:, 1], -1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], -1))
    return xy if area > 0 else xy[::-1]


def _spaced(P, step):
    """Closed polyline resampled evenly, about `step` apart."""
    Q = np.vstack([P, P[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    n = max(16, int(round(s[-1] / step)))
    t = np.arange(n) * s[-1] / n
    return np.column_stack([np.interp(t, s, Q[:, k]) for k in range(2)])


# ---------------------------------------------------------------- outline to pieces

def _split(P, error):
    """Break points of the shortest description of the closed run P (starts at a break)."""
    n = len(P)
    P = P - P.mean(0)
    # one more sample closes the run
    Q = np.vstack([P, P[:1]])
    x, y = Q.T
    r2 = x * x + y * y
    M = np.stack([np.ones(n + 1), x, y, x * x, x * y, y * y, r2 * x, r2 * y, r2, r2 * r2], 1)
    C = np.vstack([np.zeros(M.shape[1]), np.cumsum(M, 0)])
    best, back = np.full(n + 1, np.inf), np.zeros(n + 1, int)
    best[0] = 0
    toll = np.log(n)
    for j in range(1, n + 1):
        i = np.arange(max(0, j - n + 1), j)
        S = C[j + 1] - C[i]
        m = S[:, 0]
        mx, my = S[:, 1] / m, S[:, 2] / m
        a, b, c = S[:, 3] - m * mx * mx, S[:, 4] - m * mx * my, S[:, 5] - m * my * my
        line = np.maximum((a + c) / 2 - np.sqrt(((a - c) / 2) ** 2 + b * b), 0)
        # circle: least squares of x2 + y2 = p x + q y + s, over 2 R
        u, v = S[:, 6] - mx * S[:, 8], S[:, 7] - my * S[:, 8]
        det = np.where(a * c - b * b > 1e-9 * (a + c) ** 2, a * c - b * b, np.inf)
        p, q = (c * u - b * v) / det, (a * v - b * u) / det
        s = (S[:, 8] - p * S[:, 1] - q * S[:, 2]) / m
        miss = np.maximum(S[:, 9] - S[:, 8] ** 2 / m - p * u - q * v, 0)
        R2 = np.maximum(s + (p * p + q * q) / 4, 1e-9)
        arc = np.where(np.isfinite(det) & (m > 3), miss / (4 * R2), np.inf)
        cost = best[i] + np.minimum(line / error ** 2 + 2 * toll, arc / error ** 2 + 3 * toll)
        k = int(np.argmin(cost))
        best[j], back[j] = cost[k], i[k]
    cuts, j = [], n
    while j > 0:
        cuts.append(back[j])
        j = back[j]
    return np.array(cuts[::-1])


def _piece(P, error, toll):
    c = P.mean(0)
    d = np.linalg.svd(P - c, full_matrices=False)[2][0]
    d = d * np.sign(np.dot(P[-1] - P[0], d) or 1)
    line = Piece(P, direction=d)
    if len(P) < 4:
        return line
    A = np.column_stack([P - c, np.ones(len(P))])
    p = np.linalg.lstsq(A, ((P - c) ** 2).sum(1), rcond=None)[0]
    o, R = p[:2] / 2, np.sqrt(max(p[2] + (p[:2] ** 2).sum() / 4, 1e-12))
    if not np.isfinite(R) or R > 1e4 * np.ptp(P, axis=0).max():
        return line
    from scipy.optimize import least_squares
    got = least_squares(lambda q: np.hypot(*(P - c - q[:2]).T) - q[2], np.r_[o, R], x_scale=max(R, 1e-6)).x
    a = np.unwrap(np.arctan2(*(P - c - got[:2]).T[::-1]))
    arc = Piece(P, centre=c + got[:2], radius=float(np.sign(a[-1] - a[0]) * abs(got[2])))
    score = [(q.distance(P) ** 2).sum() / error ** 2 + k * toll for q, k in ((line, 2), (arc, 3))]
    return arc if score[1] < score[0] else line


def _meet(a, b, near):
    """Where two pieces, carried on, cross closest to `near`; None if they do not."""
    from shapely.geometry import LineString

    def carried(q):
        if q.centre is None:
            m = q.points.mean(0)
            t = np.abs((np.vstack([q.points, near]) - m) @ q.direction).max() * 4 + 1
            return LineString([m - t * q.direction, m + t * q.direction])
        t = np.linspace(0, 2 * np.pi, 721)
        return LineString(q.centre + abs(q.radius) * np.column_stack([np.cos(t), np.sin(t)]))

    X = carried(a).intersection(carried(b))
    P = [np.array(g.coords).mean(0) for g in getattr(X, "geoms", [X]) if not g.is_empty]
    return min(P, key=lambda p: np.linalg.norm(p - near)) if P else None


def _angle(t0, t1):
    return float(np.degrees(np.arctan2(t0[0] * t1[1] - t0[1] * t1[0], t0 @ t1)))


def _scatter(pieces):
    """The outline's wobble about its own pieces, as the error of one independent sample, px.
    A hand-guided pen drifts, so neighbouring samples err together: the variance
    is raised by the integrated autocorrelation of the misses."""
    R = [p.distance(p.points) for p in pieces if len(p.points) > 8]
    if not R:
        return 0.
    var = sum((r ** 2).sum() for r in R) / sum(map(len, R))
    run = 1.
    for lag in range(1, max(map(len, R)) // 2):
        c = sum((r[lag:] * r[:-lag]).sum() for r in R if len(r) > lag) / max(sum(len(r) - lag for r in R if len(r) > lag), 1)
        if c <= 0:
            break
        run += 2 * c / max(var, 1e-12)
    return float(np.sqrt(var * run))


def _rounding(P, at, inward, t0, t1, half, r):
    """Distance of points from a corner at `at` rounded by a tangent arc of radius r; the sides run along t0 and t1, `half` the turn between them."""
    d = P - (at + inward * r / np.cos(half))
    beside = [np.abs((P - at) @ np.array([-t[1], t[0]])) for t in (t0, t1)]
    spread = np.abs(np.arctan2(d @ np.array([-inward[1], inward[0]]), d @ -inward)) < half
    return np.where(spread, np.abs(np.hypot(*d.T) - r), np.minimum(*beside))


def describe(outline, error, raw=False):
    """Pieces and joints of a closed outline. An arc shorter than its longer
    neighbour, turning the corner between them, becomes a rounded joint: its
    neighbours are carried on to where they would have met."""
    perimeter = np.linalg.norm(np.diff(np.vstack([outline, outline[:1]]), axis=0), axis=1).sum()
    P = _spaced(outline, max(1., perimeter / 1200))
    tolerance, toll = error, np.log(len(P))

    def cut(P, error):
        for _ in range(2):                       # the second pass starts at a real break
            cuts = _split(P, error)
            P = np.roll(P, -cuts[min(1, len(cuts) - 1)], 0)
        cuts, ring = np.r_[_split(P, error), len(P)], np.vstack([P, P[:1]])
        return P, [_piece(ring[a:b + 1], error, toll) for a, b in zip(cuts[:-1], cuts[1:])]

    P, pieces = cut(P, tolerance)
    error = min(tolerance, max(0.5, _scatter(pieces)))
    P, pieces = cut(P, error)
    if len(pieces) < 2:
        return (pieces, [], P) if raw else (pieces, [])

    def corner(i, k):
        """Joint from piece i to piece k with whatever lies between left out."""
        near = pieces[(i + 1) % len(pieces)].points.mean(0) if (i + 1) % len(pieces) != k else pieces[k].points[0]
        at = _meet(pieces[i], pieces[k], near)
        return at, near

    n, keep, radius = len(pieces), [True] * len(pieces), {}
    for k in np.argsort([p.length for p in pieces]):
        p, i, j = pieces[k], (k - 1) % n, (k + 1) % n
        if n < 4 or p.centre is None or not (keep[i] and keep[j]) or p.length >= max(pieces[i].length, pieces[j].length):
            continue
        at, near = corner(i, j)
        if at is None:
            continue
        ends = [_angle(pieces[i].tangent(p.points[0]), p.tangent(p.points[0])), _angle(p.tangent(p.points[-1]), pieces[j].tangent(p.points[-1]))]
        turn = _angle(pieces[i].tangent(at), pieces[j].tangent(at))
        # most of the turn is the arc's own, on its own side, and the corner it stands for is close by
        if (abs(turn) > SHARP_DEGREES and np.sign(turn) == np.sign(p.radius) and np.abs(ends).sum() < abs(turn) / 2
                and np.linalg.norm(at - near) < p.length):
            # an arc that ends in a corner of its own is a side, not a rounding: the rounding would leave the drawn line
            t0, t1, half = pieces[i].tangent(at), pieces[j].tangent(at), np.radians(abs(turn)) / 2
            inward = (t1 - t0) / np.linalg.norm(t1 - t0)
            if np.abs(ends).max() > SHARP_DEGREES and _rounding(p.points, at, inward, t0, t1, half, abs(p.radius)).max() > 4 * tolerance:
                continue
            keep[k] = False
            radius[j] = abs(p.radius)
    # A corner a few strokes across can read as a chamfer or as a loose arc. Lay
    # the tangent arc through the same middle and keep whichever the samples follow closer.
    for k in np.argsort([p.length for p in pieces]):
        p, i, j = pieces[k], (k - 1) % n, (k + 1) % n
        if n < 5 or not (keep[i] and keep[j] and keep[k]) or p.length >= min(pieces[i].length, pieces[j].length):
            continue
        at, near = corner(i, j)
        if at is None or np.linalg.norm(at - near) >= p.length:
            continue
        t0, t1 = pieces[i].tangent(at), pieces[j].tangent(at)
        turn = np.radians(_angle(t0, t1))
        if not np.radians(SHARP_DEGREES) < abs(turn) < np.pi * 0.9:
            continue
        gap = np.linalg.norm(p.points - at, axis=1).min()
        r = gap / (1 / np.cos(turn / 2) - 1)
        inward = (t1 - t0) / np.linalg.norm(t1 - t0)
        miss = _rounding(p.points, at, inward, t0, t1, abs(turn) / 2, r)
        if (miss ** 2).mean() < (p.distance(p.points) ** 2).mean() or np.abs(miss).max() < tolerance:
            keep[k] = False
            radius[j] = r
    joints, left = [], [k for k in range(n) if keep[k]]
    for a, k in zip([left[-1]] + left[:-1], left):
        between = radius.get(k)
        near = pieces[k].points[0] if between is None else pieces[(k - 1) % n].points.mean(0)
        at = _meet(pieces[a], pieces[k], near)
        if at is None or (between is None and np.linalg.norm(at - near) > 10 * tolerance):
            at = pieces[k].points[0]
        turn = _angle(pieces[a].tangent(at), pieces[k].tangent(at))
        # the turn has to beat what the tolerance does to the shorter side's direction
        blur = np.degrees(np.arctan(2 * tolerance / min(pieces[a].length, pieces[k].length)))
        if between is not None:
            joints.append(Joint(at, turn, float(between) if between > 2 * tolerance else 0.))
        else:
            joints.append(Joint(at, turn, 0. if abs(turn) > max(SHARP_DEGREES, blur) else None))
    return ([pieces[k] for k in left], joints, P) if raw else ([pieces[k] for k in left], joints)


def _one_half(pieces, joints, P, axis, error):
    """The description made its own mirror image: the better described half,
    its reflection, and one piece across the middle at each end."""
    flip = np.array([-1., 1.]) if axis == 0 else np.array([1., -1.])
    n, toll, tries = len(pieces), np.log(len(P)), []
    at = np.array([j.at for j in joints])
    for sign in (1, -1):
        mine = at[:, axis] * sign > 2 * error
        firsts = [i for i in range(n) if mine[i] and not mine[i - 1]]
        if len(firsts) != 1:
            continue
        run = [k % n for k in range(firsts[0], firsts[0] + n) if mine[k % n]]
        half, side = [joints[k] for k in run], [pieces[k] for k in run[:-1]]
        cost = sum((p.distance(p.points) ** 2).sum() / error ** 2 + (2 if p.centre is None else 3) * toll for p in side)
        image = [Joint(j.at * flip, j.turn, j.radius) for j in half[::-1]]

        def across(a, b):
            """What the outline does from joint a, over the middle, to joint b."""
            k, m = (np.argmin(((P - q) ** 2).sum(1)) for q in (a.at, b.at))
            Q = np.roll(P, -k, 0)[:(m - k) % len(P) + 1]
            clear = [np.linalg.norm(Q - j.at, axis=1) > 1.5 * (j.radius or 0) * np.tan(np.radians(min(abs(j.turn), 150)) / 2) + error for j in (a, b)]
            Q = Q[clear[0] & clear[1]] if (clear[0] & clear[1]).sum() > 3 else np.array([a.at, b.at])
            q = _piece(Q, error, toll)
            line = Piece(np.array([a.at, b.at]), direction=(b.at - a.at) / np.linalg.norm(b.at - a.at))
            straight = q.centre is None or np.abs(line.distance(Q)).max() < 2 * error
            return line if straight else q

        def turned(p):
            c = None if p.centre is None else p.centre * flip
            return Piece(p.points[::-1] * flip, c, p.radius, None if p.direction is None else -p.direction * flip)

        out = side + [across(half[-1], image[0])] + [turned(p) for p in side[::-1]] + [across(image[-1], half[0])]
        marks = half + image
        tries.append((cost, out, marks))
    if not tries:
        return pieces, joints
    return min(tries, key=lambda t: t[0])[1:]


# ---------------------------------------------------------------- the whole view

def drop_details(outline, error, size):
    """Leave out what stands on the outline between two inside corners, or
    sinks into it between two outside ones, where it is narrower than `size` (or, raised, lower):
    feet, buttons, a cord, a groove. Returns the outline and what went."""
    gone, reach, whole = [], np.ptp(outline, axis=0).max(), _spaced(outline, 1.)
    for _ in range(50):
        pieces, joints, P = describe(outline, error, raw=True)
        m = len(joints)
        found = None
        turns = np.array([0 if j.radius is None else np.sign(j.turn) for j in joints])
        centre_of = np.array([j.at for j in joints]) if m else np.zeros((0, 2))
        for a in range(m):
            for span in range(2, min(m - 1, 14)):
                b = (a + span) % m
                if turns[a] == 0 or turns[a] != turns[b]:
                    continue
                A, B = centre_of[a], centre_of[b]
                chord = np.linalg.norm(B - A)
                first = np.argmin(((P - pieces[a].points[0]) ** 2).sum(1))
                last = np.argmin(((P - pieces[b].points[0]) ** 2).sum(1))
                run = np.roll(P, -first, 0)[:(last - first) % len(P) + 1]
                along = (B - A) / max(chord, 1e-9)
                off = (run - A) @ np.array([along[1], -along[0]])          # > 0 outside a counter-clockwise outline
                off = off if turns[a] < 0 else -off
                if off.min() < -2 * error or off.max() < error or (min(chord, off.max()) if turns[a] < 0 else chord) > size:
                    continue
                if turns[a] < 0 and chord > size:    # steps peeled off one by one must not add up to more than one detail
                    k, l = (np.argmin(((whole - q) ** 2).sum(1)) for q in (A, B))
                    was = np.roll(whole, -k, 0)[:(l - k) % len(whole) + 1]
                    if ((was - A) @ np.array([along[1], -along[0]])).max() > size:
                        continue
                if chord > reach / 2:                # a plinth or a lid, not a detail
                    continue
                key = -chord
                if found is None or key < found[0]:
                    rest = np.roll(P, -last, 0)[1:(first - last) % len(P)]
                    found = key, a, run, chord, float(off.max()), np.vstack([B[None], rest, A[None]])
        if found is None:
            break
        _, a, run, chord, high, outline = found
        gone.append({"kind": "raised" if turns[a] < 0 else "sunk", "at": run.mean(0).tolist(), "widthPx": float(chord), "heightPx": high})
    return outline, gone


def _mirror(P):
    """The turn (degrees) and axis that make a closed outline its own mirror image about a level axis."""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    Q = _spaced(P, max(1., np.ptp(P, axis=0).max() / 300))
    Q = Q - (Q.min(0) + Q.max(0)) / 2

    def off(p, full=False):
        a = np.radians(p[0])
        R = Q @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) - [0, p[1]]
        d = cKDTree(R).query(R * [1, -1])[0]
        return d if full else float(np.minimum(d, np.percentile(d, 90)).mean())      # a cord or a lever on one side may stick out

    got = min((minimize(off, [a, 0.], method="Nelder-Mead", options={"initial_simplex": [[a, 0], [a + 1, 0], [a, np.ptp(Q[:, 1]) / 50]], "xatol": 1e-2})
               for a in (-2., 0., 2.)), key=lambda g: g.fun)
    return float(got.x[0]), got.fun


def mirrored(P, kind):
    """The mean of a closed outline and its mirror image, and how far each point lay from the image."""
    from scipy.spatial import cKDTree
    axis = 1 if kind == "top" else 0
    flip = np.array([1, -1]) if axis else np.array([-1, 1])
    Q = _spaced(P, max(1., np.ptp(P, axis=0).max() / 800))
    # the axis itself: the shift that brings the two closest
    for _ in range(20):
        d, i = cKDTree(Q * flip).query(Q)
        near = d <= np.percentile(d, 90)
        shift = (Q - Q[i] * flip)[near, axis].mean() / 2
        Q[:, axis] -= shift
        if abs(shift) < 1e-3:
            break
    d, i = cKDTree(Q * flip).query(Q)
    return (Q + Q[i] * flip) / 2, d


def level(view, kind):
    """Turn a view upright: `top` and `front` by their mirror axis, `side` by what it stands on."""
    P = view.outline
    if kind in ("top", "front"):
        turn = _mirror(P if kind == "top" else P[:, ::-1] * [1, -1])[0]
    else:
        from scipy.spatial import ConvexHull
        H = P[ConvexHull(P).vertices]
        D = np.roll(H, -1, 0) - H
        mid = P.mean(0)[0]
        under = [d for h, d in zip(H, D) if d[0] > 0 and h[0] <= mid < h[0] + d[0]]
        turn = -float(np.degrees(np.arctan2(under[0][1], under[0][0]))) if under else 0.
    # a sheet pasted askew, not a sloping product
    view.tilt = turn if abs(turn) < SHARP_DEGREES else 0.
    view.outline = view.turned(P)
    return view


def read(image, kind="side", outline=None, detail=None):
    """One view. `kind` (side, top, front) says how to level a drawing; `detail` is the size below which
    raised and sunk details are left out, as a share of the view's longer side (None: 1/20 in a line drawing, kept in a picture)."""
    if outline is not None:
        from .outlinefit import _contour
        xy = _contour(None, outline)[:-1] * [1, -1]
        area = np.dot(xy[:, 0], np.roll(xy[:, 1], -1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], -1))
        v = View(xy if area > 0 else xy[::-1])
    else:
        a = _pixels(image)
        ink = _ink(a)
        if ink is None:
            from .outlinefit import _contour
            _contour(a, None)                    # refuses a cut-off or many-part silhouette
            v = View(_outline(segment_image(a), 0.))
        else:
            solid = _closed(ink)[0]
            if solid[[0, -1]].any() or solid[:, [0, -1]].any():
                raise ValueError("expected one complete view with paper on all sides")
            w = _stroke(ink, solid)
            v = View(_outline(solid, w / 2), ink, np.zeros(2), w)
            level(v, kind)
            detail = DETAIL if detail is None else detail
    if detail:
        v.outline, v.details = drop_details(v.outline, v.error, detail * np.ptp(v.outline, axis=0).max())
        if v.ink is not None and v.details:      # a button or a cord skews the axis too
            v.outline, v.tilt = v.turned(v.outline, back=True), 0.
            level(v, kind)
    return described(v, kind)


def described(v, kind):
    """Fill in a levelled view's pieces and joints; drawn `top` and `front` views (a pen `stroke` is known) become their own mirror image."""
    if v.stroke and kind != "side":
        shift = v.outline
        v.outline, d = mirrored(v.outline, kind)
        v.lopsided = float(np.percentile(d, 99))
        axis = 1 if kind == "top" else 0
        v.shift = np.zeros(2)
        v.shift[axis] = (shift.min(0) + shift.max(0))[axis] / 2 - (v.outline.min(0) + v.outline.max(0))[axis] / 2
    v.pieces, v.joints, P = describe(v.outline, v.error, raw=True)
    for j, a, b in v.tips:
        # two lines meeting at a narrow tip cross somewhere along it: the drawing itself shows where it ends
        ahead = a.tangent(j.at) - b.tangent(j.at)
        ahead = ahead / np.linalg.norm(ahead)
        j.at = j.at + max(0., ((P - j.at) @ ahead)[np.linalg.norm(P - j.at, axis=1) < 10 * v.error].max(initial=0.)) * ahead
    if v.stroke and kind != "side" and v.joints:
        mid = (v.outline.min(0) + v.outline.max(0)) / 2
        v.outline, v.shift = v.outline - mid, v.shift + mid
        for p in v.pieces:
            p.points, p.centre = p.points - mid, None if p.centre is None else p.centre - mid
        for j in v.joints:
            j.at = j.at - mid
        v.pieces, v.joints = _one_half(v.pieces, v.joints, P - mid, 1 if kind == "top" else 0, v.error)
    return v
