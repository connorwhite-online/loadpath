"""Handles and spouts on a turned body, from line drawings: mugs, jugs, pots.

The end view of such a body is a circle with arms sticking out of it. The widest circle inside the outline is
the body, what stands past it on either side is an arm. The side view then splits the same way: a turned body
is its own mirror image about the axis, so what has no image is an arm. `split` finds both and `arms` makes each arm from
the two views that show it, its side shape run across and its end view's shape run along the axis, and the common part kept.

What two views cannot say is assumed, and the report lists it:
the sides of an arm are flat (a strap), and the widest closed area inside an arm that keeps clear of its rim is a
through hole. A stretch where arms cover the body on both sides is taken at the body's full
radius, and only if the line of the body is drawn there.

Checked on US design patent drawings (docs/RESURFACE.md, "Edges and line drawings") and the known form `mug` of
`evals/surfaces/views.py`.
"""
import numpy as np

__all__ = ["split", "arms", "body_with_arms"]


def _raw(image):
    """A line drawing's outline as drawn: no levelling, no mirror image, no details left out."""
    from .drawingview import View, _closed, _ink, _outline, _pixels, _stroke
    ink = _ink(_pixels(image))
    if ink is None:
        raise ValueError("expected a line drawing")
    solid = _closed(ink)[0]
    w = _stroke(ink, solid)
    return View(_outline(solid, w / 2), ink, np.zeros(2), w)


def _circle(view):
    """Middle and radius (px) of the widest circle in the outline, fitted to the stretches that follow it, and the share of the way round they cover."""
    from scipy.optimize import least_squares
    from shapely import Polygon, maximum_inscribed_circle
    from .drawingview import _spaced
    P = _spaced(view.outline, 1.)
    line = np.asarray(maximum_inscribed_circle(Polygon(view.outline).buffer(0), 0.5).coords)
    c, r = line[0], float(np.linalg.norm(line[1] - line[0]))
    for _ in range(10):
        miss = np.linalg.norm(P - c, axis=1) - r
        near = np.abs(miss) <= 2 * view.error
        x = least_squares(lambda x: np.linalg.norm(P[near] - x[:2], axis=1) - x[2], [*c, r]).x
        done = np.abs(x - [*c, r]).max() < 1e-3
        c, r = x[:2], float(x[2])
        if done:
            break
    a = np.arctan2(*(P[near] - c).T[::-1])
    return c, r, len(np.unique(np.floor(np.degrees(a)))) / 360


def _pieces(shape, least):
    """The parts of a polygon wider than twice `least`, without the slivers between."""
    import shapely
    out = []
    for g in getattr(shape, "geoms", [shape]):
        if g.geom_type != "Polygon":
            continue
        core = g.buffer(-least)
        for k in getattr(core, "geoms", [core]):
            if not k.is_empty:
                m = shapely.intersection(k.buffer(1.5 * least, join_style="mitre"), g)
                out.append(max(getattr(m, "geoms", [m]), key=lambda q: q.area))
    return out


def _flipped(polygon, y):
    from shapely import affinity
    return affinity.scale(polygon, 1, -1, origin=(0, y))


def _axis(view, guess, reach):
    """Height and tilt (degrees) of the line about which most of the outline is its own mirror image."""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    from .drawingview import SHARP_DEGREES, _spaced
    P = _spaced(view.outline, max(1., view.error / 2))
    mid = P.mean(0)
    tree, e = cKDTree(P), view.error

    def score(x, wide):
        a = np.radians(x[1])
        n = np.array([-np.sin(a), np.cos(a)])
        d = (P - mid) @ n - x[0]
        far = tree.query(P - 2 * d[:, None] * n)[0]
        return -np.exp(-(far / wide) ** 2 / 2).mean()

    best = min(((y, t) for y in np.arange(-reach, reach + e, e) for t in np.arange(-2, 2.1, 0.5)), key=lambda x: score((guess - mid[1] + x[0], x[1]), 2 * e))
    x = minimize(score, (guess - mid[1] + best[0], best[1]), args=(e,), method="Nelder-Mead", options={"initial_simplex": [
        (guess - mid[1] + best[0], best[1]), (guess - mid[1] + best[0] + e, best[1]), (guess - mid[1] + best[0], best[1] + 0.3)]}).x
    if abs(x[1]) > SHARP_DEGREES:
        raise ValueError("the side view's axis does not lie along its length")
    return mid, x


def split(side, front):
    """`side`: the view along the axis's length, `front`: the view along the axis, as pictures.
    Returns None when the front view is no circle with arms, else a dict in px of each view, axis at height 0:
    `side`, `front` (levelled `View`s), `body` (the side view of the body alone), `radius`, `up`/`down` arms, each {side, holes, front}."""
    import shapely
    from shapely.geometry import Point, Polygon, box
    from .drawingview import DETAIL, View, described
    from .drawnhollow import _around, _grown, _paper, _polygon
    F = _raw(front)
    c, r, round_ = _circle(F)
    e = F.error
    out = _pieces(Polygon(F.outline).buffer(0) - Point(c).buffer(r + e, 128), e)
    out = [g for g in out if np.linalg.norm(np.asarray(g.exterior.coords) - c, axis=1).max() - r > DETAIL * 2 * r]
    if not out:
        return None
    # each arm's share of the way round, at the circle
    under = []
    for g in out:
        w = np.asarray(g.centroid.coords)[0] - c
        q = np.asarray(shapely.intersection(g, Point(c).buffer(r + 4 * e)).convex_hull.exterior.coords) @ [-w[1], w[0]] / np.linalg.norm(w)
        under.append(np.arcsin(min(1., np.ptp(q) / 2 / r)) / np.pi)
    if max(under) > 0.25 or round_ + sum(under) < 1 - DETAIL:           # an outline that merely holds a circle
        return None
    if len(out) > 2:
        raise ValueError(f"the end view shows {len(out)} arms: only a handle and a spout, in one plane with the axis, are read")
    ways = [np.asarray(g.centroid.coords)[0] - c for g in out]
    main = ways[int(np.argmax([np.linalg.norm(w) for w in ways]))]
    if len(ways) == 2:
        other = ways[0] if ways[1] is main else ways[1]
        off = np.degrees(np.arccos(np.clip(main @ other / np.linalg.norm(main) / np.linalg.norm(other), -1, 1)))
        # the far one's middle may stray by the outline's error at its own distance
        if abs(180 - off) > np.degrees(4 * e / np.linalg.norm(other)):
            raise ValueError(f"the end view's two arms stand {off:.0f} degrees apart: the side view cannot show both edge-on")
        main = main / np.linalg.norm(main) - other / np.linalg.norm(other)
    # turn the main arm up
    F.tilt = 90 - float(np.degrees(np.arctan2(main[1], main[0])))
    P = F.turned(F.outline)
    c = F.turned(c[None])[0]
    F.outline, F.shift = P - c, F.shift + c
    top, low = F.outline[:, 1].max(), -F.outline[:, 1].min()

    S = _raw(side)
    lo, hi = S.outline.min(0), S.outline.max(0)
    k = (hi[1] - lo[1]) / (top + low)
    tries = []
    for flip in (False, True):
        guess = hi[1] - (low if flip else top) * k
        mid, x = _axis(S, guess, 2 * DETAIL * r * k)
        tries.append((abs(mid[1] + x[0] - guess), flip, mid, x))
    _, flip, mid, x = min(tries, key=lambda t: t[0])
    if flip:
        F.tilt += 180
        F.outline, F.shift = -F.outline, -F.shift
    S.tilt = -float(x[1])
    on = S.turned((mid + x[0] * np.array([-np.sin(np.radians(x[1])), np.cos(np.radians(x[1]))]))[None])[0]
    S.outline, S.shift = S.turned(S.outline) - [0, on[1]], np.array([0, on[1]])
    whole = Polygon(S.outline).buffer(0)
    far = 2 * float(np.abs(S.outline).max())
    R = r * k
    body = shapely.intersection(whole, _flipped(whole, 0))
    body = max(getattr(body, "geoms", [body]), key=lambda g: g.area)
    widest = body.bounds[3]
    slack = 2 * (S.error + F.error * k)
    over = shapely.intersection(body, box(-far, R + slack, far, far))    # arms on both sides
    body = max(_pieces(shapely.intersection(body, box(-far, -min(R, widest), far, min(R, widest))), S.error), key=lambda g: g.area)
    half = body.bounds[3]
    if half < R - slack - DETAIL * 2 * R:
        raise ValueError(f"the views disagree: the body is {2 * half / np.ptp(S.outline[:, 0]):.2f} lengths wide from the side, {2 * R / np.ptp(S.outline[:, 0]):.2f} from the end")
    if over.area > 0:
        # the body's own line has to be drawn across them
        q = np.linspace(over.bounds[0], over.bounds[2], 200)
        drawn = min(float((S.near_ink(np.column_stack([q, np.full(200, s * half)])) <= slack).mean()) for s in (1, -1))
        if drawn < 0.5:
            raise ValueError(f"arms cover the body on both sides and its own edge is not drawn between them (found {drawn:.0%} of it)")
    left = _pieces(whole - body.buffer(S.error, join_style="mitre"), S.error)
    body = _between(body, S, [g for g in left if np.abs(np.asarray(g.exterior.coords)[:, 1]).max() - half > slack])
    half = body.bounds[3]
    # the end view's circle and arms, each brought to the size the side view gives them
    share = half / (r * k)
    if abs(share - 1) > DETAIL:
        raise ValueError(f"the views disagree: the body is {half / k:.0f} px in radius by the side view and {r:.0f} px in the end view, against the same arms")
    F.outline = _fitted(F.outline, r, e, share, {1: S.outline[:, 1].max() / k, -1: -S.outline[:, 1].min() / k})
    r = r * share
    B = View(_around(body), S.ink, S.origin, S.stroke, S.tilt, shift=S.shift.copy())
    described(B, "top")
    found = {"side": S, "front": F, "body": B, "bodyPolygon": body, "radius": r, "ratio": k, "apart": abs(share - 1)}
    cells, wide, _, corner = _paper(S)
    for name, s in (("up", 1), ("down", -1)):
        plan = [g for g in _pieces(Polygon(F.outline).buffer(0) - Point(0, 0).buffer(r + e, 128), e)
                if s * g.centroid.y > 0 and max(s * g.bounds[1], s * g.bounds[3]) - r > DETAIL * 2 * r]
        rise = [g for g in left if s * g.centroid.y > 0 and np.abs(np.asarray(g.exterior.coords)[:, 1]).max() - half > DETAIL * 2 * half]
        if len(plan) != len(rise):
            raise ValueError(f"the end view shows {len(plan)} arm{'s' * (len(plan) != 1)} on one side, the side view {len(rise)}")
        if not plan:
            continue
        arm = rise[0]
        rim = shapely.LinearRing(S.outline)
        holes = []
        for i in np.flatnonzero(wide > 4 * S.stroke) + 1:
            rows, cols = np.nonzero(cells == i)
            at = np.column_stack([cols, rows]) + corner
            if not arm.buffer(2 * S.error).contains(Point(at.mean(0))) and not arm.contains(Point(at[len(at) // 2])):
                continue
            from scipy import ndimage as ndi
            loop = Polygon(_grown(_polygon(ndi.binary_fill_holes(cells == i)), S.stroke / 2) + corner).buffer(0)
            if shapely.intersection(loop, arm).area > 0.9 * loop.area and loop.distance(rim) > 2 * S.stroke:
                holes.append(loop)
        found[name] = {"side": arm, "hole": max(holes, key=lambda g: g.area) if holes else None, "front": plan[0]}
    return found


def _between(body, view, arms):
    """`body` is what the side view and its mirror image share. Half way to what they cover together is the fairer line; next to
    and under the arms, where they differ for another reason, the shift on either side is carried across."""
    from scipy.spatial import cKDTree
    from shapely.geometry import Polygon
    from .drawingview import _spaced
    from .drawnhollow import _around
    P = _spaced(_around(body), 1.)
    O = _spaced(view.outline, 0.5)
    ds = np.maximum(cKDTree(O).query(P)[0], cKDTree(O * [1, -1]).query(P)[0])
    free = np.ones(len(P), bool)
    for a in arms:
        free &= (P[:, 0] < a.bounds[0] - 4 * view.error) | (P[:, 0] > a.bounds[2] + 4 * view.error) | (np.abs(P[:, 1]) < 0.8 * body.bounds[3])
    free &= ds <= 4 * view.error
    if free.sum() < 3:
        return body
    n = len(P)
    ds = np.interp(np.arange(n), np.flatnonzero(free), ds[free], period=n)
    w = max(3, int(4 * view.error)) | 1
    ds = np.convolve(np.r_[ds[-w:], ds, ds[:w]], np.ones(w) / w, "same")[w:-w]
    t = np.roll(P, -w // 2, 0) - np.roll(P, w // 2, 0)
    out = np.column_stack([t[:, 1], -t[:, 0]]) / np.linalg.norm(t, axis=1)[:, None]
    g = Polygon(P + out * ds[:, None] / 2).buffer(0)
    return max(getattr(g, "geoms", [g]), key=lambda q: q.area)


def _fitted(P, r, error, share, reach):
    """The end view with its circle scaled by `share` about the middle and the arms' tips brought to `reach` (by side)."""
    from .drawingview import DETAIL
    y = P[:, 1]
    arm = np.linalg.norm(P, axis=1) > r + error
    out = P * share
    for s in (1, -1):
        beyond = s * y > r + DETAIL * 2 * r
        if beyond.any():
            m = arm & (s * y > 0) & (np.abs(P[:, 0]) <= np.abs(P[beyond, 0]).max() + 4 * error)
            tip = (s * y[m]).max()
            foot = np.sqrt(np.maximum(r * r - P[m, 0] ** 2, 0))
            out[m] = np.column_stack([P[m, 0], s * (reach[s] - (tip - s * y[m]) * (reach[s] - foot * share) / (tip - foot))])
    return out


def _rooted(arm, body, deep, near):
    """An arm's shape carried on into the body it grows from, straight towards the axis. `near`: how far apart the two drawn lines may lie."""
    import shapely
    from shapely import affinity
    s = 1 if arm.centroid.y > 0 else -1
    n = max(2, int(np.ceil(deep / 2)))
    foot = shapely.intersection(arm, body.buffer(near))
    down = shapely.union_all([affinity.translate(foot, 0, -s * d) for d in np.linspace(0, deep, n)])
    g = shapely.union(arm, down).buffer(0.5, join_style="mitre").buffer(-0.5, join_style="mitre")
    return max(getattr(g, "geoms", [g]), key=lambda q: q.area)


def _flush(arm, body, error):
    """The ends (-1, 1) of the body that an arm ends flush with. A straight edge is as tall two errors in as four; a curve
    that only touches the end plane grows by root two."""
    x, y = np.asarray(arm.exterior.segmentize(1.).coords).T
    out = []
    for sign, end, edge in ((-1, body.bounds[0], x.min()), (1, body.bounds[2], x.max())):
        tall = [np.ptp(y[np.abs(x - edge) <= n * error]) for n in (2, 4)]
        if abs(edge - end) <= 4 * error and tall[1] < 1.2 * tall[0]:
            out.append(sign)
    return out


def _tool(polygon, view, scale, plane, reach, kind="side"):
    """The straight-sided solid of a drawn shape, its line read as straight pieces and arcs."""
    from .drawnhollow import _around, _described, _prism
    P = _around(polygon)
    v = _described(P, view, kind)
    if kind == "front":                                                 # read about its own middle
        v.shift[1] = (P[:, 1].min() + P[:, 1].max()) / 2
        return _prism(v, scale, plane, reach, v.shift[1] / scale)
    return _prism(v, scale, plane, reach)


def arms(solid, found, length):
    """Fuse the arms on to the turned body, which stands about the axis with its length centred on 0. Returns (solid, report)."""
    import shapely
    from shapely import affinity
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    from shapely.geometry import Point, box
    from . import booleans
    from .drawnhollow import _moved
    S, F = found["side"], found["front"]
    k = np.ptp(S.outline[:, 0]) / length
    kf = k / found["ratio"]
    body = found["bodyPolygon"]
    middle = (body.bounds[0] + body.bounds[2]) / 2 / k
    ends = [float(q[2]) for q in booleans.box(solid)]                # as built, which the described profile leaves a hair off as drawn
    report = []
    for name in ("up", "down"):
        if name not in found:
            continue
        a = found[name]
        half = (a["front"].bounds[2] - a["front"].bounds[0]) / 2
        r = found["radius"]
        if half >= r:
            raise ValueError("an arm as wide as the body is not an arm")
        # as deep as the round body falls away under the arm's edges, and the lines' own error
        deep = r - np.sqrt(r * r - half * half)
        side = _rooted(a["side"], body, deep * found["ratio"] + 4 * S.error, 4 * S.error)
        inner = min(abs(side.bounds[1]), abs(side.bounds[3])) / found["ratio"]      # the body may be narrower here than the circle in the end view
        plan = _rooted(a["front"], Point(0, 0).buffer(r, 128), r - inner + 4 * F.error, 4 * F.error)
        # the end view shows only the farthest reach; how far each station goes is the side view's
        sign = 1 if name == "up" else -1
        high = max(abs(plan.bounds[1]), abs(plan.bounds[3]))
        tip = shapely.intersection(plan, box(-r, sign * high - 2 * F.error, r, sign * high + 2 * F.error))
        plan = shapely.union_all([plan] + [affinity.translate(tip, 0, sign * d) for d in np.arange(1, 8 * F.error)])
        reach, across = 0.75 * length, 1.5 * half / kf                  # past both ends, and past the arm's own width
        before = booleans.volume(solid)
        lo = hi = 2 * length
        for sign in _flush(a["side"], body, S.error):
            # two hand-drawn lines for one plane are too close to join: the arm takes the body's own end
            edge = side.bounds[0] if sign < 0 else side.bounds[2]
            strip = shapely.intersection(side, box(edge - 4 * S.error, -1e6, edge + 4 * S.error, 1e6))
            side = shapely.union_all([side] + [affinity.translate(strip, sign * d) for d in np.arange(1, 8 * S.error)])
            lo, hi = (-ends[0], hi) if sign < 0 else (lo, ends[1])
        tool = _moved(_tool(side, S, k, "zy", across), -middle)
        if a["hole"] is not None:
            hole = a["hole"]
            if hole.distance(body) <= 2 * S.error + S.stroke:           # one line for both: the hole's floor is the body
                hole = _rooted(hole, body, deep * found["ratio"] + 8 * S.error, 2 * S.error + S.stroke)
            tool = booleans.sure(booleans.cut(tool, _moved(_tool(hole, S, k, "zy", across), -middle)))
        tool = booleans.sure(booleans.common(tool, _tool(plan, F, kf, "xy", reach, "front")))
        if min(lo, hi) < 2 * length:
            tool = booleans.sure(booleans.common(tool, BRepPrimAPI_MakeBox(gp_Pnt(-2 * length, -2 * length, -lo), gp_Pnt(2 * length, 2 * length, hi)).Shape()))
        whole = booleans.solids(booleans.sure(booleans.fuse(solid, tool)))
        if len(whole) != 1 or booleans.volume(whole[0]) <= before * (1 + 1e-6):
            raise RuntimeError("the arm did not join the body")
        solid = whole[0]
        report.append({"side": name, "wideMm": 2 * half / kf, "reachMm": float(max(abs(a["side"].bounds[1]), abs(a["side"].bounds[3])) / k),
                       "hole": a["hole"] is not None})
    return solid, report


def _section(image, found):
    """A lengthwise section's drawing cut down to the body, which stands in it as it does in the side view."""
    from shapely import affinity
    from shapely.geometry import Polygon
    from .drawingview import DETAIL, View
    from .drawnhollow import _around
    S = found["side"]
    v = _raw(image)
    a, b = np.ptp(v.outline, axis=0), np.ptp(S.outline, axis=0)
    k = a[0] / b[0]
    if abs(a[1] / b[1] / k - 1) > DETAIL:
        raise ValueError(f"the section view is {abs(a[1] / b[1] / k - 1):.0%} off the side view's proportions: broken short, or not a lengthwise section")
    drawn = Polygon(v.outline).buffer(0)
    best = None
    for s in (1, -1):                                                   # seen from either side
        place = lambda g: affinity.translate(affinity.scale(g, k, s * k, origin=(0, 0)), *(v.outline.min(0) - [S.outline[:, 0].min() * k, (s * S.outline[:, 1] * k).min()]))  # noqa: E731
        miss = drawn.symmetric_difference(place(Polygon(S.outline).buffer(0))).area / drawn.area
        if best is None or miss < best[0]:
            best = miss, place(found["bodyPolygon"])
    if best[0] > DETAIL:
        raise ValueError(f"the section view's outline is not the side view's ({best[0]:.0%} of its area apart)")
    return View(_around(best[1]), v.ink, v.origin, v.stroke)


def body_with_arms(side, front, length, section=None):
    """The whole of it: (solid centred on its own box, views, scale px per mm, report), or None when the end view is no circle with arms."""
    from . import booleans, drawnround
    from .drawingview import View
    from .drawnhollow import _moved, hollowed
    found = split(side, front)
    if found is None:
        return None
    S, F, B = found["side"], found["front"], found["body"]
    k = np.ptp(S.outline[:, 0]) / length
    kf = k / found["ratio"]
    t = np.linspace(0, 2 * np.pi, 721)[:-1]
    long = np.ptp(B.outline[:, 0]) / k
    solid, built = drawnround.turned(B, None, View(found["radius"] * np.column_stack([np.cos(t), np.sin(t)]), stroke=F.stroke), long)
    solid, built["arms"] = arms(solid, found, length)
    hollow = None
    if section is not None:
        solid, hollow = hollowed(solid, _section(section, found), {"side": B}, None, long, True)
        solid = booleans.solids(solid)[0]
    x0, _, x1, _ = found["bodyPolygon"].bounds
    box = S.box.mean(0)
    built["sizeMm"] = [2 * found["radius"] / kf, float(np.ptp(S.outline[:, 1]) / k), float(length)]
    solid = _moved(solid, ((x0 + x1) / 2 - box[0]) / k, -box[1] / k)
    built["bodyAgainstArms"] = found["apart"]
    F.ink = None                                                        # its outline has been fitted, its inner lines have not
    return solid, {"side": S, "front": F}, {"side": np.full(2, k), "front": np.full(2, kf)}, built, hollow
