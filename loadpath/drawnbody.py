"""Three drawn views to a solid with the edges the drawing shows.

`viewfit` lays one smooth skin and cannot have an edge. Here the outlines read
by `drawingview` are cut at their corners into the runs that make a product's
walls: top, underside, two sides and two ends. Each wall is seen edge-on in two
views, and is the sum of those two curves (a surface of translation):

    top    y = a(z) from the side view + b(x) from the front view - max b
    side   x = w(z) from the top view  + d(y) from the front view - max d
    end    z = e(y) from the side view + p(x) from the top view   - max p

which is an exact B-spline, meets both outlines, and lets a sloping top carry its crown
and its chamfers with it. The walls are carried on past their corners and
cut each other, so an edge is the exact crossing of two walls and as sharp as drawn.

Where a wall turns outward corners in both views (a chamfer along the sides and a slope at
the ends), summing would count the two drops twice. The longest piece is then the
wall and every run beyond an outward corner is a cut of its own, summed only with the other
view's longest piece: the hip where two such runs meet is their crossing.

A corner drawn round becomes a curvature-continuous blend whose middle
lies on the drawn arc: in the curve itself where the wall turns, on the solid's
edge where two walls meet.

Assumed: what no view shows edge-on follows the sums above. Two views cannot say
otherwise; `viewmatch` looks for the resulting edges among the lines drawn inside the views.
"""
import numpy as np

__all__ = ["build", "silhouettes"]

GRIP = np.array([0., 0.35, 0.70])                # blend poles along the setback; any that keep the comb single-humped serve
SHARE = ((1 - GRIP) @ [1, 5, 10]) / 32           # how much of the setback the blend's middle keeps


# ---------------------------------------------------------------- plane curves, as quintic Beziers

def _bezier(P, t):
    from math import comb
    t = np.asarray(t, float)[:, None]
    return sum(comb(5, k) * t ** k * (1 - t) ** (5 - k) * P[k] for k in range(6))


def _basis(t):
    from math import comb
    t = np.asarray(t, float)
    return np.stack([comb(5, k) * t ** k * (1 - t) ** (5 - k) for k in range(6)], 1)


def _line(a, b):
    return np.linspace(a, b, 6)


def _fit(Q, tolerance):
    """Quintic pieces through both ends of a run of points, as few as meet the tolerance, joined with four derivatives."""
    from scipy.interpolate import BSpline, insert

    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    s /= s[-1]
    for spans in (1, 2, 4, 8, 16):
        kv = np.r_[[0.] * 5, np.linspace(0, 1, spans + 1), [1.] * 5]
        B = BSpline.design_matrix(s, kv, 5).toarray()
        n = B.shape[1]
        D = np.diff(np.eye(n), 3, axis=0) * 1e-3
        ends = np.zeros((n, 2))
        ends[0], ends[-1] = Q[0], Q[-1]
        A, R = np.vstack([B, D])[:, 1:-1], np.vstack([Q, np.zeros((len(D), 2))]) - np.vstack([B, D]) @ ends
        ends[1:-1] = np.linalg.lstsq(A, R, rcond=None)[0]
        if np.linalg.norm(B @ ends - Q, axis=1).max() <= tolerance or spans == 16:
            break
    tck = (kv, ends.T, 5)
    for x in np.linspace(0, 1, spans + 1)[1:-1]:
        tck = insert(x, tck, m=4)
    c = np.asarray(tck[1]).T
    return [c[5 * i:5 * i + 6] for i in range(spans)]


def _part(P, a, b):
    t = np.linspace(0, 1, 6)
    return np.linalg.solve(_basis(t), _bezier(P, a + (b - a) * t))


def _end(P, last):
    """Unit tangent and signed curvature at an end of a quintic."""
    d1, d2 = (5 * (P[5] - P[4]), 20 * (P[5] - 2 * P[4] + P[3])) if last else (5 * (P[1] - P[0]), 20 * (P[2] - 2 * P[1] + P[0]))
    v = np.linalg.norm(d1)
    return d1 / v, (d1[0] * d2[1] - d1[1] * d2[0]) / v ** 3


def _length(P):
    return float(np.linalg.norm(np.diff(_bezier(P, np.linspace(0, 1, 33)), axis=0), axis=1).sum())


def _round(before, after, radius):
    """Replace the corner between two pieces by a blend with their tangent and curvature at both ends."""
    from scipy.optimize import brentq
    at = before[-1]
    t0, t1 = _end(before, True)[0], _end(after, False)[0]
    half = np.arccos(np.clip(t0 @ t1, -1, 1)) / 2
    s = radius * (1 / np.cos(half) - 1) / (SHARE * 2 * np.sin(half))
    s = min(s, 0.9 * np.linalg.norm(before[0] - at), 0.9 * np.linalg.norm(after[-1] - at))
    a = brentq(lambda t: np.linalg.norm(_bezier(before, [t])[0] - at) - s, 0, 1)
    b = brentq(lambda t: np.linalg.norm(_bezier(after, [t])[0] - at) - s, 0, 1)
    before, after = _part(before, 0, a), _part(after, b, 1)
    (u, k), (v, q) = _end(before, True), _end(after, False)
    h = GRIP * s
    n = lambda t: np.array([-t[1], t[0]])                                     # noqa: E731
    return before, np.array([before[-1], before[-1] + h[1] * u, before[-1] + h[2] * u + 1.25 * k * h[1] ** 2 * n(u),
                             after[0] - h[2] * v + 1.25 * q * h[1] ** 2 * n(v), after[0] - h[1] * v, after[0]]), after


class Run:
    """Consecutive outline pieces and the corners between them, mm."""

    def __init__(self, segments, corners):
        self.segments, self.corners = segments, corners            # corners[i] between segments i and i+1: (radius, turn)

    def lengths(self):
        return [sum(map(_length, s)) for s in self.segments]

    def __getitem__(self, cut):
        return Run(self.segments[cut], self.corners[cut.start:max(cut.start, cut.stop - 1)])

    def curves(self, reach):
        """Quintic pieces with the drawn radii laid in, carried on by `reach` at both ends."""
        S = [list(s) for s in self.segments]
        for i, (radius, _) in enumerate(self.corners):
            if radius:
                S[i][-1], mid, S[i + 1][0] = _round(S[i][-1], S[i + 1][0], radius)
                S[i].append(mid)
        out = [c for s in S for c in s]
        for last in (False, True):
            k = -1 if last else 0
            t, _ = _end(out[k], last)
            if np.abs((out[k] - out[k][0]) @ np.array([-t[1], t[0]])).max() >= 1e-9 * reach:
                # the same curve a little past its corner, so that a drafted or crowned neighbour still cuts this face
                out[k] = _part(out[k], 0, 1.1) if last else _part(out[k], -0.1, 1)
                t, _ = _end(out[k], last)
            tip = out[k][k] + (t if last else -t) * reach
            straight = np.abs((out[k] - out[k][0]) @ np.array([-t[1], t[0]])).max() < 1e-9 * reach
            if straight:
                out[k] = _line(out[k][0], tip) if last else _line(tip, out[k][-1])
            else:
                out.insert(len(out) if last else 0, _line(out[k][k], tip) if last else _line(tip, out[k][k]))
        return out


# ---------------------------------------------------------------- outlines to runs

def _walls(view, scale):
    """The outline cut into right, upper, left and lower runs, each counter-clockwise, and the four corners between
    them (radius, mm): right-upper, upper-left, left-lower, lower-right. `scale` maps px to mm by axis."""
    n = len(view.pieces)
    if n < 2:
        raise ValueError("a round outline has no walls")
    at = np.array([j.at for j in view.joints]) * scale
    size = float(np.mean(scale))
    segments = []
    for i, p in enumerate(view.pieces):
        a, b = at[i], at[(i + 1) % n]
        if p.centre is None:
            segments.append([_line(a, b)])
            continue
        u, v = (np.arctan2(*(q / scale - p.centre)[::-1]) for q in (a, b))
        turn = (v - u) % (2 * np.pi) if p.radius > 0 else -((u - v) % (2 * np.pi))
        Q = (p.centre + abs(p.radius) * np.column_stack([np.cos(w := u + turn * np.linspace(0, 1, 65)), np.sin(w)])) * scale
        ease = np.linspace(0, 1, 65)[:, None]
        segments.append([Q + (1 - ease) * (a - Q[0]) + ease * (b - Q[-1])])
    # one curve for pieces that run on smoothly
    start = next((i for i, j in enumerate(view.joints) if j.radius is not None), None)
    if start is None:
        raise ValueError("an outline with no corner has no walls")
    runs, corners = [], []
    for i in np.roll(np.arange(n), -start):
        j = view.joints[i]
        if j.radius is None:
            Q = [q if len(q) > 6 else _bezier(q, np.linspace(0, 1, 65)) for q in (runs[-1][0], segments[i][0])]
            runs[-1] = [np.vstack([Q[0][:-1], Q[1]])]
        else:
            runs.append(segments[i])
            corners.append((j.radius * size, j.turn))
    fine = view.error * size
    runs = [_fit(s[0], fine) if len(s[0]) > 6 else s for s in runs]
    n = len(runs)
    ends = np.array([[r[0][0], r[-1][-1]] for r in runs])
    chord = ends[:, 1] - ends[:, 0]
    upright = np.abs(chord[:, 1]) > np.abs(chord[:, 0])
    kinds = {}
    for name, sign in (("right", 1), ("left", -1)):
        far = np.array([max((_bezier(b, np.linspace(0, 1, 9))[:, 0] * sign).max() for b in r) for r in runs])
        facing = upright & (chord[:, 1] * sign > 0)
        best = np.flatnonzero(facing & (far >= far.max() - 2 * view.error * size))
        if not len(best):
            raise ValueError(f"the outline comes to a point at its {name}: not a form with walls")
        k = best[np.argmax(np.abs(chord[best, 1]))]
        lo = hi = k
        while facing[(hi + 1) % n] and hi + 1 - lo < n:
            hi += 1
        while facing[(lo - 1) % n] and hi - lo + 1 < n:
            lo -= 1
        kinds[name] = lo % n, hi % n
    if kinds["right"] == kinds["left"]:
        raise ValueError("the outline has no top or underside")

    def take(a, b):
        idx = [(a + k) % n for k in range((b - a) % n + 1)]
        return Run([runs[i] for i in idx], [corners[i] for i in idx[1:]])

    (r0, r1), (l0, l1) = kinds["right"], kinds["left"]
    if (l0 - r1) % n < 2 or (r0 - l1) % n < 2:
        raise ValueError("the outline has no top or underside")
    walls = {"right": take(r0, r1), "upper": take(r1 + 1, l0 - 1), "left": take(l0, l1), "lower": take(l1 + 1, r0 - 1)}
    between = {"right-upper": corners[(r1 + 1) % n], "upper-left": corners[l0],
               "left-lower": corners[(l1 + 1) % n], "lower-right": corners[r0]}
    return walls, between


def _cuts(A, B):
    """Split two runs of one wall into the sums that cut it: (A part, B part, which of the two is a run beyond a corner, that corner)."""
    if len(A.segments) == 1 or len(B.segments) == 1:
        return [(A, B, None, None)]
    core, beyond = [], []
    for R in (A, B):
        k = int(np.argmax(R.lengths()))
        lo, hi, out = 0, len(R.segments), []
        if k + 1 < hi and R.corners[k][1] > 0:
            out.append((R[k + 1:hi], R.corners[k]))
            hi = k + 1
        if k > 0 and R.corners[k - 1][1] > 0:
            out.append((R[0:k], R.corners[k - 1]))
            lo = k
        core.append(R[lo:hi])
        beyond.append(out)
    return ([(core[0], core[1], None, None)] + [(r, core[1], "A", c) for r, c in beyond[0]]
            + [(core[0], r, "B", c) for r, c in beyond[1]])


def _flip(run, axis):
    """The mirror image, still walked the same way round."""
    f = np.array([-1., 1.]) if axis == 0 else np.array([1., -1.])
    return Run([[c[::-1] * f for c in s[::-1]] for s in run.segments[::-1]], run.corners[::-1])


def _even(run, axis, error):
    """A run made its own mirror image across the axis coordinate = 0. A middle
    within `error` (mm) of level is level."""
    from scipy.optimize import brentq

    other = _flip(run, axis)
    ends = lambda r: np.array([s[-1][-1] for s in r.segments])                # noqa: E731
    if ([len(s) for s in run.segments] == [len(s) for s in other.segments]
            and np.linalg.norm(ends(run) - ends(other), axis=1).max() <= 4 * error):
        return Run([[(a + b) / 2 for a, b in zip(s, t)] for s, t in zip(run.segments, other.segments)],
                   [((a[0] + b[0]) / 2 if a[0] and b[0] else 0., (a[1] + b[1]) / 2) for a, b in zip(run.corners, other.corners)])
    # the two halves were read differently: the plainer one stands for both
    tries = []
    for r in (run, other):
        i, j, c = next(((i, j, c) for i, s in enumerate(r.segments) for j, c in enumerate(s)
                        if c[0, axis] * c[-1, axis] <= 0 and c[0, axis] != c[-1, axis]), (None,) * 3)
        if c is None:
            raise ValueError("a wall does not reach the middle plane")
        t = brentq(lambda t: _bezier(c, [t])[0, axis], 0, 1)
        s = r.segments[i]
        if np.linalg.norm(_bezier(c, [t])[0] - s[0][0]) <= 2 * error and i:       # a corner on the middle itself
            half = Run(r.segments[:i], r.corners[:i - 1])
            gap = half.segments[-1][-1][-1]
            half.segments[-1] = half.segments[-1][:-1] + [half.segments[-1][-1] - np.linspace(0, 1, 6)[:, None] * gap * np.eye(2)[axis]]
        else:
            half = Run(r.segments[:i] + [s[:j] + ([_part(c, 0, t)] if t > 1e-9 else [])], r.corners[:i])
        rest, mid = _flip(half, axis), half.segments[-1]
        across = mid[0][0], rest.segments[0][-1][-1]
        if len(mid) == 1 and np.ptp(mid[0][:, 1 - axis]) <= 2 * error:
            middle = [_line(*across)]                                       # a straight middle stays one level line
        else:
            middle = mid + rest.segments[0]
        tries.append(Run(half.segments[:-1] + [middle] + rest.segments[1:], half.corners + rest.corners))
    return min(tries, key=lambda r: len(r.segments))


# ---------------------------------------------------------------- walls to a solid

def _sheet(A, B, place, reach):
    """The sum of two runs as sewn faces; flat ones as planes."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCP.gp import gp_Pnt
    from .surfacing import Surface, sew
    faces = []
    for a in A.curves(reach):
        for b in B.curves(reach):
            P = place(a[:, None], b[None])
            c, n = P[0, 0], np.cross(P[-1, 0] - P[0, 0], P[0, -1] - P[0, 0])
            if np.abs((P - c) @ (n / np.linalg.norm(n))).max() < 1e-9 * reach:
                loop = BRepBuilderAPI_MakePolygon()
                for q in (P[0, 0], P[-1, 0], P[-1, -1], P[0, -1]):
                    loop.Add(gp_Pnt(*map(float, q)))
                loop.Close()
                faces.append(BRepBuilderAPI_MakeFace(loop.Wire(), True).Face())
            else:
                faces.append(Surface(P, 5, 5).face())
    return sew(faces) if len(faces) > 1 else faces[0]


def _split(solid, sheet, inside):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Splitter
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.OCP.collections import List_TopoDS_Shape
    from OCP.TopAbs import TopAbs_IN
    from . import booleans
    a, t = List_TopoDS_Shape(), List_TopoDS_Shape()
    a.Append(solid)
    t.Append(sheet)
    op = BRepAlgoAPI_Splitter()
    op.SetArguments(a)
    op.SetTools(t)
    op.Build()
    parts = booleans.solids(op.Shape())
    for s in parts:
        if BRepClass3d_SolidClassifier(s, gp_Pnt(*map(float, inside)), 1e-6).State() == TopAbs_IN:
            return s, len(parts) > 1
    raise ValueError("a wall passes through the middle of the body")


def _place(kind, top):
    """Sum of an A curve and a B curve as points (x, y, z); `top` is the B run's extreme, which the A curve already holds."""
    if kind == "level":                          # A (z, y), B (x, y)
        return lambda a, b: np.stack(np.broadcast_arrays(b[..., 0], a[..., 1] + b[..., 1] - top, a[..., 0]), -1)
    if kind == "side":                           # A (z, x), B (x, y)
        return lambda a, b: np.stack(np.broadcast_arrays(a[..., 1] + b[..., 0] - top, b[..., 1], a[..., 0]), -1)
    return lambda a, b: np.stack(np.broadcast_arrays(b[..., 1], a[..., 1], a[..., 0] + b[..., 0] - top), -1)     # A (z, y), B (z, x)


def build(side, top, front, length):
    """Views read by `drawingview` to a solid, x width, y height, z length, centred on the outlines' extents.
    Returns (solid, report)."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt

    def framed(view, scale):
        """A copy in mm about the middle of its corners' extents."""
        import copy
        v = copy.deepcopy(view)
        mid = (view.outline.min(0) + view.outline.max(0)) / 2
        for p in v.pieces:
            p.points = p.points - mid
            if p.centre is not None:
                p.centre = p.centre - mid
        for j in v.joints:
            j.at = j.at - mid
        return _walls(v, np.asarray(scale, float))

    size = {n: np.ptp(v.outline, axis=0) for n, v in (("side", side), ("top", top), ("front", front))}
    s, t = length / size["side"][0], length / size["top"][0]
    width, height = size["top"][1] * t, size["side"][1] * s
    S, cs = framed(side, [s, s])
    T, ct = framed(top, [t, t])
    F, cf = framed(front, [width / size["front"][0], height / size["front"][1]])
    ef, et = front.error * width / size["front"][0], top.error * t
    F = {"upper": _even(F["upper"], 0, ef), "lower": _even(F["lower"], 0, ef), "right": F["right"]}
    T = {"right": _even(T["right"], 1, et), "left": _even(T["left"], 1, et), "upper": T["upper"]}
    # each B curve counts from the outline's own extreme: its corner may lie further out where a round is drawn
    walls = {
        "top": ("level", S["upper"], F["upper"], height / 2),
        "bottom": ("level", S["lower"], F["lower"], -height / 2),
        "side": ("side", T["upper"], F["right"], width / 2),
        "end": ("end", S["right"], T["right"], length / 2),
        "start": ("end", S["left"], T["left"], -length / 2),
    }
    corner = {frozenset(k): r for k, r in {
        ("top", "side"): cf["right-upper"], ("bottom", "side"): cf["lower-right"],
        ("top", "end"): cs["right-upper"], ("top", "start"): cs["upper-left"],
        ("bottom", "start"): cs["left-lower"], ("bottom", "end"): cs["lower-right"],
        ("side", "end"): ct["right-upper"], ("side", "start"): ct["upper-left"]}.items()}
    box = np.array([width, height, length])
    reach = 2 * float(np.linalg.norm(box))
    lo = -0.55 * box
    solid = BRepPrimAPI_MakeBox(gp_Pnt(*map(float, lo)), gp_Pnt(*map(float, -lo))).Solid()
    sheets = []
    for name, (kind, A, B, ext) in walls.items():
        for k, (a, b, beyond, radius) in enumerate(_cuts(A, B)):
            sheet = _sheet(a, b, _place(kind, ext), reach)
            solid, cut = _split(solid, sheet, [0, 0, 0])
            sheets.append((name, k, beyond, radius or (0., 0.), sheet))
            if kind == "side":
                sheet = _mirror(sheet)
                solid, cut = _split(solid, sheet, [0, 0, 0])
                sheets.append((name, k, beyond, radius or (0., 0.), sheet))
    rep = {"sizeMm": box.tolist(), "walls": {n: len(_cuts(w[1], w[2])) for n, w in walls.items()}}
    return _soften(solid, sheets, corner, rep, max(side.error * s, et, ef))


def _mirror(shape):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf
    t = gp_Trsf()
    t.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)))
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def _soften(solid, sheets, corner, rep, error):
    """Blend the edges whose corner is drawn round, each with its own drawn radius."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.gp import gp_Pnt
    from . import booleans, softedge, vertexblend

    def cuts_at(p):
        v = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, p))).Vertex()
        near = [(BRepExtrema_DistShapeShape(v, s[-1]).Value(), s) for s in sheets]
        return [s for d, s in near if d < 1e-4]

    def drawn(at):
        """The radius (0 is sharp) and turn a view gives the edge through a point."""
        got = cuts_at(at)
        names = sorted({s[0] for s in got})
        if len(names) == 2:
            return corner.get(frozenset(names), (0., 0.))
        if len(names) == 1 and len(got) >= 2:
            r = [s[3] for s in got if s[2]]
            return min(r) if r else (0., 0.)
        return 0., 0.

    edges = [(e, _middle(e)) for e in softedge.edge_list(solid) if softedge._sharp(solid, e)]
    want = [(m, *drawn(m)) for _, m in edges]
    rep["edges"] = {"sharp": sum(w[1] == 0 for w in want), "rounded": sum(w[1] > 0 for w in want)}
    rep["blends"] = []
    # what shows is how far the blend's middle stays off the corner's two walls
    depth = lambda r, turn: r * (1 - np.cos(np.radians(turn) / 2))            # noqa: E731
    # a radius is read from the gap it leaves at the corner, r (1 / cos - 1), so the drawing's error is worth more
    # radius at a shallow corner; radii that could be the same are the same
    doubt = lambda turn: error / (1 / np.cos(np.radians(turn) / 2) - 1)       # noqa: E731
    want = sorted(((depth(r, abs(t)), r, m, doubt(abs(t))) for m, r, t in want if r > 0), key=lambda w: -w[1])
    groups = []
    for w in want:
        groups[-1].append(w) if groups and groups[-1][0][1] - w[1] <= groups[-1][0][3] + w[3] else groups.append([w])
    middle = 1 - float(vertexblend._shape(90.).section(np.array([0.5]))[0, 0])      # of `round_edges`'s section, setback 1
    found = lambda body, g: [k for k, e in enumerate(softedge.edge_list(body))                      # noqa: E731
                             if softedge._sharp(body, e) and _on(e, [w[2] for w in g])]
    mean = lambda g, k: float(np.mean([w[k] for w in g]))                                             # noqa: E731
    why = None
    for order in (groups, groups[::-1])[:len(groups)]:          # one radius after another; which first can matter at a shared corner
        body, done = solid, []
        for g in order:
            pick = found(body, g)
            body, got = vertexblend.round_edges(body, pick, mean(g, 0) / middle) if pick else (body, {"failed": "no edge left"})
            if got.get("failed"):
                why = why or got["failed"]
                break
            done.append({"radiusMm": mean(g, 1), "edges": len(pick), "how": "curvature continuous"})
        else:
            rep["blends"] = done
            return booleans.solids(body)[0], rep
    # rolling balls, every radius in one go
    radii = {k: mean(g, 1) for g in groups for k in found(solid, g)}
    out, got = softedge.soften(solid, list(radii), radii)
    rep["blends"] = [{"radiusMm": mean(g, 1), "edges": len(g), "how": "rolling ball"} for g in groups]
    rep["whyNotContinuous"], rep["leftSharp"] = why, got["skipped"]
    return booleans.solids(out)[0], rep


def _middle(edge):
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    c = BRepAdaptor_Curve(edge)
    p = c.Value((c.FirstParameter() + c.LastParameter()) / 2)
    return np.array([p.X(), p.Y(), p.Z()])


def _on(edge, marks):
    """Whether an edge of the part-blended solid is one of the marked ones (a blend shortens an edge but leaves its line)."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.gp import gp_Pnt
    return any(BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, m))).Vertex(), edge).Value() < 1e-4 for m in marks)


# ---------------------------------------------------------------- reading it back

def silhouettes(shape, chord=0.05):
    """Side (z, y), top (z, x) and front (x, y) outlines of a solid."""
    import shapely
    from .surfacing import mesh
    m = mesh(shape, chord, 0.1)
    out = {}
    for name, axes in (("side", [2, 1]), ("top", [2, 0]), ("front", [0, 1])):
        t = m.triangles[..., axes]
        u, v = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        a = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) * (-1 if name == "top" else 1)      # the half that faces the eye covers it
        whole = shapely.union_all(shapely.buffer(shapely.polygons(t[a > 1e-9]), 1e-6, join_style="mitre"))
        whole = max(getattr(whole, "geoms", [whole]), key=lambda g: g.area)
        out[name] = np.asarray(whole.exterior.coords)[:-1]
    return out
