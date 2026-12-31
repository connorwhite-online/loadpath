"""
Recesses and openings that follow the surface: `pocket`.

A region outlined on the skin (a closed 3D polyline lying on it: a lamp, a
grille, a window) is cut to `depth` with the floor parallel to the skin, not
a flat-bottomed prism that leaves a thick lip on one side and a hole through
the other on a curved fascia. With `depth=None` the outline is cut right
through (an opening).

Method, all exact booleans (through `booleans`, so each step is checked and
reported): the material within `depth` of the skin along `direction` is the
body minus a copy of itself shifted `depth` back along `-direction`; the
pocket is that skin layer inside a tool prism built on the outline, tapered
by `draft` degrees so the walls lean in toward the floor. The floor is thus
the skin translated by `depth`.

    body, rep = pocket(body, lamp_outline, depth=3.0, direction=(0, -1, 0), draft=5)

`direction` points into the part (for a front fascia seen from the front,
the car's rearward axis). Depth is measured along `direction`, as in a CAD
cut-extrude, so on a slope the depth normal to the skin is `depth * cos`
of the slope angle; the walls' draft is measured from `direction`. The
walls start at the outline's outermost point, so a tilted outline gets
its draft from that edge.

The outline is points on a curve, not a polygon: a smooth curve is laid through
them, broken at corners (a turn over `CORNER_DEGREES`) and at straights much longer
than the points either side. As a 48-point polygon a round lamp had 48 flat wall
faces and 48 creases of 7.5 degrees. Give a corner that should stay soft enough points.

`pocket_many` cuts many outlines at one depth through one shared skin layer;
`groove` is `groove.groove`.

`depth=None` cuts along `direction` through everything the outline's prism
crosses: right for a hollow body or shell, but on a solid body it bores right
through (CarBody: 405,000 mm3 gone), so use a depth there.

Assumptions: the outline is close to planar once projected along
`direction` (an outline that folds back on itself in that view gives an
invalid tool and is reported); the skin is a graph over the outline in that
view. Checked on a sphere: removed volume = outline area x depth to 0.3 %
(tests/test_recess.py). On CarBody's nose a 60 x 20 mm ellipse at 2 mm and
8 degrees removed 1,724 mm3 (ellipse area x depth = 1,885 before draft), 60 s.
"""
from __future__ import annotations

import numpy as np

from . import booleans as B

CORNER_DEGREES = 30.0                  # a turn this sharp is a corner; a smooth outline needs 12 points a turn or more
OUTLINE_DEGREE = 7                     # as smooth as the blends laid on the walls (vertexblend.DEGREE)


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _frame(d):
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = _unit(np.cross(d, a))
    return u, np.cross(d, u)


def _pieces(xy):
    """The closed outline as smooth runs: [(points, corner before, corner after)], or one
    closed run [(points, None, None)]. The outline breaks at corners and at both ends of
    a straight much longer than its neighbours (a slot's side between sampled ends: a curve through
    all of it would bulge)."""
    n = len(xy)
    d = np.roll(xy, -1, 0) - xy                               # segment k runs from point k to k + 1
    L = np.linalg.norm(d, axis=1)
    back = np.roll(d, 1, 0)
    turn = np.degrees(np.abs(np.arctan2(back[:, 0] * d[:, 1] - back[:, 1] * d[:, 0], (back * d).sum(1))))
    corner = turn > CORNER_DEGREES
    near = np.minimum(np.roll(L, 1), np.roll(L, -1))
    straight = L > 3 * near
    split = corner | straight | np.roll(straight, 1)
    at = np.flatnonzero(split)
    if not len(at):
        return [(xy, None, None)]
    out = []
    for a, b in zip(at, np.r_[at[1:], at[0] + n]):
        P = xy[np.arange(a, b + 1) % n]
        chord = P[-1] - P[0]
        off = np.abs((P - P[0]) @ [-chord[1], chord[0]])
        if off.max() <= 1e-9 * (chord @ chord):              # sampled straight: its ends say it all
            P = P[[0, -1]]
        out.append((P, bool(corner[a]), bool(corner[b % n])))
    return out


def _smooth(P, before, after, t0=None, t1=None):
    """A smooth curve through P: closed when `before` is None, else straight on into its
    neighbour (that tangent, no curvature) where it does not end at a corner."""
    from scipy.interpolate import make_interp_spline
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if len(P) == 2:
        return make_interp_spline(s, P, k=1), s
    k = OUTLINE_DEGREE if len(P) > 3 else 5
    if before is None:
        c = make_interp_spline(s, P, k=k, bc_type="periodic")
        ends = [(m, c(s[0], m)) for m in range(1, k // 2 + 1)]
        return make_interp_spline(s, P, k=k, bc_type=(ends, ends)), s          # the same curve, clamped at the seam
    zero = np.zeros(2)
    free = [(m, zero) for m in range(k // 2 + 1, k)]
    on = [(2, zero), (k - 2, zero)]
    return make_interp_spline(s, P, k=k, bc_type=(free if before else [(1, t0), *on], free if after else [(1, t1), *on])), s


def _runs(xy):
    """Each run of the outline as (curve, its knots in arc order, corner before, corner after)."""
    pieces = _pieces(xy)
    if pieces[0][1] is None:
        P = np.vstack([pieces[0][0], pieces[0][0][:1]])
        return [(*_smooth(P, None, None), None, None)]

    def way(k, end):
        """The tangent a run takes from its neighbour k: a straight's own, else the mean of the two chords."""
        P = pieces[k % len(pieces)][0]
        return _unit(P[-1] - P[-2] if end else P[1] - P[0])
    out = []
    for k, (P, b, a) in enumerate(pieces):
        if len(P) == 2:
            out.append((*_smooth(P, True, True), b, a))
            continue
        t0 = way(k - 1, True) if len(pieces[k - 1][0]) == 2 else _unit(way(k - 1, True) + way(k, False))
        t1 = way(k + 1, False) if len(pieces[(k + 1) % len(pieces)][0]) == 2 else _unit(way(k + 1, False) + way(k, True))
        out.append((*_smooth(P, b, a, t0, t1), b, a))
    return out


def _inset(runs, amount):
    """The runs moved inward by `amount` mm (the outline winds counter-clockwise), cut or
    carried on to meet at the corners. Exact for straights; along a curved run the
    end that a corner takes off is spread over the run."""
    from scipy.interpolate import make_interp_spline
    out, n = [], len(runs)

    def tangent(c, x):
        return _unit(c(x, 1))
    for k, (c, s, b, a) in enumerate(runs):
        lo, hi = s[0], s[-1]
        cut = []
        for corner, here, there in ((b, tangent(c, lo), tangent(runs[k - 1][0], runs[k - 1][1][-1])),
                                    (a, tangent(c, hi), tangent(runs[(k + 1) % n][0], runs[(k + 1) % n][1][0]))):
            half = 0.0
            if corner:
                first, second = (there, here) if len(cut) == 0 else (here, there)
                half = 0.5 * np.arctan2(first[0] * second[1] - first[1] * second[0], first @ second)
            cut.append(amount * np.tan(half))
        if hi - lo <= cut[0] + cut[1]:
            raise ValueError("the draft closes a side of the outline")
        x = lo + cut[0] + (s - lo) / (hi - lo) * (hi - lo - cut[0] - cut[1])
        if len(s) == 2:
            P = c(np.array([lo + cut[0], hi - cut[1]]))
            t = tangent(c, lo)
            out.append((*_smooth(P + amount * np.array([-t[1], t[0]]), True, True), b, a))
            continue
        x = np.unique(np.concatenate([x[:-1] + f * np.diff(x) for f in (0, 1 / 3, 2 / 3)] + [x[-1:]]))
        t = c(x, 1)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        P = c(x) + amount * np.c_[-t[:, 1], t[:, 0]]
        q = lo + (x - x[0]) / (x[-1] - x[0]) * (hi - lo)
        if b is None:
            P[-1] = P[0]
            e = _smooth(P, None, None)[0]
            q = np.unique(e.t)
        else:
            e = make_interp_spline(q, P, k=min(OUTLINE_DEGREE, len(q) - 1 - len(q) % 2))
        out.append((e, q, b, a))
    return out


def _wire(edges):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeWire
    mk = BRepBuilderAPI_MakeWire()
    for e in edges:
        mk.Add(e)
    return mk.Wire()


def _edges(runs, level, d, u, v):
    """The runs as a closed chain of edges at height `level` along d."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeVertex
    from OCP.Geom import Geom_BSplineCurve
    from OCP.gp import gp_Pnt
    from OCP.OCP.collections import Array1_double, Array1_gp_Pnt, Array1_int

    def lift(p):
        return gp_Pnt(*map(float, p[0] * u + p[1] * v + level * d))
    starts = [c(s[0]) for c, s, *_ in runs]
    V = [BRepBuilderAPI_MakeVertex(lift(p)).Vertex() for p in starts]
    out = []
    for k, (c, s, *_) in enumerate(runs):
        if len(s) == 2:
            out.append(BRepBuilderAPI_MakeEdge(V[k], V[(k + 1) % len(runs)]).Edge())
            continue
        poles = c.c.copy()
        poles[-1] = starts[(k + 1) % len(runs)]
        t, m = np.unique(c.t, return_counts=True)
        P, K, M = Array1_gp_Pnt(1, len(poles)), Array1_double(1, len(t)), Array1_int(1, len(t))
        for i, p in enumerate(poles, 1):
            P.SetValue(i, lift(p))
        for i in range(len(t)):
            K.SetValue(i + 1, float(t[i]))
            M.SetValue(i + 1, int(m[i]))
        curve = Geom_BSplineCurve(P, K, M, int(c.k))
        out.append(BRepBuilderAPI_MakeEdge(curve, V[k], V[(k + 1) % len(runs)], float(t[0]), float(t[-1])).Edge())
    return out


def _tool(outline, d, depth_below, draft, clearance, top=None):
    """A prism on the outline from `clearance` above its outermost point (`top`,
    if the skin's own is known) to `depth_below` past it, tapered by `draft` degrees below that point."""
    u, v = _frame(d)
    P = np.asarray(outline, float)
    top = float((P @ d).min()) if top is None else top
    runs = _runs(np.c_[P @ u, P @ v])
    bottom = top + depth_below
    inset = np.tan(np.radians(draft)) * depth_below
    if inset <= 1e-9:
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
        from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
        from OCP.gp import gp_Vec
        face = BRepBuilderAPI_MakeFace(_wire(_edges(runs, top - clearance, d, u, v)), True).Face()
        return BRepPrimAPI_MakePrism(face, gp_Vec(*map(float, d * (clearance + depth_below)))).Shape()
    return _loft([_edges(r, level, d, u, v) for r, level in ((runs, top - clearance), (runs, top), (_inset(runs, inset), bottom))])


def _loft(rings):
    """The solid between closed chains of matching edges, stacked: a plane between two straight
    edges (a loft's own ruled spline there costs every later step), a ruled face between two curves."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.BRepFill import BRepFill
    from OCP.GeomAbs import GeomAbs_Line
    from OCP.TopoDS import TopoDS

    sew = BRepBuilderAPI_Sewing(1e-6)
    for ring in (rings[0], rings[-1]):
        sew.Add(BRepBuilderAPI_MakeFace(_wire(ring), True).Face())
    for a, b in zip(rings[:-1], rings[1:]):
        for e, f in zip(a, b):
            ca, cb = BRepAdaptor_Curve(e), BRepAdaptor_Curve(f)
            if ca.GetType() == GeomAbs_Line == cb.GetType():
                quad = BRepBuilderAPI_MakePolygon()
                for c, t in ((ca, ca.FirstParameter()), (ca, ca.LastParameter()), (cb, cb.LastParameter()), (cb, cb.FirstParameter())):
                    quad.Add(c.Value(t))
                quad.Close()
                sew.Add(BRepBuilderAPI_MakeFace(quad.Wire(), True).Face())
            else:
                sew.Add(BRepFill.Face_s(e, f))
    sew.Perform()
    out = BRepBuilderAPI_MakeSolid(TopoDS.Shell(sew.SewedShape())).Solid()
    if B.volume(out) < 0:
        out.Reverse()
    return out


def _translate(shape, vec):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf, gp_Vec
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(*map(float, vec)))
    return BRepBuilderAPI_Transform(B._shape(shape), t, True).Shape()


def _prepare(body, outline, d, project):
    """The outline wound counter-clockwise in the view (the tool's faces then
    point outward whatever way it was drawn), and, with `project`, with its
    heights taken from the skin along `d` instead of trusted."""
    P = np.asarray(outline, float)
    if project:
        from .groove import project_curve
        hit, _, rep = project_curve(body, P, d)
        if not rep["ok"]:
            return None, f"{len(rep['missed'])} outline points have no skin along direction"
        P = hit
    u, v = _frame(d)
    x, y = P @ u, P @ v
    if 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
        P = P[::-1]
    return P, None


def _apart(shape, points):
    """Distance of each point from the shape's skin."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS_Compound
    skin, b = TopoDS_Compound(), BRep_Builder()              # the faces alone: a point inside a solid is at distance 0
    b.MakeCompound(skin)
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        b.Add(skin, ex.Current())
        ex.Next()
    return np.array([BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, p))).Vertex(), skin).Value() for p in points])


def _soften(res, body, shifted, piece, top, floor):
    """The recess's own edges blended with curvature continuity (`vertexblend`): its floor and
    upright corners by `floor`, then its rim by `top`. Returns (shape, reports)."""
    from . import vertexblend as V
    reps = []
    near = 1e-5 * B.size(body)

    def pick(shape, want):
        solid = V._Solid(B.solids(shape)[0])
        turned = {e: t for e in solid.edges if (t := solid.turn(e)) is not None and t[0] > V.SHARP_DEGREES}
        mid = {e: solid.curve(e, [np.mean(solid.range(e))])[0][0] for e in turned}
        ids = [e for e, g in zip(mid, _apart(piece, mid.values())) if g < near]     # the edges this cut made
        on_skin = _apart(body, [mid[e] for e in ids]) < near
        return [solid.edges[e] for e, k in zip(ids, on_skin) if k == want]
    if floor and shifted is not None:
        res, r = V.round_edges(res, pick(res, False), floor)
        reps.append(dict(r, edges_of="floor"))
        if not r["ok"]:
            return res, reps
    if top:
        res, r = V.round_edges(res, pick(res, True), top)
        reps.append(dict(r, edges_of="rim"))
    return res, reps


def _finish(body, res, rep, shifted, piece, top, floor):
    """The cut's result with its edges blended, or `body` unchanged if a blend fails."""
    if not rep["ok"] or not (top or floor):
        return res, rep
    from .vertexblend import _Fail
    try:
        out, blends = _soften(res, body, shifted, piece, top, floor)
    except _Fail as e:
        return body, dict(rep, ok=False, failed=f"blend: {e}")
    rep["blends"] = blends
    bad = next((r for r in blends if not r["ok"]), None)
    if bad:
        return body, dict(rep, ok=False, failed=f"{bad['edges_of']} blend: {bad['failed']}")
    return out, dict(rep, removed=B.volume(body) - B.volume(out))


def pocket(body, outline, depth=None, direction=(0, 0, -1), draft=0.0, project=False, clearance=None,
           round_top=0.0, round_floor=0.0):
    """Recess (or, with depth None, an opening through) `body` inside the
    closed 3D `outline`. Returns (shape, report); the shape is `body`
    unchanged if a step fails (see report["failed"]).

    `project=True` takes the outline's heights from the body's skin along
    `direction` (the x, y it was given is all that is trusted). The outline
    is rewound to counter-clockwise in the view, so either drawing direction
    works. `clearance` (mm the tool starts above its outermost point,
    default half the body's size) must be positive: with 0 the tool's face
    lies on the skin and the boolean is ambiguous, so it is refused.

    `round_top` and `round_floor` (mm, setback as in `vertexblend`) blend the rim, and the floor's
    edge with the upright corners, with curvature continuity. report["blends"] has each one's
    own report; if one does not fit, the body comes back unchanged and "failed" says which."""
    body = B._shape(body)
    d = _unit(direction)
    if clearance is not None and clearance <= 0:
        return body, {"ok": False, "failed": "clearance must be positive (a tool face lying on the skin makes the cut ambiguous)", "steps": []}
    if depth is not None and depth <= 0:
        return body, {"ok": False, "failed": "depth must be positive", "steps": []}
    P, why = _prepare(body, outline, d, project)
    if P is None:
        return body, {"ok": False, "failed": why, "steps": []}
    size = B.size(body)
    reach = size                                           # long enough to leave the body both ways
    clearance = 0.5 * size if clearance is None else float(clearance)
    try:
        if depth is None:
            tool = _tool(P, d, reach, draft, clearance)
            res, rep = B.cut(body, tool)
            rep["operation"] = "opening"
            return _finish(body, res, rep, None, tool, round_top, 0.0)
        shifted = _translate(body, d * float(depth))
        layer, r1 = B.cut(body, shifted, expect_solids=None)      # the skin layer, `depth` thick along d
        if not r1["ok"]:
            return body, {"ok": False, "failed": "skin layer: " + r1["failed"], "steps": [r1]}
        top, span = _reach(body, P, d, float(depth), size)
        tool = _tool(P, d, span, draft, clearance, top)
        pocket_, r2 = B.common(layer, tool, expect_solids=None)
        if not r2["ok"] or B.volume(pocket_) <= 1e-6 * B.volume(body):
            why = r2.get("failed") or "the outline cuts no material (is it on the skin, and does direction point into the part?)"
            return body, {"ok": False, "failed": "pocket region: " + why, "steps": [r1, r2]}
        res, r3 = B.cut(body, pocket_)
        return _finish(body, res, {"ok": r3["ok"], "operation": "recess", "failed": r3.get("failed"), "steps": [r1, r2, r3],
                                   "removed": B.volume(body) - B.volume(res) if r3["ok"] else 0.0},
                       shifted, pocket_, round_top, round_floor)
    except Exception as e:                                 # OpenCascade raised on a bad outline
        return body, {"ok": False, "failed": f"{type(e).__name__}: {e}", "steps": []}


def _reach(body, P, d, depth, size):
    """(where the tool's taper starts, how far below that it must reach), along d: from the skin's
    outermost point on the outline to past the floor's lowest point, and no further than needed
    (deeper walls of a hollow body are not this recess's). The outline's own points do not tell:
    the skin swells between them, dips inside them, or falls beside the centreline a strip was built on."""
    import shapely
    from .groove import project_curve
    u, v = _frame(d)
    xy = np.c_[P @ u, P @ v]
    ring = np.vstack([a + (b - a) * np.linspace(0, 1, max(2, 200 // len(xy)), endpoint=False)[:, None]
                      for a, b in zip(xy, np.roll(xy, -1, 0))])
    area = shapely.Polygon(xy).buffer(0)
    g = np.stack(np.meshgrid(*[np.linspace(a, b, 14)[1:-1] for a, b in zip(xy.min(0), xy.max(0))], indexing="ij"), -1).reshape(-1, 2)
    q = np.vstack([ring, g[shapely.contains_xy(area, *g.T)]])
    hit = project_curve(body, q @ np.array([u, v]) + (P @ d).min() * d, d)[0] @ d
    if not np.isfinite(hit).any():
        return float((P @ d).min()), float(np.ptp(P @ d)) + depth + 1e-3 * size
    rim = hit[:len(ring)]
    step = np.abs(np.diff(rim))                              # what the skin may do between two samples
    step = np.nanmax(step) if np.isfinite(step).any() else 0.0
    top = float(np.nanmin(rim) if np.isfinite(rim).any() else np.nanmin(hit)) - 5e-4 * size
    return top, float(np.nanmax(hit) - top + depth + step + 1e-3 * size)


def pocket_many(body, outlines, depth, direction=(0, 0, -1), draft=0.0, project=False):
    """Many recesses of one depth in one pass: the skin layer is built once
    and every outline's tool is intersected with it, then all are cut
    together. Returns (shape, report); report["each"] says which outlines
    cut something (an outline that misses is listed and skipped, not fatal)."""
    body = B._shape(body)
    d = _unit(direction)
    if depth is None or depth <= 0:
        return body, {"ok": False, "failed": "pocket_many needs a positive depth", "each": []}
    size = B.size(body)
    try:
        layer, r1 = B.cut(body, _translate(body, d * float(depth)), expect_solids=None)
        if not r1["ok"]:
            return body, {"ok": False, "failed": "skin layer: " + r1["failed"], "each": []}
        pockets, each = [], []
        for k, o in enumerate(outlines):
            P, why = _prepare(body, o, d, project)
            if P is None:
                each.append({"index": k, "ok": False, "failed": why})
                continue
            top, span = _reach(body, P, d, float(depth), size)
            piece, r = B.common(layer, _tool(P, d, span, draft, 0.5 * size, top), expect_solids=None)
            if r["ok"] and B.volume(piece) > 1e-6 * B.volume(body):
                pockets.append(piece)
                each.append({"index": k, "ok": True, "volume": B.volume(piece)})
            else:
                each.append({"index": k, "ok": False, "failed": r.get("failed") or "the outline cuts no material"})
        if not pockets:
            return body, {"ok": False, "failed": "no outline cut anything", "each": each}
        res, r3 = B.cut(body, pockets)
        return res, {"ok": r3["ok"], "operation": "recesses", "each": each, "failed": r3.get("failed"),
                     "removed": B.volume(body) - B.volume(res) if r3["ok"] else 0.0}
    except Exception as e:
        return body, {"ok": False, "failed": f"{type(e).__name__}: {e}", "each": []}


def groove(body, curve, width, depth, direction=(0, 0, -1), lip=None, draft=0.0, **kw):
    """`groove.groove` under the name the bake-off expects: a groove `width` x
    `depth` along `curve` projected onto the skin; the strip is built and
    wound the right way for you."""
    from . import groove as G
    return G.groove(body, curve, width, depth, direction, lip=lip, draft=draft, **kw)
