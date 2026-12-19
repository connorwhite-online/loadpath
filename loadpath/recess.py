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


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _frame(d):
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = _unit(np.cross(d, a))
    return u, np.cross(d, u)


def _wire(outline2d, level, d, u, v):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon
    from OCP.gp import gp_Pnt
    poly = BRepBuilderAPI_MakePolygon()
    for x, y in outline2d:
        p = x * u + y * v + level * d
        poly.Add(gp_Pnt(*map(float, p)))
    poly.Close()
    return poly.Wire()


def _inset(outline2d, amount):
    """The planar outline moved inward by `amount` mm (OpenCascade's 2D offset)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffset
    from OCP.GeomAbs import GeomAbs_Intersection
    from OCP.TopAbs import TopAbs_WIRE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon
    from OCP.gp import gp_Pnt
    poly = BRepBuilderAPI_MakePolygon()
    for x, y in outline2d:
        poly.Add(gp_Pnt(float(x), float(y), 0.0))
    poly.Close()
    mk = BRepOffsetAPI_MakeOffset(poly.Wire(), GeomAbs_Intersection)
    mk.Perform(-float(amount))
    ex = TopExp_Explorer(mk.Shape(), TopAbs_WIRE)
    w = getattr(TopoDS, "Wire_s", None) or TopoDS.Wire
    pts = []
    from OCP.BRepTools import BRepTools_WireExplorer
    we = BRepTools_WireExplorer(w(ex.Current()))
    from OCP.BRep import BRep_Tool
    while we.More():
        p = BRep_Tool.Pnt_s(we.CurrentVertex())
        pts.append((p.X(), p.Y()))
        we.Next()
    return np.array(pts)


def _tool(outline, d, depth_below, draft, clearance):
    """A prism on the outline from `clearance` above its outermost point to
    `depth_below` past it, tapered by `draft` degrees below that point."""
    from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
    u, v = _frame(d)
    P = np.asarray(outline, float)
    h = P @ d
    top = float(h.min())
    xy = np.c_[P @ u, P @ v]
    bottom = top + depth_below
    inset = np.tan(np.radians(draft)) * depth_below
    xy_b = _inset(xy, inset) if inset > 1e-9 else xy
    secs = [(xy, top - clearance), (xy, top), (xy_b, bottom)]
    ts = BRepOffsetAPI_ThruSections(True, True)
    for pts, level in secs:
        ts.AddWire(_wire(pts, level, d, u, v))
    ts.Build()
    return ts.Shape()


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


def pocket(body, outline, depth=None, direction=(0, 0, -1), draft=0.0, project=False, clearance=None):
    """Recess (or, with depth None, an opening through) `body` inside the
    closed 3D `outline`. Returns (shape, report); the shape is `body`
    unchanged if a step fails (see report["failed"]).

    `project=True` takes the outline's heights from the body's skin along
    `direction` (the x, y it was given is all that is trusted). The outline
    is rewound to counter-clockwise in the view, so either drawing direction
    works. `clearance` (mm the tool starts above its outermost point,
    default half the body's size) must be positive: with 0 the tool's face
    lies on the skin and the boolean is ambiguous, so it is refused."""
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
            return res, rep
        shifted = _translate(body, d * float(depth))
        layer, r1 = B.cut(body, shifted, expect_solids=None)      # the skin layer, `depth` thick along d
        if not r1["ok"]:
            return body, {"ok": False, "failed": "skin layer: " + r1["failed"], "steps": [r1]}
        span = float(np.ptp(P @ d)) + float(depth) + 1e-3 * size
        tool = _tool(P, d, span, draft, clearance)
        pocket_, r2 = B.common(layer, tool, expect_solids=None)
        if not r2["ok"] or B.volume(pocket_) <= 1e-6 * B.volume(body):
            why = r2.get("failed") or "the outline cuts no material (is it on the skin, and does direction point into the part?)"
            return body, {"ok": False, "failed": "pocket region: " + why, "steps": [r1, r2]}
        res, r3 = B.cut(body, pocket_)
        return res, {"ok": r3["ok"], "operation": "recess", "failed": r3.get("failed"), "steps": [r1, r2, r3],
                     "removed": B.volume(body) - B.volume(res) if r3["ok"] else 0.0}
    except Exception as e:                                 # OpenCascade raised on a bad outline
        return body, {"ok": False, "failed": f"{type(e).__name__}: {e}", "steps": []}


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
            span = float(np.ptp(P @ d)) + float(depth) + 1e-3 * size
            piece, r = B.common(layer, _tool(P, d, span, draft, 0.5 * size), expect_solids=None)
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


def groove(body, curve, width, depth, direction=(0, 0, -1), lip=None, draft=0.0):
    """`groove.groove` under the name the bake-off expects: a groove `width` x
    `depth` along `curve` projected onto the skin; the strip is built and
    wound the right way for you."""
    from . import groove as G
    return G.groove(body, curve, width, depth, direction, lip=lip, draft=draft)
