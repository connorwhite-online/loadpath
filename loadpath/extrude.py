"""
A drafted, rounded extrude from a plan outline: `extrude`.

    solid, rep = extrude([(0, 0), (60, 0), (60, 30), (0, 30)], radii=6, height=12, draft=3)

The outline is a polygon (x, y in the plane) with a corner radius per corner
(one value or one each; 0 is sharp), and the solid stands on it `height` mm
along the plane's normal with every wall leaning in by `draft` degrees (the
top is the outline offset inward by `height * tan(draft)`; negative draft
flares out). The walls are exact: planes and cones where the corners are
rounded, not facets, so the STEP stays small (a 4-corner plate with rounded
corners and draft is 10 faces). Place it with `origin` and `normal`
(`u` sets the plane's x axis):

    cover, rep = extrude(outline, 6, 12, 3, origin=(0, 0, 20), normal=(0, 0, 1))

The report holds volume, faces and whether the solid is valid; ok is False
with the reason if the offset collapses (an inward draft bigger than the
outline's narrowest half width, or a corner radius under the offset: the
top's corner would turn inside out) or the loft fails.

Assumptions: simple (non-self-crossing) outline, counter-clockwise or
clockwise either way; radii are limited by the shorter adjacent side.
Checked in tests/test_extrude.py against the exact area x height of a
rounded plate and the exact frustum of a drafted one.
"""
from __future__ import annotations

import numpy as np

from . import booleans as B


def _arcs(corners, radii):
    """Wire segments as ("line", p, q) / ("arc", p, mid, q) in 2D."""
    P = np.asarray(corners, float)
    n = len(P)
    r = np.broadcast_to(np.asarray(radii, float), (n,)).copy()
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    if area < 0:
        P, r = P[::-1], r[::-1]
    pts = []
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        e1, e2 = a - b, c - b
        l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
        e1, e2 = e1 / l1, e2 / l2
        half = np.arccos(np.clip(e1 @ e2, -1, 1)) / 2
        if r[i] <= 0 or half < 1e-6 or abs(np.pi / 2 - half) > np.pi / 2 - 1e-6:
            pts.append((b, None, b))
            continue
        t = r[i] / np.tan(half)
        t = min(t, 0.5 * l1, 0.5 * l2)
        ri = t * np.tan(half)
        p, q = b + e1 * t, b + e2 * t
        bis = (e1 + e2) / np.linalg.norm(e1 + e2)
        centre = b + bis * (ri / np.sin(half))
        mid = centre - bis * ri
        pts.append((p, mid, q))
    segs = []
    for i, (p, m, q) in enumerate(pts):
        if m is not None:
            segs.append(("arc", p, m, q))
        nxt = pts[(i + 1) % n][0]
        if np.linalg.norm(nxt - q) > 1e-9:
            segs.append(("line", q, nxt))
    return segs


def _wire(segs, z=0.0):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.gp import gp_Pnt
    P = lambda p: gp_Pnt(float(p[0]), float(p[1]), z)
    mk = BRepBuilderAPI_MakeWire()
    for s in segs:
        if s[0] == "line":
            mk.Add(BRepBuilderAPI_MakeEdge(P(s[1]), P(s[2])).Edge())
        else:
            mk.Add(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(P(s[1]), P(s[2]), P(s[3])).Value()).Edge())
    return mk.Wire()


def _frame(normal, u):
    d = np.asarray(normal, float)
    d = d / np.linalg.norm(d)
    if u is None:
        u = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])     # world x laid into the plane
    u = np.asarray(u, float)
    u = u - (u @ d) * d
    return d, u / np.linalg.norm(u)


def extrude(outline, radii=0.0, height=10.0, draft=0.0, origin=(0, 0, 0), normal=(0, 0, 1), u=None):
    """Solid from a plan outline with corner radii and a draft angle. Returns (shape, report)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeOffset, BRepOffsetAPI_ThruSections
    from OCP.GeomAbs import GeomAbs_Arc
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
    if height <= 0:
        return None, {"ok": False, "failed": "height must be positive"}
    try:
        segs = _arcs(outline, radii)
        w0 = _wire(segs, 0.0)
        inset = float(height) * np.tan(np.radians(draft))
        if abs(inset) < 1e-9:
            top = _wire(segs, float(height))
        else:
            mk = BRepOffsetAPI_MakeOffset(w0, GeomAbs_Arc)
            mk.Perform(-inset)
            if not mk.IsDone():
                return None, {"ok": False, "failed": "the draft offset collapsed the outline (draft too large for its narrowest part)"}
            from OCP.TopAbs import TopAbs_WIRE
            from OCP.TopExp import TopExp_Explorer
            from OCP.TopoDS import TopoDS
            ex = TopExp_Explorer(mk.Shape(), TopAbs_WIRE)
            if not ex.More():
                return None, {"ok": False, "failed": "the draft offset collapsed the outline (draft too large for its narrowest part)"}
            t = gp_Trsf()
            t.SetTranslation(gp_Vec(0, 0, float(height)))
            cast = getattr(TopoDS, "Wire_s", None) or TopoDS.Wire
            top = cast(BRepBuilderAPI_Transform(cast(ex.Current()), t, True).Shape())
        ts = BRepOffsetAPI_ThruSections(True, True)
        ts.AddWire(w0)
        ts.AddWire(top)
        ts.Build()
        solid = ts.Shape()
        d, uu = _frame(normal, u)
        tr = gp_Trsf()
        tr.SetTransformation(gp_Ax3(gp_Pnt(*map(float, origin)), gp_Dir(*map(float, d)), gp_Dir(*map(float, uu))))
        solid = BRepBuilderAPI_Transform(solid, tr.Inverted(), True).Shape()
        from .brepcheck import check
        c = check(solid)
        rep = {"ok": bool(c["valid"] and c["solids"] == 1 and c["volume"] > 0), "operation": "extrude",
               "volume": c["volume"], "faces": c["faces"], "valid": c["valid"], "bbox": c["bbox"]}
        if not rep["ok"]:
            rep["failed"] = "the extrude is not a valid solid (" + "; ".join(c["problems"]) + ")"
        return solid, rep
    except Exception as e:
        return None, {"ok": False, "failed": f"{type(e).__name__}: {e}"}
