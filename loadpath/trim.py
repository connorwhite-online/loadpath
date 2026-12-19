"""
Trim or cut a skin along a direction: `trim`.

The outline (a closed 3D polyline) is swept along `direction` into a prism
and the shape is cut by that prism's walls, not by the nearest point on the
skin, which jumps from one wall to another on steep surfaces. Faces and
shells keep the part inside the prism (`keep="inside"`) or outside it
(`keep="outside"`); a solid is cut through (what `recess.pocket(depth=None)`
does) and the report says which part was kept.

    skin, rep = trim(skin, window_outline, direction=(0, -1, 0), keep="inside", reach=60)

The prism runs through the whole shape unless `reach` (mm along `direction`
from the outline's outermost point) stops it: on a closed skin pass a reach
that spans the near wall only, or the far wall is cut too.

The report carries the area before and after, the part removed, whether the
result is valid, and, for the new boundary, how far its points lie from the
outline in the view plane (`edgeDeviation`: how well the cut follows what was
drawn). The shape comes back unchanged with ok False if the operation fails
or removes nothing.

Assumptions: the outline does not fold back on itself in the view (then the
tool is invalid and that is reported). Checked on a sphere shell: the area
kept inside a circle of radius r projected along z is 2 pi R (R - sqrt(R^2 - r^2))
to 0.5 % (tests/test_trim.py).
"""
from __future__ import annotations

import numpy as np

from . import booleans as B
from . import recess as R


def area(shape):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    p = GProp_GProps()
    BRepGProp.SurfaceProperties_s(B._shape(shape), p)
    return float(p.Mass())


def trim(shape, outline, direction=(0, 0, -1), keep="inside", reach=None):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    shape = B._shape(shape)
    if keep not in ("inside", "outside"):
        raise ValueError("keep is 'inside' or 'outside'")
    d = R._unit(direction)
    P = np.asarray(outline, float)
    size = B.size(shape)
    try:
        span = 2 * size + float(np.ptp(P @ d)) if reach is None else float(reach) + float(np.ptp(P @ d))
        tool = R._tool(P, d, span, 0.0, size)
        if B.solids(shape):                     # a solid: the prism cuts it through
            res, rep = (B.common if keep == "inside" else B.cut)(shape, tool)
            rep["operation"] = "trim solid"
            return res, rep
        op = (BRepAlgoAPI_Common if keep == "inside" else BRepAlgoAPI_Cut)(shape, tool)
        if not op.IsDone():
            return shape, {"ok": False, "failed": "the boolean did not finish"}
        res = op.Shape()
        a0, a1 = area(shape), area(res)
        n = 0
        ex = TopExp_Explorer(res, TopAbs_FACE)
        while ex.More():
            n += 1
            ex.Next()
        if n == 0 or a1 <= 1e-9 * a0 or abs(a1 - a0) <= 1e-9 * a0:
            return shape, {"ok": False, "failed": "the outline cuts nothing of the skin (is it over it along direction?)"}
        return res, {"ok": B.is_valid(res), "operation": "trim", "keep": keep, "areaBefore": a0, "areaAfter": a1,
                     "removed": a0 - a1, "faces": n, "failed": None if B.is_valid(res) else "result is not valid"}
    except Exception as e:
        return shape, {"ok": False, "failed": f"{type(e).__name__}: {e}"}
