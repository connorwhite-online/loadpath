"""Hollows from a lengthwise section view: the cup in a cup, the dish in a soap dish.

Side, top and front views say where a hollow's rim is, never how deep it goes. A section along the
length does: cut walls are hatched and what is left white is air. `cavities` reads the
white parts of the section inside the side view's outline. Hatching leaves paper too, in strips as narrow as its
pitch, so white counts as air where it is wider than the strips, and a section without hatching is refused: nothing in it
says which side of a line is solid.

`hollowed` takes the air out of the finished body. On a turned body the section is turned with it. On any
other the hollow runs straight across, inside the rim that the top view shows for it; a hollow whose rim is not
drawn there is refused.

Assumed: the section is cut on the middle plane. Checked on known forms (`evals/surfaces/views.py`: `cup`, `dish`).
"""
import numpy as np

__all__ = ["cavities", "hollowed"]


def _polygon(mask):
    """Largest outline of a mask (rows up) as an (n, 2) loop, counter-clockwise, px."""
    from skimage.measure import find_contours
    loops = find_contours(np.pad(mask, 1).astype(float), 0.5)
    P = max(loops, key=len)[:-1, ::-1] - 1
    x, y = P.T
    return P if x @ np.roll(y, -1) - y @ np.roll(x, -1) > 0 else P[::-1]


def _paper(view):
    """The view level with rows up: its paper cells by label, each cell's widest inscribed radius (px), the inside of its outline, and the
    frame position of the mask's first pixel."""
    from scipy import ndimage as ndi
    from .viewmatch import _upright
    ink, inside = _upright(view)
    cells, n = ndi.label(inside & ~ink)
    radius = ndi.maximum(ndi.distance_transform_edt(cells > 0), cells, np.arange(1, n + 1)) if n else np.zeros(0)
    return cells, np.asarray(radius), inside, np.floor(view.outline.min(0))


def cavities(section, side, limit):
    """Air in the section view, as loops in the section's px about its middle, each carried on past the outline where it is open.
    `side`: the side view the section has to agree with; `limit`: share by which two views may differ."""
    from scipy import ndimage as ndi
    a, b = np.ptp(section.box, axis=0), np.ptp(side.box, axis=0)
    off = abs(a[1] / a[0] * b[0] / b[1] - 1)
    if off > limit:
        raise ValueError(f"the section view is {off:.0%} off the side view's proportions: broken short, or not a lengthwise section")
    cells, radius, inside, origin = _paper(section)
    big = 4 * section.stroke                                            # two strokes to a side: wider than hatching is ever spaced by its own pen
    strips = [k + 1 for k, r in enumerate(radius) if section.stroke / 2 < r <= big]
    air = [k + 1 for k, r in enumerate(radius) if r > big]
    hatched = np.isin(cells, strips).sum() / inside.sum()
    if not air:
        return []
    if len(strips) < 4 or hatched < 0.02:
        raise ValueError("the section view has no hatching: nothing says which side of its lines is solid")
    # far edges and shading seen beyond the cut cross the air as single lines; hatching is what separates it from the outside.
    # Shading leaves strips as narrow as hatching does, but far longer than the run of them
    boxes = ndi.find_objects(cells)
    span = np.array([max(b.stop - b.start for b in boxes[k - 1]) for k in strips], float)
    shaded = [k for k, v in zip(strips, span) if v > 4 * np.median(span)]             # a gap in the pen line joins two or three of the short ones
    w = int(np.ceil(section.stroke)) + 1
    wide = np.isin(cells, air)
    white = ndi.binary_closing(np.pad(np.isin(cells, air + shaded), 3 * w), np.ones((2 * w + 1, 2 * w + 1)))[3 * w:-3 * w, 3 * w:-3 * w]
    lab, n = ndi.label(white)
    kept = np.unique(lab[wide])
    lab, n = ndi.label(np.isin(lab, kept[kept > 0]))
    out = []
    middle = section.box.mean(0)
    for k in range(1, n + 1):
        m = ndi.binary_fill_holes(lab == k)
        P = _polygon(m)
        # the pen line belongs half to the wall
        P = _grown(P, section.stroke / 2) + origin - middle
        out.append(_opened(P, section))
    return out


def _grown(P, by):
    import shapely
    g = shapely.Polygon(P).buffer(by, join_style="mitre")
    g = max(getattr(g, "geoms", [g]), key=lambda x: x.area)
    return _around(g)


def _around(polygon):
    from shapely.geometry.polygon import orient
    return np.asarray(orient(polygon, 1).exterior.coords)[:-1]


def _opened(P, section):
    """Where a hollow comes up to the body's own outline it is open: carry it on outside."""
    import shapely
    from shapely.geometry import Polygon, box
    reach = 2 * section.error + section.stroke
    outline = Polygon(section.outline - section.box.mean(0)).buffer(0)
    lo, hi = outline.bounds[:2], outline.bounds[2:]
    far = float(np.ptp(section.box, axis=0).max())
    rim = shapely.intersection(Polygon(P).buffer(0), outline.exterior.buffer(reach))
    if rim.is_empty:
        return {"loop": P, "open": None}
    g = max(getattr(rim, "geoms", [rim]), key=lambda x: x.area).bounds
    gaps = {"up": hi[1] - g[3], "down": g[1] - lo[1], "right": hi[0] - g[2], "left": g[0] - lo[0]}
    long = {"up": g[2] - g[0], "down": g[2] - g[0], "right": g[3] - g[1], "left": g[3] - g[1]}
    way = max((k for k in gaps), key=lambda k: long[k] - 4 * max(0., gaps[k]))
    axis, sign = (1 if way in ("up", "down") else 0), (1 if way in ("up", "right") else -1)
    edge = (P[:, axis] * sign).max()
    mouth = P[P[:, axis] * sign > edge - reach][:, 1 - axis]
    a, b = mouth.min(), mouth.max()
    near, end = sign * (edge - reach), sign * (edge + far)
    lid = box(a, min(near, end), b, max(near, end)) if axis else box(min(near, end), a, max(near, end), b)
    # from just inside the rim, so the rim's own pen line leaves no step
    whole = shapely.union(Polygon(P).buffer(0), lid)
    whole = max(getattr(whole, "geoms", [whole]), key=lambda x: x.area)
    return {"loop": _around(whole), "open": way, "mouth": (float(a), float(b))}


def _described(P, view, kind):
    """The loop read as a drawn outline: `drawingview.View` with its pieces, symmetric about the length for kind `top`."""
    from .drawingview import View, _spaced, described
    P = _spaced(P, 1.)
    v = View(P, stroke=view.stroke)
    return described(v, kind)


def _prism(view, scale, plane, reach, shift=0.):
    """A loop's outline drawn straight through the body: `plane` (z, y) runs across x, (z, x) up y and (x, y) along z;
    `shift` mm moves it along the length, or up for (x, y)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCP.Geom import Geom_BezierCurve
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.OCP.collections import Array1_gp_Pnt
    from .drawnbody import _round, _runs
    runs, corners = _runs(view, np.full(2, 1 / scale))
    S = [list(r) for r in runs]
    for i, (radius, _) in enumerate(corners):
        if radius:
            S[i - 1][-1], blend, S[i][0] = _round(S[i - 1][-1], S[i][0], radius)
            S[i - 1].append(blend)
    at = {"zy": lambda p: gp_Pnt(-reach, float(p[1]), float(p[0] + shift)), "zx": lambda p: gp_Pnt(float(p[1]), -reach, float(p[0] + shift)),
          "xy": lambda p: gp_Pnt(float(p[0]), float(p[1] + shift), -reach)}[plane]
    wire = BRepBuilderAPI_MakeWire()
    for c in (c for s in S for c in s):
        t = c[-1] - c[0]
        if np.abs((c - c[0]) @ np.array([-t[1], t[0]])).max() <= 1e-9 * reach * np.linalg.norm(t):
            wire.Add(BRepBuilderAPI_MakeEdge(at(c[0]), at(c[-1])).Edge())
            continue
        poles = Array1_gp_Pnt(1, len(c))
        for i, p in enumerate(c):
            poles.SetValue(i + 1, at(p))
        wire.Add(BRepBuilderAPI_MakeEdge(Geom_BezierCurve(poles)).Edge())
    along = {"zy": gp_Vec(2 * reach, 0, 0), "zx": gp_Vec(0, 2 * reach, 0), "xy": gp_Vec(0, 0, 2 * reach)}[plane]
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(wire.Wire(), True).Face(), along).Shape()


def _past_the_rim(P, section):
    """The section and the top view both draw a hollow's upright end walls, a pen's width apart. The rim is the one with the plan's
    corners, so an upright end wall of the section is moved out of its way."""
    P = P.copy()
    slack = 2 * section.error + section.stroke
    for sign in (1, -1):
        x = P[:, 0] * sign
        end = x > x.max() - slack
        low = P[:, 1] < P[:, 1].min() + slack
        if (end & low).any() and np.ptp(P[end, 1]) > 0.5 * np.ptp(P[:, 1]):            # square down to the floor
            P[end, 0] += sign * 10 * slack
    return P


def _rim(top, mouth, limit):
    """The closed line in the top view whose ends along the length are the mouth's (px about the middle)."""
    from scipy import ndimage as ndi
    cells, radius, inside, origin = _paper(top)
    best = None
    for k in np.flatnonzero(radius > 4 * top.stroke) + 1:
        m = ndi.binary_fill_holes(cells == k)
        P = _grown(_polygon(m), top.stroke / 2) + origin - top.box.mean(0)
        miss = max(abs(P[:, 0].min() - mouth[0]), abs(P[:, 0].max() - mouth[1]))
        if best is None or miss < best[0]:
            best = miss, P
    return best[1] if best and best[0] <= limit else None


def hollowed(solid, section, views, scale, length, turned):
    """Cut the section's hollows from the body. `views` and `scale` (px per mm) as `viewfit.body_with_edges` has them. Returns (solid, report)."""
    from . import booleans
    from .drawingview import DETAIL
    from .drawnround import _profile, _revolved
    k = np.ptp(section.box, axis=0)[0] / length
    found = cavities(section, views["side"], DETAIL)
    if not found:
        raise ValueError("the section view shows no hollow")
    report, before = [], booleans.volume(solid)
    for hollow in found:
        P = hollow["loop"]
        low = P[:, 1] < P[:, 1].min() + 2 * section.error                # the floor's pen line wavers
        deep = np.median(P[low, 1]) if hollow["open"] == "up" else None
        if turned:
            v = _described(P, section, "top")
            if v.lopsided > 2 * section.error + 2 * section.stroke:
                raise ValueError("the section of a turned body has a hollow that is not on its axis")
            along = (P[:, 0].min() + P[:, 0].max()) / 2 / k
            tool = _moved(_revolved(_profile(v, 1 / k), (1., 1.)), along)
        else:
            tool = _prism(_described(_past_the_rim(P, section), section, "side"), k, "zy", 3 * length)
            if hollow["open"] in ("up", "down"):
                s = scale["top"][0]
                mouth = np.array(hollow["mouth"]) / k * s
                rim = _rim(views["top"], mouth, 2 * (views["top"].error + section.error * s / k) + views["top"].stroke)
                if rim is None:
                    raise ValueError(f"the section shows a hollow from {mouth[0] / s + length / 2:.0f} to {mouth[1] / s + length / 2:.0f} mm along the length, but the top view "
                                     "has no closed line there: how wide it is is not drawn")
                tool = booleans.sure(booleans.common(tool, _prism(_described(rim, views["top"], "top"), s, "zx", 3 * length,
                                                    float(rim[:, 0].min() + rim[:, 0].max()) / 2 / s)))
            else:
                raise ValueError("a hollow that opens at an end or is closed all round needs a turned body: no view shows how wide it is")
        solid = booleans.solids(booleans.sure(booleans.cut(solid, tool)))[0]
        report.append({"open": hollow["open"], "fromMm": float(P[:, 0].min() / k + length / 2) if hollow["open"] != "left" else 0.,
                       "deepMm": None if deep is None else float((np.ptp(section.box, axis=0)[1] / 2 - deep) / k)})
    return solid, {"hollows": report, "removedMm3": float(before - booleans.volume(solid))}


def _moved(shape, along, up=0.):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf, gp_Vec
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(0, float(up), float(along)))
    return BRepBuilderAPI_Transform(shape, t, True).Shape()
