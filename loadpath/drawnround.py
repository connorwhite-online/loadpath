"""Round bodies from drawn views: bottles, knobs, stools, and the scoops cut in them.

A front view that is a circle (or an ellipse) says the body is turned: its section is that ellipse at every
station along the length, and the side and top views are its profile seen twice. `turned`
revolves the profile about the axis, exactly, with the drawn corners sharp and the drawn
radii laid in as curvature-continuous blends of the profile itself, so an end may be flat, domed or a point.

A round section does not have to be round everywhere. Where one long view draws the body thinner than the
other, and the front view still shows the full circle, something is cut away: a thumb scoop. Its
floor is seen edge-on in the thinner view. How it curves across is in neither
outline; the line drawn inside the other view, where scoop meets body, holds it. `scoops`
gives the floor a crown y = h(z) - c x^2 and finds c by looking the resulting edge up in the ink. Without such a line the
drawing does not say and the body is refused. A hollow floor (c < 0) would show its rim, not its middle, in
the thinner view, and its rim is where a flat floor's is: flat is assumed then, and the report says `flat`.

Checked against the known forms of `evals/surfaces/views.py` and on US design patent drawings
(docs/RESURFACE.md, "Edges and line drawings").
"""
import numpy as np

from .drawingview import DETAIL
from .drawnbody import Run, _bezier, _part, _round, _runs, _sheet, _split

__all__ = ["ellipse", "turned", "raised"]


def ellipse(view):
    """Half axes (px) when a view's whole outline is an ellipse about its middle, upright, else None."""
    P = view.outline - (view.outline.min(0) + view.outline.max(0)) / 2
    a = np.ptp(P, axis=0) / 2
    r = np.linalg.norm(P / a, axis=1)
    # radial miss, in px along the ray
    miss = np.abs(r - 1) / r * np.linalg.norm(P, axis=1)
    return a if np.percentile(miss, 99) <= 2 * view.error else None


def _profile(view, scale):
    """The upper half of a symmetric outline as (z, r) quintic pieces from the right end on the axis to the left one,
    and for each piece whether it starts at a sharp corner. The two halves are mirror images already (`read`)."""
    import copy
    v = copy.deepcopy(view)
    mid = (view.outline.min(0) + view.outline.max(0)) / 2
    for p in v.pieces:
        p.points, p.centre = p.points - mid, None if p.centre is None else p.centre - mid
    for j in v.joints:
        j.at = j.at - mid
    runs, corners = _runs(v, np.full(2, float(scale)))
    n = len(runs)
    S = [list(r) for r in runs]
    for i in range(n):
        radius, _ = corners[i]
        if radius:
            S[i - 1][-1], blend, S[i][0] = _round(S[i - 1][-1], S[i][0], radius)
            S[i - 1].append(blend)
    flat = [(c, k == 0 and not corners[i][0]) for i, s in enumerate(S) for k, c in enumerate(s)]
    # where the outline crosses its own axis
    cut, tiny = [], 1e-9
    for k, (c, _) in enumerate(flat):
        a, b = c[0, 1], c[-1, 1]
        if a < -tiny and b >= -tiny or a <= tiny and b > tiny:
            cut.append((k, _crossing(c)))
        if a > tiny and b <= tiny:
            cut.append((k, _crossing(c)))
    up = [(k, t) for k, t in cut if flat[k][0][-1, 1] > tiny or _bezier(flat[k][0], [min(1, t + 1e-3)])[0, 1] > 0]
    down = [(k, t) for k, t in cut if (k, t) not in up]
    if len(up) != 1 or len(down) != 1:
        raise ValueError("the outline crosses its own axis more than twice")
    (i, s), (j, t) = up[0], down[0]
    m, out = len(flat), []
    for q in range((j - i) % m + 1):
        c, sharp = flat[(i + q) % m]
        lo, hi = s if q == 0 else 0., t if (i + q) % m == j else 1.
        if hi - lo > 1e-9:
            out.append((_part(c, lo, hi) if (lo, hi) != (0., 1.) else c.copy(), sharp and q > 0))
    error = view.error * scale
    for c, k, near in ((out[0][0], 0, 1), (out[-1][0], 5, 4)):
        c[k, 1] = 0.
        # an end that is square to the axis to within the drawing is square; otherwise it is drawn as a point
        if abs(c[near, 0] - c[k, 0]) <= max(error, 0.05 * abs(c[near, 1])):
            c[near, 0] = c[k, 0]
    return out


def _crossing(c):
    from scipy.optimize import brentq
    if abs(c[0, 1]) < 1e-9:
        return 0.
    return 1. if abs(c[-1, 1]) < 1e-9 else brentq(lambda t: _bezier(c, [t])[0, 1], 0, 1)


def _radius(profile, z):
    """Outermost radius of a profile at stations z."""
    P = np.vstack([_bezier(c, np.linspace(0, 1, 60)) for c, _ in profile])
    r = np.zeros(len(z))
    for a, b in zip(P[:-1], P[1:]):
        if a[0] == b[0]:
            continue
        t = (z - a[0]) / (b[0] - a[0])
        on = (t >= 0) & (t <= 1)
        r[on] = np.maximum(r[on], (a[1] + t * (b[1] - a[1]))[on])
    return r


def _revolved(profile, half):
    """The profile (z, r) turned about z; `half` (x, y) stretches the section, as a share of r."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_GTransform, BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.BRepLib import BRepLib
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1, gp_Dir, gp_GTrsf, gp_Mat, gp_Pnt, gp_XYZ
    from OCP.OCP.collections import Array1_gp_Pnt
    from OCP.Geom import Geom_BezierCurve
    from OCP.TopoDS import TopoDS
    from . import booleans
    wire = BRepBuilderAPI_MakeWire()
    size = max(np.abs(c).max() for c, _ in profile)

    def add(P):
        if np.linalg.norm(P[-1] - P[0]) < 1e-9 * size:
            return
        a = gp_Pnt(float(P[0, 1]), 0, float(P[0, 0])), gp_Pnt(float(P[-1, 1]), 0, float(P[-1, 0]))
        t = P[-1] - P[0]
        if np.abs((P - P[0]) @ np.array([-t[1], t[0]])).max() <= 1e-9 * size * np.linalg.norm(t):
            wire.Add(BRepBuilderAPI_MakeEdge(*a).Edge())             # planes, cylinders and cones stay what they are
            return
        poles = Array1_gp_Pnt(1, len(P))
        for i, (z, r) in enumerate(P):
            poles.SetValue(i + 1, gp_Pnt(float(r), 0, float(z)))
        wire.Add(BRepBuilderAPI_MakeEdge(Geom_BezierCurve(poles)).Edge())

    for c, _ in profile:
        add(c)
    add(np.array([profile[-1][0][-1], profile[0][0][0]]))            # back along the axis
    face = BRepBuilderAPI_MakeFace(wire.Wire(), True).Face()
    solid = BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))).Shape()
    if not np.allclose(half, 1):
        g = gp_GTrsf(gp_Mat(float(half[0]), 0, 0, 0, float(half[1]), 0, 0, 0, 1), gp_XYZ(0, 0, 0))
        solid = BRepBuilderAPI_GTransform(solid, g, True).Shape()
    solid = TopoDS.Solid(booleans.solids(solid)[0])
    BRepLib.OrientClosedSolid_s(solid)                                    # the profile may run either way round
    return solid


def _scooped(solid, body, thin, seen, scale, other, half, error, length):
    """Cut the scoops the thinner view shows edge-on. `seen` is the view that looks down on them."""
    deep = 0 if other == "top" else 1                                   # the axis the thinner view measures: x or y
    out, k = [], 0
    below = []
    for c, _ in thin:
        q = _bezier(c, np.linspace(0, 1, 33)[1:-1])
        R = _radius(body, q[:, 0]) * half[deep]
        below.append(bool(np.median(R - q[:, 1]) > error and np.abs(np.ptp(c[:, 0])) > 2 * error))
    while k < len(thin):
        if not below[k]:
            k += 1
            continue
        e = k
        while e + 1 < len(thin) and below[e + 1]:
            e += 1
        floor = [c for c, _ in thin[k:e + 1]]
        crown, found = _crown(floor, body, seen, scale, half, deep)
        if crown is None:
            raise ValueError(f"the {other} view shows the round body cut away between {floor[-1][-1, 0] + length / 2:.0f} and {floor[0][0, 0] + length / 2:.0f} mm "
                             f"along its length, but no line in the other view shows how the cut runs across (best {found:.0%} of it found)")
        reach = 3. * length
        w = 1.2 * float(np.ptp(seen.outline[:, 1])) / 2 * scale
        # c x^2 as a quintic in x over [-w, w]
        x = np.linspace(-w, w, 6)
        across = np.column_stack([x, crown * w * w * np.array([1, .2, -.2, -.2, .2, 1])])
        for sign in (1, -1):
            place = (lambda a, b, s=sign: np.stack(np.broadcast_arrays(*((b[..., 0], s * (a[..., 1] + b[..., 1])) if deep else
                                                                       (s * (a[..., 1] + b[..., 1]), b[..., 0])), a[..., 0]), -1))
            solid, cut = _split(solid, _sheet(Run([floor], []), Run([[across]], []), place, reach), [0, 0, 0])
            if not cut:
                raise ValueError("a scoop does not reach the body")
        out.append({"fromMm": float(floor[-1][-1, 0] + length / 2), "toMm": float(floor[0][0, 0] + length / 2),
                    "crownPerMm": abs(crown), "flat": crown == 0, "inkFound": found})
        k = e + 1
    return solid, out


def _crown(floor, body, seen, scale, half, deep):
    """The c in y = h(z) + c x^2 whose edge with the round body is drawn in the view that looks down on it.
    Every c from an edge a third as wide as a flat floor's to one twice as wide is looked up in the ink; the
    drawn one has to stand out from the rest, because shading is ink as well."""
    if seen.ink is None:
        return None, 0.
    q = np.vstack([_bezier(c, np.linspace(0, 1, 60)) for c in floor])
    z, h = q.T
    R = _radius(body, z)
    a, b = R * half[1 - deep], R * half[deep]                            # half axes across and along the depth
    in_ = (h < b) & (a > 0)
    z, h, a, b = z[in_], h[in_], a[in_], b[in_]
    k = np.argmin(h / b)
    flat = 1 - (h[k] / b[k]) ** 2                                       # (x / a)^2 of a flat floor's edge

    def drawn(wide, reach):
        """The crown that puts the edge `wide` times as far out as a flat floor's, and the share of that edge near ink."""
        u = flat * wide ** 2
        c = (b[k] * np.sqrt(1 - u) - h[k]) / (u * a[k] ** 2)
        # (h + c x^2)^2 / b^2 + x^2 / a^2 = 1, the smaller root in x^2
        A, B, C = c * c / b ** 2, 2 * h * c / b ** 2 + 1 / a ** 2, h * h / b ** 2 - 1
        x = np.sqrt(np.maximum(2 * -C / (B + np.sqrt(np.maximum(B * B - 4 * A * C, 0))), 0))
        P = np.vstack([np.column_stack([z, x]), np.column_stack([z, -x])]) / scale
        step = np.linalg.norm(np.gradient(P, axis=0), axis=1)           # by length of line
        near = seen.near_ink(P + (seen.outline.min(0) + seen.outline.max(0)) / 2) <= reach
        near &= np.r_[a - x, a - x] / scale > 3 * seen.error            # the outline's own line is no evidence
        return c, (near * step).sum() / step.sum()

    wide = np.linspace(1 / 3, min(2., 0.98 / np.sqrt(flat)), 160)
    crowns, share = np.array([drawn(w, seen.error) for w in wide]).T
    best = share.max()
    if best <= 0.5 or best <= np.median(share) + 0.25:
        return None, float(best)
    level = drawn(1., seen.error)[1]
    if level >= best - 0.05:                                            # flat explains the line as well as any crown
        return 0., float(level)
    c = float(crowns[share >= best - 0.05][np.argmin(np.abs(np.flatnonzero(share >= best - 0.05) - share.argmax()))])
    if c >= 0:
        level = drawn(1., 2 * seen.error)[1]                            # within the limit every view is held to
        return (0., float(level)) if level >= best - 0.05 else (None, float(level))
    return c, float(best)


def turned(side, top, front, length):
    """A body with an elliptical front view, x width, y height, z length. `side` and `top` are read as symmetric about
    the axis; `top` may be None when the section is a circle, since both views are then the same.
    Returns (solid, report)."""
    a = ellipse(front)
    if a is None:
        raise ValueError("the front view is not round")
    n = (400 + 1) // 2
    views = {"side": side, "top": top if top is not None else side}
    scale = {k: length / np.ptp(v.outline[:, 0]) for k, v in views.items()}
    error = {k: v.error * scale[k] for k, v in views.items()}
    P = {k: _profile(v, scale[k]) for k, v in views.items()}
    size = {k: np.ptp(v.outline[:, 1]) / 2 * scale[k] for k, v in views.items()}
    aspect = a[1] / a[0]                                                # height over width
    if abs(a[1] - a[0]) / 2 <= 2 * front.error:                         # how far the nearest circle misses it
        aspect = 1.
    if top is None and abs(aspect - 1) <= DETAIL:                       # no other view speaks for an oval; as far as any two views may differ
        aspect = 1.
    if top is None and aspect != 1.:
        raise ValueError(f"the front view is an ellipse, {abs(aspect - 1):.1%} out of round: a top view is needed for the width")
    big = "top" if size["top"] >= size["side"] / aspect else "side"
    z = (np.arange(n) + 0.5) / n * length - length / 2
    thin = {"top": _radius(P["top"], z) * aspect, "side": _radius(P["side"], z)}     # both as heights
    slack = 2 * (error["side"] + error["top"])
    width = size["top"] if big == "top" else size["side"] / aspect
    rep = {"sizeMm": [2 * width, 2 * width * aspect, float(length)], "blends": [], "scoops": []}
    if top is None or np.percentile(np.abs(thin["top"] - thin["side"]), 98) <= slack:
        # one profile drawn twice: the plainer reading stands for both
        name = min(P, key=lambda k: len(P[k]))
        half = (1., aspect) if name == "top" else (1 / aspect, 1.)
        solid = _revolved(P[name], half)
        rep["sizeMm"] = [2 * size[name] * half[0], 2 * size[name] * half[1], float(length)]
    else:
        name, other = big, "side" if big == "top" else "top"
        half = (1., aspect) if name == "top" else (1 / aspect, 1.)
        solid = _revolved(P[name], half)
        R = _radius(P[name], z) * (half[1] if other == "side" else half[0])
        if np.percentile(_radius(P[other], z) - R, 98) > slack:            # a thread sits half a pitch apart in the two views
            raise ValueError(f"the {other} view is thinner than the {name} view in one place and thicker in another: the section is not one ellipse")
        solid, rep["scoops"] = _scooped(solid, P[name], P[other], views[name], scale[name], other, half, error[other], length)
    sharp = sum(s for _, s in P[name])
    rep["edges"] = {"sharp": int(sharp), "rounded": sum(j.radius is not None and j.radius > 0 for j in views[name].joints) // 2}
    return solid, rep


def _hump(view):
    """The part of a view's upper outline that stands on the rest between two inside corners: (outline of the part with its
    base line, outline of the rest), both in the view's frame, or None."""
    at = np.array([j.at for j in view.joints])
    mid = (view.outline.min(0) + view.outline.max(0)) / 2
    # an inside corner, sharp or drawn as a hollow arc
    hollow = [p.centre is not None and p.radius < 0 for p in view.pieces]
    inside = [i for i, j in enumerate(view.joints) if j.at[1] > mid[1] and
              ((j.turn < 0 and j.radius is not None) or hollow[i] or hollow[i - 1])]
    if len(inside) < 2:
        return None
    # the drawn line runs right to left over the top
    a, b = max(inside, key=lambda i: at[i, 0]), min(inside, key=lambda i: at[i, 0])
    k, m = (int(np.argmin(np.linalg.norm(view.outline - at[i], axis=1))) for i in (a, b))
    O = np.roll(view.outline, -k, 0)
    m = (m - k) % len(O)
    part, rest = O[:m + 1], O[m:]
    level = np.interp(part[:, 0], *np.sort(at[[b, a]], axis=0).T) if at[a, 0] > at[b, 0] else np.inf
    if len(part) < 9 or (part[:, 1] < level - 2 * view.error).any() or np.ptp(part[:, 1]) < 4 * view.error:
        return None
    return np.vstack([at[a], part[1:-1], at[b]]), np.vstack([at[b], rest[1:], at[a]])


def raised(views, whole, scale):
    """A round part standing on the top of a body: a dome, a knob, the neck of a flask.

    Side and front view both have to show it between inside corners, and the top view has to
    show its circle (or ellipse) in ink where those two put it. `views` are the views as read, `whole` the side
    and front views with every small detail kept, `scale` px per mm by view (x, y).
    Returns (the views of the body without it, a maker of the part, the outlines of both together by view, report) or None when no such part is drawn;
    raises ValueError when side and front contradict each other about it."""
    import copy
    from shapely.geometry import Polygon
    from shapely.geometry.polygon import orient
    from .drawingview import View, described
    if views["top"].ink is None:
        return None
    cut = {n: _hump(views[n]) for n in ("side", "front")}
    fine = _hump(whole["front"])
    if None in cut.values():
        return None
    middle = {n: views[n].box.mean(0) for n in views}
    mm = {n: [(P - middle[n]) / scale[n] for P in cut[n]] for n in cut}
    foot = {n: float((P[0][0, 1] + P[0][-1, 1]) / 2) for n, P in mm.items()}
    slack = 2 * sum(views[n].error / scale[n][1] for n in cut)
    span = {n: P[0][0, 0] - P[0][-1, 0] for n, P in mm.items()}
    centre = float(mm["side"][0][[0, -1], 0].mean())
    # its foot in the top view, or what overhangs it: length across, width up
    t = np.linspace(0, 2 * np.pi, 361)
    wide = {n: np.ptp(P[0][:, 0]) for n, P in mm.items()}
    ring = np.column_stack([centre + wide["side"] / 2 * np.cos(t), wide["front"] / 2 * np.sin(t)])
    top = views["top"]
    hits = []
    for grow in np.linspace(0.7, 1.3, 61):
        P = (ring - [centre, 0]) * grow + [centre, 0]
        hits.append(float((top.near_ink(P * scale["top"] + middle["top"]) <= top.error).mean()))
    hits = np.array(hits)
    close = np.abs(np.linspace(0.7, 1.3, 61) - 1) <= slack / min(wide.values())
    # a flared neck is drawn as many rings, so other sizes say nothing about chance; the same ring set aside does
    half = np.ptp(ring[:, 0]) / 2
    chance = max(float((top.near_ink((ring + [d, 0]) * scale["top"] + middle["top"]) <= top.error).mean()) for d in (-half, half))
    if hits[close].max() <= 0.5 or hits[close].max() <= chance + 0.25:
        return None
    if abs(foot["side"] - foot["front"]) > slack:
        raise ValueError(f"the views disagree about the raised part: it stands at {foot['side']:.2f} mm above the middle from the side, {foot['front']:.2f} mm from the front")
    high = {n: P[0][:, 1].max() - foot[n] for n, P in mm.items()}
    if abs(high["side"] - high["front"]) > slack:
        raise ValueError(f"the views disagree about the raised part: {high['side']:.2f} mm high from the side, {high['front']:.2f} mm from the front")

    # the front view is drawn about the middle plane, so it gives the profile, with its small rings
    source = whole["front"] if fine else views["front"]
    P = (fine or cut["front"])[0]
    lying = View(np.column_stack([P[:, 1], -P[:, 0]]), stroke=source.stroke)
    described(lying, "top")
    k = float(scale["front"][1])
    profile = _profile(lying, 1 / k)
    base, crest = min(c[:, 0].min() for c, _ in profile), max(c[:, 0].max() for c, _ in profile)      # set by its top: with its rings its foot may lie elsewhere

    def make(solid, built):
        """Fuse the part to the finished body, which comes centred on its own extents; both end up about the whole's."""
        from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
        from . import booleans
        # everything but the base line, carried straight down into the body
        keep = [(c, s) for c, s in profile if c[:, 0].max() > base + 2 * lying.error / k]
        end = keep[-1][0][-1]
        deep = end[0] - built["sizeMm"][1] / 4
        down = [(np.linspace(end, [deep, end[1]], 6), True), (np.linspace([deep, end[1]], [deep, 0.], 6), True)]
        oval = wide["side"] / wide["front"] if abs(wide["side"] - wide["front"]) > slack else 1.
        body = _revolved(keep + down, (1., oval))
        up, move, back = gp_Trsf(), gp_Trsf(), gp_Trsf()
        up.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)), -np.pi / 2)                      # z to y
        shift = {n: ((cut[n][1].min(0) + cut[n][1].max(0)) / 2 - middle[n]) / scale[n] for n in cut}      # the body's middle in the whole
        lift, along = np.mean([s[1] for s in shift.values()]), shift["side"][0]
        move.SetTranslation(gp_Vec(0, float(np.mean([foot[n] + high[n] for n in foot]) - crest), centre))
        back.SetTranslation(gp_Vec(0, float(lift), float(along)))
        body = BRepBuilderAPI_Transform(BRepBuilderAPI_Transform(body, up, True).Shape(), move, True).Shape()
        solid = BRepBuilderAPI_Transform(solid, back, True).Shape()
        return booleans.solids(booleans.sure(booleans.fuse(solid, body)))[0]

    rest = {}
    for n in ("side", "top", "front"):
        rest[n] = copy.deepcopy(views[n])
        if n in cut:
            rest[n].outline = cut[n][1]
            described(rest[n], n)
    # the part is made with its rings and its waist, so it is held against them too
    drawn = {}
    for n in cut:
        full = _hump(whole[n]) if fine else None
        if full:
            P = full[0] - whole[n].box.mean(0) + middle[n]
            both, gap = Polygon(cut[n][1]).buffer(0).union(Polygon(P).buffer(0)), views[n].error
            both = both.buffer(gap, join_style="mitre").buffer(-gap, join_style="mitre")
            drawn[n] = np.asarray(orient(max(getattr(both, "geoms", [both]), key=lambda g: g.area), 1).exterior.coords)[:-1]
    return rest, make, drawn, {"atMm": centre, "footMm": [span["front"], span["side"]], "highMm": high["front"], "inkFound": float(hits[close].max())}
