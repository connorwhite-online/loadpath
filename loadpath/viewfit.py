"""Two or three concept views to one smooth closed body, with no mesh.

`outlinefit` turns one silhouette into an envelope whose depth is given and
whose sections are ellipses. A side view and a top view of the same product
share its length, so depth and width are both read off the pictures here,
and an optional front view settles what the first two leave open: how square
the sections are and how high their widest point sits.

    from loadpath.viewfit import body_from_views
    rep = body_from_views("side.png", "top.png", "body.step", length=120, front="front.png")

What the pictures are taken to be (all of it stated in the report):

- orthographic views on a plain background, long axis level: side = length
  across, height up; top = length across the same way round; front = width
  across, height up. A shaded top view drawn end for end cannot be told from the
  right one: the two share nothing but the length. In line drawings the lines across both can tell (`viewmatch`). Perspective shows only as
  a miss (`views`, in px).
- the body mirrors left to right. The top and front outlines are tested for
  it and refused beyond the tolerance.
- one skin with no corner. With a front view, outlines that have corners go to
  `body_with_edges` instead: walls that meet in the edges the views show.

The body is one closed form on (phi end to end, theta round the section):

    x = w (cos + sum e_m (cos - cos m))            m = 3, 5, 7
    y = c + b (sin + sum e_m (sin -+ sin m)) + d2 cos^2 + d4 sin^2 2
    z = l + t sin                                  (cos, sin of theta)

w, b, t are sine series in phi, c, l cosine series; d_m goes with sin^m phi and
e_m with sin^(m-1) phi. Those parities are what makes the ends smooth:
near an end phi is a radius, and a function on a disc has no k-th harmonic
below the k-th power of the radius. So every curvature is continuous everywhere, ends
included, before any spline is fitted. The side outline is theta = +-90
exactly: a full Fourier series of a closed curve.

The coefficients minimise third derivatives (a jerk, so a plain egg costs
least) subject to the outlines: the smoothing is raised until the outlines
are missed by the tolerance, never tuned to a shape. The front outline is one
curve for the whole length, so it can only set one section shape: d_m and e_m
are single numbers, smoothed by the same rule. Without it they are zero, an
ellipse. Both are assumptions and named so in the report. One e_m serves x and
y: their difference only slides points along the section.

A front view also measures the other two: its scale comes from the width, so
its height is an independent reading (`crossCheck`).
"""
import numpy as np

__all__ = ["body_from_views", "body_with_edges", "fit_views", "Body", "read_view"]

TURNS = np.linspace(-np.pi / 2, np.pi / 2, 61)      # half a section, the other half mirrors


def read_view(image, outline=None):
    """The outline of one picture as (n, 2) points, right and up, in px."""
    from .outlinefit import _contour

    xy = _contour(image, outline)[:-1] * [1, -1]
    return xy - (xy.min(0) + xy.max(0)) / 2


def _even(P, n):
    """n points evenly spaced along a closed outline, and its unit normals."""
    Q = np.vstack([P, P[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    t = np.arange(n) * s[-1] / n
    out = np.column_stack([np.interp(t, s, Q[:, k]) for k in range(2)])
    # pixel steps are not slopes: take the tangent over a few px
    k = max(1, int(np.ceil(3 * n / s[-1])))
    d = np.roll(out, -k, 0) - np.roll(out, k, 0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    return out, np.column_stack([d[:, 1], -d[:, 0]])


class Body:
    """The closed form above. `q` stacks the series (w b t, c l) and the
    section numbers (d2 d4, e3 e5 e7)."""

    ODD, EVEN = ("w", "b", "t"), ("c", "l")
    SQUARE = (3, 5, 7)

    def __init__(self, order, q=None):
        self.k = np.arange(1, order + 1)
        sizes = [order] * 3 + [order + 1] * 2 + [2, len(self.SQUARE)]
        names = self.ODD + self.EVEN + ("d", "e")
        self.slot = dict(zip(names, np.split(np.arange(sum(sizes)), np.cumsum(sizes)[:-1])))
        self.q = np.zeros(sum(sizes)) if q is None else np.asarray(q, float)

    def at(self, theta, phi, jac=False):
        """Points at matching theta and phi, (n, 3) mm, and with `jac` their
        derivatives by the coefficients, (n, 3, len(q))."""
        q, slot = self.q, self.slot
        theta, phi = np.asarray(theta, float), np.asarray(phi, float)
        S, C = np.sin(np.outer(phi, self.k)), np.cos(np.outer(phi, np.r_[0, self.k]))
        f = {n: (S if n in self.ODD else C) @ q[slot[n]] for n in self.ODD + self.EVEN}
        c, s, r = np.cos(theta), np.sin(theta), np.sin(phi)
        gx = np.column_stack([(c - np.cos(m * theta)) * r ** (m - 1) for m in self.SQUARE])
        gy = np.column_stack([(s - np.sin(m * np.pi / 2) * np.sin(m * theta)) * r ** (m - 1) for m in self.SQUARE])
        e = q[slot["e"]]
        x, y = c + gx @ e, s + gy @ e
        dome = np.column_stack([(r * c) ** 2, r ** 4 * np.sin(2 * theta) ** 2])
        X = np.column_stack([f["w"] * x, f["c"] + f["b"] * y + dome @ q[slot["d"]], f["l"] + f["t"] * s])
        if not jac:
            return X
        J = np.zeros((len(phi), 3, len(q)))
        J[:, 0, slot["w"]], J[:, 1, slot["b"]], J[:, 2, slot["t"]] = S * x[:, None], S * y[:, None], S * s[:, None]
        J[:, 1, slot["c"]] = J[:, 2, slot["l"]] = C
        J[:, 1, slot["d"]] = dome
        J[:, 0, slot["e"]], J[:, 1, slot["e"]] = gx * f["w"][:, None], gy * f["b"][:, None]
        return X, J

    def __call__(self, theta, phi):
        """(nt, np, 3) points in mm on a grid."""
        T, P = np.meshgrid(theta, phi, indexing="ij")
        return self.at(T.ravel(), P.ravel()).reshape(len(theta), len(phi), 3)

    def outlines(self, phi):
        """Where the side and top views see the skin's edge: (theta, phi) of
        the samples and the two axes of the picture. The top's is one half,
        the other mirrors. A silhouette is a maximum over the surface, so
        picking the best sample is off by the square of the sample spacing."""
        X = self(TURNS, phi)
        hi, lo = TURNS[X[..., 1].argmax(0)], TURNS[X[..., 1].argmin(0)]
        return {"side": (np.r_[hi, lo[::-1]], np.r_[phi, phi[::-1]], [2, 1]),
                "top": (TURNS[X[..., 0].argmax(0)], phi, [2, 0])}

    def front(self, phi):
        """The outline seen along the length, (n, 2): the union of the sections."""
        import shapely

        X = self(TURNS, phi[1:-1])[..., :2]
        rings = np.concatenate([X, X[-2:0:-1] * [-1, 1]]).transpose(1, 0, 2)
        whole = shapely.union_all(shapely.make_valid(shapely.polygons(rings)))
        if whole.geom_type != "Polygon":
            whole = max(whole.geoms, key=lambda g: g.area)
        return np.asarray(whole.exterior.coords)[:-1]


def _half(name, P, N=None):
    """The half of a mirrored outline that the fit works on."""
    keep = P[:, 1] >= 0 if name == "top" else np.ones(len(P), bool)
    return P[keep] if N is None else (P[keep], N[keep])


def _residuals(body, phi, targets):
    """Distances normal to the side and top outlines, mm, both ways, and their
    derivatives with the matches held."""
    from scipy.spatial import cKDTree

    R, J = [], []
    for name, (theta, ph, axes) in body.outlines(phi).items():
        Q, N, tree = targets[name]
        X, D = body.at(theta, ph, jac=True)
        P, D = X[:, axes], D[:, axes]
        for here, there in ((np.arange(len(P)), tree.query(P)[1]), (cKDTree(P).query(Q)[1], np.arange(len(Q)))):
            w = 1 / np.sqrt(len(here))
            R.append(((P[here] - Q[there]) * N[there]).sum(1) * w)
            J.append(np.einsum("ijk,ij->ik", D[here], N[there]) * w)
    return np.concatenate(R), np.vstack(J)


def _misses(body, drawn):
    """Two-way distance of the outlines, mm, both sampled finer than the
    tolerance so that the spacing does not count as a miss."""
    from scipy.spatial import cKDTree

    phi = np.linspace(0, np.pi, 721)
    curves = {name: body.at(theta, ph)[:, axes] for name, (theta, ph, axes) in body.outlines(phi).items()}
    curves["top"] = np.vstack([curves["top"], curves["top"][::-1] * [1, -1]])
    if "front" in drawn:
        curves["front"] = body.front(phi[::3])
    out = {}
    for name, Q in drawn.items():
        P = _even(curves[name], len(Q))[0]
        out[name] = np.r_[cKDTree(Q).query(P)[0], cKDTree(P).query(Q)[0]]
    return out


def _roughness(body):
    """Diagonal weights: the third derivative of every harmonic. The section
    numbers have their own (`across`)."""
    r = np.zeros(len(body.q))
    for n in body.ODD + body.EVEN:
        r[body.slot[n]] = (np.r_[0, body.k] if n in body.EVEN else body.k) ** 3.
    return r


def fit_views(side, top, front=None, *, tolerance, order=10):
    """Fit a Body to outlines in mm (side (z, y), top (z, x), front (x, y)).
    Returns the body and the misses by view, mm."""
    from scipy.spatial import cKDTree

    targets, drawn = {}, {}
    for name, P in (("side", side), ("top", top), ("front", front)):
        if P is not None:
            P = np.asarray(P, float)
            round_ = np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1).sum()
            drawn[name] = _even(P, int(np.clip(8 * round_ / tolerance, 720, 20000)))[0]
            Q, N = _half(name, *_even(P, 480))
            targets[name] = Q, N, cKDTree(Q)
    phi = np.linspace(0, np.pi, 121)
    body = Body(order)
    half = np.ptp(targets["side"][0][:, 0]) / 2
    q = body.q
    q[body.slot["l"][1]] = -half
    q[body.slot["b"][0]] = np.ptp(targets["side"][0][:, 1]) / 2
    q[body.slot["w"][0]] = np.ptp(targets["top"][0][:, 1]) / 2
    free = np.r_[tuple(body.slot[n] for n in body.ODD + body.EVEN)]
    section = np.r_[body.slot["d"], body.slot["e"]]
    rough = _roughness(body)

    def lengthwise(q, weight, rounds=12):
        """The series, from the side and top outlines."""
        R = np.diag(weight * rough)
        for _ in range(rounds):
            r, J = _residuals(Body(order, q), phi, targets)
            step = np.linalg.lstsq(np.vstack([J, R])[:, free], -np.r_[r, R @ q], rcond=None)[0]
            q = q.copy()
            q[free] += step
            if np.abs(step).max() < 1e-2 * tolerance:
                break
        return q

    def across(q, weight):
        """The section numbers, from the front outline with the series held:
        solved apart because the front outline jumps between stations."""
        from scipy.optimize import least_squares

        ray = np.linspace(-np.pi / 2, np.pi / 2, 91)

        def reach(P):
            a = np.arctan2(P[:, 1], P[:, 0])
            i = np.argsort(a)
            return np.interp(ray, a[i], np.hypot(*P.T)[i])

        want = reach(targets["front"][0])

        def miss(p):
            trial = q.copy()
            trial[section] = p
            return np.r_[(reach(Body(order, trial).front(phi[::3])) - want) / np.sqrt(len(ray)), weight * stiff * p]

        b, w = q[body.slot["b"][0]], q[body.slot["w"][0]]
        stiff = np.r_[2, 4, body.SQUARE] ** 3. * np.r_[1, 1, np.full(len(body.SQUARE), w)]
        got = least_squares(miss, q[section], x_scale=np.r_[b, b, np.full(len(section) - 2, 0.1)], diff_step=1e-3, max_nfev=40)
        q = q.copy()
        q[section] = got.x
        return q

    # Loosen the smoothing until every outline is met, then stop: anything
    # closer would be fitting the drawing's pixels.
    best = None
    for weight in 10. ** np.arange(-1, -6.1, -0.5):
        q = lengthwise(q, weight)
        body = Body(order, q)
        miss = _misses(body, drawn)
        if front is not None and max(np.percentile(miss[n], 99) for n in ("side", "top")) <= tolerance:
            for section_weight in 10. ** np.arange(-1, -6.1, -0.5):
                q = across(q, section_weight)
                body = Body(order, q)
                miss = _misses(body, drawn)
                if np.percentile(miss["front"], 99) <= tolerance:
                    break
        worst = max(np.percentile(v, 99) for v in miss.values())
        if best is None or worst < best[0]:
            best = worst, body, miss, weight
        if worst <= tolerance:
            break
    _, body, miss, weight = best
    body.weight = float(weight)
    return body, miss


def body_faces(body, tolerance=1e-3):
    """Eight quintic faces: quadrants meeting on the mirror plane and at half
    height, cut at half length. A body with two rounded ends has a curvature
    peak near each and a valley between, so an end-to-end face holds three
    extrema by its form; the cut puts one end in each. One net, periodic round
    the section, is fitted and then split, so the joins keep its continuity.
    Returns the faces and the spline's miss of the body, mm."""
    from scipy.interpolate import BSpline
    from .surfacing import Surface, basis

    for n, spans in ((8, 8), (16, 12), (32, 16), (32, 24)):      # round the section, end to end
        kv = np.r_[[0.] * 5, np.linspace(0, 1, spans + 1), [1.] * 5]
        u = np.arange(8 * n) / (8 * n)
        v = (1 - np.cos(np.linspace(0, np.pi, 8 * spans + 1))) / 2
        A = np.asarray(basis(n, 5, True, u))
        B = BSpline.design_matrix(v, kv, 5).toarray()
        X = body(2 * np.pi * u - np.pi / 2, np.pi * v)
        # both ends are points: hold them exactly
        ends = X[:, [0, -1]].mean(0)
        Y = X - B[None, :, [0]] * ends[0] - B[None, :, [-1]] * ends[1]
        inner = np.einsum("iu,jv,uvk->ijk", np.linalg.pinv(A), np.linalg.pinv(B[:, 1:-1]), Y, optimize=True)
        net = np.concatenate([np.broadcast_to(ends[0], (n, 1, 3)), inner, np.broadcast_to(ends[1], (n, 1, 3))], 1)
        whole = Surface(net, 5, 5, uperiodic=True, vknots=kv)
        faces, miss, s = [], 0., np.linspace(0, 1, 31)
        for i in range(4):
            for j in range(2):
                g = whole.geom.Copy()
                g.Segment(i / 4, (i + 1) / 4, j / 2, (j + 1) / 2)
                f = Surface.from_geom(g)
                P = f.poles.copy()
                P[:, -j] = ends[j]                               # rounding of the split
                faces.append(f.with_poles(P))
                want = body(np.pi / 2 * (i - 1 + s), np.pi / 2 * (j + s))
                miss = max(miss, float(np.linalg.norm(faces[-1](s, s) - want, axis=-1).max()))
        if miss <= tolerance:
            break
    return faces, miss


def _line_art(view):
    from . import drawingview
    if isinstance(view, (list, np.ndarray)) and np.ndim(view) == 2:
        return False                             # a trace or a mask
    return drawingview._ink(drawingview._pixels(view)) is not None


def _turned_round(view):
    from .drawingview import _pixels
    a = view if isinstance(view, list) else _pixels(view)
    if np.ndim(a) == 2 and np.shape(a)[1] == 2:
        return -np.asarray(a, float)
    return np.asarray(a)[::-1, ::-1]


def body_with_edges(side, top, front, out, *, length, detail=None, section=None):
    """Three views to a solid with sharp edges where the outlines have sharp
    corners and blends where they are drawn round (`drawingview` reads, `drawnbody` builds, and
    `drawnround` when the front view is a circle or an ellipse; `top` may then be None for a circle).
    `section`: a hatched section along the length, for hollows (`drawnhollow`).
    The limit is twice what each drawing resolves (`View.error`), since outline and fit both carry it.

    Raises ValueError when the views contradict each other: a top view that only matches turned round,
    or front and side heights further apart than the smallest detail kept."""
    from dataclasses import replace
    from . import drawnarm, drawnbody, drawnhollow, drawnround, viewmatch
    from .drawingview import DETAIL, read

    def one(view, kind, detail=detail):
        traced = isinstance(view, (list, np.ndarray)) and np.ndim(view) == 2 and np.shape(view)[1] == 2
        return read(None if traced else view, kind, outline=view if traced else None, detail=detail)

    length = float(length)
    views = {"front": one(front, "front")}
    turned = drawnround.ellipse(views["front"]) is not None
    if not turned and views["front"].ink is not None:
        # a round body with a handle or a spout
        made = drawnarm.body_with_arms(side, front, length, section)
        if made:
            solid, seen, scale, built, hollows = made
            return {**_held(solid, seen, scale, out), "route": "turned", **_told(built), "scoops": [], "arms": built["arms"], "hollow": hollows,
                    "assumed": ["orthographic views", "the body is round at every station", "the arms' sides are flat",
                                "the widest closed area inside an arm is a through hole"]}
    if turned:
        # a turned body is symmetric in every long view, and a step in its profile is a ring, not a detail to leave out
        views["side"] = one(side, "top", 0 if detail is None else detail)
        views["top"] = views["side"] if top is None else one(top, "top", 0 if detail is None else detail)
    elif top is None:
        raise ValueError("the front view is not a circle: a top view is needed as well")
    else:
        views["side"], views["top"] = one(side, "side"), one(top, "top")
    size = {n: np.ptp(v.box, axis=0) for n, v in views.items()}
    width, height = length * size["top"][1] / size["top"][0], length * size["side"][1] / size["side"][0]
    seen = width * size["front"][1] / size["front"][0]
    cross = {"heightSideMm": float(height), "heightFrontMm": float(seen), "limitMm": float(height * (detail or DETAIL))}
    cross["agree"] = bool(abs(seen - height) <= cross["limitMm"])
    if not cross["agree"]:
        raise ValueError(f"the views disagree: {height:.2f} mm high from the side, {seen:.2f} mm from the front"
                         + (" (small raised details left out)" if any(v.details for v in views.values()) else ""))
    round_, lines = None, []
    if views["side"].ink is not None and views["front"].ink is not None and not turned:
        lines = [h * height for h in viewmatch.level_lines(views["side"], views["front"])]
    if views["side"].ink is not None and views["top"].ink is not None and top is not None:
        round_ = viewmatch.end_for_end(views["side"], views["top"])
        if round_["verdict"] == "turned round":
            raise ValueError("the top view is drawn the other way round from the side view: the lines across both match only when it is "
                             f"turned end for end ({round_['turned']:.2f} against {round_['asDrawn']:.2f} as drawn, chance {round_['chance']:.2f})")
    found = {"crossCheck": cross, "topView": round_, "linesRoundMm": lines}
    box = {"side": (length, height), "top": (length, width), "front": (width, height)}
    scale = {n: size[n] / box[n] for n in views}
    hollows = None

    def emptied(solid):
        nonlocal hollows
        if section is None:
            return solid
        solid, hollows = drawnhollow.hollowed(solid, cut, views, scale, length, turned)
        return solid

    if section is not None:
        cut = one(section, "top" if turned else "side", 0)
        if cut.ink is None:
            raise ValueError("expected a line drawing with hatched walls as the section view")
    if turned:
        solid, built = drawnround.turned(views["side"], None if top is None else views["top"], views["front"], length)
        solid = emptied(solid)
        return {**_held(solid, views, scale, out), "route": "turned", **_told(built), **found, "scoops": built["scoops"], "hollow": hollows,
                "assumed": ["orthographic views", "the section is the front view's ellipse at every station"]
                + (["the top view is the same as the side view"] if top is None else [])}
    # a round part standing on the top is made apart from the body it stands on
    whole = {n: one(v, n, 0) for n, v in (("side", side), ("front", front))} if views["front"].joints else None
    part = whole and drawnround.raised(views, whole, scale)
    plain, stand = (part[0], part[1]) if part else (views, None)
    if part:
        views = {n: replace(v, outline=part[2].get(n, v.outline)) for n, v in views.items()}

    def build(**how):
        solid, built = drawnbody.build(plain["side"], plain["top"], plain["front"], length, **how)
        if stand:
            solid = stand(solid, built)
            built["sizeMm"] = [width, height, length]
        return emptied(solid), built

    solid, built = build()
    held, sides = _held(solid, views, scale, out), "sum"
    if not held["ok"]:
        # sides that narrow in proportion to the width, if the drawing is met that way
        try:
            other = build(scaled=True)
            again = _held(other[0], views, scale, out)
        except (ValueError, RuntimeError):
            again = None
        worst = lambda h: max(r["p99Px"] / r["limitPx"] for r in h["views"].values())                  # noqa: E731
        if again and (again["ok"], -worst(again)) > (held["ok"], -worst(held)):
            solid, built, held, sides = *other, again, "scaled"
        else:
            held = _held(solid, views, scale, out)
    return {**held, "route": "edges", **_told(built), **found, "sides": sides, "raised": part[3] if part else None, "hollow": hollows,
            "assumed": ["orthographic views", "left-right mirror symmetry",
                        "each wall is the sum of the two outlines that show it edge-on" if sides == "sum"
                        else "the sides narrow in proportion to the width; every other wall is the sum of the two outlines that show it edge-on",
                        "details smaller than a twentieth of a view are left out"]}


def _told(built):
    return {"sizeMm": [float(v) for v in built["sizeMm"]], "edges": built["edges"], "blends": built["blends"],
            "whyNotContinuous": built.get("whyNotContinuous"), "leftSharp": built.get("leftSharp", [])}


def _held(solid, views, scale, out):
    """Write the solid, read it back and hold it against every drawn outline."""
    from scipy.spatial import cKDTree
    from . import booleans, classa, drawnbody, viewmatch
    from .drawingview import _spaced
    from .step import read_step
    from .surfacing import write_step
    write_step(solid, str(out))
    back = read_step(str(out))
    quality = classa.check(back, detail=True)
    closed = quality["counts"]["openEdges"] == 0 and booleans.is_valid(back)
    rows = {}
    for n, P in drawnbody.silhouettes(back).items():
        if n not in views:
            continue
        o = views[n].outline
        Q = _spaced(o - views[n].box.mean(0), 0.5)
        P = _spaced(P * scale[n], 0.5)
        d = np.r_[cKDTree(P).query(Q)[0], cKDTree(Q).query(P)[0]]
        k = 1 / scale[n][0]
        rows[n] = {"p99Mm": float(np.percentile(d, 99) * k), "rmsPx": float(np.sqrt((d ** 2).mean())), "p99Px": float(np.percentile(d, 99)),
                   "maxPx": float(d.max()), "mmPerPixel": float(k), "limitPx": 2 * views[n].error, "strokePx": views[n].stroke,
                   "tiltDeg": views[n].tilt, "lopsidedPx": views[n].lopsided, "leftOut": views[n].details}
    met = all(r["p99Px"] <= r["limitPx"] for r in rows.values())
    return {"step": str(out), "ok": bool(met and closed), "closed": bool(closed), "views": rows,
            "limitPx": max(r["limitPx"] for r in rows.values()), "limitMm": max(r["limitPx"] * r["mmPerPixel"] for r in rows.values()),
            "faces": quality["counts"]["faces"], "innerLines": viewmatch.confirm(back, views, scale), "quality": quality, "body": None}


def body_from_views(side, top, out, *, length, front=None, tolerance_px=None, turn_top=False, section=None):
    """Side, top and optionally front picture (path, array, mask or (n, 2)
    pixel trace) to a closed STEP. Returns a report; `ok` needs a valid solid
    that meets every outline, `quality` is the Class-A grade beside it.

    With a front view, line drawings go to `body_with_edges`, and so do pictures
    it follows closer than one smooth skin does. `turn_top`: the top view is
    drawn end for end, turn it round. `top` may be None when the front view is a circle. `section`: a hatched lengthwise section, drawn like the side view, for a hollow."""
    from . import classa
    from .step import read_step
    from .surfacing import sew_solid, write_step
    from .viewlines import UNCERT_PX

    length = float(length)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("length must be a positive finite dimension in mm")
    px = UNCERT_PX if tolerance_px is None else float(tolerance_px)

    if turn_top and top is not None:
        top = _turned_round(top)
    if top is None:
        if front is None:
            raise ValueError("expected a top view, or a round front view that makes one unnecessary")
        return body_with_edges(side, None, front, out, length=length, section=section)
    drawn = [_line_art(v) for v in (side, top) + (() if front is None else (front,))]
    if any(drawn):
        if front is None:
            raise ValueError("a line drawing needs a front view as well: without it nothing says which corners run lengthwise")
        return body_with_edges(side, top, front, out, length=length, section=section)
    if section is not None:
        raise ValueError("a section view goes with line drawings, not with shaded pictures")

    def read(view):
        a = view if isinstance(view, (list, np.ndarray)) else None
        traced = a is not None and np.ndim(a) == 2 and np.shape(a)[1] == 2
        return read_view(None if traced else view, a if traced else None)

    views, scale = {"side": read(side), "top": read(top)}, {}
    for name in views:
        scale[name] = length / np.ptp(views[name][:, 0])
    if front is not None:
        views["front"] = read(front)
        scale["front"] = np.ptp(views["top"][:, 1]) * scale["top"] / np.ptp(views["front"][:, 0])
    mm = {n: P * scale[n] for n, P in views.items()}
    tol = px * max(scale.values())

    from scipy.spatial import cKDTree
    for name, flip in (("top", [1, -1]), ("front", [-1, 1])):
        if name in mm:
            Q = _even(mm[name], 720)[0]
            off = np.percentile(cKDTree(Q).query(Q * flip)[0], 99)
            if off > 2 * tol:
                raise ValueError(f"the {name} view is not symmetric left to right: {off:.2f} mm out")
    cross = None
    if front is not None:
        a, b = np.ptp(mm["side"][:, 1]), np.ptp(mm["front"][:, 1])
        cross = {"heightSideMm": float(a), "heightFrontMm": float(b), "limitMm": 2 * tol, "agree": bool(abs(a - b) <= 2 * tol)}
        if not cross["agree"]:
            raise ValueError(f"the views disagree: {a:.2f} mm high from the side, {b:.2f} mm from the front")

    body, miss = fit_views(mm["side"], mm["top"], mm.get("front"), tolerance=tol)
    if front is not None:
        # the same pictures as a body with edges: kept if it follows them closer than one smooth skin
        try:
            edged = body_with_edges(side, top, front, out, length=length)
        except (ValueError, RuntimeError):
            edged = None                         # an outline with no walls to it: smooth is right
        if edged and edged["ok"] and max(v["p99Mm"] for v in edged["views"].values()) < max(np.percentile(v, 99) for v in miss.values()):
            return edged
    faces, spline = body_faces(body, tolerance=min(tol / 20, 1e-3 * length / 100))
    solid = sew_solid(faces)
    write_step(solid, str(out))
    back = read_step(str(out))
    quality = classa.check(back, detail=True)
    # one limit in mm for all: the coarsest picture sets what the others can be held to
    rows = {n: {"p99Mm": float(np.percentile(v, 99)), "rmsPx": float(np.sqrt((v ** 2).mean()) / scale[n]), "p99Px": float(np.percentile(v, 99) / scale[n]),
                "maxPx": float(v.max() / scale[n]), "mmPerPixel": float(scale[n])} for n, v in miss.items()}
    met = all(np.percentile(v, 99) <= tol for v in miss.values())
    closed = quality["counts"]["openEdges"] == 0
    X = body(np.linspace(-np.pi, np.pi, 181), np.linspace(0, np.pi, 181))
    return {"step": str(out), "ok": bool(met and closed), "closed": closed, "views": rows, "limitPx": px, "limitMm": float(tol),
            "sizeMm": np.ptp(X.reshape(-1, 3), axis=0).tolist(), "splineMissMm": spline, "faces": len(faces),
            "crossCheck": cross, "quality": quality, "body": body,
            "assumed": ["orthographic views", "left-right mirror symmetry", "one smooth skin"]
            + ["one section shape for the whole length, from the front view" if front is not None
               else "elliptical sections, widest at mid height (no front view)"]}
