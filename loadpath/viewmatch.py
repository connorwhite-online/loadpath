"""Do the drawn views agree with each other, and do the lines inside them confirm the solid?

`end_for_end(side, top)`: the two views share only their length, so a top view drawn the
wrong way round fits as well as the right one. What gives it away is where things
cross the length: a corner in the side outline is a line across the top view, and a
seam or a step crosses both. Each view gives a profile, for every station along the
length, of the longest unbroken line across it; the two profiles are correlated as drawn and
with the top view turned round. Whether a correlation means anything is read
from the same two profiles slid past each other: a verdict needs one way round to beat
all but one in twenty slides, and the other not to. Otherwise it is undetermined, which is the honest answer
for a bar of soap.

`level_lines(side, front)`: the lines that go round the body, held only where both views draw them.

`confirm(solid, views)`: every sharp edge of the solid is projected into the views where it
lies inside the outline and looked up in the ink. Shading strokes are ink too, so an edge
counts as drawn only where ink is closer to it than to the same edge moved sideways.
"""
import numpy as np

__all__ = ["end_for_end", "confirm", "level_lines"]

STATIONS = 400
CHANCE = 0.05
RIGHT_ACROSS = 0.75                               # of the view's width there: longer than half cannot be two shading strokes
RIM = 0.02                                        # share of the length at each end where every view has its own outline


def _upright(view):
    """The ink turned level and cut to the outline's box, rows up, and the outline as a mask."""
    from scipy import ndimage as ndi
    from skimage.draw import polygon2mask
    lo, hi = np.floor(view.outline.min(0)), np.ceil(view.outline.max(0))
    u, v = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
    uv = view.turned(np.column_stack([u.ravel(), v.ravel()]) + view.shift, back=True) * [1, -1] + view.origin
    ink = ndi.map_coordinates(view.ink.astype(float), uv[:, ::-1].T, order=1, mode="constant").reshape(u.shape) > 0.5
    return ink, polygon2mask(u.shape[::-1], view.outline - lo).T


def _across(view, up=False):
    """For stations along the length (or up the height): the longest line across the view, as a share of the view's own extent there."""
    from scipy import ndimage as ndi
    ink, solid = _upright(view)
    if up:
        ink, solid = ink.T, solid.T
    w = max(1, int(round(view.stroke)))
    # a pen line wavers by a stroke and skips about as much
    ink = ndi.binary_dilation(ink, np.ones((1, w + (w % 2 == 0))))
    ink = ndi.binary_closing(np.pad(ink, 2 * w), np.ones((2 * w + 1, 1)))[2 * w:-2 * w, 2 * w:-2 * w] & solid
    run, best = np.zeros(ink.shape[1]), np.zeros(ink.shape[1])
    for row in ink:
        run = (run + 1) * row
        best = np.maximum(best, run)
    share = best / np.maximum(solid.sum(0), 1)
    n = ink.shape[1]
    rim = max(3 * w, int(RIM * n))                                  # the outline's own ends cross every view
    share[:rim] = share[n - rim:] = 0
    x = (np.arange(STATIONS) + 0.5) / STATIONS * n
    return ndi.maximum_filter1d(share, max(1, n // STATIONS))[x.astype(int)]


def _corner_stations(view, upper):
    lo, hi = view.outline.min(0), view.outline.max(0)
    mid = (lo + hi) / 2
    out = np.zeros(STATIONS)
    for j in view.joints:
        if j.radius is None or (upper and j.at[1] <= mid[1]):
            continue
        # a rounded corner is drawn as a line where the round starts, where it ends, or both
        half = np.tan(np.radians(min(abs(j.turn), 150)) / 2) * j.radius
        for x in {j.at[0] - half, j.at[0], j.at[0] + half}:
            s = (x - lo[0]) / (hi[0] - lo[0])
            if RIM < s < 1 - RIM:
                out[min(STATIONS - 1, int(s * STATIONS))] = 1
    return out


def end_for_end(side, top):
    """{"verdict": "agree" | "turned round" | "undetermined", "asDrawn", "turned": correlation, "chance": what sliding reaches}"""
    from scipy.ndimage import gaussian_filter1d
    width = STATIONS * max(2 * v.error / np.ptp(v.outline[:, 0]) for v in (side, top))
    a = np.maximum(_across(side), _corner_stations(side, True))
    b = np.maximum(_across(top), _corner_stations(top, False))
    a, b = (gaussian_filter1d(p ** 2, width) for p in (a, b))      # squared: one line right across outweighs many short strokes
    a, b = a - a.mean(), b - b.mean()
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    if scale < 1e-12:
        return {"verdict": "undetermined", "asDrawn": 0., "turned": 0., "chance": 1.}
    right, wrong = float(a @ b / scale), float(a @ b[::-1] / scale)
    clear = int(np.ceil(3 * width))
    slides = np.array([a @ np.roll(c, k) / scale for c in (b, b[::-1]) for k in range(clear, STATIONS - clear)])
    bar = float(np.quantile(slides, 1 - CHANCE))
    verdict = "undetermined" if (right > bar) == (wrong > bar) else "agree" if right > bar else "turned round"
    return {"verdict": verdict, "asDrawn": right, "turned": wrong, "chance": bar}


def level_lines(side, front):
    """Heights (share of the height, from the bottom) where a line runs right
    along the side view and right across the front view too: a crease, a seam or the start of a
    round that goes round the body. One view alone is not enough: it could be shading."""
    from scipy import ndimage as ndi
    a, b = _across(side, up=True), _across(front, up=True)
    slack = max(1, int(np.ceil(STATIONS * sum(v.error / np.ptp(v.outline[:, 1]) for v in (side, front)))))
    both = np.minimum(*(ndi.maximum_filter1d(p, 2 * slack + 1) for p in (a, b)))
    lab, n = ndi.label(both > RIGHT_ACROSS)
    return [float((s[0].start + s[0].stop) / 2 / STATIONS) for s in ndi.find_objects(lab)]


def confirm(solid, views, scale):
    """Which edges of the solid are drawn inside the views. `scale`: px per mm by view and axis.
    Returns counts and the share of edge length found, by view."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from shapely import contains_xy
    from shapely.geometry import Polygon
    from .softedge import _sharp, edge_list
    axes = {"side": [2, 1], "top": [2, 0], "front": [0, 1]}
    eye = {"side": (0, 1), "top": (1, 1), "front": (2, -1)}
    out, lines = {}, []
    for e in edge_list(solid):
        if not _sharp(solid, e):
            continue
        c = BRepAdaptor_Curve(e)
        t = np.linspace(c.FirstParameter(), c.LastParameter(), 25)
        P = np.array([c.Value(float(x)).Coord() for x in t])
        lines.append(P)
    for name, v in views.items():
        if v.ink is None:
            continue
        inner = Polygon(v.outline - (v.outline.min(0) + v.outline.max(0)) / 2).buffer(-3 * v.error)
        mid = (v.outline.min(0) + v.outline.max(0)) / 2
        rows = []
        for P in lines:
            Q = P[:, axes[name]] * scale[name]
            long = float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum())
            axis, sign = eye[name]
            if long < 10 * v.error or not contains_xy(inner, *Q.T).mean() > 0.8 or (P[:, axis] * sign).mean() < 0:
                continue                         # too short to read, on the outline, or on the far side
            d = np.gradient(Q, axis=0)
            n = np.column_stack([-d[:, 1], d[:, 0]]) / np.linalg.norm(d, axis=1)[:, None]
            hit = [(v.near_ink(Q + mid + k * v.error * n) <= v.error).mean() for k in (0, -4, 4, -6, 6)]
            rows.append({"lengthPx": long, "drawn": bool(hit[0] > 0.5 and hit[0] > np.mean(hit[1:]) + 0.25), "ink": float(hit[0])})
        total = sum(r["lengthPx"] for r in rows)
        out[name] = {"edges": len(rows), "drawn": sum(r["drawn"] for r in rows),
                     "share": float(sum(r["lengthPx"] for r in rows if r["drawn"]) / total) if total else None}
    return out
