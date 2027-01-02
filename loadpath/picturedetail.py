"""What a product picture shows that a result does not: the picture's own lines inside the outline, less the result's.

`reference.score_image` asks whether the result's outline lies on the picture's edges. That is blind to a groove, a grille or a row of
holes the result leaves out: the outline is the same without them. This asks the other way round.

A line counts when the brightness steps there. Shading that turns over a rounded edge also rises above an edge detector's threshold, so
the rise is read at two widths: a step is as high at both, a slope twice as high at the double width. Lines within the outline's own
tolerance of a line of the result (silhouettes, depth steps, creases over 20 degrees) are explained; so is anything shorter than
four tolerances, which is where render grain ends.

Checked on 2026-12-31 against the four one-render products by eye: the pendant's groove, the room sensor's slats, 100 vents and the speaker
holes of the Ubo Pod are found, and the one mark on the watch is a real notch. Soft shadows and fillets are left alone.
"""
from __future__ import annotations

import numpy as np

CREASE = 20.0            # degrees between neighbouring pixels' normals that draw a line
STEP = 0.04              # height of a brightness step, of the picture's range
HOLE = 0.10              # height of the step at a hole's rim, likewise. Render grain in shade closes rings too: 0.04 to 0.06 there, 0.19 up at real holes
SHARE = 0.10             # missing lines, of the outline's length, a result may have. A choice: a notch passes, a groove or a grille does not


def _lines(r, tol):
    """The lines a drawing of the rendered result would have. `tol` in mm of depth."""
    from .reference import outline

    L = outline(r["mask"])
    depth = np.where(np.isfinite(r["depth"]), r["depth"], 1e6)
    for ax in (0, 1):
        mid, turn = [slice(None)] * 2, [slice(None)] * 2
        mid[ax], turn[ax] = slice(1, -1), slice(0, -1)
        L[tuple(mid)] |= np.abs(np.diff(depth, 2, axis=ax)) > tol / 2
        cos = (r["normal"] * np.roll(r["normal"], -1, ax)).sum(-1)
        L[tuple(turn)] |= (cos < np.cos(np.radians(CREASE)))[tuple(turn)]
    return L


def _grey(rgb):
    """Brightness, 0 to 1 over the picture's range."""
    g = np.asarray(rgb, float)[..., :3] @ np.array([0.299, 0.587, 0.114])
    lo, hi = np.percentile(g, [1, 99])
    return (g - lo) / max(hi - lo, 1e-6)


def _rise(rgb, sigma):
    """Height of the brightness step at each pixel, of the picture's range, read at `sigma` pixels and at twice that."""
    from scipy import ndimage as ndi

    g = _grey(rgb)
    return [ndi.gaussian_gradient_magnitude(g, s) * s * np.sqrt(2 * np.pi) for s in (sigma, 2 * sigma)]


def steps(rgb, sigma=2.0):
    """Pixels where the picture steps rather than slopes."""
    from scipy import ndimage as ndi

    near, wide = _rise(rgb, sigma)
    return ndi.maximum_filter((near > STEP) & (wide < np.sqrt(2) * near), 3)


def missing(meshes, image, camera, tolerance: float = 1.0, out=None, grilles=None) -> dict:
    """The picture's lines that `meshes` (the halves and the parts that show) do not draw through `camera`.
    `grilles`, {id: corners in pixels}: areas of small holes. One missing line in there is a wrong hole, however short it is beside the
    outline: two of a room sensor's 56 slots came out as stubs and were 2% of it.
    Returns {"missingMm", "longestMm", "outlineMm", "share", "ok", "image", "wrongHoles": {id: mm missing}}."""
    from scipy import ndimage as ndi

    from . import reference
    from .raster import Camera, render

    cam = camera if isinstance(camera, Camera) else Camera.from_spec(camera)
    rgb, alpha = reference._load_image(image)
    whole = np.shape(rgb)[:2]
    rgb, alpha = reference._resize(rgb, alpha, cam.width, cam.height)
    edges, mask, _ = reference._reference(rgb, alpha, "render")
    r = render(meshes, cam)
    if not r["mask"].any():
        return {"ok": False, "error": "the camera does not see the result"}
    px = cam.mm_per_pixel(reference._depth_mm(r))
    tol = max(float(tolerance) / px, 1.5)                        # pixels
    drawn = _lines(r, tol * px)
    both = r["mask"] if mask is None else r["mask"] & mask
    left = edges & steps(rgb) & ndi.binary_erosion(both, iterations=int(np.ceil(tol))) & (ndi.distance_transform_edt(~drawn) > tol)
    lab, _ = ndi.label(left, np.ones((3, 3)))
    size = np.bincount(lab.ravel())
    size[0] = 0
    size[size < 4 * tol] = 0
    round_ = float(reference.outline(r["mask"]).sum() * px)
    res = {"missingMm": float(size.sum() * px), "longestMm": float(size.max() * px), "outlineMm": round_, "mmPerPixel": px}
    res["share"] = res["missingMm"] / max(round_, 1e-9)
    res["wrongHoles"] = {}
    for k, corners in (grilles or {}).items():
        from skimage.draw import polygon2mask
        area = polygon2mask(r["mask"].shape, np.asarray(corners, float)[:, ::-1] * np.divide(r["mask"].shape, whole))
        mine = size * (np.bincount(lab.ravel(), area.ravel(), len(size)) > 0)
        if mine.any():
            res["wrongHoles"][k] = float(mine.sum() * px)
    res["ok"] = bool(res["share"] <= SHARE) and not res["wrongHoles"]
    if out is not None:
        from PIL import Image
        shown = np.clip(rgb[..., :3], 0, 255).astype(np.uint8).copy()
        shown[drawn & r["mask"]] = (60, 120, 255)
        shown[ndi.binary_dilation(size[lab] > 0)] = (230, 30, 30)
        Image.fromarray(shown).save(out)
        res["image"] = str(out)
    return res


def _shape(P):
    """A hole's outline points on its face as an upright rounded rectangle, or a circle: (centre, size, round)."""
    from scipy.spatial import ConvexHull

    hull = P[ConvexHull(P).vertices]
    x, y = hull.T
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    lo, hi = P.min(0), P.max(0)
    size = hi - lo
    # what the corners lack of the box, against what a full end radius takes: 0 square, 1 a slot's or a circle's end
    lack = (size.prod() - area) / ((1 - np.pi / 4) * size.min() ** 2)
    return (lo + hi) / 2, size, float(np.clip(lack, 0, 1))


def _even(v, tol):
    """Readings of one level take its middle: the level most of them are within `tol` of first, then the rest."""
    out, left = v.copy(), np.ones(len(v), bool)
    while left.any():
        near = (np.abs(v[:, None] - v[None]) <= tol) & left
        best = near[int(np.argmax(np.where(left, near.sum(1), -1)))]
        out[best], left = np.median(v[best]), left & ~best
    return out


def _walls(fit, found, left):
    """Grows each hole to its far rim. Seen at a slant, a hole shows the wall of the skin beside the dark, often as bright as the face, and a
    line that ends open shuts it off: `left`, the edges no closed region has. Such a line is the rim of the hole it is next to when it lies
    within the hole's width, spans at least half of it, and is no further off than the hole is narrow. Checked on a room sensor whose
    slots are 8.6 and 3.66 mm tall: read 8.1 and 3.2 where the line stayed open and 8.8 and 3.8 where it happened to close."""
    from scipy import ndimage as ndi

    lab, _ = ndi.label(left, np.ones((3, 3)))
    grown = {}
    for i, box in enumerate(ndi.find_objects(lab), 1):
        uv = np.argwhere(lab[box] == i)[:, ::-1] + [box[1].start + 0.5, box[0].start + 0.5]
        try:
            P, _ = fit.on_skin(uv)
        except ValueError:
            continue
        lo, hi, best = P.min(0), P.max(0), None
        for j, h in enumerate(found):
            ax, tol = "xyz".index(h["face"][1]), h["sigma"]
            flat = [k for k in range(3) if k != ax]
            if abs(P[:, ax].mean() - h["centre"][ax]) > tol:
                continue
            for a, b in ((0, 1), (1, 0)):                        # across the hole, and the way it is grown
                c, s = h["centre"][flat], np.asarray(h["size"]) / 2
                inside = lo[flat[a]] > c[a] - s[a] - tol and hi[flat[a]] < c[a] + s[a] + tol and hi[flat[a]] - lo[flat[a]] > s[a]
                for side in (-1, 1):
                    far = max(side * lo[flat[b]], side * hi[flat[b]]) - side * c[b] - s[b]
                    near = min(side * lo[flat[b]], side * hi[flat[b]]) - side * c[b]
                    if inside and near > 0 and 0 < far < 2 * s.min() and (best is None or far < best[0]):
                        best = far, j, b, side
        if best:
            far, j, b, side = best
            grown[j, b, side] = max(far, grown.get((j, b, side), 0.0))
    # one skin seen from one side: where most holes of a row grow, one whose line was broken grows as its neighbours do
    for i, h in enumerate(found):
        flat = [k for k in range(3) if k != "xyz".index(h["face"][1])]
        for b in (0, 1):
            row = [j for j, o in enumerate(found) if o["face"] == h["face"] and abs(o["centre"][flat[b]] - h["centre"][flat[b]]) <= h["sigma"]
                   and np.all(np.abs(np.subtract(o["size"], h["size"])) <= 2 * h["sigma"])]
            for side in (-1, 1):
                had = [grown[j, b, side] for j in row if (j, b, side) in grown]
                h.setdefault("grow", []).append((b, side, grown.get((i, b, side), float(np.median(had)) if 2 * len(had) > len(row) else 0.0)))
    for h in found:
        for b, side, far in h.pop("grow"):
            h["size"][b] += far
            h["centre"][[k for k in range(3) if k != "xyz".index(h["face"][1])][b]] += side * far / 2


def _barred(grey, line, whole, lines):
    """What one line shuts in, `whole`, without the bars between holes. The rims of two neighbours can touch at a stray pixel; the bar between
    them is then shut in too, and a room sensor's last two slots became one square hole (2027-01-02). A cell shut in that is as bright as
    the face outside, and without which the rest falls in two, is such a bar. The cell alone is not enough: a slot's lit wall is as bright."""
    from scipy import ndimage as ndi

    ring = np.ones((3, 3), bool)

    def parts(w):
        return ndi.binary_opening(ndi.binary_erosion(w, ring), ring)

    face = ndi.binary_dilation(whole, ring, 3) & ~whole & ~lines
    cells, n = ndi.label(whole & ~line)
    if n < 2 or not face.any():
        return parts(whole)
    face = np.median(grey[face])
    for k in range(1, n + 1):
        cell = cells == k
        if abs(np.median(grey[cell]) - face) < STEP and ndi.label(parts(whole & ~cell))[1] > ndi.label(parts(whole))[1]:
            whole = whole & ~cell
    return parts(whole)


def holes(fit, rgb, within=None, skip=None, square=20.0, sigma=1.4) -> list:
    """The small openings a picture shows in the body of `fit` (a `oneview.PictureFit`): regions closed by a line where the brightness
    steps, laid on the face they are on. `within`, `skip`: boolean pixel masks, only there, not there. Holes of one size on one
    face share it, and rows line up, both within the reading's error of two pixels: a person draws a grille, not 100 holes.

    Returns [{"face", "centre", "size", "round", "sigma"}]. What cannot be told is whether one goes through: a screw's recess reads alike."""
    from scipy import ndimage as ndi
    from skimage.measure import find_contours

    from . import reference

    rgb = np.asarray(rgb, float)
    H, W = rgb.shape[:2]
    rise = ndi.maximum_filter(_rise(rgb, sigma)[0], 3)
    edge = reference.reference_edges(rgb[..., :3], sigma) & (rise > STEP + (HOLE - STEP) / 2)
    grey = _grey(rgb)
    ring, largest = np.ones((3, 3), bool), max(H, W) / 8            # a window or the outline itself is no hole: windows are marked by hand

    def closed(edge):
        full, line = np.zeros((H, W), bool), ndi.label(ndi.binary_dilation(edge, ring), ring)[0]
        for i, box in enumerate(ndi.find_objects(line), 1):
            if max(q.stop - q.start for q in box) <= largest:
                whole = ndi.binary_fill_holes(np.pad(line[box] == i, 1))
                full[box] |= _barred(np.pad(grey[box], 1, mode="edge"), np.pad(line[box] == i, 1), whole, np.pad(line[box] > 0, 1))[1:-1, 1:-1]
        return full

    full = closed(edge)
    if within is not None:
        # A mark drawn by hand runs through the rim of the slots at its end: cut there, a slot was left a stub at its top. So a hole
        # mostly inside is read whole, and the edges cut at the mark serve where a hole's rim runs on into a line outside it.
        lab, n = ndi.label(full)
        inside = np.append(False, ndi.mean(within, lab, np.arange(1, n + 1)) > 0.5) if n else np.zeros(1, bool)
        full = inside[lab] | closed(edge & within)
    lab, n = ndi.label(full)
    found = []
    for i, box in enumerate(ndi.find_objects(lab), 1):
        spot = lab[box] == i
        if spot.sum() < 40:                                      # too few pixels to have a shape
            continue
        at = np.array([box[1].start, box[0].start])
        if skip is not None and (skip[box] & spot).any():
            continue
        rim = np.median(rise[box][spot & ~ndi.binary_erosion(spot, ring)])
        if rim < HOLE:
            continue
        uv = max(find_contours(np.pad(spot, 1).astype(float), 0.5), key=len)[:, ::-1] - 1 + at + 0.5
        try:
            P, N = fit.on_skin(uv)
        except ValueError:                                       # over the outline: a step between product and ground
            continue
        m = N.mean(0) / np.linalg.norm(N.mean(0))
        ax = int(np.argmax(np.abs(m)))
        if np.degrees(np.arccos(min(1, abs(m[ax])))) > square:
            continue
        flat = [k for k in range(3) if k != ax]
        c, size, round_ = _shape(P[:, flat])
        px = float(np.sqrt(np.ptp(P[:, flat], 0).prod() / max(np.ptp(uv, 0).prod(), 1)))
        centre = P.mean(0)
        centre[flat] = c
        found.append({"face": "+-"[int(m[ax] < 0)] + "xyz"[ax], "centre": centre, "size": size, "round": round_, "sigma": 2 * px})
    _walls(fit, found, edge & ~ndi.binary_dilation(full, ring, 2))
    for face in {h["face"] for h in found}:
        some = [h for h in found if h["face"] == face]
        flat = [k for k in range(3) if k != "xyz".index(face[1])]
        tol = float(np.median([h["sigma"] for h in some]))
        a, b = (_even(np.array([h["size"][k] for h in some]), 2 * tol) for k in range(2))
        kinds = {}
        for h, *key in zip(some, a, b):
            kinds.setdefault(tuple(key), []).append(h)
        for same in kinds.values():
            size, r = np.median([h["size"] for h in same], 0), float(np.median([h["round"] for h in same]))
            if abs(size[0] - size[1]) < tol and r > 0.5:
                size, r = np.full(2, size.mean()), 1.0
            for h in same:
                h["size"], h["round"] = size.tolist(), 1.0 if r > 0.7 else 0.0 if r < 0.3 else r
        for k in flat:
            for h, v in zip(some, _even(np.array([h["centre"][k] for h in some]), tol)):
                h["centre"][k] = float(v)
        for h in some:
            h["centre"] = h["centre"].tolist()
    return found


def groove(fit, rgb, pixels, ax, at, sigma=1.4):
    """The groove a joint line sits in: the outermost lines beside the marked level that run along it, as (low, high) mm on body axis `ax`,
    or None where the line has no width to read. A line counts when it covers half the marked length; the search stops a quarter of
    the body away, before the outline."""
    from . import reference

    rgb, marked = np.asarray(rgb, float)[..., :3], np.asarray(pixels, float)
    edge = reference.reference_edges(rgb, sigma) & (_rise(rgb, sigma)[0] > HOLE)
    uv = np.argwhere(edge)[:, ::-1] + 0.5
    along = np.argmax(np.ptp(marked, 0))
    lo, hi = marked[:, along].min(), marked[:, along].max()
    uv = uv[(uv[:, along] >= lo) & (uv[:, along] <= hi)]
    ok, P, _ = fit.scene.hit(fit.scene.frame(fit.x), uv, 24)
    P, column = P[ok] * fit.slab.half, uv[ok][:, along].astype(int)
    M, _ = fit.on_skin(marked)
    pixel = float(np.median(np.linalg.norm(np.diff(M, axis=0), axis=1) / np.linalg.norm(np.diff(marked, axis=0), axis=1)))
    reach = np.ptp(fit.skin()[0][:, ax]) / 4
    levels = np.arange(at - reach, at + reach, pixel)
    strong = [z for z in levels if len(np.unique(column[np.abs(P[:, ax] - z) <= 2 * pixel])) > 0.5 * (hi - lo)]
    if not strong or not min(strong) < at < max(strong) or max(strong) - min(strong) < 6 * pixel:      # the two lines' own widths
        return None
    peak = lambda some: float(max(some, key=lambda z: len(np.unique(column[np.abs(P[:, ax] - z) <= pixel]))))      # noqa: E731
    ends = [z for z in strong if z - min(strong) <= 4 * pixel], [z for z in strong if max(strong) - z <= 4 * pixel]
    return peak(ends[0]), peak(ends[1])
