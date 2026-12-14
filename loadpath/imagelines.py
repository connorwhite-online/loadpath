"""
Character lines read from concept images, lifted onto the generated mesh.

`viewlines` takes lines a person marked in a picture. This module marks them:
`image_lines(mesh, images, symmetry=None) -> (lines, report)`, with lines in
the form `resurface(mesh, lines=...)` takes ({"points", "kind", "radius",
"closed"} plus what was measured: "views", "confidence", "trim", ...).

1. `foreground_mask`: the object against a plain studio background that has a
   soft cast shadow on the floor. Darkness is not the cue (the tyres are
   darker than the shadow, the shadow darker than the paint's highlights).
   Measured on the four truck renders: the background is neutral to 2 levels
   and noise is 1 level; the shadow is neutral and cool (saturation 0.08
   median, 0.15-0.18 at the 99.5th percentile; blue >= red and green), smooth (its
   gradient below the median gradient of the dim pixels) and 20-60 % of the
   background luminance (a tyre is below 15 %, a paint highlight is bright
   and not cool). The mask is a marker watershed on the colour gradient:
   background markers are pixels within 6 sigma of the border colour, the
   floor's bright halo, and large smooth cool-grey cores that touch the
   background; object markers are saturated pixels (> 0.3) and pixels darker
   than half of the shadow's own darkest percentile. Holes are filled unless
   most of the hole is background (a gap under the body). The boundary falls on
   the strongest edge between a shadow and a tyre. Not solved: a highlight as
   bright as the background that touches the outline is taken for background.
2. `detect_lines`: edges inside the mask. The colour gradient (structure
   tensor of R, G, B at sigma 1) is thinned to its ridge (non-maximum
   suppression) and kept by hysteresis between two levels read from the
   object's own gradient distribution (median + 4 and + 8 robust sigma:
   smooth shading is the bulk, an edge is an outlier of it). The thin edges
   are cut at junctions into strokes; strokes shorter than 8 blur widths
   (the profile is averaged over that many independent samples) or lying on
   the silhouette outline (within 3 px) are dropped. The silhouette is the
   mask's own outline and is no character line.
3. `edge_profile`: the physics of sharpness. Across a stroke the colour is
   projected on the direction of its contrast and averaged along the stroke
   (windows of 8 blur widths); the 10-90 % rise width is the sharpness. The
   blur width w0 is measured on the silhouette outline where the object stands
   against the plain background (a silhouette is sharp whatever the surface does).
   A surface crease (a normal discontinuity) is a step as wide as the blur; a
   fillet of radius r turning the normal by theta spreads the shading over an
   arc r * theta, so the width in quadrature with w0 gives
   r = sqrt(w^2 - w0^2) * mm_per_px / theta. ASSUMED: theta = 90 degrees (the
   FeatureLine default), the 10-90 % rise is taken as 0.59 of the whole ramp (a
   cosine ramp; the real fraction follows the light: 0.29 on the synthetic
   test's raking light), and the picture's slant is not known per pixel, so
   r is a lower bound within a factor of about 3 (the test states it). kind = "crease" when w is
   within w0 + 2 sigma (the silhouette windows' own spread), else "ridge" with
   that radius. A stroke whose two sides differ in chromaticity by more than
   anywhere inside a smooth surface (99th percentile of the chromaticity
   change over random same-spacing pairs that no edge separates) is a colour
   boundary (paint / cladding / glass), not a shading change: it is labelled
   "trim": True and kind "ridge" (a trim line is a seam, not a crease; its
   radius is the same width read).
4. `image_lines`: each picture's camera is fitted (viewlines.fit_view on the
   foreground mask), strokes are cast on the mesh (lines_from_view,
   mirrored by `symmetry`) and snapped to the curvature crest (snap_to_crest).
   Consensus across views: a 3D line that another view's line lies on within
   the two marks' uncertainties along at least half of its length is the same
   line; it carries the views that saw it, and a confidence = views that saw
   it / views that could (the line is unoccluded in that view's depth image).

Checked against: a synthetic block with one crisp edge and one filleted edge
(tests/test_imagelines.py) and the Tripo truck's four renders (see the
report in /mnt/project-files/resurface/imagelines/).
"""
from __future__ import annotations

import json
import math

import numpy as np

__all__ = ["foreground_mask", "detect_lines", "edge_profile", "image_lines", "write_lines", "overlay", "render_lines", "main", "THETA"]

THETA = math.pi / 2.0      # ASSUMED turning angle of a fillet, see the docstring
RISE = 0.59                # 10-90 % rise / whole ramp of a cosine ramp: (1 - cos(pi t)) / 2 crosses 0.1 and 0.9 at t = 0.205, 0.795


def _rgb(image):
    if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
        from PIL import Image
        im = Image.open(image)
        if im.mode == "RGBA":
            bgc = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bgc, im)
        return np.asarray(im.convert("RGB")).astype(float)
    a = np.asarray(image).astype(float)
    return a[..., :3]


# ---------------------------------------------------------------- 1. the foreground

def _gradient_mag(a, sigma=1.0):
    from scipy import ndimage as ndi
    gx = [ndi.gaussian_filter(a[..., c], sigma, order=(0, 1)) for c in range(3)]
    gy = [ndi.gaussian_filter(a[..., c], sigma, order=(1, 0)) for c in range(3)]
    Jxx, Jyy, Jxy = (sum(g * g for g in gx), sum(g * g for g in gy), sum(u * v for u, v in zip(gx, gy)))
    tr, det = Jxx + Jyy, np.sqrt(((Jxx - Jyy) / 2) ** 2 + Jxy ** 2)
    lam = tr / 2 + det
    theta = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)      # direction of the largest change (x = column, y = row)
    return np.sqrt(np.maximum(lam, 0)), theta


def foreground_mask(image):
    """(mask, info) of the object in a studio picture, shadow on the floor excluded (see the module docstring)."""
    from scipy import ndimage as ndi
    from skimage.segmentation import watershed

    a = _rgb(image)
    H, W = a.shape[:2]
    L = a.mean(2)
    mx = a.max(2)
    sat = (mx - a.min(2)) / np.maximum(mx, 1)
    b = max(2, int(round(0.01 * min(H, W))))
    border = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    db = np.linalg.norm(border - bg, axis=1)
    sig = max(1.4826 * float(np.median(np.abs(db - np.median(db)))), 1.0)
    fg = np.linalg.norm(a - bg, axis=2) > 6.0 * sig
    Lbg = float(L[~fg].mean())
    st = ndi.generate_binary_structure(2, 1)
    r = max(2, int(round(0.004 * min(H, W))))
    g, _ = _gradient_mag(a, 1.0)
    cool = ((a[..., 2] - a[..., 0]) >= -1) & ((a[..., 2] - a[..., 1]) >= -1)
    dim = fg & (L < 0.8 * Lbg)
    smooth = g < (np.percentile(g[dim], 50) if dim.any() else 0.0)
    sh = dim & (sat < 0.2) & cool & smooth
    sh = ndi.binary_erosion(sh, st, iterations=r)
    lab, n = ndi.label(sh)
    near_bg = ndi.binary_dilation(~fg, st, iterations=2 * r + 2)
    if n:
        sz = ndi.sum(sh, lab, range(1, n + 1))
        touch = ndi.maximum(near_bg, lab, range(1, n + 1))
        sh = np.isin(lab, [i + 1 for i in range(n) if sz[i] > 0.002 * H * W and touch[i]])
    halo = fg & (sat < 0.1) & (L >= 0.8 * Lbg) & (g < np.percentile(g[~fg], 99.9) + 1.0)
    halo = ndi.binary_erosion(halo, st, iterations=r)
    lab, n = ndi.label(halo)
    if n:
        touch = ndi.maximum(near_bg, lab, range(1, n + 1))
        halo = np.isin(lab, [i + 1 for i in range(n) if touch[i]])
    bgm = (~fg) | sh | halo
    Lsh = float(np.percentile(L[sh], 0.5)) if sh.any() else 0.2 * Lbg
    objm = ndi.binary_erosion((sat > 0.3) | (L < 0.5 * Lsh), st, iterations=1) & ~bgm
    markers = np.zeros((H, W), int)
    markers[bgm] = 1
    markers[objm] = 2
    m = watershed(g, markers) == 2
    m = ndi.binary_opening(m, st, iterations=1)
    lab, n = ndi.label(m)
    if n > 1:
        m = lab == (1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))))
    # holes are filled (windows, glass) unless they are the background seen through the part (a gap under the body)
    holes = ndi.binary_fill_holes(m) & ~m
    hl, hn = ndi.label(holes)
    m = m | holes
    if hn:
        share = ndi.mean(bgm, hl, range(1, hn + 1))
        m &= ~np.isin(hl, [i + 1 for i in range(hn) if share[i] > 0.5])
    info = {"background": bg.tolist(), "noise_sigma": sig, "shadow_px": int(sh.sum()),
            "shadow_L_p05": float(np.percentile(L[sh], 0.5)) if sh.any() else None,
            "mask_share": float(m.mean())}
    return m, info


# ---------------------------------------------------------------- 2. strokes

def _nms(mag, theta):
    from scipy import ndimage as ndi
    H, W = mag.shape
    yy, xx = np.mgrid[:H, :W].astype(float)
    dx, dy = np.cos(theta), np.sin(theta)
    p = ndi.map_coordinates(mag, [yy + dy, xx + dx], order=1, mode="nearest")
    q = ndi.map_coordinates(mag, [yy - dy, xx - dx], order=1, mode="nearest")
    return (mag >= p) & (mag >= q)


def _trace(pix):
    """Cut a thin 8-connected pixel set at its junctions and walk each piece
    from an end: a list of (n, 2) arrays of (row, col)."""
    from scipy import ndimage as ndi
    S = np.ones((3, 3), int)
    nb = ndi.convolve(pix.astype(int), S, mode="constant") - 1
    nb = np.where(pix, nb, 0)
    junction = pix & (nb >= 3)
    seg = pix & ~ndi.binary_dilation(junction, np.ones((3, 3), bool))
    lab, n = ndi.label(seg, structure=np.ones((3, 3)))
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        ys, xs = np.nonzero(lab[sl] == i)
        P = np.stack([ys + sl[0].start, xs + sl[1].start], 1)
        if len(P) < 3:
            continue
        # order along the stroke: a 1-D embedding by walking from the pixel farthest from an arbitrary one
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        from scipy.spatial import cKDTree
        t = cKDTree(P)
        pairs = t.query_pairs(1.5, output_type="ndarray")
        if len(pairs) == 0:
            continue
        w = np.linalg.norm(P[pairs[:, 0]] - P[pairs[:, 1]], axis=1)
        G = coo_matrix((w, (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P)))
        d0 = dijkstra(G, directed=False, indices=0)
        a = int(np.argmax(np.where(np.isfinite(d0), d0, -1)))
        da, pred = dijkstra(G, directed=False, indices=a, return_predecessors=True)
        b = int(np.argmax(np.where(np.isfinite(da), da, -1)))
        path = [b]
        while path[-1] != a and pred[path[-1]] >= 0:
            path.append(int(pred[path[-1]]))
        out.append(P[path][::-1].astype(float))
    return out


def _smooth_poly(P, s):
    """Gaussian smoothing of a pixel chain (ends held by reflection), sigma s samples."""
    from scipy import ndimage as ndi
    return np.stack([ndi.gaussian_filter1d(P[:, c], s, mode="nearest") for c in range(2)], 1)


def _sample(img, pts_rc):
    from scipy import ndimage as ndi
    return ndi.map_coordinates(img, [pts_rc[..., 0], pts_rc[..., 1]], order=1, mode="nearest")


def _unit_tangent_normal(P):
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    return T, np.stack([-T[:, 1], T[:, 0]], 1)      # normal: tangent turned 90 degrees (row, col)


def edge_profile(a, P, half=8.0, step=0.25, win=None):
    """Mean cross-edge colour profile of a stroke `P` ((n, 2) rows, cols) in
    windows of `win` samples. Returns a list of dicts for the windows:
    {"width": 10-90 % rise width (px), "contrast": colour step (levels), "lo", "hi": the two sides' mean colours,
    "i0", "i1": sample range}. The profile is the colour projected on the
    direction of the step; its two plateaus are the means over the outer thirds."""
    n = len(P)
    win = n if win is None else max(int(win), 4)
    Ps = _smooth_poly(P, 2.0) if n > 8 else P
    T, N = _unit_tangent_normal(Ps)
    ts = np.arange(-half, half + 1e-9, step)
    out = []
    starts = list(range(0, max(n - win, 0) + 1, max(win // 2, 1)))
    for i0 in starts:
        i1 = min(i0 + win, n)
        pts = Ps[i0:i1, None, :] + N[i0:i1, None, :] * ts[None, :, None]
        prof = np.stack([_sample(a[..., c], pts) for c in range(3)], axis=-1)       # (m, nt, 3)
        # each sample's sign of the step: orient the normal so the step rises
        k = len(ts)
        outer = max(k // 3, 1)
        d = prof[:, -outer:].mean(1) - prof[:, :outer].mean(1)
        dm = d.mean(0)
        c = float(np.linalg.norm(dm))
        if c < 1e-6:
            continue
        u = dm / c
        s = prof @ u                                    # (m, nt)
        # samples whose own step runs against the window's (a wiggle in the stroke's own normal) are flipped
        flip = np.sign(s[:, -outer:].mean(1) - s[:, :outer].mean(1))
        s = np.where(flip[:, None] >= 0, s, s[:, ::-1])
        m = s.mean(0)
        lo, hi = m[:outer].mean(), m[-outer:].mean()
        if hi - lo < 1e-6:
            continue
        z = (m - lo) / (hi - lo)
        zz = np.maximum.accumulate(np.clip(z, 0, 1))        # a monotone rise
        def at(level):
            j = int(np.searchsorted(zz, level))
            if j <= 0 or j >= len(zz):
                return float("nan")
            f = (level - zz[j - 1]) / max(zz[j] - zz[j - 1], 1e-9)
            return ts[j - 1] + f * step
        w = at(0.9) - at(0.1)
        mid = at(0.5)
        rgb_lo = prof[:, :outer].mean((0, 1))
        rgb_hi = prof[:, -outer:].mean((0, 1))
        out.append({"width": float(w), "contrast": float(hi - lo), "lo": rgb_lo, "hi": rgb_hi,
                    "i0": i0, "i1": i1, "offset": float(mid)})
    return out


def _chroma(c):
    c = np.asarray(c, float)
    return c[..., :2] / np.maximum(c.sum(-1, keepdims=True), 1.0)


def detect_lines(image, mask=None, view_scale_mm=None):
    """Strokes of the picture inside `mask` (default `foreground_mask`) with
    their sharpness read. Returns (strokes, info). A stroke: {"points_px"
    ((n, 2) u, v: column, row, pixel centres at +0.5), "width_px", "contrast", "trim", "windows"} (see
    the module docstring for the rules and where each level comes from)."""
    from scipy import ndimage as ndi
    from skimage.filters import apply_hysteresis_threshold

    a = _rgb(image)
    H, W = a.shape[:2]
    if mask is None:
        mask, _ = foreground_mask(a)
    mag, theta = _gradient_mag(a, 1.0)
    inner = ndi.binary_erosion(mask, iterations=3)
    v = mag[inner]
    med = float(np.median(v))
    sg = 1.4826 * float(np.median(np.abs(v - med)))
    low, high = med + 4.0 * sg, med + 8.0 * sg
    thin = _nms(mag, theta) & (mag > low) & inner
    keep = apply_hysteresis_threshold(np.where(thin, mag, 0.0), low, high)
    keep &= thin
    # blur from the silhouette: where the outline has plain background just outside
    outline = mask & ~ndi.binary_erosion(mask)
    O = _trace(outline)
    bgcol = np.median(a[~ndi.binary_dilation(mask, iterations=6)].reshape(-1, 3), axis=0)
    dd = np.linalg.norm(a - bgcol, axis=2)[~ndi.binary_dilation(mask, iterations=6)]
    plain = np.linalg.norm(a - bgcol, axis=2) <= 6.0 * max(1.4826 * float(np.median(np.abs(dd - np.median(dd)))), 1.0)
    outside = plain & ~mask
    w0s = []
    for P in O:
        if len(P) < 40:
            continue
        for win in edge_profile(a, P, half=6.0, win=24):
            i0, i1 = win["i0"], win["i1"]
            mid = P[(i0 + i1) // 2].astype(int)
            # the outside of the outline is plain background there (the shadow side is not a clean step)
            y, x = mid
            ys, xs = slice(max(y - 6, 0), y + 7), slice(max(x - 6, 0), x + 7)
            if outside[ys, xs].sum() < 0.3 * outside[ys, xs].size:
                continue
            if win["contrast"] > 60 and np.isfinite(win["width"]):
                w0s.append(win["width"])
    if len(w0s) < 5:
        w0, sw0 = 2.0, 0.5
    else:
        w0 = float(np.median(w0s))
        sw0 = max(1.4826 * float(np.median(np.abs(np.array(w0s) - w0))), 0.1)
    Lmin = 8.0 * w0
    sil = ndi.distance_transform_edt(~outline)
    strokes = []
    for P in _trace(keep):
        if len(P) < Lmin:
            continue
        P = _smooth_poly(P, 1.5) if len(P) > 6 else P
        if np.median(sil[np.clip(P[:, 0].astype(int), 0, H - 1), np.clip(P[:, 1].astype(int), 0, W - 1)]) <= 3.0:
            continue
        wins = edge_profile(a, P, half=max(4 * w0, 6.0), win=int(Lmin))
        wins = [w for w in wins if np.isfinite(w["width"]) and w["contrast"] > 0]
        if not wins:
            continue
        strokes.append({"points_px": np.stack([P[:, 1] + 0.5, P[:, 0] + 0.5], 1), "windows": wins})
    # chromaticity change that shading alone makes: random same-spacing pairs that no edge separates
    rng = np.random.default_rng(0)
    ys, xs = np.nonzero(inner & ~ndi.binary_dilation(keep, iterations=int(4 * w0) + 2))
    dc = []
    if len(ys) > 100:
        sp = max(4 * w0, 6.0)
        for _ in range(3000):
            j = rng.integers(len(ys))
            ang = rng.uniform(0, 2 * math.pi)
            y2, x2 = ys[j] + sp * math.sin(ang), xs[j] + sp * math.cos(ang)
            if not (0 <= y2 < H - 1 and 0 <= x2 < W - 1) or not inner[int(y2), int(x2)]:
                continue
            c1 = a[ys[j], xs[j]]
            c2 = np.array([ndi.map_coordinates(a[..., c], [[y2], [x2]], order=1)[0] for c in range(3)])
            if min(c1.sum(), c2.sum()) < 60:       # dark pixels have no stable chromaticity
                continue
            dc.append(np.linalg.norm(_chroma(c1) - _chroma(c2)))
    chroma_level = float(np.percentile(dc, 99)) if len(dc) > 100 else 0.05
    for s in strokes:
        cw = [np.linalg.norm(_chroma(w["hi"]) - _chroma(w["lo"])) for w in s["windows"]
              if min(np.sum(w["hi"]), np.sum(w["lo"])) >= 60]
        s["chroma_step"] = float(np.median(cw)) if cw else 0.0
        s["trim"] = bool(s["chroma_step"] > chroma_level)
        s["width_px"] = float(np.median([w["width"] for w in s["windows"]]))
        s["contrast"] = float(np.median([w["contrast"] for w in s["windows"]]))
        s["length_px"] = float(np.linalg.norm(np.diff(s["points_px"], axis=0), axis=1).sum())
    info = {"blur_w0_px": w0, "blur_sigma_px": sw0, "blur_windows": len(w0s), "gradient_median": med,
            "gradient_sigma": sg, "edge_low": low, "edge_high": high, "min_length_px": Lmin,
            "chroma_level": chroma_level, "strokes": len(strokes)}
    return strokes, info


def _read(stroke, info, mm_per_px):
    """kind and radius (mm) of a stroke from its width against the blur."""
    w0, sw = info["blur_w0_px"], info["blur_sigma_px"]
    w = stroke["width_px"]
    soft = w > w0 + 2.0 * sw
    # the 10-90 % rise of a cosine-shaped ramp (the shading of a turning normal) is 0.59 of the whole ramp
    ex = math.sqrt(max(w * w - w0 * w0, 0.0)) / RISE if soft else 0.0
    r = ex * mm_per_px / THETA
    if stroke["trim"]:
        return "ridge", r
    return ("ridge", r) if soft else ("crease", 0.0)


# ---------------------------------------------------------------- 4. onto the mesh, across views

def _visible(mesh, view, P, tol_mm):
    """Share of the points an unoccluded ray from the view's camera reaches."""
    from .viewlines import _cast
    uv = view.camera.project(P)[:, :2]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < view.camera.width) & (uv[:, 1] >= 0) & (uv[:, 1] < view.camera.height)
    ok = np.zeros(len(P), bool)
    if inside.any():
        hit, Q, T, depth, d = _cast(mesh, view, uv[inside])
        o = view.camera.position
        want = np.linalg.norm(P[inside] - o, axis=1) if view.camera.perspective else (P[inside] - o) @ view.camera.forward
        ok[inside] = hit & (np.abs(np.nan_to_num(depth, nan=1e9) - want) <= tol_mm + 0.0)
    return float(ok.mean())


def _covered(A, B, tol):
    """Share of A's points within tol of the polyline B's samples."""
    from scipy.spatial import cKDTree
    from .viewlines import _resample3
    Bd = _resample3(B, False, max(tol / 2.0, 1e-3)) if len(B) > 1 else B
    return float(np.mean(cKDTree(Bd).query(A)[0] <= tol))


def image_lines(mesh, images, symmetry=None, hint=None, include_trim=True, snap=True, cast_faces=60000,
                min_support=0.5, progress=None):
    """Character lines from concept pictures, on `mesh` (mm; the frame resurface is given).
    `images`: paths or arrays (a list, or {name: image}); `hint`: camera hints per image
    (see viewlines.fit_view) or None. Returns (lines, report): lines as
    `resurface(lines=...)` takes them, each with "views" (names of the pictures that saw it), "confidence",
    "trim", "width_px", "radius"; the report holds per-view camera fit and counts."""
    import trimesh

    from . import viewlines as vl

    named = images if isinstance(images, dict) else {(f"view{i}" if not isinstance(im, str) else
                                                       im.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0]): im
                                                      for i, im in enumerate(images)}
    log = progress or (lambda *_: None)
    V, F = vl._decimate(mesh, 4000)
    coarse = trimesh.Trimesh(V, F, process=False)
    if len(mesh.faces) > cast_faces:
        Vc, Fc = vl._decimate(mesh, cast_faces)
        castm = trimesh.Trimesh(Vc, Fc, process=True)
    else:
        castm = mesh
    pieces, rep_views, views = [], {}, {}
    for name, im in named.items():
        a = _rgb(im)
        mask, minfo = foreground_mask(a)
        strokes, dinfo = detect_lines(a, mask)
        h = None if hint is None else (hint.get(name) if isinstance(hint, dict) else hint)
        view = vl.fit_view(coarse, mask, hint=h)
        views[name] = view
        marks = []
        meta = []
        shown = []
        for s in strokes:
            kind, r = _read(s, dinfo, view.mm_per_px)
            if s["trim"] and not include_trim:
                continue
            marks.append({"points_px": s["points_px"], "kind": kind})
            meta.append((s, kind, r))
            shown.append({"points_px": np.round(s["points_px"], 1).tolist(), "kind": kind, "radius": round(r, 2),
                          "trim": s["trim"], "width_px": round(s["width_px"], 2), "contrast": round(s["contrast"], 1)})
        lifted = vl.lines_from_view(castm, view, marks, symmetry=symmetry) if marks else []
        n_hit = 0
        for ln in lifted:
            s, kind, r = meta[ln["mark"]]
            if snap:
                try:
                    ln = vl.snap_to_crest(castm, ln)
                except Exception:  # noqa: BLE001
                    pass
            ln = dict(ln)
            ln.update(kind=kind, radius=float(r), trim=bool(s["trim"]), width_px=s["width_px"], contrast=s["contrast"],
                      chroma_step=s["chroma_step"], view=name)
            pieces.append(ln)
            n_hit += 1
        rep_views[name] = {"camera": view.to_dict(), "strokes": len(strokes), "marks": len(marks), "lifted": n_hit,
                           "mask": minfo, "detect": dinfo, "ok": view.ok, "marks": shown}
        log(name, rep_views[name]["camera"]["residual_px"], len(strokes), n_hit)
    lines = _consensus(castm, pieces, views, min_support)
    report = {"views": rep_views, "lines": len(lines),
              "consensus": int(sum(1 for ln in lines if len(ln["views"]) >= 2)),
              "crease": int(sum(1 for ln in lines if ln["kind"] == "crease")),
              "soft": int(sum(1 for ln in lines if ln["kind"] != "crease" and not ln["trim"])),
              "trim": int(sum(1 for ln in lines if ln["trim"]))}
    return lines, report


def _consensus(mesh, pieces, views, min_support):
    """Merge pieces seen in several views (see the module docstring); longest first."""
    def length(p):
        return float(np.linalg.norm(np.diff(p["points"], axis=0), axis=1).sum())
    order = sorted(range(len(pieces)), key=lambda i: -length(pieces[i]))
    kept = []
    for i in order:
        p = pieces[i]
        P = np.asarray(p["points"], float)
        hit = None
        for k in kept:
            tol = 2.0 * math.hypot(p["uncertainty_mm"], k["uncertainty_mm"])
            if _covered(P, k["points"], tol) >= min_support:
                hit = k
                break
        if hit is None:
            k = dict(p)
            k["points"] = P
            k["support"] = {p["view"]: 1}
            k["kind_votes"] = [(p["kind"], p["radius"])]
            kept.append(k)
        else:
            hit["support"][p["view"]] = hit["support"].get(p["view"], 0) + 1
            hit["kind_votes"].append((p["kind"], p["radius"]))
            hit["trim"] = bool(hit["trim"] and p["trim"])
    out = []
    for k in kept:
        seen = sorted(k["support"])
        could = []
        for name, v in views.items():
            tol = max(2.0 * v.mm_per_px, 1.0)
            if _visible(mesh, v, np.asarray(k["points"]), tol) >= 0.5:
                could.append(name)
        could = sorted(set(could) | set(seen))
        # radius: the median of the views that read it soft; crease only when every view reads a step
        soft = [r for kd, r in k["kind_votes"] if r > 0]
        kind = "ridge" if soft or k["trim"] else "crease"
        rec = {"points": np.asarray(k["points"]).tolist(), "kind": kind, "closed": bool(k["closed"]),
               "radius": float(np.median(soft)) if soft else 0.0, "trim": bool(k["trim"]),
               "views": seen, "visible_in": could, "confidence": len(seen) / max(len(could), 1),
               "width_px": k["width_px"], "contrast": k["contrast"], "mirror": bool(k["mirror"]),
               "uncertainty_mm": k["uncertainty_mm"], "mode": k["mode"]}
        out.append(rec)
    return out


def overlay(image, marks, mask=None):
    """The picture with its strokes drawn: cyan = crease, yellow = soft (ridge with a radius), magenta = trim;
    the foreground outline in blue."""
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    a = _rgb(image).astype(np.uint8)
    if mask is not None:
        a[mask & ~ndi.binary_erosion(mask)] = (0, 0, 255)
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    for mk in marks:
        col = (255, 0, 255) if mk["trim"] else ((0, 220, 220) if mk["kind"] == "crease" else (255, 210, 0))
        d.line([tuple(p) for p in mk["points_px"]], fill=col, width=2)
    return im


def render_lines(mesh, lines, path, direction=(0.8, 0.9, -0.55), size=(1400, 900)):
    """The mesh in clay with the 3D lines on it: green = seen in two or more views, orange = one view,
    magenta = trim; hidden parts of a line are not drawn."""
    from PIL import ImageDraw, Image
    from .raster import Camera, render, shade_image
    cam = Camera(direction=direction, up=(0, 0, 1), width=size[0], height=size[1])
    r = render(mesh, cam)
    im = Image.fromarray(shade_image(r))
    d = ImageDraw.Draw(im)
    depth = r["depth"]
    for ln in lines:
        P = np.asarray(ln["points"], float)
        S = cam.project(P)
        col = (255, 0, 255) if ln["trim"] else ((20, 160, 40) if len(ln["views"]) >= 2 else (230, 110, 0))
        run = []
        for u, v, z in S:
            ui, vi = int(u), int(v)
            ok = 0 <= ui < cam.width and 0 <= vi < cam.height and z <= depth[vi, ui] + 3.0
            if ok:
                run.append((u, v))
            else:
                if len(run) > 1:
                    d.line(run, fill=col, width=3)
                run = []
        if len(run) > 1:
            d.line(run, fill=col, width=3)
    im.save(path)


def main(argv=None):
    """python -m loadpath.imagelines MESH IMAGE... [--size MM] [--out DIR] [--sym]"""
    import argparse
    import os

    ap = argparse.ArgumentParser(prog="loadpath.imagelines")
    ap.add_argument("mesh")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--size", type=float, default=None, help="scale the mesh so its largest extent is this (mm)")
    ap.add_argument("--out", default="imagelines")
    ap.add_argument("--sym", action="store_true", help="mirror lines through the mesh's symmetries")
    a = ap.parse_args(argv)
    from .resurface import _raw_mesh
    from .symmetry import find_symmetries
    mesh = _raw_mesh(a.mesh, a.size, None, None)
    syms = find_symmetries(mesh) if a.sym else None
    names = {os.path.splitext(os.path.basename(p))[0]: p for p in a.images}
    lines, rep = image_lines(mesh, names, symmetry=syms, progress=print)
    os.makedirs(a.out, exist_ok=True)
    write_lines(lines, os.path.join(a.out, "lines.json"))
    slim = json.loads(json.dumps(rep, default=float))
    for v in slim["views"].values():
        v.pop("marks", None)
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(slim, f, indent=1)
    for n, p in names.items():
        im = _rgb(p)
        overlay(im, rep["views"][n]["marks"], foreground_mask(im)[0]).save(os.path.join(a.out, f"overlay-{n}.png"))
    import trimesh

    from . import viewlines as vl
    Vr, Fr = vl._decimate(mesh, 150000)
    render_lines(trimesh.Trimesh(Vr, Fr, process=False), lines, os.path.join(a.out, "lines-3d.png"))
    print({k: v for k, v in rep.items() if k != "views"})
    return 0


def write_lines(lines, path):
    with open(path, "w") as f:
        json.dump(lines, f, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    raise SystemExit(main())
