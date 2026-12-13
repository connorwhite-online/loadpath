"""
Character lines marked on a concept image, put on the generated mesh.

A generated mesh (Tripo, Meshy) comes from a picture, and the picture says
what the mesh cannot: which edges are meant as lines. A melted edge cannot
be told from a blend; a person (or an agent that has the picture) can mark
it. loadpath has no vision model and calls none: the marks are polylines in
the picture's pixels, `[{"points_px": [[u, v], ...], "kind": "crease"}]`.

Three steps turn them into the 3D lines `resurface(mesh, lines=...)` holds
as creases and ridges:

1. `fit_view(mesh, image)`: the camera the picture shows the mesh from. The
   picture's silhouette (a mask, or the part cut from a plain background:
   6 sigma of the border's scatter in colour distance to the median border colour,
   largest blob, holes filled) is matched to the mesh's: orthographic
   first (rotation, scale, shift), from the 6 axis views and 8 corner views
   with 8 rolls each (or `hint`), the best few refined by Nelder-Mead on the
   symmetric chamfer distance between the two outlines (px), coarse image
   then full. A perspective camera (distance and focal length free) is then
   fitted from that start and kept only if it explains the outline better
   than its three extra parameters cost (BIC on the chamfer residuals). The
   residual is reported in px and mm, with the runner-up pose (a symmetric
   part has two poses a silhouette cannot tell apart; both are said).
2. `lines_from_view`: each pixel polyline is cast along the camera's rays
   onto the mesh (first hit). Samples that miss, or jump in depth by more
   than a surface seen at that slant can (the mark runs behind an edge) are
   not joined across: the line is split there; a miss within the mark's own
   uncertainty of the silhouette is snapped to the rim (the mark followed
   the outline) and said so. A mirror symmetry adds the mirror images, so a
   mark on the visible side also holds the hidden side.
3. `snap_to_crest`: the mark says THAT there is a line and about where; the
   mesh says where exactly. A line is moved across the surface onto the
   curvature crest within `reach` (default: the mark's own uncertainty,
   a few pixels' footprint in mm plus the view's residual), using the
   curvature of featurelines.

After export `View.compare` reprojects the written STEP through the same
camera. A box displaced only in the STEP writer checks that the camera
does not follow a changed surface (tests/test_resurface.py).

Checked against: the bench's `remote` (benchmarks/generated.py): the clean
form rendered from a three-quarter view as the picture, its true top edge
(z = 16, rounded rectangle 140 x 44, 8 mm corners) projected as the marks,
the noisy generated mesh as the input (tests/test_viewlines.py).

Assumed, not measured: the mark's uncertainty is `UNCERT_PX` pixels of
footprint (a hand-placed point is good to a pixel or two); the rim snap
and the crest reach use it. The silhouette fit takes the part to be lit
against a plain background without a cast shadow.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .raster import DIRECTIONS, Camera, _raster, outline

__all__ = ["View", "fit_view", "lines_from_view", "snap_to_crest", "segment_image", "UNCERT_PX"]

UNCERT_PX = 2.0          # px, the uncertainty of a marked point (footprint scale), see the docstring
WORK = (112, 320)        # long side (px) of the coarse and the fine silhouette fit


# ---------------------------------------------------------------- the picture

def segment_image(image):
    """A boolean foreground mask from an image (path, array H x W x 3|4, or a
    mask). RGBA with real transparency: alpha > 127. Otherwise the colour
    distance to the median colour of the border (the plain background), cut
    at 6 sigma of the border's own scatter (>= 1 level), largest blob, holes filled."""
    from scipy import ndimage as ndi

    if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
        from PIL import Image
        image = np.asarray(Image.open(image).convert("RGBA"))
    a = np.asarray(image)
    if a.ndim == 2:
        return a.astype(bool)
    if a.ndim != 3 or a.shape[2] not in (3, 4):
        raise ValueError("an image is H x W x 3 or 4 (or a 2D mask)")
    if a.shape[2] == 4 and a[..., 3].min() < 255 and (a[..., 3] < 128).mean() > 0.001:
        m = a[..., 3] > 127
    else:
        rgb = a[..., :3].astype(float)
        b = max(2, int(round(0.01 * min(a.shape[:2]))))
        border = np.concatenate([rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3),
                                 rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)])
        bg = np.median(border, axis=0)
        d = np.linalg.norm(rgb - bg, axis=2)
        db = np.linalg.norm(border - bg, axis=1)
        sig = max(1.4826 * float(np.median(np.abs(db - np.median(db)))), 1.0)   # the border's own scatter, >= 1 level
        m = d > 6.0 * sig       # a shaded face can be any grey: only the background's own scatter is a safe cut
    lab, n = ndi.label(m)
    if n > 1:
        m = lab == (1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1)))))
    return ndi.binary_fill_holes(m)


# ---------------------------------------------------------------- the camera model

def _frame(forward, up=(0, 0, 1)):
    """Rows right, up, forward (raster.Camera's convention: right = forward x up)."""
    f = np.asarray(forward, float)
    f = f / np.linalg.norm(f)
    u = np.asarray(up, float)
    if abs(float(u @ f)) / np.linalg.norm(u) > 0.999:
        u = np.array([0.0, 1.0, 0.0])
    r = np.cross(f, u)
    r /= np.linalg.norm(r)
    return np.stack([r, np.cross(r, f), f])


def _rot(w):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(w).as_matrix()


class _Model:
    """Silhouette renderer for the fit: a coarse copy of the mesh and the
    parameters (rotation vector, log scale, shift) or, perspective, (rotation
    vector, log distance, log focal, shift)."""

    def __init__(self, V, F, centre, extent):
        self.T = V[F]
        self.centre, self.extent = centre, extent

    def screen(self, B0, p, W, H, perspective):
        B = B0 @ _rot(p[:3])
        X = (self.T.reshape(-1, 3) - self.centre) @ B.T
        if perspective:
            D, f = math.exp(p[3]), math.exp(p[4])
            z = X[:, 2] + D
            S = np.stack([0.5 * W + f * X[:, 0] / np.maximum(z, 1e-6) + p[5],
                          0.5 * H - f * X[:, 1] / np.maximum(z, 1e-6) + p[6], z], 1)
        else:
            s = math.exp(p[3])
            S = np.stack([0.5 * W + s * X[:, 0] + p[4], 0.5 * H - s * X[:, 1] + p[5], X[:, 2] + 2 * self.extent], 1)
        return S.reshape(-1, 3, 3)

    def mask(self, B0, p, W, H, perspective):
        return _mask(self.screen(B0, p, W, H, perspective), W, H)


def _mask(screen, W, H):
    depth = np.full((H, W), np.inf)
    owner = np.full((H, W), -1, np.int64)
    _raster(np.ascontiguousarray(screen), W, H, depth, owner)
    return owner >= 0


def _dt(mask_outline):
    from scipy import ndimage as ndi
    return ndi.distance_transform_edt(~mask_outline)


class _Target:
    """The picture's mask at one working size, with what the cost needs."""

    def __init__(self, mask, long_side):
        from scipy import ndimage as ndi
        H0, W0 = mask.shape
        self.k = min(1.0, long_side / max(H0, W0))
        self.mask = ndi.zoom(mask.astype(float), self.k, order=1) > 0.5 if self.k < 1 else mask.astype(bool)
        self.H, self.W = self.mask.shape
        self.out = outline(self.mask)
        self.dt = _dt(self.out)
        self.pts = np.argwhere(self.out)
        self.area = float(self.mask.sum())
        ys, xs = np.nonzero(self.mask)
        self.centroid = np.array([xs.mean(), ys.mean()])


def _cost(model, B0, p, tg, perspective):
    m = model.mask(B0, p, tg.W, tg.H, perspective)
    if m.sum() < 4:
        return 1e3
    o = outline(m)
    a = tg.dt[o].mean() if o.any() else 1e3
    b = _dt(o)[tg.pts[:, 0], tg.pts[:, 1]].mean()
    return float(0.5 * (a + b))


def _iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def _silhouette(mesh, camera, mask):
    """Full-resolution mean symmetric outline distance and silhouette IoU.
    Project vertices once, without allocating normal or material images."""
    if camera.frame or camera.position is None:
        raise ValueError("silhouette comparison requires a fixed camera")
    screen = camera.project(mesh.vertices)
    m = _mask(screen[mesh.faces], camera.width, camera.height)
    a, b = outline(m), outline(mask)
    # A result outside the frame has no outline to measure.
    res = float(0.5 * (_dt(a)[b].mean() + _dt(b)[a].mean())) if a.any() and b.any() else None
    return res, _iou(m, mask)


def _coarse_start(model, B0, tg):
    """Scale and shift that match the silhouette's area and centroid for a
    rotation B0 (closed form), and the IoU that gives."""
    W, H = tg.W, tg.H
    s0 = 0.5 * min(W, H) / model.extent
    p = np.array([0, 0, 0, math.log(s0), 0.0, 0.0])
    m = model.mask(B0, p, W, H, False)
    if m.sum() < 4:
        return p, 0.0
    s = s0 * math.sqrt(tg.area / m.sum())
    ys, xs = np.nonzero(m)
    c0 = np.array([xs.mean(), ys.mean()]) - np.array([0.5 * W, 0.5 * H])
    c1 = c0 * s / s0 + np.array([0.5 * W, 0.5 * H])
    p = np.array([0, 0, 0, math.log(s), *(tg.centroid - c1)])
    return p, _iou(model.mask(B0, p, W, H, False), tg.mask)


def _candidates(hint):
    if hint is None:
        dirs = [np.asarray(f, float) for f, _ in DIRECTIONS.values()]
        corner = [(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        out = []
        for f in dirs + [np.asarray(c, float) for c in corner]:
            f = f / np.linalg.norm(f)
            B = _frame(f, (0, 0, 1))
            for roll in np.arange(8) * math.pi / 4:
                c, s = math.cos(roll), math.sin(roll)
                R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])      # roll about the view axis
                out.append(R @ B)
        return out
    hs = hint if isinstance(hint, (list, tuple)) and not (len(hint) == 3 and np.isscalar(hint[0])) else [hint]
    out = []
    for h in hs:
        if isinstance(h, Camera):
            out.append(np.stack([h.right, h.up, h.forward]))
        elif isinstance(h, str):
            f, u = DIRECTIONS[h]
            out.append(_frame(f, u))
        elif isinstance(h, dict):
            out.append(_frame(h["direction"], h.get("up", (0, 0, 1))))
        else:
            a = np.asarray(h, float)
            out.append(a if a.shape == (3, 3) else _frame(a))
    return out


def _angle(B1, B2):
    """Degrees between two camera frames (the rotation taking one to the other)."""
    c = (np.trace(B1 @ B2.T) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(c, -1, 1))))


@dataclass
class View:
    """The camera a picture shows the mesh from, and how well it matches."""
    camera: Camera
    frame: np.ndarray                 # rows right, up, forward in world axes
    perspective: bool
    residual_px: float                # mean chamfer distance between the two outlines, px of the picture
    residual_mm: float                # the same in mm at the part's depth
    iou: float                        # silhouette overlap, 0..1
    mm_per_px: float                  # a pixel's footprint at the part's centre
    ok: bool                          # residual within `tolerance_px`
    ortho_residual_px: float
    runner_up: dict = field(default_factory=dict)   # {"angle_deg", "residual_px"} second pose >= 10 degrees away
    mask: np.ndarray | None = None    # the picture's mask

    def to_dict(self):
        return {"camera": self.camera.to_spec(), "perspective": self.perspective,
                "residual_px": round(self.residual_px, 3), "residual_mm": round(self.residual_mm, 3),
                "iou": round(self.iou, 4), "mm_per_px": round(self.mm_per_px, 4), "ok": self.ok,
                "ortho_residual_px": round(self.ortho_residual_px, 3), "runner_up": self.runner_up}

    def compare(self, mesh):
        """Reproject in the camera fitted to the input. The mm value is
        an image-plane distance at the original part's centre depth."""
        if self.mask is None:
            raise ValueError("silhouette comparison requires the image mask")
        res, iou = _silhouette(mesh, self.camera, self.mask)
        return {"iou": round(iou, 4), "residual_px": None if res is None else round(res, 3),
                "residual_mm": None if res is None else round(res * self.mm_per_px, 3)}


def _decimate(mesh, n=4000):
    V = np.asarray(mesh.vertices, float)
    F = np.asarray(mesh.faces)
    if len(F) <= n:
        return V, F
    try:
        m = mesh.simplify_quadric_decimation(face_count=n)
        if len(m.faces) > 0:
            return np.asarray(m.vertices, float), np.asarray(m.faces)
    except Exception:  # noqa: BLE001
        pass
    # vertex clustering at the cell size that leaves about n faces
    lo, hi = V.min(0), V.max(0)
    h = (float(mesh.area) / (n / 2.0)) ** 0.5
    key = np.floor((V - lo) / h).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    cnt = np.bincount(inv)
    C = np.stack([np.bincount(inv, V[:, i]) / cnt for i in range(3)], 1)
    G = inv[F]
    keep = (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])
    return C, G[keep]


def _nm(f, x0, steps, maxiter):
    from scipy.optimize import minimize
    r = minimize(f, x0, method="Nelder-Mead",
                 options=dict(initial_simplex=np.vstack([x0] + [x0 + np.eye(len(x0))[i] * steps[i]
                                                                 for i in range(len(x0))]),
                              maxiter=maxiter, xatol=1e-3, fatol=1e-4))
    return r.x, float(r.fun)


def fit_view(mesh, image, hint=None, tolerance_px=2.0, perspective=True, refine=4):
    """The camera `image` shows `mesh` from. `image`: a mask, an image array
    or a path (see `segment_image`). `hint`: None (the 6 axis views and 8
    corner views, 8 rolls each), a name from raster.DIRECTIONS, a direction
    vector the camera looks along, a 3 x 3 frame, a Camera, or a list of
    those. Returns a `View`; its `ok` is False when the outlines still differ
    by more than `tolerance_px` (about the mask edge's own quantisation and
    the segmentation): a bad match is said."""
    mask = segment_image(image)
    H0, W0 = mask.shape
    if min(H0, W0) < 8 or not outline(mask).any():
        raise ValueError("fit_view needs a visible foreground outline in an image of at least 8 x 8 pixels")
    V, F = _decimate(mesh)
    centre = 0.5 * (np.asarray(mesh.bounds[0]) + np.asarray(mesh.bounds[1]))
    extent = float(np.linalg.norm(mesh.extents))
    model = _Model(V, F, centre, extent)
    tc, tf = _Target(mask, WORK[0]), _Target(mask, WORK[1])

    # coarse: every candidate frame, closed-form scale and shift, ranked by IoU
    scored = []
    for B0 in _candidates(hint):
        p, iou = _coarse_start(model, B0, tc)
        scored.append((iou, B0, p))
    scored.sort(key=lambda t: -t[0])

    # refine the best few that are different poses
    picks = []
    for iou, B0, p in scored:
        if all(_angle(B0, q[1]) > 15.0 for q in picks):
            picks.append((iou, B0, p))
        if len(picks) >= refine:
            break
    fits = []
    for iou, B0, p in picks:
        step = np.array([0.15, 0.15, 0.15, 0.05, 0.03 * tc.W, 0.03 * tc.W])
        x, c = _nm(lambda q, B0=B0: _cost(model, B0, q, tc, False), p, step, 500)
        fits.append((c, B0, x))
    fits.sort(key=lambda t: t[0])
    # the fine image, from the best two (a coarse cost can swap near ties)
    k = tf.W / tc.W
    fine = []
    for c, B0, x in fits[:2]:
        x0 = x.copy()
        x0[4:6] *= k
        x0[3] += math.log(k)
        step = np.array([0.03, 0.03, 0.03, 0.02, 0.01 * tf.W, 0.01 * tf.W])
        x1, c1 = _nm(lambda q, B0=B0: _cost(model, B0, q, tf, False), x0, step, 400)
        fine.append((c1, B0, x1))
    fine.sort(key=lambda t: t[0])
    c_or, B0, x = fine[0]
    others = [(c, Bx @ _rot(xx[:3])) for c, Bx, xx in fits]
    best_frame = B0 @ _rot(x[:3])
    runner = {}
    for c, Bf in sorted(others, key=lambda t: t[0]):
        a = _angle(Bf, best_frame)
        if a >= 10.0:
            runner = {"angle_deg": round(a, 1), "residual_px": round(c / tc.k, 3)}
            break

    # perspective from the orthographic start: distance and focal length free
    persp = False
    p_best, c_best = x, c_or
    if perspective:
        # from every coarse pose and two distances (an orthographic fit of a strongly foreshortened picture can
        # pick the wrong pose); the best at the coarse size is then refined at the fine size
        starts = []
        for c, Bc, xc in fits:
            for D0 in (1.5 * extent, 2.5 * extent, 6.0 * extent):
                s = math.exp(xc[3])
                xp0 = np.array([*xc[:3], math.log(D0), math.log(s * D0), xc[4], xc[5]])
                step = np.array([0.08, 0.08, 0.08, 0.15, 0.15, 0.03 * tc.W, 0.03 * tc.W])
                xp, cp = _nm(lambda q, Bc=Bc: _cost(model, Bc, q, tc, True), xp0, step, 500)
                starts.append((cp, Bc, xp))
        cp, Bp, xp = min(starts, key=lambda t: t[0])
        xp = xp.copy()
        xp[4] += math.log(k)
        xp[5:7] *= k
        step = np.array([0.03, 0.03, 0.03, 0.1, 0.1, 0.01 * tf.W, 0.01 * tf.W])
        xp, cp = _nm(lambda q: _cost(model, Bp, q, tf, True), xp, step, 500)
        n = max(len(tf.pts), 1) * 2.0
        # chamfer residuals as Gaussian-ish: BIC = n log(RSS/n) + k log n, 3 more parameters
        if n * math.log(max(cp, 1e-6) / max(c_or, 1e-6)) + 3 * math.log(n) < 0:
            persp, p_best, c_best, B0 = True, xp, cp, Bp
    # the camera in full-picture pixels
    kf = 1.0 / tf.k
    Bf = B0 @ _rot(p_best[:3])
    right, up, fwd = Bf
    if persp:
        D, f_w = math.exp(p_best[3]), math.exp(p_best[4])
        f = f_w * kf
        a, b = -p_best[5] * kf * D / f, p_best[6] * kf * D / f
        pos = centre + right * a + up * b - fwd * D
        cam = Camera(position=pos, look_at=pos + fwd, up=up,
                     fov=math.degrees(2 * math.atan(0.5 * max(W0, H0) / f)), width=W0, height=H0)
        mm_px = D / f
    else:
        s = math.exp(p_best[3]) * kf
        a, b = -p_best[4] * kf / s, p_best[5] * kf / s
        pos = centre + right * a + up * b - fwd * 2 * extent
        cam = Camera(position=pos, look_at=pos + fwd, up=up, ortho=W0 / s, width=W0, height=H0)
        mm_px = 1.0 / s
    # the residual and overlap at the picture's own size, on the full mesh
    res, iou = _silhouette(mesh, cam, mask)
    if res is None:
        raise ValueError("fit_view could not place the mesh outline in the image")
    ortho_res = c_or / tf.k if persp else res
    return View(camera=cam, frame=Bf, perspective=persp, residual_px=float(res), residual_mm=float(res * mm_px),
                iou=iou, mm_per_px=float(mm_px), ok=bool(res <= tolerance_px), ortho_residual_px=float(ortho_res),
                runner_up=runner, mask=mask)


# ---------------------------------------------------------------- pixels to 3D

def _rays(view, uv):
    cam = view.camera
    uv = np.asarray(uv, float).reshape(-1, 2)
    du, dv = uv[:, 0] - 0.5 * cam.width, -(uv[:, 1] - 0.5 * cam.height)
    if cam.perspective:
        d = cam.forward[None] * cam.focal + cam.right[None] * du[:, None] + cam.up[None] * dv[:, None]
        return np.repeat(cam.position[None], len(uv), 0), d / np.linalg.norm(d, axis=1, keepdims=True)
    s = cam.width / cam.ortho
    o = cam.position[None] + cam.right[None] * (du / s)[:, None] + cam.up[None] * (dv / s)[:, None]
    return o, np.repeat(cam.forward[None], len(uv), 0)


def _cast(mesh, view, uv):
    o, d = _rays(view, uv)
    loc, ir, it = mesh.ray.intersects_location(o, d, multiple_hits=False)
    n = len(uv)
    hit = np.zeros(n, bool)
    P = np.full((n, 3), np.nan)
    T = np.full(n, -1)
    hit[ir] = True
    P[ir] = loc
    T[ir] = it
    depth = np.where(hit, np.einsum("ij,ij->i", np.nan_to_num(P) - o, d), np.nan)
    return hit, P, T, depth, d


def _resample_px(P, closed, step=1.0):
    P = np.asarray(P, float)
    Q = np.vstack([P, P[:1]]) if closed else P
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(math.ceil(s[-1] / step)), 2)
    t = np.linspace(0, s[-1], n + 1)[:-1] if closed else np.linspace(0, s[-1], n + 1)
    return np.stack([np.interp(t, s, Q[:, i]) for i in range(2)], 1)


def _resample3(P, closed, step):
    P = np.asarray(P, float)
    Q = np.vstack([P, P[:1]]) if closed else P
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] <= 0:
        return P
    n = max(int(round(s[-1] / step)), 4 if closed else 1)
    t = np.linspace(0, s[-1], n + 1)[:-1] if closed else np.linspace(0, s[-1], n + 1)
    return np.stack([np.interp(t, s, Q[:, i]) for i in range(3)], 1)


def _mirrors(symmetry):
    out = []
    for s in symmetry or []:
        if isinstance(s, (tuple, list)) and len(s) == 2:
            p, n = s
        elif getattr(s, "kind", None) == "mirror":
            p, n = s.point, s.normal
        else:
            continue          # an axis of revolution has no single image of a line
        n = np.asarray(n, float)
        out.append((np.asarray(p, float), n / np.linalg.norm(n)))
    return out


def lines_from_view(mesh, view, polylines_px, kind="crease", symmetry=None, step=None, rim_px=None):
    """Marked pixel polylines on the mesh. `polylines_px`: a list of
    [[u, v], ...] or of {"points_px", "kind", "closed"}. Each is sampled at
    one pixel, cast along the view's rays (first hit), and returned as
    dicts {"points", "kind", "closed", "mirror", "mode", ...} that
    `resurface.marked_lines` takes. `mode` says how the piece ended up on
    the mesh: "hit" (every sample hit), "rim" (some samples missed within
    `rim_px` of the silhouette and were snapped onto it: the mark followed
    the outline), and the piece's `ends` say "split" where it was cut at a
    miss or a depth jump (the mark runs behind an edge) or "closed"/"open"
    at the mark's own ends. `symmetry`: mirror Symmetry objects (or (point,
    normal) pairs); each piece also gets its images, so the hidden side is
    held too (an image that lies within 3 marks' uncertainty of a line already there is that line: a mark on a
    symmetric edge is not doubled). `step`: mm between points (default the mark's uncertainty)."""
    from scipy import ndimage as ndi
    from .raster import render

    cam = view.camera
    foot = view.mm_per_px
    unc = float(math.hypot(UNCERT_PX * foot, view.residual_mm))
    rim_px = UNCERT_PX + view.residual_px if rim_px is None else float(rim_px)
    step = unc if step is None else float(step)
    sil = render(mesh, cam)["mask"]
    near = ndi.distance_transform_edt(~sil, return_indices=True)
    pieces = []
    for mi, pl in enumerate(polylines_px):
        spec = pl if isinstance(pl, dict) else {"points_px": pl}
        uv0 = np.asarray(spec["points_px"], float)
        kd = spec.get("kind", kind)
        closed = bool(spec.get("closed", np.linalg.norm(uv0[0] - uv0[-1]) <= 2.0 and len(uv0) > 3))
        uv = _resample_px(uv0, closed)
        hit, P, T, depth, d = _cast(mesh, view, uv)
        rim = np.zeros(len(uv), bool)
        miss = ~hit
        if miss.any():
            ui = np.clip(np.round(uv[miss, 0] - 0.5).astype(int), 0, cam.width - 1)
            vi = np.clip(np.round(uv[miss, 1] - 0.5).astype(int), 0, cam.height - 1)
            dist = near[0][vi, ui]
            ok = dist <= rim_px
            if ok.any():
                idx = np.nonzero(miss)[0][ok]
                nv, nu = near[1][0][vi[ok], ui[ok]], near[1][1][vi[ok], ui[ok]]
                uv2 = np.stack([nu + 0.5, nv + 0.5], 1)
                h2, P2, T2, dp2, d2 = _cast(mesh, view, uv2)
                good = idx[h2]
                hit[good], P[good], T[good], depth[good] = True, P2[h2], T2[h2], dp2[h2]
                d[good] = d2[h2]
                uv[good] = uv2[h2]
                rim[good] = True
        # a jump in depth beyond what the slant explains (raster.shade_image's rule) cuts the line
        cut = np.zeros(len(uv), bool)             # cut[i]: the join between i and i+1 is broken
        if len(uv) > 1:
            nxt = np.arange(1, len(uv)) if not closed else (np.arange(len(uv)) + 1) % len(uv)
            cur = np.arange(len(uv) - 1) if not closed else np.arange(len(uv))
            both = hit[cur] & hit[nxt]
            cosv = np.abs(np.einsum("ij,ij->i", mesh.face_normals[np.maximum(T[cur], 0)], d[cur]))
            cosn = np.abs(np.einsum("ij,ij->i", mesh.face_normals[np.maximum(T[nxt], 0)], d[nxt]))
            slope = np.sqrt(1 - np.clip(np.minimum(cosv, cosn), 0.05, 1) ** 2) / np.clip(np.minimum(cosv, cosn), 0.05, 1)
            px_mm = np.nan_to_num(depth[cur]) / cam.focal if cam.perspective else foot
            lim = px_mm * (4.0 + 3.0 * slope)
            jump = np.abs(np.nan_to_num(depth[nxt]) - np.nan_to_num(depth[cur])) > lim
            cut[cur] = ~both | jump
        # runs of joined, hit samples
        runs, cur_run = [], []
        n = len(uv)
        for i in range(n):
            if hit[i]:
                cur_run.append(i)
            if i == n - 1 and not closed:
                break
            if cut[i] or not hit[i]:
                if cur_run:
                    runs.append(cur_run)
                cur_run = []
        if cur_run:
            runs.append(cur_run)
        if closed and len(runs) > 1 and not cut[n - 1] and runs[0][0] == 0 and runs[-1][-1] == n - 1:
            runs[0] = runs.pop() + runs[0]            # the run wraps past the mark's first sample
        for run in runs:
            whole = closed and len(run) == n
            Pr = _resample3(P[run], whole, step)
            if not whole and (len(Pr) < 2 or np.linalg.norm(np.diff(Pr, axis=0), axis=1).sum() < unc):
                continue
            nrim = int(rim[run].sum())
            pieces.append({"points": Pr, "kind": kd, "closed": bool(whole), "source": "view", "mark": mi,
                           "mirror": False, "mode": "rim" if nrim else "hit", "rim_samples": nrim,
                           "samples": len(run), "ends": ["closed"] * 2 if whole else
                           ["split" if (cut[run[0] - 1] or not hit[run[0] - 1]) and (closed or run[0] > 0)
                            else "open",
                            "split" if (cut[run[-1]] or not hit[(run[-1] + 1) % n]) and (closed or run[-1] < n - 1)
                            else "open"],
                           "footprint_mm": foot, "uncertainty_mm": unc})
    # the images under the mirror planes: the hidden side
    mir = _mirrors(symmetry)
    if mir and pieces:
        import trimesh
        group = [(p["points"], p["closed"], p["mark"], p) for p in pieces]
        allp = [g for g in group]
        for pt, nrm in mir:
            for P0, cl, mk, src in list(allp):
                Q = P0 - 2.0 * ((P0 - pt) @ nrm)[:, None] * nrm
                if any(_same_line(Q, g[0], 3.0 * unc) for g in allp):
                    continue
                allp.append((Q, cl, mk, src))
        for Q, cl, mk, src in allp[len(group):]:
            cp, dist, _ = trimesh.proximity.closest_point(mesh, Q)
            rec = dict(src)
            rec.update(points=cp, mirror=True, mode="mirror", mirror_offset_rms_mm=float(np.sqrt((dist ** 2).mean())),
                       ends=src["ends"])
            pieces.append(rec)
    return pieces


def _same_line(A, B, tol):
    """True when the sampled line A lies on B (every point of A within `tol` of B's samples)."""
    from scipy.spatial import cKDTree
    Bd = _resample3(B, False, max(tol / 2.0, 1e-3)) if len(B) > 1 else B
    return float(np.mean(cKDTree(Bd).query(A, workers=1)[0])) <= tol


# ---------------------------------------------------------------- onto the crest

def snap_to_crest(mesh, line, reach=None, view=None, factor=2.0, rho=None, melt=0.0, corner=True):
    """Move a marked line across the surface onto the curvature crest within
    `reach` mm. `line`: a dict from `lines_from_view` (or {"points", ...}) or
    a FeatureLine; the same kind is returned, moved. `reach` defaults to
    `factor` times the mark's uncertainty (the line's "uncertainty_mm", or
    from `view`) with `melt` (mm, featurelines.melt_scale(mesh): a ray
    through a true edge lands this far off a melted one) added in
    quadrature: the mark is believed to within that, the mesh decides the
    rest. Curvature is featurelines' (Gaussian quadrics over `rho`, default
    2.5 mean edge lengths); where no crest stands above the surface's
    curvature scatter (a robust one-sided 5% level) the mark stays."""
    from scipy.spatial import cKDTree

    from .featurelines import _curvature, _robust, _tangents, _thin

    is_dict = isinstance(line, dict)
    P = np.asarray(line["points"] if is_dict else line.points, float)
    closed = bool(line["closed"] if is_dict else line.closed)
    if reach is None:
        unc = line.get("uncertainty_mm") if is_dict else None
        if unc is None and view is not None:
            unc = math.hypot(UNCERT_PX * view.mm_per_px, view.residual_mm)
        if unc is None:
            raise ValueError("snap_to_crest needs `reach`, or a line from lines_from_view, or a `view`")
        reach = factor * math.hypot(float(unc), float(melt))
    h = float(np.mean(mesh.edges_unique_length))
    rho = 2.5 * h if rho is None else float(rho)
    V = np.asarray(mesh.vertices, float)
    VN = np.asarray(mesh.vertex_normals, float)
    tree = cKDTree(V)
    T = _tangents(P, closed)
    # candidates: the vertices within `reach` of the line
    near = np.unique(np.concatenate([np.asarray(a, int) for a in tree.query_ball_point(P, reach, workers=1)]))
    if len(near) < 5:
        return line
    Q = V[near]
    k, _, _ = _curvature(V, VN, tree, Q, rho)
    # the surface's own curvature scatter, from vertices thinned over the whole mesh (not just the tube,
    # which is mostly crest)
    G = V[_thin(V, rho / 1.5)]
    mu, sd = _robust(_curvature(V, VN, tree, G, rho)[0])
    level = mu + 1.645 * sd
    qt = cKDTree(Q)
    new = P.copy()
    z = np.zeros(len(P), bool)
    for i, p in enumerate(P):
        idx = np.array(qt.query_ball_point(p, reach), int)
        if len(idx) < 3:
            continue
        # the tube: within reach, and along the tangent no further than the curvature scale
        d = Q[idx] - p
        al = d @ T[i]
        sel = np.abs(al) <= rho
        idx, d = idx[sel], d[sel]
        if len(idx) < 3:
            continue
        kk = k[idx]
        j = int(np.argmax(kk))
        if kk[j] < level:
            continue
        w = np.maximum(kk - 0.5 * kk[j], 0.0)
        c = d[w > 0].T @ w[w > 0] / w[w > 0].sum()          # the crest, weighted centroid of the top half
        new[i] = p + (c - (c @ T[i]) * T[i])               # across the line only
        z[i] = True
    if not z.any():
        return line
    # one smooth offset field along the line, from the points that found a crest
    off = new - P
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.vstack([P, P[:1]]) if closed else P, axis=0),
                                                       axis=1))])[: len(P)]
    L = float(s[-1] + (np.linalg.norm(P[0] - P[-1]) if closed else 0.0))
    O = np.stack([np.interp(s, s[z], off[z, c], period=L if closed else None) for c in range(3)], 1)
    win = max(int(round(rho / max(L / len(P), 1e-6))), 1)
    if closed:
        Oe = np.vstack([O[-win * 2:], O, O[: win * 2]])
    else:
        Oe = np.vstack([np.repeat(O[:1], win * 2, 0), O, np.repeat(O[-1:], win * 2, 0)])
    ker = np.exp(-0.5 * (np.arange(-2 * win, 2 * win + 1) / win) ** 2)
    ker /= ker.sum()
    O = np.stack([np.convolve(Oe[:, c], ker, mode="same")[2 * win:2 * win + len(P)] for c in range(3)], 1)
    import trimesh
    out = trimesh.proximity.closest_point(mesh, P + O)[0]
    if corner:
        # a melted edge's crest lies inside the corner it was blurred from: where the planes fitted to the two
        # sides meet is the corner itself (featurelines._fit_sides, as its own detector reads lines)
        from .featurelines import _fit_sides
        t0 = max(0.75 * rho, 0.5 * rho)
        W = t0 + 2.0 * rho
        try:
            C, theta, _ = _fit_sides(V, VN, tree, out, _tangents(out, closed), t0, W, rho, h)
            good = np.isfinite(theta) & np.all(np.isfinite(C), 1) & (np.linalg.norm(C - out, axis=1) <= 2.0 * rho)
            if good.any():
                Cg = np.stack([np.interp(np.arange(len(out)), np.nonzero(good)[0], C[good, c]) for c in range(3)], 1)
                out = Cg
        except Exception:  # noqa: BLE001
            pass
    sh = np.linalg.norm(out - P, axis=1)
    info = {"reach_mm": float(reach), "shift_rms_mm": float(np.sqrt((sh ** 2).mean())), "shift_max_mm": float(sh.max()),
            "crest_share": float(z.mean())}
    if is_dict:
        r = dict(line)
        r.update(points=out, snapped=info)
        return r
    import copy
    r = copy.copy(line)
    r.points = out
    return r
