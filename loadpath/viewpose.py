"""The camera and the true size of a product, read from one shaded picture of it.

    from loadpath.viewpose import read_camera, usbc_scale
    cam = read_camera("render.png")                      # az, el, roll, fov in radians, each with a sigma
    fit_picture("render.png", view=tuple(np.degrees([cam["el"], cam["az"]])), scale=usbc_scale(port_corners, cam))

`oneview` fits a whole form, a camera and a light at once, so what its form cannot draw bends its camera. This module looks at
the edges alone and assumes no form:

- **Boxy products.** Every straight edge along the length, the width or the height points at the vanishing point of that
  direction, and the three directions are square to each other. Four numbers (three angles and the lens) stand against one
  reading per edge, so an ordinary product over-determines them. The rounded rim of a box keeps its direction, so soft
  corners do no harm. Moulded sides lean in by a draft, which is fitted too, held near the usual degree (`dfm_process.LIMITS`).
- **Round products.** Edges that run in rings about one upright axis (a lens, a rim, a seam) are circles seen at an angle.
  Height of the camera comes out well, the lens poorly: that is what circles hold, and `sigma` says so.
- **Size.** No picture holds it. `usbc_scale` takes it from a USB-C opening, whose size every maker shares: the socket's mouth
  is 8.34 x 2.56 mm (GCT USB4210 drawing), the plug's overmould at most 12.35 x 6.5 mm (`interior.SOURCES`).
  29 openings in published cases (GitHub, OpenSCAD and CadQuery sources that name the cut-out's width and height, one per project, plus two of
  the open products in `evals/interiors`; read 2026-12-31) have a median width of 9.5 mm, and 26 of them scatter by
  5% about it. The other three, 14 to 20 mm wide, let the whole overmould in; a picture cannot tell those apart, so `usbc_scale` says it.
  Height scatters by 12%, so only the width is used.

Checked on renders with a known camera (`fastrender`, 1600 x 1200). Twenty soft boxes, fourteen drafted by 1 to 1.5 degrees, random views 18 to
55 degrees up and lenses 12 to 50 degrees: the errors are 0.95 (height), 0.9 (lens) and 1.4 (round) of the stated sigma, with a
median sigma of a tenth of a degree or so; one of the twenty was 8 degrees off at three sigma. Eight turned bodies with a
lens or a well: height within 0.3 to 6 degrees, 1.25 of sigma. Two open products, two views each, also at 800 x 600 as a JPEG of
quality 70: within 0.2 degrees.
The one in twenty: a drafted block whose edges bundle in few places, where draft and lens trade; oneview's fit should have the last word.
"""
from __future__ import annotations

import numpy as np

from .dfm_process import LIMITS

__all__ = ["read_camera", "usbc_scale"]

DRAFT = np.radians(LIMITS["moulding"]["draft"][2])               # how far sides lean, one standard deviation
ROLL = 0.02                                                      # product pictures are taken level, as in oneview.RANGE
USBC = {"width": 9.5, "sigma": 0.5, "socket": (8.34, 2.56), "overmould": (12.35, 6.5)}      # mm, see above


def _edges(grey, inside, sigma, outline=None):
    """Edge pixels to a tenth of a pixel: (points (x, y) in pixel-edge coordinates, unit gradients, strength, row, column)."""
    from scipy import ndimage as ndi
    from skimage.feature import canny
    from skimage.filters import apply_hysteresis_threshold
    gx, gy = (ndi.gaussian_filter(grey, sigma, order=o) for o in ((0, 1), (1, 0)))
    m = np.hypot(gx, gy)
    # an edge steps more than the shading and grain round it do: three times their own middle value, six times somewhere along it
    k = max(1, int(sigma * 3))
    coarse = ndi.median_filter(m[::k, ::k], 15)
    floor = np.maximum(ndi.zoom(coarse, np.array(m.shape) / coarse.shape, order=1, grid_mode=True, mode="nearest"), 0.5 / 255 / sigma)
    on = canny(grey, sigma=sigma, low_threshold=0, high_threshold=0, mask=inside) & (
        apply_hysteresis_threshold(m / floor, 3, 6) | (False if outline is None else outline))       # the product ends at its outline however faint the step
    i, j = np.nonzero(on)
    n = np.column_stack([gx[i, j], gy[i, j]]) / np.maximum(m[i, j], 1e-12)[:, None]
    at = lambda s: ndi.map_coordinates(m, [i + s * n[:, 1], j + s * n[:, 0]], order=1, mode="nearest")
    a, b, c = at(-1.0), m[i, j], at(1.0)
    d = np.clip(0.5 * (a - c) / np.where(np.abs(a - 2 * b + c) < 1e-9, 1e-9, a - 2 * b + c), -0.7, 0.7)
    # a step stays as wide as the blur; a gradient half as wide again is shading that turns over a rounded edge, and lies where the light puts it
    sharp = (at(-sigma) + at(sigma)) / 2 < np.exp(-0.5 / 1.5 ** 2) * b
    if outline is not None:
        sharp |= outline[i, j]
    P = np.column_stack([j + 0.5, i + 0.5]) + d[:, None] * n
    return P[sharp], n[sharp], b[sharp], i[sharp], j[sharp]


def _lines(P, N, i, j, least):
    """Straight runs of edge pixels, pieces of one edge joined, twice `least` or longer: rows (x0, y0, x1, y1, standard error of an end in px)."""
    where = {(a, b): k for k, (a, b) in enumerate(zip(i.tolist(), j.tolist()))}
    free = np.ones(len(P), bool)
    near = [(a, b) for a in (-2, -1, 0, 1, 2) for b in (-2, -1, 0, 1, 2) if a or b]
    out = []
    for s in range(len(P)):
        if not free[s]:
            continue
        run, c, d = [s], N[s, 0], N[s, 1]
        free[s] = False
        k = 0
        while k < len(run):
            a, b = i[run[k]], j[run[k]]
            k += 1
            for u, v in near:
                q = where.get((a + u, b + v))
                if q is not None and free[q] and N[q, 0] * c + N[q, 1] * d > 0.94 * np.hypot(c, d):
                    free[q] = False
                    run.append(q)
                    c += N[q, 0]
                    d += N[q, 1]
        if len(run) >= least:
            out += _straight(P[run], least)
    out.sort(key=len, reverse=True)                              # a faint edge breaks where it crosses a pixel row, and its pieces lie flat: only together do they slope
    k = 0
    while k < len(out):
        a = _ends(out[k])
        t = (a[2:4] - a[:2]) / np.linalg.norm(a[2:4] - a[:2])
        for q in range(k + 1, len(out)):
            b = _ends(out[q])
            u = b[2:4] - b[:2]
            if abs(t @ u) < 0.97 * np.linalg.norm(u) or np.abs((b[:4].reshape(2, 2) - a[:2]) @ [-t[1], t[0]]).max() > 0.1 * np.linalg.norm(b[:2] - a[:2]) + 1:
                continue
            both = np.vstack([out[k], out[q]])
            s = np.sort((both - a[:2]) @ t)
            c, n = both.mean(0), np.linalg.svd(both - both.mean(0), full_matrices=False)[2][1]
            step = max(abs(((piece - c) @ n)[end].mean()) for piece in (out[k], out[q]) for end in (slice(None, len(piece) // 2), slice(len(piece) // 2, None)))
            if np.diff(s).max() < 0.5 * (s[-1] - s[0]) and step < 0.5:                  # within the pixel an edge is drawn on
                out[k] = both[np.argsort((both - a[:2]) @ t)]
                del out[q]
                k -= 1
                break
        k += 1
    return np.array([r for r in map(_ends, out) if np.hypot(*(r[2:4] - r[:2])) >= 2 * least]).reshape(-1, 5)


def _ends(Q):
    """The line through points: its two ends and how far off they may be. Neighbours that miss alike count as one reading."""
    from .oneview import _alike
    c = Q.mean(0)
    t = np.linalg.svd(Q - c, full_matrices=False)[2][0]
    s = (Q - c) @ t
    d = ((Q - c) @ [-t[1], t[0]])[np.argsort(s)]
    return np.array([*(c + s.min() * t), *(c + s.max() * t), (d.std() + 0.03) * np.sqrt(3 * _alike(d) / len(Q))])


def _straight(Q, least):
    """The straight middle of one run, or none: its ends are cut back while the run still bows by more than its scatter."""
    c = Q.mean(0)
    t = np.linalg.svd(Q - c, full_matrices=False)[2][0]
    s = (Q - c) @ t
    Q, s = Q[np.argsort(s)], np.sort(s)
    whole = s[-1] - s[0]
    while len(Q) >= least and s[-1] - s[0] >= max(least, 0.6 * whole):      # a short piece of any curve looks straight
        c = Q.mean(0)
        t = np.linalg.svd(Q - c, full_matrices=False)[2][0]
        s, d = (Q - c) @ t, (Q - c) @ [-t[1], t[0]]
        half = (s.max() - s.min()) / 2
        bow = np.polyfit(s / half, d, 2)
        left = d - np.polyval(bow, s / half)
        scatter = 1.4826 * np.median(np.abs(left)) + 0.03
        keep = np.abs(d - np.median(d)) < 4 * scatter + abs(bow[0])
        if abs(bow[0]) < 0.15 + 3 * scatter / np.sqrt(len(Q)) and keep.mean() > 0.9:
            return [Q[np.argsort(s)]]
        cut = max(1, len(Q) // 12)
        Q = Q[cut:-cut]
        s = (Q - c) @ t
        if keep.mean() <= 0.9 and len(Q) < 1.5 * least:
            break
    return []


def _rings(P, N, i, j, least):
    """Arcs of ellipses among the edges, longest first: the points of each. A ring is taken when its points turn by a third of a turn or more."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    q = cKDTree(np.column_stack([i, j])).query_pairs(2.3, output_type="ndarray")
    q = q[(N[q[:, 0]] * N[q[:, 1]]).sum(1) > 0.93]
    lab = connected_components(coo_matrix((np.ones(len(q)), q.T), (len(P),) * 2), directed=False)[1]
    size = np.bincount(lab)
    rng, out = np.random.default_rng(0), []
    for k in np.argsort(-size):
        if size[k] < least:
            break
        at = np.flatnonzero(lab == k)
        for _ in range(3):                                       # one run of edge can pass from ring to ring
            if len(at) < least:
                break
            Q, M = P[at], N[at]
            c, s = Q.mean(0), Q.std() + 1e-9
            q, best = (Q - c) / s, None
            for _ in range(150):
                e = _conic(q[rng.choice(len(q), 6, replace=False)])
                if e is not None:
                    ok = _ellipse_miss(e, q, M) * s < 0.6
                    if best is None or ok.sum() > best.sum():
                        best = ok
            if best is None or best.sum() < least:
                break
            for _ in range(4):
                e = _conic(q[best])
                if e is None:
                    break
                best = _ellipse_miss(e, q, M) * s < 0.6
            if e is None or best.sum() < least:
                break
            turn = np.bincount((np.arctan2(M[best, 1], M[best, 0]) * 18 / np.pi).astype(int) + 18, minlength=37)
            if (turn > 0).sum() >= 12:
                out.append(Q[best])
            at = at[~best]
    return sorted(out, key=len, reverse=True)


def _conic(q):
    """The ellipse through points, least squares: symmetric 3 x 3, or None where they lie on no ellipse."""
    x, y = q.T
    v = np.linalg.svd(np.column_stack([x * x, x * y, y * y, x, y, np.ones(len(q))]), full_matrices=len(q) < 6)[2][-1]
    a, b, c, d, e, f = v
    return np.array([[a, b / 2, d / 2], [b / 2, c, e / 2], [d / 2, e / 2, f]]) if 4 * a * c - b * b > 1e-9 else None


def _ellipse_miss(C, q, M):
    """Distance to a conic to first order; far where the edge does not run along it."""
    h = np.column_stack([q, np.ones(len(q))]) @ C
    g = 2 * h[:, :2]
    n = np.linalg.norm(g, axis=1) + 1e-12
    return np.where(np.abs((g * M).sum(1)) / n > 0.9, np.abs((h[:, :2] * q).sum(1) + h[:, 2]) / n, np.inf)


def _axes(az, el, roll):
    """The body's x, y, z in the camera's right, up, back: (..., 3 axes, 3)."""
    ca, sa, ce, se, cr, sr = np.cos(az), np.sin(az), np.cos(el), np.sin(el), np.cos(roll), np.sin(roll)
    r, u = np.array([-sa, ca, 0 * az]), np.array([-se * ca, -se * sa, ce + 0 * az])
    d = np.array([ce * ca, ce * sa, se + 0 * az])
    r, u = cr * r + sr * u, cr * u - sr * r
    return np.moveaxis(np.array([r, u, d]), [0, 1], [-1, -2])


def _off(L, A, t):
    """How far each line's ends are from pointing along each body axis, px: (..., lines, 3 axes). `L` in half frames from the middle, y up."""
    m, h = (L[:, :2] + L[:, 2:4]) / 2, (L[:, 2:4] - L[:, :2]) / 2
    # an axis a = (ar, au, ad) seen at image point p moves along (ar + p_x t ad, au + p_y t ad)
    vx = A[..., None, :, 0] + m[:, None, 0] * t * A[..., None, :, 2]
    vy = A[..., None, :, 1] + m[:, None, 1] * t * A[..., None, :, 2]
    return (h[:, None, 0] * vy - h[:, None, 1] * vx) / np.maximum(np.hypot(vx, vy), 1e-9)


def _lean(L, side, x):
    """`_off` for the camera and draft `x` = (az, el, roll, fov, draft): an upright edge leans in by the draft, across the picture at the outline's
    left and right (`side` -1, 1), and back from the lens on either face within it (0)."""
    A, t = _axes(*x[:3]), np.tan(x[3] / 2)
    o = _off(L, A, t)
    up = []
    for lean in (np.outer(-side, [1.0, 0, 0]), *(-np.sign(A[k, 2]) * A[k] * np.ones((len(L), 1)) for k in (0, 1))):
        up.append(np.array([_off(L[k:k + 1], (A[2] + np.tan(x[4]) * lean[k])[None], t)[0, 0] for k in range(len(L))]))
    # on a rounded corner the lean is somewhere between those of the two faces
    face = np.where(up[1] * up[2] < 0, 0.0, np.where(np.abs(up[1]) < np.abs(up[2]), up[1], up[2]))
    o[:, 2] = np.where(side != 0, up[0], face)
    return o


def _from_lines(L, half, side, out):
    from scipy.optimize import least_squares
    long = np.hypot(*(L[:, 2:4] - L[:, :2]).T)
    az, el, t = (g.ravel() for g in np.meshgrid(np.radians(np.arange(1.5, 90, 3)), np.radians(np.arange(3, 88, 4)), np.tan(np.radians([5, 10, 18, 28, 40]) / 2), indexing="ij"))
    A = _axes(az, el, 0 * az)
    ang = np.array([np.abs(_off(L, A[k], t[k])).min(-1) for k in range(len(az))]) / (long / 2)
    score = (long * np.exp(-(ang / 0.035) ** 2)).sum(1)
    # what one line may miss by: its own error, and a fifth of a pixel for all that is not in the model (measured: see the docstring)
    sig = np.hypot(L[:, 4], 0.2) / half
    ends = []
    starts = []
    for k in np.argsort(-score):
        if all(abs(az[k] - az[q]) > 0.15 or abs(el[k] - el[q]) > 0.15 or t[k] != t[q] for q in starts):
            starts.append(k)
        if len(starts) == 16:
            break
    for k in starts:
        x = np.array([az[k], el[k], 0.0, 2 * np.arctan(t[k]), 0.0])
        f = lambda x: np.take_along_axis(o := _lean(L, side, x), np.abs(o).argmin(-1)[:, None], 1)[:, 0] / sig
        for wide in (30, 8, 3):                                  # a line that belongs to no axis stops pulling; what is known of roll and draft does not
            soft = lambda x: np.r_[(r := f(x)) * np.sqrt(np.log1p((r / wide) ** 2) / np.maximum((r / wide) ** 2, 1e-12)), x[2] / ROLL, x[4] / DRAFT]
            g = least_squares(soft, x, bounds=([-9, 0, -.4, .02, -.2], [9, np.pi / 2, .4, 1.8, .2]), x_scale=[.1, .1, .05, .1, .02], max_nfev=40)
            x = g.x
        r = f(x)
        ends.append((g.cost, x, r, g))
    ends.sort(key=lambda e: e[0])
    c, x, r, g = next((e for e in ends if _box(_axes(*e[1][:3]), np.tan(e[1][3] / 2), out) is not None), ends[0])      # a camera no box of this outline fits is no camera
    ok = np.abs(r) < 6
    x = x.copy()
    C = np.linalg.pinv(g.jac.T @ g.jac) * max(1.0, 1.4826 * np.median(np.abs(r[ok]))) ** 2
    return x, C, np.abs(_lean(L, side, x)).argmin(-1), ok, long[ok].sum() / long.sum()


def _from_rings(R, half, blur, fov=(0.4, 0.3)):
    """The camera from circles about one upright axis: (el, roll, fov), their covariance, the misses of each ring in px."""
    from itertools import combinations
    from scipy.optimize import least_squares

    def miss(x, R):
        el, roll, f, cx, cy, *rest = x[:len(x) - len(R)]
        t = np.tan(f / 2)
        A = _axes(0.0, el, roll)
        base = np.array([cx * t, cy * t, -1.0])
        rest = np.array([0.0, *rest]).reshape(-1, 2)             # height, log radius
        out = []
        for (h, lr), Q, to in zip(rest, R, x[len(x) - len(R):]):
            H = np.column_stack([A[0], A[1], base + h * A[2]])   # the ring's plane to camera rays (x, y, -1), a point at (u t, v t, -1)
            G = np.linalg.inv(H) @ np.diag([t, t, -1.0])
            C = G.T @ np.diag([1, 1, -np.exp(2 * lr)]) @ G
            g = np.column_stack([Q, np.ones(len(Q))]) @ C
            out.append(((g[:, :2] * Q).sum(1) + g[:, 2]) / np.maximum(2 * np.linalg.norm(g[:, :2], axis=1), 1e-12) * half - to)
        return out

    def solve(R):
        c = R[0].mean(0)
        got = None
        for el in np.radians([15, 35, 60, 80]):
            for f0 in (0.2, 0.7):
                x = [el, 0.0, f0, *c]
                t = np.tan(f0 / 2)
                for k, Q in enumerate(R):
                    x += ([(Q.mean(0) - c)[1] * t / np.cos(el)] if k else []) + [np.log(np.ptp(Q[:, 0]) / 2 * t)]
                x += [0.0] * len(R)                              # px the light moves each edge off its corner, all the way round
                lo, hi = [np.radians(2), -.4, .02, -2, -2] + [-9] * (3 * len(R) - 1), [np.pi / 2, .4, 1.8, 2, 2] + [9] * (3 * len(R) - 1)
                f = lambda x: np.r_[np.concatenate([m / np.sqrt(3) for m in miss(x, R)]) / 0.15, (x[2] - fov[0]) / fov[1], x[1] / ROLL, x[-len(R):] / blur]
                g = least_squares(f, np.clip(x, lo, hi), bounds=(lo, hi), loss="soft_l1", f_scale=3, x_scale="jac", max_nfev=60)
                if got is None or g.cost < got.cost:
                    got = g
        return got, miss(got.x, R)

    for n in range(min(len(R), 4), 0, -1):                       # the most rings that agree on one axis
        best = None
        for some in combinations(range(min(len(R), 4)), n):
            g, m = solve([R[k] for k in some])
            worst = max(np.sqrt(np.mean(q ** 2)) for q in m)
            if best is None or worst < best[0]:
                best = worst, g, m, some
        if best[0] < 0.5:
            break
    worst, g, m, some = best
    # a misplaced edge is misplaced for a stretch, not for one pixel: readings are counted by how many differ
    from .oneview import _alike
    around = [np.argsort(np.arctan2(*(R[k] - R[k].mean(0)).T)) for k in some]
    s2 = max(1.0, *(np.mean(q ** 2) / 0.15 ** 2 * _alike(q[o]) for q, o in zip(m, around)))
    J = g.jac.copy()
    J[-2 - len(some):] *= np.sqrt(s2)                            # the priors stay as wide as they are
    return g.x[:3], np.linalg.inv(J.T @ J)[:3, :3] * s2, some, worst


def _box(A, t, P):
    """Length, width and height of the box round the outline `P`, longest 1: six planes through the eye along the box's edges touch it."""
    from itertools import product
    D = np.column_stack([P * t, -np.ones(len(P))]) @ A.T             # rays in the body's axes
    side = np.sign(A[:, 2]).astype(int)                            # which of the two faces across each axis is turned to the lens
    rim = []
    for k in range(3):
        m, n = (k + 1) % 3, (k + 2) % 3
        middle = D.mean(0)
        turn = np.angle((D[:, m] + 1j * D[:, n]) * np.conj(middle[m] + 1j * middle[n]))
        rim.append((m, n, D[turn.argmin()], D[turn.argmax()]))
    best = None
    for between, *flip in product((None, 0, 1, 2), (0, 1), (0, 1), (0, 1)):      # the eye can stand between two faces, and then sees neither
        see = [0 if k == between else side[k] for k in range(3)]
        M = []
        for (m, n, *ds), back in zip(rim, flip):
            if see[m] and see[n]:
                pairs = [(see[m], -see[n]), (-see[m], see[n])]
            else:
                pairs = [(1, see[n]), (-1, see[n])] if see[n] else [(see[m], 1), (see[m], -1)]
            for d, (u, w) in zip(ds, pairs[::-1] if back else pairs):
                row = np.zeros(6)
                row[2 * m + (u > 0)], row[2 * n + (w > 0)] = d[n], -d[m]
                M.append(row / np.linalg.norm(row))
        _, left, v = np.linalg.svd(np.array(M))
        lo, hi = v[-1][::2], v[-1][1::2]
        if (lo + hi) @ D.mean(0) < 0:
            lo, hi = -lo, -hi
        seen = np.where(hi < 0, 1, np.where(lo > 0, -1, 0))
        if (hi > lo).all() and (seen == see).all() and (best is None or left[-1] < best[0]):
            best = left[-1], hi - lo
    return None if best is None else best[1] / best[1].max()


def read_camera(image, mask=None):
    """The camera of one picture of one product, read from its edges.

    Returns {"az", "el", "roll", "fov"} in radians (fov across the longer side), "sigma" with one standard deviation of each, "size" (the picture's, px),
    "from" ("edges" or "rings"), "readings" (how many lines or rings hold it), "box" (length, width, height, longest 1; from
    edges only, rounded corners make it a little small) and "assumed". `az` is None for a round body. Raises ValueError
    where neither three square directions nor circles about one upright axis explain the edges."""
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    from skimage.measure import find_contours
    from .oneview import product_mask

    if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
        from PIL import Image
        image = np.asarray(Image.open(image).convert("RGBA"))
    rgb = np.asarray(image)
    mask = product_mask(rgb) if mask is None else np.asarray(mask, bool)
    H, W = mask.shape
    half = max(H, W) / 2
    near = max(3, int(half / 200))
    P, N, _, i, j = _edges(np.asarray(rgb[..., :3], float).mean(-1) / 255, ndi.binary_dilation(mask, iterations=near), max(1.0, half / 400),
                           ndi.binary_dilation(mask, iterations=2) & ~ndi.binary_erosion(mask, iterations=2))
    middle = lambda q: (q - [W / 2, H / 2]) / half * [1, -1]
    assumed = ["the picture is not cropped: the lens looks at its middle", "the product stands upright"]
    out = max(find_contours(np.pad(mask, 1).astype(float), 0.5), key=len)[:, ::-1] - 0.5
    lines = _lines(P, N, i, j, max(6, int(half / 32)))
    inside = ndi.binary_erosion(mask, iterations=2 * near)[i, j]    # the outline of a round body is no circle on it
    rings = [middle(q) for q in _rings(P[inside], N[inside], i[inside], j[inside], int(half / 13))]
    straight = np.hypot(*(lines[:, 2:4] - lines[:, :2]).T)
    # a round body has short straight bits too: it is taken for a boxy one only if more edge is straight than runs in rings
    if len(lines) >= 4 and straight.sum() > max(sum(map(len, rings)), 0.3 * len(out)):
        L = np.column_stack([middle(lines[:, :2]), middle(lines[:, 2:4]), lines[:, 4]])
        d, at = cKDTree(out).query((lines[:, :2] + lines[:, 2:4]) / 2)
        side = np.where(d < near, np.sign(out[at, 0] - (out[:, 0].min() + out[:, 0].max()) / 2), 0)
        x, C, ax, ok, share = _from_lines(L, half, side, middle(out))
        if share >= 0.5 and ok.sum() >= 4 and straight[ok].sum() > 0.3 * len(out) and len(set(ax[ok])) > 1:
            size = _box(_axes(*x[:3]), np.tan(x[3] / 2), middle(out))
            if size is not None and size[1] > size[0]:            # x runs along the longer side
                x[0], size = x[0] - np.pi / 2, size[[1, 0, 2]]
            az = (x[0] + np.pi / 2) % np.pi - np.pi / 2
            sd = np.sqrt(np.diag(C))
            return {"az": float(az), "el": float(x[1]), "roll": float(x[2]), "fov": float(x[3]), "sigma": dict(zip(("az", "el", "roll", "fov"), map(float, sd))),
                    "size": (W, H), "from": "edges", "readings": int(ok.sum()), "box": None if size is None else size.tolist(),
                    "assumed": assumed + ["its straight edges run along three square directions", "seen from above, front and back alike"]}
    if rings:
        x, C, some, worst = _from_rings(rings, half, max(1.0, half / 400))
        if worst < 0.5:
            sd = np.sqrt(np.diag(C))
            return {"az": None, "el": float(x[0]), "roll": float(x[1]), "fov": float(x[2]), "sigma": dict(zip(("el", "roll", "fov"), map(float, sd))),
                    "size": (W, H), "from": "rings", "readings": len(some), "box": None, "assumed": assumed + ["its rings are circles about one upright axis", "seen from above"]}
    raise ValueError("neither straight edges along three square directions nor rings about one axis: the camera cannot be read from this picture")


def usbc_scale(corners, camera=None):
    """The scale of a picture from the four corners of a USB-C opening in it, as `oneview.fit_picture(scale=...)` takes it.

    `corners`: four points in px, in order round the opening. With `camera` (from `read_camera`) its true proportion is worked
    out first, and an opening no USB-C plug shares is refused. Returns {"mark", "length", "sigma", "unless"}, mm."""
    c = np.asarray(corners, float).reshape(4, 2)
    side = np.roll(c, -1, 0) - c
    if np.linalg.norm(side[0]) + np.linalg.norm(side[2]) < np.linalg.norm(side[1]) + np.linalg.norm(side[3]):
        c, side = np.roll(c, -1, 0), np.roll(side, -1, 0)
    if camera is not None and camera.get("az") is not None and "size" in camera:
        W, H = camera["size"]
        A, t = _axes(camera["az"], camera["el"], camera["roll"]), np.tan(camera["fov"] / 2)
        ray = np.column_stack([(c - [W / 2, H / 2]) / (max(W, H) / 2) * [1, -1] * t, -np.ones(4)]) @ A.T
        shapes = []
        for k in range(3):                                       # on the face it lies in, its sides are square
            if abs(A[k, 2]) < 0.05:
                continue
            q = ray / ray[:, [k]]
            e = np.roll(q, -1, 0) - q
            n = np.linalg.norm(e, axis=1)
            shapes.append((abs(e[0] @ e[1]) / (n[0] * n[1]), (n[0] + n[2]) / (n[1] + n[3])))
        ratio = min(shapes)[1]
        ratio = max(ratio, 1 / ratio)
        lo, hi = USBC["overmould"][0] / USBC["overmould"][1], USBC["socket"][0] / USBC["socket"][1]
        if not 0.9 * lo < ratio < 1.1 * hi:                      # corners are placed by hand: a tenth
            raise ValueError(f"the opening is {ratio:.1f} times as wide as high; a USB-C opening is {lo:.1f} to {hi:.1f}")
    return {"mark": [((c[0] + c[3]) / 2).tolist(), ((c[1] + c[2]) / 2).tolist()], "length": USBC["width"], "sigma": USBC["sigma"],
            "unless": "the opening lets the plug's whole overmould in (3 of 29 published cases): then it is 12.4 mm or wider and everything is a third larger"}
